"""Vietnam equity trading environment: daily bars under HOSE / HNX / UPCoM rules.

The agent runs a long-only cash portfolio of ``K`` stocks.  Market rules come from
:func:`vietquant.markets.get_market` (``market="vn.hose"`` by default) and are enforced, not
just logged:

* **Price band.**  Each day's reference is the previous close (adjusted for ex-dividend days)
  and prices stay within the venue band (HOSE +-7%, HNX +-10%, UPCoM +-15%) rounded to the tick
  grid.  A buy whose fill price is at the **ceiling** and a sell at the **floor** cannot fill:
  on a limit-locked day there is no counter-party (``rejected_locked_buy`` /
  ``rejected_locked_sell`` in ``info``).
* **Lot size.**  Buys are whole board lots (100 shares).
* **T+2 settlement.**  Shares bought on day ``b`` can be sold from the afternoon of ``b + 2``
  (the venue profile: shares arrive about 13:00 on T+2), i.e. in the ATC of day ``b + 2`` or
  the ATO of day ``b + 3``.  ``action_mask()`` forbids every action that would sell shares not
  yet sellable at its order time; an action that is executed anyway sells only the sellable
  part (``rejected_unsettled`` reports the rest).  Cash from a sale is usable immediately for
  buying (broker buying power).
* **Costs.**  Commission (venue default 15 bps) on both sides, the 0.1% sale tax (10 bps) on
  sales, optional ``slippage_bps``; reported separately as ``commission`` and ``tax``.
* **No short selling**, no leverage: buys are limited by cash (``cash_limited``).
* **Order types.**  ``ATO`` fills at the next day's open, ``ATC`` at the next day's close.  The
  venue's supported types are used by default (HOSE both, HNX ATC only, UPCoM neither: its
  orders are then modelled as marketable limits at the open or close).

Data.  Without ``data`` each episode draws ``n_assets`` price paths from
:func:`vietquant.synth.merton_paths` (jump diffusion; ``gbm_paths`` if ``jump_intensity=0``)
sampled twice a day (overnight gap and intraday move), then clipped to the band and snapped
to the tick grid each day.  With ``data`` (a ``MarketData`` of daily bars; the bundled
``examples/lab/vn_hose_bars.csv`` works) the open and close columns are used as they are
(``price_unit="thousand_vnd"`` converts feeds that quote thousands of VND); the band only
decides which fills are rejected.  ``corporate_actions`` is a list of
``{"day": i, "symbol": s, "kind": "cash" | "stock", "amount": x}`` where ``day`` is the bar
index in the generated path or in the data series: a cash dividend of ``x`` VND per share or a
stock dividend of
``x`` new shares per share (whole shares, immediately sellable) paid to the holders of the
previous close.  The reference price of that day drops by the dividend; synthetic prices
drop with it, data prices are assumed to already contain the drop.

Actions (``Discrete``): ``0`` is ``hold`` (no order).  Every other action is
``(order type, one level per asset)``: asset ``k`` gets the target value
``level / (levels - 1) / K`` of equity (``levels=3``: 0, half, full of its 1/K share), sized
at the decision-bar close in whole lots and executed at the next ATO or ATC.  Index
``1 + order * levels**K + code`` with ``code = sum_k level_k * levels**k``.
``action_for(levels, order)`` builds one; ``levels**K <= 4096``.

Observation per asset: ``ret_1``, ``ret_5`` (simple returns), ``sma_gap`` (close / 20-bar mean
- 1), ``vol_20`` (std of 20 daily log returns), ``weight`` (position value / equity),
``sellable`` (share of the position sellable in the next ATC; 1 with no position) and
``limit_state`` (+1 closed at the ceiling, -1 at the floor, else 0), then ``cash_fraction`` and
``time_remaining``.  Features use closes up to the decision bar only.

Reward: ``(equity_{t+1} - equity_t) / initial_cash`` with equity marked at the close,
cash plus positions, so rewards sum to the net return.  ``info`` has ``equity``, ``cash``,
``commission``, ``tax``, ``dividends``, ``traded_value``, the ``rejected_*`` and
``cash_limited`` counts, cumulative ``cum_buy_value``, ``cum_sell_value``, ``cum_commission``,
``cum_tax``, ``cum_dividends`` (identity: ``cash = initial_cash - cum_buy + cum_sell -
cum_commission - cum_tax + cum_dividends``), ``net_liquidation_equity`` (equity after
selling everything at the close, costs included) and ``shares_<sym>``, ``price_<sym>``,
``sellable_<sym>``.

Baselines (:func:`baseline_policies`): ``cash``, ``buy_and_hold``, ``sma_trend`` (long above the
20-bar mean at the ATC, cash below; respects the mask) and ``equal_weight_monthly`` (re-target
every 21 bars at the ATC).

Limits: daily bars only (the sessions are reduced to the ATO/ATC choice; no intraday path, no
lunch break, no limit-order queue), fills are at the auction price with no market impact or
volume cap beyond the venue's order-size cap, first-day bands, suspensions and odd-lot trading
are not modelled, and the terminal equity is a mark, not a liquidation.
"""

from __future__ import annotations

import bisect
import copy
import math
import random
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any, ClassVar

from vietquant.data.bars import MarketData
from vietquant.markets import get_market
from vietquant.rl.core import Action, Env, Info, Observation, StepResult
from vietquant.rl.spaces import Box, Discrete
from vietquant.rl.trading import (
    check_flag,
    check_int,
    check_keys,
    check_number,
    load_market,
    parse_time,
)

_CONFIG_KEYS = {
    "data",
    "symbols",
    "market",
    "n_assets",
    "episode_length",
    "warmup",
    "levels",
    "order_types",
    "initial_cash",
    "commission_bps",
    "sell_tax_bps",
    "slippage_bps",
    "settlement_days",
    "price_unit",
    "corporate_actions",
    "random_start",
    "mu",
    "sigma",
    "jump_intensity",
    "jump_std",
    "p0",
    "seed",
}
_ACTION_KEYS = {"day", "symbol", "kind", "amount"}
_SEED_STRIDE = 1_000_003
_ASSET_FEATURES = ("ret_1", "ret_5", "sma_gap", "vol_20", "weight", "sellable", "limit_state")
_BOUNDS = ((-0.3, 0.3), (-0.6, 0.6), (-0.6, 0.6), (0.0, 0.3), (0.0, 2.0), (0.0, 1.0), (-1.0, 1.0))
_SMA = 20
_MAX_ACTIONS = 4096
_EPS = 1e-9
Policy = Callable[..., Action]


class VNTradingEnv(Env):
    """Long-only daily trading of Vietnamese stocks (see the module docstring)."""

    id: ClassVar[str] = "vietquant/VNTrading-v0"

    def __init__(
        self,
        data: MarketData | None = None,
        symbols: Sequence[str] | None = None,
        *,
        market: str = "vn.hose",
        n_assets: int | None = None,
        episode_length: int | None = None,
        warmup: int = 25,
        levels: int = 3,
        order_types: Sequence[str] | None = None,
        initial_cash: float = 1e9,
        commission_bps: float | None = None,
        sell_tax_bps: float | None = None,
        slippage_bps: float = 0.0,
        settlement_days: int | None = None,
        price_unit: str = "vnd",
        corporate_actions: Sequence[Mapping[str, Any]] = (),
        random_start: bool = False,
        mu: float = 0.10,
        sigma: float = 0.35,
        jump_intensity: float = 4.0,
        jump_std: float = 0.06,
        p0: float = 30_000.0,
        seed: int = 0,
    ) -> None:
        if not isinstance(market, str):
            raise ValueError("market must be a venue id such as 'vn.hose'")
        try:
            self.rules = get_market(market)
        except ValueError as error:
            raise ValueError(f"market: {error}") from None
        if not market.startswith("vn.") or market == "vn.vn30f":
            raise ValueError("market must be a Vietnamese stock venue: vn.hose, vn.hnx or vn.upcom")
        self.market = market
        self.lot = int(self.rules.lot_size)
        fees = self.rules.fees
        self.commission_bps = (
            float(fees.commission_bps)
            if commission_bps is None
            else check_number(commission_bps, "commission_bps", 0.0, 1000.0)
        )
        self.sell_tax_bps = (
            float(fees.sell_tax_bps)
            if sell_tax_bps is None
            else check_number(sell_tax_bps, "sell_tax_bps", 0.0, 1000.0)
        )
        self.min_commission = float(fees.min_commission)
        self.slippage_bps = check_number(slippage_bps, "slippage_bps", 0.0, 1000.0)
        self.settlement_days = (
            self.rules.settlement_days
            if settlement_days is None
            else check_int(settlement_days, "settlement_days", 0, 10)
        )
        self.initial_cash = check_number(initial_cash, "initial_cash", 1e3, 1e15)
        self.warmup = check_int(warmup, "warmup", _SMA + 1, 100_000)
        self.levels = check_int(levels, "levels", 2, 10)
        if price_unit not in ("vnd", "thousand_vnd"):
            raise ValueError("price_unit must be 'vnd' or 'thousand_vnd'")
        self.price_scale = 1000.0 if price_unit == "thousand_vnd" else 1.0
        self.random_start = check_flag(random_start, "random_start")
        self.mu = check_number(mu, "mu", -1.0, 2.0)
        self.sigma = check_number(sigma, "sigma", 1e-4, 3.0)
        self.jump_intensity = check_number(jump_intensity, "jump_intensity", 0.0, 200.0)
        self.jump_std = check_number(jump_std, "jump_std", 0.0, 1.0)
        self.p0 = check_number(p0, "p0", 100.0, 1e7)
        self.seed = check_int(seed, "seed", 0, 2**63 - 1)
        self._series: tuple[list[list[float]], list[list[float]]] | None = None
        self._ts: list[int] = []
        if data is not None:
            if n_assets is not None:
                raise ValueError("n_assets applies to synthetic data only; pass symbols instead")
            self.symbols, self._series, self._ts = self._load(data, symbols)
        else:
            if symbols is not None:
                raise ValueError("symbols needs data")
            count = check_int(1 if n_assets is None else n_assets, "n_assets", 1, 10)
            self.symbols = tuple(f"SYN{i}" for i in range(count))
        self.k = len(self.symbols)
        if self.levels**self.k > _MAX_ACTIONS:
            raise ValueError(f"levels ** n_assets must be at most {_MAX_ACTIONS}")
        self.order_types = self._order_types(order_types)
        if episode_length is None and data is None:
            episode_length = 250
        if episode_length is not None:
            episode_length = check_int(episode_length, "episode_length", 5, 1_000_000)
        self.episode_length = episode_length
        self._lo = self.warmup
        self._first = self.warmup
        self._hi = 0
        if self._series is not None:
            self._hi = len(self._series[0][0]) - 1
            available = self._hi - self._lo
            if available < 5 or (episode_length is not None and episode_length > available):
                raise ValueError("data is too short for warmup and episode_length")
        self.corporate_actions = self._parse_actions(corporate_actions)
        if self._series is not None:
            self._open, self._close = self._series
            self._derive()  # fixed bars: limits and features are causal, computed once
        self._combos = self.levels**self.k
        self.action_space = Discrete(1 + len(self.order_types) * self._combos)
        self.action_names = ("hold", *self._names())
        names: list[str] = []
        for symbol in self.symbols:
            names.extend(f"{symbol}:{f}" for f in _ASSET_FEATURES)
        self.observation_names = (*names, "cash_fraction", "time_remaining")
        low = [b[0] for _ in self.symbols for b in _BOUNDS] + [0.0, 0.0]
        high = [b[1] for _ in self.symbols for b in _BOUNDS] + [1.0, 1.0]
        self.observation_space = Box(tuple(low), tuple(high))
        self._base_seed = self.seed
        self._episode = 0
        self._active = False

    # ---- construction ---------------------------------------------------------------
    def _load(
        self, data: MarketData, symbols: Sequence[str] | None
    ) -> tuple[tuple[str, ...], tuple[list[list[float]], list[list[float]]], list[int]]:
        names = tuple(symbols) if symbols is not None else data.symbols
        if not 1 <= len(names) <= 10 or len(set(names)) != len(names):
            raise ValueError("symbols must be 1-10 distinct symbols present in the data")
        if any(s not in data.symbols for s in names):
            raise ValueError("symbols must be 1-10 distinct symbols present in the data")
        stamps = None
        for s in names:
            ts, _ = data.series(s, "close")
            stamps = set(ts) if stamps is None else stamps & set(ts)
        common = sorted(stamps or ())
        opens: list[list[float]] = []
        closes: list[list[float]] = []
        for s in names:
            for field, out in (("open", opens), ("close", closes)):
                ts, values = data.series(s, field)
                by_ts = dict(zip(ts, values, strict=True))
                out.append([float(by_ts[t]) * self.price_scale for t in common])
        return names, (opens, closes), common

    def _order_types(self, requested: Sequence[str] | None) -> tuple[str, ...]:
        supported = tuple(o for o in ("ATO", "ATC") if o in self.rules.order_types)
        if requested is None:
            return supported or ("ATO", "ATC")
        if isinstance(requested, (str, bytes)) or not requested:
            raise ValueError("order_types must be a non-empty list of 'ATO' / 'ATC'")
        chosen = tuple(str(o).upper() for o in requested)
        if len(set(chosen)) != len(chosen) or any(o not in ("ATO", "ATC") for o in chosen):
            raise ValueError("order_types must be distinct values from 'ATO', 'ATC'")
        if supported and any(o not in supported for o in chosen):
            raise ValueError(f"order_types: {self.market} supports {list(supported)}")
        return chosen

    def _parse_actions(
        self, events: Sequence[Mapping[str, Any]]
    ) -> list[tuple[int, int, str, float]]:
        if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
            raise ValueError("corporate_actions must be a list of mappings")
        parsed = []
        for event in events:
            event = check_keys(event, _ACTION_KEYS, "corporate_actions entry")
            if set(event) != _ACTION_KEYS:
                raise ValueError("corporate_actions entries need day, symbol, kind and amount")
            if event["symbol"] not in self.symbols:
                raise ValueError(f"corporate_actions symbol {event['symbol']!r} is not traded")
            if event["kind"] not in ("cash", "stock"):
                raise ValueError("corporate_actions kind must be 'cash' or 'stock'")
            day = check_int(event["day"], "corporate_actions day", self.warmup + 1, 1_000_000)
            high = 1e6 if event["kind"] == "cash" else 10.0
            amount = check_number(event["amount"], "corporate_actions amount", 1e-9, high)
            parsed.append((day, self.symbols.index(event["symbol"]), event["kind"], amount))
        return sorted(parsed)

    def _names(self) -> list[str]:
        out = []
        for order in self.order_types:
            for code in range(self._combos):
                digits = self._digits(code)
                shown = "/".join(f"{d / (self.levels - 1):g}" for d in digits)
                out.append(f"{order}:{shown}")
        return out

    def _digits(self, code: int) -> tuple[int, ...]:
        digits = []
        for _ in range(self.k):
            code, digit = divmod(code, self.levels)
            digits.append(digit)
        return tuple(digits)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> VNTradingEnv:
        """Build from a JSON-ready mapping.

        Keys (all optional): ``data`` (lab data config, for example
        ``{"csv": "examples/lab/vn_hose_bars.csv"}``; default synthetic), ``symbols``,
        ``market`` (``"vn.hose"``, ``"vn.hnx"``, ``"vn.upcom"``), ``n_assets`` (synthetic),
        ``episode_length``, ``warmup``, ``levels``, ``order_types`` (subset of ``["ATO",
        "ATC"]``), ``initial_cash``, ``commission_bps``, ``sell_tax_bps``, ``slippage_bps``,
        ``settlement_days``, ``price_unit``, ``corporate_actions``, ``random_start``, synthetic
        ``mu``, ``sigma``, ``jump_intensity``, ``jump_std``, ``p0`` and ``seed``.
        """
        config = check_keys(config, _CONFIG_KEYS)
        kwargs = {k: v for k, v in config.items() if k not in ("data", "symbols")}
        symbols = config.get("symbols")
        if symbols is not None and (
            isinstance(symbols, (str, bytes))
            or not isinstance(symbols, Sequence)
            or not all(isinstance(s, str) for s in symbols)
        ):
            raise ValueError("symbols must be a list of strings")
        data = None
        if config.get("data") is not None:
            data = load_market(config["data"], list(symbols or ["VN0"]))
        return cls(data, symbols, **kwargs)

    # ---- price helpers --------------------------------------------------------------
    def _limits(self, reference: float) -> tuple[float, float]:
        limits = self.rules.limits(Decimal(repr(reference)))
        return (-math.inf, math.inf) if limits is None else (float(limits[0]), float(limits[1]))

    def _snap(self, price: float) -> float:
        return float(self.rules.ticks.round(Decimal(repr(price))))

    def _reference(self, k: int, day: int, previous_close: float) -> float:
        """Reference price of ``day``: the previous close less any ex-dividend adjustment."""
        ref = previous_close
        for d, asset, kind, amount in self.corporate_actions:
            if d == day and asset == k:
                ref = ref - amount if kind == "cash" else ref / (1.0 + amount)
        return ref

    def _generate(
        self, rng: random.Random, n_bars: int
    ) -> tuple[list[list[float]], list[list[float]]]:
        from vietquant.synth import gbm_paths, merton_paths

        dt = 1.0 / (2.0 * 252.0)
        opens: list[list[float]] = []
        closes: list[list[float]] = []
        for k in range(self.k):
            if self.jump_intensity > 0.0:
                path = merton_paths(
                    1.0, self.mu, self.sigma, self.jump_intensity, 0.0, self.jump_std, dt,
                    2 * n_bars, 1, rng,
                )[0]  # fmt: skip
            else:
                path = gbm_paths(1.0, self.mu, self.sigma, dt, 2 * n_bars, 1, rng)[0]
            previous = self._snap(self.p0 * rng.uniform(0.6, 1.6))
            o, c = [], []
            for d in range(n_bars):
                ref = self._snap(self._reference(k, d, previous))
                floor, ceiling = self._limits(ref)
                open_ = min(max(self._snap(ref * path[2 * d + 1] / path[2 * d]), floor), ceiling)
                close = min(max(self._snap(ref * path[2 * d + 2] / path[2 * d]), floor), ceiling)
                o.append(open_)
                c.append(close)
                previous = close
            opens.append(o)
            closes.append(c)
        return opens, closes

    # ---- accessors ------------------------------------------------------------------
    @property
    def steps_taken(self) -> int:
        """Decisions made in the current episode."""
        return self._t - self._first

    @property
    def uses_fixed_data(self) -> bool:
        """True when built from ``data`` (fixed bars); False for per-episode synthetic paths."""
        return self._series is not None

    @property
    def bar_times(self) -> tuple[int, ...]:
        """Timestamps (ns, UTC) of the bars every symbol shares (empty for synthetic paths)."""
        return tuple(self._ts)

    def split(self, *, start: str | None = None, end: str | None = None) -> VNTradingEnv:
        """A sibling env whose *decision* bars lie in ``[start, end]`` (ISO, inclusive).

        Bars before ``start`` stay available as causal history (limits and features are
        computed once over the prefix, so the features at the first decision equal the
        full-series ones).  Bars after ``end`` are never used: the last decision is the bar
        before ``end``'s last bar, whose open/close is the final fill.  Needs fixed data and
        at least ``episode_length`` decisions (5 in any case).  ``corporate_actions`` keep
        their absolute bar indices.
        """
        if self._series is None:
            raise ValueError(
                "split needs data: synthetic paths are redrawn per episode seed, "
                "so use disjoint seeds for train and test"
            )
        start_ns, end_ns = parse_time(start, "start"), parse_time(end, "end")
        lo = self._lo if start_ns is None else max(self._lo, bisect.bisect_left(self._ts, start_ns))
        hi = (
            self._hi if end_ns is None else min(self._hi, bisect.bisect_right(self._ts, end_ns) - 1)
        )
        window = hi - lo
        if window < 5 or (self.episode_length is not None and self.episode_length > window):
            raise ValueError("start/end leave too few decision bars for warmup and episode_length")
        child = copy.copy(self)
        child._lo, child._hi = lo, hi
        child._ts = self._ts[: hi + 1]
        child._series = (
            [o[: hi + 1] for o in self._series[0]],
            [c[: hi + 1] for c in self._series[1]],
        )
        child._open, child._close = child._series
        child._derive()
        child._active = False
        return child

    def price_history(self, asset: int, n: int) -> tuple[float, ...]:
        """Up to ``n`` closes of ``asset`` ending at the current decision bar (causal)."""
        self._require_active()
        return tuple(self._close[asset][max(0, self._t - n + 1) : self._t + 1])

    def holdings(self) -> tuple[int, ...]:
        """Shares held per asset."""
        return tuple(sum(q for q, _ in lots) for lots in self._lots)

    def sellable(self, asset: int, order: str, day: int | None = None) -> int:
        """Shares of ``asset`` sellable in ``order`` ('ATO' or 'ATC') on ``day`` (default: next)."""
        # no active-episode check: info and the terminal observation call it after the last step
        day = self._t + 1 if day is None else day
        extra = 1 if order == "ATO" else 0  # shares arrive in the afternoon of T+n
        return sum(q for q, b in self._lots[asset] if b + self.settlement_days + extra <= day)

    def action_for(self, levels: Sequence[int], order: str = "ATC") -> int:
        """The action index for per-asset ``levels`` (0 .. levels-1) and an order type."""
        if len(levels) != self.k or any(not 0 <= v < self.levels for v in levels):
            raise ValueError(f"levels must be {self.k} integers in [0, {self.levels - 1}]")
        if order not in self.order_types:
            raise ValueError(f"order must be one of {list(self.order_types)}")
        code = sum(v * self.levels**i for i, v in enumerate(levels))
        return 1 + self.order_types.index(order) * self._combos + code

    def _require_active(self) -> None:
        if not self._active:
            raise RuntimeError("call reset() before use")

    def _decode(self, action: Action) -> tuple[str, tuple[int, ...]] | None:
        if isinstance(action, bool) or not isinstance(action, int):
            raise ValueError("action must be an int")
        if not 0 <= action < self.action_space.n:  # type: ignore[union-attr]
            raise ValueError(f"action must be in [0, {self.action_space.n - 1}]")  # type: ignore[union-attr]
        if action == 0:
            return None
        order, code = divmod(action - 1, self._combos)
        return self.order_types[order], self._digits(code)

    # ---- dynamics -------------------------------------------------------------------
    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        if seed is not None:
            self._base_seed = check_int(seed, "seed", -(2**63), 2**63 - 1)
            self._episode = 0
        rng = random.Random(self._base_seed * _SEED_STRIDE + self._episode)
        self._episode += 1
        if self._series is None:
            assert self.episode_length is not None
            n_bars = self.warmup + self.episode_length + 1
            self._open, self._close = self._generate(rng, n_bars)
            self._derive()
            self._first, self._last = self.warmup, n_bars - 1
        else:
            if self.episode_length is None:
                self._first, self._last = self._lo, self._hi
            else:
                high = self._hi - self.episode_length
                self._first = rng.randrange(self._lo, high + 1) if self.random_start else self._lo
                self._last = self._first + self.episode_length
        self._t = self._first
        self._cash = self.initial_cash
        self._lots: list[list[list[int]]] = [[] for _ in range(self.k)]
        self._cum = {"buy": 0.0, "sell": 0.0, "commission": 0.0, "tax": 0.0, "dividends": 0.0}
        self._equity = self.initial_cash
        self._active = True
        self._update_mask()
        return self._observe(), self._info()

    def _derive(self) -> None:
        """Band limits and features of ``self._open`` / ``self._close`` (causal per bar)."""
        n_bars = len(self._close[0])
        self._n = n_bars
        self._ceiling, self._floor = [], []
        for k in range(self.k):
            ceil_k, floor_k = [math.inf], [-math.inf]
            for d in range(1, n_bars):
                floor, ceiling = self._limits(self._reference(k, d, self._close[k][d - 1]))
                ceil_k.append(ceiling)
                floor_k.append(floor)
            self._ceiling.append(ceil_k)
            self._floor.append(floor_k)
        self._prepare_features()

    def _prepare_features(self) -> None:
        self._feat: list[list[tuple[float, ...]]] = []
        for k in range(self.k):
            close = self._close[k]
            rows: list[tuple[float, ...]] = []
            logs = [0.0] + [math.log(b / a) for a, b in zip(close, close[1:], strict=False)]
            for t in range(len(close)):
                if t < _SMA:
                    rows.append((0.0, 0.0, 0.0, 0.0, 0.0))
                    continue
                window = close[t - _SMA + 1 : t + 1]
                recent = logs[t - _SMA + 1 : t + 1]
                mean = sum(recent) / _SMA
                vol = math.sqrt(sum((x - mean) ** 2 for x in recent) / (_SMA - 1))
                limit = 0.0
                if close[t] >= self._ceiling[k][t] - _EPS:
                    limit = 1.0
                elif close[t] <= self._floor[k][t] + _EPS:
                    limit = -1.0
                rows.append(
                    (
                        close[t] / close[t - 1] - 1.0,
                        close[t] / close[t - 5] - 1.0,
                        close[t] / (sum(window) / _SMA) - 1.0,
                        vol,
                        limit,
                    )
                )
            self._feat.append(rows)

    def _value(self, t: int) -> float:
        return sum(sum(q for q, _ in lots) * self._close[k][t] for k, lots in enumerate(self._lots))

    def _observe(self) -> Observation:
        t = self._t
        equity = self._equity
        values: list[float] = []
        held = self.holdings()
        for k in range(self.k):
            ret1, ret5, gap, vol, limit = self._feat[k][t]
            weight = held[k] * self._close[k][t] / equity
            free = self.sellable(k, "ATC") / held[k] if held[k] else 1.0
            row = (ret1, ret5, gap, vol, weight, free, limit)
            values.extend(min(max(v, lo), hi) for v, (lo, hi) in zip(row, _BOUNDS, strict=True))
        values.append(min(max(self._cash / equity, 0.0), 1.0))
        values.append((self._last - t) / (self._last - self._first))
        return tuple(float(v) for v in values)

    def _info(self, **extra: Any) -> Info:
        t = self._t
        close_value = self._value(t)
        net = self._cash + sum(
            sum(q for q, _ in lots)
            * self._close[k][t]
            * (1.0 - (self.commission_bps + self.sell_tax_bps) / 1e4)
            for k, lots in enumerate(self._lots)
        )
        info: Info = {
            "bar": t,
            "equity": float(self._equity),
            "cash": float(self._cash),
            "position_value": float(close_value),
            "net_liquidation_equity": float(net),
            "order": "",
            "commission": 0.0,
            "tax": 0.0,
            "dividends": 0.0,
            "traded_value": 0.0,
            "rejected_locked_buy": 0,
            "rejected_locked_sell": 0,
            "rejected_unsettled": 0,
            "cash_limited": 0,
            "cum_buy_value": float(self._cum["buy"]),
            "cum_sell_value": float(self._cum["sell"]),
            "cum_commission": float(self._cum["commission"]),
            "cum_tax": float(self._cum["tax"]),
            "cum_dividends": float(self._cum["dividends"]),
        }
        held = self.holdings()
        for k, symbol in enumerate(self.symbols):
            info[f"shares_{symbol}"] = held[k]
            info[f"price_{symbol}"] = float(self._close[k][t])
            info[f"sellable_{symbol}"] = self.sellable(k, "ATC")
        info.update(extra)
        return info

    def _target_shares(self, k: int, level: int) -> int:
        weight = level / (self.levels - 1) / self.k
        lots = math.floor(weight * self._equity / self._close[k][self._t] / self.lot + 1e-9)
        return lots * self.lot

    def _plan(self, order: str, digits: tuple[int, ...]) -> list[tuple[int, int]]:
        """``(asset, signed share change)`` for the decision at the current bar."""
        held = self.holdings()
        return [
            (k, self._target_shares(k, digits[k]) - held[k])
            for k in range(self.k)
            if self._target_shares(k, digits[k]) != held[k]
        ]

    def _update_mask(self) -> None:
        mask = [True]
        for order in self.order_types:
            for code in range(self._combos):
                plan = self._plan(order, self._digits(code))
                mask.append(all(d >= 0 or -d <= self.sellable(k, order) for k, d in plan))
        self._mask = tuple(mask)

    def action_mask(self) -> tuple[bool, ...] | None:
        self._require_active()
        return self._mask

    def _take(self, k: int, order: str, quantity: int, day: int) -> None:
        """Remove ``quantity`` sellable shares of ``k`` (oldest lots first)."""
        extra = 1 if order == "ATO" else 0
        remaining = quantity
        for lot in sorted(self._lots[k], key=lambda x: x[1]):
            if remaining <= 0:
                break
            if lot[1] + self.settlement_days + extra <= day:
                used = min(lot[0], remaining)
                lot[0] -= used
                remaining -= used
        self._lots[k] = [lot for lot in self._lots[k] if lot[0] > 0]

    def _entitlements(self, day: int) -> float:
        """Apply the corporate actions of ``day`` to the holders of the previous close."""
        dividends = 0.0
        for d, k, kind, amount in self.corporate_actions:
            if d != day or not self._lots[k]:
                continue
            held = sum(q for q, _ in self._lots[k])
            if kind == "cash":
                dividends += held * amount
            else:
                bonus = int(held * amount)
                if bonus:
                    self._lots[k].append([bonus, -(10**9)])
        self._cash += dividends
        self._cum["dividends"] += dividends
        return dividends

    def step(self, action: Action) -> StepResult:
        self._require_active()
        decoded = self._decode(action)
        t = self._t
        day = t + 1
        equity_before = self._equity
        dividends = self._entitlements(day)
        commission = tax = traded = 0.0
        locked_buy = locked_sell = unsettled = limited = 0
        order = ""
        if decoded is not None:
            order, digits = decoded
            plan = self._plan(order, digits)  # sized on decision-time data
            slip = self.slippage_bps / 1e4
            for k, change in sorted(plan, key=lambda x: x[1]):  # sells first
                raw = self._open[k][day] if order == "ATO" else self._close[k][day]
                if change < 0:
                    want = min(-change, int(self.rules.max_order_quantity or 10**12))
                    quantity = min(want, self.sellable(k, order, day))
                    unsettled += -change - quantity
                    if raw <= self._floor[k][day] + _EPS:
                        locked_sell += quantity
                        continue
                    if quantity <= 0:
                        continue
                    price = raw * (1.0 - slip)
                    value = quantity * price
                    fee = max(value * self.commission_bps / 1e4, self.min_commission)
                    duty = value * self.sell_tax_bps / 1e4
                    self._take(k, order, quantity, day)
                    self._cash += value - fee - duty
                    self._cum["sell"] += value
                    commission += fee
                    tax += duty
                    traded += value
                else:
                    want_lots = (
                        int(min(change, self.rules.max_order_quantity or 10**12)) // self.lot
                    )
                    if raw >= self._ceiling[k][day] - _EPS:
                        locked_buy += want_lots * self.lot
                        continue
                    price = raw * (1.0 + slip)
                    lots = want_lots
                    value = fee = 0.0
                    while lots > 0:
                        value = lots * self.lot * price
                        fee = max(value * self.commission_bps / 1e4, self.min_commission)
                        if value + fee <= self._cash + 1e-9:
                            break
                        lots -= 1
                    if lots < want_lots:
                        limited += 1
                    if lots <= 0:
                        continue
                    self._cash -= value + fee
                    self._lots[k].append([lots * self.lot, day])
                    self._cum["buy"] += value
                    commission += fee
                    traded += value
        self._cum["commission"] += commission
        self._cum["tax"] += tax
        self._t = day
        self._equity = self._cash + self._value(day)
        reward = (self._equity - equity_before) / self.initial_cash
        done = day >= self._last
        if done:
            self._active = False
        else:
            self._update_mask()
        info = self._info(
            order=order,
            commission=float(commission),
            tax=float(tax),
            dividends=float(dividends),
            traded_value=float(traded),
            rejected_locked_buy=locked_buy,
            rejected_locked_sell=locked_sell,
            rejected_unsettled=unsettled,
            cash_limited=limited,
        )
        return self._observe(), float(reward), done, False, info


# ------------------------------------------------------------------ baseline policies


def baseline_policies(env: VNTradingEnv, *, sma: int = _SMA, period: int = 21) -> dict[str, Policy]:
    """Reference policies ``policy(observation, info=None) -> action`` for ``env``.

    * ``cash`` – never trade.
    * ``buy_and_hold`` – buy every asset's full 1/K share at the next ATO (ATC if the venue
      has no ATO) while nothing is held, then hold; a fill rejected at a locked ceiling is
      retried the next day.
    * ``sma_trend`` – at the ATC, long (full level) while the close is above its ``sma``-bar
      mean and in cash below it; sells that the mask forbids (unsettled shares) wait.
    * ``equal_weight_monthly`` – every ``period`` decisions re-target every asset to an equal
      share at the ATC (when the mask allows it), otherwise hold.
    """
    if not isinstance(env, VNTradingEnv):
        raise ValueError("baseline_policies needs a VNTradingEnv")
    if not 2 <= sma <= 500 or sma > env.warmup or period < 1:
        raise ValueError("need 2 <= sma <= warmup and period >= 1")
    top = env.levels - 1
    first = "ATO" if "ATO" in env.order_types else env.order_types[0]
    close_order = "ATC" if "ATC" in env.order_types else env.order_types[0]

    def allowed(action: int) -> int:
        mask = env.action_mask()
        return action if mask is None or mask[action] else 0

    def cash(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Action:
        return 0

    def buy_and_hold(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Action:
        if any(h > 0 for h in env.holdings()):
            return 0
        return env.action_for([top] * env.k, first)

    def sma_trend(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Action:
        held = env.holdings()
        levels = []
        for k in range(env.k):
            prices = env.price_history(k, sma)
            long = len(prices) == sma and prices[-1] > sum(prices) / sma
            levels.append(top if long else 0)
        current = [top if held[k] > 0 else 0 for k in range(env.k)]
        if levels == current:
            return 0
        return allowed(env.action_for(levels, close_order))

    def equal_weight_monthly(
        observation: Sequence[float], info: Mapping[str, Any] | None = None
    ) -> Action:
        if env.steps_taken % period:
            return 0
        return allowed(env.action_for([top] * env.k, close_order))

    return {
        "cash": cash,
        "buy_and_hold": buy_and_hold,
        "sma_trend": sma_trend,
        "equal_weight_monthly": equal_weight_monthly,
    }
