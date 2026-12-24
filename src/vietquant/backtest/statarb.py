"""Statistical-arbitrage engine strategies: ``stat_arb_pca`` and ``pairs_trading``.

Both are bar strategies over a fixed universe of synchronous bars (forward-fill gaps before the
run).  They keep their own streaming state, so a bar costs the same however long the run is, and
they run unchanged in the runtime as ``bar:stat_arb_pca`` and ``bar:pairs_trading``.  All
statistics come from :mod:`vietquant.portfolio.statarb` (see there for the maths and the
sources); this module only turns them into orders.

* ``stat_arb_pca``: Avellaneda and Lee, "Statistical arbitrage in the US equities market",
  *Quantitative Finance* 10(7), 2010.  Residuals of every stock against PCA eigenportfolios (or
  ETF factors given as ``factor_symbols``) with out-of-sample loadings, an OU fit per residual,
  s-score entry and exit thresholds (open at ``|s| > 1.25``, close shorts below ``0.75`` and
  longs above ``-0.5``), the ``kappa > 8.4`` speed filter, a cost filter, hedged
  dollar-neutral weights.
* ``pairs_trading``: Gatev, Goetzmann and Rouwenhorst, "Pairs trading: performance of a
  relative-value arbitrage rule", *Review of Financial Studies* 19(3), 2006.  A formation window
  selects pairs (``ssd`` distance or Engle-Granger cointegration under a Benjamini-Hochberg
  guard), the next ``trading`` bars trade them with z-score bands or Bertram / Leung-Li optimal
  bands, a static or Kalman hedge ratio, a divergence stop and a maximum holding time; the
  pairs are then reselected.

``cost_bps`` only feeds the entry filters and the optimal bands; the fees and slippage you pay
come from the run's ``BacktestConfig``.  Orders are equity fractions and fill at the open of the
next bar, as for every strategy of the engine; positions that need shorting need
``allow_short`` and a venue where the short leg exists.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.backtest.strategy import Context, Strategy
from vietquant.portfolio.statarb import (
    OnlineHedge,
    Pair,
    PairBands,
    StatArbModel,
    formation_hedge,
    pair_bands,
    pair_position,
    select_pairs,
)
from vietquant.stats.meanreversion import SScoreRules

__all__ = ["PairsTrading", "StatArbPCA"]


def _int(value: object, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _num(value: object, name: str, *, minimum: float = 0.0, strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (strict and value == minimum):
        relation = ">" if strict else ">="
        raise ValueError(f"{name} must be {relation} {minimum:g}")
    return float(value)


def _symbols(ctx: Context, wanted: Sequence[str] | None) -> tuple[str, ...]:
    if wanted is None:
        return tuple(ctx.symbols)
    missing = [s for s in wanted if s not in ctx.symbols]
    if missing:
        raise ValueError(f"symbols not in the data: {missing}")
    return tuple(wanted)


def _send(ctx: Context, sent: dict[str, float], target: Mapping[str, float], band: float) -> None:
    """Move to ``target`` (equity fractions): closes always trade, other changes only when they
    exceed ``band``.  ``sent`` is the book as last ordered."""
    for symbol in sorted(set(sent) | set(target)):
        weight, old = target.get(symbol, 0.0), sent.get(symbol, 0.0)
        if weight == old or (weight != 0.0 and abs(weight - old) < band):
            continue
        ctx.order_target_percent(symbol, weight)
        if weight == 0.0:
            del sent[symbol]
        else:
            sent[symbol] = weight


class StatArbPCA(Strategy):
    """Avellaneda-Lee residual reversion, dollar neutral (see the module docstring).

    Parameters: ``n_factors`` PCA factors (default 3) or ``factor_symbols`` (ETF factors in the
    universe; give one of the two); ``window`` bars for the loadings, re-estimated every
    ``refit_every``; ``lookback`` bars for the OU fit of the cumulative residual;
    ``buy_open``, ``sell_open``, ``close_short``, ``close_long`` the s-score rules;
    ``kappa_min`` (annualised with ``periods_per_year``) the speed filter; ``cost_bps`` and
    ``min_edge`` the cost filter (see :class:`~vietquant.portfolio.statarb.StatArbModel`);
    ``gross`` the residual exposure when every name is open; ``dollar_neutral``;
    ``trade_band`` the smallest change of a target weight that is traded (fraction of equity;
    closing a position always trades); ``symbols`` the universe (default all).  Trading starts
    after ``window + lookback`` bars.
    """

    name = "stat_arb_pca"

    def __init__(
        self,
        n_factors: int | None = None,
        factor_symbols: Sequence[str] | None = None,
        window: int = 252,
        refit_every: int = 5,
        lookback: int = 60,
        buy_open: float = 1.25,
        sell_open: float = 1.25,
        close_short: float = 0.75,
        close_long: float = 0.5,
        kappa_min: float = 8.4,
        periods_per_year: float = 252.0,
        cost_bps: float = 5.0,
        min_edge: float = 1.0,
        gross: float = 1.0,
        dollar_neutral: bool = True,
        trade_band: float = 0.002,
        symbols: Sequence[str] | None = None,
    ) -> None:
        if factor_symbols is not None and n_factors is not None:
            raise ValueError("give n_factors (PCA) or factor_symbols (ETF factors), not both")
        if factor_symbols is not None:
            factor_symbols = list(factor_symbols)
            if not factor_symbols or len(set(factor_symbols)) != len(factor_symbols):
                raise ValueError("factor_symbols must be distinct symbols")
        elif n_factors is None:
            n_factors = 3
        else:
            _int(n_factors, "n_factors")
        _int(window, "window")
        _int(refit_every, "refit_every")
        _int(lookback, "lookback", 8)
        for name, value in (("buy_open", buy_open), ("sell_open", sell_open)):
            _num(value, name, strict=True)
        _num(close_short, "close_short", minimum=-math.inf)
        _num(close_long, "close_long", minimum=-math.inf)
        _num(kappa_min, "kappa_min", strict=True)
        _num(periods_per_year, "periods_per_year", strict=True)
        _num(cost_bps, "cost_bps")
        _num(min_edge, "min_edge")
        _num(gross, "gross", strict=True)
        _num(trade_band, "trade_band")
        if not isinstance(dollar_neutral, bool):
            raise ValueError("dollar_neutral must be a boolean")
        super().__init__(
            n_factors=n_factors,
            factor_symbols=factor_symbols,
            window=window,
            refit_every=refit_every,
            lookback=lookback,
            buy_open=buy_open,
            sell_open=sell_open,
            close_short=close_short,
            close_long=close_long,
            kappa_min=kappa_min,
            periods_per_year=periods_per_year,
            cost_bps=cost_bps,
            min_edge=min_edge,
            gross=gross,
            dollar_neutral=dollar_neutral,
            trade_band=trade_band,
            symbols=None if symbols is None else list(symbols),
        )
        self._rules = SScoreRules(buy_open, sell_open, close_short, close_long)
        self._factors: list[str] | None = factor_symbols
        self._n_factors: int | None = n_factors
        self._wanted = None if symbols is None else tuple(symbols)
        self._sent: dict[str, float] = {}
        self._syms: tuple[str, ...] = ()
        self._prev: list[float] | None = None
        self._model: StatArbModel | None = None
        self.last_step = None

    def on_start(self, ctx: Context) -> None:
        p = self._params
        self._syms = _symbols(ctx, self._wanted)
        factors = self._factors
        columns = None
        if factors is not None:
            missing = [s for s in factors if s not in self._syms]
            if missing:
                raise ValueError(f"factor_symbols not in the universe: {missing}")
            columns = [self._syms.index(s) for s in factors]
        self._model = StatArbModel(
            len(self._syms),
            n_factors=self._n_factors,
            factor_columns=columns,
            window=p["window"],  # type: ignore[arg-type]
            refit_every=p["refit_every"],  # type: ignore[arg-type]
            lookback=p["lookback"],  # type: ignore[arg-type]
            rules=self._rules,
            kappa_min=p["kappa_min"],  # type: ignore[arg-type]
            periods_per_year=p["periods_per_year"],  # type: ignore[arg-type]
            cost_bps=p["cost_bps"],  # type: ignore[arg-type]
            min_edge=p["min_edge"],  # type: ignore[arg-type]
            gross=p["gross"],  # type: ignore[arg-type]
            dollar_neutral=p["dollar_neutral"],  # type: ignore[arg-type]
        )
        self._sent = {}
        self._prev = None
        self.last_step = None

    def on_bar(self, ctx: Context) -> None:
        prices = [ctx.price(s) for s in self._syms]
        if any(p is None for p in prices):
            return
        now = [float(p) for p in prices]  # type: ignore[arg-type]
        prev, self._prev = self._prev, now
        if prev is None:
            return
        step = self._model.update([a / b - 1.0 for a, b in zip(now, prev, strict=True)])  # type: ignore[union-attr]
        self.last_step = step
        if not step.ready:
            return
        target = {s: w for s, w in zip(self._syms, step.weights, strict=True) if w != 0.0}
        _send(ctx, self._sent, target, self._params["trade_band"])  # type: ignore[arg-type]


@dataclass(slots=True)
class _Active:
    """One selected pair while it trades."""

    pair: Pair
    bands: PairBands
    hedge: OnlineHedge | None
    position: int = 0
    beta: float = 0.0
    held: int = 0
    dead: str = ""


class PairsTrading(Strategy):
    """Formation / trading-window pairs trading (see the module docstring).

    Formation (``formation`` bars, then again every ``trading`` bars on the last ``formation``
    bars): :func:`~vietquant.portfolio.statarb.select_pairs` with ``method`` (``"coint"`` or
    ``"ssd"``), ``top`` pairs, the Benjamini-Hochberg level ``fdr`` (``None`` = no guard),
    ``groups`` (symbol -> sector), ``max_uses``, ``min_half_life`` / ``max_half_life``, ``lags``.
    All open pairs are closed when the pairs are reselected.

    Trading: ``bands`` ``"zscore"`` (open at ``|z| >= entry_z``, close at ``|z| <= exit_z``),
    ``"bertram"`` or ``"leung_li"`` (optimal levels from the formation OU fit, with ``cost_bps``
    per side and ``discount_rate`` per year for Leung-Li; a pair without a valid fit is not
    traded).  ``hedge`` ``"static"`` uses the formation hedge ratio and spread statistics;
    ``"kalman"`` a causal Kalman filter calibrated on the formation window (z-score bands
    only).  ``stop_z``: a pair whose ``|z|`` reaches it is closed and not traded again until the
    next formation (divergence stop); ``max_holding`` bars: a trade that lasts that long is
    closed the same way.  Each pair holds ``gross / top`` of equity: ``1 / (1 + |beta|)`` long
    in one leg and ``beta / (1 + |beta|)`` short in the other, with ``beta`` as at entry.
    ``trade_band`` as for ``stat_arb_pca``.  Needs ``allow_short``.

    Attributes after a run: ``formations`` (bar index, pairs selected), ``rejected`` (pairs
    dropped before trading, with the reason), ``stops`` and ``time_stops`` (counts).
    """

    name = "pairs_trading"

    def __init__(
        self,
        formation: int = 252,
        trading: int = 126,
        method: Literal["coint", "ssd"] = "coint",
        top: int = 5,
        fdr: float | None = 0.05,
        groups: Mapping[str, str] | None = None,
        max_uses: int = 1,
        min_half_life: float | None = None,
        max_half_life: float | None = None,
        lags: int | None = 1,
        bands: Literal["zscore", "bertram", "leung_li"] = "zscore",
        entry_z: float = 2.0,
        exit_z: float = 0.0,
        stop_z: float = 4.0,
        max_holding: int | None = 60,
        hedge: Literal["static", "kalman"] = "static",
        cost_bps: float = 5.0,
        discount_rate: float = 0.05,
        periods_per_year: float = 252.0,
        gross: float = 1.0,
        trade_band: float = 0.002,
        symbols: Sequence[str] | None = None,
    ) -> None:
        _int(formation, "formation", 30)
        _int(trading, "trading")
        if method not in ("coint", "ssd"):
            raise ValueError("method must be 'coint' or 'ssd'")
        _int(top, "top")
        _int(max_uses, "max_uses")
        if fdr is not None and not (isinstance(fdr, int | float) and 0.0 < fdr < 1.0):
            raise ValueError("fdr must be strictly between 0 and 1, or None")
        if groups is not None and not isinstance(groups, Mapping):
            raise ValueError("groups must map symbols to sector labels")
        for name, value in (("min_half_life", min_half_life), ("max_half_life", max_half_life)):
            if value is not None:
                _num(value, name, strict=True)
        if lags is not None:
            _int(lags, "lags", 0)
        if bands not in ("zscore", "bertram", "leung_li"):
            raise ValueError("bands must be 'zscore', 'bertram' or 'leung_li'")
        if hedge not in ("static", "kalman"):
            raise ValueError("hedge must be 'static' or 'kalman'")
        if hedge == "kalman" and bands != "zscore":
            raise ValueError("the kalman hedge supports z-score bands only")
        _num(entry_z, "entry_z", strict=True)
        _num(exit_z, "exit_z")
        if exit_z >= entry_z:
            raise ValueError("exit_z must be smaller than entry_z")
        _num(stop_z, "stop_z", strict=True)
        if stop_z <= entry_z:
            raise ValueError("stop_z must exceed entry_z")
        if max_holding is not None:
            _int(max_holding, "max_holding")
        _num(cost_bps, "cost_bps")
        if bands != "zscore" and cost_bps <= 0.0:
            raise ValueError(f"{bands} bands need cost_bps > 0")
        _num(discount_rate, "discount_rate", strict=bands == "leung_li")
        _num(periods_per_year, "periods_per_year", strict=True)
        _num(gross, "gross", strict=True)
        _num(trade_band, "trade_band")
        super().__init__(
            formation=formation,
            trading=trading,
            method=method,
            top=top,
            fdr=fdr,
            groups=None if groups is None else dict(groups),
            max_uses=max_uses,
            min_half_life=min_half_life,
            max_half_life=max_half_life,
            lags=lags,
            bands=bands,
            entry_z=entry_z,
            exit_z=exit_z,
            stop_z=stop_z,
            max_holding=max_holding,
            hedge=hedge,
            cost_bps=cost_bps,
            discount_rate=discount_rate,
            periods_per_year=periods_per_year,
            gross=gross,
            trade_band=trade_band,
            symbols=None if symbols is None else list(symbols),
        )
        self._wanted = None if symbols is None else tuple(symbols)
        self._reset()

    def _reset(self) -> None:
        self._syms: tuple[str, ...] = ()
        self._hist: dict[str, deque[float]] = {}
        self._seen = 0
        self._active: list[_Active] = []
        self._sent: dict[str, float] = {}
        self.formations: list[tuple[int, list[Pair]]] = []
        self.rejected: list[tuple[str, str, str]] = []
        self.stops = 0
        self.time_stops = 0

    def on_start(self, ctx: Context) -> None:
        self._reset()
        self._syms = _symbols(ctx, self._wanted)
        window = self._params["formation"]
        self._hist = {s: deque(maxlen=window) for s in self._syms}  # type: ignore[arg-type]

    def on_bar(self, ctx: Context) -> None:
        prices = [ctx.price(s) for s in self._syms]
        if any(p is None for p in prices):
            return
        for s, p in zip(self._syms, prices, strict=True):
            self._hist[s].append(float(p))  # type: ignore[arg-type]
        self._seen += 1
        p = self._params
        formation, trading = p["formation"], p["trading"]
        if self._seen < formation:  # type: ignore[operator]
            return
        if (self._seen - formation) % trading == 0:  # type: ignore[operator]
            self._reform()
            _send(ctx, self._sent, {}, 0.0)
            return
        for state in self._active:
            self._step(state)
        _send(ctx, self._sent, self._targets(), p["trade_band"])  # type: ignore[arg-type]

    # -- formation -------------------------------------------------------------------------

    def _reform(self) -> None:
        p = self._params
        prices = {s: list(h) for s, h in self._hist.items()}
        pairs = select_pairs(
            prices,
            method=p["method"],  # type: ignore[arg-type]
            top=p["top"],  # type: ignore[arg-type]
            fdr=p["fdr"],  # type: ignore[arg-type]
            groups=p["groups"],  # type: ignore[arg-type]
            max_uses=p["max_uses"],  # type: ignore[arg-type]
            min_half_life=p["min_half_life"],  # type: ignore[arg-type]
            max_half_life=p["max_half_life"],  # type: ignore[arg-type]
            lags=p["lags"],  # type: ignore[arg-type]
        )
        self.formations.append((self._seen, pairs))
        self._active = []
        rate = p["discount_rate"] / p["periods_per_year"]  # type: ignore[operator]
        for pair in pairs:
            try:
                cost = p["cost_bps"] * 1e-4 * (1.0 + pair.beta)  # type: ignore[operator]
                bands = pair_bands(
                    pair,
                    p["bands"],  # type: ignore[arg-type]
                    entry_z=p["entry_z"],  # type: ignore[arg-type]
                    exit_z=p["exit_z"],  # type: ignore[arg-type]
                    cost=cost,
                    rate=rate,
                )
                hedge = None
                if p["hedge"] == "kalman":
                    hedge = formation_hedge(
                        pair,
                        [math.log(v) for v in prices[pair.a]],
                        [math.log(v) for v in prices[pair.b]],
                    )
            except ValueError as error:
                self.rejected.append((pair.a, pair.b, str(error)))
                continue
            self._active.append(_Active(pair, bands, hedge))

    # -- trading ---------------------------------------------------------------------------

    def _step(self, state: _Active) -> None:
        p = self._params
        pair = state.pair
        ya, yb = math.log(self._hist[pair.a][-1]), math.log(self._hist[pair.b][-1])
        if state.hedge is None:
            z = (ya - pair.alpha - pair.beta * yb - pair.spread_mean) / pair.spread_std
            beta = pair.beta
        else:
            step = state.hedge.update(ya, yb)
            z, beta = step.z, step.beta
        if state.dead:
            return
        if state.position:
            state.held += 1
            stop = abs(z) >= p["stop_z"]  # type: ignore[operator]
            late = p["max_holding"] is not None and state.held >= p["max_holding"]  # type: ignore[operator]
            if stop or late:
                state.position, state.dead = 0, "stop" if stop else "time"
                self.stops += stop
                self.time_stops += not stop
                return
        new = pair_position(state.position, z, state.bands)
        if new and new != state.position and (abs(z) >= p["stop_z"] or beta <= 0.0):  # type: ignore[operator]
            new = 0
        if new != state.position:
            state.position = new
            state.held = 0
            if new:
                state.beta = beta

    def _targets(self) -> dict[str, float]:
        budget = self._params["gross"] / self._params["top"]  # type: ignore[operator]
        out: dict[str, float] = {}
        for state in self._active:
            if not state.position:
                continue
            leg = budget / (1.0 + state.beta)
            a, b = state.pair.a, state.pair.b
            out[a] = out.get(a, 0.0) + state.position * leg
            out[b] = out.get(b, 0.0) - state.position * leg * state.beta
        return {s: w for s, w in out.items() if abs(w) > 1e-15}
