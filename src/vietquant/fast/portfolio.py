"""Signal- and order-driven portfolio simulation for the vectorised engine.

:func:`from_signals` and :func:`from_orders` run ``P`` parameter sets over a
:class:`~vietquant.fast.panel.Panel` in one loop over time (numpy over the set and symbol
axes), with the event engine's timing and accounting plus what the target-weight
:func:`~vietquant.fast.engine.backtest` cannot express: entry/exit signals, long/short/both
directions, position accumulation, stop-loss / take-profit / trailing / time stops
(:class:`~vietquant.fast.stops.StopSpec`), a tradability mask (price-band locks), external
cash flows and per-trade records.

Timing.  Signals and orders are decided at the close of bar ``t``.  ``from_signals`` and
``from_orders(price="open")`` execute them at the open of bar ``t + 1`` at
``open * (1 +- slippage)`` (clamped into ``[low, high]``); ``price="close"`` or a price array
executes within bar ``t`` itself (a closing-auction style fill; an array is trusted to be
known by the decision time).  Fees are ``fees`` of traded notional plus ``sell_tax`` on sales.

Broadcasting.  Every parameter (``size``, ``fees``, ``slippage``, ``sell_tax``, signals, stop
distances, ``tradable``) is broadcast against ``(P, T, N)``: a scalar applies everywhere, a
1-D array of length ``P`` gives one value per parameter set, a 2-D array is ``(T, N)`` (or
``(1, N)`` for one value per symbol, ``(T, 1)`` per bar) and a 3-D array is ``(P, T, N)`` with
size-1 axes allowed.  ``P`` is the common leading size.

Not modelled (the event engine does): lot and tick rounding, participation caps, settlement.
Orders are fractional; a long position cannot exceed the cash it can pay for (the gross
exposure cap ``leverage`` times equity applies to order increases, computed on notional before
fees).  Everything is float64.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from vietquant import analytics
from vietquant.fast._np import np
from vietquant.fast.engine import FastResult
from vietquant.fast.panel import Panel, as_panel
from vietquant.fast.stops import OPEN, REASONS, SIGNAL, TIME, StopSpec, intrabar_exits
from vietquant.tables import Table

SIGNAL_SIZE_TYPES = ("percent", "value", "amount", "target_percent")
ORDER_SIZE_TYPES = (
    "amount",
    "value",
    "percent",
    "target_amount",
    "target_value",
    "target_percent",
)
_FREQ = {"D": 252, "W": 52, "M": 12, "Q": 4, "Y": 1, "A": 1}
_FALSE = np.zeros((1, 1), dtype=bool)


# --------------------------------------------------------------------------- broadcasting


def _grid(value: Any, name: str) -> Any:
    """``value`` as a float array with axes ``(P|1, T|1, N|1)``."""
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        return array.reshape(1, 1, 1)
    if array.ndim == 1:
        return array.reshape(-1, 1, 1)
    if array.ndim == 2:
        return array[None]
    if array.ndim == 3:
        return array
    raise ValueError(f"{name} must have at most 3 dimensions")


def _signal_grid(value: Any, name: str) -> Any:
    """Boolean signal as ``(P|1, T, N|1)``; 1-D means one symbol over time."""
    array = np.asarray(value)
    if array.dtype != bool:
        if not np.isin(array, (0, 1)).all():
            raise ValueError(f"{name} must be boolean (or 0/1)")
        array = array.astype(bool)
    if array.ndim == 1:
        return array.reshape(1, -1, 1)
    if array.ndim == 2:
        return array[None]
    if array.ndim == 3:
        return array
    raise ValueError(f"{name} must have 1 to 3 dimensions")


def _fit(arrays: dict[str, Any], t: int, n: int) -> int:
    """Check every array broadcasts to ``(P, T, N)``; returns the common ``P``."""
    p = 1
    for name, array in arrays.items():
        if array is None:
            continue
        if array.shape[1] not in (1, t) or array.shape[2] not in (1, n):
            raise ValueError(
                f"{name} has shape {array.shape}; it must broadcast to (P, {t}, {n}) "
                f"(use a 2-D (T, N) array, or (1, N) for one value per symbol)"
            )
        if array.shape[0] != 1:
            if p not in (1, array.shape[0]):
                raise ValueError(f"{name} has {array.shape[0]} parameter sets, expected {p}")
            p = array.shape[0]
    return p


def _at(array: Any, t: int) -> Any:
    """Bar ``t`` of a ``(P|1, T|1, N|1)`` array: ``(P|1, N|1)``."""
    return array[:, t if array.shape[1] > 1 else 0, :]


def _cut(array: Any, lo: int, hi: int) -> Any:
    return array if array is None or array.shape[0] == 1 else array[lo:hi]


def _periods(freq: str | int | None, panel: Panel) -> int:
    """Periods per year of ``freq``; ``None`` infers them from the panel's timestamps."""
    if freq is None:  # the warning names the caller of from_signals / from_orders
        return analytics.warn_annualization(panel._annualization(None), stacklevel=3)
    if isinstance(freq, bool):
        raise ValueError("freq must be a positive integer or one of " + ", ".join(_FREQ))
    if isinstance(freq, str):
        if freq.upper() in _FREQ:
            return _FREQ[freq.upper()]
    elif isinstance(freq, int | np.integer) and freq >= 1:
        return int(freq)
    raise ValueError("freq must be a positive integer or one of " + ", ".join(_FREQ))


def _tradable(value: Any) -> tuple[Any, Any]:
    """``(can_buy, can_sell)`` boolean grids from ``None``, one mask or a ``(buy, sell)`` pair."""
    if value is None:
        return None, None
    if isinstance(value, tuple) and len(value) == 2:
        buy, sell = value
    else:
        buy = sell = value
    return _signal_grid(buy, "tradable"), _signal_grid(sell, "tradable")


def _band_mask(panel: Panel, band: Any, tol: float) -> tuple[Any, Any]:
    """Float approximation of the locks from a fractional ``band`` (no tick grid, no dates)."""
    band_arr = np.asarray(band, dtype=np.float64)
    if not (np.isfinite(band_arr).all() and (band_arr > 0).all() and (band_arr < 1).all()):
        raise ValueError("band must lie strictly between 0 and 1")
    if band_arr.ndim > 1 or (band_arr.ndim == 1 and band_arr.shape[0] != panel.shape[1]):
        raise ValueError("band must be a scalar or one value per symbol")
    if not (np.isfinite(tol) and 0 <= tol < 0.5):
        raise ValueError("tol must lie in [0, 0.5)")
    low = panel.low if panel.low is not None else np.minimum(panel.open, panel.close)
    high = panel.high if panel.high is not None else np.maximum(panel.open, panel.close)
    previous = np.vstack([panel.close[:1], panel.close[:-1]])
    ceiling, floor = previous * (1 + band_arr), previous * (1 - band_arr)
    locked_up = low >= ceiling * (1 - tol)
    locked_down = high <= floor * (1 + tol)
    locked_up[0] = locked_down[0] = False
    return ~locked_up, ~locked_down


def limit_lock_mask(
    panel: Panel,
    rules: Any = None,
    *,
    band: Any = None,
    tol: float = 0.005,
    wide: Any = None,
) -> tuple[Any, Any]:
    """``(can_buy, can_sell)`` masks ``(T, N)`` from the venue's daily price limits.

    ``rules`` is a :class:`~vietquant.markets.base.MarketRules`, a
    :class:`~vietquant.markets.rulebook.Rulebook` (dated versions) or a mapping from symbol to
    either (symbols without an entry are never locked).  The computation is the bar engine's:
    bars are daily, stamped at the close, and dated in the rules' calendar time zone; the
    reference price of a trading day is the previous trading day's close; the ceiling is
    ``reference * (1 + band)`` rounded down and the floor ``reference * (1 - band)`` rounded up
    to the tick ladder (the wide band applies after the rules' ``wide_band_after_days`` missed
    trading days; ``wide`` is an optional boolean ``(T, N)`` mask forcing the wide band, for
    first listing days).  A bar is locked when ``open == high == low == close`` sits at or beyond
    the ceiling (no buys) or floor (no sells); bars on closed days never lock and do not move
    the reference.  On a date whose rule version is ``suspended`` (``vn.hnx`` from 2026-12-24, a
    mover's 24-25 December) neither side trades and the bar does not move the reference either,
    as in the bar engine.  ``band`` (a fraction) overrides the rules' band while keeping their
    ticks and calendar.

    Without ``rules``, ``band`` alone (a scalar or one value per symbol) gives a float
    approximation from the bars: a bar whose range lies within ``tol`` (relative) of ``previous
    close * (1 +- band)``.  Corporate-action rescales of the reference are not modelled."""
    if rules is None:
        if band is None:
            raise ValueError("give rules (exact limits) or band (an approximation)")
        return _band_mask(panel, band, tol)
    from decimal import Decimal

    from vietquant.core.domain import from_ns
    from vietquant.markets.base import MarketRules, PriceBand
    from vietquant.markets.rulebook import Rulebook

    t_len, n = panel.shape
    override = None
    if band is not None:
        text = str(band)
        if np.ndim(band) != 0:
            raise ValueError("with rules, band must be a scalar")
        override = PriceBand(Decimal(text))
    if wide is not None:
        wide = np.asarray(wide, dtype=bool)
        if wide.shape != panel.shape:
            raise ValueError("wide must have shape (T, N)")
    can_buy = np.ones(panel.shape, dtype=bool)
    can_sell = np.ones(panel.shape, dtype=bool)
    for j, symbol in enumerate(panel.symbols):
        source = rules.get(symbol) if isinstance(rules, Mapping) else rules
        if source is None:
            continue
        if isinstance(source, MarketRules):
            source = Rulebook.single(source)
        if not isinstance(source, Rulebook):
            raise TypeError("rules must be MarketRules, a Rulebook or a mapping of them")
        tz = source.latest.rules.calendar.tz
        date = reference = last_close = None
        current = source.latest.rules  # replaced on the first bar
        halted = False
        for t in range(t_len):
            today = from_ns(int(panel.ts_ns[t])).astimezone(tz).date()
            if today != date:
                previous, date = date, today
                version = source.at(today)
                current, halted = version.rules, version.suspended
                reference = last_close
                forced = bool(wide is not None and wide[t, j])
                missed_wide = False
                after = current.wide_band_after_days
                if (
                    current.wide_band is not None
                    and reference is not None
                    and after is not None
                    and previous is not None
                ):
                    if (today - previous).days - 1 >= after:
                        gap = current.calendar.trade_dates(
                            previous + timedelta(days=1), today - timedelta(days=1)
                        )
                        missed_wide = len(gap) >= after
                use_wide = (forced and current.wide_band is not None) or missed_wide
            if halted:  # a suspended version trades nothing and keeps the reference
                can_buy[t, j] = can_sell[t, j] = False
                continue
            if not current.calendar.is_trade_date(today):
                continue
            if reference is not None and (override is not None or current.band is not None):
                if override is not None:
                    floor, ceiling = override.limits(reference, current.ticks)
                else:
                    floor, ceiling = current.limits(reference, wide=use_wide)
                close = Decimal(repr(float(panel.close[t, j])))
                if panel.high is None:
                    flat = panel.open[t, j] == panel.close[t, j]
                else:
                    flat = panel.open[t, j] == panel.high[t, j] == panel.low[t, j]
                    flat = flat and panel.low[t, j] == panel.close[t, j]
                can_buy[t, j] = not (flat and close >= ceiling)
                can_sell[t, j] = not (flat and close <= floor)
            last_close = Decimal(repr(float(panel.close[t, j])))
    return can_buy, can_sell


# --------------------------------------------------------------------------- results


class TradeRecords:
    """Trade log of a run: one row per position episode (flat to flat, or to the last bar).

    Columns (numpy arrays, same length): ``set`` (parameter set), ``symbol`` (column index),
    ``direction`` (+1 long, -1 short), ``entry_idx``/``exit_idx`` (bar indices; for an open
    trade ``exit_idx`` is the last bar), ``size`` (shares entered in total), ``entry_price`` and
    ``exit_price`` (volume-weighted; an open trade's exit is the last close), ``pnl`` (cash
    profit after fees), ``ret`` (``pnl`` over the entry notional), ``fees`` and ``reason``
    (code into :data:`~vietquant.fast.stops.REASONS`)."""

    COLUMNS = (
        "set",
        "symbol",
        "direction",
        "entry_idx",
        "exit_idx",
        "size",
        "entry_price",
        "exit_price",
        "pnl",
        "ret",
        "fees",
        "reason",
    )

    def __init__(self, columns: dict[str, Any], symbols: tuple[str, ...], ts_ns: Any) -> None:
        self.columns = columns
        self.symbols = symbols
        self.ts_ns = ts_ns

    def __len__(self) -> int:
        return int(self.columns["set"].shape[0])

    def __getitem__(self, name: str) -> Any:
        return self.columns[name]

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["columns"][name]
        except KeyError:
            raise AttributeError(name) from None

    @property
    def is_open(self) -> Any:
        """Trades still open at the last bar."""
        return self.columns["reason"] == OPEN

    def select(self, set: int | None = None, symbol: str | None = None) -> TradeRecords:
        """The rows of one parameter set and/or symbol."""
        keep = np.ones(len(self), dtype=bool)
        if set is not None:
            keep &= self.columns["set"] == set
        if symbol is not None:
            keep &= self.columns["symbol"] == self.symbols.index(symbol)
        return TradeRecords({k: v[keep] for k, v in self.columns.items()}, self.symbols, self.ts_ns)

    def to_table(self) -> Table:
        """Readable table: symbols, close timestamps of entry/exit and the reason names."""
        from vietquant.core.domain import from_ns

        c = self.columns
        return Table(
            {
                "set": c["set"].tolist(),
                "symbol": [self.symbols[i] for i in c["symbol"]],
                "direction": ["long" if d > 0 else "short" for d in c["direction"]],
                "entry_ts": [from_ns(int(self.ts_ns[i])) for i in c["entry_idx"]],
                "exit_ts": [from_ns(int(self.ts_ns[i])) for i in c["exit_idx"]],
                "size": c["size"].tolist(),
                "entry_price": c["entry_price"].tolist(),
                "exit_price": c["exit_price"].tolist(),
                "pnl": c["pnl"].tolist(),
                "return": c["ret"].tolist(),
                "fees": c["fees"].tolist(),
                "reason": [REASONS[r] for r in c["reason"]],
            },
            name="fast_trades",
        )


def _empty_records(symbols: tuple[str, ...], ts_ns: Any) -> TradeRecords:
    return _records_from([], symbols, ts_ns)


def _records_from(chunks: list[dict[str, Any]], symbols: tuple[str, ...], ts_ns: Any) -> Any:
    dtypes = {
        "set": np.int64,
        "symbol": np.int64,
        "direction": np.int8,
        "entry_idx": np.int64,
        "exit_idx": np.int64,
        "reason": np.int8,
    }
    columns = {}
    for name in TradeRecords.COLUMNS:
        dtype = dtypes.get(name, np.float64)
        parts = [chunk[name] for chunk in chunks]
        columns[name] = np.concatenate(parts).astype(dtype) if parts else np.empty(0, dtype=dtype)
    order = np.lexsort((columns["symbol"], columns["exit_idx"], columns["set"]))
    return TradeRecords({k: v[order] for k, v in columns.items()}, symbols, ts_ns)


@dataclass(frozen=True, slots=True, eq=False)
class PortfolioResult:
    """``P`` runs of :func:`from_signals`/:func:`from_orders`.

    ``equity``/``turnover`` are ``(P, T)`` and ``returns`` ``(P, T - 1)``; ``weights`` is
    ``(P, T, N)`` realised end-of-bar weights (``None`` unless ``keep_weights``).  With
    ``cash_flows`` the equity is the account value (deposits included) and ``returns`` the
    time-weighted returns ``(equity[t] - flow[t]) / equity[t-1] - 1``, so a deposit is neutral.
    ``init_cash`` is the starting cash used per set (the solved value for ``"auto"``),
    ``ruined`` marks sets whose equity reached zero or below."""

    symbols: tuple[str, ...]
    ts_ns: Any
    equity: Any
    returns: Any
    turnover: Any
    weights: Any
    init_cash: Any
    cash_flows: Any
    trades: TradeRecords
    ruined: Any
    periods_per_year: int

    @property
    def n_sets(self) -> int:
        return int(self.equity.shape[0])

    def _index(self, i: int) -> int:
        if isinstance(i, bool) or not isinstance(i, int | np.integer) or not 0 <= i < self.n_sets:
            raise ValueError(f"set index must be an integer in [0, {self.n_sets})")
        return int(i)

    def _flow_neutral_curve(self, i: int) -> Any:
        if self.cash_flows is None:
            return self.equity[i]
        r = self.returns[i]
        return self.equity[i, 0] * np.concatenate([[1.0], np.cumprod(1.0 + r)])

    def stats(self, i: int = 0) -> dict[str, float | int | None]:
        """``performance_summary`` of set ``i`` (on the flow-neutral curve) plus turnover."""
        i = self._index(i)
        if self.ruined[i]:
            raise ValueError("equity reached zero or below; account ruin is not modelled")
        stats = analytics.performance_summary(
            self.ts_ns.tolist(),
            self._flow_neutral_curve(i).tolist(),
            periods_per_year=self.periods_per_year,
        )
        stats["turnover_per_bar"] = float(self.turnover[i].mean())
        stats["annual_turnover"] = float(self.turnover[i].mean() * self.periods_per_year)
        return stats

    def fast(self, i: int = 0) -> FastResult:
        """Set ``i`` as the engine's :class:`FastResult`, with its trade records attached."""
        i = self._index(i)
        stats = self.stats(i)
        weights = None if self.weights is None else self.weights[i]
        return FastResult(
            self.symbols,
            self.ts_ns,
            self.equity[i],
            self.returns[i],
            self.turnover[i],
            weights,
            stats,
            self.trades.select(set=i),
        )

    def metrics(self) -> dict[str, Any]:
        """Vectorised per-set metrics ``(P,)``: total return, Sharpe, max drawdown, trades,
        win rate (Sharpe is the mean over the sample standard deviation of the returns,
        annualised; the return and drawdown use the flow-neutral curve)."""
        r = self.returns
        growth = np.cumprod(1.0 + r, axis=1)
        curve = np.concatenate([np.ones((r.shape[0], 1)), growth], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            sharpe = r.mean(axis=1) / r.std(axis=1, ddof=1) * np.sqrt(self.periods_per_year)
            drawdown = (curve / np.maximum.accumulate(curve, axis=1) - 1.0).min(axis=1)
        sets = self.trades["set"]
        counts = np.bincount(sets, minlength=self.n_sets)
        wins = np.bincount(sets[self.trades["pnl"] > 0], minlength=self.n_sets)
        with np.errstate(divide="ignore", invalid="ignore"):
            win_rate = np.where(counts > 0, wins / np.maximum(counts, 1), np.nan)
        return {
            "total_return": curve[:, -1] - 1.0,
            "sharpe": sharpe,
            "max_drawdown": drawdown,
            "n_trades": counts,
            "win_rate": win_rate,
        }


# --------------------------------------------------------------------------- specification


@dataclass(slots=True, eq=False)
class _Spec:
    """Validated, broadcast-ready inputs of one run (all grids ``(P|1, T|1, N|1)``)."""

    mode: str  # "signals" | "orders" | "weights"
    p: int
    panel: Panel
    init_cash: Any  # (P,)
    fees: Any
    slippage: Any
    sell_tax: Any
    flows: Any  # (P|1, T) or None
    can_buy: Any
    can_sell: Any
    leverage: float | None
    periods_per_year: int
    long_in: Any = None
    long_out: Any = None
    short_in: Any = None
    short_out: Any = None
    size: Any = None
    size_type: str = "percent"
    accumulate: bool = False
    weights: Any = None
    price: Any = None  # None: next open; "close"; or a price grid
    stops: StopSpec | None = None
    stop_grids: Any = None
    delta_percent: bool = True
    auto_cash: bool = False


def _stop_grids(spec: StopSpec | None) -> dict[str, Any]:
    if spec is None or not spec.enabled:
        return {}
    grids = {}
    for name in ("sl", "tp", "tsl", "tsl_activation", "time_bars"):
        value = getattr(spec, name)
        if value is not None:
            grids[name] = _grid(value, name)
    return grids


def _resolve_sets(*counts: int) -> int:
    """The common number of parameter sets; sizes other than 1 must agree."""
    sizes = {c for c in counts if c != 1}
    if len(sizes) > 1:
        raise ValueError(f"inconsistent parameter-set counts: {sorted(sizes)}")
    return sizes.pop() if sizes else 1


def _common(
    panel: Panel,
    *,
    fees: Any,
    slippage: Any,
    sell_tax: Any,
    tradable: Any,
    cash_flows: Any,
    init_cash: Any,
    stops: StopSpec | None,
    leverage: float | None,
) -> dict[str, Any]:
    """Validate and broadcast the arguments every driver shares."""
    t, n = panel.shape
    if stops is not None and not isinstance(stops, StopSpec):
        raise TypeError("stops must be a StopSpec")
    if stops is not None and stops.needs_ohlc and panel.high is None:
        raise ValueError("stop-loss, take-profit and trailing stops need high/low in the Panel")
    grids: dict[str, Any] = {}
    for name, value in (("fees", fees), ("slippage", slippage), ("sell_tax", sell_tax)):
        grid = _grid(value, name)
        if not (np.isfinite(grid).all() and (grid >= 0).all()):
            raise ValueError(f"{name} must be nonnegative and finite")
        grids[name] = grid
    if (grids["slippage"] >= 1).any():
        raise ValueError("slippage must be below 1 (a fraction, not basis points)")
    can_buy, can_sell = _tradable(tradable)
    stop_grids = _stop_grids(stops)
    flows = None
    if cash_flows is not None:
        flows = np.asarray(cash_flows, dtype=np.float64)
        if flows.ndim == 1:
            flows = flows[None]
        if flows.ndim != 2 or flows.shape[1] != t or not np.isfinite(flows).all():
            raise ValueError("cash_flows must be finite with shape (T,) or (P, T)")
    if leverage is not None and not (np.isfinite(leverage) and leverage > 0):
        raise ValueError("leverage must be positive and finite (or None for no cap)")
    auto = isinstance(init_cash, str)
    if auto and init_cash != "auto":
        raise ValueError("init_cash must be a positive number or 'auto'")
    cash = None
    if not auto:
        cash = np.asarray(init_cash, dtype=np.float64)
        if cash.ndim > 1 or not np.isfinite(cash).all() or (cash <= 0).any():
            raise ValueError("init_cash must be positive: a scalar or one value per set")
        cash = cash.reshape(-1)
    p = _fit(
        {
            **grids,
            **{f"stops.{k}": v for k, v in stop_grids.items()},
            "tradable": can_buy,
            "tradable (sell)": can_sell,
        },
        t,
        n,
    )
    p = _resolve_sets(
        p,
        1 if flows is None else flows.shape[0],
        1 if cash is None else cash.shape[0],
    )
    return {
        "grids": grids,
        "can_buy": can_buy,
        "can_sell": can_sell,
        "stop_grids": stop_grids,
        "flows": flows,
        "auto": auto,
        "cash": cash,
        "p": p,
        "leverage": None if auto else leverage,  # "auto" cash sizes the account, no cap
    }


def _build_spec(
    mode: str,
    panel: Panel,
    common: dict[str, Any],
    *,
    mode_p: int,
    periods_per_year: int,
    stops: StopSpec | None,
    **fields: Any,
) -> _Spec:
    p = _resolve_sets(mode_p, common["p"])
    cash = common["cash"]
    g = common["grids"]
    return _Spec(
        mode=mode,
        p=p,
        panel=panel,
        init_cash=None if cash is None else np.broadcast_to(cash, (p,)).copy(),
        fees=g["fees"],
        slippage=g["slippage"],
        sell_tax=g["sell_tax"],
        flows=common["flows"],
        can_buy=common["can_buy"],
        can_sell=common["can_sell"],
        leverage=common["leverage"],
        periods_per_year=periods_per_year,
        stops=stops,
        stop_grids=common["stop_grids"],
        delta_percent=stops is None or stops.delta == "percent",
        auto_cash=common["auto"],
        **fields,
    )


# --------------------------------------------------------------------------- simulation core


class _Sim:
    """State and loop for the parameter sets ``[lo, hi)`` of one :class:`_Spec`."""

    def __init__(self, spec: _Spec, lo: int, hi: int, *, keep_weights: bool) -> None:
        self.s = spec
        self.lo = lo
        self.p = hi - lo
        n = spec.panel.shape[1]
        p = self.p
        self.keep_weights = keep_weights
        self.fees = _cut(spec.fees, lo, hi)
        self.slip = _cut(spec.slippage, lo, hi)
        self.tax = _cut(spec.sell_tax, lo, hi)
        self.can_buy = _cut(spec.can_buy, lo, hi)
        self.can_sell = _cut(spec.can_sell, lo, hi)
        self.flows = _cut(spec.flows, lo, hi)
        self.long_in = _cut(spec.long_in, lo, hi)
        self.long_out = _cut(spec.long_out, lo, hi)
        self.short_in = _cut(spec.short_in, lo, hi)
        self.short_out = _cut(spec.short_out, lo, hi)
        self.size = _cut(spec.size, lo, hi)
        self.w = _cut(spec.weights, lo, hi)
        self.price = spec.price if isinstance(spec.price, str) else _cut(spec.price, lo, hi)
        self.immediate = spec.price is not None
        self.stop_grids = {k: _cut(v, lo, hi) for k, v in spec.stop_grids.items()}
        self.has_ohlc_stops = any(k in self.stop_grids for k in ("sl", "tp", "tsl"))
        self.has_trail = "tsl" in self.stop_grids
        self.has_time = "time_bars" in self.stop_grids
        if spec.init_cash is None:  # "auto": solve with no starting cash
            self.cash = np.zeros(p)
        else:
            self.cash = spec.init_cash[lo:hi].copy()
        self.init = self.cash.copy()
        self.min_cash = self.cash.copy()
        self.held = np.zeros((p, n))
        self.pend = np.full((p, n), np.nan)
        self.pend_reason = np.zeros((p, n), dtype=np.int8)
        self.pend_live = False
        self.e_bar = np.full((p, n), -1, dtype=np.int64)
        self.e_qty = np.zeros((p, n))
        self.e_not = np.zeros((p, n))
        self.x_qty = np.zeros((p, n))
        self.x_not = np.zeros((p, n))
        self.fee_acc = np.zeros((p, n))
        self.dirn = np.zeros((p, n))
        self.best = np.full((p, n), np.nan)
        self.d = {k: np.full((p, n), np.nan) for k in ("sl", "tp", "tsl", "tsl_activation")}
        self.d_time = np.full((p, n), np.nan)
        self.records: list[dict[str, Any]] = []

    # ---- fills

    def _cap(self, delta: Any, px: Any, mark: Any) -> Any:
        """Scale the exposure-increasing part of ``delta`` to the gross cap."""
        held = self.held
        reduce = np.where(delta * held < 0, np.minimum(np.abs(delta), np.abs(held)), 0.0)
        increase = np.abs(delta) - reduce
        inc_value = (increase * px).sum(axis=1)
        equity = self.cash + (held * mark).sum(axis=1)
        gross_after_reduce = ((np.abs(held) - reduce) * mark).sum(axis=1)
        room = self.s.leverage * np.maximum(equity, 0.0) - gross_after_reduce
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(inc_value > 0, np.clip(room / inc_value, 0.0, 1.0), 1.0)
        return np.sign(delta) * (reduce + scale[:, None] * increase)

    def _fill(
        self,
        t: int,
        delta: Any,
        base: Any,
        *,
        slipped: Any,
        reason: Any,
        cap: bool,
        mark: Any,
        sample: int,
    ) -> Any:
        """Trade ``delta`` shares at ``base`` (slipped where ``slipped``); returns notional."""
        panel = self.s.panel
        sign = np.sign(delta)
        eff = _at(self.slip, t) * slipped
        px = base * (1.0 + eff * sign)
        if panel.high is not None:
            px = np.where(eff != 0, np.minimum(np.maximum(px, panel.low[t]), panel.high[t]), px)
        px = np.where(delta != 0, px, 0.0)  # cells without an order may carry a NaN price
        if cap and self.s.leverage is not None:
            delta = self._cap(delta, px, mark)
            sign = np.sign(delta)
        notional = np.where(delta != 0, delta * px, 0.0)
        traded = np.abs(notional)
        fee = _at(self.fees, t) * traded + _at(self.tax, t) * np.where(delta < 0, traded, 0.0)
        self.cash -= notional.sum(axis=1) + fee.sum(axis=1)
        self.min_cash = np.minimum(self.min_cash, self.cash)
        held_before = self.held
        absd = np.abs(delta)
        opposing = delta * held_before < 0
        closed = np.where(opposing, np.minimum(absd, np.abs(held_before)), 0.0)
        opened = absd - closed
        with np.errstate(divide="ignore", invalid="ignore"):
            close_share = np.where(absd > 0, closed / absd, 0.0)
        if closed.any():
            self.x_qty += closed
            self.x_not += closed * px
            self.fee_acc += fee * close_share
            full = (closed > 0) & (np.abs(held_before) - closed <= 1e-12 * np.abs(held_before))
            if full.any():
                self._emit(full, t, reason)
        if opened.any():
            new = (opened > 0) & (self.e_qty == 0)
            if new.any():
                self.e_bar = np.where(new, t, self.e_bar)
                self.dirn = np.where(new, sign, self.dirn)
                self.best = np.where(new, px, self.best)
                for key, grid in self.stop_grids.items():
                    value = _at(grid, sample)
                    if key == "time_bars":
                        self.d_time = np.where(new, value, self.d_time)
                    else:
                        self.d[key] = np.where(new, value, self.d[key])
            self.e_qty += opened
            self.e_not += opened * px
            self.fee_acc += fee * (1.0 - close_share)
        held = held_before + delta
        tiny = np.abs(held) <= 1e-12 * np.maximum(np.abs(held_before), absd)
        self.held = np.where(tiny, 0.0, held)
        return traded.sum(axis=1)

    def _emit(self, mask: Any, t: int, reason: Any) -> None:
        """Record and reset the trades of the cells in ``mask`` (closed at bar ``t``)."""
        rows, cols = np.nonzero(mask)
        e_qty, e_not = self.e_qty[mask], self.e_not[mask]
        x_qty, x_not = self.x_qty[mask], self.x_not[mask]
        direction = self.dirn[mask]
        pnl = direction * (x_not - e_not) - self.fee_acc[mask]
        self.records.append(
            {
                "set": rows + self.lo,
                "symbol": cols,
                "direction": direction,
                "entry_idx": self.e_bar[mask],
                "exit_idx": np.full(rows.shape, t),
                "size": e_qty,
                "entry_price": e_not / e_qty,
                "exit_price": x_not / x_qty,
                "pnl": pnl,
                "ret": pnl / e_not,
                "fees": self.fee_acc[mask],
                "reason": np.broadcast_to(reason, mask.shape)[mask],
            }
        )
        for array in (self.e_qty, self.e_not, self.x_qty, self.x_not, self.fee_acc, self.dirn):
            array[mask] = 0.0
        self.e_bar[mask] = -1
        self.best[mask] = np.nan
        for array in (*self.d.values(), self.d_time):
            array[mask] = np.nan

    def _execute(self, t: int, base: Any, mark: Any) -> Any:
        """Fill the pending orders at ``base`` (blocked ones stay pending)."""
        pend = self.pend
        has = ~np.isnan(pend)
        delta = np.where(has, pend - self.held, 0.0)
        blocked = has & np.isnan(base)  # an array price of NaN: no price to fill at on this bar
        if self.can_buy is not None:
            blocked = blocked | ((delta > 0) & ~_at(self.can_buy, t))
        if self.can_sell is not None:
            blocked |= (delta < 0) & ~_at(self.can_sell, t)
        go = np.where(blocked, 0.0, delta)
        traded = 0.0
        if go.any():
            traded = self._fill(
                t,
                go,
                base,
                slipped=1.0,
                reason=self.pend_reason,
                cap=True,
                mark=mark,
                sample=t if self.immediate else max(t - 1, 0),
            )
        self.pend = np.where(has & ~blocked, np.nan, pend)
        self.pend_live = bool((~np.isnan(self.pend)).any())
        return traded

    def _stops(self, t: int) -> Any:
        """Intrabar exits of the positions armed at bar ``t``; returns traded notional."""
        panel = self.s.panel
        held = self.held
        armed = (held != 0) & (self.e_bar < t)
        if not armed.any():
            return 0.0
        entry = self.e_not / np.where(self.e_qty > 0, self.e_qty, 1.0)
        exits, price, reason, slipped = intrabar_exits(
            percent=self.s.delta_percent,
            held=held,
            entry=entry,
            best=self.best,
            sl=self.d["sl"],
            tp=self.d["tp"],
            tsl=self.d["tsl"],
            activation=self.d["tsl_activation"],
            open_=panel.open[t],
            high=panel.high[t],
            low=panel.low[t],
            armed=armed,
            has_sl="sl" in self.stop_grids,
            has_tp="tp" in self.stop_grids,
            has_tsl=self.has_trail,
        )
        if not exits.any():
            return 0.0
        side = np.sign(held)
        ok = np.ones(exits.shape, dtype=bool)
        if self.can_sell is not None:
            ok &= (side <= 0) | _at(self.can_sell, t)
        if self.can_buy is not None:
            ok &= (side >= 0) | _at(self.can_buy, t)
        fire = exits & ok
        blocked = exits & ~ok  # triggered but not fillable: exit at the next executable open
        if blocked.any():
            self.pend = np.where(blocked, 0.0, self.pend)
            self.pend_reason = np.where(blocked, reason, self.pend_reason).astype(np.int8)
            self.pend_live = True
        if not fire.any():
            return 0.0
        return self._fill(
            t,
            np.where(fire, -held, 0.0),
            np.where(fire, price, panel.open[t]),
            slipped=slipped.astype(np.float64),
            reason=reason,
            cap=False,
            mark=None,
            sample=t,
        )

    # ---- decisions

    def _quantity(self, t: int, eq: Any, ref: Any) -> Any:
        sz = _at(self.size, t)
        kind = self.s.size_type
        equity = np.maximum(eq, 0.0)[:, None]
        if kind == "amount":
            return sz + np.zeros(self.held.shape)
        if kind == "value":
            return sz / ref
        return sz * equity / ref

    def _decide_signals(self, t: int, eq: Any) -> Any:
        held = self.held
        c = self.s.panel.close[t]
        q = self._quantity(t, eq, c)
        valid = np.isfinite(q) & (q > 0)
        lin = _at(self.long_in, t) if self.long_in is not None else _FALSE
        lout = _at(self.long_out, t) if self.long_out is not None else _FALSE
        sin = _at(self.short_in, t) if self.short_in is not None else _FALSE
        sout = _at(self.short_out, t) if self.short_out is not None else _FALSE
        # same-direction entry/exit ties cancel first, then a long and a short entry cancel
        lin1, lo = lin & ~lout, lout & ~lin
        sin1, so = sin & ~sout, sout & ~sin
        li, si = lin1 & ~sin1, sin1 & ~lin1
        target = np.full(held.shape, np.nan)
        target = np.where(lo & (held > 0), 0.0, target)
        target = np.where(so & (held < 0), 0.0, target)
        additive = self.s.size_type != "target_percent"
        accumulate = self.s.accumulate
        go_long = li & valid & ((held <= 0) | accumulate)
        go_short = si & valid & ((held >= 0) | accumulate)
        for go, sign in ((go_long, 1.0), (go_short, -1.0)):
            if go.any():
                base = np.where(sign * held > 0, held, 0.0) if additive else 0.0
                target = np.where(go, base + sign * q, target)
        return target

    def _decide_orders(self, t: int, eq: Any, ref: Any) -> Any:
        held = self.held
        sz = _at(self.size, t)
        kind = self.s.size_type
        equity = np.maximum(eq, 0.0)[:, None]
        with np.errstate(invalid="ignore"):
            if kind == "amount":
                return held + sz
            if kind == "value":
                return held + sz / ref
            if kind == "percent":
                return held + sz * equity / ref
            if kind == "target_amount":
                return sz + np.zeros(held.shape)
            if kind == "target_value":
                return sz / ref + np.zeros(held.shape)
            return sz * equity / ref + np.zeros(held.shape)

    def _active(self) -> Any:
        """Bars (``(T,)``) on which any set decides something."""
        spec = self.s
        if spec.mode == "weights":
            return (~np.isnan(self.w)).any(axis=(0, 2)) if self.w.shape[1] > 1 else None
        if spec.mode == "orders":
            if self.size.shape[1] == 1:
                return np.full(spec.panel.shape[0], not np.isnan(self.size).all())
            return (~np.isnan(self.size)).any(axis=(0, 2))
        t = spec.panel.shape[0]
        flags = np.zeros(t, dtype=bool)
        for grid in (self.long_in, self.long_out, self.short_in, self.short_out):
            if grid is not None:
                flags |= grid.any(axis=(0, 2))
        return flags

    # ---- loop

    def run(self) -> dict[str, Any]:
        spec = self.s
        panel = spec.panel
        t_len, n = panel.shape
        o, close = panel.open, panel.close
        p = self.p
        equity = np.empty((p, t_len))
        turnover = np.zeros((p, t_len))
        kept = np.empty((p, t_len, n)) if self.keep_weights else None
        active = self._active()
        prev_eq = self.init
        immediate_array = self.immediate and not isinstance(self.price, str)
        held_any = False
        with np.errstate(divide="ignore", invalid="ignore"):
            for t in range(t_len):
                traded: Any = 0.0
                filled = False
                if not self.immediate and self.pend_live:
                    traded = self._execute(t, o[t], o[t])
                    filled = True
                    held_any = bool(self.held.any())
                if self.has_ohlc_stops and held_any:
                    traded = traded + self._stops(t)
                    filled = filled or not isinstance(traded, float)
                    held_any = bool(self.held.any())
                if self.has_trail and held_any:
                    held = self.held
                    up = np.maximum(self.best, panel.high[t])
                    down = np.minimum(self.best, panel.low[t])
                    self.best = np.where(held > 0, up, np.where(held < 0, down, self.best))
                eq = self.cash + (self.held * close[t]).sum(axis=1) if held_any else self.cash + 0.0
                if self.flows is not None:
                    flow = self.flows[:, t]
                    self.cash = self.cash + flow
                    eq = eq + flow
                    self.min_cash = np.minimum(self.min_cash, self.cash)
                if self.has_time and held_any:
                    due = (self.held != 0) & (t - self.e_bar + 1 >= self.d_time)
                    if due.any():
                        self.pend = np.where(due, 0.0, self.pend)
                        self.pend_reason = np.where(due, TIME, self.pend_reason).astype(np.int8)
                        self.pend_live = True
                decide = (active is None or active[t]) and (self.immediate or t < t_len - 1)
                base = close[t]
                if decide:
                    if immediate_array:
                        base = np.broadcast_to(_at(self.price, t), self.held.shape)
                    if spec.mode == "signals":
                        new = self._decide_signals(t, eq)
                    elif spec.mode == "orders":
                        new = self._decide_orders(t, eq, base)
                    else:
                        new = _at(self.w, t) * eq[:, None] / close[t]
                    if immediate_array and spec.mode == "orders":
                        new = np.where(np.isnan(base), np.nan, new)
                    has = ~np.isnan(new)
                    if has.any():
                        self.pend = np.where(has, new, self.pend)
                        self.pend_reason = np.where(has, SIGNAL, self.pend_reason).astype(np.int8)
                        self.pend_live = True
                if self.immediate and self.pend_live:
                    if immediate_array and not decide:
                        base = np.broadcast_to(_at(self.price, t), self.held.shape)
                    traded = traded + self._execute(t, base, close[t])
                    filled = True
                    held_any = bool(self.held.any())
                    eq = self.cash + (self.held * close[t]).sum(axis=1)
                equity[:, t] = eq
                if filled:
                    turnover[:, t] = traded / prev_eq
                prev_eq = eq
                if kept is not None and held_any:
                    kept[:, t] = self.held * close[t] / eq[:, None]
                elif kept is not None:
                    kept[:, t] = 0.0 / eq[:, None]
        self._close_open_trades(t_len - 1)
        return {
            "equity": equity,
            "turnover": turnover,
            "weights": kept,
            "min_cash": self.min_cash,
            "records": self.records,
        }

    def _close_open_trades(self, t: int) -> None:
        """Report trades still open at the last bar, valued at the last close."""
        mask = self.held != 0
        if not mask.any():
            return
        mark = self.s.panel.close[t]
        remaining = np.abs(self.held)
        self.x_not = self.x_not + np.where(mask, remaining * mark, 0.0)
        self.x_qty = self.x_qty + np.where(mask, remaining, 0.0)
        self._emit(mask, t, OPEN)


# --------------------------------------------------------------------------- drivers


def _chunk_sets(spec: _Spec, max_chunk_mb: float, keep_weights: bool) -> int:
    t, n = spec.panel.shape
    per_set = t * (16 + 3 * n + (8 * n if keep_weights else 0))
    return max(1, int(max_chunk_mb * 1e6 // per_set))


ENGINES = ("numpy", "numba", "auto")


def _resolve_engine(engine: str) -> str:
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    if engine == "auto":
        from importlib.util import find_spec

        return "numba" if find_spec("numba") is not None else "numpy"
    return engine


def _numba_kernel() -> Any:
    try:
        from vietquant.fast import _kernel
    except ModuleNotFoundError as exc:
        if exc.name != "numba":
            raise
        from vietquant.distribution import extra_install_command

        raise ModuleNotFoundError(
            f"engine='numba' needs numba; {extra_install_command('jit')} (or pip install numba), "
            "or use engine='numpy'",
            name="numba",
        ) from None
    return _kernel


def _float_grid(value: Any) -> Any:
    if value is None or isinstance(value, str):
        return np.zeros((1, 1, 1))
    return np.ascontiguousarray(value, dtype=np.float64)


def _bool_grid(value: Any, default: bool = True) -> Any:
    if value is None:
        return np.full((1, 1, 1), default, dtype=np.bool_)
    return np.ascontiguousarray(value, dtype=np.bool_)


_KINDS = {"amount": 0, "value": 1, "percent": 2, "target_amount": 3, "target_value": 4}
_KINDS["target_percent"] = 5


def _simulate_numba(spec: _Spec, lo: int, hi: int, keep_weights: bool) -> dict[str, Any]:
    """The sets ``[lo, hi)`` through the compiled scalar loop of :mod:`._kernel`."""
    k = _numba_kernel()
    panel = spec.panel
    has_hl = panel.high is not None
    high = panel.high if has_hl else panel.open
    low = panel.low if has_hl else panel.open
    sg = spec.stop_grids
    gf = (
        _float_grid(spec.fees),
        _float_grid(spec.slippage),
        _float_grid(spec.sell_tax),
        _float_grid(spec.size),
        _float_grid(spec.weights),
        _float_grid(spec.price),
        _float_grid(sg.get("sl")),
        _float_grid(sg.get("tp")),
        _float_grid(sg.get("tsl")),
        _float_grid(sg.get("tsl_activation")),
        _float_grid(sg.get("time_bars")),
    )
    gb = (
        _bool_grid(spec.can_buy),
        _bool_grid(spec.can_sell),
        _bool_grid(spec.long_in, False),
        _bool_grid(spec.long_out, False),
        _bool_grid(spec.short_in, False),
        _bool_grid(spec.short_out, False),
    )
    fl = np.zeros(k.N_FLAGS, dtype=np.int64)
    for flag, present in (
        (k.F_BUY, spec.can_buy is not None),
        (k.F_SELL, spec.can_sell is not None),
        (k.F_LIN, spec.long_in is not None),
        (k.F_LOUT, spec.long_out is not None),
        (k.F_SIN, spec.short_in is not None),
        (k.F_SOUT, spec.short_out is not None),
        (k.F_SL, "sl" in sg),
        (k.F_TP, "tp" in sg),
        (k.F_TSL, "tsl" in sg),
        (k.F_ACT, "tsl_activation" in sg),
        (k.F_TM, "time_bars" in sg),
        (k.F_FLOWS, spec.flows is not None),
        (k.F_HL, has_hl),
        (k.F_PCT, spec.delta_percent),
        (k.F_ACC, spec.accumulate),
    ):
        fl[flag] = int(present)
    flows = np.zeros((1, 1)) if spec.flows is None else np.ascontiguousarray(spec.flows)
    mode = {"signals": k.M_SIGNALS, "orders": k.M_ORDERS, "weights": k.M_WEIGHTS}[spec.mode]
    if spec.price is None:
        price_mode = k.P_OPEN
    elif isinstance(spec.price, str):
        price_mode = k.P_CLOSE
    else:
        price_mode = k.P_ARRAY
    kind = _KINDS.get(spec.size_type, 0)
    lev = -1.0 if spec.leverage is None else float(spec.leverage)
    t_len, n = panel.shape
    count = hi - lo
    equity = np.empty((count, t_len))
    turnover = np.empty((count, t_len))
    kept = np.empty((count, t_len, n)) if keep_weights else None
    min_cash = np.empty(count)

    def one(s: int) -> Any:
        init = 0.0 if spec.init_cash is None else float(spec.init_cash[s])
        return k.run_set(
            s,
            panel.open,
            high,
            low,
            panel.close,
            gf,
            gb,
            flows,
            fl,
            mode,
            price_mode,
            kind,
            lev,
            init,
            keep_weights,
        )

    sets = range(lo, hi)
    workers = min(count, os.cpu_count() or 1)
    if workers > 1:  # the kernel releases the GIL, so sets run on threads
        first = one(lo)  # compiles (and caches) before the threads start
        with ThreadPoolExecutor(workers) as pool:
            outputs = [first, *pool.map(one, range(lo + 1, hi))]
    else:
        outputs = [one(s) for s in sets]
    chunks = []
    for i, (s, (eq, tv, kp, mc, rec)) in enumerate(zip(sets, outputs, strict=True)):
        equity[i], turnover[i], min_cash[i] = eq, tv, mc
        if kept is not None:
            kept[i] = kp
        if len(rec):
            chunks.append(
                {
                    "set": np.full(len(rec), s),
                    "symbol": rec[:, 0],
                    "direction": rec[:, 1],
                    "entry_idx": rec[:, 2],
                    "exit_idx": rec[:, 3],
                    "size": rec[:, 4],
                    "entry_price": rec[:, 5],
                    "exit_price": rec[:, 6],
                    "pnl": rec[:, 7],
                    "ret": rec[:, 8],
                    "fees": rec[:, 9],
                    "reason": rec[:, 10],
                }
            )
    return {
        "equity": equity,
        "turnover": turnover,
        "weights": kept,
        "min_cash": min_cash,
        "records": chunks,
    }


def _simulate(spec: _Spec, lo: int, hi: int, keep_weights: bool, engine: str) -> dict[str, Any]:
    if engine == "numba":
        return _simulate_numba(spec, lo, hi, keep_weights)
    return _Sim(spec, lo, hi, keep_weights=keep_weights).run()


def _run(
    spec: _Spec, *, max_chunk_mb: float, keep_weights: bool, engine: str = "numpy"
) -> PortfolioResult:
    if not (max_chunk_mb > 0 and np.isfinite(max_chunk_mb)):
        raise ValueError("max_chunk_mb must be positive")
    engine = _resolve_engine(engine)
    panel = spec.panel
    if spec.auto_cash:
        step = _chunk_sets(spec, max_chunk_mb, False)
        needed = np.empty(spec.p)
        for lo in range(0, spec.p, step):
            hi = min(lo + step, spec.p)
            needed[lo:hi] = -_simulate(spec, lo, hi, False, engine)["min_cash"]
        if (needed <= 0).any():
            raise ValueError("init_cash='auto' found no cash need; pass an explicit init_cash")
        spec.init_cash, spec.auto_cash = needed, False
    step = _chunk_sets(spec, max_chunk_mb, keep_weights)
    equity, turnover, kept, records = [], [], [], []
    for lo in range(0, spec.p, step):
        hi = min(lo + step, spec.p)
        out = _simulate(spec, lo, hi, keep_weights, engine)
        equity.append(out["equity"])
        turnover.append(out["turnover"])
        kept.append(out["weights"])
        records.extend(out["records"])
    eq = np.concatenate(equity)
    flows = None
    if spec.flows is not None:
        flows = np.broadcast_to(spec.flows, (spec.p, panel.shape[0])).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        adjusted = eq[:, 1:] if flows is None else eq[:, 1:] - flows[:, 1:]
        returns = adjusted / eq[:, :-1] - 1.0
    return PortfolioResult(
        panel.symbols,
        panel.ts_ns,
        eq,
        returns,
        np.concatenate(turnover),
        np.concatenate(kept) if keep_weights else None,
        spec.init_cash.copy(),
        flows,
        _records_from(records, panel.symbols, panel.ts_ns),
        (eq <= 0).any(axis=1),
        spec.periods_per_year,
    )


def _signal_arrays(panel: Panel, **named: Any) -> dict[str, Any]:
    t, n = panel.shape
    out = {}
    for name, value in named.items():
        if value is None:
            out[name] = None
            continue
        grid = _signal_grid(value, name)
        if grid.shape[1] != t or grid.shape[2] not in (1, n):
            raise ValueError(f"{name} must have {t} rows and {n} columns, got {grid.shape}")
        out[name] = grid
    return out


def from_signals(
    prices: Any,
    entries: Any,
    exits: Any = None,
    *,
    short_entries: Any = None,
    short_exits: Any = None,
    size: Any = 1.0,
    size_type: str = "percent",
    direction: str = "long",
    accumulate: bool = False,
    stops: StopSpec | None = None,
    fees: Any = 0.0,
    slippage: Any = 0.0,
    sell_tax: Any = 0.0,
    tradable: Any = None,
    cash_flows: Any = None,
    init_cash: Any = 1_000_000.0,
    leverage: float | None = 1.0,
    freq: str | int | None = None,
    keep_weights: bool | None = None,
    max_chunk_mb: float = 256.0,
    engine: str = "numpy",
) -> PortfolioResult:
    """Simulate entry/exit signals (decided at a close, executed at the next open).

    ``entries``/``exits`` are boolean ``(T, N)`` arrays (``(P, T, N)`` for a parameter batch;
    ``exits=None`` leaves exits to the stops).  ``direction`` is ``"long"`` (entries open longs,
    exits close them), ``"short"`` (entries open shorts, exits cover them) or ``"both"``
    (``entries``/``exits`` drive longs and ``short_entries``/``short_exits`` the shorts; when
    those are omitted the reverse signals are used, ``short_entries = exits`` and ``short_exits
    = entries``, so every signal flips the position).  An entry on an already open position is
    ignored unless ``accumulate``; an entry and an exit on the same bar, or a long and a short
    entry, cancel.  Opposite entries reverse a position in one trade.

    ``size`` with ``size_type``: ``"percent"`` is the fraction of equity (at the decision close)
    to buy, ``"value"`` a notional, ``"amount"`` shares, ``"target_percent"`` the position's
    target weight (re-sized by every entry when ``accumulate``).  Costs ``fees``/``slippage``/
    ``sell_tax`` are fractions (``5e-4`` = 5 bps).  ``tradable`` is a boolean ``(T, N)`` mask
    (``False`` blocks both sides) or a ``(can_buy, can_sell)`` pair, e.g. from
    :func:`limit_lock_mask`: blocked orders stay pending until they can fill or are replaced.
    ``cash_flows`` are deposits (``> 0``) or withdrawals credited at the close of each bar,
    ``(T,)`` or ``(P, T)``; ``init_cash`` is a number, a per-set array or ``"auto"`` (the least
    cash that makes every order payable, for ``amount``/``value`` sizes only).  ``leverage``
    caps gross exposure over equity for order increases (``None`` disables it).  ``freq`` is
    ``"D"``, ``"W"``, ``"M"``, ``"Q"``, ``"Y"`` or periods per year; ``None`` (the default)
    infers it from the panel's timestamps (:meth:`~vietquant.fast.panel.Panel.periods_per_year`:
    52 for weekly bars, 252 for daily bars or a panel without timestamps).

    Returns a :class:`PortfolioResult`; ``result.fast(0)`` is the engine's ``FastResult``."""
    panel = as_panel(prices)
    if size_type not in SIGNAL_SIZE_TYPES:
        raise ValueError(f"size_type must be one of {SIGNAL_SIZE_TYPES}")
    if direction not in ("long", "short", "both"):
        raise ValueError("direction must be 'long', 'short' or 'both'")
    if direction != "both" and (short_entries is not None or short_exits is not None):
        raise ValueError("short_entries/short_exits need direction='both'")
    if entries is None:
        raise ValueError("entries must be given")
    if direction == "long":
        long_in, long_out, short_in, short_out = entries, exits, None, None
    elif direction == "short":
        long_in, long_out, short_in, short_out = None, None, entries, exits
    else:
        long_in, long_out = entries, exits
        if short_entries is None and short_exits is None:
            short_in, short_out = exits, entries
        else:
            short_in, short_out = short_entries, short_exits
    sig = _signal_arrays(
        panel, long_in=long_in, long_out=long_out, short_in=short_in, short_out=short_out
    )
    size_grid = _grid(size, "size")
    if np.isinf(size_grid).any() or (size_grid[np.isfinite(size_grid)] < 0).any():
        raise ValueError("size must be nonnegative and finite (NaN means no order)")
    t, n = panel.shape
    common = _common(
        panel,
        fees=fees,
        slippage=slippage,
        sell_tax=sell_tax,
        tradable=tradable,
        cash_flows=cash_flows,
        init_cash=init_cash,
        stops=stops,
        leverage=leverage,
    )
    if common["auto"] and size_type in ("percent", "target_percent"):
        raise ValueError("init_cash='auto' needs size_type 'amount' or 'value'")
    spec = _build_spec(
        "signals",
        panel,
        common,
        mode_p=_fit({**sig, "size": size_grid}, t, n),
        periods_per_year=_periods(freq, panel),
        stops=stops,
        size=size_grid,
        size_type=size_type,
        accumulate=bool(accumulate),
        **sig,
    )
    keep = spec.p == 1 if keep_weights is None else bool(keep_weights)
    return _run(spec, max_chunk_mb=max_chunk_mb, keep_weights=keep, engine=engine)


def from_orders(
    prices: Any,
    size: Any,
    price: Any = "open",
    fees: Any = 0.0,
    slippage: Any = 0.0,
    size_type: str = "amount",
    *,
    sell_tax: Any = 0.0,
    stops: StopSpec | None = None,
    tradable: Any = None,
    cash_flows: Any = None,
    init_cash: Any = 1_000_000.0,
    leverage: float | None = 1.0,
    freq: str | int | None = None,
    keep_weights: bool | None = None,
    max_chunk_mb: float = 256.0,
    engine: str = "numpy",
) -> PortfolioResult:
    """Simulate explicit orders: ``size`` row ``t`` is decided at the close of bar ``t``.

    ``size`` is ``(T, N)`` or ``(P, T, N)`` (``NaN`` = no order).  ``size_type`` is ``"amount"``
    (signed shares to trade), ``"value"`` (signed notional), ``"percent"`` (signed fraction of
    equity) or the ``target_*`` forms (the position to hold after the order).  ``price``:
    ``"open"`` executes at the next bar's open, ``"close"`` at this bar's close, an array
    ``(T, N)``/``(P, T, N)`` at that price within the bar (``NaN`` = no order); fills pay
    ``slippage`` and are clamped into the bar's range when the panel has high/low.  Other
    arguments are those of :func:`from_signals`.  Returns a :class:`PortfolioResult`."""
    panel = as_panel(prices)
    if size_type not in ORDER_SIZE_TYPES:
        raise ValueError(f"size_type must be one of {ORDER_SIZE_TYPES}")
    size_grid = _grid(size, "size")
    if np.isinf(size_grid).any():
        raise ValueError("size must not contain infinities")
    price_grid: Any = None
    if isinstance(price, str):
        if price not in ("open", "close"):
            raise ValueError("price must be 'open', 'close' or an array")
        price_grid = "close" if price == "close" else None
    else:
        price_grid = _grid(price, "price")
        if np.isinf(price_grid).any() or (price_grid[np.isfinite(price_grid)] <= 0).any():
            raise ValueError("price must be positive")
    t, n = panel.shape
    common = _common(
        panel,
        fees=fees,
        slippage=slippage,
        sell_tax=sell_tax,
        tradable=tradable,
        cash_flows=cash_flows,
        init_cash=init_cash,
        stops=stops,
        leverage=leverage,
    )
    if common["auto"] and size_type in ("percent", "target_percent"):
        raise ValueError("init_cash='auto' needs a size_type in amount/value terms")
    fit = {"size": size_grid}
    if price_grid is not None and not isinstance(price_grid, str):
        fit["price"] = price_grid
    spec = _build_spec(
        "orders",
        panel,
        common,
        mode_p=_fit(fit, t, n),
        periods_per_year=_periods(freq, panel),
        stops=stops,
        size=size_grid,
        size_type=size_type,
        price=price_grid,
    )
    keep = spec.p == 1 if keep_weights is None else bool(keep_weights)
    return _run(spec, max_chunk_mb=max_chunk_mb, keep_weights=keep, engine=engine)


def run_weights(
    panel: Panel,
    weights: Any,
    *,
    initial_cash: float,
    costs_bps: float,
    slippage_bps: float,
    sell_tax_bps: float,
    periods_per_year: int,
    stops: StopSpec | None = None,
    cash_flows: Any = None,
    tradable: Any = None,
    engine: str = "numpy",
) -> PortfolioResult:
    """Target weights ``(T, N)`` through the order-driven core (used by ``backtest`` when it is
    given stops, cash flows or a tradability mask).  No exposure cap: weights are taken as
    given."""
    w = np.asarray(weights, dtype=np.float64)[None]
    common = _common(
        panel,
        fees=costs_bps / 1e4,
        slippage=slippage_bps / 1e4,
        sell_tax=sell_tax_bps / 1e4,
        tradable=tradable,
        cash_flows=cash_flows,
        init_cash=initial_cash,
        stops=stops,
        leverage=None,
    )
    spec = _build_spec(
        "weights",
        panel,
        common,
        mode_p=1,
        periods_per_year=periods_per_year,
        stops=stops,
        weights=w,
    )
    return _run(spec, max_chunk_mb=256.0, keep_weights=True, engine=engine)
