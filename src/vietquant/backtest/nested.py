"""Qlib-style nested decision execution: an outer daily strategy, an inner intraday executor.

Qlib splits a backtest into levels.  The outer level decides *what* to hold (daily targets); the
inner level decides *how* to reach it during the day, bar by bar, and is judged by its
implementation shortfall against the price the outer decision was made at.
:class:`NestedStrategy` does the same on the bar engine.

How it runs.  The engine's main bars are the **finer bars** (for example 30 minute bars, built
with ``MarketData.from_bars`` or taken from the ``execution.detail`` data of
:mod:`vietquant.backtest.detail`).  The outer strategy is any ordinary daily strategy (a
:class:`~vietquant.backtest.framework.FrameworkStrategy`, a built-in portfolio strategy, your own):
it is called **once per day, on the first finer bar of the day**, with a context whose
``history`` / ``bar`` / ``bars`` / ``price`` read the *completed* daily bars (the day's own bars
are not complete yet, so nothing from today leaks into the decision).  Every market or limit
order it submits becomes a *parent order* worked by the inner executor over the **remaining
finer bars of that day**: an execution algorithm of :mod:`vietquant.backtest.algos`
(:class:`~vietquant.backtest.algos.Twap`, :class:`~vietquant.backtest.algos.Vwap`,
:class:`~vietquant.backtest.algos.Pov`, :class:`~vietquant.backtest.algos.SpreadGated`,
:class:`~vietquant.backtest.algos.ScheduleAlgo` (an Almgren-Chriss, Obizhaeva-Wang or
Gatheral-Schied-Slynko schedule), or your
own object with ``children(parent, view)``).  Children are ordinary engine orders, so costs,
slippage, participation caps, lots, price limits and T+n settlement all apply.  Parents that are
not finished at the end of the day are cancelled (``carry=True`` keeps them).

Because the first finer bar of the day is consumed by the decision (the decision is made on its
close), the inner executor trades from the second bar on; the outer decision price is the close
of the last completed daily bar.  Per-day implementation shortfall
(``side * (avg_fill - decision_price) * filled``, positive = cost) is in :meth:`reports` and
:meth:`daily_shortfall`.

Limits: the day is the calendar date in ``tz`` (set it to the exchange's zone; a bar that closes at
midnight belongs to the day it covers); daily bars are built from the finer bars on the UTC grid
or on ``calendar`` sessions; a strategy that reads ``ctx.data`` gets the finer data.  The
shortfall uses fill prices of the engine (after slippage) and excludes fees (reported apart).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from vietquant.backtest.algos import (
    AlgoStrategy,
    ExecAlgo,
    ParentOrder,
    Pov,
    ScheduleAlgo,
    SpreadGated,
    Twap,
    Vwap,
)
from vietquant.backtest.strategy import Context, Strategy, build_strategy
from vietquant.core.domain import Bar, from_ns

__all__ = ["DailyShortfall", "NestedReport", "NestedStrategy", "algo_from_spec"]

_ZERO = Decimal(0)


def algo_from_spec(spec: object) -> ExecAlgo:
    """An execution algorithm from an object with ``children``, a name (defaults) or
    ``{"name": ..., **params}``: ``twap`` (``slices``, ``every``), ``vwap`` (``profile``,
    ``horizon``, ``period``, ``lookback``), ``pov`` (``rate``, ``max_slice``), ``spread_gated``
    (``inner`` spec, ``max_spread_bps``, ``max_wait``), ``schedule`` (``model`` ``ac`` / ``ow`` /
    ``gss`` with its parameters, ``horizon``, ``slices``, ``every``, ``child_type``,
    ``limit_ticks``; see :class:`~vietquant.backtest.algos.ScheduleAlgo`)."""
    if hasattr(spec, "children"):
        return spec  # type: ignore[return-value]
    params: dict[str, Any] = {}
    if isinstance(spec, str):
        name = spec
    elif isinstance(spec, Mapping) and "name" in spec:
        name = str(spec["name"])
        params = {k: v for k, v in spec.items() if k != "name"}
    else:
        raise ValueError("algo must be an object with children(), a name or a mapping with 'name'")
    try:
        if name == "twap":
            return Twap(**params)
        if name == "vwap":
            return Vwap(**params)
        if name == "pov":
            for key in ("rate", "max_slice"):
                if params.get(key) is not None:
                    params[key] = Decimal(str(params[key]))
            return Pov(**params)
        if name == "spread_gated":
            inner = algo_from_spec(params.pop("inner", {"name": "twap", "slices": 1}))
            return SpreadGated(inner, **params)
        if name == "schedule":
            return ScheduleAlgo(**params)
    except TypeError as exc:
        raise ValueError(f"invalid parameters for algo {name}: {exc}") from None
    raise ValueError(f"unknown algo {name!r}; choose from twap, vwap, pov, spread_gated, schedule")


def _algo_spec(algo: object) -> object:
    """JSON-safe description of an algorithm (class name and fields for the built-ins)."""
    names = {
        Twap: "twap",
        Vwap: "vwap",
        Pov: "pov",
        SpreadGated: "spread_gated",
        ScheduleAlgo: "schedule",
    }
    name = names.get(type(algo))  # type: ignore[call-overload]
    if name is None or not dataclasses.is_dataclass(algo):
        return type(algo).__name__
    out: dict[str, object] = {"name": name}
    for f in dataclasses.fields(algo):
        value = getattr(algo, f.name)
        if f.name == "inner":
            value = _algo_spec(value)
        elif isinstance(value, Decimal):
            value = str(value)
        elif isinstance(value, list | tuple):
            value = list(value)
        out[f.name] = value
    return out


class _DailyContext:
    """The outer strategy's view: the context of the finer bar, with the history and price
    readers pointed at the completed daily bars.  Everything else (orders, positions, equity,
    instruments) is the real context's."""

    __slots__ = ("_ctx", "_tf")

    def __init__(self, ctx: Context, timeframe: str) -> None:
        self._ctx = ctx
        self._tf = timeframe

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)

    def history(
        self, symbol: str, n: int, field: str = "close", *, timeframe: str | None = None
    ) -> list[Decimal]:
        return self._ctx.history(symbol, n, field, timeframe=timeframe or self._tf)

    def bar(
        self, symbol: str, timeframe: str | None = None, *, partial: bool = False
    ) -> Bar | None:
        return self._ctx.bar(symbol, timeframe or self._tf, partial=partial)

    def bars(self, symbol: str, n: int, timeframe: str | None = None) -> list[Bar]:
        return self._ctx.bars(symbol, n, timeframe or self._tf)

    def price(self, symbol: str) -> Decimal | None:
        bar = self._ctx.bar(symbol, self._tf)
        return None if bar is None else bar.close


@dataclass(frozen=True, slots=True)
class NestedReport:
    """One outer order and how the inner executor did.  ``decision_price`` is the last completed
    daily close at the decision; ``shortfall`` is the cash cost of the executed part against it
    (positive = cost, fees excluded), ``opportunity`` marks the unfilled part at the last close
    seen; ``children`` counts the engine orders sent."""

    id: int
    day: date
    symbol: str
    side: str
    quantity: Decimal
    filled: Decimal
    status: str
    decision_price: Decimal
    avg_price: Decimal | None
    shortfall: Decimal
    shortfall_bps: Decimal | None
    opportunity: Decimal
    fees: Decimal
    children: int


@dataclass(frozen=True, slots=True)
class DailyShortfall:
    """Per-day totals over the day's parents: ``shortfall`` (cash), ``notional`` (decision price
    times filled quantity), ``shortfall_bps`` (``None`` without fills), ``fees``, ``orders`` and
    ``unfilled_orders`` (parents with a remainder)."""

    day: date
    shortfall: Decimal
    notional: Decimal
    shortfall_bps: Decimal | None
    fees: Decimal
    orders: int
    unfilled_orders: int


class NestedStrategy(AlgoStrategy):
    """Outer daily strategy ``outer`` executed by the inner algorithm ``algo`` on finer bars.

    ``outer`` is a strategy instance or ``{"name": ..., "params": {...}}`` (any registered
    strategy); ``algo`` is an execution algorithm, a name or a spec (see :func:`algo_from_spec`).
    ``timeframe`` is the outer bar (``"1d"``), ``calendar`` its session calendar (as for
    ``Strategy.informative``), ``tz`` the zone whose calendar date is the day (``"UTC"``;
    ``"Asia/Ho_Chi_Minh"`` for Vietnam), ``carry`` keeps unfinished parents across days.
    ``max_child_qty`` / ``band`` / ``min_quantity`` / ``rules`` are those of
    :class:`~vietquant.backtest.algos.AlgoStrategy`.
    """

    name = "nested"

    def __init__(
        self,
        outer: Strategy | Mapping[str, object],
        algo: object,
        *,
        timeframe: str = "1d",
        calendar: object = None,
        tz: str = "UTC",
        carry: bool = False,
        max_child_qty: Decimal | None = None,
        min_quantity: Decimal = _ZERO,
        band: Decimal | None = None,
        rules: Any = None,
    ) -> None:
        if isinstance(outer, Mapping):
            if "name" not in outer:
                raise ValueError("outer spec needs a 'name'")
            outer = build_strategy(str(outer["name"]), dict(outer.get("params", {})))  # type: ignore[call-overload]
        if not isinstance(outer, Strategy):
            raise ValueError("outer must be a Strategy or a {'name', 'params'} mapping")
        built = algo_from_spec(algo)
        try:
            self._zone = ZoneInfo(tz)
        except Exception:
            raise ValueError(f"unknown time zone {tz!r}") from None
        if not isinstance(carry, bool):
            raise ValueError("carry must be a boolean")
        super().__init__(
            outer,
            built,
            min_quantity=min_quantity,
            max_child_qty=max_child_qty,
            rules=rules,
            band=band,
        )
        self.name = "nested"
        self._params = {
            "outer": {"name": outer.name, "params": outer.params},
            "algo": _algo_spec(built),
            "timeframe": timeframe,
            "tz": tz,
            "carry": carry,
            "max_child_qty": None if max_child_qty is None else str(max_child_qty),
            "min_quantity": str(min_quantity),
            "band": None if band is None else str(band),
        }
        self.timeframe, self.tz, self.carry = timeframe, tz, carry
        self.informative(timeframe, calendar=calendar)
        self._day: date | None = None
        self._decided: dict[int, tuple[date, Decimal]] = {}

    def _day_of(self, ts_ns: int) -> date:
        return from_ns(ts_ns - 1).astimezone(self._zone).date()

    def _daily(self, ctx: Context) -> _DailyContext:
        return _DailyContext(self._wrap(ctx), self.timeframe)

    def on_start(self, ctx: Context) -> None:
        self.parents.clear()
        self._child_parent.clear()
        self._child_filled.clear()
        self._child_qty.clear()
        self._next = 0
        self._day = None
        self._decided = {}
        self.inner.on_start(self._daily(ctx))  # type: ignore[arg-type]

    def on_bar(self, ctx: Context) -> None:
        day = self._day_of(ctx.ts_ns)
        if day != self._day:
            self._day = day
            if not self.carry:
                for pid, parent in list(self.parents.items()):
                    if parent.status == "working":
                        self._cancel_parent(ctx, pid)
            known = set(self.parents)
            daily = self._daily(ctx)
            self.inner.on_bar(daily)  # type: ignore[arg-type]
            for pid, parent in self.parents.items():
                if pid not in known:
                    bar = daily.bar(parent.symbol)
                    price = parent.decision_price if bar is None else bar.close
                    self._decided[pid] = (day, price)
        for parent in list(self.parents.values()):
            if parent.status == "working":
                self._advance(ctx, parent)

    # -- reporting --------------------------------------------------------------------------

    def _report(self, parent: ParentOrder, mark: Decimal | None) -> NestedReport:
        day, decision = self._decided[parent.id]
        avg = parent.notional / parent.filled if parent.filled else None
        sign = parent.side.sign
        shortfall = sign * (avg - decision) * parent.filled if avg is not None else _ZERO
        last = parent.last_close if mark is None else mark
        if last is None:
            last = decision
        bps = sign * (avg - decision) / decision * 10_000 if avg is not None else None
        return NestedReport(
            parent.id,
            day,
            parent.symbol,
            parent.side.value,
            parent.quantity,
            parent.filled,
            parent.status,
            decision,
            avg,
            shortfall,
            bps,
            sign * (last - decision) * parent.remaining,
            parent.fees,
            len(parent.children),
        )

    def nested_reports(self, ctx: Context | None = None) -> list[NestedReport]:
        """One :class:`NestedReport` per outer order, in decision order.  With the last context
        the unfilled remainder is marked at its price, else at the last close the executor saw."""
        out = []
        for parent in self.parents.values():
            mark = None if ctx is None else ctx.price(parent.symbol)
            out.append(self._report(parent, mark))
        return out

    def daily_shortfall(self, ctx: Context | None = None) -> list[DailyShortfall]:
        """Per-day implementation shortfall totals (see :class:`DailyShortfall`)."""
        days: dict[date, list[NestedReport]] = {}
        for report in self.nested_reports(ctx):
            days.setdefault(report.day, []).append(report)
        out = []
        for day in sorted(days):
            rows = days[day]
            cost = sum((r.shortfall for r in rows), _ZERO)
            notional = sum((r.decision_price * r.filled for r in rows), _ZERO)
            out.append(
                DailyShortfall(
                    day,
                    cost,
                    notional,
                    cost / notional * 10_000 if notional else None,
                    sum((r.fees for r in rows), _ZERO),
                    len(rows),
                    sum(1 for r in rows if r.filled < r.quantity),
                )
            )
        return out
