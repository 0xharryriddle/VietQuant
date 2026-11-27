"""Strategy-level time features: higher-timeframe bars, schedules, warm-up, consolidators.

The bar engine (:mod:`vietquant.backtest.engine`) and the runtime bar adapter
(:class:`vietquant.runtime.strategy.BarStrategyAdapter`) both drive one :class:`TimeState` per
run through three calls, so the features behave identically in a backtest and live:

* ``Strategy._vq_start(ctx)`` builds the state (before ``on_start``),
* ``state.before_bar(ctx)`` runs once per timestamp, after the portfolio is marked and before
  ``on_bar`` (feeds frames and consolidators, counts warm-up, fires schedules),
* ``state.on_fill(ctx, fill)`` runs before ``Strategy.on_fill`` (position lifecycle events).

Strategies never touch this module directly; they use ``Strategy.informative`` /
``schedule`` / ``set_warmup`` / ``consolidate`` and the ``timeframe=`` arguments of
:class:`~vietquant.backtest.strategy.Context`.  See ``docs/strategies.md``.

Causality.  A higher-timeframe bar is published only when it is complete: a bar of the base
data closing exactly on the bucket edge completes it at once, otherwise it completes at the
first later step whose time is at or past the edge (or whose bar falls in a later bucket).  The
bar still forming is never returned (``partial=True`` returns what the bars so far make of it,
which uses nothing beyond *now*).  Buckets are those of :func:`vietquant.data.io.resample_bars`
(UTC grid) or, with a ``calendar``, the exchange's sessions
(:class:`vietquant.data.consolidate.TimeBars`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import tzinfo
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.core.domain import Bar, Fill
from vietquant.core.schedule import DateRule, Schedule, TimeRule, at, date_rule_from, every_day
from vietquant.data.bars import FIELDS
from vietquant.data.consolidate import Consolidator, TimeBars
from vietquant.data.io import parse_rule

if TYPE_CHECKING:
    from vietquant.backtest.strategy import Context, Strategy

__all__ = ["DataView", "Informative", "TimeState", "canonical_timeframe"]

Wrap = Callable[["Context"], "Context"]


def canonical_timeframe(timeframe: str) -> str:
    """``"1H"`` -> ``"1h"``; raises ``DataError`` for text that is not ``<n><unit>``."""
    count, unit = parse_rule(timeframe)
    return f"{count}{unit}"


class DataView:
    """Read-only view of market data up to one timestamp: nothing later is reachable.

    ``bar`` / ``last_bar`` / ``history`` / ``view`` / ``rows`` mirror
    :class:`~vietquant.data.bars.MarketData` but are clamped to ``now_ns``; asking for a time
    after it raises ``ValueError``."""

    __slots__ = ("_data", "now_ns")

    def __init__(self, data: Any, now_ns: int) -> None:
        self._data = data
        self.now_ns = now_ns

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(self._data.symbols)

    def _at(self, ts_ns: int | None) -> int:
        if ts_ns is None:
            return self.now_ns
        if ts_ns > self.now_ns:
            raise ValueError("cannot look past the current time")
        return ts_ns

    def bar(self, symbol: str, ts_ns: int | None = None) -> Bar | None:
        """The bar closing exactly at ``ts_ns`` (default: now)."""
        return self._data.bar(symbol, self._at(ts_ns))

    def last_bar(self, symbol: str, ts_ns: int | None = None) -> Bar | None:
        """Latest bar closing at or before ``ts_ns`` (default: now)."""
        return self._data.last_bar(symbol, self._at(ts_ns))

    def history(
        self, symbol: str, n: int, field: str = "close", end_ts_ns: int | None = None
    ) -> list[Decimal]:
        return self._data.history(symbol, self._at(end_ts_ns), n, field)

    def view(self, symbol: str, field: str = "close") -> tuple[list[Decimal], int]:
        """``(column, hi)`` like ``MarketData.view``: ``column[:hi]`` is the visible part (the
        column is shared storage; read only ``[:hi]``)."""
        view = getattr(self._data, "view", None)
        if view is not None:
            return view(symbol, self.now_ns, field)
        column = self._data.history(symbol, self.now_ns, 1 << 31, field)
        return column, len(column)

    def bars(self, symbol: str, n: int | None = None) -> list[Bar]:
        """The latest ``n`` visible bars (all if ``None``) in time order."""
        if n is not None and n < 1:
            raise ValueError("n must be positive")
        view = getattr(self._data, "view", None)
        if view is None:
            return list(self._data.rows(symbol, self.now_ns, n))
        hi = view(symbol, self.now_ns, "close")[1]
        return list(self._data.rows(symbol)[0 if n is None else max(0, hi - n) : hi])

    def rows(self, symbol: str) -> tuple[Bar, ...]:
        """All visible bars of ``symbol`` in time order."""
        return tuple(self.bars(symbol))


# ---------------------------------------------------------------------------------- frames


@dataclass(frozen=True, slots=True)
class Informative:
    """A declared higher timeframe (see ``Strategy.informative``)."""

    timeframe: str
    symbols: tuple[str, ...] | None = None
    calendar: Any = None
    auctions: str = "merge"


def _calendar_for(spec: Informative, symbol: str) -> Any:
    cal = spec.calendar
    if isinstance(cal, Mapping):
        cal = cal.get(symbol)
    if isinstance(cal, str):
        from vietquant.markets import get_market

        cal = get_market(cal)
    return cal


def make_time_bars(spec: Informative, symbol: str) -> TimeBars:
    return TimeBars(
        spec.timeframe,
        symbol=symbol,
        calendar=_calendar_for(spec, symbol),
        auctions=spec.auctions,
    )


class _SymbolFrame:
    __slots__ = ("bars", "cols", "tb")

    def __init__(self, tb: TimeBars) -> None:
        self.tb = tb
        self.bars: list[Bar] = []
        self.cols: dict[str, list[Decimal]] = {f: [] for f in FIELDS}

    def add(self, bar: Bar) -> None:
        self.bars.append(bar)
        for f in FIELDS:
            self.cols[f].append(getattr(bar, f))


class _Frame:
    """Completed bars of one timeframe for the tracked symbols, grown step by step."""

    def __init__(self, spec: Informative) -> None:
        self.spec = spec
        self.series: dict[str, _SymbolFrame] = {}
        self._started = False

    def start(self, symbols: Sequence[str]) -> None:
        names = self.spec.symbols if self.spec.symbols is not None else tuple(symbols)
        unknown = sorted(set(names) - set(symbols))
        if unknown:
            raise ValueError(f"informative({self.spec.timeframe!r}): unknown symbols {unknown}")
        self.series = {s: _SymbolFrame(make_time_bars(self.spec, s)) for s in names}
        self._started = True

    def advance(self, ts: int, data: Any, symbols: Sequence[str]) -> None:
        if not self._started:
            self.start(symbols)
        for symbol, sf in self.series.items():
            bar = data.bar(symbol, ts)
            if bar is not None:  # first, so a bar on the edge joins the bucket it closes
                for done in sf.tb.update_all(bar):
                    sf.add(done)
            done_bar = sf.tb.on_time(ts)  # then close buckets whose edge has passed
            if done_bar is not None:
                sf.add(done_bar)

    def get(self, symbol: str) -> _SymbolFrame:
        try:
            return self.series[symbol]
        except KeyError:
            if not self._started:
                return _SymbolFrame(make_time_bars(self.spec, symbol))  # nothing fed yet
            raise ValueError(
                f"symbol {symbol!r} is not tracked by timeframe {self.spec.timeframe!r}"
            ) from None


# -------------------------------------------------------------------------------- the state


@dataclass(slots=True)
class _Owner:
    strategy: Strategy
    wrap: Wrap
    lifecycle: bool = False


@dataclass(slots=True)
class _Sched:
    owner: _Owner
    schedule: Schedule
    fn: Callable[[Context], object]
    prev: int | None = None


@dataclass(slots=True)
class _Cons:
    owner: _Owner
    symbol: str
    consolidator: Consolidator
    handler: Callable[[Context, Bar], object]
    sticky: bool = False


@dataclass(slots=True)
class WarmupSpec:
    bars: int = 0
    timeframe: str | None = None


def check_warmup(n: object, timeframe: str | None) -> WarmupSpec:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("warm-up must be a non-negative integer number of bars")
    return WarmupSpec(n, None if timeframe is None else canonical_timeframe(timeframe))


def make_schedule(
    date_rule: DateRule | str | None,
    time_rule: TimeRule | str | None,
    *,
    calendar: object = None,
    tz: tzinfo | None = None,
) -> Schedule:
    rule = every_day() if date_rule is None else date_rule_from(date_rule)
    when = at(time_rule) if isinstance(time_rule, str) else time_rule
    return Schedule(rule, when, calendar, tz)


_LIFECYCLE = ("on_open_position", "on_close_position", "on_increased", "on_reduced")


class TimeState:
    """Per-run state shared by a strategy and the strategies it wraps (see the module doc)."""

    def __init__(self) -> None:
        self.owners: list[_Owner] = []
        self.frames: dict[str, _Frame] = {}
        self.schedules: list[_Sched] = []
        self.consolidators: list[_Cons] = []
        self.steps = 0
        self._warming: dict[int, bool] = {}
        self.fired: list[tuple[int, int]] = []  # (schedule index, ts_ns), for tests and audits
        self._current_ts: int | None = None
        self._idle = False  # every owner's warm-up is zero bars, as of the last refresh
        self.warm_dirty = True  # a warm-up declaration changed since the last refresh

    # -- registration ----------------------------------------------------------------
    def add_owner(self, strategy: Strategy, wrap: Wrap) -> _Owner:
        owner = _Owner(strategy, wrap)
        cls = type(strategy)
        owner.lifecycle = any(
            getattr(cls, name, None) is not getattr(_base_class(), name) for name in _LIFECYCLE
        )
        self.owners.append(owner)
        self.warm_dirty = True
        return owner

    def owner_of(self, strategy: object) -> _Owner:
        for owner in self.owners:
            if owner.strategy is strategy:
                return owner
        return self.owners[0]

    def add_frame(self, spec: Informative) -> None:
        key = canonical_timeframe(spec.timeframe)
        spec = Informative(key, spec.symbols, spec.calendar, spec.auctions)
        old = self.frames.get(key)
        if old is not None:  # one frame per timeframe: same settings merge, symbols are unioned
            if old.spec.calendar is not spec.calendar or old.spec.auctions != spec.auctions:
                raise ValueError(f"timeframe {key!r} is declared twice with different settings")
            if old.spec.symbols is not None and not old._started:
                merged = (
                    None
                    if spec.symbols is None
                    else tuple(dict.fromkeys(old.spec.symbols + spec.symbols))
                )
                old.spec = Informative(key, merged, spec.calendar, spec.auctions)
            return
        make_time_bars(spec, "PROBE")  # validate rule, calendar and auctions now
        self.frames[key] = _Frame(spec)

    def add_schedule(self, owner: _Owner, schedule: Schedule, fn: Callable[..., object]) -> None:
        self.schedules.append(_Sched(owner, schedule, fn))

    def add_consolidator(
        self,
        owner: _Owner,
        symbol: str,
        consolidator: Consolidator,
        handler: Callable[[Context, Bar], object],
        *,
        sticky: bool = False,
    ) -> None:
        if not isinstance(consolidator, Consolidator):
            raise ValueError("consolidator must implement update/update_all/flush/reset")
        if not callable(handler):
            raise ValueError("handler must be callable")
        self.consolidators.append(_Cons(owner, symbol, consolidator, handler, sticky))

    # -- queries -----------------------------------------------------------------------
    def frame(self, timeframe: str) -> _Frame:
        key = canonical_timeframe(timeframe)
        try:
            return self.frames[key]
        except KeyError:
            raise ValueError(
                f"timeframe {key!r} is not declared: call Strategy.informative({key!r}) "
                "in __init__ or on_start"
            ) from None

    def warming(self, strategy: object = None) -> bool:
        """Whether ``strategy`` (default: the outermost one) is inside its warm-up."""
        owner = self.owner_of(strategy) if strategy is not None else None
        if owner is None:
            return bool(self.owners) and self._warming.get(0, False)
        return self._warming.get(self.owners.index(owner), False)

    # -- per-timestamp hooks -------------------------------------------------------------
    def before_bar(self, ctx: Context) -> None:
        ts = ctx.ts_ns
        self.steps += 1
        data = ctx._data
        if self.frames:
            symbols = ctx.symbols
            for frame in self.frames.values():
                frame.advance(ts, data, symbols)
        warming = self._update_warmup(ts)
        if self.consolidators:
            for cons in self.consolidators:
                self._feed(cons, ctx, ts, data)
        if self.schedules:
            for index, sched in enumerate(self.schedules):
                prev, sched.prev = sched.prev, ts
                if sched.schedule.fires(prev, ts):
                    self.fired.append((index, ts))
                    owner = sched.owner
                    if not self._is_warming(owner):
                        sched.fn(owner.wrap(ctx))
        if warming:
            for i, owner in enumerate(self.owners):
                if self._warming.get(i):
                    hook = getattr(owner.strategy, "on_warmup", None)
                    if hook is not None:
                        hook(owner.wrap(ctx))

    def _is_warming(self, owner: _Owner) -> bool:
        return self._warming.get(self.owners.index(owner), False)

    def _update_warmup(self, ts: int) -> bool:
        """Refresh every owner's warm-up flag; whether any owner is warming up.

        While no owner declares a warm-up the flags stay ``False`` and nothing is recomputed;
        ``set_warmup`` and ``add_owner`` mark the state dirty."""
        if self._idle and not self.warm_dirty:
            return False
        any_warm = False
        idle = True
        for i, owner in enumerate(self.owners):
            strategy = owner.strategy
            spec = strategy._vq_warmup_spec()
            if spec.bars == 0:
                warm = False
            else:
                idle = False
                if spec.timeframe is None:
                    warm = self.steps <= spec.bars
                else:
                    frame = self.frame(spec.timeframe)
                    warm = any(len(sf.bars) < spec.bars for sf in frame.series.values())
            self._warming[i] = warm
            strategy.__dict__["_vq_warm"] = warm
            any_warm = any_warm or warm
        self._idle = idle
        self.warm_dirty = False
        return any_warm

    def _feed(self, cons: _Cons, ctx: Context, ts: int, data: Any) -> None:
        bar = data.bar(cons.symbol, ts)
        out: list[Bar] = []
        c = cons.consolidator
        if bar is not None:
            out.extend(c.update_all(bar))
        on_time = getattr(c, "on_time", None)
        if on_time is not None:
            done = on_time(ts)
            if done is not None:
                out.append(done)
        if out:
            wrapped = cons.owner.wrap(ctx)
            for b in out:
                cons.handler(wrapped, b)

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        for owner in self.owners:
            if not owner.lifecycle:
                continue
            after = ctx.portfolio.position(fill.symbol).quantity
            before = after - fill.signed_quantity
            _dispatch_lifecycle(owner.strategy, owner.wrap(ctx), fill, before, after)


def _dispatch_lifecycle(
    strategy: Strategy, ctx: Context, fill: Fill, before: Decimal, after: Decimal
) -> None:
    if after == 0 and before == 0:
        return
    if before == 0:
        strategy.on_open_position(ctx, fill)
    elif after == 0:
        strategy.on_close_position(ctx, fill)
    elif (after > 0) != (before > 0):  # flipped through zero: close then open the other side
        strategy.on_close_position(ctx, fill)
        strategy.on_open_position(ctx, fill)
    elif abs(after) > abs(before):
        strategy.on_increased(ctx, fill)
    elif abs(after) < abs(before):
        strategy.on_reduced(ctx, fill)


def _base_class() -> Any:
    from vietquant.backtest.strategy import Strategy

    return Strategy
