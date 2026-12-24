"""Streaming consolidators: time, tick, volume, dollar, imbalance, run, Renko and range bars.

A *consolidator* turns a stream of ticks (or of finer bars) into bars one input at a time, so
the same object builds bars in research, in a backtest and from a live feed::

    bars = VolumeBars(10_000, symbol="VN30F1M")
    for tick in feed:
        bar = bars.update(tick)
        if bar is not None:
            ...                      # a completed bar
    last = bars.flush()              # the partial bar at the end of the data

Every consolidator implements :class:`Consolidator`: ``update(x) -> Bar | None``,
``update_all(x) -> list[Bar]`` (a single input can complete several bars: Renko bricks, or a
late input that closes one time bar and immediately another), ``peek()`` (the bar in progress),
``flush()`` and ``reset()``.  ``update`` returns the oldest completed bar and queues any others,
which ``drain()`` returns; use ``update_all`` when you cannot lose bars.  After a bar completes,
``info`` holds its :class:`BarInfo` (tick count, buy/sell volume, dollar volume, first/last tick
time and, for imbalance and run bars, the threshold that closed it).

Inputs.  A *tick* is a :class:`Tick`, a ``(ts_ns, price, volume[, side[, auction]])`` tuple, a
mapping with ``ts_ns``/``ts``, ``price``, ``volume``/``quantity``/``size``, optional ``side`` /
``aggressor`` and ``auction`` keys, or any object with those attributes (for example
:class:`vietquant.market.book.Trade`).  ``side`` is ``+1`` buy / ``-1`` sell
(also :class:`vietquant.core.domain.Side` or ``"buy"``/``"sell"``); when absent the **tick
rule** signs the trade (sign of the price change; an unchanged price repeats the previous
sign; the first trade is a buy).  Prices become exact ``Decimal`` (floats through ``str``).
:class:`vietquant.core.domain.Bar` inputs are accepted too: time bars aggregate them
(``open/high/low/close/volume``), every other consolidator treats a bar as one trade at its
close.  Timestamps must be non-decreasing.

Auction prints.  With ``calendar`` (a ``MarketRules`` or ``TradingCalendar``) a tick inside an
opening or closing auction session is an auction print, as is a tick flagged ``auction=True``.
Information bars default to ``auctions="include"``; ``"exclude"`` drops them (auction prints
are not sequential order flow, so they distort imbalance and run bars and the tick rule).

Information-driven bars (López de Prado, *Advances in Financial Machine Learning*, ch. 2):

* tick / volume / dollar bars close once ``threshold`` ticks / units / currency have traded
  (:class:`CountBars`, :class:`VolumeBars`, :class:`DollarBars`); a bar closes on the tick that
  reaches the threshold, never splitting a trade, so every bar is at or above the threshold and
  minimal.
* imbalance bars (:class:`ImbalanceBars`) close when the absolute signed imbalance
  ``|theta| = |sum b_t w_t|`` reaches ``E[T] * |E[b w]|``; run bars (:class:`RunBars`) when the
  longer of the buy and sell runs ``max(sum_{b=+1} w, sum_{b=-1} w)`` reaches ``E[T] *
  max(E[w+], E[w-])``.  ``w`` is 1 (tick), the volume, or price x volume x ``multiplier`` (dollar).
  ``E[T]`` is the EWMA of previous bars' tick counts and the expectations are EWMAs of the previous
  bars' per-tick means, ``alpha = 2 / (span + 1)``; the first bar uses ``expected_ticks`` and
  ``expected_imbalance``.

Price-driven bars: :class:`RenkoBars` (fixed bricks) and :class:`RangeBars` (high - low).

Limits: information bars span sessions and days (cut them yourself with :meth:`flush` at the
close if you need session-pure bars); an imbalance estimate near zero closes bars after a
single tick (the known weakness of AFML's scheme; see ``min_ticks``); exchanges that do not
publish the aggressor side are signed by the tick rule only, which is a heuristic; time-bar
inputs that straddle a session boundary are assigned by their closing instant.  Stdlib only.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from vietquant.core.domain import NS_PER_SECOND, Bar, Side, from_ns, to_ns
from vietquant.data.io import _bucket_close, parse_rule
from vietquant.markets.base import Phase, TradingCalendar
from vietquant.tables import Table

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules

_AUCTION_PHASES = frozenset({Phase.OPENING_AUCTION, Phase.CLOSING_AUCTION})
_UNIT_NS = {"s": NS_PER_SECOND, "min": 60 * NS_PER_SECOND, "h": 3600 * NS_PER_SECOND}
_ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class Tick:
    """One trade print; ``side`` is ``+1`` buyer-, ``-1`` seller-initiated, ``0`` unknown."""

    ts_ns: int
    price: Decimal
    volume: Decimal = _ZERO
    side: int = 0
    auction: bool = False


@dataclass(frozen=True, slots=True)
class BarInfo:
    """Statistics of a completed bar (see the module docstring)."""

    n_ticks: int
    buy_volume: Decimal | None
    sell_volume: Decimal | None
    dollar_volume: Decimal
    t_start_ns: int
    t_end_ns: int
    threshold: float | None = None


@runtime_checkable
class Consolidator(Protocol):
    """Anything that turns a stream of inputs into bars."""

    def update(self, x: object) -> Bar | None: ...

    def update_all(self, x: object) -> list[Bar]: ...

    def flush(self) -> Bar | None: ...

    def reset(self) -> None: ...


def _decimal(value: object, name: str) -> Decimal:
    if isinstance(value, Decimal):
        out = value
    elif isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    elif isinstance(value, int | float | str):
        out = Decimal(str(value))
    else:
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    if not out.is_finite():
        raise ValueError(f"{name} must be finite")
    return out


def _side(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, Side):
        return value.sign
    if isinstance(value, str):
        key = value.strip().lower()
        if key in {"buy", "b", "bid", "1", "+1"}:
            return 1
        if key in {"sell", "s", "ask", "-1"}:
            return -1
        if key in {"", "0", "unknown", "u", "none"}:
            return 0
        raise ValueError(f"unknown trade side {value!r}")
    if isinstance(value, int | float) and not isinstance(value, bool):
        return (value > 0) - (value < 0)
    raise ValueError(f"unknown trade side {value!r}")


def _ts_ns(value: object) -> int:
    if isinstance(value, datetime):
        return to_ns(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError(f"timestamp must be integer nanoseconds or a datetime, got {value!r}")


def as_tick(x: object) -> Tick:
    """Normalise a tick-like input (see the module docstring) to a :class:`Tick`."""
    if isinstance(x, Tick):
        return x
    if isinstance(x, Mapping):

        def get(*names: str) -> Any:
            for k in names:
                if k in x:
                    return x[k]
            return None

        ts, price = get("ts_ns", "ts", "timestamp"), get("price")
        vol, side, auction = (
            get("volume", "quantity", "size"),
            get("side", "aggressor"),
            get("auction"),
        )
    elif isinstance(x, tuple | list):
        if not 3 <= len(x) <= 5:
            raise ValueError("a tick tuple is (ts_ns, price, volume[, side[, auction]])")
        ts, price, vol = x[0], x[1], x[2]
        side = x[3] if len(x) > 3 else None
        auction = x[4] if len(x) > 4 else None
    else:
        ts = getattr(x, "ts_ns", None)
        ts = ts if ts is not None else getattr(x, "ts", None)
        price = getattr(x, "price", None)
        vol = next((getattr(x, k) for k in ("volume", "quantity", "size") if hasattr(x, k)), None)
        side = getattr(x, "side", None) if hasattr(x, "side") else getattr(x, "aggressor", None)
        auction = getattr(x, "auction", None)
    if ts is None or price is None or vol is None:
        raise ValueError(f"cannot read a tick from {x!r}")
    p, v = _decimal(price, "price"), _decimal(vol, "volume")
    if not p > 0:
        raise ValueError("tick price must be positive")
    if v < 0:
        raise ValueError("tick volume must be nonnegative")
    return Tick(_ts_ns(ts), p, v, _side(side), bool(auction))


class _Acc:
    """OHLCV and flow statistics of the bar in progress."""

    __slots__ = (
        "buy",
        "close",
        "dollar",
        "high",
        "low",
        "n",
        "open",
        "sell",
        "signed",
        "t0",
        "t1",
        "vol",
    )

    def __init__(self, tick: Tick, signed: bool) -> None:
        self.open = self.high = self.low = self.close = tick.price
        self.vol = _ZERO
        self.buy = _ZERO
        self.sell = _ZERO
        self.dollar = _ZERO
        self.n = 0
        self.t0 = self.t1 = tick.ts_ns
        self.signed = signed

    def add(self, tick: Tick, sign: int) -> None:
        p = tick.price
        if p > self.high:
            self.high = p
        if p < self.low:
            self.low = p
        self.close = p
        self.vol += tick.volume
        self.dollar += p * tick.volume
        if sign > 0:
            self.buy += tick.volume
        else:
            self.sell += tick.volume
        self.n += 1
        self.t1 = tick.ts_ns


class _Base:
    """Shared plumbing: pending queue, ordering check, flush/reset, bar assembly."""

    def __init__(self, symbol: str | None = None) -> None:
        self.symbol = symbol or "UNKNOWN"
        self.info: BarInfo | None = None
        self.infos: list[BarInfo] = []
        self._new_infos: list[BarInfo] = []
        self._pending: deque[Bar] = deque()
        self._last_ts: int | None = None

    # -- public API ---------------------------------------------------------------------
    def update_all(self, x: object) -> list[Bar]:
        self._new_infos = []
        bars = self._push(x)
        self.infos = self._new_infos
        out = list(self._pending)
        self._pending.clear()
        out.extend(bars)
        return out

    def update(self, x: object) -> Bar | None:
        out = self.update_all(x)
        if not out:
            return None
        self._pending.extend(out[1:])
        return out[0]

    def drain(self) -> list[Bar]:
        out = list(self._pending)
        self._pending.clear()
        return out

    def feed(self, inputs: Iterable[object], *, flush: bool = True) -> list[Bar]:
        """Push every input and return all completed bars (plus the partial one if ``flush``)."""
        out: list[Bar] = []
        for x in inputs:
            out.extend(self.update_all(x))
        if flush:
            tail = self.flush()
            if tail is not None:
                out.append(tail)
        return out

    def flush(self) -> Bar | None:
        raise NotImplementedError

    def reset(self) -> None:
        self._pending.clear()
        self.info = None
        self._last_ts = None
        self._reset()

    # -- hooks ----------------------------------------------------------------------------
    def _push(self, x: object) -> list[Bar]:
        raise NotImplementedError

    def _reset(self) -> None:
        raise NotImplementedError

    def _emit_info(self, info: BarInfo) -> None:
        self.info = info
        self._new_infos.append(info)

    def _order(self, ts_ns: int) -> None:
        if self._last_ts is not None and ts_ns < self._last_ts:
            raise ValueError("consolidator inputs must have non-decreasing timestamps")
        self._last_ts = ts_ns

    def _bar(self, acc: _Acc, ts_ns: int) -> Bar:
        return Bar(self.symbol, ts_ns, acc.open, acc.high, acc.low, acc.close, acc.vol)


# ---------------------------------------------------------------------------------- time bars
class TimeBars(_Base):
    """Time bars from ticks or finer bars, optionally aware of the trading sessions.

    ``rule`` is ``<n><unit>`` with unit ``s``, ``min``, ``h``, ``d`` (and ``w``/``mo`` without a
    calendar).  Bars are stamped with their *close* edge, a bar covers ``(edge - period, edge]``
    for bar inputs and ``[edge - period, edge)`` for ticks, and empty buckets produce no bar,
    exactly like :func:`vietquant.data.io.resample_bars` (the batch oracle: streaming and batch
    agree bar for bar when the buckets are the same).

    With ``calendar`` (``MarketRules`` or ``TradingCalendar``) buckets are aligned to the start
    of each *session* in the exchange's local time and a bucket never crosses a session end: a
    5-minute bar on HOSE closes at 11:30 even if it started at 11:28, and the 13:00 bar starts
    fresh, so nothing spans the lunch break.  Inputs outside any session (the break, closed
    hours) are skipped and counted in ``skipped``.  ``auctions`` says what to do with auction
    sessions: ``"separate"`` (default) makes each its own single bar (ATO and ATC are one bar
    each), ``"exclude"`` drops them, ``"merge"`` treats them like continuous trading.  For
    ``d`` the bucket is the trade date (its included sessions, closing at the end of its last own
    session; a session marked ``next_day``, such as the CME Sunday evening, goes to the next trade
    date's bar).  A bar input that closes exactly on its bucket edge completes the bar immediately;
    otherwise a bar completes when an input of a later bucket arrives, ``on_time`` advances the
    clock without data, and ``flush`` emits the partial bar stamped at its nominal close edge.
    """

    def __init__(
        self,
        rule: str,
        *,
        symbol: str | None = None,
        calendar: MarketRules | TradingCalendar | None = None,
        auctions: str = "separate",
    ) -> None:
        super().__init__(symbol)
        self.count, self.unit = parse_rule(rule)
        if auctions not in {"separate", "exclude", "merge"}:
            raise ValueError("auctions must be 'separate', 'exclude' or 'merge'")
        cal = getattr(calendar, "calendar", calendar)
        if cal is not None and not isinstance(cal, TradingCalendar):
            raise ValueError("calendar must be a MarketRules or TradingCalendar")
        if cal is not None and self.unit in {"w", "mo"}:
            raise ValueError("calendar-aware time bars support s, min, h and d only")
        if cal is not None and self.unit == "d" and self.count != 1:
            raise ValueError("calendar-aware daily bars support only 1d")
        self.calendar: TradingCalendar | None = cal
        self.auctions = auctions
        self.skipped = 0
        self._key: object = None
        self._edge = 0
        self._acc: _Acc | None = None
        self._n_inputs = 0
        self._last_edge: int | None = None

    def _reset(self) -> None:
        self._key, self._edge, self._acc, self._n_inputs = None, 0, None, 0
        self._last_edge = None
        self.skipped = 0

    # -- bucketing ---------------------------------------------------------------------
    def _bucket(self, instant_ns: int, close_like: int) -> tuple[object, int] | None:
        if self.calendar is None:
            edge = _bucket_close(close_like, self.count, self.unit)
            return edge, edge
        cal = self.calendar
        local = from_ns(instant_ns).astimezone(cal.tz)
        day = local.date()
        sessions = [s for s in cal.sessions(day) if self._included(s.phase)]
        if not sessions:
            return None
        if self.unit == "d":
            # a day bucket: the trade date, closing at the end of its last own session (a daily
            # stamp: 23:59:59.999999 for a day that trades until 24:00); a session booked on the
            # next trade date (the Globex Sunday evening) builds that date's bar
            clock = local.time()
            session = next((s for s in sessions if s.contains(clock)), None)
            if session is None:
                return None
            if session.next_day:
                day = cal.next_trade_date(day)
                sessions = [s for s in cal.sessions(day) if self._included(s.phase)]
            own = [s for s in sessions if not s.next_day]
            end = self._local_ns(day, own[-1].end, cal)
            return day, end
        clock = local.time()
        for idx, s in enumerate(sessions):
            if not s.contains(clock):
                continue
            end = to_ns(s.ends_at(day, cal.tz))
            if s.phase in _AUCTION_PHASES or s.phase is Phase.POST_CLOSE:
                if self.auctions == "separate":
                    return (day, idx, 0), end
            start = self._local_ns(day, s.start, cal)
            step = self.count * _UNIT_NS[self.unit]
            k = (instant_ns - start) // step
            return (day, idx, k), min(start + (k + 1) * step, end)
        return None

    def _included(self, phase: Phase) -> bool:
        if phase in (Phase.BREAK, Phase.CLOSED, Phase.PRE_OPEN):
            return False
        if phase in _AUCTION_PHASES or phase is Phase.POST_CLOSE:
            return self.auctions != "exclude"
        return True

    @staticmethod
    def _local_ns(day: date, clock: time, cal: TradingCalendar) -> int:
        return to_ns(datetime.combine(day, clock, tzinfo=cal.tz))

    # -- updates -------------------------------------------------------------------------
    def _push(self, x: object) -> list[Bar]:
        if isinstance(x, Bar):
            ts, is_bar = x.ts_ns, True
            self._symbol_from(x)
        else:
            tick = as_tick(x)
            ts, is_bar = tick.ts_ns, False
        self._order(ts)
        found = self._bucket(ts - 1 if is_bar else ts, ts if is_bar else ts + 1)
        if found is None:
            self.skipped += 1
            return []
        key, edge = found
        out: list[Bar] = []
        if self._acc is not None and key != self._key:
            out.append(self._close())
        if self._acc is None:
            first = Tick(ts, x.open if is_bar else tick.price)  # type: ignore[union-attr]
            self._acc = _Acc(first, signed=not is_bar)
            self._key, self._edge = key, edge
            self._n_inputs = 0
        acc = self._acc
        if is_bar:
            b: Bar = x  # type: ignore[assignment]
            acc.high = max(acc.high, b.high)
            acc.low = min(acc.low, b.low)
            acc.close = b.close
            acc.vol += b.volume
            acc.dollar += b.close * b.volume
            acc.n += 1
            acc.t1 = ts
            if ts == self._edge:
                out.append(self._close())
        else:
            sign = tick.side if tick.side else 1
            acc.add(tick, sign)
            if not tick.side:
                acc.signed = False
        return out

    def _symbol_from(self, bar: Bar) -> None:
        if self.symbol == "UNKNOWN":
            self.symbol = bar.symbol

    def _close(self) -> Bar:
        acc = self._acc
        assert acc is not None
        bar = self._bar(acc, self._edge)
        known = acc.signed
        self._emit_info(
            BarInfo(
                acc.n,
                acc.buy if known else None,
                acc.sell if known else None,
                acc.dollar,
                acc.t0,
                acc.t1,
            )
        )
        self._acc, self._key = None, None
        return bar

    def on_time(self, ts_ns: int) -> Bar | None:
        """Advance the clock: close the bar in progress if ``ts_ns`` is at or past its edge."""
        self._order(ts_ns)
        if self._acc is not None and ts_ns >= self._edge:
            return self._close()
        return None

    def peek(self) -> Bar | None:
        """The bar in progress (stamped at its nominal close), or ``None``."""
        return None if self._acc is None else self._bar(self._acc, self._edge)

    def flush(self) -> Bar | None:
        return None if self._acc is None else self._close()


# ------------------------------------------------------------------------- tick-driven bars
class _TickBars(_Base):
    """Tick, volume, dollar, imbalance and run bars share this loop."""

    def __init__(
        self,
        *,
        symbol: str | None = None,
        calendar: MarketRules | TradingCalendar | None = None,
        auctions: str = "include",
    ) -> None:
        super().__init__(symbol)
        if auctions not in {"include", "exclude"}:
            raise ValueError("auctions must be 'include' or 'exclude'")
        cal = getattr(calendar, "calendar", calendar)
        if cal is not None and not isinstance(cal, TradingCalendar):
            raise ValueError("calendar must be a MarketRules or TradingCalendar")
        self.calendar: TradingCalendar | None = cal
        self.auctions = auctions
        self.excluded = 0
        self._acc: _Acc | None = None
        self._last_price: Decimal | None = None
        self._last_sign = 1
        self._closing_threshold: float | None = None

    def _reset(self) -> None:
        self._acc = None
        self._last_price = None
        self._last_sign = 1
        self.excluded = 0
        self._reset_state()

    def _reset_state(self) -> None:
        return None

    def _as_tick(self, x: object) -> Tick:
        if isinstance(x, Bar):
            if self.symbol == "UNKNOWN":
                self.symbol = x.symbol
            return Tick(x.ts_ns, x.close, x.volume)
        return as_tick(x)

    def _is_auction(self, tick: Tick) -> bool:
        if tick.auction:
            return True
        return (
            self.calendar is not None
            and self.calendar.phase_at(from_ns(tick.ts_ns)) in _AUCTION_PHASES
        )

    def _sign(self, tick: Tick) -> int:
        if tick.side:
            sign = tick.side
        elif self._last_price is None or tick.price == self._last_price:
            sign = self._last_sign
        else:
            sign = 1 if tick.price > self._last_price else -1
        self._last_price, self._last_sign = tick.price, sign
        return sign

    def _push(self, x: object) -> list[Bar]:
        tick = self._as_tick(x)
        self._order(tick.ts_ns)
        if self.auctions == "exclude" and self._is_auction(tick):
            self.excluded += 1
            return []
        sign = self._sign(tick)
        if self._acc is None:
            self._acc = _Acc(tick, signed=True)
            self._begin()
        self._acc.add(tick, sign)
        if self._done(tick, sign):
            return [self._finish()]
        return []

    def _finish(self) -> Bar:
        acc = self._acc
        assert acc is not None
        bar = self._bar(acc, acc.t1)
        self._emit_info(
            BarInfo(acc.n, acc.buy, acc.sell, acc.dollar, acc.t0, acc.t1, self._closing_threshold)
        )
        self._on_close(acc)
        self._acc = None
        return bar

    def peek(self) -> Bar | None:
        """The partial bar so far, stamped at its last tick."""
        return None if self._acc is None else self._bar(self._acc, self._acc.t1)

    def flush(self) -> Bar | None:
        if self._acc is None:
            return None
        acc = self._acc
        bar = self._bar(acc, acc.t1)
        self._emit_info(BarInfo(acc.n, acc.buy, acc.sell, acc.dollar, acc.t0, acc.t1, None))
        self._acc = None
        self._abandon()
        return bar

    # hooks
    def _begin(self) -> None:
        return None

    def _done(self, tick: Tick, sign: int) -> bool:
        raise NotImplementedError

    def _on_close(self, acc: _Acc) -> None:
        return None

    def _abandon(self) -> None:
        return None


class CountBars(_TickBars):
    """Tick bars: close after every ``n`` ticks (or input bars)."""

    def __init__(self, n: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        self.n = n

    def _done(self, tick: Tick, sign: int) -> bool:
        assert self._acc is not None
        self._closing_threshold = float(self.n)
        return self._acc.n >= self.n


class VolumeBars(_TickBars):
    """Volume bars: close on the tick that brings the bar's volume to ``threshold``."""

    def __init__(self, threshold: Decimal | float | str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.threshold = _decimal(threshold, "threshold")
        if not self.threshold > 0:
            raise ValueError("threshold must be positive")

    def _done(self, tick: Tick, sign: int) -> bool:
        assert self._acc is not None
        self._closing_threshold = float(self.threshold)
        return self._acc.vol >= self.threshold


class DollarBars(_TickBars):
    """Dollar (value) bars: close once ``sum price * volume * multiplier >= threshold``."""

    def __init__(
        self,
        threshold: Decimal | float | str,
        *,
        multiplier: Decimal | float | str = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.threshold = _decimal(threshold, "threshold")
        self.multiplier = _decimal(multiplier, "multiplier")
        if not self.threshold > 0 or not self.multiplier > 0:
            raise ValueError("threshold and multiplier must be positive")

    def _done(self, tick: Tick, sign: int) -> bool:
        assert self._acc is not None
        self._closing_threshold = float(self.threshold)
        return self._acc.dollar * self.multiplier >= self.threshold


_WEIGHTS = ("tick", "volume", "dollar")


class _Expectation(_TickBars):
    """Common state of imbalance and run bars: weights and EWMA expectations."""

    def __init__(
        self,
        kind: str,
        *,
        expected_ticks: float = 100.0,
        expected_imbalance: float | None = None,
        span: int = 10,
        multiplier: float = 1.0,
        min_ticks: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if kind not in _WEIGHTS:
            raise ValueError(f"kind must be one of {_WEIGHTS}")
        if not expected_ticks > 0:
            raise ValueError("expected_ticks must be positive")
        if isinstance(span, bool) or not isinstance(span, int) or span < 1:
            raise ValueError("span must be a positive integer")
        if isinstance(min_ticks, bool) or not isinstance(min_ticks, int) or min_ticks < 1:
            raise ValueError("min_ticks must be a positive integer")
        if not multiplier > 0:
            raise ValueError("multiplier must be positive")
        if expected_imbalance is None:
            if kind != "tick":
                raise ValueError(f"expected_imbalance is required for {kind} bars")
            expected_imbalance = 0.5
        if not math.isfinite(expected_imbalance) or expected_imbalance == 0:
            raise ValueError("expected_imbalance must be finite and nonzero")
        self.kind, self.span, self.multiplier, self.min_ticks = (
            kind,
            span,
            float(multiplier),
            min_ticks,
        )
        self.alpha = 2.0 / (span + 1.0)
        self._init = (float(expected_ticks), float(expected_imbalance))
        self._reset_state()

    def _weight(self, tick: Tick) -> float:
        if self.kind == "tick":
            return 1.0
        if self.kind == "volume":
            return float(tick.volume)
        return float(tick.price * tick.volume) * self.multiplier

    @property
    def threshold(self) -> float:
        """The threshold the bar in progress must reach."""
        raise NotImplementedError


class ImbalanceBars(_Expectation):
    """Tick / volume / dollar imbalance bars (AFML 2.3.2.1).

    ``theta = sum b_t w_t`` accumulates the signed weight; the bar closes when ``|theta| >=
    E[T] * |E[b w]|`` and at least ``min_ticks`` ticks have arrived.  ``expected_ticks`` and
    ``expected_imbalance`` (``E[b w]`` per tick; for tick bars in ``(-1, 1)``, default 0.5) seed
    the first bar; afterwards ``E[T]`` and ``E[b w]`` are EWMAs (``span``) of the closed bars'
    tick counts and mean signed weight per tick.  ``multiplier`` scales dollar weights (futures).
    """

    def _reset_state(self) -> None:
        self._e_t, self._e_x = self._init
        self._theta = 0.0

    @property
    def threshold(self) -> float:
        return self._e_t * abs(self._e_x)

    def _begin(self) -> None:
        self._theta = 0.0

    def _done(self, tick: Tick, sign: int) -> bool:
        assert self._acc is not None
        self._theta += sign * self._weight(tick)
        self._closing_threshold = self.threshold
        return self._acc.n >= self.min_ticks and abs(self._theta) >= self._closing_threshold

    def _on_close(self, acc: _Acc) -> None:
        a = self.alpha
        self._e_t = a * acc.n + (1 - a) * self._e_t
        self._e_x = a * (self._theta / acc.n) + (1 - a) * self._e_x
        self._theta = 0.0


class RunBars(_Expectation):
    """Tick / volume / dollar run bars (AFML 2.3.2.2).

    The bar closes when ``max(sum_{b=+1} w, sum_{b=-1} w) >= E[T] * max(E[w+], E[w-])`` (and at
    least ``min_ticks`` ticks), with ``E[w+]`` / ``E[w-]`` EWMAs (``span``) of the closed bars'
    buy / sell weight per tick; ``expected_imbalance`` seeds both for the first bar (the
    per-tick weight expected on the longer side; for tick bars default 0.5).
    """

    def _reset_state(self) -> None:
        self._e_t, e = self._init
        self._e_buy = self._e_sell = abs(e)
        self._buy = self._sell = 0.0

    @property
    def threshold(self) -> float:
        return self._e_t * max(self._e_buy, self._e_sell)

    def _begin(self) -> None:
        self._buy = self._sell = 0.0

    def _done(self, tick: Tick, sign: int) -> bool:
        assert self._acc is not None
        w = self._weight(tick)
        if sign > 0:
            self._buy += w
        else:
            self._sell += w
        self._closing_threshold = self.threshold
        theta = max(self._buy, self._sell)
        return self._acc.n >= self.min_ticks and theta >= self._closing_threshold

    def _on_close(self, acc: _Acc) -> None:
        a = self.alpha
        self._e_t = a * acc.n + (1 - a) * self._e_t
        self._e_buy = a * (self._buy / acc.n) + (1 - a) * self._e_buy
        self._e_sell = a * (self._sell / acc.n) + (1 - a) * self._e_sell
        self._buy = self._sell = 0.0


# ------------------------------------------------------------------------ price-driven bars
class RenkoBars(_Base):
    """Renko bricks of fixed ``brick`` size (price units), built from trade prices.

    The reference is the first price.  An up brick ``[r, r + brick]`` forms when the price
    reaches ``r + brick`` where ``r`` is the previous brick's close; a down brick when it
    reaches ``r - brick``.  A *reversal* needs the price to move back through the previous
    brick's open (two bricks from its close), the classic rule: after an up brick ``[o, c]`` the
    next down brick is ``[o, o - brick]``.  A price jump completes several bricks at once (all
    returned by ``update_all``).  Bricks carry no wicks (``high``/``low`` are open/close).
    Volume since the last brick is attributed to the first brick the input completes, so total
    volume is conserved up to the unfinished brick, which ``flush`` does not emit (a brick is
    only a brick when complete; the pending volume is available as ``pending_volume``).
    """

    def __init__(self, brick: Decimal | float | str, *, symbol: str | None = None) -> None:
        super().__init__(symbol)
        self.brick = _decimal(brick, "brick")
        if not self.brick > 0:
            raise ValueError("brick must be positive")
        self._reset()

    def _reset(self) -> None:
        self._pending.clear()
        self.info = None
        self._last_ts = None
        self._close_ref: Decimal | None = None  # close of the last brick (or first price)
        self._open_ref: Decimal | None = None  # open of the last brick
        self._dir = 0
        self._vol = _ZERO
        self._n = 0
        self._t0: int | None = None

    @property
    def pending_volume(self) -> Decimal:
        return self._vol

    def _push(self, x: object) -> list[Bar]:
        if isinstance(x, Bar):
            if self.symbol == "UNKNOWN":
                self.symbol = x.symbol
            tick = Tick(x.ts_ns, x.close, x.volume)
        else:
            tick = as_tick(x)
        self._order(tick.ts_ns)
        if self._t0 is None:
            self._t0 = tick.ts_ns
        self._vol += tick.volume
        self._n += 1
        price = tick.price
        close_ref, open_ref = self._close_ref, self._open_ref
        if close_ref is None or open_ref is None:  # the first price (both are set together)
            self._close_ref = self._open_ref = price
            return []
        out: list[Bar] = []
        b = self.brick
        while True:
            if price >= close_ref + b and self._dir >= 0:
                o, n_close, d = close_ref, close_ref + b, 1
            elif price <= close_ref - b and self._dir <= 0:
                o, n_close, d = close_ref, close_ref - b, -1
            elif self._dir > 0 and price <= open_ref - b:
                o, n_close, d = open_ref, open_ref - b, -1
            elif self._dir < 0 and price >= open_ref + b:
                o, n_close, d = open_ref, open_ref + b, 1
            else:
                break
            volume, self._vol = self._vol, _ZERO
            n_ticks, self._n = self._n, 0
            t0, self._t0 = self._t0, None
            out.append(
                Bar(self.symbol, tick.ts_ns, o, max(o, n_close), min(o, n_close), n_close, volume)
            )
            self._emit_info(
                BarInfo(
                    n_ticks,
                    None,
                    None,
                    volume * n_close,
                    t0 if t0 is not None else tick.ts_ns,
                    tick.ts_ns,
                )
            )
            open_ref, close_ref, self._dir = o, n_close, d
            self._open_ref, self._close_ref = o, n_close
        return out

    def peek(self) -> Bar | None:
        return None

    def flush(self) -> Bar | None:
        return None


class RangeBars(_TickBars):
    """Range bars: close on the tick that makes ``high - low >= range`` (price units).

    The closing tick belongs to the bar (a gap can make a bar wider than ``range``); the next
    tick opens the next bar.  Sessions and days are not cut.
    """

    def __init__(self, range_: Decimal | float | str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.range = _decimal(range_, "range")
        if not self.range > 0:
            raise ValueError("range must be positive")

    def _done(self, tick: Tick, sign: int) -> bool:
        assert self._acc is not None
        self._closing_threshold = float(self.range)
        return self._acc.high - self._acc.low >= self.range


# ------------------------------------------------------------------------------ batch helper
_KINDS = (
    "time",
    "tick",
    "volume",
    "dollar",
    "tick_imbalance",
    "volume_imbalance",
    "dollar_imbalance",
    "tick_run",
    "volume_run",
    "dollar_run",
    "renko",
    "range",
)


def make_consolidator(
    kind: str, threshold: object, *, symbol: str | None = None, **options: Any
) -> Any:
    """Build the consolidator behind :func:`information_bars` (see it for ``kind``)."""
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}")
    if kind == "time":
        return TimeBars(str(threshold), symbol=symbol, **options)
    if kind == "renko":
        return RenkoBars(threshold, symbol=symbol, **options)  # type: ignore[arg-type]
    if kind == "range":
        return RangeBars(threshold, symbol=symbol, **options)  # type: ignore[arg-type]
    if kind == "tick":
        return CountBars(int(threshold), symbol=symbol, **options)  # type: ignore[call-overload]
    if kind == "volume":
        return VolumeBars(threshold, symbol=symbol, **options)  # type: ignore[arg-type]
    if kind == "dollar":
        return DollarBars(threshold, symbol=symbol, **options)  # type: ignore[arg-type]
    base, _, family = kind.partition("_")
    cls = ImbalanceBars if family == "imbalance" else RunBars
    expected_ticks = float(options.pop("expected_ticks", 100.0))
    if "expected_imbalance" not in options and threshold is not None:
        options["expected_imbalance"] = float(threshold) / expected_ticks  # type: ignore[arg-type]
    return cls(base, expected_ticks=expected_ticks, symbol=symbol, **options)


def _rows(trades: Table | Iterable[object]) -> Iterable[object]:
    if not isinstance(trades, Table):
        return trades
    ts_col = next((c for c in ("ts_ns", "ts", "timestamp") if c in trades), None)
    vol_col = next((c for c in ("volume", "quantity", "size") if c in trades), None)
    if ts_col is None or "price" not in trades or vol_col is None:
        raise ValueError("trades table needs ts (or ts_ns), price and volume (or quantity) columns")
    side_col = next((c for c in ("side", "aggressor") if c in trades), None)
    auction = trades["auction"] if "auction" in trades else None
    return (
        Tick(
            _ts_ns(trades[ts_col][i]),
            _decimal(trades["price"][i], "price"),
            _decimal(trades[vol_col][i], "volume"),
            _side(trades[side_col][i]) if side_col else 0,
            bool(auction[i]) if auction else False,
        )
        for i in range(len(trades))
    )


def information_bars(
    trades: Table | Iterable[object],
    kind: str,
    threshold: object = None,
    *,
    symbol: str | None = None,
    flush: bool = True,
    **options: Any,
) -> Table:
    """Batch-build bars of one ``kind`` from trades (a table or an iterable of tick-likes).

    ``kind`` is one of ``time`` (``threshold`` = rule such as ``"5min"``; pass ``calendar=``),
    ``tick`` (ticks per bar), ``volume``, ``dollar`` (``multiplier=`` for futures),
    ``tick_imbalance`` / ``volume_imbalance`` / ``dollar_imbalance`` and the ``*_run`` kinds
    (``threshold`` = the first bar's expected threshold; ``expected_ticks=``, ``span=``,
    ``min_ticks=``, ``expected_imbalance=`` refine it), ``renko`` (brick size) and ``range``.
    Other keyword options go to the consolidator (``calendar``, ``auctions``).  The partial
    final bar is included unless ``flush=False``.  Columns: ``symbol, ts, open, high, low,
    close, volume, n_ticks, buy_volume, sell_volume, dollar_volume, t_start, t_end, threshold``
    (``buy_volume`` is ``None`` for bars aggregated from bars).  ``ts`` is the bar close.
    """
    cons = make_consolidator(kind, threshold, symbol=symbol, **options)
    rows: list[dict[str, object]] = []

    def add(bar: Bar, info: BarInfo | None) -> None:
        rows.append(
            {
                "symbol": bar.symbol,
                "ts": from_ns(bar.ts_ns),
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
                "n_ticks": info.n_ticks if info else None,
                "buy_volume": info.buy_volume if info else None,
                "sell_volume": info.sell_volume if info else None,
                "dollar_volume": info.dollar_volume if info else None,
                "t_start": from_ns(info.t_start_ns) if info else None,
                "t_end": from_ns(info.t_end_ns) if info else None,
                "threshold": info.threshold if info else None,
            }
        )

    for x in _rows(trades):
        bars = cons.update_all(x)
        for bar, info in zip(bars, cons.infos, strict=True):
            add(bar, info)
    if flush:
        tail = cons.flush()
        if tail is not None:
            add(tail, cons.info)
    columns = (
        "symbol", "ts", "open", "high", "low", "close", "volume", "n_ticks", "buy_volume",
        "sell_volume", "dollar_volume", "t_start", "t_end", "threshold",
    )  # fmt: skip
    return Table.from_rows(rows, columns, name=f"{kind}_bars")


__all__ = [
    "BarInfo",
    "Consolidator",
    "CountBars",
    "DollarBars",
    "ImbalanceBars",
    "RangeBars",
    "RenkoBars",
    "RunBars",
    "Tick",
    "TimeBars",
    "VolumeBars",
    "as_tick",
    "information_bars",
    "make_consolidator",
]
