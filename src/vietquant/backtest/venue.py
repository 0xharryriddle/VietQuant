"""Per-symbol venue state for the bar engine: trading days, phases, price band and settlement.

One :class:`SymbolClock` follows a symbol bar by bar.  It is fed each bar in time order, so
everything it knows (previous close, whether the day's open was already seen) is causal.

Bar dating: *daily* bars (the smallest gap between data timestamps is at least 20 hours) belong to
the calendar date of their close timestamp in the venue timezone, so a daily series must be stamped
inside the trading date (midnight UTC suits Asian venues; a US daily bar stamped 00:00 UTC would
fall on the previous New York date).  *Intraday* bars belong to the date of their last instant
(``ts_ns - 1``).  A symbol without market rules uses UTC dates (only corporate actions need them).

Fill windows, from the venue calendar:

* daily bars: every window is "the date is a trading day";
* intraday bars: market and limit orders fill only in bars whose last instant is in a CONTINUOUS
  phase; ``AT_OPEN`` in the first bar of the day whose last instant is in an OPENING_AUCTION or
  CONTINUOUS phase; ``AT_CLOSE`` in a bar in a CONTINUOUS or CLOSING_AUCTION phase that closes at
  or after the end of the day's last such session (a bar straddling that end never qualifies).

Price band: the reference is the previous bar-date's last close (rescaled on ex-dates), so the first
trading day of a series has no band.  A bar with ``open == high == low == close`` at or beyond the
ceiling is locked up (no sell-side liquidity for buyers); at or below the floor it is locked down.
The venue's ``wide_band`` replaces the band on a symbol's first listing day (when the clock is told
which date that is) and on its first bar after at least ``wide_band_after_days`` missed trading days
(by the venue calendar); both need a reference close, so a series' very first day is never banded.

Dated rules: the clock may follow a :class:`~vietquant.markets.rulebook.Rulebook`.  The rules in
force are resolved from the bar date each time the date rolls, so band, ticks, lots, settlement,
sessions and fees all follow the version of that day.  A ``suspended`` version closes every
window, so orders wait through it like a stock-status suspension (a mover's 2026-12-24/25 on
``hnx_to_hose()``).  When the book never trades again after it
(:func:`~vietquant.markets.rulebook.resumes_on` is ``None``: ``vn.hnx`` from 2026-12-24, when its
shares moved to HOSE) it also sets ``halt``, the refusal of
:func:`~vietquant.markets.rulebook.halt_reason`: the bar engine and the simulated venue reject an
order with it instead of keeping it waiting, also one that was already waiting.

Settlement locks: shares bought on a T+n venue (``sell_unsettled`` False) are locked as a lot until
:func:`~vietquant.markets.vn_history.share_release` of the *trade* date's rules: a release date
and, for the documented Vietnamese stock epochs, a venue-local time (13:00 on T+2 from the trades
of 2022-08-25).  On intraday bars a lot is sellable from the first bar whose last instant is at or
after that time on the release date; daily bars only see the date, so the whole release date is
sellable; other venues release at the start of the date.  Shares released on an earlier date are
never held back.  Sellability is also limited by listing locks (bonus shares that have been
credited but are not yet listed).  A bonus or split scales every lock with the holding
(:meth:`SymbolClock.scale_locks`), so settled plus locked shares stay the shares held.

Boards: besides the fill windows, the clock tells the order boards of
:mod:`vietquant.backtest.boards`
what they need: ``plo_ok`` (the post-close session trades in this bar; every trading day on daily
bars), ``day_close`` with its ceiling / floor lock (the last tradable close of the date, the price a
PLO order fills at) and ``listing_day`` (needs ``new_listing``; negotiated orders are refused).

Day orders: on intraday bars a ``DAY`` order lives for one trading day (:func:`day_order_end`).
With venue sessions the day follows the clock, never the bars: it is the date the order was sent
on, or the next trading day when it was sent on a closed day or after that day's last session in
which it trades, and it ends with that session.  A sparse symbol keeps its order to the close, a
bar of another symbol never ends it, and nothing is carried into the next day.  Without sessions it
is the date of the order's first tradable bar of its own symbol, ended at the next local midnight.
Daily bars keep the one-bar rule (the engines apply it).

Status timeline: with ``statuses`` (``date -> vn_status.Status``) the clock applies the stock's
status each time the date rolls.  A ``SUSPENDED`` day does not trade (every window is closed and
the bar never becomes a reference close); a ``RESTRICTED`` day uses
:func:`~vietquant.markets.vn_status.rules_for_status` (LO / ATO / ATC only, periodic auctions),
and on intraday bars limit orders match in the call-auction phases.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from decimal import ROUND_CEILING, Decimal
from typing import NamedTuple

from vietquant.core.domain import NS_PER_SECOND, Bar, OrderType, Side, from_ns, to_ns
from vietquant.markets.base import MarketRules, Phase, TradingCalendar
from vietquant.markets.rulebook import (
    Rulebook,
    RulebookCoverageError,
    RulebookDateError,
    halt_reason,
    resumes_on,
)
from vietquant.markets.vn_history import share_release
from vietquant.markets.vn_status import (
    PERIODIC_AUCTIONS_FROM,
    RESTRICTED_STATUSES,
    Status,
    rules_for_status,
)

DAILY_GAP_NS = 20 * 3600 * NS_PER_SECOND


def daily_timeline(timeline: Sequence[int]) -> bool:
    """Whether ``timeline`` holds daily bars: no two stamps less than ``DAILY_GAP_NS`` apart.  A
    run dates a daily bar by its stamp and an intraday bar by the instant before it (a bar is
    stamped at its end)."""
    return all(b - a >= DAILY_GAP_NS for a, b in zip(timeline, timeline[1:], strict=False))


# Call-auction phases in which a restricted stock's limit orders can match (the core phase enum
# has no dedicated periodic phase; vn_status.PERIODIC_PHASE is the opening-auction phase).
_CALL_PHASES = frozenset({Phase.OPENING_AUCTION, Phase.CLOSING_AUCTION})
# Phases a DAY order trades in: its trading day ends with the last of them (post-close: PLO only).
_DAY_PHASES = frozenset({Phase.OPENING_AUCTION, Phase.CONTINUOUS, Phase.CLOSING_AUCTION})
_PLO_DAY_PHASES = _DAY_PHASES | {Phase.POST_CLOSE}

# One-slot memo (a tuple swap is atomic, so runs in several threads stay consistent): the clocks
# of all symbols of a bar ask for the local date and time of the same instant.
_LOCAL_DAY: tuple[object, int, date, time] = (None, 0, date.min, time.min)
# (tz, instant ns, local date, local time)


def _set_local_day(value: tuple[object, int, date, time]) -> None:
    global _LOCAL_DAY
    _LOCAL_DAY = value


class Lot(NamedTuple):
    """Bought shares locked until they settle: sellable from ``at`` (venue-local) on ``release``,
    or all of ``release`` when ``at`` is ``None`` (and on daily bars).  ``cycle`` names the rule
    that set the lock (``"T+2 on vn.hose"``) for rejection messages."""

    release: date
    at: time | None
    quantity: Decimal
    cycle: str


def _ends(lot: Lot) -> tuple[date, time]:
    return lot.release, time.min if lot.at is None else lot.at


def _up(quantity: Decimal) -> Decimal:
    return quantity.to_integral_value(rounding=ROUND_CEILING)


def _local_ns(day: date, moment: time, tz: tzinfo) -> int:
    return to_ns(datetime.combine(day, moment, tzinfo=tz))


def day_order_end(
    clock: SymbolClock | None, kind: OrderType, sent_ns: int, bar_ns: int | None
) -> int | None:
    """When an intraday ``DAY`` order of ``kind`` sent (or released) at ``sent_ns`` ends, in UTC
    nanoseconds; ``None`` while that is not known yet.  The caller fixes the result once known.

    With venue sessions (rules whose calendar has regular sessions, fill windows on) the trading
    day is the trade date of the venue-local date of ``sent_ns``, or the next trade date when that
    date is not one or its last own session (not marked ``next_day``) in which ``kind`` trades
    (opening auction, continuous, closing auction; for ``PLO`` also post-close) has ended by
    ``sent_ns``.  The order ends with that session.  An order sent on the close is therefore for
    the next trading day, and one sent on a Globex Sunday evening ends on Monday at 16:00.

    Without sessions (no rules, an always-open calendar, fill windows off) the bars mark the day:
    it is the venue-local date (UTC without rules) of the first bar of the order's own symbol in
    which the order could trade, and the order ends at the next local midnight.  ``bar_ns`` is the
    current timestamp when the order's symbol has a bar in it (its clock already moved to that
    bar), else ``None``."""
    if clock is not None and clock.windows and clock.rules is not None:
        calendar = clock.rules.calendar
        if calendar.regular:
            phases = _PLO_DAY_PHASES if kind is OrderType.PLO else _DAY_PHASES
            tz = clock.tz
            day = from_ns(sent_ns).astimezone(tz).date()
            while True:
                own = [s for s in calendar.sessions(day) if s.phase in phases and not s.next_day]
                if own:
                    end = to_ns(max(own, key=lambda s: s.end).ends_at(day, tz))
                    if sent_ns < end:
                        return end
                day = calendar.next_trade_date(day)
    if bar_ns is None or (clock is not None and not clock.accepts(kind)):
        return None
    tz = UTC if clock is None else clock.tz
    day = from_ns(bar_ns - 1).astimezone(tz).date()
    return _local_ns(day + timedelta(days=1), time.min, tz)


def _close_and_reopening(calendar: TradingCalendar, day: date) -> tuple[int | None, int]:
    """``(close, reopening)`` in UTC ns: the end of ``day``'s own continuous and closing-auction
    sessions and the start of the next opening-auction or continuous session at or after it;
    ``(None, 0)`` on a day without own sessions."""
    tz = calendar.tz
    own = [
        s
        for s in calendar.sessions(day)
        if not s.next_day and s.phase in (Phase.CONTINUOUS, Phase.CLOSING_AUCTION)
    ]
    if not own:
        return None, 0
    close = max(own, key=lambda s: s.end).ends_at(day, tz)
    d = day
    for _ in range(15):
        for s in calendar.sessions(d):
            start = datetime.combine(d, s.start, tz)
            if start >= close and s.phase in (Phase.OPENING_AUCTION, Phase.CONTINUOUS):
                return to_ns(close), to_ns(start)
        d += timedelta(days=1)
    return to_ns(close), to_ns(close)


@dataclass(slots=True)
class SymbolClock:
    """Venue state of one symbol; ``rules`` is the rule set in force on ``date``.

    Pass ``book`` to resolve ``rules`` from a rulebook at every date roll (``rules`` then starts
    as the book's latest version).  ``new_listing(day)`` says whether ``day`` is the symbol's
    first listing day; ``windows=False`` makes every bar tradable (always-open venues)."""

    rules: MarketRules | None
    daily: bool
    tz: tzinfo = UTC
    date: date | None = None
    local_time: time | None = None  # venue-local time of an intraday bar's last instant
    reference: Decimal | None = None
    last_close: Decimal | None = None
    cont_ok: bool = True
    open_ok: bool = True
    close_ok: bool = True
    locked_up: bool = False
    locked_down: bool = False
    rolled: bool = False
    wide: bool = False
    book: Rulebook | None = None
    new_listing: Callable[[date], bool] | None = None
    windows: bool = True
    statuses: Callable[[date], Status] | None = None
    status: Status | None = None
    suspended: bool = False
    halt: str | None = None  # why no order is taken: the book is suspended and never resumes
    matching_only: bool = False
    listing_day: bool = False  # the date is the symbol's first listing day (needs ``new_listing``)
    plo_ok: bool = False  # the post-close session (PLO) trades in this bar
    day_close: Decimal | None = None  # the date's closing price: the last tradable close
    day_locked_up: bool = False  # ... and whether that close was locked at the ceiling
    day_locked_down: bool = False  # ... or at the floor
    # a daily symbol of a run with intraday bars: the trade date each stamp holds, or ``None``
    # for a bar stamped before its trade date opened (``vietquant.data.sessions.daily_bar_starts``)
    held: Mapping[int, date | None] | None = None
    _open_day: date | None = None  # the trade date whose opening bar was seen
    _last_ts: int | None = None  # the stamp of the symbol's previous bar
    _close_window: tuple[date, int | None, int] | None = None  # (date, close, reopening) ns
    _base: MarketRules | None = None
    _status_cache: dict = field(default_factory=dict)
    lots: list[Lot] = field(default_factory=list)
    listing_lots: list[tuple[date, Decimal]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.book is not None:
            self.rules = self.book.latest.rules
        if self.rules is not None:
            self.tz = self.rules.calendar.tz
        self._base = self.rules

    def advance(self, bar: Bar) -> None:
        """Move to ``bar``: roll the date (resolving the rules in force), then flag the day."""
        instant = bar.ts_ns if self.daily else bar.ts_ns - 1
        memo = _LOCAL_DAY
        if memo[0] is self.tz and memo[1] == instant:  # the symbols of one bar share the instant
            today, now = memo[2], memo[3]
        else:
            local = from_ns(instant).astimezone(self.tz)
            today, now = local.date(), local.time()
            _set_local_day((self.tz, instant, today, now))
        if self.held is not None:
            today = self.held.get(bar.ts_ns) or today
        self.local_time = None if self.daily else now
        self.rolled = today != self.date
        if self.rolled:
            previous = self.date
            self.suspended = False
            self.halt = None
            if self.book is not None:
                version = self.book.at(today)
                self.rules = self._base = version.rules
                self.suspended = version.suspended
                self.matching_only = version.matching_only
                if self.suspended and resumes_on(self.book, today) is None:
                    self.halt = halt_reason(self.book.id, version)
            if self.suspended:
                self.status = Status.SUSPENDED
            elif self.statuses is not None and self._base is not None:
                self._apply_status(today)
            else:
                self.status = None
            self.reference = self.last_close
            self.date = today
            self.wide = self._wide_band_today(previous, today)
            self.listing_day = self.new_listing is not None and self.new_listing(today)
            self.day_close = None
            self.day_locked_up = self.day_locked_down = False

    def _apply_status(self, today: date) -> None:
        """Stock status of ``today``: suspended stocks do not trade; restricted ones trade under
        the periodic-auction rules (LO only) of :func:`rules_for_status`."""
        assert self.statuses is not None and self._base is not None
        self.status = status = self.statuses(today)
        self.suspended = status is Status.SUSPENDED
        if self.suspended:
            self.rules = self._base
            return
        key = (id(self._base), status, today >= PERIODIC_AUCTIONS_FROM)
        rules = self._status_cache.get(key)
        if rules is None:
            rules = self._status_cache[key] = (
                rules_for_status(self._base, status, on=today) or self._base
            )
        self.rules = rules

    def _wide_band_today(self, previous: date | None, today: date) -> bool:
        rules = self.rules
        if rules is None or rules.wide_band is None or self.reference is None:
            return False
        if self.new_listing is not None and self.new_listing(today):
            return True
        after = rules.wide_band_after_days
        if after is None or previous is None or (today - previous).days - 1 < after:
            return False
        missed = rules.calendar.trade_dates(previous + timedelta(days=1), today - timedelta(days=1))
        return len(missed) >= after

    def day_limits(self) -> tuple[Decimal, Decimal] | None:
        """The date's ``(floor, ceiling)``; ``None`` without a band or a reference close."""
        rules, reference = self.rules, self.reference
        if rules is None or rules.band is None or reference is None:
            return None
        return rules.limits(reference, wide=self.wide)

    def mtl_rest_price(self, side: Side, price: Decimal) -> Decimal:
        """Where the unfilled part of a market-to-limit order last filled at ``price`` rests."""
        rules = self.rules
        return price if rules is None else rules.mtl_rest_price(side, price, self.day_limits())

    def finish(self, bar: Bar) -> None:
        """Classify ``bar`` (after any ex-date reference rescale) and remember its close."""
        self.locked_up = self.locked_down = False
        self.plo_ok = False
        if self.suspended:  # a suspended stock does not trade, whatever the bar shows
            self.cont_ok = self.open_ok = self.close_ok = False
            return
        rules = self.rules
        if rules is None:
            self.last_close = bar.close
            return
        calendar = rules.calendar
        assert self.date is not None
        if not self.windows:
            self.cont_ok = self.open_ok = self.close_ok = True
        elif self.daily:  # a daily bar is dated by its trade date
            if self.held is None:
                ok = calendar.is_trade_date(self.date)
            else:
                ok = self.held.get(bar.ts_ns) is not None
            self.cont_ok = self.open_ok = self.close_ok = ok
            self.plo_ok = ok
        else:
            phase = calendar.phase_at(from_ns(bar.ts_ns - 1))
            self.cont_ok = phase is Phase.CONTINUOUS or (
                self.status in RESTRICTED_STATUSES and phase in _CALL_PHASES
            )
            self.plo_ok = phase is Phase.POST_CLOSE
            # a session booked on the next trade date (a Globex or FX evening) opens that date
            # and is not part of this date's close
            evening = calendar.rolls_over and self._in_evening(calendar)
            day = calendar.next_trade_date(self.date) if evening else self.date
            opening = phase in (Phase.OPENING_AUCTION, Phase.CONTINUOUS)
            self.open_ok = opening and day != self._open_day
            if opening:
                self._open_day = day
            if calendar.rolls_over:
                self.close_ok = self._holds_close(calendar, bar.ts_ns)
            else:
                closing = phase in (Phase.CONTINUOUS, Phase.CLOSING_AUCTION)
                self.close_ok = closing and self._at_day_end(bar)
        self._last_ts = bar.ts_ns
        tradable = self.cont_ok or self.open_ok or self.close_ok
        # the band matters only to a one-price bar, so it is not computed for the others
        if tradable and bar.high == bar.low and (limits := self.day_limits()) is not None:
            self.locked_up = bar.close >= limits[1]
            self.locked_down = bar.close <= limits[0]
        if tradable:  # closes printed outside trading hours never become a reference price
            self.last_close = self.day_close = bar.close  # the last one of a date is its close
            self.day_locked_up, self.day_locked_down = self.locked_up, self.locked_down

    def _in_evening(self, calendar: TradingCalendar) -> bool:
        """Whether the bar's last instant lies in a session booked on the next trade date."""
        assert self.date is not None and self.local_time is not None
        clock = self.local_time
        for s in calendar.sessions(self.date):
            if s.contains(clock):
                return s.next_day
        return False

    def _holds_close(self, calendar: TradingCalendar, ts_ns: int) -> bool:
        """On a calendar whose evenings open the next trade date: whether the bar ending at
        ``ts_ns`` holds the close of the date's own sessions.  It is the first bar stamped from
        that close up to the reopening (17:00 on Globex and spot FX, the Sunday evening after a
        half day): one stamped at 13:00 holds a 12:15 close, one stamped in the evening does
        not."""
        assert self.date is not None
        window = self._close_window
        if window is None or window[0] != self.date:
            window = self._close_window = (self.date, *_close_and_reopening(calendar, self.date))
        _, close, reopening = window
        if close is None:
            return False
        last = self._last_ts
        return (last is None or last < close) and close <= ts_ns <= reopening

    def _at_day_end(self, bar: Bar) -> bool:
        """Whether ``bar`` ends at or after the close of the date's own sessions."""
        assert self.rules is not None and self.date is not None
        ends = [
            s.end
            for s in self.rules.calendar.sessions(self.date)
            if s.phase in (Phase.CONTINUOUS, Phase.CLOSING_AUCTION)
        ]
        if not ends:
            return False
        local = from_ns(bar.ts_ns).astimezone(self.tz)
        return local.date() > self.date or local.time() >= max(ends)

    def accepts(self, kind: OrderType) -> bool:
        if kind is OrderType.AT_OPEN:
            return self.open_ok
        if kind is OrderType.AT_CLOSE:
            return self.close_ok
        if kind is OrderType.PLO:
            return self.plo_ok
        return self.cont_ok

    # -- settlement and listing locks ----------------------------------------------------

    def _released(self, lot: Lot) -> bool:
        """Whether ``lot`` is sellable in the current bar."""
        assert self.date is not None
        if lot.release != self.date:
            return lot.release < self.date
        return lot.at is None or self.local_time is None or self.local_time >= lot.at

    def _prune(self) -> None:
        """Forget the locks that have ended by the current bar."""
        assert self.date is not None
        self.lots = [lot for lot in self.lots if not self._released(lot)]
        self.listing_lots = [(d, q) for d, q in self.listing_lots if d > self.date]

    def _locked(self) -> Decimal:
        return sum((lot.quantity for lot in self.lots), Decimal(0)) + sum(
            (q for _, q in self.listing_lots), Decimal(0)
        )

    def sellable(self, held: Decimal) -> Decimal:
        """Long shares that are settled and listed as of the current bar."""
        self._prune()
        return held - self._locked()

    @property
    def has_locks(self) -> bool:
        return bool(self.lots or self.listing_lots)

    def lock_reason(self, sold: Decimal, sellable: Decimal) -> str:
        """Why ``sold`` shares cannot be sold when only ``sellable`` are free (call after
        :meth:`sellable`); names the rule and release of the next lot to settle."""
        free = max(sellable, Decimal(0))
        unsettled = bool(self.lots)
        if unsettled and not self.listing_lots:
            lot = min(self.lots, key=_ends)
            when = str(lot.release)
            if lot.at is not None and not self.daily:
                when += f" {lot.at:%H:%M}"
            # the release may fall on a day the rulebook suspends: name the day trading resumes
            opens = lot.release
            if self.book is not None:
                try:
                    opens = resumes_on(self.book, lot.release)
                except (RulebookDateError, RulebookCoverageError):
                    pass  # a day the book cannot resolve only loses the wording, never the run
            if opens is None:
                after = (
                    f"next shares settle on {when}, but {self.book.id} takes no orders from then"  # type: ignore[union-attr]
                )
            elif opens != lot.release:
                after = f"next shares sellable from {opens}, the first trading day after {when}"
            else:
                after = f"next shares sellable from {when}"
            return (
                f"selling {sold} but only {free} shares are settled "
                f"({lot.cycle}, {self.date}; {after})"
            )
        if self.listing_lots and not unsettled:
            until = max(d for d, _ in self.listing_lots)
            return (
                f"selling {sold} but only {free} shares are listed "
                f"(bonus shares list on {until}, {self.date})"
            )
        return f"selling {sold} but only {free} shares are settled and listed ({self.date})"

    def record_buy(self, quantity: Decimal) -> None:
        """Lock newly bought long shares until they settle (T+n, ``sell_unsettled`` False): the
        release of the trade date's rules (:func:`~vietquant.markets.vn_history.share_release`)."""
        rules = self.rules
        if rules is None or rules.sell_unsettled or rules.settlement_days == 0 or quantity <= 0:
            return
        assert self.date is not None
        release = share_release(rules, self.date)
        self.lots.append(
            Lot(release.day, release.at, quantity, f"T+{release.days} on {release.venue}")
        )

    def scale_locks(
        self, ratio: Decimal, before: Decimal, after: Decimal, listing_date: date | None
    ) -> None:
        """A bonus or split on the current ex-date turned ``before`` long shares into ``after``.

        Every share keeps its lock: a lock of ``q`` shares becomes ``ceil(q * ratio)`` (a fraction
        derived from a locked share is never freed by rounding).  When the new shares list after
        today (``listing_date``, ``ratio > 1``) they are locked until then, except those derived
        from a lock that ends later, which stay in that (scaled) lock.  Locks are then capped at
        ``after``, trimming the ones that end first, so settled + locked = ``after``."""
        assert self.date is not None
        self._prune()
        listing = None
        if listing_date is not None and listing_date > self.date and ratio > 1:
            listing = listing_date
        derived = Decimal(0)  # new shares already kept in a scaled lock
        lots: list[Lot] = []
        for lot in self.lots:
            if listing is not None and _ends(lot) <= (listing, time.min):
                lots.append(lot)  # its new shares wait in the listing lock
                continue
            scaled = _up(lot.quantity * ratio)
            derived += scaled - lot.quantity
            lots.append(lot._replace(quantity=scaled))
        listed: list[tuple[date, Decimal]] = []
        for day, q in self.listing_lots:
            if listing is not None and day <= listing:
                listed.append((day, q))
                continue
            scaled = _up(q * ratio)
            derived += scaled - q
            listed.append((day, scaled))
        if listing is not None and after - before - derived > 0:
            listed.append((listing, after - before - derived))
        self.lots, self.listing_lots = lots, listed
        excess = self._locked() - max(after, Decimal(0))
        if excess <= 0:
            return
        kept: list[Lot] = []
        for lot in sorted(self.lots, key=_ends):
            cut = min(lot.quantity, excess)
            excess -= cut
            if lot.quantity > cut:
                kept.append(lot._replace(quantity=lot.quantity - cut))
        trimmed: list[tuple[date, Decimal]] = []
        for day, q in sorted(self.listing_lots):
            cut = min(q, excess)
            excess -= cut
            if q > cut:
                trimmed.append((day, q - cut))
        self.lots, self.listing_lots = kept, trimmed

    def lock_until_listed(self, listing_date: date, quantity: Decimal) -> None:
        """Bonus/split shares credited today stay unsellable until ``listing_date``."""
        assert self.date is not None
        if quantity > 0 and listing_date > self.date:
            self.listing_lots.append((listing_date, quantity))
