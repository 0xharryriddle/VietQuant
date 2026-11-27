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
sessions and fees all follow the version of that day; a T+n release date is computed with the rules
of the *trade* date.  Sellability is also limited by listing locks (bonus shares that have been
credited but are not yet listed).

Boards: besides the fill windows, the clock tells the order boards of
:mod:`vietquant.backtest.boards`
what they need: ``plo_ok`` (the post-close session trades in this bar; every trading day on daily
bars), ``day_close`` with its ceiling / floor lock (the last tradable close of the date, the price a
PLO order fills at) and ``listing_day`` (needs ``new_listing``; negotiated orders are refused).

Status timeline: with ``statuses`` (``date -> vn_status.Status``) the clock applies the stock's
status each time the date rolls.  A ``SUSPENDED`` day does not trade (every window is closed and
the bar never becomes a reference close); a ``RESTRICTED`` day uses
:func:`~vietquant.markets.vn_status.rules_for_status` (LO / ATO / ATC only, periodic auctions),
and on intraday bars limit orders match in the call-auction phases.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, timedelta, tzinfo
from decimal import Decimal

from vietquant.core.domain import NS_PER_SECOND, Bar, OrderType, from_ns
from vietquant.markets.base import MarketRules, Phase
from vietquant.markets.rulebook import Rulebook
from vietquant.markets.vn_status import RESTRICTED_STATUSES, Status, rules_for_status

DAILY_GAP_NS = 20 * 3600 * NS_PER_SECOND
# Call-auction phases in which a restricted stock's limit orders can match (the core phase enum
# has no dedicated periodic phase; vn_status.PERIODIC_PHASE is the opening-auction phase).
_CALL_PHASES = frozenset({Phase.OPENING_AUCTION, Phase.CLOSING_AUCTION})

# One-slot memo (a tuple swap is atomic, so runs in several threads stay consistent): the clocks
# of all symbols of a bar ask for the local date of the same instant.
_LOCAL_DAY: tuple[object, int, date] = (None, 0, date.min)  # (tz, instant ns, local date)


def _set_local_day(value: tuple[object, int, date]) -> None:
    global _LOCAL_DAY
    _LOCAL_DAY = value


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
    listing_day: bool = False  # the date is the symbol's first listing day (needs ``new_listing``)
    plo_ok: bool = False  # the post-close session (PLO) trades in this bar
    day_close: Decimal | None = None  # the date's closing price: the last tradable close
    day_locked_up: bool = False  # ... and whether that close was locked at the ceiling
    day_locked_down: bool = False  # ... or at the floor
    _open_seen: bool = False
    _base: MarketRules | None = None
    _status_cache: dict = field(default_factory=dict)
    lots: list[tuple[date, Decimal]] = field(default_factory=list)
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
            today = memo[2]
        else:
            today = from_ns(instant).astimezone(self.tz).date()
            _set_local_day((self.tz, instant, today))
        self.rolled = today != self.date
        if self.rolled:
            previous = self.date
            if self.book is not None:
                self.rules = self.book.at(today).rules
                self._base = self.rules
            if self.statuses is not None and self._base is not None:
                self._apply_status(today)
            self.reference = self.last_close
            self.date = today
            self._open_seen = False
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
        key = (id(self._base), status)
        rules = self._status_cache.get(key)
        if rules is None:
            rules = self._status_cache[key] = rules_for_status(self._base, status) or self._base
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
        missed = rules.calendar.trading_days(
            previous + timedelta(days=1), today - timedelta(days=1)
        )
        return len(missed) >= after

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
        elif self.daily:
            ok = calendar.is_trading_day(self.date)
            self.cont_ok = self.open_ok = self.close_ok = ok
            self.plo_ok = ok
        else:
            phase = calendar.phase_at(from_ns(bar.ts_ns - 1))
            self.cont_ok = phase is Phase.CONTINUOUS or (
                self.status in RESTRICTED_STATUSES and phase in _CALL_PHASES
            )
            self.plo_ok = phase is Phase.POST_CLOSE
            opening = phase in (Phase.OPENING_AUCTION, Phase.CONTINUOUS)
            self.open_ok = opening and not self._open_seen
            self._open_seen = self._open_seen or opening
            closing = phase in (Phase.CONTINUOUS, Phase.CLOSING_AUCTION)
            self.close_ok = closing and self._at_day_end(bar)
        tradable = self.cont_ok or self.open_ok or self.close_ok
        if rules.band is not None and self.reference is not None and tradable:
            limits = rules.limits(self.reference, wide=self.wide)
            assert limits is not None
            floor, ceiling = limits
            flat = bar.open == bar.high == bar.low == bar.close
            self.locked_up = flat and bar.close >= ceiling
            self.locked_down = flat and bar.close <= floor
        if tradable:  # closes printed outside trading hours never become a reference price
            self.last_close = self.day_close = bar.close  # the last one of a date is its close
            self.day_locked_up, self.day_locked_down = self.locked_up, self.locked_down

    def _at_day_end(self, bar: Bar) -> bool:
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

    def sellable(self, held: Decimal) -> Decimal:
        """Long shares that are settled and listed as of the current date."""
        assert self.date is not None
        self.lots = [(d, q) for d, q in self.lots if d > self.date]
        self.listing_lots = [(d, q) for d, q in self.listing_lots if d > self.date]
        locked = sum((q for _, q in self.lots), Decimal(0))
        return held - locked - sum((q for _, q in self.listing_lots), Decimal(0))

    @property
    def has_locks(self) -> bool:
        return bool(self.lots or self.listing_lots)

    def lock_reason(self, sold: Decimal, sellable: Decimal) -> str:
        """Why ``sold`` shares cannot be sold when only ``sellable`` are free (call after
        :meth:`sellable`)."""
        free = max(sellable, Decimal(0))
        unsettled = bool(self.lots) and self.rules is not None
        if unsettled and not self.listing_lots:
            assert self.rules is not None
            return (
                f"selling {sold} but only {free} shares are settled "
                f"(T+{self.rules.settlement_days} on {self.rules.id}, {self.date})"
            )
        if self.listing_lots and not unsettled:
            until = max(d for d, _ in self.listing_lots)
            return (
                f"selling {sold} but only {free} shares are listed "
                f"(bonus shares list on {until}, {self.date})"
            )
        return f"selling {sold} but only {free} shares are settled and listed ({self.date})"

    def record_buy(self, quantity: Decimal) -> None:
        """Track newly bought long shares until they settle (T+n, ``sell_unsettled`` False)."""
        rules = self.rules
        if rules is None or rules.sell_unsettled or rules.settlement_days == 0 or quantity <= 0:
            return
        assert self.date is not None
        settle = rules.calendar.add_trading_days(self.date, rules.settlement_days)
        self.lots.append((settle, quantity))

    def lock_until_listed(self, listing_date: date, quantity: Decimal) -> None:
        """Bonus/split shares credited today stay unsellable until ``listing_date``."""
        assert self.date is not None
        if quantity > 0 and listing_date > self.date:
            self.listing_lots.append((listing_date, quantity))
