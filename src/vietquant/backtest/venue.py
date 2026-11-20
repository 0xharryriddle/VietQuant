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
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, tzinfo
from decimal import Decimal

from vietquant.core.domain import NS_PER_SECOND, Bar, OrderType, from_ns
from vietquant.markets.base import MarketRules, Phase

DAILY_GAP_NS = 20 * 3600 * NS_PER_SECOND


@dataclass(slots=True)
class SymbolClock:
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
    _open_seen: bool = False
    lots: list[tuple[date, Decimal]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.rules is not None:
            self.tz = self.rules.calendar.tz

    def advance(self, bar: Bar) -> None:
        """Move to ``bar``: roll the date, then derive the tradability flags."""
        instant = bar.ts_ns if self.daily else bar.ts_ns - 1
        today = from_ns(instant).astimezone(self.tz).date()
        self.rolled = today != self.date
        if self.rolled:
            self.reference = self.last_close
            self.date = today
            self._open_seen = False

    def finish(self, bar: Bar) -> None:
        """Classify ``bar`` (after any ex-date reference rescale) and remember its close."""
        self.locked_up = self.locked_down = False
        rules = self.rules
        if rules is None:
            self.last_close = bar.close
            return
        calendar = rules.calendar
        assert self.date is not None
        if self.daily:
            ok = calendar.is_trading_day(self.date)
            self.cont_ok = self.open_ok = self.close_ok = ok
        else:
            phase = calendar.phase_at(from_ns(bar.ts_ns - 1))
            self.cont_ok = phase is Phase.CONTINUOUS
            opening = phase in (Phase.OPENING_AUCTION, Phase.CONTINUOUS)
            self.open_ok = opening and not self._open_seen
            self._open_seen = self._open_seen or opening
            closing = phase in (Phase.CONTINUOUS, Phase.CLOSING_AUCTION)
            self.close_ok = closing and self._at_day_end(bar)
        tradable = self.cont_ok or self.open_ok or self.close_ok
        if rules.band is not None and self.reference is not None and tradable:
            floor, ceiling = rules.band.limits(self.reference, rules.ticks)
            flat = bar.open == bar.high == bar.low == bar.close
            self.locked_up = flat and bar.close >= ceiling
            self.locked_down = flat and bar.close <= floor
        if tradable:  # closes printed outside trading hours never become a reference price
            self.last_close = bar.close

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
        return self.cont_ok

    # -- settlement ------------------------------------------------------------------

    def sellable(self, held: Decimal) -> Decimal:
        """Long shares that have settled as of the current date."""
        assert self.date is not None
        self.lots = [(d, q) for d, q in self.lots if d > self.date]
        return held - sum((q for _, q in self.lots), Decimal(0))

    def record_buy(self, quantity: Decimal) -> None:
        """Track newly bought long shares until they settle (T+n, ``sell_unsettled`` False)."""
        rules = self.rules
        if rules is None or rules.sell_unsettled or rules.settlement_days == 0 or quantity <= 0:
            return
        assert self.date is not None
        settle = rules.calendar.add_trading_days(self.date, rules.settlement_days)
        self.lots.append((settle, quantity))
