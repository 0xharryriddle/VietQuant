"""Session dates of daily bars: an explicit label at the ingest boundary, never a guess.

A daily bar belongs to one *session date*, the venue's trading date.  Sources stamp that bar at
different instants, and one instant can name two dates: SSI and vnstock used to stamp a Vietnamese
bar at the next local midnight (17:00 UTC), the data pack at 15:00 Vietnam time (08:00 UTC),
Alpaca at the New York midnight that ends the day, the fund panels at 00:00 UTC.  The bar engine
dates a daily bar by the venue-local date of its stamp, so the 17:00 UTC stamp put every SSI
Friday on a Saturday and the 00:00 UTC stamp every SPY Monday on a Sunday: those bars never
filled.  This module never infers a date from the offset of a stamp; the source *declares* its
label (:class:`DailyLabel`) and :func:`normalize_daily` turns the series into one canonical stamp.

Labels:

* ``"close"``: the stamp lies inside the session date in venue time, normally at the close
  (15:00 Vietnam time, 16:00 New York).  A stamp at local midnight is refused: it could open or
  end a day.
* ``"end"``: the stamp ends the vendor's day bar, either its start (a local midnight) plus
  24 hours or the next local midnight; the session is the day that ends there.
* ``"start"``: the stamp is the local midnight that opens the session date (a date column
  localized with ``tz=``).
* ``"utc_date"``: the UTC calendar date of the stamp is the session date (00:00 UTC labels).

Canonical stamp (:func:`daily_close`): the venue's daily close on the session date, in the venue's
own time zone, so a DST change moves the UTC instant and never the date.  The venue-local date of
the stamp and of the instant before it are both the session date (the engine's daily and intraday
dating agree), and the day's prices are final by then:

* ``vn`` and ``vn.*``: 15:00 Asia/Ho_Chi_Minh (08:00 UTC).  HOSE and VN30F end at 14:45, HNX
  (post-close PLO) and UPCoM at 15:00; it is also the data pack's stamp.
* ``us`` and ``us.*``: 16:00 America/New_York, the official close.  Extended-hours prints can
  still change a vendor's day volume until 20:00, not its prices.
* ``futures.cme`` and ``futures.cme.*``: 16:00 America/Chicago, the CME Globex daily close
  (the grains' day session ends earlier on the same date, at 13:20).
* ``fx`` and ``fx.*``: 17:00 America/New_York, where the FX trade date rolls.
* ``crypto`` and ``crypto.*``: 23:59:59.999999 UTC, the last microsecond of a 24/7 day.

Another venue needs ``close=`` (a venue whose calendar trades all day uses the last microsecond of
its local day).  A data set whose venues close at different instants is on several clocks: the
bar engine runs daily bars only on one clock (no two stamps closer than 20 hours), which
:func:`mixed_daily_clocks` checks.  :func:`off_calendar_daily` lists daily bars the engine would
date on a day that is not a trade date of the venue
(:meth:`~vietquant.markets.base.TradingCalendar.is_trade_date`: no CME bar on a Sunday or a
holiday, whose sessions CME books on the next business day).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from enum import StrEnum
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from vietquant.core.domain import NS_PER_DAY, NS_PER_SECOND, Bar, from_ns, to_ns

if TYPE_CHECKING:
    from vietquant.data.bars import MarketData
    from vietquant.markets.base import MarketRules, TradingCalendar

    Venue = MarketRules | str

__all__ = [
    "DAILY_GAP_NS",
    "DailyLabel",
    "SessionError",
    "clock_break",
    "daily_bar_starts",
    "daily_clock",
    "daily_close",
    "daily_close_ns",
    "daily_symbols",
    "mixed_daily_clocks",
    "next_trade_date_span",
    "normalize_daily",
    "off_calendar_daily",
    "session_date",
    "trade_date_span",
    "venue_close",
]

#: The bar engine reads a run as daily when no two timestamps are closer than this
#: (``vietquant.backtest.venue.DAILY_GAP_NS``).
DAILY_GAP_NS = 20 * 3600 * NS_PER_SECOND

# (market id or id family, IANA zone, local close stamp); see the module notes.
_CLOSES: tuple[tuple[str, str, time], ...] = (
    ("vn", "Asia/Ho_Chi_Minh", time(15, 0)),
    ("us", "America/New_York", time(16, 0)),
    ("futures.cme", "America/Chicago", time(16, 0)),
    ("fx", "America/New_York", time(17, 0)),
    ("crypto", "UTC", time.max),
)
_NS_PER_US = 1000
_HOUR_NS = 3600 * NS_PER_SECOND


class DailyLabel(StrEnum):
    """What the timestamp of a daily bar says about its session date (see the module notes)."""

    CLOSE = "close"
    END = "end"
    START = "start"
    UTC_DATE = "utc_date"


class SessionError(ValueError):
    """Daily bars whose session date is unreadable, repeated, off the venue calendar or on two
    clocks."""


def daily_clock(market: Venue, *, close: time | None = None) -> tuple[tzinfo, time]:
    """``(zone, local time)`` at which the daily bars of ``market`` are stamped.

    ``market`` is a :class:`~vietquant.markets.base.MarketRules`, a registry id such as
    ``"vn.hose"`` or a family of the table in the module notes (``"vn"``, ``"us"``,
    ``"futures.cme"``, ``"fx"``, ``"crypto"``).  ``close`` replaces the local time.  A venue
    outside the table whose calendar has sessions needs ``close``; one that trades all day is
    stamped at the last microsecond of its local day.  Raises :class:`SessionError`."""
    rules = None if isinstance(market, str) else market
    market_id = market if rules is None else getattr(rules, "id", None)
    if not isinstance(market_id, str):
        raise TypeError("market must be MarketRules or a market id")
    entry = _entry(market_id)
    if entry is not None and (rules is None or _zone_key(rules.calendar.tz) == entry[0]):
        zone: tzinfo = ZoneInfo(entry[0])
        local: time | None = entry[1]
    else:
        calendar = (rules if rules is not None else _resolve(market_id)).calendar
        zone = calendar.tz
        local = None if calendar.regular else time.max
    if close is not None:
        if not isinstance(close, time) or close.tzinfo is not None:
            raise TypeError("close must be a naive datetime.time (local to the venue)")
        local = close
    if local is None:
        raise SessionError(
            f"no daily close is known for market {market_id!r}; pass close= (its local time)"
        )
    return zone, local


def daily_close(day: date, market: Venue, *, close: time | None = None) -> datetime:
    """The UTC instant that stamps the daily bar of session ``day`` on ``market``."""
    zone, local = daily_clock(market, close=close)
    return datetime.combine(day, local, tzinfo=zone).astimezone(UTC)


def daily_close_ns(day: date, market: Venue, *, close: time | None = None) -> int:
    """:func:`daily_close` in UTC nanoseconds."""
    return to_ns(daily_close(day, market, close=close))


def session_date(ts_ns: int, label: DailyLabel | str, tz: tzinfo) -> date:
    """The session date a stamp names under ``label`` in the venue zone ``tz``.

    Raises :class:`SessionError` for a stamp the label cannot read: a ``"close"`` stamp at local
    midnight, a ``"start"`` stamp that is not a local midnight, an ``"end"`` stamp that is
    neither 24 hours after a local midnight nor at one."""
    kind = _label(label)
    if kind is DailyLabel.UTC_DATE:
        return from_ns(ts_ns).date()
    local = from_ns(ts_ns).astimezone(tz)
    whole_us = ts_ns % _NS_PER_US == 0
    midnight = whole_us and local.time() == time(0)
    if kind is DailyLabel.CLOSE:
        if midnight:
            raise SessionError(
                f"{_iso(ts_ns)} is a local midnight in {_zone_key(tz)}: a 'close' stamp there "
                "could open or end a day; declare 'start' or 'end'"
            )
        return local.date()
    if kind is DailyLabel.START:
        if not midnight:
            raise SessionError(
                f"{_iso(ts_ns)} is not a local midnight in {_zone_key(tz)}; a 'start' stamp "
                "opens its session date"
            )
        return local.date()
    opened = from_ns(ts_ns - NS_PER_DAY).astimezone(tz)
    if whole_us and opened.time() == time(0):  # start + 24 h, also across a DST change
        return opened.date()
    if midnight:  # the next local midnight
        return local.date() - timedelta(days=1)
    raise SessionError(
        f"{_iso(ts_ns)} is neither 24 h after a local midnight nor at one in {_zone_key(tz)}; "
        "an 'end' stamp closes the vendor's day bar"
    )


def normalize_daily(
    bars: Iterable[Bar],
    label: DailyLabel | str,
    market: Venue | Mapping[str, Venue],
    *,
    close: time | None = None,
    off_calendar: str = "raise",
) -> list[Bar]:
    """Daily ``bars`` restamped at :func:`daily_close` of their session date (symbol, then time).

    ``label`` declares how the source stamps its bars; ``market`` is the venue (rules or registry
    id) or a mapping ``symbol -> venue``.  Raises :class:`SessionError` for: a stamp the label
    cannot read (:func:`session_date`); two bars of one symbol in one session; a ``"close"``
    series on two clocks (its stamps share neither one venue-local time of day nor one UTC time
    of day; the venue's own close of a half day counts as its regular close) or a
    ``"utc_date"`` series on two UTC times of day; and, with ``off_calendar="raise"``, a session
    date that is not a trade date of the venue.  ``off_calendar="keep"`` restamps such bars too
    (the engine never fills them); ``"drop"`` leaves them out."""
    kind = _label(label)
    if off_calendar not in ("raise", "keep", "drop"):
        raise ValueError("off_calendar must be 'raise', 'keep' or 'drop'")
    by_symbol: dict[str, list[Bar]] = defaultdict(list)
    for bar in bars:
        by_symbol[bar.symbol].append(bar)
    out: list[Bar] = []
    for symbol in sorted(by_symbol):
        rules = _rules_of(market, symbol)
        zone, local = daily_clock(rules, close=close)
        calendar = rules.calendar
        series = sorted(by_symbol[symbol], key=lambda b: b.ts_ns)
        try:
            days = [session_date(b.ts_ns, kind, calendar.tz) for b in series]
        except SessionError as exc:
            raise SessionError(f"{symbol}: {exc}") from None
        for i in range(1, len(days)):
            if days[i] == days[i - 1]:
                raise SessionError(
                    f"{symbol}: two bars for session {days[i]} ({_iso(series[i - 1].ts_ns)} "
                    f"and {_iso(series[i].ts_ns)})"
                )
        broken = clock_break([b.ts_ns for b in series], kind, calendar, local)
        if broken is not None:
            raise SessionError(
                f"{symbol}: stamps on two clocks ({_iso(series[0].ts_ns)} and "
                f"{_iso(series[broken].ts_ns)}); restamp one source at a time"
            )
        for day, bar in zip(days, series, strict=True):
            if not calendar.is_trade_date(day):
                if off_calendar == "raise":
                    raise SessionError(
                        f"{symbol}: the bar stamped {_iso(bar.ts_ns)} reads as {day} "
                        f"({day:%A}) under {kind.value!r}, not a trade date of {rules.id}; "
                        "check the label or pass off_calendar='keep'"
                    )
                if off_calendar == "drop":
                    continue
            stamp = to_ns(datetime.combine(day, local, tzinfo=zone))
            out.append(bar if stamp == bar.ts_ns else replace(bar, ts_ns=stamp))
    return out


def mixed_daily_clocks(data: MarketData) -> str | None:
    """Why daily bars would run as intraday bars, else ``None``.

    The bar engine reads a run as daily only when no two stamps of the merged timeline are closer
    than :data:`DAILY_GAP_NS`.  When every symbol is daily on its own (fewer than a third of its
    gaps are shorter; two bars a session give a half, less with bars missing) but the merged
    timeline has a closer pair, the bars sit on two clocks: two sources of one venue, or venues
    that close at different instants.  The message names the pair.  Linear in the number of
    bars."""
    daily = False
    for symbol in data.symbols:
        rows = data.rows(symbol)
        if len(rows) < 2:
            continue
        if not _daily_rows(rows):
            return None  # an intraday symbol: the run is intraday by design
        daily = True
    if not daily:
        return None
    timeline = data.timeline
    for a, b in zip(timeline, timeline[1:], strict=False):
        if b - a < DAILY_GAP_NS:
            first = ", ".join(s for s in data.symbols if data.bar(s, a) is not None)
            second = ", ".join(s for s in data.symbols if data.bar(s, b) is not None)
            return (
                f"daily bars on two clocks: {first} at {_iso(a)} and {second} at {_iso(b)} are "
                f"{(b - a) / _HOUR_NS:.1f} h apart, so the engine would run them as intraday "
                "bars; restamp each source at its venue close "
                "(vietquant.data.sessions.normalize_daily) or put the venues on one clock"
            )
    return None


def daily_symbols(
    data: MarketData, calendars: Mapping[str, TradingCalendar] | None = None
) -> frozenset[str]:
    """The symbols of a run with intraday bars whose own bars are daily (or coarser): at least
    three bars, every gap at least :data:`DAILY_GAP_NS`, at least one bar with a range (``high >
    low``) and all stamped on one clock: with a calendar in ``calendars`` one local or UTC time of
    day or the venue's close (:func:`clock_break`), without one a UTC time of day that moves by
    one hour at most (16:00 New York across a clock change).  A symbol whose bars are all one
    price (a stock that only prints in the closing auction) has that price at its stamp and
    stays intraday, as does one that prints only now and then."""
    out = []
    for symbol in data.symbols:
        rows = data.rows(symbol)
        if (
            len(rows) < 3
            or all(b.high == b.low for b in rows)
            or any(b.ts_ns - a.ts_ns < DAILY_GAP_NS for a, b in zip(rows, rows[1:], strict=False))
        ):
            continue
        stamps = [b.ts_ns for b in rows]
        calendar = None if calendars is None else calendars.get(symbol)
        if calendar is not None:
            if clock_break(stamps, None, calendar, None) is None:
                out.append(symbol)
            continue
        clocks = sorted({t % NS_PER_DAY for t in stamps})
        apart = clocks[-1] - clocks[0]
        if len(clocks) == 1 or (len(clocks) == 2 and _HOUR_NS in (apart, NS_PER_DAY - apart)):
            out.append(symbol)
    return frozenset(out)


#: Session phases in which a trading day opens, and those that end it (not the post-close).
_OPENING = ("opening_auction", "continuous")
_CLOSING = ("opening_auction", "continuous", "closing_auction")


def trade_date_span(calendar: TradingCalendar, day: date) -> tuple[int, int] | None:
    """``(opening, close)`` of trade date ``day`` in UTC nanoseconds: the start of its first
    opening-auction or continuous session (on Globex and spot FX the evening before) and the
    end of its own sessions without the post-close (an end of ``time.max`` is 24:00); ``None``
    if ``day`` is not a trade date."""
    sessions = calendar.trade_date_sessions(day)
    opening = next(((d, s) for d, s in sessions if s.phase.value in _OPENING), None)
    own = [s for d, s in sessions if d == day and not s.next_day and s.phase.value in _CLOSING]
    if opening is None or not own:
        return None
    tz = calendar.tz
    start = to_ns(datetime.combine(opening[0], opening[1].start, tz))
    return start, to_ns(max(own, key=lambda s: s.end).ends_at(day, tz))


def next_trade_date_span(
    calendar: TradingCalendar, after_ns: int, *, by: str
) -> tuple[date, int, int] | None:
    """The first trade date ``(day, opening, close)`` whose opening (``by="opening"``) comes at or
    after ``after_ns``, or whose close (``by="close"``) comes more than 1 µs after it (a daily bar
    stamped 23:59:59.999999 is at the close of a day that ends at 24:00); ``None`` within a
    year."""
    day = from_ns(after_ns).astimezone(calendar.tz).date()
    for _ in range(400):
        span = trade_date_span(calendar, day)
        if span is not None and (
            span[0] >= after_ns if by == "opening" else span[1] > after_ns + _NS_PER_US
        ):
            return day, span[0], span[1]
        day += timedelta(days=1)
    return None


def daily_bar_starts(
    stamps: Sequence[int], calendar: TradingCalendar | None
) -> tuple[list[int], list[date | None]]:
    """When each bar of a daily (or coarser) series began, and the trade date it holds.

    ``step`` is the smallest gap between two stamps.  A bar stamped ``s`` holds the first trade
    date not closed by ``s - step`` and began at that date's opening, so stamps at the close, at
    the next local midnight, at 00:00 UTC, at 17:00 New York or at 23:59:59.999999 all read
    alike, a bar after a halt begins on the day it is for and a weekly bar on its Monday.  A bar
    stamped before that opening holds no trade date (``None``): the engine never fills it.
    Without a calendar a bar began at ``s - step`` and holds no date."""
    step = min(b - a for a, b in zip(stamps, stamps[1:], strict=False))
    if calendar is None:
        return [s - step for s in stamps], [None] * len(stamps)
    began: list[int] = []
    held: list[date | None] = []
    for s in stamps:
        found = next_trade_date_span(calendar, s - step, by="close")
        if found is None:
            began.append(s)
            held.append(None)
            continue
        day, opening, _ = found
        began.append(opening)
        held.append(day if opening <= s else None)
    return began, held


def _daily_rows(rows: Sequence[Bar]) -> bool:
    short = sum(b.ts_ns - a.ts_ns < DAILY_GAP_NS for a, b in zip(rows, rows[1:], strict=False))
    return 3 * short < len(rows) - 1


def off_calendar_daily(
    data: MarketData,
    calendars: Mapping[str, TradingCalendar],
    held: Mapping[str, Mapping[int, date | None]] | None = None,
) -> list[str]:
    """Messages on the daily bars the engine dates on a day that is not a trade date of their
    venue (the venue-local date of the stamp); the engine never fills such a bar.  Symbols with
    the same calendar, the same number of such bars and the same first one share one message
    (``"A, B: 3 daily bar(s) each fall on ..."``); a symbol alone keeps its own.  Symbols
    without a calendar are skipped.  ``held`` gives, for the daily symbols of a run with
    intraday bars, the trade date each stamp holds (:func:`daily_bar_starts`); their bars
    without one are the off-calendar ones, and only those symbols are checked."""
    # symbols whose message would read the same: (calendar name, count, first stamp, local day)
    groups: dict[tuple[str, int, int, date], list[str]] = {}
    known = set(data.symbols)
    closed: dict[int, dict[int, date]] = {}  # per calendar: timeline stamps dated off-calendar
    for symbol in sorted(calendars):
        if symbol not in known or (held is not None and symbol not in held):
            continue
        calendar = calendars[symbol]
        if held is not None:
            days = held[symbol]
            bad = [bar.ts_ns for bar in data.rows(symbol) if days.get(bar.ts_ns) is None]
            if bad:
                first = from_ns(bad[0]).astimezone(calendar.tz).date()
                groups.setdefault((calendar.name, len(bad), bad[0], first), []).append(symbol)
            continue
        off = closed.get(id(calendar))
        if off is None:
            off = closed[id(calendar)] = {}
            for ts in data.timeline:
                day = from_ns(ts).astimezone(calendar.tz).date()
                if not calendar.is_trade_date(day):
                    off[ts] = day
        if not off:
            continue
        bad = [bar.ts_ns for bar in data.rows(symbol) if bar.ts_ns in off]
        if bad:
            key = (calendar.name, len(bad), bad[0], off[bad[0]])
            groups.setdefault(key, []).append(symbol)
    out: list[str] = []
    for (name, count, first, day), symbols in groups.items():
        verb = "fall" if len(symbols) == 1 else "each fall"
        out.append(
            f"{', '.join(symbols)}: {count} daily bar(s) {verb} on days that are not trade dates "
            f"of {name} (first {_iso(first)} = {day} {day:%a} local); the engine never fills "
            'them. Check the stamps and declare their label (session="utc_date" for bars '
            "stamped 00:00 UTC of their trade date; vietquant.data.sessions.normalize_daily)"
        )
    return out


def clock_break(
    stamps: Sequence[int],
    label: DailyLabel | str | None,
    calendar: TradingCalendar,
    local: time | None,
) -> int | None:
    """Index of the first stamp off the clock of ``stamps[0]``, else ``None``.

    ``"start"`` and ``"end"`` stamps are checked by :func:`session_date`.  ``"utc_date"`` needs one
    UTC time of day.  ``"close"`` (and ``None``, the engine's own reading) needs one UTC time of
    day or one local time of day in the calendar's zone.  ``local`` (the canonical close, if any)
    and the venue's own close of that date count as one clock too, so DST and half days pass."""
    kind = None if label is None else _label(label)
    if kind in (DailyLabel.START, DailyLabel.END) or len(stamps) < 2:
        return None
    first_utc = stamps[0] % NS_PER_DAY
    utc_break = next((i for i, t in enumerate(stamps) if t % NS_PER_DAY != first_utc), None)
    if utc_break is None or kind is DailyLabel.UTC_DATE:
        return utc_break
    clocks = [_local_clock(t, calendar, local) for t in stamps]
    first, first_closes = clocks[0]
    return next(
        (i for i, (c, closes) in enumerate(clocks) if c != first and not (closes and first_closes)),
        None,
    )


# ------------------------------------------------------------------------------ helpers
def _local_clock(
    ts_ns: int, calendar: TradingCalendar, local: time | None
) -> tuple[tuple[time, int], bool]:
    """The local time of day of a stamp, and whether it is the venue's close of that day."""
    moment = from_ns(ts_ns).astimezone(calendar.tz)
    clock, below_us = moment.time(), ts_ns % _NS_PER_US
    closes = clock == local or clock == venue_close(calendar, moment.date())
    return (clock, below_us), closes and below_us == 0


def venue_close(calendar: TradingCalendar, day: date) -> time | None:
    """The local time at which the last session of ``day`` ends (13:00 on a US half day),
    without the phases after the close and the sessions booked on the next trade date (16:00
    on a CME weekday, not the end of its evening); ``None`` on a day without such sessions."""
    from vietquant.markets.base import Phase

    ends = [
        s.end for s in calendar.sessions(day) if s.phase is not Phase.POST_CLOSE and not s.next_day
    ]
    return max(ends) if ends else None


def _entry(market_id: str) -> tuple[str, time] | None:
    for family, zone, local in _CLOSES:
        if market_id == family or market_id.startswith(family + "."):
            return zone, local
    return None


def _resolve(market_id: str) -> MarketRules:
    from vietquant.markets import resolve_market

    try:
        return resolve_market(market_id)
    except ValueError as exc:
        raise SessionError(str(exc)) from None


def _rules_of(market: Venue | Mapping[str, Venue], symbol: str) -> MarketRules:
    if isinstance(market, Mapping):
        if symbol not in market:
            raise SessionError(f"{symbol}: no market given for this symbol")
        market = market[symbol]
    return _resolve(market) if isinstance(market, str) else market


def _label(label: DailyLabel | str) -> DailyLabel:
    try:
        return DailyLabel(label)
    except ValueError:
        choices = ", ".join(repr(k.value) for k in DailyLabel)
        raise SessionError(f"unknown daily label {label!r}; choose {choices}") from None


def _zone_key(tz: tzinfo) -> str:
    return getattr(tz, "key", None) or str(tz)


def _iso(ts_ns: int) -> str:
    return from_ns(ts_ns).isoformat().replace("+00:00", "Z")
