"""Incremental bar ingestion from any ``DataProvider`` into a :class:`~vietquant.lake.Lake`.

Only the parts of the requested range the coverage log (SQLite, in the lake root) holds no
evidence for are requested.  An absent bar is ambiguous: a weekend, a holiday, a lunch break or
a halt looks the same as a bar never published, and an outage, a rate limit or a vendor that has
not published yet also answers with no rows.  The log therefore records what an answer *shows*,
with a status (:data:`~vietquant.lake.catalog.COVERAGE_STATUSES`), never merely what was asked:

* an answer with bars covers the requested range up to its last bar, and past it only up to
  the moment the next bar could be due (by the trading ``calendar`` when one is given, else by
  the bar interval).  With a calendar the range is ``complete`` when every expected session
  has a bar and ``partial`` when some have none; without one it is ``unchecked``;
* an empty answer covers only what the calendar shows closed (a weekend, a holiday, a lunch
  break): status ``closed``, basis ``"calendar <name>"``.  Anything else stays uncovered and
  is asked again on the next run, so an empty answer never becomes a permanent hole.

A fetch next to stored bars also asks again for the last :data:`OVERLAP_BARS` stored bars
before it and the first ones after it (each side within 31 days).  Only answer rows inside the
fetched range are stored.  When the source's prices for the re-asked bars changed (a split or
dividend adjusted backwards after they were stored), the report counts them in
``readjusted_rows`` and a ``history re-adjusted`` warning says where the stored series now has a
seam, instead of joining two price bases silently.  When an answer row takes a stored bar's
place under another stamp (less than 20 hours away for daily bars, less than one interval
for others), the source now stamps its bars on another clock: daily bars are then refused
(``rejected``, nothing stored), because one daily series on two clocks cannot be read by
session date; other bars are stored with a warning naming both clock times.

Every fetch is audited with :func:`vietquant.data.inspect.inspect_bars` before it is stored.  A
failed provider call is reported, never hidden, and records nothing.  The end of the range is
capped at ``now``, so a later run picks up bars that had not closed yet.  A range a person knows
to be closed (a suspension, a delisting) is recorded with :func:`declare_closed` and a stated
basis; ``refresh_before`` and ``refetch`` ask again for what was recorded before.
"""

from __future__ import annotations

import math
import re
import warnings
from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast

from vietquant.adapters.base import AdapterError
from vietquant.core.domain import NS_PER_DAY, from_ns, to_ns
from vietquant.data.provenance import require_complete
from vietquant.data.sessions import DAILY_GAP_NS, venue_close
from vietquant.lake.catalog import _COVERAGE_JOIN_NS, CoverageLog, missing_ranges
from vietquant.lake.store import Lake, LakeError
from vietquant.tables import Table

if TYPE_CHECKING:
    from vietquant.markets.base import TradingCalendar

_COLUMNS = ("symbol", "ts", "open", "high", "low", "close", "volume")
PARTIAL_POLICIES = ("raise", "warn", "drop", "allow")
_INTERVAL = re.compile(r"^(\d+)(s|m|min|h|d|w)$")
_UNIT_NS = {
    "s": 1_000_000_000,
    "m": 60_000_000_000,
    "min": 60_000_000_000,
    "h": 3_600_000_000_000,
    "d": NS_PER_DAY,
    "w": 7 * NS_PER_DAY,
}
#: Worst first: the summary of a requested range is the first of these that any part has.
_SUMMARY_ORDER = ("unknown", "conflict", "partial", "unchecked", "complete")
DECLARED_SOURCE = "declared"
#: Stored bars a fetch that continues a stored series asks for again, to detect a source that
#: re-adjusted its history since they were stored.
OVERLAP_BARS = 3
_OVERLAP_LOOKBACK_NS = 31 * NS_PER_DAY
_PRICES = ("open", "high", "low", "close")
_ONE_US = timedelta(microseconds=1)
#: How a daily stamp names its trading day, in order of preference on a tie: its local day,
#: with a stamp at local midnight ending the day before (``"ending"``); its local day, with a
#: midnight opening the day (``"opening"``); its UTC date (``"utc"``).
_READINGS = ("ending", "opening", "utc")


@dataclass(slots=True)
class SymbolReport:
    """What happened to one symbol.

    ``status`` is ``fetched`` (an answer was recorded), ``up_to_date`` (nothing was asked),
    ``empty`` (every answer was empty where a bar could exist, or no calendar could tell:
    nothing was stored or recorded, and the range is asked again next run), ``rejected`` (strict
    quality gate, or daily bars the source now stamps on another clock than the stored ones;
    see ``error``) or ``failed`` (provider error, see ``error``).  ``coverage`` sums up the whole
    requested range after the run: ``uncovered`` (see ``uncovered``), ``unknown``, ``conflict``,
    ``partial``, ``unchecked``, ``complete`` or ``closed`` (the worst part wins).
    ``missing_sessions`` counts calendar sessions without a bar inside what this run recorded;
    ``changed_rows`` counts stored bars whose values or source this run replaced;
    ``conflicting_sessions`` counts trading days that now hold more than one stored daily bar
    (status ``conflict``); ``readjusted_rows`` counts stored bars asked for again before a
    fetched range whose prices the source has since changed (they are left as stored).
    """

    instrument: str
    status: str
    ranges: list[tuple[datetime, datetime]] = field(default_factory=list)
    fetched_rows: int = 0
    added_rows: int = 0
    quality: dict[str, Any] | None = None
    error: str = ""
    partial_last_bar: bool = False
    coverage: str = ""
    uncovered: list[tuple[datetime, datetime]] = field(default_factory=list)
    missing_sessions: int = 0
    changed_rows: int = 0
    conflicting_sessions: int = 0
    readjusted_rows: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "instrument": self.instrument,
            "status": self.status,
            "ranges": [[a.isoformat(), b.isoformat()] for a, b in self.ranges],
            "fetched_rows": self.fetched_rows,
            "added_rows": self.added_rows,
            "quality": self.quality,
            "error": self.error,
            "partial_last_bar": self.partial_last_bar,
            "coverage": self.coverage,
            "uncovered": [[a.isoformat(), b.isoformat()] for a, b in self.uncovered],
            "missing_sessions": self.missing_sessions,
            "changed_rows": self.changed_rows,
            "conflicting_sessions": self.conflicting_sessions,
            "readjusted_rows": self.readjusted_rows,
        }


@dataclass(slots=True)
class IngestReport:
    provider: str
    interval: str
    start: datetime
    end: datetime
    symbols: list[SymbolReport]

    @property
    def ok(self) -> bool:
        """No symbol failed or was rejected (an ``empty`` answer is retried, not an error)."""
        return all(s.status in ("fetched", "up_to_date", "empty") for s in self.symbols)

    @property
    def rows_added(self) -> int:
        return sum(s.added_rows for s in self.symbols)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "interval": self.interval,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "ok": self.ok,
            "rows_added": self.rows_added,
            "symbols": [s.to_dict() for s in self.symbols],
        }


def _frequency(interval: str) -> str | None:
    match = _INTERVAL.match(interval)
    if match is None:
        return None
    unit = "min" if match[2] == "m" else match[2]
    return f"{match[1]}{unit}"


def _interval_ns(interval: str) -> int | None:
    match = _INTERVAL.match(interval)
    if match is None or int(match[1]) == 0:
        return None
    return int(match[1]) * _UNIT_NS[match[2]]


def _quality(
    table: Table, interval: str, cal: TradingCalendar | None, reading: str
) -> dict[str, Any]:
    """The :func:`~vietquant.data.inspect.inspect_bars` summary of one fetch; with a calendar
    its gaps are the venue's missing sessions, not missing weekdays or same-day steps.

    With a calendar, daily bars are dated by ``reading`` (see :data:`_READINGS`), as the
    coverage of the same fetch dates them: ``"ending"`` judges a stamp at a local midnight one
    microsecond earlier, ``"utc"`` dates each bar by its UTC date."""
    from vietquant.data.inspect import inspect_bars

    session = None
    if cal is not None and _interval_ns(interval) == NS_PER_DAY:
        if reading == "utc":
            session = "utc_date"
        elif reading == "ending":
            stamps = [cast(datetime, ts) for ts in table["ts"]]
            midnight = [ts.astimezone(cal.tz).time() == time.min for ts in stamps]
            ends = [ts - _ONE_US if m else ts for ts, m in zip(stamps, midnight, strict=True)]
            table = Table({**table.to_dict(), "ts": ends})
    summary = inspect_bars(
        table, frequency=_frequency(interval), market=cal, session=session
    ).summary
    return {
        "score": summary["score"],
        "ok": summary["ok"],
        "rows": summary["rows"],
        "missing_bars": summary["missing_bars"],
        "issues": {k: v for k, v in summary["issues"].items() if v},
        "severities": summary["severities"],
    }


# ------------------------------------------------------------------------------ calendar
def _resolve_calendar(calendar: Any) -> TradingCalendar | None:
    """A market id (``"vn.hose"``) or a :class:`~vietquant.markets.base.TradingCalendar`."""
    if calendar is None:
        return None
    from vietquant.markets import base

    if isinstance(calendar, base.TradingCalendar):
        return calendar
    if isinstance(calendar, str):
        from vietquant.markets import get_market
        from vietquant.plugins import PluginError

        try:
            return get_market(calendar).calendar
        except PluginError as exc:
            raise LakeError(f"calendar: {exc}") from None
    raise LakeError("calendar: a market id such as 'vn.hose' or a TradingCalendar")


def _daily_readings(stamps: list[int], cal: TradingCalendar) -> list[str]:
    """The readings (:data:`_READINGS`) that date the daily ``stamps`` (UTC ns) best, in order
    of preference: on the most distinct trade dates of ``cal``, then with the fewest trade
    dates left without a bar between the first and the last.

    One fetch is read one way, from its own bars and the stored bars next to it, so a series
    is judged by its own convention: a close in the session or at the local midnight ending
    the day (``"ending"``), the local midnight opening the day (``"opening"``) or 00:00 UTC of
    the trading date (``"utc"``, which in New York falls on the evening before).  A reading
    that puts two bars on one day, or skips a day across a clock change, is not the series'."""
    tz = cal.tz
    dated = {
        "ending": {from_ns(ns - 1).astimezone(tz).date() for ns in stamps},
        "opening": {from_ns(ns).astimezone(tz).date() for ns in stamps},
        "utc": {from_ns(ns).date() for ns in stamps},
    }
    scores: dict[str, tuple[int, int]] = {}
    for reading, days in dated.items():
        held = {d for d in days if cal.is_trade_date(d)}
        skipped = len(cal.trade_dates(min(held), max(held))) - len(held) if held else 0
        scores[reading] = (len(held), -skipped)
    best = max(scores.values())
    return [reading for reading in _READINGS if scores[reading] == best]


def _daily_windows(
    cal: TradingCalendar, ending: list[tuple[int, int]]
) -> dict[str, list[tuple[int, int]]]:
    """The trading-day windows of each reading, from those of :func:`_windows` (``ending``).

    The others are closed at their start and open at their end, ``[s, e)`` in microseconds,
    written ``(s - join, e - join]`` with the coverage join width, so that the range recorded
    up to a window's start ends just before a bar stamped there and the next fetch starts at
    that bar."""
    join = _COVERAGE_JOIN_NS
    utc = (
        to_ns(datetime.combine(from_ns(s).astimezone(cal.tz).date(), time.min, UTC))
        for s, _ in ending
    )
    return {
        "ending": ending,
        "opening": [(s - join, e - join) for s, e in ending],
        "utc": [(s - join, s + NS_PER_DAY - join) for s in utc],
    }


def _local_ns(day: date, moment: time, tz: tzinfo) -> int:
    return to_ns(datetime.combine(day, moment, tzinfo=tz))


def _windows(
    cal: TradingCalendar, interval_ns: int, lo_ns: int, hi_ns: int
) -> list[tuple[int, int]]:
    """Left-open windows ``(s, e]`` (UTC ns) in which a bar of ``cal`` can be stamped.

    Daily bars: one window per trade date (``cal.is_trade_date``: a day on which a trading day
    ends, so not the CME Sunday evening), from local midnight to the next local midnight, so
    a close stamped in the session (08:00Z for Vietnam), at midnight UTC or at the local
    midnight that ends the day (17:00Z) all fall in their own day.  Intraday bars: each session
    that is not a break, widened by one interval on both sides (bars stamped at their open or
    their close), overlapping windows merged.  Days one either side of ``[lo_ns, hi_ns]`` are
    included so that the range edges are judged correctly.
    """
    tz = cal.tz
    day = from_ns(lo_ns).astimezone(tz).date() - timedelta(days=1)
    last = from_ns(hi_ns).astimezone(tz).date() + timedelta(days=1)
    daily = interval_ns >= NS_PER_DAY
    from vietquant.markets.base import Phase

    out: list[tuple[int, int]] = []
    while day <= last:
        if daily:
            if cal.is_trade_date(day):
                nxt = day + timedelta(days=1)
                out.append((_local_ns(day, time.min, tz), _local_ns(nxt, time.min, tz)))
        else:
            for session in cal.sessions(day):
                if session.phase in (Phase.BREAK, Phase.CLOSED):
                    continue
                out.append(
                    (
                        _local_ns(day, session.start, tz) - interval_ns,
                        to_ns(session.ends_at(day, tz)) + interval_ns,
                    )
                )
        day += timedelta(days=1)
    out.sort()
    if daily:
        return out
    merged: list[tuple[int, int]] = []
    for s, e in out:
        if merged and s < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _cut(
    a: int,
    b: int,
    stamps: list[int],
    interval_ns: int | None,
    windows: list[tuple[int, int]] | None,
) -> int:
    """The last instant of ``[a, b]`` that an answer with bar ``stamps`` is evidence for.

    Up to the last bar the answer speaks for itself.  Past it, the range is covered only while
    no further bar can be due: until the next calendar window opens, or (no calendar) while less
    than one interval has passed.  An empty answer is evidence only for the closed stretch before
    the first window (nothing without a calendar).  ``a - 1`` means nothing is covered.
    """
    last = stamps[-1] if stamps else None
    if last is not None and interval_ns is None:
        return last
    due = a if last is None else last + (interval_ns or 0)
    if due > b:
        return b
    if windows is None:
        return a - 1 if last is None else last
    for s, e in windows:
        if e < due:
            continue
        if s < due:  # ``due`` falls inside (s, e]: a bar is expected after the last one
            return a - 1 if last is None else last
        if s >= b:
            return b
        if last is None and s == a:
            return a - 1  # a window opens right at the start: nothing closed before it
        return s
    return b


def _next_due(last: int, zone: tzinfo, cal: TradingCalendar) -> int:
    """The earliest instant at which the daily bar after the one stamped ``last`` can be due: the
    same clock time one calendar day later in ``zone`` (23 or 25 hours later across a clock
    change).  A bar stamped at its day's close is followed by one at the next day's close, which
    is earlier on a half day (13:00 instead of 16:00 in New York)."""
    due = from_ns(last).astimezone(zone) + timedelta(days=1)
    if zone is cal.tz and due.time() == venue_close(cal, due.date() - timedelta(days=1)):
        early = venue_close(cal, due.date())
        if early is not None and early < due.time():
            due = datetime.combine(due.date(), early, zone)
    return to_ns(due)


def _day_cut(
    a: int,
    b: int,
    stamps: list[int],
    known: list[int],
    days: list[tuple[int, int]],
    zone: tzinfo,
    cal: TradingCalendar,
) -> int:
    """:func:`_cut` for daily bars on trading-day windows ``days`` of ``cal``, for stamps on a
    clock of time zone ``zone``.

    As :func:`_cut`, with two differences.  The next bar is due when :func:`_next_due` says, not
    24 hours later.  A trading day whose bar is already in (fetched now, or stored next to the
    range: ``known``) expects nothing more and is covered like a closed day, so an empty answer
    over the rest of such a day is evidence and is not asked for again on every run.
    """
    last = stamps[-1] if stamps else None
    due = a if last is None else _next_due(last, zone, cal)
    if due > b:
        return b
    held = sorted({*stamps, *known})
    for s, e in days:
        if e < due:
            continue
        if s >= b:
            return b
        if bisect_right(held, e) > bisect_right(held, s):
            continue  # its bar is in
        if s < due:  # ``due`` falls inside (s, e]: a bar is expected after the last one
            return a - 1 if last is None else last
        if last is None and s == a:
            return a - 1  # a day opens right at the start: nothing closed before it
        return s
    return b


def _holes(a: int, c: int, stamps: list[int], windows: list[tuple[int, int]]) -> int:
    """Windows wholly inside ``[a, c]`` that hold no bar stamp (expected sessions missing)."""
    return sum(1 for n in _per_window(a, c, stamps, windows) if n == 0)


def _per_window(a: int, c: int, stamps: list[int], windows: list[tuple[int, int]]) -> list[int]:
    """How many of the sorted ``stamps`` fall in each window wholly inside ``[a, c]``."""
    counts = []
    for s, e in windows:
        if s + 1 < a or e > c:
            continue
        counts.append(bisect_right(stamps, e) - bisect_right(stamps, s))
    return counts


def _summary(
    log: CoverageLog, interval: str, instrument: str, lo: int, hi: int
) -> tuple[str, list[tuple[int, int]]]:
    if hi < lo:
        return "", []
    ranges = [r for r in log.ranges("bars", interval, instrument) if r[1] >= lo and r[0] <= hi]
    gaps = missing_ranges(lo, hi, [(a, b) for a, b, _ in ranges])
    if gaps:
        return "uncovered", gaps
    present = {status for _, _, status in ranges}
    return next((s for s in _SUMMARY_ORDER if s in present), "closed"), []


def _stored_edges(
    lake: Lake, instrument: str, interval: str, a: int, b: int
) -> dict[int, tuple[float, ...]]:
    """The last :data:`OVERLAP_BARS` stored bars before ``a`` and the first ones after ``b``
    (each side within 31 days): UTC ns -> open, high, low, close."""
    before = lake.read_bars(instrument, interval, start=a - _OVERLAP_LOOKBACK_NS, end=a - 1)
    after = lake.read_bars(instrument, interval, start=b + 1, end=b + _OVERLAP_LOOKBACK_NS)
    picked = [(before, i) for i in range(max(0, len(before) - OVERLAP_BARS), len(before))]
    picked += [(after, i) for i in range(min(OVERLAP_BARS, len(after)))]
    return {
        to_ns(cast(datetime, held["ts"][i])): tuple(float(held[c][i]) for c in _PRICES)
        for held, i in picked
    }


def _split_overlap(
    table: Table,
    edges: dict[int, tuple[float, ...]],
    a: int,
    b: int,
    step: int | None,
) -> tuple[Table, int, str, str]:
    """The rows of ``table`` inside ``[a, b]`` (no other row is stored), how many of the
    re-asked stored bars ``edges`` the source changed, the first change in words, and both
    clock times when an answer row outside the range takes the place of a stored bar under
    another stamp (else ``""``).

    A row takes a stored bar's place when it lies less than one ``step`` from it, or for daily
    bars less than 20 hours (two daily stamps that close are on two clocks, as the bar engine
    judges them; one clock stays 23 to 25 hours apart across a clock change).  A row with no
    stored bar in its place proves nothing: the source may hold less history than the lake."""
    stored = sorted(edges)
    reach = DAILY_GAP_NS if step == NS_PER_DAY else (step or 0)
    keep: list[int] = []
    changed, first, clock = 0, "", ""
    for i, ts in enumerate(table["ts"]):
        ns = to_ns(cast(datetime, ts))
        if a <= ns <= b:
            keep.append(i)
            continue
        old = edges.get(ns)
        if old is None:
            k = bisect_right(stored, ns)
            near = [s for s in stored[max(0, k - 1) : k + 1] if abs(s - ns) < reach]
            held = min(near, key=lambda s: abs(s - ns), default=None)
            if held is not None:
                was, now = from_ns(held).time().isoformat(), from_ns(ns).time().isoformat()
                clock = f"{was} UTC stored, {now} UTC at the source now"
            continue
        new = tuple(table[c][i] for c in _PRICES)
        if not all(_same(x, y) for x, y in zip(old, new, strict=True)):
            changed += 1
            if not first:
                side, seam = ("before", a) if ns < a else ("after", b)
                first = (
                    f"close {old[3]:g} stored, {new[3]} now, at {from_ns(ns).isoformat()}; "
                    f"the stored bars {side} {from_ns(seam).isoformat()}"
                )
    kept = Table({c: [table[c][i] for i in keep] for c in table.columns})
    return kept, changed, first, clock


def _same(stored: float, fetched: object) -> bool:
    """A stored price equals a fetched cell (a number within float rounding)."""
    if isinstance(fetched, bool) or not isinstance(fetched, int | float | Decimal):
        return False
    return math.isclose(stored, float(fetched), rel_tol=1e-9)


def _licence_ref(source: str) -> str:
    """The data-catalog key of a registered provider's terms (``adapter:<name>``), else ``""``."""
    from vietquant.adapters import providers

    return f"adapter:{source}" if source in providers.names() else ""


def _check_range(start: datetime, end: datetime) -> None:
    for label, value in (("start", start), ("end", end)):
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise LakeError(f"{label}: expected a timezone-aware datetime")
    if end < start:
        raise LakeError("end precedes start")


# -------------------------------------------------------------------------------- ingest
def ingest_bars(
    provider: Any,
    symbols: list[str] | tuple[str, ...],
    interval: str,
    start: datetime,
    end: datetime,
    lake: Lake,
    *,
    venue: str | None = None,
    strict: bool = False,
    refetch: bool = False,
    now: datetime | None = None,
    partial_last_bar: str = "warn",
    calendar: str | TradingCalendar | None = None,
    refresh_before: datetime | None = None,
) -> IngestReport:
    """Fetch ``[start, end]`` bars of ``symbols`` that the lake holds no evidence for yet.

    ``symbols`` are ``"VENUE:SYMBOL"`` or bare symbols stored under ``venue`` (default: the
    provider's registry name upper-cased, e.g. ``BINANCE``); the provider is always asked for
    the bare symbol.  ``start``/``end`` are timezone-aware.  With ``strict=True`` a fetch whose
    quality report has an error-severity issue is not stored and its range stays uncovered;
    otherwise it is stored and the findings are in the report.  ``now`` is injectable for
    deterministic tests.

    ``calendar`` (a market id such as ``"vn.hose"`` or a ``TradingCalendar``; intraday and
    ``1d`` bars) tells which sessions can hold a bar: an empty answer over a weekend, holiday or
    lunch break is then recorded ``closed``, and an answer with bars ``complete`` or
    ``partial``.  For ``1d`` bars a trading day that now holds more than one stored bar (one
    session stamped two ways, e.g. 17:00Z and 08:00Z) is recorded ``conflict`` with a warning;
    nothing is deleted.  Without a calendar nothing empty is recorded and answers are
    ``unchecked``.  See the module docstring for what an answer covers.

    ``refetch=True`` ignores the coverage log; ``refresh_before`` asks again for the recorded
    ranges whose earliest fetch is older than that instant.  Upserts make both safe, and the
    report counts the stored bars whose values changed (``changed_rows``).

    ``partial_last_bar`` decides what happens when the provider marks the last bar of a fetch as
    fetched before its session closed (``vietquant.data.provenance``): ``"warn"`` (default)
    stores everything and issues a warning, ``"allow"`` stores silently, ``"drop"`` stores all
    but that bar, ``"raise"`` raises ``PartialBarError`` and stores nothing for that fetch.  In
    every case except ``raise`` the range stays *uncovered* in the coverage log, so the next
    run fetches the bar again once it is final (the stored rows are never altered by policy
    ``warn``/``allow``; a later fetch upserts the final values).
    """
    if partial_last_bar not in PARTIAL_POLICIES:
        raise LakeError(f"partial_last_bar must be one of {list(PARTIAL_POLICIES)}")
    _check_range(start, end)
    if not symbols:
        raise LakeError("symbols: give at least one symbol")
    if not callable(getattr(provider, "bars", None)):
        name = getattr(getattr(provider, "info", None), "name", "provider")
        raise LakeError(f"{name} serves no bars (reference and flow providers cannot be ingested)")
    refresh_ns = None
    if refresh_before is not None:
        if not isinstance(refresh_before, datetime) or refresh_before.tzinfo is None:
            raise LakeError("refresh_before: expected a timezone-aware datetime")
        refresh_ns = to_ns(refresh_before)
    start_ns = to_ns(start)
    now_ns = to_ns(now or datetime.now(UTC))
    end_ns = min(to_ns(end), now_ns)
    step = _interval_ns(interval)
    cal = _resolve_calendar(calendar)
    windows: list[tuple[int, int]] | None = None
    day_windows: dict[str, list[tuple[int, int]]] | None = None  # daily bars, per reading
    basis = ""
    if cal is not None:
        if step is None or step > NS_PER_DAY:
            raise LakeError("calendar: coverage checks support intraday and 1d bars only")
        basis = f"calendar {cal.name}"
        windows = _windows(cal, step, start_ns, end_ns) if start_ns <= end_ns else []
        if step == NS_PER_DAY:
            day_windows = _daily_windows(cal, windows)
    source = str(provider.info.name)
    licence_ref = _licence_ref(source)
    default_venue = venue or source.upper()
    log = lake.coverage_log
    reports: list[SymbolReport] = []
    for raw in symbols:
        v, sep, symbol = raw.partition(":")
        if not sep:
            v, symbol = default_venue, raw
        instrument = f"{v}:{symbol}"
        report = SymbolReport(instrument, "up_to_date")
        reports.append(report)
        covered = (
            [] if refetch else log.covered("bars", interval, instrument, fetched_since=refresh_ns)
        )
        gaps = missing_ranges(start_ns, end_ns, covered) if start_ns <= end_ns else []
        tables: list[Table] = []
        fetched_gaps: list[tuple[int, int]] = []
        partial_gaps: list[tuple[int, int]] = []
        readjusted = reclocked = ""
        near: dict[tuple[int, int], list[int]] = {}  # stored bars next to each fetched range
        for a, b in gaps:
            edges = _stored_edges(lake, instrument, interval, a, b)
            near[a, b] = sorted(edges)
            ask_from, ask_to = min([a, *edges]), max([b, *edges])
            try:
                table = provider.bars(symbol, interval, from_ns(ask_from), from_ns(ask_to))
            except AdapterError as exc:
                report.status, report.error = "failed", str(exc)
                break
            if not isinstance(table, Table) or any(c not in table for c in _COLUMNS):
                report.status = "failed"
                report.error = f"provider returned bars without the columns {list(_COLUMNS)}"
                break
            if bool(getattr(getattr(table, "citation", None), "last_bar_partial", False)):
                report.partial_last_bar = True
                if partial_last_bar == "drop":
                    table = Table({c: table[c][:-1] for c in table.columns})
                else:
                    require_complete(table, policy=partial_last_bar)
                partial_gaps.append((a, b))
            table, changed, first, clock = _split_overlap(table, edges, a, b, step)
            if clock and step == NS_PER_DAY:
                report.status = "rejected"
                report.error = (
                    f"the source stamps daily bars on another clock than the stored ones "
                    f"({clock}); storing them would put one series on two clocks. Rebuild it: "
                    "delete its partitions and ingest again"
                )
                report.ranges.append((from_ns(a), from_ns(b)))
                tables.clear()
                fetched_gaps.clear()
                break
            reclocked = reclocked or clock
            report.readjusted_rows += changed
            readjusted = readjusted or first
            tables.append(table)
            fetched_gaps.append((a, b))
            report.ranges.append((from_ns(a), from_ns(b)))
        rows = sum(len(t) for t in tables)
        readings = list(_READINGS)
        days = windows
        if cal is not None and day_windows is not None:
            answered = [to_ns(cast(datetime, ts)) for t in tables for ts in t["ts"]]
            readings = _daily_readings([*answered, *(s for v in near.values() for s in v)], cal)
            days = day_windows[readings[0]]
        rejected = False
        if rows:
            merged = Table({c: [x for t in tables for x in t[c]] for c in _COLUMNS})
            report.fetched_rows = rows
            report.quality = _quality(merged, interval, cal, readings[0])
            if strict and not report.quality["ok"]:
                report.status = "rejected"
                report.error = "quality check found error-severity issues; nothing stored"
                rejected = True
            else:
                stored = Table({**merged.to_dict(), "symbol": [symbol] * rows})
                written = lake.write_bars(stored, v, interval, source)
                report.added_rows, report.changed_rows = written.added, written.changed
        recorded = False
        answers = [] if rejected else list(zip(fetched_gaps, tables, strict=True))
        for (a, b), table in answers:
            if (a, b) in partial_gaps:
                continue  # the last bar was still forming: ask again on the next run
            fetched = (to_ns(cast(datetime, ts)) for ts in table["ts"])
            stamps = sorted(ns for ns in fetched if a <= ns <= b)
            known = near[a, b]
            if cal is None or day_windows is None:
                cut = _cut(a, b, stamps, step, days)
            else:  # readings the bars fit equally well: record only what none of them doubts
                zones = [(day_windows[r], UTC if r == "utc" else cal.tz) for r in readings]
                cut = min(_day_cut(a, b, stamps, known, w, zone, cal) for w, zone in zones)
            if cut < a:
                continue  # an empty answer where a bar could exist: evidence of nothing
            if days is None:
                status = "unchecked"
            elif not stamps:
                status = "closed"
            else:
                holes = _holes(a, cut, sorted({*stamps, *known}), days)
                report.missing_sessions += holes
                status = "partial" if holes else "complete"
                if step == NS_PER_DAY:
                    # bars already stored under another stamp convention share the session
                    held = lake.read_bars(instrument, interval, start=a, end=cut, as_="arrow")
                    kept = sorted(held["ts_event"].to_pylist())
                    doubled = sum(1 for n in _per_window(a, cut, kept, days) if n > 1)
                    if doubled:
                        report.conflicting_sessions += doubled
                        status = "conflict"
            log.add(
                "bars",
                interval,
                instrument,
                a,
                cut,
                source=source,
                now_ns=now_ns,
                status=status,
                licence_ref=licence_ref,
                basis=basis,
            )
            recorded = True
        if report.status == "up_to_date" and fetched_gaps:
            report.status = "fetched" if rows or recorded else "empty"
        if report.readjusted_rows:
            warnings.warn(
                f"{instrument}: history re-adjusted: {report.readjusted_rows} stored bar(s) asked "
                f"for again now have other prices at the source ({readjusted} keep the old "
                "basis, so the series has a seam there). Ingest the whole range again with "
                "refetch=True to store one basis",
                UserWarning,
                stacklevel=2,
            )
        if reclocked:
            warnings.warn(
                f"{instrument}: the source now stamps its bars on another clock ({reclocked}): "
                "no re-asked bar matched a stored one, so the re-adjustment check could not run "
                "and the new bars do not line up with the stored ones",
                UserWarning,
                stacklevel=2,
            )
        if report.conflicting_sessions:
            warnings.warn(
                f"{instrument}: {report.conflicting_sessions} trading day(s) now hold more than "
                "one daily bar, the trace of two timestamp conventions (for example 17:00Z and "
                "08:00Z for one Vietnamese session). Nothing was removed; recorded as 'conflict'. "
                "Rebuild the series: delete its partitions and ingest again with refetch=True",
                UserWarning,
                stacklevel=2,
            )
        summary, uncovered = _summary(log, interval, instrument, start_ns, end_ns)
        report.coverage = summary
        report.uncovered = [(from_ns(a), from_ns(b)) for a, b in uncovered]
    return IngestReport(source, interval, start, end, reports)


def declare_closed(
    lake: Lake,
    symbols: list[str] | tuple[str, ...],
    interval: str,
    start: datetime,
    end: datetime,
    *,
    basis: str,
    venue: str | None = None,
    now: datetime | None = None,
) -> list[str]:
    """Record ``[start, end]`` of each symbol as ``closed`` because a person says so.

    This is the override for a stretch no calendar knows: a suspension, the days after a
    delisting, an exchange outage.  ``basis`` must say why (an exchange notice, a decision
    number); it is stored with the range (source ``declared``) and shown by
    :meth:`Lake.coverage`.  A range in which the lake already holds a bar of that symbol cannot
    be closed and raises :class:`LakeError`.  ``symbols`` are ``"VENUE:SYMBOL"`` or bare
    symbols with ``venue``.  Returns the instruments recorded.
    """
    reason = basis.strip() if isinstance(basis, str) else ""
    if not reason:
        raise LakeError("basis: say why the range is closed (an exchange notice, a halt)")
    _check_range(start, end)
    if not symbols:
        raise LakeError("symbols: give at least one symbol")
    instruments = []
    for raw in symbols:
        v, sep, symbol = raw.partition(":")
        if not sep:
            if not venue:
                raise LakeError(f"{raw}: give VENUE:SYMBOL or a venue")
            v, symbol = venue, raw
        instrument = f"{v}:{symbol}"
        held = len(lake.read_bars(instrument, interval, start=start, end=end))
        if held:
            raise LakeError(
                f"{instrument}: the lake holds {held} bar(s) between {start.isoformat()} and "
                f"{end.isoformat()}; a closed range holds none"
            )
        instruments.append(instrument)
    now_ns = to_ns(now or datetime.now(UTC))
    for instrument in instruments:
        lake.coverage_log.add(
            "bars",
            interval,
            instrument,
            to_ns(start),
            to_ns(end),
            source=DECLARED_SOURCE,
            now_ns=now_ns,
            status="closed",
            basis=reason,
        )
    return instruments
