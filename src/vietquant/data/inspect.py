"""Data-quality inspection of OHLCV bars, tolerant of rows that :class:`Bar` would reject.

``inspect_bars`` accepts :class:`MarketData`, a sequence of :class:`Bar`, or a raw table
(:class:`Table`, pandas/polars/Arrow frame, mapping of columns).  Raw rows are never turned
into ``Bar`` objects, so bad rows (high below low, zero prices, text in a price cell) are
reported as issues instead of raising.  Everything is standard library.
"""

from __future__ import annotations

import math
import statistics
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.core.domain import Bar, from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.frames import (
    DataError,
    _column,
    _datetime,
    _localize,
    _naive,
    _names,
    _timestamp_column,
    _zone,
)
from vietquant.data.io import parse_rule
from vietquant.data.sessions import (
    DAILY_GAP_NS,
    DailyLabel,
    SessionError,
    _resolve,
    clock_break,
    daily_clock,
    session_date,
)
from vietquant.markets.base import Phase, Session, TradingCalendar
from vietquant.tables import Table

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules

KINDS = (
    "duplicate",
    "invalid_ohlc",
    "nonpositive_price",
    "non_numeric_price",
    "negative_volume",
    "zero_volume",
    "gap",
    "outlier_return",
    "stale_price",
    "unsorted",
    "naive_timestamp",
    "ambiguous_session",
    "multiple_bars_per_session",
    "mixed_clock",
    "off_calendar",
)
SEVERITY = {
    "duplicate": "error",
    "invalid_ohlc": "error",
    "nonpositive_price": "error",
    "non_numeric_price": "error",
    "negative_volume": "error",
    "zero_volume": "info",
    "gap": "warning",
    "outlier_return": "warning",
    "stale_price": "warning",
    "unsorted": "warning",
    "naive_timestamp": "error",
    "ambiguous_session": "error",
    "multiple_bars_per_session": "error",
    "mixed_clock": "error",
    "off_calendar": "error",
}
# Score points lost per 1% of rows affected.  ``gap`` is counted in missing bars.
_WEIGHTS = {
    "duplicate": 2.0,
    "invalid_ohlc": 5.0,
    "nonpositive_price": 5.0,
    "non_numeric_price": 5.0,
    "negative_volume": 3.0,
    "zero_volume": 0.25,
    "gap": 2.0,
    "outlier_return": 2.0,
    "stale_price": 1.0,
    "unsorted": 1.0,
    "naive_timestamp": 1.0,
    "ambiguous_session": 2.0,
    "multiple_bars_per_session": 2.0,
    "mixed_clock": 2.0,
    "off_calendar": 2.0,
}
_DAILY_GAP = timedelta(microseconds=DAILY_GAP_NS // 1000)
_US_PER_SECOND = 1_000_000
_DAY_US = 86_400 * _US_PER_SECOND
_DAY = timedelta(days=1)
_UNIT_SECONDS = {"s": 1, "min": 60, "h": 3600, "d": 86_400, "w": 7 * 86_400}
_STALE_RUN = 5
_OUTLIER_Z = 8.0
_OUTLIER_MOVE = 0.5
_OUTLIER_MIN_RETURNS = 10
_MICRO = timedelta(microseconds=1)

# (timestamp, open, high, low, close, volume); a raw row keeps a price that is not a number as text
_Row = tuple[datetime, float | None, float | None, float | None, float | None, float | None]
_Cell = float | str | None
_RawRow = tuple[datetime, _Cell, _Cell, _Cell, _Cell, float | None]
_Issue = tuple[datetime, str, str]


@dataclass(frozen=True, slots=True)
class _Venue:
    """The venue of one symbol: the calendar that dates its daily bars and sets the sessions its
    intraday bars should cover, and the source's declared daily label."""

    calendar: TradingCalendar
    name: str  # the market id (or calendar name) quoted in findings
    label: DailyLabel | None  # None: the bar engine's reading (venue-local date of the stamp)
    close: time | None  # the canonical daily close (None when the venue has none on record)


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Result of :func:`inspect_bars`.

    ``summary`` is JSON-safe; ``symbols``, ``issues`` and ``coverage`` are tables;
    ``ok`` is true when no issue has severity ``error``.
    """

    summary: dict[str, Any]
    symbols: Table
    issues: Table
    coverage: Table
    ok: bool

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form (timestamps as ISO-8601 strings ending in ``Z``)."""
        return {
            "summary": self.summary,
            "symbols": _json_table(self.symbols),
            "issues": _json_table(self.issues),
            "coverage": _json_table(self.coverage),
            "ok": self.ok,
        }


def inspect_bars(
    data: MarketData | Sequence[Bar] | Table | Any,
    *,
    frequency: str | None = None,
    market: MarketRules
    | TradingCalendar
    | str
    | Mapping[str, MarketRules | TradingCalendar | str]
    | None = None,
    session: DailyLabel | str | None = None,
    tz: str | tzinfo | None = None,
) -> QualityReport:
    """Audit bars and return a :class:`QualityReport`.

    Checks, per symbol: ``duplicate`` timestamps, ``unsorted`` rows (a timestamp earlier than
    the row before it), ``nonpositive_price`` (missing or <= 0 open/high/low/close),
    ``non_numeric_price`` (an open/high/low/close cell with text that is not a number),
    ``invalid_ohlc`` (high below open/close/low, or low above open/close),
    ``negative_volume``, ``zero_volume``, ``gap``, ``outlier_return`` and ``stale_price``.

    ``frequency`` is a rule such as ``"1d"``, ``"5min"`` or ``"1h"``; by default it is the
    most common positive timestamp step of each symbol.  Gaps: for daily data a missing
    *trading* day, where weekends are non-trading unless the symbol trades on weekends
    (at least 10% of its bars fall on Saturday/Sunday, then every day is expected); for
    intraday data without ``market`` a step above 1.5x the frequency between two bars of the
    same UTC day, and with ``market`` the slots of the venue's continuous-trading sessions
    without a bar, between the first and the last bar (see :func:`_session_gaps`: one slot
    per ``frequency``, the whole series read either as open-stamped or as close-stamped,
    auctions and the lunch break expect none, a trading day without bars misses all of its
    slots); for longer steps any step above 1.5x the frequency.  ``outlier_return`` flags a
    close-to-close log return whose robust z-score (median/MAD, 1.4826 scale, needs 10+
    returns and a nonzero MAD) exceeds 8, or a simple move beyond 50%.  ``stale_price`` flags
    runs of at least 5 bars with an identical close where every bar has zero volume or open ==
    high == low == close.  Duplicates keep the first row; analysis uses valid rows in time order.

    Timestamps: a naive timestamp in a raw table is localized with ``tz`` (an IANA name or
    ``tzinfo``) as the loader does; without ``tz`` it is read as UTC and reported as
    ``naive_timestamp`` (the loader refuses it).

    Session dates of daily data (see :mod:`vietquant.data.sessions`): without ``market`` a bar
    closing at 00:00 UTC belongs to the previous UTC day and any other bar to its UTC day.
    ``market`` (rules, registry id, a :class:`~vietquant.markets.base.TradingCalendar`, or a
    mapping ``symbol -> venue``; unmapped symbols keep the UTC reading) dates bars on the venue
    calendar instead: by the venue-local date of the stamp
    (the bar engine's reading) or, with ``session`` (``"close"``, ``"end"``, ``"start"``,
    ``"utc_date"``), by the source's declared label.  A gap is then a missing trade date of
    the venue (:meth:`~vietquant.markets.base.TradingCalendar.trade_dates`: a CME Sunday
    evening or holiday session belongs to the next business day and has no bar of its own).
    Daily checks: ``multiple_bars_per_session`` (two bars of one session date),
    ``mixed_clock`` (two bars of one daily series less than 20 hours apart, daily symbols
    whose bars are less than 20 hours apart, and with ``market`` a series whose stamps share
    neither one venue-local nor one UTC time of day; the bar engine refuses such data), and
    with ``market`` ``ambiguous_session`` (a stamp the label cannot read) and ``off_calendar``
    (a bar dated on a day that is not a trade date of the venue: the engine never fills it).

    ``score`` is ``100 - 100 * sum(weight[k] * n[k]) / rows``, clamped to [0, 100], where
    ``n[k]`` is the issue count (missing bars for ``gap``) and the weights are
    invalid_ohlc/nonpositive_price/non_numeric_price 5, negative_volume 3,
    duplicate/gap/outlier_return and the
    session kinds 2, stale_price/unsorted/naive_timestamp 1 and zero_volume 0.25.  A clean set
    scores 100.
    """
    if session is not None and market is None:
        raise DataError("session= needs market= (the venue whose calendar dates the bars)")
    step_override = _frequency_us(frequency) if frequency is not None else None
    series, naive = _collect(data, _zone(tz))
    if not any(series.values()):
        raise DataError("no rows to inspect")
    venues = _venues(market, session, series)

    issues: list[tuple[str, datetime, str, str]] = []
    symbol_rows: list[dict[str, object]] = []
    coverage_rows: list[dict[str, object]] = []
    totals: Counter[str] = Counter()
    steps: Counter[int] = Counter()
    daily_stamps: dict[str, list[datetime]] = {}
    all_daily = True
    for symbol in sorted(series):
        rows = series[symbol]
        found, stats, step, months, stamps = _inspect_symbol(
            rows, step_override, venues.get(symbol)
        )
        found.extend(
            (ts, "naive_timestamp", "no UTC offset: read as UTC; the loader refuses it (pass tz=)")
            for ts in naive.get(symbol, ())
        )
        if step == _DAY_US:
            daily_stamps[symbol] = stamps
        elif step is not None:
            all_daily = False
        issues.extend((symbol, ts, kind, detail) for ts, kind, detail in found)
        counts = Counter(kind for _, kind, _ in found)
        totals.update(counts)
        totals["missing_bars"] += stats["missing"]
        if step is not None:
            steps[step] += 1
        present = stats["present"]
        symbol_rows.append(
            {
                "symbol": symbol,
                "rows": len(rows),
                "first": min(r[0] for r in rows),
                "last": max(r[0] for r in rows),
                "missing": stats["missing"],
                "duplicates": counts["duplicate"],
                "invalid_ohlc": counts["invalid_ohlc"]
                + counts["nonpositive_price"]
                + counts["non_numeric_price"],
                "zero_volume": counts["zero_volume"],
                "outliers": counts["outlier_return"],
                "stale": counts["stale_price"],
                "coverage": round(present / (present + stats["missing"]), 6) if present else 1.0,
            }
        )
        for period in sorted(months):
            present_n, missing_n = months[period]
            coverage_rows.append(
                {
                    "symbol": symbol,
                    "period": period,
                    "expected": present_n + missing_n,
                    "present": present_n,
                }
            )

    if all_daily:
        for symbol, ts, detail in _cross_clock(daily_stamps):
            issues.append((symbol, ts, "mixed_clock", detail))
            totals["mixed_clock"] += 1
    issues.sort(key=lambda item: (item[0], item[1], KINDS.index(item[2])))
    issue_table = Table.from_rows(
        [
            {
                "symbol": s,
                "ts": ts,
                "kind": kind,
                "severity": SEVERITY[kind],
                "detail": detail,
            }
            for s, ts, kind, detail in issues
        ],
        ("symbol", "ts", "kind", "severity", "detail"),
        name="issues",
    )
    total_rows = sum(len(r) for r in series.values())
    penalty = 100.0 * sum(
        _WEIGHTS[k] * (totals["missing_bars"] if k == "gap" else totals[k]) for k in KINDS
    )
    score = round(min(100.0, max(0.0, 100.0 - penalty / total_rows)), 2)
    by_severity = Counter(SEVERITY[kind] for _, _, kind, _ in issues)
    label = _label(steps.most_common(1)[0][0]) if frequency is None and steps else frequency
    ok = by_severity["error"] == 0
    all_ts = [r[0] for rows in series.values() for r in rows]
    summary = {
        "symbols": sorted(series),
        "rows": total_rows,
        "start": _iso(min(all_ts)),
        "end": _iso(max(all_ts)),
        "frequency": _label(step_override) if step_override is not None else label,
        "issues": {kind: totals[kind] for kind in KINDS},
        "severities": {k: by_severity[k] for k in ("error", "warning", "info")},
        "missing_bars": totals["missing_bars"],
        "score": score,
        "ok": ok,
    }
    return QualityReport(
        summary=summary,
        symbols=Table.from_rows(
            symbol_rows,
            (
                "symbol",
                "rows",
                "first",
                "last",
                "missing",
                "duplicates",
                "invalid_ohlc",
                "zero_volume",
                "outliers",
                "stale",
                "coverage",
            ),
            name="symbols",
        ),
        issues=issue_table,
        coverage=Table.from_rows(
            coverage_rows, ("symbol", "period", "expected", "present"), name="coverage"
        ),
        ok=ok,
    )


# ------------------------------------------------------------------------------ per symbol
def _inspect_symbol(
    rows: list[_RawRow], step_override: int | None, venue: _Venue | None
) -> tuple[list[_Issue], dict[str, int], int | None, dict[str, list[int]], list[datetime]]:
    found: list[_Issue] = []
    seen: set[datetime] = set()
    clean: list[_Row] = []
    previous: datetime | None = None
    for ts, o, h, low, c, v in rows:
        if previous is not None and ts < previous:
            found.append(
                (ts, "unsorted", f"timestamp precedes the previous row ({_iso(previous)})")
            )
        previous = ts
        if ts in seen:
            found.append((ts, "duplicate", "timestamp already present; first row kept"))
            continue
        seen.add(ts)
        prices = {"open": o, "high": h, "low": low, "close": c}
        text = {n: x for n, x in prices.items() if isinstance(x, str)}
        if text:
            cells = ", ".join(f"{n} {x!r}" for n, x in text.items())
            found.append((ts, "non_numeric_price", f"not a number: {cells}"))
            o, h, low, c = (None if isinstance(x, str) else x for x in (o, h, low, c))
        clean.append((ts, o, h, low, c, v))  # type: ignore[arg-type]  # no text is left
        bad = [n for n, x in prices.items() if x is None or (not isinstance(x, str) and x <= 0.0)]
        if bad:
            found.append((ts, "nonpositive_price", f"missing or non-positive {', '.join(bad)}"))
        elif text:
            pass  # the OHLC relations of a row with a text price are unknown
        elif h < max(o, c, low) or low > min(o, c):  # type: ignore[operator,type-var]
            found.append((ts, "invalid_ohlc", f"inconsistent OHLC o={o} h={h} l={low} c={c}"))
        if v is not None and v < 0.0:
            found.append((ts, "negative_volume", f"volume {v:g} is negative"))
        elif v == 0.0:
            found.append((ts, "zero_volume", "volume is zero"))
    clean.sort(key=lambda r: r[0])
    stamps = [r[0] for r in clean]
    step = step_override if step_override is not None else _modal_step(stamps)
    if step == _DAY_US:
        missing_at, daily_issues = _daily(stamps, venue)
        found.extend(daily_issues)
    elif venue is not None and step is not None and step < _DAY_US:
        missing_at, gap_issues = _session_gaps(stamps, step, venue)
        found.extend(gap_issues)
    else:
        missing_at, gap_issues = _gaps(stamps, step)
        found.extend(gap_issues)
    found.extend(_outliers(clean))
    found.extend(_stale(clean))
    months: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for ts in stamps:
        months[ts.strftime("%Y-%m")][0] += 1
    for ts in missing_at:
        months[ts.strftime("%Y-%m")][1] += 1
    stats = {"present": len(stamps), "missing": len(missing_at)}
    return found, stats, step, dict(months), stamps


def _modal_step(stamps: list[datetime]) -> int | None:
    deltas = Counter((b - a) // _MICRO for a, b in zip(stamps, stamps[1:], strict=False))
    return max(deltas.items(), key=lambda item: (item[1], -item[0]))[0] if deltas else None


def _session_date(ts: datetime) -> date:
    """The day a bar covers: bars closing at 00:00 UTC belong to the previous day."""
    return (ts - _MICRO).date()


def _daily(stamps: list[datetime], venue: _Venue | None) -> tuple[list[datetime], list[_Issue]]:
    """Session checks and gaps of one daily series (sorted, unique stamps)."""
    issues: list[_Issue] = []
    dated: list[tuple[datetime, date]] = []
    for ts in stamps:
        if venue is None:
            dated.append((ts, _session_date(ts)))
            continue
        tz = venue.calendar.tz
        if venue.label is None:
            dated.append((ts, ts.astimezone(tz).date()))
            continue
        try:
            dated.append((ts, session_date(to_ns(ts), venue.label, tz)))
        except SessionError as exc:
            issues.append((ts, "ambiguous_session", str(exc)))
    clocked: set[datetime] = set()
    for (a, day_a), (b, day_b) in zip(dated, dated[1:], strict=False):
        if day_a == day_b:
            issues.append(
                (b, "multiple_bars_per_session", f"second bar of session {day_b} ({_iso(a)})")
            )
        elif b - a < _DAILY_GAP:
            clocked.add(b)
            hours = (b - a) / timedelta(hours=1)
            issues.append(
                (
                    b,
                    "mixed_clock",
                    f"{hours:.1f} h after {_iso(a)}: one daily series on two clocks (the bar "
                    "engine refuses it)",
                )
            )
    if venue is None:
        return _weekday_gaps(dated, issues)
    calendar = venue.calendar
    if dated:
        broken = clock_break([to_ns(ts) for ts, _ in dated], venue.label, calendar, venue.close)
        if broken is not None and dated[broken][0] not in clocked:
            issues.append(
                (
                    dated[broken][0],
                    "mixed_clock",
                    f"stamped on another clock than {_iso(dated[0][0])} (neither the same "
                    f"time of day in {_zone_name(calendar.tz)} nor in UTC)",
                )
            )
    how = "its local date" if venue.label is None else f"label {venue.label.value!r}"
    for ts, day in dated:
        if not calendar.is_trade_date(day):
            issues.append(
                (
                    ts,
                    "off_calendar",
                    f"dated {day} ({day:%a}) by {how}: not a trade date of {venue.name}",
                )
            )
    missing: list[datetime] = []
    for (_, day_a), (b, day_b) in zip(dated, dated[1:], strict=False):
        if day_b <= day_a + _DAY:
            continue
        lost = calendar.trade_dates(day_a + _DAY, day_b - _DAY)
        if lost:
            missing.extend(datetime(d.year, d.month, d.day, tzinfo=UTC) for d in lost)
            issues.append((b, "gap", f"{len(lost)} missing session(s) between {day_a} and {day_b}"))
    return missing, issues


def _weekday_gaps(
    dated: list[tuple[datetime, date]], issues: list[_Issue]
) -> tuple[list[datetime], list[_Issue]]:
    """Daily gaps without a venue: weekdays, or every day for a symbol trading weekends."""
    missing: list[datetime] = []
    weekends = sum(day.weekday() >= 5 for _, day in dated) >= 0.1 * len(dated)
    for (a, day_a), (b, day_b) in zip(dated, dated[1:], strict=False):
        lost: list[datetime] = []
        day = day_a + _DAY
        while day < day_b:
            if weekends or day.weekday() < 5:
                lost.append(datetime(day.year, day.month, day.day, tzinfo=UTC))
            day += _DAY
        if lost:
            missing.extend(lost)
            issues.append((b, "gap", f"{len(lost)} missing bar(s) between {_iso(a)} and {_iso(b)}"))
    return missing, issues


def _cross_clock(daily: dict[str, list[datetime]]) -> list[tuple[str, datetime, str]]:
    """Daily symbols whose bars sit less than 20 hours from another symbol's (two clocks)."""
    if len(daily) < 2:
        return []
    owners: dict[datetime, set[str]] = defaultdict(set)
    for symbol, stamps in daily.items():
        for ts in stamps:
            owners[ts].add(symbol)
    merged = sorted(owners)
    first: dict[str, tuple[datetime, datetime, set[str]]] = {}
    counts: Counter[str] = Counter()
    for a, b in zip(merged, merged[1:], strict=False):
        if b - a >= _DAILY_GAP:
            continue
        for symbol in owners[b] - owners[a]:
            counts[symbol] += 1
            first.setdefault(symbol, (a, b, owners[a]))
    out = []
    for symbol in sorted(first):
        a, b, others = first[symbol]
        out.append(
            (
                symbol,
                b,
                f"{counts[symbol]} bar(s) less than 20 h from bars of "
                f"{', '.join(sorted(others))} (first {_iso(a)} and {_iso(b)}): the symbols are "
                "on different clocks and the bar engine refuses the merged data",
            )
        )
    return out


def _session_gaps(
    stamps: list[datetime], step: int, venue: _Venue
) -> tuple[list[datetime], list[_Issue]]:
    """Gaps of an intraday series on its venue's calendar (sorted, unique stamps).

    Each continuous-trading session is cut into slots of one ``step`` (µs), aligned like most
    bars near it (clock-aligned bars and bars aligned to the session start both fit), and a
    session ending at 23:59:59.999999 ends at midnight.  It expects one bar per slot it
    overlaps, counted from the first bar of the series to its last; a slot two sessions share
    counts once.  A bar fills one slot: the one it opens, or under the close-stamped reading the
    one it closes.  The whole series is read one way, whichever leaves fewer gaps.  Auction,
    break and closed hours expect nothing, so an auction bar fills only its own slot and never
    one of the session next to it; a trading day without any bar misses every slot."""
    calendar, tz = venue.calendar, venue.calendar.tz
    us = [to_ns(t) // 1000 for t in stamps]
    fallback = _phase(us, step)
    plan: list[tuple[date, Session, int, int, list[int], range]] = []
    claimed = -(2**63)  # end of the last slot a session took
    day, end_day = stamps[0].astimezone(tz).date() - _DAY, stamps[-1].astimezone(tz).date()
    while day <= end_day:
        for session in calendar.sessions(day):
            if session.phase is not Phase.CONTINUOUS:
                continue
            lo = to_ns(datetime.combine(day, session.start, tzinfo=tz)) // 1000
            hi = to_ns(session.ends_at(day, tz)) // 1000
            near = us[bisect_left(us, lo - step) : bisect_right(us, hi + step)]
            phase = _phase(near, step) if near else fallback
            first = max(lo - (lo - phase) % step, claimed)
            slots = range(first + (phase - first) % step, hi, step)
            if slots:
                claimed = slots[-1] + step
            plan.append((day, session, hi, phase, near, slots))
        day += _DAY
    readings: list[tuple[int, list[datetime], list[_Issue]]] = []
    for shift in (0, step):  # open-stamped, then close-stamped (a bar closes its slot)
        lag = 1 if shift else 0
        span_lo, span_hi = us[0] - shift, us[-1] - shift
        total, missing, issues = 0, [], []
        for day, session, hi, phase, near, slots in plan:
            filled = {x - (x - phase) % step for x in (u - lag for u in near)}
            counted = [s for s in slots if span_lo <= s <= span_hi]
            lost = [s for s in counted if s not in filled]
            if not lost:
                continue
            total += len(lost)
            missing.extend(from_ns((s + shift) * 1000) for s in lost)
            end = "24:00" if session.end == time.max else f"{session.end:%H:%M}"
            issues.append(
                (
                    from_ns(hi * 1000),
                    "gap",
                    f"{len(lost)} missing bar(s) in the {day} {session.start:%H:%M}-{end} "
                    f"session of {venue.name} ({len(counted)} expected)",
                )
            )
        readings.append((total, missing, issues))
    _, missing, issues = min(readings, key=lambda reading: reading[0])  # open on a tie
    return missing, issues


def _phase(us: list[int], step: int) -> int:
    """The most common offset (µs) of ``us`` within a ``step`` (the smallest on a tie)."""
    counts = Counter(u % step for u in us)
    return max(counts.items(), key=lambda item: (item[1], -item[0]))[0]


def _gaps(
    stamps: list[datetime], step: int | None
) -> tuple[list[datetime], list[tuple[datetime, str, str]]]:
    """Gaps of intraday series without a venue and of longer-than-daily series."""
    if step is None or len(stamps) < 2:
        return [], []
    missing: list[datetime] = []
    issues: list[tuple[datetime, str, str]] = []
    for a, b in zip(stamps, stamps[1:], strict=False):
        if (b - a) // _MICRO > 1.5 * step:
            if step < _DAY_US and a.date() != b.date():
                continue
            count = round((b - a) // _MICRO / step) - 1
            lost = [a + timedelta(microseconds=step * k) for k in range(1, count + 1)]
            missing.extend(lost)
            issues.append((b, "gap", f"{len(lost)} missing bar(s) between {_iso(a)} and {_iso(b)}"))
    return missing, issues


def _outliers(rows: list[_Row]) -> list[tuple[datetime, str, str]]:
    closes = [(r[0], r[4]) for r in rows if r[4] is not None and r[4] > 0.0]
    if len(closes) < 2:
        return []
    moves = [
        (b[0], math.log(b[1] / a[1]), b[1] / a[1] - 1.0)  # type: ignore[operator]
        for a, b in zip(closes, closes[1:], strict=False)
    ]
    logs = [m[1] for m in moves]
    center = statistics.median(logs)
    scale = 1.4826 * statistics.median(abs(x - center) for x in logs)
    use_z = len(logs) >= _OUTLIER_MIN_RETURNS and scale > 0.0
    found = []
    for ts, log_return, simple in moves:
        z = (log_return - center) / scale if use_z else 0.0
        if abs(z) > _OUTLIER_Z or abs(simple) > _OUTLIER_MOVE:
            tail = f", robust z {z:.1f}" if use_z else ""
            found.append((ts, "outlier_return", f"close-to-close move {simple:+.1%}{tail}"))
    return found


def _stale(rows: list[_Row]) -> list[tuple[datetime, str, str]]:
    found = []
    run: list[_Row] = []

    def flush() -> None:
        if len(run) >= _STALE_RUN:
            found.append(
                (
                    run[0][0],
                    "stale_price",
                    f"{len(run)} consecutive bars at close {run[0][4]:g} until {_iso(run[-1][0])}",
                )
            )

    for row in rows:
        _, o, h, low, c, v = row
        candidate = c is not None and c > 0.0 and (v == 0.0 or o == h == low == c)
        if candidate and run and run[-1][4] == c:
            run.append(row)
            continue
        flush()
        run = [row] if candidate else []
    flush()
    return found


# ------------------------------------------------------------------------------ input
def _venues(
    market: MarketRules
    | TradingCalendar
    | str
    | Mapping[str, MarketRules | TradingCalendar | str]
    | None,
    session: DailyLabel | str | None,
    symbols: Mapping[str, object],
) -> dict[str, _Venue]:
    """The venue that dates each symbol's daily bars (``market`` resolved once per value)."""
    if market is None:
        return {}
    try:
        label = None if session is None else DailyLabel(session)
    except ValueError:
        choices = ", ".join(repr(k.value) for k in DailyLabel)
        raise DataError(f"unknown session label {session!r}; choose {choices}") from None
    chosen = market if isinstance(market, Mapping) else dict.fromkeys(symbols, market)
    resolved: dict[object, _Venue] = {}
    out: dict[str, _Venue] = {}
    for symbol in symbols:
        source = chosen.get(symbol)
        if source is None:
            continue
        key = source if isinstance(source, str) else id(source)
        venue = resolved.get(key)
        if venue is None:
            venue = resolved[key] = _venue(source, label)
        out[symbol] = venue
    return out


def _venue(source: MarketRules | TradingCalendar | str, label: DailyLabel | None) -> _Venue:
    """Resolve one ``market`` value: rules, a registry id or a bare trading calendar (whose
    name, when it is a registry id, gives the canonical daily close)."""
    if isinstance(source, TradingCalendar):
        calendar, name = source, source.name
        clock: MarketRules | str = source.name
    else:
        try:
            rules = _resolve(source) if isinstance(source, str) else source
        except SessionError as exc:
            raise DataError(str(exc)) from None
        calendar, name, clock = rules.calendar, rules.id, rules
    try:
        close: time | None = daily_clock(clock)[1]
    except SessionError:
        close = None  # dating needs only the calendar; the canonical close is optional
    return _Venue(calendar, name, label, close)


def _collect(
    data: Any, zone: tzinfo | None
) -> tuple[dict[str, list[_RawRow]], dict[str, list[datetime]]]:
    """Rows per symbol, and the stamps of raw rows that carried no UTC offset (read as UTC
    unless ``zone`` localizes them)."""
    series: dict[str, list[_RawRow]] = defaultdict(list)
    naive: dict[str, list[datetime]] = defaultdict(list)
    if isinstance(data, MarketData):
        for symbol in data.symbols:
            ts, _ = data.series(symbol, "close")
            fields = ("open", "high", "low", "close", "volume")
            columns = (map(float, data.series(symbol, f)[1]) for f in fields)
            series[symbol] = list(zip(map(from_ns, ts), *columns, strict=True))
        return dict(series), {}
    if (
        isinstance(data, Sequence)
        and not isinstance(data, str | bytes)
        and all(isinstance(b, Bar) for b in data)
    ):
        for b in data:
            series[b.symbol].append(
                (from_ns(b.ts_ns), *(float(x) for x in (b.open, b.high, b.low, b.close, b.volume)))  # type: ignore[arg-type]
            )
        return dict(series), {}
    names = _names(data)
    ts_name = _timestamp_column(names, None)
    for required in ("symbol", "open", "high", "low", "close"):
        if required not in names:
            raise DataError(f"missing column {required!r}")
    symbols = _column(data, "symbol")
    stamps = _column(data, ts_name)
    numbers = [_column(data, f) for f in ("open", "high", "low", "close")]
    volumes = _column(data, "volume") if "volume" in names else None
    for i, symbol in enumerate(symbols):
        if not isinstance(symbol, str) or not symbol:
            raise DataError(f"row {i}: column 'symbol' must be a non-empty string")
        moment = _datetime(stamps[i], i, ts_name)
        if _naive(moment):
            if zone is None:
                moment = moment.replace(tzinfo=UTC)
                naive[symbol].append(moment)
            else:
                moment = _localize(moment, zone, i, ts_name)
        opened, high, low, close = (_price(col[i]) for col in numbers)
        volume = _number(volumes[i]) if volumes is not None else None
        series[symbol].append((moment.astimezone(UTC), opened, high, low, close, volume))
    return dict(series), dict(naive)


def _number(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value) if isinstance(value, str | int | float | Decimal) else math.nan
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _price(value: object) -> float | str | None:
    """A price cell as :func:`_number` reads it, but text that is not a number stays text, so
    the audit reports it as ``non_numeric_price`` rather than as a missing price."""
    if isinstance(value, str):
        try:
            float(value)
        except ValueError:
            return value
    return _number(value)


# ------------------------------------------------------------------------------ labels
def _frequency_us(rule: str) -> int:
    count, unit = parse_rule(rule)
    if unit == "mo":
        raise DataError("frequency must be a fixed interval (s, min, h, d, w), not months")
    return count * _UNIT_SECONDS[unit] * _US_PER_SECOND


def _label(step_us: int) -> str:
    seconds, remainder = divmod(step_us, _US_PER_SECOND)
    if remainder:
        return f"{step_us}us"
    for unit, size in (("w", 604_800), ("d", 86_400), ("h", 3600), ("min", 60)):
        if seconds % size == 0:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _zone_name(tz: tzinfo) -> str:
    return getattr(tz, "key", None) or str(tz)


def _json_table(table: Table) -> dict[str, list[object]]:
    return {
        name: [_iso(v) if isinstance(v, datetime) else v for v in table[name]]
        for name in table.columns
    }
