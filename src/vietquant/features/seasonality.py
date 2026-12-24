"""Calendar seasonality of returns: month, weekday, turn of month, lunar days, holiday windows.

Descriptive tools (``seasonality``, ``event_window_returns``) summarise a *whole* sample and
are for research; :func:`expanding_seasonal_mean` is the leakage-safe feature form: the value at
bar ``i`` is the mean return of earlier bars in the same bucket.  Bucket membership comes from
the calendar, which is known in advance, so using a bar's own bucket label is not leakage; the
turn-of-month bucket needs the *future* trading days of the month, so it requires an explicit
market ``calendar`` (a :class:`vietquant.markets.base.TradingCalendar`, e.g. from
``vietquant.markets.vn_trading_calendar``) rather than inferring them from the sample.

A bar's return is its close-to-close return from the previous bar in the sample, so the first
bar after a market closure carries the whole closure's move.  Vietnamese helpers use
:mod:`vietquant.markets.vn_calendar` (lunar conversion, official 2023-2027 closures, computed
baseline otherwise).
"""

from __future__ import annotations

import math
import statistics
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vietquant.markets.base import TradingCalendar

__all__ = [
    "BUCKETS",
    "SeasonalStat",
    "event_window_returns",
    "expanding_seasonal_mean",
    "holiday_blocks",
    "seasonality",
    "vn_event_dates",
]

BUCKETS = ("month", "weekday", "turn_of_month", "lunar_day", "lunar_month")
EVENT_KINDS = ("tet", "hung_kings", "mid_autumn", "lunar_1", "lunar_15")


@dataclass(frozen=True, slots=True)
class SeasonalStat:
    """Return statistics of one bucket (``bucket`` is a month 1-12, weekday 0-6, label, ...)."""

    bucket: int | str
    count: int
    mean: float
    median: float
    std: float
    hit_rate: float
    t_stat: float | None


def _stat(bucket: int | str, values: list[float]) -> SeasonalStat:
    n = len(values)
    mean = math.fsum(values) / n
    std = statistics.stdev(values) if n > 1 else 0.0
    t = mean / (std / math.sqrt(n)) if n > 1 and std > 0.0 else None
    return SeasonalStat(
        bucket, n, mean, statistics.median(values), std, sum(v > 0.0 for v in values) / n, t
    )


def _check(dates: Sequence[date], returns: Sequence[float | None]) -> None:
    if len(dates) != len(returns):
        raise ValueError("dates and returns must have equal length")
    for a, b in zip(dates, dates[1:], strict=False):
        if not b > a:
            raise ValueError("dates must be strictly increasing")
    for v in returns:
        if v is not None and not math.isfinite(v):
            raise ValueError("returns must be finite or None")


def _month_days(
    dates: Sequence[date], calendar: TradingCalendar | None
) -> dict[tuple[int, int], list[date]]:
    if calendar is None:
        out: dict[tuple[int, int], list[date]] = {}
        for d in dates:
            out.setdefault((d.year, d.month), []).append(d)
        return out
    out = {}
    for key in {(d.year, d.month) for d in dates}:
        first = date(key[0], key[1], 1)
        last = (first.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        out[key] = calendar.trade_dates(first, last)
    return out


def _bucket_labels(
    dates: Sequence[date],
    by: str,
    calendar: TradingCalendar | None,
    tom_before: int,
    tom_after: int,
) -> list[int | str]:
    if by == "month":
        return [d.month for d in dates]
    if by == "weekday":
        return [d.weekday() for d in dates]
    if by == "turn_of_month":
        month_days = _month_days(dates, calendar)
        labels: list[int | str] = []
        for d in dates:
            days = month_days[(d.year, d.month)]
            pos = bisect_left(days, d)
            first = pos < tom_after
            last = len(days) - pos <= tom_before
            labels.append("turn_of_month" if first or last else "other")
        return labels
    if by in ("lunar_day", "lunar_month"):
        from vietquant.markets.vn_calendar import solar_to_lunar

        lunar = [solar_to_lunar(d) for d in dates]
        return [x.day if by == "lunar_day" else x.month for x in lunar]
    raise ValueError(f"unknown bucket {by!r}; choose from {', '.join(BUCKETS)}")


def _check_tom(by: str, tom_before: int, tom_after: int) -> None:
    if by == "turn_of_month":
        for name, value in (("tom_before", tom_before), ("tom_after", tom_after)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")


def seasonality(
    dates: Sequence[date],
    returns: Sequence[float | None],
    by: str = "month",
    *,
    calendar: TradingCalendar | None = None,
    tom_before: int = 1,
    tom_after: int = 3,
) -> list[SeasonalStat]:
    """Return statistics per bucket, sorted by bucket.

    ``by``: ``month`` (1-12), ``weekday`` (0 = Monday), ``turn_of_month`` (buckets
    ``"turn_of_month"`` = the last ``tom_before`` and first ``tom_after`` trading days of each
    month, and ``"other"``), ``lunar_day`` (1-30) or ``lunar_month`` (1-12, Vietnamese lunar
    calendar).  Trading days of a month come from ``calendar`` or, if omitted, from ``dates``
    themselves.  ``None`` returns are skipped.  ``t_stat`` is the plain ``mean / (std / sqrt(n))``
    of the bucket (observations assumed independent; no multiple-testing correction).
    """
    _check(dates, returns)
    _check_tom(by, tom_before, tom_after)
    labels = _bucket_labels(dates, by, calendar, tom_before, tom_after)
    groups: dict[int | str, list[float]] = {}
    for label, r in zip(labels, returns, strict=True):
        if r is not None:
            groups.setdefault(label, []).append(r)
    return [_stat(b, groups[b]) for b in sorted(groups, key=lambda x: (isinstance(x, str), x))]


def expanding_seasonal_mean(
    dates: Sequence[date],
    returns: Sequence[float | None],
    by: str = "month",
    *,
    calendar: TradingCalendar | None = None,
    tom_before: int = 1,
    tom_after: int = 3,
    min_obs: int = 3,
) -> list[float | None]:
    """Mean of *earlier* returns in the same bucket as each bar; ``None`` below ``min_obs`` samples.

    The bar's own return and everything after it are never used.  ``turn_of_month`` requires
    ``calendar`` (the month's remaining trading days must not be read off the sample).
    """
    _check(dates, returns)
    _check_tom(by, tom_before, tom_after)
    if by == "turn_of_month" and calendar is None:
        raise ValueError(
            "turn_of_month needs a calendar so future dates are not inferred from data"
        )
    if isinstance(min_obs, bool) or not isinstance(min_obs, int) or min_obs < 1:
        raise ValueError("min_obs must be a positive integer")
    labels = _bucket_labels(dates, by, calendar, tom_before, tom_after)
    sums: dict[int | str, float] = {}
    counts: dict[int | str, int] = {}
    out: list[float | None] = []
    for label, r in zip(labels, returns, strict=True):
        n = counts.get(label, 0)
        out.append(sums[label] / n if n >= min_obs else None)
        if r is not None:
            sums[label] = sums.get(label, 0.0) + r
            counts[label] = n + 1
    return out


def holiday_blocks(holidays: Iterable[date], gap_days: int = 3) -> list[tuple[date, date]]:
    """Group closure dates into blocks ``(first, last)``; dates at most ``gap_days`` apart merge.

    ``gap_days=3`` bridges weekends (Friday and Monday holidays form one block).
    """
    days = sorted(set(holidays))
    blocks: list[tuple[date, date]] = []
    for d in days:
        if blocks and (d - blocks[-1][1]).days <= gap_days:
            blocks[-1] = (blocks[-1][0], d)
        else:
            blocks.append((d, d))
    return blocks


def event_window_returns(
    dates: Sequence[date],
    returns: Sequence[float | None],
    events: Iterable[date | tuple[date, date]],
    before: int = 5,
    after: int = 5,
) -> list[SeasonalStat]:
    """Average return by trading-day offset around events (event study, equal-weight).

    An event is a date or a closure block ``(first, last)`` (see :func:`holiday_blocks`).  For a
    sample date ``d``: offset ``-1`` is the last sample date before the event start, ``-2`` the
    one before, ...; ``+1`` is the first sample date after the event end; dates inside the event
    have offset 0.  Offsets in ``[-before, after]`` are reported, nearest event winning when
    windows overlap.  The ``+1`` return spans the closure.
    """
    _check(dates, returns)
    for name, value in (("before", before), ("after", after)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    best: dict[int, int] = {}
    for event in events:
        start, end = (event, event) if isinstance(event, date) else event
        if end < start:
            raise ValueError("event end precedes its start")
        lo, hi = bisect_left(dates, start), bisect_right(dates, end)
        for idx in range(max(0, lo - before), lo):
            offset = idx - lo
            if idx not in best or abs(offset) < abs(best[idx]):
                best[idx] = offset
        for idx in range(lo, hi):
            best[idx] = 0
        for idx in range(hi, min(len(dates), hi + after)):
            offset = idx - hi + 1
            if idx not in best or abs(offset) < abs(best[idx]):
                best[idx] = offset
    groups: dict[int, list[float]] = {}
    for idx, offset in best.items():
        r = returns[idx]
        if r is not None:
            groups.setdefault(offset, []).append(r)
    return [_stat(o, groups[o]) for o in sorted(groups)]


def vn_event_dates(kind: str, first_year: int, last_year: int) -> list[date]:
    """Gregorian dates of Vietnamese lunar events in ``[first_year, last_year]``.

    ``tet`` (lunar 1/1), ``hung_kings`` (10/3), ``mid_autumn`` (15/8), ``lunar_1`` / ``lunar_15``
    (the first and full-moon day of every lunar month, "mung 1" and "ram").  Leap months are
    included for ``lunar_1`` / ``lunar_15``.
    """
    from vietquant.markets.vn_calendar import (
        hung_kings_day,
        lunar_to_solar,
        solar_to_lunar,
        tet_date,
    )

    if kind not in EVENT_KINDS:
        raise ValueError(f"unknown event kind {kind!r}; choose from {', '.join(EVENT_KINDS)}")
    if last_year < first_year:
        raise ValueError("last_year must not precede first_year")
    years = range(first_year, last_year + 1)
    if kind == "tet":
        return [tet_date(y) for y in years]
    if kind == "hung_kings":
        return [hung_kings_day(y) for y in years]
    if kind == "mid_autumn":
        return [lunar_to_solar(15, 8, y) for y in years]
    wanted = 1 if kind == "lunar_1" else 15
    out: list[date] = []
    day, stop = date(first_year, 1, 1), date(last_year, 12, 31)
    while day <= stop:
        if solar_to_lunar(day).day == wanted:
            out.append(day)
        day += timedelta(days=1)
    return out
