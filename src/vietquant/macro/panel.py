"""Panels and decision-time alignment of stored macro series.

:func:`panel` stacks series into one long table.  :func:`align` and :func:`aligned_table` answer
the research question "what would I have known at decision time ``t``?": for every instant the
latest period visible at that instant, transformed using only values visible at that same
instant, so a later revision of an earlier period never leaks backwards.
"""

from __future__ import annotations

import calendar
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

from vietquant.macro.model import MacroError, period_frequency
from vietquant.macro.store import MacroRow, MacroStore
from vietquant.tables import Table

__all__ = ["TRANSFORMS", "AlignedTable", "Coverage", "align", "aligned_table", "panel"]

TRANSFORMS = ("level", "yoy", "pop", "diff")
_PER_YEAR = {"A": 1, "S": 2, "Q": 4, "M": 12}
_HUNDRED = Decimal(100)


def panel(
    store: MacroStore,
    series_ids: Sequence[str],
    *,
    as_of: datetime | None = None,
    start: str | None = None,
    end: str | None = None,
    strict: bool = False,
) -> Table:
    """Long table of ``series_ids``: ``series_id, area, concept, period, period_end, value,
    available_at, pit`` (``value`` is ``float``).

    With ``as_of=None`` the table is the *latest* view: the newest revision of every period,
    whatever the date.  That view is look-ahead for research; pass the decision instant for
    a point-in-time panel.  ``strict=True`` leaves out ``estimated`` rows.  ``start``/``end``
    are canonical periods bounding the periods returned.
    """
    ids = _ids(series_ids)
    cols: dict[str, list[object]] = {
        k: []
        for k in (
            "series_id",
            "area",
            "concept",
            "period",
            "period_end",
            "value",
            "available_at",
            "pit",
        )
    }
    for sid in ids:
        meta = store.meta(sid)
        rows = (
            store.latest(sid, start=start, end=end, strict=strict)
            if as_of is None
            else store.asof(sid, as_of, start=start, end=end, strict=strict)
        )
        for r in rows:
            cols["series_id"].append(sid)
            cols["area"].append(meta.area)
            cols["concept"].append(meta.concept)
            cols["period"].append(r.period)
            cols["period_end"].append(r.period_end)
            cols["value"].append(r.value)
            cols["available_at"].append(r.available_at)
            cols["pit"].append(r.pit)
    return Table(cols, name="macro_panel")


def _ids(series_ids: Sequence[str]) -> list[str]:
    if isinstance(series_ids, str) or not series_ids:
        raise MacroError("series_ids must be a non-empty list of series ids")
    if len(set(series_ids)) != len(series_ids):
        raise MacroError("series_ids contains duplicates")
    return list(series_ids)


# ------------------------------------------------------------------------------ transforms
def _index(period: str, kind: str) -> int:
    per_year = _PER_YEAR[kind]
    year = int(period[:4])
    sub = 1 if kind == "A" else int(period[6]) if kind in "SQ" else int(period[5:7])
    return year * per_year + sub - 1


def _label(kind: str, index: int) -> str:
    year, sub = divmod(index, _PER_YEAR[kind])
    sub += 1
    if kind == "A":
        return f"{year:04d}"
    if kind in "SQ":
        return f"{year:04d}-{kind}{sub}"
    return f"{year:04d}-{sub:02d}"


def _year_earlier(day: date) -> date:
    try:
        return day.replace(year=day.year - 1)
    except ValueError:  # 29 February
        return day.replace(year=day.year - 1, day=28)


_MONTHS = {"A": 12, "S": 6, "Q": 3, "M": 1}
_TOLERANCE = timedelta(days=15)
#: Days before the anniversary a daily ``yoy`` may look back for the last observation.
_DAILY_YOY_DAYS = 7


def _previous(
    state: Mapping[str, MacroRow], current: MacroRow, frequency: str, transform: str
) -> MacroRow | None:
    """The row of ``state`` (period -> visible row) that ``current`` is compared with under
    ``transform`` (``yoy``, ``pop`` or ``diff``), or ``None`` when it is not there.

    Daily ``yoy`` takes the anniversary or, when that day has no observation (a weekend or a
    holiday), the latest one up to seven days before it.  Daily ``pop`` takes the previous
    observation; weekly series step 7 (``pop``) or 364 (``yoy``) days.
    """
    kind = period_frequency(current.period)
    if kind == "D" and frequency in _MONTHS:
        return _fiscal_previous(state, current, frequency, transform)
    if kind in _PER_YEAR:
        back = _PER_YEAR[kind] if transform == "yoy" else 1
        return state.get(_label(kind, _index(current.period, kind) - back))
    day = current.period_end
    if frequency == "W":
        return state.get((day - timedelta(days=364 if transform == "yoy" else 7)).isoformat())
    if transform == "yoy":
        anniversary = _year_earlier(day)
        for back in range(_DAILY_YOY_DAYS + 1):
            row = state.get((anniversary - timedelta(days=back)).isoformat())
            if row is not None:
                return row
        return None
    earlier = [r for r in state.values() if r.period_end < day]
    return max(earlier, key=lambda r: r.period_end, default=None)


def _months_back(day: date, months: int) -> date:
    index = day.year * 12 + day.month - 1 - months
    year, month = divmod(index, 12)
    last = calendar.monthrange(year, month + 1)[1]
    return date(year, month + 1, min(day.day, last))


def _fiscal_previous(
    state: Mapping[str, MacroRow], current: MacroRow, frequency: str, transform: str
) -> MacroRow | None:
    """Comparison row for filings whose periods are fiscal period-end days while the series is
    annual, half-yearly, quarterly or monthly: the stored period ending nearest to one
    ``frequency`` step (twelve months for ``yoy``) before ``current``, within 15 days."""
    months = 12 if transform == "yoy" else _MONTHS[frequency]
    target = _months_back(current.period_end, months)
    best: MacroRow | None = None
    for row in state.values():
        if row.period == current.period:
            continue
        gap = abs(row.period_end - target)
        if gap <= _TOLERANCE and (best is None or gap < abs(best.period_end - target)):
            best = row
    return best


def _change(current: Decimal, previous: Decimal, transform: str) -> Decimal | None:
    if transform == "diff":
        return current - previous
    if previous == 0:
        return None
    return (current - previous) / abs(previous) * _HUNDRED


@dataclass(frozen=True, slots=True)
class _Aligned:
    value: Decimal | None
    period: str | None
    pit: str | None  # "estimated" when any value used was estimated


def _replay(
    store: MacroStore,
    series_id: str,
    instants: Sequence[datetime],
    transform: str,
    strict: bool,
) -> list[_Aligned]:
    if transform not in TRANSFORMS:
        raise MacroError(f"transform must be one of {TRANSFORMS}, not {transform!r}")
    if isinstance(instants, (str, bytes)):
        raise MacroError("instants must be a sequence of datetimes")
    for moment in instants:
        if not isinstance(moment, datetime) or moment.tzinfo is None:
            raise MacroError("instants must be timezone-aware datetimes")
    frequency = store.meta(series_id).frequency
    history = store.history(series_id, strict=strict)  # by available_at
    order = sorted(range(len(instants)), key=lambda i: instants[i].astimezone(UTC))
    out: list[_Aligned] = [_Aligned(None, None, None)] * len(instants)
    state: dict[str, MacroRow] = {}
    top: MacroRow | None = None
    cursor = 0
    for i in order:
        at = instants[i].astimezone(UTC)
        while cursor < len(history) and history[cursor].available_at <= at:
            row = history[cursor]
            state[row.period] = row
            if top is None or (row.period_end, row.period) >= (top.period_end, top.period):
                top = row
            cursor += 1
        if top is None:
            continue
        current = state[top.period]
        if transform == "level":
            out[i] = _Aligned(current.value, current.period, current.pit)
            continue
        previous = _previous(state, current, frequency, transform)
        if previous is None:
            out[i] = _Aligned(None, current.period, current.pit)
            continue
        value = _change(current.value, previous.value, transform)
        pit = "estimated" if "estimated" in (current.pit, previous.pit) else current.pit
        out[i] = _Aligned(value, current.period, pit)
    return out


def align(
    store: MacroStore,
    series_id: str,
    instants: Sequence[datetime],
    *,
    transform: str = "level",
    strict: bool = False,
) -> list[Decimal | None]:
    """For each decision instant, the value of the latest period visible at that instant.

    ``transform``:

    ``level``
        the value itself;
    ``yoy``
        percent change against the same period one year earlier (``(x - y) / |y| * 100``;
        ``None`` when that period is missing or zero); for daily series the same day a year
        earlier or, if it has no value, the last observation up to seven days before it;
    ``pop``
        percent change against the previous period (previous observation for daily series;
        previous seven days for weekly ones; ``None`` when absent);
    ``diff``
        difference against the previous period.

    Every transform uses only rows with ``available_at <= instant``, including the comparison
    period: if period ``P`` was revised after ``t``, the value of ``P`` at ``t`` is the one then
    visible.  ``None`` means nothing (or no comparison value) was visible.  ``strict=True``
    ignores ``estimated`` rows.  The result follows the order of ``instants``.
    """
    return [a.value for a in _replay(store, series_id, instants, transform, strict)]


@dataclass(frozen=True, slots=True)
class Coverage:
    """How well one aligned column is covered; ``estimated`` counts values that used an
    ``estimated`` row (``estimated_share`` is relative to ``available``)."""

    instants: int
    available: int
    estimated: int

    @property
    def missing(self) -> int:
        return self.instants - self.available

    @property
    def estimated_share(self) -> float:
        return self.estimated / self.available if self.available else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "instants": self.instants,
            "available": self.available,
            "missing": self.missing,
            "estimated": self.estimated,
            "estimated_share": self.estimated_share,
        }


class AlignedTable(Table):
    """A :class:`Table` with a ``coverage`` mapping (spec name to :class:`Coverage`)."""

    __slots__ = ("coverage",)
    coverage: Mapping[str, Coverage]


def aligned_table(
    store: MacroStore,
    specs: Sequence[Mapping[str, Any]],
    instants: Sequence[datetime],
    *,
    strict: bool = False,
) -> AlignedTable:
    """One row per instant, one column group per spec.

    Each spec is ``{"name": ..., "series": "provider:code", "transform": "level"}`` (transform
    optional).  Columns: ``instant``, then ``<name>`` (value as ``float``), ``<name>_period``
    (period used) and ``<name>_pit`` (``estimated`` when any value used was estimated, else the
    pit of the period used).  ``table.coverage`` summarises per spec how many instants had a
    value and what share of those relied on ``estimated`` rows.
    """
    if isinstance(specs, (str, bytes)) or not specs:
        raise MacroError("specs must be a non-empty list of mappings")
    columns: dict[str, list[object]] = {"instant": [m.astimezone(UTC) for m in instants]}
    coverage: dict[str, Coverage] = {}
    for spec in specs:
        if not isinstance(spec, Mapping) or not {"name", "series"} <= spec.keys():
            raise MacroError("each spec needs 'name' and 'series'")
        unknown = set(spec) - {"name", "series", "transform"}
        if unknown:
            raise MacroError(f"unknown spec keys {sorted(unknown)}")
        name = spec["name"]
        if not isinstance(name, str) or not name or name in columns or name in coverage:
            raise MacroError(f"spec name {name!r} is empty or duplicated")
        found = _replay(store, spec["series"], instants, spec.get("transform", "level"), strict)
        columns[name] = [a.value for a in found]
        columns[f"{name}_period"] = [a.period if a.value is not None else None for a in found]
        columns[f"{name}_pit"] = [a.pit if a.value is not None else None for a in found]
        have = [a for a in found if a.value is not None]
        coverage[name] = Coverage(
            len(found), len(have), sum(1 for a in have if a.pit == "estimated")
        )
    table = AlignedTable(columns, name="macro_aligned")
    table.coverage = coverage
    return table
