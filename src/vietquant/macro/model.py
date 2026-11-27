"""Series metadata, point-in-time observations and fetch results for macro and micro data.

A series is one provider's code, identified as ``"<provider>:<code>"``.  Each observation is a
value for a ``period`` together with the instant it became known (``available_at``) and how
that instant was established (``pit``):

``vintage``
    The provider states when the value was published or revised (ALFRED ``realtime_start``,
    an IMF WEO vintage, an SEC filing's acceptance time).
``release``
    A sourced release calendar gives the publication date of that period.
``captured``
    First seen by one of our own fetches; ``available_at`` is that fetch's time.  Strictly
    point-in-time, but only from the first fetch on.
``estimated``
    Period end plus a conservative publication lag, because no source states the date.
    Research on such rows is approximate and reports say so.

Canonical ``period`` strings: ``"2025"`` (annual), ``"2025-S1"`` (half year), ``"2025-Q1"``,
``"2025-03"`` (month), ``"2025-03-14"`` (day; weekly series use the last day of the week).
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal

from vietquant.data.provenance import Citation

__all__ = [
    "FREQUENCIES",
    "PIT_KINDS",
    "FetchResult",
    "MacroError",
    "MacroPoint",
    "SeriesMeta",
    "period_end",
    "period_frequency",
    "period_start",
    "series_id",
    "split_series_id",
]

#: Annual, half-yearly, quarterly, monthly, weekly, daily.
FREQUENCIES = ("A", "S", "Q", "M", "W", "D")
PIT_KINDS = ("vintage", "release", "captured", "estimated")

_PERIOD = re.compile(r"^(\d{4})(?:-(S[12]|Q[1-4]|\d\d)(?:-(\d\d))?)?$")


class MacroError(ValueError):
    """Invalid series, period or store request (provider failures raise ``AdapterError``)."""


def series_id(provider: str, code: str) -> str:
    """``"<provider>:<code>"``; the provider name may not contain ``":"``."""
    if not provider or ":" in provider or provider.strip() != provider:
        raise MacroError(f"invalid provider name {provider!r}")
    if not code or code.strip() != code:
        raise MacroError(f"invalid series code {code!r}")
    return f"{provider}:{code}"


def split_series_id(value: str) -> tuple[str, str]:
    """Inverse of :func:`series_id`."""
    provider, sep, code = value.partition(":")
    if not sep:
        raise MacroError(f"series id {value!r} is not '<provider>:<code>'")
    series_id(provider, code)
    return provider, code


def period_frequency(period: str) -> str:
    """``"A"``, ``"S"``, ``"Q"``, ``"M"`` or ``"D"`` for a canonical period string."""
    match = _PERIOD.match(period) if isinstance(period, str) else None
    if match is None:
        raise MacroError(f"period {period!r} is not canonical (2025, 2025-S1, 2025-Q1, ...)")
    _, middle, day = match.groups()
    if middle is None:
        return "A"
    if day is not None:
        try:
            date.fromisoformat(period)
        except ValueError:
            raise MacroError(f"invalid day {period!r}") from None
        return "D"
    if middle[0] == "S":
        return "S"
    if middle[0] == "Q":
        return "Q"
    if not 1 <= int(middle) <= 12:
        raise MacroError(f"invalid month in {period!r}")
    return "M"


def period_end(period: str) -> date:
    """Last calendar day of ``period``."""
    kind = period_frequency(period)
    year = int(period[:4])
    if kind == "A":
        return date(year, 12, 31)
    if kind == "S":
        return date(year, 6, 30) if period[6] == "1" else date(year, 12, 31)
    if kind == "D":
        return date.fromisoformat(period)
    month = 3 * int(period[6]) if kind == "Q" else int(period[5:7])
    return date(year, month, calendar.monthrange(year, month)[1])


def period_start(period: str) -> date:
    """First calendar day of ``period``."""
    kind = period_frequency(period)
    year = int(period[:4])
    if kind == "A":
        return date(year, 1, 1)
    if kind == "S":
        return date(year, 1 if period[6] == "1" else 7, 1)
    if kind == "D":
        return date.fromisoformat(period)
    month = 3 * int(period[6]) - 2 if kind == "Q" else int(period[5:7])
    return date(year, month, 1)


@dataclass(frozen=True, slots=True)
class SeriesMeta:
    """What a series measures and where it comes from.

    ``area`` is an ISO 3166-1 alpha-3 code (``"VNM"``) or an aggregate code from
    :mod:`vietquant.macro.regions` (``"WLD"``, ``"EA20"``, ``"ASEAN"``); empty when the series
    is not geographic (a company, a commodity).  ``scale`` is the power of ten of the unit, so
    a value ``v`` means ``v * 10**scale`` ``unit`` (``6`` for millions).
    """

    provider: str
    code: str
    title: str
    frequency: str
    unit: str = ""
    area: str = ""
    concept: str = ""
    seasonal: str = ""
    scale: int = 0
    source_url: str = ""
    license: str = ""
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        series_id(self.provider, self.code)
        if self.frequency not in FREQUENCIES:
            raise MacroError(f"{self.id}: frequency must be one of {FREQUENCIES}")
        if self.seasonal not in ("", "SA", "NSA"):
            raise MacroError(f"{self.id}: seasonal must be '', 'SA' or 'NSA'")

    @property
    def id(self) -> str:
        return f"{self.provider}:{self.code}"


@dataclass(frozen=True, slots=True)
class MacroPoint:
    """One value of a series for ``period``.

    ``available_at`` and ``pit`` are set together when the provider states when the value was
    known (``"vintage"``) or a release calendar does (``"release"``); otherwise both are left
    empty and :mod:`vietquant.macro.store` assigns ``"captured"`` or ``"estimated"`` at ingest.
    ``revision`` labels a provider vintage (``"2024-04"`` for a WEO edition); empty otherwise.
    """

    period: str
    value: Decimal
    available_at: datetime | None = None
    pit: str = ""
    revision: str = ""

    def __post_init__(self) -> None:
        period_frequency(self.period)
        if not isinstance(self.value, Decimal) or not self.value.is_finite():
            raise MacroError(f"{self.period}: value must be a finite Decimal")
        if (self.available_at is None) != (self.pit == ""):
            raise MacroError(f"{self.period}: set available_at and pit together")
        if self.available_at is not None:
            if self.available_at.tzinfo is None or self.available_at.utcoffset() is None:
                raise MacroError(f"{self.period}: available_at must be timezone-aware")
            if self.pit not in ("vintage", "release"):
                raise MacroError(f"{self.period}: providers set pit 'vintage' or 'release' only")
            object.__setattr__(self, "available_at", self.available_at.astimezone(UTC))


@dataclass(frozen=True, slots=True)
class FetchResult:
    """A provider's answer for one series: metadata, points (period order) and citation."""

    meta: SeriesMeta
    points: tuple[MacroPoint, ...]
    citation: Citation
    warnings: tuple[str, ...] = field(default=())
