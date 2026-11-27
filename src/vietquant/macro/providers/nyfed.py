"""New York Fed Markets Data API: the secured and unsecured reference rates, keyless.

Endpoints (https://markets.newyorkfed.org/static/docs/markets-api.html)::

    https://markets.newyorkfed.org/api/rates/secured/{sofr,tgcr,bgcr,sofrai}/search.json
    https://markets.newyorkfed.org/api/rates/unsecured/{effr,obfr}/search.json

with ``startDate`` and ``endDate``.  Series code ``<TYPE>[:<field>]``:

* ``TYPE``: ``SOFR``, ``TGCR``, ``BGCR`` (secured), ``EFFR``, ``OBFR`` (unsecured) or ``SOFRAI``
  (the SOFR averages and index).
* ``field``: ``rate`` (default), ``p1``/``p25``/``p75``/``p99`` (volume-weighted percentiles),
  ``volume`` (transaction volume, USD billions); ``EFFR`` also ``target_low``/``target_high``
  (the FOMC target range); ``SOFRAI`` has ``avg30``, ``avg90``, ``avg180`` and ``index``
  instead (``rate`` is not defined there).

Examples: ``SOFR``, ``EFFR:p25``, ``BGCR:volume``, ``SOFRAI:index``.

Daily; the period is the rate's ``effectiveDate`` (the business day the trades took place);
for ``SOFRAI`` it is the publication (value) date.

Point in time.  The page of each rate states when it is published
(https://www.newyorkfed.org/markets/reference-rates/additional-information-about-reference-rates,
read 2026-11-27): SOFR, TGCR and BGCR "approximately 8:00 a.m. ET" on the next business day, the
SOFR averages and index shortly after that, on their value date; EFFR and OBFR "approximately
9:00 a.m. ET" on the next business day.  The same page says a rate may be revised the same day
at approximately 2:30 p.m. ET (the API marks it in ``revisionIndicator``) and never later.
Because the times are approximate, ``available_at`` adds one hour (09:00 ET for the secured
rates, 10:00 ET for the unsecured rates, 15:30 ET for a revised value) and ``pit`` is
``"release"``.  The next business day skips weekends, United States federal holidays (observed
on the Friday and the Monday) and Good Friday (the New York Fed holiday schedule
https://www.newyorkfed.org/aboutthefed/holiday_schedule and SIFMA closures); it may be later than
the true day when the sets differ (never earlier), and an unscheduled closure is not known.

Terms (https://www.newyorkfed.org/privacy/termsofuse, "Use Restrictions: Reference Rates"): use,
copying and distribution are licensed; anyone using or distributing reference rate data must
include "The [NAME OF DATA] is subject to the Terms of Use posted at newyorkfed.org. The New York
Fed is not responsible for publication of the [DATA NAME] by [NAME OF PUBLISHER], does not
sanction or endorse any particular republication, and has no liability for your use."  SOFR and
BGCR data are calculated with data licensed from DTCC Solutions LLC, which has no liability for
the content.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime, time, timedelta
from typing import ClassVar
from zoneinfo import ZoneInfo

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["NyFedProvider", "next_business_day"]

_NAME = "nyfed"
_BASE = "https://markets.newyorkfed.org/api/rates"
_LIMITER = RateLimiter(2.0)
_MAX_BYTES = 20 * 1024 * 1024
_ET = ZoneInfo("America/New_York")
_TERMS = "https://www.newyorkfed.org/privacy/termsofuse"
_DOCS = "https://markets.newyorkfed.org/static/docs/markets-api.html"
_LICENSE = (
    "New York Fed Terms of Use: use, copy, distribute and modify allowed; reference rate data "
    "must carry the notice 'The [NAME OF DATA] is subject to the Terms of Use posted at "
    "newyorkfed.org. The New York Fed is not responsible for publication of the [DATA NAME] by "
    "[NAME OF PUBLISHER], does not sanction or endorse any particular republication, and has "
    "no liability for your use.' SOFR and BGCR data use DTCC Solutions LLC data"
)
_NOTICE = (
    "Required notice: 'The reference rate data is subject to the Terms of Use posted at "
    "newyorkfed.org. The New York Fed is not responsible for publication of the data by "
    "vietquant, does not sanction or endorse any particular republication, and has no "
    "liability for your use.'"
)

#: First value date of each rate (the API's history starts there): SOFR family
#: https://www.newyorkfed.org/markets/reference-rates/sofr (SOFR first published 2018-04-03 for
#: 2018-04-02), OBFR 2016-03-01 and EFFR https://www.newyorkfed.org/markets/reference-rates/effr
#: (series from 2000-07-03, probed 2026-11-27).
_FIRST = {
    "SOFR": date(2018, 4, 2),
    "TGCR": date(2018, 4, 2),
    "BGCR": date(2018, 4, 2),
    "SOFRAI": date(2018, 4, 2),
    "OBFR": date(2016, 3, 1),
    "EFFR": date(2000, 7, 3),
}
_PATH = {
    "SOFR": "secured/sofr",
    "TGCR": "secured/tgcr",
    "BGCR": "secured/bgcr",
    "SOFRAI": "secured/sofrai",
    "EFFR": "unsecured/effr",
    "OBFR": "unsecured/obfr",
}
_TITLE = {
    "SOFR": "Secured Overnight Financing Rate (SOFR)",
    "TGCR": "Tri-Party General Collateral Rate (TGCR)",
    "BGCR": "Broad General Collateral Rate (BGCR)",
    "SOFRAI": "SOFR Averages and Index",
    "EFFR": "Effective Federal Funds Rate (EFFR)",
    "OBFR": "Overnight Bank Funding Rate (OBFR)",
}
_PAGES = {
    "SOFR": "https://www.newyorkfed.org/markets/reference-rates/sofr",
    "TGCR": "https://www.newyorkfed.org/markets/reference-rates/tgcr",
    "BGCR": "https://www.newyorkfed.org/markets/reference-rates/bgcr",
    "SOFRAI": "https://www.newyorkfed.org/markets/reference-rates/sofr-averages-and-index",
    "EFFR": "https://www.newyorkfed.org/markets/reference-rates/effr",
    "OBFR": "https://www.newyorkfed.org/markets/reference-rates/obfr",
}
#: field -> (JSON key, unit, scale, title suffix)
_FIELDS: dict[str, tuple[str, str, int, str]] = {
    "rate": ("percentRate", "percent", 0, "rate"),
    "p1": ("percentPercentile1", "percent", 0, "1st volume-weighted percentile"),
    "p25": ("percentPercentile25", "percent", 0, "25th volume-weighted percentile"),
    "p75": ("percentPercentile75", "percent", 0, "75th volume-weighted percentile"),
    "p99": ("percentPercentile99", "percent", 0, "99th volume-weighted percentile"),
    "volume": ("volumeInBillions", "USD", 9, "transaction volume"),
    "target_low": ("targetRateFrom", "percent", 0, "FOMC target range, lower bound"),
    "target_high": ("targetRateTo", "percent", 0, "FOMC target range, upper bound"),
    "avg30": ("average30day", "percent", 0, "30-day compounded average"),
    "avg90": ("average90day", "percent", 0, "90-day compounded average"),
    "avg180": ("average180day", "percent", 0, "180-day compounded average"),
    "index": ("index", "index, 1.00000000 on 2018-04-02", 0, "index"),
}
_COMMON = ("rate", "p1", "p25", "p75", "p99", "volume")
_ALLOWED = {
    "SOFR": _COMMON,
    "TGCR": _COMMON,
    "BGCR": _COMMON,
    "OBFR": _COMMON,
    "EFFR": (*_COMMON, "target_low", "target_high"),
    "SOFRAI": ("avg30", "avg90", "avg180", "index"),
}
#: Release time (ET, hour) of the first publication, one hour after the stated approximate time.
_RELEASE_HOUR = {"SOFR": 9, "TGCR": 9, "BGCR": 9, "SOFRAI": 9, "EFFR": 10, "OBFR": 10}
_REVISED = time(15, 30)


def _code(kind: str, field: str) -> str:
    default = "avg30" if kind == "SOFRAI" else "rate"
    return kind if field == default else f"{kind}:{field}"


def _meta(kind: str, field: str) -> SeriesMeta:
    key, unit, scale, suffix = _FIELDS[field]
    notes = [
        "Daily; the period is the effective (value) date"
        + (" = publication date." if kind == "SOFRAI" else "; published the next business day."),
        f"available_at: stated publication time (~{_RELEASE_HOUR[kind] - 1}:00 a.m. ET) plus one "
        "hour; a same-day revision is dated 15:30 ET.",
        _NOTICE,
    ]
    return SeriesMeta(
        provider=_NAME,
        code=_code(kind, field),
        title=f"{_TITLE[kind]}, {suffix}",
        frequency="D",
        unit=unit,
        area="USA",
        concept="",
        seasonal="",
        scale=scale,
        source_url=_PAGES[kind],
        license=_LICENSE,
        notes=tuple(notes),
    )


_CURATED: tuple[SeriesMeta, ...] = tuple(
    _meta(kind, field) for kind in _PATH for field in _ALLOWED[kind]
)
_BY_CODE = {m.code: m for m in _CURATED}


# -- business days --------------------------------------------------------------------------


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_monday(year: int, month: int) -> date:
    last = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=last.weekday())


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (a + 11 * h) // 319
    r = (2 * e + 2 * i - k - h + m + 32) % 7
    month, day = divmod(h - m + r + 90, 25)
    return date(year, month, day + 1)


def _closed_days(year: int) -> set[date]:
    """Days of ``year`` on which the rates are not published: United States federal holidays
    (a Saturday holiday also closes the Friday, a Sunday holiday the Monday) and Good Friday.
    Federal holidays: 5 U.S.C. 6103 (https://www.law.cornell.edu/uscode/text/5/6103)."""
    fixed = [date(year, 1, 1), date(year, 6, 19), date(year, 7, 4), date(year, 11, 11)]
    fixed.append(date(year, 12, 25))
    days = {d for day in fixed for d in (day, *_observed(day))}
    days.update(_observed(date(year + 1, 1, 1)))  # a Saturday 1 January closes 31 December
    days |= {
        _nth_weekday(year, 1, 0, 3),  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),  # Washington's Birthday
        _last_monday(year, 5),  # Memorial Day
        _nth_weekday(year, 9, 0, 1),  # Labor Day
        _nth_weekday(year, 10, 0, 2),  # Columbus Day
        _nth_weekday(year, 11, 3, 4),  # Thanksgiving
        _easter(year) - timedelta(days=2),  # Good Friday
    }
    return days


def _observed(day: date) -> tuple[date, ...]:
    if day.weekday() == 5:
        return (day - timedelta(days=1),)
    if day.weekday() == 6:
        return (day + timedelta(days=1),)
    return ()


def next_business_day(day: date) -> date:
    """The first weekday after ``day`` that is not a U.S. federal holiday or Good Friday."""
    cursor = day + timedelta(days=1)
    while cursor.weekday() >= 5 or cursor in _closed_days(cursor.year):
        cursor += timedelta(days=1)
    return cursor


def _available(kind: str, effective: date, revised: bool) -> datetime:
    day = effective if kind == "SOFRAI" else next_business_day(effective)
    clock = _REVISED if revised else time(_RELEASE_HOUR[kind], 0)
    return datetime.combine(day, clock, tzinfo=_ET).astimezone(UTC)


def _parse_code(code: str) -> tuple[str, str]:
    kind, _, field = code.strip().partition(":")
    kind = kind.upper()
    if kind not in _PATH:
        raise AdapterError(f"{_NAME}: unknown rate {kind!r}; known: {', '.join(_PATH)}")
    field = field.lower() or ("avg30" if kind == "SOFRAI" else "rate")
    if field not in _ALLOWED[kind]:
        raise AdapterError(f"{_NAME}: {kind} has no field {field!r}; known: {_ALLOWED[kind]}")
    return kind, field


class NyFedProvider:
    """NY Fed reference rates (SOFR, EFFR, OBFR, TGCR, BGCR, SOFR averages); no key."""

    info = MacroProviderInfo(
        name=_NAME,
        title="New York Fed reference rates",
        coverage="SOFR, EFFR, OBFR, TGCR, BGCR, SOFR averages and index, percentiles, volumes",
        areas=("USA",),
        requires_key=False,
        free_tier="keyless; no published rate limit; this client sends 2 requests per second",
        terms_url=_TERMS,
        docs_url=_DOCS,
        license=_LICENSE,
        env=(),
        vintages=True,
        verified=(
            "keyless fetch, 2026-11-27 (SOFR 2160 daily points since 2018-04-02, EFFR:p25, "
            "SOFRAI:index; a same-day revision was not seen live, that path is fixture-tested)"
        ),
        notes=(
            "Code: '<SOFR|TGCR|BGCR|EFFR|OBFR>[:rate|p1|p25|p75|p99|volume]'; SOFRAI: "
            "avg30|avg90|avg180|index; EFFR also target_low|target_high.",
            "Points carry pit='release': next business day 08:00 ET (SOFR, TGCR, BGCR) or 09:00 ET "
            "(EFFR, OBFR) plus one hour; same-day revisions 14:30 ET plus one hour.",
            "Using or distributing the data requires the New York Fed reference rate notice "
            "(see license).",
            "vintage=t keeps the points whose available_at is at or before t.",
        ),
    )

    #: Days after the effective date: the next business day (up to 3 calendar days over a
    #: weekend, 4 over a holiday weekend), 8:00-9:00 a.m. ET (see the module docstring).
    publication_lag: ClassVar[Mapping[str, int]] = {"D": 4}
    #: [unverified] polite: the rates change once per business day; the NY Fed states no limit.
    min_interval_s: ClassVar[float] = 60.0

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        return common.match_curated(query, _CURATED, limit)

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        kind, field = _parse_code(code)
        if vintage is not None and (vintage.tzinfo is None or vintage.utcoffset() is None):
            raise AdapterError(f"{_NAME}: vintage must be timezone-aware")
        lo, hi = common.bounds(start, end)
        first = max(lo, _FIRST[kind]) if lo else _FIRST[kind]
        last = hi or common.utcnow().date()
        params = {"startDate": first.isoformat(), "endDate": last.isoformat()}
        path = f"{_PATH[kind]}/search.json"
        raw = request("GET", f"{_BASE}/{path}", params=params, limiter=_LIMITER)
        payload = common.load_json(raw, _NAME, max_bytes=_MAX_BYTES, decimal_floats=True)
        rows = payload.get("refRates") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise AdapterError(f"{_NAME}: unexpected response for {kind}")
        key = _FIELDS[field][0]
        points: list[MacroPoint] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            try:
                effective = date.fromisoformat(str(row.get("effectiveDate")))
            except ValueError:
                continue
            value = common.to_decimal(row.get(key))
            if value is None:
                continue
            at = _available(kind, effective, bool(str(row.get("revisionIndicator") or "").strip()))
            if vintage is not None and at > vintage:
                continue
            if effective < first or effective > last:
                continue
            points.append(MacroPoint(effective.isoformat(), value, at, "release"))
        points.sort(key=lambda p: p.period)
        warnings = [] if points else ["no observations in the requested window"]
        meta = _BY_CODE.get(_code(kind, field)) or _meta(kind, field)
        return FetchResult(
            meta,
            tuple(points),
            common.citation(_NAME, f"/api/rates/{path}", params, [raw]),
            tuple(warnings),
        )
