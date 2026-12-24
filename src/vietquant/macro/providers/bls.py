"""US Bureau of Labor Statistics Public Data API (CPI, employment, PPI, JOLTS, ECI, ...).

Endpoints (https://www.bls.gov/developers/api_faqs.htm):

* ``https://api.bls.gov/publicAPI/v2/timeseries/data/``: registered (``BLS_API_KEY``), 500 queries
  a day, 50 series per query, 20 years per query, 50 requests per 10 seconds, catalog metadata.
* ``https://api.bls.gov/publicAPI/v1/timeseries/data/``: no key, 25 queries a day, 25 series per
  query, 10 years per query, 50 requests per 10 seconds, no metadata.

BLS documents v2 as requiring registration, so without a key this provider uses v1; with the
key it uses v2 and sends the key in the JSON body, never in the URL.  Every window of years
counts as one query against the daily limit.

Codes are BLS series ids (``CUSR0000SA0``).  BLS has no search API: ``search`` matches a short
curated list of headline series.  Values are the latest ones BLS serves (no vintages); BLS
publishes revised series in place, so rows are dated by ``publication_lag``.  The release
schedule pages (``https://www.bls.gov/schedule/news_release/``, ``bls.ics``) answer automated
clients with HTTP 403 (checked 2026-11-27), so no per-point release dates are used.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, ClassVar

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError, credential
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers._common import (
    bounds,
    check_vintage,
    citation,
    load_json,
    match_curated,
    parse_decimal,
    points_in_bounds,
)

__all__ = ["BlsProvider"]

_V1 = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
_V2 = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
_LIMITER = RateLimiter(2.0)  # BLS allows 50 requests per 10 s
_MAX_WINDOWS = 5
_LICENSE = "US government work, public domain; cite BLS (https://www.bls.gov/opub/copyright-information.htm)"
_TERMS = "https://www.bls.gov/developers/termsOfService.htm"

_MOST = "https://data.bls.gov/cgi-bin/surveymost?"


def _meta(
    code: str,
    title: str,
    frequency: str,
    unit: str,
    concept: str,
    seasonal: str,
    db: str,
    scale: int = 0,
    notes: tuple[str, ...] = (),
) -> SeriesMeta:
    return SeriesMeta(
        provider="bls",
        code=code,
        title=title,
        frequency=frequency,
        unit=unit,
        area="USA",
        concept=concept,
        seasonal=seasonal,
        scale=scale,
        source_url=_MOST + db,
        license=_LICENSE,
        notes=notes,
    )


#: Curated headline series; ``source_url`` is the survey's "most requested series" page.  Titles
#: and base periods of CUUR0000SA0L1E, WPSFD4 and WPUFD4 read from data.bls.gov/timeseries
#: on 2026-12-23.
_CURATED: tuple[SeriesMeta, ...] = (
    _meta(
        "CUSR0000SA0",
        "CPI-U, U.S. city average, all items (1982-84=100), seasonally adjusted",
        "M",
        "index 1982-84=100",
        "cpi_index",
        "SA",
        "cu",
    ),
    _meta(
        "CUUR0000SA0",
        "CPI-U, U.S. city average, all items (1982-84=100), not seasonally adjusted",
        "M",
        "index 1982-84=100",
        "cpi_index",
        "NSA",
        "cu",
    ),
    _meta(
        "CUSR0000SA0L1E",
        "CPI-U core: all items less food and energy (1982-84=100), seasonally adjusted",
        "M",
        "index 1982-84=100",
        "core_cpi_index",
        "SA",
        "cu",
    ),
    _meta(
        "CUUR0000SA0L1E",
        "CPI-U core: all items less food and energy (1982-84=100), not seasonally adjusted",
        "M",
        "index 1982-84=100",
        "core_cpi_index",
        "NSA",
        "cu",
    ),
    _meta(
        "LNS14000000",
        "Unemployment rate, civilian labor force 16 years and over, seasonally adjusted",
        "M",
        "percent",
        "unemployment_rate",
        "SA",
        "ln",
    ),
    _meta(
        "CES0000000001",
        "All employees, total nonfarm (payrolls), seasonally adjusted, thousands",
        "M",
        "persons",
        "",
        "SA",
        "ce",
        scale=3,
    ),
    _meta(
        "CES0500000003",
        "Average hourly earnings of all employees, total private, seasonally adjusted",
        "M",
        "USD per hour",
        "",
        "SA",
        "ce",
    ),
    _meta(
        "WPSFD4",
        "PPI final demand, seasonally adjusted",
        "M",
        "index Nov 2009=100",
        "ppi_index",
        "SA",
        "wp",
    ),
    _meta(
        "WPUFD4",
        "PPI final demand, not seasonally adjusted",
        "M",
        "index Nov 2009=100",
        "ppi_index",
        "NSA",
        "wp",
    ),
    _meta(
        "JTS000000000000000JOL",
        "JOLTS job openings, total nonfarm, seasonally adjusted, thousands",
        "M",
        "persons",
        "",
        "SA",
        "jt",
        scale=3,
    ),
    _meta(
        "CIS1010000000000I",
        "Employment cost index, total compensation, civilian, seasonally adjusted (Dec 2005=100)",
        "Q",
        "index Dec 2005=100",
        "",
        "SA",
        "ci",
        notes=("Quarterly; 'Dec 2005=100' base from the BLS ECI series description.",),
    ),
)

_SEASONAL = {"seasonally adjusted": "SA", "not seasonally adjusted": "NSA"}


def _period(year: str, per: str) -> tuple[str | None, str]:
    """Canonical period of one BLS observation and its kind (``M``, ``Q``, ``S``, ``A`` or
    ``avg`` for an annual average of a sub-annual series, which is skipped)."""
    try:
        yr = int(year)
        letter, n = per[0], int(per[1:])
    except (ValueError, IndexError):
        return None, "?"
    if letter == "M":
        return (f"{yr}-{n:02d}", "M") if 1 <= n <= 12 else (None, "avg")
    if letter == "Q":
        return (f"{yr}-Q{n}", "Q") if 1 <= n <= 4 else (None, "avg")
    if letter == "S":
        return (f"{yr}-S{n}", "S") if n in (1, 2) else (None, "avg")
    if letter == "A" and n == 1:
        return f"{yr}", "A"
    return None, "?"


class BlsProvider:
    """BLS Public Data API; the key ``BLS_API_KEY`` is optional (v1 without, v2 with)."""

    info = MacroProviderInfo(
        name="bls",
        title="US Bureau of Labor Statistics",
        coverage="US CPI, employment, wages, PPI, JOLTS, employment cost index (BLS series ids)",
        areas=("USA",),
        requires_key=False,
        free_tier=(
            "no key (API v1): 25 queries/day, 25 series/query, 10 years/query; "
            "free key (API v2): 500 queries/day, 50 series/query, 20 years/query; "
            "both 50 requests per 10 s (https://www.bls.gov/developers/api_faqs.htm)"
        ),
        terms_url=_TERMS,
        docs_url="https://www.bls.gov/developers/api_signature_v2.htm",
        license=_LICENSE,
        env=("BLS_API_KEY",),
        vintages=False,
        verified="keyless (v1) search and fetch, 2026-11-27",
        notes=(
            "search() matches a curated list of headline series ids; BLS has no search API.",
            "Annual-average periods (M13, Q05, S03) of sub-annual series are skipped.",
            "Preliminary values (footnote code P) are reported in the fetch warnings.",
            "Release-schedule pages block automated clients (HTTP 403), so points are dated "
            "from publication_lag, not from release calendars.",
        ),
    )

    #: Days after period end before a value is normally public.  The 2026 schedule of principal
    #: federal economic indicators (OMB, September 2025) puts employment, CPI and PPI within 15
    #: days of month end, ECI 30 days and productivity 36-37 days after the quarter; JOLTS comes
    #: about 5 weeks after the month.  The releases moved by the 2025 appropriations lapse
    #: (https://www.bls.gov/bls/2025-lapse-revised-release-dates.htm, read 2026-12-23) are
    #: later: employment for September 2025 after 51 days, PPI after 56, ECI for 2025-Q3 after
    #: 71, productivity for 2025-Q4 after 64.
    publication_lag: ClassVar[Mapping[str, int]] = {"M": 45, "Q": 45, "S": 60, "A": 60}

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        return match_curated(query, _CURATED, limit)

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        check_vintage("bls", vintage)
        if not (5 <= len(code) <= 30 and code.isalnum() and code.upper() == code):
            raise AdapterError(f"bls: invalid series id {code!r} (upper-case letters and digits)")
        lo, hi = bounds(start, end)
        key = credential("BLS_API_KEY", required=False)
        window = 20 if key else 10
        last = hi.year if hi else datetime.now(UTC).year
        first = lo.year if lo else last - window + 1
        spans = [(y, min(y + window - 1, last)) for y in range(first, last + 1, window)]
        if len(spans) > _MAX_WINDOWS:
            raise AdapterError(
                f"bls: {first}-{last} needs {len(spans)} queries of {window} years; "
                f"narrow start/end (daily limit {'500' if key else '25'})"
            )
        url = _V2 if key else _V1
        bodies: list[bytes] = []
        messages: list[str] = []
        observed: dict[str, MacroPoint] = {}
        preliminary: list[str] = []
        kinds: set[str] = set()
        skipped_avg = 0
        catalog: dict[str, Any] = {}
        for y0, y1 in spans:
            body: dict[str, Any] = {"seriesid": [code], "startyear": str(y0), "endyear": str(y1)}
            if key:
                body["registrationkey"] = key
                body["catalog"] = True
            raw = request("POST", url, body=body, limiter=_LIMITER)
            bodies.append(raw)
            payload = load_json(raw, "bls")
            if not isinstance(payload, dict):
                raise AdapterError("bls: unexpected response shape")
            messages.extend(str(m) for m in payload.get("message") or [])
            if payload.get("status") != "REQUEST_SUCCEEDED":
                raise AdapterError(f"bls: {payload.get('status')}: {' '.join(messages)}"[:400])
            results = payload.get("Results")
            series = results.get("series") if isinstance(results, dict) else None
            if not series:
                continue
            entry = series[0]
            catalog = catalog or entry.get("catalog") or {}
            for row in entry.get("data") or []:
                period, kind = _period(str(row.get("year")), str(row.get("period")))
                if period is None:
                    skipped_avg += kind == "avg"
                    continue
                value = parse_decimal(row.get("value"))
                if value is None:
                    continue
                kinds.add(kind)
                observed[period] = MacroPoint(period, value)
                if any(f.get("code") == "P" for f in row.get("footnotes") or [] if f):
                    preliminary.append(period)
        points = points_in_bounds(observed.values(), lo, hi)
        if not points and messages:
            raise AdapterError(f"bls: {'; '.join(messages)}"[:400])
        warnings = list(dict.fromkeys(messages))
        if preliminary:
            warnings.append(f"preliminary (BLS footnote P): {', '.join(sorted(preliminary))}")
        if skipped_avg:
            warnings.append(f"skipped {skipped_avg} annual-average rows of a sub-annual series")
        curated = next((m for m in _CURATED if m.code == code), None)
        if curated is not None:
            meta = curated
        else:
            freq = next((k for k in ("M", "Q", "S", "A") if k in kinds), "M")
            if not kinds:
                warnings.append("no observations; frequency assumed monthly")
            meta = SeriesMeta(
                provider="bls",
                code=code,
                title=str(catalog.get("series_title") or f"BLS series {code}"),
                frequency=freq,
                area="USA",
                seasonal=_SEASONAL.get(str(catalog.get("seasonality", "")).lower(), ""),
                source_url=f"https://data.bls.gov/timeseries/{code}",
                license=_LICENSE,
            )
        if catalog.get("series_title") and curated is not None:
            meta = replace(meta, notes=(*meta.notes, f"BLS title: {catalog['series_title']}"))
        series_citation = citation(
            "bls",
            url.removeprefix("https://api.bls.gov"),
            {"seriesid": code, "years": f"{first}-{last}", "api": "v2" if key else "v1"},
            bodies,
            notes=tuple(warnings),
        )
        return FetchResult(meta, points, series_citation, tuple(warnings))
