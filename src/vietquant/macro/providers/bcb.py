"""Banco Central do Brasil SGS time series (Selic, IPCA, PTAX, ...), keyless.

Endpoint ``https://api.bcb.gov.br/dados/serie/bcdata.sgs.<code>/dados?formato=json&dataInicial=
dd/mm/yyyy&dataFinal=dd/mm/yyyy``; answer ``[{"data": "dd/mm/yyyy", "valor": "13.75"}, ...]``.

* Dates are ``dd/mm/yyyy``.  Monthly and quarterly series are stamped with the first day of
  the period (``01/09/2026`` is September); daily series with the day.
* Daily series accept a window of at most 10 years (HTTP 406 otherwise, observed
  2026-11-27: 2017-01-01..2026-12-31 passes, 2016-01-01..2026-12-31 fails), so requests for
  daily or unknown-frequency series are split into windows of 10 calendar years.
* An unknown code answers HTTP 200 with an HTML page; that is reported as an error.
* Some series carry future-dated rows (the Selic target series 432 is extended ahead of today);
  rows dated after today are dropped and counted in the warnings.

Codes are SGS series numbers (``432``); the SGS locator
(https://www3.bcb.gov.br/sgspub/) is the BCB search tool and is not an API, so ``search``
matches a curated list and echoes a numeric code.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import ClassVar

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers._common import (
    bounds,
    check_size,
    check_vintage,
    citation,
    infer_frequency,
    match_curated,
    parse_decimal,
    period_of,
    points_in_bounds,
)

__all__ = ["BcbProvider"]

_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"
_LIMITER = RateLimiter(2.0)
_WINDOW_YEARS = 10
_MAX_WINDOWS = 8
_DEFAULT_START = date(2000, 1, 1)
_PORTAL = "https://dadosabertos.bcb.gov.br/"
_SGS = "https://www3.bcb.gov.br/sgspub/"
_LICENSE = "BCB open data (Dados Abertos); cite Banco Central do Brasil [licence text unverified]"
_CODE = re.compile(r"^\d{1,7}$")


def _meta(code: int, title: str, freq: str, unit: str, concept: str) -> SeriesMeta:
    return SeriesMeta(
        provider="bcb",
        code=str(code),
        title=title,
        frequency=freq,
        unit=unit,
        area="BRA",
        concept=concept,
        source_url=_SGS,
        license=_LICENSE,
    )


#: Curated; each code is listed in the BCB SGS locator (``source_url``) and answered with data
#: by the API on 2026-11-27.
_CURATED: tuple[SeriesMeta, ...] = (
    _meta(
        432,
        "Selic target rate (meta Selic defined by Copom)",
        "D",
        "percent per year",
        "policy_rate",
    ),
    _meta(11, "Selic overnight rate, daily", "D", "percent per day", ""),
    _meta(
        1178,
        "Selic rate annualised on a 252-day basis, daily",
        "D",
        "percent per year",
        "overnight_rate",
    ),
    _meta(4390, "Selic accumulated in the month", "M", "percent", ""),
    _meta(
        4189,
        "Selic annualised on a 252-day basis, monthly",
        "M",
        "percent per year",
        "overnight_rate",
    ),
    _meta(433, "IPCA consumer prices, monthly change (IBGE)", "M", "percent", ""),
    _meta(13522, "IPCA consumer prices, accumulated 12 months (IBGE)", "M", "percent", "cpi_yoy"),
    _meta(189, "IGP-M general market price index, monthly change (FGV)", "M", "percent", ""),
    _meta(24369, "Unemployment rate, PNAD Contínua (IBGE)", "M", "percent", "unemployment_rate"),
    _meta(
        1,
        "Exchange rate, free market, US dollar (sell), PTAX, daily",
        "D",
        "BRL per USD",
        "fx_usd",
    ),
    _meta(21619, "Exchange rate, free market, euro (sell), daily", "D", "BRL per EUR", ""),
)


def _bcb_date(day: date) -> str:
    return f"{day.day:02d}/{day.month:02d}/{day.year}"


def _windows(first: date, last: date) -> list[tuple[date, date]]:
    """Consecutive windows of ``_WINDOW_YEARS`` calendar years from ``first`` to ``last``."""
    spans: list[tuple[date, date]] = []
    cursor = first
    while cursor <= last:
        try:
            nxt = cursor.replace(year=cursor.year + _WINDOW_YEARS)
        except ValueError:  # 29 February
            nxt = cursor.replace(year=cursor.year + _WINDOW_YEARS, day=28)
        stop = min(date.fromordinal(nxt.toordinal() - 1), last)
        spans.append((cursor, stop))
        cursor = date.fromordinal(stop.toordinal() + 1)
    return spans


def _rows(raw: bytes, code: str) -> list[tuple[date, Decimal]]:
    check_size(raw, "bcb")
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise AdapterError(
            f"bcb: no data for series {code!r} (unknown code or error page)"
        ) from None
    if isinstance(data, dict):
        raise AdapterError(f"bcb: {data.get('error') or data.get('message') or 'error'}"[:300])
    if not isinstance(data, list):
        raise AdapterError("bcb: unexpected response shape")
    out: list[tuple[date, Decimal]] = []
    for row in data:
        try:
            day = datetime.strptime(str(row["data"]), "%d/%m/%Y").date()  # noqa: DTZ007
        except (KeyError, ValueError):
            continue
        value = parse_decimal(row.get("valor"))
        if value is not None:
            out.append((day, value))
    return out


class BcbProvider:
    """BCB SGS; no key."""

    info = MacroProviderInfo(
        name="bcb",
        title="Banco Central do Brasil, SGS time series",
        coverage="Brazil Selic, IPCA, unemployment, PTAX and other exchange rates (SGS codes)",
        areas=("BRA",),
        requires_key=False,
        free_tier="keyless; 10-year window for daily series (client chunks); 2 requests/second",
        terms_url=_PORTAL,
        docs_url=_PORTAL,
        license=_LICENSE,
        env=(),
        vintages=False,
        verified="keyless search and fetch, 2026-11-27",
        notes=(
            "Code: the SGS series number, e.g. '432' (Selic target), '433' (IPCA), '1' (PTAX).",
            "Rows dated after today are dropped; a monthly value for the running month is flagged.",
            "Frequency of a code outside the curated list is inferred from its dates.",
        ),
    )

    #: [unverified] conservative.  Daily rates are public the same or next business day; IPCA
    #: and unemployment follow the IBGE calendar, about 10 days to 6 weeks after the month
    #: (https://www.ibge.gov.br/calendario-novo.html).
    publication_lag: ClassVar[Mapping[str, int]] = {"D": 2, "M": 45, "Q": 90, "A": 180}

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        hits = match_curated(query, _CURATED, limit)
        code = query.strip()
        if _CODE.match(code) and all(m.code != code for m in hits) and len(hits) < limit:
            hits.append(
                SeriesMeta(
                    provider="bcb",
                    code=code,
                    title=f"SGS series {code} (not looked up; frequency inferred at fetch)",
                    frequency="D",
                    area="BRA",
                    source_url=_SGS,
                    license=_LICENSE,
                    notes=("Pass-through code.",),
                )
            )
        return hits

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        check_vintage("bcb", vintage)
        if not _CODE.match(code):
            raise AdapterError(f"bcb: invalid SGS code {code!r} (digits only)")
        lo, hi = bounds(start, end)
        today = datetime.now(UTC).date()
        curated = next((m for m in _CURATED if m.code == code), None)
        url = _URL.format(code=code)
        warnings: list[str] = []
        bodies: list[bytes] = []
        found: list[tuple[date, Decimal]] = []
        requests: list[dict[str, str]]
        if curated is not None and curated.frequency != "D":
            requests = [{"formato": "json"}]
            if lo:
                requests[0]["dataInicial"] = _bcb_date(lo)
            if hi:
                requests[0]["dataFinal"] = _bcb_date(hi)
        else:
            if lo is None:
                warnings.append(f"start defaulted to {_DEFAULT_START}; pass start for earlier data")
            spans = _windows(lo or _DEFAULT_START, min(hi or today, today))
            if len(spans) > _MAX_WINDOWS:
                raise AdapterError(f"bcb: {len(spans)} windows of 10 years; narrow start/end")
            requests = [
                {"formato": "json", "dataInicial": _bcb_date(a), "dataFinal": _bcb_date(b)}
                for a, b in spans
            ]
        for params in requests:
            raw = request("GET", url, params=params, limiter=_LIMITER)
            bodies.append(raw)
            found.extend(_rows(raw, code))
        observed = dict(found)
        freq = curated.frequency if curated else infer_frequency(list(observed))
        if freq is None:
            freq = "D"
            warnings.append("frequency assumed daily: fewer than two observations")
        future = [d for d in observed if d > today]
        if future:
            warnings.append(
                f"dropped {len(future)} rows dated after today ({min(future)}..{max(future)})"
            )
        points = points_in_bounds(
            (MacroPoint(period_of(d, freq), v) for d, v in sorted(observed.items()) if d <= today),
            lo,
            hi,
        )
        if freq == "M" and points and points[-1].period == f"{today.year}-{today.month:02d}":
            warnings.append(f"{points[-1].period} is the running month and may be incomplete")
        meta = curated or SeriesMeta(
            provider="bcb",
            code=code,
            title=f"BCB SGS series {code}",
            frequency=freq,
            area="BRA",
            source_url=_SGS,
            license=_LICENSE,
        )
        series_citation = citation(
            "bcb",
            f"/dados/serie/bcdata.sgs.{code}/dados",
            {"formato": "json", "windows": str(len(requests))},
            bodies,
        )
        return FetchResult(meta, points, series_citation, tuple(warnings))
