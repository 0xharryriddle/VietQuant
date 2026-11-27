"""Banco de México SIE API (target rate, FIX exchange rate, INPC, TIIE), token required.

Endpoint ``https://www.banxico.org.mx/SieAPIRest/service/v1/series/<id>/datos[/<start>/<end>]``
with dates ``yyyy-mm-dd`` and the header ``Bmx-Token: <token>``.  Register a free token at
https://www.banxico.org.mx/SieAPIRest/service/v1/token and put it in ``BANXICO_TOKEN``.  The
token travels only in the header; it is never part of a URL, error, citation or repr.

Answer: ``{"bmx": {"series": [{"idSerie": "SF61745", "titulo": "...", "datos": [{"fecha":
"02/01/2026", "dato": "7.00"}]}]}}``.  ``fecha`` is ``dd/mm/yyyy``; monthly, quarterly and
annual series are stamped with the first day of the period; ``dato`` is ``N/E`` when no value
exists, and such rows are dropped.  The frequency of a code is taken from its dates (curated
codes carry it).  Only the first series of an answer is read: one code per fetch.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from typing import ClassVar

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError, credential
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers._common import (
    bounds,
    check_vintage,
    citation,
    infer_frequency,
    load_json,
    match_curated,
    parse_decimal,
    period_of,
    points_in_bounds,
)

__all__ = ["BanxicoProvider"]

_BASE = "https://www.banxico.org.mx/SieAPIRest/service/v1/series"
_LIMITER = RateLimiter(0.5)
_CODE = re.compile(r"^[A-Z]{1,3}\d{1,7}$")
_TERMS = "https://www.banxico.org.mx/SieAPIRest/service/v1/"
_LICENSE = "Banco de México; cite Banxico as the source [terms text unverified]"
_CATALOG = "https://www.banxico.org.mx/SieAPIRest/service/v1/doc/catalogoSeries"


def _meta(code: str, title: str, freq: str, unit: str, concept: str) -> SeriesMeta:
    return SeriesMeta(
        provider="banxico",
        code=code,
        title=title,
        frequency=freq,
        unit=unit,
        area="MEX",
        concept=concept,
        source_url=_CATALOG,
        license=_LICENSE,
        notes=("Curated id from the SIE series catalogue [unverified: no token to test it].",),
    )


_CURATED: tuple[SeriesMeta, ...] = (
    _meta("SF61745", "Banxico target interest rate (tasa objetivo)", "D", "percent", "policy_rate"),
    _meta(
        "SF43718",
        "Exchange rate, pesos per US dollar, FIX determination",
        "D",
        "MXN per USD",
        "fx_usd",
    ),
    _meta("SP1", "Consumer price index (INPC), general", "M", "index", "cpi_index"),
    _meta(
        "SF43783",
        "TIIE 28-day interbank equilibrium interest rate",
        "D",
        "percent",
        "",
    ),
)


class BanxicoProvider:
    """Banxico SIE API; needs ``BANXICO_TOKEN``."""

    info = MacroProviderInfo(
        name="banxico",
        title="Banco de México, SIE",
        coverage="Mexico target rate, FIX peso-dollar rate, INPC, TIIE (SIE series ids)",
        areas=("MEX",),
        requires_key=True,
        free_tier="free token; limits per the SIE API docs [unverified]; 1 request per 2 s here",
        terms_url=_TERMS,
        docs_url=_TERMS,
        license=_LICENSE,
        env=("BANXICO_TOKEN",),
        vintages=False,
        verified="",
        notes=(
            "Fixture-tested only: no BANXICO_TOKEN in the environment on 2026-11-27, so the "
            "live check was skipped; the curated ids are unverified for the same reason.",
            "Code: the SIE series id, e.g. 'SF61745'.",
        ),
    )

    #: [unverified] conservative.  Banxico publishes the target rate on the decision day, FIX
    #: and TIIE on the next business day, and INPC about the 9th of the following month
    #: (INEGI calendar, https://www.inegi.org.mx/app/calendario/).
    publication_lag: ClassVar[Mapping[str, int]] = {"D": 2, "M": 45, "Q": 90, "A": 180}

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        hits = match_curated(query, _CURATED, limit)
        code = query.strip().upper()
        if _CODE.match(code) and all(m.code != code for m in hits) and len(hits) < limit:
            hits.append(
                SeriesMeta(
                    provider="banxico",
                    code=code,
                    title=f"SIE series {code} (not looked up; frequency inferred at fetch)",
                    frequency="D",
                    area="MEX",
                    source_url=_CATALOG,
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
        check_vintage("banxico", vintage)
        if not _CODE.match(code):
            raise AdapterError(f"banxico: invalid SIE series id {code!r}")
        lo, hi = bounds(start, end)
        token = credential("BANXICO_TOKEN")
        path = f"{_BASE}/{code}/datos"
        if lo or hi:
            path += (
                f"/{(lo or date(1900, 1, 1)).isoformat()}/{(hi or date(2100, 1, 1)).isoformat()}"
            )
        raw = request(
            "GET",
            path,
            headers={"Bmx-Token": str(token), "Accept": "application/json"},
            limiter=_LIMITER,
        )
        payload = load_json(raw, "banxico")
        series = (payload.get("bmx") or {}).get("series") if isinstance(payload, dict) else None
        if not series:
            error = payload.get("error") if isinstance(payload, dict) else None
            detail = error.get("mensaje") if isinstance(error, dict) else "unexpected response"
            raise AdapterError(f"banxico: {detail}"[:300])
        entry = series[0]
        observed: dict[date, Decimal] = {}
        for row in entry.get("datos") or []:
            try:
                day = datetime.strptime(str(row["fecha"]), "%d/%m/%Y").date()  # noqa: DTZ007
            except (KeyError, ValueError):
                continue
            value = parse_decimal(str(row.get("dato", "")).replace(",", ""))
            if value is not None:
                observed[day] = value
        curated = next((m for m in _CURATED if m.code == code), None)
        warnings: list[str] = []
        freq = curated.frequency if curated else infer_frequency(list(observed))
        if freq is None:
            freq = "D"
            warnings.append("frequency assumed daily: fewer than two observations")
        meta = curated or SeriesMeta(
            provider="banxico",
            code=code,
            title=str(entry.get("titulo") or code),
            frequency=freq,
            area="MEX",
            source_url=_CATALOG,
            license=_LICENSE,
        )
        points = points_in_bounds(
            (MacroPoint(period_of(d, freq), v) for d, v in sorted(observed.items())), lo, hi
        )
        if not points:
            warnings.append("no observations in the requested range")
        series_citation = citation(
            "banxico",
            f"/SieAPIRest/service/v1/series/{code}/datos",
            {"start": lo.isoformat() if lo else "", "end": hi.isoformat() if hi else ""},
            [raw],
        )
        return FetchResult(meta, points, series_citation, tuple(warnings))
