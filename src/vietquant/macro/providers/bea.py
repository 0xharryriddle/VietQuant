"""US Bureau of Economic Analysis data API (NIPA tables: GDP, PCE prices, personal income).

Endpoint ``https://apps.bea.gov/api/data`` (user guide: https://apps.bea.gov/API/docs/index.htm).
The key ``BEA_API_KEY`` (free, https://apps.bea.gov/API/signup/) is sent as the ``UserID`` query
parameter, the only way BEA accepts it; it is kept out of errors, citations and reprs.

Series code: ``<TableName>/<line>/<frequency>``, for example ``T10101/1/Q``.

* ``TableName``: a NIPA table (``T10101`` is Table 1.1.1); ``search`` lists them through
  ``GetParameterValues``.
* ``line``: the table's ``LineNumber`` (``1``) or its stable ``SeriesCode`` (``A191RL``).  Line
  numbers can move after a comprehensive revision, series codes do not.
* ``frequency``: ``A``, ``Q`` or ``M``; a table offers only the frequencies BEA publishes for it.

Only the ``NIPA`` dataset is implemented (International Transactions would need its own
dimensions).  BEA serves the latest estimates only, so rows are dated by ``publication_lag``.
Limits quoted from the BEA user guide: 100 requests, 100 MB and 30 errors per minute.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime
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

__all__ = ["BeaProvider"]

_URL = "https://apps.bea.gov/api/data"
_LIMITER = RateLimiter(1.0)
_LICENSE = (
    "US government work, public domain; cite BEA "
    "(https://www.bea.gov/about/policies-and-information/data-and-information-policy)"
)
_TERMS = "https://apps.bea.gov/API/_pdf/bea_api_tos.pdf"
_TABLE = re.compile(r"^T\d{5}[A-Z]?$")
_LINE = re.compile(r"^(\d{1,3}|[A-Z0-9]{3,12})$")
_TIME = re.compile(r"^(\d{4})(?:(Q[1-4])|M(\d\d))?$")


def _meta(
    table: str, line: str, freq: str, title: str, unit: str, concept: str, scale: int = 0
) -> SeriesMeta:
    return SeriesMeta(
        provider="bea",
        code=f"{table}/{line}/{freq}",
        title=title,
        frequency=freq,
        unit=unit,
        area="USA",
        concept=concept,
        seasonal="SA",
        scale=scale,
        source_url=f"https://apps.bea.gov/iTable/?reqid=19&step=2&isuri=1&categories=survey&nipa_table_list={table}",
        license=_LICENSE,
        notes=(
            "Curated; the series code (second segment) comes from BEA's NIPA table; "
            "check LineDescription in the fetched data [unverified without a key].",
        ),
    )


_CURATED: tuple[SeriesMeta, ...] = (
    _meta(
        "T10101",
        "A191RL",
        "Q",
        "Real gross domestic product, percent change from preceding period (annual rate)",
        "percent",
        "",
    ),
    _meta(
        "T10105",
        "A191RC",
        "Q",
        "Gross domestic product, current dollars (annual rate)",
        "USD",
        "",
        scale=6,
    ),
    _meta(
        "T10106",
        "A191RX",
        "Q",
        "Real gross domestic product, chained dollars (annual rate)",
        "chained USD",
        "",
        scale=6,
    ),
    _meta(
        "T20804",
        "DPCERG",
        "M",
        "PCE price index, chain-type (2017=100)",
        "index 2017=100",
        "",
    ),
    _meta(
        "T20804",
        "DPCCRG",
        "M",
        "PCE price index excluding food and energy, chain-type (2017=100)",
        "index 2017=100",
        "",
    ),
    _meta(
        "T20600",
        "A065RC",
        "M",
        "Personal income, monthly (annual rate)",
        "USD",
        "",
        scale=9,
    ),
)


def _period(text: str) -> str | None:
    match = _TIME.match(text)
    if match is None:
        return None
    year, quarter, month = match.groups()
    if quarter:
        return f"{year}-{quarter}"
    return f"{year}-{month}" if month else year


def _error(payload: Any) -> str | None:
    api = payload.get("BEAAPI") if isinstance(payload, dict) else None
    if not isinstance(api, dict):
        return "unexpected response shape"
    results = api.get("Results")
    error = api.get("Error") or (results.get("Error") if isinstance(results, dict) else None)
    if error is None and isinstance(results, list):
        error = next((r["Error"] for r in results if isinstance(r, dict) and "Error" in r), None)
    if isinstance(error, dict):
        return f"{error.get('APIErrorCode', '')} {error.get('APIErrorDescription', '')}".strip()
    return None


class BeaProvider:
    """BEA NIPA tables; needs ``BEA_API_KEY``."""

    info = MacroProviderInfo(
        name="bea",
        title="US Bureau of Economic Analysis (NIPA)",
        coverage="US national accounts: GDP, PCE prices, personal income (NIPA tables)",
        areas=("USA",),
        requires_key=True,
        free_tier="free key; 100 requests, 100 MB and 30 errors per minute (BEA API user guide)",
        terms_url=_TERMS,
        docs_url="https://apps.bea.gov/API/docs/index.htm",
        license=_LICENSE,
        env=("BEA_API_KEY",),
        vintages=False,
        verified="",
        notes=(
            "Series code: '<TableName>/<line or SeriesCode>/<A|Q|M>', e.g. 'T10101/A191RL/Q'.",
            "Fixture-tested only: no BEA_API_KEY in the environment on 2026-11-27, so the "
            "live check was skipped.",
            "Only the NIPA dataset is implemented, not International Transactions.",
        ),
    )

    #: Days after period end.  The 2026 schedule of principal federal economic indicators
    #: (OMB, September 2025) puts the advance GDP estimate and personal income and outlays on
    #: the 23rd-30th of the next month; BEA's full schedule (https://www.bea.gov/news/schedule/full,
    #: read 2026-12-23) has them 23-30 days after the period from April 2026 on.  The releases
    #: moved by the 2025 appropriations lapse are later: GDP for 2025-Q3 on 2025-12-23 (84 days),
    #: GDP for 2025-Q4 and personal income for December 2025 on 2026-02-20 (51 days), personal
    #: income for January and February 2026 on 2026-03-13 and 2026-04-09 (41 and 40 days).  The
    #: annual update comes in late September.
    publication_lag: ClassVar[Mapping[str, int]] = {"A": 270, "Q": 35, "M": 35}

    def _call(self, params: dict[str, str]) -> tuple[Any, bytes]:
        key = credential("BEA_API_KEY")
        raw = request(
            "GET",
            _URL,
            params={"UserID": key, "ResultFormat": "JSON", **params},
            limiter=_LIMITER,
        )
        payload = load_json(raw, "bea")
        problem = _error(payload)
        if problem is not None and problem != "":
            raise AdapterError(f"bea: {problem}"[:300])
        return payload["BEAAPI"].get("Results"), raw

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        """Curated headline series, then NIPA tables whose title matches.

        The table lookup needs ``BEA_API_KEY``; without it only the curated list is searched.
        A table hit has its first line (``<table>/1/A``) as the code; pick other lines from
        the fetched ``LineDescription`` values.
        """
        hits = match_curated(query, _CURATED, limit)
        if len(hits) >= limit or credential("BEA_API_KEY", required=False) is None:
            return hits
        results, _ = self._call(
            {"method": "GetParameterValues", "datasetname": "NIPA", "ParameterName": "TableName"}
        )
        values = results.get("ParamValue", []) if isinstance(results, dict) else []
        words = query.lower().split()
        for row in values:
            table, text = str(row.get("TableName", "")), str(row.get("Description", ""))
            if not _TABLE.match(table) or not all(w in f"{table} {text}".lower() for w in words):
                continue
            hits.append(
                SeriesMeta(
                    provider="bea",
                    code=f"{table}/1/A",
                    title=text,
                    frequency="A",
                    area="USA",
                    source_url=f"https://apps.bea.gov/iTable/?reqid=19&step=2&isuri=1&categories=survey&nipa_table_list={table}",
                    license=_LICENSE,
                    notes=("NIPA table; line 1 shown, other lines via '<table>/<line>/<A|Q|M>'.",),
                )
            )
            if len(hits) >= limit:
                break
        return hits

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        check_vintage("bea", vintage)
        parts = code.split("/")
        if len(parts) != 3 or not _TABLE.match(parts[0]) or parts[2] not in ("A", "Q", "M"):
            raise AdapterError(f"bea: code {code!r} is not '<TableName>/<line>/<A|Q|M>'")
        table, line, freq = parts
        if not _LINE.match(line):
            raise AdapterError(f"bea: invalid line {line!r} in {code!r}")
        lo, hi = bounds(start, end)
        years = ",".join(str(y) for y in range(lo.year, hi.year + 1)) if lo and hi else "ALL"
        params = {
            "method": "GetData",
            "datasetname": "NIPA",
            "TableName": table,
            "Frequency": freq,
            "Year": years,
        }
        results, raw = self._call(params)
        rows = results.get("Data", []) if isinstance(results, dict) else []
        by_number = line.isdigit()
        matched = [
            r for r in rows if str(r.get("LineNumber" if by_number else "SeriesCode")) == line
        ]
        if not matched:
            raise AdapterError(f"bea: line {line!r} not found in table {table} ({freq})")
        observed: dict[str, MacroPoint] = {}
        for row in matched:
            period = _period(str(row.get("TimePeriod", "")))
            value = parse_decimal(str(row.get("DataValue", "")).replace(",", ""))
            if period is None or value is None:
                continue
            observed[period] = MacroPoint(period, value)
        first = matched[0]
        try:
            scale = int(first.get("UNIT_MULT") or 0)
        except ValueError:
            scale = 0
        unit = str(first.get("CL_UNIT") or "")
        notes = tuple(
            n
            for n in (
                f"BEA metric: {first['METRIC_NAME']}" if first.get("METRIC_NAME") else "",
                f"series code {first['SeriesCode']}" if first.get("SeriesCode") else "",
                f"table {table} line {first.get('LineNumber')}",
            )
            if n
        )
        curated = next(
            (
                m
                for m in _CURATED
                if m.code.startswith(f"{table}/")
                and m.code.endswith(f"/{freq}")
                and m.code.split("/")[1] in (line, str(first.get("SeriesCode")))
            ),
            None,
        )
        meta = SeriesMeta(
            provider="bea",
            code=code,
            title=str(first.get("LineDescription") or code),
            frequency=freq,
            unit=unit,
            area="USA",
            concept=curated.concept if curated else "",
            seasonal=curated.seasonal if curated else "",
            scale=scale,
            source_url=f"https://apps.bea.gov/iTable/?reqid=19&step=2&isuri=1&categories=survey&nipa_table_list={table}",
            license=_LICENSE,
            notes=notes,
        )
        series_citation = citation("bea", "/api/data", params, [raw])
        points = points_in_bounds(observed.values(), lo, hi)
        warnings = () if points else ("bea: no observations in the requested range",)
        return FetchResult(meta, points, series_citation, warnings)
