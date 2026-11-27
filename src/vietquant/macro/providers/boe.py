"""Bank of England Statistical Interactive Database (IADB), CSV, keyless.

Endpoint ``https://www.bankofengland.co.uk/boeapps/database/_iadb-FromShowColumns.asp`` (the
older ``/boeapps/iadb/fromshowcolumns.asp`` redirects to it).  ``CSVF=TT`` returns a block of
``SERIES,DESCRIPTION`` rows, a blank line, then ``DATE,<code>`` and one row per observation
(``02 Jan 2025,4.75``; monthly series are dated at month end).  An unknown code redirects to
an HTML error page, which this client reports as an error.  ``VPD=Y`` asks for provisional
data too.

Codes are IADB series codes (``IUDBEDR`` is the official Bank Rate).  By observation of the
curated codes the third letter encodes the frequency (``D`` daily, ``M`` monthly, ``Q``
quarterly, ``A`` annual); ``search`` uses that only for a pass-through code it cannot look up.

Terms: the database help page (https://www.bankofengland.co.uk/boeapps/database/Help.asp,
"Terms and Conditions") and the site terms (https://www.bankofengland.co.uk/legal) apply; the IADB
is meant for individual queries, so this client sends at most one request every two seconds.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Mapping
from datetime import date, datetime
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

__all__ = ["BoeProvider"]

_URL = "https://www.bankofengland.co.uk/boeapps/database/_iadb-FromShowColumns.asp"
_LIMITER = RateLimiter(0.5)
_LICENSE = (
    "Bank of England copyright; reuse per the site terms (https://www.bankofengland.co.uk/legal)"
)
_TERMS = "https://www.bankofengland.co.uk/legal"
_CODE = re.compile(r"^[A-Z][A-Z0-9]{3,11}$")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_EARLIEST = date(1963, 1, 1)  # IADB redirects to its error page for earlier dates (2026-11-27)
_PAGE = "https://www.bankofengland.co.uk/boeapps/database/"


def _meta(
    code: str, title: str, freq: str, unit: str, concept: str, seasonal: str = "", scale: int = 0
) -> SeriesMeta:
    return SeriesMeta(
        provider="boe",
        code=code,
        title=title,
        frequency=freq,
        unit=unit,
        area="GBR",
        concept=concept,
        seasonal=seasonal,
        scale=scale,
        source_url=_PAGE,
        license=_LICENSE,
    )


#: Curated; titles are the IADB descriptions returned for each code on 2026-11-27 (source
#: ``https://www.bankofengland.co.uk/boeapps/database/``).
_CURATED: tuple[SeriesMeta, ...] = (
    _meta("IUDBEDR", "Official Bank Rate", "D", "percent", "policy_rate"),
    _meta(
        "IUDSOIA",
        "Daily Sterling overnight index average (SONIA) rate",
        "D",
        "percent",
        "overnight_rate",
    ),
    _meta(
        "IUDSNPY",
        "Yield from British Government Securities - 5 year Nominal Par Yield",
        "D",
        "percent",
        "",
    ),
    _meta(
        "IUDMNPY",
        "Yield from British Government Securities - 10 year Nominal Par Yield",
        "D",
        "percent",
        "gov_bond_10y",
    ),
    _meta(
        "IUMALNPY",
        "Monthly average yield from British Government Securities - 20 year Nominal Par Yield",
        "M",
        "percent",
        "",
    ),
    _meta("XUDLUSS", "Spot exchange rate - US $ into Sterling", "D", "USD per GBP", ""),
    _meta("XUDLERS", "Spot exchange rate - Euro into Sterling", "D", "EUR per GBP", ""),
    _meta(
        "LPMAUYN",
        "Monthly amounts outstanding of M4 (MFIs' sterling M4 liabilities to private "
        "sector), seasonally adjusted",
        "M",
        "GBP",
        "",
        "SA",
        scale=6,
    ),
    _meta(
        "IUMBV34",
        "Monthly interest rate of UK MFIs (excl. Central Bank) sterling 2 year (75% LTV) "
        "fixed rate mortgage to households, not seasonally adjusted",
        "M",
        "percent",
        "",
        "NSA",
    ),
)


def _boe_date(day: date) -> str:
    return f"{day.day:02d}/{_MONTHS[day.month - 1]}/{day.year}"


def _parse_day(text: str) -> date | None:
    parts = text.split()
    if len(parts) != 3 or parts[1] not in _MONTHS:
        return None
    try:
        return date(int(parts[2]), _MONTHS.index(parts[1]) + 1, int(parts[0]))
    except ValueError:
        return None


def _parse_csv(text: str, code: str) -> tuple[str, dict[date, Decimal]]:
    """``(description, {day: value})`` of one-series ``CSVF=TT`` text; raises on a non-CSV body."""
    lines = text.lstrip("\ufeff").replace("\r\n", "\n").split("\n")
    if not lines or lines[0].strip() != "SERIES,DESCRIPTION":
        raise AdapterError(f"boe: no data for series {code!r} (unknown code or error page)")
    split = lines.index("") if "" in lines else len(lines)
    described = list(csv.reader(lines[1:split]))
    description = next((r[1] for r in described if len(r) > 1 and r[0] == code), "")
    body = [ln for ln in lines[split + 1 :] if ln.strip()]
    if not body or [c.strip() for c in next(csv.reader([body[0]]))] != ["DATE", code]:
        raise AdapterError(f"boe: unexpected table header for series {code!r}")
    values: dict[date, Decimal] = {}
    for row in csv.reader(body[1:]):
        day = _parse_day(row[0].strip()) if row else None
        value = parse_decimal(row[1]) if len(row) > 1 else None
        if day is not None and value is not None:
            values[day] = value
    return description, values


class BoeProvider:
    """Bank of England IADB; no key."""

    info = MacroProviderInfo(
        name="boe",
        title="Bank of England Statistical Interactive Database",
        coverage="UK Bank Rate, SONIA, gilt yields, sterling exchange rates, M4 and mortgage rates",
        areas=("GBR",),
        requires_key=False,
        free_tier="keyless; one request per 2 seconds from this client",
        terms_url=_TERMS,
        docs_url="https://www.bankofengland.co.uk/boeapps/database/Help.asp",
        license=_LICENSE,
        env=(),
        vintages=False,
        verified="keyless search and fetch, 2026-11-27",
        notes=(
            "Codes are IADB series codes; search() lists a curated set and echoes a code you give.",
            "Provisional data are included (VPD=Y); rows with blank values are dropped.",
            "Reuse terms: see the Bank of England legal page; not machine-readable.",
        ),
    )

    #: [unverified] conservative.  Daily rates and yields are public by the next working day;
    #: monthly money and credit statistics follow about a month after month end
    #: (Bank of England statistical release calendar, https://www.bankofengland.co.uk/statistics).
    publication_lag: ClassVar[Mapping[str, int]] = {"D": 2, "M": 45, "Q": 90, "A": 120}

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        hits = match_curated(query, _CURATED, limit)
        code = query.strip().upper()
        if _CODE.match(code) and all(m.code != code for m in hits) and len(hits) < limit:
            freq = code[2] if len(code) > 2 and code[2] in "DWMQA" else "D"
            hits.append(
                SeriesMeta(
                    provider="boe",
                    code=code,
                    title=f"IADB series {code} (not looked up; fetch shows the description)",
                    frequency=freq,
                    area="GBR",
                    source_url=_PAGE,
                    license=_LICENSE,
                    notes=("Pass-through code; frequency guessed from the third letter.",),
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
        check_vintage("boe", vintage)
        if not _CODE.match(code):
            raise AdapterError(f"boe: invalid series code {code!r}")
        lo, hi = bounds(start, end)
        params = {
            "csv.x": "yes",
            "Datefrom": _boe_date(max(lo, _EARLIEST) if lo else _EARLIEST),
            "Dateto": _boe_date(hi) if hi else "now",
            "SeriesCodes": code,
            "CSVF": "TT",
            "UsingCodes": "Y",
            "VPD": "Y",
            "VFD": "N",
        }
        raw = request("GET", _URL, params=params, headers={"Accept": "text/csv"}, limiter=_LIMITER)
        check_size(raw, "boe")
        description, values = _parse_csv(raw.decode("utf-8-sig", "replace"), code)
        curated = next((m for m in _CURATED if m.code == code), None)
        warnings: list[str] = []
        freq = curated.frequency if curated else infer_frequency(list(values))
        if freq is None:
            freq = code[2] if len(code) > 2 and code[2] in "DWMQA" else "D"
            warnings.append(f"frequency taken from the code letter ({freq}): too few observations")
        lowered = description.lower()
        meta = curated or SeriesMeta(
            provider="boe",
            code=code,
            title=description or code,
            frequency=freq,
            unit="percent" if "percent" in lowered else "",
            area="GBR",
            seasonal="NSA"
            if "not seasonally" in lowered
            else ("SA" if "seasonally" in lowered else ""),
            scale=6 if "millions" in lowered else 0,
            source_url=_PAGE,
            license=_LICENSE,
        )
        points = points_in_bounds(
            (MacroPoint(period_of(d, freq), v) for d, v in values.items()), lo, hi
        )
        if not points:
            warnings.append("no observations in the requested range")
        series_citation = citation(
            "boe", "/boeapps/database/_iadb-FromShowColumns.asp", params, [raw]
        )
        return FetchResult(meta, points, series_citation, tuple(warnings))
