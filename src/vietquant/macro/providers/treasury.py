"""US Treasury FiscalData API (debt to the penny, average interest rates, reporting rates of
exchange, daily Treasury statement), keyless.

Base ``https://api.fiscaldata.treasury.gov/services/api/fiscal_service``; API guide
https://fiscaldata.treasury.gov/api-documentation/.  Treasury offers the data "free, without
restriction" for commercial and non-commercial use (same page, "License and Authorization").

Series code: ``<endpoint>[?<field>=<value>[&<field>=<value>...]]#<value field>[@<date field>]``

* ``endpoint``: dataset table path including the API version, such as
  ``v2/accounting/od/avg_interest_rates`` or ``v1/accounting/od/rates_of_exchange``.
* ``field=value`` pairs become ``filter=field:eq:value`` and must leave one row per date; a
  value cannot contain ``,`` ``&`` or ``#``.
* ``value field``: the column read as the observation (``avg_interest_rate_amt``).
* ``date field``: the column that dates it, ``record_date`` by default.  ``record_date`` is the
  day the figure describes (month end for monthly tables, quarter end for the reporting rates
  of exchange, the business day for the debt and DTS tables); ``effective_date`` (reporting
  rates of exchange) is the day the rate takes effect.  It equals ``record_date`` for the
  quarterly rates, but an amendment (a currency that moved 10% or more during the quarter) adds
  a row with the same ``record_date`` and a later ``effective_date`` (Argentina-Peso:
  2023-03-31 and 2023-05-15).  Such a currency fails with ``record_date``; read it with
  ``@effective_date``.

Examples: ``v2/accounting/od/debt_to_penny#tot_pub_debt_out_amt`` and
``v1/accounting/od/rates_of_exchange?country_currency_desc=Vietnam-Dong#exchange_rate``.
Frequency follows the dates (month ends: monthly, quarter ends: quarterly, else daily).
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from typing import Any, ClassVar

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
    load_json,
    match_curated,
    parse_decimal,
    period_of,
    points_in_bounds,
    utcnow,
)

__all__ = ["TreasuryProvider"]

_BASE = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"
_LIMITER = RateLimiter(2.0)
_PAGE = 10_000
_MAX_PAGES = 20
_LICENSE = "Free, without restriction, commercial or non-commercial (FiscalData API documentation)"
_TERMS = "https://fiscaldata.treasury.gov/api-documentation/"
_PATH = re.compile(r"^v[12](?:/[a-z0-9_]+){2,5}$")
_FIELD = re.compile(r"^[a-z][a-z0-9_]*$")
_UNIT = {"CURRENCY": "USD", "PERCENTAGE": "percent"}

_DEBT = "https://fiscaldata.treasury.gov/datasets/debt-to-the-penny/debt-to-the-penny"
_RATES = "https://fiscaldata.treasury.gov/datasets/average-interest-rates-treasury-securities/average-interest-rates-on-u-s-treasury-securities"
_FX = "https://fiscaldata.treasury.gov/datasets/treasury-reporting-rates-exchange/treasury-reporting-rates-of-exchange"
_DTS = "https://fiscaldata.treasury.gov/datasets/daily-treasury-statement/operating-cash-balance"
_YC_PREFIX = "yield_curve/"
_YC_ENDPOINT = "/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv"
_YC_URL = f"https://home.treasury.gov{_YC_ENDPOINT}/{{year}}/all"
_YC_PAGE = (
    "https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics"
)
_YC_FIRST_YEAR = 1990
_YC_MAX_YEARS = 60
_YC_MAX_BYTES = 5_000_000
_TENOR = re.compile(r"^\d+(?:\.\d+)? (?:Mo|Month|Yr)$")


def _meta(
    code: str,
    title: str,
    freq: str,
    unit: str,
    area: str,
    concept: str,
    url: str,
    scale: int = 0,
    notes: tuple[str, ...] = (),
) -> SeriesMeta:
    return SeriesMeta(
        provider="treasury",
        code=code,
        title=title,
        frequency=freq,
        unit=unit,
        area=area,
        concept=concept,
        scale=scale,
        source_url=url,
        license=_LICENSE,
        notes=notes,
    )


def _fx(desc: str, area: str, name: str) -> SeriesMeta:
    return _meta(
        f"v1/accounting/od/rates_of_exchange?country_currency_desc={desc}#exchange_rate",
        f"Treasury reporting rate of exchange: {name} per US dollar (quarter end)",
        "Q",
        f"{name} per USD",
        area,
        "fx_usd",
        _FX,
    )


def _yield_curve_meta(tenor: str) -> SeriesMeta:
    return _meta(
        f"{_YC_PREFIX}{tenor}",
        f"Daily Treasury par yield curve rate, {tenor} (constant maturity)",
        "D",
        "percent",
        "USA",
        "gov_bond_10y" if tenor == "10 Yr" else "",
        _YC_PAGE,
        notes=(
            "Par yields from indicative bid-side quotes obtained by the New York Fed at "
            "approximately 3:30 PM ET each business day.",
            f"Source: {_YC_PAGE}",
        ),
    )


_YIELD_CURVE = tuple(
    _yield_curve_meta(t)
    for t in (
        "1 Mo",
        "1.5 Month",
        "2 Mo",
        "3 Mo",
        "4 Mo",
        "6 Mo",
        "1 Yr",
        "2 Yr",
        "3 Yr",
        "5 Yr",
        "7 Yr",
        "10 Yr",
        "20 Yr",
        "30 Yr",
    )
)


#: Curated; every endpoint and field is documented on the FiscalData dataset page in ``source_url``.
_CURATED: tuple[SeriesMeta, ...] = (
    _meta(
        "v2/accounting/od/debt_to_penny#tot_pub_debt_out_amt",
        "Total public debt outstanding (debt to the penny)",
        "D",
        "USD",
        "USA",
        "",
        _DEBT,
    ),
    _meta(
        "v2/accounting/od/debt_to_penny#debt_held_public_amt",
        "Debt held by the public (debt to the penny)",
        "D",
        "USD",
        "USA",
        "",
        _DEBT,
    ),
    _meta(
        "v2/accounting/od/avg_interest_rates?security_desc=Treasury Bills#avg_interest_rate_amt",
        "Average interest rate on marketable Treasury bills",
        "M",
        "percent",
        "USA",
        "",
        _RATES,
    ),
    _meta(
        "v2/accounting/od/avg_interest_rates?security_desc=Treasury Notes#avg_interest_rate_amt",
        "Average interest rate on marketable Treasury notes",
        "M",
        "percent",
        "USA",
        "",
        _RATES,
    ),
    _meta(
        "v2/accounting/od/avg_interest_rates?security_desc=Treasury Bonds#avg_interest_rate_amt",
        "Average interest rate on marketable Treasury bonds",
        "M",
        "percent",
        "USA",
        "",
        _RATES,
    ),
    _fx("Vietnam-Dong", "VNM", "Vietnamese dong"),
    _fx("China-Renminbi", "CHN", "Chinese renminbi"),
    _fx("Japan-Yen", "JPN", "Japanese yen"),
    _fx("Euro Zone-Euro", "EA20", "euro"),
    _meta(
        "v1/accounting/dts/operating_cash_balance"
        "?account_type=Treasury General Account (TGA) Closing Balance#open_today_bal",
        "Treasury General Account closing balance (daily Treasury statement)",
        "D",
        "USD",
        "USA",
        "",
        _DTS,
        scale=6,
        notes=("The DTS reports millions of dollars; the closing balance sits in open_today_bal.",),
    ),
    *_YIELD_CURVE,
)


def _parse_code(code: str) -> tuple[str, list[tuple[str, str]], str, str]:
    left, hash_, right = code.partition("#")
    value_field, _, date_field = right.partition("@")
    path, _, query = left.partition("?")
    filters: list[tuple[str, str]] = []
    for pair in query.split("&") if query else []:
        key, eq, val = pair.partition("=")
        if not eq or not _FIELD.match(key) or not val or "," in val:
            raise AdapterError(f"treasury: bad filter {pair!r} in code {code!r}")
        filters.append((key, val))
    date_field = date_field or "record_date"
    if (
        not hash_
        or not _PATH.match(path)
        or not _FIELD.match(value_field)
        or not _FIELD.match(date_field)
    ):
        raise AdapterError(
            f"treasury: code {code!r} is not "
            "'<endpoint>[?field=value&...]#<value field>[@<date field>]'"
        )
    return path, filters, value_field, date_field


class TreasuryProvider:
    """US Treasury FiscalData; no key."""

    info = MacroProviderInfo(
        name="treasury",
        title="US Treasury FiscalData",
        coverage="US public debt, average interest rates, rates of exchange (incl. VND), DTS cash",
        areas=("USA", "VNM", "CHN", "JPN", "EA20"),
        requires_key=False,
        free_tier="keyless; no published rate limit; this client sends 2 requests per second",
        terms_url=_TERMS,
        docs_url=_TERMS,
        license=_LICENSE,
        env=(),
        vintages=False,
        verified=(
            "keyless search and fetch, 2026-11-27; daily par yield curve (10 Yr Nov 2026, "
            "1.5 Month Feb-Mar 2025) fetched live"
        ),
        notes=(
            "Code: '<endpoint>[?field=value&...]#<value field>[@<date field>]'.",
            "The filters must leave one row per date; duplicate dates raise an error.",
            "The reporting rates of exchange are quarterly; an amendment adds a row with the same "
            "record_date and a later effective_date, so read such a currency @effective_date.",
            "Daily par yield curve: code 'yield_curve/<tenor>' ('1 Mo' ... '30 Yr'), one CSV per "
            "year from 1990, percent; no start reads every year since 1990.",
        ),
    )

    #: Days after period end; [unverified] conservative: debt to the penny and the DTS appear
    #: on the next business day, monthly average rates in the first weeks of the next month
    #: (Monthly Statement of Public Debt), reporting rates within a month of quarter end
    #: (https://fiscaldata.treasury.gov/datasets/treasury-reporting-rates-exchange/).  The daily
    #: par yield curve is derived from quotes "obtained by the Federal Reserve Bank of New York at
    #: approximately 3:30 PM each business day" and posted that evening
    #: (https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics,
    #: read 2026-11-27; the posting time itself is not stated, [unverified]), so D = 2 covers it.
    publication_lag: ClassVar[Mapping[str, int]] = {"D": 2, "M": 20, "Q": 45}
    #: [unverified] polite: every series is updated at most daily, Treasury states no limit.
    min_interval_s: ClassVar[float] = 300.0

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
        check_vintage("treasury", vintage)
        if code.startswith(_YC_PREFIX):
            return self._fetch_yield_curve(code, start, end)
        path, filters, value_field, date_field = _parse_code(code)
        lo, hi = bounds(start, end)
        clauses = [f"{k}:eq:{v}" for k, v in filters]
        if lo:
            clauses.append(f"{date_field}:gte:{lo.isoformat()}")
        if hi:
            clauses.append(f"{date_field}:lte:{hi.isoformat()}")
        params: dict[str, Any] = {
            "sort": date_field,
            "fields": f"{date_field},{value_field}",
            "page[size]": _PAGE,
        }
        if clauses:
            params["filter"] = ",".join(clauses)
        bodies: list[bytes] = []
        rows: list[dict[str, Any]] = []
        labels: dict[str, str] = {}
        types: dict[str, str] = {}
        pages = 1
        page = 1
        while page <= min(pages, _MAX_PAGES):
            raw = request(
                "GET",
                f"{_BASE}/{path}",
                params={**params, "page[number]": page},
                limiter=_LIMITER,
            )
            bodies.append(raw)
            payload = load_json(raw, "treasury")
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise AdapterError(f"treasury: unexpected response for {path}")
            meta = payload.get("meta") or {}
            pages = int(meta.get("total-pages") or 1)
            labels, types = meta.get("labels") or labels, meta.get("dataTypes") or types
            rows.extend(payload["data"])
            page += 1
        warnings: list[str] = []
        if pages > _MAX_PAGES:
            warnings.append(f"truncated: {pages} pages of {_PAGE} rows; narrow start/end")
        days: dict[date, Decimal] = {}
        for row in rows:
            try:
                day = date.fromisoformat(str(row.get(date_field)))
            except ValueError:
                continue
            value = parse_decimal(row.get(value_field))
            if value is None:
                continue
            if day in days:
                raise AdapterError(
                    f"treasury: several rows for {day}; add filters to the code {code!r}"
                )
            days[day] = value
        curated = next((m for m in _CURATED if m.code == code), None)
        freq = curated.frequency if curated else infer_frequency(list(days))
        if freq is None:
            freq = "D"
            if len(days) < 2:
                warnings.append("frequency assumed daily: fewer than two observations")
        points = points_in_bounds(
            (MacroPoint(period_of(d, freq), v) for d, v in days.items()),
            lo,
            hi,
        )
        meta_out = curated or SeriesMeta(
            provider="treasury",
            code=code,
            title=labels.get(value_field) or value_field,
            frequency=freq,
            unit=_UNIT.get(types.get(value_field, ""), ""),
            area="USA",
            source_url=f"{_BASE}/{path}",
            license=_LICENSE,
        )
        series_citation = citation(
            "treasury",
            f"/services/api/fiscal_service/{path}",
            {**params, "page[number]": f"1-{page - 1}"},
            bodies,
        )
        return FetchResult(meta_out, points, series_citation, tuple(warnings))

    def _fetch_yield_curve(self, code: str, start: str | None, end: str | None) -> FetchResult:
        tenor = code[len(_YC_PREFIX) :].strip()
        if not _TENOR.match(tenor):
            raise AdapterError(
                f"treasury: bad yield curve tenor {tenor!r}; code is 'yield_curve/<tenor>' "
                "such as 'yield_curve/10 Yr' or 'yield_curve/3 Mo'"
            )
        lo, hi = bounds(start, end)
        first = lo.year if lo else _YC_FIRST_YEAR
        last = hi.year if hi else utcnow().year
        first = max(first, _YC_FIRST_YEAR)
        if last - first + 1 > _YC_MAX_YEARS:
            raise AdapterError(f"treasury: yield curve window over {_YC_MAX_YEARS} years")
        bodies: list[bytes] = []
        days: dict[date, Decimal] = {}
        found = False
        for year in range(first, last + 1):
            raw = request(
                "GET",
                _YC_URL.format(year=year),
                params={"type": "daily_treasury_yield_curve", "field_tdr_date_value": year},
                headers={"Accept": "text/csv"},
                timeout=60.0,
                limiter=_LIMITER,
            )
            bodies.append(raw)
            found |= _read_yield_curve(raw, tenor, year, days)
        if not found:
            raise AdapterError(f"treasury: tenor {tenor!r} is not a column of the yield curve file")
        points = points_in_bounds((MacroPoint(d.isoformat(), v) for d, v in days.items()), lo, hi)
        curated = next((m for m in _CURATED if m.code == code), None)
        meta_out = curated or _yield_curve_meta(tenor)
        warnings = () if points else ("no observations in the requested window",)
        return FetchResult(
            meta_out,
            points,
            citation(
                "treasury",
                _YC_ENDPOINT,
                {"type": "daily_treasury_yield_curve", "years": f"{first}-{last}"},
                bodies,
            ),
            warnings,
        )


def _read_yield_curve(raw: bytes, tenor: str, year: int, days: dict[date, Decimal]) -> bool:
    """Add the ``tenor`` column of one year's CSV to ``days``; True when the column exists."""
    check_size(raw, f"treasury yield curve {year}", _YC_MAX_BYTES)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise AdapterError(f"treasury yield curve {year}: response is not UTF-8 text") from None
    reader = csv.reader(io.StringIO(text))
    header = [h.strip() for h in next(reader, [])]
    if not header or header[0] != "Date":
        raise AdapterError(f"treasury yield curve {year}: unexpected CSV header {header[:3]!r}")
    if tenor not in header:
        return False
    at = header.index(tenor)
    for row in reader:
        if len(row) <= at:
            continue
        try:
            month, day, yr = row[0].strip().split("/")
            when = date(int(yr), int(month), int(day))
        except ValueError:
            continue
        value = parse_decimal(row[at].strip())
        if value is not None:
            days[when] = value
    return True
