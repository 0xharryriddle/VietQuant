"""Hong Kong Monetary Authority open API (keyless).

Source: https://apidocs.hkma.gov.hk/documentation (read 2026-11-27).  Every endpoint is
``https://api.hkma.gov.hk/public/market-data-and-statistics/<path>`` and returns
``{"header": {"success": ...}, "result": {"datasize": n, "records": [...]}}`` where each record
holds one date field (``end_of_month``, ``end_of_day`` or ``end_of_date``) and several numeric
fields.  The documented paging parameters are ``pagesize`` (at most 1000), ``offset``,
``fields``, ``sortby``/``sortorder`` and ``choose``/``from``/``to``.

HKMA publishes no machine-readable catalogue, so ``search`` covers a curated list (endpoint and
field names verified live and units copied from each endpoint's documentation page).  Any other
endpoint works by passthrough with a unit-less series.

Series code format: ``"<endpoint path>.<field>"``, for example
``"monthly-statistical-bulletin/er-ir/hkd-fer-endperiod.hkd_fer_spot"``.
"""

from __future__ import annotations

import re
from datetime import datetime

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import (
    FetchResult,
    MacroPoint,
    SeriesMeta,
    period_end,
    period_start,
)
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

_BASE = "https://api.hkma.gov.hk/public/market-data-and-statistics"
_DOCS = "https://apidocs.hkma.gov.hk/documentation/market-data-and-statistics"
_TERMS = "https://www.hkma.gov.hk/eng/other-information/terms-and-conditions.shtml"
_PAGE = 1000
_MAX_PAGES = 200

_ENDPOINT = re.compile(r"^[a-z0-9][a-z0-9\-]*(?:/[a-z0-9][a-z0-9\-]*){0,5}$")
_FIELD = re.compile(r"^[a-z][a-z0-9_]{0,80}$")
_DATE_FIELDS = {
    "end_of_day": "D",
    "end_of_date": "D",
    "end_of_month": "M",
    "end_of_quarter": "Q",
    "end_of_year": "A",
}
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MONTH = re.compile(r"^\d{4}-\d{2}$")
_QUARTER = re.compile(r"^\d{4}-Q[1-4]$")
_YEAR = re.compile(r"^\d{4}$")

_MSB = "monthly-statistical-bulletin"
_HKD_FER = ("HKD against USD", "Hong Kong dollar forward exchange rates")
_HIBOR = ("percent per annum", "HIBOR (as at 11:15 am)")
_EEERI = ("HKD per unit of foreign currency", "Exchange rates against HKD")
_MB = ("HK$ million", "Monetary base")
_EFBN = ("percent per annum", "Exchange Fund Bills and Notes yield")

_FER_FIELDS = (
    ("hkd_fer_spot", "spot"),
    ("hkd_fer_1w", "1-week"),
    ("hkd_fer_1m", "1-month"),
    ("hkd_fer_3m", "3-month"),
    ("hkd_fer_6m", "6-month"),
    ("hkd_fer_9m", "9-month"),
    ("hkd_fer_12m", "12-month"),
)
_IR_FIELDS = (
    ("ir_overnight", "overnight"),
    ("ir_1w", "1-week"),
    ("ir_1m", "1-month"),
    ("ir_3m", "3-month"),
    ("ir_6m", "6-month"),
    ("ir_9m", "9-month"),
    ("ir_12m", "12-month"),
)
_FX_FIELDS = tuple(
    (code, name)
    for code, name in (
        ("usd", "US dollar"),
        ("gbp", "Sterling"),
        ("jpy", "Japanese yen"),
        ("cad", "Canadian dollar"),
        ("aud", "Australian dollar"),
        ("sgd", "Singapore dollar"),
        ("twd", "New Taiwan dollar"),
        ("chf", "Swiss franc"),
        ("cny", "Chinese renminbi"),
        ("krw", "Korean won"),
        ("thb", "Thai baht"),
        ("myr", "Malaysian ringgit"),
        ("eur", "Euro"),
        ("php", "Philippine peso"),
        ("inr", "Indian rupee"),
        ("idr", "Indonesian rupiah"),
        ("zar", "South African rand"),
        ("special_drawing_rights", "SDR"),
    )
)
_MB_FIELDS = (
    ("cert_of_indebt", "Certificates of Indebtedness"),
    ("gov_notes_coins_circulation", "Government notes/coins in circulation"),
    ("aggr_balance_bf_disc_win", "Aggregate Balance before Discount Window"),
    ("outstanding_efbn", "Outstanding Exchange Fund Bills and Notes"),
    ("ow_lb_bf_disc_win", "of which held by licensed banks before Discount Window"),
    ("mb_bf_disc_win_total", "Total Monetary Base before Discount Window"),
)
_EFBN_FIELDS = (
    ("efb_7d", "Exchange Fund Bills 7-day"),
    ("efb_30d", "Exchange Fund Bills 30-day"),
    ("efb_91d", "Exchange Fund Bills 91-day"),
    ("efb_182d", "Exchange Fund Bills 182-day"),
    ("efb_273d", "Exchange Fund Bills 273-day"),
    ("efb_364d", "Exchange Fund Bills 364-day"),
    ("efn_2y", "Exchange Fund Notes 2-year"),
    ("efn_3y", "Exchange Fund Notes 3-year"),
    ("efn_4y", "Exchange Fund Notes 4-year"),
    ("efn_5y", "Exchange Fund Notes 5-year"),
    ("efn_7y", "Exchange Fund Notes 7-year"),
    ("efn_10y", "Exchange Fund Notes 10-year"),
    ("efn_15y", "Exchange Fund Notes 15-year"),
)


def _concept(path: str, field: str) -> str:
    """Canonical concept of the curated fields the concept chains use, else empty."""
    if "/hkd-fer-" in path and field == "hkd_fer_spot":
        return "fx_usd"
    if "/hk-interbank-ir-" in path and field == "ir_3m":
        return "interbank_3m"
    return ""


def _build() -> dict[str, SeriesMeta]:
    """code -> metadata for every curated endpoint field."""
    out: dict[str, SeriesMeta] = {}

    def add(path: str, frequency: str, unit_title: tuple[str, str], fields, scale_unit=None):
        for field, name in fields:
            unit, scale = common.split_unit(scale_unit or unit_title[0])
            code = f"{path}.{field}"
            out[code] = SeriesMeta(
                provider="hkma",
                code=code,
                title=f"{unit_title[1]}: {name}",
                frequency=frequency,
                unit=unit,
                area="HKG",
                concept=_concept(path, field),
                scale=scale,
                source_url=f"{_DOCS}/{path}",
                license=f"HKMA terms and conditions of use: {_TERMS}",
            )

    for suffix, freq in (("daily", "D"), ("endperiod", "M")):
        add(f"{_MSB}/er-ir/hkd-fer-{suffix}", freq, _HKD_FER, _FER_FIELDS)
        add(f"{_MSB}/er-ir/hk-interbank-ir-{suffix}", freq, _HIBOR, _IR_FIELDS)
        add(f"{_MSB}/er-ir/er-eeri-{suffix}", freq, _EEERI, _FX_FIELDS)
        add(f"{_MSB}/monetary-operation/monetary-base-{suffix}", freq, _MB, _MB_FIELDS)
        add(f"{_MSB}/efbn/efbn-yield-{suffix}", freq, _EFBN, _EFBN_FIELDS)
    add(
        f"{_MSB}/money/currency",
        "M",
        ("HK$ million", "Legal tender notes and coins"),
        (
            ("bank_issues", "commercial bank issues in circulation"),
            ("gov_issues", "government issues in circulation"),
            ("total_issues", "total in circulation"),
            ("ais_hold_notes_coins", "held by authorized institutions"),
            ("public_hold_notes_coins", "in hands of the public"),
        ),
    )
    add(
        f"{_MSB}/banking/balance-sheet-ais",
        "M",
        ("HK$ million", "Balance sheet of authorized institutions"),
        (
            ("liab_depcust_total", "deposits from customers, total"),
            ("liab_total", "total liabilities"),
            ("asst_loanadvtocust_total", "loans and advances to customers, total"),
        ),
    )
    daily = "daily-monetary-statistics/daily-figures-interbank-liquidity"
    add(
        daily,
        "D",
        ("USD/HKD for Value Spot", "Daily interbank liquidity"),
        (
            ("cu_weakside", "Convertibility Undertaking offer rate"),
            ("cu_strongside", "Convertibility Undertaking bid rate"),
        ),
    )
    add(
        daily,
        "D",
        ("percent per annum", "Daily interbank liquidity"),
        (
            ("disc_win_base_rate", "Discount Window base rate"),
            ("hibor_overnight", "overnight HIBOR"),
            ("hibor_fixing_1m", "HKAB 1-month HIBOR fixing"),
        ),
    )
    add(
        daily,
        "D",
        ("HK$ million", "Daily interbank liquidity"),
        (
            ("opening_balance", "opening aggregate balance"),
            ("closing_balance", "closing aggregate balance"),
        ),
    )
    add(daily, "D", ("", "Daily interbank liquidity"), (("twi", "trade-weighted index"),))
    return out


_CATALOGUE = _build()
#: endpoint -> date field, for curated endpoints (others are discovered from the first record).
_DATE_OF = {
    code.rsplit(".", 1)[0]: (
        "end_of_date"
        if code.startswith("daily-monetary-statistics")
        else "end_of_day"
        if meta.frequency == "D"
        else "end_of_month"
    )
    for code, meta in _CATALOGUE.items()
}


def _split_code(code: str) -> tuple[str, str]:
    endpoint, sep, field = code.rpartition(".")
    if not sep or not _ENDPOINT.match(endpoint) or not _FIELD.match(field):
        raise AdapterError(
            f"hkma code {code!r} is not '<endpoint path>.<field>' "
            f"(e.g. {_MSB}/er-ir/hkd-fer-endperiod.hkd_fer_spot)"
        )
    return endpoint, field


def _canonical(text: object) -> tuple[str, str] | None:
    """``(period, frequency)`` for an HKMA date string, ``None`` when unrecognised."""
    value = str(text)
    if _DAY.match(value):
        return value, "D"
    if _MONTH.match(value):
        return value, "M"
    if _QUARTER.match(value):
        return value, "Q"
    if _YEAR.match(value):
        return value, "A"
    return None


def _bound(period: str, frequency: str, upper: bool) -> str:
    day = period_end(period) if upper else period_start(period)
    return day.isoformat() if frequency == "D" else day.strftime("%Y-%m")


class Hkma:
    """Hong Kong Monetary Authority market data and statistics."""

    info = MacroProviderInfo(
        name="hkma",
        title="Hong Kong Monetary Authority open API",
        coverage=(
            "Hong Kong: HIBOR, HKD forward and effective exchange rates, monetary base, "
            "Exchange Fund yields, currency in circulation, banking balance sheet, daily "
            "interbank liquidity"
        ),
        areas=("HKG",),
        requires_key=False,
        free_tier="free, no key; at most 1000 rows per request, paged with offset",
        terms_url=_TERMS,
        docs_url="https://apidocs.hkma.gov.hk/documentation",
        license=f"HKMA terms and conditions of use ({_TERMS}); credit the HKMA as source",
        env=(),
        vintages=False,
        verified="keyless fetch of curated monthly, daily and passthrough endpoints, 2026-11-27",
        notes=(
            "Code format '<endpoint path>.<field>'; search covers a curated list, any other "
            "documented endpoint field works by passthrough (unit left empty).",
            "Monthly Statistical Bulletin endpoints trail by weeks: on 2026-11-27 the daily "
            "series ended 2026-10-30; the daily-monetary-statistics endpoint is current.",
            "publication_lag is by frequency only, so the daily interbank-liquidity series, "
            "which is published the next day, is dated with the longer bulletin lag.",
        ),
    )

    #: frequency letter -> days after period end before a value is normally public.
    publication_lag = {
        # Observed 2026-11-27: bulletin daily endpoints ended 2026-10-30 (28 days earlier);
        # 35 covers the monthly bulletin cycle.  Too long for daily-monetary-statistics.
        "D": 35,
        # Observed 2026-11-27: money/currency and banking/balance-sheet-ais ended 2026-09.
        "M": 60,
        "Q": 100,  # [unverified] conservative
        "A": 200,  # [unverified] conservative
    }

    def __init__(self, *, limiter: RateLimiter | None = None) -> None:
        self._limiter = limiter or RateLimiter(2.0)

    def __repr__(self) -> str:
        return "Hkma()"

    def _page(self, endpoint: str, params: dict[str, str | int]) -> tuple[bytes, list[dict]]:
        body = request("GET", f"{_BASE}/{endpoint}", params=params, limiter=self._limiter)
        data = common.decode_json(body, f"hkma {endpoint}")
        header = data.get("header") if isinstance(data, dict) else None
        if not isinstance(header, dict) or not header.get("success"):
            detail = (
                f"{header.get('err_code')} {header.get('err_msg')}" if header else "bad response"
            )
            raise AdapterError(f"hkma {endpoint}: {detail}")
        records = (data.get("result") or {}).get("records")
        if not isinstance(records, list):
            raise AdapterError(f"hkma {endpoint}: no records")
        return body, records

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        terms = common.query_words(query)
        found = [
            meta
            for meta in _CATALOGUE.values()
            if common.matches(f"{meta.code} {meta.title}", terms)
        ]
        return found[:limit]

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage("hkma", vintage)
        common.check_range(start, end, ordered=False)
        endpoint, field = _split_code(code)
        bodies: list[bytes] = []
        date_field = _DATE_OF.get(endpoint)
        if date_field is None:
            body, probe = self._page(endpoint, {"pagesize": 1})
            bodies.append(body)
            if not probe:
                raise AdapterError(f"hkma: endpoint {endpoint!r} returned no records")
            date_field = next((key for key in probe[0] if key in _DATE_FIELDS), "")
            if not date_field:
                raise AdapterError(f"hkma: no known date field in {sorted(probe[0])}")
        frequency = _DATE_FIELDS.get(date_field, "M")
        params: dict[str, str | int] = {
            "pagesize": _PAGE,
            "fields": f"{date_field},{field}",
            "sortby": date_field,
            "sortorder": "asc",
        }
        if start is not None or end is not None:
            daily = frequency == "D"
            params["choose"] = date_field
            params["from"] = (
                _bound(start, frequency, False) if start else ("1900-01-01" if daily else "1900-01")
            )
            params["to"] = (
                _bound(end, frequency, True) if end else ("2999-12-31" if daily else "2999-12")
            )
        points: list[MacroPoint] = []
        skipped = 0
        seen_field = False
        for page in range(_MAX_PAGES):
            body, records = self._page(endpoint, {**params, "offset": page * _PAGE})
            bodies.append(body)
            for record in records:
                if field not in record:
                    continue
                seen_field = True
                parsed = _canonical(record.get(date_field))
                if parsed is None:
                    skipped += 1
                    continue
                period = parsed[0]
                value = common.to_decimal(record[field])
                if value is not None and common.in_range(period, start, end):
                    points.append(MacroPoint(period=period, value=value))
            if len(records) < _PAGE:
                break
        else:
            raise AdapterError(f"hkma: {code!r} has more than {_MAX_PAGES * _PAGE} rows")
        if not seen_field:
            raise AdapterError(f"hkma: field {field!r} not present in {endpoint!r}")
        meta = _CATALOGUE.get(code) or SeriesMeta(
            provider="hkma",
            code=code,
            title=f"{endpoint}: {field}",
            frequency=frequency,
            area="HKG",
            source_url=f"{_DOCS}/{endpoint}",
            license=f"HKMA terms and conditions of use: {_TERMS}",
            notes=("passthrough: unit not curated; see the endpoint documentation",),
        )
        warnings = (f"{skipped} records with an unrecognised date were dropped",) if skipped else ()
        cite_params = {key: value for key, value in params.items() if key != "pagesize"}
        return FetchResult(
            meta=meta,
            points=tuple(points),
            citation=common.citation(
                "hkma", f"/public/market-data-and-statistics/{endpoint}", cite_params, bodies
            ),
            warnings=warnings,
        )


__all__ = ["Hkma"]
