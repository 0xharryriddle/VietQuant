"""Bank Negara Malaysia OpenAPI (keyless).

Source: https://apikijangportal.bnm.gov.my/openapi (API explorer; endpoint shapes verified with
live calls on 2026-11-27).  Base ``https://api.bnm.gov.my/public``; every request must carry
``Accept: application/vnd.BNM.API.v1+json`` (without it the API answers HTTP 400).

Series codes:

``opr``
    Overnight Policy Rate decisions (``opr/year/<Y>``): one point on each decision date with
    the new OPR level, percent.  A step series: it has no value between decisions.
``kl-usd-reference-rate``
    Kuala Lumpur USD/MYR reference rate, daily (``kl-usd-reference-rate/year/<Y>/month/<M>``).
``exchange-rate/<CCY>/<buying|selling|middle>``
    BNM indicative interbank rate, MYR per ``unit`` units of the currency (100 for JPY, THB,
    ...), daily (``exchange-rate/<CCY>/year/<Y>/month/<M>``), at the default session.
``interest-rate/<overall|interbank|money_market_operations>/<tenor>``
    Money-market rates, daily, tenors ``overnight 1_week 1_month 3_month 6_month 1_year``
    (``interest-rate/year/<Y>/month/<M>?product=<product>``).

Daily series are read one calendar month per request; without ``start`` only the last 24
months are fetched (a warning says so) and a call may span at most 240 months.

Blocked from some hosts: on 2026-11-27 the API sat behind a Cloudflare managed challenge that
answered Python's ``urllib`` with HTTP 403 while ``curl`` from the same host got HTTP 200.  The
provider reports that case explicitly.
"""

from __future__ import annotations

import re
from datetime import date, datetime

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

_BASE = "https://api.bnm.gov.my/public"
_ACCEPT = {"Accept": "application/vnd.BNM.API.v1+json"}
_DISCLAIMER = "https://apikijangportal.bnm.gov.my/disclaimer"
_DEFAULT_MONTHS = 24
_MAX_MONTHS = 240
_OPR_FIRST_YEAR = 2004  # opr/year/1999 is empty, opr/year/2004 holds the first decisions seen

_PRODUCTS = ("overall", "interbank", "money_market_operations")
_TENORS = ("overnight", "1_week", "1_month", "3_month", "6_month", "1_year")
_SIDES = ("buying", "selling", "middle")
#: Currency -> units of it per quote, from GET /exchange-rate on 2026-11-27.
_CURRENCY_UNITS = {
    "USD": 1, "EUR": 1, "JPY": 100, "GBP": 1, "SGD": 1, "AUD": 1, "CAD": 1, "CNY": 1, "CHF": 1,
    "THB": 100, "IDR": 100, "VND": 100, "KHR": 100, "MMK": 100, "PHP": 100, "BND": 1, "KRW": 100,
    "HKD": 100, "TWD": 100, "INR": 100, "PKR": 100, "NPR": 100, "SAR": 100, "AED": 100,
    "EGP": 1, "NZD": 1, "SDR": 1,
}  # fmt: skip


def _meta(code: str) -> SeriesMeta:
    base = {
        "provider": "bnm",
        "code": code,
        "frequency": "D",
        "area": "MYS",
        "source_url": "https://apikijangportal.bnm.gov.my/openapi",
        "license": f"BNM OpenAPI disclaimer ({_DISCLAIMER}); credit Bank Negara Malaysia",
    }
    if code == "opr":
        return SeriesMeta(
            title="Overnight Policy Rate, level set at each Monetary Policy Committee decision",
            unit="percent",
            concept="policy_rate",
            notes=("step series: one point per decision date, none in between",),
            **base,
        )
    if code == "kl-usd-reference-rate":
        return SeriesMeta(
            title="Kuala Lumpur USD/MYR reference rate",
            unit="MYR per USD",
            concept="fx_usd",
            **base,
        )
    parts = code.split("/")
    if parts[0] == "exchange-rate" and len(parts) == 3:
        units = _CURRENCY_UNITS[parts[1]]
        return SeriesMeta(
            title=f"BNM exchange rate, {parts[2]} rate, MYR per {units} {parts[1]}",
            unit=f"MYR per {units} {parts[1]}",
            notes=("default quotation session of the API",),
            **base,
        )
    if parts[0] == "interest-rate" and len(parts) == 3:
        return SeriesMeta(
            title=f"Money-market rate, {parts[1].replace('_', ' ')}, {parts[2].replace('_', ' ')}",
            unit="percent per annum",
            **base,
        )
    raise AdapterError(f"bnm: unknown series code {code!r}")


def _validate(code: str) -> None:
    parts = code.split("/")
    ok = (
        code in ("opr", "kl-usd-reference-rate")
        or (
            len(parts) == 3
            and parts[0] == "exchange-rate"
            and parts[1] in _CURRENCY_UNITS
            and parts[2] in _SIDES
        )
        or (
            len(parts) == 3
            and parts[0] == "interest-rate"
            and parts[1] in _PRODUCTS
            and parts[2] in _TENORS
        )
    )
    if not ok:
        raise AdapterError(
            f"bnm code {code!r} is not opr, kl-usd-reference-rate, "
            "exchange-rate/<CCY>/<buying|selling|middle> or "
            "interest-rate/<overall|interbank|money_market_operations>/<tenor>"
        )


def _catalogue() -> list[SeriesMeta]:
    codes = ["opr", "kl-usd-reference-rate"]
    codes += [f"exchange-rate/{ccy}/{side}" for ccy in _CURRENCY_UNITS for side in _SIDES]
    codes += [f"interest-rate/{p}/{t}" for p in _PRODUCTS for t in _TENORS]
    return [_meta(code) for code in codes]


_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class Bnm:
    """Bank Negara Malaysia statistics."""

    info = MacroProviderInfo(
        name="bnm",
        title="Bank Negara Malaysia OpenAPI",
        coverage=(
            "Malaysia: OPR decisions, MYR exchange rates, KL USD reference rate, money-market rates"
        ),
        areas=("MYS",),
        requires_key=False,
        free_tier="free, no key; no numeric rate limit published [unverified]",
        terms_url=_DISCLAIMER,
        docs_url="https://apikijangportal.bnm.gov.my/openapi",
        license=(
            f"BNM OpenAPI disclaimer ({_DISCLAIMER}): as-is, no warranty; "
            "credit Bank Negara Malaysia"
        ),
        env=(),
        vintages=False,
        verified="",
        notes=(
            "Needs the header Accept: application/vnd.BNM.API.v1+json (sent by the provider).",
            "Daily series are read one month per request; see the module docstring for limits.",
            "The API sits behind Cloudflare; Python urllib was answered with a managed "
            "challenge (HTTP 403) on 2026-11-27 while curl got HTTP 200, so a live fetch can "
            "fail from some hosts and verified stays empty. The parser was checked on "
            "2026-11-27 against live responses fetched with curl (opr, KL reference rate, "
            "exchange rate, interest rate).",
        ),
    )

    #: frequency letter -> days after period end before a value is normally public.
    publication_lag = {
        # Observed 2026-11-27: GET /kl-usd-reference-rate returned the 2026-11-26 rate with
        # meta.last_updated "2026-11-26 15:36:03", and /exchange-rate the same day's rate at
        # 11:52, so values appear on their own date; one day covers the evening datasets.
        "D": 1,
    }

    def __init__(self, *, limiter: RateLimiter | None = None) -> None:
        self._limiter = limiter or RateLimiter(1.0)

    def __repr__(self) -> str:
        return "Bnm()"

    def _get(self, path: str, params: dict[str, str] | None = None) -> tuple[bytes, dict | None]:
        """``(body, data)``; ``data`` is ``None`` when the API says there are no records."""
        try:
            body = request(
                "GET", f"{_BASE}/{path}", params=params, headers=_ACCEPT, limiter=self._limiter
            )
        except AdapterError as exc:
            text = str(exc)
            if "HTTP 404" in text:
                return b"", None
            if "HTTP 403" in text and "Just a moment" in text:
                raise AdapterError(
                    "bnm: Cloudflare challenge (HTTP 403) blocked this client; the API answers "
                    "other HTTP clients from other hosts"
                ) from None
            raise
        payload = common.decode_json(body, f"bnm {path}")
        if not isinstance(payload, dict):
            raise AdapterError(f"bnm {path}: unexpected response")
        if payload.get("code") == 404:
            return body, None
        return body, payload

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        terms = common.query_words(query)
        found = [m for m in _catalogue() if common.matches(f"{m.code} {m.title}", terms)]
        return found[:limit]

    def _months(
        self, start: str | None, end: str | None
    ) -> tuple[list[tuple[int, int]], str | None]:
        last = period_end(end) if end else common.utcnow().date()
        warning = None
        if start:
            first = period_start(start)
        else:
            first = common.add_months(date(last.year, last.month, 1), -(_DEFAULT_MONTHS - 1))
            warning = f"no start given: fetched only the last {_DEFAULT_MONTHS} months"
        months = []
        cursor = date(first.year, first.month, 1)
        while cursor <= last:
            months.append((cursor.year, cursor.month))
            cursor = common.add_months(cursor, 1)
        if len(months) > _MAX_MONTHS:
            raise AdapterError(
                f"bnm: range of {len(months)} months exceeds {_MAX_MONTHS}; narrow it"
            )
        return months, warning

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage("bnm", vintage)
        common.check_range(start, end, ordered=False)
        _validate(code)
        meta = _meta(code)
        bodies: list[bytes] = []
        raw: list[tuple[object, object]] = []
        warnings: list[str] = []
        parts = code.split("/")
        if code == "opr":
            first = period_start(start).year if start else _OPR_FIRST_YEAR
            last = period_end(end).year if end else common.utcnow().year
            for year in range(first, last + 1):
                body, payload = self._get(f"opr/year/{year}")
                bodies.append(body)
                rows = (payload or {}).get("data") or []
                raw.extend((row.get("date"), row.get("new_opr_level")) for row in rows)
        else:
            months, warning = self._months(start, end)
            if warning:
                warnings.append(warning)
            for year, month in months:
                if code == "kl-usd-reference-rate":
                    path, params, key = (
                        f"kl-usd-reference-rate/year/{year}/month/{month}",
                        None,
                        "rate",
                    )
                elif parts[0] == "exchange-rate":
                    path, params, key = (
                        f"exchange-rate/{parts[1]}/year/{year}/month/{month}",
                        None,
                        parts[2],
                    )
                else:
                    path = f"interest-rate/year/{year}/month/{month}"
                    params, key = {"product": parts[1]}, parts[2]
                body, payload = self._get(path, params)
                bodies.append(body)
                data = (payload or {}).get("data")
                if parts[0] == "exchange-rate" and isinstance(data, dict):
                    rows = data.get("rate") or []
                    raw.extend((row.get("date"), row.get(f"{key}_rate")) for row in rows)
                elif isinstance(data, list):
                    raw.extend((row.get("date"), row.get(key)) for row in data)
        carry: str | None = None
        if code == "opr" and start:
            # A step series: the decision in force at ``start`` may lie in an earlier year.
            boundary = period_start(start).isoformat()
            year = first
            while True:
                days = [
                    d for d, _ in raw if isinstance(d, str) and _ISO_DAY.match(d) and d <= boundary
                ]
                if days or year <= _OPR_FIRST_YEAR:
                    carry = max(days) if days else None
                    break
                year -= 1
                body, payload = self._get(f"opr/year/{year}")
                bodies.append(body)
                rows = (payload or {}).get("data") or []
                raw.extend((row.get("date"), row.get("new_opr_level")) for row in rows)
        points: dict[str, MacroPoint] = {}
        for day, number in raw:
            value = common.to_decimal(number)
            if value is None or not isinstance(day, str) or not _ISO_DAY.match(day):
                continue
            if common.in_range(day, start, end) or (
                day == carry and (end is None or common.in_range(day, None, end))
            ):
                points[day] = MacroPoint(period=day, value=value)
        if not points:
            warnings.append("API returned no records for the requested range")
        endpoint = f"/public/{parts[0]}"
        return FetchResult(
            meta=meta,
            points=tuple(points[day] for day in sorted(points)),
            citation=common.citation(
                "bnm", endpoint, {"code": code, "start": start, "end": end}, bodies
            ),
            warnings=tuple(warnings),
        )


__all__ = ["Bnm"]
