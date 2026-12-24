"""UN Comtrade (``comtradeapi.un.org``): official bilateral merchandise trade by reporter, partner,
flow and commodity.

Two access modes, chosen by the environment:

* **no key** - the public preview API ``/public/v1/preview`` (limits: 500 records per call and
  **one period per call**; the client therefore sends one request per period);
* **key** ``COMTRADE_API_KEY`` - the full API ``/data/v1/get`` (free registered key; up to 12
  periods per call).  The key travels in the ``Ocp-Apim-Subscription-Key`` header only, never in
  a URL, a citation, an error message or a repr.

Series codes
    ``"<typeCode>/<freqCode>/<clCode>/<reporterCode>/<partnerCode>/<flowCode>/<cmdCode>"``, the
    Comtrade query parameters in path form: ``C`` goods, ``A`` annual or ``M`` monthly, ``HS`` (or a
    vintage such as ``H6``), M49 reporter code, partner code (``0`` = World), flow ``X`` exports /
    ``M`` imports, HS commodity code (``TOTAL`` for all commodities).  Example, Vietnam (704)
    total exports to the World, annual, HS: ``C/A/HS/704/0/X/TOTAL``.  Aggregate breakdowns are
    requested (partner2 ``0``, customs ``C00``, mode of transport ``0``); a code that still yields
    more than one value per period raises.

Values and units
    ``primaryValue`` in current US dollars, in ``SeriesMeta.unit="USD"``, scale 0.  ``area`` is
    the response's ``reporterISO``.  Missing periods are absent, never filled.

Releases
    ``/public/v1/getDA`` lists, per reporter, period and classification, ``firstReleased`` and
    ``lastReleased`` timestamps.  The value now served was published at ``lastReleased``
    (revisions replace the dataset), so each point gets ``available_at = lastReleased`` with
    ``pit="release"``.  The API gives no time zone; the timestamp is read as UTC [unverified].
    Periods missing from ``getDA`` carry no instant and the store estimates them.  Earlier
    revisions are not available, so ``vintage=`` raises ``AdapterError``.

Search
    ``search("viet nam")`` matches the reporter reference list and returns the annual total
    exports and imports codes for each match.

Licence: https://comtradeplus.un.org/LicenseAgreement - fair-use policy
https://uncomtrade.org/docs/policy-on-use-and-re-dissemination
"""

from __future__ import annotations

import re
import time
from datetime import UTC, date, datetime
from typing import Any

from vietquant.adapters import _global as g
from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError, credential
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_start
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

BASE_URL = "https://comtradeapi.un.org"
KEY_ENV = "COMTRADE_API_KEY"
LICENSE_URL = "https://comtradeplus.un.org/LicenseAgreement"
KEY_HEADER = "Ocp-Apim-Subscription-Key"
PREVIEW_PERIODS = 1
KEYED_PERIODS = 12
MAX_RECORDS = 500
MAX_PERIODS = 240  # per fetch: bounds the number of requests
RETRY_AFTER = 3.0  # seconds to wait once after HTTP 429

_PART = re.compile(r"^[A-Za-z0-9]+$")
_FLOWS = ("X", "M", "RX", "RM")


def _periods(frequency: str, start: str | None, end: str | None, today: date) -> list[str]:
    """Comtrade period ids between ``start`` and ``end`` (canonical periods, inclusive)."""
    if frequency == "A":
        last = period_start(end).year if end else today.year - 1
        first = period_start(start).year if start else last - 4
        return [str(y) for y in range(first, last + 1)]
    if end:
        last_day = period_start(end)
    else:
        previous = date(today.year, today.month, 1)
        last_day = date(previous.year - (previous.month == 1), (previous.month - 2) % 12 + 1, 1)
    first_day = period_start(start) if start else date(last_day.year - 1, last_day.month, 1)
    out: list[str] = []
    year, month = first_day.year, first_day.month
    while (year, month) <= (last_day.year, last_day.month):
        out.append(f"{year}{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def _canonical(frequency: str, period: object) -> str:
    text = str(period)
    if frequency == "A" and re.fullmatch(r"\d{4}", text):
        return text
    if frequency == "M" and re.fullmatch(r"\d{6}", text) and 1 <= int(text[4:]) <= 12:
        return f"{text[:4]}-{text[4:]}"
    raise AdapterError(f"unexpected Comtrade period {period!r} for frequency {frequency}")


def _released(text: Any) -> datetime | None:
    """``datetime`` (UTC) for ``2025-04-15T21:22:10.3166667``; ``None`` when absent."""
    if not text:
        return None
    cleaned = re.sub(r"(\.\d{6})\d+", r"\1", str(text))
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        raise AdapterError(f"unexpected Comtrade release timestamp {text!r}") from None
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


class Comtrade:
    """UN Comtrade merchandise trade: keyless preview, full API with ``COMTRADE_API_KEY``."""

    info = MacroProviderInfo(
        name="comtrade",
        title="UN Comtrade",
        coverage="official merchandise trade by reporter, partner, flow and HS commodity, "
        "annual and monthly, most countries since the 1960s-1990s",
        areas=("WLD",),
        requires_key=False,
        free_tier="keyless preview: 500 records and one period per call; a free registered key "
        f"({KEY_ENV}) lifts both (12 periods per call, larger downloads)",
        terms_url=LICENSE_URL,
        docs_url="https://comtradeplus.un.org/ApiDocs",
        license="UN Comtrade license agreement; fair-use policy applies",
        env=(KEY_ENV,),
        vintages=False,
        verified="keyless preview fetch, getDA releases, search, 2026-11-27; full API unverified",
        notes=(
            "code 'C/A/HS/704/0/X/TOTAL': type/freq/classification/reporter/partner/flow/cmd",
            "primaryValue in current USD; available_at is the getDA lastReleased timestamp "
            "(read as UTC), pit='release'",
            f"key optional: {KEY_ENV} switches from the public preview to the full API",
        ),
    )
    # Conservative [unverified]: reporters deliver on their own schedules; Comtrade states each
    # dataset's release date through getDA, which fetch() uses whenever it lists the period.
    publication_lag = {"A": 365, "M": 120}

    def __init__(self, *, base_url: str = BASE_URL) -> None:
        self._base = base_url.rstrip("/")
        self._limiter = RateLimiter(0.5)

    def __repr__(self) -> str:
        return "Comtrade()"

    # -- HTTP ---------------------------------------------------------------------------------

    def _get(
        self, path: str, params: dict[str, Any] | None = None, *, key: str | None = None
    ) -> tuple[dict[str, Any], bytes]:
        headers = {KEY_HEADER: key} if key else None
        for attempt in (0, 1):
            try:
                raw = request(
                    "GET",
                    f"{self._base}{path}",
                    params=params,
                    headers=headers,
                    limiter=self._limiter,
                    timeout=60.0,
                )
                break
            except AdapterError as exc:
                message = str(exc).replace(key, "***") if key else str(exc)
                if attempt == 0 and "HTTP 429" in message:
                    time.sleep(RETRY_AFTER)  # the API names the wait: "Try again in 2 seconds"
                    continue
                raise AdapterError(message) from None
        payload = g.loads(raw)
        if not isinstance(payload, dict):
            raise AdapterError(f"unexpected Comtrade response for {path}")
        if payload.get("error"):
            raise AdapterError(f"Comtrade error for {path}: {payload['error']}")
        return payload, raw

    # -- search -------------------------------------------------------------------------------

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        """Annual total exports and imports codes for reporters whose name matches ``query``."""
        words = query.lower().split()
        if not words:
            raise AdapterError("empty Comtrade search query")
        payload, _ = self._get("/files/v1/app/reference/Reporters.json")
        results = payload.get("results")
        if not isinstance(results, list):
            raise AdapterError("unexpected Comtrade reporter list")
        found: list[SeriesMeta] = []
        for row in results:
            name = str(row.get("reporterDesc") or row.get("text") or "")
            iso = str(row.get("reporterCodeIsoAlpha3") or "")
            hay = f"{name} {iso} {row.get('reporterCode')}".lower()
            if row.get("isGroup") or not all(w in hay for w in words):
                continue
            for flow, label in (("X", "exports"), ("M", "imports")):
                found.append(
                    SeriesMeta(
                        provider="comtrade",
                        code=f"C/A/HS/{row['reporterCode']}/0/{flow}/TOTAL",
                        title=f"{name}: total goods {label} to/from the World (annual, HS)",
                        frequency="A",
                        unit="USD",
                        area=iso if re.fullmatch(r"[A-Z]{3}", iso) else "",
                        source_url="https://comtradeplus.un.org/",
                        license=f"UN Comtrade license: {LICENSE_URL}",
                        notes=("reporter code is the UN M49 code",),
                    )
                )
        return found[: max(limit, 0)]

    # -- fetch --------------------------------------------------------------------------------

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        if vintage is not None:
            raise AdapterError(
                "Comtrade keeps no earlier revisions: vintage= is not supported "
                "(points carry the release instant of the current dataset)"
            )
        parts = code.strip().split("/")
        if len(parts) != 7 or not all(_PART.match(p) for p in parts):
            raise AdapterError(
                f"invalid Comtrade code {code!r}; use '<type>/<freq>/<classification>/"
                "<reporter>/<partner>/<flow>/<commodity>', for example C/A/HS/704/0/X/TOTAL"
            )
        type_code, freq, classification, reporter, partner, flow, cmd = parts
        freq, flow = freq.upper(), flow.upper()
        if freq not in ("A", "M"):
            raise AdapterError("Comtrade freq must be A (annual) or M (monthly)")
        if flow not in _FLOWS:
            raise AdapterError(f"Comtrade flow must be one of {_FLOWS}")
        if not reporter.isdigit() or not partner.isdigit():
            raise AdapterError("Comtrade reporter and partner are numeric M49 codes")
        common.check_range(start, end)
        key = credential(KEY_ENV, required=False)
        periods = _periods(freq, start, end, datetime.now(UTC).date())
        if not periods:
            raise AdapterError("the requested range holds no Comtrade periods")
        if len(periods) > MAX_PERIODS:
            raise AdapterError(
                f"{len(periods)} periods exceed the limit of {MAX_PERIODS} per fetch"
            )

        base = {
            "reporterCode": reporter,
            "partnerCode": partner,
            "flowCode": flow,
            "cmdCode": cmd,
            "partner2Code": 0,
            "customsCode": "C00",
            "motCode": 0,
            "maxRecords": MAX_RECORDS,
            "format": "JSON",
            "includeDesc": "true",
        }
        group = KEYED_PERIODS if key else PREVIEW_PERIODS
        route = (
            f"/data/v1/get/{type_code}/{freq}/{classification}"
            if key
            else f"/public/v1/preview/{type_code}/{freq}/{classification}"
        )
        rows: list[dict[str, Any]] = []
        bodies: list[bytes] = []
        for i in range(0, len(periods), group):
            chunk = periods[i : i + group]
            payload, raw = self._get(route, {**base, "period": ",".join(chunk)}, key=key)
            bodies.append(raw)
            data = payload.get("data")
            if not isinstance(data, list):
                raise AdapterError("Comtrade response lacks 'data'")
            if len(data) >= MAX_RECORDS:
                raise AdapterError(
                    f"Comtrade returned {len(data)} records (limit {MAX_RECORDS}): the code "
                    "does not select one value per period"
                )
            rows.extend(data)

        warnings: list[str] = []
        releases = self._releases(type_code, freq, classification, reporter, periods, warnings)
        values: dict[str, tuple[Any, dict[str, Any]]] = {}
        for row in rows:
            period = _canonical(freq, row.get("period"))
            if period in values:
                raise AdapterError(
                    f"Comtrade returns several values for {code} in {period}; narrow the code"
                )
            if row.get("primaryValue") is None:
                continue
            values[period] = (g.dec(row["primaryValue"], "primaryValue"), row)
        points: list[MacroPoint] = []
        for period in sorted(values):
            value, _ = values[period]
            released = releases.get(period)
            if released is None:
                points.append(MacroPoint(period, value))
            else:
                points.append(MacroPoint(period, value, released, "release", ""))
        if not points:
            warnings.append(f"no Comtrade records for {code} in the requested range")
        elif any(p.pit == "" for p in points):
            warnings.append(
                "some periods have no getDA release timestamp; the store estimates them"
            )

        first = next(iter(values.values()))[1] if values else {}
        title = (
            f"{first.get('reporterDesc', reporter)}: {first.get('flowDesc', flow)} "
            f"{first.get('cmdDesc', cmd)} with {first.get('partnerDesc', partner)}"
        ).strip()
        meta = SeriesMeta(
            provider="comtrade",
            code=code.strip(),
            title=title,
            frequency=freq,
            unit="USD",
            area=str(first.get("reporterISO") or "")
            if re.fullmatch(r"[A-Z]{3}", str(first.get("reporterISO") or ""))
            else "",
            source_url="https://comtradeplus.un.org/",
            license=f"UN Comtrade license: {LICENSE_URL}",
            notes=(
                "primaryValue, current US dollars",
                f"access mode: {'full API (key)' if key else 'public preview (no key)'}",
            ),
        )
        return FetchResult(
            meta,
            tuple(points),
            common.citation(
                "comtrade",
                f"{self._base}{route}",
                {**base, "period": f"{periods[0]}..{periods[-1]}"},
                bodies,
            ),
            tuple(warnings),
        )

    def _releases(
        self,
        type_code: str,
        freq: str,
        classification: str,
        reporter: str,
        periods: list[str],
        warnings: list[str],
    ) -> dict[str, datetime]:
        """Latest ``lastReleased`` per canonical period from the public ``getDA`` listing."""
        out: dict[str, datetime] = {}
        try:
            for i in range(0, len(periods), KEYED_PERIODS):
                payload, _ = self._get(
                    f"/public/v1/getDA/{type_code}/{freq}/{classification}",
                    {"reporterCode": reporter, "period": ",".join(periods[i : i + KEYED_PERIODS])},
                )
                for row in payload.get("data") or []:
                    stamp = _released(row.get("lastReleased"))
                    if stamp is None:
                        continue
                    period = _canonical(freq, row.get("period"))
                    if period not in out or stamp > out[period]:
                        out[period] = stamp
        except AdapterError as exc:
            warnings.append(f"release dates unavailable ({exc}); the store estimates availability")
            return {}
        return out


__all__ = ["Comtrade"]
