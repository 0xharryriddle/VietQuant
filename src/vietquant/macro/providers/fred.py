"""FRED and ALFRED (St. Louis Fed, ``api.stlouisfed.org/fred``): US and international economic
series with every published vintage.  Needs a free key in ``FRED_API_KEY`` (read from the
environment at call time; it is sent as a query parameter and never stored, logged, cited or put
in an error message).

Series codes
    The FRED series id, for example ``CPIAUCSL`` or ``DGS10``.

Search
    ``fred/series/search`` by words, most popular first.

Metadata
    ``fred/series`` gives the title, units, frequency and seasonal adjustment.  FRED series are
    not tied to one country, so ``area`` stays empty.

Vintages (ALFRED)
    Observations are requested with a real-time window.  Each row FRED returns says from which
    ``realtime_start`` day that value was the current one.

    * ``fetch(code, vintage=t)`` returns the values as known at ``t`` (one point per period).
    * ``FredProvider(all_vintages=True)`` asks for the whole window ``1776-07-04`` to ``9999-12-31``
      and returns one point per (period, vintage): several rows for a revised period, ordered by
      period and then by ``available_at``.  Combined with ``vintage=t`` it returns every vintage
      published up to ``t``.
    * Without either, the latest values are returned with no publication instant.

    ALFRED dates are days without a time of day.  ``available_at`` is therefore the **last
    second of the ``realtime_start`` day in US Eastern standard time (UTC-5)**: conservative
    (later than every real release that day, also in daylight saving time) and free of any
    time-zone database dependency.  ``revision`` is the ``realtime_start`` date.  Values that were
    already current in the earliest ALFRED vintage of the series carry that vintage's date, which
    can postdate the real first release (ALFRED starts recording on the day it first saw the
    series); research on such history is approximate.

Periods
    FRED observations are dated by period start.  Daily and weekly series keep that day (weekly
    series are dated by FRED with the week's reference day [unverified for each series]);
    monthly, quarterly, semi-annual and annual series map to ``YYYY-MM``, ``YYYY-Qn``,
    ``YYYY-Sn`` and ``YYYY``.  Biweekly series are reported as weekly.  Other frequencies raise.
    FRED's ``"."`` (missing) is dropped.

Terms: https://fred.stlouisfed.org/docs/api/terms_of_use.html - individual series carry their
owners' copyright; see each series' notes on fred.stlouisfed.org.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

from vietquant.adapters import _global as g
from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError, credential
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_end, period_start
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

BASE_URL = "https://api.stlouisfed.org/fred"
KEY_ENV = "FRED_API_KEY"
TERMS_URL = "https://fred.stlouisfed.org/docs/api/terms_of_use.html"
REALTIME_FIRST = "1776-07-04"
REALTIME_LAST = "9999-12-31"
PAGE = 100_000  # FRED's maximum observations per request
MAX_ROWS = 2_000_000  # all-vintage downloads of one series stay far below this
EST = timezone(timedelta(hours=-5))  # no DST on purpose: UTC-5 end-of-day is always conservative

_FREQUENCY = {"D": "D", "W": "W", "BW": "W", "M": "M", "Q": "Q", "SA": "S", "A": "A"}
_SEASONAL = {"SA": "SA", "SAAR": "SA", "NSA": "NSA", "NSAAR": "NSA"}


def _available_at(realtime_start: date) -> datetime:
    """Last second of the ALFRED day in US Eastern standard time."""
    return datetime(
        realtime_start.year, realtime_start.month, realtime_start.day, 23, 59, 59, tzinfo=EST
    ).astimezone(UTC)


def _period(day: date, frequency: str) -> str:
    if frequency in ("D", "W"):
        return day.isoformat()
    if frequency == "M":
        return f"{day.year}-{day.month:02d}"
    if frequency == "Q":
        return f"{day.year}-Q{(day.month - 1) // 3 + 1}"
    if frequency == "S":
        return f"{day.year}-S{1 if day.month <= 6 else 2}"
    return f"{day.year}"


def _day(text: Any, field: str) -> date:
    try:
        return date.fromisoformat(str(text))
    except ValueError:
        raise AdapterError(f"FRED field {field!r} is not a date: {text!r}") from None


class FredProvider:
    """FRED/ALFRED series; ``all_vintages`` makes ``fetch`` return every vintage."""

    info = MacroProviderInfo(
        name="fred",
        title="FRED / ALFRED (St. Louis Fed)",
        coverage="about 800,000 US and international economic time series, with ALFRED vintages",
        areas=("WLD",),
        requires_key=True,
        free_tier="free API key; 120 requests/min (client sends at most 1.5 requests/s)",
        terms_url=TERMS_URL,
        docs_url="https://fred.stlouisfed.org/docs/api/fred/",
        license="FRED terms of use; individual series carry their owners' copyright",
        env=(KEY_ENV,),
        vintages=True,
        verified="",
        notes=(
            f"key from {KEY_ENV}; verified stays empty unless the key was present for a live check",
            "ALFRED available_at is the last second of the realtime_start day in UTC-5",
            "all_vintages=True returns one point per (period, vintage)",
        ),
    )
    # Conservative [unverified] bounds used when a point has no ALFRED vintage date (latest-value
    # fetches).  Source agencies' calendars differ widely: see
    # https://fred.stlouisfed.org/releases/calendar for the actual FRED release calendar.
    publication_lag = {"D": 7, "W": 14, "M": 60, "Q": 120, "S": 240, "A": 400}

    def __init__(self, *, all_vintages: bool = False, base_url: str = BASE_URL) -> None:
        self._base = base_url.rstrip("/")
        self._all_vintages = bool(all_vintages)
        self._limiter = RateLimiter(1.5)

    def __repr__(self) -> str:
        return f"FredProvider(all_vintages={self._all_vintages})"

    # -- HTTP ---------------------------------------------------------------------------------

    def _get(self, path: str, params: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
        key = credential(KEY_ENV)
        if key is None:  # pragma: no cover - credential() raises when the key is missing
            raise AdapterError(f"set the environment variable {KEY_ENV}")
        query = {**params, "api_key": key, "file_type": "json"}
        try:
            raw = request(
                "GET", f"{self._base}{path}", params=query, limiter=self._limiter, timeout=60.0
            )
        except AdapterError as exc:
            raise AdapterError(str(exc).replace(key, "***")) from None
        try:
            payload = g.loads(raw)
        except AdapterError as exc:
            raise AdapterError(str(exc).replace(key, "***")) from None
        if not isinstance(payload, dict):
            raise AdapterError(f"unexpected FRED response for {path}")
        if "error_message" in payload:
            message = str(payload["error_message"]).replace(key, "***")
            raise AdapterError(f"FRED error for {path}: {message}")
        return payload, raw

    # -- search -------------------------------------------------------------------------------

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        text = query.strip()
        if not text:
            raise AdapterError("empty FRED search query")
        payload, _ = self._get(
            "/series/search",
            {
                "search_text": text,
                "limit": min(max(limit, 1), 1000),
                "order_by": "popularity",
                "sort_order": "desc",
            },
        )
        items = payload.get("seriess")
        if not isinstance(items, list):
            raise AdapterError("unexpected FRED search response")
        found: list[SeriesMeta] = []
        for item in items[: max(limit, 0)]:
            freq = _FREQUENCY.get(str(item.get("frequency_short") or ""))
            if freq is None:
                continue  # frequencies outside the canonical set cannot be fetched either
            found.append(self._meta(item, freq))
        return found

    @staticmethod
    def _meta(item: dict[str, Any], frequency: str) -> SeriesMeta:
        series = str(item["id"])
        notes = [f"FRED frequency: {item.get('frequency', frequency)}"]
        if item.get("units_short") and item.get("units_short") != item.get("units"):
            notes.append(f"units_short: {item['units_short']}")
        if item.get("seasonal_adjustment"):
            notes.append(f"seasonal adjustment: {item['seasonal_adjustment']}")
        return SeriesMeta(
            provider="fred",
            code=series,
            title=str(item.get("title") or series),
            frequency=frequency,
            unit=str(item.get("units") or ""),
            seasonal=_SEASONAL.get(str(item.get("seasonal_adjustment_short") or ""), ""),
            source_url=f"https://fred.stlouisfed.org/series/{series}",
            license=f"FRED terms: {TERMS_URL}; series owner's copyright may apply",
            notes=tuple(notes),
        )

    # -- fetch --------------------------------------------------------------------------------

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        series = code.strip()
        if not series or not all(c.isalnum() or c in "_-." for c in series):
            raise AdapterError(f"invalid FRED series id {code!r}")
        common.check_range(start, end)
        if vintage is not None and (vintage.tzinfo is None or vintage.utcoffset() is None):
            raise AdapterError("vintage must be timezone-aware")

        info_payload, info_raw = self._get("/series", {"series_id": series})
        items = info_payload.get("seriess")
        if not isinstance(items, list) or not items:
            raise AdapterError(f"FRED has no series {series!r}")
        item = items[0]
        frequency = _FREQUENCY.get(str(item.get("frequency_short") or ""))
        if frequency is None:
            raise AdapterError(
                f"FRED series {series} has unsupported frequency {item.get('frequency')!r}"
            )
        meta = self._meta(item, frequency)

        params: dict[str, Any] = {"series_id": series}
        if start is not None:
            params["observation_start"] = period_start(start).isoformat()
        if end is not None:
            params["observation_end"] = period_end(end).isoformat()
        stamped = vintage is not None or self._all_vintages
        if vintage is not None:
            # Values with realtime_start = D count as known at the end of D (UTC-5), so the last
            # fully known day at ``vintage`` is the day of (vintage - 23:59:59 EST).
            asof = (vintage.astimezone(EST) - timedelta(seconds=86399)).date()
            params["realtime_end"] = asof.isoformat()
            params["realtime_start"] = REALTIME_FIRST if self._all_vintages else asof.isoformat()
        elif self._all_vintages:
            params["realtime_start"] = REALTIME_FIRST
            params["realtime_end"] = REALTIME_LAST

        rows, bodies = self._observations(params)
        points: list[MacroPoint] = []
        for row in rows:
            value_text = row.get("value")
            if value_text in (".", None, ""):
                continue
            when = _day(row.get("date"), "date")
            period = _period(when, frequency)
            if not common.ends_in_range(period, start, end):
                continue
            value = g.dec(value_text, "value")
            if stamped:
                known = _day(row.get("realtime_start"), "realtime_start")
                points.append(
                    MacroPoint(period, value, _available_at(known), "vintage", known.isoformat())
                )
            else:
                points.append(MacroPoint(period, value))
        points.sort(key=lambda p: (p.period, p.available_at or datetime.min.replace(tzinfo=UTC)))
        warnings: list[str] = []
        if not points:
            warnings.append(f"no observations for {series} in the requested range")
        if not stamped:
            warnings.append("latest values only: no vintage dates, so available_at is estimated")
        return FetchResult(
            meta,
            tuple(points),
            common.citation(
                "fred",
                f"{self._base}/series/observations",
                {k: v for k, v in {**params, "start": start, "end": end}.items() if v is not None},
                [info_raw, *bodies],
            ),
            tuple(warnings),
        )

    def _observations(self, params: dict[str, Any]) -> tuple[list[dict[str, Any]], list[bytes]]:
        rows: list[dict[str, Any]] = []
        bodies: list[bytes] = []
        offset = 0
        while True:
            payload, raw = self._get(
                "/series/observations", {**params, "limit": PAGE, "offset": offset}
            )
            bodies.append(raw)
            page = payload.get("observations")
            if not isinstance(page, list):
                raise AdapterError("FRED response lacks 'observations'")
            rows.extend(page)
            offset += len(page)
            try:
                total = int(payload.get("count", offset))
            except (TypeError, ValueError):
                raise AdapterError("FRED response has a non-numeric 'count'") from None
            if not page or offset >= total:
                return rows, bodies
            if offset > MAX_ROWS:
                raise AdapterError(f"FRED series exceeds {MAX_ROWS} rows")


__all__ = ["FredProvider"]
