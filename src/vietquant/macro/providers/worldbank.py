"""World Bank Indicators API v2 (``api.worldbank.org/v2``): keyless annual (and some sub-annual)
country and aggregate indicators, with vintages from the WDI Database Archives.

Series codes
    ``"<AREA>.<INDICATOR>"`` with an optional ``"<source_id>/"`` prefix; WDI (source 2) is the
    default.  ``AREA`` is an ISO3 code or a World Bank aggregate (``VNM``, ``WLD``, ``EAS``);
    ``INDICATOR`` is the indicator id, which itself contains dots.  Examples:
    ``VNM.FP.CPI.TOTL.ZG`` (CPI inflation, annual %), ``2/WLD.NY.GDP.MKTP.CD``.

Search
    ``search("inflation")`` matches every word against indicator names and ids in WDI (the
    indicator list is downloaded once per instance and cached).  ``search("inflation @VNM")``
    returns codes for one area.  Without ``@AREA`` the codes use the world aggregate ``WLD`` as a
    placeholder: replace the prefix with any ISO3 code.  ``WorldBank(search_all_sources=True)``
    searches the whole catalogue (about 30 pages, slow) and returns ``"<source>/..."`` codes.

Units
    The indicator's ``unit`` field is almost always empty, so the unit is inferred from the
    trailing parenthesis of the indicator name (``"... (annual %)"`` gives ``"annual %"``) and the
    series meta says so in ``notes``.  Scale is never inferred: it stays 0.

Vintages
    The WDI Database Archives (source 57) hold every published edition (144 editions from 1989,
    one per ``YYYYMM`` version id) and can be queried per version.  ``fetch(code, vintage=t)``
    returns the latest edition whose publication month ended on or before ``t``.  The archive
    states only the month of an edition, so ``available_at`` is the last second of that month
    (conservative: the edition was public some time during it) with ``pit="vintage"`` and
    ``revision=<version id>``.  Without ``vintage`` the current WDI values are returned with no
    publication instant.

Licence: CC BY 4.0, https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets
"""

from __future__ import annotations

import calendar
import re
from dataclasses import replace
from datetime import date, datetime
from typing import Any

from vietquant.adapters import _global as g
from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_frequency
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

BASE_URL = "https://api.worldbank.org/v2"
TERMS_URL = "https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets"
DEFAULT_SOURCE = "2"  # World Development Indicators
ARCHIVE_SOURCE = "57"  # WDI Database Archives: one edition per YYYYMM version id
PER_PAGE = 1000
MAX_PAGES = 60  # 60,000 rows is far beyond any single series; fail rather than loop forever

_CODE = re.compile(
    r"^(?:(?P<source>\d{1,3})/)?(?P<area>[A-Za-z0-9]{2,3})\.(?P<indicator>[A-Za-z0-9][\w.\-]*)$"
)
_PERIOD = re.compile(r"^(?P<y>\d{4})(?:(?P<q>Q[1-4])|M(?P<m>\d\d)|(?P<s>S[12]))?$")
_VERSION = re.compile(r"^(\d{4})(0[1-9]|1[0-2])$")
_AREA_FILTER = re.compile(r"\s@([A-Za-z0-9]{2,3})\s*$")


def _canonical_period(raw: str) -> str:
    """``2020`` / ``2020Q1`` / ``2020M03`` / ``2020S1`` -> canonical period strings."""
    match = _PERIOD.match(raw)
    if match is None:
        raise AdapterError(f"unsupported World Bank period {raw!r}")
    year = match["y"]
    if match["q"]:
        return f"{year}-{match['q']}"
    if match["m"]:
        if not 1 <= int(match["m"]) <= 12:
            raise AdapterError(f"invalid World Bank period {raw!r}")
        return f"{year}-{match['m']}"
    if match["s"]:
        return f"{year}-{match['s']}"
    return year


def _inferred_unit(name: str) -> str:
    """Text of the last parenthesis of an indicator name, else empty."""
    match = re.search(r"\(([^()]*)\)\s*$", name)
    return match[1].strip() if match else ""


def _check(payload: Any) -> None:
    """Raise for the API's ``[{"message": [...]}]`` error shape."""
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        message = payload[0].get("message")
        if message:
            detail = "; ".join(
                str(m.get("value") or m.get("key")) for m in message if isinstance(m, dict)
            )
            raise AdapterError(f"World Bank API error: {detail}")


def _month_end(version: str) -> datetime:
    match = _VERSION.match(version)
    if match is None:
        raise AdapterError(f"unexpected WDI archive version id {version!r}")
    year, month = int(match[1]), int(match[2])
    return common.end_of_day(date(year, month, calendar.monthrange(year, month)[1]))


class WorldBank:
    """World Bank indicators, keyless."""

    info = MacroProviderInfo(
        name="worldbank",
        title="World Bank Indicators (WDI)",
        coverage="about 16,000 development indicators for 200+ countries and aggregates; "
        "mostly annual; WDI editions back to 1989 via the WDI Database Archives",
        areas=("WLD",),
        requires_key=False,
        free_tier="keyless; no stated rate limit (client sends at most 4 requests/s)",
        terms_url=TERMS_URL,
        docs_url="https://datahelpdesk.worldbank.org/knowledgebase/articles/889392",
        license="CC BY 4.0",
        vintages=True,
        verified="keyless search and fetch (CPI for VNM, CHN, JPN) and archive vintage, 2026-11-27",
        notes=(
            "code '<AREA>.<INDICATOR>' with optional '<source>/' prefix, e.g. VNM.FP.CPI.TOTL.ZG",
            "unit is inferred from the indicator name when the API's unit field is empty",
            "vintage= selects a WDI Database Archives edition (source 57); the archive states "
            "only the month, so available_at is that month's last second",
        ),
    )
    # Conservative [unverified]: the World Bank publishes no per-indicator release calendar;
    # WDI annual values for year t usually appear during t+1 and some indicators lag two years.
    publication_lag = {"A": 548, "S": 270, "Q": 150, "M": 90}

    def __init__(self, *, search_all_sources: bool = False, base_url: str = BASE_URL) -> None:
        self._base = base_url.rstrip("/")
        self._all_sources = search_all_sources
        self._limiter = RateLimiter(4.0)
        self._catalogue: list[dict[str, Any]] | None = None
        self._versions: list[str] | None = None

    # -- HTTP ---------------------------------------------------------------------------------

    def _get(self, path: str, params: dict[str, Any]) -> tuple[Any, bytes]:
        raw = request(
            "GET",
            f"{self._base}{path}",
            params={"format": "json", **params},
            limiter=self._limiter,
            timeout=60.0,
        )
        payload = g.loads(raw)
        _check(payload)
        return payload, raw

    def _pages(self, path: str, params: dict[str, Any]) -> tuple[list[Any], list[bytes]]:
        """Rows of every page of a list endpoint (``[header, rows]`` shape)."""
        rows: list[Any] = []
        bodies: list[bytes] = []
        page = 1
        while True:
            payload, raw = self._get(path, {**params, "per_page": PER_PAGE, "page": page})
            bodies.append(raw)
            if not (
                isinstance(payload, list) and len(payload) == 2 and isinstance(payload[0], dict)
            ):
                raise AdapterError(f"unexpected World Bank response shape for {path}")
            rows.extend(payload[1] or [])
            if page >= int(payload[0].get("pages") or 1):
                return rows, bodies
            page += 1
            if page > MAX_PAGES:
                raise AdapterError(f"World Bank {path} exceeds {MAX_PAGES} pages")

    # -- search -------------------------------------------------------------------------------

    def _indicators(self) -> list[dict[str, Any]]:
        if self._catalogue is None:
            params = {} if self._all_sources else {"source": DEFAULT_SOURCE}
            rows, _ = self._pages("/indicator", params)
            self._catalogue = [r for r in rows if isinstance(r, dict) and r.get("id")]
        return self._catalogue

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        """Indicators whose name or id contains every word of ``query``; ``"<words> @ISO3"``
        returns codes for that area (otherwise the placeholder area ``WLD``)."""
        text = query.strip()
        area = "WLD"
        match = _AREA_FILTER.search(f" {text}")
        if match:
            area = match[1].upper()
            text = text[: len(text) - len(match[0]) + 1].strip()
        words = text.lower().split()
        if not words:
            raise AdapterError("empty World Bank search query")
        scored: list[tuple[int, dict[str, Any]]] = []
        for item in self._indicators():
            name = str(item.get("name") or "").strip()
            ident = str(item["id"])
            hay = f"{name} {ident}".lower()
            if not all(w in hay for w in words):
                continue
            rank = (
                0
                if ident.lower() == text.lower()
                else 1
                if name.lower().startswith(words[0])
                else 2
            )
            scored.append((rank, item))
        scored.sort(key=lambda pair: (pair[0], len(str(pair[1].get("name") or ""))))
        return [self._meta(item, area) for _, item in scored[: max(limit, 0)]]

    def _meta(self, item: dict[str, Any], area: str) -> SeriesMeta:
        name = str(item.get("name") or item["id"]).strip()
        source = str((item.get("source") or {}).get("id") or DEFAULT_SOURCE)
        stated = str(item.get("unit") or "").strip()
        unit = stated or _inferred_unit(name)
        code = (
            f"{area}.{item['id']}" if source == DEFAULT_SOURCE else f"{source}/{area}.{item['id']}"
        )
        notes = [
            f"World Bank source {source}: {(item.get('source') or {}).get('value', '')}".strip()
        ]
        if item.get("sourceOrganization"):
            notes.append(f"original source: {item['sourceOrganization']}".strip())
        if not stated and unit:
            notes.append("unit inferred from the indicator name; the API's unit field is empty")
        return SeriesMeta(
            provider="worldbank",
            code=code,
            title=name,
            frequency="A",
            unit=unit,
            area=area,
            source_url=f"https://data.worldbank.org/indicator/{item['id']}",
            license="CC BY 4.0",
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
        match = _CODE.match(code.strip())
        if match is None:
            raise AdapterError(
                f"invalid World Bank code {code!r}; use '[<source>/]<AREA>.<INDICATOR>', "
                "for example VNM.FP.CPI.TOTL.ZG"
            )
        source = match["source"] or DEFAULT_SOURCE
        area = match["area"].upper()
        indicator = match["indicator"]
        common.check_range(start, end)
        if vintage is not None and (vintage.tzinfo is None or vintage.utcoffset() is None):
            raise AdapterError("vintage must be timezone-aware")
        meta_item, meta_raw = self._indicator_meta(indicator, source)
        meta = self._meta(meta_item, area)
        meta = replace(
            meta, code=f"{match['source'] + '/' if match['source'] else ''}{area}.{indicator}"
        )
        if source == ARCHIVE_SOURCE or vintage is not None:
            if source not in (DEFAULT_SOURCE, ARCHIVE_SOURCE):
                raise AdapterError("vintage= is only available for WDI (source 2) indicators")
            if vintage is None:
                raise AdapterError("source 57 (WDI Database Archives) needs vintage=")
            return self._fetch_archive(meta, area, indicator, start, end, vintage, meta_raw)
        return self._fetch_current(meta, area, indicator, source, start, end, meta_raw)

    def _indicator_meta(self, indicator: str, source: str) -> tuple[dict[str, Any], bytes]:
        lookup = DEFAULT_SOURCE if source == ARCHIVE_SOURCE else source
        params = {} if lookup == DEFAULT_SOURCE else {"source": lookup}
        payload, raw = self._get(f"/indicator/{indicator}", params)
        rows = payload[1] if isinstance(payload, list) and len(payload) == 2 else None
        if not rows or not isinstance(rows[0], dict):
            raise AdapterError(f"World Bank indicator {indicator!r} not found in source {lookup}")
        return rows[0], raw

    def _fetch_current(
        self,
        meta: SeriesMeta,
        area: str,
        indicator: str,
        source: str,
        start: str | None,
        end: str | None,
        meta_raw: bytes,
    ) -> FetchResult:
        params: dict[str, Any] = {} if source == DEFAULT_SOURCE else {"source": source}
        rows, bodies = self._pages(f"/country/{area}/indicator/{indicator}", params)
        points: dict[str, MacroPoint] = {}
        for row in rows:
            if not isinstance(row, dict) or row.get("value") is None:
                continue
            period = _canonical_period(str(row.get("date")))
            if common.ends_in_range(period, start, end):
                points[period] = MacroPoint(period, g.dec(row["value"], "value"))
        ordered = tuple(points[p] for p in sorted(points))
        warnings = () if ordered else (f"no observations for {meta.code} in the requested range",)
        meta = _with_frequency(meta, ordered)
        return FetchResult(
            meta,
            ordered,
            common.citation(
                "worldbank",
                f"{self._base}/country/{area}/indicator/{indicator}",
                {"source": source, "start": start, "end": end},
                [meta_raw, *bodies],
            ),
            warnings,
        )

    def _archive_versions(self) -> list[str]:
        if self._versions is None:
            rows: list[str] = []
            page = 1
            while True:
                payload, _ = self._get(
                    f"/sources/{ARCHIVE_SOURCE}/version", {"per_page": 200, "page": page}
                )
                try:
                    concept = payload["source"][0]["concept"][0]
                    rows += [str(v["id"]) for v in concept["variable"]]
                    pages = int(payload.get("pages") or 1)
                except (KeyError, IndexError, TypeError, ValueError):
                    raise AdapterError("unexpected WDI archive version listing") from None
                if page >= pages:
                    break
                page += 1
            self._versions = sorted(v for v in rows if _VERSION.match(v))
            if not self._versions:
                raise AdapterError("the WDI archive lists no editions")
        return self._versions

    def _fetch_archive(
        self,
        meta: SeriesMeta,
        area: str,
        indicator: str,
        start: str | None,
        end: str | None,
        vintage: datetime,
        meta_raw: bytes,
    ) -> FetchResult:
        chosen = None
        for version in self._archive_versions():
            if _month_end(version) <= vintage:
                chosen = version
        if chosen is None:
            raise AdapterError(f"no WDI archive edition was complete by {vintage.isoformat()}")
        path = (
            f"/sources/{ARCHIVE_SOURCE}/country/{area}/series/{indicator}/time/all/version/{chosen}"
        )
        rows, bodies = self._pages_source(path)
        available = _month_end(chosen)
        points: dict[str, MacroPoint] = {}
        for row in rows:
            variables = {v.get("concept"): v.get("id") for v in row.get("variable", [])}
            if row.get("value") is None:
                continue
            time_id = str(variables.get("Time") or "")
            if not time_id.startswith("YR"):
                raise AdapterError(f"unexpected WDI archive time id {time_id!r}")
            period = time_id[2:]
            if common.ends_in_range(period, start, end):
                points[period] = MacroPoint(
                    period, g.dec(row["value"], "value"), available, "vintage", chosen
                )
        ordered = tuple(points[p] for p in sorted(points))
        warnings = [
            f"WDI archive edition {chosen}; publication month known, day not: available_at is "
            "the last second of that month"
        ]
        if not ordered:
            warnings.append(f"edition {chosen} holds no observations for {meta.code}")
        return FetchResult(
            _with_frequency(meta, ordered),
            ordered,
            common.citation(
                "worldbank",
                f"{self._base}{path}",
                {"version": chosen, "start": start, "end": end},
                [meta_raw, *bodies],
            ),
            tuple(warnings),
        )

    def _pages_source(self, path: str) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Rows of an archive (``source.data``) endpoint across pages."""
        rows: list[dict[str, Any]] = []
        bodies: list[bytes] = []
        page = 1
        while True:
            payload, raw = self._get(path, {"per_page": PER_PAGE, "page": page})
            bodies.append(raw)
            try:
                rows.extend(payload["source"]["data"])
                pages = int(payload.get("pages") or 1)
            except (KeyError, TypeError, ValueError):
                raise AdapterError(f"unexpected World Bank archive response for {path}") from None
            if page >= pages:
                return rows, bodies
            page += 1
            if page > MAX_PAGES:
                raise AdapterError(f"World Bank {path} exceeds {MAX_PAGES} pages")


def _with_frequency(meta: SeriesMeta, points: tuple[MacroPoint, ...]) -> SeriesMeta:
    """``meta`` with the frequency of the observations (the catalogue has no frequency field)."""
    if not points:
        return meta
    kind = period_frequency(points[0].period)
    return meta if kind == meta.frequency else replace(meta, frequency=kind)


__all__ = ["WorldBank"]
