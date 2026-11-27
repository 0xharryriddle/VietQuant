"""Cboe index daily history CSVs: VIX and the other volatility and skew indices, keyless.

``https://cdn.cboe.com/api/global/us_indices/daily_prices/<INDEX>_History.csv`` (redirects to
``cdn-api.cboe.com``) is the file behind the download links of
https://www.cboe.com/tradable_products/vix/vix_historical_data/ .  Header ``DATE,OPEN,HIGH,LOW,
CLOSE`` for the VIX family, ``DATE,<INDEX>`` for ``VVIX``, ``SKEW``, ``OVX`` and ``GVZ``; dates
are ``MM/DD/YYYY`` trading days; the whole history comes in one file (about 0.5 MB for the VIX).

Series code ``<INDEX>[:<field>]``: ``INDEX`` is ``VIX``, ``VIX9D``, ``VIX1D``, ``VIX3M``,
``VIX6M``, ``VVIX``, ``SKEW``, ``VXN``, ``RVX``, ``VXEEM``, ``OVX`` or ``GVZ``; ``field`` is
``close`` (default), ``open``, ``high`` or ``low`` where the file has them.  Index levels are
exact decimals as printed (six decimals); the unit is index points.

Terms and redistribution.  Cboe owns the content: "All content and images used on this website
are owned by Cboe Exchange, Inc. (Cboe) or its affiliates. Unauthorized use is prohibited."
(https://www.cboe.com/copyright/) and "In order to use any Cboe logo, data, photo/image or other
content contained in Cboe websites (collectively "Cboe Content"), you must receive approval in
advance from Cboe." (https://www.cboe.com/use-of-content/); the Terms and Conditions for Use of
Cboe Websites are at https://www.cboe.com/terms/ (last updated 2022-11-16).  These pages were
read from search-engine excerpts on 2026-11-27 because cboe.com itself did not answer from the
development network, so the full terms are [unverified].  Treat the files as for personal and
internal research use only: **do not republish or redistribute the data without Cboe's written
approval**.  This client ships no data.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from datetime import date, datetime
from typing import ClassVar

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["CboeProvider"]

_NAME = "cboe"
_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{index}_History.csv"
_LIMITER = RateLimiter(0.5)
_MAX_BYTES = 20 * 1024 * 1024
_PAGE = "https://www.cboe.com/tradable_products/vix/vix_historical_data/"
_TERMS = "https://www.cboe.com/use-of-content/"
_LICENSE = (
    "Cboe Content: owned by Cboe; use requires advance approval from Cboe "
    "(cboe.com/use-of-content); no redistribution without written approval [unverified: full "
    "terms not readable]"
)
_REDISTRIBUTION = (
    "Redistribution restricted: Cboe states that using its data or other content requires advance "
    "approval (https://www.cboe.com/use-of-content/); keep the data for internal research and "
    "do not republish it."
)
_FIELDS = {"open": "OPEN", "high": "HIGH", "low": "LOW", "close": "CLOSE"}
_INDICES: dict[str, tuple[str, bool]] = {
    # index -> (title, has OHLC columns); files probed 2026-11-27.
    "VIX": ("Cboe Volatility Index (VIX)", True),
    "VIX9D": ("Cboe 9-Day Volatility Index (VIX9D)", True),
    "VIX1D": ("Cboe 1-Day Volatility Index (VIX1D)", True),
    "VIX3M": ("Cboe 3-Month Volatility Index (VIX3M)", True),
    "VIX6M": ("Cboe 6-Month Volatility Index (VIX6M)", True),
    "VVIX": ("Cboe VIX of VIX Index (VVIX)", False),
    "SKEW": ("Cboe SKEW Index", False),
    "VXN": ("Cboe NASDAQ-100 Volatility Index (VXN)", True),
    "RVX": ("Cboe Russell 2000 Volatility Index (RVX)", True),
    "VXEEM": ("Cboe Emerging Markets ETF Volatility Index (VXEEM)", True),
    "OVX": ("Cboe Crude Oil ETF Volatility Index (OVX)", False),
    "GVZ": ("Cboe Gold ETF Volatility Index (GVZ)", False),
}


def _code(index: str, field: str) -> str:
    return index if field == "close" else f"{index}:{field}"


def _meta(index: str, field: str) -> SeriesMeta:
    title, _ = _INDICES[index]
    suffix = "" if field == "close" else f", daily {field}"
    return SeriesMeta(
        provider=_NAME,
        code=_code(index, field),
        title=f"{title}{suffix}" if suffix else f"{title}, daily close",
        frequency="D",
        unit="index points",
        area="USA",
        concept="",
        source_url=_PAGE,
        license=_LICENSE,
        notes=(_REDISTRIBUTION, "Trading days; no point-in-time stamp (end-of-day, estimated)."),
    )


_CURATED: tuple[SeriesMeta, ...] = tuple(
    _meta(index, field)
    for index, (_title, ohlc) in _INDICES.items()
    for field in (("close", "open", "high", "low") if ohlc else ("close",))
)
_BY_CODE = {m.code: m for m in _CURATED}


def _parse_code(code: str) -> tuple[str, str]:
    index, _, field = code.strip().partition(":")
    index = index.upper()
    field = field.lower() or "close"
    if index not in _INDICES:
        raise AdapterError(f"{_NAME}: unknown index {index!r}; known: {', '.join(_INDICES)}")
    if field not in _FIELDS or (field != "close" and not _INDICES[index][1]):
        allowed = list(_FIELDS) if _INDICES[index][1] else ["close"]
        raise AdapterError(f"{_NAME}: {index} has no field {field!r}; known: {allowed}")
    return index, field


def _parse_csv(body: bytes, index: str, field: str) -> list[MacroPoint]:
    what = f"{_NAME}: {index}"
    common.check_size(body, what, _MAX_BYTES)
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise AdapterError(f"{what}: response is not UTF-8 text") from None
    reader = csv.reader(io.StringIO(text))
    header = [h.strip().upper() for h in next(reader, [])]
    column = _FIELDS[field] if _INDICES[index][1] else index
    if len(header) < 2 or header[0] != "DATE" or column not in header:
        raise AdapterError(f"{what}: unexpected header {header!r}, wanted DATE and {column}")
    at = header.index(column)
    points: dict[str, MacroPoint] = {}
    for row in reader:
        if len(row) <= at:
            continue
        try:
            month, day, year = row[0].strip().split("/")
            period = date(int(year), int(month), int(day)).isoformat()
        except ValueError:
            continue
        value = common.finite_decimal(row[at])
        if value is not None:
            points[period] = MacroPoint(period, value)
    if not points:
        raise AdapterError(f"{what}: no observations in the file")
    return sorted(points.values(), key=lambda p: p.period)


class CboeProvider:
    """Cboe volatility and skew index history; no key.  Redistribution needs Cboe's approval."""

    info = MacroProviderInfo(
        name=_NAME,
        title="Cboe index history (VIX family, SKEW)",
        coverage="VIX, VIX9D, VIX1D, VIX3M, VIX6M, VVIX, SKEW, VXN, RVX, VXEEM, OVX, GVZ",
        areas=("USA",),
        requires_key=False,
        free_tier="keyless public CDN files; no published rate limit; one request per 2 s",
        terms_url=_TERMS,
        docs_url=_PAGE,
        license=_LICENSE,
        env=(),
        vintages=False,
        verified=(
            "keyless fetch, 2026-11-27 (VIX, VIX9D high, VIX3M, VVIX, SKEW; 18 points in "
            "November 2026)"
        ),
        notes=(
            "Code: '<INDEX>[:open|high|low|close]'; VVIX, SKEW, OVX and GVZ have one column.",
            _REDISTRIBUTION,
            "cboe.com did not answer from the development network, so the terms were read from "
            "search excerpts only [unverified].",
        ),
    )

    #: [unverified] conservative: the end-of-day files are updated after the close of the same
    #: trading day, observed with the last row dated 2026-11-25 on 2026-11-27 (a US holiday).
    publication_lag: ClassVar[Mapping[str, int]] = {"D": 2}
    #: [unverified] polite: end-of-day file, the CDN states no limit.
    min_interval_s: ClassVar[float] = 600.0

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        return common.match_curated(query, _CURATED, limit)

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage(_NAME, vintage)
        index, field = _parse_code(code)
        lo, hi = common.bounds(start, end)
        raw = request(
            "GET",
            _URL.format(index=index),
            headers={"Accept": "text/csv"},
            limiter=_LIMITER,
        )
        points = common.points_in_bounds(_parse_csv(raw, index, field), lo, hi)
        warnings = [] if points else ["no observations in the requested window"]
        return FetchResult(
            _BY_CODE.get(_code(index, field)) or _meta(index, field),
            points,
            common.citation(
                _NAME, f"/api/global/us_indices/daily_prices/{index}_History.csv", {}, [raw]
            ),
            tuple(warnings),
        )
