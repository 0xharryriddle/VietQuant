"""Sveriges Riksbank SWEA API (``https://api.riksbank.se/swea/v1``), keyless.

Endpoints used (API portal: https://developer.api.riksbank.se/):

* ``/Series``: every series with id, description, group, first and last observation date,
  ``seriesClosed`` (read once per provider instance; 117 series on 2026-11-27).
* ``/Observations/<series>/<from>[/<to>]``: ``[{"date": "2026-11-26", "value": 10.20729}]``;
  numbers are read as exact ``Decimal`` from their JSON text.  An unknown series or a window
  without observations answers ``204`` with an empty body.

Series code: the Riksbank series id: ``SEKUSDPMI`` (SEK per 1 USD, daily fixing derived from the
ECB reference rate), ``SECBREPOEFF`` (policy rate), ``SEGVB10YC`` (10-year government bond
yield), ``SETB3MBENCH`` (3-month treasury bill).

Units (``/Series`` carries none): group 130 (``SEK...PMI`` currencies) is SEK per one unit of
the foreign currency from 27 November 2023, "previously ... per 100 units for certain
currencies" (FAQ below), so earlier values of some currencies are not comparable; groups 12 and
151 are index series; group 138 is SEK per SDR; the interest-rate groups (2, 3, 5-10, 97-100)
are percent; the forward-premium group (155) gets no unit.

Rate limit (FAQ, read 2026-11-27): anonymous callers may make 5 calls per minute and at most
1,000 per day from one IP address; a personal key (not used here) allows 200 per minute and
30,000 per week.  This client therefore spaces calls 12.5 s apart, and a fetch costs two calls
the first time (series list, then observations).  ``min_interval_s`` is 120 so that a watch loop
polling one series stays below 1,000 calls a day (720; one a minute would be 1,440).

Vintages: none; ``vintage=`` is refused.

Terms (FAQ): free to use and adapt, commercial use allowed, no authentication; state "Source:
Sveriges Riksbank" for unprocessed statistics; exchange rates are indicative only.
https://www.riksbank.se/en-gb/statistics/interest-rates-and-exchange-rates/retrieving-interest-rates-and-exchange-rates-via-api/faq--the-api-for-interest-rates-and-exchange-rates
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from typing import Any, ClassVar

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["RiksbankProvider"]

_BASE = "https://api.riksbank.se/swea/v1"
_DOCS = "https://developer.api.riksbank.se/"
_FAQ = (
    "https://www.riksbank.se/en-gb/statistics/interest-rates-and-exchange-rates/"
    "retrieving-interest-rates-and-exchange-rates-via-api/"
    "faq--the-api-for-interest-rates-and-exchange-rates"
)
_LICENSE = (
    "Free to use and adapt, commercial use allowed; state 'Source: Sveriges Riksbank' for "
    "unprocessed statistics (Riksbank API FAQ)"
)
# 5 calls per minute and 1,000 per day per IP address without a key (FAQ above): 12.5 s apart.
_LIMITER = RateLimiter(1 / 12.5)
_ID = re.compile(r"^[A-Za-z0-9]{2,40}$")
_INDEX_GROUPS = {12, 151}
_RATE_GROUPS = {2, 3, 5, 6, 7, 8, 9, 10, 97, 98, 99, 100}
_EARLIEST = "1900-01-01"


def _unit(group: int) -> str:
    if group == 130:
        return "SEK per foreign currency unit"
    if group == 138:
        return "SEK per SDR"
    if group in _INDEX_GROUPS:
        return "Index"
    if group in _RATE_GROUPS:
        return "Percent"
    return ""


class RiksbankProvider:
    """Riksbank SWEA; no key."""

    info = MacroProviderInfo(
        name="riksbank",
        title="Sveriges Riksbank interest rates and exchange rates (SWEA)",
        coverage="Swedish policy rate, treasury bills, government bond yields, SEK exchange rates",
        areas=("SWE",),
        requires_key=False,
        free_tier="keyless; 5 calls/min and 1,000/day per IP (200/min with a free portal key)",
        terms_url=_FAQ,
        docs_url=_DOCS,
        license=_LICENSE,
        env=(),
        vintages=False,
        verified="keyless search and fetch, 2026-11-27 (SEKUSDPMI, SECBREPOEFF, SEGVB10YC)",
        notes=(
            "code = Riksbank series id (SEKUSDPMI, SECBREPOEFF, SEGVB10YC)",
            "anonymous limit 5 calls/min: calls are 12.5 s apart; first fetch = series list + data",
            "units are inferred from the series group (the API publishes none); see module doc",
            "exchange rates are indicative only; cite 'Source: Sveriges Riksbank'",
        ),
    )

    #: Fixings are published daily at 16:15 (group 130 description in the API, read 2026-11-27),
    #: so a day's value is public that day; lags of other frequencies are [unverified]
    #: conservative.
    publication_lag: ClassVar[Mapping[str, int]] = {"D": 1, "W": 8, "M": 45, "Q": 100, "A": 400}
    #: Anonymous limit 1,000 calls per day (FAQ): one poll a second minute is 720 calls a day
    #: for one series (the series list is fetched once).  Poll fewer series or register a key
    #: for more.  [unverified] polite floor derived from that limit.
    min_interval_s: ClassVar[float] = 120.0

    def __init__(self, *, limiter: RateLimiter | None = None) -> None:
        self._limiter = limiter or _LIMITER
        self._series: dict[str, dict[str, Any]] | None = None

    def __repr__(self) -> str:
        return "RiksbankProvider()"

    def _get(self, path: str, what: str) -> bytes:
        raw = request(
            "GET",
            f"{_BASE}{path}",
            headers={"Accept": "application/json"},
            timeout=30.0,
            limiter=self._limiter,
        )
        common.check_size(raw, what)
        return raw

    def _listing(self) -> dict[str, dict[str, Any]]:
        if self._series is None:
            data = common.load_json(self._get("/Series", "riksbank series"), "riksbank series")
            if not isinstance(data, list):
                raise AdapterError("riksbank series: unexpected JSON shape")
            self._series = {
                str(item["seriesId"]): item
                for item in data
                if isinstance(item, dict) and item.get("seriesId")
            }
        return self._series

    @staticmethod
    def _meta(
        code: str, item: Mapping[str, Any], frequency: str, extra: tuple[str, ...] = ()
    ) -> SeriesMeta:
        group = item.get("groupId")
        title = str(item.get("midDescription") or item.get("shortDescription") or code)
        notes = list(extra)
        if item.get("seriesClosed"):
            notes.append("series is closed (no new observations)")
        if item.get("longDescription"):
            notes.append(str(item["longDescription"]).strip())
        return SeriesMeta(
            provider="riksbank",
            code=code,
            title=title,
            frequency=frequency,
            unit=_unit(group) if isinstance(group, int) else "",
            area="SWE",
            source_url=f"{_BASE}/Observations/Latest/{code}",
            license=_LICENSE,
            notes=tuple(notes),
        )

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        words = common.query_words(query)
        if not words or limit < 1:
            return []
        needle = query.strip().lower()
        hits: list[tuple[tuple[bool, bool, bool, int, str], str, dict[str, Any]]] = []
        for code, item in self._listing().items():
            text = (
                f"{code} {item.get('shortDescription', '')} {item.get('midDescription', '')} "
                f"{item.get('longDescription', '')}"
            )
            if not common.matches(text, words):
                continue
            hits.append(
                (
                    (
                        code.lower() != needle,
                        not code.lower().startswith(needle),
                        bool(item.get("seriesClosed")),
                        len(str(item.get("shortDescription", ""))),
                        code,
                    ),
                    code,
                    item,
                )
            )
        hits.sort(key=lambda entry: entry[0])
        return [
            self._meta(code, item, "D", ("frequency: daily observations assumed at listing level",))
            for _, code, item in hits[:limit]
        ]

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage("riksbank", vintage)
        if not _ID.match(code):
            raise AdapterError(f"riksbank: invalid series id {code!r}")
        item = self._listing().get(code)
        if item is None:
            raise AdapterError(f"riksbank: unknown series {code!r}; search() lists the ids")
        lo, hi = common.bounds(start, end)
        first = str(item.get("observationMinDate") or _EARLIEST)
        path = f"/Observations/{code}/{lo.isoformat() if lo else first}"
        if hi is not None:
            path += f"/{hi.isoformat()}"
        raw = self._get(path, f"riksbank {code}")
        rows = common.load_json(raw, f"riksbank {code}", decimal_floats=True) if raw.strip() else []
        if not isinstance(rows, list):
            raise AdapterError(f"riksbank {code}: unexpected JSON shape")
        days: dict[date, Decimal] = {}
        dropped = 0
        for row in rows:
            if not isinstance(row, dict):
                raise AdapterError(f"riksbank {code}: unexpected observation shape")
            value = common.parse_decimal(row.get("value"))
            if value is None:
                dropped += 1
                continue
            try:
                days[date.fromisoformat(str(row.get("date")))] = value
            except ValueError:
                raise AdapterError(
                    f"riksbank {code}: bad date {str(row.get('date'))[:20]!r}"
                ) from None
        warnings: list[str] = []
        if dropped:
            warnings.append(f"dropped {dropped} missing observations")
        frequency = common.infer_frequency(sorted(days)) or "D"
        if len(days) < 3:
            warnings.append("frequency assumed daily: too few observations")
        points = common.points_in_bounds(
            (MacroPoint(common.period_of(day, frequency), v) for day, v in days.items()),
            lo,
            hi,
        )
        if not points:
            warnings.append("no observations in the requested range")
        params = {"from": lo.isoformat() if lo else first, **({"to": hi.isoformat()} if hi else {})}
        citation = common.citation("riksbank", f"/swea/v1/Observations/{code}", params, [raw])
        return FetchResult(self._meta(code, item, frequency), points, citation, tuple(warnings))
