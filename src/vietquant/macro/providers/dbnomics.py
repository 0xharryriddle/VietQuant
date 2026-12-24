"""DBnomics (``api.db.nomics.world/v22``): keyless access to a hundred statistical providers,
among them China's NBS and SAFE, Japan's BOJ, STATJP and METI, Indonesia's BI, India's MOSPI,
ROSSTAT, TCMB, SARB, INEGI, BCB, RBA and the IMF.

Series codes
    ``"<PROVIDER>/<DATASET>/<SERIES>"`` exactly as DBnomics names them, for example
    ``IMF/WEO:2025-04/VNM.NGDP_RPCH.pcent_change`` or ``NBS/A_A090301/A09030101``.  The dataset
    code may itself contain ``:``; the series code may contain ``.`` and ``-``.

Search
    * ``search("china consumer price")`` searches datasets (``/v22/search``) and expands the best
      ``expand`` (default 3) datasets into concrete series codes with a series search inside the
      dataset.  ``DBnomics(expand=0)`` returns dataset-level entries (``"<P>/<D>"``) instead.
    * ``search("NBS/A_A090301 food")`` searches series inside one dataset (``/v22/series/<P>/<D>``)
      and returns concrete series codes; the words after the dataset are optional.

Periods
    ``2025``, ``2025-S1``, ``2025-Q1``, ``2025-03`` and ``2025-03-14`` map to themselves; a weekly
    ``2025-W07`` maps to the last day (Sunday) of that ISO week; bimonthly ``2025-B1`` raises
    ``AdapterError`` because the canonical period set has no bimonthly period.

Metadata
    Unit, seasonal adjustment and area come from the series' dimensions and the dataset's
    dimension labels when it has them (``unit``, ``ref_area``, ...); when a dataset has no area
    dimension the provider's country is used (``NBS`` is CHN).  The upstream DBnomics provider
    code and dataset name are in ``SeriesMeta.notes``.  ``license`` carries the provider's terms
    URL, because DBnomics itself only republishes and each upstream provider sets the terms.

IMF WEO vintages
    DBnomics holds one dataset per WEO edition (``IMF/WEO:2024-10`` and ``IMF/WEOAGG:2024-10``).
    Fetch ``IMF/WEO/<series>`` (no edition) with ``vintage=t`` to get the latest edition published
    on or before ``t``; without ``vintage`` the newest edition on DBnomics is used.  An explicit
    ``IMF/WEO:2024-10/<series>`` fixes the edition.  Every point carries ``pit="vintage"``,
    ``available_at`` = the edition's publication date (end of that day, UTC) and
    ``revision="WEO-2024-10"``.  Editions not on the IMF's publications page
    (https://www.imf.org/en/publications/weo) use the last day of the edition month
    (conservative, flagged in the warnings).  DBnomics may lag the IMF by several editions.
    ``vintage`` for any other dataset raises ``AdapterError``: DBnomics keeps no history.

DBnomics is an aggregator: ``available_at`` is empty for every non-WEO point, so the store
estimates it from the period end and the publication lag.
"""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from vietquant.adapters import _global as g
from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_frequency
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

BASE_URL = "https://api.db.nomics.world/v22"
DOCS_URL = "https://api.db.nomics.world/v22/apidocs"

_CODE = re.compile(r"^([A-Za-z0-9_\-]+)/([^/\s]+)/(\S+)$")
_DATASET_QUERY = re.compile(r"^([A-Za-z0-9_\-]+)/([^/\s]+)(?:\s+(.*))?$")
_WEO = re.compile(r"^(WEO|WEOAGG)(?::(\d{4}-(?:04|10)))?$")
_EDITION = re.compile(r"^(WEO|WEOAGG):(\d{4}-\d{2})$")
_PERIOD_ISO_WEEK = re.compile(r"^(\d{4})-W(\d\d)$")

#: Publication dates of WEO editions as printed on https://www.imf.org/en/publications/weo
#: (the "Published" line of each issue, read 2026-11-27).  Editions absent from this table
#: use the last day of the edition month, a conservative [unverified] bound.
_WEO_RELEASED: dict[str, date] = {
    "2020-04": date(2020, 4, 14),
    "2021-04": date(2021, 4, 6),
    "2022-10": date(2022, 10, 11),
    "2023-04": date(2023, 4, 11),
    "2023-10": date(2023, 10, 10),
    "2024-04": date(2024, 4, 16),
    "2024-10": date(2024, 10, 22),
    "2025-04": date(2025, 4, 22),
    "2025-10": date(2025, 10, 14),
    "2026-04": date(2026, 4, 14),
}

_FREQUENCY = {
    "annual": "A",
    "bi-annual": "S",  # half-yearly, e.g. Eurostat/nrg_pc_205 (live, 2026-12-23)
    "semi-annual": "S",
    "semester": "S",
    "quarterly": "Q",
    "monthly": "M",
    "weekly": "W",
    "daily": "D",
}
_FREQ_LETTER = {"A": "A", "S": "S", "H": "S", "Q": "Q", "M": "M", "W": "W", "D": "D"}

#: Provider -> ISO3 for datasets without an area dimension.
_PROVIDER_AREA = {
    "NBS": "CHN",
    "SAFE": "CHN",
    "BOJ": "JPN",
    "STATJP": "JPN",
    "METI": "JPN",
    "BI": "IDN",
    "MOSPI": "IND",
    "ROSSTAT": "RUS",
    "TCMB": "TUR",
    "SARB": "ZAF",
    "INEGI": "MEX",
    "BCB": "BRA",
    "RBA": "AUS",
}
_UNIT_KEYS = ("unit", "unit_measure", "units", "unit_of_measure")
_AREA_KEYS = ("ref_area", "country", "geo", "area", "weo-country", "reporter", "location")
_FREQ_KEYS = ("freq", "frequency")
_SCALE_KEYS = ("unit_mult", "unit_multiplier", "scale")


def _canonical_period(raw: str) -> tuple[str, bool]:
    """``(canonical period, was_weekly)`` for a DBnomics period string."""
    text = str(raw)
    week = _PERIOD_ISO_WEEK.match(text)
    if week:
        try:
            return date.fromisocalendar(int(week[1]), int(week[2]), 7).isoformat(), True
        except ValueError:
            raise AdapterError(f"invalid ISO week {text!r}") from None
    if re.match(r"^\d{4}-B\d$", text):
        raise AdapterError(
            f"bimonthly period {text!r} has no canonical form; this series is not supported"
        )
    try:
        period_frequency(text)
    except ValueError:
        raise AdapterError(f"unsupported DBnomics period {text!r}") from None
    return text, False


def _number(value: Any) -> Decimal | None:
    """Exact ``Decimal`` for a numeric observation; ``None`` for NA or empty."""
    if value is None or value == "NA" or value == "" or value == "NaN":
        return None
    if isinstance(value, bool):
        raise AdapterError(f"observation is not a number: {value!r}")
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation:
        raise AdapterError(f"observation is not a number: {value!r}") from None
    if not number.is_finite():
        return None
    return number


def _weo_release(edition: str) -> tuple[datetime, bool]:
    """``(available_at, from_imf_page)`` for ``YYYY-MM``."""
    released = _WEO_RELEASED.get(edition)
    if released is not None:
        return common.end_of_day(released), True
    year, month = int(edition[:4]), int(edition[5:])
    nxt = date(year + (month == 12), month % 12 + 1, 1)
    return common.end_of_day(date.fromordinal(nxt.toordinal() - 1)), False


def _label(dataset: dict[str, Any], key: str, code: str) -> str:
    labels = (dataset.get("dimensions_values_labels") or {}).get(key) or {}
    value = labels.get(code, code)
    if isinstance(value, list):  # DBnomics sometimes serialises labels as [code, label] pairs
        return str(value[-1])
    return str(value)


def _dimension(dims: dict[str, Any], keys: tuple[str, ...]) -> tuple[str, str] | None:
    for key, value in dims.items():
        if key.lower() in keys:
            return key, str(value)
    return None


def _seasonal(dataset: dict[str, Any], dims: dict[str, Any]) -> str:
    for key, value in dims.items():
        lowered = key.lower()
        if "adjust" in lowered or "seasonal" in lowered:
            text = f"{value} {_label(dataset, key, str(value))}".lower()
            if re.search(r"not seasonally|non[- ]?seasonally|unadjusted|\bnsa\b", text):
                return "NSA"
            if re.search(r"seasonally adjusted|\bsa\b|calendar and seasonally", text):
                return "SA"
    return ""


class DBnomics:
    """DBnomics series, keyless."""

    info = MacroProviderInfo(
        name="dbnomics",
        title="DBnomics",
        coverage="about 100 national and international statistical providers (NBS, SAFE, BOJ, "
        "STATJP, METI, BI, MOSPI, ROSSTAT, TCMB, SARB, INEGI, BCB, RBA, IMF, ...); IMF WEO "
        "editions as separate datasets",
        areas=("WLD",),
        requires_key=False,
        free_tier="keyless; no stated rate limit (client sends at most 2 requests/s); "
        "responses can take 5-20 s",
        terms_url="https://db.nomics.world/about",
        docs_url=DOCS_URL,
        license="per upstream provider (terms URL in each series' license field)",
        vintages=True,
        verified="keyless search and fetch (NBS monthly, BOJ CGPI, IMF WEO vintages), 2026-11-27",
        notes=(
            "code '<PROVIDER>/<DATASET>/<SERIES>'",
            "vintage= works for IMF WEO editions only; other points carry no publication instant",
            "bimonthly periods are not supported",
            "search() expands the best datasets into series; DBnomics(expand=0) lists datasets",
        ),
    )
    # Conservative [unverified]: DBnomics only mirrors upstream providers, whose own release
    # calendars differ; these bounds apply when a point carries no available_at.
    publication_lag = {"A": 400, "S": 270, "Q": 120, "M": 60, "W": 21, "D": 7}

    def __init__(self, *, expand: int = 3, base_url: str = BASE_URL) -> None:
        if expand < 0:
            raise ValueError("expand must be >= 0")
        self._base = base_url.rstrip("/")
        self._expand = expand
        self._limiter = RateLimiter(2.0)
        self._editions: dict[str, list[str]] = {}

    # -- HTTP ---------------------------------------------------------------------------------

    def _get(self, path: str, params: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
        raw = request(
            "GET", f"{self._base}{path}", params=params, limiter=self._limiter, timeout=90.0
        )
        payload = g.loads(raw)
        if not isinstance(payload, dict):
            raise AdapterError(f"unexpected DBnomics response for {path}")
        if payload.get("message"):
            raise AdapterError(f"DBnomics error for {path}: {payload['message']}")
        return payload, raw

    # -- search -------------------------------------------------------------------------------

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        text = query.strip()
        if not text:
            raise AdapterError("empty DBnomics search query")
        limit = max(limit, 0)
        scoped = _DATASET_QUERY.match(text)
        if scoped:
            return self._series_in_dataset(scoped[1], scoped[2], scoped[3] or "", limit)
        payload, _ = self._get("/search", {"q": text, "limit": min(max(limit, 1), 100)})
        try:
            datasets = payload["results"]["docs"]
        except (KeyError, TypeError):
            raise AdapterError("unexpected DBnomics search response") from None
        found: list[SeriesMeta] = []
        for position, doc in enumerate(datasets):
            if len(found) >= limit:
                break
            provider, dataset = doc["provider_code"], doc["code"]
            if position < self._expand:
                found.extend(
                    self._series_in_dataset(provider, dataset, text, limit - len(found))
                    or self._series_in_dataset(provider, dataset, "", min(5, limit - len(found)))
                )
            else:
                found.append(self._dataset_entry(doc))
        return found[:limit]

    def _dataset_entry(self, doc: dict[str, Any]) -> SeriesMeta:
        provider, dataset = doc["provider_code"], doc["code"]
        return SeriesMeta(
            provider="dbnomics",
            code=f"{provider}/{dataset}",
            title=str(doc.get("name") or dataset),
            frequency="A",
            area=_PROVIDER_AREA.get(provider, ""),
            source_url=f"https://db.nomics.world/{provider}/{dataset}",
            notes=(
                f"DBnomics dataset (provider_code {provider}), not a series: search "
                f"'{provider}/{dataset} <words>' for series codes",
                f"{doc.get('nb_series', '?')} series; frequency unknown",
            ),
        )

    def _series_in_dataset(
        self, provider: str, dataset: str, words: str, limit: int
    ) -> list[SeriesMeta]:
        if limit <= 0:
            return []
        params: dict[str, Any] = {"observations": 0, "limit": min(limit, 1000)}
        if words:
            params["q"] = words
        payload, _ = self._get(f"/series/{provider}/{dataset}", params)
        try:
            docs = payload["series"]["docs"]
        except (KeyError, TypeError):
            raise AdapterError("unexpected DBnomics series search response") from None
        meta = payload.get("dataset") or {}
        provider_doc = payload.get("provider") or {}
        return [self._meta(doc, meta, provider_doc, None) for doc in docs[:limit]]

    # -- metadata -----------------------------------------------------------------------------

    def _meta(
        self,
        doc: dict[str, Any],
        dataset: dict[str, Any],
        provider_doc: dict[str, Any],
        frequency: str | None,
        *,
        code: str | None = None,
    ) -> SeriesMeta:
        provider = doc.get("provider_code") or provider_doc.get("code") or ""
        dataset_code = doc.get("dataset_code") or dataset.get("code") or ""
        dims = doc.get("dimensions") or {}
        notes = [f"DBnomics provider_code {provider}; dataset {dataset_code}"]
        if doc.get("dataset_name") or dataset.get("name"):
            notes.append(f"dataset: {doc.get('dataset_name') or dataset.get('name')}")
        if frequency is None:
            letter = _dimension(dims, _FREQ_KEYS)
            frequency = _FREQ_LETTER.get(letter[1][:1].upper()) if letter else None
            if frequency is None:
                frequency = "A"
                notes.append("frequency unknown until the series is fetched (assumed annual)")
        unit_dim = _dimension(dims, _UNIT_KEYS)
        unit = _label(dataset, *unit_dim) if unit_dim else ""
        scale = 0
        scale_dim = _dimension(dims, _SCALE_KEYS)
        if scale_dim and scale_dim[1].lstrip("-").isdigit():
            scale = int(scale_dim[1])
        area = ""
        area_dim = _dimension(dims, _AREA_KEYS)
        if area_dim and re.fullmatch(r"[A-Z]{3}", area_dim[1]):
            area = area_dim[1]
        elif provider in _PROVIDER_AREA:
            area = _PROVIDER_AREA[provider]
        series = doc.get("series_code") or ""
        return SeriesMeta(
            provider="dbnomics",
            code=code or f"{provider}/{dataset_code}/{series}",
            title=str(doc.get("series_name") or series),
            frequency=frequency,
            unit=unit,
            area=area,
            seasonal=_seasonal(dataset, dims),
            scale=scale,
            source_url=f"https://db.nomics.world/{provider}/{dataset_code}/{series}",
            license=f"provider terms: {provider_doc.get('terms_of_use') or 'see DBnomics'}",
            notes=tuple(notes),
        )

    # -- WEO editions -------------------------------------------------------------------------

    def _weo_editions(self, base: str) -> list[str]:
        """Sorted ``YYYY-MM`` editions of ``WEO`` or ``WEOAGG`` hosted by DBnomics."""
        if base not in self._editions:
            editions: set[str] = set()
            offset = 0
            while True:
                payload, _ = self._get("/datasets/IMF", {"limit": 100, "offset": offset})
                try:
                    block = payload["datasets"]
                    docs, total = block["docs"], int(block["num_found"])
                except (KeyError, TypeError, ValueError):
                    raise AdapterError("unexpected DBnomics IMF dataset listing") from None
                for doc in docs:
                    match = _EDITION.match(str(doc.get("code")))
                    if match and match[1] == base:
                        editions.add(match[2])
                offset += len(docs)
                if not docs or offset >= total:
                    break
            if not editions:
                raise AdapterError(f"DBnomics hosts no IMF {base} editions")
            self._editions[base] = sorted(editions)
        return self._editions[base]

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
                f"invalid DBnomics code {code!r}; use '<PROVIDER>/<DATASET>/<SERIES>', for "
                "example NBS/A_A090301/A09030101"
            )
        provider, dataset, series = match[1], match[2], match[3]
        common.check_range(start, end)
        if vintage is not None and (vintage.tzinfo is None or vintage.utcoffset() is None):
            raise AdapterError("vintage must be timezone-aware")
        weo = _WEO.match(dataset) if provider == "IMF" else None
        if vintage is not None and weo is None:
            raise AdapterError(
                "vintage= is only supported for IMF WEO datasets (IMF/WEO/<series>); "
                "DBnomics keeps no history for other providers"
            )
        warnings: list[str] = []
        edition: str | None = None
        revision = ""
        available: datetime | None = None
        fetch_dataset = dataset
        if weo is not None:
            base = weo[1]
            if (given := weo[2]) is not None:
                edition = given
                available, listed = _weo_release(given)
                if vintage is not None and available > vintage:
                    raise AdapterError(
                        f"IMF {base}:{edition} was published after {vintage.isoformat()}"
                    )
            else:
                edition, available, listed = self._choose_edition(base, vintage)
                fetch_dataset = f"{base}:{edition}"
                if vintage is None:
                    warnings.append(f"no vintage given: using the newest edition {edition}")
            revision = f"WEO-{edition}"
            if not listed:
                warnings.append(
                    f"edition {edition} is not on the IMF publications page: available_at is the "
                    "last day of the edition month (conservative)"
                )
        path = f"/series/{provider}/{fetch_dataset}/{series}"
        payload, raw = self._get(path, {"observations": 1})
        try:
            docs = payload["series"]["docs"]
        except (KeyError, TypeError):
            raise AdapterError(f"unexpected DBnomics response for {code}") from None
        if not docs:
            raise AdapterError(f"DBnomics has no series {provider}/{fetch_dataset}/{series}")
        doc = docs[0]
        periods, values = doc.get("period") or [], doc.get("value") or []
        if len(periods) != len(values):
            raise AdapterError(
                f"DBnomics series {code} has {len(periods)} periods, {len(values)} values"
            )
        points: dict[str, MacroPoint] = {}
        weekly = False
        for raw_period, raw_value in zip(periods, values, strict=True):
            value = _number(raw_value)
            if value is None:
                continue
            period, was_weekly = _canonical_period(raw_period)
            weekly = weekly or was_weekly
            if not common.ends_in_range(period, start, end):
                continue
            if period in points:
                raise AdapterError(f"DBnomics series {code} repeats period {period}")
            if available is not None:
                points[period] = MacroPoint(period, value, available, "vintage", revision)
            else:
                points[period] = MacroPoint(period, value)
        ordered = tuple(points[p] for p in sorted(points))
        frequency = self._frequency(doc, ordered, weekly)
        meta = self._meta(
            doc,
            payload.get("dataset") or {},
            payload.get("provider") or {},
            frequency,
            code=code.strip(),
        )
        if weo is not None:
            meta = _with_notes(
                meta, "IMF WEO values include staff projections for recent and future years"
            )
        if not ordered:
            warnings.append(f"no observations for {code} in the requested range")
        return FetchResult(
            meta,
            ordered,
            common.citation(
                "dbnomics",
                f"{self._base}{path}",
                {"observations": 1, "start": start, "end": end},
                [raw],
            ),
            tuple(warnings),
        )

    def _choose_edition(self, base: str, vintage: datetime | None) -> tuple[str, datetime, bool]:
        chosen: tuple[str, datetime, bool] | None = None
        for edition in self._weo_editions(base):
            available, listed = _weo_release(edition)
            if vintage is None or available <= vintage:
                chosen = (edition, available, listed)
        if chosen is None:
            raise AdapterError(f"no IMF {base} edition on DBnomics was published by {vintage}")
        return chosen

    @staticmethod
    def _frequency(doc: dict[str, Any], points: tuple[MacroPoint, ...], weekly: bool) -> str:
        if weekly:
            return "W"
        stated = str(doc.get("@frequency") or "").lower()
        if stated in _FREQUENCY:
            return _FREQUENCY[stated]
        if stated:
            raise AdapterError(f"DBnomics frequency {stated!r} is not supported")
        if points:
            return period_frequency(points[0].period)
        return "A"


def _with_notes(meta: SeriesMeta, note: str) -> SeriesMeta:
    return replace(meta, notes=(*meta.notes, note))


__all__ = ["DBnomics"]
