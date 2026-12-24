"""Bank of Canada Valet API (``https://www.bankofcanada.ca/valet``), keyless.

Endpoints used (docs: https://www.bankofcanada.ca/valet/docs):

* ``/lists/series/json``: every series name with label and description (about 3.7 MB, 16,000+
  series); ``search`` reads it once per provider instance.
* ``/observations/<series>/json?start_date=..&end_date=..``: one series.  The reply holds
  ``seriesDetail`` (label, ``dateFormat``, ``metadata.unit`` / ``metadata.frequency``) and
  ``observations`` as ``[{"d": "2026-11-26", "<series>": {"v": "1.4243"}}]``; a missing ``v``
  means no observation and is dropped.
* ``/groups/<group>/json``: the series of a group (``group()`` below).

Series code: the Valet series name, for example ``FXUSDCAD`` (USD in CAD, daily),
``V39079`` (target for the overnight rate, the policy rate), ``BD.CDN.10YR.DQ.YLD`` (10-year
Government of Canada benchmark yield), ``AVG.INTWO`` (CORRA).  ``group()`` lists the series of
a group such as ``FX_RATES_DAILY`` so they can be fetched one by one.

Vintages: Valet serves current data only, so ``vintage=`` is refused.

Terms: https://www.bankofcanada.ca/terms/ (section 1.1: free use, copying and distribution with
attribution to the Bank of Canada and a note of any changes; section "Circumvent such limit
or limits ... number or frequency of requests ... Valet API" forbids evading request limits).
The Valet replies carry ``Cache-Control: max-age=30``, so ``min_interval_s`` is 30.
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

__all__ = ["BocProvider"]

_BASE = "https://www.bankofcanada.ca/valet"
_TERMS = "https://www.bankofcanada.ca/terms/"
_DOCS = "https://www.bankofcanada.ca/valet/docs"
_LICENSE = (
    "Bank of Canada terms (https://www.bankofcanada.ca/terms/): free use with attribution to "
    "the Bank of Canada and a note of changes"
)
_LIMITER = RateLimiter(2.0)
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,79}$")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MONTH = re.compile(r"^\d{4}-\d{2}$")
_FORMAT_FREQ = {
    "daily": "D",
    "weekly": "W",
    "monthly": "M",
    "quarterly": "Q",
    "annual": "A",
}
_TEXT_FREQ = (
    ("business daily", "D"),
    ("daily", "D"),
    ("weekly", "W"),
    ("monthly", "M"),
    ("quarterly", "Q"),
    ("annual", "A"),
)
_PREFIX_FREQ = {"A": "A", "Q": "Q", "M": "M", "W": "W", "D": "D"}


def _frequency(detail: Mapping[str, Any]) -> str:
    """Frequency letter from ``dateFormat`` (authoritative) or ``metadata.frequency``; ``""``
    when neither names one."""
    found = _FORMAT_FREQ.get(str(detail.get("dateFormat") or "").lower())
    if found:
        return found
    text = str((detail.get("metadata") or {}).get("frequency") or "").lower()
    for word, letter in _TEXT_FREQ:
        if word in text:
            return letter
    return ""


def _day(text: str, what: str) -> date:
    if _DAY.match(text):
        try:
            return date.fromisoformat(text)
        except ValueError:
            pass
    elif _MONTH.match(text):
        try:
            return date.fromisoformat(f"{text}-01")
        except ValueError:
            pass
    raise AdapterError(f"boc: unsupported observation date {text[:20]!r} in {what}")


def _object(raw: bytes, what: str) -> dict[str, Any]:
    data = common.load_json(raw, what, decimal_floats=True)
    if not isinstance(data, dict):
        raise AdapterError(f"{what}: unexpected JSON shape")
    return data


class BocProvider:
    """Bank of Canada Valet; no key."""

    info = MacroProviderInfo(
        name="boc",
        title="Bank of Canada Valet API",
        coverage=(
            "Canadian policy rate, CORRA, Government of Canada yields, daily FX rates, "
            "commodity price index, banking and CPI measures"
        ),
        areas=("CAN",),
        requires_key=False,
        free_tier="keyless; replies are cached 30 s, so poll a series at most every 30 s",
        terms_url=_TERMS,
        docs_url=_DOCS,
        license=_LICENSE,
        env=(),
        vintages=False,
        verified="keyless search, fetch and group, 2026-11-27 (FXUSDCAD, V39079, 10-year yield)",
        notes=(
            "code = Valet series name (FXUSDCAD, V39079, BD.CDN.10YR.DQ.YLD, AVG.INTWO)",
            "search reads /lists/series/json (3.7 MB, cached per instance); group(name) lists one",
            "listing carries no frequency: search guesses it from the code prefix (A. M. Q. W.)",
            "attribute the Bank of Canada and state changes; FX rates are indicative only",
        ),
    )

    #: Daily rates are posted by 16:30 ET the same day
    #: (https://www.bankofcanada.ca/rates/exchange/daily-exchange-rates/), the policy rate on
    #: its announcement day.  The other lags are [unverified] conservative.
    publication_lag: ClassVar[Mapping[str, int]] = {"D": 1, "W": 8, "M": 45, "Q": 100, "A": 400}
    #: Replies carry ``Cache-Control: max-age=30`` (observed 2026-11-27).
    min_interval_s: ClassVar[float] = 30.0

    def __init__(self, *, limiter: RateLimiter | None = None) -> None:
        self._limiter = limiter or _LIMITER
        self._series: dict[str, Any] | None = None

    def __repr__(self) -> str:
        return "BocProvider()"

    def _get(self, path: str, params: Mapping[str, str] | None = None) -> bytes:
        raw = request(
            "GET",
            f"{_BASE}{path}",
            params=params,
            headers={"Accept": "application/json"},
            timeout=60.0,
            limiter=self._limiter,
        )
        common.check_size(raw, "boc")
        return raw

    def _listing(self) -> dict[str, Any]:
        if self._series is None:
            data = _object(self._get("/lists/series/json"), "boc series list")
            series = data.get("series")
            if not isinstance(series, dict):
                raise AdapterError("boc series list: no 'series' object")
            self._series = series
        return self._series

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        words = common.query_words(query)
        if not words or limit < 1:
            return []
        needle = query.strip().lower()
        scored: list[tuple[tuple[bool, bool, int, str], str, Mapping[str, Any]]] = []
        for code, item in self._listing().items():
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "")
            description = str(item.get("description") or "")
            if not common.matches(f"{code} {label} {description}", words):
                continue
            rank = (code.lower() != needle, not code.lower().startswith(needle), len(label), code)
            scored.append((rank, code, item))
        scored.sort(key=lambda entry: entry[0])
        out: list[SeriesMeta] = []
        for _, code, item in scored[:limit]:
            prefix = code.partition(".")[0] if "." in code else ""
            guess = _PREFIX_FREQ.get(prefix, "")
            out.append(
                SeriesMeta(
                    provider="boc",
                    code=code,
                    title=str(item.get("label") or code),
                    frequency=guess or "D",
                    area="CAN",
                    source_url=f"{_BASE}/series/{code}",
                    license=_LICENSE,
                    notes=(
                        str(item.get("description") or ""),
                        "frequency "
                        + ("from the code prefix" if guess else "unknown at listing level (D)"),
                    ),
                )
            )
        return out

    def group(self, name: str) -> list[SeriesMeta]:
        """Series of a Valet group (``FX_RATES_DAILY``, ``CPI_MONTHLY``, ...)."""
        if not _NAME.match(name):
            raise AdapterError(f"boc: invalid group name {name!r}")
        data = _object(self._get(f"/groups/{name}/json"), f"boc group {name}")
        detail = data.get("groupDetail")
        if not isinstance(detail, dict) or not isinstance(detail.get("groupSeries"), dict):
            raise AdapterError(f"boc group {name}: no groupSeries")
        unit, scale = common.split_unit(str((detail.get("metadata") or {}).get("unit") or ""))
        out: list[SeriesMeta] = []
        for code, item in detail["groupSeries"].items():
            if not isinstance(item, dict):
                continue
            out.append(
                SeriesMeta(
                    provider="boc",
                    code=code,
                    title=str(item.get("label") or code),
                    frequency=_frequency(item) or _frequency(detail) or "D",
                    unit=unit,
                    area="CAN",
                    scale=scale,
                    source_url=f"{_BASE}/series/{code}",
                    license=_LICENSE,
                    notes=(f"group {name}",),
                )
            )
        return out

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage("boc", vintage)
        if not _NAME.match(code):
            raise AdapterError(f"boc: invalid series code {code!r}")
        lo, hi = common.bounds(start, end)
        params: dict[str, str] = {}
        if lo is not None:
            params["start_date"] = lo.isoformat()
        if hi is not None:
            params["end_date"] = hi.isoformat()
        path = f"/observations/{code}/json"
        raw = self._get(path, params)
        data = _object(raw, f"boc {code}")
        details = data.get("seriesDetail")
        detail = details.get(code) if isinstance(details, dict) else None
        observations = data.get("observations")
        if not isinstance(detail, dict) or not isinstance(observations, list):
            raise AdapterError(f"boc {code}: unexpected response shape")
        days: dict[date, Decimal] = {}
        dropped = 0
        for row in observations:
            cell = row.get(code) if isinstance(row, dict) else None
            value = common.parse_decimal(cell.get("v")) if isinstance(cell, dict) else None
            if value is None:
                dropped += 1
                continue
            days[_day(str(row.get("d") or ""), f"boc {code}")] = value
        warnings: list[str] = []
        if dropped:
            warnings.append(f"dropped {dropped} missing observations")
        frequency = _frequency(detail)
        if not frequency:
            frequency = common.infer_frequency(sorted(days)) or ""
            if not frequency:
                frequency = "D"
                warnings.append("frequency unknown: too few observations; assumed daily")
        points = common.points_in_bounds(
            (MacroPoint(common.period_of(day, frequency), v) for day, v in days.items()),
            lo,
            hi,
        )
        if not points:
            warnings.append("no observations in the requested range")
        metadata = detail.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        unit, scale = common.split_unit(str(metadata.get("unit") or ""))
        meta = SeriesMeta(
            provider="boc",
            code=code,
            title=str(detail.get("label") or code),
            frequency=frequency,
            unit=unit,
            area="CAN",
            scale=scale,
            source_url=f"{_BASE}/series/{code}",
            license=_LICENSE,
            notes=(str(detail.get("description") or ""),) if detail.get("description") else (),
        )
        citation = common.citation("boc", path, params, [raw])
        return FetchResult(meta, points, citation, tuple(warnings))
