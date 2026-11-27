"""EU listed companies' ESEF annual reports through the ``filings.xbrl.org`` JSON:API.

``filings.xbrl.org`` is a **third-party index run by XBRL International**; it is not the
official mechanism (OAM) of any EU member state, and it only holds the reports its crawlers
found.  Use it to research reported figures, and verify against the issuer or national OAM for
anything legal.  The service is keyless; the site documents the API at
https://filings.xbrl.org/ and the data is as published by the issuers.

Endpoints::

    GET /api/entities?filter=[{"name":"name","op":"ilike","val":"%query%"}]
    GET /api/entities/<LEI>/filings?sort=-period_end&page[size]=N
    GET <json_url of a filing>            xBRL-JSON report (a few MB)

Series code ``"<LEI>/<concept>"`` with an IFRS concept such as ``Revenue``, ``ProfitLoss``,
``Assets`` or ``Equity`` (``ifrs-full:`` prefix optional).  Only facts without extra
dimensions (no segment or equity-component axes) are read.

Point in time
-------------
``available_at`` is the filing's ``published`` timestamp when the index has one, otherwise its
``date_added`` (when the index first saw the filing, sometimes years after publication, so
conservative).  Both are naive timestamps in the index; **we read them as UTC [unverified]**.
Each use of ``date_added`` is counted in a warning.  ``revision`` is the index's ``fxo_id``;
each filing contributes the periods of its report (the current year and the comparative), so a
later report of the same period is a further revision.

Periods are the day of the period end; annual reports have a ~12 month duration (350-380 days)
and instants.  xBRL-JSON writes an instant or period end as midnight of the *following* day
(``2025-01-01T00:00:00`` means the close of 2024-12-31); a ``24:00:00`` time is taken as is.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_end, period_start
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["CONCEPTS", "Esef", "EsefFiling"]

_BASE = "https://filings.xbrl.org"
_LIMITER = RateLimiter(2.0)
_MAX_BYTES = 150_000_000
_LEI = re.compile(r"^[A-Z0-9]{18}[0-9]{2}$")

#: IFRS concepts read from the reports.
CONCEPTS = ("Revenue", "ProfitLoss", "Assets", "Equity")


@dataclass(frozen=True, slots=True)
class EsefFiling:
    """One report in the index; ``available_at`` is ``published`` else ``date_added``."""

    fxo_id: str
    period_end: date
    available_at: datetime
    from_date_added: bool
    json_url: str
    country: str = ""


def _index_time(text: str) -> datetime:
    """Index timestamps are naive (``2025-05-08 11:28:34.523082``); read as UTC [unverified]."""
    return datetime.fromisoformat(text.replace(" ", "T")).replace(tzinfo=UTC)


def _fact_day(stamp: str) -> date:
    """Last day covered by an xBRL-JSON instant or period end."""
    day, _, clock = stamp.partition("T")
    value = date.fromisoformat(day)
    return value if clock.startswith("24") else value - timedelta(days=1)


class Esef:
    """ESEF filings by LEI from the XBRL International filings index (keyless)."""

    info = MacroProviderInfo(
        name="esef",
        title="ESEF annual reports (filings.xbrl.org)",
        coverage="EU/EEA listed companies' ESEF annual reports found by the XBRL International "
        "index (a third-party index, not the national OAMs)",
        areas=("EU27",),
        requires_key=False,
        free_tier="keyless JSON:API",
        terms_url="https://filings.xbrl.org/",
        docs_url="https://filings.xbrl.org/",
        license="reports as published by the issuers; index by XBRL International "
        "(terms not stated in the API) [unverified]",
        vintages=True,
        verified="keyless search and fetch of one EU company, 2026-11-27",
        notes=(
            "third-party index, not an official OAM; coverage is incomplete",
            "available_at = published, else date_added (when the index saw it; read as UTC)",
            "code: <LEI>/<Revenue|ProfitLoss|Assets|Equity>",
        ),
    )

    def __init__(self, *, max_filings: int = 8) -> None:
        if max_filings < 1:
            raise ValueError("max_filings must be at least 1")
        self._max_filings = max_filings

    def _get(self, path: str, digest: Any | None = None, **params: str) -> Any:
        raw = request(
            "GET",
            f"{_BASE}{path}",
            params=params or None,
            headers={"Accept": "application/vnd.api+json, application/json"},
            timeout=90.0,
            limiter=_LIMITER,
        )
        if digest is not None:
            digest.update(raw)
        return common.load_json(raw, path, max_bytes=_MAX_BYTES)

    @staticmethod
    def parse_code(code: str) -> tuple[str, str]:
        lei, _, concept = code.partition("/")
        concept = concept.removeprefix("ifrs-full:")
        if not _LEI.match(lei) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", concept):
            raise AdapterError(f"esef code {code!r} must be <20-char LEI>/<IFRS concept>")
        return lei, concept

    def filings(self, lei: str, *, limit: int | None = None) -> list[EsefFiling]:
        """The entity's reports with an xBRL-JSON file, newest period first."""
        if not _LEI.match(lei):
            raise AdapterError(f"{lei!r} is not a 20-character LEI")
        data = self._get(
            f"/api/entities/{lei}/filings",
            **{"sort": "-period_end", "page[size]": str(limit or self._max_filings)},
        )
        return self._index(data)

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        """The concept's annual and instant facts from up to ``max_filings`` reports."""
        lei, concept = self.parse_code(code)
        digest = hashlib.sha256()
        data = self._get(
            f"/api/entities/{lei}/filings",
            digest,
            **{"sort": "-period_end", "page[size]": str(self._max_filings)},
        )
        index = {f.fxo_id: f for f in self._index(data)}
        wanted = f"ifrs-full:{concept}"
        lower = None if start is None else period_start(start)
        upper = None if end is None else period_end(end)
        warnings: list[str] = []
        raw_points: list[tuple[date, Decimal, EsefFiling, str]] = []
        units: Counter[str] = Counter()
        for filing in index.values():
            if vintage is not None and filing.available_at > vintage:
                continue
            report = self._get(filing.json_url, digest)
            for fact in (report.get("facts", {}) if isinstance(report, dict) else {}).values():
                dims = fact.get("dimensions", {})
                if dims.get("concept") != wanted or set(dims) != {
                    "concept",
                    "entity",
                    "period",
                    "unit",
                }:
                    continue
                try:
                    value = Decimal(str(fact["value"]))
                    day, span = _period(dims["period"])
                except (KeyError, ValueError, InvalidOperation):
                    continue
                if span is not None and not 350 <= span <= 380:
                    continue
                if (lower and day < lower) or (upper and day > upper):
                    continue
                unit = str(dims["unit"]).rpartition(":")[2]
                units[unit] += 1
                raw_points.append((day, value, filing, unit))
        unit = units.most_common(1)[0][0] if units else ""
        chosen: dict[tuple[date, str], tuple[Decimal, datetime]] = {}
        for day, value, filing, fact_unit in raw_points:
            if fact_unit != unit:
                continue
            key = (day, filing.fxo_id)
            if key not in chosen:
                chosen[key] = (value, filing.available_at)
        # the same report variant listed twice (e.g. two languages) is one revision
        seen: dict[tuple[date, datetime], Decimal] = {}
        points: list[MacroPoint] = []
        for (day, fxo), (value, known_at) in sorted(
            chosen.items(), key=lambda item: (item[0][0], item[1][1], item[0][1])
        ):
            if (day, known_at) in seen:
                continue
            seen[(day, known_at)] = value
            points.append(MacroPoint(day.isoformat(), value, known_at, "vintage", fxo))
        if len(units) > 1:
            warnings.append(f"reports use several units {dict(units)}; kept {unit}")
        used_added = {f.fxo_id for f in index.values() if f.from_date_added}
        if used_added:
            warnings.append(
                f"{len(used_added)} filings have no 'published' date; available_at is the "
                "index's date_added (when filings.xbrl.org saw it, read as UTC)"
            )
        if not points:
            warnings.append("no matching facts in the indexed reports")
        meta = SeriesMeta(
            provider="esef",
            code=f"{lei}/{concept}",
            title=f"{lei}: {concept}",
            frequency="A",
            unit=unit,
            concept=wanted,
            source_url=f"{_BASE}/api/entities/{lei}/filings",
            license=self.info.license,
            notes=(
                "third-party index (XBRL International), not an official OAM",
                "period = day of the period end; annual duration facts and instants",
            ),
        )
        citation = common.citation(
            "esef",
            f"filings.xbrl.org/api/entities/{lei}/filings",
            {"code": code, "start": start, "end": end, "max_filings": self._max_filings},
            digest=digest,
            notes=("report bodies are the xBRL-JSON files named by each filing's json_url",),
        )
        return FetchResult(meta, tuple(points), citation, tuple(warnings))

    @staticmethod
    def _index(data: Any) -> list[EsefFiling]:
        out: list[EsefFiling] = []
        for item in data.get("data", []) if isinstance(data, dict) else []:
            attrs = item.get("attributes", {})
            if not attrs.get("json_url"):
                continue
            try:
                added = attrs.get("published") or attrs["date_added"]
                out.append(
                    EsefFiling(
                        str(attrs["fxo_id"]),
                        date.fromisoformat(attrs["period_end"]),
                        _index_time(added),
                        not attrs.get("published"),
                        str(attrs["json_url"]),
                        str(attrs.get("country", "")),
                    )
                )
            except (KeyError, ValueError):
                continue
        return out

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        """Entities whose name contains ``query`` (or the LEI itself), with the four concepts."""
        text = query.strip()
        if not text or limit <= 0:
            return []
        if _LEI.match(text.upper()):
            names = {text.upper(): text.upper()}
        else:
            flt = json.dumps([{"name": "name", "op": "ilike", "val": f"%{text}%"}])
            data = self._get("/api/entities", **{"filter": flt, "page[size]": str(limit)})
            names = {
                str(item["attributes"]["identifier"]): str(item["attributes"].get("name", ""))
                for item in data.get("data", [])
                if isinstance(item, dict) and "identifier" in item.get("attributes", {})
            }
        out: list[SeriesMeta] = []
        for lei, name in names.items():
            for concept in CONCEPTS:
                if len(out) >= limit:
                    return out
                out.append(
                    SeriesMeta(
                        provider="esef",
                        code=f"{lei}/{concept}",
                        title=f"{name or lei}: {concept}",
                        frequency="A",
                        concept=f"ifrs-full:{concept}",
                        source_url=f"{_BASE}/api/entities/{lei}/filings",
                        license=self.info.license,
                    )
                )
        return out


def _period(text: str) -> tuple[date, int | None]:
    """``(last day, span in days or None for an instant)`` of an xBRL-JSON period."""
    first, sep, last = text.partition("/")
    if not sep:
        return _fact_day(first), None
    end_day = _fact_day(last)
    return end_day, (end_day - date.fromisoformat(first[:10])).days + 1
