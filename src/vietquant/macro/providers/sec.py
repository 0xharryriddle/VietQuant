"""SEC EDGAR XBRL company facts: company filings with the exact acceptance instant.

Endpoints (all keyless JSON)::

    https://www.sec.gov/files/company_tickers.json                      ticker -> CIK
    https://data.sec.gov/submissions/CIK##########.json                 acceptanceDateTime
    https://data.sec.gov/api/xbrl/companyconcept/CIK##########/<taxonomy>/<concept>.json
    https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json       concept discovery
    https://data.sec.gov/api/xbrl/frames/<taxonomy>/<concept>/<unit>/<CY period>.json

Fair access: SEC allows at most 10 requests per second and requires a declared ``User-Agent``
with a contact (https://www.sec.gov/os/accessing-edgar-data).  ``SEC_USER_AGENT`` is
**required**, as ``"Name name@example.com"``; without a valid value the provider raises
``MissingCredentials``.  The 8 requests per second throttle is shared by the whole process.
HTTP 403/429 block pages become a short ``AdapterError`` (no HTML).

Series code ``"<CIK10>/<taxonomy>/<concept>/<unit>[/<duration>]"``, for example
``"0000320193/us-gaap/Revenues/USD"``.  The first part may also be a ticker (``"AAPL/..."``),
resolved through ``company_tickers.json``; the meta always carries the resolved CIK.  ``unit``
uses the SEC URL form, so ``USD/shares`` is written ``USD-per-shares``.

Point in time
-------------
Every fact names the accession (``accn``) that reported it.  ``available_at`` is that
accession's ``acceptanceDateTime`` from ``submissions`` (an exact UTC instant, ``pit="vintage"``)
and ``revision`` is the accession number.  When an accession is missing from the submissions
(rare, very old filings) the filed date at 23:59:59 America/New_York is used instead: EDGAR
dates a filing accepted after 17:30 ET with the next business day, so that is a safe upper
bound; each such use is counted in a warning.  A 10-K/A, or the same period re-reported as a
comparative in a later filing, is a further revision of the period (one point per distinct
``(period, accession)``); nothing is dropped.

Period convention
-----------------
Fiscal calendars do not line up with calendar quarters (Apple's year ends on the last Saturday
of September), so a fact's period is always the **day period of its end date**
(``"2023-09-30"``) and the meta frequency says how long the span is: ``A`` for a ~12 month
duration, ``S`` for ~6 months, ``Q`` for ~3 months.  Facts of other spans (nine-month
year-to-date figures) are dropped and counted in a warning.  The optional fifth code part picks
the span: ``A`` (default), ``S`` or ``Q``.  Instant facts (balance sheet) have no span: ``A``
keeps only those of fiscal-year filings (``fp == "FY"``), ``Q`` keeps all of them, ``S`` is
refused.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any
from zoneinfo import ZoneInfo

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError, MissingCredentials, credential
from vietquant.data.provenance import Citation
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_end, period_start
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["FrameResult", "FrameRow", "SecEdgar"]

_DATA = "https://data.sec.gov"
_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_ET = ZoneInfo("America/New_York")
_LIMITER = RateLimiter(8.0)  # SEC fair access: at most 10 requests per second
_BLOCK_MARKERS = ("Request Rate Threshold Exceeded", "Undeclared Automated Tool")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def _valid_user_agent(value: str) -> bool:
    """``"Name email@domain"``: an @ with text either side, no control characters."""
    text = value.strip()
    return bool(text) and not _CONTROL.search(text) and re.search(r"\S@\S", text) is not None


_MAX_BYTES = 120_000_000
_MAX_SUBMISSION_FILES = 12
_SPANS = {"A": (350, 380), "S": (170, 195), "Q": (80, 105)}
_PART = re.compile(r"^[A-Za-z0-9_.-]+$")

#: Headline concepts offered by ``search`` for a company: (taxonomy, concept, unit).
HEADLINE = (
    ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax", "USD"),
    ("us-gaap", "Revenues", "USD"),
    ("us-gaap", "OperatingIncomeLoss", "USD"),
    ("us-gaap", "NetIncomeLoss", "USD"),
    ("us-gaap", "Assets", "USD"),
    ("us-gaap", "StockholdersEquity", "USD"),
    ("us-gaap", "EarningsPerShareDiluted", "USD-per-shares"),
)


@dataclass(frozen=True, slots=True)
class FrameRow:
    """One company's value in a frame; ``accn`` names the reporting accession."""

    cik: str
    entity: str
    end: date
    value: Decimal
    accn: str
    loc: str = ""


@dataclass(frozen=True, slots=True)
class FrameResult:
    """A cross-section: one concept, one unit, one calendar period, all reporting companies.

    Frames carry no ``filed`` date, only the accession; the acceptance instant needs a
    ``submissions`` call per company, so rows have no ``available_at``.
    """

    meta: SeriesMeta
    rows: tuple[FrameRow, ...]
    citation: Citation
    warnings: tuple[str, ...] = ()


def _cik10(value: int | str) -> str:
    return f"{int(value):010d}"


def _unit_key(unit: str) -> str:
    return unit.replace("/", "-per-")


def _acceptance_instant(text: str) -> datetime:
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class SecEdgar:
    """Point-in-time company facts from SEC EDGAR (keyless, declared User-Agent)."""

    info = MacroProviderInfo(
        name="sec",
        title="SEC EDGAR XBRL company facts",
        coverage="US-listed companies: XBRL facts of 10-K, 10-Q, 20-F, 40-F and amendments",
        areas=("USA",),
        requires_key=True,
        free_tier="no key, but a declared User-Agent (SEC_USER_AGENT) is mandatory; max 10 req/s",
        terms_url="https://www.sec.gov/os/accessing-edgar-data",
        docs_url="https://www.sec.gov/search-filings/edgar-application-programming-interfaces",
        license="SEC EDGAR data (US federal agency); fair-access policy applies",
        env=("SEC_USER_AGENT",),
        vintages=True,
        verified="keyless search, fetch, frames and acceptance instants, 2026-11-27 "
        "(before SEC_USER_AGENT became mandatory; the block-page mapping is fixture-tested only)",
        notes=(
            "SEC_USER_AGENT ('Name email@domain') is required; SEC blocks undeclared clients",
            "available_at is the accession acceptanceDateTime; amendments and re-reported "
            "comparatives are further revisions of the same period",
            "periods are the day of the fact's end date; meta frequency gives A, S or Q spans",
            "code: <CIK10 or ticker>/<taxonomy>/<concept>/<unit>[/<A|S|Q>]",
        ),
    )

    def __init__(self, *, user_agent: str | None = None) -> None:
        value = user_agent or credential("SEC_USER_AGENT", required=False)
        if value is None or not _valid_user_agent(value):
            raise MissingCredentials(
                "SEC_USER_AGENT must declare a contact as 'Name email@domain' "
                "(https://www.sec.gov/os/accessing-edgar-data)"
            )
        self._user_agent = value.strip()
        self._tickers_cache: list[tuple[str, str, str]] | None = None

    def __repr__(self) -> str:
        return "SecEdgar()"

    # -- transport -----------------------------------------------------------------------

    def _get(self, url: str, digest: Any | None = None) -> Any:
        try:
            raw = request(
                "GET",
                url,
                headers={"User-Agent": self._user_agent, "Accept": "application/json"},
                timeout=60.0,
                limiter=_LIMITER,
            )
        except AdapterError as exc:
            text = str(exc)
            if re.search(r"HTTP 429\b", text) or (
                re.search(r"HTTP 403\b", text) and any(m in text for m in _BLOCK_MARKERS)
            ):
                raise AdapterError(
                    "SEC refused the request (rate limit or undeclared User-Agent); "
                    "set SEC_USER_AGENT and retry after 10 minutes"
                ) from None
            raise
        if digest is not None:
            digest.update(raw)
        return common.load_json(raw, url.split("?")[0], max_bytes=_MAX_BYTES, decimal_floats=True)

    # -- identifiers ---------------------------------------------------------------------

    def _tickers(self) -> list[tuple[str, str, str]]:
        """``[(ticker, cik10, title)]`` from ``company_tickers.json``."""
        if self._tickers_cache is None:
            data = self._get(_TICKERS_URL)
            try:
                self._tickers_cache = [
                    (str(row["ticker"]), _cik10(row["cik_str"]), str(row["title"]))
                    for row in data.values()
                ]
            except (AttributeError, KeyError, TypeError, ValueError):
                raise AdapterError("company_tickers.json has an unexpected shape") from None
        return self._tickers_cache

    def resolve(self, token: str) -> tuple[str, str, str]:
        """``(cik10, ticker, name)`` for a ticker or CIK; ``ticker`` is empty for a bare CIK
        absent from ``company_tickers``."""
        text = token.strip()
        if text.isdigit():
            cik = _cik10(text)
            for ticker, c, title in self._tickers():
                if c == cik:
                    return cik, ticker, title
            return cik, "", ""
        upper = text.upper()
        for ticker, cik, title in self._tickers():
            if ticker.upper() == upper:
                return cik, ticker, title
        raise AdapterError(f"unknown ticker {token!r} in SEC company_tickers.json")

    @staticmethod
    def parse_code(code: str) -> tuple[str, str, str, str, str]:
        """``(company, taxonomy, concept, unit, span)`` of a series code."""
        parts = code.split("/")
        if len(parts) not in (4, 5) or not all(_PART.match(p) for p in parts):
            raise AdapterError(
                f"sec code {code!r} must be <CIK|ticker>/<taxonomy>/<concept>/<unit>[/<A|S|Q>]"
            )
        span = parts[4] if len(parts) == 5 else "A"
        if span not in _SPANS:
            raise AdapterError(f"sec code {code!r}: span must be one of {sorted(_SPANS)}")
        return parts[0], parts[1], parts[2], parts[3], span

    # -- point in time -------------------------------------------------------------------

    def _acceptance(
        self, cik: str, accns: set[str], digest: Any
    ) -> tuple[dict[str, datetime], list[str]]:
        """Acceptance instants for ``accns`` from ``submissions`` (recent, then older files)."""
        found: dict[str, datetime] = {}
        errors: list[str] = []

        def absorb(block: Any) -> None:
            try:
                for accn, stamp in zip(
                    block["accessionNumber"], block["acceptanceDateTime"], strict=True
                ):
                    if accn in accns and stamp:
                        found[accn] = _acceptance_instant(stamp)
            except (KeyError, TypeError, ValueError):
                errors.append("a submissions block had an unexpected shape")

        data = self._get(f"{_DATA}/submissions/CIK{cik}.json", digest)
        filings = data.get("filings", {}) if isinstance(data, dict) else {}
        absorb(filings.get("recent", {}))
        for entry in filings.get("files", [])[:_MAX_SUBMISSION_FILES]:
            if accns <= found.keys():
                break
            name = entry.get("name", "") if isinstance(entry, dict) else ""
            if not _PART.match(name):
                continue
            absorb(self._get(f"{_DATA}/submissions/{name}", digest))
        return found, errors

    # -- fetch ---------------------------------------------------------------------------

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        """Facts of ``code`` whose period end lies in ``[start, end]``, as known at ``vintage``."""
        company, taxonomy, concept, unit, span = self.parse_code(code)
        cik, _, _ = self.resolve(company)
        digest = hashlib.sha256()
        url = f"{_DATA}/api/xbrl/companyconcept/CIK{cik}/{taxonomy}/{concept}.json"
        data = self._get(url, digest)
        units = data.get("units", {}) if isinstance(data, dict) else {}
        by_key = {_unit_key(k): v for k, v in units.items()}
        if _unit_key(unit) not in by_key:
            raise AdapterError(f"{code}: unit not reported; available {sorted(by_key)}")
        facts = by_key[_unit_key(unit)]

        accns = {f["accn"] for f in facts if isinstance(f, dict) and f.get("accn")}
        accepted, errors = self._acceptance(cik, accns, digest) if accns else ({}, [])
        warnings = list(errors)

        durations = [f for f in facts if "start" in f]
        instant = not durations
        lo, hi = _SPANS[span]
        if instant and span == "S":
            raise AdapterError(f"{code}: half-year span is undefined for an instant concept")
        lower = period_start(start) if start else None
        upper = period_end(end) if end else None

        chosen: dict[tuple[str, str], tuple[Decimal, datetime]] = {}
        wrong_span = fallback = conflicts = 0
        for fact in facts:
            try:
                end_day = date.fromisoformat(fact["end"])
                value = Decimal(str(fact["val"]))
                accn = fact["accn"]
                filed = date.fromisoformat(fact["filed"])
            except (KeyError, ValueError, InvalidOperation):
                continue
            if "start" in fact:
                days = (end_day - date.fromisoformat(fact["start"])).days + 1
                if not lo <= days <= hi:
                    wrong_span += 1
                    continue
            elif span == "A" and fact.get("fp") != "FY":
                continue
            if (lower and end_day < lower) or (upper and end_day > upper):
                continue
            if accn in accepted:
                known_at = accepted[accn]
            else:
                known_at = common.end_of_day(filed, _ET)
                fallback += 1
            if vintage is not None and known_at > vintage:
                continue
            key = (end_day.isoformat(), accn)
            if key in chosen:
                conflicts += chosen[key][0] != value
                continue
            chosen[key] = (value, known_at)

        if wrong_span:
            warnings.append(
                f"dropped {wrong_span} duration facts whose span is not {span} "
                "(e.g. nine-month year-to-date figures)"
            )
        if fallback:
            warnings.append(
                f"{fallback} facts use the filed date at 23:59:59 America/New_York because "
                "their accession has no acceptanceDateTime in submissions"
            )
        if conflicts:
            warnings.append(f"{conflicts} accession/period pairs reported two values; kept first")
        points = tuple(
            MacroPoint(period, value, known_at, "vintage", accn)
            for (period, accn), (value, known_at) in sorted(
                chosen.items(), key=lambda item: (item[0][0], item[1][1], item[0][1])
            )
        )
        if not points:
            warnings.append("no facts matched the code, span, window and vintage")

        label = data.get("label") or concept
        frequency = "Q" if instant else span
        meta = SeriesMeta(
            provider="sec",
            code=f"{cik}/{taxonomy}/{concept}/{_unit_key(unit)}"
            + ("" if span == "A" else f"/{span}"),
            title=f"{data.get('entityName', cik)}: {label}",
            frequency=frequency,
            unit=unit.replace("-per-", "/"),
            area="",
            concept=f"{taxonomy}:{concept}",
            source_url=url,
            license=self.info.license,
            notes=(
                "period = day of the fact's end date (fiscal calendars differ)",
                "instant facts: every reported balance-sheet date"
                if instant
                else f"duration facts of span {span} only",
                "available_at = accession acceptanceDateTime; revision = accession number",
            ),
        )
        citation = common.citation(
            "sec",
            url.removeprefix("https://"),
            {
                "code": code,
                "start": start,
                "end": end,
                "vintage": vintage and vintage.isoformat(),
            },
            digest=digest,
            notes=("submissions acceptanceDateTime supplies available_at",),
        )
        return FetchResult(meta, points, citation, tuple(warnings))

    # -- frames --------------------------------------------------------------------------

    @staticmethod
    def frame_period(period: str, *, instant: bool = False) -> str:
        """SEC frame period (``CY2023``, ``CY2023Q4``, ``CY2023Q4I``) from itself or from a
        canonical ``2023`` / ``2023-Q4``."""
        if re.fullmatch(r"CY\d{4}(Q[1-4])?I?", period):
            return period
        if re.fullmatch(r"\d{4}", period):
            base = f"CY{period}"
        elif re.fullmatch(r"\d{4}-Q[1-4]", period):
            base = f"CY{period[:4]}{period[5:]}"
        else:
            raise AdapterError(f"frame period {period!r}: use CY2023, CY2023Q4I, 2023 or 2023-Q4")
        return base + ("I" if instant else "")

    def frame(
        self,
        concept: str,
        unit: str,
        period: str,
        *,
        taxonomy: str = "us-gaap",
        instant: bool = False,
        limit: int | None = None,
    ) -> FrameResult:
        """Every company's latest-filed value of ``concept`` for one calendar period.

        ``period`` is an SEC frame (``CY2023Q4I``) or canonical (``2023-Q4`` with
        ``instant=True`` for balance-sheet items).  SEC aligns each company's fiscal period to
        the nearest calendar one, so a September year end appears in ``CY2023``.
        """
        for part in (taxonomy, concept, unit):
            if not _PART.match(part):
                raise AdapterError(f"invalid frame part {part!r}")
        ccp = self.frame_period(period, instant=instant)
        url = f"{_DATA}/api/xbrl/frames/{taxonomy}/{concept}/{_unit_key(unit)}/{ccp}.json"
        digest = hashlib.sha256()
        data = self._get(url, digest)
        raw_rows = data.get("data") if isinstance(data, dict) else None
        if not isinstance(raw_rows, list):
            raise AdapterError(f"frame {ccp}: unexpected response shape")
        rows: list[FrameRow] = []
        for row in raw_rows:
            try:
                rows.append(
                    FrameRow(
                        _cik10(row["cik"]),
                        str(row.get("entityName", "")),
                        date.fromisoformat(row["end"]),
                        Decimal(str(row["val"])),
                        str(row["accn"]),
                        str(row.get("loc", "")),
                    )
                )
            except (KeyError, ValueError, InvalidOperation):
                continue
        warnings: list[str] = []
        if limit is not None and len(rows) > limit:
            warnings.append(f"truncated to {limit} of {len(rows)} companies")
            rows = rows[:limit]
        meta = SeriesMeta(
            provider="sec",
            code=f"frames/{taxonomy}/{concept}/{_unit_key(unit)}/{ccp}",
            title=f"{data.get('label', concept)} ({ccp})",
            frequency="A" if "Q" not in ccp else "Q",
            unit=unit.replace("-per-", "/"),
            concept=f"{taxonomy}:{concept}",
            source_url=url,
            license=self.info.license,
            notes=("cross-section; rows carry accession numbers but no acceptance instant",),
        )
        citation = common.citation(
            "sec",
            url.removeprefix("https://"),
            {"concept": concept, "unit": unit, "period": ccp, "taxonomy": taxonomy},
            digest=digest,
        )
        return FrameResult(meta, tuple(rows), citation, tuple(warnings))

    # -- search --------------------------------------------------------------------------

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        """Companies by ticker or name, offered with headline concepts; ``"AAPL revenue"``
        lists that company's concepts whose tag or label contains every further word."""
        words = query.split()
        if not words or limit <= 0:
            return []
        tickers = self._tickers()
        first = words[0].upper()
        exact = [row for row in tickers if row[0].upper() == first]
        if exact and len(words) > 1:
            return self._concepts(exact[0], [w.lower() for w in words[1:]], limit)
        needle = " ".join(words).lower()
        hits = exact or [
            row for row in tickers if needle in row[0].lower() or needle in row[2].lower()
        ]
        out: list[SeriesMeta] = []
        for ticker, cik, title in hits:
            for taxonomy, concept, unit in HEADLINE:
                if len(out) >= limit:
                    return out
                out.append(
                    SeriesMeta(
                        provider="sec",
                        code=f"{cik}/{taxonomy}/{concept}/{unit}",
                        title=f"{title} ({ticker}): {concept}",
                        frequency="A",
                        unit=unit.replace("-per-", "/"),
                        concept=f"{taxonomy}:{concept}",
                        source_url=f"{_DATA}/api/xbrl/companyconcept/CIK{cik}/{taxonomy}/{concept}.json",
                        license=self.info.license,
                    )
                )
        return out

    def _concepts(
        self, company: tuple[str, str, str], words: list[str], limit: int
    ) -> list[SeriesMeta]:
        ticker, cik, title = company
        data = self._get(f"{_DATA}/api/xbrl/companyfacts/CIK{cik}.json")
        out: list[SeriesMeta] = []
        for taxonomy, concepts in (data.get("facts", {}) if isinstance(data, dict) else {}).items():
            for concept, body in concepts.items():
                text = f"{concept} {body.get('label') or ''}".lower()
                if not all(w in text for w in words):
                    continue
                for unit in body.get("units", {}):
                    if len(out) >= limit:
                        return out
                    out.append(
                        SeriesMeta(
                            provider="sec",
                            code=f"{cik}/{taxonomy}/{concept}/{_unit_key(unit)}",
                            title=f"{title} ({ticker}): {body.get('label') or concept}",
                            frequency="A",
                            unit=unit,
                            concept=f"{taxonomy}:{concept}",
                            source_url=f"{_DATA}/api/xbrl/companyconcept/CIK{cik}/{taxonomy}/{concept}.json",
                            license=self.info.license,
                        )
                    )
        return out
