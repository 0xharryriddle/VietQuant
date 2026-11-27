"""Japan FSA EDINET API v2: annual securities reports (yuho) with the submission instant.

EDINET (Financial Services Agency, https://disclosure2.edinet-fsa.go.jp) discloses statutory
filings.  API v2 **requires a Subscription-Key** (a free key from an EDINET account); set
``EDINET_API_KEY``.  Terms: https://disclosure2dl.edinet-fsa.go.jp/guide/static/disclosure/WZEK0030.html
(the key is never logged, echoed or cited).

Endpoints used (``https://api.edinet-fsa.go.jp/api/v2``; the older host
``disclosure.edinet-fsa.go.jp`` served the same paths [unverified which one is current])::

    GET /documents.json?date=YYYY-MM-DD&type=2     documents submitted that day, with submitDateTime
    GET /documents/<docID>?type=5                  zip of CSV-converted XBRL (XBRL_TO_CSV/*.csv)

The CSV is UTF-16, tab separated: element id, item name, context id, relative year,
consolidated/non-consolidated, period/instant, unit id, unit, value.  We keep the current
fiscal year contexts ``CurrentYearDuration`` / ``CurrentYearInstant`` (consolidated; the
``_NonConsolidatedMember`` context is the fallback for solo filers, with a warning) of document
types 120 (annual securities report) and 130 (its correction).

Series code ``"<edinetCode or securities code>/<item>"``, for example ``"E02144/NetSales"`` or
``"7203/NetSales"`` (a four-digit code gets the trailing 0 of the five-digit ``secCode``).
Items: ``NetSales``, ``OperatingIncome``, ``NetIncome`` (attributable to owners of the parent),
``TotalAssets``, ``Equity`` (net assets).  Element ids per item are listed in :data:`ITEMS`
(Japanese GAAP ``jppfs_cor``, summary-of-business-results ``jpcrp_cor`` and IFRS ``jpigp_cor``
names, taken from the EDINET taxonomy guide [unverified against a live key]).

EDINET has no listing endpoint, so ``fetch`` scans the submission days of ``[start, end]``
(``start``/``end`` bound the *submission* date, default the last 400 days) with one request per
day; keep the window short.

Point in time: ``available_at`` is the document's ``submitDateTime`` read as Japan Standard
Time (UTC+9), ``pit="vintage"``; a correction (130) is another revision of the same fiscal
year, ``revision`` is the docID.  Periods are the day of the fiscal year end.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError, credential
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_end, period_start
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["ITEMS", "Edinet"]

_BASE = "https://api.edinet-fsa.go.jp/api/v2"
_JST = timezone(timedelta(hours=9))
_LIMITER = RateLimiter(2.0)
_MAX_ZIP = 120_000_000
_MAX_DAYS = 800
_DOC_TYPES = {"120", "130"}

#: item -> (kind, candidate element ids in priority order, label)
ITEMS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "NetSales": (
        "Duration",
        (
            "jppfs_cor:NetSales",
            "jpcrp_cor:NetSalesSummaryOfBusinessResults",
            "jpigp_cor:RevenueIFRS",
            "jpcrp_cor:RevenueIFRSSummaryOfBusinessResults",
        ),
        "Net sales (revenue)",
    ),
    "OperatingIncome": (
        "Duration",
        ("jppfs_cor:OperatingIncome", "jpigp_cor:OperatingProfitLossIFRS"),
        "Operating income",
    ),
    "NetIncome": (
        "Duration",
        (
            "jppfs_cor:ProfitLossAttributableToOwnersOfParent",
            "jppfs_cor:ProfitLoss",
            "jpigp_cor:ProfitLossAttributableToOwnersOfParentIFRS",
            "jpcrp_cor:ProfitLossAttributableToOwnersOfParentSummaryOfBusinessResults",
            "jpcrp_cor:NetIncomeLossSummaryOfBusinessResults",
        ),
        "Net income attributable to owners of the parent",
    ),
    "TotalAssets": (
        "Instant",
        (
            "jppfs_cor:Assets",
            "jpigp_cor:AssetsIFRS",
            "jpcrp_cor:TotalAssetsSummaryOfBusinessResults",
        ),
        "Total assets",
    ),
    "Equity": (
        "Instant",
        (
            "jppfs_cor:NetAssets",
            "jpigp_cor:EquityIFRS",
            "jpcrp_cor:NetAssetsSummaryOfBusinessResults",
        ),
        "Net assets (equity)",
    ),
}


def _parse_csv(raw: bytes) -> list[list[str]]:
    """Rows of one EDINET CSV (UTF-16 or UTF-8, tab separated), header dropped."""
    for encoding in ("utf-16", "utf-8-sig"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise AdapterError("EDINET CSV is neither UTF-16 nor UTF-8")
    rows = list(csv.reader(io.StringIO(text), delimiter="\t"))
    return rows[1:]


def _member_csv(archive: bytes) -> bytes:
    """The main report CSV (``jpcrp*``) inside the ``type=5`` zip, size-capped."""
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            infos = [i for i in zf.infolist() if i.filename.endswith(".csv")]
            if sum(i.file_size for i in infos) > _MAX_ZIP:
                raise AdapterError("EDINET zip expands beyond the size cap")
            mains = [i for i in infos if i.filename.rsplit("/", 1)[-1].startswith("jpcrp")]
            if not mains:
                raise AdapterError("EDINET zip holds no jpcrp CSV")
            return zf.read(mains[0])
    except zipfile.BadZipFile:
        raise AdapterError("EDINET document is not a zip archive") from None


def _pick(rows: list[list[str]], item: str) -> tuple[Decimal, str] | None:
    """``(value, context)`` of ``item`` for the current fiscal year, consolidated first."""
    kind, elements, _ = ITEMS[item]
    contexts = (f"CurrentYear{kind}", f"CurrentYear{kind}_NonConsolidatedMember")
    for context in contexts:
        for element in elements:
            for row in rows:
                if len(row) >= 9 and row[0] == element and row[2] == context:
                    value = common.to_decimal(row[8])
                    if value is not None:
                        return value, context
    return None


class Edinet:
    """Annual reports of Japanese listed companies from EDINET (API key required)."""

    info = MacroProviderInfo(
        name="edinet",
        title="Japan FSA EDINET (annual securities reports)",
        coverage="Japanese issuers filing yuho: net sales, operating income, net income, "
        "total assets, equity from the CSV-converted XBRL",
        areas=("JPN",),
        requires_key=True,
        free_tier="free Subscription-Key from an EDINET account",
        terms_url="https://disclosure2dl.edinet-fsa.go.jp/guide/static/disclosure/WZEK0030.html",
        docs_url="https://disclosure2dl.edinet-fsa.go.jp/guide/static/disclosure/WZEK0110.html",
        license="EDINET terms of use apply (see terms_url)",
        env=("EDINET_API_KEY",),
        vintages=True,
        verified="",
        notes=(
            "API v2 needs EDINET_API_KEY; not live-checked here because no key was present "
            "(fixture-tested only)",
            "available_at = submitDateTime in JST; corrections (type 130) are later revisions",
            "fetch scans one request per submission day of [start, end] (default 400 days)",
            "code: <edinetCode|securities code>/<NetSales|OperatingIncome|NetIncome|"
            "TotalAssets|Equity>",
        ),
    )

    def __repr__(self) -> str:
        return "Edinet()"

    @staticmethod
    def parse_code(code: str) -> tuple[str, str, str]:
        """``(company key, kind, item)``; the key is an EDINET code or a 5-digit secCode."""
        company, _, item = code.partition("/")
        if item not in ITEMS:
            raise AdapterError(f"edinet code {code!r}: item must be one of {sorted(ITEMS)}")
        if re.fullmatch(r"E\d{5}", company):
            return company, "edinetCode", item
        if re.fullmatch(r"[0-9]{3}[0-9A-Z]", company):
            return company + "0", "secCode", item
        if re.fullmatch(r"[0-9]{4}[0-9A-Z]", company):
            return company, "secCode", item
        raise AdapterError(f"edinet code {code!r}: company must be E12345 or a 4/5-char code")

    @staticmethod
    def _key() -> str:
        key = credential("EDINET_API_KEY")
        if key is None:  # credential() raises when required; keeps the type checker honest
            raise AdapterError("set the environment variable EDINET_API_KEY")
        return key

    def documents(self, day: date, digest: Any | None = None) -> list[dict[str, Any]]:
        """Documents submitted on ``day`` (``results`` of ``documents.json?type=2``)."""
        raw = request(
            "GET",
            f"{_BASE}/documents.json",
            params={"date": day.isoformat(), "type": 2, "Subscription-Key": self._key()},
            timeout=60.0,
            limiter=_LIMITER,
        )
        if digest is not None:
            digest.update(raw)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            raise AdapterError("EDINET documents.json returned invalid JSON") from None
        meta = data.get("metadata", {}) if isinstance(data, dict) else {}
        status = str(meta.get("status", "200"))
        if status != "200":
            raise AdapterError(f"EDINET documents.json status {status}: {meta.get('message', '')}")
        results = data.get("results", [])
        return [r for r in results if isinstance(r, dict)]

    def _csv(self, doc_id: str, digest: Any) -> list[list[str]]:
        if not re.fullmatch(r"[A-Z0-9]{8}", doc_id):
            raise AdapterError(f"unexpected EDINET docID {doc_id!r}")
        raw = request(
            "GET",
            f"{_BASE}/documents/{doc_id}",
            params={"type": 5, "Subscription-Key": self._key()},
            headers={"Accept": "application/zip"},
            timeout=120.0,
            limiter=_LIMITER,
        )
        if len(raw) > _MAX_ZIP:
            raise AdapterError(f"EDINET document {doc_id} exceeds the size cap")
        digest.update(raw)
        return _parse_csv(_member_csv(raw))

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        """The item for each annual report submitted in the window ``[start, end]``."""
        company, field, item = self.parse_code(code)
        last = period_end(end) if end else datetime.now(_JST).date()
        first = period_start(start) if start else last - timedelta(days=400)
        if first > last or (last - first).days >= _MAX_DAYS:
            raise AdapterError(f"edinet window must be 1..{_MAX_DAYS} days, got {first}..{last}")
        digest = hashlib.sha256()
        warnings: list[str] = []
        found: list[tuple[date, Decimal, datetime, str]] = []
        unit = "JPY"
        day = first
        while day <= last:
            for doc in self.documents(day, digest):
                if doc.get("docTypeCode") not in _DOC_TYPES or doc.get("csvFlag") != "1":
                    continue
                if doc.get("withdrawalStatus") == "1" or doc.get(field) != company:
                    continue
                try:
                    submitted = datetime.strptime(
                        str(doc["submitDateTime"]), "%Y-%m-%d %H:%M"
                    ).replace(tzinfo=_JST)
                    fiscal_end = date.fromisoformat(str(doc["periodEnd"]))
                    doc_id = str(doc["docID"])
                except (KeyError, ValueError):
                    warnings.append("skipped a document with unreadable dates")
                    continue
                if vintage is not None and submitted.astimezone(UTC) > vintage:
                    continue
                picked = _pick(self._csv(doc_id, digest), item)
                if picked is None:
                    warnings.append(f"{doc_id}: item {item} not found in the report")
                    continue
                value, context = picked
                if context.endswith("NonConsolidatedMember"):
                    warnings.append(f"{doc_id}: only the non-consolidated {item} was reported")
                found.append((fiscal_end, value, submitted, doc_id))
            day += timedelta(days=1)
        points = tuple(
            MacroPoint(fiscal_end.isoformat(), value, submitted, "vintage", doc_id)
            for fiscal_end, value, submitted, doc_id in sorted(found, key=lambda r: (r[0], r[2]))
        )
        if not points:
            warnings.append(f"no annual report of {company} submitted in {first}..{last}")
        meta = SeriesMeta(
            provider="edinet",
            code=code,
            title=f"{company}: {ITEMS[item][2]}",
            frequency="A",
            unit=unit,
            area="JPN",
            concept=ITEMS[item][1][0],
            source_url="https://disclosure2.edinet-fsa.go.jp/",
            license=self.info.license,
            notes=(
                "annual securities reports (120) and corrections (130) only",
                "period = fiscal year end day; available_at = submitDateTime (JST)",
            ),
        )
        citation = common.citation(
            "edinet",
            "api.edinet-fsa.go.jp/api/v2/documents",
            {"code": code, "start": first.isoformat(), "end": last.isoformat()},
            digest=digest,
        )
        return FetchResult(meta, points, citation, tuple(warnings))

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        """EDINET has no name search: a code (``E02144`` or ``7203``) lists its items."""
        text = query.strip().upper()
        if limit <= 0 or not re.fullmatch(r"E\d{5}|[0-9]{3}[0-9A-Z]|[0-9]{4}[0-9A-Z]", text):
            return []
        return [
            SeriesMeta(
                provider="edinet",
                code=f"{text}/{item}",
                title=f"{text}: {label}",
                frequency="A",
                unit="JPY",
                area="JPN",
                concept=elements[0],
                source_url="https://disclosure2.edinet-fsa.go.jp/",
                license=self.info.license,
            )
            for item, (_, elements, label) in ITEMS.items()
        ][:limit]
