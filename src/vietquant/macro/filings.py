"""Bridge from company filings (SEC, EDINET, ESEF) to point-in-time fundamentals.

A :class:`~vietquant.macro.model.FetchResult` from a filings provider becomes
:class:`~vietquant.data.fundamentals.FundamentalRecord` rows: ``symbol`` is the company
(a ticker or id you choose), ``field`` a canonical name (``revenue``, ``net_income``,
``total_assets``, ``equity``, ``operating_income``) so US, Japanese and EU companies line up,
``period`` the period end date, ``available_at`` the filing's acceptance or submission instant
and ``revision`` the accession or document id.  The resulting
:class:`~vietquant.data.fundamentals.FundamentalStore` answers ``asof(symbol, field, at)``
exactly: a 10-K value is invisible before its acceptance instant, and a later amendment
replaces it only from its own instant on.

``write_fundamentals_csv`` writes the ``symbol,field,period,value,available_at,revision`` format
read by :func:`~vietquant.data.fundamentals.load_fundamentals_csv`.

Values stay in the filing's own currency and unit (``meta.unit``); the bridge never converts.
Records that would collide in the store (same symbol, field, period and instant, or same
revision label) are reduced to the first one listed, so list preferred tags first.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from vietquant.adapters.base import AdapterError
from vietquant.data.fundamentals import FundamentalRecord, FundamentalStore
from vietquant.macro.model import FetchResult, period_end

__all__ = [
    "FIELDS",
    "FIELD_ALIASES",
    "SEC_FIELDS",
    "collect_fundamentals",
    "field_name",
    "to_fundamentals",
    "to_store",
    "write_fundamentals_csv",
]

#: Provider-specific concept -> canonical fundamentals field.
FIELD_ALIASES: dict[str, str] = {
    "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "us-gaap:Revenues": "revenue",
    "us-gaap:SalesRevenueNet": "revenue",
    "us-gaap:OperatingIncomeLoss": "operating_income",
    "us-gaap:NetIncomeLoss": "net_income",
    "us-gaap:Assets": "total_assets",
    "us-gaap:StockholdersEquity": "equity",
    "us-gaap:EarningsPerShareDiluted": "eps_diluted",
    "ifrs-full:Revenue": "revenue",
    "ifrs-full:ProfitLoss": "net_income",
    "ifrs-full:Assets": "total_assets",
    "ifrs-full:Equity": "equity",
    "jppfs_cor:NetSales": "revenue",
    "jppfs_cor:OperatingIncome": "operating_income",
    "jppfs_cor:ProfitLossAttributableToOwnersOfParent": "net_income",
    "jppfs_cor:Assets": "total_assets",
    "jppfs_cor:NetAssets": "equity",
}

#: Canonical field -> SEC ``(taxonomy, concept)`` candidates in priority order.
SEC_FIELDS: dict[str, tuple[tuple[str, str], ...]] = {
    "revenue": (
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "Revenues"),
        ("us-gaap", "SalesRevenueNet"),
    ),
    "operating_income": (("us-gaap", "OperatingIncomeLoss"),),
    "net_income": (("us-gaap", "NetIncomeLoss"),),
    "total_assets": (("us-gaap", "Assets"),),
    "equity": (("us-gaap", "StockholdersEquity"),),
}
_EDINET_FIELDS = {
    "revenue": "NetSales",
    "operating_income": "OperatingIncome",
    "net_income": "NetIncome",
    "total_assets": "TotalAssets",
    "equity": "Equity",
}
_ESEF_FIELDS = {
    "revenue": "Revenue",
    "net_income": "ProfitLoss",
    "total_assets": "Assets",
    "equity": "Equity",
}
FIELDS = tuple(SEC_FIELDS)


def field_name(result: FetchResult) -> str:
    """Canonical field of a result: an alias of its concept, else the concept's local name."""
    concept = result.meta.concept
    return FIELD_ALIASES.get(concept, concept.rpartition(":")[2] or result.meta.code)


def to_fundamentals(
    result: FetchResult, *, symbol: str | None = None, field: str | None = None
) -> list[FundamentalRecord]:
    """One record per point; every point must carry ``available_at`` (filings always do).

    ``symbol`` defaults to the first part of the series code (CIK, LEI or EDINET code) and
    ``field`` to :func:`field_name`.  Points sharing ``(period, available_at)`` keep the one
    with the greatest revision label so the store's uniqueness rules hold.
    """
    sym = symbol or result.meta.code.split("/", 1)[0]
    name = field or field_name(result)
    keep: dict[tuple[str, datetime], FundamentalRecord] = {}
    for point in result.points:
        if point.available_at is None:
            raise ValueError(
                f"{result.meta.id} {point.period}: no available_at, not usable as point-in-time"
            )
        record = FundamentalRecord(
            sym,
            name,
            period_end(point.period),
            point.value,
            point.available_at,
            point.revision,
        )
        key = (point.period, point.available_at)
        if key not in keep or record.revision > keep[key].revision:
            keep[key] = record
    return list(keep.values())


def to_store(
    results: Iterable[FetchResult | tuple[str, str, FetchResult]],
) -> FundamentalStore:
    """A store from results; a ``(symbol, field, result)`` triple overrides the defaults.

    Earlier results win collisions on ``(symbol, field, period, available_at)`` and on
    ``(symbol, field, period, revision)``.
    """
    records: list[FundamentalRecord] = []
    seen_time: set[tuple[str, str, object, datetime]] = set()
    seen_rev: set[tuple[str, str, object, str]] = set()
    for item in results:
        if isinstance(item, FetchResult):
            rows = to_fundamentals(item)
        else:
            symbol, field, result = item
            rows = to_fundamentals(result, symbol=symbol, field=field)
        for r in rows:
            time_key = (r.symbol, r.field, r.period, r.available_at)
            rev_key = (r.symbol, r.field, r.period, r.revision)
            if time_key in seen_time or rev_key in seen_rev:
                continue
            seen_time.add(time_key)
            seen_rev.add(rev_key)
            records.append(r)
    return FundamentalStore(records)


def _codes(source: str, company: str, field: str, unit: str) -> list[str]:
    if field not in FIELDS:
        raise ValueError(f"unknown field {field!r}; choose from {list(FIELDS)}")
    if source == "sec":
        return [f"{company}/{tax}/{concept}/{unit}" for tax, concept in SEC_FIELDS[field]]
    table = {"edinet": _EDINET_FIELDS, "esef": _ESEF_FIELDS}.get(source)
    if table is None:
        raise ValueError(f"unknown filings source {source!r}; choose sec, edinet or esef")
    return [f"{company}/{table[field]}"] if field in table else []


def collect_fundamentals(
    provider: Any,
    companies: Sequence[str],
    fields: Sequence[str] = FIELDS,
    *,
    unit: str = "USD",
    start: str | None = None,
    end: str | None = None,
    vintage: datetime | None = None,
    symbols: Mapping[str, str] | None = None,
) -> tuple[FundamentalStore, list[FetchResult], list[str]]:
    """Fetch ``fields`` of each company and build the store.

    ``provider`` is an ``sec``, ``edinet`` or ``esef`` provider (its ``info.name`` selects the
    code format); ``companies`` are tickers/CIKs (sec), EDINET codes or LEIs; ``symbols`` maps a
    company to the symbol used in the store (default: the company as given).  A SEC concept
    the company never reported (HTTP 404) is skipped and noted; any other failure raises.

    Returns ``(store, results, notes)``.
    """
    source = provider.info.name
    results: list[tuple[str, str, FetchResult]] = []
    notes: list[str] = []
    for company in companies:
        symbol = (symbols or {}).get(company, company)
        for field in fields:
            found = False
            for code in _codes(source, company, field, unit):
                try:
                    result = provider.fetch(code, start=start, end=end, vintage=vintage)
                except AdapterError as exc:
                    if "HTTP 404" in str(exc):
                        continue
                    raise
                if result.points:
                    results.append((symbol, field, result))
                    found = True
                notes.extend(f"{code}: {w}" for w in result.warnings)
            if not found:
                notes.append(f"{company}: no {field} facts found")
    return to_store(results), [r for _, _, r in results], notes


def write_fundamentals_csv(
    records: FundamentalStore | Iterable[FundamentalRecord], target: TextIO | str | Path
) -> int:
    """Write ``symbol,field,period,value,available_at,revision`` rows; returns the row count.

    The file loads back with :func:`vietquant.data.fundamentals.load_fundamentals_csv`.
    """
    if isinstance(target, str | Path):
        with open(target, "w", newline="", encoding="utf-8") as handle:
            return write_fundamentals_csv(records, handle)
    if isinstance(records, FundamentalStore):
        rows = [r for s in records.symbols for f in records.fields for r in records.history(s, f)]
    else:
        rows = sorted(records, key=lambda r: (r.symbol, r.field, r.available_at, r.period))
    writer = csv.writer(target, lineterminator="\n")
    writer.writerow(["symbol", "field", "period", "value", "available_at", "revision"])
    for r in rows:
        writer.writerow(
            [
                r.symbol,
                r.field,
                r.period.isoformat(),
                format(r.value, "f"),
                r.available_at.isoformat(),
                r.revision,
            ]
        )
    return len(rows)
