"""The data catalog: one entry per data source VietQuant can read.

The catalog is *derived*, not hand-listed: it walks the adapter registry
(:func:`vietquant.adapters.list_providers`), the macro and filings providers
(:func:`vietquant.macro.provider.list_macro_providers`), the studio Vietnam loaders
(:mod:`vietquant.studio.sources`) and the file formats the readers accept.  A provider added to a
registry therefore appears here without editing this module, and
``tests/test_data_catalog.py`` fails when a registered provider has no entry.

Every entry answers the questions a researcher has before trusting a number:

* ``kind``: ``prices``, ``fundamentals``, ``macro``, ``reference``, ``flows``, ``news``,
  ``filings`` or ``files`` (a file format you supply);
* ``auth``: ``none`` or the environment variable(s) that hold the key (``env:FRED_API_KEY``);
  credentials are only ever read from the environment;
* ``licence`` and ``terms_url``: what the provider's own record says, and where to read it;
* ``redistribution``: ``allowed``, ``not allowed`` or ``check terms``.  It is ``check terms``
  unless a VietQuant maintainer read the official terms page and it clearly says otherwise; in
  that case ``redistribution_basis``, ``redistribution_url`` and ``terms_read`` (the date the page
  was read) say what was read.  ``allowed`` never means "without attribution" or "for every
  series": read the notes and the terms.  Data packs (:mod:`vietquant.data.pack`) refuse to
  export anything that is not ``allowed``;
* ``point_in_time``: how VietQuant dates a value: ``vintage`` (the provider supplies publication
  instants), ``release`` (the instant a filing or release became public), ``captured`` (the
  instant VietQuant fetched it, so history before the first fetch is not point-in-time) or
  ``as-of`` (the value carries its own market timestamp, such as a bar close);
* ``verification``: ``live-checked`` when the provider's registry record states a check against
  the real service (the record's text is in ``verification_detail``), else ``fixture-tested``
  (the parsing is tested against synthetic replies only).

Honest limits: a catalog entry describes how VietQuant reads a source, not the quality of the
source's data.  Licence summaries are short and may be out of date: the terms URL is the authority.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "KINDS",
    "POINT_IN_TIME",
    "REDISTRIBUTION",
    "REGISTRIES",
    "REQUIRED_FIELDS",
    "SCHEMA",
    "CatalogEntry",
    "CatalogError",
    "build_catalog",
    "catalog_json",
    "find_entries",
    "render_detail",
    "render_table",
]

SCHEMA = "vietquant.catalog/1"
KINDS = (
    "prices",
    "fundamentals",
    "macro",
    "reference",
    "flows",
    "news",
    "filings",
    "files",
)
REDISTRIBUTION = ("allowed", "not allowed", "check terms")
POINT_IN_TIME = ("vintage", "release", "captured", "as-of")
REGISTRIES = ("adapter", "macro", "studio", "file", "news")
VERIFICATION = ("live-checked", "fixture-tested")
REQUIRED_FIELDS = (
    "key",
    "name",
    "registry",
    "title",
    "kind",
    "markets",
    "auth",
    "auth_env",
    "licence",
    "terms_url",
    "redistribution",
    "redistribution_basis",
    "redistribution_url",
    "terms_read",
    "latency",
    "point_in_time",
    "point_in_time_note",
    "verification",
    "verification_detail",
    "notes",
)
_DATE_READ = "2026-12-03"


class CatalogError(ValueError):
    """A catalog query names nothing, or a registry record is inconsistent."""


@dataclass(frozen=True)
class CatalogEntry:
    """One data source; see the module docstring for the meaning of each field."""

    key: str  # "<registry>:<name>", unique
    name: str  # the registry name, e.g. "binance"; unique within a registry
    registry: str
    title: str
    kind: str
    markets: tuple[str, ...]
    auth: str
    auth_env: tuple[str, ...]
    licence: str
    terms_url: str
    redistribution: str
    redistribution_basis: str
    redistribution_url: str
    terms_read: str
    latency: str
    point_in_time: str
    point_in_time_note: str
    verification: str
    verification_detail: str
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "registry": self.registry,
            "title": self.title,
            "kind": self.kind,
            "markets": list(self.markets),
            "auth": self.auth,
            "auth_env": list(self.auth_env),
            "licence": self.licence,
            "terms_url": self.terms_url,
            "redistribution": self.redistribution,
            "redistribution_basis": self.redistribution_basis,
            "redistribution_url": self.redistribution_url,
            "terms_read": self.terms_read,
            "latency": self.latency,
            "point_in_time": self.point_in_time,
            "point_in_time_note": self.point_in_time_note,
            "verification": self.verification,
            "verification_detail": self.verification_detail,
            "notes": list(self.notes),
        }


# --------------------------------------------------------------------------- terms read

#: key -> (basis quoted or paraphrased from the page, url of the page that was read).  Only
#: sources whose official page clearly grants redistribution are listed; everything else is
#: "check terms".  Pages read on ``_DATE_READ``.
_ALLOWED: dict[str, tuple[str, str]] = {
    "macro:sec": (
        "sec.gov 'Website Dissemination': information presented on sec.gov is public "
        "information and may be copied or further distributed without the SEC's permission; "
        "cite the SEC; SEC and EDGAR names and logos are trademarks",
        "https://www.sec.gov/about/privacy-information",
    ),
    "macro:bls": (
        "BLS copyright information: everything BLS publishes is in the public domain; use it "
        "without permission and cite the Bureau of Labor Statistics (photographs and "
        "illustrations excepted)",
        "https://www.bls.gov/opub/copyright-information.htm",
    ),
    "macro:treasury": (
        "FiscalData API documentation, 'License and Authorization': the data is offered free, "
        "without restriction, and available to copy, adapt, redistribute, or otherwise use for "
        "non-commercial or commercial purposes",
        "https://fiscaldata.treasury.gov/api-documentation/",
    ),
    "macro:abs": (
        "ABS copyright notice: all material on the website is under Creative Commons "
        "Attribution 4.0 International, except the Commonwealth Coat of Arms, the ABS logo, "
        "trade-marked material, unit-record data and content supplied by third parties",
        "https://www.abs.gov.au/website-privacy-copyright-and-disclaimer",
    ),
}

#: kind of each adapter registry name that is not plain prices.
_ADAPTER_KIND = {"fred": "macro", "ssi-vn": "flows", "dnse-vn": "flows"}
#: registry records that carry a live-check note which in fact reports a failed check
_NOT_LIVE = frozenset({"adapter:stooq"})
_FILINGS = frozenset({"sec", "edinet", "esef"})


def _verification(text: str) -> tuple[str, str]:
    text = (text or "").strip()
    if text:
        return "live-checked", text
    return "fixture-tested", "parsing and limits are tested against synthetic replies only"


def _auth(requires_key: bool, env: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    if not env:
        return "none", ()
    names = "+".join(env)
    return (f"env:{names}" if requires_key else f"optional env:{names}"), tuple(env)


def _terms(key: str, licence: str, terms_url: str) -> dict[str, str]:
    if key in _ALLOWED:
        basis, url = _ALLOWED[key]
        return {
            "licence": licence,
            "terms_url": terms_url,
            "redistribution": "allowed",
            "redistribution_basis": basis,
            "redistribution_url": url,
            "terms_read": _DATE_READ,
        }
    return {
        "licence": licence,
        "terms_url": terms_url,
        "redistribution": "check terms",
        "redistribution_basis": "",
        "redistribution_url": "",
        "terms_read": "",
    }


# --------------------------------------------------------------------------- walkers


def _adapter_pit(name: str, kind: str) -> str:
    if name == "fred":
        return (
            "each row carries realtime_start; pass a real-time window to get values as known "
            "on a past day (the default window is today's revised values)"
        )
    if kind == "flows":
        return (
            "daily rows are dated at the trading-day close plus the adapter's publication_lag "
            "(default 0, not documented by the provider)"
        )
    return "each bar carries its close time (UTC); a value is known at its bar close"


def _adapter_entries() -> list[CatalogEntry]:
    from vietquant.adapters import list_providers

    out = []
    for name, info in list_providers().items():
        key = f"adapter:{name}"
        kind = _ADAPTER_KIND.get(name, "prices")
        status, detail = _verification(info.verified)
        if key in _NOT_LIVE:
            status = "fixture-tested"
        auth, env = _auth(info.requires_key, info.env)
        notes = list(info.notes)
        notes.insert(0, info.free_tier)
        if info.trading and not info.data:
            notes.insert(0, "broker connection (orders and account); carries no market data")
        if info.extras:
            notes.append("needs pip extra: " + ", ".join(info.extras))
        out.append(
            CatalogEntry(
                key=key,
                name=name,
                registry="adapter",
                title=info.title,
                kind=kind,
                markets=tuple(info.markets) or ("global",),
                auth=auth,
                auth_env=env,
                latency=(
                    "streaming plus REST history (delay per free tier: see notes)"
                    if info.streaming
                    else "request/response history (no stream)"
                ),
                point_in_time="vintage" if name == "fred" else "as-of",
                point_in_time_note=_adapter_pit(name, kind),
                verification=status,
                verification_detail=detail,
                notes=tuple(notes),
                **_terms(key, "Provider terms of service apply; see terms_url", info.terms_url),
            )
        )
    return out


def _macro_entries() -> list[CatalogEntry]:
    from vietquant.macro.provider import list_macro_providers

    out = []
    for name, info in list_macro_providers().items():
        key = f"macro:{name}"
        filings = name in _FILINGS
        status, detail = _verification(info.verified)
        auth, env = _auth(info.requires_key, info.env)
        if filings:
            pit, pit_note = (
                "release",
                ("each value carries its filing's acceptance or submission instant (available_at)"),
            )
        elif info.vintages:
            pit, pit_note = (
                "vintage",
                (
                    "the provider supplies publication instants or archived vintages "
                    "(fetch(vintage=...) returns values as known then)"
                ),
            )
        else:
            pit, pit_note = (
                "captured",
                (
                    "no publication instants: the store dates values when VietQuant captured them, "
                    "so history before the first capture is not point-in-time"
                ),
            )
        out.append(
            CatalogEntry(
                key=key,
                name=name,
                registry="macro",
                title=info.title,
                kind="filings" if filings else "macro",
                markets=tuple(info.areas),
                auth=auth,
                auth_env=env,
                latency="per the publisher's release calendar; fetched on request",
                point_in_time=pit,
                point_in_time_note=pit_note,
                verification=status,
                verification_detail=detail,
                notes=(info.coverage, info.free_tier, *info.notes),
                **_terms(key, info.license, info.terms_url),
            )
        )
    return out


def _studio_entries() -> list[CatalogEntry]:
    from vietquant.adapters.dnse import DnseData
    from vietquant.adapters.ssi import SsiData

    def entry(
        name: str,
        title: str,
        kind: str,
        info: Any,
        notes: tuple[str, ...],
        env: tuple[str, ...],
        verification: str,
    ) -> CatalogEntry:
        key = f"studio:{name}"
        return CatalogEntry(
            key=key,
            name=name,
            registry="studio",
            title=title,
            kind=kind,
            markets=tuple(info.markets) if info else ("vn.hose", "vn.hnx", "vn.upcom"),
            auth=f"env:{'+'.join(env)}" if env else "none",
            auth_env=env,
            latency="daily panel fetched on request",
            point_in_time="as-of",
            point_in_time_note="rows are dated by trading day; the panel is cut with "
            "MarketDataset.until(day) so a decision on a day sees no later rows",
            verification="fixture-tested",
            verification_detail=verification,
            notes=notes,
            **_terms(
                key,
                "Provider terms apply; see terms_url" if info else "Your own file; see notes",
                info.terms_url if info else "",
            ),
        )

    return [
        entry(
            "ssi",
            "SSI FastConnect daily panel (vietquant.studio.sources.fetch_ssi)",
            "prices",
            SsiData.info,
            (
                "OHLCV, value, foreign buy/sell value, foreign room, sector and listed shares "
                "per symbol-day, plus index breadth; prices converted from thousands of VND",
                "reference/ceiling/floor are derived when the endpoint omits them",
            ),
            SsiData.info.env,
            "endpoints and fields written from the official SDK and docs; never run against "
            "the live service (no key available); tested on synthetic replies",
        ),
        entry(
            "dnse",
            "DNSE OHLCV daily panel (vietquant.studio.sources.fetch_dnse)",
            "prices",
            DnseData.info,
            (
                "OHLCV only; reference is the previous close (not adjusted on ex-rights days), "
                "ceiling and floor are derived; no value, foreign or sector columns",
            ),
            DnseData.info.env,
            "written from the official OpenAPI docs; never run against the live service; "
            "tested on synthetic replies",
        ),
        entry(
            "csv",
            "Panel CSV (vietquant.studio.sources.from_csv)",
            "files",
            None,
            ("columns are mapped by name; units vnd or thousand_vnd are stated by the caller",),
            (),
            "tested on synthetic CSV files",
        ),
    ]


def _file_entries() -> list[CatalogEntry]:
    own = (
        "Your files: the licence and redistribution terms are those of whoever supplied the "
        "data. Record them when you build a data pack"
    )

    def entry(
        name: str,
        title: str,
        kind: str,
        notes: tuple[str, ...],
        pit: str,
        pit_note: str,
        registry: str = "file",
    ) -> CatalogEntry:
        key = f"{registry}:{name}"
        return CatalogEntry(
            key=key,
            name=name,
            registry=registry,
            title=title,
            kind=kind,
            markets=("any",),
            auth="none",
            auth_env=(),
            licence=own,
            terms_url="",
            redistribution="check terms",
            redistribution_basis="",
            redistribution_url="",
            terms_read="",
            latency="local file, no network",
            point_in_time=pit,
            point_in_time_note=pit_note,
            verification="fixture-tested",
            verification_detail="read and written in tests with synthetic files",
            notes=notes,
        )

    return [
        entry(
            "bars-csv",
            "Bars CSV (symbol, ts|timestamp, open, high, low, close[, volume])",
            "files",
            ("read by vietquant.data.io.read_bars; exact decimals; timestamps are bar closes",),
            "as-of",
            "the timestamp is the bar close, offset required",
        ),
        entry(
            "bars-parquet",
            "Bars Parquet (same columns as the CSV)",
            "files",
            ("needs pip extra data (pyarrow)",),
            "as-of",
            "the timestamp is the bar close",
        ),
        entry(
            "panel-dir",
            "Studio panel directory (panel.csv, indices.csv, manifest.json)",
            "files",
            ("written by MarketDataset.save; every file hash is checked on load",),
            "as-of",
            "rows are dated by trading day",
        ),
        entry(
            "lake",
            "Local data lake (Hive-partitioned Parquet)",
            "files",
            ("needs pip extra data (pyarrow, duckdb); see vietquant.lake",),
            "as-of",
            "bars carry close times; events carry ts_event and ts_init",
        ),
        entry(
            "fundamentals-csv",
            "Point-in-time fundamentals CSV (symbol, field, period, value, available_at)",
            "fundamentals",
            ("read by load_fundamentals_csv; a restatement is a later available_at",),
            "release",
            "available_at is the announcement instant, supplied by you and not verifiable",
        ),
        entry(
            "foreign-room-csv",
            "Foreign flow and room CSV (vietquant.data.fol.load_foreign_csv)",
            "flows",
            ("foreign ownership limits are data you supply; none are hard-coded",),
            "as-of",
            "rows are dated by trading day",
        ),
        entry(
            "macro-csv",
            "Macro series CSV (vietquant.macro.importer)",
            "macro",
            ("rows with available_at become release-dated; others are dated on ingest",),
            "captured",
            "without available_at the store dates a row estimated or captured",
        ),
        entry(
            "observations-csv",
            "Observation CSV with caller-asserted clocks (vietquant.data.temporal)",
            "files",
            ("source, clocks and rights are caller assertions",),
            "release",
            "the CSV's own available_at column, asserted by you",
        ),
        entry(
            "reference-snapshots",
            "Vietnam reference snapshots (vietquant.lake.reference.ReferenceStore)",
            "reference",
            (
                "index membership, listings and sector codes are served as of now only; "
                "history exists only from the day you started storing snapshots",
            ),
            "captured",
            "each snapshot is dated when it was stored",
        ),
        entry(
            "data-pack",
            "Data pack (pack.json describing hashed local files)",
            "files",
            ("see docs/data-packs.md; carries licence and redistribution per file",),
            "as-of",
            "inherits the dating of each described file",
        ),
        entry(
            "news-jsonl",
            "News items JSONL (vietquant news ingest)",
            "news",
            ("fields headline, source, published_at, optional summary, url, tickers, lang",),
            "captured",
            "captured_at is stored with every item; queries as of T exclude later captures",
            registry="news",
        ),
        entry(
            "news-csv",
            "News items CSV (vietquant news ingest)",
            "news",
            ("same fields as the JSONL format",),
            "captured",
            "captured_at is stored with every item; queries as of T exclude later captures",
            registry="news",
        ),
        entry(
            "news-feed",
            "RSS 2.0 / Atom 1.0 / RSS 1.0 feed file or one explicit URL (vietquant news fetch)",
            "news",
            (
                "DOCTYPE and entity declarations are rejected; the network is touched only by "
                "`vietquant news fetch URL`, with timeout and size cap",
                "the feed publisher's terms govern what you may keep or share",
            ),
            "captured",
            "published_at comes from the feed; captured_at is when you ingested it",
            registry="news",
        ),
    ]


# --------------------------------------------------------------------------- api


def build_catalog() -> list[CatalogEntry]:
    """Every entry, ordered by registry (adapter, macro, studio, file, news) then name."""
    entries = [
        *_adapter_entries(),
        *_macro_entries(),
        *_studio_entries(),
        *_file_entries(),
    ]
    order = {r: i for i, r in enumerate(REGISTRIES)}
    entries.sort(key=lambda e: (order[e.registry], e.name))
    seen: set[str] = set()
    for e in entries:
        if e.key in seen:
            raise CatalogError(f"duplicate catalog key {e.key!r}")
        seen.add(e.key)
        _check(e)
    return entries


def _check(e: CatalogEntry) -> None:
    if e.kind not in KINDS:
        raise CatalogError(f"{e.key}: kind {e.kind!r} is not one of {', '.join(KINDS)}")
    if e.redistribution not in REDISTRIBUTION:
        raise CatalogError(f"{e.key}: redistribution {e.redistribution!r} is not recognised")
    if e.point_in_time not in POINT_IN_TIME:
        raise CatalogError(f"{e.key}: point_in_time {e.point_in_time!r} is not recognised")
    if e.verification not in VERIFICATION:
        raise CatalogError(f"{e.key}: verification {e.verification!r} is not recognised")
    if e.redistribution != "check terms" and not (e.redistribution_basis and e.terms_read):
        raise CatalogError(f"{e.key}: a redistribution verdict needs its basis and date read")


def find_entries(
    entries: Iterable[CatalogEntry],
    *,
    source: str | None = None,
    kind: str | None = None,
) -> list[CatalogEntry]:
    """Filter by ``source`` (a name, or ``registry:name``) and/or ``kind``; raises when empty."""
    found = list(entries)
    if kind is not None:
        if kind not in KINDS:
            raise CatalogError(f"kind {kind!r}: choose from {', '.join(KINDS)}")
        found = [e for e in found if e.kind == kind]
    if source is not None:
        wanted = source.strip().lower()
        found = [e for e in found if wanted in (e.name.lower(), e.key.lower())]
        if not found:
            raise CatalogError(f"no catalog entry named {source!r}; run `vietquant data catalog`")
    return found


def catalog_json(entries: Iterable[CatalogEntry]) -> str:
    """Deterministic JSON document (sorted keys, no timestamps)."""
    import json

    rows = [e.to_dict() for e in entries]
    doc: Mapping[str, Any] = {"schema": SCHEMA, "count": len(rows), "entries": rows}
    return json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def render_table(entries: Iterable[CatalogEntry]) -> str:
    """Fixed-width terminal table (name, kind, markets, auth, redistribution, dating, checks)."""
    rows = [
        (
            e.key,
            e.kind,
            _clip(",".join(e.markets), 22),
            _clip(e.auth, 26),
            e.redistribution,
            e.point_in_time,
            e.verification,
        )
        for e in entries
    ]
    head = ("source", "kind", "markets", "auth", "redistribution", "dated", "verified")
    widths = [
        max(len(head[i]), *(len(r[i]) for r in rows)) if rows else len(head[i]) for i in range(7)
    ]
    lines = ["  ".join(h.ljust(w) for h, w in zip(head, widths, strict=True)).rstrip()]
    for row in rows:
        lines.append("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip())
    lines.append("")
    lines.append(
        f"{len(rows)} source(s). Redistribution is 'check terms' unless a maintainer read the "
        "official terms; see `--source NAME` for the details."
    )
    return "\n".join(lines) + "\n"


def render_detail(entry: CatalogEntry) -> str:
    """One entry, every field on its own line."""
    d = entry.to_dict()
    width = max(len(k) for k in d)
    lines = []
    for key in REQUIRED_FIELDS:
        value = d[key]
        if isinstance(value, list):
            if key == "notes":
                lines.append(f"{key.ljust(width)}  " + ("" if value else "-"))
                lines.extend(f"{' ' * width}  - {item}" for item in value)
                continue
            value = ", ".join(value) or "-"
        lines.append(f"{key.ljust(width)}  {value if value != '' else '-'}")
    return "\n".join(lines) + "\n"
