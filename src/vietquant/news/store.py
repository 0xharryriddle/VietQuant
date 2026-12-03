"""Point-in-time news store: items you can query *as of* a moment without hindsight.

Every item records two clocks.  ``published_at`` is when the publisher says it appeared;
``captured_at`` is when it entered *your* store.  A research question asked "as of T" may only
use items with ``captured_at <= T``: an article indexed next week was not available to a
decision made today, even if its ``published_at`` is today.  :meth:`NewsStore.query` enforces
that, and an item can never be captured before it was published.

Storage is one SQLite file (standard library); ``":memory:"`` gives a throwaway store.  Times are
kept as fixed-width UTC strings (``2026-12-03T09:30:00.000000Z``) so they sort as text, plus an
integer microsecond column used for range queries.

Duplicates: an item is a duplicate when another item has the same *normalised headline* and the
same *normalised source* and was published within ``dedupe_window`` (default 24 hours) of it.
Normalisation is NFC, case folding, punctuation removal and whitespace collapsing; Vietnamese
diacritics are kept, so different words stay different.  The first capture wins: a later copy
with a corrected summary is dropped, never merged.  An item's ``id`` is a hash of its normalised
headline, normalised source and publication time, so re-ingesting the same file adds nothing.

``sha256`` hashes the item's content (headline, summary, source, url, publication time, tickers,
language) and not ``captured_at``, so the same article captured on two machines has one hash.

Honest limits: capture times are whatever the ingesting process says (the wall clock by
default, or ``--captured-at`` for archives).  The store cannot prove an item was not backfilled
with an earlier ``captured_at`` than the truth.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_DEDUPE_WINDOW",
    "AddResult",
    "NewsError",
    "NewsItem",
    "NewsStore",
    "format_time",
    "make_item",
    "normalise_headline",
    "parse_as_of",
    "parse_time",
]

DEFAULT_DEDUPE_WINDOW = timedelta(hours=24)
MAX_HEADLINE = 500
MAX_SOURCE = 120
_SCHEMA_VERSION = 1
_TICKER = re.compile(r"^[A-Z0-9][A-Z0-9._-]{0,19}$")
_LANG = re.compile(r"^[a-z]{2}$")
_SPACE = re.compile(r"\s+")
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


class NewsError(ValueError):
    """News input or a store operation is invalid; the message names the field or row."""


@dataclass(frozen=True)
class NewsItem:
    id: str
    headline: str
    summary: str
    source: str
    url: str
    published_at: str  # UTC, fixed width, see format_time
    captured_at: str
    tickers: tuple[str, ...]
    lang: str
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "headline": self.headline,
            "summary": self.summary,
            "source": self.source,
            "url": self.url,
            "published_at": self.published_at,
            "captured_at": self.captured_at,
            "tickers": list(self.tickers),
            "lang": self.lang,
            "sha256": self.sha256,
        }

    @property
    def published(self) -> datetime:
        return parse_time(self.published_at)

    @property
    def captured(self) -> datetime:
        return parse_time(self.captured_at)


@dataclass(frozen=True)
class AddResult:
    added: int
    duplicates: int


# --------------------------------------------------------------------------- time


def format_time(moment: datetime) -> str:
    """Fixed-width UTC text of an aware datetime: ``2026-12-03T09:30:00.000000Z``."""
    if moment.tzinfo is None:
        raise NewsError("time: a timezone-aware datetime is required")
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_time(value: str | datetime, *, tz: Any = None, where: str = "time") -> datetime:
    """Aware UTC datetime from ISO-8601 text (``Z`` or an offset) or an aware datetime.

    A value without an offset is rejected unless ``tz`` (a ``tzinfo``) says how to read it, so a
    local time is never silently taken as UTC.
    """
    if isinstance(value, datetime):
        moment = value
    else:
        text = str(value).strip()
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise NewsError(f"{where}: {value!r} is not an ISO-8601 date or time") from None
        if len(text) <= 10 and tz is None:
            raise NewsError(f"{where}: {value!r} has no time of day; give a full timestamp")
    if moment.tzinfo is None:
        if tz is None:
            raise NewsError(
                f"{where}: {str(value)!r} has no UTC offset; add one (2026-12-03T09:30:00+07:00) "
                "or pass the source time zone (--tz Asia/Ho_Chi_Minh)"
            )
        moment = moment.replace(tzinfo=tz)
    return moment.astimezone(UTC)


def parse_as_of(value: str | datetime | date, *, tz: Any = None) -> datetime:
    """The instant a query is asked from.  A bare date means the end of that UTC day (or of the
    day in ``tz``) so everything captured on the day is visible."""
    if isinstance(value, datetime):
        return parse_time(value, tz=tz, where="as_of")
    if isinstance(value, date):
        text = value.isoformat()
    else:
        text = str(value).strip()
    if len(text) == 10:
        try:
            day = date.fromisoformat(text)
        except ValueError:
            raise NewsError(f"as_of: {text!r} is not a real date") from None
        end = datetime(day.year, day.month, day.day, 23, 59, 59, 999999, tzinfo=tz or UTC)
        return end.astimezone(UTC)
    return parse_time(text, tz=tz, where="as_of")


def _micros(moment: datetime) -> int:
    delta = moment.astimezone(UTC) - _EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


# --------------------------------------------------------------------------- items


def normalise_headline(text: str) -> str:
    """Key used to detect duplicates: NFC, case-folded, punctuation and symbols dropped,
    whitespace collapsed.  Diacritics are kept."""
    nfc = unicodedata.normalize("NFC", text).casefold()
    kept = "".join(" " if unicodedata.category(ch)[0] in "PSZC" else ch for ch in nfc)
    return _SPACE.sub(" ", kept).strip()


def _clean(text: object, field: str, *, limit: int, required: bool) -> str:
    if not isinstance(text, str):
        raise NewsError(f"{field}: expected text")
    value = unicodedata.normalize("NFC", _SPACE.sub(" ", text)).strip()
    if required and not value:
        raise NewsError(f"{field}: must not be empty")
    if len(value) > limit:
        raise NewsError(f"{field}: longer than {limit} characters")
    return value


def _tickers(values: Iterable[object]) -> tuple[str, ...]:
    out = set()
    for raw in values:
        if not isinstance(raw, str):
            raise NewsError(f"tickers: {raw!r} is not text")
        ticker = raw.strip().upper()
        if not ticker:
            continue
        if not _TICKER.match(ticker):
            raise NewsError(f"tickers: {raw!r} must match {_TICKER.pattern}")
        out.add(ticker)
    return tuple(sorted(out))


def make_item(
    headline: str,
    source: str,
    published_at: str | datetime,
    captured_at: str | datetime,
    *,
    summary: str = "",
    url: str = "",
    tickers: Iterable[str] = (),
    lang: str,
    tz: Any = None,
) -> NewsItem:
    """Validate and build an item.  ``lang`` is a two-letter code (``vi``, ``en``)."""
    head = _clean(headline, "headline", limit=MAX_HEADLINE, required=True)
    src = _clean(source, "source", limit=MAX_SOURCE, required=True)
    body = unicodedata.normalize("NFC", summary).strip() if isinstance(summary, str) else ""
    if not isinstance(summary, str):
        raise NewsError("summary: expected text")
    link = _clean(url, "url", limit=2000, required=False)
    if link and not link.startswith(("https://", "http://")):
        raise NewsError(f"url: {url!r} must start with https:// or http://")
    if not isinstance(lang, str) or not _LANG.match(lang):
        raise NewsError(f"lang: {lang!r} must be a two-letter code such as vi or en")
    published = parse_time(published_at, tz=tz, where="published_at")
    captured = parse_time(captured_at, tz=tz, where="captured_at")
    if captured < published:
        raise NewsError(
            f"captured_at {format_time(captured)} is before published_at "
            f"{format_time(published)}: an item cannot be captured before it was published "
            "(check the feed's time zone, or pass --captured-at)"
        )
    symbols = _tickers(tickers)
    pub = format_time(published)
    key = f"{normalise_headline(head)}\n{normalise_headline(src)}\n{pub}"
    content = {
        "headline": head,
        "summary": body,
        "source": src,
        "url": link,
        "published_at": pub,
        "tickers": list(symbols),
        "lang": lang,
    }
    return NewsItem(
        id=hashlib.sha256(key.encode("utf-8")).hexdigest()[:16],
        headline=head,
        summary=body,
        source=src,
        url=link,
        published_at=pub,
        captured_at=format_time(captured),
        tickers=symbols,
        lang=lang,
        sha256=hashlib.sha256(
            json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            )
        ).hexdigest(),
    )


def _dedupe_key(item: NewsItem) -> str:
    text = f"{normalise_headline(item.headline)}\n{normalise_headline(item.source)}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- store

_DDL = """
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    headline TEXT NOT NULL,
    summary TEXT NOT NULL,
    source TEXT NOT NULL,
    url TEXT NOT NULL,
    published_at TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    published_us INTEGER NOT NULL,
    captured_us INTEGER NOT NULL,
    lang TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    dedupe_key TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS items_captured ON items (captured_us);
CREATE INDEX IF NOT EXISTS items_published ON items (published_us);
CREATE INDEX IF NOT EXISTS items_dedupe ON items (dedupe_key, published_us);
CREATE TABLE IF NOT EXISTS item_tickers (
    item_id TEXT NOT NULL REFERENCES items (id) ON DELETE CASCADE,
    ticker TEXT NOT NULL,
    PRIMARY KEY (item_id, ticker)
);
CREATE INDEX IF NOT EXISTS item_tickers_ticker ON item_tickers (ticker);
"""


class NewsStore:
    """A SQLite news store.  Use as a context manager or call :meth:`close`."""

    def __init__(self, path: str | Path = ":memory:", *, create: bool = True) -> None:
        """Open (and with ``create``, create) the store at ``path``."""
        target = str(path)
        if target != ":memory:":
            file = Path(target).expanduser()
            if not create and not file.is_file():
                raise NewsError(f"{target}: no news store here; create one with `news ingest`")
            file.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._db = sqlite3.connect(target)
        except sqlite3.Error as exc:
            raise NewsError(f"{target}: cannot open the news store ({exc})") from None
        try:
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            foreign = (
                version == 0
                and self._db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' LIMIT 1"
                ).fetchone()
            )
        except sqlite3.DatabaseError:
            self._db.close()
            raise NewsError(f"{target}: not a VietQuant news store") from None
        if foreign or version not in (0, _SCHEMA_VERSION):
            self._db.close()
            raise NewsError(f"{target}: not a VietQuant news store (version {version})")
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_DDL)
        self._db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
        self._db.commit()

    def __enter__(self) -> NewsStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------------ writing

    def _insert(self, item: NewsItem, window: timedelta) -> bool:
        key = _dedupe_key(item)
        pub = _micros(item.published)
        span = int(window.total_seconds() * 1_000_000)
        hit = self._db.execute(
            "SELECT 1 FROM items WHERE (dedupe_key = ? AND published_us BETWEEN ? AND ?) "
            "OR id = ? LIMIT 1",
            (key, pub - span, pub + span, item.id),
        ).fetchone()
        if hit:
            return False
        self._db.execute(
            "INSERT INTO items (id, headline, summary, source, url, published_at, captured_at, "
            "published_us, captured_us, lang, sha256, dedupe_key) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                item.id,
                item.headline,
                item.summary,
                item.source,
                item.url,
                item.published_at,
                item.captured_at,
                pub,
                _micros(item.captured),
                item.lang,
                item.sha256,
                key,
            ),
        )
        self._db.executemany(
            "INSERT INTO item_tickers (item_id, ticker) VALUES (?, ?)",
            [(item.id, t) for t in item.tickers],
        )
        return True

    def add_many(
        self, items: Iterable[NewsItem], *, dedupe_window: timedelta = DEFAULT_DEDUPE_WINDOW
    ) -> AddResult:
        """Insert items atomically (all or none); duplicates are counted, not stored."""
        if dedupe_window < timedelta(0):
            raise NewsError("dedupe_window: must not be negative")
        added = duplicates = 0
        try:
            with self._db:
                for item in items:
                    if self._insert(item, dedupe_window):
                        added += 1
                    else:
                        duplicates += 1
        except sqlite3.Error as exc:
            raise NewsError(f"news store write failed ({exc})") from None
        return AddResult(added, duplicates)

    def add(self, item: NewsItem, *, dedupe_window: timedelta = DEFAULT_DEDUPE_WINDOW) -> bool:
        """Insert one item; ``False`` when it is a duplicate."""
        return self.add_many([item], dedupe_window=dedupe_window).added == 1

    # ------------------------------------------------------------------ reading

    def _rows(self, where: str, params: list[Any], tail: str = "") -> list[NewsItem]:
        rows = self._db.execute(
            "SELECT id, headline, summary, source, url, published_at, captured_at, lang, sha256, "
            "(SELECT group_concat(ticker, ',') FROM "
            " (SELECT ticker FROM item_tickers t WHERE t.item_id = items.id ORDER BY ticker)) "
            f"FROM items {where} {tail}",
            params,
        ).fetchall()
        return [
            NewsItem(
                id=r[0],
                headline=r[1],
                summary=r[2],
                source=r[3],
                url=r[4],
                published_at=r[5],
                captured_at=r[6],
                tickers=tuple(sorted(r[9].split(","))) if r[9] else (),
                lang=r[7],
                sha256=r[8],
            )
            for r in rows
        ]

    def query(
        self,
        as_of: str | datetime | date | None = None,
        *,
        since: str | datetime | date | None = None,
        tickers: Sequence[str] | None = None,
        source: str | None = None,
        lang: str | None = None,
        limit: int | None = None,
        tz: Any = None,
    ) -> list[NewsItem]:
        """Items known at ``as_of`` (``captured_at <= as_of``; none means no cut-off), oldest
        published first.  ``since`` keeps items published at or after it.  ``tickers`` keeps
        items tagged with any of them.  ``limit`` keeps the *most recent* items by publication
        time (still returned oldest first)."""
        clauses: list[str] = []
        params: list[Any] = []
        if as_of is not None:
            clauses.append("captured_us <= ?")
            params.append(_micros(parse_as_of(as_of, tz=tz)))
        if since is not None:
            clauses.append("published_us >= ?")
            params.append(_micros(_floor(since, tz)))
        if source is not None:
            clauses.append("source = ?")
            params.append(source)
        if lang is not None:
            clauses.append("lang = ?")
            params.append(lang)
        if tickers is not None:
            wanted = _tickers(tickers)
            if not wanted:
                return []
            marks = ",".join("?" * len(wanted))
            clauses.append(f"id IN (SELECT item_id FROM item_tickers WHERE ticker IN ({marks}))")
            params.extend(wanted)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise NewsError("limit: a positive whole number")
            params.append(limit)
            rows = self._rows(where, params, "ORDER BY published_us DESC, id DESC LIMIT ?")
            return sorted(rows, key=lambda i: (i.published_at, i.id))
        return self._rows(where, params, "ORDER BY published_us, id")

    def get(self, item_id: str) -> NewsItem | None:
        rows = self._rows("WHERE id = ?", [item_id])
        return rows[0] if rows else None

    def count(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM items").fetchone()[0])

    def stats(
        self, as_of: str | datetime | date | None = None, *, tz: Any = None
    ) -> dict[str, Any]:
        """Counts and ranges of what is known at ``as_of`` (all items when None)."""
        items = self.query(as_of, tz=tz)
        by_source: dict[str, int] = {}
        by_lang: dict[str, int] = {}
        tickers: dict[str, int] = {}
        for item in items:
            by_source[item.source] = by_source.get(item.source, 0) + 1
            by_lang[item.lang] = by_lang.get(item.lang, 0) + 1
            for t in item.tickers:
                tickers[t] = tickers.get(t, 0) + 1
        return {
            "as_of": None if as_of is None else format_time(parse_as_of(as_of, tz=tz)),
            "items": len(items),
            "first_published": min((i.published_at for i in items), default=None),
            "last_published": max((i.published_at for i in items), default=None),
            "first_captured": min((i.captured_at for i in items), default=None),
            "last_captured": max((i.captured_at for i in items), default=None),
            "sources": dict(sorted(by_source.items())),
            "languages": dict(sorted(by_lang.items())),
            "tickers": dict(sorted(tickers.items())),
            "untagged": sum(1 for i in items if not i.tickers),
        }


def _floor(value: str | datetime | date, tz: Any) -> datetime:
    """Start of the day for a bare date, else the instant itself."""
    if isinstance(value, datetime):
        return parse_time(value, tz=tz, where="since")
    text = value.isoformat() if isinstance(value, date) else str(value).strip()
    if len(text) == 10:
        try:
            day = date.fromisoformat(text)
        except ValueError:
            raise NewsError(f"since: {text!r} is not a real date") from None
        return datetime(day.year, day.month, day.day, tzinfo=tz or UTC).astimezone(UTC)
    return parse_time(text, tz=tz, where="since")
