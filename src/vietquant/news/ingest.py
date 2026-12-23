"""Read news items from JSONL, CSV and RSS/Atom files into a ``NewsStore``.

Formats (chosen by suffix: ``.jsonl``/``.ndjson``, ``.csv``, ``.xml``/``.rss``/``.atom``, or
``format=``):

* JSONL and CSV rows carry ``headline`` (alias ``title``), ``published_at`` (aliases
  ``published``, ``date``) and ``source`` (or the ``source=`` default), and optionally
  ``summary`` (``description``), ``url`` (``link``), ``tickers`` (a list, or text separated by
  commas, semicolons, ``|`` or spaces), ``lang`` and ``captured_at``.  The fields ``id`` and
  ``sha256`` of a stored item are accepted and ignored so ``news query --json`` output
  round-trips.  Any other field is an error.
* RSS 2.0, RSS 1.0 (RDF) and Atom 1.0 feeds: one item per ``<item>``/``<entry>``.  The source is
  the ``source=`` default, else the feed title.  An entry without a publication date is rejected;
  the capture time is never substituted for it.  HTML in titles and summaries is reduced to text.

Safety: XML with a DOCTYPE (and therefore any entity declaration, the vector of entity-expansion
attacks) is refused before any of it is interpreted.  Nothing here touches the network except
:func:`fetch_feed`, which is called only by ``vietquant news fetch URL``: one ``GET`` with a
timeout, a size cap and an explicit user agent.

Time: a timestamp needs a UTC offset (``Z`` counts) unless ``tz`` names the source's zone; RSS
dates (RFC 822) carry their own offset.  ``captured_at`` defaults to one instant per run (the
wall clock, or the ``captured_at`` argument for archives); a row's own ``captured_at`` wins.

Language: the row's ``lang``, else the ``lang=`` default, else the feed's declared language,
else a documented heuristic (``vi`` when the text has Vietnamese-only letters or tone marks such
as ``đ``, ``ơ``, ``ư``, ``ă``, a dot below or a hook above; otherwise ``en``).

Errors: with ``on_error="raise"`` (default) the first bad row raises :class:`NewsError` naming
it and nothing is stored; with ``"skip"`` bad rows are listed in the report and the rest are
stored.  Duplicates are counted, never silently merged (see :mod:`vietquant.news.store`).
"""

from __future__ import annotations

import csv
import email.utils
import html
import io
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from vietquant.core.jsonio import _json_lines
from vietquant.news.store import (
    DEFAULT_DEDUPE_WINDOW,
    NewsError,
    NewsItem,
    NewsStore,
    make_item,
    parse_time,
)

__all__ = [
    "DEFAULT_FETCH_BYTES",
    "FORMATS",
    "IngestReport",
    "detect_language",
    "fetch_feed",
    "ingest_bytes",
    "ingest_file",
    "parse_feed",
]

FORMATS = ("jsonl", "csv", "feed")
DEFAULT_FILE_BYTES = 64 * 1024 * 1024
DEFAULT_FETCH_BYTES = 2 * 1024 * 1024
_SUFFIX = {
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".csv": "csv",
    ".xml": "feed",
    ".rss": "feed",
    ".atom": "feed",
}
_ALIASES = {
    "title": "headline",
    "description": "summary",
    "link": "url",
    "published": "published_at",
    "date": "published_at",
}
_FIELDS = {
    "headline",
    "summary",
    "source",
    "url",
    "published_at",
    "captured_at",
    "tickers",
    "lang",
    "id",
    "sha256",
}
_TAGS = re.compile(r"<[^>]*>")
_SPLIT = re.compile(r"[,;|\s]+")
_VI_MARKS = {"\u031b", "\u0306", "\u0323", "\u0309"}  # horn, breve, dot below, hook above


@dataclass(frozen=True)
class IngestReport:
    rows: int
    added: int
    duplicates: int
    rejected: tuple[tuple[str, str], ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "added": self.added,
            "duplicates": self.duplicates,
            "rejected": [{"where": w, "reason": r} for w, r in self.rejected],
        }


# --------------------------------------------------------------------------- language


def detect_language(text: str) -> str:
    """``vi`` when ``text`` holds Vietnamese-only letters or tone marks, else ``en``."""
    decomposed = unicodedata.normalize("NFD", text)
    if any(ch in "đĐ" or ch in _VI_MARKS for ch in decomposed):
        return "vi"
    return "en"


# --------------------------------------------------------------------------- parsing


def _tickers_of(value: object, where: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [t for t in _SPLIT.split(value) if t]
    if isinstance(value, list) and all(isinstance(t, str) for t in value):
        return list(value)
    raise NewsError(f"{where}: tickers must be a list of text or separated text")


def _canonical(raw: Mapping[str, Any], where: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in raw.items():
        name = _ALIASES.get(key, key)
        if name not in _FIELDS:
            raise NewsError(f"{where}: unknown field {key!r}")
        if name in out:
            raise NewsError(f"{where}: field {name!r} given twice (alias {key!r})")
        out[name] = value
    return out


def _parse_jsonl(text: str) -> list[tuple[str, dict[str, Any]]]:
    rows = []
    for number, line in _json_lines(text):
        where = f"line {number}"
        try:
            raw = json.loads(line)
        except ValueError:
            raise NewsError(f"{where}: not valid JSON") from None
        if not isinstance(raw, dict):
            raise NewsError(f"{where}: expected a JSON object")
        rows.append((where, _canonical(raw, where)))
    return rows


def _parse_csv(text: str) -> list[tuple[str, dict[str, Any]]]:
    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader, None)
    if not header:
        raise NewsError("csv: the file is empty")
    for h in header:
        if _ALIASES.get(h.strip(), h.strip()) not in _FIELDS:
            raise NewsError(f"csv header: unknown column {h.strip()!r}")
    rows = []
    for row in reader:
        if not row:
            continue
        where = f"line {reader.line_num}"
        if len(row) != len(header):
            raise NewsError(f"{where}: expected {len(header)} columns, found {len(row)}")
        raw = {h.strip(): v for h, v in zip(header, row, strict=True) if v != ""}
        rows.append((where, _canonical(raw, where)))
    return rows


class _RefusingBuilder(ET.TreeBuilder):
    """Tree builder that refuses a DOCTYPE, hence every entity declaration."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise NewsError(
            "feed: contains a DOCTYPE declaration; refused (entity expansion is not supported)"
        )


def _local(tag: object) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _text_of(element: ET.Element, names: Sequence[str]) -> str | None:
    for wanted in names:
        for child in element:
            if _local(child.tag) == wanted:
                value = "".join(child.itertext()).strip()
                if value:
                    return value
    return None


def _plain_text(markup: str | None) -> str:
    if not markup:
        return ""
    return re.sub(r"\s+", " ", html.unescape(_TAGS.sub(" ", markup))).strip()


def _atom_link(entry: ET.Element) -> str:
    fallback = ""
    for child in entry:
        if _local(child.tag) != "link":
            continue
        href = child.get("href", "")
        if child.get("rel") in (None, "alternate"):
            return href
        fallback = fallback or href
    return fallback


def parse_feed(data: bytes) -> tuple[str, str, list[tuple[str, dict[str, Any]]]]:
    """``(feed title, feed language, rows)`` of an RSS 2.0, RSS 1.0 or Atom 1.0 document.

    Rows use the canonical field names; ``published_at`` is the raw date text (parsed later,
    RFC 822 or ISO 8601) and is absent when the entry has none.
    """
    parser = ET.XMLParser(target=_RefusingBuilder())
    try:
        parser.feed(data)
        root = parser.close()
    except ET.ParseError as exc:
        raise NewsError(f"feed: not well-formed XML ({exc})") from None
    kind = _local(root.tag)
    if kind == "rss":
        channel = next((c for c in root if _local(c.tag) == "channel"), None)
        if channel is None:
            raise NewsError("feed: RSS document has no <channel>")
        meta, entries = channel, [c for c in channel if _local(c.tag) == "item"]
    elif kind == "feed":
        meta, entries = root, [c for c in root if _local(c.tag) == "entry"]
    elif kind == "RDF":
        meta = next((c for c in root if _local(c.tag) == "channel"), root)
        entries = [c for c in root if _local(c.tag) == "item"]
    else:
        raise NewsError(f"feed: root element <{kind}> is not RSS or Atom")
    title = _plain_text(_text_of(meta, ["title"]))
    language = (
        _text_of(meta, ["language"]) or root.get("{http://www.w3.org/XML/1998/namespace}lang") or ""
    )
    rows = []
    for number, entry in enumerate(entries, 1):
        row: dict[str, Any] = {}
        head = _plain_text(_text_of(entry, ["title"]))
        if head:
            row["headline"] = head
        body = _plain_text(_text_of(entry, ["summary", "description", "encoded", "content"]))
        if body:
            row["summary"] = body
        link = _atom_link(entry) if kind == "feed" else (_text_of(entry, ["link"]) or "")
        if link:
            row["url"] = link
        stamp = _text_of(entry, ["published", "pubDate", "date", "updated"])
        if stamp:
            row["published_at"] = stamp
        rows.append((f"entry {number}", row))
    return title, language.strip().lower()[:2], rows


# --------------------------------------------------------------------------- ingest


def _moment(value: object, tz: Any, where: str) -> datetime:
    if isinstance(value, str):
        text = value.strip()
        try:
            return parse_time(text, tz=tz, where=where)
        except NewsError:
            if not re.search(r"[A-Za-z]{3},|\d{1,2} [A-Z][a-z]{2} \d{4}", text):
                raise
        try:
            parsed = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError):
            raise NewsError(f"{where}: {value!r} is not an ISO-8601 or RFC 822 date") from None
        return parse_time(parsed, tz=tz, where=where)
    raise NewsError(f"{where}: expected text")


def _match(text: str, symbols: Sequence[str]) -> list[str]:
    return [
        s for s in symbols if re.search(rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])", text)
    ]


def ingest_bytes(
    store: NewsStore,
    data: bytes,
    fmt: str,
    *,
    label: str = "input",
    source: str | None = None,
    lang: str | None = None,
    tickers: Iterable[str] = (),
    match_tickers: Sequence[str] = (),
    captured_at: datetime | None = None,
    tz: Any = None,
    dedupe_window: timedelta = DEFAULT_DEDUPE_WINDOW,
    on_error: str = "raise",
) -> IngestReport:
    """Parse ``data`` as ``fmt`` and store the items.  See the module docstring."""
    if fmt not in FORMATS:
        raise NewsError(f"format {fmt!r}: choose from {', '.join(FORMATS)}")
    if on_error not in ("raise", "skip"):
        raise NewsError("on_error: 'raise' or 'skip'")
    feed_title = feed_lang = ""
    if fmt == "feed":
        feed_title, feed_lang, rows = parse_feed(data)
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise NewsError(f"{label}: not UTF-8 text") from None
        rows = _parse_jsonl(text) if fmt == "jsonl" else _parse_csv(text)
    default_capture = captured_at if captured_at is not None else datetime.now(UTC)
    default_capture = parse_time(default_capture, where="captured_at")
    extra = list(tickers)
    symbols = [t.strip().upper() for t in match_tickers if t.strip()]
    items: list[NewsItem] = []
    rejected: list[tuple[str, str]] = []
    for where, raw in rows:
        spot = f"{label} {where}"
        try:
            head = raw.get("headline")
            if not isinstance(head, str) or not head.strip():
                raise NewsError("headline: missing")
            if "published_at" not in raw:
                raise NewsError(
                    "published_at: missing (the capture time is never used in its place)"
                )
            name = raw.get("source") or source or feed_title
            if not name:
                raise NewsError("source: missing (give a source column or --source)")
            summary = raw.get("summary", "")
            found = _match(f"{head} {summary}", symbols) if symbols else []
            language = raw.get("lang") or lang or feed_lang or detect_language(f"{head} {summary}")
            published = _moment(raw["published_at"], tz, "published_at")
            captured = (
                _moment(raw["captured_at"], tz, "captured_at")
                if raw.get("captured_at")
                else default_capture
            )
            items.append(
                make_item(
                    head,
                    name,
                    published,
                    captured,
                    summary=summary,
                    url=raw.get("url", ""),
                    tickers=[*extra, *found, *_tickers_of(raw.get("tickers"), "tickers")],
                    lang=language,
                )
            )
        except NewsError as exc:
            if on_error == "raise":
                raise NewsError(f"{spot}: {exc}") from None
            rejected.append((spot, str(exc)))
    result = store.add_many(items, dedupe_window=dedupe_window)
    return IngestReport(len(rows), result.added, result.duplicates, tuple(rejected))


def _detect_format(path: Path, fmt: str | None) -> str:
    if fmt is not None:
        return fmt
    found = _SUFFIX.get(path.suffix.lower())
    if found is None:
        raise NewsError(
            f"{path}: cannot tell the format from the suffix; use .jsonl, .csv, .xml or --format"
        )
    return found


def ingest_file(
    store: NewsStore,
    path: str | Path,
    *,
    format: str | None = None,
    max_bytes: int = DEFAULT_FILE_BYTES,
    **options: Any,
) -> IngestReport:
    """Ingest a local JSONL, CSV or RSS/Atom file; ``options`` are those of :func:`ingest_bytes`."""
    target = Path(path)
    fmt = _detect_format(target, format)
    try:
        with target.open("rb") as handle:
            data = handle.read(max_bytes + 1)
    except OSError:
        raise NewsError(f"{target}: cannot read the file") from None
    if len(data) > max_bytes:
        raise NewsError(f"{target}: larger than the {max_bytes}-byte limit")
    return ingest_bytes(store, data, fmt, label=target.name, **options)


# --------------------------------------------------------------------------- network


def _user_agent() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return f"VietQuant-news/{version('vietquant')} (research kit; explicit fetch)"
    except PackageNotFoundError:
        return "VietQuant-news/unknown (research kit; explicit fetch)"


def fetch_feed(
    url: str,
    *,
    timeout: float = 15.0,
    max_bytes: int = DEFAULT_FETCH_BYTES,
    user_agent: str | None = None,
) -> bytes:
    """Download one RSS/Atom document with a single ``GET``.

    Only ``http://`` and ``https://`` URLs are accepted.  The body is read at most ``max_bytes``
    long: a longer one (by ``Content-Length`` or by reading) raises instead of truncating.
    The URL's query string is left out of error messages because it may hold a key.
    """
    import http.client
    import urllib.error
    import urllib.request
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise NewsError("url: only http:// and https:// addresses can be fetched")
    if not timeout > 0 or max_bytes < 1:
        raise NewsError("timeout and max_bytes must be positive")
    shown = f"{parts.scheme}://{parts.netloc}{parts.path}"
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent or _user_agent(),
            "Accept": "application/rss+xml, application/atom+xml, application/xml;q=0.9, */*;q=0.1",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            declared = response.headers.get("Content-Length")
            if declared is not None and declared.isdigit() and int(declared) > max_bytes:
                raise NewsError(f"{shown}: response is {declared} bytes, over the {max_bytes} cap")
            body = response.read(max_bytes + 1)
            if response.length and len(body) <= max_bytes:  # read(n) takes a cut body as whole
                raise http.client.IncompleteRead(body, response.length)
    except urllib.error.HTTPError as exc:
        raise NewsError(f"{shown}: HTTP {exc.code}") from None
    except (OSError, http.client.HTTPException) as exc:
        reason = getattr(exc, "reason", exc)
        raise NewsError(f"{shown}: request failed ({reason})") from None
    if len(body) > max_bytes:
        raise NewsError(f"{shown}: response is over the {max_bytes}-byte cap; not stored")
    return body
