"""Helpers shared by every macro provider.

Private to ``vietquant.macro.providers``.  Pure stdlib: nothing here touches the network, so each
provider keeps its own module-level ``request`` that tests can monkeypatch.

Where providers genuinely differ the helper takes an explicit parameter, or two clearly named
functions exist side by side.  The reason is stated on each one:

* ``in_range`` (period *overlaps* the bounds) and ``ends_in_range`` (period *ends inside* the
  bounds) answer different questions, and the aggregator providers' tests pin the second.
* ``bounds`` (date bounds, ``AdapterError``) and ``check_range`` (validation, ``MacroError``)
  keep the exception type each family of callers already raised.
* ``parse_decimal`` (strict: ``str``/``int``/``Decimal``) and ``to_decimal`` (lenient: also
  floats and thousands separators) keep what each provider family accepted as a number.
* ``load_json`` takes the size cap and the Decimal/gzip switches; ``decode_json`` is the
  exact-number variant (Decimal floats, gzip, larger cap) of the Asian providers.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta, tzinfo
from decimal import Decimal, InvalidOperation
from typing import Any

from vietquant.adapters.base import AdapterError
from vietquant.data.provenance import Citation
from vietquant.macro.model import (
    MacroError,
    MacroPoint,
    SeriesMeta,
    period_end,
    period_frequency,
    period_start,
)

#: Default cap (bytes) on a response body any provider parses; larger bodies are refused.
MAX_BODY = 50_000_000
#: Cap of ``decode_json`` (after decompression), for the Asian providers.
MAX_DECODED_BODY = 64 * 1024 * 1024

_MULTIPLIER = re.compile(r"(?:\b(\d+)\s+)?\b(thousand|million|billion|trillion)\b", re.IGNORECASE)
_WORD_POWER = {"thousand": 3, "million": 6, "billion": 9, "trillion": 12}


class _RefusingBuilder(ET.TreeBuilder):
    """Tree builder that refuses a DOCTYPE, hence every entity declaration."""

    def doctype(self, name: str, pubid: str | None, system: str | None) -> None:
        raise AdapterError("refusing XML with a DOCTYPE or entity declaration")


def parse_xml_no_dtd(raw: bytes) -> ET.Element:
    """The root element of ``raw`` (``ET.ParseError`` when it is not XML); a DOCTYPE raises
    ``AdapterError``.  The parser reports the declaration whatever the encoding or position, which
    a search of the leading bytes cannot (UTF-16 text, a long comment before the DOCTYPE)."""
    parser = ET.XMLParser(target=_RefusingBuilder())
    parser.feed(raw)
    return parser.close()


# -- periods and ranges -------------------------------------------------------------------


def utcnow() -> datetime:
    """The current UTC time; the one clock of the providers (tests patch it)."""
    return datetime.now(UTC)


def end_of_day(day: date, tz: tzinfo = UTC) -> datetime:
    """The last second of ``day`` in ``tz``, as a UTC instant (conservative stand-in for
    'published that day')."""
    return datetime.combine(day, time(23, 59, 59), tzinfo=tz).astimezone(UTC)


def add_months(day: date, months: int) -> date:
    total = day.year * 12 + day.month - 1 + months
    return date(total // 12, total % 12 + 1, 1)


def period_of(day: date, frequency: str) -> str:
    """Canonical period of ``day`` for a series of ``frequency`` (``A``, ``Q``, ``M``, else day).

    Quarter and month are those of the date, so a first-of-month (``2026-07-01``) and a
    month-end (``2026-09-30``) stamp both land in ``2026-Q3``.
    """
    if frequency == "A":
        return f"{day.year}"
    if frequency == "Q":
        return f"{day.year}-Q{(day.month - 1) // 3 + 1}"
    if frequency == "M":
        return f"{day.year}-{day.month:02d}"
    return day.isoformat()


def _month_end(day: date) -> bool:
    return (date.fromordinal(day.toordinal() + 1)).month != day.month


def infer_frequency(days: Sequence[date]) -> str | None:
    """Frequency (``A``, ``Q``, ``M``, ``W``, ``D``) implied by observation dates, else ``None``.

    Month, quarter and year series are recognised by dates that are all month ends or all
    first-of-month and by their spacing in months.  Needs at least two dates.
    """
    ordered = sorted(set(days))
    if len(ordered) < 2:
        return None
    anchored = all(d.day == 1 for d in ordered) or all(_month_end(d) for d in ordered)
    if anchored:
        index = [d.year * 12 + d.month for d in ordered]
        gaps = [b - a for a, b in zip(index, index[1:], strict=False)]
        if all(g % 12 == 0 for g in gaps) and len({d.month for d in ordered}) == 1:
            return "A"
        if all(g % 3 == 0 for g in gaps) and len({d.month % 3 for d in ordered}) == 1:
            return "Q"
        if min(gaps) >= 1:
            return "M"
    deltas = {(b - a).days for a, b in zip(ordered, ordered[1:], strict=False)}
    return "W" if deltas == {7} else "D"


def in_range(period: str, start: str | None, end: str | None) -> bool:
    """True when ``period`` *overlaps* ``[start, end]`` (canonical periods, either optional).

    A year therefore matches an ``end`` inside it.  See ``ends_in_range`` for the stricter test.
    """
    if start is not None and period_end(period) < period_start(start):
        return False
    return not (end is not None and period_start(period) > period_end(end))


def ends_in_range(period: str, start: str | None, end: str | None) -> bool:
    """True when ``period`` *ends* on or after ``start``'s first day and on or before ``end``'s
    last day (canonical periods, either optional).

    Unlike ``in_range`` a year does not match an ``end`` that falls inside it; the aggregator
    providers (World Bank, DBnomics, FRED, UN Comtrade) are tested against this rule.
    """
    last = period_end(period)
    if start is not None and last < period_start(start):
        return False
    return end is None or last <= period_end(end)


def check_range(start: str | None, end: str | None, *, ordered: bool = True) -> None:
    """Validate canonical ``start``/``end`` (raises ``MacroError``).

    With ``ordered`` (the default) also refuse ``start`` after ``end``; the Asian providers
    pass ``ordered=False`` because an inverted window there is simply empty.
    """
    for bound in (start, end):
        if bound is not None:
            period_frequency(bound)
    if ordered and start is not None and end is not None and period_start(start) > period_end(end):
        raise MacroError(f"start {start!r} is after end {end!r}")


def bounds(start: str | None, end: str | None) -> tuple[date | None, date | None]:
    """Calendar-day bounds of canonical ``start``/``end`` periods.

    ``MacroError`` for a malformed period, ``AdapterError`` for ``start`` after ``end`` (the
    national-source providers report that as a provider failure, not as bad input).
    """
    lo = period_start(start) if start else None
    hi = period_end(end) if end else None
    if lo and hi and lo > hi:
        raise AdapterError(f"start {start!r} is after end {end!r}")
    return lo, hi


def points_in_bounds(
    points: Iterable[MacroPoint], lo: date | None, hi: date | None
) -> tuple[MacroPoint, ...]:
    """Points whose period overlaps ``[lo, hi]``, in period order."""
    kept = [
        p
        for p in points
        if (lo is None or period_end(p.period) >= lo)
        and (hi is None or period_start(p.period) <= hi)
    ]
    return tuple(sorted(kept, key=lambda p: (period_end(p.period), p.period)))


# -- refusals and size caps ---------------------------------------------------------------


def check_vintage(provider: str, vintage: object, *, detail: str = "publishes no vintages") -> None:
    """Refuse a ``vintage=`` request for a provider that only serves its latest data."""
    if vintage is not None:
        raise AdapterError(f"{provider} {detail}; do not pass vintage=")


def check_size(body: bytes, what: str, max_bytes: int = MAX_BODY) -> None:
    """Refuse a response body longer than ``max_bytes``."""
    if len(body) > max_bytes:
        raise AdapterError(f"{what}: response larger than {max_bytes} bytes")


# -- parsing ------------------------------------------------------------------------------


def load_json(
    raw: bytes,
    what: str,
    *,
    max_bytes: int = MAX_BODY,
    decimal_floats: bool = False,
    gunzip: bool = False,
) -> Any:
    """Parse a JSON body; every failure is an ``AdapterError`` naming ``what``.

    ``decimal_floats`` reads non-integer numbers as ``Decimal`` from their literal text, so no
    value passes through binary floating point.  ``gunzip`` inflates a body the server
    compressed anyway; ``max_bytes`` bounds the body and its inflated form.
    """
    check_size(raw, what, max_bytes)
    if gunzip and raw[:2] == b"\x1f\x8b":
        raw = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw, max_bytes + 1)
        if len(raw) > max_bytes:
            raise AdapterError(f"{what}: decompressed response larger than {max_bytes} bytes")
    try:
        return json.loads(raw, parse_float=Decimal if decimal_floats else None)
    except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError
        raise AdapterError(f"{what}: invalid JSON ({exc})") from None


def decode_json(body: bytes, what: str) -> Any:
    """``load_json`` as the Asian providers use it: exact Decimals, gzip, 64 MiB cap."""
    return load_json(body, what, max_bytes=MAX_DECODED_BODY, decimal_floats=True, gunzip=True)


def finite_decimal(text: str) -> Decimal | None:
    """``Decimal(text)`` (surrounding whitespace allowed) or ``None`` when not a finite number."""
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def parse_decimal(text: object) -> Decimal | None:
    """Exact ``Decimal`` of a ``str``/``int``/``Decimal``; ``None`` for blanks, NA markers,
    floats and everything else (the national-source providers read text cells only)."""
    if isinstance(text, bool) or not isinstance(text, str | int | Decimal):
        return None
    return finite_decimal(str(text))


def to_decimal(value: object) -> Decimal | None:
    """A finite ``Decimal`` for a numeric cell: ``None`` for blanks, NA markers, booleans and
    text.  Floats are taken from their ``repr`` and strings may carry thousands commas."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value if value.is_finite() else None
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return finite_decimal(repr(value))
    if isinstance(value, str):
        return finite_decimal(value.strip().replace(",", ""))
    return None


def split_unit(unit: str) -> tuple[str, int]:
    """``("Yen", 8)`` for ``"100 million Yen"``: the unit text and the power-of-ten scale.

    Only a leading power-of-ten count and a ``thousand/million/billion/trillion`` word are
    read; any other unit text is returned unchanged with scale 0.
    """
    text = unit.strip()
    match = _MULTIPLIER.search(text)
    if match is None:
        return text, 0
    count = match.group(1)
    power = _WORD_POWER[match.group(2).lower()]
    if count is not None:
        digits = count.lstrip("0")
        if not digits or set(digits[1:]) - {"0"} or digits[0] != "1":
            return text, 0
        power += len(digits) - 1
    rest = (text[: match.start()] + " " + text[match.end() :]).split()
    return " ".join(rest), power


# -- search -------------------------------------------------------------------------------


def query_words(query: str) -> list[str]:
    """Lower-cased words of a search query."""
    return query.lower().split()


def matches(haystack: str, words: Sequence[str]) -> bool:
    """True when every word of a ``query_words`` list occurs in ``haystack``."""
    lowered = haystack.lower()
    return all(word in lowered for word in words)


def match_curated(query: str, entries: Sequence[SeriesMeta], limit: int) -> list[SeriesMeta]:
    """Entries whose code, title, concept, area or unit contain every word of ``query``.

    An exact code match comes first; an empty query lists the curated entries in order.
    """
    words = query_words(query)
    hits = [
        m for m in entries if matches(f"{m.code} {m.title} {m.concept} {m.area} {m.unit}", words)
    ]
    wanted = query.strip().lower()
    hits.sort(key=lambda m: m.code.lower() != wanted)
    return hits[: max(limit, 0)]


# -- provenance ---------------------------------------------------------------------------


def citation(
    source: str,
    endpoint: str,
    params: Mapping[str, Any],
    bodies: Iterable[bytes] = (),
    *,
    digest: Any = None,
    notes: Iterable[str] = (),
) -> Citation:
    """Citation whose ``content_hash`` is the SHA-256 of every raw response body in order.

    A caller that hashed bodies as they streamed passes its ``hashlib.sha256()`` object as
    ``digest`` instead of keeping the bodies.  ``endpoint`` must hold no secrets.
    """
    if digest is None:
        digest = hashlib.sha256()
        for body in bodies:
            digest.update(body)
    return Citation(
        source=source,
        endpoint=endpoint,
        params=dict(params),
        fetched_at=utcnow(),
        content_hash=digest.hexdigest(),
        notes=tuple(notes),
    )


# -- xlsx reading -------------------------------------------------------------------------

#: Cap (bytes) of an xlsx workbook and of one decompressed part of it.
MAX_XLSX = 20 * 1024 * 1024
MAX_XLSX_PART = 32 * 1024 * 1024
_SS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"


def col_letters(ref: str) -> str:
    """``"B"`` for the cell reference ``"B7"``."""
    match = re.match(r"[A-Z]+", ref)
    if match is None:
        raise AdapterError(f"bad cell reference {ref!r}")
    return match.group(0)


def row_number(ref: str) -> int:
    """``7`` for the cell reference ``"B7"``."""
    match = re.search(r"\d+", ref)
    if match is None:
        raise AdapterError(f"bad cell reference {ref!r}")
    return int(match.group(0))


def col_index(letters: str) -> int:
    """1-based column number of ``"A"``, ``"AB"``..."""
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def excel_date(serial: str) -> date | None:
    """The date of an Excel serial-number cell text (1900 date system), else ``None``."""
    number = finite_decimal(serial)
    if number is None or not 1 <= number < 3_000_000:
        return None
    return date(1899, 12, 30) + timedelta(days=int(number))


class Workbook:
    """Sheets of an xlsx as ``{cell reference: text}`` (stdlib ``zipfile`` + ``xml.etree``).

    Numeric cells keep their raw ``<v>`` text (exact; parse with ``finite_decimal``), shared and
    inline strings are resolved, boolean/error cells are skipped.  Parts holding a DOCTYPE or
    an entity declaration are refused; the workbook and every decompressed part are size capped.
    ``what`` prefixes every error.
    """

    def __init__(
        self,
        body: bytes,
        what: str,
        *,
        max_bytes: int = MAX_XLSX,
        max_part: int = MAX_XLSX_PART,
    ) -> None:
        self.what = what
        self._max_part = max_part
        if len(body) > max_bytes:
            raise AdapterError(f"{what}: workbook larger than {max_bytes} bytes")
        try:
            self._zip = zipfile.ZipFile(io.BytesIO(body))
        except zipfile.BadZipFile:
            raise AdapterError(f"{what}: not an xlsx workbook") from None
        self._strings: list[str] | None = None
        self.sheets: list[tuple[str, str, str]] = []  # (name, state, part path)
        self._index_sheets()

    def _part(self, name: str) -> ET.Element:
        try:
            info = self._zip.getinfo(name)
        except KeyError:
            raise AdapterError(f"{self.what}: workbook part {name} missing") from None
        if info.file_size > self._max_part:
            raise AdapterError(f"{self.what}: workbook part {name} too large")
        try:
            with self._zip.open(info) as handle:
                data = handle.read(self._max_part + 1)
        except (zipfile.BadZipFile, zlib.error, NotImplementedError, EOFError) as exc:
            raise AdapterError(f"{self.what}: cannot read {name}: {exc}") from None
        if len(data) > self._max_part:
            raise AdapterError(f"{self.what}: workbook part {name} too large")
        if b"<!DOCTYPE" in data or b"<!ENTITY" in data:  # the usual case, named plainly
            raise AdapterError(f"{self.what}: {name} holds a DOCTYPE or entity; refused")
        try:
            return parse_xml_no_dtd(data)
        except AdapterError:
            raise AdapterError(f"{self.what}: {name} holds a DOCTYPE or entity; refused") from None
        except ET.ParseError as exc:
            raise AdapterError(f"{self.what}: {name} is not valid XML: {exc}") from None

    def _index_sheets(self) -> None:
        book = self._part("xl/workbook.xml")
        rels = {
            rel.get("Id"): rel.get("Target", "")
            for rel in self._part("xl/_rels/workbook.xml.rels").iter(_PKG_REL)
        }
        for sheet in book.iter(f"{_SS}sheet"):
            target = rels.get(sheet.get(_REL_ID), "")
            path = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            name = unicodedata.normalize("NFC", " ".join(sheet.get("name", "").split()))
            self.sheets.append((name, sheet.get("state", "visible"), path))

    def _shared(self) -> list[str]:
        if self._strings is None:
            if "xl/sharedStrings.xml" not in self._zip.namelist():
                self._strings = []  # a workbook with inline strings only
            else:
                root = self._part("xl/sharedStrings.xml")
                self._strings = [
                    "".join(t.text or "" for t in si.iter(f"{_SS}t"))
                    for si in root.findall(f"{_SS}si")
                ]
        return self._strings

    def cells(self, path: str) -> dict[str, str]:
        """Cells of the worksheet part ``path`` as ``{reference: text}``."""
        out: dict[str, str] = {}
        strings = self._shared()
        data = self._part(path).find(f"{_SS}sheetData")
        if data is None:
            raise AdapterError(f"{self.what}: sheet {path} has no data")
        for cell in data.iter(f"{_SS}c"):
            ref = cell.get("r")
            kind = cell.get("t", "n")
            if ref is None:
                continue
            if kind == "inlineStr":
                text = "".join(t.text or "" for t in cell.iter(f"{_SS}t"))
            else:
                value = cell.find(f"{_SS}v")
                if value is None or value.text is None:
                    continue
                if kind == "s":
                    index = int(value.text)
                    if index >= len(strings):
                        raise AdapterError(f"{self.what}: bad shared string index")
                    text = strings[index]
                elif kind in ("n", "str"):
                    text = value.text
                else:
                    continue
            out[ref] = text
        return out

    def sheet(self, name: str | None = None) -> dict[str, str]:
        """Cells of the sheet called ``name`` or, without a name, of the first visible one."""
        for sheet_name, state, path in self.sheets:
            if (name is None and state == "visible") or sheet_name == name:
                return self.cells(path)
        raise AdapterError(f"{self.what}: sheet {name or '(first visible)'} not found")
