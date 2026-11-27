"""Vietnam National Statistics Office (NSO, formerly GSO): CPI, core inflation, IIP.

Source: ``nso.gov.vn`` (``gso.gov.vn`` redirects there).  The statistical database is not exposed as
a PX-Web API: ``/api/v1`` paths do not exist on ``nso.gov.vn`` (checked 2026-11-27).  What is
structured and reachable is the WordPress REST API of the site (``/wp-json/wp/v2``, listed in
the site's ``robots.txt`` as allowed apart from ``/wp-admin``) together with the Excel tables each
monthly release attaches:

1. ``posts?tags=883`` (CPI) or ``tags=872`` (industrial production) lists the release pages;
   ``date_gmt`` is the instant the page went public;
2. ``media?parent=<post id>`` lists the attachments of a release; the ``.xlsx`` holds the table;
3. the workbook is read with ``zipfile`` and ``xml.etree`` (size capped).

Series (all Vietnam, not seasonally adjusted):

``cpi_*``, ``gold_*``, ``usd_*``
    sheet ``Cả nước`` of the CPI workbook: index with base year 2024 = 100 (``*_index``; the base
    year is part of ``revision``), and the change in percent against the previous month
    (``*_mom``), the same month of the previous year (``*_yoy``), December of the previous year
    (``*_ytd``) and the average of the year to date against the same period of the previous year
    (``*_avg_yoy``).  The workbook gives each of these as an index with the comparison period =
    100; this provider stores ``value - 100`` so that all are plain percentages.
``core_cpi_*``
    sheet ``Lạm phát cơ bản``: core inflation (CPI excluding food and energy items and
    government-administered prices, as defined by GSO), already in percent.
``iip_*`` and ``iip_<group>_*``
    industrial production index, nationwide and for mining, manufacturing, electricity and water
    groups: ``*_index`` (monthly average of the base year = 100), ``*_mom``, ``*_yoy`` and
    ``*_ytd_yoy`` in percent.  A release carries every month of the year to date, so the earlier
    months are restatements; a value is emitted again only when it changed, with the release
    month as ``revision``.

Point-in-time: each point is dated by the release page's publication instant (``pit="vintage"``)
when that instant is plausible (after the period ends and within 60 days of it; the site was
migrated in 2019 and old pages carry migration dates, which are ignored).  Otherwise the sourced
calendar (:mod:`vietquant.macro.vn_calendar`) gives a ``pit="release"`` instant for 2025-12 to
2027-11, and the store estimates the rest.

The parsers check every header they use (titles, month and year, comparison periods, column
layout) and raise ``AdapterError`` naming the release on a mismatch; a release that cannot be
parsed is skipped with a warning, and the fetch raises if no release in the window parses.
Releases whose headers differ from every layout seen are refused, never guessed: in the live
scan of 2026-11-27 the CPI workbooks parsed from 2024-02 to 2026-10, the IIP workbooks from
2025-09 to 2026-10 except February 2026 (an extra base-year header) and August 2026 (the file
labels April as "Tháng 5"); older ones were not tried.  Rebasing changes index levels (CPI base
year 2019 in the September 2025 file, 2024 from November 2025; the IIP base year is not stated
in recent files), so use the
``*_yoy`` / ``*_mom`` series across a rebasing and treat ``*_index`` levels with care.

Terms: the site footer asks to cite "Cục Thống kê (www.gso.gov.vn)" when information is quoted
(https://www.nso.gov.vn/, footer read 2026-11-27); no other licence is stated.
"""

from __future__ import annotations

import io
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_end
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common
from vietquant.macro.vn_calendar import release_instant

__all__ = ["VnGso"]

_NAME = "vn_gso"
_API = "https://www.nso.gov.vn/wp-json/wp/v2"
_LICENSE = "Cục Thống kê (NSO/GSO) publications; cite 'Cục Thống kê (www.gso.gov.vn)'"
_MAX_XLSX = 20 * 1024 * 1024
_MAX_PART = 32 * 1024 * 1024
_MAX_JSON = 8 * 1024 * 1024
_DEFAULT_RELEASES = 12
_MAX_RELEASES = 36
_PLAUSIBLE_DAYS = 60
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"

# GSO publishes monthly data on the 3rd-6th of the following month and quarterly data with the
# package of the quarter's last month (calendar decisions 1367/QĐ-CTK, 03/QĐ-CTK, 802/QĐ-CTK:
# https://www.nso.gov.vn/lich-pho-bien-thong-tin/ , listed in vn_calendar.SOURCES); the latest
# scheduled day is the 6th, and a weekend moves it to Monday the 8th at worst.  Public holidays
# (the calendar footnote) can add more [unverified].
publication_lag = {"M": 8, "Q": 8}

_CPI_TAG = 883  # tag "cpi-vi": https://www.nso.gov.vn/wp-json/wp/v2/tags?search=cpi
_IIP_TAG = (
    872  # tag of "Chỉ số sản xuất công nghiệp" posts, read from posts?search=... on 2026-11-27
)

_MEASURES = {
    "index": ("index", "", "{what} index"),
    "mom": ("mom", "percent", "{what}, change on the previous month"),
    "yoy": ("yoy", "percent", "{what}, change on the same month of the previous year"),
    "ytd": ("ytd", "percent", "{what}, change on December of the previous year"),
    "avg_yoy": (
        "avg_yoy",
        "percent",
        "{what}, year-to-date average against the same period of the previous year",
    ),
}

_CPI_ITEMS = {
    # sheet label -> (code prefix, English name, Vietnamese name)
    "CHỈ SỐ GIÁ TIÊU DÙNG": ("cpi", "Consumer price index", "Chỉ số giá tiêu dùng"),
    "CHỈ SỐ GIÁ VÀNG": ("gold", "Gold price index", "Chỉ số giá vàng"),
    "CHỈ SỐ GIÁ ĐÔ LA MỸ": ("usd", "US dollar price index", "Chỉ số giá đô la Mỹ"),
}

_IIP_GROUPS = {
    "0": ("iip", "Industrial production index, whole industry", "Toàn quốc"),
    "B": ("iip_mining", "Industrial production index, mining and quarrying", "Khai khoáng"),
    "C": (
        "iip_manufacturing",
        "Industrial production index, manufacturing",
        "Công nghiệp chế biến, chế tạo",
    ),
    "D": (
        "iip_electricity",
        "Industrial production index, electricity, gas, steam and air conditioning",
        "Sản xuất và phân phối điện, khí đốt, nước nóng, hơi nước và điều hoà không khí",
    ),
    "E": (
        "iip_water",
        "Industrial production index, water supply, waste and sewage management",
        "Cung cấp nước; hoạt động quản lý và xử lý rác thải, nước thải",
    ),
}
_IIP_MEASURES = ("index", "mom", "yoy", "ytd_yoy")


def _meta(
    code: str,
    title: str,
    unit: str,
    concept: str,
    notes: tuple[str, ...],
    source_url: str,
) -> SeriesMeta:
    return SeriesMeta(
        provider=_NAME,
        code=code,
        title=title,
        frequency="M",
        unit=unit,
        area="VNM",
        concept=concept,
        seasonal="NSA",
        source_url=source_url,
        license=_LICENSE,
        notes=notes,
    )


_FRAGILE = "Excel parser; fragile if the workbook layout changes"
_CPI_URL = "https://www.nso.gov.vn/thong-ke-gia/"
_IIP_URL = "https://www.nso.gov.vn/cong-nghiep/"


def _catalog() -> dict[str, tuple[SeriesMeta, str]]:
    """code -> (meta, kind) with kind ``cpi``, ``core`` or ``iip``."""
    out: dict[str, tuple[SeriesMeta, str]] = {}
    for _label, (prefix, english, vietnamese) in _CPI_ITEMS.items():
        for measure, (suffix, unit, template) in _MEASURES.items():
            code = f"{prefix}_{suffix}"
            is_index = measure == "index"
            out[code] = (
                _meta(
                    code,
                    template.format(what=english),
                    "index, base year = 100" if is_index else unit,
                    "cpi_index"
                    if prefix == "cpi" and is_index
                    else "cpi_yoy"
                    if prefix == "cpi" and measure == "yoy"
                    else "",
                    (
                        _FRAGILE,
                        f"Vietnamese: {vietnamese}",
                        "release workbook gives an index with the comparison period = 100; "
                        "percent values are stored as index - 100",
                    )
                    if not is_index
                    else (
                        _FRAGILE,
                        f"Vietnamese: {vietnamese}",
                        "base year (currently 2024) is part of the point's revision",
                    ),
                    _CPI_URL,
                ),
                "cpi",
            )
    for measure in ("yoy", "mom", "avg_yoy"):
        code = f"core_cpi_{measure}"
        out[code] = (
            _meta(
                code,
                f"Core inflation, {_MEASURES[measure][2].split(', ', 1)[1]}",
                "percent",
                "core_cpi_yoy" if measure == "yoy" else "",
                (
                    _FRAGILE,
                    "Vietnamese: Lạm phát cơ bản (CPI loại trừ lương thực, thực phẩm, năng lượng "
                    "và các mặt hàng do Nhà nước quản lý, theo định nghĩa của Cục Thống kê)",
                ),
                _CPI_URL,
            ),
            "core",
        )
    for _key, (prefix, english, vietnamese) in _IIP_GROUPS.items():
        for measure in _IIP_MEASURES:
            code = f"{prefix}_{measure}"
            what = {
                "index": "monthly average of the base year = 100",
                "mom": "change on the previous month",
                "yoy": "change on the same month of the previous year",
                "ytd_yoy": "year to date against the same period of the previous year",
            }[measure]
            out[code] = (
                _meta(
                    code,
                    f"{english}, {what}",
                    "index, base-year monthly average = 100" if measure == "index" else "percent",
                    "industrial_production_yoy" if prefix == "iip" and measure == "yoy" else "",
                    (_FRAGILE, f"Vietnamese: Chỉ số sản xuất công nghiệp, {vietnamese}"),
                    _IIP_URL,
                ),
                "iip",
            )
    return out


_SERIES = _catalog()


# --- workbook reading ------------------------------------------------------------------------


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _column(ref: str) -> str:
    return re.match(r"[A-Z]+", ref).group(0)  # type: ignore[union-attr]


def _row(ref: str) -> int:
    return int(re.search(r"\d+", ref).group(0))  # type: ignore[union-attr]


def _col_index(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


class _Workbook:
    """Sheets of an xlsx as ``{cell reference: text}``; only what the parsers need."""

    def __init__(self, body: bytes, label: str) -> None:
        self.label = label
        if len(body) > _MAX_XLSX:
            raise AdapterError(f"{_NAME}: {label}: workbook larger than {_MAX_XLSX} bytes")
        try:
            self._zip = zipfile.ZipFile(io.BytesIO(body))
        except zipfile.BadZipFile:
            raise AdapterError(f"{_NAME}: {label}: attachment is not an xlsx workbook") from None
        self._strings: list[str] | None = None
        self.sheets: list[tuple[str, str, str]] = []  # (name, state, part path)
        self._index_sheets()

    def _part(self, name: str) -> ET.Element:
        try:
            info = self._zip.getinfo(name)
        except KeyError:
            raise AdapterError(f"{_NAME}: {self.label}: workbook part {name} missing") from None
        if info.file_size > _MAX_PART:
            raise AdapterError(f"{_NAME}: {self.label}: workbook part {name} too large")
        try:
            return ET.fromstring(self._zip.read(info))
        except ET.ParseError as exc:
            raise AdapterError(f"{_NAME}: {self.label}: {name} is not valid XML: {exc}") from None

    def _index_sheets(self) -> None:
        book = self._part("xl/workbook.xml")
        rels = {
            rel.get("Id"): rel.get("Target", "") for rel in self._part("xl/_rels/workbook.xml.rels")
        }
        for sheet in book.iter(f"{{{_NS['m']}}}sheet"):
            target = rels.get(sheet.get(_REL), "")
            path = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            self.sheets.append((_norm(sheet.get("name", "")), sheet.get("state", "visible"), path))

    def _shared(self) -> list[str]:
        if self._strings is None:
            try:
                root = self._part("xl/sharedStrings.xml")
            except AdapterError:
                self._strings = []
            else:
                self._strings = [
                    "".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t"))
                    for si in root.findall("m:si", _NS)
                ]
        return self._strings

    def cells(self, path: str) -> dict[str, str]:
        out: dict[str, str] = {}
        strings = self._shared()
        root = self._part(path)
        data = root.find("m:sheetData", _NS)
        if data is None:
            raise AdapterError(f"{_NAME}: {self.label}: sheet {path} has no data")
        for cell in data.iter(f"{{{_NS['m']}}}c"):
            ref = cell.get("r")
            kind = cell.get("t", "n")
            if ref is None:
                continue
            if kind == "inlineStr":
                text = "".join(t.text or "" for t in cell.iter(f"{{{_NS['m']}}}t"))
            else:
                value = cell.find("m:v", _NS)
                if value is None or value.text is None:
                    continue
                if kind == "s":
                    index = int(value.text)
                    if index >= len(strings):
                        raise AdapterError(f"{_NAME}: {self.label}: bad shared string index")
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
        raise AdapterError(f"{_NAME}: {self.label}: sheet {name or '(first visible)'} not found")


def _num(cells: dict[str, str], ref: str, label: str) -> Decimal:
    text = cells.get(ref)
    value = common.finite_decimal(text) if text is not None else None
    if value is None:
        raise AdapterError(f"{_NAME}: {label}: cell {ref} holds {text!r}, expected a number")
    return value


def _check(condition: bool, label: str, what: str) -> None:
    if not condition:
        raise AdapterError(
            f"{_NAME}: {label}: {what}; the workbook layout changed, parser needs an update"
        )


_PERIOD_TEXT = re.compile(r"^Tháng 0?(\d{1,2}) năm (\d{4})$")
_BASE_TEXT = re.compile(r"^Kỳ gốc năm (\d{4})$")


def _label(text: str) -> str:
    """A header cell with whitespace collapsed, ``năm2024`` spaced and ``Tháng 02`` unpadded."""
    text = re.sub(r"năm(?=\d)", "năm ", _norm(text))
    return re.sub(r"\bTháng 0(\d)\b", r"Tháng \1", text)


def _month_label(year: int, month: int) -> str:
    return f"Tháng {month} năm {year}"


def _previous(year: int, month: int) -> tuple[int, int]:
    return (year - 1, 12) if month == 1 else (year, month - 1)


def _title_period(cells: dict[str, str], rows: range, label: str) -> tuple[int, int]:
    for r in rows:
        match = _PERIOD_TEXT.match(_label(cells.get(f"A{r}", "")))
        if match:
            year, month = int(match.group(2)), int(match.group(1))
            _check(1 <= month <= 12, label, f"month {month} out of range")
            return year, month
    raise AdapterError(f"{_NAME}: {label}: no 'Tháng m năm yyyy' title; layout changed")


def _find_header(cells: dict[str, str], prefix: str, year: int, month: int, label: str) -> int:
    """Row whose column B reads ``<prefix> THÁNG m NĂM y SO VỚI`` (month with or without zero)."""
    wanted = f"{prefix} THÁNG {month} NĂM {year} SO VỚI"
    for r in range(4, 14):
        text = re.sub(r"\bTHÁNG 0(\d)\b", r"THÁNG \1", _label(cells.get(f"B{r}", "")).upper())
        if text == wanted:
            return r
    raise AdapterError(f"{_NAME}: {label}: no {wanted!r} header; the workbook layout changed")


def _columns(
    cells: dict[str, str], header: int, year: int, month: int, label: str, *, index: bool
) -> tuple[dict[str, str], int | None]:
    """Map measures to columns from the header rows; also the base year.

    Columns are identified by their text (the comparison month, ``Kỳ gốc năm``, ``Bình quân``),
    not by position: quarter-end releases add quarter columns and shift the others.  A column
    that matches two comparisons serves both (December: the same month of the previous year *is*
    December of the previous year; January: the previous month is that December).  The
    year-to-date average is the ``Bình quân`` column that is not a quarter-only average; January
    has none and its year-to-date average is the year-on-year change by definition.
    """
    py, pm = _previous(year, month)
    comparisons = (
        (_month_label(year - 1, month), "yoy"),
        (_month_label(year - 1, 12), "ytd"),
        (_month_label(py, pm), "mom"),
    )
    found: dict[str, str] = {}
    averages: list[tuple[str, str]] = []
    base: int | None = None
    for ref, text in cells.items():
        column = _column(ref)
        if column == "A":
            continue
        if _row(ref) == header + 1:
            heading = _label(text)
            matched = _BASE_TEXT.match(heading)
            if matched:
                base = int(matched.group(1))
                found["index"] = column
            for wanted, measure in comparisons:
                if heading == wanted:
                    _check(found.get(measure, column) == column, label, f"two {measure} columns")
                    found[measure] = column
        elif _row(ref) == header:
            heading = _label(text)
            if heading.startswith("Bình quân") and "so với" in heading and str(year) in heading:
                averages.append((column, heading))
    if len(averages) > 1:
        averages = [item for item in averages if "quý" not in item[1]]
    _check(len(averages) <= 1, label, f"year-to-date average columns: {averages}")
    if averages:
        found["avg_yoy"] = averages[0][0]
    elif month == 1 and "yoy" in found:
        found["avg_yoy"] = found["yoy"]
    needed = {"index", "yoy", "ytd", "mom", "avg_yoy"} if index else {"yoy", "mom", "avg_yoy"}
    missing = sorted(needed - set(found))
    _check(not missing, label, f"comparison columns not found for {missing}")
    return found, base


def parse_cpi_workbook(
    body: bytes, label: str = "CPI workbook"
) -> tuple[str, int, dict[str, Decimal]]:
    """``(period, base year, {code: value})`` for the CPI, gold and USD price index series."""
    cells = _Workbook(body, label).sheet("Cả nước")
    year, month = _title_period(cells, range(1, 9), label)
    _check(
        "CHỈ SỐ GIÁ TIÊU DÙNG" in _norm(" ".join(cells.get(f"A{r}", "") for r in range(1, 5))),
        label,
        "title does not name the consumer price index",
    )
    header = _find_header(cells, "CHỈ SỐ GIÁ", year, month, label)
    columns, base = _columns(cells, header, year, month, label, index=True)
    assert base is not None
    rows: dict[str, int] = {}
    for r in range(header + 2, header + 40):
        text = _norm(cells.get(f"A{r}", "")).upper()
        if text in _CPI_ITEMS and text not in rows:
            rows[text] = r
    _check(len(rows) == len(_CPI_ITEMS), label, f"item rows found: {sorted(rows)}")
    values: dict[str, Decimal] = {}
    for item, r in rows.items():
        prefix = _CPI_ITEMS[item][0]
        for measure, column in columns.items():
            raw = _num(cells, f"{column}{r}", label)
            values[f"{prefix}_{_MEASURES[measure][0]}"] = raw if measure == "index" else raw - 100
    return f"{year}-{month:02d}", base, values


def parse_core_workbook(body: bytes, label: str = "CPI workbook") -> tuple[str, dict[str, Decimal]]:
    """``(period, {code: value})`` for core inflation from sheet ``Lạm phát cơ bản``."""
    cells = _Workbook(body, label).sheet("Lạm phát cơ bản")
    year, month = _title_period(cells, range(1, 8), label)
    _check(
        any(_norm(cells.get(f"A{r}", "")).upper() == "LẠM PHÁT CƠ BẢN" for r in range(1, 6)),
        label,
        "title does not name core inflation",
    )
    header = _find_header(cells, "LẠM PHÁT CƠ BẢN", year, month, label)
    columns, _base = _columns(cells, header, year, month, label, index=False)
    row = next(
        (
            r
            for r in range(header + 2, header + 12)
            if _norm(cells.get(f"A{r}", "")).startswith("Lạm phát cơ bản theo thước đo")
        ),
        None,
    )
    _check(row is not None, label, "core inflation data row missing")
    assert row is not None
    return f"{year}-{month:02d}", {
        f"core_cpi_{measure}": _num(cells, f"{column}{row}", label)
        for measure, column in columns.items()
        if measure in ("yoy", "mom", "avg_yoy")
    }


def parse_iip_workbook(
    body: bytes, label: str = "IIP workbook"
) -> tuple[str, dict[str, dict[str, Decimal]]]:
    """``(release period, {code: {period: value}})``: every month of the year to date."""
    cells = _Workbook(body, label).sheet()
    title = _norm(cells.get("A1", ""))
    match = re.search(r"Chỉ số sản xuất công nghiệp Tháng (\d{1,2}) năm (\d{4})", title)
    _check(match is not None, label, f"A1 is {title!r}, expected the IIP title with month")
    assert match is not None
    month, year = int(match.group(1)), int(match.group(2))
    py, pm = _previous(year, month)
    row3 = sorted(
        (
            (_col_index(_column(ref)), _column(ref), _norm(text))
            for ref, text in cells.items()
            if _row(ref) == 3 and _col_index(_column(ref)) >= 3
        )
    )
    _check(
        len(row3) in (3, 4)
        and (len(row3) == 4 or month == 1)
        and "so với tháng bình quân năm" in row3[0][2],
        label,
        f"row 3 headers are {[t for _, _, t in row3]}",
    )
    mom, yoy = row3[1][1], row3[2][1]
    # January has no year-to-date column: one month, so it is the year-on-year change.
    ytd = row3[3][1] if len(row3) == 4 else yoy
    texts = {item[1]: re.sub(r"\b0(\d)\b", r"\1", item[2]) for item in row3}
    _check(
        f"Tháng {month}/{year}" in texts[mom] and f"tháng {pm}/{py}" in texts[mom],
        label,
        f"month-on-month header is {texts[mom]!r}",
    )
    _check(
        f"Tháng {month}/{year}" in texts[yoy] and "cùng kỳ" in texts[yoy],
        label,
        f"year-on-year header is {texts[yoy]!r}",
    )
    if len(row3) == 4:
        _check(
            f"{month} Tháng {year}" in texts[ytd] and "cùng kỳ" in texts[ytd],
            label,
            f"year-to-date header is {texts[ytd]!r}",
        )
    month_columns: list[tuple[int, str]] = []
    for ref, text in cells.items():
        if _row(ref) == 4:
            found = re.match(r"^Tháng (\d{1,2})(?:/\d{4})?$", _norm(text))
            if found:
                month_columns.append((int(found.group(1)), _column(ref)))
    month_columns.sort()
    _check(
        [n for n, _ in month_columns] == list(range(1, month + 1)),
        label,
        f"month columns are {[n for n, _ in month_columns]}, expected 1..{month}",
    )
    by_group: dict[str, int] = {}
    for r in range(5, 200):
        key = _norm(cells.get(f"A{r}", ""))
        if key in _IIP_GROUPS and key not in by_group and f"A{r}" in cells:
            name = _norm(cells.get(f"B{r}", ""))
            if key == "0" and name not in ("Toàn quốc", "Toàn ngành công nghiệp"):
                continue
            by_group[key] = r
    _check(
        set(by_group) == set(_IIP_GROUPS), label, f"industry group rows found: {sorted(by_group)}"
    )
    values: dict[str, dict[str, Decimal]] = {}
    for key, r in by_group.items():
        prefix = _IIP_GROUPS[key][0]
        values[f"{prefix}_index"] = {
            f"{year}-{n:02d}": _num(cells, f"{column}{r}", label) for n, column in month_columns
        }
        for measure, column in (("mom", mom), ("yoy", yoy), ("ytd_yoy", ytd)):
            values[f"{prefix}_{measure}"] = {
                f"{year}-{month:02d}": _num(cells, f"{column}{r}", label) - 100
            }
    return f"{year}-{month:02d}", values


# --- provider --------------------------------------------------------------------------------


class _Release:
    __slots__ = ("link", "post_id", "published", "title")

    def __init__(self, post_id: int, title: str, link: str, published: datetime) -> None:
        self.post_id = post_id
        self.title = title
        self.link = link
        self.published = published

    @property
    def label(self) -> str:
        return f"post {self.post_id} ({self.link})"


_CPI_TITLE = re.compile(r"^Chỉ số giá tiêu dùng.*chỉ số giá vàng", re.IGNORECASE)
_IIP_TITLE = re.compile(r"^Chỉ số sản xuất công nghiệp\b")


def _instant(
    indicator: str, period: str, published: datetime
) -> tuple[datetime, str] | tuple[None, str]:
    """When a release became public: its post time when plausible, else the sourced calendar."""
    end = period_end(period)
    posted = published.astimezone(UTC)
    if end <= posted.date() <= end + timedelta(days=_PLAUSIBLE_DAYS):
        return posted, "vintage"
    scheduled = release_instant(indicator, period)
    if scheduled is not None:
        return scheduled, "release"
    return None, ""


class VnGso:
    """Vietnam National Statistics Office: consumer prices and industrial production."""

    info = MacroProviderInfo(
        name=_NAME,
        title="Vietnam National Statistics Office (NSO/GSO)",
        coverage=(
            "CPI, gold and USD price indices, core inflation and the industrial production index "
            "from the monthly release workbooks, dated by the release page's publication time"
        ),
        areas=("VNM",),
        requires_key=False,
        free_tier="public website and REST API, no key; 2 requests per second",
        terms_url="https://www.nso.gov.vn/",
        docs_url="https://www.nso.gov.vn/du-lieu-va-so-lieu-thong-ke/",
        license=_LICENSE,
        vintages=True,
        verified=(
            "keyless search and fetch of CPI, core CPI and IIP workbooks, 2026-11-27 "
            "(CPI releases 2024-02 to 2026-10, IIP 2025-09 to 2026-10 parse; some are refused)"
        ),
        notes=(
            "Excel parser; fragile if the workbook layout changes",
            "Not implemented: GDP, retail sales, trade and FDI (their release tables were not "
            "examined or have no structured file); use the CSV import path",
            "Release dates: vietquant.macro.vn_calendar (QĐ 1367/QĐ-CTK, 03/QĐ-CTK, 802/QĐ-CTK)",
        ),
    )

    publication_lag = publication_lag

    def __init__(self) -> None:
        self._limiter = RateLimiter(2.0)

    def _get(self, url: str, params: dict[str, Any] | None = None) -> bytes:
        return request(
            "GET",
            url,
            params=params,
            headers={"Accept": "*/*"},
            timeout=30.0,
            limiter=self._limiter,
        )

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        words = common.query_words(query)
        hits = [
            meta
            for meta, _kind in _SERIES.values()
            if common.matches(f"{meta.code} {meta.title} {' '.join(meta.notes)}", words)
        ]
        return hits[: max(limit, 0)]

    def _releases(
        self, kind: str, start: str | None, end: str | None, bodies: list[bytes]
    ) -> tuple[list[_Release], bool]:
        params: dict[str, Any] = {
            "tags": _IIP_TAG if kind == "iip" else _CPI_TAG,
            "per_page": 100,
            "orderby": "date",
            "order": "desc",
            "_fields": "id,date_gmt,link,title",
        }
        if start:
            params["after"] = f"{period_end(start).isoformat()}T00:00:00"
        if end:
            params["before"] = (
                f"{(period_end(end) + timedelta(days=_PLAUSIBLE_DAYS)).isoformat()}T00:00:00"
            )
        body = self._get(f"{_API}/posts", params)
        bodies.append(body)
        rows = common.load_json(body, f"{_NAME}: posts", max_bytes=_MAX_JSON)
        if not isinstance(rows, list):
            raise AdapterError(f"{_NAME}: posts: expected a JSON list")
        pattern = _IIP_TITLE if kind == "iip" else _CPI_TITLE
        found: list[_Release] = []
        for row in rows:
            try:
                title = _norm(re.sub(r"<[^>]+>", "", row["title"]["rendered"]))
                if not pattern.search(title):
                    continue
                published = datetime.fromisoformat(row["date_gmt"]).replace(tzinfo=UTC)
                found.append(_Release(int(row["id"]), title, str(row["link"]), published))
            except (KeyError, TypeError, ValueError):
                raise AdapterError(f"{_NAME}: posts: unexpected item shape") from None
        cap = _DEFAULT_RELEASES if not (start or end) else _MAX_RELEASES
        truncated = len(found) > cap
        return list(reversed(found[:cap])), truncated

    def _workbook(self, release: _Release, bodies: list[bytes]) -> bytes:
        body = self._get(
            f"{_API}/media",
            {"parent": release.post_id, "per_page": 20, "_fields": "id,mime_type,source_url"},
        )
        bodies.append(body)
        media = common.load_json(body, f"{_NAME}: media of {release.label}", max_bytes=_MAX_JSON)
        urls = [
            str(item["source_url"])
            for item in media
            if isinstance(item, dict)
            and "spreadsheetml" in str(item.get("mime_type", ""))
            and str(item.get("source_url", "")).startswith("https://www.nso.gov.vn/")
        ]
        if not urls:
            raise AdapterError(f"{_NAME}: {release.label}: no xlsx attachment")
        data = self._get(urls[0])
        bodies.append(data)
        return data

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage(_NAME, vintage)
        entry = _SERIES.get(code)
        if entry is None:
            raise AdapterError(f"{_NAME}: unknown series {code!r}; use search()")
        meta, kind = entry
        for bound in (start, end):
            if bound is not None:
                period_end(bound)
        bodies: list[bytes] = []
        warnings: list[str] = []
        releases, truncated = self._releases(kind, start, end, bodies)
        if truncated:
            warnings.append(
                f"more than {_DEFAULT_RELEASES if not (start or end) else _MAX_RELEASES} "
                "releases in the window; kept the most recent ones, narrow start/end for others"
            )
        indicator = "iip" if kind == "iip" else ("core_cpi" if kind == "core" else "cpi")
        points: list[MacroPoint] = []
        last: dict[str, Decimal] = {}
        parsed = 0
        for release in releases:
            try:
                data = self._workbook(release, bodies)
                if kind == "iip":
                    rel_period, table = parse_iip_workbook(data, release.label)
                    rows = table[code]
                    revision = rel_period
                    base = ""
                elif kind == "core":
                    rel_period, values = parse_core_workbook(data, release.label)
                    rows = {rel_period: values[code]}
                    revision = base = ""
                else:
                    rel_period, base_year, values = parse_cpi_workbook(data, release.label)
                    rows = {rel_period: values[code]}
                    revision = f"base-{base_year}" if code.endswith("_index") else ""
                    base = revision
            except AdapterError as exc:
                warnings.append(f"skipped {release.label}: {exc}")
                continue
            parsed += 1
            at, pit = _instant(indicator, rel_period, release.published)
            for period, value in sorted(rows.items()):
                if (start and period < start) or (end and period > end):
                    continue
                if kind == "iip" and last.get(period) == value:
                    continue
                last[period] = value
                label = revision if kind == "iip" else base
                points.append(MacroPoint(period, value, at, pit, label))
        if releases and not parsed:
            raise AdapterError(f"{_NAME}: no release in the window could be parsed: {warnings}")
        if not releases:
            warnings.append("no release page found in the window")
        citation = common.citation(
            _NAME,
            "/wp-json/wp/v2/posts",
            {"tags": _IIP_TAG if kind == "iip" else _CPI_TAG, "start": start, "end": end},
            bodies,
        )
        points.sort(key=lambda p: (p.period, p.available_at or datetime.min.replace(tzinfo=UTC)))
        return FetchResult(
            meta=meta, points=tuple(points), citation=citation, warnings=tuple(warnings)
        )
