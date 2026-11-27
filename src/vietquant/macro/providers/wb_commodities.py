"""World Bank Commodity Price Data, the "Pink Sheet" monthly workbook, keyless.

Source: https://www.worldbank.org/en/research/commodity-markets .  The page links
``CMO-Historical-Data-Monthly.xlsx``, whose URL carries a hash that changes with each monthly
release (``.../doc/<hash>-<n>/related/CMO-Historical-Data-Monthly.xlsx``); an older link keeps
serving the old release, so a remembered URL would silently return stale prices.  This
provider therefore reads the page, picks the link and downloads the workbook (both cached per
provider instance).  If the page no longer contains the link, or the workbook answers 404, the
error names the page where the new link is found.

Sheet ``Monthly Prices``: rows 1-4 are titles (row 4: ``Updated on November 03, 2026``), row 5
the commodity names, row 6 the units (``($/bbl)``), then one row per month with the period in
column A as ``1960M01``.  ``…`` marks a missing value and is dropped.  Prices are nominal US
dollars.  Excel stores binary doubles, so a cell such as ``62.336333333330003`` is rounded to 12
significant digits (the source's own precision is far lower).

Series code: the commodity column, for example ``GOLD``, ``CRUDE_BRENT``, ``COPPER``,
``WHEAT_US_HRW``, ``PALM_OIL``.  The codes follow the World Bank's Pink Sheet series
naming where this author knows it; a column the table does not know (a new commodity) is coded
``C_<SLUG OF ITS NAME>``.  ``search`` lists every column of the current workbook.

Vintages: only the latest release is served; ``vintage=`` is refused.  Cached releases of the
file are not kept by the World Bank under a stable name.

Licence: CC BY 4.0, per the World Bank terms of use for datasets
(https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets): attribute the World Bank.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime
from decimal import Context, Decimal
from typing import ClassVar

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["WbCommoditiesProvider"]

_PAGE = "https://www.worldbank.org/en/research/commodity-markets"
_TERMS = "https://www.worldbank.org/en/about/legal/terms-of-use-for-datasets"
_LICENSE = "CC BY 4.0 (World Bank terms of use for datasets): attribute the World Bank"
_LINK = re.compile(
    r"https://thedocs\.worldbank\.org/en/doc/[0-9a-f]+-\d+/related/CMO-Historical-Data-Monthly\.xlsx"
)
_SHEET = "Monthly Prices"
_LIMITER = RateLimiter(1.0)
_PERIOD = re.compile(r"^(\d{4})M(\d{2})$")
_SIGNIFICANT = Context(prec=12)

#: Normalised column name -> code.  World Bank Pink Sheet naming where known.
_CODES = {
    "Crude oil, average": "CRUDE_PETRO",
    "Crude oil, Brent": "CRUDE_BRENT",
    "Crude oil, Dubai": "CRUDE_DUBAI",
    "Crude oil, WTI": "CRUDE_WTI",
    "Coal, Australian": "COAL_AUS",
    "Coal, South African": "COAL_SAFRICA",
    "Natural gas, US": "NGAS_US",
    "Natural gas, Europe": "NGAS_EUR",
    "Liquefied natural gas, Japan": "NGAS_JP",
    "Natural gas index": "NGAS_INDEX",
    "Cocoa": "COCOA",
    "Coffee, Arabica": "COFFEE_ARABIC",
    "Coffee, Robusta": "COFFEE_ROBUS",
    "Tea, avg 3 auctions": "TEA_AVG",
    "Tea, Colombo": "TEA_COLOMBO",
    "Tea, Kolkata": "TEA_KOLKATA",
    "Tea, Mombasa": "TEA_MOMBASA",
    "Coconut oil": "COCONUT_OIL",
    "Groundnuts": "GRNUT",
    "Fish meal": "FISH_MEAL",
    "Groundnut oil": "GRNUT_OIL",
    "Palm oil": "PALM_OIL",
    "Palm kernel oil": "PLMKRNL_OIL",
    "Soybeans": "SOYBEANS",
    "Soybean oil": "SOYBEAN_OIL",
    "Soybean meal": "SOYBEAN_MEAL",
    "Rapeseed oil": "RAPESEED_OIL",
    "Sunflower oil": "SUNFLOWER_OIL",
    "Barley": "BARLEY",
    "Maize": "MAIZE",
    "Sorghum": "SORGHUM",
    "Rice, Thai 5%": "RICE_05",
    "Rice, Thai 25%": "RICE_25",
    "Rice, Thai A.1": "RICE_A1",
    "Rice, Viet Namese 5%": "RICE_05_VNM",
    "Wheat, US SRW": "WHEAT_US_SRW",
    "Wheat, US HRW": "WHEAT_US_HRW",
    "Banana, Europe": "BANANA_EU",
    "Banana, US": "BANANA_US",
    "Orange": "ORANGE",
    "Beef": "BEEF",
    "Chicken": "CHICKEN",
    "Lamb": "LAMB",
    "Shrimps, Mexican": "SHRIMP_MEX",
    "Sugar, EU": "SUGAR_EU",
    "Sugar, US": "SUGAR_US",
    "Sugar, world": "SUGAR_WLD",
    "Tobacco, US import u.v.": "TOBAC_US",
    "Logs, Cameroon": "LOGS_CMR",
    "Logs, Malaysian": "LOGS_MYS",
    "Sawnwood, Cameroon": "SAWNWD_CMR",
    "Sawnwood, Malaysian": "SAWNWD_MYS",
    "Plywood": "PLYWOOD",
    "Cotton, A Index": "COTTON_A_INDX",
    "Rubber, TSR20": "RUBBER_TSR20",
    "Rubber, RSS3": "RUBBER1_MYSG",
    "Phosphate rock": "PHOSROCK",
    "DAP": "DAP",
    "TSP": "TSP",
    "Urea": "UREA_EE_BULK",
    "Potassium chloride": "POTASH",
    "Aluminum": "ALUMINUM",
    "Iron ore, cfr spot": "IRON_ORE_SPOT",
    "Copper": "COPPER",
    "Lead": "LEAD",
    "Tin": "TIN",
    "Nickel": "NICKEL",
    "Zinc": "ZINC",
    "Gold": "GOLD",
    "Platinum": "PLATINUM",
    "Silver": "SILVER",
}


def _name(header: str) -> str:
    """Column name without footnote stars and extra blanks."""
    return " ".join(header.replace("*", " ").split())


def _code(name: str) -> str:
    known = _CODES.get(name)
    if known:
        return known
    return "C_" + re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")


def _unit(text: str) -> str:
    inner = text.strip().strip("()").strip()
    if inner.startswith("$/"):
        return "USD/" + inner[2:]
    if re.fullmatch(r"\d{4}=100", inner):
        return f"Index {inner}"
    return inner


class _Column:
    __slots__ = ("code", "name", "ref", "unit")

    def __init__(self, code: str, name: str, unit: str, ref: str) -> None:
        self.code, self.name, self.unit, self.ref = code, name, unit, ref


class _Book:
    """The parsed ``Monthly Prices`` sheet."""

    def __init__(
        self,
        url: str,
        body: bytes,
        updated: str,
        columns: dict[str, _Column],
        values: dict[str, dict[str, Decimal]],
    ) -> None:
        self.url, self.body, self.updated = url, body, updated
        self.columns, self.values = columns, values


def parse_pink_sheet(body: bytes, url: str) -> _Book:
    """Columns, units and monthly values of the ``Monthly Prices`` sheet (``AdapterError``)."""
    what = "wb_commodities: pink sheet"
    cells = common.Workbook(body, what).sheet(_SHEET)
    rows: dict[int, dict[str, str]] = {}
    for ref, text in cells.items():
        rows.setdefault(common.row_number(ref), {})[common.col_letters(ref)] = text
    first = min((r for r, row in rows.items() if _PERIOD.match(row.get("A", ""))), default=0)
    if first < 3:
        raise AdapterError(f"{what}: no 'YYYYMmm' period rows in sheet {_SHEET!r}")
    names, units = rows.get(first - 2, {}), rows.get(first - 1, {})
    columns: dict[str, _Column] = {}
    for letters, header in names.items():
        if letters == "A" or not header.strip():
            continue
        name = _name(header)
        code = _code(name)
        if code in columns:
            raise AdapterError(f"{what}: duplicate commodity code {code!r} ({name!r})")
        columns[code] = _Column(code, name, _unit(units.get(letters, "")), letters)
    if not columns:
        raise AdapterError(f"{what}: no commodity header row above row {first}")
    values: dict[str, dict[str, Decimal]] = {code: {} for code in columns}
    for number in sorted(r for r in rows if r >= first):
        row = rows[number]
        match = _PERIOD.match(row.get("A", ""))
        if match is None:
            continue
        period = f"{match.group(1)}-{match.group(2)}"
        for column in columns.values():
            value = common.finite_decimal(row.get(column.ref, ""))
            if value is not None:
                values[column.code][period] = _SIGNIFICANT.create_decimal(value)
    return _Book(url, body, " ".join(rows.get(4, {}).get("A", "").split()), columns, values)


class WbCommoditiesProvider:
    """World Bank Pink Sheet monthly commodity prices; no key."""

    info = MacroProviderInfo(
        name="wb_commodities",
        title="World Bank Commodity Price Data (Pink Sheet), monthly",
        coverage="monthly nominal USD prices: energy, metals, agriculture, fertilizers, gold",
        areas=("WLD",),
        requires_key=False,
        free_tier="keyless; one workbook of about 0.6 MB updated monthly",
        terms_url=_TERMS,
        docs_url=_PAGE,
        license=_LICENSE,
        env=(),
        vintages=False,
        verified="keyless search and fetch, 2026-11-27 (71 columns; GOLD, CRUDE_BRENT)",
        notes=(
            "code = commodity column (GOLD, CRUDE_BRENT, COPPER, WHEAT_US_HRW, PALM_OIL)",
            "units come from the sheet's unit row; the file URL is read from the Commodity page",
            "workbook (about 0.6 MB) is downloaded once per provider instance",
            "only the latest release is served; the 'Updated on' date is in the series notes",
        ),
    )

    #: The November 2026 workbook is stamped ``Updated on November 03, 2026`` and ends with
    #: 2026M10, so a month is public about three days after it ends; [unverified] seven days
    #: conservative (no published release calendar was read).
    publication_lag: ClassVar[Mapping[str, int]] = {"M": 7, "A": 400}
    #: The file changes once a month; six hours between downloads is a polite
    #: [unverified] floor.
    min_interval_s: ClassVar[float] = 21600.0

    def __init__(self, *, limiter: RateLimiter | None = None) -> None:
        self._limiter = limiter or _LIMITER
        self._book: _Book | None = None

    def __repr__(self) -> str:
        return "WbCommoditiesProvider()"

    def _get(self, url: str, what: str) -> bytes:
        try:
            raw = request(
                "GET", url, headers={"Accept": "*/*"}, timeout=120.0, limiter=self._limiter
            )
        except AdapterError as exc:
            if "HTTP 404" in str(exc):
                raise AdapterError(
                    f"{what} answered 404: the workbook link changes with each release; find the "
                    f"current 'Monthly prices' link on {_PAGE}"
                ) from None
            raise
        common.check_size(raw, what, common.MAX_XLSX)
        return raw

    def _load(self) -> _Book:
        if self._book is None:
            page = self._get(_PAGE, "wb_commodities: commodity markets page")
            links = _LINK.findall(page.decode("utf-8", "replace"))
            if not links:
                raise AdapterError(
                    "wb_commodities: no CMO-Historical-Data-Monthly.xlsx link on "
                    f"{_PAGE}; the page layout changed, find the monthly prices workbook there"
                )
            url = links[0]
            self._book = parse_pink_sheet(self._get(url, "wb_commodities: workbook"), url)
        return self._book

    def _meta(self, book: _Book, column: _Column) -> SeriesMeta:
        notes = [f"column {column.name!r}", f"workbook {book.url}"]
        if book.updated:
            notes.append(book.updated)
        return SeriesMeta(
            provider="wb_commodities",
            code=column.code,
            title=column.name,
            frequency="M",
            unit=column.unit,
            concept={"GOLD": "gold_usd", "CRUDE_BRENT": "brent_usd"}.get(column.code, ""),
            source_url=_PAGE,
            license=_LICENSE,
            notes=tuple(notes),
        )

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        words = common.query_words(query)
        if not words or limit < 1:
            return []
        book = self._load()
        return [
            self._meta(book, column)
            for column in book.columns.values()
            if common.matches(f"{column.code} {column.name} {column.unit}", words)
        ][:limit]

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage("wb_commodities", vintage)
        lo, hi = common.bounds(start, end)
        book = self._load()
        column = book.columns.get(code)
        if column is None:
            raise AdapterError(
                f"wb_commodities: unknown commodity code {code!r}; search() lists them"
            )
        points = common.points_in_bounds(
            (MacroPoint(period, v) for period, v in book.values[code].items()), lo, hi
        )
        warnings = [] if points else ["no observations in the requested range"]
        citation = common.citation(
            "wb_commodities",
            book.url.removeprefix("https://thedocs.worldbank.org"),
            {"sheet": _SHEET, "column": column.name},
            [book.body],
            notes=(book.updated,) if book.updated else (),
        )
        return FetchResult(self._meta(book, column), points, citation, tuple(warnings))
