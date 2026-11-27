"""Offline tests for the keyless international providers: Bank of Canada, Bundesbank, Norges
Bank, Riksbank and the World Bank Pink Sheet.

Payloads in ``tests/fixtures/macro/intl_keyless`` have the real wire shapes with made-up values;
the Pink Sheet workbook is built in the test.  No network: each module's ``request`` is
monkeypatched.  Live checks run only with ``VIETQUANT_LIVE_MACRO=1``.
"""

from __future__ import annotations

import io
import os
import zipfile
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pytest

from vietquant.adapters.base import AdapterError
from vietquant.macro import sdmx
from vietquant.macro.providers import boc, riksbank, wb_commodities
from vietquant.macro.providers.boc import BocProvider
from vietquant.macro.providers.bundesbank import BundesbankProvider
from vietquant.macro.providers.norges import NorgesProvider
from vietquant.macro.providers.riksbank import RiksbankProvider
from vietquant.macro.providers.wb_commodities import WbCommoditiesProvider

FIXTURES = Path(__file__).parent / "fixtures" / "macro" / "intl_keyless"
LIVE = os.environ.get("VIETQUANT_LIVE_MACRO") == "1"
PROVIDERS = (
    BocProvider,
    BundesbankProvider,
    NorgesProvider,
    RiksbankProvider,
    WbCommoditiesProvider,
)


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


class Wire:
    """Fake ``request``: answers by URL substring (first match) and records every call."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, module: Any, routes: dict[str, bytes]
    ) -> None:
        self.routes = routes
        self.calls: list[dict[str, Any]] = []
        monkeypatch.setattr(module, "request", self)

    def __call__(self, method: str, url: str, **kwargs: Any) -> bytes:
        self.calls.append({"method": method, "url": url, **kwargs})
        for part, body in self.routes.items():
            if part in url:
                return body
        raise AssertionError(f"unexpected request {url}")


def values(result: Any) -> dict[str, Decimal]:
    return {p.period: p.value for p in result.points}


# --------------------------------------------------------------------------------------------
# every provider


@pytest.mark.parametrize("cls", PROVIDERS)
def test_provider_declarations(cls: Any) -> None:
    info = cls.info
    assert info.requires_key is False
    assert info.license
    assert info.terms_url.startswith("https://")
    assert cls.min_interval_s > 0
    assert cls.publication_lag
    assert set(cls.publication_lag) <= {"D", "W", "M", "Q", "A"}
    assert all(days > 0 for days in cls.publication_lag.values())


# --------------------------------------------------------------------------------------------
# Bank of Canada


def test_boc_fetch_daily_fx(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, boc, {"/observations/FXUSDCAD/json": fixture("boc_fx.json")})
    result = BocProvider().fetch("FXUSDCAD", start="2026-11-20", end="2026-11-25")
    assert result.meta.id == "boc:FXUSDCAD"
    assert (result.meta.frequency, result.meta.unit, result.meta.area) == (
        "D",
        "Canadian dollars per US dollar",
        "CAN",
    )
    assert values(result) == {
        "2026-11-20": Decimal("1.3987"),
        "2026-11-23": Decimal("1.4000"),
        "2026-11-25": Decimal("1.4101"),
    }
    assert "dropped 1 missing" in result.warnings[0]
    assert wire.calls[0]["params"] == {"start_date": "2026-11-20", "end_date": "2026-11-25"}
    assert result.citation.source == "boc"
    assert result.citation.endpoint == "/observations/FXUSDCAD/json"
    assert len(result.citation.content_hash) == 64


def test_boc_monthly_dates_become_months(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, boc, {"/observations/M.BCPI/json": fixture("boc_monthly.json")})
    result = BocProvider().fetch("M.BCPI")
    assert result.meta.frequency == "M"
    assert values(result) == {"2026-09": Decimal("746.57"), "2026-10": Decimal("730.98")}


def test_boc_search_and_group(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        boc,
        {
            "/lists/series/json": fixture("boc_series_list.json"),
            "/groups/": fixture("boc_group.json"),
        },
    )
    provider = BocProvider()
    hits = provider.search("overnight rate")
    assert [h.code for h in hits] == ["V39079"]
    assert [h.code for h in provider.search("bcpi")] == ["A.BCPI"]
    assert provider.search("bcpi")[0].frequency == "A"
    assert len([c for c in wire.calls if "/lists/series" in c["url"]]) == 1  # cached
    group = provider.group("FX_RATES_DAILY")
    assert [m.code for m in group] == ["FXAUDCAD", "FXEURCAD"]
    assert group[0].unit == "Canadian dollars per foreign currency unit"


def test_boc_refusals() -> None:
    provider = BocProvider()
    with pytest.raises(AdapterError):
        provider.fetch("FXUSDCAD", vintage=datetime.now(UTC))
    with pytest.raises(AdapterError):
        provider.fetch("../etc")
    with pytest.raises(AdapterError):
        provider.group("a/b")


# --------------------------------------------------------------------------------------------
# Bundesbank (SDMX, semicolon CSV)


def test_bundesbank_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, sdmx, {"/data/BBEX3/": fixture("bundesbank_bbex3.csv")})
    result = BundesbankProvider().fetch("BBEX3/D.USD.EUR.BB.AC.000", start="2026-11-01")
    call = wire.calls[0]
    assert call["url"] == (
        "https://api.statistiken.bundesbank.de/rest/data/BBEX3/D.USD.EUR.BB.AC.000"
    )
    assert call["params"] == {"startPeriod": "2026-11-01"}
    assert call["headers"]["Accept"] == "application/vnd.sdmx.data+csv;version=1.0.0"
    assert values(result) == {
        "2026-11-23": Decimal("1.1011"),
        "2026-11-25": Decimal("1.0935"),
        "2026-11-26": Decimal("1.0975"),
    }
    assert result.warnings == ("dropped 1 missing observations",)
    assert result.meta.title.startswith("Euro reference rate")
    assert (result.meta.frequency, result.meta.unit, result.meta.scale) == ("D", "USD", 0)


def test_bundesbank_search_and_flow_only_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, sdmx, {"/metadata/dataflow/BBK": fixture("bundesbank_dataflows.xml")})
    provider = BundesbankProvider()
    hits = provider.search("exchange rates")
    assert [h.code for h in hits] == ["BBK,BBEX3,1.0/all"]
    assert wire.calls[0]["url"].endswith("/metadata/dataflow/BBK")
    # a code taken from search results still yields a bare-flow data URL
    agency, flow, version, key = sdmx.parse_code(hits[0].code, provider.service)
    assert provider._data_url(agency, flow, version, "D.USD.EUR.BB.AC.000").endswith(
        "/rest/data/BBEX3/D.USD.EUR.BB.AC.000"
    )


def test_sdmx_delimiter_detection_keeps_comma_csv() -> None:
    comma = b"KEY,FREQ,TIME_PERIOD,OBS_VALUE\nA.B,D,2026-01-02,1.5\n"
    semicolon = b"KEY;FREQ;TIME_PERIOD;OBS_VALUE\nA.B;D;2026-01-02;1.5\n"
    for raw in (comma, semicolon):
        (series,) = sdmx.parse_data(raw, "csv")
        assert series.obs[0][:2] == ("2026-01-02", "1.5")


# --------------------------------------------------------------------------------------------
# Norges Bank


def test_norges_exchange_rate_per_hundred_units(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, sdmx, {"/data/NB,EXR/": fixture("norges_exr.csv")})
    result = NorgesProvider().fetch("EXR/B.HUF.NOK.SP", end="2026-11-25")
    assert wire.calls[0]["params"] == {"format": "csv", "endPeriod": "2026-11-25"}
    assert values(result) == {"2026-11-24": Decimal("2.8801"), "2026-11-25": Decimal("2.8794")}
    assert result.meta.frequency == "D"
    assert result.meta.unit == "NOK per 100 HUF"
    assert result.meta.scale == 0
    assert result.meta.title == "HUF/NOK exchange rate (SP)"


def test_norges_policy_rate_unit_is_percent(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, sdmx, {"/data/NB,IR/": fixture("norges_ir.csv")})
    result = NorgesProvider().fetch("IR/B.KPRA.SD.R")
    assert values(result) == {"2026-11-25": Decimal("4.25"), "2026-11-26": Decimal("4.5")}
    assert result.meta.unit == "Percent"


# --------------------------------------------------------------------------------------------
# Riksbank


def test_riksbank_fetch_exact_decimals(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        riksbank,
        {
            "/Series": fixture("riksbank_series.json"),
            "/Observations/SEKUSDPMI/": fixture("riksbank_obs.json"),
        },
    )
    result = RiksbankProvider().fetch("SEKUSDPMI", start="2026-11-20", end="2026-11-26")
    assert [c["url"].rsplit("/swea/v1", 1)[1] for c in wire.calls] == [
        "/Series",
        "/Observations/SEKUSDPMI/2026-11-20/2026-11-26",
    ]
    assert values(result) == {
        "2026-11-20": Decimal("10.20246"),
        "2026-11-23": Decimal("10.27288"),
        "2026-11-25": Decimal("10.27755"),
        "2026-11-26": Decimal("10.20729"),
    }
    assert result.meta.unit == "SEK per foreign currency unit"
    assert result.meta.title == "USD US, dollar"
    assert "dropped 1 missing observations" in result.warnings


def test_riksbank_defaults_start_to_first_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        riksbank,
        {"/Series": fixture("riksbank_series.json"), "/Observations/": b""},
    )
    result = RiksbankProvider().fetch("SECBREPOEFF")
    assert wire.calls[1]["url"].endswith("/Observations/SECBREPOEFF/1994-06-01")
    assert result.points == ()
    assert "no observations in the requested range" in result.warnings
    assert result.meta.unit == "Percent"


def test_riksbank_search_and_unknown_series(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, riksbank, {"/Series": fixture("riksbank_series.json")})
    provider = RiksbankProvider()
    assert [m.code for m in provider.search("policy")] == ["SECBREPOEFF"]
    assert [m.code for m in provider.search("usd")] == ["SEKUSDPMI"]
    assert any("closed" in n for n in provider.search("dem")[0].notes)
    with pytest.raises(AdapterError, match="unknown series"):
        provider.fetch("NOPE")


def test_riksbank_limiter_spaces_calls_for_five_per_minute() -> None:
    assert riksbank._LIMITER._interval >= 12.0


# --------------------------------------------------------------------------------------------
# World Bank Pink Sheet


def _cell(ref: str, value: str) -> str:
    try:
        Decimal(value)
    except ArithmeticError:
        return f'<c r="{ref}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
    return f'<c r="{ref}"><v>{value}</v></c>'


def workbook(rows: list[list[str]], sheet: str = "Monthly Prices") -> bytes:
    """A minimal xlsx whose single sheet holds ``rows`` (strings; numbers become numeric cells)."""
    letters = "ABCDEFGH"
    data = "".join(
        f'<row r="{n}">'
        + "".join(_cell(f"{letters[i]}{n}", v) for i, v in enumerate(row) if v != "")
        + "</row>"
        for n, row in enumerate(rows, start=1)
    )
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
            f'<sheet name="{sheet}" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{pkg}"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
            "</Relationships>",
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{main}"><sheetData>{data}</sheetData></worksheet>',
        )
    return buffer.getvalue()


PINK_ROWS = [
    ["World Bank Commodity Price Data (The Pink Sheet)"],
    ["monthly prices in nominal US dollars, 1960 to present"],
    [],
    ["Updated on November 03, 2026"],
    ["", "Crude oil, Brent", "Gold", "Groundnut oil **", "Natural gas index", "Brand new thing"],
    ["", "($/bbl)", "($/troy oz)", "($/mt)", "(2010=100)", "($/kg)"],
    ["2026M08", "90.9", "4228.000000000001", "…", "144.30000000000001", "1"],
    ["2026M09", "116.8", "4150", "1860", "167.7", "2"],
    ["2026M10", "125", "62.336333333330003", "1850", "182.7", "…"],
]
XLSX_URL = (
    "https://thedocs.worldbank.org/en/doc/aaaa1111bbbb2222-0050012026/related/"
    "CMO-Historical-Data-Monthly.xlsx"
)


def pink(monkeypatch: pytest.MonkeyPatch, rows: list[list[str]] | None = None) -> Wire:
    return Wire(
        monkeypatch,
        wb_commodities,
        {
            "worldbank.org/en/research/commodity-markets": fixture("wb_page.html"),
            "CMO-Historical-Data-Monthly.xlsx": workbook(rows or PINK_ROWS),
        },
    )


def test_wb_fetch_codes_units_and_exact_values(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = pink(monkeypatch)
    provider = WbCommoditiesProvider()
    gold = provider.fetch("GOLD", start="2026-09")
    assert [c["url"] for c in wire.calls] == [
        "https://www.worldbank.org/en/research/commodity-markets",
        XLSX_URL,
    ]
    assert (gold.meta.frequency, gold.meta.unit, gold.meta.title) == ("M", "USD/troy oz", "Gold")
    assert values(gold) == {"2026-09": Decimal("4150"), "2026-10": Decimal("62.3363333333")}
    assert "Updated on November 03, 2026" in gold.meta.notes
    assert gold.citation.endpoint.endswith("CMO-Historical-Data-Monthly.xlsx")
    # one download serves every later call
    brent = provider.fetch("CRUDE_BRENT")
    assert values(brent)["2026-08"] == Decimal("90.9")
    assert brent.meta.unit == "USD/bbl"
    assert len(wire.calls) == 2


def test_wb_missing_markers_footnotes_and_unknown_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    pink(monkeypatch)
    provider = WbCommoditiesProvider()
    oil = provider.fetch("GRNUT_OIL")  # header "Groundnut oil **"
    assert list(values(oil)) == ["2026-09", "2026-10"]
    index = provider.fetch("NGAS_INDEX")
    assert index.meta.unit == "Index 2010=100"
    assert values(index)["2026-08"] == Decimal("144.3")
    new = provider.fetch("C_BRAND_NEW_THING")
    assert list(values(new)) == ["2026-08", "2026-09"]
    assert [m.code for m in provider.search("gold")] == ["GOLD"]
    assert {m.code for m in provider.search("usd/bbl")} == {"CRUDE_BRENT"}
    with pytest.raises(AdapterError, match="unknown commodity"):
        provider.fetch("PLUTONIUM")


def test_wb_link_missing_and_404_name_the_page(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, wb_commodities, {"commodity-markets": b"<html>no link</html>"})
    with pytest.raises(AdapterError, match="commodity-markets"):
        WbCommoditiesProvider().fetch("GOLD")

    def gone(method: str, url: str, **kwargs: Any) -> bytes:
        if url.endswith(".xlsx"):
            raise AdapterError(f"{method} {url} failed with HTTP 404: ")
        return fixture("wb_page.html")

    monkeypatch.setattr(wb_commodities, "request", gone)
    with pytest.raises(AdapterError, match="404.*commodity-markets"):
        WbCommoditiesProvider().fetch("GOLD")


def test_wb_rejects_sheet_without_period_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    pink(monkeypatch, [["title"], ["", "Gold"], ["", "($/troy oz)"], ["notes only"]])
    with pytest.raises(AdapterError, match="period rows"):
        WbCommoditiesProvider().fetch("GOLD")


def test_wb_range_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    pink(monkeypatch)
    result = WbCommoditiesProvider().fetch("CRUDE_BRENT", start="2026-09", end="2026-09")
    assert list(values(result)) == ["2026-09"]
    assert len(result.points) == 1


# --------------------------------------------------------------------------------------------
# live (once, on demand)


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 to hit the real services")
@pytest.mark.parametrize(
    ("cls", "code"),
    [
        (BocProvider, "FXUSDCAD"),
        (BundesbankProvider, "BBEX3/D.USD.EUR.BB.AC.000"),
        (NorgesProvider, "EXR/B.USD.NOK.SP"),
        (RiksbankProvider, "SEKUSDPMI"),
        (WbCommoditiesProvider, "GOLD"),
    ],
)
def test_live_fetch(cls: Any, code: str) -> None:
    result = cls().fetch(code, start="2026-01")
    assert result.points
    assert all(isinstance(p.value, Decimal) for p in result.points)
