"""Offline tests for the keyless US providers: NY Fed, Fed DDP, Philadelphia Fed RTDSM, Cboe and
the Treasury daily par yield curve.

Fixtures under ``tests/fixtures/macro/us_keyless`` have the real response shapes with made-up
values (the workbooks are built here).  No network: ``request`` is monkeypatched in each provider
module.  Live checks run only with ``VIETQUANT_LIVE_MACRO=1``.
"""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FREQUENCIES, SeriesMeta
from vietquant.macro.providers import _common as common
from vietquant.macro.providers import cboe, fed, nyfed, philfed, treasury

FIXTURES = Path(__file__).parent / "fixtures" / "macro" / "us_keyless"
LIVE = os.environ.get("VIETQUANT_LIVE_MACRO") == "1"
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
PROVIDERS = (
    nyfed.NyFedProvider,
    fed.FedProvider,
    philfed.PhilFedProvider,
    cboe.CboeProvider,
    treasury.TreasuryProvider,
)


def raw(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def patch(monkeypatch: pytest.MonkeyPatch, module: Any, *bodies: bytes) -> list[SimpleNamespace]:
    """Replace ``module.request`` with a fake serving ``bodies`` in order; returns its call log."""
    queue = list(bodies)
    calls: list[SimpleNamespace] = []

    def fake(method: str, url: str, **kwargs: Any) -> bytes:
        calls.append(SimpleNamespace(method=method, url=url, **kwargs))
        return queue.pop(0)

    monkeypatch.setattr(module, "request", fake)
    monkeypatch.setattr(common, "utcnow", lambda: NOW)
    return calls


def periods(result: Any) -> list[str]:
    return [p.period for p in result.points]


def values(result: Any) -> list[Decimal]:
    return [p.value for p in result.points]


# -- every provider ------------------------------------------------------------------------


@pytest.mark.parametrize("cls", PROVIDERS)
def test_provider_facts(cls: Any) -> None:
    provider = cls()
    assert isinstance(provider.min_interval_s, float) and provider.min_interval_s > 0
    assert provider.publication_lag
    assert set(provider.publication_lag) <= set(FREQUENCIES)
    assert provider.info.requires_key is False
    assert provider.info.terms_url.startswith("https://")
    hits = provider.search("a", limit=500)
    assert all(isinstance(m, SeriesMeta) and m.provider == provider.info.name for m in hits)


# -- NY Fed ---------------------------------------------------------------------------------


def test_nyfed_sofr_release_times_holidays_and_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, nyfed, raw("nyfed_sofr.json"))
    result = nyfed.NyFedProvider().fetch("SOFR")
    assert periods(result) == ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25"]
    assert values(result) == [Decimal("3.91"), Decimal("3.92"), Decimal("3.94"), Decimal("3.95")]
    assert all(
        str(v) == s for v, s in zip(values(result), ["3.91", "3.92", "3.94", "3.95"], strict=True)
    )
    assert {p.pit for p in result.points} == {"release"}
    # Friday -> Monday 08:00 ET (+1 h) = 14:00 UTC in November; Tuesday -> Wednesday.
    assert result.points[0].available_at == datetime(2026, 11, 23, 14, tzinfo=UTC)
    assert result.points[2].available_at == datetime(2026, 11, 25, 14, tzinfo=UTC)
    # Wednesday before Thanksgiving, revised: Friday 14:30 ET (+1 h) = 20:30 UTC.
    assert result.points[3].available_at == datetime(2026, 11, 27, 20, 30, tzinfo=UTC)
    assert calls[0].url.endswith("/api/rates/secured/sofr/search.json")
    assert calls[0].params == {"startDate": "2018-04-02", "endDate": "2026-11-27"}
    assert result.meta.id == "nyfed:SOFR"
    assert result.meta.unit == "percent"
    assert "newyorkfed.org" in result.meta.license
    assert result.citation.source == "nyfed"
    assert len(result.citation.content_hash) == 64


def test_nyfed_fields_window_and_vintage(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, nyfed, raw("nyfed_sofr.json"), raw("nyfed_sofr.json"))
    volume = nyfed.NyFedProvider().fetch("sofr:volume", start="2026-11-21", end="2026-11-24")
    assert calls[0].params == {"startDate": "2026-11-21", "endDate": "2026-11-24"}
    assert periods(volume) == ["2026-11-23", "2026-11-24"]
    assert values(volume) == [Decimal("3173"), Decimal("3158")]
    assert (volume.meta.unit, volume.meta.scale) == ("USD", 9)
    asof = nyfed.NyFedProvider().fetch("SOFR:p25", vintage=datetime(2026, 11, 24, 15, tzinfo=UTC))
    assert periods(asof) == ["2026-11-20", "2026-11-23"]
    assert values(asof) == [Decimal("3.89"), Decimal("3.90")]
    with pytest.raises(AdapterError, match="timezone-aware"):
        nyfed.NyFedProvider().fetch("SOFR", vintage=datetime(2026, 11, 24))


def test_nyfed_unsecured_and_sofr_averages(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, nyfed, raw("nyfed_effr.json"), raw("nyfed_sofrai.json"))
    effr = nyfed.NyFedProvider().fetch("EFFR:target_high")
    assert calls[0].url.endswith("/unsecured/effr/search.json")
    assert calls[0].params["startDate"] == "2000-07-03"
    assert values(effr) == [Decimal("4.00"), Decimal("4.00")]
    # 09:00 ET stated + 1 h: Tuesday's EFFR is public Wednesday 10:00 ET = 15:00 UTC.
    assert effr.points[-1].available_at == datetime(2026, 11, 25, 15, tzinfo=UTC)
    index = nyfed.NyFedProvider().fetch("SOFRAI:index")
    assert values(index) == [Decimal("1.26839737"), Decimal("1.26853619")]
    # The averages and index are published on their value date.
    assert index.points[-1].available_at == datetime(2026, 11, 25, 14, tzinfo=UTC)


def test_nyfed_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = nyfed.NyFedProvider()
    for bad in ("XYZ", "SOFR:target_high", "SOFRAI:rate", "EFFR:p5"):
        with pytest.raises(AdapterError, match="nyfed"):
            provider.fetch(bad)
    patch(monkeypatch, nyfed, b'{"error": "nope"}', b"not json", b'{"refRates": []}')
    with pytest.raises(AdapterError, match="unexpected response"):
        provider.fetch("SOFR")
    with pytest.raises(AdapterError, match="invalid JSON"):
        provider.fetch("SOFR")
    empty = provider.fetch("SOFR")
    assert empty.points == () and empty.warnings


def test_nyfed_next_business_day() -> None:
    nbd = nyfed.next_business_day
    assert nbd(date(2026, 11, 20)) == date(2026, 11, 23)  # Friday
    assert nbd(date(2026, 11, 25)) == date(2026, 11, 27)  # Thanksgiving
    assert nbd(date(2026, 11, 10)) == date(2026, 11, 12)  # Veterans Day
    assert nbd(date(2026, 4, 2)) == date(2026, 4, 6)  # Good Friday
    assert nbd(date(2026, 7, 2)) == date(2026, 7, 6)  # 4 July is a Saturday, closed Friday
    assert nbd(date(2026, 6, 18)) == date(2026, 6, 22)  # Juneteenth
    assert nbd(date(2027, 12, 30)) == date(2028, 1, 3)  # 1 January 2028 is a Saturday
    assert nbd(date(2026, 5, 22)) == date(2026, 5, 26)  # Memorial Day
    # Easter in March (dateutil.easter: 2024-03-31, 2027-03-28): Good Friday 29 and 26 March
    assert nbd(date(2024, 3, 28)) == date(2024, 4, 1)
    assert nbd(date(2027, 3, 25)) == date(2027, 3, 29)


# -- Federal Reserve DDP -------------------------------------------------------------------


def test_fed_daily_series_params_and_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, fed, raw("fed_h15_daily.csv"))
    result = fed.FedProvider().fetch("H15/RIFSPFF_N.D", start="2026-11-20", end="2026-11-24")
    params = calls[0].params
    assert params["rel"] == "H15"
    assert params["series"] == hashlib.md5(b"H15/H15/RIFSPFF_N.D").hexdigest()
    assert (params["from"], params["to"], params["filetype"]) == ("", "", "csv")
    assert "type" not in params  # only package hashes carry type=package
    assert periods(result) == ["2026-11-20", "2026-11-22", "2026-11-24"]  # ND and blank dropped
    assert values(result) == [Decimal("3.88"), Decimal("3.88"), Decimal("3.89")]
    assert result.meta.code == "H15/RIFSPFF_N.D"
    assert (result.meta.frequency, result.meta.unit) == ("D", "percent per year")
    assert result.points[0].available_at is None
    assert result.citation.params["unique_identifier"] == "H15/H15/RIFSPFF_N.D"


def test_fed_unknown_series_metadata_from_header(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, fed, raw("fed_z1_quarterly.csv"), raw("fed_g17_monthly.csv"))
    z1 = fed.FedProvider().fetch("z1/FL154090005.Q")
    assert periods(z1) == ["2025-Q4", "2026-Q1", "2026-Q2"]
    assert values(z1)[0] == Decimal("142083262")
    assert (z1.meta.frequency, z1.meta.unit, z1.meta.scale) == ("Q", "USD", 6)
    g17 = fed.FedProvider().fetch("G17/IP_MARKET_GROUPS/IP.B50001.S")
    assert periods(g17) == ["2026-08", "2026-09", "2026-10"]
    assert g17.meta.frequency == "M"
    assert g17.meta.seasonal == "SA"
    assert g17.meta.code == "G17/IP_MARKET_GROUPS/IP.B50001.S"
    assert g17.meta.unit == "index, 2022 = 100"


def test_fed_weekly_range_filter_and_code_forms(monkeypatch: pytest.MonkeyPatch) -> None:
    caputl = raw("fed_g17_monthly.csv").replace(
        b"IP_MARKET_GROUPS/IP.B50001.S", b"CAPUTL/CAPUTL.B50001.S"
    )
    calls = patch(monkeypatch, fed, raw("fed_h15_weekly.csv"), caputl)
    weekly = fed.FedProvider().fetch("H15/RIFSPFF_N.WW", start="2026-11-10")
    assert periods(weekly) == ["2026-11-11", "2026-11-18"]
    assert weekly.meta.frequency == "W"
    assert calls[0].params["from"] == "" and calls[0].params["to"] == ""  # window applied locally
    # A curated G.17 name finds its dataset; the hash is that of the full identifier.
    fed.FedProvider().fetch("G17/CAPUTL.B50001.S")
    ident = "G17/CAPUTL/CAPUTL.B50001.S"
    assert calls[1].params["series"] == hashlib.md5(ident.encode()).hexdigest()


def test_fed_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = fed.FedProvider()
    for bad in ("H15", "ZZ/NAME", "H15/a b", "H15/x/y/z", "H15/../x"):
        with pytest.raises(AdapterError, match="^fed: "):  # refused before any request
            provider.fetch(bad)
    with pytest.raises(AdapterError, match="vintage"):
        provider.fetch("H15/RIFSPFF_N.D", vintage=NOW)
    waits: list[float] = []
    monkeypatch.setattr(fed.time, "sleep", waits.append)
    calls = patch(
        monkeypatch,
        fed,
        b"",
        raw("fed_h15_daily.csv"),  # a refused first request succeeds on the retry
        b"",
        b"  \n",
        b"<html><head><title>Error</title></head></html>",
        raw("fed_h15_weekly.csv"),
        b'"Series Description","x"\n"Unique Identifier: ","H15/H15/X"\n',
    )
    assert provider.fetch("H15/RIFSPFF_N.D").points
    assert len(calls) == 2 and waits == [10.0]
    with pytest.raises(AdapterError, match="empty response .* 2 tries"):
        provider.fetch("H15/RIFSPFF_N.D")
    assert waits == [10.0, 10.0]
    with pytest.raises(AdapterError, match="not a DDP CSV"):
        provider.fetch("H15/RIFSPFF_N.D")
    with pytest.raises(AdapterError, match="asked for"):
        provider.fetch("H15/RIFSPFF_N.D")  # the file holds the weekly series
    with pytest.raises(AdapterError, match="Time Period"):
        provider.fetch("H15/X")


def test_fed_search_curated_and_live_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = fed.FedProvider()
    calls = patch(monkeypatch, fed)
    curated = provider.search("treasury 10-year")
    assert [m.code for m in curated] == ["H15/RIFLGFCY10_N.B"]
    assert curated[0].concept == "gov_bond_10y"
    assert not calls
    patch(monkeypatch, fed, raw("fed_choose_g17.html"), raw("fed_package_g17.csv"))
    hits = provider.search("g17 capacity utilization", limit=10)
    codes = [m.code for m in hits]
    assert "G17/CAPUTL/CAPUTL.B50001.S" in codes
    assert all(m.provider == "fed" for m in hits)
    caput = next(m for m in hits if m.code == "G17/CAPUTL/CAPUTL.B50001.S")
    assert caput.unit == "percent"


def test_fed_catalog_reads_matching_packages_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, fed, raw("fed_choose_g17.html"), raw("fed_package_g17.csv"))
    hits = fed.FedProvider().search("g17 durable", limit=10)
    assert "G17/IP_DURABLE_GOODS_DETAIL/IP.N3.N" in [m.code for m in hits]
    # No package name contains "durable": every package is read, at most three.
    assert len(calls) <= 4
    assert calls[1].params["series"] in {"1" * 32, "2" * 32, "3" * 32}


# -- Cboe ----------------------------------------------------------------------------------


def test_cboe_ohlc_fields_and_range(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, cboe, raw("cboe_vix.csv"), raw("cboe_vix.csv"))
    close = cboe.CboeProvider().fetch("vix", start="2026-11-21")
    assert calls[0].url.endswith("/daily_prices/VIX_History.csv")
    assert periods(close) == ["2026-11-23", "2026-11-24", "2026-11-25"]
    assert values(close) == [Decimal("26.620000"), Decimal("26.360000"), Decimal("28.290000")]
    assert close.meta.unit == "index points"
    high = cboe.CboeProvider().fetch("VIX:high", end="2026-11-20")
    assert values(high) == [Decimal("22.250000")]
    assert "approval" in close.meta.license and "redistribut" in " ".join(close.meta.notes).lower()
    assert "redistribut" in " ".join(cboe.CboeProvider.info.notes).lower()


def test_cboe_single_column_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = cboe.CboeProvider()
    patch(monkeypatch, cboe, raw("cboe_vvix.csv"), raw("cboe_vix.csv"), b"", b"DATE,X\n")
    vvix = provider.fetch("VVIX", start="2026-01")
    assert values(vvix) == [Decimal("114.070000"), Decimal("115.380000")]
    with pytest.raises(AdapterError, match="unexpected header"):
        provider.fetch("SKEW")  # the file served here is the VIX one
    with pytest.raises(AdapterError, match="unexpected header"):
        provider.fetch("VVIX")
    with pytest.raises(AdapterError, match="unexpected header"):
        provider.fetch("VVIX")
    for bad in ("NOPE", "VVIX:high", "VIX:volume"):
        with pytest.raises(AdapterError, match="cboe"):
            provider.fetch(bad)
    with pytest.raises(AdapterError, match="vintage"):
        provider.fetch("VIX", vintage=NOW)


# -- Treasury daily par yield curve ---------------------------------------------------------


def test_treasury_yield_curve_years_and_tenors(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, treasury, raw("treasury_yc_2025.csv"), raw("treasury_yc_2026.csv"))
    result = treasury.TreasuryProvider().fetch("yield_curve/10 Yr", start="2025-12", end="2026-11")
    assert [c.url for c in calls] == [
        "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
        "daily-treasury-rates.csv/2025/all",
        "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
        "daily-treasury-rates.csv/2026/all",
    ]
    assert calls[0].params == {
        "type": "daily_treasury_yield_curve",
        "field_tdr_date_value": 2025,
    }
    assert periods(result) == [
        "2025-12-30",
        "2025-12-31",
        "2026-01-02",
        "2026-11-24",
        "2026-11-25",
    ]
    assert values(result)[-1] == Decimal("4.85")
    assert result.meta.id == "treasury:yield_curve/10 Yr"
    assert result.meta.concept == "gov_bond_10y" and result.meta.unit == "percent"
    assert result.citation.params["years"] == "2025-2026"


def test_treasury_yield_curve_blank_cells_and_new_tenor(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, treasury, raw("treasury_yc_2025.csv"))
    short = treasury.TreasuryProvider().fetch("yield_curve/1.5 Month", start="2025", end="2025")
    assert periods(short) == ["2025-12-30", "2025-12-31"]  # the 2025-01-31 cell is blank
    patch(monkeypatch, treasury, raw("treasury_yc_2025.csv"))
    twenty = treasury.TreasuryProvider().fetch("yield_curve/20 Yr", start="2025", end="2025")
    assert "2025-01-31" not in periods(twenty)  # "N/A" dropped


def test_treasury_yield_curve_default_window_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = treasury.TreasuryProvider()
    calls = patch(monkeypatch, treasury, *([raw("treasury_yc_2025.csv")] * 40))
    provider.fetch("yield_curve/2 Yr")
    assert len(calls) == 2026 - 1990 + 1  # every year since 1990
    for bad in ("yield_curve/", "yield_curve/ten year", "yield_curve/10 Yr;"):
        with pytest.raises(AdapterError, match="tenor"):
            provider.fetch(bad)
    patch(monkeypatch, treasury, raw("treasury_yc_2025.csv"), b"<html>no</html>")
    with pytest.raises(AdapterError, match="not a column"):
        provider.fetch("yield_curve/9 Yr", start="2025", end="2025")
    with pytest.raises(AdapterError, match="unexpected CSV header"):
        provider.fetch("yield_curve/10 Yr", start="2025", end="2025")
    with pytest.raises(AdapterError, match="vintage"):
        provider.fetch("yield_curve/10 Yr", vintage=NOW)


def test_treasury_search_finds_yield_curve() -> None:
    hits = treasury.TreasuryProvider().search("par yield 10 yr")
    assert [m.code for m in hits] == ["yield_curve/10 Yr"]
    assert "debt" not in " ".join(m.title.lower() for m in hits)


# -- shared xlsx reader and Philadelphia Fed -----------------------------------------------


def _col(n: int) -> str:
    letters = ""
    while n:
        n, rem = divmod(n - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def make_xlsx(
    rows: list[list[str | float | None]],
    *,
    name: str = "ROUTPUT",
    extra: dict[str, bytes] | None = None,
    sheet_state: str = "visible",
) -> bytes:
    """A minimal xlsx; strings go to sharedStrings, numbers are inline ``<v>`` cells."""
    strings: list[str] = []
    cells = []
    for r, row in enumerate(rows, start=1):
        for c, cell in enumerate(row, start=1):
            if cell is None:
                continue
            ref = f"{_col(c)}{r}"
            if isinstance(cell, str):
                strings.append(cell)
                cells.append(f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>')
            else:
                cells.append(f'<c r="{ref}"><v>{cell}</v></c>')
    by_row: dict[int, list[str]] = {}
    for cell in cells:
        by_row.setdefault(int("".join(ch for ch in cell.split('"')[1] if ch.isdigit())), []).append(
            cell
        )
    sheet_data = "".join(f'<row r="{r}">{"".join(cs)}</row>' for r, cs in sorted(by_row.items()))
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    parts = {
        "[Content_Types].xml": b'<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        "xl/workbook.xml": (
            f'<?xml version="1.0"?><workbook xmlns="{ns}" xmlns:r="{rel}"><sheets>'
            f'<sheet name="{name}" sheetId="1" state="{sheet_state}" r:id="rId1"/>'
            "</sheets></workbook>"
        ).encode(),
        "xl/_rels/workbook.xml.rels": (
            b'<?xml version="1.0"?>'
            b'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            b'<Relationship Id="rId1" Type="worksheet" Target="worksheets/sheet1.xml"/>'
            b"</Relationships>"
        ),
        "xl/sharedStrings.xml": (
            f'<?xml version="1.0"?><sst xmlns="{ns}">'
            + "".join(f"<si><t>{s}</t></si>" for s in strings)
            + "</sst>"
        ).encode(),
        "xl/worksheets/sheet1.xml": (
            f'<?xml version="1.0"?><worksheet xmlns="{ns}">'
            f"<sheetData>{sheet_data}</sheetData></worksheet>"
        ).encode(),
    }
    parts.update(extra or {})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path, data in parts.items():
            zf.writestr(path, data)
    return buffer.getvalue()


NA = "#N/A"
#: Vintage columns deliberately out of time order: B = 66Q1, C = 65Q4, D = 66Q2.
ROUTPUT_ROWS: list[list[str | float | None]] = [
    ["DATE", "ROUTPUT66Q1", "ROUTPUT65Q4", "ROUTPUT66Q2"],
    ["1965:Q2", 100.5, 100.0, 101.0],
    ["1965:Q3", 110.0, 110.0, 110.5],
    ["1965:Q4", 120.0, NA, 121.0],
    ["1966:Q1", NA, NA, 130.0],
    ["notes", 1.0, 1.0, 1.0],
]


def test_workbook_reads_strings_numbers_and_sheet_names() -> None:
    book = common.Workbook(make_xlsx(ROUTPUT_ROWS), "test")
    assert [s[:2] for s in book.sheets] == [("ROUTPUT", "visible")]
    cells = book.sheet()
    assert cells["A1"] == "DATE" and cells["B2"] == "100.5" and cells["B5"] == "#N/A"
    assert book.sheet("ROUTPUT") == cells
    with pytest.raises(AdapterError, match="sheet nope not found"):
        book.sheet("nope")
    assert (common.col_letters("AB12"), common.row_number("AB12"), common.col_index("AB")) == (
        "AB",
        12,
        28,
    )
    assert common.excel_date("44197") == date(2021, 1, 1)
    assert common.excel_date("abc") is None


def test_workbook_refuses_doctype_entities_bombs_and_garbage() -> None:
    xml = b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><sst xmlns="x"/>'
    with pytest.raises(AdapterError, match="DOCTYPE or entity"):
        common.Workbook(make_xlsx(ROUTPUT_ROWS, extra={"xl/sharedStrings.xml": xml}), "t").sheet()
    only_entity = b'<?xml version="1.0"?><!ENTITY a "b"><sst xmlns="x"/>'
    with pytest.raises(AdapterError, match="DOCTYPE or entity"):
        common.Workbook(
            make_xlsx(ROUTPUT_ROWS, extra={"xl/worksheets/sheet1.xml": only_entity}), "t"
        ).sheet()
    with pytest.raises(AdapterError, match="not an xlsx"):
        common.Workbook(b"PK nope", "t")
    with pytest.raises(AdapterError, match="larger than"):
        common.Workbook(make_xlsx(ROUTPUT_ROWS), "t", max_bytes=100)
    with pytest.raises(AdapterError, match="too large"):
        common.Workbook(make_xlsx(ROUTPUT_ROWS), "t", max_part=50)
    big = make_xlsx([["DATE", "X"], *[[f"{y}:Q1", 1.0] for y in range(1900, 2000)]])
    with pytest.raises(AdapterError, match="part xl/.* too large"):
        common.Workbook(big, "t", max_part=600).sheet()
    broken = make_xlsx(ROUTPUT_ROWS, extra={"xl/worksheets/sheet1.xml": b"<worksheet"})
    with pytest.raises(AdapterError, match="not valid XML"):
        common.Workbook(broken, "t").sheet()
    hidden = make_xlsx(ROUTPUT_ROWS, sheet_state="hidden")
    with pytest.raises(AdapterError, match="not found"):
        common.Workbook(hidden, "t").sheet()


def test_philfed_vintage_dates() -> None:
    assert philfed.vintage_date("94Q3") == date(1994, 8, 15)
    assert philfed.vintage_date("65Q4") == date(1965, 11, 15)
    assert philfed.vintage_date("26Q1") == date(2026, 2, 15)
    assert philfed.vintage_date("26M10") == date(2026, 10, 15)
    assert philfed.vintage_date("64M12") == date(1964, 12, 15)
    # End of the 15th in New York: 23:59:59 EST in November = 04:59:59 UTC the next day.
    assert philfed.vintage_instant("65Q4") == datetime(1965, 11, 16, 4, 59, 59, tzinfo=UTC)
    assert philfed.vintage_instant("26Q3") == datetime(2026, 8, 16, 3, 59, 59, tzinfo=UTC)
    for bad in ("26Q5", "26M13", "26X1", "Q1"):
        with pytest.raises(AdapterError, match="philfed"):
            philfed.vintage_date(bad)


def test_philfed_full_history_one_point_per_period_and_vintage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = patch(monkeypatch, philfed, make_xlsx(ROUTPUT_ROWS))
    result = philfed.PhilFedProvider().fetch("routput")
    assert calls[0].url.endswith("/real-time-data/data-files/xlsx/ROUTPUTQvQd.xlsx")
    assert len(result.points) == 9  # 4 + 3 + 2 + ... cells with a value
    assert {p.pit for p in result.points} == {"vintage"}
    q2 = [p for p in result.points if p.period == "1965-Q2"]
    assert [(p.revision, p.value) for p in q2] == [
        ("65Q4", Decimal("100.0")),
        ("66Q1", Decimal("100.5")),
        ("66Q2", Decimal("101.0")),
    ]
    assert [p.available_at for p in q2] == [
        datetime(1965, 11, 16, 4, 59, 59, tzinfo=UTC),
        datetime(1966, 2, 16, 4, 59, 59, tzinfo=UTC),
        datetime(1966, 5, 16, 3, 59, 59, tzinfo=UTC),
    ]
    assert periods(result)[:3] == ["1965-Q2"] * 3
    assert [p.value for p in result.points if p.period == "1966-Q1"] == [Decimal("130.0")]
    assert not [p for p in result.points if p.period == "1965-Q4" and p.revision == "65Q4"]
    assert result.meta.frequency == "Q" and result.meta.unit == "billions of real USD"
    assert result.meta.scale == 9 and result.meta.seasonal == "SA"


def test_philfed_vintage_picks_latest_known(monkeypatch: pytest.MonkeyPatch) -> None:
    body = make_xlsx(ROUTPUT_ROWS)
    patch(monkeypatch, philfed, body, body, body, body)
    provider = philfed.PhilFedProvider()
    at = provider.fetch("ROUTPUT", vintage=datetime(1966, 3, 1, tzinfo=UTC))
    assert [(p.period, p.value, p.revision) for p in at.points] == [
        ("1965-Q2", Decimal("100.5"), "66Q1"),
        ("1965-Q3", Decimal("110.0"), "66Q1"),
        ("1965-Q4", Decimal("120.0"), "66Q1"),
    ]
    early = provider.fetch("ROUTPUT", vintage=datetime(1965, 12, 1, tzinfo=UTC))
    assert [(p.period, p.revision) for p in early.points] == [
        ("1965-Q2", "65Q4"),
        ("1965-Q3", "65Q4"),
    ]
    # The instant is compared with the end of the 15th in New York.
    edge = provider.fetch("ROUTPUT", vintage=datetime(1965, 11, 16, 4, 59, 58, tzinfo=UTC))
    assert edge.points == () and "no vintage" in edge.warnings[0]
    late = provider.fetch("ROUTPUT", vintage=datetime(2030, 1, 1, tzinfo=UTC))
    assert {p.revision for p in late.points} == {"66Q2"} and len(late.points) == 4
    with pytest.raises(AdapterError, match="timezone-aware"):
        provider.fetch("ROUTPUT", vintage=datetime(1966, 3, 1))


def test_philfed_period_window_and_monthly_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    monthly: list[list[str | float | None]] = [
        ["DATE", "RUC94Q3", "RUC94Q4"],
        ["1994:06", 6.1, 6.1],
        ["1994:07", 6.2, 6.3],
        ["1994:08", NA, 6.0],
        ["1994:13", 9.0, 9.0],
    ]
    patch(monkeypatch, philfed, make_xlsx(monthly, name="ruc"))
    result = philfed.PhilFedProvider().fetch("RUC", start="1994-07", end="1994-08")
    assert [(p.period, p.revision, p.value) for p in result.points] == [
        ("1994-07", "94Q3", Decimal("6.2")),
        ("1994-07", "94Q4", Decimal("6.3")),
        ("1994-08", "94Q4", Decimal("6.0")),
    ]
    assert result.points[0].available_at == datetime(1994, 8, 16, 3, 59, 59, tzinfo=UTC)
    assert result.meta.frequency == "M"


def test_philfed_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = philfed.PhilFedProvider()
    with pytest.raises(AdapterError, match="unknown variable"):
        provider.fetch("GDP")
    bad_header = [["DATE", "CPI66Q1"], ["1966:Q1", 1.0]]
    wrong_label = [["DATE", "ROUTPUT66Z1"], ["1966:Q1", 1.0]]
    not_date = [["Quarter", "ROUTPUT66Q1"], ["1966:Q1", 1.0]]
    no_rows = [["DATE", "ROUTPUT66Q1"], ["junk", 1.0]]
    patch(
        monkeypatch,
        philfed,
        make_xlsx(bad_header),
        make_xlsx(wrong_label),
        make_xlsx(not_date),
        make_xlsx(no_rows),
        b"<html>404</html>",
        make_xlsx(ROUTPUT_ROWS, extra={"xl/workbook.xml": b"<!DOCTYPE x><workbook/>"}),
    )
    with pytest.raises(AdapterError, match="does not start with ROUTPUT"):
        provider.fetch("ROUTPUT")
    with pytest.raises(AdapterError, match="bad vintage label"):
        provider.fetch("ROUTPUT")
    with pytest.raises(AdapterError, match="expected 'DATE'"):
        provider.fetch("ROUTPUT")
    with pytest.raises(AdapterError, match="no vintage columns or no observation rows"):
        provider.fetch("ROUTPUT")
    with pytest.raises(AdapterError, match="not an xlsx"):
        provider.fetch("ROUTPUT")
    with pytest.raises(AdapterError, match="DOCTYPE or entity"):
        provider.fetch("ROUTPUT")


def test_philfed_search_lists_documented_files() -> None:
    codes = {m.code for m in philfed.PhilFedProvider().search("a", limit=100)}
    assert {"ROUTPUT", "CPI", "RUC", "NOUTPUT", "EMPLOY", "M2", "P", "PCONX"} <= codes
    core = philfed.PhilFedProvider().search("core pce")
    assert [m.code for m in core] == ["PCONX"]


# -- live (skipped unless VIETQUANT_LIVE_MACRO=1) --------------------------------------------

live = pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live checks")


@live
def test_live_nyfed() -> None:
    result = nyfed.NyFedProvider().fetch("SOFR", start="2026-11-01")
    assert result.points and result.points[-1].pit == "release"
    assert Decimal("0") < result.points[-1].value < Decimal("20")


@live
def test_live_cboe_and_treasury() -> None:
    vix = cboe.CboeProvider().fetch("VIX", start="2026-11")
    assert vix.points and Decimal("5") < vix.points[-1].value < Decimal("200")
    curve = treasury.TreasuryProvider().fetch("yield_curve/10 Yr", start="2026-11", end="2026-11")
    assert curve.points and Decimal("0") < curve.points[-1].value < Decimal("20")


@live
def test_live_philfed() -> None:
    result = philfed.PhilFedProvider().fetch(
        "ROUTPUT", start="2019-Q4", end="2020-Q2", vintage=datetime(2020, 6, 30, tzinfo=UTC)
    )
    assert result.points and all(p.revision for p in result.points)


@live
def test_live_fed() -> None:
    result = fed.FedProvider().fetch("H15/RIFSPFF_N.D", start="2026-11-15")
    assert result.points and Decimal("0") < result.points[-1].value < Decimal("20")
