"""Offline tests for the Vietnamese official sources: SBV, NSO/GSO, HNX and the GSO calendar.

Pages and JSON in ``tests/fixtures/macro/vn`` have the real shapes with made-up values; Excel
workbooks are built in memory with the layouts of the real releases (standard month, December,
January).  ``request`` is monkeypatched in each provider module, so there is no network.  Live
checks sit at the bottom and run only with ``VIETQUANT_LIVE_MACRO=1``.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from urllib.parse import parse_qs
from xml.sax.saxutils import escape

import pytest

from vietquant.adapters.base import AdapterError
from vietquant.macro.model import MacroError
from vietquant.macro.provider import MacroProvider, MacroProviderInfo
from vietquant.macro.providers import vn_bonds, vn_gso, vn_sbv
from vietquant.macro.vn_calendar import (
    SOURCES,
    release_date,
    release_decision,
    release_instant,
)

FIXTURES = Path(__file__).parent / "fixtures" / "macro" / "vn"
LIVE = os.environ.get("VIETQUANT_LIVE_MACRO") == "1"


def raw(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


# --- calendar --------------------------------------------------------------------------------


def test_calendar_monthly_dates_and_decisions() -> None:
    assert release_date("cpi", "2026-10") == date(2026, 11, 3)
    assert release_decision("cpi", "2026-10") == "1367/QĐ-CTK"
    assert release_date("iip", "2027-02") == date(2027, 3, 3)
    assert release_decision("iip", "2027-02") == "802/QĐ-CTK"
    # 802/QĐ-CTK carries the December 2026 package, 1367/QĐ-CTK the December 2025 one.
    assert release_date("cpi", "2026-12") == date(2027, 1, 3)
    assert release_date("cpi", "2025-12") == date(2026, 1, 6)
    assert set(SOURCES) == {"1367/QĐ-CTK", "03/QĐ-CTK", "802/QĐ-CTK"}


def test_calendar_adjustment_overrides_original_dates() -> None:
    assert release_date("cpi", "2026-01") == date(2026, 2, 6)
    assert release_decision("cpi", "2026-01") == "03/QĐ-CTK"
    assert release_date("retail", "2026-03") == date(2026, 4, 6)
    assert release_date("cpi", "2026-04") == date(2026, 5, 3)
    assert release_decision("cpi", "2026-04") == "1367/QĐ-CTK"


def test_calendar_quarterly_indicators_follow_the_quarter_end_package() -> None:
    assert release_date("gdp", "2026-Q1") == date(2026, 4, 6)  # adjusted by 03/QĐ-CTK
    assert release_date("gdp", "2026-Q3") == date(2026, 10, 3)
    assert release_date("unemployment", "2025-Q4") == date(2026, 1, 6)
    assert release_date("gdp", "2027-Q3") == date(2027, 10, 3)
    assert release_date("gdp", "2027-Q4") is None


def test_calendar_returns_none_without_a_sourced_decision() -> None:
    assert release_date("cpi", "2025-11") is None
    assert release_date("cpi", "2027-12") is None
    assert release_instant("cpi", "2019-05") is None
    assert release_date("nope", "2026-10") is None
    assert release_instant("nope", "2026-10") is None


def test_calendar_rejects_a_period_of_the_wrong_frequency() -> None:
    with pytest.raises(MacroError, match="monthly"):
        release_date("cpi", "2026-Q3")
    with pytest.raises(MacroError, match="quarterly"):
        release_date("gdp", "2026-09")
    with pytest.raises(MacroError):
        release_date("cpi", "not-a-period")


def test_release_instant_is_end_of_day_ict() -> None:
    # 2026-11-03 is a Tuesday: 23:59:59 at UTC+7 is 16:59:59 UTC.
    assert release_instant("cpi", "2026-10") == utc(2026, 11, 3, 16, 59, 59)
    # 2026-10-03 is a Saturday: the instant moves to Monday 2026-10-05, 23:59:59 ICT.
    assert release_instant("gdp", "2026-Q3") == utc(2026, 10, 5, 16, 59, 59)


def test_release_instant_rolls_weekends_to_monday() -> None:
    assert date(2027, 1, 3).weekday() == 6  # Sunday
    assert release_instant("cpi", "2026-12") == utc(2027, 1, 4, 16, 59, 59)
    assert date(2026, 10, 3).weekday() == 5  # Saturday
    assert release_instant("iip", "2026-09") == utc(2026, 10, 5, 16, 59, 59)


# --- SBV -------------------------------------------------------------------------------------


def test_sbv_rates_page_values_and_dating() -> None:
    parsed, notes = vn_sbv.parse_rates_page(raw("sbv_rates.html"))
    assert notes == []
    central = parsed["central_rate_usd"]
    assert (central.period, central.value) == ("2025-03-14", Decimal("24123"))
    # Issue date 14/03/2025 -> end of that day in ICT; the decision date states when it was known.
    assert central.available_at == utc(2025, 3, 14, 16, 59, 59)
    assert central.pit == "vintage"
    assert parsed["ref_usd_buy"].value == Decimal("23100.00")
    assert parsed["ref_usd_sell"].value == Decimal("25700.50")
    assert parsed["ref_usd_sell"].period == "2025-03-14"
    assert parsed["ref_jpy_buy"].available_at is None
    cross = parsed["cross_idr"]
    assert (cross.period, cross.value) == ("2025-03-13", Decimal("1.40"))
    assert parsed["cross_cny"].value == Decimal("3250.10")
    assert len([c for c in parsed if c.startswith("cross_")]) == 27
    assert all(isinstance(p.value, Decimal) for p in parsed.values())


def test_sbv_policy_rates_are_dated_by_their_decision() -> None:
    parsed, notes = vn_sbv.parse_interest_page(raw("sbv_interest.html"))
    assert notes == []
    refinancing = parsed["policy_refinancing_rate"]
    assert refinancing.period == "2024-03-19"  # effective date
    assert refinancing.value == Decimal("4.500")
    # decision dated 16/06/2024, after the effective date: known from the decision date on.
    assert refinancing.available_at == utc(2024, 6, 16, 16, 59, 59)
    assert refinancing.pit == "vintage"
    assert parsed["policy_rediscount_rate"].value == Decimal("3.000")


def test_sbv_interbank_rates_and_turnover() -> None:
    parsed, _ = vn_sbv.parse_interest_page(raw("sbv_interest.html"))
    overnight = parsed["interbank_rate_on"]
    assert (overnight.period, overnight.value) == ("2025-03-12", Decimal("4.12"))
    assert overnight.available_at is None and overnight.pit == ""
    assert parsed["interbank_turnover_on"].value == Decimal("900001.5")
    assert parsed["interbank_rate_9m"].value == Decimal("7.85")
    assert parsed["interbank_rate_1w"].value == Decimal("4.5")


def test_sbv_unmapped_policy_row_is_reported_not_guessed() -> None:
    html = (
        raw("sbv_interest.html")
        .decode()
        .replace(
            "</tbody>\n  </table>\n  <h3> Lãi suất thị trường",
            "<tr><td>Lãi suất mới</td><td>1,000%</td>"
            "<td>1/QĐ ngày 01/01/2025</td><td>01/01/2025</td></tr>"
            "</tbody>\n  </table>\n  <h3> Lãi suất thị trường",
            1,
        )
    )
    parsed, notes = vn_sbv.parse_interest_page(html.encode())
    assert "policy_refinancing_rate" in parsed
    assert any("Lãi suất mới" in note for note in notes)


def test_sbv_omo_results() -> None:
    parsed, notes = vn_sbv.parse_omo_page(raw("sbv_omo.html"))
    rate, volume = parsed["omo_buy_7d_rate"], parsed["omo_buy_7d_volume"]
    assert (rate.period, rate.value) == ("2025-03-13", Decimal("4.25"))
    assert volume.value == Decimal("14000.5")
    assert parsed["omo_buy_14d_rate"].value == Decimal("4.3")
    assert not any(code.startswith("omo_buy_21d") for code in parsed)
    assert any("21 days" in note for note in notes)


@pytest.mark.parametrize(
    ("fixture", "parser", "old", "new"),
    [
        ("sbv_rates.html", vn_sbv.parse_rates_page, "<th>Bán</th>", "<th>Bán ra</th>"),
        (
            "sbv_rates.html",
            vn_sbv.parse_rates_page,
            "<strong>Ngày ban hành</strong>",
            "<strong>Ngày ký</strong>",
        ),
        (
            "sbv_rates.html",
            vn_sbv.parse_rates_page,
            "<th>Tên ngoại tệ</th><th>Tỷ giá</th>",
            "<th>Tên ngoại tệ</th><th>Giá</th>",
        ),
        ("sbv_interest.html", vn_sbv.parse_interest_page, "<th>Giá trị</th>", "<th>Mức</th>"),
        (
            "sbv_interest.html",
            vn_sbv.parse_interest_page,
            "Doanh số (Tỷ đồng)",
            "Doanh số (Triệu đồng)",
        ),
        ("sbv_omo.html", vn_sbv.parse_omo_page, "(Tỷ đồng)", "(Triệu đồng)"),
        ("sbv_omo.html", vn_sbv.parse_omo_page, "Mua kỳ hạn", "Repo"),
    ],
)
def test_sbv_layout_changes_fail_loudly(fixture, parser, old, new) -> None:
    html = raw(fixture).decode()
    assert old in html
    with pytest.raises(AdapterError, match="layout changed|parser needs an update"):
        parser(html.replace(old, new, 1).encode())


def test_sbv_firewall_rejection_is_an_error_with_a_hint() -> None:
    rejected = (
        b"<html><head><title>Request Rejected</title></head>"
        b"<body>The requested URL was rejected.</body></html>"
    )
    with pytest.raises(AdapterError, match="firewall"):
        vn_sbv.parse_rates_page(rejected)


def test_sbv_provider_fetch_uses_one_page_per_group_and_filters_the_range(monkeypatch) -> None:
    calls: list[tuple[str, dict]] = []
    pages = {
        vn_sbv._RATES_PAGE: raw("sbv_rates.html"),
        vn_sbv._INTEREST_PAGE: raw("sbv_interest.html"),
        vn_sbv._OMO_PAGE: raw("sbv_omo.html"),
    }

    def fake(method, url, *, params=None, headers=None, body=None, timeout=15.0, limiter=None):
        assert method == "GET"
        calls.append((url, dict(headers or {})))
        return pages[url.removeprefix("https://sbv.gov.vn")]

    monkeypatch.setattr(vn_sbv, "request", fake)
    provider = vn_sbv.VnSbv()
    first = provider.fetch("central_rate_usd")
    second = provider.fetch("ref_usd_sell")
    assert [p.value for p in first.points] == [Decimal("24123")]
    assert [p.value for p in second.points] == [Decimal("25700.50")]
    assert len(calls) == 1  # both series come from the cached rates page
    assert calls[0][1]["User-Agent"].startswith("Mozilla/5.0 (compatible; vietquant")
    assert first.citation.source == "vn_sbv" and len(first.citation.content_hash) == 64
    assert first.meta.unit == "VND per USD" and first.meta.area == "VNM"

    outside = provider.fetch("central_rate_usd", start="2025-04", end="2025-04-30")
    assert outside.points == () and "only 2025-03-14" in outside.warnings[0]
    # the day 2025-03-14 lies inside March 2025, 2025-Q1 and 2025
    assert provider.fetch("central_rate_usd", end="2025-03").points == first.points
    assert provider.fetch("central_rate_usd", start="2025", end="2025-Q1").points == first.points
    inside = provider.fetch("interbank_rate_3m", start="2025-03-01", end="2025-03-31")
    assert inside.points[0].value == Decimal("7.26")
    omo = provider.fetch("omo_sell_7d_rate")
    assert omo.points == () and any("not on the page" in w for w in omo.warnings)


def test_sbv_policy_rate_in_force_at_start_is_returned_even_after_its_decision(monkeypatch) -> None:
    monkeypatch.setattr(vn_sbv, "request", lambda *a, **k: raw("sbv_interest.html"))
    provider = vn_sbv.VnSbv()
    for code in ("policy_refinancing_rate", "policy_rediscount_rate"):
        result = provider.fetch(code, start="2025-01", end="2025-12")
        assert [(p.period, p.available_at) for p in result.points] == [
            ("2024-03-19", utc(2024, 6, 16, 16, 59, 59))
        ]  # effective 2024-03-19 and still in force from 2025-01
        assert result.warnings == ()
    # a decision that took effect after ``end`` is not in the window
    assert provider.fetch("policy_refinancing_rate", start="2023-01", end="2024-01").points == ()
    # level series (interbank) keep the plain window
    assert provider.fetch("interbank_rate_on", start="2026-01").points == ()


def test_sbv_provider_rejects_vintage_and_unknown_series(monkeypatch) -> None:
    monkeypatch.setattr(vn_sbv, "request", lambda *a, **k: pytest.fail("no request expected"))
    provider = vn_sbv.VnSbv()
    with pytest.raises(AdapterError, match="no vintages"):
        provider.fetch("central_rate_usd", vintage=utc(2025, 1, 1))
    with pytest.raises(AdapterError, match="unknown series"):
        provider.fetch("nope")


def test_sbv_search_and_catalog() -> None:
    provider = vn_sbv.VnSbv()
    assert [m.code for m in provider.search("central rate")] == ["central_rate_usd"]
    assert {m.code for m in provider.search("refinancing")} == {"policy_refinancing_rate"}
    assert all(m.provider == "vn_sbv" for m in provider.search("interbank", limit=3))
    assert len(provider.search("interbank", limit=3)) == 3
    assert provider.search("zzzz") == []
    assert all(any("fragile" in n for n in m.notes) for m in provider.search("rate", limit=100))


# --- GSO workbooks ---------------------------------------------------------------------------


class N(str):
    """A numeric cell (plain strings become shared strings)."""


def col_letter(index: int) -> str:
    letters = ""
    while index:
        index, rest = divmod(index - 1, 26)
        letters = chr(65 + rest) + letters
    return letters


def make_xlsx(sheets: list[tuple[str, dict[str, object], str]]) -> bytes:
    """Minimal xlsx: ``[(sheet name, {cell: value}, state)]``."""
    shared: list[str] = []

    def string_index(text: str) -> int:
        if text not in shared:
            shared.append(text)
        return shared.index(text)

    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        sheet_tags, rel_tags = [], []
        for number, (name, cells, state) in enumerate(sheets, 1):
            rows: dict[int, list[tuple[int, str]]] = {}
            for ref, value in cells.items():
                letters = "".join(ch for ch in ref if ch.isalpha())
                row = int("".join(ch for ch in ref if ch.isdigit()))
                column = 0
                for ch in letters:
                    column = column * 26 + ord(ch) - 64
                if isinstance(value, N):
                    xml = f'<c r="{ref}"><v>{value}</v></c>'
                else:
                    xml = f'<c r="{ref}" t="s"><v>{string_index(str(value))}</v></c>'
                rows.setdefault(row, []).append((column, xml))
            body = "".join(
                f'<row r="{row}">{"".join(xml for _, xml in sorted(items))}</row>'
                for row, items in sorted(rows.items())
            )
            archive.writestr(
                f"xl/worksheets/sheet{number}.xml",
                f'<worksheet xmlns="{ns}"><sheetData>{body}</sheetData></worksheet>',
            )
            state_attr = f' state="{state}"' if state != "visible" else ""
            sheet_tags.append(
                f'<sheet name="{escape(name)}" sheetId="{number}"{state_attr} r:id="rId{number}"/>'
            )
            rel_tags.append(
                f'<Relationship Id="rId{number}" Target="worksheets/sheet{number}.xml"/>'
            )
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{ns}" xmlns:r="{rel_ns}">'
            f"<sheets>{''.join(sheet_tags)}</sheets></workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{''.join(rel_tags)}</Relationships>",
        )
        strings = "".join(f"<si><t>{escape(text)}</t></si>" for text in shared)
        archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}">{strings}</sst>')
    return out.getvalue()


CPI_ROWS = {
    # label -> (index, yoy index, ytd index, mom index, avg index)
    "CHỈ SỐ GIÁ TIÊU DÙNG": ("108.5", "105.25", "104.5", "100.25", "104.75"),
    "CHỈ SỐ GIÁ VÀNG": ("179.125", "97.5", "93.25", "97.125", "137.5"),
    "CHỈ SỐ GIÁ ĐÔ LA MỸ": ("104.5", "98.75", "98.5", "99.75", "100.5"),
}


def cpi_cells(
    year: int, month: int, layout: str = "standard", base: str = "Kỳ gốc\nnăm 2024"
) -> dict[str, object]:
    cells: dict[str, object] = {
        "A1": "Biểu 1",
        "A2": "CHỈ SỐ GIÁ TIÊU DÙNG,",
        "A3": " CHỈ SỐ GIÁ VÀNG VÀ CHỈ SỐ GIÁ ĐÔ LA MỸ",
        "A4": " CẢ NƯỚC",
        "A5": f"Tháng {month} năm {year}",
        "E7": "Đơn vị tính: %",
        "B8": f"CHỈ SỐ GIÁ THÁNG {month} NĂM {year} SO VỚI",
        "B9": base,
        "A11": "I. Hàng ăn và dịch vụ ăn uống",
        "B11": N("1.5"),
        "A14": "(*) Nhóm này bao gồm: tiền thuê nhà ở, điện, nước, chất đốt",
    }
    prev_year, prev_month = (year - 1, 12) if month == 1 else (year, month - 1)
    if layout == "standard":
        cells["F8"] = f"Bình quân {month} tháng năm {year} so với cùng kỳ năm {year - 1}"
        cells["C9"] = f"Tháng {month}\nnăm {year - 1}"
        cells["D9"] = f"Tháng 12\nnăm {year - 1}"
        cells["E9"] = f"Tháng {prev_month}\nnăm {prev_year}"
        columns = ("B", "C", "D", "E", "F")
        order = (0, 1, 2, 3, 4)
    elif layout == "december":
        cells["E8"] = f"Quý IV năm {year} so cùng kỳ năm {year - 1}"
        cells["F8"] = f"Bình quân năm {year} so với năm {year - 1}"
        cells["C9"] = f"Tháng 12 năm {year - 1}"
        cells["D9"] = f"Tháng 11 năm {year}"
        columns = ("B", "C", "D", "E", "F")
        order = (0, 1, 3, 4)  # index, yoy(=ytd), mom, avg; E holds the quarter figure
    elif layout == "january":
        cells["C9"] = f"Tháng 01 năm {year - 1}"
        cells["D9"] = f"Tháng 12 năm {year - 1}"
        cells["B8"] = f"CHỈ SỐ GIÁ THÁNG 01 NĂM {year} SO VỚI"
        cells["A5"] = f"Tháng 01 năm {year}"
        columns = ("B", "C", "D")
        order = (0, 1, 3)  # index, yoy, previous month (= December, the ytd column)
    else:
        raise AssertionError(layout)
    for offset, (label, values) in enumerate(CPI_ROWS.items()):
        row = 10 + offset if offset == 0 else 12 + offset - 1
        cells[f"A{row}"] = label
        if layout == "standard":
            picked = [values[i] for i in order]
        elif layout == "december":
            picked = [values[0], values[1], values[3], "103.25", values[4]]
        else:
            picked = [values[0], values[1], values[3]]
        for column, value in zip(columns, picked, strict=False):
            cells[f"{column}{row}"] = N(value)
    return cells


def core_cells(year: int, month: int, *, january: bool = False) -> dict[str, object]:
    prev_year, prev_month = (year - 1, 12) if month == 1 else (year, month - 1)
    cells: dict[str, object] = {
        "A1": "Biểu 6",
        "A3": "LẠM PHÁT CƠ BẢN",
        "A4": f"Tháng {month:02d} năm {year}",
        "D6": "Đơn vị tính: %",
        "B7": f"LẠM PHÁT CƠ BẢN THÁNG {month:02d} NĂM {year} SO VỚI",
        "B8": f"Tháng {month:02d} năm {year - 1}",
        "C8": f"Tháng {prev_month:02d} năm {prev_year}",
        "A9": "Lạm phát cơ bản theo thước đo CPI loại trừ lương thực - thực phẩm, năng lượng",
        "B9": N("4.0125"),
        "C9": N("-5.5E-2"),
    }
    if not january:
        cells["D7"] = f"Bình quân {month} tháng năm {year} so với cùng kỳ năm {year - 1}"
        cells["D9"] = N("4.25")
    return cells


def cpi_workbook(year: int, month: int, layout: str = "standard", **kw) -> bytes:
    return make_xlsx(
        [
            ("Cả nước", cpi_cells(year, month, layout, **kw), "visible"),
            ("Địa phương", {"A1": "Biểu 3"}, "visible"),
            ("Lạm phát cơ bản", core_cells(year, month, january=layout == "january"), "visible"),
            ("00000000", {"A1": "hidden"}, "veryHidden"),
        ]
    )


def test_cpi_workbook_standard_layout() -> None:
    period, base, values = vn_gso.parse_cpi_workbook(cpi_workbook(2026, 10))
    assert (period, base) == ("2026-10", 2024)
    assert values["cpi_index"] == Decimal("108.5")
    assert values["cpi_yoy"] == Decimal("5.25")
    assert values["cpi_ytd"] == Decimal("4.5")
    assert values["cpi_mom"] == Decimal("0.25")
    assert values["cpi_avg_yoy"] == Decimal("4.75")
    assert values["gold_index"] == Decimal("179.125") and values["gold_yoy"] == Decimal("-2.5")
    assert values["usd_mom"] == Decimal("-0.25")
    assert all(isinstance(v, Decimal) for v in values.values())
    assert len(values) == 15


def test_cpi_workbook_float_noise_is_rounded_to_twelve_digits() -> None:
    # the live October 2026 workbook stores the month-on-month index 100.204 as this binary float
    cells = cpi_cells(2026, 10)
    cells["E10"] = N("100.20399999999999")
    book = make_xlsx(
        [
            ("Cả nước", cells, "visible"),
            ("Lạm phát cơ bản", core_cells(2026, 10), "visible"),
        ]
    )
    _period, _base, values = vn_gso.parse_cpi_workbook(book)
    assert values["cpi_mom"] == Decimal("0.204")


def test_cpi_workbook_december_layout_reads_columns_by_header() -> None:
    period, base, values = vn_gso.parse_cpi_workbook(
        cpi_workbook(2025, 12, "december", base="Kỳ gốc năm2024")
    )
    assert (period, base) == ("2025-12", 2024)
    assert values["cpi_yoy"] == values["cpi_ytd"] == Decimal("5.25")  # one column, two meanings
    assert values["cpi_mom"] == Decimal("0.25")  # column D, not the quarter column E
    assert values["cpi_avg_yoy"] == Decimal("4.75")


def test_cpi_workbook_january_layout_without_average_column() -> None:
    period, _base, values = vn_gso.parse_cpi_workbook(cpi_workbook(2026, 1, "january"))
    assert period == "2026-01"
    assert values["cpi_ytd"] == values["cpi_mom"] == Decimal("0.25")
    assert values["cpi_avg_yoy"] == values["cpi_yoy"] == Decimal("5.25")  # one month: same thing


def test_core_workbook_is_already_in_percent() -> None:
    period, values = vn_gso.parse_core_workbook(cpi_workbook(2026, 10))
    assert period == "2026-10"
    assert values == {
        "core_cpi_yoy": Decimal("4.0125"),
        "core_cpi_mom": Decimal("-5.5E-2"),
        "core_cpi_avg_yoy": Decimal("4.25"),
    }
    _, january = vn_gso.parse_core_workbook(cpi_workbook(2026, 1, "january"))
    assert january["core_cpi_avg_yoy"] == january["core_cpi_yoy"]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda c: c.update(B8="CHỈ SỐ GIÁ THÁNG 9 NĂM 2026 SO VỚI"), "header"),
        (lambda c: c.update(C9="Tháng 10\nnăm 2024"), "comparison columns"),
        (lambda c: c.update(E9="Tháng 8\nnăm 2026"), "comparison columns"),
        (lambda c: c.update(B9="Năm gốc 2024"), "comparison columns"),
        (lambda c: c.update(F8="Cả năm"), "comparison columns"),
        (lambda c: c.update(A10="CHỈ SỐ GIÁ"), "item rows"),
        (lambda c: c.update(B10="n/a"), "expected a number"),
        (lambda c: c.update(A5="Quý III năm 2026"), "title"),
    ],
)
def test_cpi_workbook_layout_changes_fail_loudly(edit, message) -> None:
    cells = cpi_cells(2026, 10)
    edit(cells)
    body = make_xlsx([("Cả nước", cells, "visible")])
    with pytest.raises(AdapterError, match=message):
        vn_gso.parse_cpi_workbook(body)


def test_cpi_workbook_without_the_national_sheet_or_not_a_zip_fails() -> None:
    with pytest.raises(AdapterError, match="sheet Cả nước not found"):
        vn_gso.parse_cpi_workbook(make_xlsx([("Vùng", cpi_cells(2026, 10), "visible")]))
    with pytest.raises(AdapterError, match="not an xlsx"):
        vn_gso.parse_cpi_workbook(b"<html>not a workbook</html>")


def iip_cells(year: int, month: int, totals: list[str], *, typo: bool = False) -> dict[str, object]:
    first_cmp = 3 + month
    cells: dict[str, object] = {
        "A1": f"Chỉ số sản xuất công nghiệp\nTháng {month} năm {year}",
        "A3": "Mã ngành\n",
        "B3": "Tên ngành\n",
        "C3": f"Các tháng năm {year} so với tháng bình quân năm gốc ",
    }
    prev_year, prev_month = (year - 1, 12) if month == 1 else (year, month - 1)
    mm = f"{month:02d}" if month == 1 else str(month)  # January headers are zero-padded
    cells[f"{col_letter(first_cmp)}3"] = (
        f"Tháng {mm}/{year}\nso với\ntháng {prev_month}/{prev_year}"
    )
    cells[f"{col_letter(first_cmp + 1)}3"] = f"Tháng {mm}/{year}\nso với\ncùng kỳ"
    if month > 1:  # January has no year-to-date column
        cells[f"{col_letter(first_cmp + 2)}3"] = f"{month} Tháng {year}\nso với\ncùng kỳ\n"
    for n in range(1, month + 1):
        label = f"Tháng {n:02d}" if n < 4 else f"Tháng {n}"
        if typo and n == 4:
            label = "Tháng 5"
        cells[f"{col_letter(2 + n)}4"] = label
    groups = [
        (6, "0", "Toàn quốc"),
        (7, "B", "Khai khoáng"),
        (8, "5", "Khai thác than cứng và than non"),
        (9, "C", "Công nghiệp chế biến , chế tạo"),
        (10, "D", "Sản xuất và phân phối điện, khí đốt, nước nóng, hơi nước và điều hoà không khí"),
        (11, "E", "Cung cấp nước; hoạt động quản lý và xử lý rác thải, nước thải"),
    ]
    for row, key, name in groups:
        cells[f"A{row}"] = key
        cells[f"B{row}"] = name
        for n in range(1, month + 1):
            # manufacturing (row 9) takes the given totals; the others are totals + row offset
            value = Decimal(totals[n - 1]) + (0 if row == 6 else row)
            cells[f"{col_letter(2 + n)}{row}"] = N(str(value))
        cells[f"{col_letter(first_cmp)}{row}"] = N("102.5")
        cells[f"{col_letter(first_cmp + 1)}{row}"] = N("114.75")
        if month > 1:
            cells[f"{col_letter(first_cmp + 2)}{row}"] = N("112.25")
    return cells


def test_iip_workbook_january_has_no_year_to_date_column() -> None:
    body = make_xlsx([("IIP (C4)", iip_cells(2026, 1, ["101"]), "visible")])
    period, table = vn_gso.parse_iip_workbook(body)
    assert period == "2026-01"
    assert table["iip_yoy"] == table["iip_ytd_yoy"] == {"2026-01": Decimal("14.75")}
    assert table["iip_mom"] == {"2026-01": Decimal("2.5")}


def test_iip_workbook_months_and_comparisons() -> None:
    totals = [str(100 + n) for n in range(1, 4)]
    body = make_xlsx([("IIP (C4)", iip_cells(2026, 3, totals), "visible")])
    period, table = vn_gso.parse_iip_workbook(body)
    assert period == "2026-03"
    assert table["iip_index"] == {
        "2026-01": Decimal("101"),
        "2026-02": Decimal("102"),
        "2026-03": Decimal("103"),
    }
    assert table["iip_mom"] == {"2026-03": Decimal("2.5")}
    assert table["iip_yoy"] == {"2026-03": Decimal("14.75")}
    assert table["iip_ytd_yoy"] == {"2026-03": Decimal("12.25")}
    assert table["iip_mining_index"]["2026-02"] == Decimal("109")
    assert table["iip_manufacturing_index"]["2026-01"] == Decimal("110")
    assert set(table) == {
        f"{prefix}_{measure}"
        for prefix in (
            "iip",
            "iip_mining",
            "iip_manufacturing",
            "iip_electricity",
            "iip_water",
        )
        for measure in ("index", "mom", "yoy", "ytd_yoy")
    }


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda c: c.update(A1="Chỉ số sản xuất công nghiệp"), "IIP title"),
        (lambda c: c.update(C3="Các tháng"), "row 3 headers"),
        (lambda c: c.update(F3="Tháng 3/2026 so với tháng 1/2026"), "month-on-month"),
        (lambda c: c.update(G3="Tháng 3/2026 so với tháng 2/2026"), "year-on-year"),
        (lambda c: c.update(A7="X"), "industry group rows"),
    ],
)
def test_iip_workbook_layout_changes_fail_loudly(edit, message) -> None:
    cells = iip_cells(2026, 3, ["101", "102", "103"])
    edit(cells)
    with pytest.raises(AdapterError, match=message):
        vn_gso.parse_iip_workbook(make_xlsx([("IIP (C4)", cells, "visible")]))


def test_iip_workbook_with_mislabelled_month_columns_is_refused() -> None:
    # The real August 2026 workbook labels April "Tháng 5": month labels are checked, not guessed.
    cells = iip_cells(2026, 5, [str(100 + n) for n in range(1, 6)], typo=True)
    with pytest.raises(AdapterError, match="month columns"):
        vn_gso.parse_iip_workbook(make_xlsx([("IIP (C4)", cells, "visible")]))


# --- GSO provider ----------------------------------------------------------------------------


class NsoRouter:
    """Stand-in for ``request`` serving the WordPress API and workbooks of two releases."""

    def __init__(self, posts: object, media: dict[int, object], files: dict[str, bytes]) -> None:
        self.posts, self.media, self.files = posts, media, files
        self.calls: list[tuple[str, dict]] = []

    def __call__(
        self, method, url, *, params=None, headers=None, body=None, timeout=15.0, limiter=None
    ):
        assert method == "GET"
        self.calls.append((url, dict(params or {})))
        if url.endswith("/posts"):
            return json.dumps(self.posts).encode()
        if url.endswith("/media"):
            return json.dumps(self.media[int(params["parent"])]).encode()
        return self.files[url]


def media_for(post_id: int, name: str) -> list[dict]:
    return [
        {
            "id": post_id * 10,
            "mime_type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "source_url": f"https://www.nso.gov.vn/wp-content/uploads/{name}.xlsx",
        }
    ]


def cpi_router(monkeypatch) -> NsoRouter:
    posts = json.loads(raw("nso_posts_cpi.json"))
    router = NsoRouter(
        posts,
        {
            101: json.loads(raw("nso_media_101.json")),
            100: media_for(100, "cpi-09"),
            102: [],
        },
        {
            "https://www.nso.gov.vn/wp-content/uploads/2026/11/cpi-10.xlsx": cpi_workbook(2026, 10),
            "https://www.nso.gov.vn/wp-content/uploads/cpi-09.xlsx": cpi_workbook(2026, 9),
        },
    )
    monkeypatch.setattr(vn_gso, "request", router)
    return router


def test_gso_fetch_cpi_dates_each_release_by_its_post_time(monkeypatch) -> None:
    router = cpi_router(monkeypatch)
    result = vn_gso.VnGso().fetch("cpi_yoy", start="2026-09", end="2026-10")
    assert [(p.period, p.value) for p in result.points] == [
        ("2026-09", Decimal("5.25")),
        ("2026-10", Decimal("5.25")),
    ]
    assert result.points[0].available_at == utc(2026, 10, 3, 1, 23, 23)
    assert result.points[1].available_at == utc(2026, 11, 3, 2, 1, 54)
    assert {p.pit for p in result.points} == {"vintage"}
    assert result.warnings == ()
    posts_call = next(params for url, params in router.calls if url.endswith("/posts"))
    assert posts_call["tags"] == vn_gso._CPI_TAG
    assert posts_call["after"] == "2026-09-20T00:00:00" and posts_call["before"].startswith(
        "2026-12-30"
    )
    # the press release (post 102) is not a data release and is never queried for media
    assert all(params.get("parent") != 102 for _, params in router.calls)
    assert result.meta.unit == "percent" and result.meta.seasonal == "NSA"
    assert result.citation.source == "vn_gso" and len(result.citation.content_hash) == 64


def test_gso_fetch_keeps_the_months_inside_quarter_and_year_bounds(monkeypatch) -> None:
    router = cpi_router(monkeypatch)
    result = vn_gso.VnGso().fetch("cpi_yoy", start="2026-Q3", end="2026")
    assert [p.period for p in result.points] == ["2026-09", "2026-10"]
    posts_call = next(params for url, params in router.calls if url.endswith("/posts"))
    # the July 2026 release is posted in August, after the 20th of the window's first month
    assert posts_call["after"] == "2026-07-20T00:00:00"


class DatedNsoRouter(NsoRouter):
    """``NsoRouter`` whose posts endpoint honours ``after``/``before`` like WordPress does."""

    def __call__(self, method, url, *, params=None, **kw):
        if url.endswith("/posts"):
            self.calls.append((url, dict(params or {})))
            after, before = params.get("after", ""), params.get("before", "9999")
            kept = [p for p in self.posts if after < p["date_gmt"] < before]
            return json.dumps(kept).encode()
        return super().__call__(method, url, params=params, **kw)


def test_gso_fetch_reads_only_the_releases_of_the_window(monkeypatch) -> None:
    # post times of the live CPI releases (posts?tags=883, listed 2026-12-23): the 29th of the
    # month itself until July 2024, the 6th of the next month from August 2024 on
    posted = {
        (2024, 6): "2024-06-29T01:36:17",
        (2024, 7): "2024-07-29T02:00:37",
        (2024, 8): "2024-09-06T02:07:32",
        (2024, 9): "2024-10-06T02:05:41",
    }
    posts, media, files = [], {}, {}
    for (year, month), when in posted.items():
        pid = year * 100 + month
        title = f"Chỉ số giá tiêu dùng, chỉ số giá vàng và chỉ số giá đô la Mỹ tháng {month}"
        posts.append({"id": pid, "date_gmt": when, "link": "x", "title": {"rendered": title}})
        media[pid] = media_for(pid, f"cpi-{pid}")
        files[f"https://www.nso.gov.vn/wp-content/uploads/cpi-{pid}.xlsx"] = cpi_workbook(
            year, month
        )
    router = DatedNsoRouter(posts[::-1], media, files)
    monkeypatch.setattr(vn_gso, "request", router)

    def workbooks(start: str, end: str) -> tuple[list[str], list[int]]:
        router.calls.clear()
        result = vn_gso.VnGso().fetch("cpi_yoy", start=start, end=end)
        parents = [int(p["parent"]) for url, p in router.calls if url.endswith("/media")]
        return [p.period for p in result.points], sorted(parents)

    # the August release, posted on 6 September, is not read for a September window
    assert workbooks("2024-09", "2024-09") == (["2024-09"], [202409])
    # the July release, posted on 29 July, is read for a July window, the June one is not
    points, read = workbooks("2024-07", "2024-07")
    assert points == ["2024-07"] and 202407 in read and 202406 not in read


def test_gso_cpi_index_carries_the_base_year_as_revision(monkeypatch) -> None:
    cpi_router(monkeypatch)
    result = vn_gso.VnGso().fetch("cpi_index", start="2026-10")
    assert [(p.period, p.value, p.revision) for p in result.points] == [
        ("2026-10", Decimal("108.5"), "base-2024")
    ]
    assert result.meta.unit == "index, base year = 100"


def test_gso_core_cpi_series_reads_the_second_sheet(monkeypatch) -> None:
    cpi_router(monkeypatch)
    result = vn_gso.VnGso().fetch("core_cpi_mom", start="2026-10")
    assert [(p.period, p.value) for p in result.points] == [("2026-10", Decimal("-5.5E-2"))]


def test_gso_implausible_post_dates_fall_back_to_the_calendar(monkeypatch) -> None:
    posts = [
        {
            "id": 101,
            "date_gmt": "2019-11-20T04:28:33",  # a 2019 site-migration date, not a release
            "link": "https://www.nso.gov.vn/x/",
            "title": {
                "rendered": "Chỉ số giá tiêu dùng, chỉ số giá vàng và chỉ số giá đô la Mỹ tháng 10"
            },
        }
    ]
    router = NsoRouter(
        posts,
        {101: json.loads(raw("nso_media_101.json"))},
        {"https://www.nso.gov.vn/wp-content/uploads/2026/11/cpi-10.xlsx": cpi_workbook(2026, 10)},
    )
    monkeypatch.setattr(vn_gso, "request", router)
    point = vn_gso.VnGso().fetch("cpi_yoy", start="2026-10").points[0]
    assert (point.pit, point.available_at) == ("release", utc(2026, 11, 3, 16, 59, 59))
    # a period without a sourced calendar gets no instant at all: the store will estimate it
    posts[0]["title"]["rendered"] += " 2024"
    files = {"https://www.nso.gov.vn/wp-content/uploads/2026/11/cpi-10.xlsx": cpi_workbook(2024, 2)}
    monkeypatch.setattr(
        vn_gso, "request", NsoRouter(posts, {101: json.loads(raw("nso_media_101.json"))}, files)
    )
    early = vn_gso.VnGso().fetch("cpi_yoy", start="2024-02", end="2024-02").points[0]
    assert (early.pit, early.available_at) == ("", None)


def test_gso_unparsable_release_is_skipped_with_a_warning_unless_all_fail(monkeypatch) -> None:
    router = cpi_router(monkeypatch)
    broken = cpi_cells(2026, 9)
    broken["B8"] = "CHỈ SỐ GIÁ THÁNG 9 NĂM 2026 SO VỚI KỲ GỐC"
    router.files["https://www.nso.gov.vn/wp-content/uploads/cpi-09.xlsx"] = make_xlsx(
        [("Cả nước", broken, "visible")]
    )
    result = vn_gso.VnGso().fetch("cpi_yoy", start="2026-09", end="2026-10")
    assert [p.period for p in result.points] == ["2026-10"]
    assert len(result.warnings) == 1 and "skipped post 100" in result.warnings[0]
    router.files["https://www.nso.gov.vn/wp-content/uploads/2026/11/cpi-10.xlsx"] = b"junk"
    with pytest.raises(AdapterError, match="no release in the window could be parsed"):
        vn_gso.VnGso().fetch("cpi_yoy", start="2026-09", end="2026-10")


def test_gso_release_without_an_xlsx_is_skipped(monkeypatch) -> None:
    router = cpi_router(monkeypatch)
    router.media[100] = []
    result = vn_gso.VnGso().fetch("cpi_yoy", start="2026-09", end="2026-10")
    assert [p.period for p in result.points] == ["2026-10"]
    assert "no xlsx attachment" in result.warnings[0]


def test_gso_iip_emits_a_month_again_only_when_it_was_revised(monkeypatch) -> None:
    sep = make_xlsx(
        [("IIP (C4)", iip_cells(2026, 9, [str(100 + n) for n in range(1, 10)]), "visible")]
    )
    revised = [str(100 + n) for n in range(1, 11)]
    revised[8] = "999"  # September restated in the October release
    octo = make_xlsx([("IIP (C4)", iip_cells(2026, 10, revised), "visible")])
    posts = [
        {
            "id": 21,
            "date_gmt": "2026-11-03T02:02:48",
            "link": "https://www.nso.gov.vn/iip-10/",
            "title": {"rendered": "Chỉ số sản xuất công nghiệp tháng Mười năm 2026"},
        },
        {
            "id": 20,
            "date_gmt": "2026-10-03T01:24:34",
            "link": "https://www.nso.gov.vn/iip-09/",
            "title": {"rendered": "Chỉ số sản xuất công nghiệp tháng Chín năm 2026"},
        },
        {
            "id": 19,
            "date_gmt": "2026-10-03T01:00:00",
            "link": "https://www.nso.gov.vn/other/",
            "title": {"rendered": "Ngành than sản xuất vượt kế hoạch"},
        },
    ]
    router = NsoRouter(
        posts,
        {21: media_for(21, "iip-10"), 20: media_for(20, "iip-09")},
        {
            "https://www.nso.gov.vn/wp-content/uploads/iip-10.xlsx": octo,
            "https://www.nso.gov.vn/wp-content/uploads/iip-09.xlsx": sep,
        },
    )
    monkeypatch.setattr(vn_gso, "request", router)
    result = vn_gso.VnGso().fetch("iip_index", start="2026-08", end="2026-10")
    rows = [(p.period, p.value, p.revision, p.available_at) for p in result.points]
    assert rows == [
        ("2026-08", Decimal("108"), "2026-09", utc(2026, 10, 3, 1, 24, 34)),
        ("2026-09", Decimal("109"), "2026-09", utc(2026, 10, 3, 1, 24, 34)),
        ("2026-09", Decimal("999"), "2026-10", utc(2026, 11, 3, 2, 2, 48)),
        ("2026-10", Decimal("110"), "2026-10", utc(2026, 11, 3, 2, 2, 48)),
    ]
    assert next(p for url, p in router.calls if url.endswith("/posts"))["tags"] == vn_gso._IIP_TAG
    growth = vn_gso.VnGso().fetch("iip_yoy", start="2026-10")
    assert [(p.period, p.value) for p in growth.points] == [("2026-10", Decimal("14.75"))]


def test_gso_provider_rejects_bad_requests_and_searches(monkeypatch) -> None:
    monkeypatch.setattr(vn_gso, "request", lambda *a, **k: pytest.fail("no request expected"))
    provider = vn_gso.VnGso()
    with pytest.raises(AdapterError, match="vintage"):
        provider.fetch("cpi_yoy", vintage=utc(2026, 1, 1))
    with pytest.raises(AdapterError, match="unknown series"):
        provider.fetch("gdp")
    with pytest.raises(MacroError):
        provider.fetch("cpi_yoy", start="2026-13")
    assert {m.code for m in provider.search("core inflation")} == {
        "core_cpi_yoy",
        "core_cpi_mom",
        "core_cpi_avg_yoy",
    }
    assert provider.search("manufacturing", limit=2)[0].code.startswith("iip_manufacturing")
    assert vn_gso._SERIES["iip_yoy"][0].concept == "industrial_production_yoy"
    assert vn_gso._SERIES["iip_index"][0].concept == ""
    assert vn_gso._SERIES["cpi_yoy"][0].concept == "cpi_yoy"
    assert all(m.frequency == "M" and m.area == "VNM" for m in provider.search("index", limit=100))
    assert vn_gso.VnGso.publication_lag == {"M": 8, "Q": 8}


# --- HNX yield curve -------------------------------------------------------------------------


def test_hnx_curve_values_and_empty_cells() -> None:
    curve = vn_bonds.parse_curve(raw("hnx_curve.html"))
    assert curve is not None
    assert curve["yield_spot_3m"] == Decimal("1.1000000001")
    assert curve["yield_spot_annual_3m"] == Decimal("1.2000000002")
    assert "yield_par_3m" not in curve and "yield_par_9m" not in curve  # empty cells are dropped
    assert curve["yield_par_1y"] == Decimal("1.8")
    assert curve["yield_spot_10y"] == Decimal("3.4123456789")
    assert len(curve) == 33 - 3 and all(isinstance(v, Decimal) for v in curve.values())


def test_hnx_no_data_day_is_none() -> None:
    assert vn_bonds.parse_curve(raw("hnx_nodata.html")) is None


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("Par yield (%)", "Par yield"),
        ('<td class="tdCenterAlign">5 năm</td>', '<td class="tdCenterAlign">4 năm</td>'),
        ('<td class="tdCenterAlign">20 năm</td>', '<td class="tdCenterAlign">30 tuổi</td>'),
        ("1,7</td>", "1.7</td>"),
        (
            '<tr><td class="tdCenterAlign">15 năm</td>',
            '<tr><td class="tdCenterAlign">15 năm</td><td>x</td>',
        ),
    ],
)
def test_hnx_layout_changes_fail_loudly(old, new) -> None:
    html = raw("hnx_curve.html").decode()
    assert old in html
    with pytest.raises(AdapterError, match="layout changed"):
        vn_bonds.parse_curve(html.replace(old, new, 1).encode())
    with pytest.raises(AdapterError, match="no table"):
        vn_bonds.parse_curve(b"<html>gateway error</html>")


def hnx() -> vn_bonds.VnHnxBonds:
    """A provider whose clock is fixed, so the embedded certificate's expiry cannot flake tests."""
    return vn_bonds.VnHnxBonds(today=lambda: date(2026, 11, 27))


class HnxRouter:
    def __init__(self, trading_days: set[str]) -> None:
        self.trading_days = trading_days
        self.dates: list[str] = []
        self.headers: list[dict] = []

    def __call__(
        self,
        method,
        url,
        *,
        params=None,
        headers=None,
        body=None,
        timeout=15.0,
        limiter=None,
        extra_ca_pem=None,
    ):
        assert extra_ca_pem
        assert method == "POST" and url == vn_bonds._URL
        day = parse_qs(body.decode())["pDate"][0]
        self.dates.append(day)
        self.headers.append(dict(headers or {}))
        return raw("hnx_curve.html" if day in self.trading_days else "hnx_nodata.html")


def test_hnx_fetch_requests_weekdays_and_caches_days(monkeypatch) -> None:
    router = HnxRouter({"25/11/2026", "26/11/2026"})
    monkeypatch.setattr(vn_bonds, "request", router)
    provider = hnx()
    result = provider.fetch("yield_spot_10y", start="2026-11-20", end="2026-11-29")
    # 2026-11-21/22/28/29 are weekend days: no request is made for them.
    assert router.dates == [
        "20/11/2026", "23/11/2026", "24/11/2026", "25/11/2026", "26/11/2026", "27/11/2026"
    ]  # fmt: skip
    assert [(p.period, p.value) for p in result.points] == [
        ("2026-11-25", Decimal("3.4123456789")),
        ("2026-11-26", Decimal("3.4123456789")),
    ]
    assert all(p.available_at is None and p.pit == "" for p in result.points)
    assert result.meta.concept == "" and result.meta.unit == "percent per annum"  # 1y: not 10y
    assert router.headers[0]["Content-Type"].startswith("application/x-www-form-urlencoded")
    again = provider.fetch("yield_par_1y", start="2026-11-25", end="2026-11-26")
    assert [p.value for p in again.points] == [Decimal("1.8"), Decimal("1.8")]
    # 25 November came from the in-memory cache; 26 November, the day before today, is asked again
    assert router.dates[6:] == ["26/11/2026"]
    assert vn_bonds.VnHnxBonds.publication_lag == {"D": 1}


def test_hnx_a_day_published_later_is_seen_by_the_same_provider(monkeypatch) -> None:
    router = HnxRouter(set())
    monkeypatch.setattr(vn_bonds, "request", router)
    today = [date(2026, 11, 23)]  # a Monday, asked before HNX publishes its curve
    provider = vn_bonds.VnHnxBonds(today=lambda: today[0])
    assert provider.fetch("yield_par_10y", start="2026-11-23").points == ()
    router.trading_days.add("23/11/2026")  # published in the afternoon
    assert [p.period for p in provider.fetch("yield_par_10y", start="2026-11-23").points] == [
        "2026-11-23"
    ]
    today[0] = date(2026, 11, 30)
    provider.fetch("yield_par_10y", start="2026-11-23", end="2026-11-23")
    provider.fetch("yield_par_10y", start="2026-11-23", end="2026-11-23")
    assert router.dates.count("23/11/2026") == 3  # a week later the day is final and cached


def test_hnx_asks_once_for_an_old_day_without_a_curve(monkeypatch) -> None:
    # 30 April and 1 May 2026 are Vietnamese holidays: HNX answers "no data" for them
    router = HnxRouter({"27/04/2026", "28/04/2026", "29/04/2026"})
    monkeypatch.setattr(vn_bonds, "request", router)
    provider = hnx()  # today is 2026-11-27
    for code in ("yield_spot_10y", "yield_par_1y"):
        provider.fetch(code, start="2026-04-27", end="2026-05-01")
    assert len(router.dates) == 5  # each weekday once, the two holidays included
    # a day without a curve stays open for a week: 2026-11-20 is asked again, 11-19 is not
    router.dates.clear()
    for _ in range(2):
        provider.fetch("yield_spot_10y", start="2026-11-19", end="2026-11-20")
    assert router.dates == ["19/11/2026", "20/11/2026", "20/11/2026"]


def test_hnx_fetch_caps_the_number_of_days_keeping_the_latest(monkeypatch) -> None:
    router = HnxRouter(set())
    monkeypatch.setattr(vn_bonds, "request", router)
    result = hnx().fetch("yield_spot_5y", start="2020-01-01", end="2021-12-31")
    assert len(router.dates) == vn_bonds._MAX_DAYS
    assert router.dates[-1] == "31/12/2021"
    assert result.points == () and "continue with end=" in result.warnings[0]


def test_hnx_accepts_any_canonical_period_as_bounds(monkeypatch) -> None:
    router = HnxRouter({"02/11/2026", "27/11/2026"})
    monkeypatch.setattr(vn_bonds, "request", router)
    result = hnx().fetch("yield_spot_10y", start="2026-11", end="2026-Q4")
    assert router.dates[0] == "02/11/2026" and router.dates[-1] == "27/11/2026"
    assert [p.period for p in result.points] == ["2026-11-02", "2026-11-27"]


def test_hnx_passes_the_embedded_intermediate_certificate(monkeypatch) -> None:
    seen: list[dict] = []

    def capture(method, url, **kwargs):
        seen.append(kwargs)
        return raw("hnx_nodata.html")

    monkeypatch.setattr(vn_bonds, "request", capture)
    hnx().fetch("yield_spot_5y", start="2026-11-24", end="2026-11-26")
    assert len(seen) == 3
    pem = seen[0]["extra_ca_pem"]
    assert all(call["extra_ca_pem"] is pem for call in seen)
    assert pem == vn_bonds._INTERMEDIATE_PEM
    assert pem.startswith("-----BEGIN CERTIFICATE-----") and pem.rstrip().endswith(
        "-----END CERTIFICATE-----"
    )


def test_hnx_embedded_certificate_matches_its_documented_fingerprint() -> None:
    import base64
    import hashlib

    body = "".join(vn_bonds._INTERMEDIATE_PEM.strip().splitlines()[1:-1])
    digest = hashlib.sha256(base64.b64decode(body)).hexdigest().upper()
    assert ":".join(digest[i : i + 2] for i in range(0, 64, 2)) == (
        "1B:29:28:02:1A:4B:89:CF:0F:57:2A:24:36:E9:14:E2:54:12:AD:58:ED:EE:22:1E:6C:7C:3C:54:37:17:9A:26"
    )


def test_hnx_fails_clearly_when_the_embedded_certificate_has_expired(monkeypatch) -> None:
    monkeypatch.setattr(vn_bonds, "request", lambda *a, **k: pytest.fail("no request expected"))
    expired = vn_bonds.VnHnxBonds(today=lambda: date(2027, 7, 17))
    with pytest.raises(AdapterError, match="expired on 2027-07-16"):
        expired.fetch("yield_spot_5y", start="2027-07-01", end="2027-07-01")


def test_hnx_warns_in_the_last_sixty_days_before_expiry(monkeypatch) -> None:
    monkeypatch.setattr(vn_bonds, "request", lambda *a, **k: raw("hnx_nodata.html"))
    near = vn_bonds.VnHnxBonds(today=lambda: date(2027, 6, 1))
    result = near.fetch("yield_spot_5y", start="2027-05-31", end="2027-05-31")
    assert "expires on 2027-07-16" in result.warnings[0]
    fine = vn_bonds.VnHnxBonds(today=lambda: date(2026, 11, 27))
    assert fine.fetch("yield_spot_5y", start="2026-11-26", end="2026-11-26").warnings == ()


def test_hnx_rejects_vintage_unknown_codes_and_bad_bounds(monkeypatch) -> None:
    monkeypatch.setattr(vn_bonds, "request", lambda *a, **k: pytest.fail("no request expected"))
    provider = hnx()
    with pytest.raises(AdapterError, match="vintage"):
        provider.fetch("yield_spot_5y", vintage=utc(2026, 1, 1))
    with pytest.raises(AdapterError, match="unknown series"):
        provider.fetch("nope")
    with pytest.raises(MacroError):
        provider.fetch("yield_spot_5y", start="2026-13")
    assert [m.code for m in provider.search("yield_par_10y")] == ["yield_par_10y"]


# --- provider facts --------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [vn_sbv.VnSbv, vn_gso.VnGso, vn_bonds.VnHnxBonds])
def test_provider_info_and_protocol(cls) -> None:
    assert isinstance(cls.info, MacroProviderInfo)
    info = cls.info
    assert info.areas == ("VNM",) and not info.requires_key and info.env == ()
    assert info.verified and "2026-11-27" in info.verified
    assert any("parser" in note for note in info.notes)
    assert info.terms_url.startswith("https://") and info.docs_url.startswith("https://")
    assert isinstance(cls(), MacroProvider)


def test_catalogs_use_canonical_metadata() -> None:
    for provider in (vn_sbv.VnSbv(), vn_gso.VnGso(), vn_bonds.VnHnxBonds()):
        metas = provider.search("", limit=10_000)
        assert len(metas) > 10
        assert len({m.id for m in metas}) == len(metas)
        assert all(m.frequency in {"D", "M"} and m.area == "VNM" and m.unit for m in metas)
        assert all(m.source_url.startswith("https://") and m.license for m in metas)
    assert vn_sbv.VnSbv().search("central")[0].unit == "VND per USD"


# --- live checks (skipped unless VIETQUANT_LIVE_MACRO=1) --------------------------------------


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live checks")
def test_live_sbv_rates() -> None:
    provider = vn_sbv.VnSbv()
    central = provider.fetch("central_rate_usd")
    assert central.points and central.points[0].value > 10_000
    policy = provider.fetch("policy_refinancing_rate")
    assert policy.points and Decimal("0") < policy.points[0].value < Decimal("20")
    overnight = provider.fetch("interbank_rate_on")
    assert overnight.points and Decimal("0") < overnight.points[0].value < Decimal("30")


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live checks")
def test_live_gso_cpi_release() -> None:
    result = vn_gso.VnGso().fetch("cpi_yoy", start="2026-09", end="2026-10")
    assert [p.period for p in result.points] == ["2026-09", "2026-10"]
    assert all(p.pit == "vintage" for p in result.points)
    assert all(Decimal("-5") < p.value < Decimal("30") for p in result.points)


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live checks")
def test_live_hnx_curve() -> None:
    result = vn_bonds.VnHnxBonds().fetch("yield_spot_10y", start="2026-11-23", end="2026-11-27")
    assert result.points and all(Decimal("0") < p.value < Decimal("20") for p in result.points)
