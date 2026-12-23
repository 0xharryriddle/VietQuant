"""Tests for studio.textcheck on synthetic text."""

from __future__ import annotations

import unicodedata
from datetime import date

import pytest

from vietquant.studio.facts import FactSheet
from vietquant.studio.textcheck import (
    DISCLAIMER,
    ContentError,
    check_numbers,
    compliance_issues,
    finalize_thread,
    number_tokens,
    x_length,
)


def _sheet() -> FactSheet:
    sheet = FactSheet("demo", date(2026, 11, 25), "Tiêu đề", "Title")
    sheet.add("ret", 0.0123, "pct")
    sheet.add("n", 5, "int")
    return sheet


def test_x_length_cases() -> None:
    assert x_length("a" * 280) == 280
    assert x_length("") == 0
    assert x_length("ệ") == 2
    assert x_length("à đ") == 3  # U+00E0, U+0111 are in the light range
    assert x_length(unicodedata.normalize("NFD", "ệ")) == 2  # decomposed -> NFC first
    assert x_length("see https://example.com/a/very/long/path?q=1 now") == 4 + 23 + 4
    assert x_length("go https://example.com.") == 3 + 23 + 1
    assert x_length("😀") == 2
    assert x_length("👍🏽") == 2
    assert x_length("👨\u200d👩\u200d👧") == 2
    assert x_length("🇻🇳") == 2
    assert x_length("1\ufe0f\u20e3") == 2
    assert x_length("→") == 2


def test_number_tokens_ignore_glued_and_counters() -> None:
    assert number_tokens("VN30 MA200 T+2 Q3 VN30F1M") == []
    assert number_tokens("(1/7) tăng 1,23% và -4.5 pp, +2") == ["1,23%", "-4.5", "+2"]
    assert number_tokens("từ 10-20% trong 2023-2024") == ["10", "20%", "2023", "2024"]
    assert number_tokens("ngày 25/11/2026 và 2026-11-25") == ["25/11/2026", "2026-11-25"]
    assert number_tokens("VND 1,234.5bn và 5 tỷ") == ["1,234.5", "5"]
    assert number_tokens("`4e5abc` [x](charts/a1.png) https://x.io/2024 \u22123") == ["-3"]
    assert number_tokens("giá 1.234,5.") == ["1.234,5"]


def test_check_numbers() -> None:
    allowed = {"1,23%", "+1,23%", "5", "1.234,5 tỷ đồng"}
    assert check_numbers("tăng 1,23% trong 5 phiên, 1.234,5 tỷ đồng VN30", allowed) == []
    assert check_numbers("tăng 1,24% và 1,24%", allowed) == ["number not in fact sheet: 1,24%"]
    assert check_numbers("−1,23%", allowed) != []


@pytest.mark.parametrize(
    "text",
    [
        "Bạn nên mua cổ phiếu này",
        "NÊN MUA",
        "nen mua ngay hôm nay",
        "Khuyến nghị MUA FPT",
        "giá mục tiêu 100.000",
        "xuống tiền đi",
        "múc đi anh em",
        "Mua ngay!",
        "chắc chắn tăng",
        "Bạn nên gom cổ phiếu này ngay.",
        "Hãy gom hàng trước phiên chiều",
        "nhà đầu tư nên gom mua dần",
        "bắt đáy ngay hôm nay",
        "Khuyến nghị tích luỹ HPG",  # the other placement of the tone mark
        "cổ phiếu này không thể lỗ",
    ],
)
def test_compliance_vi_positive(text: str) -> None:
    assert compliance_issues(text, "vi")


@pytest.mark.parametrize(
    "text",
    [
        "Khối ngoại mua ròng 120 tỷ đồng",
        "khối ngoại bán ròng phiên thứ 5",
        "Danh mục mô phỏng có mức sinh lời 2%",
        "mục tiêu của nghiên cứu là đo độ lệch",
        "nên muas",  # not the phrase
        "Thống kê từ dữ liệu quá khứ, không phải khuyến nghị đầu tư.",
        "khối ngoại gom hàng ba phiên liên tiếp",  # describes the market
        "tách hay gom nhóm theo ngành",  # "hay gom" (or group), not "hãy gom"
        "anh ấy bật dậy ngay khi chuông reo",  # not "bắt đáy ngay"
        "không thể lo hết mọi rủi ro",  # not "không thể lỗ"
        "Mỗi cây nến gồm giá mở cửa, cao nhất, thấp nhất và đóng cửa.",
        "Danh mục nên gồm nhiều ngành để so sánh.",
        "Dữ liệu nền gồm 20 phiên.",
        "Nhóm này nên gom lại thành một bảng.",
        "Danh mục nền gồm cổ phiếu vốn hoá lớn.",  # folds to "nen gom co phieu"
    ],
)
def test_compliance_vi_negative(text: str) -> None:
    assert compliance_issues(text, "vi") == []


@pytest.mark.parametrize(
    "text",
    [
        "You should buy this",
        "STRONG BUY",
        "Price target: 10",
        "we recommend it",
        "To the moon!",
        "I recommend accumulating this stock.",
        "You should accumulate on every dip",
        "Go long now, you cannot go wrong",
        "go short now before the print",
        "Load up on shares before earnings",
        "You can't go wrong with this one",
    ],
)
def test_compliance_en_positive(text: str) -> None:
    assert compliance_issues(text, "en")


@pytest.mark.parametrize(
    "text",
    [
        "Foreigners net bought 5bn",
        "net sold for 3 sessions",
        "Historical statistics, not investment advice.",
        "An arbitrage is a risk-free profit.",
        "Foreign funds accumulated shares for three sessions.",
        "Interest should accumulate daily in the cash account.",
        "Fees should accumulate until the crystallisation date.",
        "The trader can load up on evidence first.",
    ],
)
def test_compliance_en_negative(text: str) -> None:
    assert compliance_issues(text, "en") == []


def test_compliance_allow_and_lang() -> None:
    assert compliance_issues("giá mục tiêu", "vi", allow=["Giá Mục Tiêu"]) == []
    with pytest.raises(ValueError):
        compliance_issues("x", "fr")


def test_finalize_adds_disclaimer_and_counters() -> None:
    sheet = _sheet()
    out = finalize_thread(["Tăng 1,23% trong 5 phiên.", "Tiếp."], "vi", sheet)
    assert out[0].endswith("(1/2)")
    assert DISCLAIMER["vi"] in out[1]
    assert out[1].endswith("(2/2)")
    # idempotent on the disclaimer
    again = finalize_thread(["Tăng 1,23%.", out[1].rsplit(" (", 1)[0]], "vi", sheet)
    assert sum(DISCLAIMER["vi"] in post for post in again) == 1
    single = finalize_thread(["Up 1.23%."], "en", sheet, numbering=True)
    assert single == [f"Up 1.23%.\n\n{DISCLAIMER['en']}"]
    assert finalize_thread(["a", "b"], "en", sheet, numbering=False)[0] == "a"


def test_finalize_overflow_makes_extra_post() -> None:
    sheet = _sheet()
    long_post = "a" * 250
    out = finalize_thread([long_post], "en", sheet)
    assert len(out) == 2
    assert out[1].startswith(DISCLAIMER["en"])
    assert out[0] == f"{long_post} (1/2)"
    assert all(x_length(post) <= 280 for post in out)


def test_finalize_reports_all_issues() -> None:
    sheet = _sheet()
    with pytest.raises(ContentError) as caught:
        finalize_thread(["a" * 300, "Bạn nên mua, tăng 9,99%"], "vi", sheet)
    issues = caught.value.issues
    assert any(i.startswith("post 1: 3") and "> 280" in i for i in issues)
    assert any("post 2" in i and "9,99%" in i for i in issues)
    assert any("post 2" in i and "nên mua" in i for i in issues)
    assert str(caught.value) == "; ".join(issues)
    with pytest.raises(ContentError):
        finalize_thread([], "vi", sheet)
    with pytest.raises(ValueError):
        finalize_thread(["x"], "fr", sheet)
