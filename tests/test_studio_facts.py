"""Tests for studio.facts on synthetic values."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from vietquant.studio.facts import FactSheet, format_value
from vietquant.studio.textcheck import check_numbers
from vietquant.tables import Table


def _sheet() -> FactSheet:
    sheet = FactSheet("demo", date(2026, 11, 25), "Tiêu đề", "Title")
    sheet.add("ret", 0.01234, "pct")
    sheet.add("drop", -0.0456, "pct", label_vi="giảm")
    sheet.add("flow", 1_234_500_000.0, "vnd", decimals=1)
    sheet.add("small", 2_500_000.0, "vnd", decimals=1)
    sheet.add("px", 25300.0, "price")
    sheet.add("n", 1234, "int")
    sheet.add("pts", 1.25, "pp", decimals=1)
    sheet.add("when", date(2026, 3, 9), "date")
    sheet.add("name", "VN30 vs 2,5x", "text")
    sheet.add("missing", None, "number")
    return sheet


def test_format_both_languages() -> None:
    assert format_value(0.01234, "pct", "vi") == "1,23%"
    assert format_value(0.01234, "pct", "en") == "1.23%"
    assert format_value(0.01234, "pct", "vi", signed=True) == "+1,23%"
    assert format_value(-0.01234, "pct", "en", signed=True) == "-1.23%"
    assert format_value(1.25, "pp", "vi", decimals=1) == "1,2 điểm %"
    assert format_value(1.25, "pp", "en", decimals=1) == "1.2 pp"
    assert format_value(1_234_500_000_000, "vnd", "vi", decimals=1) == "1.234,5 tỷ đồng"
    assert format_value(1_234_500_000_000, "vnd", "en", decimals=1) == "VND 1,234.5bn"
    assert format_value(2_500_000, "vnd", "vi", decimals=1) == "2,5 triệu đồng"
    assert format_value(2_500_000, "vnd", "en", decimals=1) == "VND 2.5m"
    assert format_value(-3e9, "vnd", "en", decimals=1) == "VND -3.0bn"
    assert format_value(3e9, "vnd", "vi", decimals=0, signed=True) == "+3 tỷ đồng"
    assert format_value(25300, "price", "vi") == "25.300"
    assert format_value(25300, "price", "en") == "25,300"
    assert format_value(1234.4, "int", "vi") == "1.234"
    assert format_value(1234.5678, "number", "vi", decimals=3) == "1.234,568"
    assert format_value(1.5, "ratio", "en") == "1.50"
    assert format_value(date(2026, 11, 25), "date", "vi") == "25/11/2026"
    assert format_value(date(2026, 11, 25), "date", "en") == "25 Nov 2026"
    assert format_value("abc", "text", "en") == "abc"
    assert format_value(None, "pct", "vi") == "—"
    assert format_value(float("nan"), "number", "en") == "—"


def test_zero_has_no_sign_and_errors() -> None:
    assert format_value(-0.00001, "pct", "en", signed=True) == "0.00%"
    with pytest.raises(ValueError):
        format_value(1, "bogus", "vi")
    with pytest.raises(ValueError):
        format_value(1, "pct", "fr")
    with pytest.raises(ValueError):
        format_value("x", "pct", "vi")


def test_add_validation_and_lookup() -> None:
    sheet = _sheet()
    with pytest.raises(ValueError, match="duplicate"):
        sheet.add("ret", 1, "int")
    with pytest.raises(ValueError, match="kind"):
        sheet.add("zzz", 1, "bogus")
    with pytest.raises(KeyError, match="nope"):
        sheet.fmt("nope", "vi")
    assert sheet.value("n") == 1234
    assert sheet.fmt("ret", "en", signed=True) == "+1.23%"
    assert sheet.fmt("missing", "vi") == "—"


@pytest.mark.parametrize("lang", ["vi", "en"])
def test_allowed_numbers_round_trip(lang: str) -> None:
    sheet = _sheet()
    parts = [
        sheet.fmt("ret", lang, signed=True),
        sheet.fmt("drop", lang),
        sheet.fmt("flow", lang),
        sheet.fmt("small", lang),
        sheet.fmt("px", lang),
        sheet.fmt("n", lang),
        sheet.fmt("pts", lang),
        sheet.fmt("when", lang),
        sheet.fmt("name", lang),
        format_value(sheet.as_of, "date", lang),
    ]
    allowed = sheet.allowed_numbers(lang)
    assert check_numbers("; ".join(parts), allowed) == []
    # magnitude of a negative fact is allowed ("giảm 4,56%"), an invented figure is not
    magnitude = format_value(0.0456, "pct", lang)
    assert check_numbers(f"fell {magnitude}", allowed) == []
    assert check_numbers("up 9.99%", allowed)
    assert check_numbers("up +4,57%", allowed)


def test_json_round_trip_and_hash() -> None:
    sheet = _sheet()
    sheet.tables["t"] = Table(
        {
            "d": [date(2026, 1, 2), None],
            "x": [1.5, float("inf")],
            "s": ["a", "b"],
            "ts": [datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC), None],
        },
        name="t",
    )
    sheet.notes.append("note")
    sheet.provenance["data_sha256"] = "abc"
    sheet.provenance["when"] = date(2026, 1, 1)
    data = sheet.to_json()
    again = FactSheet.from_json(data)
    assert again.to_json() == data
    assert again.sha256() == sheet.sha256()
    assert again.value("when") == date(2026, 3, 9)
    assert again.tables["t"]["d"][0] == date(2026, 1, 2)
    assert again.tables["t"]["x"][1] is None
    other = _sheet()
    assert other.sha256() != sheet.sha256()
    other.add("extra", 1, "int")
    assert other.sha256() != _sheet().sha256()
