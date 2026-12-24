"""Country table and dated group memberships."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from vietquant.macro import regions
from vietquant.macro.model import MacroError


def test_country_table() -> None:
    vn = regions.country("vnm")
    assert (vn.code, vn.region, vn.income) == ("VNM", "EAS", "UMC")
    assert regions.country("USA").region == "NAC"
    assert regions.country("TWN").income == ""
    with pytest.raises(MacroError):
        regions.country("WLD")
    with pytest.raises(MacroError):
        regions.country("")


def test_aggregates() -> None:
    for code in ("WLD", "EAS", "ECS", "SAS", "LCN", "MEA", "NAC", "SSF", "ASEAN", "EA20", "euu"):
        assert regions.is_aggregate(code)
    assert not regions.is_aggregate("VNM")
    with pytest.raises(MacroError, match="no member list"):
        regions.members("WLD")


def test_asean_dates() -> None:
    assert "TLS" not in regions.members("ASEAN", date(2025, 10, 25))
    assert "TLS" in regions.members("ASEAN", date(2025, 10, 26))
    assert len(regions.members("ASEAN", date(2025, 10, 26))) == 11
    assert regions.members("ASEAN", date(1994, 1, 1)) == ("BRN", "IDN", "MYS", "PHL", "SGP", "THA")
    assert "VNM" in regions.members("ASEAN", date(1995, 7, 28))
    assert "VNM" not in regions.members("ASEAN", date(1995, 7, 27))
    assert len(regions.members("ASEAN+3", date(2026, 1, 1))) == 14
    assert "CHN" not in regions.members("ASEAN+3", date(1997, 1, 1))


def test_eu_uk_exit_and_euro_area() -> None:
    assert "GBR" in regions.members("EU", date(2020, 1, 31))
    assert "GBR" not in regions.members("EU", date(2020, 2, 1))
    assert len(regions.members("EU", date(2019, 12, 31))) == 28
    assert len(regions.members("EU", date(2026, 11, 27))) == 27
    assert len(regions.members("EA", date(2022, 12, 31))) == 19
    assert "HRV" in regions.members("EA", date(2023, 1, 1))
    assert "BGR" not in regions.members("EA", date(2025, 12, 31))
    assert "BGR" in regions.members("EA", date(2026, 1, 1))
    assert len(regions.members("EMU", date(2026, 11, 27))) == 21
    assert len(regions.members("EA20")) == 20 and "BGR" not in regions.members("EA20")
    with pytest.raises(MacroError):
        regions.members("EA25")


def test_other_groups() -> None:
    assert regions.members("G7", date(1975, 12, 1)) == ("DEU", "FRA", "GBR", "ITA", "JPN", "USA")
    assert "CAN" in regions.members("G7", date(1976, 6, 27))
    assert len(regions.members("G20", date(2026, 1, 1))) == 19
    assert regions.members("G20", date(1999, 12, 15)) == ()
    blocs = regions.members("G20", date(2024, 1, 1), include_blocs=True)
    assert {"AFU", "EUU"} <= set(blocs)
    assert "AFU" not in regions.members("G20", date(2023, 9, 8), include_blocs=True)
    assert len(regions.members("OECD", date(2026, 1, 1))) == 38
    assert "CRI" not in regions.members("OECD", date(2021, 5, 24))
    assert len(regions.members("OED", date(2026, 1, 1))) == 38
    assert len(regions.members("APEC", date(2026, 1, 1))) == 21
    assert "PER" not in regions.members("APEC", date(1997, 1, 1))
    # MFAT: the UK accession protocol entered into force on 15 December 2024
    assert "GBR" not in regions.members("CPTPP", date(2024, 12, 14))
    assert "GBR" in regions.members("CPTPP", date(2024, 12, 15))
    assert len(regions.members("CPTPP", date(2026, 1, 1))) == 12
    assert "PHL" not in regions.members("RCEP", date(2023, 6, 1))
    assert len(regions.members("RCEP", date(2023, 6, 2))) == 15


def test_brics_expansions_and_dispute() -> None:
    assert len(regions.members("BRICS", date(2023, 12, 31))) == 5
    assert "IDN" not in regions.members("BRICS", date(2025, 1, 5))
    assert "IDN" in regions.members("BRICS", date(2025, 1, 6))
    assert "EGY" in regions.members("BRICS", date(2024, 1, 1))
    assert "ARG" not in regions.members("BRICS", date(2026, 1, 1))
    assert "SAU" in regions.disputed("brics")
    assert regions.disputed("G7") == {}


def test_world_bank_groups_and_resolve() -> None:
    assert "VNM" in regions.members("EAS") and "VNM" in regions.members("UMC")
    assert "USA" in regions.members("NAC") and len(regions.members("NAC")) == 3
    assert regions.resolve("ASEAN", date(2020, 1, 1))[:2] == ("BRN", "IDN")
    out = regions.resolve(["VNM", "ASEAN", "usa"], date(2020, 1, 1))
    assert out[0] == "VNM" and out.count("VNM") == 1 and out[-1] == "USA"
    assert len(out) == 11
    with pytest.raises(MacroError, match="unknown group"):
        regions.resolve(["ATLANTIS"])
    with pytest.raises(MacroError):
        regions.resolve("WLD")
    assert set(regions.group_names()) >= {"ASEAN", "EU", "EA", "G20", "BRICS", "EAS", "HIC"}


def test_on_validation_and_default_today() -> None:
    with pytest.raises(MacroError, match="datetime.date"):
        regions.members("EU", datetime(2020, 1, 1, tzinfo=UTC))  # type: ignore[arg-type]
    assert "GBR" not in regions.members("EU")
    assert len(regions.members("EU", None)) == 27
    for group in ("ASEAN", "EU", "EA", "G7", "G20", "BRICS", "OECD", "APEC", "CPTPP", "RCEP"):
        for code in regions.members(group):
            regions.country(code)
