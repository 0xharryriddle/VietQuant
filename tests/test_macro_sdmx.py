"""Offline tests for the SDMX client and the IMF, OECD, BIS, ECB, Eurostat, ILO, ABS and INSEE
providers.

Payloads in ``tests/fixtures/macro/sdmx`` have the real wire shapes with made-up values.  No
network: ``vietquant.macro.sdmx.request`` is monkeypatched.  Live checks run only with
``VIETQUANT_LIVE_MACRO=1``.
"""

from __future__ import annotations

import hashlib
import http.client
import os
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant.adapters.base import AdapterError
from vietquant.macro import sdmx
from vietquant.macro.model import FREQUENCIES, MacroError
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers.abs import AbsProvider
from vietquant.macro.providers.bis import BisProvider
from vietquant.macro.providers.ecb import EcbProvider
from vietquant.macro.providers.eurostat import EurostatProvider
from vietquant.macro.providers.ilo import IloProvider
from vietquant.macro.providers.imf import ImfProvider
from vietquant.macro.providers.insee import InseeProvider
from vietquant.macro.providers.oecd import OecdProvider
from vietquant.macro.sdmx import SdmxService, normalise_period, parse_code

FIXTURES = Path(__file__).parent / "fixtures" / "macro" / "sdmx"
LIVE = os.environ.get("VIETQUANT_LIVE_MACRO") == "1"
ALL = (
    ImfProvider,
    OecdProvider,
    BisProvider,
    EcbProvider,
    EurostatProvider,
    IloProvider,
    AbsProvider,
    InseeProvider,
)


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


class Wire:
    """Fake ``request``: answers by URL suffix and records every call."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, routes: dict[str, bytes]) -> None:
        self.routes = routes
        self.calls: list[dict[str, Any]] = []
        monkeypatch.setattr(sdmx, "request", self)

    def __call__(self, method: str, url: str, **kwargs: Any) -> bytes:
        self.calls.append({"method": method, "url": url, **kwargs})
        for suffix, body in self.routes.items():
            if url.endswith(suffix) or suffix in url:
                return body
        raise AssertionError(f"unexpected request {url}")


# --------------------------------------------------------------------------------------------
# periods and codes


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2025", "2025"),
        ("2025-A1", "2025"),
        ("2025-S1", "2025-S1"),
        ("2025-S2", "2025-S2"),
        ("2025-Q4", "2025-Q4"),
        ("2025-03", "2025-03"),
        ("2025-M03", "2025-03"),
        ("2025-M12", "2025-12"),
        ("2025-W07", "2025-02-16"),
        ("2026-W01", "2026-01-04"),
        ("2020-W53", "2021-01-03"),
        ("2025-03-14", "2025-03-14"),
    ],
)
def test_normalise_period_forms(raw: str, expected: str) -> None:
    assert normalise_period(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["2025-B01", "2025-13", "2025-M00", "2025-W54", "2025-02-30", "20250314", "2025-Q5", "", "x"],
)
def test_normalise_period_rejects_other_forms(raw: str) -> None:
    with pytest.raises(MacroError) as info:
        normalise_period(raw)
    assert repr(raw) in str(info.value) or raw == ""


def test_parse_code_forms_and_validation() -> None:
    ecb = EcbProvider.service
    assert parse_code("EXR/D.USD.EUR.SP00.A", ecb) == ("ECB", "EXR", "latest", "D.USD.EUR.SP00.A")
    assert parse_code("ECB,EXR,1.0/D.USD", ecb) == ("ECB", "EXR", "1.0", "D.USD")
    oecd = OecdProvider.service
    assert parse_code("OECD.SDD.STES,DSD_STES@DF_CLI/JPN.M.LI.IX._Z.AA...H", oecd)[1] == (
        "DSD_STES@DF_CLI"
    )
    for bad in ("EXR", "EXR/", "A,B,C,D/x", "EXR/a b", "EXR/a/b", "E XR/x", "EXR,v!/x"):
        with pytest.raises(MacroError):
            parse_code(bad, ecb)
    with pytest.raises(MacroError, match="agency"):
        parse_code("DSD_STES@DF_CLI/JPN", oecd)


# --------------------------------------------------------------------------------------------
# data parsing through providers


def test_ecb_csv_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = fixture("ecb_exr.csv")
    wire = Wire(monkeypatch, {"/data/ECB,EXR/D.USD.EUR.SP00.A": raw})
    result = EcbProvider().fetch("EXR/D.USD.EUR.SP00.A", start="2025-01-01", end="2025-01-31")
    assert [(p.period, p.value) for p in result.points] == [
        ("2025-01-02", Decimal("1.1001")),
        ("2025-01-07", Decimal("1.1042")),
    ]  # NaN and empty values dropped; 2025-02-03 is outside the window
    assert all(isinstance(p.value, Decimal) and p.available_at is None for p in result.points)
    assert result.warnings == ("dropped 2 missing observations",)
    meta = result.meta
    assert (meta.id, meta.frequency, meta.unit, meta.scale) == (
        "ecb:EXR/D.USD.EUR.SP00.A",
        "D",
        "USD",
        0,
    )
    assert meta.title == "US dollar/Euro ECB reference exchange rate"
    assert "ESCB" in meta.license
    call = wire.calls[0]
    assert call["url"] == "https://data-api.ecb.europa.eu/service/data/ECB,EXR/D.USD.EUR.SP00.A"
    assert call["params"] == {
        "format": "csvdata",
        "startPeriod": "2025-01-01",
        "endPeriod": "2025-01-31",
    }
    assert call["headers"] == {"Accept": "*/*"}
    cite = result.citation
    assert cite.source == "ecb"
    assert cite.endpoint == call["url"]
    assert cite.content_hash == hashlib.sha256(raw).hexdigest()
    assert cite.params["startPeriod"] == "2025-01-01"
    assert cite.fetched_at.tzinfo is not None


def test_imf_v2_csv_and_3_0_url(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, {"/CPI/%2B/VNM.CPI._T.IX.M": fixture("imf_cpi.csv")})
    result = ImfProvider().fetch("CPI/VNM.CPI._T.IX.M", start="2025-01", end="2025-03")
    assert [p.period for p in result.points] == ["2025-01", "2025-02", "2025-03"]
    assert result.points[0].value == Decimal("101.5000000000001")
    assert result.points[2].value == Decimal("103")
    assert (result.meta.area, result.meta.frequency, result.meta.scale) == ("VNM", "M", 3)
    assert result.meta.unit == "Index"
    call = wire.calls[0]
    assert call["url"] == (
        "https://api.imf.org/external/sdmx/3.0/data/dataflow/IMF.STA/CPI/%2B/VNM.CPI._T.IX.M"
    )
    assert call["params"] == {"c[TIME_PERIOD]": "ge:2025-01-01+le:2025-03-31"}
    assert call["headers"] == {"Accept": "application/vnd.sdmx.data+csv;version=2.0.0"}
    assert result.warnings == ("dropped 1 missing observations",)  # the 1900-M01 placeholder


def test_unit_multiplier_and_annual_periods(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {"/data/OECD.SDD.NAD,DSD_NAAG@DF_NAAG/": fixture("oecd_gdp.csv")})
    result = OecdProvider().fetch("OECD.SDD.NAD,DSD_NAAG@DF_NAAG/JPN.A.B1GQ.JPY.Y")
    assert [(p.period, p.value) for p in result.points] == [
        ("2023", Decimal("550000.5")),
        ("2024", Decimal("560000.25")),
    ]
    assert (result.meta.scale, result.meta.unit, result.meta.area) == (9, "JPY", "JPN")
    assert result.meta.seasonal == "SA"
    assert result.meta.frequency == "A"


def test_quarterly_eurostat_and_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, {"/data/ESTAT,example/": fixture("eurostat_q.csv")})
    result = EurostatProvider().fetch("ESTAT,example/Q.CLV10_MEUR.SCA.EA20", start="2024-Q2")
    assert [(p.period, p.value) for p in result.points] == [("2024-Q2", Decimal("2870000.5"))]
    assert (result.meta.frequency, result.meta.seasonal, result.meta.unit) == (
        "Q",
        "SA",
        "CLV10_MEUR",
    )
    assert wire.calls[0]["params"] == {"format": "SDMX-CSV", "startPeriod": "2024-Q2"}


def test_bis_v1_csv_title_is_stripped(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, {"/data/dataflow/BIS/WS_CBPOL/%2B/D.US": fixture("bis_cbpol.csv")})
    result = BisProvider().fetch("WS_CBPOL/D.US", start="2025-01-01", end="2025-01-02")
    assert result.meta.title == "Central bank policy rates - Example - Daily"
    assert result.meta.area == ""  # BIS uses ISO alpha-2 codes
    assert result.meta.unit == "368"
    assert [p.period for p in result.points] == ["2025-01-01", "2025-01-02"]
    assert wire.calls[0]["params"] == {"startPeriod": "2025-01-01", "endPeriod": "2025-01-02"}


def test_weekly_series_uses_last_day_of_week(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {"/data/ILO,DF_EXAMPLE/": fixture("ilo_weekly.csv")})
    result = IloProvider().fetch("DF_EXAMPLE/VNM.W.UNE_DEAP_RT.SEX_T.AGE_Y15")
    assert [p.period for p in result.points] == ["2025-02-16", "2025-02-23"]
    assert result.meta.frequency == "W"
    assert date.fromisoformat(result.points[0].period).isoweekday() == 7


def test_bad_period_and_conflicts(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {"/data/ECB,BAD/": fixture("bad_period.csv")})
    with pytest.raises(MacroError, match="2025-B01"):
        EcbProvider().fetch("BAD/X.B")
    Wire(monkeypatch, {"/data/ECB,DUP/": fixture("conflict.csv")})
    with pytest.raises(AdapterError, match="conflicting values for 2024"):
        EcbProvider().fetch("DUP/X.A")


def test_multi_series_key_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {"/data/ABS,CPI/": fixture("abs_two_series.csv")})
    with pytest.raises(AdapterError) as info:
        AbsProvider().fetch("CPI/1.10001..50.Q")
    message = str(info.value)
    assert "matched 2 series" in message
    assert "1.10001.10.50.Q" in message and "1.10001.20.50.Q" in message


def test_non_csv_body_and_empty_results(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {"/data/ECB,X/": b"<html>The service is unavailable.</html>"})
    with pytest.raises(AdapterError, match="not SDMX-CSV"):
        EcbProvider().fetch("X/A.B")
    Wire(monkeypatch, {"/data/ECB,X/": b"KEY,TIME_PERIOD,OBS_VALUE\n"})
    with pytest.raises(AdapterError, match="no observations"):
        EcbProvider().fetch("X/A.B")
    Wire(monkeypatch, {"/data/ECB,X/": fixture("ecb_exr.csv")})
    with pytest.raises(AdapterError, match="requested window"):
        EcbProvider().fetch("X/A.B", start="2030")


def test_invalid_bounds_are_macro_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {})
    with pytest.raises(MacroError):
        EcbProvider().fetch("EXR/D.USD", start="2025/01")


def test_insee_xml_series(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, {"/data/FR1,SERIES_BDM/000000001": fixture("insee_series.xml")})
    result = InseeProvider().fetch("SERIES_BDM/000000001", start="2025-01")
    assert [(p.period, p.value) for p in result.points] == [
        ("2025-01", Decimal("121.02")),
        ("2025-02", Decimal("120.36")),
    ]
    assert result.meta.title == "Example price index"
    assert (result.meta.unit, result.meta.frequency, result.meta.area) == ("SO", "M", "")
    assert wire.calls[0]["params"] == {"startPeriod": "2025-01"}
    assert wire.calls[0]["url"].endswith("/data/FR1,SERIES_BDM/000000001")
    Wire(monkeypatch, {"/data/": fixture("insee_two.xml")})
    with pytest.raises(AdapterError, match="matched 2 series"):
        InseeProvider().fetch("SERIES_BDM/1+2")


def test_xml_with_doctype_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {"/data/": fixture("evil.xml")})
    with pytest.raises(AdapterError, match="DOCTYPE"):
        InseeProvider().fetch("SERIES_BDM/1")


# --------------------------------------------------------------------------------------------
# size cap, errors, secrets


def test_size_cap_refuses_large_bodies(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {"/data/": fixture("ecb_exr.csv")})
    small = replace(EcbProvider.service, max_bytes=100)
    monkeypatch.setattr(EcbProvider, "service", small)
    with pytest.raises(AdapterError) as info:
        EcbProvider().fetch("EXR/D.USD.EUR.SP00.A")
    assert "cap" in str(info.value) and "narrower key" in str(info.value)


def test_http_errors_do_not_leak_query_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    # refuse at the socket, under both transports (the kept-alive pool and urllib behind a proxy)
    def refuse(self: Any) -> None:
        raise ConnectionRefusedError("connection refused")

    monkeypatch.setattr(http.client.HTTPConnection, "connect", refuse)
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", refuse)
    provider = EcbProvider()
    with pytest.raises(AdapterError) as info:
        provider.fetch("EXR/D.USD.EUR.SP00.A", start="2025-01-01")
    text = str(info.value)
    assert "startPeriod" not in text and "2025-01-01" not in text
    assert "data-api.ecb.europa.eu/service/data/ECB,EXR/D.USD.EUR.SP00.A" in text
    assert repr(provider) == "EcbProvider()"


# --------------------------------------------------------------------------------------------
# vintages


def test_providers_without_vintages_refuse_them(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, {})
    when = datetime(2025, 1, 1, tzinfo=UTC)
    for cls, code in (
        (EcbProvider, "EXR/D.USD"),
        (OecdProvider, "OECD,X/A"),
        (BisProvider, "WS_CBPOL/D.US"),
        (EurostatProvider, "x/A"),
        (IloProvider, "X/A.B.C.D.E"),
        (AbsProvider, "CPI/1"),
        (InseeProvider, "SERIES_BDM/1"),
    ):
        with pytest.raises(AdapterError, match="does not provide vintages"):
            cls().fetch(code, vintage=when)
    assert wire.calls == []


def test_imf_weo_vintage_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        {
            "structure/dataflow/*/*/*": fixture("imf_flows.json"),
            "/IMF.RES/WEO_2026_APR_VINTAGE/2.0.0/": fixture("imf_cpi.csv"),
            "/IMF.RES/WEO_2025_OCT_VINTAGE/1.0.0/": fixture("imf_cpi.csv"),
            "/IMF.STA/CPI_2026_FEB_VINTAGE/1.0.0/": fixture("imf_cpi.csv"),
        },
    )
    provider = ImfProvider()
    result = provider.fetch("IMF.RES,WEO/VNM.NGDP_RPCH.A", vintage=datetime(2026, 6, 1, tzinfo=UTC))
    assert wire.calls[-1]["url"].endswith("/IMF.RES/WEO_2026_APR_VINTAGE/2.0.0/VNM.NGDP_RPCH.A")
    assert {p.pit for p in result.points} == {"vintage"}
    assert {p.available_at for p in result.points} == {datetime(2026, 4, 15, tzinfo=UTC)}
    assert {p.revision for p in result.points} == {"2026-04-14"}
    assert result.citation.params["vintage"] == "2026-06-01T00:00:00+00:00"
    # Between the two vintages the older one is in force; a vintage before April 15 excludes April.
    older = provider.fetch(
        "IMF.RES,WEO/VNM.NGDP_RPCH.A", vintage=datetime(2026, 4, 14, 12, tzinfo=UTC)
    )
    assert older.points[0].revision == "2025-10-14"
    assert wire.calls[-1]["url"].endswith("WEO_2025_OCT_VINTAGE/1.0.0/VNM.NGDP_RPCH.A")
    with pytest.raises(AdapterError, match="earliest is 2025-10-14"):
        provider.fetch("IMF.RES,WEO/VNM.NGDP_RPCH.A", vintage=datetime(2025, 1, 1, tzinfo=UTC))
    with pytest.raises(MacroError, match="timezone"):
        provider.fetch("IMF.RES,WEO/VNM.NGDP_RPCH.A", vintage=datetime(2026, 6, 1))
    with pytest.raises(AdapterError, match="no vintage snapshots"):
        provider.fetch("IMF.STA,GFS/X", vintage=datetime(2026, 6, 1, tzinfo=UTC))
    # Month-stamped vintages are dated at the end of that month (midnight starting the next).
    month = provider.fetch("IMF.STA,CPI/VNM.CPI._T.IX.M", vintage=datetime(2026, 3, 1, tzinfo=UTC))
    assert {p.available_at for p in month.points} == {datetime(2026, 3, 1, tzinfo=UTC)}
    assert month.points[0].revision == "2026-M02"
    assert wire.calls[-1]["url"].endswith("/IMF.STA/CPI_2026_FEB_VINTAGE/1.0.0/VNM.CPI._T.IX.M")


# --------------------------------------------------------------------------------------------
# structure and search


def test_imf_search_hides_vintages_and_old_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, {"structure/dataflow/*/*/*": fixture("imf_flows.json")})
    provider = ImfProvider()
    hits = provider.search("consumer price")
    assert [h.code for h in hits] == ["IMF.STA,CPI,5.0.0/*"]
    assert hits[0].title == "Consumer Price Index (CPI)"
    assert hits[0].id == "imf:IMF.STA,CPI,5.0.0/*"
    assert [h.code for h in provider.search("world economic")] == ["IMF.RES,WEO,9.0.0/*"]
    assert provider.search("vintage") == []
    assert provider.search("   ") == []
    assert len(wire.calls) == 1  # dataflow list cached on the instance


def test_ecb_search_ranking_and_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {"/dataflow/ECB": fixture("ecb_flows.xml")})
    provider = EcbProvider()
    hits = provider.search("exr")
    assert [h.code for h in hits] == ["ECB,EXR,1.0/all"]
    both = provider.search("e", limit=2)
    assert len(both) == 2
    assert all(h.frequency in FREQUENCIES and h.license for h in hits)
    assert "dataflow template" in hits[0].notes[0]
    assert provider.search("exchange rates")[0].title == "Exchange Rates"


def test_insee_search_matches_french_names(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {"/dataflow/FR1/all/latest": fixture("insee_flows.xml")})
    provider = InseeProvider()
    assert [h.code for h in provider.search("paiements")] == ["FR1,BALANCE-PAIEMENTS,1.0/all"]
    assert provider.search("payments")[0].title == "Balance of payments"


def test_dimensions_and_codes_from_json_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, {"/structure/dataflow/IMF.RES/WEO/%2B": fixture("imf_structure.json")})
    provider = ImfProvider()
    dims = provider.dimensions("IMF.RES,WEO")
    assert [(d.id, d.position) for d in dims] == [
        ("COUNTRY", 0),
        ("INDICATOR", 1),
        ("FREQUENCY", 2),
    ]
    # The codelist is found through the concept scheme and its wildcard version resolves to 1.0.1.
    assert provider.codes("IMF.RES,WEO", "country") == {"VNM": "Viet Nam", "JPN": "Japan"}
    assert provider.codes("IMF.RES,WEO", "INDICATOR") == {"NGDP_RPCH": "Real GDP growth"}
    assert provider.codes("IMF.RES,WEO", "FREQUENCY")["M"] == "Monthly"
    with pytest.raises(AdapterError, match="no dimension 'NOPE'"):
        provider.codes("IMF.RES,WEO", "NOPE")
    assert len(wire.calls) == 1
    assert wire.calls[0]["params"] == {"references": "descendants", "detail": "full"}


def test_dimensions_and_codes_from_xml_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    Wire(monkeypatch, {"/dataflow/ECB/EXR/latest": fixture("ecb_structure.xml")})
    provider = EcbProvider()
    assert [d.id for d in provider.dimensions("EXR")] == ["FREQ", "CURRENCY"]
    assert provider.codes("EXR", "CURRENCY") == {"USD": "US dollar"}
    assert provider.codes("ECB,EXR", "FREQ") == {"D": "Daily", "M": "Monthly"}


# --------------------------------------------------------------------------------------------
# registry facts


@pytest.mark.parametrize("cls", ALL)
def test_provider_info(cls: type[sdmx.SdmxProvider]) -> None:
    info = cls.info
    assert isinstance(info, MacroProviderInfo)
    assert info.name == cls.__module__.rsplit(".", 1)[1]
    assert (
        info.license
        and info.terms_url.startswith("https://")
        and info.docs_url.startswith("https://")
    )
    assert info.requires_key is False and info.env == ()
    assert info.vintages is (cls is ImfProvider)
    assert set(cls.publication_lag) <= set(FREQUENCIES)
    assert all(isinstance(v, int) and v >= 0 for v in cls.publication_lag.values())
    assert cls.service.base.startswith("https://")
    assert isinstance(cls.service, SdmxService)


# --------------------------------------------------------------------------------------------
# live checks (one per provider)

LIVE_CASES = {
    "imf": (ImfProvider, "IMF.STA,CPI/VNM.CPI._T.IX.M", "2025-01", "2025-12", "consumer price"),
    "oecd": (
        OecdProvider,
        "OECD.SDD.STES,DSD_STES@DF_CLI/JPN.M.LI.IX._Z.AA...H",
        "2025-01",
        "2025-12",
        "leading",
    ),
    "bis": (BisProvider, "WS_CBPOL/D.US", "2025-01-01", "2025-03-31", "policy"),
    "ecb": (EcbProvider, "EXR/D.USD.EUR.SP00.A", "2025-01-01", "2025-03-31", "exchange"),
    "eurostat": (EurostatProvider, "prc_hicp_midx/M.I15.CP00.EA", "2025-01", "2025-12", "hicp"),
    "ilo": (
        IloProvider,
        "DF_UNE_DEAP_SEX_AGE_RT/VNM.A.UNE_DEAP_RT.SEX_T.AGE_YTHADULT_YGE15",
        "2015",
        "2025",
        "unemployment",
    ),
    "abs": (AbsProvider, "CPI/1.10001.10.50.Q", "2024-Q1", "2025-Q4", "consumer price"),
    "insee": (InseeProvider, "SERIES_BDM/001769682", "2025-01", "2025-12", "price"),
}


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live macro checks")
@pytest.mark.parametrize("name", sorted(LIVE_CASES))
def test_live_fetch_and_search(name: str) -> None:
    cls, code, start, end, query = LIVE_CASES[name]
    provider = cls()
    result = provider.fetch(code, start=start, end=end)
    assert result.points and all(isinstance(p.value, Decimal) for p in result.points)
    assert provider.search(query, limit=3)
