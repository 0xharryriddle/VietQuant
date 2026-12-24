"""Offline tests for the global aggregator providers: World Bank, DBnomics, FRED/ALFRED, Comtrade.

Responses in ``tests/fixtures/macro/global`` have the real wire shapes with made-up values.  No
network and no real keys: the module-level ``request`` of each provider is replaced by a router.
Live checks run only with ``VIETQUANT_LIVE_MACRO=1`` (FRED additionally needs ``FRED_API_KEY``).
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant.adapters.base import AdapterError, MissingCredentials
from vietquant.macro.model import MacroError
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import comtrade, dbnomics, fred, worldbank
from vietquant.macro.providers.comtrade import Comtrade
from vietquant.macro.providers.dbnomics import DBnomics
from vietquant.macro.providers.fred import FredProvider
from vietquant.macro.providers.worldbank import WorldBank

FIXTURES = Path(__file__).parent / "fixtures" / "macro" / "global"
LIVE = os.environ.get("VIETQUANT_LIVE_MACRO") == "1"
SECRET = "k3y-s3cret-value"


def fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


class Router:
    """Stand-in for ``request``: the first route whose suffix ends the URL path answers."""

    def __init__(self) -> None:
        self.routes: list[tuple[str, Any]] = []
        self.calls: list[dict[str, Any]] = []

    def add(self, suffix: str, body: Any) -> Router:
        self.routes.append((suffix, body))
        return self

    def __call__(
        self,
        method: str,
        url: str,
        *,
        params: Any = None,
        headers: Any = None,
        body: Any = None,
        timeout: float = 15.0,
        limiter: Any = None,
    ) -> bytes:
        path = url.split("?")[0]
        call = {
            "method": method,
            "url": path,
            "params": dict(params or {}),
            "headers": dict(headers or {}),
        }
        self.calls.append(call)
        for suffix, answer in self.routes:
            if path.endswith(suffix):
                result = answer(call) if callable(answer) else answer
                if isinstance(result, Exception):
                    raise result
                return result
        raise AssertionError(f"unrouted request {path}")

    def paths(self) -> list[str]:
        return [c["url"] for c in self.calls]


# --------------------------------------------------------------------------------------------
# World Bank
# --------------------------------------------------------------------------------------------


def wb_router(monkeypatch: pytest.MonkeyPatch) -> Router:
    router = (
        Router()
        .add(
            "/country/VNM/indicator/FP.CPI.TOTL.ZG",
            lambda c: fixture(f"wb_data_p{c['params']['page']}.json"),
        )
        .add("/indicator/FP.CPI.TOTL.ZG", fixture("wb_indicator_cpi.json"))
        .add("/sources/57/version", fixture("wb_versions.json"))
        .add(
            "/country/VNM/series/FP.CPI.TOTL.ZG/time/all/version/202104",
            fixture("wb_archive_202104.json"),
        )
        .add(
            "/country/VNM/series/FP.CPI.TOTL.ZG/time/all/version/202009",
            fixture("wb_archive_202009.json"),
        )
        .add("/indicator", fixture("wb_indicators.json"))
    )
    monkeypatch.setattr(worldbank, "request", router)
    return router


def test_worldbank_fetch_pages_drops_null_and_infers_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    router = wb_router(monkeypatch)
    result = WorldBank().fetch("VNM.FP.CPI.TOTL.ZG")
    assert [p.period for p in result.points] == [
        "2020",
        "2021",
        "2023",
        "2024",
    ]  # 2022 null dropped
    assert result.points[-1].value == Decimal("3.5012345678901")  # exact, not float-rounded
    assert all(p.available_at is None and p.pit == "" for p in result.points)
    meta = result.meta
    assert (meta.id, meta.frequency, meta.area, meta.unit, meta.scale) == (
        "worldbank:VNM.FP.CPI.TOTL.ZG",
        "A",
        "VNM",
        "annual %",
        0,
    )
    assert meta.license == "CC BY 4.0"
    assert any("inferred" in n for n in meta.notes)
    pages = [
        c["params"]["page"]
        for c in router.calls
        if c["url"].endswith("VNM/indicator/FP.CPI.TOTL.ZG")
    ]
    assert pages == [1, 2]  # followed `pages`
    assert result.citation.source == "worldbank"
    assert result.citation.endpoint.endswith("/country/VNM/indicator/FP.CPI.TOTL.ZG")
    assert len(result.citation.content_hash) == 64


def test_worldbank_range_and_period_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    wb_router(monkeypatch)
    result = WorldBank().fetch("VNM.FP.CPI.TOTL.ZG", start="2021", end="2023")
    assert [p.period for p in result.points] == ["2021", "2023"]
    assert worldbank._canonical_period("2020Q3") == "2020-Q3"
    assert worldbank._canonical_period("2020M03") == "2020-03"
    assert worldbank._canonical_period("2020S2") == "2020-S2"
    with pytest.raises(AdapterError):
        worldbank._canonical_period("FY2020")
    with pytest.raises(AdapterError):
        worldbank._canonical_period("2020M13")
    with pytest.raises(MacroError):
        WorldBank().fetch("VNM.FP.CPI.TOTL.ZG", start="2024", end="2020")


def test_worldbank_code_validation_and_api_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    router = wb_router(monkeypatch)
    with pytest.raises(AdapterError, match="invalid World Bank code"):
        WorldBank().fetch("VIETNAM-CPI")
    message = [
        {
            "message": [
                {"id": "175", "key": "Invalid format", "value": "The indicator was not found."}
            ]
        }
    ]
    router.routes.insert(0, ("/indicator/NOPE.X", json.dumps(message).encode()))
    with pytest.raises(AdapterError, match="indicator was not found"):
        WorldBank().fetch("VNM.NOPE.X")
    router.routes.insert(0, ("/indicator/HTML.X", b"<html>Request Error</html>"))
    with pytest.raises(AdapterError, match="invalid JSON"):
        WorldBank().fetch("VNM.HTML.X")


def test_worldbank_search_ranks_and_filters_by_area(monkeypatch: pytest.MonkeyPatch) -> None:
    router = wb_router(monkeypatch)
    provider = WorldBank()
    found = provider.search("consumer price", limit=10)
    assert [m.code for m in found] == [
        "WLD.FP.CPI.TOTL",
        "WLD.FP.CPI.TOTL.ZG",
    ]  # shorter name first
    scoped = provider.search("inflation @vnm")
    assert [m.code for m in scoped] == ["VNM.FP.CPI.TOTL.ZG"]
    assert scoped[0].area == "VNM" and scoped[0].unit == "annual %"
    provider.search("gdp")
    assert router.paths().count(router.paths()[0]) == 1  # catalogue downloaded once per instance
    assert provider.search("gdp", limit=0) == []
    with pytest.raises(AdapterError, match="empty"):
        provider.search("  @VNM")


def test_worldbank_vintage_uses_archive_edition_and_month_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router = wb_router(monkeypatch)
    provider = WorldBank()
    result = provider.fetch("VNM.FP.CPI.TOTL.ZG", vintage=utc(2021, 6, 1))
    assert [(p.period, p.value) for p in result.points] == [
        ("2019", Decimal("2.8")),
        ("2020", Decimal("3.1")),
    ]
    assert {p.revision for p in result.points} == {"202104"}
    assert {p.pit for p in result.points} == {"vintage"}
    assert {p.available_at for p in result.points} == {utc(2021, 4, 30, 23, 59, 59)}
    assert any("/version/202104" in p for p in router.paths())
    # April 2021's edition is not yet complete on 15 April: fall back to September 2020.
    earlier = provider.fetch("VNM.FP.CPI.TOTL.ZG", vintage=utc(2021, 4, 15))
    assert {p.revision for p in earlier.points} == {"202009"}
    assert [p.period for p in earlier.points] == ["2019"]  # 2020 was null in that edition
    assert (
        router.paths().count(next(p for p in router.paths() if p.endswith("/sources/57/version")))
        == 1
    )
    with pytest.raises(AdapterError, match="no WDI archive edition"):
        provider.fetch("VNM.FP.CPI.TOTL.ZG", vintage=utc(2019, 1, 1))
    with pytest.raises(AdapterError, match="needs vintage"):
        provider.fetch("57/VNM.FP.CPI.TOTL.ZG")
    with pytest.raises(AdapterError, match="only available for WDI"):
        provider.fetch("40/VNM.FP.CPI.TOTL.ZG", vintage=utc(2021, 6, 1))
    with pytest.raises(AdapterError, match="timezone-aware"):
        provider.fetch("VNM.FP.CPI.TOTL.ZG", vintage=datetime(2021, 6, 1))


def test_worldbank_publication_lag_and_info() -> None:
    assert isinstance(WorldBank.info, MacroProviderInfo)
    assert WorldBank.info.requires_key is False and WorldBank.info.vintages is True
    assert WorldBank.publication_lag["A"] > 365


# --------------------------------------------------------------------------------------------
# DBnomics
# --------------------------------------------------------------------------------------------


def db_router(monkeypatch: pytest.MonkeyPatch) -> Router:
    router = (
        Router()
        .add("/series/NBS/M_A0205/A020501", fixture("db_series_nbs_monthly.json"))
        .add("/series/NBS/M_A0205", fixture("db_series_list.json"))
        .add("/search", fixture("db_search.json"))
        .add("/datasets/IMF", fixture("db_datasets_imf.json"))
        .add("/series/IMF/WEO:2024-04/VNM.NGDP_RPCH.pcent_change", fixture("db_weo_2024_04.json"))
        .add("/series/IMF/WEO:2024-10/VNM.NGDP_RPCH.pcent_change", fixture("db_weo_2024_10.json"))
        .add("/series/IMF/WEO:2023-10/VNM.NGDP_RPCH.pcent_change", fixture("db_weo_2023_10.json"))
        .add("/series/IMF/WEO:2019-04/VNM.NGDP_RPCH.pcent_change", fixture("db_weo_2023_10.json"))
    )
    monkeypatch.setattr(dbnomics, "request", router)
    return router


def test_dbnomics_fetch_monthly_series_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    db_router(monkeypatch)
    result = DBnomics().fetch("NBS/M_A0205/A020501")
    assert [(p.period, p.value) for p in result.points] == [
        ("2025-01", Decimal("5.1")),
        ("2025-03", Decimal("6.25")),  # "NA" dropped, not filled
        ("2025-04", Decimal("7")),
    ]
    assert all(p.available_at is None for p in result.points)
    meta = result.meta
    assert meta.id == "dbnomics:NBS/M_A0205/A020501"
    assert (meta.frequency, meta.unit, meta.area) == ("M", "%", "CHN")
    assert meta.license == "provider terms: http://data.stats.gov.cn/english/"
    assert any("provider_code NBS" in n for n in meta.notes)
    assert result.citation.endpoint.endswith("/series/NBS/M_A0205/A020501")
    ranged = DBnomics().fetch("NBS/M_A0205/A020501", start="2025-02", end="2025-03")
    assert [p.period for p in ranged.points] == ["2025-03"]


def test_dbnomics_period_mapping() -> None:
    mapping = dbnomics._canonical_period
    assert mapping("2025") == ("2025", False)
    assert mapping("2025-S1") == ("2025-S1", False)
    assert mapping("2025-Q4") == ("2025-Q4", False)
    assert mapping("2025-03") == ("2025-03", False)
    assert mapping("2025-03-14") == ("2025-03-14", False)
    assert mapping("2025-W07") == ("2025-02-16", True)  # Sunday of ISO week 7
    with pytest.raises(AdapterError, match="bimonthly"):
        mapping("2025-B1")
    with pytest.raises(AdapterError):
        mapping("2025-W54")
    with pytest.raises(AdapterError):
        mapping("March 2025")


def test_dbnomics_weekly_and_bimonthly_series(monkeypatch: pytest.MonkeyPatch) -> None:
    doc = json.loads(fixture("db_series_nbs_monthly.json"))
    series = doc["series"]["docs"][0]
    series.update({"@frequency": "weekly", "period": ["2025-W07", "2025-W08"], "value": [1, 2]})
    router = Router().add("/series/NBS/M_A0205/A020501", json.dumps(doc).encode())
    monkeypatch.setattr(dbnomics, "request", router)
    result = DBnomics().fetch("NBS/M_A0205/A020501")
    assert result.meta.frequency == "W"
    assert [p.period for p in result.points] == ["2025-02-16", "2025-02-23"]
    series.update({"@frequency": "bi-monthly", "period": ["2025-B1"], "value": [1]})
    router.routes[0] = ("/series/NBS/M_A0205/A020501", json.dumps(doc).encode())
    with pytest.raises(AdapterError, match="bimonthly"):
        DBnomics().fetch("NBS/M_A0205/A020501")


def test_dbnomics_bi_annual_series_are_half_yearly(monkeypatch: pytest.MonkeyPatch) -> None:
    # DBnomics labels half-yearly series "bi-annual" (Eurostat/nrg_pc_205, live 2026-12-23)
    doc = json.loads(fixture("db_series_nbs_monthly.json"))
    series = doc["series"]["docs"][0]
    series.update({"@frequency": "bi-annual", "period": ["2024-S1", "2024-S2"], "value": [1, 2]})
    monkeypatch.setattr(
        dbnomics, "request", Router().add("/series/NBS/M_A0205/A020501", json.dumps(doc).encode())
    )
    result = DBnomics().fetch("NBS/M_A0205/A020501")
    assert result.meta.frequency == "S"
    assert [p.period for p in result.points] == ["2024-S1", "2024-S2"]
    series["@frequency"] = "fortnightly"
    monkeypatch.setattr(
        dbnomics, "request", Router().add("/series/NBS/M_A0205/A020501", json.dumps(doc).encode())
    )
    with pytest.raises(AdapterError, match="'fortnightly' is not supported"):
        DBnomics().fetch("NBS/M_A0205/A020501")


def test_dbnomics_search_expands_datasets_into_series(monkeypatch: pytest.MonkeyPatch) -> None:
    router = db_router(monkeypatch)
    # Only the first dataset (NBS) is expanded; the BOJ dataset stays a dataset-level entry.
    found = DBnomics(expand=1).search("china industrial", limit=10)
    assert [m.code for m in found] == [
        "NBS/M_A0205/A020501",
        "NBS/M_A0205/A020502",
        "BOJ/CGPI",
    ]
    assert found[0].frequency == "M" and found[0].unit == "%" and found[0].area == "CHN"
    assert "dataset" in found[2].notes[0]
    series_call = next(c for c in router.calls if c["url"].endswith("/series/NBS/M_A0205"))
    assert (
        series_call["params"]["q"] == "china industrial"
        and series_call["params"]["observations"] == 0
    )
    flat = DBnomics(expand=0).search("china industrial", limit=10)
    assert [m.code for m in flat] == ["NBS/M_A0205", "BOJ/CGPI"]
    assert flat[1].area == "JPN"


def test_dbnomics_scoped_series_search(monkeypatch: pytest.MonkeyPatch) -> None:
    router = db_router(monkeypatch)
    found = DBnomics().search("NBS/M_A0205 mining", limit=5)
    assert [m.code for m in found] == ["NBS/M_A0205/A020501", "NBS/M_A0205/A020502"]
    assert router.calls[-1]["params"]["q"] == "mining"
    assert [m.code for m in DBnomics().search("NBS/M_A0205", limit=1)] == ["NBS/M_A0205/A020501"]


def test_dbnomics_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    router = db_router(monkeypatch)
    with pytest.raises(AdapterError, match="invalid DBnomics code"):
        DBnomics().fetch("NBS/A020501")
    router.routes.insert(
        0, ("/series/NBS/M_A0205/NOPE", json.dumps({"message": "Series not found"}).encode())
    )
    with pytest.raises(AdapterError, match="Series not found"):
        DBnomics().fetch("NBS/M_A0205/NOPE")
    router.routes.insert(
        0, ("/series/NBS/M_A0205/EMPTY", json.dumps({"series": {"docs": []}}).encode())
    )
    with pytest.raises(AdapterError, match="no series"):
        DBnomics().fetch("NBS/M_A0205/EMPTY")
    with pytest.raises(AdapterError, match="only supported for IMF WEO"):
        DBnomics().fetch("NBS/M_A0205/A020501", vintage=utc(2025, 6, 1))


@pytest.mark.parametrize(
    ("vintage", "edition", "released"),
    [
        (utc(2024, 5, 1), "2024-04", utc(2024, 4, 16, 23, 59, 59)),
        (utc(2024, 10, 22, 12), "2024-04", utc(2024, 4, 16, 23, 59, 59)),  # same day, before end
        (utc(2024, 10, 22, 23, 59, 59), "2024-10", utc(2024, 10, 22, 23, 59, 59)),
        (utc(2026, 1, 1), "2024-10", utc(2024, 10, 22, 23, 59, 59)),
        (utc(2023, 12, 1), "2023-10", utc(2023, 10, 10, 23, 59, 59)),
    ],
)
def test_weo_vintage_picks_latest_edition_published_by_instant(
    monkeypatch: pytest.MonkeyPatch, vintage: datetime, edition: str, released: datetime
) -> None:
    db_router(monkeypatch)
    result = DBnomics().fetch("IMF/WEO/VNM.NGDP_RPCH.pcent_change", vintage=vintage)
    assert {p.revision for p in result.points} == {f"WEO-{edition}"}
    assert {p.pit for p in result.points} == {"vintage"}
    assert {p.available_at for p in result.points} == {released}
    assert result.meta.id == "dbnomics:IMF/WEO/VNM.NGDP_RPCH.pcent_change"
    assert result.meta.unit == "Percent change" and result.meta.area == "VNM"
    assert any("projections" in n for n in result.meta.notes)


def test_weo_edition_values_differ_between_vintages(monkeypatch: pytest.MonkeyPatch) -> None:
    db_router(monkeypatch)
    old = DBnomics().fetch("IMF/WEO/VNM.NGDP_RPCH.pcent_change", vintage=utc(2024, 6, 1))
    new = DBnomics().fetch("IMF/WEO/VNM.NGDP_RPCH.pcent_change", vintage=utc(2024, 12, 1))
    assert {p.period: p.value for p in old.points}["2024"] == Decimal("5.8")
    assert {p.period: p.value for p in new.points}["2024"] == Decimal("6.125")


def test_weo_explicit_edition_unlisted_release_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    db_router(monkeypatch)
    explicit = DBnomics().fetch("IMF/WEO:2024-10/VNM.NGDP_RPCH.pcent_change")
    assert {p.revision for p in explicit.points} == {"WEO-2024-10"}
    assert explicit.warnings == ()
    with pytest.raises(AdapterError, match="published after"):
        DBnomics().fetch("IMF/WEO:2024-10/VNM.NGDP_RPCH.pcent_change", vintage=utc(2024, 10, 1))
    # 2019-04 is not on the IMF publications page: end of April, flagged as conservative.
    old = DBnomics().fetch("IMF/WEO/VNM.NGDP_RPCH.pcent_change", vintage=utc(2019, 5, 1))
    assert {p.revision for p in old.points} == {"WEO-2019-04"}
    assert {p.available_at for p in old.points} == {utc(2019, 4, 30, 23, 59, 59)}
    assert any("conservative" in w for w in old.warnings)
    with pytest.raises(AdapterError, match="no IMF WEO edition"):
        DBnomics().fetch("IMF/WEO/VNM.NGDP_RPCH.pcent_change", vintage=utc(2019, 4, 15))
    latest = DBnomics().fetch("IMF/WEO/VNM.NGDP_RPCH.pcent_change")
    assert {p.revision for p in latest.points} == {"WEO-2024-10"}
    assert any("no vintage given" in w for w in latest.warnings)


def test_weo_edition_list_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    router = db_router(monkeypatch)
    provider = DBnomics()
    provider.fetch("IMF/WEO/VNM.NGDP_RPCH.pcent_change", vintage=utc(2024, 5, 1))
    provider.fetch("IMF/WEO/VNM.NGDP_RPCH.pcent_change", vintage=utc(2024, 12, 1))
    assert sum(p.endswith("/datasets/IMF") for p in router.paths()) == 1


def test_dbnomics_publication_lag_and_info() -> None:
    assert set(DBnomics.publication_lag) == {"A", "S", "Q", "M", "W", "D"}
    assert DBnomics.info.requires_key is False
    assert "NBS" in DBnomics.info.coverage and "BOJ" in DBnomics.info.coverage


# --------------------------------------------------------------------------------------------
# FRED / ALFRED
# --------------------------------------------------------------------------------------------


def fred_router(
    monkeypatch: pytest.MonkeyPatch, observations: str = "fred_obs_latest.json"
) -> Router:
    monkeypatch.setenv("FRED_API_KEY", SECRET)
    router = (
        Router()
        .add("/series/observations", fixture(observations))
        .add("/series/search", fixture("fred_search.json"))
        .add("/series", fixture("fred_series.json"))
    )
    monkeypatch.setattr(fred, "request", router)
    return router


def test_fred_requires_key_and_names_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    router = Router()
    monkeypatch.setattr(fred, "request", router)
    with pytest.raises(MissingCredentials, match="FRED_API_KEY"):
        FredProvider().fetch("CPIAUCSL")
    with pytest.raises(MissingCredentials, match="FRED_API_KEY"):
        FredProvider().search("cpi")
    assert router.calls == []  # nothing was sent


def test_fred_latest_values_have_no_publication_instant(monkeypatch: pytest.MonkeyPatch) -> None:
    router = fred_router(monkeypatch)
    result = FredProvider().fetch("CPIAUCSL", start="2026-01", end="2026-12")
    assert [(p.period, p.value) for p in result.points] == [
        ("2026-01", Decimal("320.4")),
        ("2026-02", Decimal("321.25")),
        ("2026-04", Decimal("322.5")),  # "." dropped
    ]
    assert all(p.available_at is None and p.pit == "" for p in result.points)
    meta = result.meta
    assert (meta.id, meta.frequency, meta.unit, meta.seasonal) == (
        "fred:CPIAUCSL",
        "M",
        "Index 1982-1984=100",
        "SA",
    )
    obs = next(c for c in router.calls if c["url"].endswith("/series/observations"))
    assert obs["params"]["observation_start"] == "2026-01-01"
    assert obs["params"]["observation_end"] == "2026-12-31"
    assert "realtime_start" not in obs["params"]
    assert any("latest values" in w for w in result.warnings)


def test_fred_all_vintages_returns_one_row_per_vintage(monkeypatch: pytest.MonkeyPatch) -> None:
    router = fred_router(monkeypatch, "fred_obs_vintages.json")
    result = FredProvider(all_vintages=True).fetch("CPIAUCSL")
    rows = [(p.period, p.value, p.revision) for p in result.points]
    assert rows == [
        ("2026-01", Decimal("320.1"), "2026-02-12"),
        ("2026-01", Decimal("320.4"), "2026-03-12"),
        ("2026-02", Decimal("321.0"), "2026-03-12"),
        ("2026-02", Decimal("321.25"), "2026-04-10"),
    ]  # the "." for 2026-03 is dropped
    assert {p.pit for p in result.points} == {"vintage"}
    # Last second of 2026-02-12 in UTC-5 is 04:59:59 UTC the next day.
    assert result.points[0].available_at == utc(2026, 2, 13, 4, 59, 59)
    obs = next(c for c in router.calls if c["url"].endswith("/series/observations"))
    assert obs["params"]["realtime_start"] == "1776-07-04"
    assert obs["params"]["realtime_end"] == "9999-12-31"


def test_fred_vintage_asof_day_is_conservative(monkeypatch: pytest.MonkeyPatch) -> None:
    router = fred_router(monkeypatch, "fred_obs_vintages.json")
    provider = FredProvider()
    # 2026-03-12 04:00 UTC is 2026-03-11 23:00 EST: the 11th is not over, so the 10th is the
    # last day whose end-of-day publications are known.
    provider.fetch("CPIAUCSL", vintage=utc(2026, 3, 12, 4))
    obs = [c for c in router.calls if c["url"].endswith("/series/observations")][-1]
    assert obs["params"]["realtime_start"] == obs["params"]["realtime_end"] == "2026-03-10"
    # One second later than the end of the 11th in EST (2026-03-12 05:00:00 UTC): the 11th counts.
    provider.fetch("CPIAUCSL", vintage=utc(2026, 3, 12, 5))
    obs = [c for c in router.calls if c["url"].endswith("/series/observations")][-1]
    assert obs["params"]["realtime_start"] == obs["params"]["realtime_end"] == "2026-03-11"
    # With all_vintages the window opens at 1776-07-04 and closes at the as-of day.
    FredProvider(all_vintages=True).fetch("CPIAUCSL", vintage=utc(2026, 3, 12, 5))
    obs = [c for c in router.calls if c["url"].endswith("/series/observations")][-1]
    assert obs["params"]["realtime_start"] == "1776-07-04"
    assert obs["params"]["realtime_end"] == "2026-03-11"
    result = provider.fetch("CPIAUCSL", vintage=utc(2026, 3, 12, 5))
    assert all(p.available_at is not None and p.pit == "vintage" for p in result.points)


def test_fred_search_filters_unsupported_frequencies(monkeypatch: pytest.MonkeyPatch) -> None:
    router = fred_router(monkeypatch)
    found = FredProvider().search("cpi", limit=10)
    assert [m.code for m in found] == ["CPIAUCSL", "CPIAUCNS"]  # the five-year series is skipped
    assert [m.seasonal for m in found] == ["SA", "NSA"]
    call = next(c for c in router.calls if c["url"].endswith("/series/search"))
    assert call["params"]["search_text"] == "cpi" and call["params"]["order_by"] == "popularity"


def test_fred_frequency_mapping_and_unsupported_series(monkeypatch: pytest.MonkeyPatch) -> None:
    assert fred._period(datetime(2026, 5, 1).date(), "Q") == "2026-Q2"
    assert fred._period(datetime(2026, 7, 1).date(), "S") == "2026-S2"
    assert fred._period(datetime(2026, 1, 1).date(), "A") == "2026"
    assert fred._period(datetime(2026, 5, 9).date(), "W") == "2026-05-09"
    router = fred_router(monkeypatch)
    odd = json.loads(fixture("fred_series.json"))
    odd["seriess"][0].update({"frequency": "Five Year", "frequency_short": "5Y"})
    router.routes.insert(0, ("/series", json.dumps(odd).encode()))
    with pytest.raises(AdapterError, match="unsupported frequency"):
        FredProvider().fetch("CPIAUCSL")
    with pytest.raises(AdapterError, match="invalid FRED series id"):
        FredProvider().fetch("CPI AUCSL")


def test_fred_key_never_appears_in_errors_citations_or_reprs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router = fred_router(monkeypatch, "fred_obs_vintages.json")
    provider = FredProvider(all_vintages=True)
    result = provider.fetch("CPIAUCSL")
    blob = json.dumps(result.citation.to_dict())
    assert SECRET not in blob and "api_key" not in blob
    assert SECRET not in repr(result) and SECRET not in repr(provider)
    # The key is sent as a request parameter, as FRED requires.
    assert router.calls[0]["params"]["api_key"] == SECRET

    leaky = AdapterError(f"GET https://api.stlouisfed.org/fred/series?api_key={SECRET} failed")
    router.routes.insert(0, ("/series", leaky))
    with pytest.raises(AdapterError) as info:
        provider.fetch("CPIAUCSL")
    assert SECRET not in str(info.value) and "***" in str(info.value)

    body = json.dumps({"error_code": 400, "error_message": f"bad key {SECRET}"}).encode()
    router.routes.insert(0, ("/series", body))
    with pytest.raises(AdapterError) as info:
        provider.fetch("CPIAUCSL")
    assert SECRET not in str(info.value)


def test_fred_info() -> None:
    assert FredProvider.info.requires_key is True
    assert FredProvider.info.env == ("FRED_API_KEY",)
    assert FredProvider.info.verified == "" or os.environ.get("FRED_API_KEY")
    assert FredProvider.publication_lag["M"] > 0


# --------------------------------------------------------------------------------------------
# UN Comtrade
# --------------------------------------------------------------------------------------------

CODE = "C/A/HS/704/0/X/TOTAL"


def ct_router(monkeypatch: pytest.MonkeyPatch) -> Router:
    router = (
        Router()
        .add(
            "/preview/C/A/HS",
            lambda c: fixture(f"comtrade_preview_{c['params']['period']}.json"),
        )
        .add("/get/C/A/HS", lambda c: b'{"count":0,"data":[],"error":""}')
        .add("/getDA/C/A/HS", fixture("comtrade_getda.json"))
        .add("/files/v1/app/reference/Reporters.json", fixture("comtrade_reporters.json"))
    )
    monkeypatch.setattr(comtrade, "request", router)
    monkeypatch.setattr(comtrade, "RETRY_AFTER", 0.0)
    return router


def test_comtrade_preview_sends_one_period_per_call_and_dates_by_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COMTRADE_API_KEY", raising=False)
    router = ct_router(monkeypatch)
    result = Comtrade().fetch(CODE, start="2022", end="2023")
    preview = [c for c in router.calls if "/preview/" in c["url"]]
    assert [c["params"]["period"] for c in preview] == ["2022", "2023"]
    assert all(c["headers"] == {} for c in preview)
    assert preview[0]["params"]["reporterCode"] == "704"
    assert preview[0]["params"]["cmdCode"] == "TOTAL" and preview[0]["params"]["partnerCode"] == "0"
    assert [(p.period, p.value) for p in result.points] == [
        ("2022", Decimal("370000000000.5")),
        ("2023", Decimal("353000000000.25")),
    ]
    assert {p.pit for p in result.points} == {"release"}
    assert result.points[0].available_at == utc(2023, 11, 12, 0, 32, 18, 653333)
    assert result.points[1].available_at == utc(2025, 6, 1, 8)  # lastReleased, not firstReleased
    meta = result.meta
    assert (meta.id, meta.frequency, meta.unit, meta.area) == (
        f"comtrade:{CODE}",
        "A",
        "USD",
        "VNM",
    )
    assert "Viet Nam" in meta.title and "World" in meta.title
    assert any("public preview" in n for n in meta.notes)


def test_comtrade_full_api_batches_periods_and_hides_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COMTRADE_API_KEY", SECRET)
    router = ct_router(monkeypatch)
    result = Comtrade().fetch(CODE, start="2010", end="2024")
    full = [c for c in router.calls if "/get/C/A/HS" in c["url"]]
    assert [c["params"]["period"].count(",") + 1 for c in full] == [12, 3]
    assert all(c["headers"] == {"Ocp-Apim-Subscription-Key": SECRET} for c in full)
    assert all(
        SECRET not in c["url"] and SECRET not in json.dumps(c["params"]) for c in router.calls
    )
    assert not any("/getDA/" in c["url"] and c["headers"] for c in router.calls)
    blob = json.dumps(result.citation.to_dict())
    assert SECRET not in blob and SECRET not in repr(result) and SECRET not in repr(Comtrade())
    assert result.points == ()
    assert any("no Comtrade records" in w for w in result.warnings)

    router.routes.insert(
        0,
        (
            "/get/C/A/HS",
            AdapterError(f"GET https://x/get failed; Ocp-Apim-Subscription-Key: {SECRET}"),
        ),
    )
    with pytest.raises(AdapterError) as info:
        Comtrade().fetch(CODE, start="2023", end="2023")
    assert SECRET not in str(info.value)


def test_comtrade_monthly_periods_and_default_range() -> None:
    from datetime import date

    assert comtrade._periods("M", "2024-11", "2025-02", date(2026, 11, 27)) == [
        "202411",
        "202412",
        "202501",
        "202502",
    ]
    assert comtrade._periods("A", None, None, date(2026, 11, 27)) == [
        "2021",
        "2022",
        "2023",
        "2024",
        "2025",
    ]
    monthly = comtrade._periods("M", None, None, date(2026, 11, 27))
    assert monthly[0] == "202510" and monthly[-1] == "202610"  # twelve months to last month
    assert comtrade._periods("M", None, None, date(2026, 1, 5))[-1] == "202512"
    assert comtrade._canonical("M", "202401") == "2024-01"
    with pytest.raises(AdapterError):
        comtrade._canonical("M", "202413")
    with pytest.raises(AdapterError):
        comtrade._canonical("A", "202401")


def test_comtrade_rejects_vintage_bad_codes_and_ambiguous_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COMTRADE_API_KEY", raising=False)
    router = ct_router(monkeypatch)
    with pytest.raises(AdapterError, match="vintage= is not supported"):
        Comtrade().fetch(CODE, vintage=utc(2025, 1, 1))
    for bad in (
        "C/A/HS/704/0/X",
        "C/A/HS/704/0/Q/TOTAL",
        "C/D/HS/704/0/X/TOTAL",
        "C/A/HS/VNM/0/X/TOTAL",
    ):
        with pytest.raises(AdapterError):
            Comtrade().fetch(bad)
    doc = json.loads(fixture("comtrade_preview_2023.json"))
    doc["data"].append(dict(doc["data"][0], primaryValue=1))
    router.routes.insert(0, ("/preview/C/A/HS", json.dumps(doc).encode()))
    with pytest.raises(AdapterError, match="several values"):
        Comtrade().fetch(CODE, start="2023", end="2023")
    doc["data"] = [dict(doc["data"][0], primaryValue=None)]
    router.routes[0] = ("/preview/C/A/HS", json.dumps(doc).encode())
    assert Comtrade().fetch(CODE, start="2023", end="2023").points == ()


def test_comtrade_missing_release_dates_leave_points_undated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COMTRADE_API_KEY", raising=False)
    router = ct_router(monkeypatch)
    router.routes.insert(0, ("/getDA/C/A/HS", b'{"count":0,"data":[],"error":""}'))
    result = Comtrade().fetch(CODE, start="2023", end="2023")
    assert result.points[0].available_at is None and result.points[0].pit == ""
    assert any("no getDA release" in w for w in result.warnings)
    router.routes.insert(0, ("/getDA/C/A/HS", AdapterError("HTTP 500")))
    failed = Comtrade().fetch(CODE, start="2023", end="2023")
    assert failed.points[0].available_at is None
    assert any("release dates unavailable" in w for w in failed.warnings)


def test_comtrade_retries_once_after_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COMTRADE_API_KEY", raising=False)
    router = ct_router(monkeypatch)
    state = {"n": 0}

    def flaky(call: dict[str, Any]) -> Any:
        state["n"] += 1
        if state["n"] == 1:
            return AdapterError("GET https://x failed with HTTP 429: Rate limit is exceeded")
        return fixture("comtrade_preview_2023.json")

    router.routes.insert(0, ("/preview/C/A/HS", flaky))
    assert Comtrade().fetch(CODE, start="2023", end="2023").points[0].period == "2023"
    assert state["n"] == 2

    state["n"] = -10  # every attempt now fails: the second 429 is raised
    router.routes[0] = ("/preview/C/A/HS", lambda c: AdapterError("HTTP 429"))
    with pytest.raises(AdapterError, match="429"):
        Comtrade().fetch(CODE, start="2023", end="2023")


def test_comtrade_search_lists_reporters_not_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    ct_router(monkeypatch)
    found = Comtrade().search("viet")
    assert [m.code for m in found] == ["C/A/HS/704/0/X/TOTAL", "C/A/HS/704/0/M/TOTAL"]
    assert found[0].area == "VNM" and found[0].unit == "USD"
    assert Comtrade().search("eu-27") == []  # reporter groups are not reporters
    assert len(Comtrade().search("fra", limit=1)) == 1


def test_comtrade_info() -> None:
    assert Comtrade.info.requires_key is False
    assert Comtrade.info.env == ("COMTRADE_API_KEY",)
    assert Comtrade.publication_lag["A"] > 0 and "M" in Comtrade.publication_lag


# --------------------------------------------------------------------------------------------
# Live checks (VIETQUANT_LIVE_MACRO=1)
# --------------------------------------------------------------------------------------------

live = pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live macro checks")


@live
def test_live_worldbank_cpi_for_vietnam_china_japan() -> None:
    provider = WorldBank()
    for area in ("VNM", "CHN", "JPN"):
        result = provider.fetch(f"{area}.FP.CPI.TOTL.ZG", start="2015", end="2023")
        assert len(result.points) >= 5, area
        assert result.meta.area == area and result.meta.unit
    archived = provider.fetch(
        "VNM.FP.CPI.TOTL.ZG", start="2015", end="2019", vintage=utc(2021, 6, 1)
    )
    assert archived.points and archived.points[0].pit == "vintage"


@live
def test_live_dbnomics_nbs_boj_and_weo_vintage() -> None:
    provider = DBnomics(expand=0)
    nbs = provider.fetch("NBS/M_A0205/A020501", start="2024")
    assert nbs.meta.frequency == "M" and nbs.meta.area == "CHN" and nbs.points
    boj = provider.fetch("BOJ/CGPI/1200000000", start="2020")
    assert boj.meta.area == "JPN" and boj.points
    code = "IMF/WEO/VNM.NGDP_RPCH.pcent_change"
    old = provider.fetch(code, start="2024", end="2024", vintage=utc(2024, 6, 1))
    new = provider.fetch(code, start="2024", end="2024", vintage=utc(2025, 6, 1))
    assert old.points[0].revision == "WEO-2024-04" and new.points[0].revision == "WEO-2025-04"
    assert old.points[0].available_at == utc(2024, 4, 16, 23, 59, 59)


@live
@pytest.mark.skipif(not os.environ.get("FRED_API_KEY"), reason="FRED_API_KEY not set")
def test_live_fred_alfred_vintages() -> None:
    provider = FredProvider(all_vintages=True)
    result = provider.fetch("GDPC1", start="2023-Q1", end="2023-Q4")
    assert len(result.points) > 4 and result.points[0].pit == "vintage"


@live
def test_live_comtrade_preview_vietnam_exports() -> None:
    result = Comtrade().fetch(CODE, start="2021", end="2022")
    assert result.meta.area == "VNM" and len(result.points) == 2
    assert result.points[0].value > Decimal("1e11") and result.points[0].pit == "release"


# ------------------------------------------------------------------ the macro_providers slot

BUILTIN_MACRO_PROVIDERS = sorted(
    "comtrade dbnomics fred worldbank wb_commodities vcb vn_gso vn_hnx vn_sbv abs bis ecb "
    "eurostat ilo imf insee oecd banxico bcb bea bls boe snb treasury cboe fed nyfed philfed "
    "boc bundesbank norges riksbank bnm boj bok estat_jp hkma edinet esef sec".split()
)


def test_macro_providers_slot_lists_the_builtins() -> None:
    from vietquant import layers

    registry = layers.slot("macro_providers")
    # other test modules register providers in this process, so compare the built-ins only
    built_in = [row.name for row in registry.describe() if row.source == "builtin"]
    assert len(BUILTIN_MACRO_PROVIDERS) == 40 and built_in == list(BUILTIN_MACRO_PROVIDERS)
    assert set(built_in) <= set(registry.names())
    assert registry.group == "vietquant.macro_providers" and registry.kind == "macro provider"


def test_macro_providers_slot_plug_disable_and_type_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vietquant import layers
    from vietquant.macro.provider import (
        get_macro_provider,
        list_macro_providers,
        macro_provider_info,
    )
    from vietquant.plugins import PluginError

    monkeypatch.setattr(layers, "_session", {})

    class Plugged:
        info = WorldBank.info

        def __init__(self, tag: str = "") -> None:
            self.tag = tag

    layers.plug("macro_providers", "plugged_macro", Plugged)
    try:
        built = get_macro_provider("plugged_macro", tag="x")
        assert isinstance(built, Plugged) and built.tag == "x"
        assert list_macro_providers()["plugged_macro"] is Plugged.info
    finally:
        layers.unplug("macro_providers", "plugged_macro")
    with pytest.raises(ValueError, match="unknown macro provider 'plugged_macro'"):
        get_macro_provider("plugged_macro")

    layers.disable("macro_providers", "worldbank")
    try:
        with pytest.raises(ValueError, match="switched off"):
            get_macro_provider("worldbank")
        with pytest.raises(ValueError, match="switched off"):
            macro_provider_info("worldbank")
        assert "worldbank" not in list_macro_providers()
    finally:
        layers.enable("macro_providers", "worldbank")
    assert isinstance(get_macro_provider("worldbank"), WorldBank)

    for wrong in (type("NoInfo", (), {}), Plugged(), object()):
        with pytest.raises(PluginError, match="is not a class with an 'info' attribute"):
            layers.plug("macro_providers", "wrong_type", wrong)
    assert "wrong_type" not in layers.slot("macro_providers").known()
