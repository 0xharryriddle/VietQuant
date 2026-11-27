"""Offline tests for the BLS, BEA, Treasury, BoE, SNB, BCB and Banxico macro providers.

Fixtures under ``tests/fixtures/macro/west`` have the real response shapes with made-up values.
No network and no real keys: ``request`` is monkeypatched in each provider module.  Live checks
run only with ``VIETQUANT_LIVE_MACRO=1`` (key providers also need their key).
"""

from __future__ import annotations

import os
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vietquant.adapters.base import AdapterError, MissingCredentials
from vietquant.macro.model import FREQUENCIES, SeriesMeta
from vietquant.macro.providers import banxico, bcb, bea, bls, boe, snb, treasury

FIXTURES = Path(__file__).parent / "fixtures" / "macro" / "west"
LIVE = os.environ.get("VIETQUANT_LIVE_MACRO") == "1"
ALL = (
    bls.BlsProvider,
    bea.BeaProvider,
    treasury.TreasuryProvider,
    boe.BoeProvider,
    snb.SnbProvider,
    bcb.BcbProvider,
    banxico.BanxicoProvider,
)
SECRET = "s3cr3t-key-value"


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
    return calls


def periods(result: Any) -> list[str]:
    return [p.period for p in result.points]


def values(result: Any) -> list[Decimal]:
    return [p.value for p in result.points]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("BLS_API_KEY", "BEA_API_KEY", "BANXICO_TOKEN"):
        monkeypatch.delenv(name, raising=False)


# --- contract shared by every provider -----------------------------------------------------


@pytest.mark.parametrize("cls", ALL)
def test_info_and_curated_contract(cls: type) -> None:
    info = cls.info
    assert info.name == cls.__module__.rsplit(".", 1)[1]
    assert info.terms_url.startswith("https://") and info.docs_url.startswith("https://")
    assert info.license
    lags = cls.publication_lag
    assert lags and set(lags) <= set(FREQUENCIES) and all(v > 0 for v in lags.values())
    if info.requires_key:
        assert info.verified == "" and info.env
    else:
        assert "2026-11-27" in info.verified
    hits = cls().search("", limit=100)
    assert hits, "curated list is empty"
    ids = [m.id for m in hits]
    assert len(ids) == len(set(ids))
    for meta in hits:
        assert isinstance(meta, SeriesMeta) and meta.provider == info.name
        assert meta.source_url.startswith("https://") and meta.license and meta.area


@pytest.mark.parametrize("cls", ALL)
def test_vintage_is_refused(cls: type) -> None:
    from datetime import UTC, datetime

    with pytest.raises(AdapterError, match="vintage"):
        cls().fetch("x", vintage=datetime.now(UTC))


# --- BLS -----------------------------------------------------------------------------------


def test_bls_keyless_v1_parsing_and_periods(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, bls, raw("bls_cpi.json"))
    result = bls.BlsProvider().fetch("CUSR0000SA0", start="2025", end="2025")
    assert periods(result) == ["2025-09", "2025-10", "2025-12"]  # M11 '-' dropped, M13 skipped
    assert values(result) == [Decimal("297.001"), Decimal("298.250"), Decimal("299.500")]
    assert result.meta.id == "bls:CUSR0000SA0" and result.meta.seasonal == "SA"
    assert result.meta.frequency == "M" and result.meta.area == "USA"
    assert any("2025-10" in w and "footnote P" in w for w in result.warnings)
    assert any("annual-average" in w for w in result.warnings)
    assert all(p.available_at is None and p.pit == "" for p in result.points)
    (call,) = calls
    assert call.method == "POST" and call.url.endswith("/publicAPI/v1/timeseries/data/")
    assert call.body == {"seriesid": ["CUSR0000SA0"], "startyear": "2025", "endyear": "2025"}
    assert result.citation.source == "bls" and len(result.citation.content_hash) == 64


def test_bls_key_uses_v2_and_never_leaks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BLS_API_KEY", SECRET)
    calls = patch(monkeypatch, bls, raw("bls_cpi.json"))
    result = bls.BlsProvider().fetch("CUSR0000SA0", start="2025", end="2025")
    (call,) = calls
    assert "/v2/" in call.url and SECRET not in call.url
    assert call.body["registrationkey"] == SECRET and call.body["catalog"] is True
    assert SECRET not in repr(result) and SECRET not in repr(bls.BlsProvider.info)


def test_bls_quarterly_drops_annual_average_and_reports_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch(monkeypatch, bls, raw("bls_eci.json"))
    result = bls.BlsProvider().fetch("CIS1010000000000I", start="2025", end="2026")
    assert periods(result) == ["2025-Q1", "2025-Q2"] and result.meta.frequency == "Q"
    assert any("No Data Available" in w for w in result.warnings)


def test_bls_unknown_series_and_bad_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, bls, raw("bls_unknown.json"))
    with pytest.raises(AdapterError, match="does not exist"):
        bls.BlsProvider().fetch("ZZZ99999999", start="2025", end="2025")
    for bad in ("cuur0000sa0", "A-B", "X"):
        with pytest.raises(AdapterError, match="invalid series id"):
            bls.BlsProvider().fetch(bad)


def test_bls_year_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, bls, *[raw("bls_cpi.json")] * 4)
    bls.BlsProvider().fetch("CUSR0000SA0", start="1990", end="2026")
    spans = [(c.body["startyear"], c.body["endyear"]) for c in calls]
    assert spans == [("1990", "1999"), ("2000", "2009"), ("2010", "2019"), ("2020", "2026")]
    patch(monkeypatch, bls)
    with pytest.raises(AdapterError, match="narrow start/end"):
        bls.BlsProvider().fetch("CUSR0000SA0", start="1950", end="2026")


def test_bls_default_window_and_failure_status(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, bls, raw("bls_cpi.json"))
    bls.BlsProvider().fetch("CUSR0000SA0")
    assert int(calls[0].body["endyear"]) - int(calls[0].body["startyear"]) == 9
    patch(
        monkeypatch,
        bls,
        b'{"status":"REQUEST_NOT_PROCESSED","message":["daily threshold reached"],"Results":[]}',
    )
    with pytest.raises(AdapterError, match="daily threshold"):
        bls.BlsProvider().fetch("CUSR0000SA0")


def test_bls_curated_search() -> None:
    provider = bls.BlsProvider()
    codes = {m.code for m in provider.search("cpi")}
    assert {"CUSR0000SA0", "CUUR0000SA0", "CUSR0000SA0L1E"} <= codes
    assert provider.search("unemployment")[0].code == "LNS14000000"
    assert provider.search("cuur0000sa0")[0].code == "CUUR0000SA0"
    assert provider.search("zzz-none") == [] and len(provider.search("", limit=2)) == 2


# --- BEA -----------------------------------------------------------------------------------


def test_bea_requires_key(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, bea)
    with pytest.raises(MissingCredentials, match="BEA_API_KEY"):
        bea.BeaProvider().fetch("T10101/A191RL/Q")


def test_bea_fetch_by_series_code_and_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEA_API_KEY", SECRET)
    calls = patch(monkeypatch, bea, raw("bea_t10101.json"), raw("bea_t10101.json"))
    result = bea.BeaProvider().fetch("T10101/A191RL/Q")
    assert periods(result) == ["2025-Q1", "2025-Q2"]  # '---' dropped
    assert values(result) == [Decimal("2.1"), Decimal("-1234.5")]  # thousands separator removed
    assert result.meta.title == "Gross domestic product" and result.meta.frequency == "Q"
    assert result.meta.unit == "Percent change, annual rate" and result.meta.concept == ""
    assert result.meta.scale == 0 and any("Fixed 2017 Dollars" in n for n in result.meta.notes)
    assert calls[0].params["Year"] == "ALL" and calls[0].params["UserID"] == SECRET
    by_line = bea.BeaProvider().fetch("T10101/2/Q", start="2025", end="2026")
    assert periods(by_line) == ["2025-Q1"] and by_line.meta.title.startswith("Personal consumption")
    assert calls[1].params["Year"] == "2025,2026"
    for out in (result, by_line):
        assert SECRET not in repr(out) and SECRET not in str(out.citation.params)
        assert out.citation.endpoint == "/api/data"


def test_bea_errors_and_bad_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BEA_API_KEY", SECRET)
    patch(monkeypatch, bea, raw("bea_error.json"))
    with pytest.raises(AdapterError, match="Invalid parameter value"):
        bea.BeaProvider().fetch("T10101/1/Q")
    patch(monkeypatch, bea, raw("bea_t10101.json"))
    with pytest.raises(AdapterError, match="line '99' not found"):
        bea.BeaProvider().fetch("T10101/99/Q")
    for bad in ("T10101", "T10101/1/X", "table/1/Q", "T10101/!/Q"):
        with pytest.raises(AdapterError):
            bea.BeaProvider().fetch(bad)


def test_bea_search_curated_then_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = bea.BeaProvider()
    assert provider.search("pce price", limit=1)[0].code == "T20804/DPCERG/M"  # no network
    monkeypatch.setenv("BEA_API_KEY", SECRET)
    calls = patch(monkeypatch, bea, raw("bea_tables.json"))
    hits = provider.search("personal income")
    assert [h.code for h in hits] == ["T20600/A065RC/M", "T20100/1/A"]
    assert calls[0].params["method"] == "GetParameterValues"


# --- Treasury ------------------------------------------------------------------------------

NOTES = "v2/accounting/od/avg_interest_rates?security_desc=Treasury Notes#avg_interest_rate_amt"
FX = "v1/accounting/od/rates_of_exchange?country_currency_desc=Vietnam-Dong#exchange_rate"


def test_treasury_pages_filters_and_monthly_periods(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(
        monkeypatch, treasury, raw("treasury_notes_p1.json"), raw("treasury_notes_p2.json")
    )
    result = treasury.TreasuryProvider().fetch(NOTES, start="2026-08", end="2026-10")
    assert periods(result) == ["2026-08", "2026-09", "2026-10"]  # 'null' row dropped
    assert values(result) == [Decimal("3.100"), Decimal("3.200"), Decimal("3.300")]
    assert result.meta.frequency == "M" and result.meta.unit == "percent"
    assert [c.params["page[number]"] for c in calls] == [1, 2]
    first = calls[0]
    assert first.url.endswith("/v2/accounting/od/avg_interest_rates")
    assert first.params["filter"] == (
        "security_desc:eq:Treasury Notes,record_date:gte:2026-08-01,record_date:lte:2026-10-31"
    )
    assert first.params["fields"] == "record_date,avg_interest_rate_amt"
    assert result.citation.endpoint.endswith("/v2/accounting/od/avg_interest_rates")


def test_treasury_quarterly_exchange_rate_and_date_field(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, treasury, raw("treasury_fx.json"), raw("treasury_fx.json"))
    result = treasury.TreasuryProvider().fetch(FX)
    assert periods(result) == ["2026-Q1", "2026-Q2", "2026-Q3"] and result.meta.area == "VNM"
    assert values(result)[1] == Decimal("26100.5") and result.meta.unit == "Vietnamese dong per USD"
    assert "filter" in calls[0].params and calls[0].params["sort"] == "record_date"
    alt = treasury.TreasuryProvider().fetch(FX + "@effective_date")
    assert calls[1].params["sort"] == "effective_date" and alt.meta.frequency == "Q"


def test_treasury_duplicate_dates_and_bad_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, treasury, raw("treasury_dup.json"))
    with pytest.raises(AdapterError, match="several rows for 2026-10-31"):
        treasury.TreasuryProvider().fetch(
            "v2/accounting/od/avg_interest_rates#avg_interest_rate_amt"
        )
    for bad in (
        "v2/accounting/od/debt_to_penny",
        "accounting/od/debt_to_penny#x",
        "v2/accounting/od/debt_to_penny?a=b,c#x",
        "v2/accounting/od/debt_to_penny?novalue#x",
        "v2/Accounting/od/debt_to_penny#x",
    ):
        with pytest.raises(AdapterError, match="treasury"):
            treasury.TreasuryProvider().fetch(bad)


def test_treasury_search() -> None:
    hits = treasury.TreasuryProvider().search("vietnam")
    assert [h.area for h in hits] == ["VNM"] and hits[0].code == FX
    debt = treasury.TreasuryProvider().search("debt")
    assert any(h.code.startswith("v2/accounting/od/debt_to_penny") for h in debt)


# --- Bank of England -----------------------------------------------------------------------


def test_boe_csv_quirks_and_params(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, boe, raw("boe_bankrate.csv"))
    result = boe.BoeProvider().fetch("IUDBEDR", start="2026-01", end="2026-01-31")
    assert periods(result) == ["2026-01-02", "2026-01-06", "2026-01-08"]  # blank, n/a, 2025 dropped
    assert values(result) == [Decimal("3.75"), Decimal("3.75"), Decimal("3.50")]
    assert result.meta.title == "Official Bank Rate" and result.meta.frequency == "D"
    params = calls[0].params
    assert params["Datefrom"] == "01/Jan/2026" and params["Dateto"] == "31/Jan/2026"
    assert params["SeriesCodes"] == "IUDBEDR" and params["CSVF"] == "TT"
    assert "_iadb-FromShowColumns.asp" in calls[0].url


def test_boe_default_dates_and_monthly_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, boe, raw("boe_m4.csv"))
    result = boe.BoeProvider().fetch("LPMXYZA")
    assert calls[0].params["Datefrom"] == "01/Jan/1963" and calls[0].params["Dateto"] == "now"
    assert periods(result) == ["2026-01", "2026-02", "2026-03"] and result.meta.frequency == "M"
    assert result.meta.scale == 6 and result.meta.seasonal == "NSA"
    assert result.points[0].value == Decimal("3000000")
    clamp = patch(monkeypatch, boe, raw("boe_m4.csv"))
    boe.BoeProvider().fetch("LPMXYZA", start="1950")
    assert clamp[0].params["Datefrom"] == "01/Jan/1963"


def test_boe_error_page_and_bad_code(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, boe, raw("boe_error.html"))
    with pytest.raises(AdapterError, match="no data for series 'IUDXXXX'"):
        boe.BoeProvider().fetch("IUDXXXX")
    for bad in ("iudbedr", "A", "IUD BEDR"):
        with pytest.raises(AdapterError, match="invalid series code"):
            boe.BoeProvider().fetch(bad)


def test_boe_search_curated_and_passthrough() -> None:
    provider = boe.BoeProvider()
    assert provider.search("bank rate")[0].code == "IUDBEDR"
    assert provider.search("iudbedr")[0].code == "IUDBEDR"
    echoed = provider.search("lpqvwyr")
    assert echoed[-1].code == "LPQVWYR" and echoed[-1].frequency == "Q"


# --- SNB -----------------------------------------------------------------------------------


def test_snb_header_block_bom_and_empty_values(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, snb, raw("snb_policy.csv"))
    result = snb.SnbProvider().fetch("snboffzisa/D0(LZ)")
    assert periods(result) == ["2019-01", "2019-02", "2026-10"]  # 2018-12 empty cell dropped
    assert values(result)[:2] == [Decimal("-0.75"), Decimal("-0.75")]
    assert result.meta.concept == "policy_rate" and result.meta.area == "CHE"
    assert calls[0].params == {"dimSel": "D0(LZ)"}
    assert calls[0].url == "https://data.snb.ch/api/cube/snboffzisa/data/csv/en"
    assert result.citation.notes == ("PublishingDate: 2026-11-23 09:00",)
    patch(monkeypatch, snb, raw("snb_policy.csv"))
    assert periods(
        snb.SnbProvider().fetch("snboffzisa/D0(LZ)", start="2019-02", end="2019-12")
    ) == ["2019-02"]


def test_snb_ambiguous_selection_and_quarterly_dates(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, snb, raw("snb_fx.csv"))
    with pytest.raises(AdapterError, match=r"selects 2 series .*D1=EUR1"):
        snb.SnbProvider().fetch("devkum/D0(M0)")
    patch(monkeypatch, snb, raw("snb_quarterly.csv"))
    result = snb.SnbProvider().fetch("fakeq/D0(X)")
    assert periods(result) == ["2025-Q4", "2026-Q1", "2026-Q2"] and result.meta.frequency == "Q"


def test_snb_bad_layout_and_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, snb, b'{"code":"404"}')
    with pytest.raises(AdapterError, match="unexpected CSV layout"):
        snb.SnbProvider().fetch("snboffzisa/D0(LZ)")
    for bad in ("snboffzisa/D0=LZ", "/D0(LZ)", "x/D0(LZ)", "snb offzisa/D0(LZ)", "a;b/D0(LZ)"):
        with pytest.raises(AdapterError, match="snb: code"):
            snb.SnbProvider().fetch(bad)


def test_snb_search() -> None:
    hits = snb.SnbProvider().search("policy rate")
    assert hits[0].code == "snboffzisa/D0(LZ)"
    assert {h.area for h in snb.SnbProvider().search("per EUR")} == {"CHE"}


# --- BCB -----------------------------------------------------------------------------------


def test_bcb_daily_series_is_chunked_in_ten_year_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, bcb, raw("bcb_selic_a.json"), raw("bcb_selic_b.json"))
    result = bcb.BcbProvider().fetch("432", start="2010", end="2020-02")
    spans = [(c.params["dataInicial"], c.params["dataFinal"]) for c in calls]
    assert spans == [("01/01/2010", "31/12/2019"), ("01/01/2020", "29/02/2020")]
    assert all(c.url.endswith("/bcdata.sgs.432/dados") for c in calls)
    assert periods(result) == ["2010-01-02", "2010-01-03", "2010-01-04", "2020-01-05"]
    assert values(result)[0] == Decimal("8.65") and result.meta.frequency == "D"
    assert result.meta.unit == "percent per year" and result.meta.area == "BRA"
    assert any("dropped 1 rows dated after today" in w for w in result.warnings)
    assert result.citation.params["windows"] == "2"


def test_bcb_default_start_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch(monkeypatch, bcb, *[b"[]"] * 8)
    result = bcb.BcbProvider().fetch("1")
    assert calls[0].params["dataInicial"] == "01/01/2000" and len(calls) >= 3
    assert any("start defaulted" in w for w in result.warnings) and result.points == ()


def test_bcb_monthly_series_needs_no_window_and_maps_first_of_month(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = patch(monkeypatch, bcb, raw("bcb_ipca.json"), raw("bcb_ipca.json"))
    result = bcb.BcbProvider().fetch("433")
    assert calls[0].params == {"formato": "json"}
    assert periods(result) == ["2026-07", "2026-08", "2026-09"] and result.meta.frequency == "M"
    assert values(result)[1] == Decimal("-0.32")
    bounded = bcb.BcbProvider().fetch("433", start="2026-08", end="2026-08")
    assert calls[1].params["dataInicial"] == "01/08/2026"
    assert calls[1].params["dataFinal"] == "31/08/2026" and periods(bounded) == ["2026-08"]


def test_bcb_unknown_code_infers_frequency_and_html_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch(monkeypatch, bcb, raw("bcb_ipca.json"))
    result = bcb.BcbProvider().fetch("99999", start="2026-07", end="2026-09")
    assert result.meta.frequency == "M" and periods(result)[0] == "2026-07"
    patch(monkeypatch, bcb, raw("bcb_unknown.html"))
    with pytest.raises(AdapterError, match="no data for series '99998'"):
        bcb.BcbProvider().fetch("99998", start="2026")
    patch(monkeypatch, bcb, b'{"error":"window too long"}')
    with pytest.raises(AdapterError, match="window too long"):
        bcb.BcbProvider().fetch("1", start="2026")
    for bad in ("abc", "", "1;2"):
        with pytest.raises(AdapterError, match="invalid SGS code"):
            bcb.BcbProvider().fetch(bad)


def test_bcb_window_helper_and_limit() -> None:
    from datetime import date

    spans = bcb._windows(date(2016, 2, 29), date(2027, 1, 1))
    assert spans[0] == (date(2016, 2, 29), date(2026, 2, 27)) and spans[-1][1] == date(2027, 1, 1)
    with pytest.raises(AdapterError, match="narrow start/end"):
        bcb.BcbProvider().fetch("1", start="1900")


def test_bcb_search() -> None:
    provider = bcb.BcbProvider()
    assert "433" in {m.code for m in provider.search("ipca")}
    assert provider.search("selic target")[0].code == "432"
    assert provider.search("77777")[-1].code == "77777"
    assert provider.search("432")[0].code == "432"


# --- Banxico -------------------------------------------------------------------------------


def test_banxico_requires_token(monkeypatch: pytest.MonkeyPatch) -> None:
    patch(monkeypatch, banxico)
    with pytest.raises(MissingCredentials, match="BANXICO_TOKEN"):
        banxico.BanxicoProvider().fetch("SF61745")


def test_banxico_parsing_header_token_and_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BANXICO_TOKEN", SECRET)
    calls = patch(monkeypatch, banxico, raw("banxico_target.json"), raw("banxico_target.json"))
    result = banxico.BanxicoProvider().fetch("SF61745")
    assert periods(result) == ["2026-01-02", "2026-01-04", "2026-01-05"]  # N/E dropped
    assert values(result) == [Decimal("7.00"), Decimal("6.75"), Decimal("1000.50")]
    assert result.meta.frequency == "D" and result.meta.area == "MEX"
    (call,) = calls[:1]
    assert call.url.endswith("/series/SF61745/datos") and SECRET not in call.url
    assert call.headers["Bmx-Token"] == SECRET
    ranged = banxico.BanxicoProvider().fetch("SF61745", start="2026-01", end="2026-01-04")
    assert calls[1].url.endswith("/datos/2026-01-01/2026-01-04")
    assert periods(ranged) == ["2026-01-02", "2026-01-04"]
    for out in (result, ranged):
        assert SECRET not in repr(out) and SECRET not in str(out.citation)


def test_banxico_infers_quarterly_and_reports_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BANXICO_TOKEN", SECRET)
    patch(monkeypatch, banxico, raw("banxico_quarterly.json"))
    result = banxico.BanxicoProvider().fetch("SR1234")
    assert periods(result) == ["2025-Q1", "2025-Q2", "2025-Q3"] and result.meta.frequency == "Q"
    assert result.meta.title == "Made-up quarterly series"
    patch(monkeypatch, banxico, raw("banxico_error.json"))
    with pytest.raises(AdapterError, match="Token inválido") as info:
        banxico.BanxicoProvider().fetch("SF61745")
    assert SECRET not in str(info.value)
    for bad in ("sf61745", "61745", "SF 1"):
        with pytest.raises(AdapterError, match="invalid SIE series id"):
            banxico.BanxicoProvider().fetch(bad)


def test_banxico_search() -> None:
    provider = banxico.BanxicoProvider()
    assert provider.search("target")[0].code == "SF61745"
    assert provider.search("fix")[0].code == "SF43718"
    assert provider.search("sf99999")[-1].code == "SF99999"


# --- live (opt in) -------------------------------------------------------------------------

LIVE_KEYLESS = [
    (bls.BlsProvider, "CUSR0000SA0"),
    (treasury.TreasuryProvider, FX),
    (boe.BoeProvider, "IUDBEDR"),
    (snb.SnbProvider, "snboffzisa/D0(LZ)"),
    (bcb.BcbProvider, "433"),
]


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live checks")
@pytest.mark.parametrize(("cls", "code"), LIVE_KEYLESS)
def test_live_keyless(cls: type, code: str) -> None:
    provider = cls()
    assert provider.search("", limit=3)
    result = provider.fetch(code, start="2025")
    assert result.points and all(isinstance(p.value, Decimal) for p in result.points)
    assert result.meta.id == f"{cls.info.name}:{code}"


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live checks")
def test_live_bcb_chunks_a_long_daily_history() -> None:
    result = bcb.BcbProvider().fetch("1", start="2000", end="2026")
    assert result.points[0].period.startswith("2000-01") and len(result.points) > 6000


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live checks")
@pytest.mark.skipif(not os.environ.get("BEA_API_KEY"), reason="needs BEA_API_KEY")
def test_live_bea() -> None:  # pragma: no cover - needs a key
    assert bea.BeaProvider().fetch("T10101/A191RL/Q", start="2024").points


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live checks")
@pytest.mark.skipif(not os.environ.get("BANXICO_TOKEN"), reason="needs BANXICO_TOKEN")
def test_live_banxico() -> None:  # pragma: no cover - needs a token
    assert banxico.BanxicoProvider().fetch("SF61745", start="2025").points
