"""Filings providers (SEC EDGAR, EDINET, ESEF), the fundamentals bridge and the CLI, offline.

Fixtures under ``tests/fixtures/macro/filings`` have the real response shapes with made-up
values.  Live checks run only with ``VIETQUANT_LIVE_MACRO=1`` (EDINET also needs a key).
"""

from __future__ import annotations

import argparse
import io
import os
import zipfile
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant.adapters.base import AdapterError, MissingCredentials
from vietquant.cli import filings as cli
from vietquant.data.fundamentals import audit_lookahead, load_fundamentals_csv
from vietquant.macro import filings as bridge
from vietquant.macro.provider import MacroProvider
from vietquant.macro.providers import edinet, esef, sec

FIX = Path(__file__).parent / "fixtures" / "macro" / "filings"
LIVE = os.environ.get("VIETQUANT_LIVE_MACRO") == "1"
LEI = "549300CSLHPO6Y1AZN37"


def fixture(name: str) -> bytes:
    return (FIX / name).read_bytes()


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


# -- SEC -----------------------------------------------------------------------------------


class SecFake:
    def __init__(self, concept: str = "sec_concept_revenue.json") -> None:
        self.concept = concept
        self.missing: set[str] = set()
        self.urls: list[str] = []
        self.headers: list[dict[str, str]] = []

    def __call__(self, method: str, url: str, **kwargs: Any) -> bytes:
        self.urls.append(url)
        self.headers.append(dict(kwargs.get("headers") or {}))
        if url.endswith("company_tickers.json"):
            return fixture("sec_company_tickers.json")
        if "/companyfacts/" in url:
            return fixture("sec_companyfacts.json")
        if url.endswith("CIK0000320193.json"):
            return fixture("sec_submissions.json")
        if url.endswith("submissions-001.json"):
            return fixture("sec_submissions_001.json")
        if "/companyconcept/" in url:
            if any(url.endswith(f"/{tag}.json") for tag in self.missing):
                raise AdapterError("GET https://data.sec.gov/x failed with HTTP 404: not found")
            return fixture(self.concept)
        if "/frames/" in url:
            return fixture("sec_frame.json")
        raise AssertionError(f"unexpected url {url}")


@pytest.fixture
def sec_fake(monkeypatch: pytest.MonkeyPatch) -> SecFake:
    monkeypatch.setenv("SEC_USER_AGENT", "VietQuant tests tests@example.com")
    fake = SecFake()
    monkeypatch.setattr(sec, "request", fake)
    return fake


def test_sec_satisfies_protocol_and_declares_user_agent(sec_fake: SecFake) -> None:
    provider = sec.SecEdgar()
    assert isinstance(provider, MacroProvider)
    result = provider.fetch("AAPL/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax/USD")
    assert all(h["User-Agent"] == "VietQuant tests tests@example.com" for h in sec_fake.headers)
    assert not any("SEC_USER_AGENT" in w for w in result.warnings)
    assert "tests@example.com" not in repr(provider)


def test_sec_requires_a_declared_user_agent(
    sec_fake: SecFake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SEC_USER_AGENT")
    with pytest.raises(MissingCredentials, match="SEC_USER_AGENT.*accessing-edgar-data"):
        sec.SecEdgar()
    for bad in ("", "no contact here", "bad@", "@bad", "Name a@b.c\nX-Evil: 1", "  "):
        monkeypatch.setenv("SEC_USER_AGENT", bad)
        with pytest.raises(MissingCredentials, match="SEC_USER_AGENT"):
            sec.SecEdgar()
    assert sec_fake.urls == []  # nothing was requested
    assert sec.SecEdgar(user_agent="Name n@example.com")._user_agent == "Name n@example.com"


def test_sec_block_pages_become_short_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", "VietQuant tests tests@example.com")
    html = "<html><title>Request Rate Threshold Exceeded</title><body>blocked</body></html>"
    for status, body in (
        (403, html),
        (429, "slow down"),
        (403, "<html>Undeclared Automated Tool</html>"),
    ):

        def blocked(method: str, url: str, *, status: int = status, body: str = body, **kw: Any):
            raise AdapterError(f"GET {url} failed with HTTP {status}: {body}")

        monkeypatch.setattr(sec, "request", blocked)
        with pytest.raises(AdapterError) as info:
            sec.SecEdgar().fetch("0000320193/us-gaap/Assets/USD")
        message = str(info.value)
        assert "SEC refused the request" in message and "retry after 10 minutes" in message
        assert "<" not in message and "Threshold" not in message

    def other(method: str, url: str, **kw: Any):
        raise AdapterError("GET x failed with HTTP 403: plain forbidden")

    monkeypatch.setattr(sec, "request", other)
    with pytest.raises(AdapterError, match="plain forbidden"):
        sec.SecEdgar().fetch("0000320193/us-gaap/Assets/USD")


def test_ticker_resolves_to_cik_in_meta_and_code(sec_fake: SecFake) -> None:
    provider = sec.SecEdgar()
    assert provider.resolve("aapl") == ("0000320193", "AAPL", "Apple Inc.")
    assert provider.resolve("BRK-B")[0] == "0001067983"
    assert provider.resolve("789019") == ("0000789019", "MSFT", "MICROSOFT CORP")
    with pytest.raises(AdapterError, match="unknown ticker"):
        provider.resolve("ZZZZ")
    result = provider.fetch("AAPL/us-gaap/Revenues/USD")
    assert result.meta.code == "0000320193/us-gaap/Revenues/USD"
    assert result.meta.id == "sec:0000320193/us-gaap/Revenues/USD"
    assert "companyconcept/CIK0000320193/us-gaap/Revenues.json" in sec_fake.urls[-3]


def test_acceptance_instant_amendments_and_period_mapping(sec_fake: SecFake) -> None:
    result = sec.SecEdgar().fetch("0000320193/us-gaap/Revenues/USD")
    by = {(p.period, p.revision): p for p in result.points}
    # Apple's September fiscal year: periods are end-date days, not calendar labels
    assert sorted({p.period for p in result.points}) == ["2022-09-24", "2023-09-30", "2024-09-28"]
    assert result.meta.frequency == "A" and result.meta.unit == "USD"
    # exact acceptance instants (from the recent block and from the older submissions file)
    assert by["2023-09-30", "0000320193-23-000106"].available_at == utc(2023, 11, 2, 22, 8, 27)
    assert by["2022-09-24", "0000320193-22-000108"].available_at == utc(2022, 10, 27, 22, 1, 1)
    assert all(p.pit == "vintage" for p in result.points)
    # the 10-K/A and the re-reported comparative are further revisions of the same period
    fy23 = [p for p in result.points if p.period == "2023-09-30"]
    assert [(p.revision, p.value) for p in fy23] == [
        ("0000320193-23-000106", Decimal(1100)),
        ("0000320193-23-000200", Decimal(1105)),
        ("0000320193-24-000123", Decimal(1100)),
    ]
    assert [p.available_at for p in fy23] == sorted(p.available_at for p in fy23)
    # quarterly and year-to-date facts are other spans, dropped and counted
    assert any("dropped 4 duration facts" in w for w in result.warnings)
    assert result.citation.source == "sec" and len(result.citation.content_hash) == 64


def test_filed_date_fallback_is_end_of_day_eastern(sec_fake: SecFake) -> None:
    result = sec.SecEdgar().fetch("0000320193/us-gaap/Revenues/USD/Q")
    assert result.meta.code.endswith("/Q") and result.meta.frequency == "Q"
    periods = {p.period: p for p in result.points}
    assert sorted(periods) == ["2023-12-30", "2024-03-30"]
    # accession 24-000010 is in no submissions block: filed 2024-02-02 23:59:59 EST = next day UTC
    assert periods["2023-12-30"].available_at == utc(2024, 2, 3, 4, 59, 59)
    assert any("23:59:59 America/New_York" in w for w in result.warnings)
    half = sec.SecEdgar().fetch("0000320193/us-gaap/Revenues/USD/S")
    assert [(p.period, p.value) for p in half.points] == [("2024-03-30", Decimal(600))]


def test_window_and_vintage_filters(sec_fake: SecFake) -> None:
    provider = sec.SecEdgar()
    code = "0000320193/us-gaap/Revenues/USD"
    windowed = provider.fetch(code, start="2023", end="2023-12")
    assert {p.period for p in windowed.points} == {"2023-09-30"}
    early = provider.fetch(code, vintage=utc(2023, 11, 3))
    assert [(p.period, p.value) for p in early.points] == [
        ("2022-09-24", Decimal(1000)),
        ("2023-09-30", Decimal(1100)),
    ]
    assert provider.fetch(code, vintage=utc(2022, 1, 1)).points == ()


def test_instant_facts_and_units(sec_fake: SecFake) -> None:
    sec_fake.concept = "sec_concept_assets.json"
    provider = sec.SecEdgar()
    annual = provider.fetch("AAPL/us-gaap/Assets/USD")
    assert [p.period for p in annual.points] == ["2023-09-30", "2024-09-28"]
    assert annual.meta.frequency == "Q"  # instants have no span
    every = provider.fetch("AAPL/us-gaap/Assets/USD/Q")
    assert [p.period for p in every.points] == ["2023-09-30", "2023-12-30", "2024-09-28"]
    with pytest.raises(AdapterError, match="half-year"):
        provider.fetch("AAPL/us-gaap/Assets/USD/S")
    with pytest.raises(AdapterError, match="unit not reported"):
        provider.fetch("AAPL/us-gaap/Assets/EUR")


def test_per_share_unit_uses_sec_url_form(sec_fake: SecFake) -> None:
    result = sec.SecEdgar().fetch("AAPL/us-gaap/Revenues/USD-per-shares")
    assert result.meta.unit == "USD/shares" and result.meta.code.endswith("USD-per-shares")
    assert [p.value for p in result.points] == [Decimal("6.08")]


def test_bad_codes_are_rejected(sec_fake: SecFake) -> None:
    for bad in ("AAPL", "AAPL/us-gaap/Revenues", "AAPL/us-gaap/Revenues/USD/X", "A/../x/y/z"):
        with pytest.raises(AdapterError):
            sec.SecEdgar().fetch(bad)


def test_frames_cross_section(sec_fake: SecFake) -> None:
    frame = sec.SecEdgar().frame("Assets", "USD", "2023-Q4", instant=True)
    assert sec_fake.urls[-1].endswith("/frames/us-gaap/Assets/USD/CY2023Q4I.json")
    assert [r.cik for r in frame.rows] == ["0000001750", "0000320193", "0009999999"]
    assert frame.rows[1].value == Decimal("353514000000") and frame.rows[1].accn.startswith(
        "0000000002"
    )
    assert frame.meta.unit == "USD" and frame.meta.frequency == "Q"
    assert len(sec.SecEdgar().frame("Assets", "USD", "CY2023Q4I", limit=2).rows) == 2
    assert sec.SecEdgar.frame_period("2023") == "CY2023"
    with pytest.raises(AdapterError):
        sec.SecEdgar.frame_period("Q4-2023")


def test_search_tickers_names_and_concepts(sec_fake: SecFake) -> None:
    provider = sec.SecEdgar()
    hits = provider.search("aapl", limit=3)
    assert [m.code for m in hits][0].startswith("0000320193/us-gaap/RevenueFromContract")
    assert len(hits) == 3
    by_name = provider.search("micro", limit=50)
    assert {m.code.split("/")[0] for m in by_name} == {"0000789019"}
    concepts = provider.search("AAPL net income")
    assert [m.code for m in concepts] == ["0000320193/us-gaap/NetIncomeLoss/USD"]
    per_share = provider.search("AAPL earnings")
    assert per_share[0].code == "0000320193/us-gaap/EarningsPerShareBasic/USD-per-shares"
    assert provider.search("   ") == []


# -- ESEF ----------------------------------------------------------------------------------


@pytest.fixture
def esef_fake(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    urls: list[str] = []

    def fake(method: str, url: str, **kwargs: Any) -> bytes:
        urls.append(url)
        if url.endswith(f"/api/entities/{LEI}/filings"):
            return fixture("esef_filings.json")
        if url.endswith("rep-2024.json"):
            return fixture("esef_report_2024.json")
        if url.endswith("rep-2023.json"):
            return fixture("esef_report_2023.json")
        if url.endswith("/api/entities"):
            return (
                b'{"data":[{"type":"entity","attributes":{"identifier":"%s","name":"Cloetta AB"}}]}'
                % LEI.encode()
            )
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(esef, "request", fake)
    return urls


def test_esef_parses_xbrl_json_and_dates(esef_fake: list[str]) -> None:
    result = esef.Esef().fetch(f"{LEI}/Revenue")
    assert result.meta.unit == "SEK" and result.meta.frequency == "A"
    # end-exclusive midnight 2025-01-01 is the close of 2024-12-31; segment, quarterly and
    # EUR facts are ignored; the 2023 period appears in two reports (two revisions)
    assert [(p.period, p.value) for p in result.points] == [
        ("2022-12-31", Decimal("7700000000.0")),
        ("2023-12-31", Decimal("8290000000.0")),
        ("2023-12-31", Decimal("8301000000.0")),
        ("2024-12-31", Decimal("8613000000.0")),
    ]
    by_rev = {p.revision: p for p in result.points if p.period == "2023-12-31"}
    assert len(by_rev) == 2
    published = next(p for p in result.points if p.period == "2024-12-31")
    assert published.available_at == utc(2025, 3, 12, 13, 0, 0) and published.pit == "vintage"
    added = next(p for p in result.points if p.value == Decimal("8290000000.0"))
    assert added.available_at == datetime(2024, 4, 23, 18, 18, 18, 677731, tzinfo=UTC)
    assert any("date_added" in w and "1 filings" in w for w in result.warnings)
    assert any("several units" in w for w in result.warnings)
    assert "third-party" in " ".join(result.meta.notes)


def test_esef_instants_vintage_and_codes(esef_fake: list[str]) -> None:
    provider = esef.Esef()
    assets = provider.fetch(f"{LEI}/ifrs-full:Assets")
    assert [(p.period, p.value) for p in assets.points] == [
        ("2023-12-31", Decimal("10683000000.0")),
        ("2024-12-31", Decimal("11145000000.0")),
    ]
    early = provider.fetch(f"{LEI}/Revenue", vintage=utc(2024, 6, 1))
    assert {p.revision for p in early.points} == {f"{LEI}-2023-12-31-ESEF-SE-0"}
    windowed = provider.fetch(f"{LEI}/Revenue", start="2024", end="2024")
    assert [p.period for p in windowed.points] == ["2024-12-31"]
    for bad in ("short/Revenue", f"{LEI}/", f"{LEI}"):
        with pytest.raises(AdapterError):
            provider.fetch(bad)


def test_esef_filings_and_search(esef_fake: list[str]) -> None:
    provider = esef.Esef()
    listed = provider.filings(LEI)
    assert [f.period_end.isoformat() for f in listed] == ["2024-12-31", "2023-12-31"]
    assert [f.from_date_added for f in listed] == [False, True]  # the third has no JSON report
    found = provider.search("cloetta", limit=3)
    assert [m.code for m in found] == [f"{LEI}/Revenue", f"{LEI}/ProfitLoss", f"{LEI}/Assets"]
    assert provider.search(LEI.lower(), limit=1)[0].code == f"{LEI}/Revenue"


# -- EDINET --------------------------------------------------------------------------------


def edinet_zip(name: str) -> bytes:
    text = (FIX / name).read_text(encoding="utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("XBRL_TO_CSV/jpaud030000-asr-001_E02144-000_2025-03-31_01_2025-06-20.csv", b"x")
        zf.writestr(
            "XBRL_TO_CSV/jpcrp030000-asr-001_E02144-000_2025-03-31_01_2025-06-20.csv",
            text.encode("utf-16"),
        )
    return buf.getvalue()


@pytest.fixture
def edinet_fake(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    monkeypatch.setenv("EDINET_API_KEY", "secret-key-123")
    calls: list[tuple[str, dict[str, Any]]] = []

    def fake(method: str, url: str, **kwargs: Any) -> bytes:
        params = kwargs.get("params") or {}
        calls.append((url, params))
        if url.endswith("/documents.json"):
            name = {
                "2025-06-20": "edinet_documents_0620.json",
                "2025-06-27": "edinet_documents_0627.json",
            }.get(params["date"], "edinet_documents_empty.json")
            return fixture(name)
        if url.endswith("/documents/S100TEST"):
            return edinet_zip("edinet_0620.tsv")
        if url.endswith("/documents/S100TES2"):
            return edinet_zip("edinet_0627.tsv")
        raise AssertionError(f"unexpected url {url}")

    monkeypatch.setattr(edinet, "request", fake)
    return calls


def test_edinet_zip_csv_submit_time_and_corrections(
    edinet_fake: list[tuple[str, dict[str, Any]]],
) -> None:
    provider = edinet.Edinet()
    assert isinstance(provider, MacroProvider)
    result = provider.fetch("7203/NetSales", start="2025-06-18", end="2025-06-28")
    # type=5 zip: UTF-16 tab CSV, current consolidated context only, comma-free decimals
    assert [(p.period, p.value, p.revision) for p in result.points] == [
        ("2025-03-31", Decimal(1000000), "S100TEST"),
        ("2025-03-31", Decimal(1010000), "S100TES2"),
    ]
    # submitDateTime is Japan time (UTC+9): 15:30 JST is 06:30 UTC
    assert result.points[0].available_at == utc(2025, 6, 20, 6, 30)
    assert result.points[1].available_at == utc(2025, 6, 27, 0, 15)
    assert result.points[0].pit == "vintage"
    assert result.meta.unit == "JPY" and result.meta.area == "JPN" and result.meta.frequency == "A"
    # withdrawn, half-year and other companies' documents are skipped; one list call per day
    assert sum(c[0].endswith("/documents.json") for c in edinet_fake) == 11
    assert [c[0].rsplit("/", 1)[1] for c in edinet_fake if "/documents/" in c[0]] == [
        "S100TEST",
        "S100TES2",
    ]
    assert result.citation.source == "edinet"
    assert "secret-key-123" not in repr(result.citation) + repr(provider)
    assert "Subscription-Key" not in repr(result.citation.params)


def test_edinet_items_vintage_and_missing_values(
    edinet_fake: list[tuple[str, dict[str, Any]]],
) -> None:
    provider = edinet.Edinet()
    window = {"start": "2025-06-20", "end": "2025-06-27"}
    assets = provider.fetch("E02144/TotalAssets", **window)
    assert [p.value for p in assets.points] == [Decimal(5000000)] * 2
    equity = provider.fetch("E02144/Equity", **window)  # only a non-consolidated context
    assert equity.points[0].value == Decimal(2000000)
    assert any("non-consolidated" in w for w in equity.warnings)
    income = provider.fetch("E02144/OperatingIncome", **window)  # "－" is no number
    assert income.points == () and any("not found" in w for w in income.warnings)
    early = provider.fetch("E02144/NetSales", vintage=utc(2025, 6, 21), **window)
    assert [p.revision for p in early.points] == ["S100TEST"]


def test_edinet_codes_search_and_key(
    edinet_fake: list[tuple[str, dict[str, Any]]], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert edinet.Edinet.parse_code("7203/NetSales") == ("72030", "secCode", "NetSales")
    assert edinet.Edinet.parse_code("72030/Equity")[0] == "72030"
    assert edinet.Edinet.parse_code("E02144/Equity") == ("E02144", "edinetCode", "Equity")
    for bad in ("7203", "7203/Profit", "X/NetSales"):
        with pytest.raises(AdapterError):
            edinet.Edinet.parse_code(bad)
    with pytest.raises(AdapterError, match="window"):
        edinet.Edinet().fetch("7203/NetSales", start="2020-01-01", end="2025-01-01")
    assert len(edinet.Edinet().search("7203")) == 5 and edinet.Edinet().search("toyota") == []
    monkeypatch.delenv("EDINET_API_KEY")
    with pytest.raises(MissingCredentials, match="EDINET_API_KEY"):
        edinet.Edinet().fetch("7203/NetSales", start="2025-06-20", end="2025-06-20")


def test_edinet_rejects_corrupt_archives() -> None:
    with pytest.raises(AdapterError, match="not a zip"):
        edinet._member_csv(b"not a zip")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("XBRL_TO_CSV/other.csv", b"x")
    with pytest.raises(AdapterError, match="no jpcrp"):
        edinet._member_csv(buf.getvalue())


# -- fundamentals bridge and point-in-time joins -------------------------------------------


def test_bridge_records_and_pit_join(sec_fake: SecFake) -> None:
    result = sec.SecEdgar().fetch(
        "AAPL/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax/USD"
    )
    records = bridge.to_fundamentals(result, symbol="AAPL")
    assert {r.field for r in records} == {"revenue"} and {r.symbol for r in records} == {"AAPL"}
    assert all(
        r.period.isoformat() == p.period for r, p in zip(records, result.points, strict=True)
    )
    store = bridge.to_store([("AAPL", "revenue", result)])
    accepted = utc(2023, 11, 2, 22, 8, 27)
    # the FY2023 10-K value is invisible one second before its acceptance instant ...
    before = store.asof("AAPL", "revenue", accepted.replace(second=26))
    assert before is not None and before.period.isoformat() == "2022-09-24" and before.value == 1000
    # ... and visible at it; the 10-K/A replaces it only from its own instant
    at = store.asof("AAPL", "revenue", accepted)
    assert at is not None and at.value == 1100 and at.revision == "0000320193-23-000106"
    amended = store.asof("AAPL", "revenue", utc(2023, 12, 1, 21, 15, 0))
    assert amended is not None and amended.value == 1105 and amended.revision.endswith("-000200")
    later = store.asof("AAPL", "revenue", utc(2024, 11, 1, 18, 4, 25))
    assert later is not None and later.period.isoformat() == "2024-09-28"
    assert store.asof("AAPL", "revenue", utc(2022, 10, 27, 22, 1, 0)) is None
    # a decision made before acceptance that used the value is flagged
    flagged = audit_lookahead(
        [("AAPL", utc(2023, 11, 2, 12), "revenue", 1100.0, accepted)], store=store
    )
    assert [v.kind for v in flagged] == ["lookahead"]
    assert (
        audit_lookahead([("AAPL", utc(2023, 11, 3), "revenue", 1100.0, accepted)], store=store)
        == []
    )


def test_bridge_field_names_and_collisions(sec_fake: SecFake, esef_fake: list[str]) -> None:
    result = sec.SecEdgar().fetch("AAPL/us-gaap/Revenues/USD")
    assert bridge.field_name(result) == "revenue"
    eu = esef.Esef().fetch(f"{LEI}/Assets")
    assert bridge.field_name(eu) == "total_assets"
    assert bridge.to_fundamentals(eu)[0].symbol == LEI
    # the same revisions listed twice reduce to one record each
    doubled = bridge.to_store([result, result])
    assert len(doubled) == len(result.points)
    # a result without available_at is not point in time
    from vietquant.macro.model import FetchResult, MacroPoint

    naked = FetchResult(result.meta, (MacroPoint("2024", Decimal(1)),), result.citation)
    with pytest.raises(ValueError, match="no available_at"):
        bridge.to_fundamentals(naked)


def test_csv_roundtrip_through_load_fundamentals_csv(sec_fake: SecFake, tmp_path: Path) -> None:
    result = sec.SecEdgar().fetch("AAPL/us-gaap/Revenues/USD")
    store = bridge.to_store([("AAPL", "revenue", result)])
    out = tmp_path / "fundamentals.csv"
    assert bridge.write_fundamentals_csv(store, out) == len(store)
    text = out.read_text(encoding="utf-8")
    assert text.splitlines()[0] == "symbol,field,period,value,available_at,revision"
    loaded = load_fundamentals_csv(out)
    assert len(loaded) == len(store)
    for at in (utc(2023, 11, 2, 22, 8, 26), utc(2023, 11, 2, 22, 8, 27), utc(2024, 12, 1)):
        assert loaded.asof("AAPL", "revenue", at) == store.asof("AAPL", "revenue", at)


def test_collect_fundamentals_prefers_first_tag_and_skips_missing(sec_fake: SecFake) -> None:
    provider = sec.SecEdgar()
    # the fixture serves the same facts for every tag: priority tags collapse onto the first
    store, results, _ = bridge.collect_fundamentals(
        provider, ["AAPL"], ["revenue", "equity"], unit="USD"
    )
    assert store.fields == ("equity", "revenue") and len(results) == 4
    assert len(store.history("AAPL", "revenue")) == 5
    # tags the company never reported answer HTTP 404 and are skipped with a note
    sec_fake.missing = {"Revenues", "SalesRevenueNet", "StockholdersEquity"}
    store, results, notes = bridge.collect_fundamentals(
        provider, ["AAPL"], ["revenue", "equity"], unit="USD"
    )
    assert store.fields == ("revenue",) and len(results) == 1
    assert "AAPL: no equity facts found" in notes
    with pytest.raises(ValueError, match="unknown field"):
        bridge.collect_fundamentals(provider, ["AAPL"], ["ebitda"])


# -- CLI -----------------------------------------------------------------------------------


def run_cli(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="vietquant")
    cli.add_filings_parser(parser.add_subparsers(dest="command", required=True))
    return cli.run_filings(parser.parse_args(["filings", *argv]))


def test_cli_sec_facts_csv_and_table(sec_fake: SecFake, capsys: pytest.CaptureFixture[str]) -> None:
    assert run_cli("sec-facts", "AAPL", "--concept", "revenue", "--csv") == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "period,value,available_at,revision,pit"
    assert lines[1].startswith("2022-09-24,1000,2022-10-27T22:01:01+00:00,0000320193-22-000108")
    assert run_cli("sec-facts", "AAPL", "--concept", "us-gaap/Assets", "--duration", "Q") == 0
    assert "known" in capsys.readouterr().out


def test_cli_sec_frame_esef_and_edinet(
    sec_fake: SecFake,
    esef_fake: list[str],
    edinet_fake: list[tuple[str, dict[str, Any]]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert run_cli("sec-frame", "Assets", "USD", "CY2023Q4I", "--csv", "--limit", "2") == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "cik,entity,end,value,accn,loc" and len(out) == 3
    assert run_cli("esef", LEI, "--concept", "Assets", "--csv") == 0
    assert "2024-12-31,11145000000.0" in capsys.readouterr().out
    assert run_cli("esef", LEI, "--list") == 0
    assert "(published)" in capsys.readouterr().out
    assert run_cli("edinet", "7203", "--start", "2025-06-20", "--end", "2025-06-20", "--csv") == 0
    assert "2025-03-31,1000000,2025-06-20T06:30:00+00:00,S100TEST" in capsys.readouterr().out


def test_cli_to_fundamentals_and_errors(
    sec_fake: SecFake, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "f.csv"
    assert run_cli("to-fundamentals", "sec", "AAPL", "--field", "revenue", "--out", str(out)) == 0
    assert "wrote 5 rows" in capsys.readouterr().out
    assert load_fundamentals_csv(out).symbols == ("AAPL",)
    assert run_cli("sec-facts", "ZZZZ") == 1
    assert "unknown ticker" in capsys.readouterr().err
    assert run_cli("sec-facts", "AAPL", "--as-of", "2024-01-01T00:00:00") == 2
    assert "offset" in capsys.readouterr().err


# -- live ----------------------------------------------------------------------------------


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live checks")
def test_live_sec_apple_revenue_and_frame() -> None:
    provider = sec.SecEdgar()
    result = provider.fetch("AAPL/us-gaap/RevenueFromContractWithCustomerExcludingAssessedTax/USD")
    assert result.meta.code.startswith("0000320193/")
    assert len(result.points) > 10 and all(p.pit == "vintage" for p in result.points)
    assert all(p.available_at.year >= 2017 for p in result.points)
    frame = provider.frame("Assets", "USD", "CY2023Q4I", limit=5)
    assert len(frame.rows) == 5


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 for live checks")
def test_live_esef_one_company() -> None:
    result = esef.Esef(max_filings=3).fetch(f"{LEI}/Revenue")
    assert result.meta.unit == "SEK" and len(result.points) >= 2


@pytest.mark.skipif(
    not (LIVE and os.environ.get("EDINET_API_KEY")), reason="needs live mode and EDINET_API_KEY"
)
def test_live_edinet_one_day() -> None:
    docs = edinet.Edinet().documents(datetime(2025, 6, 20).date())
    assert docs
