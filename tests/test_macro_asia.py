"""Offline tests for the Asian macro providers: BOJ, e-Stat Japan, BOK ECOS, HKMA and BNM.

Payloads in ``tests/fixtures/macro/asia`` have the real response shapes with made-up values.
``request`` is monkeypatched in each provider module, so there is no network.  Live checks sit
at the bottom and run only with ``VIETQUANT_LIVE_MACRO=1``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import pytest

from vietquant.adapters._http import RateLimiter
from vietquant.adapters.base import AdapterError, MissingCredentials
from vietquant.macro.model import FetchResult
from vietquant.macro.provider import MacroProvider, MacroProviderInfo
from vietquant.macro.providers import _common as common
from vietquant.macro.providers import bnm, boj, bok, estat_jp, hkma

FIXTURES = Path(__file__).parent / "fixtures" / "macro" / "asia"
LIVE = os.environ.get("VIETQUANT_LIVE_MACRO") == "1"
FAST = RateLimiter(1_000_000)


def raw(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def data(name: str) -> Any:
    return json.loads(raw(name), parse_float=Decimal)


class Router:
    """Stand-in for ``request``: records each call and answers with ``respond(url, params)``."""

    def __init__(self, respond) -> None:
        self.respond = respond
        self.urls: list[str] = []
        self.params: list[dict] = []
        self.headers: list[dict] = []
        self.served: list[bytes] = []

    def __call__(
        self, method, url, *, params=None, headers=None, body=None, timeout=15.0, limiter=None
    ):
        assert method == "GET"
        self.urls.append(url + (f"?{urlencode(params)}" if params else ""))
        self.params.append(dict(params or {}))
        self.headers.append(dict(headers or {}))
        served = self.respond(url, dict(params or {}))
        self.served.append(served)
        return served


def patch(monkeypatch, module, respond) -> Router:
    router = Router(respond)
    monkeypatch.setattr(module, "request", router)
    return router


def values(result: FetchResult) -> list[tuple[str, str]]:
    return [(p.period, str(p.value)) for p in result.points]


def assert_cited(result: FetchResult, body: bytes, source: str, *secrets: str) -> None:
    cite = result.citation
    assert cite.source == source
    assert len(cite.content_hash) == 64
    if body:
        assert cite.content_hash == hashlib.sha256(body).hexdigest()
    assert cite.fetched_at.tzinfo is not None
    blob = json.dumps(cite.to_dict())
    for secret in secrets:
        assert secret not in blob


# --------------------------------------------------------------------------- common helpers


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("100 million Yen", ("Yen", 8)),
        ("HK$ million", ("HK$", 6)),
        ("US$ billion", ("US$", 9)),
        ("10 Billion Won", ("Won", 10)),
        ("Million US Dollar", ("US Dollar", 6)),
        ("percent per annum", ("percent per annum", 0)),
        ("2020=100", ("2020=100", 0)),
        ("5 million Yen", ("5 million Yen", 0)),
        ("", ("", 0)),
    ],
)
def test_split_unit(unit, expected):
    assert common.split_unit(unit) == expected


def test_to_decimal_exact_and_strict():
    assert common.to_decimal("3.50") == Decimal("3.50")
    assert common.to_decimal(Decimal("1.1")) == Decimal("1.1")
    assert common.to_decimal(7) == Decimal(7)
    assert common.to_decimal("1,234.5") == Decimal("1234.5")
    for bad in (None, "", " ", "-", "x", "NaN", "inf", True, [], Decimal("NaN")):
        assert common.to_decimal(bad) is None


def test_in_range_overlap_semantics():
    assert common.in_range("2024-03", "2024-03", "2024-03")
    assert not common.in_range("2024-02", "2024-03", None)
    assert common.in_range("2024-03", "2024-03-15", "2024-03-20")  # month overlaps the days
    assert not common.in_range("2024-Q1", "2024-04", None)
    assert common.in_range("2024-Q2", "2024-04", "2024-04")
    assert common.in_range("2024", None, "2024-01-01")
    assert not common.in_range("2025-S1", None, "2024-12")


def test_decode_json_gunzips_and_keeps_decimal_text():
    body = gzip.compress(b'{"v": 1.10, "n": 2}')
    decoded = common.decode_json(body, "t")
    assert decoded == {"v": Decimal("1.10"), "n": 2}
    assert str(decoded["v"]) == "1.10"
    with pytest.raises(AdapterError):
        common.decode_json(b"<html>", "t")


# --------------------------------------------------------------------------- registry facts


@pytest.mark.parametrize(
    ("cls", "name", "key"),
    [
        (boj.Boj, "boj", False),
        (hkma.Hkma, "hkma", False),
        (bnm.Bnm, "bnm", False),
        (bok.Bok, "bok", True),
        (estat_jp.EstatJp, "estat_jp", True),
    ],
)
def test_provider_facts(cls, name, key):
    info = cls.info
    assert isinstance(info, MacroProviderInfo)
    assert info.name == name
    assert info.requires_key is key
    assert bool(info.env) is key
    assert info.terms_url.startswith("https://")
    assert info.license
    assert set(cls.publication_lag) <= {"A", "S", "Q", "M", "W", "D"}
    assert all(isinstance(days, int) and days >= 0 for days in cls.publication_lag.values())
    assert isinstance(cls(), MacroProvider)
    if key:
        assert info.verified == "" or "sample" in info.verified or "key" in info.verified


def test_reprs_hold_no_secrets(monkeypatch):
    monkeypatch.setenv("BOK_ECOS_KEY", "SECRETKEY1")
    monkeypatch.setenv("ESTAT_APP_ID", "SECRETAPP1")
    for provider in (bok.Bok(), estat_jp.EstatJp(), boj.Boj(), hkma.Hkma(), bnm.Bnm()):
        assert "SECRET" not in repr(provider)
        assert not hasattr(provider, "key")


# --------------------------------------------------------------------------- BOJ


EMPTY_METADATA = b'{"STATUS":200,"MESSAGE":"Successfully completed","RESULTSET":[]}'


def boj_router(monkeypatch, **bodies: bytes) -> Router:
    def respond(url, params):
        if url.endswith("getMetadata"):
            return bodies["meta"] if params["db"] == "FM08" else EMPTY_METADATA
        assert url.endswith("getDataCode")
        return bodies[params["code"]]

    return patch(monkeypatch, boj, respond)


def test_boj_search_by_name_and_database(monkeypatch):
    router = boj_router(monkeypatch, meta=raw("boj_metadata_fm08.json"))
    provider = boj.Boj(limiter=FAST)
    found = provider.search("dollar yen")
    assert [m.code for m in found] == ["FM08/FXERM07", "FM08/FXERD04"]  # fiscal series excluded
    monthly, daily = found
    assert (monthly.frequency, monthly.unit, monthly.area, monthly.provider) == (
        "M",
        "Yen per U.S. Dollar",
        "JPN",
        "boj",
    )
    assert daily.frequency == "D"
    assert monthly.id == "boj:FM08/FXERM07"
    # default scan covers eight databases; metadata is fetched once per database per instance
    assert len(router.urls) == 8
    assert provider.search("monthly average")[0].code == "FM08/FXERM07"
    assert len(router.urls) == 8
    assert provider.search("zzz nothing") == []
    assert len(provider.search("dollar", limit=1)) == 1
    # naming a database restricts the scan to it (case-insensitive)
    fresh = boj.Boj(limiter=FAST)
    router.urls.clear()
    assert [m.code for m in fresh.search("fm08 daily")] == ["FM08/FXERD04"]
    assert len(router.urls) == 1 and "db=FM08" in router.urls[0]
    assert fresh.search("BP01 dollar") == []  # BP01 is empty in this fixture
    assert len(router.urls) == 2 and "db=BP01" in router.urls[1]


def test_boj_fetch_monthly_drops_null_and_keeps_decimal(monkeypatch):
    body = raw("boj_data_monthly.json")
    router = boj_router(monkeypatch, FXERM07=body)
    result = boj.Boj(limiter=FAST).fetch("FM08/FXERM07")
    assert values(result) == [
        ("2023-01", "130.25"),
        ("2023-02", "132.5"),
        ("2023-04", "133.125"),
        ("2023-05", "137"),
    ]
    assert result.meta.id == "boj:FM08/FXERM07"
    assert result.meta.frequency == "M"
    assert all(p.available_at is None and p.pit == "" for p in result.points)
    assert router.params[0] == {"format": "json", "lang": "en", "db": "FM08", "code": "FXERM07"}
    assert_cited(result, body, "boj")
    assert result.citation.endpoint == "/api/v1/getDataCode"
    bounded = boj.Boj(limiter=FAST).fetch("FM08/FXERM07", start="2023-02", end="2023-04")
    assert [p for p, _ in values(bounded)] == ["2023-02", "2023-04"]


def test_boj_fetch_quarterly_scale_and_seasonal(monkeypatch):
    boj_router(monkeypatch, BPBP6QCB=raw("boj_data_quarterly.json"))
    result = boj.Boj(limiter=FAST).fetch("BP01/BPBP6QCB", start="2022-Q2", end="2022-Q4")
    assert values(result) == [
        ("2022-Q2", "22996.25"),
        ("2022-Q3", "22308"),
        ("2022-Q4", "20203.125"),
    ]
    assert (result.meta.unit, result.meta.scale, result.meta.seasonal) == ("Yen", 8, "SA")
    assert result.meta.frequency == "Q"


def test_boj_fetch_daily(monkeypatch):
    boj_router(monkeypatch, STRDCLUCON=raw("boj_data_daily.json"))
    result = boj.Boj(limiter=FAST).fetch("FM01/STRDCLUCON")
    assert values(result) == [
        ("2026-11-21", "1.228"),
        ("2026-11-24", "1.227"),
        ("2026-11-25", "1.227"),
    ]
    assert result.meta.frequency == "D" and result.meta.unit == "percent per annum"


def test_boj_refuses_fiscal_year_series(monkeypatch):
    boj_router(monkeypatch, FYFIXED01=raw("boj_data_fiscal.json"))
    with pytest.raises(AdapterError, match="unsupported frequency"):
        boj.Boj(limiter=FAST).fetch("FM08/FYFIXED01")


def test_boj_errors(monkeypatch):
    boj_router(monkeypatch, NOPE=raw("boj_error.json"))
    provider = boj.Boj(limiter=FAST)
    with pytest.raises(AdapterError, match="Nonexistent series code"):
        provider.fetch("FM01/NOPE")
    for bad in ("STRDCLUCON", "fm01/X", "FM01/", "FM01/a b", "FM01/x;y"):
        with pytest.raises(AdapterError, match="not '<DB>/<SERIES_CODE>'"):
            provider.fetch(bad)
    with pytest.raises(AdapterError, match="no vintages"):
        provider.fetch("FM01/STRDCLUCON", vintage=datetime(2024, 1, 1, tzinfo=UTC))
    with pytest.raises(ValueError, match="canonical"):
        provider.fetch("FM01/STRDCLUCON", start="2024/01")


def test_boj_accepts_gzipped_body(monkeypatch):
    boj_router(monkeypatch, STRDCLUCON=gzip.compress(raw("boj_data_daily.json")))
    assert len(boj.Boj(limiter=FAST).fetch("FM01/STRDCLUCON").points) == 3


# --------------------------------------------------------------------------- BOK ECOS


KEY = "TESTKEY123"


def ecos_router(monkeypatch, **bodies: bytes) -> Router:
    """Serve ECOS services; ``StatisticSearch`` and list services honour the row window."""

    def respond(url, params):
        assert KEY in url  # the key travels in the path
        parts = url.split("/api/", 1)[1].split("/")
        service, first, last = parts[0], int(parts[4]), int(parts[5])
        body = bodies[service if service != "StatisticSearch" else "search"]
        payload = json.loads(body)
        node = payload.get(service)
        if node is None:
            return body
        rows = node["row"][first - 1 : last]
        return json.dumps(
            {service: {"list_total_count": node["list_total_count"], "row": rows}}
        ).encode()

    return patch(monkeypatch, bok, respond)


def test_ecos_requires_key(monkeypatch):
    monkeypatch.delenv("BOK_ECOS_KEY", raising=False)
    with pytest.raises(MissingCredentials):
        bok.Bok().fetch("722Y001/M/0101000")


def test_ecos_fetch_monthly(monkeypatch):
    monkeypatch.setenv("BOK_ECOS_KEY", KEY)
    body = raw("ecos_search_monthly.json")
    router = ecos_router(monkeypatch, search=body)
    result = bok.Bok(limiter=FAST).fetch("722Y001/M/0101000", start="2024-01", end="2024-04")
    assert values(result) == [
        ("2024-01", "3.5"),
        ("2024-02", "3.5"),
        ("2024-04", "3.25"),
    ]  # blank dropped
    assert (result.meta.frequency, result.meta.unit, result.meta.scale, result.meta.area) == (
        "M",
        "Percent Per Annum",
        0,
        "KOR",
    )
    assert "Bank of Korea Base Rate" in result.meta.title
    url = router.urls[0]
    assert url.endswith("/722Y001/M/202401/202404/0101000")
    assert "/json/en/1/" in url
    assert_cited(result, b"".join(router.served), "bok", KEY)
    assert result.citation.endpoint == "/api/StatisticSearch"
    assert result.citation.params == {
        "stat": "722Y001",
        "cycle": "M",
        "start": "202401",
        "end": "202404",
        "items": "0101000",
    }


def test_ecos_pages_rows(monkeypatch):
    monkeypatch.setenv("BOK_ECOS_KEY", KEY)
    router = ecos_router(monkeypatch, search=raw("ecos_search_monthly.json"))
    result = bok.Bok(limiter=FAST, page_size=3).fetch(
        "722Y001/M/0101000", start="2024-01", end="2024-04"
    )
    assert len(result.points) == 3
    assert len(router.urls) == 2
    assert "/1/3/" in router.urls[0] and "/4/6/" in router.urls[1]


def test_ecos_quarterly_scale(monkeypatch):
    monkeypatch.setenv("BOK_ECOS_KEY", KEY)
    ecos_router(monkeypatch, search=raw("ecos_search_quarterly.json"))
    result = bok.Bok(limiter=FAST).fetch("200Y102/Q/10211", start="2022-Q4", end="2023-Q2")
    assert values(result) == [
        ("2022-Q4", "5300000"),
        ("2023-Q1", "5310000.5"),
        ("2023-Q2", "5320000"),
    ]
    assert (result.meta.unit, result.meta.scale) == ("Won", 10)


def test_ecos_time_formats_and_request_labels(monkeypatch):
    monkeypatch.setenv("BOK_ECOS_KEY", KEY)

    def one(cycle, label, value="1"):
        row = {
            "STAT_CODE": "X10",
            "STAT_NAME": "T",
            "ITEM_CODE1": "I",
            "ITEM_NAME1": "N",
            "ITEM_CODE2": None,
            "ITEM_NAME2": None,
            "ITEM_CODE3": None,
            "ITEM_NAME3": None,
            "ITEM_CODE4": None,
            "ITEM_NAME4": None,
            "UNIT_NAME": "%",
            "WGT": None,
            "TIME": label,
            "DATA_VALUE": value,
        }
        return json.dumps({"StatisticSearch": {"list_total_count": 1, "row": [row]}}).encode()

    cases = {
        "A": ("2020", "2020", "2020", "2021"),
        "S": ("2020S2", "2020-S2", "2020S1", "2021S1"),
        "Q": ("2020Q3", "2020-Q3", "2020Q2", "2021Q4"),
        "D": ("20200229", "2020-02-29", "20200201", "20210131"),
    }
    for cycle, (label, period, low, high) in cases.items():
        router = ecos_router(monkeypatch, search=one(cycle, label))
        start = {"A": "2020", "S": "2020-S1", "Q": "2020-Q2", "D": "2020-02-01"}[cycle]
        end = {"A": "2021", "S": "2021-S1", "Q": "2021-Q4", "D": "2021-01-31"}[cycle]
        result = bok.Bok(limiter=FAST).fetch(f"X10/{cycle}/I", start=start, end=end)
        assert [p.period for p in result.points] == [period]
        assert router.urls[0].split("/X10/")[1].startswith(f"{cycle}/{low}/{high}/I")


def test_ecos_rejects_ambiguous_series_and_bad_input(monkeypatch):
    monkeypatch.setenv("BOK_ECOS_KEY", KEY)
    ecos_router(monkeypatch, search=raw("ecos_search_multi.json"))
    provider = bok.Bok(limiter=FAST)
    with pytest.raises(AdapterError, match="matches 2 series"):
        provider.fetch("731Y001/D/0000001")
    for bad in (
        "722Y001",
        "722Y001/X/01",
        "722Y001/M",
        "72/M/01",
        "722Y001/M/a b",
        "722Y001/M/../x",
    ):
        with pytest.raises(AdapterError):
            provider.fetch(bad)
    with pytest.raises(ValueError):
        bok.Bok(page_size=0)


def test_ecos_no_data_and_api_errors(monkeypatch):
    monkeypatch.setenv("BOK_ECOS_KEY", KEY)
    ecos_router(monkeypatch, search=raw("ecos_no_data.json"))
    with pytest.raises(AdapterError, match="no data"):
        bok.Bok(limiter=FAST).fetch("722Y001/M/0101000", start="2024-01", end="2024-02")
    ecos_router(monkeypatch, search=raw("ecos_error.json"))
    with pytest.raises(AdapterError, match="INFO-100"):
        bok.Bok(limiter=FAST).fetch("722Y001/M/0101000", start="2024-01", end="2024-02")


def test_ecos_error_messages_never_carry_the_key(monkeypatch):
    monkeypatch.setenv("BOK_ECOS_KEY", KEY)

    def boom(method, url, **kwargs):
        raise AdapterError(f"{method} {url} failed with HTTP 500: key {KEY}")

    monkeypatch.setattr(bok, "request", boom)
    with pytest.raises(AdapterError) as caught:
        bok.Bok(limiter=FAST).fetch("722Y001/M/0101000", start="2024-01", end="2024-02")
    assert KEY not in str(caught.value)
    assert "***" in str(caught.value)


def test_ecos_search_tables_and_items(monkeypatch):
    monkeypatch.setenv("BOK_ECOS_KEY", KEY)
    router = ecos_router(
        monkeypatch,
        StatisticTableList=raw("ecos_table_list.json"),
        StatisticItemList=raw("ecos_item_list.json"),
    )
    provider = bok.Bok(limiter=FAST)
    found = provider.search("base rate")
    assert [m.code for m in found] == [
        "722Y001/A/0101000",
        "722Y001/D/0101000",
        "722Y001/M/0101000",
    ]  # SM skipped
    assert found[0].frequency == "A" and found[0].unit == "Percent Per Annum"
    assert all(m.area == "KOR" and m.provider == "bok" for m in found)
    # code-like query goes straight to the item list without reading the table list
    router.urls.clear()
    assert provider.search("722Y001", limit=2)[1].code == "722Y001/D/0101000"
    assert len(router.urls) == 1 and "StatisticItemList" in router.urls[0]
    assert provider.search("nonexistent table") == []
    # a table whose SRCH_YN is N is never expanded
    assert provider.search("monetary financial") == []


# --------------------------------------------------------------------------- HKMA


def hkma_router(monkeypatch, bodies: dict[str, bytes], page: int | None = None) -> Router:
    if page is not None:
        monkeypatch.setattr(hkma, "_PAGE", page)

    def respond(url, params):
        body = bodies[url.rsplit("/public/market-data-and-statistics/", 1)[1]]
        payload = json.loads(body)
        if "result" not in payload:
            return body
        records = payload["result"]["records"]
        offset = int(params.get("offset", 0))
        size = int(params["pagesize"])
        payload["result"]["records"] = records[offset : offset + size]
        return json.dumps(payload).encode()

    return patch(monkeypatch, hkma, respond)


FER = "monthly-statistical-bulletin/er-ir/hkd-fer-endperiod"


def test_hkma_fetch_curated_monthly(monkeypatch):
    body = raw("hkma_monthly.json")
    router = hkma_router(monkeypatch, {FER: body})
    result = hkma.Hkma(limiter=FAST).fetch(f"{FER}.hkd_fer_spot", start="2024-01", end="2024-04")
    assert values(result) == [("2024-01", "7.8182"), ("2024-02", "7.82625"), ("2024-04", "7.82225")]
    assert (result.meta.frequency, result.meta.unit, result.meta.area) == (
        "M",
        "HKD against USD",
        "HKG",
    )
    assert router.params[0]["fields"] == "end_of_month,hkd_fer_spot"
    assert (router.params[0]["choose"], router.params[0]["from"], router.params[0]["to"]) == (
        "end_of_month",
        "2024-01",
        "2024-04",
    )
    assert len(router.urls) == 1  # curated endpoint: no probe request
    assert_cited(result, b"".join(router.served), "hkma")
    assert "pagesize" not in result.citation.params


def test_hkma_pages_with_offset(monkeypatch):
    router = hkma_router(monkeypatch, {FER: raw("hkma_monthly.json")}, page=3)
    result = hkma.Hkma(limiter=FAST).fetch(f"{FER}.hkd_fer_spot")
    assert len(result.points) == 3
    assert [p["offset"] for p in router.params] == [0, 3]
    assert "choose" not in router.params[0]


def test_hkma_passthrough_discovers_date_field_and_leaves_unit_empty(monkeypatch):
    path = "monthly-statistical-bulletin/er-ir/hk-interbank-ir-daily-copy"
    router = hkma_router(monkeypatch, {path: raw("hkma_daily.json")})
    result = hkma.Hkma(limiter=FAST).fetch(f"{path}.ir_1m", start="2026-10-28", end="2026-10-30")
    assert values(result) == [("2026-10-28", "2.5"), ("2026-10-30", "2.70923")]
    assert result.meta.frequency == "D" and result.meta.unit == ""
    assert router.params[0] == {"pagesize": 1}
    assert router.params[1]["from"] == "2026-10-28" and router.params[1]["to"] == "2026-10-30"


def test_hkma_errors(monkeypatch):
    hkma_router(monkeypatch, {FER: raw("hkma_error.json")})
    provider = hkma.Hkma(limiter=FAST)
    with pytest.raises(AdapterError, match="1002 Invalid input value"):
        provider.fetch(f"{FER}.nope")
    hkma_router(monkeypatch, {FER: raw("hkma_monthly.json")})
    with pytest.raises(AdapterError, match="not present"):
        provider.fetch(f"{FER}.hkd_fer_1w")
    for bad in ("nodot", "UPPER/x.y", "a/../b.c", f"{FER}.Bad-Field", ".field", "x."):
        with pytest.raises(AdapterError, match="not '<endpoint path>.<field>'"):
            provider.fetch(bad)
    with pytest.raises(AdapterError, match="no vintages"):
        provider.fetch(f"{FER}.hkd_fer_spot", vintage=datetime(2024, 1, 1, tzinfo=UTC))


def test_hkma_search_catalogue_is_consistent():
    provider = hkma.Hkma(limiter=FAST)
    hits = provider.search("hibor overnight")
    assert hits and all(m.provider == "hkma" and m.area == "HKG" for m in hits)
    assert {m.frequency for m in hits} == {"D", "M"}
    codes = [m.code for m in provider.search("", limit=10_000)]
    assert len(codes) == len(set(codes)) > 100
    for meta in provider.search("monetary base"):
        if meta.title.startswith("Monetary base"):
            assert (meta.unit, meta.scale) == ("HK$", 6)
    assert len(provider.search("", limit=5)) == 5
    for code in codes:
        endpoint, field = code.rsplit(".", 1)
        assert endpoint in hkma._DATE_OF and field


# --------------------------------------------------------------------------- BNM


def bnm_router(monkeypatch, routes: dict[str, bytes], *, missing: str = "empty") -> Router:
    def respond(url, params):
        path = url.split("/public/", 1)[1]
        for prefix, body in routes.items():
            if path.startswith(prefix):
                return body
        if missing == "404":
            raise AdapterError(f"GET {url} failed with HTTP 404: ")
        return raw("bnm_empty.json")

    return patch(monkeypatch, bnm, respond)


def test_bnm_opr_decisions_by_year(monkeypatch):
    router = bnm_router(monkeypatch, {"opr/year/2024": raw("bnm_opr_2024.json")}, missing="404")
    result = bnm.Bnm(limiter=FAST).fetch("opr", start="2024-04", end="2025-06")
    # the March decision is still in force on 2024-04-01, so it is carried in
    assert values(result) == [("2024-03-07", "3"), ("2024-05-09", "3.25")]
    assert [u.rsplit("/", 1)[1] for u in router.urls] == ["2024", "2025"]
    assert router.headers[0]["Accept"] == "application/vnd.BNM.API.v1+json"
    assert result.meta.unit == "percent" and result.meta.area == "MYS"
    assert any("step series" in note for note in result.meta.notes)
    full = bnm.Bnm(limiter=FAST).fetch("opr", start="2024", end="2024")
    assert [p for p, _ in values(full)] == ["2024-01-24", "2024-03-07", "2024-05-09"]


def test_bnm_opr_carries_the_decision_in_force_at_start_from_earlier_years(monkeypatch):
    router = bnm_router(monkeypatch, {"opr/year/2024": raw("bnm_opr_2024.json")})
    result = bnm.Bnm(limiter=FAST).fetch("opr", start="2026", end="2026")
    assert values(result) == [("2024-05-09", "3.25")]  # no decision in 2026 or 2025
    assert [u.rsplit("/", 1)[1] for u in router.urls] == ["2026", "2025", "2024"]
    after_end = bnm.Bnm(limiter=FAST).fetch("opr", start="2024-02", end="2024-02")
    assert values(after_end) == [("2024-01-24", "3")]


def test_bnm_daily_series_read_month_by_month(monkeypatch):
    body = raw("bnm_kl_2024_05.json")
    router = bnm_router(monkeypatch, {"kl-usd-reference-rate/year/2024/month/5": body})
    result = bnm.Bnm(limiter=FAST).fetch("kl-usd-reference-rate", start="2024-05", end="2024-05")
    assert values(result) == [
        ("2024-05-28", "4.6909"),
        ("2024-05-30", "4.7121"),
        ("2024-05-31", "4.7046"),
    ]
    assert len(router.urls) == 1
    assert result.meta.unit == "MYR per USD" and result.warnings == ()
    assert_cited(result, body, "bnm")

    bnm_router(monkeypatch, {"exchange-rate/JPY/year/2024/month/5": raw("bnm_fx_jpy_2024_05.json")})
    selling = bnm.Bnm(limiter=FAST).fetch(
        "exchange-rate/JPY/selling", start="2024-05-01", end="2024-05-31"
    )
    assert values(selling) == [("2024-05-02", "3.0959"), ("2024-05-03", "3.1271")]
    assert selling.meta.unit == "MYR per 100 JPY"
    middle = bnm.Bnm(limiter=FAST).fetch("exchange-rate/JPY/middle", start="2024-05", end="2024-05")
    assert values(middle) == [("2024-05-03", "3.1171")]

    router = bnm_router(
        monkeypatch, {"interest-rate/year/2024/month/5": raw("bnm_interest_interbank_2024_05.json")}
    )
    rate = bnm.Bnm(limiter=FAST).fetch(
        "interest-rate/interbank/3_month", start="2024-05", end="2024-05"
    )
    assert values(rate) == [("2024-05-02", "3.57")]
    assert router.params[0] == {"product": "interbank"}
    assert rate.meta.unit == "percent per annum"


def test_bnm_defaults_to_two_years_and_says_so(monkeypatch):
    monkeypatch.setattr(common, "utcnow", lambda: datetime(2026, 11, 27, tzinfo=UTC))
    router = bnm_router(monkeypatch, {})
    result = bnm.Bnm(limiter=FAST).fetch("kl-usd-reference-rate")
    assert len(router.urls) == 24
    assert router.urls[0].endswith("year/2024/month/12") and router.urls[-1].endswith(
        "year/2026/month/11"
    )
    assert any("last 24 months" in w for w in result.warnings)
    assert any("no records" in w for w in result.warnings)
    assert result.points == ()


def test_bnm_limits_and_validation(monkeypatch):
    bnm_router(monkeypatch, {})
    provider = bnm.Bnm(limiter=FAST)
    with pytest.raises(AdapterError, match="exceeds 240"):
        provider.fetch("kl-usd-reference-rate", start="2000-01", end="2024-01")
    for bad in (
        "exchange-rate/XXX/middle",
        "exchange-rate/USD",
        "interest-rate/x/overnight",
        "interest-rate/overall/2_week",
        "base-rate",
    ):
        with pytest.raises(AdapterError, match="bnm code"):
            provider.fetch(bad)
    with pytest.raises(AdapterError, match="no vintages"):
        provider.fetch("opr", vintage=datetime(2024, 1, 1, tzinfo=UTC))


def test_bnm_reports_cloudflare_block(monkeypatch):
    def blocked(method, url, **kwargs):
        raise AdapterError(f"{method} {url} failed with HTTP 403: <title>Just a moment...</title>")

    monkeypatch.setattr(bnm, "request", blocked)
    with pytest.raises(AdapterError, match="Cloudflare"):
        bnm.Bnm(limiter=FAST).fetch("opr", start="2024", end="2024")

    def server_error(method, url, **kwargs):
        raise AdapterError(f"{method} {url} failed with HTTP 500: boom")

    monkeypatch.setattr(bnm, "request", server_error)
    with pytest.raises(AdapterError, match="HTTP 500"):
        bnm.Bnm(limiter=FAST).fetch("opr", start="2024", end="2024")


def test_bnm_search_catalogue():
    provider = bnm.Bnm(limiter=FAST)
    assert [m.code for m in provider.search("policy rate")] == ["opr"]
    jpy = provider.search("JPY")
    assert {m.code for m in jpy} == {
        f"exchange-rate/JPY/{s}" for s in ("buying", "selling", "middle")
    }
    assert all(m.frequency == "D" and m.area == "MYS" for m in provider.search("", limit=10_000))
    assert len(provider.search("interbank")) == 6


# --------------------------------------------------------------------------- e-Stat


APP = "TESTAPPID1"


@pytest.mark.parametrize(
    ("code", "period"),
    [
        ("2006000000", "2006"),
        ("2006010000", "2006-S1"),
        ("2006020000", "2006-S2"),
        ("2006000103", "2006-Q1"),
        ("2006000406", "2006-Q2"),
        ("2006000709", "2006-Q3"),
        ("2006001012", "2006-Q4"),
        ("2006000101", "2006-01"),
        ("2006001212", "2006-12"),
        ("2006100000", None),  # fiscal year
        ("2006110000", None),  # fiscal half-year
        ("2006000204", None),  # span that is neither a month nor a quarter
        ("2006000013", None),
        ("2006", None),
        ("abcdefghij", None),
    ],
)
def test_estat_time_codes(code, period):
    assert estat_jp.time_period(code) == period


def estat_router(monkeypatch, respond) -> Router:
    return patch(monkeypatch, estat_jp, respond)


def test_estat_requires_app_id(monkeypatch):
    monkeypatch.delenv("ESTAT_APP_ID", raising=False)
    with pytest.raises(MissingCredentials):
        estat_jp.EstatJp().search("cpi")


def test_estat_search_tables(monkeypatch):
    monkeypatch.setenv("ESTAT_APP_ID", APP)
    router = estat_router(monkeypatch, lambda url, params: raw("estat_stats_list.json"))
    found = estat_jp.EstatJp(limiter=FAST).search("Consumer  Price", limit=5)
    assert [m.code for m in found] == ["0003427113", "0003999999"]
    assert (
        found[0].frequency == "M"
        and found[0].title == "Monthly Report Consumer Price Index: Made-up CPI table"
    )
    assert found[1].frequency == "A"
    assert any("pin dimensions" in note for note in found[0].notes)
    assert router.params[0]["searchWord"] == "consumer AND price"
    assert router.params[0]["appId"] == APP and router.params[0]["lang"] == "E"


def test_estat_fetch_refuses_to_guess_between_series(monkeypatch):
    monkeypatch.setenv("ESTAT_APP_ID", APP)
    estat_router(monkeypatch, lambda url, params: raw("estat_stats_data_multi.json"))
    with pytest.raises(AdapterError, match=r"cat01 \(2 values: 100=All items, 200=Food\)"):
        estat_jp.EstatJp(limiter=FAST).fetch("0003427113")


def test_estat_fetch_pinned_series(monkeypatch):
    monkeypatch.setenv("ESTAT_APP_ID", APP)
    payload = data("estat_stats_data_multi.json")
    rows = payload["GET_STATS_DATA"]["STATISTICAL_DATA"]["DATA_INF"]["VALUE"]
    payload["GET_STATS_DATA"]["STATISTICAL_DATA"]["DATA_INF"]["VALUE"] = [
        r for r in rows if r["@cat01"] == "200"
    ]
    body = json.dumps(payload, default=str).encode()
    router = estat_router(monkeypatch, lambda url, params: body)
    result = estat_jp.EstatJp(limiter=FAST).fetch(
        "0003427113/cat01=200/area=00000", start="2024-02"
    )
    assert values(result) == [("2024-02", "111.9")]
    assert (result.meta.frequency, result.meta.unit, result.meta.scale, result.meta.area) == (
        "M",
        "2020=100",
        0,
        "JPN",
    )
    assert (
        result.meta.title
        == "Monthly Report Consumer Price Index: Made-up CPI table / Index / Food / All Japan"
    )
    assert router.params[0]["cdCat01"] == "200" and router.params[0]["cdArea"] == "00000"
    assert "cdTab" not in router.params[0]
    assert_cited(result, body, "estat_jp", APP)
    assert result.citation.params == {
        "statsDataId": "0003427113",
        "cdCat01": "200",
        "cdArea": "00000",
    }


def test_estat_pages_and_keeps_calendar_periods_of_one_frequency(monkeypatch):
    monkeypatch.setenv("ESTAT_APP_ID", APP)

    def respond(url, params):
        return raw(
            "estat_stats_data_page2.json"
            if params.get("startPosition") == 6
            else "estat_stats_data_page1.json"
        )

    router = estat_router(monkeypatch, respond)
    result = estat_jp.EstatJp(limiter=FAST).fetch("0003427113/cat01=100")
    assert len(router.urls) == 2 and router.params[1]["startPosition"] == 6
    # annual, half-year and month rows are the minority; fiscal 2023 and the NA cells are dropped
    assert values(result) == [("2023-Q1", "103.9"), ("2023-Q2", "104.0"), ("2023-Q3", "104.2")]
    assert result.meta.frequency == "Q"
    assert any("fiscal-year" in w for w in result.warnings)
    assert any("another frequency" in w for w in result.warnings)


def test_estat_errors(monkeypatch):
    monkeypatch.setenv("ESTAT_APP_ID", APP)
    estat_router(monkeypatch, lambda url, params: raw("estat_error.json"))
    provider = estat_jp.EstatJp(limiter=FAST)
    with pytest.raises(AdapterError, match="status 100"):
        provider.fetch("0003427113")
    for bad in (
        "123",
        "0003427113/cat01",
        "0003427113/foo=1",
        "0003427113/cat01=1/cat01=2",
        "0003427113/cat16=1",
        "0003427113/area=a b",
    ):
        with pytest.raises(AdapterError):
            provider.fetch(bad)
    with pytest.raises(AdapterError, match="no vintages"):
        provider.fetch("0003427113", vintage=datetime(2024, 1, 1, tzinfo=UTC))


def test_estat_app_id_never_in_errors(monkeypatch):
    monkeypatch.setenv("ESTAT_APP_ID", APP)

    def boom(method, url, *, params=None, **kwargs):
        # the shared client redacts the query string; mimic that contract
        raise AdapterError(f"{method} {url} failed with HTTP 500")

    monkeypatch.setattr(estat_jp, "request", boom)
    with pytest.raises(AdapterError) as caught:
        estat_jp.EstatJp(limiter=FAST).search("cpi")
    assert APP not in str(caught.value)


# --------------------------------------------------------------------------- live checks


@pytest.mark.skipif(not LIVE, reason="set VIETQUANT_LIVE_MACRO=1 to hit the real services")
class TestLive:
    def test_boj(self):
        provider = boj.Boj()
        assert any(
            m.code == "FM01/STRDCLUCON"
            for m in provider.search("uncollateralized overnight call rate")
        )
        result = provider.fetch("FM01/STRDCLUCON", start="2024-01-01", end="2024-01-31")
        assert result.points and result.meta.frequency == "D"
        quarterly = provider.fetch("BP01/BPBP6QCB", start="2022-Q1", end="2022-Q4")
        assert [p.period for p in quarterly.points] == ["2022-Q1", "2022-Q2", "2022-Q3", "2022-Q4"]

    def test_hkma(self):
        provider = hkma.Hkma()
        result = provider.fetch(f"{FER}.hkd_fer_spot", start="2024-01", end="2024-06")
        assert [p.period for p in result.points] == [f"2024-0{n}" for n in range(1, 7)]
        daily = provider.fetch(
            "daily-monetary-statistics/daily-figures-interbank-liquidity.hibor_overnight",
            start="2026-11-01",
        )
        assert daily.points and daily.meta.unit == "percent per annum"

    def test_bnm(self):
        try:
            result = bnm.Bnm().fetch("opr", start="2024", end="2024")
        except AdapterError as exc:
            if "Cloudflare" in str(exc):
                pytest.skip(
                    "BNM sits behind a Cloudflare challenge that blocks urllib from this host"
                )
            raise
        assert [p.period for p in result.points][:1] == ["2024-01-24"]

    def test_ecos_public_sample_key(self, monkeypatch):
        monkeypatch.setenv("BOK_ECOS_KEY", "sample")  # the public key, capped at 10 rows
        provider = bok.Bok(page_size=10)
        assert any(m.code == "722Y001/M/0101000" for m in provider.search("722Y001", limit=10))
        result = provider.fetch("722Y001/M/0101000", start="2024-01", end="2024-06")
        assert [p.period for p in result.points] == [f"2024-0{n}" for n in range(1, 7)]
