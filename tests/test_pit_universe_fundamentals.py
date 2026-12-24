from __future__ import annotations

import io
import random
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.data.fundamentals import (
    FundamentalRecord,
    FundamentalStore,
    audit_lookahead,
    load_fundamentals_csv,
)
from vietquant.data.universe import (
    Listing,
    Universe,
    load_listings_csv,
    load_memberships_csv,
    universe_from_csv,
)
from vietquant.features import (
    compute_features,
    cross_sectional_rank,
    factor_report,
    restrict_to_universe,
    winsorize,
)

START = datetime(2024, 1, 1, tzinfo=UTC)

LISTINGS = """symbol,market,start,end,delist_value,reason
AAA,vn.hose,2020-01-01,,,
BBB,vn.hose,2020-01-01,2024-02-01,0,bankrupt
CCC,vn.hnx,2020-01-01,2024-01-20,,transfer
CCC,vn.hose,2024-01-20,,,
"""
MEMBERS = """index,symbol,start,end
VN30,AAA,2020-01-01,
VN30,BBB,2020-01-01,2024-01-15
VN30,CCC,2024-01-10,
"""


def utc(y, m, d, h=0):
    return datetime(y, m, d, h, tzinfo=UTC)


# ------------------------------------------------------------------ universe loaders


def test_universe_csv_roundtrip():
    universe = universe_from_csv(io.StringIO(LISTINGS), io.StringIO(MEMBERS))
    assert universe.symbols == ("AAA", "BBB", "CCC")
    bbb = universe.delisting("BBB")
    assert bbb.delist_value == Decimal("0") and bbb.reason == "bankrupt"
    assert universe.market_at("CCC", date(2024, 1, 19)) == "vn.hnx"
    assert universe.market_at("CCC", date(2024, 1, 20)) == "vn.hose"
    assert universe.members("VN30", date(2024, 1, 12)) == ("AAA", "BBB", "CCC")
    assert universe.members("VN30", date(2024, 1, 15)) == ("AAA", "CCC")


def test_listing_loader_minimal_header_and_path(tmp_path):
    path = tmp_path / "l.csv"
    path.write_text("symbol,market,start\nAAA,vn.hose,2020-01-01\n", encoding="utf-8")
    assert load_listings_csv(path) == [Listing("AAA", "vn.hose", date(2020, 1, 1))]
    assert universe_from_csv(path).symbols == ("AAA",)


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("symbol,market,start\nAAA,vn.hose,2020-1-1x\n", "line 2: start must be YYYY-MM-DD"),
        ("symbol,market,start,end\nA,m,2020-01-01,\nB,m,2020-01-01,2019-01-01\n", "line 3"),
        ("symbol,market,start,end,delist_value\nA,m,2020-01-01,2021-01-01,abc\n", "line 2: delist"),
        ("symbol,market,start,end,delist_value\nA,m,2020-01-01,,5\n", "line 2: "),
        ("symbol,market,start\nA,m\n", "line 2: expected 3 columns"),
        ("symbol,start\nA,2020-01-01\n", "header"),
    ],
)
def test_listing_loader_rejects(text, needle):
    with pytest.raises(ValueError, match=needle):
        load_listings_csv(io.StringIO(text))


def test_membership_loader_rejects():
    with pytest.raises(ValueError, match="line 3: end must be YYYY-MM-DD"):
        load_memberships_csv(
            io.StringIO("index,symbol,start,end\nX,A,2020-01-01,\nX,B,2020-01-01,soon\n")
        )
    with pytest.raises(ValueError, match="header"):
        load_memberships_csv(io.StringIO("symbol,index,start\n"))


# ------------------------------------------------------------------ fundamentals store


def rec(period, value, avail, revision="", symbol="AAA", field="eps"):
    return FundamentalRecord(symbol, field, period, Decimal(str(value)), avail, revision)


def test_asof_nothing_before_announcement_even_after_period_end():
    q1 = rec(date(2024, 3, 31), 1.5, utc(2024, 4, 20, 9))
    store = FundamentalStore([q1])
    assert store.asof("AAA", "eps", utc(2024, 4, 19)) is None  # period ended; not announced
    assert store.asof("AAA", "eps", utc(2024, 4, 20, 8)) is None
    assert store.asof("AAA", "eps", utc(2024, 4, 20, 9)) == q1
    assert store.asof("AAA", "eps", utc(2025, 1, 1)) == q1
    assert store.asof("ZZZ", "eps", utc(2025, 1, 1)) is None


def test_restatement_visible_only_from_its_available_at():
    first = rec(date(2024, 3, 31), 1.5, utc(2024, 4, 20), "orig")
    restated = rec(date(2024, 3, 31), 1.1, utc(2024, 8, 1), "r1")
    store = FundamentalStore([restated, first])
    assert store.asof("AAA", "eps", utc(2024, 7, 31)).value == Decimal("1.5")
    assert store.asof("AAA", "eps", utc(2024, 8, 1)).value == Decimal("1.1")
    assert [r.revision for r in store.history("AAA", "eps")] == ["orig", "r1"]


def test_late_restatement_does_not_displace_newer_period():
    q1 = rec(date(2024, 3, 31), 1.0, utc(2024, 4, 20))
    q2 = rec(date(2024, 6, 30), 2.0, utc(2024, 7, 20))
    q1r = rec(date(2024, 3, 31), 9.0, utc(2024, 9, 1), "r")
    store = FundamentalStore([q1, q2, q1r])
    assert store.asof("AAA", "eps", utc(2024, 10, 1)).value == Decimal("2.0")
    assert store.asof("AAA", "eps", utc(2024, 5, 1)).value == Decimal("1.0")


def test_store_validation():
    a = rec(date(2024, 3, 31), 1, utc(2024, 4, 1), "x")
    with pytest.raises(ValueError, match="duplicate revision"):
        FundamentalStore([a, rec(date(2024, 3, 31), 2, utc(2024, 5, 1), "x")])
    with pytest.raises(ValueError, match="share available_at"):
        FundamentalStore([a, rec(date(2024, 3, 31), 2, utc(2024, 4, 1), "y")])
    with pytest.raises(ValueError, match="timezone-aware"):
        rec(date(2024, 3, 31), 1, datetime(2024, 4, 1))
    with pytest.raises(ValueError, match="finite"):
        FundamentalRecord("A", "eps", date(2024, 3, 31), Decimal("NaN"), utc(2024, 4, 1))
    with pytest.raises(ValueError, match="timezone-aware"):
        FundamentalStore([a]).asof("AAA", "eps", datetime(2024, 5, 1))


CSV = """symbol,field,period,value,available_at,revision
AAA,eps,2024-03-31,1.50,2024-04-20T09:00:00+07:00,orig
AAA,eps,2024-03-31,1.10,2024-08-01T00:00:00Z,r1
"""


def test_fundamentals_csv_roundtrip_and_errors():
    store = load_fundamentals_csv(io.StringIO(CSV))
    assert len(store) == 2 and store.fields == ("eps",)
    # 09:00+07:00 == 02:00Z
    assert store.asof("AAA", "eps", utc(2024, 4, 20, 1)) is None
    assert store.asof("AAA", "eps", utc(2024, 4, 20, 2)).value == Decimal("1.50")
    no_rev = load_fundamentals_csv(
        io.StringIO(
            "symbol,field,period,value,available_at\nA,f,2024-03-31,2,2024-04-01T00:00:00Z\n"
        )
    )
    assert no_rev.history("A", "f")[0].revision == ""
    head = "symbol,field,period,value,available_at\n"
    bad = {
        "line 2: period must be": "A,f,31/03/2024,2,2024-04-01T00:00:00Z\n",
        "line 2: value must be": "A,f,2024-03-31,two,2024-04-01T00:00:00Z\n",
        "line 2: available_at must be": "A,f,2024-03-31,2,2024-04-01T00:00:00\n",
        "line 2: expected 5 columns": "A,f,2024-03-31,2\n",
    }
    for needle, row in bad.items():
        with pytest.raises(ValueError, match=needle):
            load_fundamentals_csv(io.StringIO(head + row))
    with pytest.raises(ValueError, match="header"):
        load_fundamentals_csv(io.StringIO("symbol,field,value\n"))


def test_audit_flags_lookahead_row():
    store = FundamentalStore([rec(date(2024, 3, 31), 1.5, utc(2024, 4, 20))])
    rows = [
        ("AAA", utc(2024, 4, 21), "eps", 1.5, utc(2024, 4, 20)),  # fine
        ("AAA", utc(2024, 4, 10), "eps", 1.5, utc(2024, 4, 20)),  # used 10 days early
        {
            "symbol": "AAA",
            "ts": utc(2024, 4, 21),
            "field": "eps",
            "value": 7.0,
            "available_at": utc(2024, 4, 19),
        },
    ]
    flagged = audit_lookahead(rows)
    assert [(v.row, v.kind, v.lead) for v in flagged] == [(1, "lookahead", timedelta(days=10))]
    with_store = audit_lookahead(rows, store=store)
    assert [(v.row, v.kind) for v in with_store] == [(1, "lookahead"), (2, "unsourced")]
    assert audit_lookahead([]) == []


def test_audit_flags_superseded_value():
    # EPS Q1 2024 announced 1.50, restated to 1.10, then 1.30 (the review's case 4)
    q1 = date(2024, 3, 31)
    store = FundamentalStore(
        [
            rec(q1, 1.50, utc(2024, 5, 1), "orig"),
            rec(q1, 1.10, utc(2024, 8, 2), "r1"),
            rec(q1, 1.30, utc(2025, 3, 16), "r2"),
            rec(date(2024, 6, 30), 0.90, utc(2024, 8, 2), "orig"),
            rec(q1, 2.0, utc(2024, 5, 1), "orig", symbol="BBB"),
            rec(q1, 2.0, utc(2024, 8, 2), "r1", symbol="BBB"),  # restated, value unchanged
        ]
    )
    rows = [
        ("AAA", utc(2024, 7, 1), "eps", 1.50, utc(2024, 5, 1)),  # still the newest Q1 number
        ("AAA", utc(2024, 9, 1), "eps", 1.50, utc(2024, 5, 1)),  # withdrawn on 2024-08-02
        ("AAA", utc(2024, 9, 1), "eps", 1.10, utc(2024, 8, 2), q1),  # the restated number
        ("AAA", utc(2025, 4, 1), "eps", 1.10, utc(2024, 8, 2)),  # withdrawn on 2025-03-16
        ("BBB", utc(2024, 9, 1), "eps", 2.0, utc(2024, 5, 1)),  # the number did not change
    ]
    flagged = audit_lookahead(rows, store=store)
    assert [(v.row, v.kind, v.period) for v in flagged] == [
        (1, "superseded", q1),
        (3, "superseded", q1),
    ]
    assert "restated to 1.1 (revision 'r1'" in flagged[0].detail
    assert "restated to 1.3 (revision 'r2'" in str(flagged[1])
    assert flagged[0].lead == timedelta(0)
    assert audit_lookahead(rows) == []  # without the store only look-ahead is visible


def test_audit_unsourced_checks_period():
    q1, q2 = date(2024, 3, 31), date(2024, 6, 30)
    filing = utc(2024, 7, 20)  # one filing reports both quarters
    store = FundamentalStore([rec(q1, 1.5, filing), rec(q2, 2.0, filing)])
    at = utc(2024, 8, 1)
    as_q2 = {"symbol": "AAA", "ts": at, "field": "eps", "value": 1.5, "available_at": filing}
    rows = [
        ("AAA", at, "eps", 1.5, filing, q1),
        {**as_q2, "period": q2},  # the Q1 number passed off as Q2
        ("AAA", at, "eps", 1.5, filing),  # no period named: the value and instant exist
    ]
    flagged = audit_lookahead(rows, store=store)
    assert [(v.row, v.kind, v.period) for v in flagged] == [(1, "unsourced", q2)]
    with pytest.raises(ValueError, match="period must be a date"):
        audit_lookahead([("AAA", at, "eps", 1.5, filing, "2024-03-31")], store=store)


def test_revision_order_refuses_a_restatement_announced_first():
    q1 = date(2024, 3, 31)
    swapped = [rec(q1, 1.10, utc(2024, 5, 1), "r1"), rec(q1, 1.50, utc(2024, 8, 2), "orig")]
    assert FundamentalStore(swapped).asof("AAA", "eps", utc(2024, 9, 1)).revision == "orig"
    order = ("orig", "r1", "r2")
    with pytest.raises(ValueError, match=r"revision 'orig' announced .*, after 'r1'"):
        FundamentalStore(swapped, revision_order=order)
    ordered = [rec(q1, 1.50, utc(2024, 5, 1), "orig"), rec(q1, 1.30, utc(2025, 3, 16), "r2")]
    assert len(FundamentalStore(ordered, revision_order=order)) == 2  # a skipped label is fine
    with pytest.raises(ValueError, match="'restated' is not in revision_order"):
        FundamentalStore([rec(q1, 1.3, utc(2025, 3, 16), "restated")], revision_order=order)
    with pytest.raises(ValueError, match="fundamentals csv: .*contradicts revision_order"):
        load_fundamentals_csv(io.StringIO(CSV), revision_order=("r1", "orig"))
    assert len(load_fundamentals_csv(io.StringIO(CSV), revision_order=("orig", "r1"))) == 2
    with pytest.raises(ValueError, match="twice"):
        FundamentalStore([], revision_order=("orig", "orig"))
    with pytest.raises(ValueError, match="sequence of revision labels"):
        FundamentalStore([], revision_order="orig")


def test_join_never_leaks_random_lags():
    rng = random.Random(2024)
    for _ in range(25):
        records = []
        for q in range(8):
            period = date(2023, 3, 31) + timedelta(days=91 * q)
            avail = datetime.combine(period, datetime.min.time(), UTC) + timedelta(
                days=rng.randint(1, 120), hours=rng.randint(0, 23)
            )
            records.append(rec(period, q + 1, avail, "orig"))
            if rng.random() < 0.5:  # a restatement later still
                later = avail + timedelta(days=rng.randint(1, 200), minutes=rng.randint(1, 50))
                records.append(rec(period, 100 + q, later, "r1"))
        store = FundamentalStore(records)
        times = [START + timedelta(days=d, hours=rng.randint(0, 23)) for d in range(0, 900, 7)]
        got = store.asof_many("AAA", "eps", times)
        assert got == [store.asof("AAA", "eps", t) for t in times]
        for t, r in zip(times, got, strict=True):
            visible = [x for x in records if x.available_at <= t]
            if not visible:
                assert r is None
                continue
            assert r.available_at <= t
            newest = max(x.period for x in visible)
            assert r.period == newest
            same = [x for x in visible if x.period == newest]
            assert r == max(same, key=lambda x: x.available_at)
        rows = [
            ("AAA", t, "eps", float(r.value), r.available_at)
            for t, r in zip(times, got, strict=True)
            if r
        ]
        assert audit_lookahead(rows, store=store) == []


# ------------------------------------------------------------------ feature panel


@pytest.fixture(scope="module")
def data():
    _, bars = synthetic_universe(("AAA", "BBB", "CCC"), start=START, periods=60, seed=5)
    return MarketData.from_bars(bars)


@pytest.fixture(scope="module")
def universe():
    return universe_from_csv(io.StringIO(LISTINGS), io.StringIO(MEMBERS))


def days(panel, symbol):
    return {t.date() for s, t in zip(panel["symbol"], panel["ts"], strict=True) if s == symbol}


def test_panel_universe_excludes_delisted_symbol_after_delisting(data, universe):
    full = compute_features(data, ["rsi:5"], horizons=(1,))
    panel = compute_features(data, ["rsi:5"], horizons=(1,), universe=universe)
    bbb = days(panel, "BBB")
    assert date(2024, 1, 31) in bbb and date(2024, 2, 1) not in bbb
    assert max(days(full, "BBB")) > date(2024, 2, 1)  # history itself is not dropped
    assert max(days(panel, "AAA")) == max(days(full, "AAA"))
    # features come from full history: values equal the unrestricted panel where both exist
    full_rows = {
        (s, t): v for s, t, v in zip(full["symbol"], full["ts"], full["rsi_5"], strict=True)
    }
    for s, t, v in zip(panel["symbol"], panel["ts"], panel["rsi_5"], strict=True):
        assert full_rows[(s, t)] == v


def test_panel_index_uses_that_dates_members(data, universe):
    panel = compute_features(data, ["rsi:5"], horizons=(1,), universe=universe, index="VN30")
    assert max(days(panel, "BBB")) == date(2024, 1, 14)
    assert min(days(panel, "CCC")) == date(2024, 1, 10)
    assert min(days(panel, "AAA")) == date(2024, 1, 1)
    day = date(2024, 1, 12)
    on_day = {s for s, t in zip(panel["symbol"], panel["ts"], strict=True) if t.date() == day}
    assert on_day == set(universe.members("VN30", day))
    with pytest.raises(ValueError, match="unknown index"):
        compute_features(data, ["rsi:5"], universe=universe, index="NOPE")
    with pytest.raises(ValueError, match="needs a universe"):
        compute_features(data, ["rsi:5"], index="VN30")


def test_panel_rejects_unknown_symbols(data):
    partial = Universe([Listing("AAA", "vn.hose", date(2020, 1, 1))])
    with pytest.raises(ValueError, match="unknown to the universe: BBB, CCC"):
        compute_features(data, ["rsi:5"], universe=partial)


def test_cross_section_ops_only_see_members(data, universe):
    panel = compute_features(data, ["rsi:5"], horizons=(1,))
    ranked = cross_sectional_rank(panel, "rsi_5", universe=universe, index="VN30")
    day = date(2024, 1, 20)
    rows = [
        (s, r)
        for s, t, r in zip(ranked["symbol"], ranked["ts"], ranked["rsi_5_rank"], strict=True)
        if t.date() == day
    ]
    assert {s for s, _ in rows} == {"AAA", "CCC"}
    assert sorted(r for _, r in rows) == [0.5, 1.0]
    wins = winsorize(panel, "rsi_5", 0.0, 1.0, universe=universe)
    assert "BBB" not in {
        s for s, t in zip(wins["symbol"], wins["ts"], strict=True) if t.date() >= date(2024, 2, 1)
    }
    assert len(restrict_to_universe(panel, None)) == len(panel)
    pit = factor_report(panel, "rsi_5", horizons=(1,), quantiles=2, universe=universe)
    assert pit.summary["factor"] == "rsi_5"


def test_factor_report_universe_changes_counts(data, universe):
    panel = compute_features(data, ["rsi:5"], horizons=(1,))
    all_names = factor_report(panel, "rsi_5", horizons=(1,), quantiles=3)
    pit = factor_report(panel, "rsi_5", horizons=(1,), quantiles=3, universe=universe)
    count = lambda rep: sum(rep.quantile_returns["count"])  # noqa: E731
    assert count(pit) < count(all_names)


def test_panel_fundamentals_join_is_point_in_time(data):
    ann = utc(2024, 1, 20, 12)
    store = FundamentalStore(
        [
            rec(date(2023, 12, 31), 1.5, ann, "orig", symbol="AAA"),
            rec(date(2023, 12, 31), 1.1, utc(2024, 2, 10), "r1", symbol="AAA"),
        ]
    )
    panel = compute_features(
        data, ["rsi:5"], horizons=(1,), fundamentals=store, fundamental_fields=["eps"]
    )
    assert "eps" in panel.columns
    for s, t, v in zip(panel["symbol"], panel["ts"], panel["eps"], strict=True):
        if s != "AAA":
            assert v is None
        elif t < ann:
            assert v is None
        elif t < utc(2024, 2, 10):
            assert v == 1.5
        else:
            assert v == 1.1
    with pytest.raises(ValueError, match="together"):
        compute_features(data, ["rsi:5"], fundamentals=store)
    with pytest.raises(ValueError, match="unique"):
        compute_features(data, ["rsi:5"], fundamentals=store, fundamental_fields=["rsi_5"])
    dropped = compute_features(
        data, ["rsi:5"], horizons=(1,), fundamentals=store, fundamental_fields=["eps"], dropna=True
    )
    assert set(dropped["symbol"]) == {"AAA"}


def test_panel_join_property_random_lags(data):
    rng = random.Random(7)
    for _ in range(10):
        records = [
            rec(
                date(2023, 12, 31) + timedelta(days=30 * q),
                q + 1,
                START + timedelta(days=rng.randint(-20, 70), hours=rng.randint(0, 23)),
                f"v{q}",
            )
            for q in range(4)
        ]
        store = FundamentalStore(records)
        panel = compute_features(
            data, ["rsi:5"], horizons=(1,), fundamentals=store, fundamental_fields=["eps"]
        )
        rows = []
        for s, t, v in zip(panel["symbol"], panel["ts"], panel["eps"], strict=True):
            if s != "AAA":
                continue
            if v is None:
                assert not [r for r in records if r.available_at <= t]
                continue
            source = next(r for r in records if float(r.value) == v)
            rows.append((s, t, "eps", v, source.available_at))
        assert audit_lookahead(rows) == []
