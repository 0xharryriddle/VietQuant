"""VAS identities and point-in-time ratios."""

from __future__ import annotations

import io
from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest

from vietquant.data import vas
from vietquant.data.fundamentals import FundamentalRecord, FundamentalStore, load_fundamentals_csv
from vietquant.features import fundamental_ratios as fr

D = Decimal
TZ = ZoneInfo("Asia/Ho_Chi_Minh")
QUARTERS = [
    date(2025, 3, 31),
    date(2025, 6, 30),
    date(2025, 9, 30),
    date(2025, 12, 31),
    date(2026, 3, 31),
    date(2026, 6, 30),
]
NI = [D(10), D(12), D(14), D(16), D(18), D(20)]  # parent net income per quarter
REV = [D(100), D(110), D(120), D(130), D(140), D(150)]
GP = [D(30), D(33), D(36), D(39), D(42), D(45)]
EQ = [D(200), D(210), D(220), D(230), D(240), D(250)]
TA = [D(400), D(420), D(440), D(460), D(480), D(500)]


def store(extra=()):
    rows = []
    for q, ni, rev, gp, eq, ta in zip(QUARTERS, NI, REV, GP, EQ, TA, strict=False):
        rows += [
            ("AAA", "IS_NET_INCOME_PARENT", q, ni),
            ("AAA", "IS_NET_INCOME", q, ni),
            ("AAA", "IS_NET_REVENUE", q, rev),
            ("AAA", "IS_GROSS_PROFIT", q, gp),
            ("AAA", "BS_EQUITY", q, eq),
            ("AAA", "BS_TOTAL_ASSETS", q, ta),
            ("AAA", "BS_LIABILITIES", q, ta - eq),
        ]
    return FundamentalStore([*fr.build_records(rows), *extra])


def avail(q):
    return fr.statement_available_at(q)


def test_default_availability_is_the_legal_deadline():
    assert avail(date(2026, 3, 31)) == datetime(2026, 4, 20, 23, 59, 59, tzinfo=TZ)
    assert fr.statement_available_at(date(2026, 3, 31), parent=True).date() == date(2026, 4, 30)
    assert fr.statement_available_at(date(2025, 6, 30), "reviewed").date() == date(2025, 8, 14)
    assert fr.statement_available_at(date(2025, 12, 31), "annual_audited").date() == date(
        2026, 3, 31
    )
    lags = fr.FilingLags(quarterly=10)
    assert fr.statement_available_at(date(2026, 3, 31), lags=lags).date() == date(2026, 4, 10)
    with pytest.raises(ValueError):
        fr.statement_available_at(date(2026, 3, 31), "weekly")
    with pytest.raises(ValueError):
        fr.FilingLags(quarterly=-1)


def test_deadline_dated_records_are_marked_estimated():
    (built,) = fr.build_records([("AAA", "EPS", date(2024, 3, 31), D("1.3"))])
    # Circular 96/2020 art. 14: a quarterly statement is due 20 days after the quarter
    assert built.available_at == datetime(2024, 4, 20, 23, 59, 59, tzinfo=TZ)
    assert built.pit == "estimated"
    announced = FundamentalRecord("AAA", "EPS", date(2024, 3, 31), D("1.3"), built.available_at)
    assert announced.pit == "vintage"
    with pytest.raises(ValueError, match="pit must be one of"):
        FundamentalRecord("AAA", "EPS", date(2024, 3, 31), D(1), built.available_at, pit="guess")
    text = (
        "symbol,field,period,value,available_at,revision,pit\n"
        "AAA,EPS,2024-03-31,1.3,2024-04-20T23:59:59+07:00,,estimated\n"
        "AAA,EPS,2024-06-30,1.4,2024-07-18T09:00:00+07:00,,\n"
    )
    loaded = load_fundamentals_csv(io.StringIO(text)).history("AAA", "EPS")
    assert [r.pit for r in loaded] == ["estimated", "vintage"]


def test_nothing_is_visible_before_available_at():
    s = store()
    first = avail(QUARTERS[0])
    assert s.asof("AAA", "IS_NET_INCOME", first - timedelta(seconds=1)) is None
    for fn in (fr.roe, fr.roa, fr.gross_margin, fr.net_margin):
        assert fn(s, "AAA", first + timedelta(days=1)) is None  # not enough history yet
    # balance-sheet ratios need only the first filing, and are visible exactly from it
    assert fr.leverage(s, "AAA", first - timedelta(seconds=1)) is None
    assert fr.leverage(s, "AAA", first) == TA[0] / EQ[0]
    # the 4th quarter statement is the first to complete a TTM
    t4 = avail(QUARTERS[3])
    assert fr.ttm(s, "AAA", "IS_NET_INCOME", t4 - timedelta(seconds=1)) is None
    assert fr.ttm(s, "AAA", "IS_NET_INCOME", t4) == D(10 + 12 + 14 + 16)
    assert fr.latest_period(s, "AAA", "IS_NET_INCOME", t4) == QUARTERS[3]


def test_ttm_is_the_four_quarter_sum_and_needs_consecutive_quarters():
    s = store()
    at = avail(QUARTERS[5]) + timedelta(days=1)
    assert fr.ttm(s, "AAA", "IS_NET_INCOME", at) == sum(NI[2:])
    assert fr.ttm(s, "AAA", "IS_NET_INCOME", at, period=QUARTERS[4]) == sum(NI[1:5])
    gap = FundamentalStore(
        fr.build_records(
            [
                ("X", "IS_NET_INCOME", q, D(1))
                for q in (QUARTERS[0], QUARTERS[1], QUARTERS[3], QUARTERS[4])
            ]
        )
    )
    assert fr.ttm(gap, "X", "IS_NET_INCOME", avail(QUARTERS[4]) + timedelta(days=1)) is None


def test_ratio_closed_forms():
    s = store()
    at = avail(QUARTERS[5]) + timedelta(days=1)
    ttm_ni, ttm_rev = sum(NI[2:]), sum(REV[2:])
    assert fr.roe(s, "AAA", at, average=False) == ttm_ni / EQ[5]
    assert fr.roe(s, "AAA", at) == ttm_ni / ((EQ[5] + EQ[1]) / 2)  # average with 4 quarters earlier
    assert fr.roa(s, "AAA", at) == ttm_ni / ((TA[5] + TA[1]) / 2)
    assert fr.gross_margin(s, "AAA", at) == sum(GP[2:]) / ttm_rev
    assert fr.net_margin(s, "AAA", at) == ttm_ni / ttm_rev
    assert fr.debt_to_equity(s, "AAA", at) == (TA[5] - EQ[5]) / EQ[5]
    assert fr.leverage(s, "AAA", at) == TA[5] / EQ[5]
    snap = fr.fundamentals_snapshot(s, "AAA", at, price=50, shares=10)
    assert snap["roe"] == fr.roe(s, "AAA", at) and "pe" in snap and "pb" in snap
    assert fr.ratio_series(s, "AAA", [avail(QUARTERS[0]), at], "net_margin") == [
        None,
        ttm_ni / ttm_rev,
    ]
    assert fr.roe(s, "ZZZ", at) is None
    with pytest.raises(ValueError):
        fr.ratio_series(s, "AAA", [at], "bogus")


def test_valuation_identities():
    s = store()
    at = avail(QUARTERS[5]) + timedelta(days=1)
    price, shares = D("25.5"), D(1000)
    ttm_ni = sum(NI[2:])
    pe = fr.pe(s, "AAA", at, price=price, shares=shares)
    pb = fr.pb(s, "AAA", at, price=price, shares=shares)
    assert pe == price * shares / ttm_ni and pb == price * shares / EQ[5]
    roe = fr.roe(s, "AAA", at, average=False)
    assert abs(pe - pb / roe) < D("1e-20")  # P/E = P/B / ROE
    assert fr.eps_ttm(s, "AAA", at, shares=shares) == ttm_ni / shares
    loss = FundamentalStore(
        fr.build_records([("L", "IS_NET_INCOME_PARENT", q, D(-1)) for q in QUARTERS[:4]])
    )
    assert fr.pe(loss, "L", avail(QUARTERS[3]) + timedelta(days=1), price=1, shares=1) is None


def test_restatement_counts_only_from_its_announcement():
    restated = FundamentalRecord(
        "AAA", "IS_NET_INCOME", QUARTERS[5], D(100), datetime(2026, 12, 1, 9, tzinfo=TZ), "r1"
    )
    s = store([restated])
    orig_at = avail(QUARTERS[5]) + timedelta(days=1)
    assert fr.ttm(s, "AAA", "IS_NET_INCOME", orig_at) == sum(NI[2:])
    assert fr.ttm(s, "AAA", "IS_NET_INCOME", datetime(2026, 12, 1, 9, tzinfo=TZ)) == sum(
        NI[2:5]
    ) + D(100)
    with pytest.raises(ValueError):
        fr.ttm(s, "AAA", "IS_NET_INCOME", datetime(2026, 12, 1))  # naive time


def test_ytd_to_quarterly():
    ytd = {
        date(2025, 3, 31): D(10),
        date(2025, 6, 30): D(22),
        date(2025, 12, 31): D(60),
        date(2026, 3, 31): D(7),
    }
    assert fr.ytd_to_quarterly(ytd) == {
        date(2025, 3, 31): D(10),
        date(2025, 6, 30): D(12),
        date(2026, 3, 31): D(7),
    }
    with pytest.raises(ValueError):
        fr.ytd_to_quarterly({date(2025, 4, 15): D(1)})


def dn_statement():
    return {
        "IS_REVENUE": D(1050),
        "IS_DEDUCTIONS": D(50),
        "IS_NET_REVENUE": D(1000),
        "IS_COGS": D(700),
        "IS_GROSS_PROFIT": D(300),
        "IS_FINANCIAL_INCOME": D(20),
        "IS_FINANCIAL_EXPENSE": D(30),
        "IS_SELLING_EXPENSE": D(60),
        "IS_ADMIN_EXPENSE": D(80),
        "IS_OPERATING_PROFIT": D(150),
        "IS_OTHER_INCOME": D(15),
        "IS_OTHER_EXPENSE": D(5),
        "IS_OTHER_PROFIT": D(10),
        "IS_PROFIT_BEFORE_TAX": D(160),
        "IS_CURRENT_TAX": D(30),
        "IS_DEFERRED_TAX": D(2),
        "IS_NET_INCOME": D(128),
        "IS_NET_INCOME_PARENT": D(100),
        "IS_NET_INCOME_MINORITY": D(28),
        "BS_CURRENT_ASSETS": D(600),
        "BS_NONCURRENT_ASSETS": D(400),
        "BS_TOTAL_ASSETS": D(1000),
        "BS_CURRENT_LIABILITIES": D(300),
        "BS_NONCURRENT_LIABILITIES": D(100),
        "BS_LIABILITIES": D(400),
        "BS_EQUITY": D(600),
        "BS_TOTAL_RESOURCES": D(1000),
        "CF_OPERATING": D(50),
        "CF_INVESTING": D(-30),
        "CF_FINANCING": D(-5),
        "CF_NET_CHANGE": D(15),
    }


def test_identities_hold_on_a_consistent_dn_statement_and_flag_breaks():
    st = dn_statement()
    rep = vas.check_identities(st, "DN")
    assert rep.ok and len(rep.checked) == len(vas.identities("DN")) and not rep.skipped
    st["IS_NET_INCOME"] = D(130)
    bad = vas.check_identities(st, "DN")
    assert {v.name for v in bad.violations} == {
        "PAT = PBT - current tax - deferred tax",
        "PAT = parent + minority",
    }
    assert bad.violations[0].difference == D(2) or bad.violations[1].difference == D(2)
    assert vas.check_identities(st, "DN", tolerance=2).ok


def test_partial_statements_skip_and_unknown_ids_raise():
    rep = vas.check_identities(
        {"BS_TOTAL_ASSETS": D(10), "BS_LIABILITIES": D(4), "BS_EQUITY": D(6)}, "DN"
    )
    assert rep.ok and rep.checked == ("assets = liabilities + equity",) and rep.skipped
    with pytest.raises(KeyError):
        vas.check_identities({"BS_TYPO": D(1)}, "DN")
    with pytest.raises(ValueError):
        vas.check_identities({"BS_EQUITY": 1}, "DN")  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        vas.items("XX")


def test_bank_identities_and_taxonomy_lookups():
    bank = {
        "IS_INTEREST_INCOME": D(900),
        "IS_INTEREST_EXPENSE": D(500),
        "IS_NET_INTEREST_INCOME": D(400),
        "BS_TOTAL_ASSETS": D(100),
        "BS_LIABILITIES": D(91),
        "BS_EQUITY": D(9),
    }
    assert vas.check_identities(bank, "TCTD").ok
    bank["IS_NET_INTEREST_INCOME"] = D(399)
    assert not vas.check_identities(bank, "TCTD").ok
    assert (
        vas.by_code("DN", "270").id == "BS_TOTAL_ASSETS"
        and vas.by_code("DN", "60").id == "IS_NET_INCOME"
    )
    assert vas.item("TCTD", "BS_CUSTOMER_LOANS").code is None
    assert vas.is_flow("DN", "IS_COGS") and not vas.is_flow("DN", "BS_EQUITY")
    assert {i.id for i in vas.items("CTCK")} >= {"IS_NET_INCOME", "BS_EQUITY"}
