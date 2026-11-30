"""Tests for vietquant.fund.terms (oracles C1-C5 hand-verified; see FundResearch section 3)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal as D

import pytest

from vietquant.fund.terms import (
    LockupTerms,
    PassThroughExpenses,
    apply_fund_gate,
    cutoff_date,
    dealing_dates,
    designate_side_pocket,
    earliest_dealing_date,
    holdback,
    investor_gate,
    lockup_redemption,
    notice_ok,
    pass_through_economics,
)

M = D(1_000_000)


# ---- oracles


def test_c1_soft_lockup_fee():
    r = lockup_redemption(D(1_000_000), 3, LockupTerms(0, 12, D("0.03"), False))
    assert (r.paid, r.fee, r.allowed) == (D(970_000), D(30_000), True)


def test_c2_fund_gate_pro_rata():
    # total 250m, cap = 10% * 1000m = 100m -> ratio 0.4; X 50m -> 20m, 30m carried
    req = {"X": 50 * M, "Y": 100 * M, "Z": 100 * M}
    g = apply_fund_gate(req, 1000 * M, D("0.1"))
    assert g.fill_ratio == D("0.4")
    assert g.filled["X"] == 20 * M
    assert g.carried["X"] == 30 * M
    assert sum(g.filled.values()) == 100 * M


def test_c3_investor_gate():
    assert investor_gate(10 * M, 4 * M, D("0.25")) == D("2500000")
    assert investor_gate(10 * M, 1 * M, D("0.25")) == 1 * M


def test_c4_side_pocket_pro_rata():
    holdings = {"A": D(1), "B": D(99)}  # A holds 1%
    sp = designate_side_pocket(holdings, D(50_000_000))
    assert sp.share_of("A") == D("0.01")
    assert sp.distribute()["A"] == D(500_000)
    assert sp.share_of("LATE") == 0
    assert "LATE" not in sp.distribute()


def test_c5_pass_through():
    navs = {"I1": 6_000 * M, "I2": 4_000 * M}  # AUM 10bn
    exp = PassThroughExpenses({"pm_comp": 400 * M, "data_tech": 200 * M})
    r = pass_through_economics(navs, 1_500 * M, exp, D("0.2"))
    assert sum(r.performance_fee.values()) == 180 * M
    assert sum(r.net_pnl.values()) == 720 * M
    assert r.investor_net_return == D("0.072")
    assert r.fund_gross_return == D("0.15")
    for k in navs:
        assert r.gross_pnl[k] - r.expenses[k] - r.performance_fee[k] == r.net_pnl[k]


# ---- gates


def test_gate_no_binding():
    g = apply_fund_gate({"A": D(10)}, D(1000), D("0.1"))
    assert g.filled == {"A": D(10)} and g.carried == {} and g.fill_ratio == 1


def test_gate_three_period_drain():
    nav = D(1000)
    carried: dict[str, D] = {}
    req = {"A": D(150), "B": D(150), "C": D(100)}
    paid_total = D(0)
    for day in range(3):
        g = apply_fund_gate(req if day == 0 else {}, nav, D("0.1"), carried)
        assert sum(g.filled.values()) <= nav * D("0.1")
        assert abs(sum(g.filled.values()) - nav * D("0.1")) < D("1e-6")  # cap binds each day
        assert g.filled["A"] == g.filled["B"]
        paid_total += sum(g.filled.values())
        carried = g.carried
        nav -= sum(g.filled.values())
    # caps: 100 + 90 + 81 = 271 paid; 129 still carried
    assert abs(paid_total - D(271)) < D("1e-6")
    assert abs(sum(carried.values()) - D(129)) < D("1e-6")
    # conservation per investor
    assert abs(carried["C"] - (D(100) - D(100) * D(271) / D(400))) < D("1e-6")


def test_gate_carried_first():
    g = apply_fund_gate({"B": D(100)}, D(1000), D("0.1"), {"A": D(50)}, "carried_first")
    assert g.filled == {"A": D(50), "B": D(50)}
    assert g.carried == {"B": D(50)}
    p = apply_fund_gate({"B": D(100)}, D(1000), D("0.1"), {"A": D(50)}, "pro_rata")
    assert p.filled["A"] == D("33.33333333")


def test_gate_carried_pooled_with_new_same_investor():
    g = apply_fund_gate({"A": D(100)}, D(1000), D("0.1"), {"A": D(100)})
    assert g.filled["A"] == D(100) and g.carried["A"] == D(100)


# ---- lock-ups


def test_lockup_hard_soft_free():
    t = LockupTerms(6, 6, D("0.05"))
    assert lockup_redemption(D(100), 5, t) == lockup_redemption(D(100), 0, t)
    assert not lockup_redemption(D(100), 5, t).allowed
    assert lockup_redemption(D(100), 5, t).paid == 0
    s = lockup_redemption(D(100), 6, t)
    assert (s.paid, s.fee) == (D(95), D(5))
    assert lockup_redemption(D(100), 12, t).fee == 0
    assert lockup_redemption(D(100), 30, t).paid == D(100)  # initial lock elapsed


def test_lockup_rolling():
    t = LockupTerms(6, 6, D("0.05"), rolling=True)
    assert lockup_redemption(D(100), 12, t).fee == 0  # anniversary
    assert not lockup_redemption(D(100), 14, t).allowed  # 2 months into new lock
    assert lockup_redemption(D(100), 19, t).fee == D(5)  # soft part of second cycle
    assert lockup_redemption(D(100), 24, t).fee == 0


def test_lockup_fee_base():
    t = LockupTerms(0, 12, D("0.02"))
    after = lockup_redemption(D(1000), 1, t, D(100), "after_credit")
    before = lockup_redemption(D(1000), 1, t, D(100), "before_credit")
    assert after.fee == D(22) and after.paid == D(1078)
    assert before.fee == D(20) and before.paid == D(1080)
    assert after.paid + after.fee == before.paid + before.fee == D(1100)


# ---- calendar, holdback


def test_notice_and_calendar():
    assert notice_ok(date(2025, 1, 1), date(2025, 1, 31), 30)
    assert not notice_ok(date(2025, 1, 2), date(2025, 1, 31), 30)
    assert cutoff_date(date(2025, 3, 31), 45) == date(2025, 2, 14)
    q = dealing_dates(date(2025, 1, 1), date(2025, 12, 31), "quarterly")
    assert q == [date(2025, 3, 31), date(2025, 6, 30), date(2025, 9, 30), date(2025, 12, 31)]
    m = dealing_dates(date(2025, 5, 1), date(2025, 6, 30), "monthly")
    assert m == [date(2025, 5, 30), date(2025, 6, 30)]  # 31 May 2025 is a Saturday
    h = frozenset({date(2025, 5, 30)})
    assert dealing_dates(date(2025, 5, 1), date(2025, 5, 31), "monthly", holidays=h) == [
        date(2025, 5, 29)
    ]
    assert dealing_dates(date(2025, 5, 1), date(2025, 5, 31), "monthly", "last_calendar_day") == [
        date(2025, 5, 31)
    ]
    assert earliest_dealing_date(date(2025, 3, 5), 30, "quarterly") == date(2025, 6, 30)
    assert earliest_dealing_date(date(2025, 3, 1), 30, "quarterly") == date(2025, 3, 31)


def test_holdback():
    paid, held = holdback(D(1000), D("0.05"))
    assert (paid, held) == (D(950), D(50))
    assert holdback(D(1000), D(0)) == (D(1000), D(0))


# ---- side pocket fairness


def test_side_pocket_fairness_no_value_transfer():
    old_shares = {"A": D(300), "B": D(700)}
    pre_value = {"A": D(300), "B": D(700)}  # NAV 1000 per 1000 shares, before designation
    sp = designate_side_pocket(old_shares, D(100))
    main_nav = D(1000) - D(100)
    price = main_nav / D(1000)  # ex-pocket price per share
    # designation itself moves no value
    for k in old_shares:
        assert old_shares[k] * price + sp.distribute()[k] == pre_value[k]
    # later subscriber L pays 900 at the ex-pocket price: gets 1000 shares, no pocket claim
    l_shares = D(900) / price
    assert l_shares == D(1000)
    assert sp.share_of("L") == 0
    price_after = (main_nav + D(900)) / (D(1000) + l_shares)
    assert price_after == price  # entry price excludes the pocket: no dilution of old holders
    for mark in (D(0), D(50), D(100), D(160)):
        claims = sp.with_mark(mark).distribute()
        assert "L" not in claims
        # old holders: main shares plus pocket share; same as with no subscription at all
        for k in old_shares:
            assert old_shares[k] * price_after + claims[k] == old_shares[k] * price + claims[k]
        # all claims add up to total fund value; L is worth exactly what it paid at any mark
        total = (D(1000) + l_shares) * price_after + sum(claims.values())
        assert total == main_nav + D(900) + mark
        assert l_shares * price_after == D(900)
    # realisation at 160 goes only to old holders, pro rata to designation holdings
    assert sp.distribute(D(160)) == {"A": D(48), "B": D(112)}
    # a main-fund move after the subscription is shared by all main shares pro rata
    price_up = (main_nav + D(900)) * D("1.1") / D(2000)
    assert l_shares * price_up == D(990)
    assert old_shares["A"] * price_up == D("297")


def test_side_pocket_exact_remainder():
    sp = designate_side_pocket({"A": D(1), "B": D(1), "C": D(1)}, D(1))
    d = sp.distribute(D(100))
    assert sum(d.values()) == D(100)
    assert max(d.values()) - min(d.values()) <= D("1e-8")


# ---- pass-through


def test_pass_through_loss_no_fee_and_exact_split():
    navs = {"A": D(1), "B": D(2), "C": D(4)}
    r = pass_through_economics(navs, D(10), PassThroughExpenses({"x": D(10)}), D("0.2"))
    assert sum(r.expenses.values()) == D(10)
    assert sum(r.gross_pnl.values()) == D(10)
    assert all(f == 0 for f in r.performance_fee.values())
    r2 = pass_through_economics(navs, D(-5), PassThroughExpenses({"x": D(1)}), D("0.2"))
    assert sum(r2.performance_fee.values()) == 0
    assert sum(r2.net_pnl.values()) == D(-6)


# ---- rejected inputs


def test_rejections():
    with pytest.raises(ValueError, match="gate"):
        apply_fund_gate({"A": D(1)}, D(10), D("1.5"))
    with pytest.raises(ValueError, match="priority"):
        apply_fund_gate({"A": D(1)}, D(10), D("0.1"), priority="fifo")
    with pytest.raises(ValueError, match="requests"):
        apply_fund_gate({"A": D(-1)}, D(10), D("0.1"))
    with pytest.raises(ValueError, match="fraction"):
        investor_gate(D(1), D(1), D("-0.1"))
    with pytest.raises(ValueError, match="soft_fee"):
        LockupTerms(1, 1, D(2))
    with pytest.raises(ValueError, match="hard_months"):
        LockupTerms(-1, 1, D("0.1"))
    with pytest.raises(ValueError, match="fee_base"):
        lockup_redemption(D(1), 1, LockupTerms(0, 3, D("0.1")), fee_base="x")
    with pytest.raises(ValueError, match="months_held"):
        lockup_redemption(D(1), -1, LockupTerms(0, 3, D("0.1")))
    with pytest.raises(ValueError, match="notice_days"):
        notice_ok(date(2025, 1, 1), date(2025, 2, 1), -1)
    with pytest.raises(ValueError, match="frequency"):
        dealing_dates(date(2025, 1, 1), date(2025, 2, 1), "weekly")
    with pytest.raises(ValueError, match="fraction"):
        holdback(D(1), D("1.1"))
    with pytest.raises(ValueError, match="holdings"):
        designate_side_pocket({"A": D(0)}, D(1))
    with pytest.raises(ValueError, match="Decimal"):
        holdback(1000, D("0.1"))  # type: ignore[arg-type]
