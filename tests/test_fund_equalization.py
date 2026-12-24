"""Equalisation oracles: Crowe table, Trinity share-adjustment tables, Trinity series roll-up.

Sources (formula-level worked examples, re-derived here):
  Crowe Horwath, "Equalisation Accounting" (Oct 2017), Tables 1-2;
  Trinity Fund Administration, "Equalisation" v1.0, series-of-shares Table 1 and the deficit /
  premium subscription illustrations (20% fee).
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_DOWN, ROUND_HALF_UP
from decimal import Decimal as D

import pytest

from vietquant.fund.accounting import FeeTerms
from vietquant.fund.equalization import (
    EqualisationFactor,
    EqualisationShareAdjustment,
    EqualizationMethod,
    SeriesAccounting,
)

PHI = D("0.2")
ON = date(2024, 1, 1)
YE = date(2024, 12, 31)
MILLION = 1_000_000


def consistent(m, tol=D("1e-15")):
    """Capital by tranche equals NAV by liability (independent paths)."""
    v = m.valuation()
    assert abs(sum(v.capital.values()) - v.nav) < tol
    return v


# ------------------------------------------------------------------ Crowe worked example


def crowe_fund(convention="crowe"):
    m = EqualisationShareAdjustment(PHI, convention)
    for g, inv, amt in (
        (100, "A", 100_000),
        (105, "B", 105_000),
        (120, "C", 120_000),
        (90, "D", 90_000),
    ):
        m.mark(ON, D(g))
        r = m.subscribe(inv, D(amt), ON)
        assert r.shares == D("1000.000")  # table 1: 1,000.000 shares each (priced on GAV)
    m.mark(YE, D(110))
    return m


def test_crowe_table_2_reproduced():
    m = crowe_fund()
    assert m.nav_per_share() == D(108)
    st = m.settle(YE)
    assert st.nav_per_share == D(108) and st.peak_before == D(100) and st.peak_after == D(108)
    got = {ln.investor: ln for ln in st.lines}
    # (performance fee payable, EC / (CR), crystallised, remaining, shares issued / (redeemed))
    want = {
        "A": (2000, 0, 0, 0, D("0")),
        "B": (2000, 1000, 1000, 0, D("9.259")),
        "C": (0, 4000, 2000, 2000, D("18.518")),
        "D": (2000, -2000, -2000, 0, D("-18.518")),
    }
    for inv, (fee, ec, cry, rem, sh) in want.items():
        ln = got[inv]
        assert (ln.fee_payable, ln.credit, ln.crystallised, ln.remaining) == (
            D(fee),
            D(ec),
            D(cry),
            D(rem),
        )
        assert ln.shares_delta == sh


def test_crowe_economics_fee_per_investor_and_conservation():
    m = crowe_fund()
    before = m.valuation()
    # manager's accrued fee before settlement: 8,000 NAV fee - 5,000 EC at risk + 2,000 CR
    assert before.fee_accrued == D(5000) and before.nav == D(435_000)
    assert before.capital == {"A": D(108_000), "B": D(109_000), "C": D(112_000), "D": D(106_000)}
    st = m.settle(YE)
    # fee actually paid = sum of what each investor owes: phi * (GAV - own entry), A 2000, B 1000,
    # C 0, D 4000 = 7,000 (+0.028 of share rounding dust), and C keeps 2,000 EC at risk
    assert abs(st.fee_paid - D(7000)) < D("0.03")
    after = consistent(m)
    assert after.fee_accrued == D(-2000)  # EC owed to C, to be offset by future fees
    assert after.shares == {
        "A": D("1000.000"),
        "B": D("1009.259"),
        "C": D("1018.518"),
        "D": D("981.482"),
    }
    # value conservation through the settlement, up to the rounding of shares
    for inv, v in before.capital.items():
        assert abs(after.capital[inv] - v) < D("0.7")


def test_trinity_convention_reduces_ec_on_decline_where_crowe_retains_it():
    crowe, trin = crowe_fund("crowe"), crowe_fund("trinity")
    cl = {ln.investor: ln for ln in crowe.settle(YE).lines}["C"]
    tl = {ln.investor: ln for ln in trin.settle(YE).lines}["C"]
    assert (cl.remaining, cl.recapturable) == (D(2000), D(0))
    # GAV 110 < C's entry 120: EC cut by 0.2 * (120 - 110) * 1000 = 2,000; the rest is applied
    assert (tl.credit, tl.crystallised, tl.remaining, tl.recapturable) == (
        D(2000),
        D(2000),
        D(0),
        D(2000),
    )
    assert tl.fee_payable == D(0) and cl.fee_payable == D(0)


# ------------------------------------------------------------------ Trinity share adjustment


def _deficit_case(gav_next):
    m = EqualisationShareAdjustment(PHI, "trinity")
    m.peak = D(100)
    m.mark(ON, D(90))
    m.subscribe("x", D(90 * MILLION), ON)  # 1,000,000 shares at 90 (NAV = GAV below peak)
    m.mark(YE, D(gav_next))
    return m


@pytest.mark.parametrize(
    ("gav", "total_fee", "nav", "redeem_per_share", "paper3dp"),
    [
        (110, 4, 108, D(2) / D(108), D("0.018")),  # 0.0185185..; paper truncates to 0.018
        (100, 2, 100, D(2) / D(100), D("0.020")),
        (90, 0, 90, D(0), D("0.000")),
    ],
)
def test_trinity_deficit_subscription_table(gav, total_fee, nav, redeem_per_share, paper3dp):
    m = _deficit_case(gav)
    v = m.valuation()
    st = m.settle(YE)
    ln = st.lines[0]
    assert st.nav_per_share == D(nav)
    per_share_nav_fee = ln.fee_payable / D(MILLION)
    cr_per_share = -ln.crystallised / D(MILLION)
    assert per_share_nav_fee + cr_per_share == D(total_fee)  # total fee from the deficit investor
    assert per_share_nav_fee == D(total_fee) - D(2 if gav >= 100 else 0)  # via GAV deduction
    assert abs(-ln.shares_delta / D(MILLION) - redeem_per_share) < D("1e-9")
    assert (-ln.shares_delta / D(MILLION)).quantize(D("0.001"), ROUND_DOWN) == paper3dp
    assert v.nav - sum(v.capital.values()) == 0


@pytest.fixture
def premium():
    def make(gav_next):
        m = EqualisationShareAdjustment(PHI, "trinity")
        m.mark(ON, D(140))
        m.subscribe("p", D(140 * MILLION), ON)  # peak is 100: EC = 0.2 * 40 = 8 per share
        m.mark(YE, D(gav_next))
        return m

    return make


@pytest.mark.parametrize(
    ("gav", "fee_total", "own", "ec_applied", "nav", "extra_ps", "remaining", "recapt"),
    [
        (150, 10, 2, 8, 140, D(8) / D(140), 0, 0),  # 0.0571 (paper 0.057)
        (140, 8, 0, 8, 132, D(8) / D(132), 0, 0),  # 0.0606 (paper prints 0.061)
        (120, 4, 0, 4, 116, D(4) / D(116), 0, 4),  # 0.0345 (paper 0.034)
        (100, 0, 0, 0, 100, D(0), 0, 8),
    ],
)
def test_trinity_premium_subscription_table(
    premium, gav, fee_total, own, ec_applied, nav, extra_ps, remaining, recapt
):
    m = premium(gav)
    consistent(m)
    st = m.settle(YE)
    ln = st.lines[0]
    n = D(MILLION)
    assert st.nav_per_share == D(nav)
    assert ln.fee_payable / n == D(own)
    assert ln.crystallised / n == D(ec_applied)
    assert ln.remaining / n == D(remaining)
    assert ln.recapturable / n == D(recapt)
    assert abs(ln.shares_delta / n - extra_ps) < D("1e-9")
    # fee_total per share = own part + part funded by the EC
    assert ln.fee_payable / n + ln.crystallised / n == D(fee_total)


def test_trinity_premium_ec_is_recaptured_up_to_the_maximum_on_recovery(premium):
    m = premium(100)  # EC fully lost to the decline (recapturable 8/share)
    st = m.settle(YE)
    assert st.lines[0].recapturable == D(8 * MILLION) and st.lines[0].shares_delta == 0
    consistent(m)
    # recovery to the original purchase level 140 restores the full 8/share EC (cap), no more
    m.mark(YE, D(140))
    consistent(m)
    t = m.tranches[0]
    assert m._credit_now(t, D(140)) == D(8 * MILLION) and m._credit_now(t, D(200)) == D(8 * MILLION)
    # after recovery the EC is applied against the next fee date's excess over the new peak
    m.mark(YE, D(150))
    st2 = m.settle(date(2025, 12, 31))
    assert st2.lines[0].crystallised > 0 and st2.lines[0].shares_delta > 0


def test_ec_cap_never_exceeded_and_partial_decline_then_recovery():
    m = EqualisationShareAdjustment(PHI, "trinity")
    m.mark(ON, D(140))
    m.subscribe("p", D(140_000), ON)  # 1,000 shares, max EC 8,000
    t = m.tranches[0]
    assert t.credit_cap == D(8000)
    for g, want in (
        (130, 6000),
        (120, 4000),
        (110, 2000),
        (100, 0),
        (90, 0),
        (125, 5000),
        (140, 8000),
        (160, 8000),
    ):
        assert m._credit_now(t, D(g)) == D(want)


def test_pro_rata_payout_of_ec_on_redemption_before_full_application(premium):
    m = premium(140)  # GAV 140, peak 100: nav 132, EC 8/share not yet applied
    r = m.redeem("p", D("0.25"), YE, dry_run=True)
    n = D(MILLION) / 4
    assert r.shares == n
    assert r.proceeds == n * D(132) + D("0.25") * D(8 * MILLION)  # NAV value + EC x (redeemed/held)
    assert r.fee_paid == n * D(140) - r.proceeds
    assert m.total_shares == D(MILLION)  # dry run did not mutate
    r = m.redeem("p", D("0.25"), YE)
    assert m.total_shares == D(750_000) and m.tranches[0].credit_cap == D(6 * MILLION)
    v = consistent(m)
    assert v.capital["p"] == D(750_000) * 132 + D(6 * MILLION)


def test_deficit_redemption_deducts_adjustment_and_pays_manager():
    m = _deficit_case(110)  # sub 90, peak 100, GAV 110: NAV 108, contingent adj 2/share
    r = m.redeem("x", D(1), YE)
    n = D(MILLION)
    assert r.proceeds == n * D(108) - n * D(2) and r.adjustment == n * 2
    assert r.fee_paid == n * D(2) + n * D(2)  # NAV-level 2 + contingent 2 per share = 0.2 * 20
    assert m.total_shares == 0


def test_conventions_are_explicit_and_validated():
    with pytest.raises(ValueError, match="convention"):
        EqualisationShareAdjustment(PHI, "aima")
    assert EqualisationShareAdjustment(PHI).convention == "trinity"


# ------------------------------------------------------------------ equalisation factor


def test_factor_deposit_is_paid_to_manager_as_fund_recovers_and_refunded_otherwise():
    m = EqualisationFactor(PHI)
    m.peak = D(100)
    m.mark(ON, D(90))
    r = m.subscribe("d", D(92 * 1000), ON)  # price 90 + deposit 0.2 * 10 = 2 per share
    assert r.shares == D("1000.000") and r.deposit == D(2000) and r.cash == D(92_000)
    v = consistent(m)
    assert v.deposits == D(2000) and v.capital["d"] == D(90_000) + D(2000)
    m.mark(YE, D(110))
    v = consistent(m)
    assert v.capital["d"] == D(108_000) and v.fee_accrued == D(2000) + D(2000)
    st = m.settle(YE)
    ln = st.lines[0]
    assert ln.crystallised == D(-2000) and ln.shares_delta == 0
    assert m.tranches[0].deposit == 0
    # NAV-level fee 2,000 + deposit 2,000 = 0.2 * 20 * 1000
    assert st.fee_paid == D(4000)

    # unchanged value: the deposit is refunded on redemption
    k = EqualisationFactor(PHI)
    k.peak = D(100)
    k.mark(ON, D(90))
    k.subscribe("d", D(92_000), ON)
    k.mark(YE, D(90))
    r = k.redeem("d", D(1), YE)
    assert r.proceeds == D(92_000) and r.fee_paid == 0 and r.credit_paid == D(2000)


def test_factor_premium_matches_share_adjustment_credit():
    a, b = EqualisationFactor(PHI), EqualisationShareAdjustment(PHI, "trinity")
    for m in (a, b):
        m.mark(ON, D(140))
        m.subscribe("p", D(140_000), ON)
        m.mark(YE, D(120))
    sa, sb = a.settle(YE), b.settle(YE)
    assert sa.lines[0].shares_delta == sb.lines[0].shares_delta == D("34.482")  # 4000/116 down
    assert sa.fee_paid == sb.fee_paid


# ------------------------------------------------------------------ series of shares


def trinity_series():
    t = FeeTerms(performance_rate=PHI, crystallisation="quarterly")
    s = SeriesAccounting(t, issue_price=D(1000))
    s.subscribe("A", D(MILLION), date(2024, 1, 1))
    return s


def test_trinity_series_table_and_the_1310_typo():
    s = trinity_series()
    s.advance(date(2024, 2, 1), D("0.1"))
    v = s.valuation()
    assert v.nav_per_share == D(1080)  # (ii)-(iii): GNAV 1100, NAV 1080
    s.subscribe("B", D(MILLION), date(2024, 2, 1))  # Series II at 1,000
    s.advance(date(2024, 3, 1), D("0.1"))
    nav = {ser.id: ser.gav - s._fee_ps(ser, None) for ser in s.series}
    assert nav == {"S1": D(1168), "S2": D(1080)}  # v: lead GNAV 1,210 (not the printed 1,310)
    # the printed 1,310 is inconsistent with the stated NAV: 1310 - 0.2 * 310 = 1248, not 1168
    assert D(1310) - PHI * (D(1310) - 1000) == D(1248) != D(1168)
    s.subscribe("C", D(MILLION), date(2024, 3, 1))  # Series III
    s.advance(date(2024, 4, 1), D("0.1"))
    assert [ser.gav for ser in s.series] == [D("1331"), D("1210"), D("1100")]
    assert {ser.id: ser.gav - s._fee_ps(ser, None) for ser in s.series} == {
        "S1": D("1264.8"),
        "S2": D(1168),
        "S3": D(1080),
    }
    pre = s.valuation()
    st = s.settle(date(2024, 4, 1))
    v = s.valuation()
    assert len(s.series) == 1  # II and III consolidated into the lead series
    assert v.shares["B"] == D("923.466") and v.shares["C"] == D("853.890")
    assert v.shares["A"] == D("1000.000")
    assert pre.capital["B"] == D(1_168_000) and pre.capital["C"] == D(1_080_000)
    # value-preserving up to the half-up rounding of the lead shares
    for inv in "BC":
        assert abs(v.capital[inv] - pre.capital[inv]) < D("0.7")
    assert abs(v.nav - (pre.nav - 0)) < D("1")
    assert st.fee_paid > 0


def test_series_without_rollup_when_a_series_has_not_reached_its_hwm():
    s = trinity_series()
    s.advance(date(2024, 2, 1), D("0.1"))
    s.subscribe("B", D(MILLION), date(2024, 2, 1))
    s.advance(date(2024, 3, 1), D("0.1"))
    s.subscribe("C", D(MILLION), date(2024, 3, 1))
    s.advance(date(2024, 4, 1), D("-0.04"))  # from the text: fund then declines 4%
    # lead 1210 * 0.96 etc.: series III is at 960 < 1000 and stays open
    s.advance(date(2024, 4, 2), D(0))
    assert s.series[2].gav == D(960)
    s.settle(date(2024, 4, 2))
    assert [ser.id for ser in s.series] == ["S1", "S3"]  # lead + II rolled, III remains


def test_series_same_date_subscribers_share_a_series_and_redeem_with_fee():
    t = FeeTerms(performance_rate=PHI)
    s = SeriesAccounting(t)
    s.subscribe("A", D(10_000), ON)
    s.subscribe("B", D(20_000), ON)
    assert len(s.series) == 1 and s.series[0].holders == {"A": D(100), "B": D(200)}
    s.advance(YE, D("0.5"))
    r = s.redeem("A", D("0.5"), YE)
    assert (r.shares, r.gross_value, r.fee_paid, r.proceeds) == (D(50), D(7500), D(500), D(7000))
    off = SeriesAccounting(FeeTerms(performance_rate=PHI, crystallise_on_redemption=False))
    off.subscribe("A", D(10_000), ON)
    off.advance(YE, D("0.5"))
    assert off.redeem("A", D(1), YE).fee_paid == 0


def test_series_hurdle_applies_per_series():
    t = FeeTerms(performance_rate=PHI, hurdle_kind="hard", hurdle_rate=D("0.05"))
    s = SeriesAccounting(t, issue_price=D(100))
    s.subscribe("A", D(100_000), date(2023, 12, 31))
    s.advance(date(2024, 12, 30), D("0.12"))  # 365 days: hurdle level 100 * 1.05 = 105
    fee = s._fee_ps(s.series[0], date(2024, 12, 30))
    assert s.series[0].gav == D(112) and fee == PHI * (D(112) - D(105))  # hard: excess only


# ------------------------------------------------------------------ protocol and rejects


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SeriesAccounting(FeeTerms(performance_rate=PHI)),
        lambda: EqualisationShareAdjustment(PHI),
        lambda: EqualisationFactor(PHI),
    ],
)
def test_all_methods_satisfy_the_protocol_and_conserve_value(factory):
    m = factory()
    assert isinstance(m, EqualizationMethod)
    m.subscribe("a", D(100_000), ON)
    m.advance(date(2024, 2, 1), D("0.08"), D("0.001"))
    m.subscribe("b", D(50_000), date(2024, 2, 1))
    m.advance(date(2024, 3, 1), D("-0.05"))
    m.subscribe("c", D(70_000), date(2024, 3, 1))
    m.advance(date(2024, 4, 1), D("0.12"))
    v = consistent(m)
    m.redeem("a", D("0.3"), date(2024, 4, 1))
    consistent(m)
    m.settle(date(2024, 4, 1))
    v2 = consistent(m)
    assert v2.nav > 0 and m.holding_since("b") == date(2024, 2, 1)
    assert set(v.capital) == {"a", "b", "c"}


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SeriesAccounting(FeeTerms(performance_rate=PHI)),
        lambda: EqualisationShareAdjustment(PHI, "crowe"),
        lambda: EqualisationShareAdjustment(PHI, "trinity"),
        lambda: EqualisationFactor(PHI),
    ],
)
def test_settlement_lines_post_each_investors_fee_and_capital_moves_by_it(factory):
    # b enters above the peak (premium), c below it (deficit); at the fee date every investor's
    # capital falls by exactly the fee its lines book plus the change of its accrued fee
    m = factory()
    m.subscribe("a", D(100_000), ON)
    m.advance(date(2024, 2, 1), D("0.08"))
    m.subscribe("b", D(54_000), date(2024, 2, 1))
    m.advance(date(2024, 3, 1), D("-0.15"))
    m.subscribe("c", D(45_900), date(2024, 3, 1))
    m.advance(YE, D("0.30"))
    before = consistent(m)
    assert abs(sum(before.fee_accrued_by_investor.values()) - before.fee_accrued) < D("1e-15")
    st = m.settle(YE)
    after = consistent(m)
    booked = st.fee_by_investor()
    assert st.fee_paid > 0 and abs(sum(booked.values()) - st.fee_paid) < D("1e-15")
    for inv in ("a", "b", "c"):
        accrued_before = before.fee_accrued_by_investor[inv]
        accrual = after.fee_accrued_by_investor.get(inv, D(0)) - accrued_before
        moved = before.capital[inv] - after.capital[inv]
        assert abs(moved - booked.get(inv, D(0)) - accrual) < D("1e-15"), inv


def test_rejected_inputs():
    with pytest.raises(ValueError, match="performance_rate"):
        EqualisationShareAdjustment(D(1))
    with pytest.raises(ValueError, match="initial_price"):
        EqualisationFactor(PHI, initial_price=D(0))
    m = EqualisationShareAdjustment(PHI)
    with pytest.raises(ValueError, match="amount"):
        m.subscribe("a", D(-1), ON)
    with pytest.raises(ValueError, match="too small"):
        m.subscribe("a", D("0.01"), ON)
    with pytest.raises(ValueError, match="holds no shares"):
        m.redeem("nobody", D(1), ON)
    m.subscribe("a", D(1000), ON)
    with pytest.raises(ValueError, match="fraction"):
        m.redeem("a", D(2), ON)
    with pytest.raises(ValueError, match="base"):
        m.advance(ON, D(0), base="AUM")
    with pytest.raises(ValueError, match="wipe out"):
        m.advance(ON, D(-1))
    with pytest.raises(ValueError, match="gav_per_share"):
        m.mark(ON, D(0))
    with pytest.raises(ValueError, match="issue_price"):
        SeriesAccounting(FeeTerms(), issue_price=D(-1))


def test_rounding_modes_are_parameters():
    up = EqualisationShareAdjustment(PHI, "crowe", rounding=ROUND_HALF_UP)
    for g, inv, amt in ((100, "A", 100_000), (105, "B", 105_000)):
        up.mark(ON, D(g))
        up.subscribe(inv, D(amt), ON)
    up.mark(YE, D(110))
    assert {ln.investor: ln for ln in up.settle(YE).lines}["B"].shares_delta == D("9.259")
    s = SeriesAccounting(FeeTerms(performance_rate=PHI), issue_price=D(1000), rounding=ROUND_DOWN)
    assert s.rounding == ROUND_DOWN


def test_trinity_ec_kept_after_a_fee_date_pays_no_fee_on_recovering_the_entry_price():
    m = EqualisationShareAdjustment(PHI, "trinity")
    m.mark(ON, D(140))
    m.subscribe("p", D(140 * MILLION), ON)  # EC 8/share on 1,000,000 shares
    m.mark(YE, D(120))
    m.settle(YE)  # 4/share applied: 4,000,000 / 116 = 34,482.758 shares; 4,000,000 EC kept
    t = m.tranches[0]
    assert m.peak == D(116) and t.shares == D("1034482.758") and t.credit_cap == D(4 * MILLION)
    # p is below its 140m entry, so it owes nothing: its EC must equal the fee the fund accrues
    # on its shares, 0.2 * 1,034,482.758 * (118 - 116) = 413,793.1032, and its capital the
    # gross value 1,034,482.758 * 118 = 122,068,965.444
    m.mark(YE, D(118))
    assert abs(m._credit_now(t, D(118)) - D("413793.1032")) < D("1e-9")
    assert abs(consistent(m).capital["p"] - D("122068965.444")) < D("1e-9")
    assert m._credit_now(t, D(116)) < D("1e-12")  # nothing left to credit at the new peak
    # whole again once the holding is back at its 140m entry money; the 0.0144 gap is 20% of
    # the 0.072 the share rounding cost p at the fee date
    back = m._credit_now(t, D(140 * MILLION) / t.shares)
    assert abs(back - D(4 * MILLION)) < D("0.015")


def test_trinity_investor_recovering_its_own_loss_pays_no_fee_across_fee_dates():
    from vietquant.fund.administrator import FundAdministrator, Order

    # A at 100; B buys 120,000 at 120 (peak 100); year-end fee dates at 110 and back at 120
    dates = [date(2023, 12, 29), date(2024, 6, 28), date(2024, 12, 31), date(2025, 12, 31)]
    orders = [Order("A", dates[0], "subscribe", amount=D(100_000)),
              Order("B", dates[1], "subscribe", amount=D(120_000))]  # fmt: skip
    run = FundAdministrator(
        FeeTerms(performance_rate=PHI, crystallisation="annual"),
        "equalisation_shares",
        crystallise_at_end=True,
    ).run(dates, gross_index=[100, 120, 110, 120], orders=orders)
    # B is back at its own entry price: capital 120,000 and no fee, up to two share roundings
    # of at most 0.001 share at about 110 each
    assert abs(run.points[-1].capital["B"] - D(120_000)) < D("0.25")
    assert run.statement("B").performance_fee_booked < D("0.25")
    # A pays 20% of 110 - 100 per share, then of the step from the 108 peak to 108 * 120 / 110:
    # 2,000 + 0.2 * 108,000 * 10 / 110 = 3,963.636
    assert abs(run.statement("A").performance_fee_booked - D("3963.636")) < D("0.001")


def test_m7_series_hurdle_honours_holidays_under_bus_252():
    d0 = date(2024, 1, 1)
    t = FeeTerms(
        performance_rate=PHI, hurdle_kind="hard", hurdle_rate=D("0.252"), day_count="BUS/252"
    )
    hol = frozenset({date(2024, 1, 3)})
    on = date(2024, 1, 8)
    for holidays, bdays in ((frozenset(), 5), (hol, 4)):
        s = SeriesAccounting(t, issue_price=D(100), holidays=holidays)
        s.subscribe("a", D(10_000), d0)
        s.series[0].gav = D(110)
        level = D(100) * (1 + D("0.252") * D(bdays) / D(252))
        assert s._fee_ps(s.series[0], on) == PHI * (D(110) - level)
