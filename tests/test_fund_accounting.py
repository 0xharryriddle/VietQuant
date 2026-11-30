"""Fee accounting oracles (FundResearch A1-A6), hurdle/HWM mechanics and an independent
exact-rational recomputation of a 12-month high-water-mark path."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal as D
from fractions import Fraction

import pytest

from vietquant.fund.accounting import (
    FeeState,
    FeeTerms,
    InvestorFeeAccount,
    accrual_due,
    adjust_hwm_for_flow,
    crystallisation_due,
    crystallise,
    crystallise_investors,
    hurdle_level,
    investor_performance_fees,
    loss_carryforward,
    management_fee,
    performance_fee,
    round_money,
    round_shares,
    year_fraction,
)

PHI = D("0.2")


def terms(**kw) -> FeeTerms:
    base = {"performance_rate": PHI}
    base.update(kw)
    return FeeTerms(**base)


# ------------------------------------------------------------------ oracles A1-A6


def test_a1_daily_management_fee_act365():
    t = FeeTerms(management_rate=D("0.02"))
    d0 = date(2023, 1, 1)
    daily = management_fee(D(100_000_000), t, d0, d0 + timedelta(days=1), places=2)
    assert daily == D("5479.45")  # 100m * 2% / 365 = 5479.4520...
    # a full 365-day year accrues exactly 2,000,000 (unrounded)
    assert management_fee(D(100_000_000), t, d0, date(2024, 1, 1)) == D(2_000_000)


def test_a2_management_then_performance_one_year():
    t = terms(management_rate=D("0.02"))
    d0, d1 = date(2023, 1, 1), date(2024, 1, 1)
    gross = D(100) * D("1.2")
    mgmt = management_fee(D(100), t, d0, d1)  # on opening NAV
    assert mgmt == D(2)
    res = crystallise(gross - mgmt, FeeState(D(100), d0), t, d1)
    assert res.fee == D("3.6") and res.nav == D("114.4")  # 0.2 * (120 - 2 - 100)


def test_a3_hwm_path_with_loss_carryforward():
    t = terms()
    st = FeeState(D(100), date(2020, 1, 1))
    nav = D(100)
    out = []
    for k, r in enumerate([D("0.2"), D("-0.1"), D("0.15")]):
        gav = nav * (1 + r)
        res = crystallise(gav, st, t, date(2021 + k, 1, 1))
        out.append((res.fee, res.nav, res.after.hwm))
        nav, st = res.nav, res.after
    assert out[0] == (D(4), D(116), D(116))
    assert out[1] == (D(0), D("104.4"), D(116))  # loss carried forward, HWM unchanged
    assert out[2][0] == D("0.812") and out[2][1] == D("119.248") and out[2][2] == D("119.248")


def test_a4_hard_vs_soft_hurdle():
    d0, d1 = date(2023, 1, 1), date(2024, 1, 1)
    for kind, fee, nav in (("hard", D("1.4"), D("110.6")), ("soft", D("2.4"), D("109.6"))):
        t = terms(hurdle_kind=kind, hurdle_rate=D("0.05"))
        res = crystallise(D(112), FeeState(D(100), d0), t, d1)
        assert (res.fee, res.nav) == (fee, nav)
        assert res.hurdle == D(105)


@pytest.mark.parametrize("kind", ["hard", "soft", "catch_up"])
def test_a5_below_hurdle_no_fee(kind):
    t = terms(hurdle_kind=kind, hurdle_rate=D("0.05"))
    res = crystallise(D(104), FeeState(D(100), date(2023, 1, 1)), t, date(2024, 1, 1))
    assert res.fee == 0
    assert res.after.hwm == D(100)  # HWM and hurdle clock untouched when no fee is charged


def test_a6_crowe_investor_a_fee_and_nav():
    acc = {"A": InvestorFeeAccount(D(1000), D(100), date(2023, 1, 1))}
    fees = investor_performance_fees(acc, D(110), terms(), date(2023, 12, 31))
    assert fees["A"] == D(2000)
    assert D(110) - fees["A"] / D(1000) == D(108)


# ------------------------------------------------------------------ hurdles, HWM, flows


def test_catch_up_partial_and_full():
    d0, d1 = date(2023, 1, 1), date(2024, 1, 1)
    full = terms(hurdle_kind="catch_up", hurdle_rate=D("0.05"), catch_up=D(1))
    half = terms(hurdle_kind="catch_up", hurdle_rate=D("0.05"), catch_up=D("0.5"))
    # gain 7: full catch-up pays min(1.0*(107-105)=2, 0.2*7=1.4) = 1.4; i.e. fully caught up
    assert performance_fee(D(107), D(100), full, hurdle_level(D(100), full, d0, d1)) == D("1.4")
    # gain 5.5 -> 1.0*(105.5-105)=0.5 < 0.2*5.5=1.1: still catching up
    assert performance_fee(D("105.5"), D(100), full, D(105)) == D("0.5")
    # half catch-up on gain 7: min(0.5*2=1, 1.4) = 1
    assert performance_fee(D(107), D(100), half, D(105)) == D(1)


def test_hurdle_compounding_two_years():
    d0, d2 = date(2023, 1, 1), date(2025, 1, 2)  # 732 days = 2.0054794 years ACT/365
    simple = terms(hurdle_kind="hard", hurdle_rate=D("0.1"))
    comp = terms(hurdle_kind="hard", hurdle_rate=D("0.1"), hurdle_compounding="compound")
    t = D(732) / D(365)
    assert hurdle_level(D(100), simple, d0, d2) == D(100) * (1 + D("0.1") * t)
    got = hurdle_level(D(100), comp, d0, d2)
    exact = D(100) * (D("1.1") ** 2) * (D("1.1") ** (t - 2))
    assert abs(got - exact) < D("1e-20")
    assert got > hurdle_level(D(100), simple, d0, d2)


def test_hurdle_clock_is_cumulative_since_hwm_date():
    t = terms(hurdle_kind="hard", hurdle_rate=D("0.05"))
    st = FeeState(D(100), date(2023, 1, 1))
    y1 = crystallise(D(103), st, t, date(2024, 1, 1))  # below hurdle: nothing, state kept
    assert y1.fee == 0 and y1.after == st
    y2 = crystallise(D(112), y1.after, t, date(2025, 1, 1))  # hurdle now 100*(1+0.05*2.0027)
    assert y2.hurdle == D(100) * (1 + D("0.05") * D(731) / D(365))
    assert y2.fee == PHI * (D(112) - y2.hurdle)


def test_no_hwm_resets_reference_every_period():
    t = terms(high_water_mark=False)
    st = FeeState(D(100), date(2023, 1, 1))
    r1 = crystallise(D(90), st, t, date(2023, 12, 31))  # loss, no fee, reference resets to 90
    assert r1.fee == 0 and r1.after.hwm == D(90)
    r2 = crystallise(D(99), r1.after, t, date(2024, 12, 31))
    assert r2.fee == PHI * 9  # fee on the 90 -> 99 recovery, i.e. no loss carry-forward


def test_pooled_hwm_reduces_loss_pro_rata_on_redemption():
    hwm, nav = D(100_000_000), D(90_000_000)
    assert loss_carryforward(hwm, nav) == D(10_000_000)
    new_hwm = adjust_hwm_for_flow(hwm, nav, -D(27_000_000))  # redeem 30% of NAV
    assert new_hwm == D(70_000_000)
    assert loss_carryforward(new_hwm, nav - D(27_000_000)) == D(7_000_000)  # 30% less loss
    assert adjust_hwm_for_flow(hwm, nav, D(5_000_000)) == D(105_000_000)  # subscription adds


def test_per_investor_own_hwm():
    d = date(2024, 12, 31)
    acc = {
        "old": InvestorFeeAccount(D(1000), D(100), date(2024, 1, 1)),
        "new": InvestorFeeAccount(D(500), D(120), date(2024, 6, 1)),
    }
    fees = investor_performance_fees(acc, D(130), terms(), d)
    assert fees == {"old": D(6000), "new": D(1000)}
    fee2, acc2 = crystallise_investors(acc, D(130), terms(), d)
    assert fee2 == fees
    assert acc2["old"].hwm == D(124) and acc2["new"].hwm == D(128) and acc2["old"].units == 1000
    assert investor_performance_fees(acc, {"old": D(90), "new": D(125)}, terms(), d) == {
        "old": D(0),
        "new": D(500),
    }


def test_day_counts_and_accrual_schedule():
    d0 = date(2024, 1, 1)  # Monday
    assert year_fraction(d0, date(2024, 1, 8), "ACT/360") == D(7) / D(360)
    assert year_fraction(d0, date(2024, 1, 8), "BUS/252") == D(5) / D(252)
    hol = frozenset({date(2024, 1, 3)})
    assert year_fraction(d0, date(2024, 1, 8), "BUS/252", hol) == D(4) / D(252)
    assert year_fraction(date(2024, 1, 31), date(2024, 2, 29), "monthly") == D(1) / D(12)
    t = FeeTerms(management_rate=D("0.012"), day_count="monthly")
    assert management_fee(D(1000), t, date(2024, 1, 31), date(2024, 3, 31)) == D(2)
    dates = [date(2024, 1, 30), date(2024, 1, 31), date(2024, 2, 1), date(2024, 2, 2)]
    tm = FeeTerms(accrual_frequency="monthly")
    assert [accrual_due(dates, i, tm) for i in range(4)] == [False, True, False, True]
    assert [
        crystallisation_due(dates, i, FeeTerms(crystallisation="monthly")) for i in range(4)
    ] == [
        False,
        True,
        False,
        False,
    ]
    qd = [date(2024, 3, 28), date(2024, 3, 29), date(2024, 4, 1)]
    assert crystallisation_due(qd, 1, FeeTerms(crystallisation="quarterly"))
    assert not crystallisation_due(qd, 0, FeeTerms(crystallisation="quarterly"))
    assert crystallisation_due(qd, 2, FeeTerms(crystallisation="quarterly"), at_end=True)


def test_rounding_helpers_are_explicit():
    assert round_money(D("2.675")) == D("2.68")  # banker's: .675 -> .68 (7 is odd)
    assert round_money(D("2.665")) == D("2.66")
    assert round_shares(D("18.5185185")) == D("18.518")  # toward zero (Crowe)
    assert round_shares(D("853.88994"), 3, "ROUND_HALF_UP") == D("853.890")


# ------------------------------------------------------------------ independent cross-check


def _reference_path(rets, mgmt_monthly, phi, quarterly):
    """Spreadsheet-style exact recomputation with Fractions (separate code path)."""
    g = Fraction(100)
    hwm = Fraction(100)
    rows = []
    for k, r in enumerate(rets, start=1):
        g = g * (1 + Fraction(r)) - g * Fraction(mgmt_monthly)
        fee = Fraction(0)
        if (not quarterly or k % 3 == 0) and g > hwm:
            fee = Fraction(phi) * (g - hwm)
            g -= fee
            hwm = g
        rows.append((g, hwm, fee))
    return rows


@pytest.mark.parametrize("quarterly", [False, True])
def test_twelve_month_hwm_path_matches_independent_recomputation(quarterly):
    rets = [
        "0.05",
        "-0.03",
        "0.04",
        "0.06",
        "-0.08",
        "-0.02",
        "0.09",
        "0.03",
        "-0.01",
        "0.07",
        "0.02",
        "-0.04",
    ]
    t = FeeTerms(
        management_rate=D("0.024"),
        day_count="monthly",
        performance_rate=PHI,
        crystallisation="quarterly" if quarterly else "monthly",
    )
    ref = _reference_path(rets, "0.002", "0.2", quarterly)
    dates = []
    y, m = 2024, 1
    for _ in range(12):
        nxt = date(y + (m == 12), m % 12 + 1, 1)
        dates.append(nxt - timedelta(days=1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    state = FeeState(D(100), date(2023, 12, 31))
    g = D(100)
    prev = date(2023, 12, 31)
    for k, (on, r) in enumerate(zip(dates, rets, strict=True)):
        mgmt = management_fee(g, t, prev, on)  # opening-GAV base, rate/12 per month
        g = g * (1 + D(r)) - mgmt
        if crystallisation_due(dates, k, t, at_end=True):
            res = crystallise(g, state, t, on)
            g, state = res.nav, res.after
        prev = on
        want_g, want_hwm, _ = ref[k]
        assert abs(g - D(want_g.numerator) / D(want_g.denominator)) < D("1e-20")
        assert abs(state.hwm - D(want_hwm.numerator) / D(want_hwm.denominator)) < D("1e-20")


# ------------------------------------------------------------------ rejected inputs


@pytest.mark.parametrize(
    ("kw", "field"),
    [
        ({"management_rate": D("-0.01")}, "management_rate"),
        ({"performance_rate": D(1)}, "performance_rate"),
        ({"management_rate": 0.02}, "management_rate"),
        ({"day_count": "30/360"}, "day_count"),
        ({"management_base": "AUM"}, "management_base"),
        ({"hurdle_kind": "hard"}, "hurdle_rate"),
        ({"hurdle_kind": "none", "hurdle_rate": D("-1")}, "hurdle_rate"),
        ({"catch_up": D(0)}, "catch_up"),
        ({"crystallisation": "weekly"}, "crystallisation"),
        ({"accrual_frequency": "hourly"}, "accrual_frequency"),
        ({"hurdle_compounding": "continuous"}, "hurdle_compounding"),
    ],
)
def test_fee_terms_reject_invalid(kw, field):
    with pytest.raises(ValueError, match=field):
        FeeTerms(**kw)


def test_function_input_validation():
    t = terms(hurdle_kind="hard", hurdle_rate=D("0.05"))
    with pytest.raises(ValueError, match="hurdle level is required"):
        performance_fee(D(110), D(100), t)
    with pytest.raises(ValueError, match="before start"):
        year_fraction(date(2024, 2, 1), date(2024, 1, 1), "ACT/365")
    with pytest.raises(ValueError, match="day_count"):
        year_fraction(date(2024, 1, 1), date(2024, 2, 1), "x")
    with pytest.raises(ValueError, match="base"):
        management_fee(D(-1), terms(), date(2024, 1, 1), date(2024, 2, 1))
    with pytest.raises(ValueError, match="exceeds"):
        adjust_hwm_for_flow(D(100), D(90), D(-100))
    with pytest.raises(ValueError, match="gav"):
        performance_fee(D(-1), D(100), terms())


def test_m6_monthly_day_count_only_accepts_month_end_dates():
    assert year_fraction(date(2024, 1, 31), date(2024, 2, 29), "monthly") == D(1) / D(12)
    with pytest.raises(ValueError, match="month-end"):
        year_fraction(date(2024, 1, 31), date(2024, 2, 1), "monthly")
    with pytest.raises(ValueError, match="month-end"):
        year_fraction(date(2024, 1, 15), date(2024, 2, 29), "monthly")
