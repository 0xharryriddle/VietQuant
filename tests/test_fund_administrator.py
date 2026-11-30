"""FundAdministrator: invariants on seeded multi-investor years, an independent exact-rational
12-month recomputation, investor terms (gate, lock-up, notice, pass-through) and rejects."""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal as D
from fractions import Fraction

import pytest

from vietquant.fund.accounting import FeeTerms
from vietquant.fund.administrator import METHODS, FundAdministrator, Order
from vietquant.fund.terms import LockupTerms, PassThroughExpenses

PHI = D("0.2")
TOL = D("1e-12")


def month_ends(n: int, y: int = 2023, m: int = 12) -> list[date]:
    """``n + 1`` month-end dates starting at the month-end of (y, m)."""
    out = []
    for k in range(n + 1):
        yy, mm = y + (m - 1 + k) // 12, (m - 1 + k) % 12 + 1
        out.append(date(yy + (mm == 12), mm % 12 + 1, 1) - timedelta(days=1))
    return out


def sub(inv, on, amt):
    return Order(inv, on, "subscribe", amount=D(amt))


def red(inv, on, *, amount=None, fraction=None):
    return Order(
        inv,
        on,
        "redeem",
        amount=None if amount is None else D(amount),
        fraction=None if fraction is None else D(str(fraction)),
    )


def assert_invariants(run, tol=TOL):
    inv = run.invariants()
    assert all(v < tol for v in inv.values()), inv


# ------------------------------------------------------------------ independent cross-check


def reference_nav(rets, base, mgmt_annual, phi, quarterly):
    """Spreadsheet-style exact recomputation (Fractions, per-share, one investor)."""
    g, hwm = Fraction(100), Fraction(100)
    for k, r in enumerate(rets, start=1):
        pub = g - Fraction(phi) * max(Fraction(0), g - hwm)
        b = g if base == "GAV" else pub
        g = g * (1 + Fraction(r)) - b * Fraction(mgmt_annual) / 12
        if (not quarterly or k % 3 == 0 or k == len(rets)) and g > hwm:
            g -= Fraction(phi) * (g - hwm)
            hwm = g
    return g


RETS = ["0.05", "-0.03", "0.04", "0.06", "-0.08", "-0.02", "0.09", "0.03", "-0.01", "0.07",
        "0.02", "-0.04"]  # fmt: skip


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("base", ["GAV", "NAV"])
@pytest.mark.parametrize("cryst", ["monthly", "quarterly"])
def test_single_investor_year_matches_independent_recomputation(method, base, cryst):
    terms = FeeTerms(
        management_rate=D("0.02"),
        management_base=base,
        day_count="monthly",
        performance_rate=PHI,
        crystallisation=cryst,
    )
    dates = month_ends(12)
    run = FundAdministrator(terms, method, dealing="monthly", crystallise_at_end=True).run(
        dates, [0, *RETS], [sub("inv", dates[0], 1_000_000)]
    )
    g = reference_nav(RETS, base, "0.02", "0.2", cryst == "quarterly")
    want = Fraction(10_000) * g  # 1,000,000 / 100 = 10,000 shares
    got = run.points[-1].nav
    assert abs(got - D(want.numerator) / D(want.denominator)) < D("1e-15") * 1_000_000
    assert_invariants(run)
    # fee ledger closes the gross-to-net bridge: gross - net = mgmt + performance
    gross = sum((p.gross_pnl for p in run.points), D(0))
    fees = run.fees_by_kind()
    net = run.points[-1].nav - D(1_000_000)
    assert abs(gross - net - fees["management"] - fees["performance_crystallised"]) < TOL


# ------------------------------------------------------------------ seeded multi-investor years


def seeded_year(seed=11, n=12):
    rng = random.Random(seed)
    dates = month_ends(n)
    rets = [0.0] + [round(rng.gauss(0.01, 0.045), 4) for _ in range(n)]
    orders = [sub("A", dates[0], 1_000_000), sub("B", dates[2], 500_000),
              sub("C", dates[4], 750_000), red("B", dates[6], fraction=0.4),
              sub("D", dates[7], 300_000), red("A", dates[9], amount=400_000),
              red("C", dates[11], fraction=1), sub("B", dates[11], 200_000)]  # fmt: skip
    return dates, rets, orders


@pytest.mark.parametrize(
    ("method", "crowe"),
    [("series", False), ("equalisation_shares", False), ("equalisation_shares", True),
     ("equalisation_factor", False)],
)  # fmt: skip
def test_invariants_on_seeded_multi_investor_year(method, crowe):
    dates, rets, orders = seeded_year()
    terms = FeeTerms(management_rate=D("0.02"), performance_rate=PHI, crystallisation="quarterly")
    run = FundAdministrator(
        terms,
        method,
        convention="crowe" if crowe else "trinity",
        dealing="monthly",
        crystallise_at_end=True,
    ).run(dates, rets, orders)
    assert_invariants(run)
    last = run.points[-1]
    assert abs(sum(last.capital.values(), D(0)) - last.nav) < TOL
    # P&L bridge over the whole run, with the investor-level view agreeing with the fund-level
    gross = sum((p.gross_pnl for p in run.points), D(0))
    net = sum((p.net_pnl for p in run.points), D(0))
    fees = run.fees_by_kind()
    perf = (
        fees.get("performance_crystallised", D(0))
        + fees.get("performance_redemption", D(0))
        + fees.get("performance_accrual", D(0))
    )
    assert abs(gross - (net + fees["management"] + perf)) < TOL
    stm = [run.statement(i) for i in run.investors]
    assert abs(sum(s.net_pnl for s in stm) - net) < TOL
    assert abs(sum(s.management_fee for s in stm) - fees["management"]) < TOL
    assert abs(sum(s.closing for s in stm) - last.nav) < TOL
    assert abs(sum(s.performance_fee for s in stm) - perf) < D("1e-9")
    # every executed order shows up once; C redeemed everything and holds nothing
    assert "C" not in last.capital
    assert sum(1 for t in run.transactions if t.status == "filled") == len(orders)


def test_daily_valuation_monthly_dealing_act365_runs_and_balances():
    rng = random.Random(3)
    dates = [date(2024, 1, 1) + timedelta(days=k) for k in range(120) if (k % 7) not in (5, 6)]
    rets = [0.0] + [round(rng.gauss(0.0004, 0.008), 5) for _ in dates[1:]]
    orders = [sub("A", dates[0], 2_000_000), sub("B", dates[30], 1_000_000),
              red("A", dates[70], fraction=0.25)]  # fmt: skip
    terms = FeeTerms(
        management_rate=D("0.015"), performance_rate=PHI, crystallisation="monthly",
        day_count="BUS/252",
    )  # fmt: skip
    for method in METHODS:
        run = FundAdministrator(terms, method, dealing="monthly").run(dates, rets, orders)
        assert_invariants(run)
        assert len(run.points) == len(dates)
    assert len(run.unprocessed) in (0, 1)


# ------------------------------------------------------------------ investor terms


def flat_fund(n=6, orders=(), **kw):
    terms = FeeTerms()  # no fees: isolate the dealing mechanics
    dates = month_ends(n)
    return dates, FundAdministrator(terms, kw.pop("method", "series"), dealing="monthly", **kw).run(
        dates, [0] * (n + 1), list(orders)
    )


def test_fund_gate_drains_requests_pro_rata_over_three_dates():
    dates = month_ends(5)
    orders = [sub("X", dates[0], 600_000), sub("Y", dates[0], 400_000),
              red("X", dates[1], fraction=1), red("Y", dates[1], fraction=1)]  # fmt: skip
    run = FundAdministrator(FeeTerms(), "series", dealing="monthly", fund_gate=D("0.1")).run(
        dates, [0] * 6, orders
    )
    assert_invariants(run)
    navs = [run.points[k].dealing_nav for k in range(1, 5)]
    paid = [run.points[k].redemptions for k in range(1, 5)]
    # each dealing date pays exactly gate * dealing NAV, pro rata 60/40, nav drains by 0.9 per date
    assert navs == [D(1_000_000) * D("0.9") ** k for k in range(4)]
    assert all(abs(p - D("0.1") * v) < D("1e-6") for p, v in zip(paid, navs, strict=True))
    first = [t for t in run.transactions if t.kind == "redeem" and t.on == dates[1]]
    assert {t.investor for t in first} == {"X", "Y"}
    by = {t.investor: -t.cash for t in first}
    assert abs(by["X"] - D(60_000)) < D("1e-6") and abs(by["Y"] - D(40_000)) < D("1e-6")
    assert run.carried["X"] > run.carried["Y"] > 0
    assert abs(sum(run.carried.values(), D(0)) - run.points[-1].nav) < D("1e-6")


def test_investor_gate_caps_each_holding_per_dealing_date():
    dates = month_ends(3)
    orders = [sub("X", dates[0], 1_000_000), sub("Y", dates[0], 1_000_000),
              red("X", dates[1], fraction=1)]  # fmt: skip
    run = FundAdministrator(
        FeeTerms(), "equalisation_shares", dealing="monthly", investor_gate_fraction=D("0.25")
    ).run(dates, [0] * 4, orders)
    assert_invariants(run)
    assert abs(run.points[1].redemptions - D(250_000)) < D("1e-6")
    # 25% of the remaining holding each following date: 750k * 0.25 = 187.5k
    assert abs(run.points[2].redemptions - D("187500")) < D("1e-6")
    assert run.points[1].capital["Y"] == D(1_000_000)


def test_hard_lockup_rejects_and_soft_lockup_fee_goes_to_remaining_holders():
    dates = month_ends(8)
    lock = LockupTerms(hard_months=3, soft_months=3, soft_fee=D("0.03"))
    orders = [
        sub("X", dates[0], 1_000_000),
        sub("Y", dates[0], 1_000_000),
        red("X", dates[2], fraction=1),  # month 2: hard lock
        red("X", dates[4], fraction=1),
    ]  # month 4: soft lock, 3% fee
    for method in METHODS:
        run = FundAdministrator(FeeTerms(), method, dealing="monthly", lockup=lock).run(
            dates, [0] * 9, orders
        )
        assert_invariants(run)
        rejected = [t for t in run.transactions if t.status == "rejected"]
        assert [(t.on, t.note) for t in rejected] == [(dates[2], "hard lock-up")]
        p = run.points[4]
        assert abs(p.redemptions - D(970_000)) < D("1e-6") and abs(p.lockup_fee - D(30_000)) < D(
            "1e-6"
        )
        # Y receives the whole 30,000 fee (sole remaining holder)
        assert abs(run.points[4].capital["Y"] - D(1_030_000)) < D("1e-6")
        s = run.statement("X")
        assert abs(s.redemption_fee - D(30_000)) < D("1e-6") and abs(s.net_pnl + D(30_000)) < D(
            "1e-6"
        )
        assert abs(run.statement("Y").income - D(30_000)) < D("1e-6")


def test_notice_period_defers_redemption_to_a_compliant_dealing_date():
    dates = month_ends(4)
    # request on 31 Jan with 60 days notice: 29 Feb is 29 days away (refused), 31 Mar is 60 (ok)
    orders = [sub("X", dates[0], 100_000), sub("Y", dates[0], 100_000),
              red("X", dates[1], fraction=1)]  # fmt: skip
    run = FundAdministrator(FeeTerms(), "series", dealing="monthly", notice_days=60).run(
        dates, [0] * 5, orders
    )
    paid_dates = [p.on for p in run.points if p.redemptions > 0]
    assert paid_dates == [dates[3]]
    assert run.points[2].capital["X"] > 0 and "X" not in run.points[3].capital


def test_pass_through_expenses_accrue_act365_before_the_performance_fee():
    dates = month_ends(3)
    pt = PassThroughExpenses({"pm_comp": D(60_000), "data": D(12_000)})
    terms = FeeTerms(performance_rate=PHI, crystallisation="quarterly")
    run = FundAdministrator(
        terms, "series", dealing="monthly", pass_through=pt, crystallise_at_end=True
    ).run(dates, [0, 0.02, 0.02, 0.02], [sub("A", dates[0], 5_000_000)])
    assert_invariants(run)
    yf = D((dates[-1] - dates[0]).days) / D(365)
    assert abs(run.fees_by_kind()["expenses"] - D(72_000) * yf) < TOL
    # performance fee is charged on profit after expenses: 0.2 * (gross gain - expenses)
    gain = run.points[-1].gross_pnl + run.points[-2].gross_pnl + run.points[-3].gross_pnl
    assert abs(run.fees_by_kind()["performance_crystallised"] - PHI * (gain - D(72_000) * yf)) < D(
        "1e-6"
    )


def test_all_methods_charge_the_same_total_fee_when_every_entry_ends_in_profit():
    # no redemptions, annual crystallisation, increasing path: every investor owes
    # phi * (GAV_end - own entry), the partnership benchmark computed independently here
    dates = month_ends(8)
    rets = [0.0, 0.03, 0.05, -0.01, 0.04, 0.06, 0.02, 0.03, 0.05]
    orders = [sub("A", dates[0], 1_000_000), sub("B", dates[2], 500_000),
              sub("C", dates[3], 400_000), sub("D", dates[5], 250_000)]  # fmt: skip
    entry_index = {"A": 0, "B": 2, "C": 3, "D": 5}
    idx = [Fraction(1)]
    for r in rets[1:]:
        idx.append(idx[-1] * (1 + Fraction(str(r))))
    amount = {"A": 1_000_000, "B": 500_000, "C": 400_000, "D": 250_000}
    bench = sum(Fraction(1, 5) * amount[k] * (idx[-1] / idx[entry_index[k]] - 1) for k in amount)
    terms = FeeTerms(performance_rate=PHI, crystallisation="annual")
    for method in METHODS:
        run = FundAdministrator(terms, method, dealing="monthly", crystallise_at_end=True).run(
            dates, rets, orders
        )
        assert_invariants(run)
        fee = run.fees_by_kind()["performance_crystallised"]
        assert abs(fee - D(bench.numerator) / D(bench.denominator)) < D("2"), method


def test_gross_index_equals_returns_and_floats_are_exact_via_repr():
    dates = month_ends(3)
    orders = [sub("A", dates[0], 1_000_000)]
    terms = FeeTerms(management_rate=D("0.01"), performance_rate=PHI)
    a = FundAdministrator(terms, "series", dealing="monthly").run(
        dates, [0, 0.1, -0.05, 0.02], orders
    )
    lv = [D(100)]
    for r in (D("0.1"), D("-0.05"), D("0.02")):
        lv.append(lv[-1] * (1 + r))
    b = FundAdministrator(terms, "series", dealing="monthly").run(
        dates, gross_index=lv, orders=orders
    )
    assert abs(a.points[-1].nav - b.points[-1].nav) < D("1e-15") * 1_000_000


def test_full_redemption_then_resubscription_and_unprocessed_orders():
    dates = month_ends(5)
    orders = [sub("A", dates[0], 100_000), red("A", dates[1], fraction=1),
              sub("B", dates[3], 50_000),
              sub("late", dates[5] + timedelta(days=5), 10)]  # fmt: skip
    terms = FeeTerms(performance_rate=PHI, management_rate=D("0.02"))
    for method in METHODS:
        run = FundAdministrator(terms, method, dealing="monthly").run(
            dates, [0, 0.05, 0.05, 0.05, 0.05, 0.05], orders
        )
        assert_invariants(run)
        assert run.points[2].nav == 0 and run.points[2].shares == 0  # empty fund between investors
        # only whole shares are accepted: the order is filled up to one share's price
        assert list(run.points[3].capital) == ["B"]
        assert D(50_000) - run.points[3].capital["B"] < D("110")
        assert [o.investor for o in run.unprocessed] == ["late"]


def test_statement_windows_and_fee_ledger_kinds():
    dates, rets, orders = seeded_year()
    terms = FeeTerms(management_rate=D("0.02"), performance_rate=PHI, crystallisation="annual")
    run = FundAdministrator(terms, "equalisation_shares", dealing="monthly",
                            crystallise_at_end=True).run(dates, rets, orders)  # fmt: skip
    whole = run.statement("A")
    h1 = run.statement("A", dates[0], dates[6])
    h2 = run.statement("A", dates[6], dates[-1])
    assert h1.closing == h2.opening
    assert abs(h1.net_pnl + h2.net_pnl - whole.net_pnl) < TOL
    # windows are (start, end]: the first date's subscription is h1's opening balance
    assert abs(h1.opening + h1.subscriptions + h2.subscriptions - whole.subscriptions) < TOL
    assert {e.kind for e in run.fee_ledger} >= {"management", "performance_crystallised"}


# ------------------------------------------------------------------ rejected inputs


def test_rejected_inputs():
    dates = month_ends(2)
    terms = FeeTerms(performance_rate=PHI)
    admin = lambda **kw: FundAdministrator(terms, **kw)  # noqa: E731
    with pytest.raises(ValueError, match="method"):
        admin(method="magic")
    with pytest.raises(ValueError, match="dealing"):
        admin(dealing="weekly")
    with pytest.raises(ValueError, match="fund_gate"):
        admin(fund_gate=D("1.5"))
    with pytest.raises(ValueError, match="investor_gate_fraction"):
        admin(investor_gate_fraction=D(0))
    with pytest.raises(ValueError, match="notice_days"):
        admin(notice_days=-1)
    hurdle = FeeTerms(performance_rate=PHI, hurdle_kind="hard", hurdle_rate=D("0.05"))
    with pytest.raises(ValueError, match="hurdle_kind"):
        FundAdministrator(hurdle, "equalisation_factor")
    FundAdministrator(hurdle, "series")  # series supports hurdles
    with pytest.raises(ValueError, match="high_water_mark"):
        FundAdministrator(FeeTerms(high_water_mark=False), "equalisation_shares")
    with pytest.raises(ValueError, match="exactly one"):
        admin().run(dates)
    with pytest.raises(ValueError, match="exactly one"):
        admin().run(dates, [0] * 3, gross_index=[1, 1, 1])
    with pytest.raises(ValueError, match="increasing"):
        admin().run([dates[1], dates[0]], [0, 0])
    with pytest.raises(ValueError, match="returns has"):
        admin().run(dates, [0, 0])
    with pytest.raises(ValueError, match="returns\\[1\\]"):
        admin().run(dates, [0, -1, 0])
    with pytest.raises(ValueError, match="positive"):
        admin().run(dates, gross_index=[1, 0, 1])
    with pytest.raises(ValueError, match="amount"):
        Order("a", dates[0], "subscribe", amount=D(-1))
    with pytest.raises(ValueError, match="exactly one"):
        Order("a", dates[0], "redeem")
    with pytest.raises(ValueError, match="kind"):
        Order("a", dates[0], "swap", amount=D(1))
    with pytest.raises(ValueError, match="fraction"):
        Order("a", dates[0], "redeem", fraction=D(2))
    run_once = admin()
    run_once.run(dates, [0] * 3)
    with pytest.raises(ValueError, match="runs once"):
        run_once.run(dates, [0] * 3)


def test_redemption_without_holding_is_rejected_not_raised():
    dates = month_ends(2)
    run = FundAdministrator(FeeTerms(), dealing="monthly").run(
        dates, [0] * 3, [sub("A", dates[0], 1000), red("ghost", dates[1], fraction=1)]
    )
    assert [(t.investor, t.status, t.note) for t in run.transactions if t.kind == "redeem"] == [
        ("ghost", "rejected", "no holding")
    ]


@pytest.mark.parametrize("method", METHODS)
def test_causality_later_returns_and_orders_do_not_change_earlier_points(method):
    dates, rets, orders = seeded_year()
    terms = FeeTerms(management_rate=D("0.02"), performance_rate=PHI, crystallisation="quarterly")
    cut = 6
    base = FundAdministrator(terms, method, dealing="monthly").run(dates, rets, orders)
    pert_rets = rets[: cut + 1] + [r + 0.07 for r in rets[cut + 1 :]]
    pert_orders = [o for o in orders if o.date <= dates[cut]] + [sub("Z", dates[cut + 1], 9_999)]
    pert = FundAdministrator(terms, method, dealing="monthly").run(dates, pert_rets, pert_orders)
    for a, b in zip(base.points[: cut + 1], pert.points[: cut + 1], strict=True):
        assert (a.nav, a.capital, a.perf_paid, a.mgmt_fee) == (
            b.nav,
            b.capital,
            b.perf_paid,
            b.mgmt_fee,
        )
    assert base.points[cut + 1].nav != pert.points[cut + 1].nav


# ------------------------------------------------------------------ review regressions


def test_h1_locked_investor_does_not_consume_fund_gate_capacity():
    dates = month_ends(5)
    lock = LockupTerms(hard_months=3, soft_months=0, soft_fee=D(0))
    orders = [sub("O", dates[0], 1_000_000), sub("L", dates[3], 1_000_000),
              red("O", dates[4], fraction=1), red("L", dates[4], fraction=1)]  # fmt: skip
    run = FundAdministrator(
        FeeTerms(), "series", dealing="monthly", fund_gate=D("0.1"), lockup=lock
    ).run(dates, [0] * 6, orders)
    assert_invariants(run)
    assert run.points[4].dealing_nav == D(2_000_000)
    assert abs(run.points[4].redemptions - D(200_000)) < D("1e-6")  # O alone gets the 10% cap
    assert [t.investor for t in run.transactions if t.status == "rejected"] == ["L"]
    assert "L" not in run.carried


def test_h2_month_end_to_month_end_counts_whole_months():
    from vietquant.fund.administrator import _months_between

    assert _months_between(date(2023, 12, 31), date(2024, 6, 30)) == 6
    assert _months_between(date(2024, 3, 31), date(2024, 9, 30)) == 6
    assert _months_between(date(2024, 1, 15), date(2024, 7, 14)) == 5  # not month-end: day rule
    dates = month_ends(7)
    lock = LockupTerms(hard_months=0, soft_months=6, soft_fee=D("0.03"))
    orders = [sub("X", dates[0], 1_000_000), sub("Y", dates[0], 1_000_000),
              red("X", dates[6], fraction=1)]  # fmt: skip
    run = FundAdministrator(FeeTerms(), "series", dealing="monthly", lockup=lock).run(
        dates, [0] * 8, orders
    )
    assert run.points[6].lockup_fee == 0 and abs(run.points[6].redemptions - D(1_000_000)) < D(
        "1e-6"
    )


@pytest.mark.parametrize("method", ["series", "equalisation_shares"])
def test_m1_top_up_relocks_the_holding(method):
    dates = month_ends(14)
    lock = LockupTerms(hard_months=12, soft_months=0, soft_fee=D(0))
    orders = [sub("X", dates[0], 1_000_000), sub("Y", dates[0], 1_000_000),
              sub("X", dates[12], 10_000_000), red("X", dates[13], fraction=1)]  # fmt: skip
    run = FundAdministrator(FeeTerms(), method, dealing="monthly", lockup=lock).run(
        dates, [0] * 15, orders
    )
    assert_invariants(run)
    assert [(t.investor, t.on, t.note) for t in run.transactions if t.status == "rejected"] == [
        ("X", dates[13], "hard lock-up")
    ]
    assert run.points[13].capital["X"] > D(10_000_000)


@pytest.mark.parametrize("method", ["equalisation_shares", "equalisation_factor"])
def test_m2_crystallise_on_redemption_false_is_rejected_for_equalisation(method):
    terms = FeeTerms(performance_rate=PHI, crystallise_on_redemption=False)
    with pytest.raises(ValueError, match="crystallise_on_redemption"):
        FundAdministrator(terms, method)
    FundAdministrator(terms, "series")


def test_m3_last_holder_lockup_fee_is_waived_and_books_balance():
    dates = month_ends(5)
    lock = LockupTerms(hard_months=0, soft_months=12, soft_fee=D("0.03"))
    orders = [sub("X", dates[0], 100_000), red("X", dates[4], fraction=1)]
    for method in METHODS:
        run = FundAdministrator(FeeTerms(), method, dealing="monthly", lockup=lock).run(
            dates, [0] * 6, orders
        )
        assert_invariants(run)
        assert run.points[4].lockup_fee == 0 and run.points[4].nav == 0
        assert abs(run.points[4].redemptions - D(100_000)) < D("1")


def test_m5_monthly_accrual_requires_one_valuation_date_per_month():
    daily = [date(2024, 1, 1) + timedelta(days=k) for k in range(5)]
    terms = FeeTerms(management_rate=D("0.0365"), accrual_frequency="monthly")
    with pytest.raises(ValueError, match="at most one valuation date"):
        FundAdministrator(terms).run(daily, [0] * 5)
    FundAdministrator(terms).run(month_ends(3), [0] * 4)


def test_m6_monthly_day_count_rejects_non_month_end_dates():
    dates = [date(2024, 1, 15), date(2024, 2, 29)]
    terms = FeeTerms(management_rate=D("0.12"), day_count="monthly")
    with pytest.raises(ValueError, match="month-end"):
        FundAdministrator(terms).run(dates, [0, 0], [sub("A", dates[0], 1000)])
