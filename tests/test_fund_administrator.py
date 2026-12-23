"""FundAdministrator: invariants on seeded multi-investor years, an independent exact-rational
12-month recomputation, investor terms (gate, lock-up, notice, pass-through), rejects, and
investor statements built from postings (corrupted records, HWM, equalisation, partial exits)."""

from __future__ import annotations

import dataclasses
import math
import random
from datetime import date, timedelta
from decimal import Decimal as D
from fractions import Fraction

import pytest

from vietquant.fund.accounting import FeeTerms
from vietquant.fund.administrator import METHODS, FundAdministrator, FundRun, Order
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


def _rising_gated_fund(requests):
    """A 600k and B 400k at 2024-01-31, +10% a month, 25% fund gate, no fees; ``requests(dates)``
    lists the redemption orders."""
    dates = month_ends(5, 2024, 1)
    orders = [sub("A", dates[0], 600_000), sub("B", dates[0], 400_000), *requests(dates)]
    run = FundAdministrator(FeeTerms(), "series", fund_gate=D("0.25")).run(
        dates, [0] + [D("0.1")] * 5, orders
    )
    assert_invariants(run)
    return dates, run


@pytest.mark.parametrize(
    "requests",
    [
        lambda d: [red("A", d[1], fraction=1)],
        lambda d: [red("A", d[1], amount=1_000_000)],  # more than the 660k held: everything
        lambda d: [red("A", d[1], amount=100_000), red("A", d[1], fraction=1)],
        # the gate pays 275k of 300k; 25k stays owed when the full order arrives
        lambda d: [red("A", d[1], amount=300_000), red("A", d[2], fraction=1)],
    ],
    ids=["full", "amount above holding", "amount and full, same day", "amount then full"],
)
def test_gated_full_redemption_carries_the_fraction_and_ends_at_zero(requests):
    dates, run = _rising_gated_fund(requests)
    # 02-29: NAV 1.1m, A 660k, gate pays 275k; A keeps 385k, all of it still requested
    # 03-31: A 423.5k, NAV 907.5k, gate pays 226,875; A keeps 196,625
    # 04-30: A 216,287.5, NAV 748,687.5, gate pays 187,171.875; A keeps 29,115.625
    # 05-31: A 32,027.1875, NAV 618,467.1875, under the gate: paid in full
    paid = [run.points[k].redeemed.get("A", D(0)) for k in range(1, 6)]
    want = [D(275_000), D(226_875), D("187171.875"), D("32027.1875"), D(0)]
    assert all(abs(p - w) < D("1e-6") for p, w in zip(paid, want, strict=True)), paid
    status = [t.status for t in run.transactions if t.kind == "redeem"]
    assert status == ["carried", "carried", "carried", "filled"]
    assert run.points[4].capital.get("A", D(0)) < D("1e-6") and run.carried == {}


def test_a_top_up_does_not_enlarge_a_carried_fraction():
    dates = month_ends(3, 2024, 1)
    orders = [sub("A", dates[0], 600_000), sub("B", dates[0], 400_000),
              red("A", dates[1], fraction=D("0.5")), sub("A", dates[1], 1_000_000)]  # fmt: skip
    run = FundAdministrator(FeeTerms(), "series", fund_gate=D("0.25")).run(dates, [0] * 4, orders)
    assert_invariants(run)
    # 02-29: A asks 300k, the gate pays 250k; 50k stays owed, then A adds 1m (1.35m held)
    # 03-31: NAV 1.75m, gate 437.5k: the 50k still owed is paid, and only that
    assert run.points[1].redeemed["A"] == D(250_000)
    assert run.points[2].redeemed["A"] == D(50_000)
    assert run.points[2].capital["A"] == D(1_300_000) and run.carried == {}


def _random_flows(rng: random.Random, dates: list[date]) -> tuple[list[Order], list[Order]]:
    """Anchor Z (5m, never redeems) and A, B, C with random subscriptions, fraction and amount
    redemptions over the first 8 dates (an amount of 2m is more than any holding: a full
    redemption) and, separately, top-ups dated after each investor's last redemption order."""
    orders, top_ups = [sub("Z", dates[0], 5_000_000)], []
    for inv in "ABC":
        start = rng.randrange(0, 3)
        orders.append(sub(inv, dates[start], rng.choice([300_000, 700_000, 1_000_000])))
        last = start
        for _ in range(rng.randrange(1, 4)):
            k = rng.randrange(start + 1, 8)
            if rng.random() < 0.5:
                orders.append(red(inv, dates[k], fraction=rng.choice(["0.25", "0.5", "1"])))
            else:
                orders.append(red(inv, dates[k], amount=rng.choice([50_000, 400_000, 2_000_000])))
            last = max(last, k)
        if rng.random() < 0.6:
            top_ups.append(sub(inv, dates[rng.randrange(last + 1, 10)], 900_000))
    return orders, top_ups


@pytest.mark.parametrize("seed", range(12))
def test_random_flows_keep_the_books_whole_and_finish_full_redemptions(seed):
    rng = random.Random(seed)
    dates = month_ends(20)
    orders, top_ups = _random_flows(rng, dates)
    fees = FeeTerms(management_rate=D("0.02"), performance_rate=PHI, crystallisation="quarterly")
    terms = fees if rng.random() < 0.5 else FeeTerms()
    fund_gate = rng.choice([None, D("0.1"), D("0.25")])
    investor_gate = rng.choice([None, D("0.5")])
    rets = [0] + [round(rng.gauss(0.004, 0.03), 4) for _ in dates[1:]]
    run = FundAdministrator(
        terms, rng.choice(METHODS), fund_gate=fund_gate, investor_gate_fraction=investor_gate
    ).run(dates, rets, orders + top_ups)
    assert_invariants(run)
    cent = D("0.01")
    for p in run.points:
        assert abs(sum(p.capital.values(), D(0)) - p.nav) < cent
        for inv in p.redeemed:  # paid at most what was held: nothing negative is left
            assert p.capital.get(inv, D(0)) - p.subscribed.get(inv, D(0)) > -cent
    # cash in, cash out, gross P&L and every fee roll the NAV forward to the cent
    rolled = sum(
        (p.subscriptions - p.redemptions + p.gross_pnl - p.mgmt_fee - p.expenses - p.perf_paid
         for p in run.points),
        D(0),
    )  # fmt: skip
    last = run.points[-1]
    assert abs(rolled - last.fee_accrued - last.nav) < cent
    # a full redemption with no later subscription keeps the whole holding requested, and the
    # fund gate alone lets it finish (the anchor keeps the fund large enough within 12 dates)
    for inv in "ABC":
        mine = [o for o in orders + top_ups if o.investor == inv]
        full = [o.date for o in mine if o.fraction == 1 or o.amount == D(2_000_000)]
        if not full or any(o.kind == "subscribe" and o.date > max(full) for o in mine):
            continue
        held = last.capital.get(inv, D(0))
        assert abs(held - run.carried.get(inv, D(0))) < cent
        if investor_gate is None:
            assert held < cent


def test_random_top_ups_never_enlarge_what_is_still_to_be_redeemed():
    dates = month_ends(30)
    during_carry = 0  # top-ups that land while their investor still has a redemption carried
    for seed in range(12):
        rng = random.Random(100 + seed)
        orders, top_ups = _random_flows(rng, dates)
        method, gate = rng.choice(METHODS), rng.choice([D("0.05"), D("0.1")])

        def run_with(extra: list[Order], method=method, gate=gate, orders=orders) -> FundRun:
            # flat gross index, no fees: every request keeps its value until it is paid
            run = FundAdministrator(FeeTerms(), method, fund_gate=gate).run(
                dates, [0] * 31, orders + extra
            )
            assert_invariants(run)
            return run

        with_top_ups, without = run_with(top_ups), run_with([])
        for inv in "ABC":
            paid = [
                sum((p.redeemed.get(inv, D(0)) for p in r.points), D(0))
                for r in (with_top_ups, without)
            ]
            # equal up to share rounding: 0.001 share at a price of 100, at most 0.10 a payment
            assert abs(paid[0] - paid[1]) < D("0.5"), (seed, inv, paid)
            assert not without.carried and not with_top_ups.carried  # everything was paid
        for t in top_ups:
            before = [
                x.status
                for x in without.transactions
                if x.investor == t.investor and x.kind == "redeem" and x.on <= t.date
            ]
            during_carry += bool(before) and before[-1] == "carried"
    assert during_carry >= 3  # the property was exercised, not only vacuously true


def test_gated_amount_redemption_carries_currency_not_a_fraction():
    dates, run = _rising_gated_fund(lambda d: [red("A", d[1], amount=500_000)])
    # 02-29: gate pays 275k of 500k; 03-31: NAV 907.5k, gate 226,875 >= the 225k still owed.
    # Redeemed shares round half up to 0.001 at a price of 121: at most 0.0605 of difference
    tol = D("0.061")
    assert abs(run.points[1].redeemed["A"] - D(275_000)) < tol
    assert abs(run.points[2].redeemed["A"] - D(225_000)) < tol
    assert abs(run.points[2].capital["A"] - D(198_500)) < tol and run.carried == {}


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


# ------------------------------------------------------------------ statements from postings


def dec(x: Fraction) -> D:
    return D(x.numerator) / D(x.denominator)


def probe_j_run():
    """Reviewer 05 probe J: two investors, monthly dealing, 2/20, annual crystallisation."""
    terms = FeeTerms(management_rate=D("0.02"), performance_rate=PHI, crystallisation="annual")
    dates = [date(2024, m, 28) for m in range(1, 13)]
    rets = [0, 0.04, -0.02, 0.05, 0.01, -0.03, 0.06, 0.02, -0.01, 0.04, 0.03, 0.02]
    orders = [sub("A", dates[0], 1_000_000), sub("B", dates[3], 500_000)]
    return FundAdministrator(terms, "series", dealing="monthly", crystallise_at_end=True).run(
        dates, rets, orders
    )


def with_point(run, k, **changes):
    """``run`` with stored point ``k`` corrupted (one bookkeeping record changed)."""
    p = dataclasses.replace(run.points[k], **changes)
    return dataclasses.replace(run, points=(*run.points[:k], p, *run.points[k + 1 :]))


def shifted(mapping, investor, amount):
    return {**mapping, investor: mapping[investor] + D(amount)}


def test_misallocated_gross_pnl_breaks_the_statement_and_the_fee_does_not_absorb_it():
    run = probe_j_run()
    assert_invariants(run)
    clean = run.statement("A")
    assert abs(clean.reconciliation_delta) < TOL
    p = run.points[6]
    bad = with_point(run, 6, gross_by_investor=shifted(p.gross_by_investor, "A", 10_000))
    s = bad.statement("A")
    assert abs(s.gross_pnl - clean.gross_pnl - 10_000) < TOL
    assert s.performance_fee == clean.performance_fee  # posted, not a balancing figure
    assert abs(s.reconciliation_delta + 10_000) < TOL
    assert abs(bad.invariants()["statements"] - 10_000) < TOL
    assert [(b.on, b.investor) for b in bad.reconciliation_breaks(D("0.01"))] == [(p.on, "A")]
    assert bad.statement("B") == run.statement("B")


def test_corrupted_opening_or_closing_capital_is_a_break_not_a_fee():
    run = probe_j_run()
    dates = [p.on for p in run.points]
    k, last = 6, len(run.points) - 1
    opening = with_point(run, k, capital=shifted(run.points[k].capital, "A", 10_000))
    s, ref = opening.statement("A", dates[k], dates[-1]), run.statement("A", dates[k], dates[-1])
    assert abs(s.opening - ref.opening - 10_000) < TOL
    assert (s.performance_fee, s.net_pnl, s.closing) == (
        ref.performance_fee,
        ref.net_pnl,
        ref.closing,
    )
    assert abs(s.reconciliation_delta + 10_000) < TOL
    # the stored record breaks against its own postings and again as the next opening balance
    assert [
        (b.on, b.investor, round(b.delta)) for b in opening.reconciliation_breaks(D("0.01"))
    ] == [(dates[k], "A", 10_000), (dates[k + 1], "A", -10_000)]
    closing = with_point(run, last, capital=shifted(run.points[last].capital, "A", 10_000))
    s = closing.statement("A")
    assert s.performance_fee == run.statement("A").performance_fee
    assert abs(s.reconciliation_delta - 10_000) < TOL
    assert abs(closing.invariants()["statements"] - 10_000) < TOL


def test_fee_moved_between_investors_or_a_corrupted_accrual_is_caught():
    run = probe_j_run()
    k = len(run.points) - 1
    booked = run.points[k].perf_crystallised_by_investor
    assert set(booked) == {"A", "B"}
    moved = with_point(
        run,
        k,
        perf_crystallised_by_investor=shifted(shifted(booked, "A", 10_000), "B", -10_000),
    )
    inv = moved.invariants()
    assert inv["fee_postings"] < TOL  # the fund fee ledger still agrees in total ...
    assert abs(inv["statements"] - 10_000) < TOL  # ... but both statements break
    assert {b.investor for b in moved.reconciliation_breaks(D("0.01"))} == {"A", "B"}
    gap = moved.statement("A").performance_fee_booked - run.statement("A").performance_fee_booked
    assert abs(gap - 10_000) < TOL
    mid = run.points[6]
    acc = with_point(run, 6, fee_accrued_by_investor=shifted(mid.fee_accrued_by_investor, "A", 1))
    inv = acc.invariants()
    assert abs(inv["fee_postings"] - 1) < TOL and abs(inv["statements"] - 1) < TOL


def test_points_without_fee_postings_show_the_gap_as_a_break_not_as_a_booked_fee():
    # a record written before per-investor fee postings existed: the old balancing figure is
    # reported as reconciliation_delta and never relabelled as a booked or accrued fee
    run = probe_j_run()
    legacy = dataclasses.replace(
        run,
        points=tuple(
            dataclasses.replace(
                p,
                perf_crystallised_by_investor={},
                perf_redemption_by_investor={},
                fee_accrued_by_investor={},
            )
            for p in run.points
        ),
    )
    clean, s = run.statement("A"), legacy.statement("A")
    assert clean.performance_fee_booked > 0
    assert s.performance_fee_booked == 0 and s.performance_fee == 0
    assert abs(s.reconciliation_delta + clean.performance_fee) < TOL
    inv = legacy.invariants()
    assert inv["fee_postings"] > 1 and inv["statements"] > 1


@pytest.mark.parametrize("method", METHODS)
def test_hypothetical_accrual_reverses_and_only_crystallised_fees_are_booked(method):
    # one investor, 10,000 shares at 100, quarterly crystallisation with a high-water mark; the
    # oracle is the textbook per-share path in Fractions
    rets = ["0.10", "0.05", "-0.20", "0.10", "0.10", "0.05"]
    dates = month_ends(6)
    terms = FeeTerms(performance_rate=PHI, crystallisation="quarterly")
    run = FundAdministrator(terms, method, dealing="monthly", crystallise_at_end=True).run(
        dates, [0, *(D(r) for r in rets)], [sub("A", dates[0], 1_000_000)]
    )
    assert_invariants(run)
    phi, g, hwm = Fraction(1, 5), Fraction(100), Fraction(100)
    booked, accrued = [Fraction(0)], [Fraction(0)]
    for k, r in enumerate(rets, start=1):
        g *= 1 + Fraction(r)
        fee = Fraction(0)
        if k % 3 == 0 and g > hwm:
            fee = phi * (g - hwm)
            g -= fee
            hwm = g
        booked.append(fee * 10_000)
        accrued.append(phi * max(Fraction(0), g - hwm) * 10_000)
    for k in range(1, len(dates)):
        s = run.statement("A", dates[k - 1], dates[k])
        assert abs(s.performance_fee_booked - dec(booked[k])) < TOL, k
        assert abs(s.performance_fee_accrual - dec(accrued[k] - accrued[k - 1])) < TOL, k
        assert abs(s.accrued_performance_fee - dec(accrued[k])) < TOL, k
        assert abs(s.reconciliation_delta) < TOL, k
    # February holds 31,000 of hypothetical fee; the March loss reverses it and nothing is booked
    assert abs(run.statement("A", dates[0], dates[2]).performance_fee_accrual - 31_000) < TOL
    q1 = run.statement("A", dates[0], dates[3])
    assert q1.performance_fee_booked == 0 and q1.performance_fee == 0
    whole = run.statement("A")
    assert abs(whole.performance_fee_booked - dec(sum(booked))) < TOL
    assert whole.accrued_performance_fee == 0


@pytest.mark.parametrize(
    ("method", "convention"),
    [("series", "trinity"), ("equalisation_shares", "trinity"),
     ("equalisation_shares", "crowe"), ("equalisation_factor", "trinity")],
)  # fmt: skip
def test_premium_and_deficit_entrants_are_booked_their_own_fee_within_one_share_quantum(
    method, convention
):
    # A enters at the HWM (100), C below it (90), B above it (117); the year closes at 128.7.
    # Oracle (partnership accounting): each investor pays phi on its own gain from its entry.
    dates = month_ends(3)
    terms = FeeTerms(performance_rate=PHI, crystallisation="annual")
    orders = [sub("A", dates[0], 100_000), sub("C", dates[1], 90_000),
              sub("B", dates[2], 117_000)]  # fmt: skip
    run = FundAdministrator(
        terms, method, convention=convention, dealing="monthly", crystallise_at_end=True
    ).run(dates, [0, D("-0.1"), D("0.3"), D("0.1")], orders)
    assert_invariants(run)
    phi, end, hwm = Fraction(1, 5), Fraction(1287, 10), Fraction(100)
    entry = {"A": Fraction(100), "C": Fraction(90), "B": Fraction(117)}
    shares = {"A": Fraction(1000), "C": Fraction(1000), "B": Fraction(1000)}
    if method == "equalisation_factor":
        # the deficit entrant also pays a deposit of phi * (HWM - entry) per share
        price = entry["C"] + phi * (hwm - entry["C"])
        shares["C"] = Fraction(math.floor(Fraction(90_000) / price * 1000), 1000)
    quantum = D("0.001") * dec(end - phi * (end - hwm))  # one share at the post-fee NAV
    total = D(0)
    for inv in entry:
        s = run.statement(inv)
        want = dec(phi * shares[inv] * (end - entry[inv]))
        assert abs(s.performance_fee_booked - want) <= quantum, (inv, s.performance_fee_booked)
        assert s.accrued_performance_fee == 0 and abs(s.reconciliation_delta) < TOL
        total += s.performance_fee_booked
    assert abs(total - run.fees_by_kind()["performance_crystallised"]) < TOL


@pytest.mark.parametrize(
    ("method", "convention"),
    [("series", "trinity"), ("equalisation_shares", "trinity"),
     ("equalisation_shares", "crowe"), ("equalisation_factor", "trinity")],
)  # fmt: skip
def test_premium_entrant_below_its_entry_pays_nothing_until_it_recovers(method, convention):
    # Reviewer 05 case A4c: A at 100, B at 120 (above the HWM), year 1 ends at 110, year 2 at
    # 125. Oracle: each investor's own HWM per unit, a fee only at the two year ends.
    dates = [date(2023, 12, 29), date(2024, 6, 28), date(2024, 12, 31), date(2025, 12, 31)]
    terms = FeeTerms(performance_rate=PHI, crystallisation="annual")
    orders = [sub("A", dates[0], 100_000), sub("B", dates[1], 120_000)]
    run = FundAdministrator(terms, method, convention=convention, crystallise_at_end=True).run(
        dates, gross_index=[100, 120, 110, 125], orders=orders
    )
    assert_invariants(run)

    def own_hwm_fees(entry, levels):
        value = hwm = Fraction(entry)
        fees = []
        for prev, level in zip(levels, levels[1:], strict=False):
            value *= Fraction(level, prev)
            fee = Fraction(1, 5) * max(Fraction(0), value - hwm)
            value -= fee
            hwm = value if fee else hwm
            fees.append(fee * 1000)  # 1,000 units each
        return fees

    want = {"A": own_hwm_fees(100, [100, 110, 125]), "B": own_hwm_fees(120, [120, 110, 125])}
    assert want["B"][0] == 0 and want["B"][1] == 1000
    quantum = D("0.001") * 120  # one share at the highest post-fee NAV
    for inv, (year1, year2) in want.items():
        y1, y2 = run.statement(inv, dates[1], dates[2]), run.statement(inv, dates[2], dates[3])
        assert abs(y1.performance_fee_booked - dec(year1)) <= quantum, (inv, 1)
        assert abs(y2.performance_fee_booked - dec(year2)) <= quantum, (inv, 2)


@pytest.mark.parametrize("method", METHODS)
def test_partial_exits_book_the_fee_on_the_redeemed_shares_only(method):
    # A redeems 40 % and B 30,000 of cash at GAV 120 (HWM 100, NAV 116); the rest is crystallised
    # at 126. Oracle: phi * (GAV - 100) on the shares each event removes.
    dates = month_ends(2)
    terms = FeeTerms(performance_rate=PHI, crystallisation="annual")
    orders = [sub("A", dates[0], 100_000), sub("B", dates[0], 100_000),
              red("A", dates[1], fraction=0.4), red("B", dates[1], amount=30_000)]  # fmt: skip
    run = FundAdministrator(terms, method, dealing="monthly", crystallise_at_end=True).run(
        dates, [0, D("0.2"), D("0.05")], orders
    )
    assert_invariants(run)
    out_b = Fraction(30_000, 116)
    want = {
        "A": (Fraction(4) * 400, Fraction(26, 5) * 600),
        "B": (Fraction(4) * out_b, Fraction(26, 5) * (1000 - out_b)),
    }
    quantum = D("0.001") * 126
    exits = {t.investor: t for t in run.transactions if t.kind == "redeem"}
    for inv, (on_exit, at_end) in want.items():
        s = run.statement(inv)
        assert abs(exits[inv].fee_paid - dec(on_exit)) <= quantum, inv
        assert abs(s.performance_fee_booked - dec(on_exit + at_end)) <= quantum, inv
        assert s.accrued_performance_fee == 0 and abs(s.reconciliation_delta) < TOL
    assert abs(exits["A"].cash + 46_400) < TOL  # 400 shares at NAV 116
