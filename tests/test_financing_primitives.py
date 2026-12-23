"""Financing, settlement-ledger and margin primitives against closed forms."""

from __future__ import annotations

import random
from datetime import date
from decimal import ROUND_CEILING
from decimal import Decimal as D

import pytest

from vietquant.backtest.financing import (
    CashSettlement,
    Financing,
    FundingSchedule,
    RateSeries,
    SettlementLedger,
    accrual,
)
from vietquant.backtest.margin import (
    MarginItem,
    MarginPolicy,
    assess,
    plan_liquidation,
)
from vietquant.core.domain import Side

NS_HOUR = 3_600_000_000_000


# ------------------------------------------------------------------------------- rates


def test_accrual_is_simple_interest_on_calendar_days() -> None:
    assert accrual(D(1000), D("0.12"), 10, 365) == D(1000) * D("0.12") * 10 / 365
    assert accrual(D(1000), D("0.12"), 10, 360) == D(1000) * D("0.12") * 10 / 360
    assert accrual(D(1000), D("0.12"), 0) == 0
    with pytest.raises(ValueError, match="basis"):
        accrual(D(1), D(1), 1, 364)


def test_rate_series_is_a_step_function_of_dates() -> None:
    series = RateSeries({date(2026, 1, 10): "0.05", date(2026, 2, 1): "0.07"}, default="0.01")
    assert series.at(date(2026, 1, 9)) == D("0.01")
    assert series.at(date(2026, 1, 10)) == D("0.05")
    assert series.at(date(2026, 1, 31)) == D("0.05")
    assert series.at(date(2026, 2, 1)) == D("0.07")
    assert RateSeries("0.03").at(date(1999, 1, 1)) == D("0.03")
    assert RateSeries().is_zero and not series.is_zero


def test_financing_rejects_negative_rates_and_bad_day_counts() -> None:
    with pytest.raises(ValueError, match="nonnegative"):
        Financing(margin_apr=RateSeries("-0.01"))
    with pytest.raises(ValueError, match="day_count"):
        Financing(day_count=364)
    with pytest.raises(ValueError, match="day_count"):
        CashSettlement(day_count=364)
    with pytest.raises(ValueError, match="nonnegative"):
        CashSettlement(advance_fee_apr=D(-1))
    fin = Financing(borrow={"A": RateSeries("0.04")}, default_borrow=RateSeries("0.02"))
    assert fin.borrow_rate("A", date(2026, 1, 1)) == D("0.04")
    assert fin.borrow_rate("B", date(2026, 1, 1)) == D("0.02")
    assert fin.shortable("A", date(2026, 1, 1)) is None


# ----------------------------------------------------------------------------- funding


def test_funding_events_fall_on_interval_boundaries() -> None:
    schedule = FundingSchedule({8 * NS_HOUR: D("0.0003")}, rate=D("0.0001"), interval_hours=8)
    # (7h, 17h] contains 8h and 16h
    got = schedule.events(7 * NS_HOUR, 17 * NS_HOUR)
    assert got == [(8 * NS_HOUR, D("0.0003")), (16 * NS_HOUR, D("0.0001"))]
    # the lower bound is exclusive, the upper inclusive
    assert schedule.events(8 * NS_HOUR, 16 * NS_HOUR) == [(16 * NS_HOUR, D("0.0001"))]
    assert schedule.events(17 * NS_HOUR, 23 * NS_HOUR) == []
    with pytest.raises(ValueError, match="divide 24"):
        FundingSchedule(interval_hours=7)


# ------------------------------------------------------------------- settlement ledger


def test_settlement_ledger_releases_lots_when_due() -> None:
    ledger = SettlementLedger()
    ledger.add(date(2026, 3, 5), D(100))
    ledger.add(date(2026, 3, 9), D(50))
    assert ledger.unsettled == 150 and ledger.next_due == date(2026, 3, 5)
    ledger.release(date(2026, 3, 4))
    assert ledger.unsettled == 150
    ledger.release(date(2026, 3, 5))  # due on the day itself
    assert ledger.unsettled == 50 and ledger.next_due == date(2026, 3, 9)


def test_advance_plan_solves_the_fee_equation_exactly() -> None:
    """Drawing d from a lot with fee fraction f yields d(1 - f): d = need / (1 - f), fee = d f."""
    ledger = SettlementLedger()
    ledger.add(date(2026, 3, 10), D(1000))
    f = D("0.12") * 4 / 365
    draws, left = ledger.plan(D(500), lambda due: f)
    assert left == 0 and len(draws) == 1
    _, drawn, fee = draws[0]
    assert drawn == D(500) / (1 - f)
    assert fee == drawn * f
    assert drawn - fee == pytest.approx(D(500), abs=D("1e-20"))
    ledger.apply(draws)
    assert ledger.unsettled == D(1000) - drawn


def test_advance_uses_cheapest_lot_first_and_reports_the_uncovered_rest() -> None:
    ledger = SettlementLedger()
    ledger.add(date(2026, 3, 12), D(100))  # dearer: settles later
    ledger.add(date(2026, 3, 6), D(100))
    fees = {date(2026, 3, 6): D("0.01"), date(2026, 3, 12): D("0.05")}
    draws, left = ledger.plan(D(150), lambda due: fees[due])
    assert [i for i, _, _ in draws] == [1, 0]  # the earlier due date first
    covered = sum((d * (1 - fees[ledger._lots[i][0]]) for i, d, _ in draws), D(0))
    assert left == 0 and covered == pytest.approx(D(150), abs=D("1e-20"))
    draws, left = ledger.plan(D(1000), lambda due: fees[due])
    assert left > 0  # 100 * 0.99 + 100 * 0.95 = 194 is all there is
    assert left == D(1000) - D(194)


# --------------------------------------------------------------------------- margin


def _long(symbol: str, q: str, mark: str, avg: str, m: str, lot: str = "1") -> MarginItem:
    quantity, price = D(q), D(mark)
    return MarginItem(symbol, quantity, price, D(1), quantity * (price - D(avg)), D(m), D(lot))


def test_assess_matches_the_equity_over_value_rule() -> None:
    policy = MarginPolicy(initial=D("0.5"), maintenance=D("0.3"), warn=D("0.1"))
    item = _long("A", "2000", "100", "100", "0.3")  # V = 200000, MR = 60000
    assert assess(policy, D(60001), [item]).state == "warning"
    assert assess(policy, D(66000), [item]).state == "warning"  # 1.1 * MR, boundary included
    assert assess(policy, D(66001), [item]).state == "ok"
    assert assess(policy, D(60000), [item]).state == "call"  # equity <= MR
    assert assess(policy, D(-1), [item]).state == "call"
    assert assess(policy, D(5), []).state == "ok"
    assert assess(policy, D(66000), [item]).ratio == D("1.1")


@pytest.mark.parametrize("order", ["largest_loss", "largest_position", "pro_rata"])
def test_liquidation_restores_the_buffer_or_flattens(order: str) -> None:
    policy = MarginPolicy(initial=D("0.5"), maintenance=D("0.3"), buffer=D("0.1"), order=order)
    items = [
        _long("A", "1000", "90", "100", "0.3"),  # loss 10000, V 90000
        _long("B", "500", "200", "190", "0.3"),  # gain 5000, V 100000
        _long("C", "300", "50", "50", "0.3"),  # flat, V 15000
    ]
    value = sum(i.value for i in items)
    equity = D("0.3") * value * D("1.02")  # barely above the call level; buffer is breached
    assert assess(policy, equity, items).state in ("warning", "ok", "call")
    requests = plan_liquidation(policy, equity, items)
    assert requests and all(r.side is Side.SELL for r in requests)
    left = {i.symbol: i.quantity for i in items}
    for r in requests:
        left[r.symbol] -= r.quantity
        assert 0 <= left[r.symbol] <= {i.symbol: i.quantity for i in items}[r.symbol]
    new_items = [
        MarginItem(i.symbol, left[i.symbol], i.mark, i.multiplier, i.unrealized, i.maintenance)
        for i in items
        if left[i.symbol] != 0
    ]
    requirement = sum((i.maintenance * i.value for i in new_items), D(0))
    assert not new_items or equity >= (1 + policy.buffer) * requirement


def test_largest_loss_closes_the_biggest_loser_first_and_pro_rata_scales_all() -> None:
    items = [
        _long("A", "1000", "90", "100", "0.3"),  # unrealized -10000
        _long("B", "1000", "100", "100", "0.3"),  # 0
    ]
    equity = D(60000)  # MR = 0.3 * 190000 = 57000; target E / 1.1 = 54545.45 -> shed 2454.5
    loss = plan_liquidation(MarginPolicy(maintenance=D("0.3"), order="largest_loss"), equity, items)
    assert [r.symbol for r in loss] == ["A"]
    per_unit = D("0.3") * 90
    shed = D(57000) - equity / D("1.1")
    assert loss[0].quantity == (shed / per_unit).to_integral_value(rounding=ROUND_CEILING)
    big = plan_liquidation(
        MarginPolicy(maintenance=D("0.3"), order="largest_position"), equity, items
    )
    assert [r.symbol for r in big] == ["B"]  # 100000 > 90000
    prorata = plan_liquidation(MarginPolicy(maintenance=D("0.3"), order="pro_rata"), equity, items)
    fraction = shed / D(57000)
    assert {r.symbol: r.quantity for r in prorata} == {
        s: (D(1000) * fraction).to_integral_value(rounding=ROUND_CEILING) for s in ("A", "B")
    }


def test_nonpositive_equity_liquidates_everything_and_shorts_are_covered() -> None:
    policy = MarginPolicy()
    short = MarginItem("S", D(-50), D(10), D(1), D(-20), D("0.3"))
    requests = plan_liquidation(policy, D(-5), [_long("L", "10", "10", "10", "0.3"), short])
    assert {(r.symbol, r.side, r.quantity) for r in requests} == {
        ("L", Side.SELL, D(10)),
        ("S", Side.BUY, D(50)),
    }
    assert plan_liquidation(policy, D(10**9), [short]) == []  # healthy: nothing to do


def test_lot_rounding_never_exceeds_the_position() -> None:
    policy = MarginPolicy(maintenance=D("0.3"))
    item = _long("A", "250", "10", "10", "0.3", lot="100")
    (request,) = plan_liquidation(policy, D(-1), [item])  # all of it, odd lot included
    assert request.quantity == 250
    equity = D("0.3") * 2500 * D("1.05")
    (request,) = plan_liquidation(policy, equity, [item])
    assert request.quantity % 100 == 0 or request.quantity == 250


def _after(policy: MarginPolicy, equity: D, items: list[MarginItem], requests) -> str:
    """Margin state once ``requests`` are filled at the marks and the fee is paid."""
    closed = {r.symbol: r.quantity for r in requests}
    traded = sum((closed.get(i.symbol, D(0)) * i.mark * i.multiplier for i in items), D(0))
    left = [
        MarginItem(i.symbol, q, i.mark, i.multiplier, D(0), i.maintenance)
        for i in items
        if (q := i.quantity - closed.get(i.symbol, D(0)))
    ]
    return assess(policy, equity - policy.liquidation_fee_rate * traded, left).state


@pytest.mark.parametrize("order", ["largest_loss", "largest_position", "pro_rata"])
def test_the_plan_pays_the_liquidation_fee_out_of_what_it_frees(order: str) -> None:
    # 10,000 of stock at m = 0.4 needs 1.1 x 4,000; equity is 4,000.  One share frees 4.4 and
    # costs 0.5, so 400 / 3.9 = 103 shares (two lots); without the fee one lot looks enough
    item = _long("A", "1000", "10", "10", "0.4", lot="100")
    terms = dict(initial=D("0.5"), maintenance=D("0.4"), buffer=D("0.1"), order=order)
    free = MarginPolicy(**terms)
    charged = MarginPolicy(**terms, liquidation_fee_rate=D("0.05"))
    assert [r.quantity for r in plan_liquidation(free, D(4000), [item])] == [100]
    (request,) = plan_liquidation(charged, D(4000), [item])
    assert request.quantity == 200
    assert D(4000) - 100 >= D("1.1") * D("0.4") * 8000  # the buffer holds after the fee


@pytest.mark.parametrize("order", ["largest_loss", "largest_position", "pro_rata"])
@pytest.mark.parametrize(("equity", "sold"), [("3900", 26), ("4000", 1)])
def test_without_a_buffer_the_plan_still_ends_the_call(order: str, equity: str, sold: int) -> None:
    # equity equal to the requirement is a call, so the plan has to go one unit past it
    policy = MarginPolicy(initial=D("0.5"), maintenance=D("0.4"), buffer=D(0), order=order)
    items = [_long("A", "1000", "10", "10", "0.4")]
    assert assess(policy, D(equity), items).state == "call"
    requests = plan_liquidation(policy, D(equity), items)
    assert [r.quantity for r in requests] == [sold]
    assert _after(policy, D(equity), items, requests) != "call"


@pytest.mark.parametrize("order", ["largest_loss", "largest_position", "pro_rata"])
def test_a_fee_above_the_relief_closes_the_whole_position(order: str) -> None:
    # closing a unit at m = 0.02 and b = 0.1 frees 2.2% of its value and costs 3%
    policy = MarginPolicy(
        initial=D("0.02"), maintenance=D("0.02"), order=order, liquidation_fee_rate=D("0.03")
    )
    items = [_long("A", "1000", "10", "10", "0.02", lot="100")]
    requests = plan_liquidation(policy, D(200), items)
    assert [r.quantity for r in requests] == [1000]


def test_random_books_leave_the_call_after_the_plan_and_its_fee() -> None:
    rng = random.Random(12)
    partial = 0
    for case in range(600):
        m = D(rng.choice(["0.1", "0.3", "0.5"]))
        policy = MarginPolicy(
            initial=D(1),
            maintenance=m,
            buffer=D(rng.choice(["0", "0.05", "0.3"])),
            order=rng.choice(["largest_loss", "largest_position", "pro_rata"]),
            liquidation_fee_rate=D(rng.choice(["0", "0.004", "0.02"])),
        )
        items = [
            _long(name, str(rng.randint(1, 40) * 10), str(rng.randint(5, 90)), "50", str(m), "10")
            for name in "ABC"[: rng.randint(1, 3)]
        ]
        requirement = sum((i.maintenance * i.value for i in items), D(0))
        equity = requirement * D(rng.randint(60, 100)) / 100
        requests = plan_liquidation(policy, equity, items)
        closed = {r.symbol: r.quantity for r in requests}
        whole = all(closed.get(i.symbol) == i.quantity for i in items)
        partial += not whole
        assert whole or _after(policy, equity, items, requests) != "call", case
    assert partial > 300


def test_margin_policy_validation_and_rule_margins() -> None:
    with pytest.raises(ValueError, match="maintenance must not exceed initial"):
        MarginPolicy(initial=D("0.2"), maintenance=D("0.3"))
    with pytest.raises(ValueError, match="order"):
        MarginPolicy(order="random")
    policy = MarginPolicy(
        initial=D("0.5"), maintenance=D("0.3"), futures_maintenance_ratio=D("0.8")
    )
    assert policy.rates(None) == (D("0.5"), D("0.3"))
    assert policy.rates(D("0.17")) == (D("0.17"), D("0.17") * D("0.8"))
