"""Cost-of-carry forwards: hand calculations, round trips and arbitrage replication."""

import math

import pytest

from vietquant.derivatives.forwards import (
    ArbitrageBounds,
    IndexFairValue,
    annualised_carry,
    arbitrage_bounds,
    basis,
    forward_price,
    forward_price_discrete,
    forward_value,
    implied_dividend_yield,
    implied_repo_rate,
    index_futures_fair_value,
)
from vietquant.fund.relative_value import annualised_basis

# The expected values below are hand calculations: each comment writes out the arithmetic, and
# the frozen number is that arithmetic evaluated to 7 significant digits.  The cases are textbook
# cost-of-carry exercises of the kind in Hull's chapter on forward and futures prices; no number
# is quoted from the book.


def test_forward_no_income():
    # 40 e^(0.05 * 0.25) = 40 * 1.0125785 = 40.50314
    assert forward_price(40.0, 0.25, 0.05) == pytest.approx(40.50314, abs=5e-6)
    # 930 e^(0.06 * 4/12) = 930 * 1.0202013 = 948.7872
    assert forward_price(930.0, 4 / 12, 0.06) == pytest.approx(948.7872, abs=5e-5)
    assert forward_price(930.0, 0.0, 0.06) == 930.0


def test_forward_known_income():
    # asset at 900, cash flow of 40 in 4 months discounted at 3%, 9-month forward at 4%:
    # I = 40 e^(-0.03 * 4/12) = 40 * 0.9900498 = 39.60199
    # F = (900 - 39.60199) e^(0.04 * 0.75) = 860.39801 * 1.0304545 = 886.6010
    f = forward_price_discrete(900.0, 0.75, 0.04, [(4 / 12, 40.0)], dividend_rates=[0.03])
    assert f == pytest.approx(886.6010, abs=5e-5)
    # a flat curve is the default: the same as passing r for each dividend
    flat = forward_price_discrete(900.0, 0.75, 0.04, [(4 / 12, 40.0)])
    assert flat == forward_price_discrete(
        900.0, 0.75, 0.04, [(4 / 12, 40.0)], dividend_rates=[0.04]
    )
    # no cash flows: the continuous formula
    assert forward_price_discrete(900.0, 0.75, 0.04) == pytest.approx(
        forward_price(900.0, 0.75, 0.04), abs=1e-12
    )
    # replication: buy the asset with two loans, one repaid by the dividend, one at delivery
    loan_div = 40.0 * math.exp(-0.03 * 4 / 12)  # repaid by the 40 received in 4 months
    assert (900.0 - loan_div) * math.exp(0.04 * 0.75) == pytest.approx(f, abs=1e-10)


def test_forward_known_yield_and_index():
    # income of 2% of the price every 6 months is a continuous yield of 2 ln(1.02) = 0.0396053;
    # 25 e^((0.10 - 0.0396053) * 0.5) = 25 * 1.0306579 = 25.76645
    q = 2.0 * math.log(1.02)
    assert q == pytest.approx(0.0396053, abs=5e-8)
    assert forward_price(25.0, 0.5, 0.10, q) == pytest.approx(25.76645, abs=5e-6)
    # index 1,300, r = 5%, dividend yield 1%, 3 months: 1300 e^(0.04 * 0.25) = 1300 * 1.0100502
    # = 1313.065
    assert forward_price(1300.0, 0.25, 0.05, 0.01) == pytest.approx(1313.065, abs=5e-4)


def test_forward_storage_cost_and_convenience_yield():
    # spot 450, storage cost of 2 paid in one year, r = 7%:
    # U = 2 e^(-0.07) = 1.864788, F = (450 + 1.864788) e^(0.07) = 451.864788 * 1.0725082 = 484.6287
    # (equivalently 450 e^(0.07) + 2: the cost is paid at delivery)
    f = forward_price_discrete(450.0, 1.0, 0.07, storage_costs=[(1.0, 2.0)])
    assert f == pytest.approx(484.6287, abs=5e-5)
    assert f == pytest.approx(450.0 * math.exp(0.07) + 2.0, abs=1e-10)
    # storage as a rate u and convenience yield y: F = S e^((r + u - y) T)
    assert forward_price(450.0, 1.0, 0.07, storage=0.01, convenience=0.03) == pytest.approx(
        450.0 * math.exp(0.05), abs=1e-12
    )
    # the convenience yield offsets the same amount of storage or financing
    assert forward_price(450.0, 1.0, 0.07, storage=0.02, convenience=0.02) == pytest.approx(
        forward_price(450.0, 1.0, 0.07), abs=1e-12
    )


def test_value_of_forward_contract():
    # long forward, 6 months left, r = 10%, S = 25, delivery price 24:
    # F = 25 e^(0.05) = 26.28178, f = (26.28178 - 24) e^(-0.05) = 2.28178 * 0.9512294 = 2.170494
    fwd = forward_price(25.0, 0.5, 0.10)
    assert fwd == pytest.approx(26.28178, abs=5e-6)
    assert forward_value(fwd, 24.0, 0.5, 0.10) == pytest.approx(2.170494, abs=5e-7)
    # identity: f = S - K e^(-rT) for an asset without income; the short side is the negative
    assert forward_value(fwd, 24.0, 0.5, 0.10) == pytest.approx(
        25.0 - 24.0 * math.exp(-0.05), abs=1e-12
    )
    assert forward_value(fwd, 24.0, 0.5, 0.10, position="short") == -forward_value(
        fwd, 24.0, 0.5, 0.10
    )
    # a contract struck at today's forward is worth nothing
    assert forward_value(fwd, fwd, 0.5, 0.10) == 0.0


def test_implied_repo_round_trip():
    # price -> implied rate -> price, with a continuous yield and with cash dividends
    for r in (-0.01, 0.0, 0.045, 0.12):
        f = forward_price(100.0, 0.4, r, 0.02)
        assert implied_repo_rate(100.0, f, 0.4, 0.02) == pytest.approx(r, abs=1e-13)
        divs = [(0.1, 1.2), (0.3, 0.8)]
        f = forward_price_discrete(100.0, 0.4, r, divs)
        implied = implied_repo_rate(100.0, f, 0.4, dividends=divs)
        assert implied == pytest.approx(r, abs=1e-12)
        assert forward_price_discrete(100.0, 0.4, implied, divs) == pytest.approx(f, abs=1e-10)
    # the asset with a 40 cash flow again, flat curve: the rate that prices its forward
    f = forward_price_discrete(900.0, 0.75, 0.04, [(4 / 12, 40.0)])
    assert implied_repo_rate(900.0, f, 0.75, dividends=[(4 / 12, 40.0)]) == pytest.approx(
        0.04, abs=1e-12
    )


def test_implied_dividend_yield_round_trip():
    for q in (-0.01, 0.0, 0.03):
        f = forward_price(1300.0, 0.25, 0.05, q)
        assert implied_dividend_yield(1300.0, f, 0.25, 0.05) == pytest.approx(q, abs=1e-13)
    # the index case backwards: 1,313.065 at r = 5% implies a 1% yield (the price is rounded to
    # 0.0005, which moves the yield by at most 0.0005 / 1300 / 0.25 = 1.6e-6)
    assert implied_dividend_yield(1300.0, 1313.065, 0.25, 0.05) == pytest.approx(0.01, abs=2e-6)
    # repo rate and dividend yield are the two readings of the same carry
    assert implied_repo_rate(1300.0, 1313.065, 0.25, 0.01) - 0.05 == pytest.approx(
        0.01 - implied_dividend_yield(1300.0, 1313.065, 0.25, 0.05), abs=1e-14
    )


def test_basis_and_carry_match_fund_relative_value():
    spot, fut, days = 1250.0, 1262.5, 45
    t = days / 365.0
    assert basis(spot, fut) == 12.5
    assert basis(fut, spot) == -12.5  # backwardation is negative
    # same definition and sign as fund.relative_value.annualised_basis
    assert annualised_carry(spot, fut, t) == pytest.approx(
        annualised_basis(spot, fut, days), abs=1e-14
    )
    assert annualised_carry(spot, fut, t, compounding="compound") == pytest.approx(
        annualised_basis(spot, fut, days, compounding="compound"), abs=1e-13
    )
    # another day count: t is days / day_count
    assert annualised_carry(spot, fut, days / 360.0) == pytest.approx(
        annualised_basis(spot, fut, days, day_count=360.0), abs=1e-14
    )
    # the continuous carry of a fairly priced future is r - q
    fair = forward_price(spot, t, 0.05, 0.012)
    assert annualised_carry(spot, fair, t, compounding="continuous") == pytest.approx(
        0.038, abs=1e-13
    )


def test_index_futures_fair_value():
    divs = [(0.05, 2.0), (0.12, 1.5), (0.20, 3.1)]
    res = index_futures_fair_value(1300.0, 0.25, 0.05, divs)
    assert isinstance(res, IndexFairValue)
    pv = sum(d * math.exp(-0.05 * when) for when, d in divs)
    assert res.dividend_pv == pytest.approx(pv, abs=1e-10)
    assert res.fair_value == pytest.approx((1300.0 - pv) * math.exp(0.05 * 0.25), abs=1e-10)
    assert res.basis == pytest.approx(res.fair_value - 1300.0, abs=1e-12)
    assert res.carry == pytest.approx(annualised_carry(1300.0, res.fair_value, 0.25), abs=1e-14)
    # the implied yield reproduces the fair value through the continuous formula
    assert forward_price(1300.0, 0.25, 0.05, res.implied_yield) == pytest.approx(
        res.fair_value, abs=1e-9
    )
    assert implied_dividend_yield(1300.0, res.fair_value, 0.25, 0.05) == pytest.approx(
        res.implied_yield, abs=1e-14
    )
    # no dividends (a total-return index): pure financing
    none = index_futures_fair_value(1300.0, 0.25, 0.05)
    assert none.fair_value == pytest.approx(forward_price(1300.0, 0.25, 0.05), abs=1e-10)
    assert none.dividend_pv == pytest.approx(0.0, abs=1e-10)
    assert none.implied_yield == pytest.approx(0.0, abs=1e-13)
    # dividends lower the fair value one for one in present-value terms
    assert none.fair_value - res.fair_value == pytest.approx(pv * math.exp(0.05 * 0.25), abs=1e-9)


def test_arbitrage_bounds_replicate_the_trades():
    s, t, rb, rl, q, cs, cf, fee = 100.0, 0.5, 0.06, 0.04, 0.02, 0.002, 0.0005, 0.01
    b = arbitrage_bounds(s, t, rb, rl, q, spot_cost=cs, futures_cost=cf, short_fee=fee)
    assert isinstance(b, ArbitrageBounds)
    # cash and carry at the upper bound: buy e^(-qt) units (the yield is reinvested into one
    # unit at t), borrow the cost, deliver into the future net of its cost -> zero profit
    loan = s * (1.0 + cs) * math.exp(-q * t)
    assert b.upper * (1.0 - cf) - loan * math.exp(rb * t) == pytest.approx(0.0, abs=1e-12)
    # reverse cash and carry at the lower bound: short e^(-(q + fee) t) units, lend the
    # proceeds, buy one unit through the future plus its cost -> zero profit
    deposit = s * (1.0 - cs) * math.exp(-(q + fee) * t)
    assert deposit * math.exp(rl * t) - b.lower * (1.0 + cf) == pytest.approx(0.0, abs=1e-12)
    assert b.lower < b.mid_fair < b.upper
    assert b.mid_fair == pytest.approx(forward_price(s, t, 0.05, q), abs=1e-12)
    # no frictions: the band collapses onto the cost-of-carry price
    tight = arbitrage_bounds(s, t, 0.05, 0.05, q)
    assert tight.lower == pytest.approx(forward_price(s, t, 0.05, q), abs=1e-12)
    assert tight.upper == pytest.approx(tight.lower, abs=1e-12)
    # every friction widens the band
    wider = arbitrage_bounds(s, t, rb, rl, q, spot_cost=2 * cs, futures_cost=cf, short_fee=fee)
    assert wider.lower < b.lower and wider.upper > b.upper


def test_validation_errors():
    with pytest.raises(ValueError, match="spot must be positive"):
        forward_price(0.0, 1.0, 0.05)
    with pytest.raises(ValueError, match="t must be non-negative"):
        forward_price(100.0, -1.0, 0.05)
    with pytest.raises(ValueError, match="r must be a finite number"):
        forward_price(100.0, 1.0, math.nan)
    with pytest.raises(ValueError, match="dividends time must lie in"):
        forward_price_discrete(100.0, 0.5, 0.05, [(0.6, 1.0)])
    with pytest.raises(ValueError, match="dividends amount must be non-negative"):
        forward_price_discrete(100.0, 0.5, 0.05, [(0.2, -1.0)])
    with pytest.raises(ValueError, match="dividend_rates must have one rate per cash flow"):
        forward_price_discrete(100.0, 0.5, 0.05, [(0.2, 1.0)], dividend_rates=[0.03, 0.04])
    with pytest.raises(ValueError, match="present value below the spot"):
        forward_price_discrete(100.0, 0.5, 0.05, [(0.2, 150.0)])
    with pytest.raises(ValueError, match="storage_costs must contain"):
        forward_price_discrete(100.0, 0.5, 0.05, storage_costs=[(0.2, 1.0, 3.0)])
    with pytest.raises(ValueError, match="futures must be positive"):
        implied_repo_rate(100.0, 0.0, 0.5)
    with pytest.raises(ValueError, match="no implied repo rate"):
        implied_repo_rate(100.0, 1e9, 0.5, dividends=[(0.2, 1.0)])
    with pytest.raises(ValueError, match="t must be positive"):
        implied_dividend_yield(100.0, 101.0, 0.0, 0.05)
    with pytest.raises(ValueError, match="compounding must be"):
        annualised_carry(100.0, 101.0, 0.5, compounding="daily")
    with pytest.raises(ValueError, match="position must be"):
        forward_value(101.0, 100.0, 0.5, 0.05, position="flat")
    with pytest.raises(ValueError, match="lend_rate must not exceed borrow_rate"):
        arbitrage_bounds(100.0, 0.5, 0.03, 0.05)
    with pytest.raises(ValueError, match="spot_cost must lie in"):
        arbitrage_bounds(100.0, 0.5, 0.05, 0.03, spot_cost=1.0)
    with pytest.raises(ValueError, match="short_fee must be non-negative"):
        arbitrage_bounds(100.0, 0.5, 0.05, 0.03, short_fee=-0.01)
    with pytest.raises(ValueError, match="index must be positive"):
        index_futures_fair_value(-1.0, 0.25, 0.05)
