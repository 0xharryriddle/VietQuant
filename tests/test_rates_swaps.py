"""Swap legs, annuity, par and forward swap rates, DV01 and forward rate agreements."""

import math
from datetime import date, datetime

import pytest

from vietquant.rates.curves import ParInstrument, ZeroCurve, bootstrap_curve
from vietquant.rates.swaps import (
    annuity,
    fixed_leg_pv,
    floating_leg_pv,
    forward_rate_dates,
    forward_swap_rate,
    fra_value,
    par_swap_rate,
    payment_times,
    simple_forward_rate,
    swap_dv01,
    swap_value,
)

CURVE = ZeroCurve(
    (0.0, 0.5, 1.0, 2.0, 5.0, 10.0),
    (0.028, 0.030, 0.032, 0.035, 0.040, 0.043),
    extrapolation="flat_forward",
)
FLAT = ZeroCurve((0.0, 30.0), (0.04, 0.04))


def test_payment_times():
    assert payment_times(2.0, 2) == [0.5, 1.0, 1.5, 2.0]
    assert payment_times(5.0, 1, start=2.0) == [3.0, 4.0, 5.0]
    # 1.25 years of semi-annual payments: a short first period of 0.25
    assert payment_times(1.25, 2) == [0.25, 0.75, 1.25]
    assert payment_times(0.1, 4) == [0.1]
    with pytest.raises(ValueError, match="maturity must be greater than start"):
        payment_times(1.0, 2, start=1.0)
    with pytest.raises(ValueError, match="frequency must be a positive integer"):
        payment_times(1.0, 0)
    with pytest.raises(ValueError, match="start must be non-negative"):
        payment_times(1.0, 1, start=-0.5)


def test_simple_forward_rate():
    # closed form on a flat continuously compounded curve: F = (e^(r tau) - 1) / tau
    assert simple_forward_rate(FLAT, 1.0, 1.5) == pytest.approx(math.expm1(0.02) / 0.5, abs=1e-14)
    # identity: investing to t1 and then at the forward equals investing to t2
    f = simple_forward_rate(CURVE, 2.0, 3.5)
    assert CURVE.discount(2.0) / (1 + 1.5 * f) == pytest.approx(CURVE.discount(3.5), abs=1e-15)
    assert f == pytest.approx(CURVE.forward(2.0, 3.5, compounding="simple"), abs=1e-15)
    with pytest.raises(ValueError, match="t2 must be greater than t1"):
        simple_forward_rate(CURVE, 2.0, 1.0)
    with pytest.raises(ValueError, match="t1 must be non-negative"):
        simple_forward_rate(CURVE, -1.0, 1.0)
    with pytest.raises(ValueError, match="curve must provide"):
        simple_forward_rate(object(), 1.0, 2.0)  # type: ignore[arg-type]


def test_forward_rate_dates():
    val, start, end = date(2025, 1, 15), date(2025, 7, 15), date(2025, 10, 15)
    t1, t2 = 181 / 365, 273 / 365
    ratio = CURVE.discount(t1) / CURVE.discount(t2)
    # definition: curve times ACT/365F, accrual in the requested day count
    assert forward_rate_dates(CURVE, val, start, end) == pytest.approx(
        (ratio - 1) / (92 / 360), abs=1e-15
    )
    act365 = forward_rate_dates(CURVE, val, start, end, convention="ACT/365F")
    assert act365 == pytest.approx(simple_forward_rate(CURVE, t1, t2), abs=1e-14)
    # identity: the same interest quoted on 360 and 365 days differs by the ratio 360 / 365
    assert forward_rate_dates(CURVE, val, start, end) == pytest.approx(
        act365 * 360 / 365, abs=1e-15
    )
    with pytest.raises(ValueError, match="end must be after start"):
        forward_rate_dates(CURVE, val, end, start)
    with pytest.raises(ValueError, match="start must not be before valuation"):
        forward_rate_dates(CURVE, start, val, end)
    with pytest.raises(ValueError, match="datetime.date"):
        forward_rate_dates(CURVE, val, start, 1.0)  # type: ignore[arg-type]
    # a datetime counts as its calendar date (comparing it with a date used to raise TypeError)
    stamped = forward_rate_dates(CURVE, datetime(2025, 1, 15, 16, 0), start, end)
    assert stamped == pytest.approx((ratio - 1) / (92 / 360), abs=1e-15)


def test_fra_value():
    f = simple_forward_rate(CURVE, 1.0, 1.5)
    # zero at the forward rate; payer and receiver are opposite
    assert fra_value(CURVE, 1.0, 1.5, f) == pytest.approx(0.0, abs=1e-17)
    payer = fra_value(CURVE, 1.0, 1.5, 0.03, notional=1e6)
    assert payer == -fra_value(CURVE, 1.0, 1.5, 0.03, notional=1e6, position="receiver")
    # replication: receive 1 at t1, pay 1 + K tau at t2
    replication = 1e6 * (CURVE.discount(1.0) - (1 + 0.03 * 0.5) * CURVE.discount(1.5))
    assert payer == pytest.approx(replication, abs=1e-9)
    assert payer > 0.0  # the forward is above 3%
    with pytest.raises(ValueError, match="position must be"):
        fra_value(CURVE, 1.0, 1.5, 0.03, position="long")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strike must be a finite"):
        fra_value(CURVE, 1.0, 1.5, math.nan)


def test_annuity_and_legs():
    # closed form on a flat curve
    expected = sum(0.5 * math.exp(-0.04 * 0.5 * k) for k in range(1, 11))
    assert annuity(FLAT, 5.0, frequency=2) == pytest.approx(expected, abs=1e-14)
    assert fixed_leg_pv(FLAT, 0.03, 5.0, frequency=2, notional=100.0) == pytest.approx(
        3.0 * expected, abs=1e-12
    )
    # forward-starting annuity is the difference of two spot annuities
    assert annuity(CURVE, 7.0, start=2.0) == pytest.approx(
        annuity(CURVE, 7.0) - annuity(CURVE, 2.0), abs=1e-14
    )
    # identity: the floating leg telescopes to P(start) - P(maturity) for every frequency
    for freq in (1, 2, 4, 12):
        assert floating_leg_pv(CURVE, 5.0, frequency=freq) == pytest.approx(
            1.0 - CURVE.discount(5.0), abs=1e-14
        )
        assert floating_leg_pv(
            CURVE, 7.0, frequency=freq, start=2.0, notional=50.0
        ) == pytest.approx(50.0 * (CURVE.discount(2.0) - CURVE.discount(7.0)), abs=1e-12)
    # a short first period accrues for its own length
    assert annuity(FLAT, 1.25, frequency=2) == pytest.approx(
        0.25 * math.exp(-0.01) + 0.5 * math.exp(-0.03) + 0.5 * math.exp(-0.05), abs=1e-15
    )


def test_par_swap_rate_hand_calculation():
    # Hand calculation: zero rates 5.0%, 5.8%, 6.4%, 6.8% (continuous) at 0.5, 1, 1.5, 2
    # years give discount factors d_i = exp(-z_i t_i).  The semi-annual par coupon c solves
    # (c / 2) (d_1 + d_2 + d_3 + d_4) + d_4 = 1, so c = 2 (1 - d_4) / sum(d) = 6.87%.
    # On one curve the par swap rate is that par yield.
    zeros = (0.05, 0.058, 0.064, 0.068)
    times = (0.5, 1.0, 1.5, 2.0)
    d = [math.exp(-z * t) for z, t in zip(zeros, times, strict=True)]
    par = 2 * (1 - d[3]) / sum(d)
    assert round(100 * par, 2) == 6.87
    curve = ZeroCurve(times, zeros)
    assert par_swap_rate(curve, 2.0, frequency=2) == pytest.approx(par, abs=1e-15)


def test_par_swap_rate_identities():
    for freq, start in ((1, 0.0), (2, 0.0), (4, 1.0), (2, 3.0)):
        s = par_swap_rate(CURVE, 8.0, frequency=freq, start=start)
        # definition: the par rate gives the swap zero value
        assert swap_value(CURVE, s, 8.0, frequency=freq, start=start) == pytest.approx(
            0.0, abs=1e-15
        )
        # value = notional * (S - K) * annuity
        a = annuity(CURVE, 8.0, frequency=freq, start=start)
        assert swap_value(
            CURVE, 0.03, 8.0, frequency=freq, start=start, notional=100.0
        ) == pytest.approx(100.0 * (s - 0.03) * a, abs=1e-12)
    assert forward_swap_rate(CURVE, 3.0, 5.0, frequency=2) == par_swap_rate(
        CURVE, 8.0, frequency=2, start=3.0
    )
    # flat continuously compounded curve: annual par rate is e^r - 1 for every maturity
    assert par_swap_rate(FLAT, 7.0) == pytest.approx(math.expm1(0.04), abs=1e-14)
    assert forward_swap_rate(FLAT, 2.0, 6.0) == pytest.approx(math.expm1(0.04), abs=1e-14)


def test_par_swap_rate_round_trips_bootstrap_quotes():
    quotes = {1.0: 0.031, 2.0: 0.033, 3.0: 0.035, 5.0: 0.038, 7.0: 0.040, 10.0: 0.042}
    curve = bootstrap_curve([ParInstrument("swap", m, s, 1) for m, s in quotes.items()])
    for m, s in quotes.items():
        assert par_swap_rate(curve, m) == pytest.approx(s, abs=1e-10)


def test_swap_value_positions_and_float_frequency():
    payer = swap_value(CURVE, 0.035, 6.0, frequency=1, notional=1e6)
    receiver = swap_value(CURVE, 0.035, 6.0, frequency=1, notional=1e6, position="receiver")
    assert payer == -receiver
    assert payer == pytest.approx(
        floating_leg_pv(CURVE, 6.0, notional=1e6) - fixed_leg_pv(CURVE, 0.035, 6.0, notional=1e6),
        abs=1e-9,
    )
    # on one curve the floating frequency does not change the value
    assert swap_value(CURVE, 0.035, 6.0, float_frequency=4, notional=1e6) == pytest.approx(
        payer, abs=1e-8
    )
    with pytest.raises(ValueError, match="position must be"):
        swap_value(CURVE, 0.035, 6.0, position="short")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rate must be a finite"):
        swap_value(CURVE, math.inf, 6.0)
    with pytest.raises(ValueError, match="tenor must be positive"):
        forward_swap_rate(CURVE, 1.0, 0.0)


def test_swap_dv01_against_analytic_derivative():
    # flat curve at r: V(r) = 1 - e^(-r T) - K sum_i tau e^(-r t_i), so
    # dV/dr = T e^(-r T) + K sum_i tau t_i e^(-r t_i)
    k, mat, r = 0.035, 10.0, 0.04
    times = [0.5 * i for i in range(1, 21)]
    deriv = mat * math.exp(-r * mat) + k * sum(0.5 * t * math.exp(-r * t) for t in times)
    dv = swap_dv01(FLAT, k, mat, frequency=2, notional=1e6)
    # central difference with a 1 bp bump: relative error O(bump^2 * T^2) ~ 1e-6
    assert dv == pytest.approx(1e6 * deriv * 1e-4, rel=2e-6)
    assert dv > 0.0
    assert swap_dv01(FLAT, k, mat, frequency=2, notional=1e6, position="receiver") == -dv
    # a smaller bump converges to the derivative
    assert swap_dv01(FLAT, k, mat, frequency=2, notional=1e6, bump=1e-6) == pytest.approx(
        1e6 * deriv * 1e-4, rel=1e-9
    )
    with pytest.raises(ValueError, match="bump must be positive"):
        swap_dv01(FLAT, k, mat, bump=-1e-4)
    with pytest.raises(ValueError, match="curve must be a ZeroCurve"):
        swap_dv01(object(), k, mat)  # type: ignore[arg-type]
