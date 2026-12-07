"""Black-76 and Bachelier prices, Greeks, implied vols, caps, floors and swaptions."""

import math

import pytest

from vietquant.derivatives.pricing import bs_price
from vietquant.rates.curves import ZeroCurve
from vietquant.rates.options import (
    bachelier_delta,
    bachelier_implied_vol,
    bachelier_price,
    bachelier_vega,
    black76_delta,
    black76_implied_vol,
    black76_price,
    black76_vega,
    cap_price,
    caplet_price,
    floor_price,
    floorlet_price,
    lognormal_vol_from_normal,
    normal_vol_from_lognormal,
    swaption_price,
)
from vietquant.rates.swaps import annuity, fra_value, simple_forward_rate, swap_value

CURVE = ZeroCurve(
    (0.0, 0.5, 1.0, 2.0, 5.0, 10.0),
    (0.028, 0.030, 0.032, 0.035, 0.040, 0.043),
    extrapolation="flat_forward",
)
STRIKES = (0.01, 0.025, 0.035, 0.05, 0.09)


# ----------------------------------------------------------------------------------- Black-76
def test_black76_futures_put_matches_quantlib():
    # QuantLib 1.44: blackFormula(Option.Put, strike=20, forward=20, stdDev=0.25*sqrt(4/12),
    # discount=exp(-0.09*4/12)) -> 1.116641456558944.
    # (1.12 agrees with the futures-option example I recall from Hull; not checked against
    # the text.)
    put = black76_price(20.0, 20.0, 4 / 12, 0.25, discount=math.exp(-0.09 * 4 / 12), kind="put")
    assert put == pytest.approx(1.116641456558944, abs=1e-14)


def test_black76_matches_quantlib_and_black_scholes():
    # QuantLib 1.44: blackFormula(Option.Call / Put, strike=0.035, forward=0.03,
    # stdDev=0.2*sqrt(2.5), discount=0.9)
    assert black76_price(0.03, 0.035, 2.5, 0.2, discount=0.9) == pytest.approx(
        0.0018483233653627904, abs=1e-16
    )
    assert black76_price(0.03, 0.035, 2.5, 0.2, discount=0.9, kind="put") == pytest.approx(
        0.006348323365362796, abs=1e-16
    )
    # independent method in the repo: Black-Scholes with dividend yield q = r has forward S
    r, t = 0.03, 1.7
    for kind in ("call", "put"):
        assert black76_price(100.0, 110.0, t, 0.3, discount=math.exp(-r * t), kind=kind) == (
            pytest.approx(bs_price(100.0, 110.0, t, r, 0.3, r, kind), abs=1e-12)
        )


def test_black76_parity_and_limits():
    d = 0.93
    for k in STRIKES:
        c = black76_price(0.035, k, 3.0, 0.25, discount=d)
        p = black76_price(0.035, k, 3.0, 0.25, discount=d, kind="put")
        # put-call parity: C - P = D (F - K)
        assert c - p == pytest.approx(d * (0.035 - k), abs=1e-12)
        # zero volatility and zero expiry give the discounted intrinsic value
        assert black76_price(0.035, k, 3.0, 0.0, discount=d) == d * max(0.035 - k, 0.0)
        assert black76_price(0.035, k, 0.0, 0.4, discount=d, kind="put") == d * max(k - 0.035, 0)
        # small volatility converges to intrinsic (the at-the-money time value is
        # D F vol sqrt(T / 2 pi) = 2e-8 here); the price never falls below it
        assert black76_price(0.035, k, 3.0, 1e-6, discount=d) == pytest.approx(
            d * max(0.035 - k, 0.0), abs=1e-7
        )
        assert c >= d * max(0.035 - k, 0.0)
    # homogeneity of degree one in (F, K)
    assert black76_price(70.0, 80.0, 2.0, 0.3) == pytest.approx(
        1e3 * black76_price(0.07, 0.08, 2.0, 0.3), abs=1e-12
    )


def test_black76_greeks_match_finite_differences():
    f, t, vol, d, h = 0.035, 3.0, 0.25, 0.93, 1e-7
    for k in STRIKES:
        for kind in ("call", "put"):
            up = black76_price(f + h, k, t, vol, discount=d, kind=kind)
            dn = black76_price(f - h, k, t, vol, discount=d, kind=kind)
            assert black76_delta(f, k, t, vol, discount=d, kind=kind) == pytest.approx(
                (up - dn) / (2 * h), abs=1e-8
            )
        vu = black76_price(f, k, t, vol + 1e-6, discount=d)
        vd = black76_price(f, k, t, vol - 1e-6, discount=d)
        assert black76_vega(f, k, t, vol, discount=d) == pytest.approx((vu - vd) / 2e-6, abs=1e-9)
        # parity for deltas: call delta - put delta = discount
        assert black76_delta(f, k, t, vol, discount=d) - black76_delta(
            f, k, t, vol, discount=d, kind="put"
        ) == pytest.approx(d, abs=1e-14)
    # documented limits at zero volatility
    assert black76_delta(0.04, 0.03, 1.0, 0.0) == 1.0
    assert black76_delta(0.04, 0.03, 1.0, 0.0, kind="put") == 0.0
    assert black76_delta(0.03, 0.03, 1.0, 0.0) == 0.5
    assert black76_vega(0.04, 0.03, 1.0, 0.0) == 0.0
    assert black76_vega(0.03, 0.03, 4.0, 0.0) == pytest.approx(
        0.03 * 2.0 / math.sqrt(2 * math.pi), abs=1e-16
    )
    assert black76_vega(0.03, 0.03, 0.0, 0.2) == 0.0


def test_black76_implied_vol_round_trip_and_errors():
    for k in STRIKES:
        for kind in ("call", "put"):
            for vol in (0.05, 0.2, 0.8):
                price = black76_price(0.035, k, 2.0, vol, discount=0.95, kind=kind)
                back = black76_implied_vol(price, 0.035, k, 2.0, discount=0.95, kind=kind)
                # every result must reprice; the volatility itself is only identified
                # when the time value is above rounding (far strikes at 5% vol are not)
                assert black76_price(0.035, k, 2.0, back, discount=0.95, kind=kind) == (
                    pytest.approx(price, abs=1e-15)
                )
                intrinsic = 0.95 * max(0.035 - k if kind == "call" else k - 0.035, 0.0)
                if price - intrinsic > 1e-9:
                    assert back == pytest.approx(vol, abs=1e-8)
    intrinsic = 0.95 * (0.035 - 0.025)
    assert black76_implied_vol(intrinsic, 0.035, 0.025, 2.0, discount=0.95) == 0.0
    with pytest.raises(ValueError, match="below the discounted intrinsic value"):
        black76_implied_vol(intrinsic - 1e-6, 0.035, 0.025, 2.0, discount=0.95)
    with pytest.raises(ValueError, match="at or above the Black-76 upper bound"):
        black76_implied_vol(0.95 * 0.035, 0.035, 0.025, 2.0, discount=0.95)
    with pytest.raises(ValueError, match="at or above the Black-76 upper bound"):
        black76_implied_vol(0.5, 0.035, 0.025, 2.0, kind="put")
    with pytest.raises(ValueError, match="expiry must be positive"):
        black76_implied_vol(0.001, 0.035, 0.025, 0.0)
    with pytest.raises(ValueError, match="price must be a finite"):
        black76_implied_vol(math.nan, 0.035, 0.025, 1.0)


def test_black76_implied_vol_solves_tiny_prices():
    # regression: a far out-of-the-money price below 1e-16 used to return 0.0 because it
    # was within 1e-14 of the upper bound from the intrinsic value.  Oracle: round trip.
    # The three prices are about 5e-26, 8e-19 and 5e-11.
    for vol in (0.03, 0.0372, 0.05):
        price = black76_price(0.03, 0.04, 1.0, vol)
        assert 0.0 < price < 1e-10
        assert black76_implied_vol(price, 0.03, 0.04, 1.0) == pytest.approx(vol, rel=1e-9)
    assert black76_price(0.03, 0.04, 1.0, 0.0372) < 1e-16
    # exactly the intrinsic value still means zero volatility
    assert black76_implied_vol(0.0, 0.03, 0.04, 1.0) == 0.0
    tiny = bachelier_price(0.03, 0.04, 1.0, 0.0012)
    assert 0.0 < tiny < 1e-16
    assert bachelier_implied_vol(tiny, 0.03, 0.04, 1.0) == pytest.approx(0.0012, rel=1e-9)


def test_black76_validation_errors():
    with pytest.raises(ValueError, match="forward must be positive"):
        black76_price(0.0, 0.03, 1.0, 0.2)
    with pytest.raises(ValueError, match="strike must be positive"):
        black76_price(0.03, -0.01, 1.0, 0.2)
    with pytest.raises(ValueError, match="expiry must be non-negative"):
        black76_price(0.03, 0.03, -1.0, 0.2)
    with pytest.raises(ValueError, match="vol must be non-negative"):
        black76_vega(0.03, 0.03, 1.0, -0.2)
    with pytest.raises(ValueError, match="discount must be positive"):
        black76_delta(0.03, 0.03, 1.0, 0.2, discount=0.0)
    with pytest.raises(ValueError, match="kind must be"):
        black76_price(0.03, 0.03, 1.0, 0.2, kind="payer")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vol must be a finite"):
        black76_price(0.03, 0.03, 1.0, math.inf)


# ----------------------------------------------------------------------------------- Bachelier
def test_bachelier_matches_quantlib():
    # QuantLib 1.44: bachelierBlackFormula(Option.Call, strike=0.035, forward=0.03,
    # stdDev=0.008*sqrt(2.5), discount=0.9) and (Option.Put, strike=0.002, forward=-0.001,
    # stdDev=0.006*sqrt(1.5), discount=0.97)
    assert bachelier_price(0.03, 0.035, 2.5, 0.008, discount=0.9) == pytest.approx(
        0.0026419052493451872, abs=1e-16
    )
    assert bachelier_price(-0.001, 0.002, 1.5, 0.006, discount=0.97, kind="put") == (
        pytest.approx(0.004532401605591327, abs=1e-16)
    )


def test_bachelier_closed_form_limits_and_parity():
    # at the money the formula collapses to D * sigma * sqrt(T / (2 pi))
    atm = bachelier_price(0.02, 0.02, 4.0, 0.01, discount=0.9)
    assert atm == pytest.approx(0.9 * 0.01 * math.sqrt(4.0 / (2 * math.pi)), abs=1e-17)
    assert bachelier_price(0.02, 0.02, 4.0, 0.01, discount=0.9, kind="put") == pytest.approx(
        atm, abs=1e-17
    )
    for f in (-0.01, 0.0, 0.02):
        for k in (-0.02, 0.0, 0.015, 0.04):
            c = bachelier_price(f, k, 2.0, 0.009, discount=0.95)
            p = bachelier_price(f, k, 2.0, 0.009, discount=0.95, kind="put")
            # put-call parity: C - P = D (F - K), also for negative rates
            assert c - p == pytest.approx(0.95 * (f - k), abs=1e-12)
            assert bachelier_price(f, k, 2.0, 0.0, discount=0.95) == 0.95 * max(f - k, 0.0)
            assert bachelier_price(f, k, 0.0, 0.01, kind="put") == max(k - f, 0.0)
    # far in the money (30 standard deviations) the time value vanishes
    assert bachelier_price(0.30, 0.0, 1.0, 0.01) == pytest.approx(0.30, abs=1e-15)
    assert bachelier_price(0.30, 0.0, 1.0, 0.01, kind="put") == pytest.approx(0.0, abs=1e-15)


def test_bachelier_price_with_subnormal_volatility_is_intrinsic():
    # regression: vol = 1e-320 made (F - K) / (vol sqrt(T)) overflow and the price nan/inf.
    # Hand values: the intrinsic value max(F - K, 0) or max(K - F, 0).
    assert bachelier_price(0.03, 0.04, 1.0, 1e-320) == 0.0
    assert bachelier_price(0.05, 0.04, 1.0, 1e-320) == pytest.approx(0.01, abs=1e-17)
    assert bachelier_price(0.05, 0.04, 1.0, 1e-320, kind="put") == 0.0
    assert bachelier_price(0.03, 0.04, 1.0, 1e-320, kind="put") == pytest.approx(0.01, abs=1e-17)
    # at the money the closed form sigma sqrt(T / 2 pi) holds down to subnormal numbers
    assert bachelier_price(0.04, 0.04, 1.0, 1e-300) == pytest.approx(
        1e-300 / math.sqrt(2 * math.pi), rel=1e-12
    )
    # 41 standard deviations out of the money: the cut-off returns exactly intrinsic
    assert bachelier_price(0.0, 0.41, 1.0, 0.01) == 0.0
    assert bachelier_price(0.0, 0.39, 1.0, 0.01) >= 0.0


def test_bachelier_greeks_match_finite_differences():
    t, vol, d, h = 2.0, 0.009, 0.95, 1e-7
    for f in (-0.01, 0.02):
        for k in (-0.02, 0.015, 0.04):
            for kind in ("call", "put"):
                up = bachelier_price(f + h, k, t, vol, discount=d, kind=kind)
                dn = bachelier_price(f - h, k, t, vol, discount=d, kind=kind)
                assert bachelier_delta(f, k, t, vol, discount=d, kind=kind) == pytest.approx(
                    (up - dn) / (2 * h), abs=1e-8
                )
            vu = bachelier_price(f, k, t, vol + h, discount=d)
            vd = bachelier_price(f, k, t, vol - h, discount=d)
            assert bachelier_vega(f, k, t, vol, discount=d) == pytest.approx(
                (vu - vd) / (2 * h), abs=1e-8
            )
            assert bachelier_delta(f, k, t, vol, discount=d) - bachelier_delta(
                f, k, t, vol, discount=d, kind="put"
            ) == pytest.approx(d, abs=1e-14)
    assert bachelier_delta(0.01, 0.01, 1.0, 0.0) == 0.5
    assert bachelier_delta(0.0, 0.01, 1.0, 0.0, kind="put") == -1.0
    assert bachelier_vega(0.01, 0.01, 4.0, 0.0) == pytest.approx(
        2.0 / math.sqrt(2 * math.pi), abs=1e-16
    )
    assert bachelier_vega(0.02, 0.01, 4.0, 0.0) == 0.0


def test_bachelier_implied_vol_round_trip_and_errors():
    for f in (-0.01, 0.02):
        for k in (-0.02, 0.015, 0.04):
            for kind in ("call", "put"):
                for vol in (0.004, 0.012, 0.05):
                    price = bachelier_price(f, k, 2.0, vol, discount=0.95, kind=kind)
                    back = bachelier_implied_vol(price, f, k, 2.0, discount=0.95, kind=kind)
                    again = bachelier_price(f, k, 2.0, back, discount=0.95, kind=kind)
                    assert again == pytest.approx(price, abs=1e-15)
                    # the volatility is identified only when the time value is above rounding
                    intrinsic = 0.95 * max(f - k if kind == "call" else k - f, 0.0)
                    if price - intrinsic > 1e-9:
                        assert back == pytest.approx(vol, abs=1e-10)
    assert bachelier_implied_vol(0.95 * 0.01, 0.02, 0.01, 1.0, discount=0.95) == 0.0
    with pytest.raises(ValueError, match="below the discounted intrinsic value"):
        bachelier_implied_vol(0.009, 0.02, 0.01, 1.0)
    with pytest.raises(ValueError, match="expiry must be positive"):
        bachelier_implied_vol(0.02, 0.02, 0.01, 0.0)
    with pytest.raises(ValueError, match="forward must be a finite"):
        bachelier_price(math.nan, 0.01, 1.0, 0.01)
    with pytest.raises(ValueError, match="vol must be non-negative"):
        bachelier_price(0.01, 0.01, 1.0, -0.01)
    with pytest.raises(ValueError, match="kind must be"):
        bachelier_delta(0.01, 0.01, 1.0, 0.01, kind="cap")  # type: ignore[arg-type]


# ------------------------------------------------------------------------------ vol conversion
def test_vol_conversion_reprices_at_the_money():
    for f, vol, t in ((0.03, 0.2, 1.0), (0.05, 0.6, 10.0), (100.0, 0.35, 0.25)):
        normal = normal_vol_from_lognormal(f, vol, t)
        # repricing: the exact conversion gives the same at-the-money price in both models
        black = black76_price(f, f, t, vol)
        assert bachelier_price(f, f, t, normal) == pytest.approx(black, rel=1e-13)
        assert lognormal_vol_from_normal(f, normal, t) == pytest.approx(vol, abs=1e-10)
        # the expansion is accurate to (vol^2 T)^2 / 640 in relative terms (next series term)
        approx = normal_vol_from_lognormal(f, vol, t, method="expansion")
        bound = 1.05 * (vol * vol * t) ** 2 / 640
        assert abs(approx / normal - 1.0) <= bound
        back = lognormal_vol_from_normal(f, normal, t, method="expansion")
        assert back == pytest.approx(vol, rel=5 * (vol * vol * t) ** 2 / 640 + 1e-12)
    # leading order: normal vol = forward * lognormal vol
    assert normal_vol_from_lognormal(0.03, 0.01, 1.0) == pytest.approx(0.0003, rel=1e-5)
    assert normal_vol_from_lognormal(0.03, 0.0, 1.0) == 0.0
    assert lognormal_vol_from_normal(0.03, 0.0, 1.0) == 0.0


def test_lognormal_vol_from_normal_small_and_frozen_values():
    # regression: a normal vol of 1e-14 on a forward of 0.04 used to give 2.499e-13.
    # Hand value: x = 1e-14 / 0.04 = 2.5e-13 and the correction x^2 T / 24 is 2.6e-27.
    assert lognormal_vol_from_normal(0.04, 1e-14, 1.0) == pytest.approx(2.5e-13, rel=1e-15)
    # mpmath 1.4.1 at 60 digits: 2 / sqrt(T) * sqrt(2) * erfinv(x sqrt(T) / sqrt(2 pi)) for a
    # forward of 1; rows are (x, T, value).  The first four use the series, the last two
    # the inverse normal CDF.
    rows = [
        (2.5e-13, 1.0, 2.49999999999999995e-13),
        (1e-06, 5.0, 1.00000000000020829e-06),
        (0.003, 2.0, 0.00300000225000354382),
        (0.05, 1.0, 0.0500052094729639425),
        (0.01, 30.0, 0.0100012503282313441),
        (0.2, 4.0, 0.201352328831759168),
    ]
    for x, t, expected in rows:
        assert lognormal_vol_from_normal(1.0, x, t) == pytest.approx(expected, rel=1e-14)
    # the series and the inverse-CDF branch join at x sqrt(T) / 2 = 0.06: across the
    # junction the ratio is the local elasticity 1 + x^2 T / 12 times the step of 2e-9
    below = lognormal_vol_from_normal(1.0, 0.12 * (1 - 1e-9), 1.0)
    above = lognormal_vol_from_normal(1.0, 0.12 * (1 + 1e-9), 1.0)
    assert above / below - 1.0 == pytest.approx(2e-9 * (1 + 0.12**2 / 12), abs=1e-13)


def test_vol_conversion_errors():
    with pytest.raises(ValueError, match="forward must be positive"):
        normal_vol_from_lognormal(-0.01, 0.2, 1.0)
    with pytest.raises(ValueError, match="expiry must be positive"):
        normal_vol_from_lognormal(0.03, 0.2, 0.0)
    with pytest.raises(ValueError, match="lognormal_vol must be non-negative"):
        normal_vol_from_lognormal(0.03, -0.2, 1.0)
    with pytest.raises(ValueError, match="method must be"):
        lognormal_vol_from_normal(0.03, 0.006, 1.0, method="hagan")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="normal_vol is too large"):
        lognormal_vol_from_normal(0.03, 0.2, 1.0)


# ----------------------------------------------------------------------------- caps and floors
def test_caplet_hand_calculation():
    # Hand calculation: notional 10,000, cap rate 8%, period from 1.0 to 1.25 years, zero
    # curve flat at 7% with quarterly compounding (so the forward is 7%), volatility 20%.
    #   discount to 1.25y = 1.0175^-5 = 0.9169
    #   d1 = (ln(0.07 / 0.08) + 0.2^2 / 2) / 0.2 = -0.5677,  d2 = -0.7677
    #   caplet = 0.25 * 10,000 * 0.9169 * (0.07 N(d1) - 0.08 N(d2)) = 5.162
    # (Agrees with the value I recall from Hull; not checked against the text.)
    def ncdf(x):
        return 0.5 * math.erfc(-x / math.sqrt(2.0))

    disc = 1.0175**-5
    d1 = (math.log(0.07 / 0.08) + 0.5 * 0.2**2) / 0.2
    d2 = d1 - 0.2
    expected = 0.25 * 10_000.0 * disc * (0.07 * ncdf(d1) - 0.08 * ncdf(d2))
    assert (round(disc, 4), round(d1, 4), round(d2, 4), round(expected, 3)) == (
        0.9169,
        -0.5677,
        -0.7677,
        5.162,
    )
    z = 4 * math.log(1 + 0.07 / 4)
    flat = ZeroCurve((0.0, 5.0), (z, z))
    assert simple_forward_rate(flat, 1.0, 1.25) == pytest.approx(0.07, abs=1e-14)
    assert caplet_price(flat, 1.0, 1.25, 0.08, 0.2, notional=10_000.0) == pytest.approx(
        expected, abs=1e-11
    )


@pytest.mark.parametrize(("model", "vol"), [("black", 0.25), ("bachelier", 0.009)])
def test_caplet_floorlet_parity_is_the_fra(model, vol):
    for k in (0.02, 0.04, 0.07):
        cap = caplet_price(CURVE, 2.0, 2.5, k, vol, model=model, notional=1e6)
        floor = floorlet_price(CURVE, 2.0, 2.5, k, vol, model=model, notional=1e6)
        # caplet - floorlet = payer FRA
        assert cap - floor == pytest.approx(fra_value(CURVE, 2.0, 2.5, k, notional=1e6), abs=1e-9)
    # definition: notional * tau * P(end) * option on the forward
    f = simple_forward_rate(CURVE, 2.0, 2.5)
    option = black76_price if model == "black" else bachelier_price
    assert caplet_price(CURVE, 2.0, 2.5, 0.04, vol, model=model) == pytest.approx(
        0.5 * CURVE.discount(2.5) * option(f, 0.04, 2.0, vol), abs=1e-16
    )


@pytest.mark.parametrize(("model", "vol"), [("black", 0.25), ("bachelier", 0.009)])
def test_cap_minus_floor_is_a_swap(model, vol):
    for k in (0.02, 0.04, 0.07):
        kwargs = {"frequency": 4, "model": model, "notional": 1e6}
        cap = cap_price(CURVE, k, vol, 5.0, include_first=True, **kwargs)
        floor = floor_price(CURVE, k, vol, 5.0, include_first=True, **kwargs)
        # parity: cap - floor = payer swap with the cap's schedule on both legs
        swap = swap_value(CURVE, k, 5.0, frequency=4, notional=1e6)
        assert cap - floor == pytest.approx(swap, abs=1e-8)
        # forward-starting cap and floor against the forward-starting swap
        cap_f = cap_price(CURVE, k, vol, 5.0, start=1.0, **kwargs)
        floor_f = floor_price(CURVE, k, vol, 5.0, start=1.0, **kwargs)
        swap_f = swap_value(CURVE, k, 5.0, frequency=4, start=1.0, notional=1e6)
        assert cap_f - floor_f == pytest.approx(swap_f, abs=1e-8)


def test_cap_is_a_strip_and_skips_the_fixed_period():
    k, vol = 0.04, 0.25
    cap = cap_price(CURVE, k, vol, 2.0, frequency=2)
    strip = sum(caplet_price(CURVE, a, a + 0.5, k, vol) for a in (0.5, 1.0, 1.5))
    assert cap == pytest.approx(strip, abs=1e-16)
    # the first period's rate is known: keeping it adds its intrinsic value
    first = 0.5 * CURVE.discount(0.5) * max(simple_forward_rate(CURVE, 0.0, 0.5) - 0.02, 0.0)
    with_first = cap_price(CURVE, 0.02, vol, 2.0, frequency=2, include_first=True)
    assert with_first - cap_price(CURVE, 0.02, vol, 2.0, frequency=2) == pytest.approx(
        first, abs=1e-16
    )
    assert first > 0.0
    with pytest.raises(ValueError, match="no period after the first"):
        cap_price(CURVE, k, vol, 0.25, frequency=4)
    with pytest.raises(ValueError, match="model must be"):
        cap_price(CURVE, k, vol, 2.0, model="normal")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="notional must be a finite"):
        floor_price(CURVE, k, vol, 2.0, notional=math.nan)
    with pytest.raises(ValueError, match="strike must be positive"):
        caplet_price(CURVE, 1.0, 1.5, -0.01, vol)
    # the normal model accepts a negative strike
    assert caplet_price(CURVE, 1.0, 1.5, -0.01, 0.01, model="bachelier") > 0.0


# ------------------------------------------------------------------------------------ swaptions
def test_swaption_hand_calculation():
    # Hand calculation: curve flat at 6% continuous, right to pay 6.2% on a 3-year
    # semi-annual swap starting in 5 years, volatility 20%, principal 100.
    #   annuity = 0.5 * sum(exp(-0.06 t), t = 5.5, 6.0, ..., 8.0) = 2.0036
    #   forward swap rate = 2 (e^0.03 - 1) = 6.0909% (6% continuous quoted semi-annually)
    #   d1 = (ln(0.060909 / 0.062) + 0.2^2 * 5 / 2) / (0.2 sqrt(5)) = 0.1839, d2 = -0.2633
    #   value = 100 * 2.0036 * (0.060909 N(d1) - 0.062 N(d2)) = 2.071
    # (2.07 agrees with the value I recall from Hull; not checked against the text.)
    def ncdf(x):
        return 0.5 * math.erfc(-x / math.sqrt(2.0))

    level = 0.5 * sum(math.exp(-0.06 * (5.0 + 0.5 * i)) for i in range(1, 7))
    rate = 2 * math.expm1(0.03)
    sd = 0.2 * math.sqrt(5.0)
    d1 = math.log(rate / 0.062) / sd + 0.5 * sd
    expected = 100.0 * level * (rate * ncdf(d1) - 0.062 * ncdf(d1 - sd))
    assert (round(level, 4), round(d1, 4), round(d1 - sd, 4), round(expected, 3)) == (
        2.0036,
        0.1839,
        -0.2633,
        2.071,
    )
    flat = ZeroCurve((0.0, 10.0), (0.06, 0.06))
    assert annuity(flat, 8.0, frequency=2, start=5.0) == pytest.approx(level, abs=1e-14)
    price = swaption_price(flat, 5.0, 3.0, 0.062, 0.2, frequency=2, notional=100.0)
    assert price == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(("model", "vol"), [("black", 0.25), ("bachelier", 0.009)])
def test_payer_minus_receiver_is_the_forward_swap(model, vol):
    for k in (0.02, 0.045, 0.07):
        kwargs = {"frequency": 2, "model": model, "notional": 1e6}
        payer = swaption_price(CURVE, 2.0, 5.0, k, vol, **kwargs)
        receiver = swaption_price(CURVE, 2.0, 5.0, k, vol, kind="receiver", **kwargs)
        forward_swap = swap_value(CURVE, k, 7.0, frequency=2, start=2.0, notional=1e6)
        assert payer - receiver == pytest.approx(forward_swap, abs=1e-8)
        assert payer >= max(forward_swap, 0.0) and receiver >= max(-forward_swap, 0.0)
    # a one-period swaption is a caplet on the same period
    assert swaption_price(CURVE, 2.0, 0.5, 0.04, vol, frequency=2, model=model) == pytest.approx(
        caplet_price(CURVE, 2.0, 2.5, 0.04, vol, model=model), abs=1e-16
    )


def test_swaption_errors():
    with pytest.raises(ValueError, match="kind must be"):
        swaption_price(CURVE, 2.0, 5.0, 0.04, 0.2, kind="call")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tenor must be positive"):
        swaption_price(CURVE, 2.0, 0.0, 0.04, 0.2)
    with pytest.raises(ValueError, match="model must be"):
        swaption_price(CURVE, 2.0, 5.0, 0.04, 0.2, model="sabr")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vol must be non-negative"):
        swaption_price(CURVE, 2.0, 5.0, 0.04, -0.2)
