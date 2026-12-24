from __future__ import annotations

import math
import random

import pytest

from vietquant.derivatives import (
    bs_delta,
    bs_gamma,
    bs_price,
    bs_vega,
    crr_price,
    crr_tree,
    implied_vol,
    lsm_fit,
    lsm_price,
    merton_delta,
    merton_gamma,
    merton_price,
)

ARGS = {"s": 100.0, "k": 95.0, "t": 0.75, "r": 0.04, "sigma": 0.25, "q": 0.015}


def test_black_scholes_textbook_value() -> None:
    # Hull: S=K=100, T=1, r=5%, sigma=20% -> 10.4506
    assert bs_price(100, 100, 1, 0.05, 0.2, 0.0, "call") == pytest.approx(10.450584, abs=1e-6)


def test_put_call_parity_with_dividends() -> None:
    call = bs_price(**ARGS, kind="call")
    put = bs_price(**ARGS, kind="put")
    forward = ARGS["s"] * math.exp(-ARGS["q"] * ARGS["t"]) - ARGS["k"] * math.exp(
        -ARGS["r"] * ARGS["t"]
    )
    assert call - put == pytest.approx(forward, abs=1e-12)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind: str) -> None:
    h = 1e-4

    def price(**over: float) -> float:
        return bs_price(**{**ARGS, **over}, kind=kind)

    s, sigma = ARGS["s"], ARGS["sigma"]
    delta_fd = (price(s=s + h) - price(s=s - h)) / (2 * h)
    gamma_fd = (price(s=s + h) - 2 * price() + price(s=s - h)) / h**2
    vega_fd = (price(sigma=sigma + h) - price(sigma=sigma - h)) / (2 * h)
    assert bs_delta(**ARGS, kind=kind) == pytest.approx(delta_fd, abs=1e-7)
    assert bs_gamma(**ARGS, kind=kind) == pytest.approx(gamma_fd, abs=1e-5)
    assert bs_vega(**ARGS, kind=kind) == pytest.approx(vega_fd, abs=1e-6)


def test_expiry_and_validation() -> None:
    assert bs_price(100, 90, 0.0, 0.03, 0.2, 0.0, "call") == 10.0
    assert bs_delta(100, 90, 0.0, 0.03, 0.2, 0.0, "put") == 0.0
    with pytest.raises(ValueError, match="kind"):
        bs_price(100, 100, 1, 0.0, 0.2, 0.0, "straddle")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sigma"):
        bs_price(100, 100, 1, 0.0, -0.2)
    with pytest.raises(ValueError, match="s must"):
        bs_price(0, 100, 1, 0.0, 0.2)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.01, 0.15, 0.6, 2.5])
@pytest.mark.parametrize("k", [60.0, 100.0, 160.0])
def test_implied_vol_round_trip(kind: str, sigma: float, k: float) -> None:
    price = bs_price(100, k, 0.5, 0.03, sigma, 0.01, kind)
    forward = 100 * math.exp(-0.01 * 0.5) - k * math.exp(-0.03 * 0.5)
    lower = max(forward if kind == "call" else -forward, 0.0)
    if price - lower < 1e-9:
        pytest.skip("time value below float resolution: volatility not identified")
    got = implied_vol(price, 100, k, 0.5, 0.03, 0.01, kind)
    assert got == pytest.approx(sigma, rel=1e-6, abs=1e-6)


def test_implied_vol_does_not_depend_on_the_units_of_the_price() -> None:
    # Black-Scholes is homogeneous of degree one in (s, k): scaling both scales the price and
    # leaves the volatility that produced it, 0.3, unchanged.
    for scale in (1.0, 1e-6, 1e-10):
        price = bs_price(100 * scale, 110 * scale, 0.25, 0.02, 0.3)
        got = implied_vol(price, 100 * scale, 110 * scale, 0.25, 0.02)
        assert got == pytest.approx(0.3, abs=1e-12)
    # a deep out-of-the-money put worth 8.2e-15 is above its lower bound 0, so it has a volatility
    price = bs_price(100, 60, 0.05, 0.01, 0.3, 0.0, "put")
    assert implied_vol(price, 100, 60, 0.05, 0.01, 0.0, "put") == pytest.approx(0.3, abs=1e-9)


def test_implied_vol_rejects_arbitrage_prices() -> None:
    with pytest.raises(ValueError, match="no-arbitrage"):
        implied_vol(0.5, 100, 80, 1.0, 0.0, 0.0, "call")  # below intrinsic 20
    with pytest.raises(ValueError, match="no-arbitrage"):
        implied_vol(101.0, 100, 80, 1.0, 0.0, 0.0, "call")  # above the spot
    assert implied_vol(20.0, 100, 80, 1.0, 0.0, 0.0, "call") == 0.0


def test_implied_vol_returns_zero_for_a_price_a_rounding_error_below_a_zero_bound() -> None:
    # a model price can come out a rounding error below a lower bound of 0 (a COS price of
    # -2.8e-14 for a call 30% out of the money over 18 days): that is a price at the bound
    assert implied_vol(-2.8e-14, 100, 130, 0.05, 0.02, 0.0, "call") == 0.0
    with pytest.raises(ValueError, match="no-arbitrage"):
        implied_vol(-1e-11, 100, 130, 0.05, 0.02, 0.0, "call")


def test_binomial_european_converges_to_black_scholes() -> None:
    exact = bs_price(**ARGS, kind="put")
    errors = [
        abs(crr_price(**ARGS, kind="put", steps=n, style="european") - exact)
        for n in (25, 100, 800)
    ]
    assert errors[-1] < 0.004
    assert errors[-1] < errors[0]
    assert crr_tree(**ARGS, kind="call", steps=800, style="european").delta == pytest.approx(
        bs_delta(**ARGS, kind="call"), abs=2e-3
    )


def test_american_put_known_value_and_early_exercise_premium() -> None:
    # Longstaff & Schwartz (2001) table 1 style problem: S=36, K=40, T=1, r=6%, sigma=20%
    american = crr_price(36, 40, 1.0, 0.06, 0.2, 0.0, "put", steps=1000)
    european = bs_price(36, 40, 1.0, 0.06, 0.2, 0.0, "put")
    assert american == pytest.approx(4.486, abs=0.005)
    assert european == pytest.approx(3.844, abs=0.001)
    assert american > european + 0.5
    # no dividends: American call = European call
    call = crr_price(100, 100, 1.0, 0.05, 0.2, 0.0, "call", steps=500)
    assert call == pytest.approx(bs_price(100, 100, 1.0, 0.05, 0.2, 0.0, "call"), abs=0.01)


def test_bermudan_lies_between_european_and_american() -> None:
    kw = {"kind": "put", "steps": 400}
    euro = crr_price(100, 100, 1.0, 0.06, 0.2, 0.0, style="european", **kw)  # type: ignore[arg-type]
    berm = crr_price(
        100,
        100,
        1.0,
        0.06,
        0.2,
        0.0,
        style="bermudan",
        exercise_steps=range(0, 401, 100),
        **kw,  # type: ignore[arg-type]
    )
    amer = crr_price(100, 100, 1.0, 0.06, 0.2, 0.0, style="american", **kw)  # type: ignore[arg-type]
    assert euro < berm < amer


def test_exercise_boundary_of_the_put() -> None:
    tree = crr_tree(100, 100, 1.0, 0.06, 0.2, 0.0, "put", steps=300)
    levels = [b for b in tree.boundary[:-1] if b is not None]
    assert tree.boundary[-1] == 100.0
    assert all(b <= 100.0 for b in levels)
    # the critical price rises towards the strike as maturity approaches
    assert levels[-1] > levels[len(levels) // 2] > levels[0]
    # the boundary equates intrinsic and continuation: just below it exercising is optimal
    value_at_boundary = 100.0 - tree.boundary[150]  # type: ignore[operator]
    assert value_at_boundary > 0.0


def test_binomial_input_validation() -> None:
    with pytest.raises(ValueError, match="steps"):
        crr_price(100, 100, 1.0, 0.05, 0.2, steps=0)
    with pytest.raises(ValueError, match="bermudan"):
        crr_price(100, 100, 1.0, 0.05, 0.2, style="bermudan")
    with pytest.raises(ValueError, match="probability"):
        crr_price(100, 100, 5.0, 0.9, 0.01, steps=2)


def test_merton_reduces_to_black_scholes_and_satisfies_parity() -> None:
    args = (100.0, 105.0, 0.5, 0.03, 0.2)
    assert merton_price(*args, 0.0, -0.1, 0.2, 0.0, "call") == pytest.approx(
        bs_price(*args, 0.0, "call"), abs=1e-12
    )
    jump = (0.2, 1.5, -0.08, 0.15)
    call = merton_price(args[0], args[1], args[2], args[3], *jump[:1], *jump[1:], 0.0, "call")
    put = merton_price(args[0], args[1], args[2], args[3], *jump[:1], *jump[1:], 0.0, "put")
    assert call - put == pytest.approx(100.0 - 105.0 * math.exp(-0.03 * 0.5), abs=1e-9)


def test_merton_greeks_match_finite_differences() -> None:
    def price(s: float) -> float:
        return merton_price(s, 100.0, 0.5, 0.02, 0.2, 1.5, -0.08, 0.15, 0.0, "put")

    h = 1e-3
    fd_delta = (price(100 + h) - price(100 - h)) / (2 * h)
    fd_gamma = (price(100 + h) - 2 * price(100) + price(100 - h)) / h**2
    assert merton_delta(100, 100, 0.5, 0.02, 0.2, 1.5, -0.08, 0.15, 0.0, "put") == pytest.approx(
        fd_delta, abs=1e-6
    )
    assert merton_gamma(100, 100, 0.5, 0.02, 0.2, 1.5, -0.08, 0.15, 0.0, "put") == pytest.approx(
        fd_gamma, abs=1e-5
    )


def test_merton_series_is_not_truncated_when_many_jumps_are_expected() -> None:
    # References: the Lewis (2001) integral of the Merton characteristic function in mpmath
    # (30 digits), an evaluation that does not use the Poisson series.  Ten jumps a year over
    # ten years puts the Poisson mean near 100, beyond the former 80-term cap.
    args = (100.0, 100.0, 10.0, 0.03, 0.15, 10.0, -0.02, 0.05, 0.0)
    put = merton_price(*args, "put")
    assert put == pytest.approx(13.327747835895580, abs=1e-9)
    assert merton_price(*args, "call") - put == pytest.approx(
        100.0 - 100.0 * math.exp(-0.3), abs=1e-9
    )
    assert merton_delta(*args, "put") == pytest.approx(-0.21648814507328516, abs=1e-9)
    # a Poisson mean near 800: exp(-mean) underflows, so the weights must be formed in logs
    assert merton_price(100.0, 100.0, 1.0, 0.03, 0.15, 800.0, -0.01, 0.02) == pytest.approx(
        26.466992104878072, abs=1e-8
    )


@pytest.mark.parametrize("jump_mean", [-2.0, -1.0, -0.5, -0.02, 0.3, 1.0])
@pytest.mark.parametrize(("lam", "t"), [(10.0, 1.0), (20.0, 1.0), (5.0, 10.0), (1.0, 10.0)])
def test_merton_put_call_parity_for_any_jump_size(jump_mean: float, lam: float, t: float) -> None:
    # calls and puts are summed in different forms, so parity checks one against the other
    args = (100.0, 100.0, t, 0.03, 0.15, lam, jump_mean, 0.2, 0.01)
    parity = 100.0 * math.exp(-0.01 * t) - 100.0 * math.exp(-0.03 * t)
    assert merton_price(*args, "call") - merton_price(*args, "put") == pytest.approx(
        parity, abs=1e-10
    )


def test_merton_with_large_downward_jumps_matches_an_independent_expectation() -> None:
    # References: 40-digit mpmath sum over the jump count n ~ Poisson(lam t) of the discounted
    # payoff expectation given n, with ln S_T ~ N(ln s + (r - q - lam kappa - sigma^2/2) t
    # + n jump_mean, sigma^2 t + n jump_std^2); derivatives in s by mpmath.diff.
    for lam, t, jm, js, want in (
        (5.0, 10.0, -1.0, 0.2, 73.668323665823511),
        (10.0, 10.0, -0.5, 0.1, 72.003444845339252),
        (20.0, 1.0, -1.0, 0.2, 89.587363839673186),
    ):
        got = merton_price(100.0, 100.0, t, 0.03, 0.15, lam, jm, js, 0.0, "put")
        assert got == pytest.approx(want, abs=1e-9)
    for lam, t, jm, js, delta, gamma in (
        (5.0, 10.0, -1.0, 0.2, -0.0016567658278503729, 1.0164284971619613e-5),
        (1.0, 10.0, -2.0, 0.1, -0.011671090435402888, 4.252949431191121e-5),
    ):
        args = (100.0, 90.0, t, 0.03, 0.15, lam, jm, js, 0.01, "put")
        assert merton_delta(*args) == pytest.approx(delta, abs=1e-12)
        assert merton_gamma(*args) == pytest.approx(gamma, abs=1e-14)
    # a jump to almost zero: 1 + kappa = e^-50 rounds kappa to -1
    args = (100.0, 100.0, 1.0, 0.03, 0.2, 1.0, -50.0, 0.0, 0.0)
    assert merton_price(*args, "call") == pytest.approx(64.299304224588161, abs=1e-9)
    assert merton_price(*args, "put") == pytest.approx(61.343857579438979, abs=1e-9)


def test_merton_series_matches_monte_carlo_of_synth_paths() -> None:
    from vietquant.synth import merton_paths

    rng = random.Random(3)
    paths = merton_paths(100.0, 0.03, 0.2, 1.5, -0.08, 0.15, 0.5, 1, 40000, rng)
    mc = math.exp(-0.03 * 0.5) * sum(max(p[-1] - 100.0, 0.0) for p in paths) / len(paths)
    exact = merton_price(100.0, 100.0, 0.5, 0.03, 0.2, 1.5, -0.08, 0.15, 0.0, "call")
    assert mc == pytest.approx(exact, abs=0.15)


def test_lsm_agrees_with_binomial_within_monte_carlo_error() -> None:
    result = lsm_price(36, 40, 1.0, 0.06, 0.2, 0.0, "put", n_steps=50, n_train=4000, n_test=20000)
    tree = crr_price(
        36, 40, 1.0, 0.06, 0.2, 0.0, "put", steps=500, style="bermudan",
        exercise_steps=range(0, 501, 10),
    )  # fmt: skip
    assert abs(result.price - tree) < 4 * result.stderr + 0.02
    european = bs_price(36, 40, 1.0, 0.06, 0.2, 0.0, "put")
    assert result.price > european + 0.4  # captures the early exercise premium
    assert (
        result.price <= crr_price(36, 40, 1.0, 0.06, 0.2, 0.0, "put", steps=500) + 4 * result.stderr
    )


def test_lsm_bermudan_and_call_with_dividend() -> None:
    berm = lsm_price(
        100, 100, 1.0, 0.06, 0.2, 0.0, "put", n_steps=20, n_train=3000, n_test=15000,
        exercise_steps=range(0, 21, 5), seed=1,
    )  # fmt: skip
    tree = crr_price(
        100, 100, 1.0, 0.06, 0.2, 0.0, "put", steps=400, style="bermudan",
        exercise_steps=range(0, 401, 100),
    )  # fmt: skip
    assert abs(berm.price - tree) < 4 * berm.stderr + 0.02
    call = lsm_price(100, 100, 1.0, 0.06, 0.2, 0.08, "call", n_steps=25, n_train=3000, n_test=15000)
    tree_call = crr_price(100, 100, 1.0, 0.06, 0.2, 0.08, "call", steps=500)
    assert abs(call.price - tree_call) < 4 * call.stderr + 0.02


def test_lsm_rule_is_a_function_of_the_fitted_model() -> None:
    from vietquant.synth import gbm_paths

    rng = random.Random(0)
    paths = gbm_paths(100.0, 0.06, 0.2, 0.05, 20, 2000, rng)
    model = lsm_fit(paths, 100.0, 0.06, 0.05, "put", degree=3)
    assert model.should_exercise(20, 90.0)  # at maturity any ITM payoff is taken
    assert model.should_exercise(10, 75.0)  # deep ITM mid-life: exercise
    assert not model.should_exercise(10, 130.0)  # OTM: continue
    assert model.continuation(10, 100.0) > 0.0
    with pytest.raises(ValueError, match="paths"):
        lsm_fit([], 100.0, 0.06, 0.05)
    with pytest.raises(ValueError, match="degree"):
        lsm_fit(paths, 100.0, 0.06, 0.05, degree=0)


def test_lsm_with_variance_state_matches_gbm_when_vol_of_vol_vanishes() -> None:
    from vietquant.synth import gbm_paths, heston_paths

    n, dt = 20, 0.05
    prices, variances = heston_paths(
        100.0, 0.04, 2.0, 0.04, 1e-3, 0.0, 0.06, dt, n, 3000, random.Random(1)
    )
    model = lsm_fit(prices, 100.0, 0.06, dt, "put", variances=variances, degree=2)
    test_p, test_v = heston_paths(
        100.0, 0.04, 2.0, 0.04, 1e-3, 0.0, 0.06, dt, n, 12000, random.Random(2)
    )
    price, err = model.price(test_p, test_v)
    gbm = gbm_paths(100.0, 0.06, 0.2, dt, n, 3000, random.Random(3))
    ref = lsm_fit(gbm, 100.0, 0.06, dt, "put", degree=3)
    ref_price, ref_err = ref.price(gbm_paths(100.0, 0.06, 0.2, dt, n, 12000, random.Random(4)))
    assert abs(price - ref_price) < 4 * math.hypot(err, ref_err) + 0.05
