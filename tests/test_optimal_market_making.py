"""Tests for ``vietquant.optimal.market_making`` (GLFT, Cartea-Jaimungal-Penalva, calibration)."""

from __future__ import annotations

import math

import pytest

from vietquant.numerics import matmul
from vietquant.optimal.market_making import (
    cjp_depths,
    expm_metzler,
    fit_intensity,
    glft_asymptotic,
    glft_exact_depths,
    metzler_exp_scaled,
    quote_around,
    round_to_tick,
    vn30f_price_limits,
)
from vietquant.rl.analytic import as_quotes

# hftbacktest GLFT tutorial (ETHUSDT ticks): A, k from the shallow-range refit.
HB = {"a": 2.986162360812285, "k": 0.04235741115084049, "gamma": 0.05, "sigma": 10.69}
# well-conditioned parameters (small risk aversion) where the stationary approximation is sharp
SMALL = {"a": 5.0, "k": 2.0, "gamma": 0.02, "sigma": 0.3}


# ---------------------------------------------------------------------------------------------
# GLFT closed form
# ---------------------------------------------------------------------------------------------


def test_glft_asymptotic_hftbacktest_oracle() -> None:
    g = glft_asymptotic(**HB, delta=1.0, xi=0.05)
    assert g.half_spread == pytest.approx(20.47208533844371, abs=1e-10)
    assert g.skew == pytest.approx(9.76326865029227, abs=1e-10)


def test_glft_asymptotic_quotes_and_symmetry() -> None:
    g = glft_asymptotic(**HB)
    assert g.half_spread == pytest.approx(20.47208533844371, abs=1e-10)  # xi defaults to gamma
    bid, ask = g.quotes(1000.0, 2.0)
    assert bid == pytest.approx(1000.0 - (g.half_spread + 2 * g.skew))
    assert ask == pytest.approx(1000.0 + (g.half_spread - 2 * g.skew))
    # delta^b(q) = delta^a(-q)
    assert g.depths(3.0)[0] == pytest.approx(g.depths(-3.0)[1], abs=1e-12)
    assert g.depths(0.0)[0] == g.depths(0.0)[1]


def test_glft_asymptotic_matches_published_formula_for_general_order_size() -> None:
    a, k, gamma, sigma, delta, xi = 3.0, 0.5, 0.2, 2.0, 2.0, 0.1
    g = glft_asymptotic(a=a, k=k, gamma=gamma, sigma=sigma, delta=delta, xi=xi)
    e = (1 + xi * delta / k) ** (k / (xi * delta) + 1)
    c1 = math.log(1 + xi * delta / k) / (xi * delta)
    c2 = math.sqrt(gamma / (2 * a * delta * k) * e)
    q = 4.0
    # Gueant 2017: delta^b = c1 + (2q + D)/2 sigma c2, delta^a = c1 - (2q - D)/2 sigma c2
    bid_depth, ask_depth = g.depths(q)
    assert bid_depth == pytest.approx(c1 + (2 * q + delta) / 2 * sigma * c2, rel=1e-13)
    assert ask_depth == pytest.approx(c1 - (2 * q - delta) / 2 * sigma * c2, rel=1e-13)


# ---------------------------------------------------------------------------------------------
# GLFT exact finite-horizon solution
# ---------------------------------------------------------------------------------------------


def test_glft_exact_at_maturity_is_flat() -> None:
    d = glft_exact_depths(0.0, **HB, max_inventory=4)
    c1 = math.log(1 + HB["gamma"] / HB["k"]) / HB["gamma"]
    assert d.bid[:-1] == pytest.approx([c1] * 8, abs=1e-12)
    assert d.ask[1:] == pytest.approx([c1] * 8, abs=1e-12)


def test_glft_exact_matches_scipy_expm_reference() -> None:
    # scipy 1.17.1: v = scipy.linalg.expm(-M tau) @ ones, depths c1 + ln(v_n / v_{n+1}) / k,
    # M tridiagonal (alpha n^2, -eta), N = 10, oracle parameters above, Delta = 1.
    d = glft_exact_depths(1.0, **HB, max_inventory=10)
    assert d.bid[10] == pytest.approx(18.180029434021048, abs=1e-9)  # q = 0
    assert d.ask[12] == pytest.approx(7.828532747068726, abs=1e-9)  # q = +2
    d10 = glft_exact_depths(10.0, **HB, max_inventory=10)
    assert d10.bid[10] == pytest.approx(20.896068980211545, abs=1e-9)
    assert d10.ask[12] == pytest.approx(-0.008341286529498504, abs=1e-9)


def test_glft_exact_eigh_agrees_with_expm() -> None:
    for tau in (0.3, 5.0, 80.0):
        a = glft_exact_depths(tau, **HB, max_inventory=6, method="expm")
        b = glft_exact_depths(tau, **HB, max_inventory=6, method="eigh")
        assert a.bid[:-1] == pytest.approx(b.bid[:-1], abs=1e-9)
        assert a.ask[1:] == pytest.approx(b.ask[1:], abs=1e-9)


def test_glft_exact_symmetry_and_bounds() -> None:
    d = glft_exact_depths(2.0, **HB, max_inventory=5)
    n = 5
    for q in range(1, n + 1):
        assert d.bid[n + q] == pytest.approx(d.ask[n - q], abs=1e-10)  # delta^b(q) = delta^a(-q)
    assert d.bid[-1] == math.inf and d.ask[0] == math.inf
    assert math.isfinite(d.bid[0]) and math.isfinite(d.ask[-1])
    assert d.at(2.0) == (d.bid[n + 2], d.ask[n + 2])
    # long inventory: bid retreats, ask moves in
    assert d.bid[n + 2] > d.bid[n] > d.bid[n - 2]
    assert d.ask[n + 2] < d.ask[n] < d.ask[n - 2]


def test_glft_exact_drift_mirrors() -> None:
    kw = {**HB, "max_inventory": 5}
    up = glft_exact_depths(2.0, **kw, mu=0.4)
    dn = glft_exact_depths(2.0, **kw, mu=-0.4)
    for i in range(1, 10):
        assert up.bid[i] == pytest.approx(dn.ask[10 - i], abs=1e-10)
    # a rising mid makes the maker want inventory: tighter bid, wider ask at zero inventory
    flat = glft_exact_depths(2.0, **kw)
    assert up.bid[5] < flat.bid[5] < up.ask[5]
    a = glft_exact_depths(3.0, **kw, mu=0.2, method="expm")
    b = glft_exact_depths(3.0, **kw, mu=0.2, method="eigh")
    assert a.bid[:-1] == pytest.approx(b.bid[:-1], abs=1e-9)


def test_glft_exact_converges_to_asymptotic_far_from_horizon() -> None:
    asy = glft_asymptotic(**SMALL)
    n = 20
    d = glft_exact_depths(300.0, **SMALL, max_inventory=n)
    for q in (-2, 0, 1, 3):
        bid_depth, ask_depth = asy.depths(float(q))
        assert d.bid[n + q] == pytest.approx(bid_depth, rel=2e-3)
        assert d.ask[n + q] == pytest.approx(ask_depth, rel=2e-3)
    # stationary: independent of tau once far from T
    d2 = glft_exact_depths(600.0, **SMALL, max_inventory=n)
    assert d.bid[n] == pytest.approx(d2.bid[n], abs=1e-9)


def test_glft_exact_small_horizon_reduces_to_avellaneda_stoikov() -> None:
    # Delta = 1: GLFT depths equal the AS quotes of rl/analytic.py to O(tau^2).
    tau = 1e-3
    kw = {"a": 2.0, "k": 1.5, "gamma": 0.1, "sigma": 1.0}
    d = glft_exact_depths(tau, **kw, max_inventory=6)
    for q in (-3, 0, 2):
        e = as_quotes(0.0, q, gamma=kw["gamma"], sigma=kw["sigma"], k=kw["k"], tau=tau)
        assert d.bid[6 + q] == pytest.approx(e.bid_depth, abs=1e-8)
        assert d.ask[6 + q] == pytest.approx(e.ask_depth, abs=1e-8)


def test_glft_long_horizon_does_not_overflow() -> None:
    d = glft_exact_depths(5000.0, **SMALL, max_inventory=3)
    assert all(math.isfinite(x) for x in d.bid[:-1])


# ---------------------------------------------------------------------------------------------
# Matrix exponential
# ---------------------------------------------------------------------------------------------


def test_expm_metzler_two_state_closed_form() -> None:
    a_, b_, t = 0.7, 1.9, 1.3
    e = expm_metzler([[-a_, a_], [b_, -b_]], t)
    s = a_ + b_
    decay = math.exp(-s * t)
    expected = [
        [(b_ + a_ * decay) / s, a_ * (1 - decay) / s],
        [b_ * (1 - decay) / s, (a_ + b_ * decay) / s],
    ]
    for i in range(2):
        assert e[i] == pytest.approx(expected[i], abs=1e-14)


def test_expm_metzler_semigroup_and_scaling() -> None:
    gen = [[-2.0, 1.0, 0.0], [0.5, -1.0, 0.5], [0.0, 3.0, -4.0]]
    half = expm_metzler(gen, 0.5)
    full = expm_metzler(gen, 1.0)
    prod = matmul(half, half)
    for i in range(3):
        assert prod[i] == pytest.approx(full[i], abs=1e-13)
    e, log_scale = metzler_exp_scaled(gen, 4000.0)  # exp(tA) itself under/overflows
    assert max(max(row) for row in e) == pytest.approx(1.0)
    assert math.isfinite(log_scale)
    with pytest.raises(ValueError):
        expm_metzler([[0.0, 1.0], [0.0, 0.0]], -1.0)
    with pytest.raises(ValueError, match="Metzler"):
        expm_metzler([[0.0, -1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="overflows"):
        expm_metzler([[5.0, 1.0], [1.0, 5.0]], 400.0)


# ---------------------------------------------------------------------------------------------
# Cartea-Jaimungal-Penalva
# ---------------------------------------------------------------------------------------------

CJP = {"kappa": 1.5, "lam_plus": 2.0, "lam_minus": 1.0, "phi": 0.01, "terminal_penalty": 0.02}


def test_cjp_matches_scipy_ode_reference() -> None:
    # scipy 1.17.1 solve_ivp(DOP853, rtol=1e-11) on the nonlinear ODE for h(t, q),
    # inventories -4..4, alpha = 0.03, depths 1/kappa -+ (h(q -+ 1) - h(q)).
    d = cjp_depths(0.5, **CJP, alpha=0.03, max_inventory=4)
    assert d.bid[4] == pytest.approx(0.6684078809176042, abs=1e-9)
    assert d.ask[4] == pytest.approx(0.7134977286755512, abs=1e-9)
    assert d.bid[6] == pytest.approx(0.7696925835843941, abs=1e-9)
    assert d.ask[6] == pytest.approx(0.616293480810102, abs=1e-9)
    d3 = cjp_depths(3.0, **CJP, alpha=0.03, max_inventory=4)
    assert d3.bid[4] == pytest.approx(0.5702964985778336, abs=1e-9)
    assert d3.ask[6] == pytest.approx(0.6726598022955956, abs=1e-9)


def test_cjp_terminal_condition_is_exact_at_maturity() -> None:
    pen = 0.05
    d = cjp_depths(0.0, kappa=2.0, lam_plus=1.0, terminal_penalty=pen, max_inventory=5)
    for i, q in enumerate(range(-5, 6)):
        if i < 10:  # buying one unit takes inventory to q + 1: h(T, q) = -pen q^2
            assert d.bid[i] == pytest.approx(0.5 + pen * (2 * q + 1), abs=1e-12)
        if i > 0:  # selling one unit
            assert d.ask[i] == pytest.approx(0.5 + pen * (1 - 2 * q), abs=1e-12)


def test_cjp_no_penalty_gives_flat_one_over_kappa_at_maturity() -> None:
    d = cjp_depths(0.0, kappa=1.7, lam_plus=3.0, max_inventory=3)
    assert d.bid[:-1] == pytest.approx([1 / 1.7] * 6, abs=1e-13)


def test_cjp_symmetry_and_inventory_aversion() -> None:
    kw = {"kappa": 1.5, "lam_plus": 2.0, "phi": 0.05, "terminal_penalty": 0.1}
    d = cjp_depths(2.0, **kw, max_inventory=5)
    n = 5
    for q in range(1, n + 1):
        assert d.bid[n + q] == pytest.approx(d.ask[n - q], abs=1e-10)
    assert d.bid[n + 2] > d.ask[n + 2]  # long: sell more eagerly than buy
    assert d.bid[-1] == math.inf and d.ask[0] == math.inf
    # larger running penalty strengthens the lean
    harsh = cjp_depths(2.0, **{**kw, "phi": 0.2}, max_inventory=5)
    assert harsh.bid[n + 2] - harsh.ask[n + 2] > d.bid[n + 2] - d.ask[n + 2]
    # alpha drift mirrors: bid(q; alpha) = ask(-q; -alpha)
    up = cjp_depths(1.0, **kw, alpha=0.2, max_inventory=n)
    dn = cjp_depths(1.0, **kw, alpha=-0.2, max_inventory=n)
    for q in range(1, n + 1):
        assert up.bid[n + q] == pytest.approx(dn.ask[n - q], abs=1e-10)
    assert up.bid[n] < up.ask[n]  # positive drift: eager to buy


def test_cjp_long_horizon_is_finite() -> None:
    d = cjp_depths(2000.0, **CJP, max_inventory=6)
    assert all(math.isfinite(x) for x in d.bid[:-1])


# ---------------------------------------------------------------------------------------------
# Intensity calibration
# ---------------------------------------------------------------------------------------------

# Poisson draws (numpy 2.4.6 default_rng(1)) of T * 3 exp(-0.15 delta), T = 100, delta = 1..20.
COUNTS = [
    259, 214, 206, 166, 151, 116, 99, 78, 69, 73, 58, 50, 45, 36, 34, 29, 29, 20, 20, 11,
]  # fmt: skip
DEPTHS = [float(d) for d in range(1, 21)]


def test_fit_intensity_exact_recovery_without_noise() -> None:
    a, k = 3.0, 0.15
    counts = [100.0 * a * math.exp(-k * d) for d in DEPTHS]
    for method in ("mle", "ols"):
        fit = fit_intensity(DEPTHS, counts, 100.0, method=method)
        assert fit.a == pytest.approx(a, rel=1e-9)
        assert fit.k == pytest.approx(k, rel=1e-9)
    assert fit_intensity(DEPTHS, counts, [100.0] * 20, method="ols", weighted=True).k == (
        pytest.approx(k, rel=1e-9)
    )


def test_fit_intensity_matches_reference_optimisers() -> None:
    # scipy 1.17.1 minimize(Nelder-Mead) of the Poisson negative log-likelihood
    mle = fit_intensity(DEPTHS, COUNTS, 100.0)
    assert mle.a == pytest.approx(2.9874085322947046, rel=1e-6)
    assert mle.k == pytest.approx(0.14917234497087647, rel=1e-6)
    # numpy 2.4.6 polyfit(delta, ln(N / T), 1)
    ols = fit_intensity(DEPTHS, COUNTS, 100.0, method="ols")
    assert ols.a == pytest.approx(2.9763813052527506, rel=1e-10)
    assert ols.k == pytest.approx(0.14902226808225594, rel=1e-10)
    # the MLE has the larger likelihood by construction
    assert mle.log_likelihood >= ols.log_likelihood


def test_fit_intensity_mle_satisfies_score_equations() -> None:
    fit = fit_intensity(DEPTHS, COUNTS, 100.0)
    mu = [100.0 * fit.a * math.exp(-fit.k * d) for d in DEPTHS]
    assert sum(mu) == pytest.approx(sum(COUNTS), rel=1e-10)
    assert sum(m * d for m, d in zip(mu, DEPTHS, strict=True)) == pytest.approx(
        sum(c * d for c, d in zip(COUNTS, DEPTHS, strict=True)), rel=1e-10
    )


def test_fit_intensity_handles_empty_bins_and_rejects_bad_input() -> None:
    counts = [*COUNTS[:15], 0, 0, 0, 0, 0]
    assert fit_intensity(DEPTHS, counts, 100.0).k > 0
    assert fit_intensity(DEPTHS, counts, 100.0, method="ols").k > 0
    with pytest.raises(ValueError):
        fit_intensity(DEPTHS, COUNTS[:-1], 100.0)
    with pytest.raises(ValueError):
        fit_intensity(DEPTHS, COUNTS, 0.0)
    with pytest.raises(ValueError):
        fit_intensity(DEPTHS, COUNTS, 100.0, method="gmm")
    with pytest.raises(ValueError, match="distinct"):
        fit_intensity(DEPTHS, [5.0] + [0.0] * 19, 100.0)
    with pytest.raises(ValueError, match="decay"):
        fit_intensity(DEPTHS, list(reversed(COUNTS)), 100.0)
    with pytest.raises(ValueError, match="decay"):
        fit_intensity(DEPTHS, list(reversed(COUNTS)), 100.0, method="ols")


# ---------------------------------------------------------------------------------------------
# Tick grid and VN30F band
# ---------------------------------------------------------------------------------------------


def test_round_to_tick_modes_and_float_noise() -> None:
    assert round_to_tick(1234.54, 0.1, "down") == 1234.5
    assert round_to_tick(1234.54, 0.1, "up") == 1234.6
    assert round_to_tick(1234.56, 0.1, "nearest") == 1234.6
    assert round_to_tick(1234.44, 0.1, "nearest") == 1234.4
    assert round_to_tick(0.3, 0.1, "down") == 0.3  # 0.3 / 0.1 = 2.9999999999999996
    assert round_to_tick(1234.5 + 1e-12, 0.1, "up") == 1234.5
    assert round_to_tick(7.0, 0.5) == 7.0
    with pytest.raises(ValueError):
        round_to_tick(1.0, 0.0)
    with pytest.raises(ValueError):
        round_to_tick(1.0, 0.1, "sideways")


def test_vn30f_price_limits() -> None:
    assert vn30f_price_limits(1500.0) == (1395.0, 1605.0)
    assert vn30f_price_limits(1234.5) == (1148.1, 1320.9)  # 1148.085 up, 1320.915 down
    with pytest.raises(ValueError):
        vn30f_price_limits(0.0)
    with pytest.raises(ValueError):
        vn30f_price_limits(1500.0, band=1.0)


def test_quote_around_rounding_band_and_crossing() -> None:
    q = quote_around(1500.03, 0.27, 0.27)
    assert (q.bid, q.ask) == (1499.7, 1500.3)  # bid down, ask up: never tighter than the model
    inf = quote_around(1500.0, math.inf, 0.25)
    assert inf.bid is None and inf.ask == 1500.3
    lo, hi = vn30f_price_limits(1500.0)
    inside = quote_around(1600.0, 20.0, 0.1, floor=lo, ceiling=hi)
    assert (inside.bid, inside.ask) == (1580.0, 1600.1)
    assert quote_around(1604.9, 0.5, 0.5, floor=lo, ceiling=hi).ask == hi
    far = quote_around(1400.0, 50.0, 5.0, floor=lo, ceiling=hi)
    assert far.bid == lo
    # post-only: never cross the book
    p = quote_around(1500.0, -0.5, 0.2, best_bid=1499.9, best_ask=1500.0)
    assert p.bid is not None and p.ask is not None
    assert p.bid <= 1499.9 and p.ask >= 1500.0 and p.bid < p.ask
    # negative depths on both sides still give a valid, uncrossed pair
    x = quote_around(1500.0, -0.3, -0.3, post_only=False)
    assert x.bid is not None and x.ask is not None and x.ask - x.bid >= 0.1 - 1e-9
    with pytest.raises(ValueError):
        quote_around(1500.0, 0.1, 0.1, floor=1600.0, ceiling=1500.0)
    with pytest.raises(ValueError):
        quote_around(1500.0, math.nan, 0.1)


# ---------------------------------------------------------------------------------------------
# Rejected input
# ---------------------------------------------------------------------------------------------


def test_invalid_parameters_are_rejected() -> None:
    with pytest.raises(ValueError):
        glft_asymptotic(a=0.0, k=1.0, gamma=0.1, sigma=1.0)
    with pytest.raises(ValueError):
        glft_asymptotic(a=1.0, k=1.0, gamma=0.1, sigma=1.0, xi=-1.0)
    with pytest.raises(ValueError):
        glft_exact_depths(-1.0, **HB, max_inventory=3)
    with pytest.raises(ValueError):
        glft_exact_depths(1.0, **HB, max_inventory=0)
    with pytest.raises(ValueError):
        glft_exact_depths(1.0, **HB, max_inventory=3, method="lu")
    with pytest.raises(ValueError):
        glft_exact_depths(1.0, **{**HB, "gamma": 0.0}, max_inventory=3)
    with pytest.raises(ValueError):
        cjp_depths(1.0, kappa=-1.0, lam_plus=1.0)
    with pytest.raises(ValueError):
        cjp_depths(1.0, kappa=1.0, lam_plus=1.0, phi=-0.1)
    with pytest.raises(ValueError):
        glft_exact_depths(1.0, **HB, max_inventory=3).at(0.5)
