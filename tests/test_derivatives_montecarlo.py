"""Monte Carlo engine, variance reduction, exotic payoffs, Greeks and MLMC tests."""

import math

import pytest

from vietquant.derivatives.montecarlo import (
    GBMModel,
    MCConfig,
    barrier_knock_out_price,
    european_payoff,
    geometric_asian_price,
    mc_asian,
    mc_barrier,
    mc_basket,
    mc_european,
    mc_greeks,
    mc_price,
    mlmc_gbm,
    simulate_gbm_paths,
)
from vietquant.derivatives.pricing import bs_delta, bs_gamma, bs_price, bs_vega

S0, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.2
MODEL = GBMModel.single(S0, R, SIG)
BS_CALL = bs_price(S0, K, T, R, SIG)


def within(res, exact, k=3.0):
    assert abs(res.price - exact) <= k * res.stderr, (res.price, exact, res.stderr)


# ---------------------------------------------------------------------------- closed forms
def test_geometric_asian_haug_example():
    # Haug (1997), The Complete Guide to Option Pricing Formulas, ch. 2.12: continuous geometric
    # average-rate put, S=80, X=85, T=0.25, r=0.05, b=r-q=0.08 (q=-0.03), sigma=0.20 -> 4.6922
    # (fExoticOptions::GeometricAverageRateOption prints 4.69222).
    p = geometric_asian_price(80, 85, 0.25, 0.05, 0.20, dividend=-0.03, kind="put")
    assert p == pytest.approx(4.69222, abs=5e-6)


def test_geometric_asian_matches_quantlib_values():
    # QuantLib 1.44: AnalyticDiscreteGeometricAveragePriceAsianEngine / ...Continuous...
    # (Actual/365 flat curves, fixings equally spaced in days).
    d1 = geometric_asian_price(100, 100, 360 / 365, 0.05, 0.2, 0.0, 12, "call")
    assert d1 == pytest.approx(5.893478355909275, abs=1e-11)
    d2 = geometric_asian_price(100, 95, 360 / 365, 0.07, 0.3, 0.03, 4, "put")
    assert d2 == pytest.approx(4.713679811723544, abs=1e-11)
    c = geometric_asian_price(100, 100, 1.0, 0.05, 0.2, 0.0, None, "call")
    assert c == pytest.approx(5.546818633789218, abs=1e-11)


def test_geometric_asian_limits_and_parity():
    # one fixing at maturity is the European option
    assert geometric_asian_price(S0, K, T, R, SIG, 0.0, 1) == pytest.approx(BS_CALL, abs=1e-12)
    # more fixings -> continuous limit, monotone for this at-the-money case
    prev = geometric_asian_price(S0, K, T, R, SIG, 0.0, 1)
    for n in (2, 8, 64, 512):
        cur = geometric_asian_price(S0, K, T, R, SIG, 0.0, n)
        assert cur < prev
        prev = cur
    cont = geometric_asian_price(S0, K, T, R, SIG)
    assert abs(prev - cont) < 0.02
    # put-call parity for the geometric forward: C - P = e^{-rT}(E[G] - K)
    n = 12
    c = geometric_asian_price(S0, K, T, R, SIG, 0.0, n, "call")
    p = geometric_asian_price(S0, K, T, R, SIG, 0.0, n, "put")
    a, b = (n + 1) / (2 * n), (n + 1) * (2 * n + 1) / (6 * n * n)
    eg = S0 * math.exp((R - 0.5 * SIG**2) * T * a + 0.5 * SIG**2 * T * b)
    assert c - p == pytest.approx(math.exp(-R * T) * (eg - K), abs=1e-12)


def test_barrier_closed_form_haug_example():
    # Haug (1997) ch. 2.10 down-and-out call with rebate: S=100, X=90, H=95, K=3, T=0.5, r=0.08,
    # b=0.04 (q=0.04), sigma=0.25 -> 9.0246.
    p = barrier_knock_out_price(100, 90, 95, 0.5, 0.08, 0.25, 0.04, "call", "down", rebate=3.0)
    assert p == pytest.approx(9.0246, abs=5e-5)


def test_barrier_closed_form_matches_quantlib():
    # QuantLib 1.44 AnalyticBarrierEngine (UpOut/DownOut, no rebate), T = 1y, r=0.05.
    cases = [
        ((100, 100, 130, 1.0, 0.05, 0.2, 0.0, "call", "up"), 3.3328575677087313),
        ((100, 100, 80, 1.0, 0.05, 0.2, 0.0, "call", "down"), 10.351345201184564),
        ((100, 105, 120, 1.0, 0.05, 0.25, 0.02, "put", "up"), 9.685934722589133),
        ((100, 95, 85, 1.0, 0.05, 0.25, 0.02, "put", "down"), 0.13230597036627767),
    ]
    for args, expected in cases:
        assert barrier_knock_out_price(*args) == pytest.approx(expected, abs=1e-11)


def test_barrier_closed_form_at_negative_rates_without_rebate():
    # Option on a future (q = r) at r = -1 %, sigma = 20 %: mu^2 + 2 r / sigma^2 < 0, which only
    # the rebate term needs.  QuantLib 1.44 AnalyticBarrierEngine (Actual/365, 365 days):
    # 6.532366263830774.
    args = (100, 100, 90, 1.0, -0.01, 0.2, -0.01, "call", "down")
    assert barrier_knock_out_price(*args) == pytest.approx(6.532366263830774, abs=1e-10)
    with pytest.raises(ValueError, match="rebate"):
        barrier_knock_out_price(*args, rebate=1.0)


def test_barrier_closed_form_limits():
    far_up = barrier_knock_out_price(S0, K, 1e6, T, R, SIG, 0.0, "call", "up")
    far_down = barrier_knock_out_price(S0, K, 1e-6, T, R, SIG, 0.0, "put", "down")
    assert far_up == pytest.approx(BS_CALL, abs=1e-9)
    assert far_down == pytest.approx(bs_price(S0, K, T, R, SIG, kind="put"), abs=1e-9)
    # already knocked out -> rebate
    assert barrier_knock_out_price(100, 100, 110, T, R, SIG, 0.0, "call", "down", rebate=2.0) == 2.0
    # barrier closer to spot cheapens the up-and-out call
    prices = [
        barrier_knock_out_price(S0, K, h, T, R, SIG, 0.0, "call", "up") for h in (150, 125, 110)
    ]
    assert prices[0] > prices[1] > prices[2] > 0


# ----------------------------------------------------------------------------- paths/engine
def test_simulated_paths_shape_moments_and_antithetic_pairing():
    cfg = MCConfig(n_paths=4000, seed=3, antithetic=True)
    paths = simulate_gbm_paths(MODEL, 1.0, 4, cfg)
    assert len(paths) == 4000 and all(len(p) == 1 and len(p[0]) == 5 for p in paths)
    assert all(p[0][0] == S0 for p in paths)
    fwd = S0 * math.exp(R * T)
    mean = sum(p[0][-1] for p in paths) / len(paths)
    sd = math.sqrt(sum((p[0][-1] - mean) ** 2 for p in paths) / len(paths) / len(paths))
    assert abs(mean - fwd) < 3 * sd
    # antithetic partner: log returns are mirrored around the drift
    drift = (R - 0.5 * SIG**2) * 0.25
    a, b = paths[0][0], paths[1][0]
    for j in range(1, 5):
        ra, rb = math.log(a[j] / a[j - 1]) - drift, math.log(b[j] / b[j - 1]) - drift
        assert ra == pytest.approx(-rb, abs=1e-12)


def test_multi_asset_correlation_is_reproduced():
    rho = 0.6
    m = GBMModel((100.0, 100.0), 0.0, (0.3, 0.3), (0.0, 0.0), ((1.0, rho), (rho, 1.0)))
    paths = simulate_gbm_paths(m, 1.0, 2, MCConfig(n_paths=6000, seed=5))
    x = [math.log(p[0][-1] / 100.0) for p in paths]
    y = [math.log(p[1][-1] / 100.0) for p in paths]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    corr = cov / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    assert abs(corr - rho) < 0.03  # se ~ (1 - rho^2) / sqrt(n) = 0.008


def test_results_are_deterministic_and_seed_dependent():
    cfg = MCConfig(2000, seed=7)
    assert mc_european(MODEL, K, T, config=cfg) == mc_european(MODEL, K, T, config=cfg)
    assert mc_european(MODEL, K, T, config=cfg) != mc_european(
        MODEL, K, T, config=MCConfig(2000, seed=8)
    )
    q = MCConfig(1024, seed=7, qmc=True)
    assert mc_asian(MODEL, K, T, 8, config=q) == mc_asian(MODEL, K, T, 8, config=q)


def test_european_within_three_se_of_black_scholes():
    for cfg in (
        MCConfig(20_000, seed=1),
        MCConfig(20_000, seed=2, antithetic=True),
        MCConfig(8192, seed=3, qmc=True),
        MCConfig(8192, seed=4, qmc=True, antithetic=True),
    ):
        res = mc_european(MODEL, K, T, config=cfg)
        within(res, BS_CALL)
        assert res.ci_low < res.price < res.ci_high
    put = mc_european(MODEL, 110.0, T, "put", config=MCConfig(20_000, seed=5))
    within(put, bs_price(S0, 110.0, T, R, SIG, kind="put"))


def test_multi_step_european_is_exact_in_distribution():
    res = mc_european(MODEL, K, T, n_steps=12, config=MCConfig(20_000, seed=6))
    within(res, BS_CALL)


def test_terminal_control_variate_reduces_error_and_stays_unbiased():
    res = mc_european(MODEL, K, T, control_variate=True, config=MCConfig(20_000, seed=1))
    assert res.stderr < 0.7 * res.raw_stderr
    assert len(res.betas) == 1 and 0.4 < res.betas[0] < 0.9
    within(res, BS_CALL)


def test_qmc_error_is_smaller_than_mc_error_at_equal_n():
    n = 4096
    asian_ref = mc_asian(MODEL, K, T, 16, config=MCConfig(65_536, seed=99, qmc=True)).price
    err = {"mc": [], "qmc": [], "mc_a": [], "qmc_a": []}
    for seed in range(1, 7):
        err["mc"].append(mc_european(MODEL, K, T, config=MCConfig(n, seed=seed)).price - BS_CALL)
        err["qmc"].append(
            mc_european(MODEL, K, T, config=MCConfig(n, seed=seed, qmc=True)).price - BS_CALL
        )
        kw = {"control_variate": False}
        err["mc_a"].append(
            mc_asian(MODEL, K, T, 16, config=MCConfig(n, seed=seed), **kw).price - asian_ref
        )
        err["qmc_a"].append(
            mc_asian(MODEL, K, T, 16, config=MCConfig(n, seed=seed, qmc=True), **kw).price
            - asian_ref
        )

    def rmse(xs):
        return math.sqrt(sum(x * x for x in xs) / len(xs))

    assert rmse(err["qmc"]) < 0.25 * rmse(err["mc"])
    assert rmse(err["qmc_a"]) < 0.5 * rmse(err["mc_a"])
    # and the replicate-based QMC standard error is far below the MC one
    res = mc_european(MODEL, K, T, config=MCConfig(n, seed=1, qmc=True))
    assert res.stderr < 0.1 * mc_european(MODEL, K, T, config=MCConfig(n, seed=1)).stderr


# --------------------------------------------------------------------------------- Asian
def test_asian_kemna_vorst_control_variate():
    n_fix = 12
    plain = mc_asian(MODEL, K, T, n_fix, control_variate=False, config=MCConfig(10_000, seed=2))
    cv = mc_asian(MODEL, K, T, n_fix, config=MCConfig(10_000, seed=2))
    assert cv.stderr < 0.1 * plain.stderr  # geometric/arithmetic correlation is ~0.999
    assert cv.betas[0] == pytest.approx(1.03, abs=0.05)
    assert abs(cv.price - plain.price) < 3 * plain.stderr
    # arithmetic >= geometric (AM-GM) and below the European (averaging reduces variance)
    assert cv.price > geometric_asian_price(S0, K, T, R, SIG, 0.0, n_fix)
    assert cv.price < BS_CALL


def test_asian_arithmetic_matches_quantlib_monte_carlo():
    # QuantLib 1.44 MCDiscreteArithmeticAPEngine (400k paths, Brownian bridge, geometric CV):
    # 12 monthly fixings of 30 days over 360 days, S=K=100, r=0.05, sigma=0.2 -> 6.10612 +- 0.00055
    res = mc_asian(MODEL, 100.0, 360 / 365, 12, config=MCConfig(8192, seed=1, qmc=True))
    assert abs(res.price - 6.106124929125997) < 3 * math.hypot(res.stderr, 0.00055)


# ------------------------------------------------------------------------------- barrier
@pytest.mark.parametrize(
    ("direction", "barrier", "kind", "strike"),
    [("up", 130.0, "call", 100.0), ("down", 80.0, "call", 100.0), ("up", 120.0, "put", 105.0)],
)
def test_barrier_bridge_correction_matches_reiner_rubinstein(direction, barrier, kind, strike):
    exact = barrier_knock_out_price(S0, strike, barrier, T, R, SIG, 0.0, kind, direction)
    res = mc_barrier(
        MODEL, strike, barrier, T, 50, kind, direction=direction, config=MCConfig(8000, seed=11)
    )
    within(res, exact)


def test_barrier_corrections_discrete_bias_and_bgk():
    exact = barrier_knock_out_price(S0, K, 130.0, T, R, SIG, 0.0, "call", "up")
    cfg = MCConfig(40_000, seed=3)
    kw = {"direction": "up", "config": cfg}
    none = mc_barrier(MODEL, K, 130.0, T, 20, correction="none", **kw)
    bgk = mc_barrier(MODEL, K, 130.0, T, 20, correction="bgk", **kw)
    bridge = mc_barrier(MODEL, K, 130.0, T, 20, correction="bridge", **kw)
    # discrete monitoring misses crossings: the knock-out option is too expensive
    assert none.price - exact > 3 * none.stderr
    within(bridge, exact)
    # BGK moves the barrier by exp(-0.5826 sigma sqrt(dt)) towards spot: smaller bias than none
    assert abs(bgk.price - exact) < 0.5 * abs(none.price - exact)
    # up-and-out value cannot exceed the vanilla value
    assert bridge.price < BS_CALL


def test_barrier_qmc_and_knocked_out_at_start():
    exact = barrier_knock_out_price(S0, K, 130.0, T, R, SIG, 0.0, "call", "up")
    res = mc_barrier(MODEL, K, 130.0, T, 16, config=MCConfig(4096, seed=1, qmc=True))
    within(res, exact)
    dead = mc_barrier(MODEL, K, 99.0, T, 8, config=MCConfig(500, seed=1))
    assert dead.price == 0.0
    dead_down = mc_barrier(MODEL, K, 101.0, T, 8, direction="down", config=MCConfig(500, seed=1))
    assert dead_down.price == 0.0


# ------------------------------------------------------------------------------- basket
def test_single_asset_basket_is_european_and_two_asset_cv_consistent():
    one = mc_basket(MODEL, (1.0,), K, T, config=MCConfig(20_000, seed=1))
    assert one.price == pytest.approx(BS_CALL, abs=1e-9)  # the control is the payoff itself
    assert one.stderr < 1e-9 + 0.05 * one.raw_stderr  # control is the payoff itself
    rho = 0.4
    m = GBMModel((100.0, 90.0), R, (0.2, 0.3), (0.0, 0.01), ((1.0, rho), (rho, 1.0)))
    cv = mc_basket(m, (0.5, 0.5), 95.0, T, config=MCConfig(20_000, seed=2))
    plain = mc_basket(
        m, (0.5, 0.5), 95.0, T, control_variate=False, config=MCConfig(20_000, seed=2)
    )
    assert cv.stderr < 0.2 * plain.stderr
    assert abs(cv.price - plain.price) < 3 * plain.stderr
    # arithmetic basket call >= geometric basket call (AM-GM) is what the optimal beta exploits
    assert cv.betas[0] > 0.8


def test_basket_two_asset_independent_matches_margrabe_style_bound():
    # perfectly weighted basket of two iid-vol assets is cheaper than the average of the options
    m = GBMModel((100.0, 100.0), R, (0.2, 0.2), (0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)))
    res = mc_basket(m, (0.5, 0.5), K, T, config=MCConfig(20_000, seed=2))
    assert res.price < BS_CALL - 3 * res.stderr


# --------------------------------------------------------------------------------- Greeks
@pytest.mark.parametrize("method", ["pathwise", "aad"])
def test_pathwise_and_aad_delta_vega_match_black_scholes(method):
    g = mc_greeks(S0, K, T, R, SIG, 0.0, "call", method=method, config=MCConfig(20_000, seed=1))
    within(g.price, BS_CALL)
    within(g.greeks["delta"], bs_delta(S0, K, T, R, SIG))
    within(g.greeks["vega"], bs_vega(S0, K, T, R, SIG))


def test_aad_equals_pathwise_and_gives_rho():
    cfg = MCConfig(3000, seed=4)
    pw = mc_greeks(
        S0, K, T, R, SIG, 0.0, "call", method="pathwise", product="asian", n_steps=6, config=cfg
    )
    ad = mc_greeks(
        S0, K, T, R, SIG, 0.0, "call", method="aad", product="asian", n_steps=6, config=cfg
    )
    for name in ("delta", "vega"):
        assert ad.greeks[name].price == pytest.approx(pw.greeks[name].price, abs=1e-10)
    assert ad.price.price == pytest.approx(pw.price.price, abs=1e-10)
    # European rho = K T e^{-rT} N(d2)
    e = mc_greeks(S0, K, T, R, SIG, 0.0, "call", method="aad", config=MCConfig(20_000, seed=1))
    d2 = (math.log(S0 / K) + (R - 0.5 * SIG**2) * T) / (SIG * math.sqrt(T))
    from vietquant.numerics import normal_cdf

    within(e.greeks["rho"], K * T * math.exp(-R * T) * normal_cdf(d2))


def test_pathwise_asian_delta_equals_common_random_number_finite_difference():
    cfg = MCConfig(4000, seed=9)
    n = 6
    pw = mc_greeks(
        S0, K, T, R, SIG, 0.0, "call", method="pathwise", product="asian", n_steps=n, config=cfg
    )
    h = 0.5
    up = mc_greeks(
        S0 + h, K, T, R, SIG, 0.0, "call", method="pathwise", product="asian", n_steps=n, config=cfg
    )
    dn = mc_greeks(
        S0 - h, K, T, R, SIG, 0.0, "call", method="pathwise", product="asian", n_steps=n, config=cfg
    )
    fd = (up.price.price - dn.price.price) / (2 * h)
    assert pw.greeks["delta"].price == pytest.approx(fd, abs=2e-3)
    h = 1e-4
    vu = mc_greeks(
        S0, K, T, R, SIG + h, 0.0, "call", method="pathwise", product="asian", n_steps=n, config=cfg
    )
    vd = mc_greeks(
        S0, K, T, R, SIG - h, 0.0, "call", method="pathwise", product="asian", n_steps=n, config=cfg
    )
    assert pw.greeks["vega"].price == pytest.approx(
        (vu.price.price - vd.price.price) / (2 * h), rel=1e-3
    )


def test_likelihood_ratio_delta_and_gamma_match_black_scholes():
    g = mc_greeks(
        S0, K, T, R, SIG, 0.0, "call", method="lr", config=MCConfig(40_000, seed=2, antithetic=True)
    )
    within(g.greeks["delta"], bs_delta(S0, K, T, R, SIG))
    within(g.greeks["gamma"], bs_gamma(S0, K, T, R, SIG))
    # the same weights price put deltas (LR needs no payoff derivative)
    put = mc_greeks(
        S0, K, T, R, SIG, 0.0, "put", method="lr", config=MCConfig(40_000, seed=3, antithetic=True)
    )
    within(put.greeks["delta"], bs_delta(S0, K, T, R, SIG, kind="put"))


def test_greeks_with_qmc_and_dividends_put():
    q = 0.03
    g = mc_greeks(
        S0, 105.0, T, R, SIG, q, "put", method="pathwise", config=MCConfig(4096, seed=2, qmc=True)
    )
    within(g.greeks["delta"], bs_delta(S0, 105.0, T, R, SIG, q, "put"))
    within(g.greeks["vega"], bs_vega(S0, 105.0, T, R, SIG, q, "put"))


# ---------------------------------------------------------------------------------- MLMC
def test_mlmc_hits_target_rmse_with_lower_cost_than_plain_mc():
    eps = 0.1
    res = mlmc_gbm(S0, K, T, R, SIG, epsilon=eps, seed=1)
    assert abs(res.price - BS_CALL) < 2.5 * eps  # RMSE target: bias + sampling
    assert res.stderr < eps / math.sqrt(2) * 1.15
    assert res.levels >= 2 and len(res.n_samples) == res.levels + 1
    assert res.n_samples[0] > res.n_samples[-1]  # sample sizes shrink with level
    assert res.level_variances[1] > res.level_variances[-1]  # V_l decays
    assert res.cost < 0.5 * res.mc_cost


def test_mlmc_asian_and_put_consistency():
    eps = 0.1
    res = mlmc_gbm(S0, K, T, R, SIG, product="asian", epsilon=eps, seed=2)
    ref = mc_asian(MODEL, K, T, 128, config=MCConfig(2048, seed=1, qmc=True))
    assert abs(res.price - ref.price) < 2.5 * eps
    assert res.cost < res.mc_cost
    put = mlmc_gbm(S0, 110.0, T, R, SIG, kind="put", epsilon=eps, seed=3)
    assert abs(put.price - bs_price(S0, 110.0, T, R, SIG, kind="put")) < 2.5 * eps


def test_mlmc_is_deterministic():
    a = mlmc_gbm(S0, K, T, R, SIG, epsilon=0.2, seed=5)
    b = mlmc_gbm(S0, K, T, R, SIG, epsilon=0.2, seed=5)
    assert a == b


# --------------------------------------------------------------------------- rejected input
def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        GBMModel((), 0.0, ())
    with pytest.raises(ValueError):
        GBMModel((100.0,), 0.0, (0.2, 0.3))
    with pytest.raises(ValueError):
        GBMModel((-1.0,), 0.0, (0.2,))
    with pytest.raises(ValueError):
        GBMModel((1.0, 1.0), 0.0, (0.2, 0.2), corr=((1.0, 1.0), (1.0, 1.0)))
    with pytest.raises(ValueError):
        GBMModel((1.0, 1.0), 0.0, (0.2, 0.2), corr=((1.0, 0.3), (0.2, 1.0)))
    with pytest.raises(ValueError):
        MCConfig(n_paths=1)
    with pytest.raises(ValueError):
        MCConfig(level=1.0)
    with pytest.raises(ValueError):
        mc_european(MODEL, K, T, "straddle")
    with pytest.raises(ValueError):
        mc_price(MODEL, -1.0, 1, european_payoff(K))
    with pytest.raises(ValueError):
        mc_price(MODEL, 1.0, 300, european_payoff(K), config=MCConfig(1024, qmc=True))
    with pytest.raises(ValueError):
        mc_barrier(MODEL, K, 130.0, T, 4, correction="magic")
    with pytest.raises(ValueError):
        mc_barrier(MODEL, K, 130.0, T, 4, direction="sideways")
    with pytest.raises(ValueError):
        mc_basket(MODEL, (1.0, 2.0), K, T)
    two = GBMModel((100.0, 100.0), 0.0, (0.2, 0.2))
    with pytest.raises(ValueError):
        mc_basket(two, (1.0, -0.5), K, T)
    with pytest.raises(ValueError):
        mc_greeks(S0, K, T, R, SIG, method="finite")
    with pytest.raises(ValueError):
        mc_greeks(S0, K, T, R, 0.0)
    with pytest.raises(ValueError):
        mlmc_gbm(S0, K, T, R, SIG, epsilon=0.0)
    with pytest.raises(ValueError):
        geometric_asian_price(S0, K, T, R, SIG, n_fixings=0)
    with pytest.raises(ValueError):
        barrier_knock_out_price(S0, K, 130.0, T, R, SIG, direction="in")


@pytest.mark.parametrize(("n_rep", "t_crit"), [(2, 12.706204736432095), (8, 2.3646242510102993)])
def test_qmc_confidence_interval_uses_student_t(n_rep, t_crit):
    # scipy.stats.t.ppf(0.975, n_rep - 1)
    res = mc_european(MODEL, K, T, config=MCConfig(64 * n_rep, seed=1, qmc=True, n_rep=n_rep))
    assert (res.ci_high - res.ci_low) / 2 / res.stderr == pytest.approx(t_crit, rel=1e-6)
    g = mc_greeks(S0, K, T, R, SIG, config=MCConfig(64 * n_rep, seed=1, qmc=True, n_rep=n_rep))
    d = g.greeks["delta"]
    assert (d.ci_high - d.ci_low) / 2 / d.stderr == pytest.approx(t_crit, rel=1e-6)
    plain = mc_european(MODEL, K, T, config=MCConfig(500, seed=1))
    assert (plain.ci_high - plain.ci_low) / 2 / plain.stderr == pytest.approx(1.959964, rel=1e-6)


def test_mlmc_stopping_rule_ignores_level_zero():
    # Giles (2008) checks levels max(1, L-2)..L; level 0 (huge mean) must not force extra levels
    res = mlmc_gbm(S0, K, T, R, SIG, epsilon=2.0, seed=1)
    assert res.levels == 2
