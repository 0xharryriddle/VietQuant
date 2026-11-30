"""Optimal execution (Almgren-Chriss, Obizhaeva-Wang, GSS, Cartea-Jaimungal) and impact models."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.numerics import solve_tridiagonal
from vietquant.optimal.execution import (
    CarteaJaimungalLiquidation,
    OWSchedule,
    ac_efficient_frontier,
    almgren_chriss,
    exponential_kernel,
    gss_optimal_strategy,
    kernel_is_positive_definite,
    linear_kernel,
    ou_expected_flow,
    ow_cost,
    ow_discrete_cost,
    ow_discrete_schedule,
    ow_optimal_cost,
    ow_optimal_schedule,
    power_law_kernel,
    round_schedule_to_lots,
    round_schedule_vn,
)
from vietquant.optimal.impact import (
    diffusivity_residual,
    fit_propagator,
    fit_propagator_from_moments,
    fit_sign_acf_exponent,
    fit_square_root_impact,
    power_law_propagator,
    propagator_exponent,
    propagator_response,
    response_function,
    sign_acf_exponent_from_propagator,
    sign_autocorrelation,
    sqrt_impact,
    transient_impact_path,
)
from vietquant.rl.analytic import CarteaJaimungalExecution, ac_continuous

# Almgren and Chriss (2000), Table 1: S0 = 50, X = 1e6, T = 5 days, N = 5, annual vol 30 %
# over 250 days -> sigma = 50 * 0.3 / sqrt(250) = 0.95 $/share/day^0.5, eps = 1/16,
# gamma = 2.5e-7 $/share^2, eta = 2.5e-6 ($/share)/(share/day).
X, T, N = 1e6, 5.0, 5
SIGMA, ETA, GAMMA, EPS = 0.95, 2.5e-6, 2.5e-7, 0.0625


def _ac(lam: float, steps: int = N):
    return almgren_chriss(X, steps, T, SIGMA, ETA, GAMMA, lam, EPS)


# ------------------------------------------------------------------------ Almgren-Chriss
def test_ac_paper_example_kappa_and_static_hold():
    """Section 3.4: lambda_u = 1e-6 gives kappa ~ 0.6 per day; holding has std 2.12 $/share."""
    sol = _ac(1e-6)
    assert sol.kappa == pytest.approx(0.6, abs=0.01)
    assert sol.kappa * T == pytest.approx(3.0, abs=0.1)
    assert SIGMA * math.sqrt(T) == pytest.approx(2.12, abs=0.005)


def test_ac_twap_matches_hand_arithmetic():
    """TWAP (lambda = 0), by hand: E = gamma X^2/2 + eps X + eta~ X^2 / T (tau = 1 day)."""
    sol = _ac(0.0)
    eta_tilde = ETA - 0.5 * GAMMA * 1.0
    expected = 0.5 * GAMMA * X**2 + EPS * X + eta_tilde / 1.0 * 5 * (X / 5) ** 2
    assert expected == pytest.approx(662_500.0)  # 125,000 + 62,500 + 475,000
    assert sol.expected_cost == pytest.approx(expected, rel=1e-12)
    # V = sigma^2 tau sum_{k=1}^{N} x_k^2 with x = (8, 6, 4, 2, 0) e5
    assert sol.variance == pytest.approx(0.95**2 * 1.0 * (64 + 36 + 16 + 4) * 1e10, rel=1e-12)
    assert sol.holdings == pytest.approx([1e6, 8e5, 6e5, 4e5, 2e5, 0.0])
    assert sol.trades == pytest.approx([2e5] * 5)
    assert sol.kappa == 0.0


def test_ac_optimal_matches_independent_stationarity_solve_and_scipy():
    """lambda = 2e-6 (paper Fig. 1 point A): E and V against the tridiagonal stationarity system.

    Stationarity of E + lambda V in x_1..x_{N-1}: -x_{j-1} + (2 + lambda sigma^2 tau^2 / eta~) x_j
    - x_{j+1} = 0 (solved here without the sinh formula).  scipy 1.17.1
    ``minimize(method='BFGS')`` of the same discrete E + lambda V gave E = 1140715.2156,
    V = 2.019312629e11 (agreement with this code 4e-8 / 1e-7 relative).
    """
    lam = 2e-6
    sol = _ac(lam)
    eta_tilde = ETA - 0.5 * GAMMA
    diag = [2.0 + lam * SIGMA**2 / eta_tilde] * (N - 1)
    lower = [-1.0] * (N - 1)
    upper = [-1.0] * (N - 1)
    rhs = [X] + [0.0] * (N - 2)
    interior = solve_tridiagonal(lower, diag, upper, rhs)
    assert sol.holdings[1:-1] == pytest.approx(interior, rel=1e-10)
    assert sol.expected_cost == pytest.approx(1140715.2156, rel=1e-6)
    assert sol.variance == pytest.approx(2.019312629e11, rel=1e-6)
    # read off Fig. 1 of the paper (approximate axes): A ~ (V = 0.2e12, E = 1.1e6)
    assert sol.expected_cost == pytest.approx(1.1e6, rel=0.05)
    assert sol.variance == pytest.approx(0.2e12, rel=0.05)


def test_ac_risk_aversion_limit_and_ordering():
    small = _ac(1e-18)
    twap = _ac(0.0)
    assert small.trades == pytest.approx(twap.trades, rel=1e-6)
    sols = ac_efficient_frontier(X, N, T, SIGMA, ETA, GAMMA, [0.0, 1e-7, 1e-6, 2e-6, 1e-5], EPS)
    es = [s.expected_cost for s in sols]
    vs = [s.variance for s in sols]
    assert es == sorted(es) and vs == sorted(vs, reverse=True)
    for s in sols:  # trades positive and decreasing (front-loaded), total X
        assert sum(s.trades) == pytest.approx(X)
        assert all(a >= b - 1e-6 for a, b in zip(s.trades, s.trades[1:], strict=False))
        assert s.utility == pytest.approx(s.expected_cost + s.risk_aversion * s.variance)


def test_ac_no_schedule_beats_the_optimum_on_its_utility():
    lam = 1e-6
    best = _ac(lam)
    rng = random.Random(11)
    for _ in range(100):
        pert = [rng.uniform(-3e4, 3e4) for _ in range(N - 1)]
        x = [X] + [h + p for h, p in zip(best.holdings[1:-1], pert, strict=True)] + [0.0]
        n = [x[i - 1] - x[i] for i in range(1, N + 1)]
        e = 0.5 * GAMMA * X**2 + EPS * sum(abs(v) for v in n)
        e += (ETA - 0.5 * GAMMA) * sum(v * v for v in n)
        v = SIGMA**2 * sum(h * h for h in x[1:])
        assert e + lam * v >= best.utility - 1e-6


def test_ac_continuous_limit_against_rl_analytic():
    """N -> inf: discrete E, V approach vietquant.rl.analytic.ac_continuous (error O(1/N))."""
    lam = 2e-6
    cont = ac_continuous(X, T, SIGMA, ETA, lam, gamma=GAMMA, epsilon=EPS)
    errs = []
    for n in (100, 200, 400):
        s = _ac(lam, n)
        errs.append(
            (
                abs(s.expected_cost / cont["expected_cost"] - 1.0),
                abs(s.variance / cont["variance"] - 1.0),
                abs(s.kappa / cont["kappa"] - 1.0),
            )
        )
    for col in range(3):
        assert errs[2][col] < 0.6 * errs[0][col]
    assert max(errs[2]) < 0.015  # Riemann-sum variance error ~ tau / 2 relative to V


def test_ac_rejects_bad_inputs():
    with pytest.raises(ValueError, match="eta must exceed"):
        almgren_chriss(X, 5, T, SIGMA, 1e-7, GAMMA, 1e-6)
    with pytest.raises(ValueError, match="risk_aversion"):
        _ac(-1e-6)
    with pytest.raises(ValueError, match="steps"):
        almgren_chriss(X, 0, T, SIGMA, ETA, GAMMA, 1e-6)
    with pytest.raises(ValueError, match="shares"):
        almgren_chriss(-1.0, 5, T, SIGMA, ETA, GAMMA, 1e-6)
    with pytest.raises(ValueError, match="empty"):
        ac_efficient_frontier(X, N, T, SIGMA, ETA, GAMMA, [])


# ------------------------------------------------------------------------ Obizhaeva-Wang
OX, OT, RHO, DEPTH = 1000.0, 1.0, 3.0, 50.0


def test_ow_optimal_schedule_structure_and_closed_cost():
    s = ow_optimal_schedule(OX, OT, RHO)
    a = RHO * OT + 2.0
    assert s.initial_block == pytest.approx(OX / a) and s.final_block == pytest.approx(OX / a)
    assert s.rate == pytest.approx(RHO * OX / a)
    assert s.total == pytest.approx(OX)
    # cost X^2 / (q (rho T + 2)) + (s/2) X  (derived: D stays x/q after each block)
    assert ow_cost(s, DEPTH, 0.1) == pytest.approx(OX**2 / (DEPTH * a) + 0.1 * OX, rel=1e-12)
    assert ow_optimal_cost(OX, OT, RHO, DEPTH, 0.1) == pytest.approx(ow_cost(s, DEPTH, 0.1))


def test_ow_cost_matches_euler_integration_of_the_book():
    """Closed-form cost of an arbitrary schedule vs a fine Euler simulation of D."""
    sch = OWSchedule(initial_block=120.0, rate=250.0, final_block=70.0, horizon=0.8, rho=2.0)
    q, steps = 40.0, 40000
    dt = sch.horizon / steps
    d = sch.initial_block / q
    cost = sch.initial_block**2 / (2 * q)
    for _ in range(steps):
        dx = sch.rate * dt
        cost += dx * d  # dx^2 / (2q) vanishes as dt -> 0
        d += dx / q
        d *= math.exp(-sch.rho * dt)
    cost += sch.final_block * (d + sch.final_block / (2 * q))
    assert ow_cost(sch, q) == pytest.approx(cost, rel=2e-4)


def test_ow_limits():
    # T -> 0: a single block X (cost X^2 / (2q)); also the discrete single trade
    s0 = ow_optimal_schedule(OX, 0.0, RHO)
    assert s0.initial_block + s0.final_block == pytest.approx(OX)
    assert ow_cost(s0, DEPTH) == pytest.approx(OX**2 / (2 * DEPTH))
    assert ow_discrete_cost([OX], [0.0], RHO, DEPTH) == pytest.approx(OX**2 / (2 * DEPTH))
    # rho -> inf: blocks vanish, trading is continuous, cost -> 0 like 1 / (rho T)
    big = ow_optimal_schedule(OX, OT, 1e8)
    assert big.initial_block / OX < 1e-7
    assert big.rate * OT == pytest.approx(OX, rel=1e-7)
    assert ow_optimal_cost(OX, OT, 1e8, DEPTH) < 1e-6 * OX**2 / DEPTH
    # rho -> 0: no resilience, impact is permanent: schedule shape is irrelevant, cost X^2/(2q)
    tiny = ow_optimal_schedule(OX, OT, 1e-9)
    assert ow_cost(tiny, DEPTH) == pytest.approx(OX**2 / (2 * DEPTH), rel=1e-6)


def test_ow_discrete_matches_closed_form_and_converges_from_above():
    n = 8
    times = [OT * i / n for i in range(n + 1)]
    trades = ow_discrete_schedule(OX, n, OT, RHO)
    decay = 1.0 - math.exp(-RHO * OT / n)
    assert trades[0] == pytest.approx(OX / (2.0 + (n - 1) * decay))
    assert trades[1] == pytest.approx(decay * trades[0])
    assert sum(trades) == pytest.approx(OX)
    eps = math.exp(-RHO * OT / n)
    closed = trades[0] ** 2 / (2 * DEPTH) * (2 * (1 + eps) + (n - 1) * (1 - eps * eps))
    assert ow_discrete_cost(trades, times, RHO, DEPTH) == pytest.approx(closed, rel=1e-12)
    last = math.inf
    target = ow_optimal_cost(OX, OT, RHO, DEPTH)
    for m in (4, 16, 64, 256):
        c = ow_discrete_cost(
            ow_discrete_schedule(OX, m, OT, RHO), [OT * i / m for i in range(m + 1)], RHO, DEPTH
        )
        assert target < c < last
        last = c
    assert last == pytest.approx(target, rel=1e-3)


def test_ow_perturbations_never_lower_cost():
    n = 10
    times = [OT * i / n for i in range(n + 1)]
    best = ow_discrete_schedule(OX, n, OT, RHO)
    base = ow_discrete_cost(best, times, RHO, DEPTH, 0.05)
    rng = random.Random(3)
    for _ in range(300):
        d = [rng.uniform(-1.0, 1.0) for _ in best]
        mean = sum(d) / len(d)
        d = [v - mean for v in d]  # keep the total
        scale = rng.choice([1.0, 10.0, 50.0])
        pert = [x + scale * v for x, v in zip(best, d, strict=True)]
        if min(pert) < 0:
            continue
        assert ow_discrete_cost(pert, times, RHO, DEPTH, 0.05) >= base - 1e-9
    # continuous family: move block mass into the rate, total fixed
    opt = ow_optimal_schedule(OX, OT, RHO)
    c_opt = ow_cost(opt, DEPTH)
    for shift in (-60.0, -10.0, 10.0, 60.0):
        blk = opt.initial_block + shift
        alt = OWSchedule(blk, (OX - 2 * blk) / OT, blk, OT, RHO)
        assert ow_cost(alt, DEPTH) > c_opt


def test_ow_rejects_bad_inputs():
    with pytest.raises(ValueError, match="rho"):
        ow_optimal_schedule(OX, OT, 0.0)
    with pytest.raises(ValueError, match="horizon"):
        ow_optimal_schedule(OX, -1.0, RHO)
    with pytest.raises(ValueError, match="depth"):
        ow_cost(ow_optimal_schedule(OX, OT, RHO), 0.0)
    with pytest.raises(ValueError, match="non-decreasing"):
        ow_discrete_cost([1.0, 1.0], [1.0, 0.0], RHO, DEPTH)
    with pytest.raises(ValueError, match="periods"):
        ow_discrete_schedule(OX, 0, OT, RHO)


# ----------------------------------------------------------------------------------- GSS
def test_gss_exponential_kernel_reproduces_ow_discrete_optimum():
    n = 12
    times = [OT * i / n for i in range(n + 1)]
    sol = gss_optimal_strategy(times, exponential_kernel(1.0 / DEPTH, RHO), OX)
    ow = ow_discrete_schedule(OX, n, OT, RHO)
    assert sol.trades == pytest.approx(ow, rel=1e-9, abs=1e-9)
    assert sol.cost == pytest.approx(ow_discrete_cost(ow, times, RHO, DEPTH), rel=1e-10)
    assert sum(sol.trades) == pytest.approx(OX)


@pytest.mark.parametrize(
    "kernel",
    [power_law_kernel(0.02, 0.5, 0.4), linear_kernel(0.02, 0.4), linear_kernel(0.02, 5.0)],
)
def test_gss_kkt_and_optimality_for_other_kernels(kernel):
    """Stationarity G x = lambda 1 (so every active trade has equal marginal cost) + perturbation.

    scipy 1.17.1 SLSQP minimisation of the same quadratic form (8 intervals on [0, 1], X = 1000)
    agrees with the KKT solution to 2e-2 shares and 1e-6 in cost (power law and linear kernels).
    """
    n = 8
    times = [i / n for i in range(n + 1)]
    sol = gss_optimal_strategy(times, kernel, 1000.0)
    g = [[kernel(abs(a - b)) for b in times] for a in times]
    gx = [sum(g[i][j] * sol.trades[j] for j in range(n + 1)) for i in range(n + 1)]
    assert all(v == pytest.approx(sol.multiplier, rel=1e-9, abs=1e-9) for v in gx)
    assert sol.cost == pytest.approx(0.5 * sum(x * v for x, v in zip(sol.trades, gx, strict=True)))
    rng = random.Random(8)
    for _ in range(100):
        d = [rng.uniform(-1, 1) for _ in range(n + 1)]
        m = sum(d) / len(d)
        pert = [x + 30.0 * (v - m) for x, v in zip(sol.trades, d, strict=True)]
        cost = 0.5 * sum(pert[i] * g[i][j] * pert[j] for i in range(n + 1) for j in range(n + 1))
        assert cost >= sol.cost - 1e-9


def test_gss_scipy_reference_values():
    """scipy 1.17.1 ``minimize(method='SLSQP', ftol=1e-15)`` of (1/2) x'Gx s.t. sum x = 1000.

    Nine times ``i / 8``; power law ``G = 0.02 (1 + t/0.4)^-0.5``: 7327.761765925; linear
    ``G = 0.02 max(1 - t/0.4, 0)``: 2965.702757389; exponential ``G = 0.02 exp(-3 t)``:
    4027.928692179.
    """
    times = [i / 8 for i in range(9)]
    cases = [
        (power_law_kernel(0.02, 0.5, 0.4), 7327.761765925),
        (linear_kernel(0.02, 0.4), 2965.702757389),
        (exponential_kernel(0.02, 3.0), 4027.928692179),
    ]
    for kernel, reference in cases:
        assert gss_optimal_strategy(times, kernel, 1000.0).cost == pytest.approx(
            reference, rel=1e-8
        )


def test_gss_positive_definiteness_check():
    times = [0.0, 0.5, 1.0]
    assert kernel_is_positive_definite(times, exponential_kernel(1.0, 2.0))
    assert kernel_is_positive_definite(times, power_law_kernel(1.0, 0.3, 1.0))
    bad = lambda t: 1.0 if t == 0.0 else 2.0  # noqa: E731  (G(0) < G(t): round trips are free)
    assert not kernel_is_positive_definite(times, bad)
    with pytest.raises(ValueError, match="positive definite"):
        gss_optimal_strategy(times, bad, 10.0)
    one = gss_optimal_strategy([0.0], exponential_kernel(0.5, 1.0), 10.0)
    assert one.trades == [10.0] and one.cost == pytest.approx(0.5 * 0.5 * 100)
    with pytest.raises(ValueError, match="non-decreasing"):
        gss_optimal_strategy([1.0, 0.0], exponential_kernel(1.0, 1.0), 1.0)


# --------------------------------------------------------------- Cartea-Jaimungal closed form
CJ = CarteaJaimungalLiquidation(k=1.0, phi=2.0, alpha=5.0, horizon=1.0, b=0.5)


def test_cj_alpha_infinity_is_the_sinh_path():
    p = CarteaJaimungalLiquidation(k=0.7, phi=1.3, alpha=math.inf, horizon=2.0)
    g = math.sqrt(1.3 / 0.7)
    for t in (0.0, 0.4, 1.1, 2.0):
        assert p.inventory(t, 10.0) == pytest.approx(
            10.0 * math.sinh(g * (2.0 - t)) / math.sinh(g * 2.0), abs=1e-12
        )
    assert p.rho == 1.0 and p.zeta == 1.0
    huge = CarteaJaimungalLiquidation(k=0.7, phi=1.3, alpha=1e12, horizon=2.0)
    assert huge.inventory(1.1, 10.0) == pytest.approx(p.inventory(1.1, 10.0), rel=1e-9)
    # also the Almgren-Chriss continuous trajectory with kappa = gamma = sqrt(phi/k)
    ac = ac_continuous(10.0, 2.0, math.sqrt(1.3), 0.7, 1.0)
    assert ac["kappa"] == pytest.approx(g)
    assert ac["holdings"](1.1) == pytest.approx(p.inventory(1.1, 10.0), rel=1e-12)


def test_cj_agrees_with_existing_rl_analytic_without_permanent_impact():
    for alpha in (0.4, 5.0, math.inf):
        mine = CarteaJaimungalLiquidation(k=1.0, phi=2.0, alpha=alpha, horizon=3.0)
        ref = CarteaJaimungalExecution(initial=7.0, horizon=3.0, k=1.0, phi=2.0, alpha=alpha)
        for t in (0.0, 1.0, 2.5):
            assert mine.inventory(t, 7.0) == pytest.approx(ref.inventory(t), rel=1e-12)
            q = ref.inventory(t)
            assert mine.speed(t, q) == pytest.approx(ref.speed(t, q), rel=1e-10)


def test_cj_riccati_boundary_and_path_identities():
    """chi' = phi - chi^2/k, chi(T) = -(alpha - b/2); speed = -dq/dt and k nu(T) = a q(T)."""
    h = 1e-6
    for t in (0.1, 0.5, 0.9):
        dchi = (CJ.chi(t + h) - CJ.chi(t - h)) / (2 * h)
        assert dchi == pytest.approx(CJ.phi - CJ.chi(t) ** 2 / CJ.k, rel=1e-6)
        dq = (CJ.inventory(t + h, 3.0) - CJ.inventory(t - h, 3.0)) / (2 * h)
        assert -dq == pytest.approx(CJ.speed_path(t, 3.0), rel=1e-6)
        assert CJ.speed(t, CJ.inventory(t, 3.0)) == pytest.approx(CJ.speed_path(t, 3.0), rel=1e-9)
    assert CJ.chi(1.0) == pytest.approx(-(5.0 - 0.25))
    q_end = CJ.inventory(1.0, 3.0)
    assert CJ.k * CJ.speed_path(1.0, 3.0) == pytest.approx((5.0 - 0.25) * q_end)
    assert CJ.zeta == pytest.approx((4.75 + math.sqrt(2.0)) / (4.75 - math.sqrt(2.0)))
    # permanent impact acts only through alpha - b/2
    same = CarteaJaimungalLiquidation(k=1.0, phi=2.0, alpha=4.75, horizon=1.0, b=0.0)
    assert same.inventory(0.6, 3.0) == pytest.approx(CJ.inventory(0.6, 3.0), rel=1e-12)


def test_cj_no_running_penalty_is_linear():
    p = CarteaJaimungalLiquidation(k=2.0, phi=0.0, alpha=3.0, horizon=4.0)
    speed = 3.0 * 8.0 / (2.0 + 3.0 * 4.0)  # alpha Q / (k + alpha T)
    for t in (0.0, 1.0, 4.0):
        assert p.inventory(t, 8.0) == pytest.approx(8.0 - speed * t, rel=1e-12)
    assert p.speed_path(2.0, 8.0) == pytest.approx(speed)
    twap = CarteaJaimungalLiquidation(k=2.0, phi=0.0, alpha=math.inf, horizon=4.0)
    assert twap.inventory(1.0, 8.0) == pytest.approx(6.0)
    near = CarteaJaimungalLiquidation(k=2.0, phi=1e-10, alpha=math.inf, horizon=4.0)
    assert near.inventory(1.0, 8.0) == pytest.approx(6.0, rel=1e-6)
    assert twap.speed(4.0, 0.0) == 0.0 and twap.speed(4.0, 1.0) == math.inf


def test_cj_order_flow_term_matches_its_ode_and_signs():
    """h1' + b mu + h1 chi / k = 0 (Cartea-Jaimungal 2016, eq. 22b with h2 + b/2 = chi)."""
    mu = 0.8
    h = 1e-5
    flow = lambda _u: mu  # noqa: E731
    for t in (0.2, 0.5, 0.8):
        dh1 = (CJ.h1(t + h, flow) - CJ.h1(t - h, flow)) / (2 * h)
        assert dh1 + CJ.b * mu + CJ.h1(t, flow) * CJ.chi(t) / CJ.k == pytest.approx(0.0, abs=1e-6)
    assert CJ.h1(1.0, flow) == 0.0
    # buy-pressure (mu > 0) slows the sale, sell pressure speeds it; linear in mu
    q = 3.0
    base = CJ.order_flow_speed(0.0, q, lambda _u: 0.0)
    assert base == pytest.approx(CJ.speed(0.0, q))
    up = CJ.order_flow_speed(0.0, q, lambda _u: 0.8)
    down = CJ.order_flow_speed(0.0, q, lambda _u: -0.8)
    assert down > base > up
    assert up + down == pytest.approx(2 * base, rel=1e-10)
    # no permanent impact: order flow is irrelevant to the strategy
    no_b = CarteaJaimungalLiquidation(k=1.0, phi=2.0, alpha=5.0, horizon=1.0, b=0.0)
    assert no_b.order_flow_speed(0.0, q, lambda _u: 5.0) == pytest.approx(no_b.speed(0.0, q))
    # constant-flow value: closed form for h(t, q) at mu = 0 is (chi - b/2) q^2
    assert CJ.value(0.3, 2.0) == pytest.approx((CJ.chi(0.3) - 0.25) * 4.0)


def test_cj_path_euler_tracks_exact_and_order_flow_path():
    exact = CJ.path(5.0, 200)
    assert exact.inventory[0] == 5.0 and sum(exact.trades) == pytest.approx(
        5.0 - exact.inventory[-1]
    )
    euler = CJ.path(5.0, 400, mu_path=[0.0] * 400)
    assert euler.inventory[-1] == pytest.approx(CJ.inventory(1.0, 5.0), rel=0.02)
    mid = euler.inventory[200]
    assert mid == pytest.approx(CJ.inventory(0.5, 5.0), rel=0.01)
    flow = CJ.path(5.0, 100, mu_path=[1.0] * 100, theta=1.0, kappa=0.0)
    assert flow.inventory[-1] > euler.inventory[-1]  # buy pressure: more left unsold
    forecast = ou_expected_flow(2.0, 0.5, 1.0, 3.0)
    assert forecast(0.5) == 2.0 and forecast(100.0) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="mu_path"):
        CJ.path(5.0, 10, mu_path=[0.0])


def test_cj_rejects_bad_inputs():
    with pytest.raises(ValueError, match="alpha"):
        CarteaJaimungalLiquidation(k=1.0, phi=1.0, alpha=0.1, horizon=1.0, b=0.5)
    with pytest.raises(ValueError, match="k"):
        CarteaJaimungalLiquidation(k=0.0, phi=1.0, alpha=1.0, horizon=1.0)
    with pytest.raises(ValueError, match="phi"):
        CarteaJaimungalLiquidation(k=1.0, phi=-1.0, alpha=1.0, horizon=1.0)
    with pytest.raises(ValueError, match="between|lie"):
        CJ.inventory(1.5, 1.0)


# ------------------------------------------------------------------------ VN rounding
def test_round_schedule_to_lots_keeps_total_and_lot_multiples():
    trades = [3333.3, 3333.3, 3333.4, 1000.0]
    lots, odd = round_schedule_to_lots(trades, 100)
    assert all(x % 100 == 0 for x in lots)
    assert sum(lots) + odd == 11000 and odd == 0
    assert all(abs(a - b) < 100 for a, b in zip(lots, trades, strict=True))
    lots2, odd2 = round_schedule_to_lots([2500.0, 2550.0, 5000.0], 100)
    assert odd2 == 50 and sum(lots2) == 10_000 and all(x % 100 == 0 for x in lots2)
    assert round_schedule_to_lots([30.0, 40.0], 100) == ([0, 0], 70)
    assert round_schedule_to_lots([150.0, 150.0], 100)[0] == [200, 100]  # tie: earlier wins
    ac = almgren_chriss(1e6, 5, 5.0, 0.95, 2.5e-6, 2.5e-7, 2e-6)
    lots3, odd3 = round_schedule_to_lots(ac.trades, 100)
    assert odd3 == 0 and sum(lots3) == 1_000_000


def test_round_schedule_vn_hose_band_and_ticks():
    r = round_schedule_vn(
        [5000.0, 4050.0],
        reference_price=25_000.0,
        prices=[30_000.0, 25_013.0],
        side="buy",
    )
    assert r.lot == 100 and r.trades == [5000, 4000] and r.odd_lot == 50
    assert r.band == (23_250.0, 26_750.0)  # +-7 % rounded inward on the 50-VND tick
    assert r.prices == [26_750.0, 25_000.0]  # clipped; buy snapped down 25,013 -> 25,000
    assert r.clipped == [True, False]
    sell = round_schedule_vn([100.0], reference_price=25_000.0, prices=[25_013.0], side="sell")
    assert sell.prices == [25_050.0]
    lowtick = round_schedule_vn([100.0], reference_price=8_000.0, prices=[7_000.0], side="sell")
    assert lowtick.band == (7_440.0, 8_560.0) and lowtick.prices == [7_440.0]
    plain = round_schedule_vn([250.0, 260.0])
    assert plain.prices is None and plain.trades == [200, 300] and plain.odd_lot == 10
    with pytest.raises(ValueError, match="reference_price"):
        round_schedule_vn([100.0], prices=[10_000.0])
    with pytest.raises(ValueError, match="one entry"):
        round_schedule_vn([100.0], reference_price=10_000.0, prices=[1.0, 2.0])
    with pytest.raises(ValueError, match="side"):
        round_schedule_vn([100.0], side="hold")
    with pytest.raises(ValueError, match="trade"):
        round_schedule_to_lots([-1.0], 100)
    with pytest.raises(ValueError, match="lot"):
        round_schedule_to_lots([1.0], 0)


# ---------------------------------------------------------------------------- impact
def test_sqrt_impact_formula_and_log_log_fit_recovers_parameters():
    assert sqrt_impact(10_000, 1_000_000, 0.02, y=0.8) == pytest.approx(0.8 * 0.02 * 0.1)
    rng = random.Random(21)
    sizes, vols, sigs, imps = [], [], [], []
    for _ in range(400):
        v = rng.uniform(1e5, 5e6)
        part = math.exp(rng.uniform(math.log(0.001), math.log(0.2)))
        s = rng.uniform(0.01, 0.03)
        sizes.append(part * v)
        vols.append(v)
        sigs.append(s)
        imps.append(0.9 * s * part**0.55 * math.exp(rng.gauss(0.0, 0.25)))
    fit = fit_square_root_impact(sizes, vols, sigs, imps)
    assert fit.n == 400
    assert abs(fit.delta - 0.55) < 4 * fit.stderr_delta
    assert abs(math.log(fit.y) - math.log(0.9)) < 4 * fit.stderr_log_y
    assert fit.stderr_delta < 0.02 and 0.2 < fit.residual_std < 0.3 and fit.r_squared > 0.5
    pinned = fit_square_root_impact(sizes, vols, sigs, imps, fixed_delta=0.5)
    assert pinned.delta == 0.5 and pinned.stderr_delta == 0.0 and 0.7 < pinned.y < 1.3


def test_sqrt_impact_fit_is_exact_on_noiseless_data():
    parts = [0.001, 0.01, 0.05, 0.1]
    imps = [0.7 * 0.02 * p**0.5 for p in parts]
    fit = fit_square_root_impact([p * 1e6 for p in parts], [1e6] * 4, [0.02] * 4, imps)
    assert fit.y == pytest.approx(0.7, rel=1e-12) and fit.delta == pytest.approx(0.5, rel=1e-12)
    with pytest.raises(ValueError, match="not identified"):
        fit_square_root_impact([1.0, 1.0, 1.0], [10.0] * 3, [1.0] * 3, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="too few"):
        fit_square_root_impact([1.0, 2.0], [10.0, 10.0], [1.0, 1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="impact"):
        fit_square_root_impact([1.0, 2.0, 3.0], [10.0] * 3, [1.0] * 3, [1.0, -2.0, 3.0])


def test_gamma_beta_no_arbitrage_link():
    assert propagator_exponent(0.5) == pytest.approx(0.25)  # empirical gamma ~ 0.5, beta ~ 0.25
    assert propagator_exponent(1.0) == 0.0 and propagator_exponent(0.0) == 0.5
    assert sign_acf_exponent_from_propagator(0.25) == pytest.approx(0.5)
    for g in (0.1, 0.4, 0.9):
        assert sign_acf_exponent_from_propagator(propagator_exponent(g)) == pytest.approx(g)
        assert diffusivity_residual(propagator_exponent(g), g) == pytest.approx(0.0, abs=1e-15)
    assert diffusivity_residual(0.4, 0.5) > 0 > diffusivity_residual(0.1, 0.5)
    with pytest.raises(ValueError, match="short-memory"):
        propagator_exponent(1.2)
    with pytest.raises(ValueError, match="beta"):
        sign_acf_exponent_from_propagator(0.6)


def test_propagator_response_reduces_to_kernel_for_independent_signs():
    ker = power_law_propagator(0.01, 3.0, 0.3)
    resp = propagator_response(ker, [1.0, 0.0, 0.0], 6)
    assert resp == pytest.approx([ker(l) for l in range(1, 7)])  # noqa: E741
    # always the same sign (C(j) = 1, J = 1): R(1) = G(1) + (G(2) - G(1)) by the model sum
    r1 = propagator_response(ker, [1.0, 1.0], 2)
    assert r1[0] == pytest.approx(ker(1) + (ker(2) - ker(1)))


def test_propagator_fit_recovers_population_moments_exactly():
    ker = power_law_propagator(0.012, 2.5, 0.35)
    corr = [1.0] + [0.6**j for j in range(1, 13)]
    resp = propagator_response(ker, corr, 12)
    fit = fit_propagator_from_moments(resp, corr)
    assert fit.converged and fit.rss < 1e-12 * sum(r * r for r in resp)
    assert (fit.g0, fit.l0, fit.beta) == pytest.approx((0.012, 2.5, 0.35), rel=1e-5)
    assert fit.kernel()(4.0) == pytest.approx(ker(4.0), rel=1e-6)
    with pytest.raises(ValueError, match="at least 3"):
        fit_propagator_from_moments([0.1, 0.1], corr)


def test_propagator_fit_on_seeded_simulation():
    """Markov signs (persistence 0.7) through a power-law propagator + noise (N = 12000)."""
    rng = random.Random(5)
    n, p, window = 12_000, 0.7, 40
    ker = power_law_propagator(0.01, 3.0, 0.3)
    eps = [1.0]
    for _ in range(n - 1):
        keep = rng.random() < p
        eps.append(eps[-1] if keep else (1.0 if rng.random() < 0.5 else -1.0))
    g = [ker(lag) for lag in range(window + 1)]
    price = [0.0] * (n + 1)
    for i in range(1, n + 1):
        price[i] = sum(g[lag] * eps[i - lag] for lag in range(1, min(window, i) + 1))
    ret = [price[i + 1] - price[i] + 0.002 * rng.gauss(0.0, 1.0) for i in range(n)]
    fit = fit_propagator(eps, ret, 10, 10)
    assert fit.converged
    for lag in (1, 3, 10):
        assert fit.kernel()(lag) == pytest.approx(ker(lag), rel=0.1)
    assert fit.beta == pytest.approx(0.3, abs=0.12)
    corr = sign_autocorrelation(eps, 10)
    assert corr[0] == 1.0 and corr[1] == pytest.approx(0.7, abs=0.03)
    measured = response_function(eps, ret, 3)
    modelled = propagator_response(ker, corr, 3)  # model R from the true G and measured C
    assert measured == pytest.approx(modelled, rel=0.1)


def test_sign_acf_exponent_and_diffusion_link_on_long_memory_signs():
    """Signs of a moving average with weights (m+1)^-0.75: C(l) ~ l^-gamma, gamma = 2 * 0.75 - 1."""
    rng = random.Random(4)
    length, n = 150, 12_000
    w = [(m + 1) ** -0.75 for m in range(length)]
    xi = [rng.gauss(0.0, 1.0) for _ in range(n + length)]
    x = [sum(w[m] * xi[i + length - m] for m in range(length)) for i in range(n)]
    signs = [1.0 if v > 0 else -1.0 for v in x]
    gamma, amp = fit_sign_acf_exponent(signs, 30, 3)
    assert gamma == pytest.approx(0.5, abs=0.2) and 0.0 < amp < 1.5
    assert propagator_exponent(min(gamma, 1.0)) == pytest.approx(0.25, abs=0.1)
    with pytest.raises(ValueError, match="positive"):
        fit_sign_acf_exponent([1.0, -1.0] * 50, 4)


def test_response_function_hand_computed():
    signs = [1.0, -1.0, 1.0, 1.0]
    rets = [0.1, -0.2, 0.3, 0.05]
    # R(1) = mean(eps_n r_n); R(2) = mean over n=0..2 of eps_n (r_n + r_{n+1})
    resp = response_function(signs, rets, 2)
    assert resp[0] == pytest.approx((0.1 + 0.2 + 0.3 + 0.05) / 4)
    assert resp[1] == pytest.approx((1 * (0.1 - 0.2) - 1 * (-0.2 + 0.3) + 1 * (0.3 + 0.05)) / 3)
    with pytest.raises(ValueError, match="equal length"):
        response_function([1.0], [0.1, 0.2], 1)


def test_transient_impact_path_matches_gss_cost_and_sqrt_shape():
    times = [0.0, 0.25, 0.5, 1.0]
    trades = [400.0, 300.0, 200.0, 100.0]
    ker = exponential_kernel(1.0 / 50.0, 3.0)
    path = transient_impact_path(trades, times, ker)
    assert path.impact_before[0] == 0.0
    assert path.impact_after[0] == pytest.approx(400.0 / 50.0)
    decayed = path.impact_after[0] * math.exp(-3.0 * 0.25)
    assert path.impact_before[1] == pytest.approx(decayed)
    assert path.cost == pytest.approx(ow_discrete_cost(trades, times, 3.0, 50.0), rel=1e-12)
    m = [[ker(abs(a - b)) for b in times] for a in times]
    quad = 0.5 * sum(trades[i] * m[i][j] * trades[j] for i in range(4) for j in range(4))
    assert path.cost == pytest.approx(quad, rel=1e-12)
    sq = transient_impact_path(
        trades, times, lambda t: 0.01 * math.exp(-t), lambda x: math.copysign(abs(x) ** 0.5, x)
    )
    assert sq.impact_after[0] == pytest.approx(0.01 * 20.0)
    with pytest.raises(ValueError, match="equal length"):
        transient_impact_path([1.0], [0.0, 1.0], ker)


def test_round_schedule_vn_splits_over_cap_drops_zero_children_and_wide_band():
    """HOSE caps one order at 500,000 shares; zero-lot children are dropped; wide=True is +-20 %."""
    r = round_schedule_vn(
        [1_200_000.0, 30.0, 250.0, 40.0], reference_price=25_000.0, prices=[1.0e4] * 4
    )
    assert sum(r.trades) + r.odd_lot == 1_200_320 and r.trades[:2] == [500_000, 500_000]
    assert all(0 < x <= 500_000 and x % 100 == 0 for x in r.trades)
    assert r.parents[:3] == [0, 0, 0] and len(r.prices) == len(r.clipped) == len(r.trades)
    assert 1 not in r.parents and 3 not in r.parents  # the 30- and 40-share children vanish
    wide = round_schedule_vn([100.0], reference_price=25_000.0, prices=[1.0e4], wide=True)
    assert wide.band == (20_000.0, 30_000.0) and wide.prices == [20_000.0]
    assert round_schedule_vn([30.0, 40.0]).trades == []


def test_cj_order_flow_speed_is_finite_guarded_at_terminal_time():
    p = CarteaJaimungalLiquidation(k=1.0, phi=2.0, alpha=math.inf, horizon=1.0, b=0.5)
    flow = lambda _u: 0.3  # noqa: E731
    assert p.order_flow_speed(1.0, 0.0, flow) == 0.0
    assert p.order_flow_speed(1.0, 2.0, flow) == math.inf
