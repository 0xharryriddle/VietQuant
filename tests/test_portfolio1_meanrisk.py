"""Scenario mean-risk optimisation, risk budgeting and the realistic constraints."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from vietquant.portfolio import (
    Constraints,
    mean_variance,
    minimum_variance,
    optimize,
    risk_parity,
)
from vietquant.portfolio.meanrisk import SCENARIO_OPTIMIZERS, mean_risk, risk_budgeting
from vietquant.portfolio.riskmeasures import euler_contributions, portfolio_risk, risk_gradient


def scen(t=40, n=3, seed=2):
    rng = random.Random(seed)
    return [[rng.gauss(0.002 * (i + 1), 0.01 * (i + 1)) for i in range(n)] for _ in range(t)]


def simplex_grid(step=100):
    return [
        (a / step, b / step, 1 - a / step - b / step)
        for a in range(step + 1)
        for b in range(step + 1 - a)
    ]


GRID = simplex_grid()


@pytest.mark.parametrize("measure", ["mad", "semi_mad", "cvar", "cdar", "mdd", "add", "worst"])
def test_lp_measures_are_at_least_as_good_as_the_brute_force_simplex_grid(measure):
    rows = scen()
    alloc = mean_risk(rows, measure, "min_risk", level=0.9)
    best = min(portfolio_risk(measure, w, rows, level=0.9) for w in GRID)
    got = portfolio_risk(measure, alloc.weights, rows, level=0.9)
    assert got <= best + 1e-12  # exact LP can only beat a finite grid
    assert got >= best - 2e-3 * (1 + best)  # ... and not by more than grid resolution allows
    assert sum(alloc.weights) == pytest.approx(1.0, abs=1e-9) and min(alloc.weights) >= -1e-12
    assert alloc.converged and alloc.kkt < 1e-6
    assert alloc.info["risk"] == pytest.approx(got, rel=1e-9)


@pytest.mark.parametrize("measure", ["evar", "ulcer", "gmd", "slpm", "semi_variance"])
def test_cutting_plane_measures_reach_the_grid_optimum_and_are_labelled_approximate(measure):
    rows = scen()
    alloc = mean_risk(rows, measure, "min_risk", level=0.9)
    best = min(portfolio_risk(measure, w, rows, level=0.9) for w in GRID)
    got = portfolio_risk(measure, alloc.weights, rows, level=0.9)
    assert got <= best * (1 + 1e-3) + 1e-12
    assert any("approximate" in n for n in alloc.notes)
    assert alloc.info["kelley_gap"] <= 1e-4


def factor_scen(seed, t=120, n=8):
    rng = random.Random(seed)
    vols = [0.01 + 0.02 * rng.random() for _ in range(n)]
    out = []
    for _ in range(t):
        f = rng.gauss(0, 1)
        out.append([0.0004 + v * (0.6 * f + 0.8 * rng.gauss(0, 1)) for v in vols])
    return out


def test_return_floor_lp_that_loses_feasibility_to_rounding_is_repaired():
    # the floor is the return of the minimum-semi-variance portfolio itself, so it is attainable
    rng = random.Random(20)
    n = rng.randint(3, 8)
    rows = [[rng.gauss(0.0004 * (i % 3), 0.008 + 0.002 * i) for i in range(n)] for _ in range(80)]
    mu = [sum(col) / 80 for col in zip(*rows, strict=True)]
    constraints = Constraints(upper=0.6, benchmark=[1 / n] * n,
                              tracking_error=rng.choice([0.001, 0.002, 0.004]))  # fmt: skip
    base = mean_risk(rows, "semi_variance", mu=mu, constraints=constraints)
    floor = sum(w * m for w, m in zip(base.weights, mu, strict=True))
    alloc = mean_risk(rows, "semi_variance", mu=mu, min_return=floor, constraints=constraints)
    assert alloc.converged
    assert portfolio_risk("semi_variance", alloc.weights, rows) == pytest.approx(
        portfolio_risk("semi_variance", base.weights, rows), rel=1e-4
    )


def test_minimum_evar_is_nothing_where_a_dollar_neutral_book_cannot_gain_in_the_tail():
    constraints = Constraints(long_only=False, lower=-0.4, upper=0.4, net_bounds=(0.0, 0.0))
    alloc = mean_risk(factor_scen(1, 120, 5), "evar", constraints=constraints)
    assert alloc.converged
    assert alloc.weights == (0.0,) * 5  # EVaR ≥ CVaR ≥ 0 for every such book here
    assert alloc.info["risk"] == 0.0


# minimum of the measure over long-only fully invested portfolios on factor_scen(seed), from
# cvxpy 1.10 with Clarabel: SOCP for std / slpm / ulcer, exponential cone for evar (level 0.95),
# all pairwise |r_s − r_u| for gmd
CVXPY_MIN_RISK = {
    ("std", 0): 0.011463776109122407,
    ("slpm", 0): 0.007968590460550406,
    ("slpm", 5): 0.005829185884774068,
    ("evar", 0): 0.02029234719104583,
    ("gmd", 0): 0.012910808858635358,
    ("ulcer", 0): 0.017785896754785775,
}


@pytest.mark.parametrize(("measure", "seed"), sorted(CVXPY_MIN_RISK))
def test_cutting_plane_measures_solve_ordinary_long_only_problems(measure, seed):
    rows = factor_scen(seed)
    alloc = mean_risk(rows, measure, "min_risk")
    assert sum(alloc.weights) == pytest.approx(1.0, abs=1e-9) and min(alloc.weights) >= 0.0
    got = portfolio_risk(measure, alloc.weights, rows)
    assert got == pytest.approx(CVXPY_MIN_RISK[measure, seed], rel=1e-5)
    assert alloc.converged


@pytest.mark.parametrize(("measure", "degree"), [("slpm", 1), ("semi_variance", 2)])
@pytest.mark.parametrize("scale", [1e-3, 1e3])
def test_cutting_plane_result_does_not_depend_on_the_units_of_the_returns(measure, degree, scale):
    # every measure here is positively homogeneous in the returns
    rows = factor_scen(3, t=90, n=6)
    ref = mean_risk(rows, measure, "min_risk")
    out = mean_risk([[v * scale for v in r] for r in rows], measure, "min_risk")
    assert out.weights == pytest.approx(ref.weights, abs=1e-4)
    assert out.info["risk"] == pytest.approx(ref.info["risk"] * scale**degree, rel=1e-6)


def test_long_short_cutting_planes_converge_within_the_cut_limit():
    # plain cutting planes are still 2e-4 from the optimum here; the minimum is HiGHS's solution
    # of the linear programme over all 7875 scenario pairs
    constraints = Constraints(long_only=False, lower=-0.4, upper=0.4, budget=0.95, max_gross=1.6)
    alloc = mean_risk(factor_scen(0, 126, 20), "gmd", constraints=constraints, max_cuts=340)
    assert alloc.converged and alloc.info["kelley_gap"] <= 5e-6
    assert alloc.info["risk"] == pytest.approx(0.010540826133762586, rel=1e-5)


def test_degenerate_cvar_programme_does_not_crawl_under_blands_rule():
    alloc = mean_risk(factor_scen(1, 300, 30), "cvar")
    assert alloc.info["risk"] == pytest.approx(0.015326122328382909, rel=1e-8)  # HiGHS
    assert alloc.iterations < 1000  # over 2000 pivots when a short stall switched to Bland's rule


def test_evar_of_a_money_market_fund_is_negative_and_is_the_minimum():
    rng = random.Random(4)
    rows = []
    for _ in range(120):
        f = rng.gauss(0, 1)
        risky = [0.0004 + v * (0.6 * f + 0.8 * rng.gauss(0, 1)) for v in (0.012, 0.02, 0.015)]
        rows.append([*risky, 2e-4 + 1e-5 * rng.gauss(0, 1)])
    alloc = mean_risk(rows, "evar")
    assert alloc.converged
    # cvxpy (Clarabel, exponential cone): the minimum is a gain
    assert alloc.info["risk"] == pytest.approx(-0.00017911335, rel=1e-4)


def test_risk_budgeting_refuses_a_deposit_whose_marginal_risk_is_rounding_noise():
    rows = [[*r, 0.05 / 252] for r in factor_scen(1, 120, 4)]
    with pytest.raises(ValueError, match="not positive"):
        risk_budgeting(rows, "gmd")


def test_tiny_cvar_lp_closed_form():
    # two assets, three scenarios; level 2/3 -> CVaR = worst scenario loss.
    rows = [[-0.04, 0.00], [0.02, 0.01], [0.03, 0.02]]
    alloc = mean_risk(rows, "cvar", "min_risk", level=2 / 3)
    # asset 2 never loses: all weight there, CVaR = -min(0, ...) -> worst loss is 0 (0.00 return)
    assert alloc.weights == pytest.approx((0.0, 1.0), abs=1e-9)
    assert alloc.info["risk"] == pytest.approx(0.0, abs=1e-12)
    # equal split: worst scenario return is -0.02 -> loss 0.02
    assert portfolio_risk("cvar", [0.5, 0.5], rows, level=2 / 3) == pytest.approx(0.02)


def test_min_cvar_converges_to_min_variance_on_gaussian_scenarios():
    np = pytest.importorskip("numpy")
    chol = np.array([[1.0, 0, 0], [0.6, 1.0, 0], [0.2, 0.5, 1.5]]) * 0.01
    cov = (chol @ chol.T).tolist()
    target = minimum_variance(cov).weights

    def mean_error(t: int) -> float:
        errs = []
        for seed in range(3):
            r = np.random.default_rng(seed).standard_normal((t, 3)) @ chol.T
            r = r - r.mean(0)  # centred: CVaR is then proportional to volatility
            a = mean_risk(r.tolist(), "cvar", "min_risk", level=0.8)
            errs.append(max(abs(x - y) for x, y in zip(a.weights, target, strict=True)))
        return sum(errs) / len(errs)

    small, large = mean_error(80), mean_error(500)
    assert large < 0.7 * small and large < 0.12


def test_utility_ratio_and_max_return_objectives_match_grid():
    rows = scen()
    mu = [sum(r[i] for r in rows) / len(rows) for i in range(3)]

    def ret(w):
        return sum(a * b for a, b in zip(mu, w, strict=True))

    for measure in ("cvar", "mad", "cdar"):
        u = mean_risk(rows, measure, "utility", risk_aversion=1.0)
        best_u = max(ret(w) - portfolio_risk(measure, w, rows) for w in GRID)
        assert u.objective >= best_u - 1e-12
        ratio = mean_risk(rows, measure, "ratio")
        best_r = max(ret(w) / portfolio_risk(measure, w, rows) for w in GRID)
        assert ratio.objective >= best_r - 1e-9
        assert ratio.objective == pytest.approx(ret(ratio.weights) / ratio.info["risk"], rel=1e-9)
        assert any("Charnes-Cooper" in n for n in ratio.notes)
    limit = 0.02
    m = mean_risk(rows, "mad", "max_return", risk_limit=limit)
    feasible = [w for w in GRID if portfolio_risk("mad", w, rows) <= limit + 1e-12]
    assert m.info["risk"] <= limit + 1e-9
    assert ret(m.weights) >= max(ret(w) for w in feasible) - 1e-12
    floor = mean_risk(rows, "cvar", "min_risk", min_return=ret((0.2, 0.3, 0.5)))
    assert floor.info["return"] >= ret((0.2, 0.3, 0.5)) - 1e-9


def test_ratio_with_regulariser_uses_dinkelbach_and_dominates_equal_weight():
    rows = scen()
    c = Constraints(l2=1e-3)
    out = mean_risk(rows, "cvar", "ratio", constraints=c)
    assert any("Dinkelbach" in n for n in out.notes)
    eq = [1 / 3] * 3
    mu = [sum(r[i] for r in rows) / len(rows) for i in range(3)]

    def score(w):
        num = sum(a * b for a, b in zip(mu, w, strict=True)) - 1e-3 * sum(x * x for x in w)
        return num / portfolio_risk("cvar", w, rows)

    assert score(out.weights) >= score(eq) - 1e-6


def test_risk_budgeting_hits_the_budgets():
    rng = random.Random(6)
    vols = [0.01, 0.015, 0.02, 0.03]
    raw = []
    for _ in range(300):
        f = rng.gauss(0, 1)  # common factor: every asset loses in the tail
        raw.append([v * (0.7 * f + 0.7 * rng.gauss(0, 1)) for v in vols])
    means = [sum(r[i] for r in raw) / 300 for i in range(4)]
    rows = [[v - m for v, m in zip(r, means, strict=True)] for r in raw]
    for measure in ("std", "semi_variance", "cvar"):
        a = risk_budgeting(rows, measure, [0.4, 0.3, 0.2, 0.1])
        rc = euler_contributions(measure, a.weights, rows)
        shares = [x / sum(rc) for x in rc]
        smooth = measure != "cvar"  # CVaR's gradient is piecewise constant: error plateaus
        assert shares == pytest.approx([0.4, 0.3, 0.2, 0.1], abs=1e-6 if smooth else 5e-3)
        assert a.converged or not smooth
        assert a.info["rc_error"] == pytest.approx(
            max(abs(x - y) for x, y in zip(shares, [0.4, 0.3, 0.2, 0.1], strict=True)), abs=1e-9
        )
        assert sum(a.weights) == pytest.approx(1.0)
    # std budgeting with equal budgets = equal risk contribution = classical risk parity
    from vietquant.portfolio import risk_parity, sample_covariance

    cov = sample_covariance(rows)
    rp = risk_parity(cov)
    eq = risk_budgeting(rows, "std")
    assert eq.weights == pytest.approx(rp.weights, abs=1e-6)
    with pytest.raises(ValueError, match="budgets"):
        risk_budgeting(rows, "std", [1, 2])


def test_risk_budgeting_accepts_a_hedge_asset():
    # two equity-like assets and one negatively correlated to them: at equal weights the hedge
    # lowers the portfolio volatility (negative marginal risk), yet the equal-risk portfolio exists
    rng = random.Random(0)
    rows = []
    for _ in range(250):
        m = rng.gauss(0, 1)
        rows.append([
            0.02 * (0.9 * m + 0.44 * rng.gauss(0, 1)),
            0.02 * (0.9 * m + 0.44 * rng.gauss(0, 1)),
            0.01 * (-0.6 * m + 0.8 * rng.gauss(0, 1)),
        ])  # fmt: skip
    assert risk_gradient("std", [1 / 3] * 3, rows)[2] < 0
    a = risk_budgeting(rows, "std")
    means = [sum(r[i] for r in rows) / 250 for i in range(3)]
    cov = [
        [sum((r[i] - means[i]) * (r[j] - means[j]) for r in rows) / 249 for j in range(3)]
        for i in range(3)
    ]
    rc = [a.weights[i] * sum(cov[i][j] * a.weights[j] for j in range(3)) for i in range(3)]
    assert [x / sum(rc) for x in rc] == pytest.approx([1 / 3] * 3, abs=1e-9)
    # cvxpy minimum of sqrt(y'Σy) − Σ ln(y_i)/3 over y > 0, rescaled to sum 1
    assert a.weights == pytest.approx([0.201601, 0.193551, 0.604848], abs=5e-5)
    assert a.converged


# cvxpy 1.10 (Clarabel, tolerance 1e-11): min cdar(y) − Σ b ln y over y > 0, rescaled to sum 1
@pytest.mark.parametrize(
    ("seed", "optimum"),
    [(7, [0.401441, 0.234700, 0.065802, 0.298058]), (11, [0.503872, 0.326598, 0.082868, 0.086662])],
)
def test_risk_budgeting_reaches_the_optimum_of_a_kinked_measure(seed, optimum):
    a = risk_budgeting(factor_scen(seed, n=4), "cdar", [0.4, 0.3, 0.2, 0.1])
    assert a.converged and a.weights == pytest.approx(optimum, abs=5e-6)
    assert a.info["gap"] <= 1e-8


@pytest.mark.parametrize("method", ["risk_budget", "risk_parity"])
def test_optimize_refuses_an_allocation_that_did_not_converge(method):
    rows = factor_scen(1, n=4)
    cov = [[sum(r[i] * r[j] for r in rows) / len(rows) for j in range(4)] for i in range(4)]
    if method == "risk_budget":
        direct = risk_budgeting(rows, "cvar", max_iter=1)
        options = {"returns": rows, "max_iter": 1}
    else:
        direct = risk_parity(cov, max_iter=1)
        options = {"cov": cov, "max_iter": 1}
    assert not direct.converged and sum(direct.weights) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="did not converge"):
        optimize(method, **options)


def test_risk_budgeting_refuses_a_measure_that_can_be_negative():
    # every scenario is a gain, so the worst-realisation loss is negative on every portfolio and
    # f(y) − Σ b ln y has no minimiser
    rows = [[0.01 + 0.001 * (t % 5), 0.02 + 0.001 * (t % 3)] for t in range(30)]
    with pytest.raises(ValueError, match="not positive"):
        risk_budgeting(rows, "worst")


def test_group_constraints_are_satisfied_to_1e9_in_every_solver():
    rows = scen(t=60, n=4, seed=8)
    cov = [[sum((r[i]) * (r[j]) for r in rows) / 60 for j in range(4)] for i in range(4)]
    mu = [0.001, 0.002, 0.003, 0.004]
    names = ["a", "b", "c", "d"]
    c = Constraints(groups={"fin": ["a", "b"], "tech": [2]},
                    group_bounds={"fin": (0.55, 0.6), "tech": (None, 0.1)})  # fmt: skip
    for alloc in (
        minimum_variance(cov, c, names),
        mean_variance(cov, mu, risk_aversion=4.0, constraints=c, names=names),
        mean_risk(rows, "cvar", constraints=c, names=names),
        mean_risk(rows, "mad", "ratio", constraints=c, names=names),
    ):
        d = alloc.as_dict()
        assert 0.55 - 1e-9 <= d["a"] + d["b"] <= 0.6 + 1e-9
        assert d["c"] <= 0.1 + 1e-9
        assert sum(alloc.weights) == pytest.approx(1.0, abs=1e-9)


def test_group_qp_matches_scipy_slsqp():
    np = pytest.importorskip("numpy")
    minimize = pytest.importorskip("scipy.optimize").minimize
    rng = np.random.default_rng(4)
    a = rng.standard_normal((9, 5))
    cov = (a.T @ a / 10).tolist()
    c = Constraints(groups={"g": [0, 1, 2]}, group_bounds={"g": (0.5, 0.6)}, upper=0.5)
    got = minimum_variance(cov, c)
    s = np.array(cov)
    cons = [
        {"type": "eq", "fun": lambda w: w.sum() - 1},
        {"type": "ineq", "fun": lambda w: w[:3].sum() - 0.5},
        {"type": "ineq", "fun": lambda w: 0.6 - w[:3].sum()},
    ]
    ref = minimize(lambda w: 0.5 * w @ s @ w, [0.2] * 5, bounds=[(0, 0.5)] * 5, constraints=cons,
                   method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})  # fmt: skip
    assert got.objective == pytest.approx(ref.fun, abs=1e-9)


def test_hard_turnover_net_and_long_short_caps():
    rows = scen(t=60, n=4, seed=9)
    cur = [0.25] * 4
    c = Constraints(current=cur, max_turnover=0.1)
    a = mean_risk(rows, "cvar", "utility", constraints=c)
    assert sum(abs(x - y) for x, y in zip(a.weights, cur, strict=True)) <= 0.1 + 1e-9
    cov = [[sum(r[i] * r[j] for r in rows) / 60 for j in range(4)] for i in range(4)]
    q = mean_variance(cov, [0.001, 0.002, 0.003, 0.004], risk_aversion=2.0, constraints=c)
    assert sum(abs(x - y) for x, y in zip(q.weights, cur, strict=True)) <= 0.1 + 1e-9
    ls = Constraints(long_only=False, lower=-0.5, upper=0.8, net_bounds=(0.2, 0.4),
                     max_long=1.0, max_short=0.4, max_gross=1.4)  # fmt: skip
    mu_ls = [0.004, 0.001, -0.002, -0.003]
    for alloc in (
        mean_variance(cov, mu_ls, constraints=ls),
        mean_risk(rows, "cvar", "utility", constraints=ls, mu=mu_ls),
    ):
        w = alloc.weights
        assert 0.2 - 1e-9 <= sum(w) <= 0.4 + 1e-9
        assert sum(max(v, 0) for v in w) <= 1.0 + 1e-9
        assert sum(max(-v, 0) for v in w) <= 0.4 + 1e-9
        assert sum(abs(v) for v in w) <= 1.4 + 1e-8


def test_cardinality_matches_exhaustive_subsets_n6():
    rng = random.Random(3)
    n = 6
    a = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n + 3)]
    cov = [[sum(a[k][i] * a[k][j] for k in range(n + 3)) / 10 for j in range(n)] for i in range(n)]
    for k in (2, 3):
        got = minimum_variance(cov, Constraints(max_assets=k))
        best = math.inf
        for subset in itertools.combinations(range(n), k):
            lo = [0.0] * n
            up = [1.0 if i in subset else 0.0 for i in range(n)]
            best = min(best, minimum_variance(cov, Constraints(lower=lo, upper=up)).objective)
        assert got.objective == pytest.approx(best, abs=1e-12)
        assert sum(1 for v in got.weights if v > 0) <= k
        assert any("exact branch-and-bound" in note for note in got.notes)
    mu = [0.001 * (i + 1) for i in range(n)]
    held = mean_variance(cov, mu, risk_aversion=3.0,
                         constraints=Constraints(max_assets=4, min_weight=0.1))  # fmt: skip
    assert all(v == 0.0 or v >= 0.1 - 1e-9 for v in held.weights)
    assert sum(1 for v in held.weights if v > 0) <= 4
    heur = minimum_variance(cov, Constraints(max_assets=3, cardinality="heuristic"))
    assert any("heuristic" in note for note in heur.notes)
    exact = minimum_variance(cov, Constraints(max_assets=3))
    assert heur.objective >= exact.objective - 1e-12


def test_cardinality_with_scenario_measure():
    rows = scen(t=50, n=4, seed=12)
    got = mean_risk(rows, "cvar", constraints=Constraints(max_assets=2))
    assert sum(1 for v in got.weights if v > 1e-9) <= 2
    best = math.inf
    for subset in itertools.combinations(range(4), 2):
        up = [1.0 if i in subset else 0.0 for i in range(4)]
        sub = mean_risk(rows, "cvar", constraints=Constraints(lower=0.0, upper=up))
        best = min(best, sub.info["risk"])
    assert got.info["risk"] == pytest.approx(best, abs=1e-9)


def test_tracking_error_limit_and_zero_pins_benchmark():
    rows = scen(t=60, n=3, seed=14)
    cov = [[sum(r[i] * r[j] for r in rows) / 59 for j in range(3)] for i in range(3)]
    bench = [0.5, 0.3, 0.2]
    mu = [0.001, 0.003, 0.002]
    c = Constraints(benchmark=bench, tracking_error=0.004)
    a = mean_variance(cov, mu, risk_aversion=0.5, constraints=c)
    d = [x - y for x, y in zip(a.weights, bench, strict=True)]
    te = math.sqrt(sum(d[i] * cov[i][j] * d[j] for i in range(3) for j in range(3)))
    assert te <= 0.004 * (1 + 1e-6)
    pinned = minimum_variance(cov, Constraints(benchmark=bench, tracking_error=0.0))
    assert pinned.weights == pytest.approx(bench, abs=1e-9)
    with pytest.raises(ValueError, match="given together"):
        Constraints(benchmark=bench)
    # scenario version
    s = mean_risk(
        rows, "cvar", "utility", constraints=Constraints(benchmark=bench, tracking_error=0.003)
    )
    ds = [x - y for x, y in zip(s.weights, bench, strict=True)]
    sc = [
        [
            sum(
                (r[i] - sum(q[i] for q in rows) / 60) * (r[j] - sum(q[j] for q in rows) / 60)
                for r in rows
            )
            / 59
            for j in range(3)
        ]
        for i in range(3)
    ]
    te_s = math.sqrt(sum(ds[i] * sc[i][j] * ds[j] for i in range(3) for j in range(3)))
    assert te_s <= 0.003 * (1 + 1e-5)
    zero = mean_risk(rows, "cvar", constraints=Constraints(benchmark=bench, tracking_error=0.0))
    assert zero.weights == pytest.approx(bench, abs=1e-9)


def test_l2_regularisation_pulls_towards_equal_weights():
    rows = scen(t=60, n=3, seed=15)
    cov = [[sum(r[i] * r[j] for r in rows) / 60 for j in range(3)] for i in range(3)]
    base = minimum_variance(cov).weights
    reg = minimum_variance(cov, Constraints(l2=1.0)).weights
    spread = lambda w: max(w) - min(w)  # noqa: E731
    assert spread(reg) < spread(base)
    # closed form for an unconstrained-by-bounds problem: (S + 2 l2 I) w = nu 1
    from vietquant.numerics.linalg import solve

    h = [[cov[i][j] + (2.0 if i == j else 0.0) for j in range(3)] for i in range(3)]
    y = solve(h, [1.0] * 3)
    exact = [v / sum(y) for v in y]
    assert reg == pytest.approx(exact, abs=1e-8)
    cv = mean_risk(rows, "cvar", constraints=Constraints(l2=0.5))
    assert (
        max(cv.weights) - min(cv.weights)
        <= max(mean_risk(rows, "cvar").weights) - min(mean_risk(rows, "cvar").weights) + 1e-9
    )


def test_registry_dispatch_and_rejections():
    rows = scen()
    assert "min_cvar" in SCENARIO_OPTIMIZERS
    a = optimize("min_cvar", returns=rows, level=0.9)
    b = mean_risk(rows, "cvar", "min_risk", level=0.9)
    assert a.weights == pytest.approx(b.weights)
    r = optimize("risk_budget", returns=rows, measure="std")
    assert sum(r.weights) == pytest.approx(1.0)
    m = optimize("mean_risk", returns=rows, measure="mad", objective="ratio")
    assert m.method == "mean_risk:mad:ratio"
    with pytest.raises(ValueError, match="scenario matrix"):
        optimize("min_cvar")
    with pytest.raises(ValueError, match="unknown optimizer"):
        optimize("magic", [[1.0]])
    with pytest.raises(ValueError, match="unknown risk measure"):
        mean_risk(rows, "nope")
    with pytest.raises(ValueError, match="objective"):
        mean_risk(rows, "cvar", "best")
    with pytest.raises(ValueError, match="risk_limit"):
        mean_risk(rows, "cvar", "min_risk", risk_limit=0.1)
    with pytest.raises(ValueError, match="infeasible"):
        mean_risk(rows, "cvar", "max_return", risk_limit=1e-9)
    with pytest.raises(ValueError, match="does not support|supports only"):
        from vietquant.portfolio import risk_parity

        risk_parity([[1.0, 0.0], [0.0, 1.0]], constraints=Constraints(max_assets=1))


def test_ratio_rejects_when_no_positive_excess_return():
    rows = [[-0.01 - 0.001 * ((t + i) % 3) for i in range(2)] for t in range(12)]
    with pytest.raises(ValueError, match="positive excess return"):
        mean_risk(rows, "mad", "ratio")
