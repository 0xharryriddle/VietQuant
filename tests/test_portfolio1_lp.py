"""Bounded simplex LP solver: vertex-enumeration oracle, certificates and edge cases."""

from __future__ import annotations

import itertools
import math
import random

import pytest

from vietquant.portfolio.lp import INF, LPModel, solve_lp


def solve_linear(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting; ``None`` when singular."""
    n = len(a)
    m = [row[:] + [rhs] for row, rhs in zip(a, b, strict=True)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-10:
            return None
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [m[i][n] / m[i][i] for i in range(n)]


def brute_force(c, a_ub, b_ub, a_eq, b_eq, lo, up):
    """Minimum over all vertices of the (bounded) polytope; ``None`` if it has none."""
    n = len(c)
    # every constraint as (row, rhs, is_equality)
    cons = [(r, v, False) for r, v in zip(a_ub, b_ub, strict=True)]
    cons += [(r, v, True) for r, v in zip(a_eq, b_eq, strict=True)]
    for j in range(n):
        e = [1.0 if k == j else 0.0 for k in range(n)]
        cons.append((e, lo[j], True))
        cons.append((e, up[j], True))
    best = None
    for pick in itertools.combinations(range(len(cons)), n):
        x = solve_linear([cons[k][0] for k in pick], [cons[k][1] for k in pick])
        if x is None:
            continue
        ok = all(lo[j] - 1e-7 <= x[j] <= up[j] + 1e-7 for j in range(n))
        ok = ok and all(
            sum(p * q for p, q in zip(r, x, strict=True)) <= v + 1e-7
            for r, v in zip(a_ub, b_ub, strict=True)
        )
        ok = ok and all(
            abs(sum(p * q for p, q in zip(r, x, strict=True)) - v) <= 1e-7
            for r, v in zip(a_eq, b_eq, strict=True)
        )
        if ok:
            val = sum(p * q for p, q in zip(c, x, strict=True))
            best = val if best is None else min(best, val)
    return best


def random_lp(rng: random.Random):
    n = rng.randint(2, 4)
    c = [rng.uniform(-1, 1) for _ in range(n)]
    lo = [rng.choice([0.0, -1.0, -2.0]) for _ in range(n)]
    up = [lo[j] + rng.uniform(0.5, 3.0) for j in range(n)]
    a_ub = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(rng.randint(0, 4))]
    b_ub = [rng.uniform(-0.5, 2.0) for _ in a_ub]
    a_eq = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(rng.randint(0, 1))]
    b_eq = [rng.uniform(-0.5, 0.5) for _ in a_eq]
    return c, a_ub, b_ub, a_eq, b_eq, lo, up


@pytest.mark.parametrize("backend", ["python", "numpy"])
def test_random_lps_match_vertex_enumeration_with_certificate(backend):
    if backend == "numpy":
        pytest.importorskip("numpy")
    rng = random.Random(11)
    optimal = infeasible = 0
    for _ in range(120):
        c, a_ub, b_ub, a_eq, b_eq, lo, up = random_lp(rng)
        res = solve_lp(c, a_ub=a_ub or None, b_ub=b_ub or None, a_eq=a_eq or None,
                       b_eq=b_eq or None, lower=lo, upper=up, backend=backend)  # fmt: skip
        ref = brute_force(c, a_ub, b_ub, a_eq, b_eq, lo, up)
        if ref is None:
            assert res.status == "infeasible"
            infeasible += 1
        else:
            assert res.status == "optimal"
            assert res.objective == pytest.approx(ref, abs=1e-7)
            assert res.kkt < 1e-6 and res.primal_residual < 1e-7
            optimal += 1
    assert optimal > 40 and infeasible > 5


def test_maximize_flips_sign_and_duals():
    # max x + 2y s.t. x + y <= 4, x <= 3, y <= 2  ->  (2, 2), objective 6
    res = solve_lp([1, 2], a_ub=[[1, 1]], b_ub=[4], upper=[3, 2], maximize=True)
    assert res.status == "optimal"
    assert res.x == pytest.approx((2.0, 2.0), abs=1e-9)
    assert res.objective == pytest.approx(6.0)
    # shadow price of the binding row is +1 for a maximisation
    assert res.y[0] == pytest.approx(1.0, abs=1e-9)
    assert res.kkt < 1e-9


def test_free_variables_and_equalities():
    # min x subject to x - y = 1, y >= -3 (x free): x = y + 1 >= -2
    res = solve_lp([1, 0], a_eq=[[1, -1]], b_eq=[1], lower=[-INF, -3.0], upper=[INF, INF])
    assert res.status == "optimal" and res.objective == pytest.approx(-2.0)


def test_unbounded_and_infeasible_status():
    assert solve_lp([-1.0], upper=[INF]).status == "unbounded"
    assert solve_lp([1.0], a_ub=[[1.0], [-1.0]], b_ub=[1.0, -2.0]).status == "infeasible"
    assert solve_lp([1.0], lower=[2.0], upper=[1.0]).status == "infeasible"


def test_degenerate_lp_terminates():
    # many redundant tight rows through the optimum
    n = 4
    rows = [[1.0] * n for _ in range(6)] + [
        [1.0 if i == j else 0.0 for j in range(n)] for i in range(n) for _ in range(2)
    ]
    rhs = [1.0] * 6 + [1.0] * (2 * n)
    res = solve_lp([-1.0, -2.0, -3.0, -4.0], a_ub=rows, b_ub=rhs)
    assert res.status == "optimal" and res.objective == pytest.approx(-4.0)


@pytest.mark.parametrize(
    ("seed", "optimum"),
    [(2511, -123923899.11), (2551, 21344383.88), (2562, -97112873.83), (2564, 13414492.69)],
)
def test_rounding_in_large_amounts_is_not_taken_for_an_infeasible_programme(seed, optimum):
    # amounts near 1e8 and three nearly parallel rows: a basic value is a few cents outside its
    # bounds, which is rounding; the expected optima are HiGHS's
    rng = random.Random(seed)
    n, big = 12, 1e8
    rows = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(10)]
    for i in (1, 2):
        rows[i] = [v + 1e-5 * rng.gauss(0, 1) for v in rows[0]]
    point = [big * rng.random() if rng.random() < 0.6 else 0.0 for _ in range(n)]
    m = LPModel()
    for j in range(n):
        m.add_var(0.0, max(1.2 * point[j], 0.01 * big), rng.gauss(0, 1))
    for row in rows:
        value = sum(a * x for a, x in zip(row, point, strict=True))
        side = rng.randrange(3)  # both sides, upper only, lower only
        m.add_row(dict(enumerate(row)), -INF if side == 1 else value, INF if side == 2 else value)
    res = m.solve(max_iter=2000)
    assert res.status == "optimal" and res.objective == pytest.approx(optimum, rel=1e-8)


def test_ranged_rows_and_model_builder():
    m = LPModel()
    x = m.add_var(0.0, 10.0, cost=1.0)
    y = m.add_var(0.0, 10.0, cost=2.0)
    m.add_row({x: 1.0, y: 1.0}, 3.0, 5.0)  # 3 <= x + y <= 5
    res = m.solve()
    assert res.x == pytest.approx((3.0, 0.0)) and res.objective == pytest.approx(3.0)
    res_max = m.solve(maximize=True)
    assert res_max.objective == pytest.approx(10.0)  # y = 5
    with pytest.raises(ValueError, match="unknown variable"):
        m.add_row({7: 1.0}, 0, 1)
    with pytest.raises(ValueError, match="finite"):
        m.add_row({x: math.nan}, 0, 1)


def test_backends_agree_on_a_larger_problem():
    pytest.importorskip("numpy")
    rng = random.Random(5)
    t, n = 40, 4
    rows = [[rng.gauss(0, 0.02) for _ in range(n)] for _ in range(t)]

    def build():
        m = LPModel()
        w = m.add_vars(n)
        alpha = m.add_var(-INF, INF)
        u = m.add_vars(t)
        m.add_row({j: 1.0 for j in w}, 1.0, 1.0)
        for s in range(t):
            m.add_row({**{w[i]: rows[s][i] for i in range(n)}, u[s]: 1.0, alpha: 1.0}, 0.0, INF)
        for j in u:
            m.cost[j] = 1.0 / (t * 0.1)
        m.cost[alpha] = 1.0
        return m

    a = build().solve(backend="python")
    b = build().solve(backend="numpy")
    assert a.status == b.status == "optimal"
    assert a.objective == pytest.approx(b.objective, abs=1e-9)
    assert b.backend == "numpy" and a.backend == "python"


def test_invalid_backend_and_shapes():
    with pytest.raises(ValueError, match="backend"):
        solve_lp([1.0], backend="gpu")
    with pytest.raises(ValueError, match="one coefficient per variable"):
        solve_lp([1.0, 1.0], a_ub=[[1.0]], b_ub=[1.0])
