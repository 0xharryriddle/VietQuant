"""Wave H audit regressions for ``vietquant.portfolio`` (references: cvxpy/Clarabel, HiGHS via
scipy ``linprog``, scikit-learn ``graphical_lasso``; the numbers below were produced offline)."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.portfolio import (
    Constraints,
    enhanced_index,
    graphical_lasso,
    max_sharpe,
    mean_risk,
    mean_variance,
    minimum_variance,
    risk_parity,
)

# 4 assets, upper bound 0.4: the Sharpe curve along the efficient frontier is flat for large θ
# (maximum-return corner) and peaks in a window narrower than one decade of θ.
_COV4 = [
    [0.00021824522714, -0.00018622405123, 6.5019268942e-05, -1.3447229587e-05],
    [-0.00018622405123, 0.00030912076746, 8.2270686216e-05, 0.00023279282688],
    [6.5019268942e-05, 8.2270686216e-05, 0.00019417945031, 0.00022095311705],
    [-1.3447229587e-05, 0.00023279282688, 0.00022095311705, 0.00045994221492],
]
_MU4 = [-0.00010027143918, 0.0013625934445, -0.00020543469211, 0.0013745452927]


def test_max_sharpe_finds_narrow_peak_behind_a_flat_plateau() -> None:
    a = max_sharpe(_COV4, _MU4, constraints=Constraints(upper=0.4))
    # cvxpy Charnes-Cooper reference: 0.0881412752 at (0.4, 0.4, 0, 0.2); the old golden search
    # stalled on the plateau and returned (0.2, 0.4, 0, 0.4) with 0.0814042.
    assert a.info["sharpe"] == pytest.approx(0.08814127575, rel=1e-6)
    assert a.weights == pytest.approx((0.4, 0.4, 0.0, 0.2), abs=1e-6)


@pytest.mark.parametrize("fn", [minimum_variance, risk_parity])
def test_indefinite_covariance_is_rejected(fn) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="positive semi-definite"):
        fn([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError, match="positive semi-definite"):
        mean_variance([[1.0, 2.0], [2.0, 1.0]], [0.1, 0.2])
    with pytest.raises(ValueError, match="positive semi-definite"):
        max_sharpe([[1.0, 2.0], [2.0, 1.0]], [0.1, 0.2])


def test_singular_psd_covariance_is_still_accepted() -> None:
    cov = [[0.04, 0.04, 0.0], [0.04, 0.04, 0.0], [0.0, 0.0, 0.01]]
    w = minimum_variance(cov).weights
    assert sum(w) == pytest.approx(1.0)


def test_graphical_lasso_penalises_off_diagonal_only() -> None:
    s = [[1.0, 0.6, 0.2], [0.6, 2.0, -0.3], [0.2, -0.3, 1.5]]
    alpha = 0.25
    w, theta = graphical_lasso(s, alpha, tol=1e-12, max_iter=500)
    for i in range(3):
        # unpenalised diagonal: W_ii = S_ii (scikit-learn convention), not S_ii + alpha
        assert w[i][i] == pytest.approx(s[i][i], abs=1e-10)
    # reference (cvxpy: max logdet - tr(S T) - alpha * sum|T_offdiag|): the sparse precision
    assert theta[0][1] != 0.0
    for i in range(3):
        for j in range(3):
            if i != j:
                gap = w[i][j] - s[i][j]
                assert abs(gap) <= alpha + 1e-8
                if abs(theta[i][j]) > 1e-9:
                    assert gap == pytest.approx(alpha * math.copysign(1.0, theta[i][j]), abs=1e-7)


def _returns(seed: int, t: int, n: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.gauss(0.0005, 0.01) for _ in range(n)] for _ in range(t)]


def test_mean_risk_drawdown_lp_is_optimal_at_return_scale() -> None:
    rows = _returns(7, 24, 3)
    a = mean_risk(rows, "mdd", constraints=Constraints(upper=0.6))
    # HiGHS optimum of the same LP: 0.013826872860589612 (the fixed 1e-8 LP perturbation of the
    # old code left it 5.6e-7 relative high at this scale).
    assert a.objective == pytest.approx(0.013826872860589612, rel=1e-7)


def test_mean_risk_risk_limit_is_not_exceeded() -> None:
    rows = _returns(7, 24, 3)
    limit = 0.008
    a = mean_risk(rows, "cvar", "max_return", risk_limit=limit, constraints=Constraints(upper=0.6))
    assert a.info["risk"] <= limit * (1.0 + 1e-9)  # was 0.00800001 before the polish loop
    # HiGHS optimum 0.001092261369836272
    assert a.objective == pytest.approx(0.001092261369836272, rel=1e-6)


def test_enhanced_index_non_binding_budget_returns_the_exact_box_optimum() -> None:
    bench = [0.1411, 0.1877, 0.1097, 0.0471, 0.367, 0.1469, 0.0004]
    signal = [0.0001, 0.0016, 0.0059, -0.015, -0.0052, 0.0207, -0.0195]
    n = len(bench)
    cov = [[1e-4 if i == j else 0.0 for j in range(n)] for i in range(n)]
    cap = 0.2
    out = enhanced_index(signal, bench, cov, 0.01, cap, 0.0)
    budget = sum(bench)
    assert sum(out.weights) == pytest.approx(budget, abs=1e-9)
    # independent greedy solution of the box LP: start at the lower bounds, fill by signal
    lo = [max(0.0, b - cap) for b in bench]
    up = [min(1.0, b + cap) for b in bench]
    expect = list(lo)
    room = budget - sum(lo)
    for i in sorted(range(n), key=lambda k: -signal[k]):
        take = min(room, up[i] - lo[i])
        expect[i] += take
        room -= take
    assert out.weights == pytest.approx(expect, abs=1e-7)
    assert "not binding" in out.notes[0]


def test_tracking_error_zero_does_not_bypass_weight_bounds() -> None:
    cov = [[0.04, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.06]]
    bad = Constraints(upper=0.5, benchmark=[1.0, 0.0, 0.0], tracking_error=0.0)
    with pytest.raises(ValueError, match="violates the weight bounds"):
        minimum_variance(cov, bad)  # used to return the benchmark (1, 0, 0) despite upper=0.5
    ok = Constraints(upper=0.5, benchmark=[0.5, 0.5, 0.0], tracking_error=0.0)
    assert minimum_variance(cov, ok).weights == pytest.approx((0.5, 0.5, 0.0))


def test_discrete_allocation_accepts_numpy_style_float_subclasses() -> None:
    class Np64(float):  # numpy >= 2 prints float64 as ``np.float64(0.5)``
        def __repr__(self) -> str:
            return f"np.float64({float(self)!r})"

    from vietquant.portfolio import discrete_allocation

    out = discrete_allocation(
        {"a": Np64(0.5), "b": Np64(0.5)}, {"a": Np64(10.0), "b": 20.0}, 10_000
    )
    assert out.shares == {"a": 500, "b": 200}
