"""LASSO coordinate descent against scikit-learn's ``Lasso`` and its own convergence flag."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.stats.lasso import lasso, lasso_cv, lasso_path


def design(n: int = 60, p: int = 6, seed: int = 5) -> tuple[list[list[float]], list[float]]:
    """Seeded correlated design with population-standardised columns (the library's scale)."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        f = rng.gauss(0, 1)
        rows.append([0.6 * f + rng.gauss(0, 1) for _ in range(p)])
    for j in range(p):
        col = [r[j] for r in rows]
        mean = math.fsum(col) / n
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in col) / n)
        for r in rows:
            r[j] = (r[j] - mean) / sd
    noise = [rng.gauss(0, 1) for _ in range(n)]
    y = [1.5 * r[0] - 2.0 * r[2] + 0.7 * r[4] + e + 0.25 for r, e in zip(rows, noise, strict=True)]
    return rows, y


# Frozen from scikit-learn 1.10.0 (numpy 2.5.5):
#   Lasso(alpha=a, tol=1e-14, max_iter=1_000_000, fit_intercept=True).fit(X, y)
# on the standardised design above (same objective (1/2n)||y - b0 - Xb||^2 + a ||b||_1).
SKLEARN = {
    0.02: (
        0.22943312783723036,
        [1.484254994702839, 0.0, -1.9228939486678926, -0.05774603859751581,
         0.6588981124844189, 0.03355865331033937],
    ),
    0.1: (
        0.22943312783723036,
        [1.40621894481976, 0.0, -1.837216735676396, 0.0, 0.5923012825188176, 0.0],
    ),
    0.3: (
        0.22943312783723036,
        [1.240635791197125, 0.0, -1.5964767423468305, 0.0, 0.43087060064975485, 0.0],
    ),
    0.8: (
        0.22943312783723036,
        [0.826677907140532, 0.0, -0.9946267590229179, 0.0, 0.027293895977100142, 0.0],
    ),
}  # fmt: skip


@pytest.mark.parametrize("alpha", sorted(SKLEARN))
def test_lasso_matches_scikit_learn(alpha: float) -> None:
    x, y = design()
    intercept, coef = SKLEARN[alpha]
    fit = lasso(x, y, alpha, tol=1e-13)
    assert fit.converged
    assert fit.intercept == pytest.approx(intercept, abs=1e-9)
    assert list(fit.coef) == pytest.approx(coef, abs=1e-7)
    assert fit.selected == tuple(j for j, c in enumerate(coef) if c != 0.0)


def test_lasso_path_matches_scikit_learn_with_warm_starts() -> None:
    x, y = design()
    fits = lasso_path(x, y, [0.02, 0.1, 0.3, 0.8], tol=1e-13)
    for fit in fits:
        assert fit.converged
        assert list(fit.coef) == pytest.approx(SKLEARN[fit.penalty][1], abs=1e-7)


def test_lasso_rescaled_columns_give_rescaled_coefficients() -> None:
    x, y = design()
    scales = [2.0, 0.5, 10.0, 1.0, 4.0, 0.1]
    wide = [[v * s for v, s in zip(r, scales, strict=True)] for r in x]
    fit = lasso(wide, y, 0.1, tol=1e-13)
    assert list(fit.coef) == pytest.approx(
        [c / s for c, s in zip(SKLEARN[0.1][1], scales, strict=True)], abs=1e-7
    )


def test_lasso_column_in_tiny_units_is_not_taken_for_a_constant() -> None:
    # Standardising makes the fit equivariant to the units of a column; a column with standard
    # deviation 1e-13 used to fall under an absolute "constant" cut-off and get coefficient 0.
    x, y = design()
    tiny = [[v * 1e-13 if j == 2 else v for j, v in enumerate(r)] for r in x]
    fit = lasso(tiny, y, 0.1, tol=1e-13)
    assert fit.selected == (0, 2, 4)
    assert fit.coef[2] == pytest.approx(SKLEARN[0.1][1][2] / 1e-13, rel=1e-7)


_DEPOSIT = [(1 + 0.05 / 252) ** (i + 1) / (1 + 0.05 / 252) ** i - 1 for i in range(10)]


@pytest.mark.parametrize(
    "constant",
    [
        # ten copies of 123456.789 sum and divide back to a value one ulp off
        [123456.789] * 10,
        # 0.3 written two ways: the values themselves differ by an ulp
        [0.3 if i % 2 else 0.1 + 0.2 for i in range(10)],
        # daily returns of a deposit index: spread 1e-16, 2e-12 of their size
        _DEPOSIT,
    ],
)
def test_lasso_constant_column_gets_exactly_zero(constant: list[float]) -> None:
    # A column that is constant up to rounding, centred and standardised, becomes a regressor of
    # unit variance made of rounding noise: at penalty 0 the alternating 0.3 got -2e13.
    # Oracle: least squares on x alone, in closed form.
    rng = random.Random(1)
    x = [rng.gauss(0, 1) for _ in range(10)]
    y = [2.0 * v + rng.gauss(0, 0.1) for v in x]
    fit = lasso([[v, c] for v, c in zip(x, constant, strict=True)], y, 0.0)
    mx, my = math.fsum(x) / 10, math.fsum(y) / 10
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    slope = sxy / math.fsum((a - mx) ** 2 for a in x)
    assert fit.coef[1] == 0.0 and fit.selected == (0,)
    assert fit.coef[0] == pytest.approx(slope, rel=1e-9)
    assert fit.intercept == pytest.approx(my - slope * mx, rel=1e-9)


@pytest.mark.parametrize("unit", [1e-7, 1e7])
def test_lasso_rescaled_target_gives_rescaled_coefficients(unit: float) -> None:
    # The LASSO objective is homogeneous: y -> c y and alpha -> c alpha scale b0 and b by c.
    # The solver used to stop on an absolute coefficient change: a target of order 1e-7 (a
    # covariance of daily returns) stopped after a few sweeps, one of order 1e7 never met it.
    x, y = design()
    intercept, coef = SKLEARN[0.1]
    fit = lasso(x, [unit * v for v in y], unit * 0.1)
    assert fit.converged
    assert fit.intercept == pytest.approx(unit * intercept, rel=1e-9)
    assert list(fit.coef) == pytest.approx([unit * c for c in coef], abs=unit * 1e-7)
    assert fit.selected == (0, 2, 4)


def test_lasso_small_target_keeps_the_scikit_learn_support() -> None:
    # Strongly correlated columns, y of order 1e-6, default tolerance.  Frozen from
    # scikit-learn 1.9.1 (numpy 2.4.6): Lasso(alpha=0.05e-6, tol=1e-14).fit on the
    # population-standardised columns, coefficients mapped back to the original columns
    # and divided by 1e-6.  The old solver also selected column 7.
    rng = random.Random(2)
    rows = []
    for _ in range(50):
        common = rng.gauss(0, 1)
        rows.append([0.9 * common + 0.45 * rng.gauss(0, 1) for _ in range(10)])
    y = [r[0] - 0.7 * r[3] + 0.4 * r[6] + rng.gauss(0, 1) for r in rows]
    fit = lasso(rows, [1e-6 * v for v in y], 0.05e-6)
    sklearn_coef = [1.1272560893584334, -0.2991900807383363, 0.0, -0.3559679410666077, 0.0,
                    0.0, 0.05740167635873378, 0.0, -0.06449846998714208, 0.0]  # fmt: skip
    assert fit.selected == (0, 1, 3, 6, 8)
    assert [c / 1e-6 for c in fit.coef] == pytest.approx(sklearn_coef, abs=1e-7)


def test_lasso_converged_flag_reports_a_spent_iteration_budget() -> None:
    x, y = design()
    capped = lasso(x, y, 0.02, max_iter=1, tol=1e-13)
    assert not capped.converged and capped.n_iter == 1
    assert lasso(x, y, 0.02).converged
    assert lasso_cv(x, y, folds=4, n_penalties=10).converged
