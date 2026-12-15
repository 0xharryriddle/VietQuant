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


def test_lasso_converged_flag_reports_a_spent_iteration_budget() -> None:
    x, y = design()
    capped = lasso(x, y, 0.02, max_iter=1, tol=1e-13)
    assert not capped.converged and capped.n_iter == 1
    assert lasso(x, y, 0.02).converged
    assert lasso_cv(x, y, folds=4, n_penalties=10).converged
