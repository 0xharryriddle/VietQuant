"""LASSO by cyclic coordinate descent, with K-fold cross-validated penalty (stdlib only).

Minimises ``(1 / 2n) ‖y − b₀ − X β‖² + λ ‖β‖₁`` (Tibshirani 1996) with an unpenalised
intercept.  Columns are standardised internally (mean 0, population std 1), so ``λ`` acts on
the same scale for every regressor, and coefficients are returned on the original scale; a
column that is constant up to rounding (its values span at most ``1e-9`` of their largest
magnitude) gets coefficient ``0``.  The target is centred and divided by its population
std inside the solver (``λ`` with it), so the stopping rule does not depend on the units of
``y``; ``λ`` and the coefficients are given and returned in the units of the data.
Coordinate descent with soft-thresholding follows
Friedman, Hastie and Tibshirani (2010); :func:`lasso_path` warm-starts along a decreasing
``λ`` grid from ``λ_max`` (the smallest penalty that zeroes every coefficient).
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.stats._validate import int_at_least, is_flat

Matrix = list[list[float]]


@dataclass(frozen=True, slots=True)
class LassoFit:
    """``intercept`` and ``coef`` on the original scale, the ``penalty`` used and the support.

    ``converged`` is ``False`` when coordinate descent used all ``max_iter`` sweeps with the
    largest coefficient change still at or above ``tol`` (measured on standardised columns and
    a target of unit std): the coefficients are then not a verified optimum.
    """

    intercept: float
    coef: tuple[float, ...]
    penalty: float
    n_iter: int
    converged: bool = True

    @property
    def selected(self) -> tuple[int, ...]:
        """Indices of the non-zero coefficients."""
        return tuple(j for j, b in enumerate(self.coef) if b != 0.0)


def _check(X: Sequence[Sequence[float]], y: Sequence[float]) -> tuple[Matrix, list[float]]:
    rows = [[float(v) for v in r] for r in X]
    target = [float(v) for v in y]
    if not rows or len(rows) != len(target):
        raise ValueError("X and y must be non-empty with one row per observation")
    width = len(rows[0])
    if width < 1 or any(len(r) != width for r in rows):
        raise ValueError("X must be a rectangular matrix with at least one column")
    if not all(math.isfinite(v) for r in rows for v in r) or not all(map(math.isfinite, target)):
        raise ValueError("X and y must contain only finite numbers")
    return rows, target


class _Standardised:
    """Column-standardised design (columns as lists) and a centred target of unit std.

    The solver works in these units: coefficients ``beta_j`` belong to standardised column
    ``j`` and are in units of ``y_scale``, so the penalty is divided by ``y_scale`` and the
    stopping tolerance is free of the units of ``y``.
    """

    def __init__(self, rows: Matrix, y: Sequence[float]) -> None:
        n, p = len(rows), len(rows[0])
        self.n, self.p = n, p
        self.means = [math.fsum(r[j] for r in rows) / n for j in range(p)]
        self.scales: list[float] = []
        self.cols: Matrix = []
        for j in range(p):
            if is_flat([r[j] for r in rows]):
                # constant up to rounding: centred and divided by its spread, the rounding
                # noise (of the data or of the mean) would become a regressor of unit variance
                self.scales.append(0.0)
                self.cols.append([0.0] * n)
                continue
            centred = [r[j] - self.means[j] for r in rows]
            sd = math.sqrt(math.fsum(v * v for v in centred) / n)
            self.scales.append(sd)
            self.cols.append([v / sd for v in centred] if sd > 0.0 else [0.0] * n)
        self.y_mean = math.fsum(y) / n
        centred_y = [v - self.y_mean for v in y]
        sd_y = math.sqrt(math.fsum(v * v for v in centred_y) / n)
        # a constant target has nothing to explain: every coefficient stays 0 at any scale
        self.y_scale = sd_y if sd_y > 0.0 else 1.0
        self.y = [v / self.y_scale for v in centred_y]

    def lambda_max(self) -> float:
        corr = [
            abs(math.fsum(c * v for c, v in zip(col, self.y, strict=True))) for col in self.cols
        ]
        return max(corr) / self.n * self.y_scale

    def solve(
        self, lam: float, beta: list[float], max_iter: int, tol: float
    ) -> tuple[list[float], int, bool]:
        n = self.n
        resid = list(self.y)
        for j, b in enumerate(beta):
            if b:
                col = self.cols[j]
                for i in range(n):
                    resid[i] -= col[i] * b
        live = [j for j in range(self.p) if self.scales[j] > 0.0]
        lam = lam / self.y_scale
        n_iter = 0
        converged = False
        while n_iter < max_iter:
            n_iter += 1
            largest = 0.0
            for j in live:
                col, old = self.cols[j], beta[j]
                rho = sum(c * r for c, r in zip(col, resid, strict=True)) / n + old
                new = math.copysign(max(abs(rho) - lam, 0.0), rho)
                if new != old:
                    delta = new - old
                    for i in range(n):
                        resid[i] -= col[i] * delta
                    beta[j] = new
                    largest = max(largest, abs(delta))
            if largest < tol:
                converged = True
                break
        return beta, n_iter, converged

    def unscale(self, beta: Sequence[float], lam: float, n_iter: int, converged: bool) -> LassoFit:
        coef = [
            b * self.y_scale / s if s > 0.0 else 0.0 for b, s in zip(beta, self.scales, strict=True)
        ]
        intercept = self.y_mean - math.fsum(c * m for c, m in zip(coef, self.means, strict=True))
        return LassoFit(intercept, tuple(coef), lam, n_iter, converged)


def lasso(
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    penalty: float,
    *,
    max_iter: int = 10_000,
    tol: float = 1e-9,
) -> LassoFit:
    """Fit the LASSO at one ``penalty`` (``λ >= 0``; ``0`` is least squares when identified)."""
    if isinstance(penalty, bool) or not isinstance(penalty, int | float) or not penalty >= 0:
        raise ValueError("penalty must be a number >= 0")
    rows, target = _check(X, y)
    design = _Standardised(rows, target)
    beta, n_iter, converged = design.solve(float(penalty), [0.0] * design.p, max_iter, tol)
    return design.unscale(beta, float(penalty), n_iter, converged)


def lambda_grid(
    X: Sequence[Sequence[float]], y: Sequence[float], n: int = 50, ratio: float = 1e-3
) -> list[float]:
    """``n`` log-spaced penalties from ``λ_max`` down to ``ratio · λ_max``."""
    rows, target = _check(X, y)
    int_at_least(n, "n", 2)
    if not 0.0 < ratio < 1.0:
        raise ValueError("ratio must be in (0, 1)")
    top = _Standardised(rows, target).lambda_max()
    if top <= 0.0:
        return [0.0]
    top *= 1.0 + 1e-9  # guard the rounding of the first coordinate step
    return [top * ratio ** (k / (n - 1)) for k in range(n)]


def lasso_path(
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    penalties: Sequence[float],
    *,
    max_iter: int = 10_000,
    tol: float = 1e-9,
) -> list[LassoFit]:
    """Fits for decreasing ``penalties``, each warm-started from the previous solution."""
    rows, target = _check(X, y)
    design = _Standardised(rows, target)
    beta = [0.0] * design.p
    out = []
    for lam in sorted((float(v) for v in penalties), reverse=True):
        beta, n_iter, converged = design.solve(lam, list(beta), max_iter, tol)
        out.append(design.unscale(beta, lam, n_iter, converged))
    return out


def lasso_cv(
    X: Sequence[Sequence[float]],
    y: Sequence[float],
    *,
    folds: int = 5,
    n_penalties: int = 50,
    ratio: float = 1e-3,
    rule: str = "min",
    seed: int = 0,
    shuffle: bool = True,
) -> LassoFit:
    """LASSO with the penalty chosen by K-fold cross-validated mean squared error.

    With ``shuffle=True`` observations are assigned to folds by a ``seed``-shuffled
    permutation (they are treated as exchangeable, e.g. test assets in a cross-section).  For
    time series pass ``shuffle=False``: the folds are then contiguous blocks of rows in their
    given order, so the neighbours in time of a held-out row are mostly held out with it and
    serial dependence does not reward overfitting (``seed`` is unused).  ``rule="min"`` takes
    the penalty with the lowest CV error, ``"1se"`` the largest penalty within one standard
    error of it (a sparser model).  The final model is refitted on all rows.
    """
    rows, target = _check(X, y)
    folds = int_at_least(folds, "folds", 2)
    if rule not in ("min", "1se"):
        raise ValueError("rule must be 'min' or '1se'")
    n = len(rows)
    if n < 2 * folds:
        raise ValueError(f"need at least {2 * folds} observations for {folds}-fold CV")
    grid = lambda_grid(rows, target, n_penalties, ratio)
    if shuffle:
        order = list(range(n))
        random.Random(seed).shuffle(order)
        fold_of = {i: k % folds for k, i in enumerate(order)}
    else:
        fold_of = {i: i * folds // n for i in range(n)}
    errors = [[0.0] * folds for _ in grid]
    for k in range(folds):
        train = [i for i in range(len(rows)) if fold_of[i] != k]
        test = [i for i in range(len(rows)) if fold_of[i] == k]
        fits = lasso_path([rows[i] for i in train], [target[i] for i in train], grid)
        for g, fit in enumerate(fits):
            sq = []
            for i in test:
                guess = fit.intercept + math.fsum(
                    c * x for c, x in zip(fit.coef, rows[i], strict=True)
                )
                sq.append((target[i] - guess) ** 2)
            errors[g][k] = math.fsum(sq) / len(sq)
    means = [math.fsum(e) / folds for e in errors]
    best = min(range(len(grid)), key=lambda g: (means[g], -grid[g]))
    pick = best
    if rule == "1se":
        spread = math.sqrt(math.fsum((e - means[best]) ** 2 for e in errors[best]) / (folds - 1))
        limit = means[best] + spread / math.sqrt(folds)
        pick = min(g for g in range(len(grid)) if means[g] <= limit)  # grid is decreasing
    return lasso(rows, target, grid[pick])


__all__ = ["LassoFit", "lambda_grid", "lasso", "lasso_cv", "lasso_path"]
