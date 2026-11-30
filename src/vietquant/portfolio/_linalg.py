"""Small dense linear algebra on ``list[list[float]]`` (stdlib only).

Sizes of a few hundred are fine; everything is O(n^3) pure Python.  Matrices are row lists.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import mul

Matrix = list[list[float]]
Vector = list[float]


class LinAlgError(ValueError):
    """Singular or non-positive-definite matrix."""


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(mul, a, b))


def matvec(a: Sequence[Sequence[float]], x: Sequence[float]) -> Vector:
    return [sum(map(mul, row, x)) for row in a]


def quad(a: Sequence[Sequence[float]], x: Sequence[float]) -> float:
    """``x' A x``."""
    return dot(x, matvec(a, x))


def transpose(a: Sequence[Sequence[float]]) -> Matrix:
    return [list(col) for col in zip(*a, strict=True)]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    bt = transpose(b)
    return [[dot(row, col) for col in bt] for row in a]


def identity(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def submatrix(a: Sequence[Sequence[float]], rows: Sequence[int], cols: Sequence[int]) -> Matrix:
    return [[a[i][j] for j in cols] for i in rows]


def cholesky(a: Sequence[Sequence[float]]) -> Matrix:
    """Lower-triangular ``L`` with ``L L' = A``; raises :class:`LinAlgError` unless A is SPD."""
    n = len(a)
    lower: Matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        li = lower[i]
        for j in range(i + 1):
            lj = lower[j]
            s = a[i][j] - sum(map(mul, li[:j], lj[:j]))
            if i == j:
                if not s > 0.0:
                    raise LinAlgError("matrix is not positive definite")
                li[i] = math.sqrt(s)
            else:
                li[j] = s / lj[j]
    return lower


def chol_solve(lower: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    """Solve ``L L' x = b``."""
    n = len(lower)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(map(mul, lower[i][:i], y[:i]))) / lower[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i] - sum(lower[k][i] * x[k] for k in range(i + 1, n))
        x[i] = s / lower[i][i]
    return x


def solve_spd(a: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    return chol_solve(cholesky(a), b)


def solve(a: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    """General square solve by Gaussian elimination with partial pivoting."""
    n = len(a)
    m = [[*map(float, row), float(rhs)] for row, rhs in zip(a, b, strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-300:
            raise LinAlgError("matrix is singular")
        m[col], m[pivot] = m[pivot], m[col]
        prow = m[col]
        for r in range(col + 1, n):
            f = m[r][col] / prow[col]
            if f:
                row = m[r]
                for c in range(col, n + 1):
                    row[c] -= f * prow[c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def inverse(a: Sequence[Sequence[float]]) -> Matrix:
    """Inverse of a symmetric positive definite matrix, falling back to a general inverse."""
    n = len(a)
    try:
        lower = cholesky(a)
        cols = [chol_solve(lower, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    except LinAlgError:
        cols = [solve(a, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return transpose(cols)


def jacobi_eigh(
    a: Sequence[Sequence[float]], *, tol: float = 1e-12, max_sweeps: int = 60
) -> tuple[Vector, Matrix]:
    """Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations.

    Returns ``(values, vectors)`` with values ascending and ``vectors[i][k]`` the i-th component
    of eigenvector ``k``.  Quadratic convergence; intended for n up to about 100.
    """
    n = len(a)
    m = [list(map(float, row)) for row in a]
    v = identity(n)
    for _ in range(max_sweeps):
        off = math.sqrt(sum(m[i][j] ** 2 for i in range(n) for j in range(i + 1, n)))
        scale = math.sqrt(sum(m[i][i] ** 2 for i in range(n))) or 1.0
        if off <= tol * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if m[p][q] == 0.0:
                    continue
                theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q])
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    mkp, mkq = m[k][p], m[k][q]
                    m[k][p], m[k][q] = c * mkp - s * mkq, s * mkp + c * mkq
                for k in range(n):
                    mpk, mqk = m[p][k], m[q][k]
                    m[p][k], m[q][k] = c * mpk - s * mqk, s * mpk + c * mqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    order = sorted(range(n), key=lambda i: m[i][i])
    return [m[i][i] for i in order], [[v[r][i] for i in order] for r in range(n)]


def power_iteration_max(
    a: Sequence[Sequence[float]], *, iterations: int = 60, tol: float = 1e-6
) -> float:
    """Largest eigenvalue of a symmetric PSD matrix (deterministic start)."""
    n = len(a)
    x = [1.0 + 0.01 * ((i * 7919) % 13) for i in range(n)]
    lam = 0.0
    for _ in range(iterations):
        y = matvec(a, x)
        norm = math.sqrt(dot(y, y))
        if norm == 0.0:
            return 0.0
        x = [v / norm for v in y]
        new = norm
        if abs(new - lam) <= tol * new:
            lam = new
            break
        lam = new
    return lam


def check_square(a: Sequence[Sequence[float]], name: str = "matrix") -> int:
    """Validate a finite, square matrix and return its size."""
    n = len(a)
    if n == 0:
        raise ValueError(f"{name} must be nonempty")
    for i, row in enumerate(a):
        if len(row) != n:
            raise ValueError(f"{name} must be square: row {i} has {len(row)} entries, expected {n}")
        for v in row:
            if not math.isfinite(v):
                raise ValueError(f"{name} contains a non-finite entry in row {i}")
    return n


def check_covariance(a: Sequence[Sequence[float]], name: str = "cov") -> int:
    """Validate a symmetric matrix with a nonnegative diagonal; return its size."""
    n = check_square(a, name)
    scale = max(abs(a[i][i]) for i in range(n)) or 1.0
    for i in range(n):
        if a[i][i] < 0:
            raise ValueError(f"{name} has a negative variance at index {i}")
        for j in range(i):
            if abs(a[i][j] - a[j][i]) > 1e-8 * scale:
                raise ValueError(f"{name} is not symmetric at ({i}, {j})")
    return n


def check_psd(a: Sequence[Sequence[float]], name: str = "cov") -> int:
    """:func:`check_covariance` plus positive semi-definiteness (eigenvalues above
    ``-1e-8 · max diag``: a Cholesky of the matrix shifted by that amount must succeed)."""
    n = check_covariance(a, name)
    scale = max(abs(a[i][i]) for i in range(n)) or 1.0
    shift = 1e-8 * scale
    try:
        cholesky([[0.5 * (a[i][j] + a[j][i]) + (shift if i == j else 0.0) for j in range(n)]
                  for i in range(n)])  # fmt: skip
    except LinAlgError:
        raise ValueError(f"{name} is not positive semi-definite") from None
    return n
