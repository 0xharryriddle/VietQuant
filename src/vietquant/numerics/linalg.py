"""Dense linear algebra on row lists (standard library only).

Everything is O(n^3) pure Python and meant for the small systems of model calibration:
Kalman filters, Johansen eigenproblems, Markov chains, Levenberg–Marquardt steps.  Matrices
are ``list[list[float]]`` in row-major order; inputs are never modified.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from operator import mul
from typing import Any

__all__ = [
    "LinAlgError",
    "Matrix",
    "Vector",
    "cho_solve",
    "check_covariance",
    "check_psd",
    "check_square",
    "cholesky",
    "det",
    "dot",
    "eigh",
    "identity",
    "inv",
    "inv_spd",
    "lstsq",
    "matmul",
    "matvec",
    "outer",
    "power_iteration_max",
    "quad_form",
    "require_numpy",
    "solve",
    "solve_tridiagonal",
    "submatrix",
    "transpose",
]

Matrix = list[list[float]]
Vector = list[float]


class LinAlgError(ValueError):
    """Singular, non-square or non-positive-definite matrix."""


def _square(a: Sequence[Sequence[float]], name: str) -> int:
    n = len(a)
    if n == 0 or any(len(row) != n for row in a):
        raise LinAlgError(f"{name}: matrix must be square and non-empty")
    return n


def identity(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def transpose(a: Sequence[Sequence[float]]) -> Matrix:
    return [list(col) for col in zip(*a, strict=True)]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(mul, a, b))


def matvec(a: Sequence[Sequence[float]], x: Sequence[float]) -> Vector:
    return [sum(map(mul, row, x)) for row in a]


def quad_form(a: Sequence[Sequence[float]], x: Sequence[float]) -> float:
    """``x' A x``."""
    return dot(x, matvec(a, x))


def submatrix(a: Sequence[Sequence[float]], rows: Sequence[int], cols: Sequence[int]) -> Matrix:
    return [[a[i][j] for j in cols] for i in rows]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    bt = transpose(b)
    return [[sum(map(mul, row, col)) for col in bt] for row in a]


def outer(x: Sequence[float], y: Sequence[float]) -> Matrix:
    return [[xi * yj for yj in y] for xi in x]


def _lu(a: Sequence[Sequence[float]], name: str) -> tuple[Matrix, list[int], int]:
    """LU with scaled partial pivoting; returns the packed factors, the permutation and its sign.

    Pivots are chosen and tested relative to each row's largest original entry, so a
    well-conditioned matrix with rows of very different magnitude is not called singular.
    """
    n = _square(a, name)
    lu = [list(map(float, row)) for row in a]
    perm = list(range(n))
    sign = 1
    scales = [max((abs(v) for v in row), default=0.0) for row in lu]
    if any(s == 0.0 or not math.isfinite(s) for s in scales):
        raise LinAlgError(f"{name}: matrix is singular or not finite")
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(lu[i][k]) / scales[i])
        if abs(lu[p][k]) <= 1e-14 * scales[p]:
            raise LinAlgError(f"{name}: matrix is singular")
        if p != k:
            lu[k], lu[p] = lu[p], lu[k]
            scales[k], scales[p] = scales[p], scales[k]
            perm[k], perm[p] = perm[p], perm[k]
            sign = -sign
        pivot = lu[k][k]
        row_k = lu[k]
        for i in range(k + 1, n):
            row_i = lu[i]
            f = row_i[k] / pivot
            row_i[k] = f
            if f != 0.0:
                for j in range(k + 1, n):
                    row_i[j] -= f * row_k[j]
    return lu, perm, sign


def _lu_solve(lu: Matrix, perm: list[int], b: Sequence[float]) -> Vector:
    n = len(lu)
    y = [float(b[perm[i]]) for i in range(n)]
    for i in range(n):
        row = lu[i]
        y[i] -= sum(row[j] * y[j] for j in range(i))
    for i in range(n - 1, -1, -1):
        row = lu[i]
        y[i] = (y[i] - sum(row[j] * y[j] for j in range(i + 1, n))) / row[i]
    return y


def solve(a: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    """Solve ``A x = b`` by LU with partial pivoting."""
    lu, perm, _ = _lu(a, "solve")
    if len(b) != len(lu):
        raise LinAlgError("solve: dimension mismatch")
    return _lu_solve(lu, perm, b)


def inv(a: Sequence[Sequence[float]]) -> Matrix:
    """Inverse by LU with partial pivoting."""
    lu, perm, _ = _lu(a, "inv")
    n = len(lu)
    cols = [_lu_solve(lu, perm, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    return transpose(cols)


def inv_spd(a: Sequence[Sequence[float]]) -> Matrix:
    """Inverse of a symmetric positive-definite matrix by Cholesky.

    A matrix that is not positive definite falls back to the LU inverse, which raises
    :class:`LinAlgError` when the matrix is numerically singular instead of returning huge values.
    """
    try:
        low = cholesky(a)
    except LinAlgError:
        return inv(a)
    n = len(low)
    return transpose([cho_solve(low, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)])


def det(a: Sequence[Sequence[float]]) -> float:
    """Determinant (0.0 for a numerically singular matrix)."""
    try:
        lu, _, sign = _lu(a, "det")
    except LinAlgError:
        return 0.0
    return sign * math.prod(lu[i][i] for i in range(len(lu)))


def cholesky(a: Sequence[Sequence[float]]) -> Matrix:
    """Lower-triangular ``L`` with ``L L' = A`` for symmetric positive-definite ``A``."""
    n = _square(a, "cholesky")
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = float(a[i][j]) - sum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if s <= 0.0 or not math.isfinite(s):
                    raise LinAlgError("cholesky: matrix is not positive definite")
                low[i][i] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


def cho_solve(low: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    """Solve ``A x = b`` given the Cholesky factor ``L`` of ``A``."""
    n = len(low)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(low[i][k] * y[k] for k in range(i))) / low[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(low[k][i] * x[k] for k in range(i + 1, n))) / low[i][i]
    return x


def lstsq(a: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    """Least-squares solution of ``A x ~ b`` (``m >= n``, full column rank) by Householder QR."""
    m = len(a)
    if m == 0 or len(b) != m:
        raise LinAlgError("lstsq: dimension mismatch")
    n = len(a[0])
    if m < n:
        raise LinAlgError("lstsq: need at least as many rows as columns")
    r = [list(map(float, row)) for row in a]
    y = list(map(float, b))
    col_norms = [math.sqrt(sum(r[i][k] ** 2 for i in range(m))) for k in range(n)]
    for k in range(n):
        norm = math.sqrt(sum(r[i][k] ** 2 for i in range(k, m)))
        if norm <= 1e-14 * col_norms[k] or col_norms[k] == 0.0:
            raise LinAlgError("lstsq: matrix is rank deficient")
        alpha = -norm if r[k][k] > 0.0 else norm
        v = [0.0] * m
        v[k] = r[k][k] - alpha
        for i in range(k + 1, m):
            v[i] = r[i][k]
        vnorm2 = sum(v[i] ** 2 for i in range(k, m))
        if vnorm2 == 0.0:
            continue
        for j in range(k, n):
            s = 2.0 * sum(v[i] * r[i][j] for i in range(k, m)) / vnorm2
            for i in range(k, m):
                r[i][j] -= s * v[i]
        s = 2.0 * sum(v[i] * y[i] for i in range(k, m)) / vnorm2
        for i in range(k, m):
            y[i] -= s * v[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(r[i][j] * x[j] for j in range(i + 1, n))) / r[i][i]
    return x


def require_numpy() -> Any:
    """The ``numpy`` module, imported lazily; ``ImportError`` names the ``fast`` extra."""
    try:
        import numpy
    except ImportError:
        raise ImportError("backend='numpy' needs NumPy; install the 'fast' extra") from None
    return numpy


def _eigh_numpy(m: Matrix) -> tuple[Vector, Matrix]:
    np = require_numpy()
    arr = np.asarray(m, dtype=float)
    if not np.isfinite(arr).all():
        raise LinAlgError("eigh: matrix is not finite")
    try:
        values, vectors = np.linalg.eigh(0.5 * (arr + arr.T))
    except np.linalg.LinAlgError:
        raise LinAlgError("eigh: LAPACK did not converge") from None
    # LAPACK fixes each eigenvector only up to sign; make the largest component positive
    flip = np.where(vectors[np.abs(vectors).argmax(axis=0), np.arange(len(values))] < 0, -1.0, 1.0)
    return values.tolist(), (vectors * flip).tolist()


def eigh(
    a: Sequence[Sequence[float]],
    *,
    tol: float = 1e-14,
    max_sweeps: int = 100,
    backend: str = "python",
) -> tuple[Vector, Matrix]:
    """Eigen-decomposition of a symmetric matrix.

    Returns ``(values, vectors)`` with values ascending and ``vectors[:, j]`` (column ``j``) the
    unit eigenvector of ``values[j]``; the sign of an eigenvector is arbitrary.

    ``backend="python"`` (default) uses cyclic Jacobi rotations: pure standard library,
    deterministic, ``O(n^3)`` per sweep and meant for matrices up to about 100 rows; it raises
    :class:`LinAlgError` when ``max_sweeps`` do not converge.  ``backend="numpy"`` calls LAPACK
    through NumPy (imported lazily; ``ImportError`` naming the ``fast`` extra when missing) and
    suits hundreds of rows; it ignores ``tol`` and ``max_sweeps`` and fixes each eigenvector's
    sign so its largest component is positive.  Both check symmetry the same way.
    """
    if backend not in ("python", "numpy"):
        raise ValueError("backend must be 'python' or 'numpy'")
    n = _square(a, "eigh")
    m = [list(map(float, row)) for row in a]
    for i in range(n):
        for j in range(i):
            if abs(m[i][j] - m[j][i]) > 1e-10 * (1.0 + abs(m[i][j])):
                raise LinAlgError("eigh: matrix is not symmetric")
    if backend == "numpy":
        return _eigh_numpy(m)
    v = identity(n)
    for _ in range(max_sweeps):
        off = sum(m[i][j] ** 2 for i in range(n) for j in range(i + 1, n))
        total = sum(m[i][i] ** 2 for i in range(n)) + 2.0 * off
        if off <= tol * tol * max(total, 1e-300):
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = m[p][q]
                if apq == 0.0:
                    continue
                theta = (m[q][q] - m[p][p]) / (2.0 * apq)
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    mkp, mkq = m[k][p], m[k][q]
                    m[k][p] = c * mkp - s * mkq
                    m[k][q] = s * mkp + c * mkq
                for k in range(n):
                    mpk, mqk = m[p][k], m[q][k]
                    m[p][k] = c * mpk - s * mqk
                    m[q][k] = s * mpk + c * mqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    else:
        raise LinAlgError("eigh: Jacobi sweeps did not converge")
    order = sorted(range(n), key=lambda i: m[i][i])
    values = [m[i][i] for i in order]
    vectors = [[v[k][i] for i in order] for k in range(n)]
    return values, vectors


def power_iteration_max(
    a: Sequence[Sequence[float]], *, iterations: int = 60, tol: float = 1e-6
) -> float:
    """Largest eigenvalue of a symmetric PSD matrix.

    Power iteration on the unit vector ``x`` returns ``||A x||`` once
    ``||A x - ||A x|| x|| <= tol ||A x||``, so the value is an eigenvalue to ``tol``; a leading
    component that is still growing slowly cannot pass for convergence.  After ``iterations``
    steps it returns the last ``||A x||``, which is never above the largest eigenvalue.

    The start ``1 + u_i``, with ``u_i`` uniform on ``[0, 1)`` from a generator seeded with 0, is
    positive, so it has a component along any nonnegative leading eigenvector (a covariance
    matrix with positive correlations), and pseudo-random, so block, alternating or sparse
    eigenvectors are not orthogonal to it.  A matrix whose leading eigenvector is exactly
    orthogonal to this start would give a smaller eigenvalue.  Low-discrepancy starts are
    avoided on purpose: their sums over blocks of indices nearly cancel.
    """
    n = len(a)
    draw = random.Random(0).random
    x = [1.0 + draw() for _ in range(n)]
    scale = math.sqrt(dot(x, x))
    x = [v / scale for v in x]
    norm = 0.0
    for _ in range(iterations):
        y = matvec(a, x)
        norm = math.sqrt(dot(y, y))
        if norm == 0.0:
            return 0.0
        if math.sqrt(math.fsum((p - norm * q) ** 2 for p, q in zip(y, x, strict=True))) <= (
            tol * norm
        ):
            return norm
        x = [v / norm for v in y]
    return norm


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


def solve_tridiagonal(
    lower: Sequence[float], diag: Sequence[float], upper: Sequence[float], rhs: Sequence[float]
) -> Vector:
    """Thomas algorithm for a tridiagonal system.

    ``lower[i]`` multiplies ``x[i-1]`` in row ``i`` (``lower[0]`` unused) and ``upper[i]``
    multiplies ``x[i+1]`` (``upper[-1]`` unused).  Stable for diagonally dominant systems.
    """
    n = len(diag)
    if not (len(lower) == len(upper) == len(rhs) == n) or n == 0:
        raise LinAlgError("solve_tridiagonal: dimension mismatch")
    c = [0.0] * n
    d = [0.0] * n
    denom = diag[0]
    if denom == 0.0:
        raise LinAlgError("solve_tridiagonal: zero pivot")
    c[0] = upper[0] / denom if n > 1 else 0.0
    d[0] = rhs[0] / denom
    for i in range(1, n):
        denom = diag[i] - lower[i] * c[i - 1]
        if denom == 0.0:
            raise LinAlgError("solve_tridiagonal: zero pivot")
        c[i] = upper[i] / denom if i < n - 1 else 0.0
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / denom
    x = [0.0] * n
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x
