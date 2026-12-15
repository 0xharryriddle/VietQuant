"""Shared numerical core: oracles from closed forms and published constants."""

from __future__ import annotations

import cmath
import math
import random

import pytest

from vietquant.numerics import (
    LinAlgError,
    QuadratureError,
    RootError,
    bracket_root,
    brentq,
    cho_solve,
    cholesky,
    dawson,
    det,
    eigh,
    erfi,
    fft,
    gauss_legendre,
    ifft,
    inv,
    levenberg_marquardt,
    lstsq,
    matmul,
    matvec,
    nelder_mead,
    newton,
    quad,
    solve,
    solve_tridiagonal,
    transpose,
)


def test_dawson_known_values() -> None:
    # Abramowitz & Stegun table 7.5 and the maximum F(0.9241388730) = 0.5410442246
    assert dawson(0.0) == 0.0
    assert dawson(1.0) == pytest.approx(0.5380795069127684, abs=1e-15)
    assert dawson(0.9241388730) == pytest.approx(0.5410442246, abs=1e-10)
    assert dawson(-2.0) == pytest.approx(-0.3013403889237920, abs=1e-15)
    assert dawson(0.1) == pytest.approx(0.0993359923978529, abs=1e-15)
    # asymptote 1/(2x) + 1/(4x^3) + 3/(8x^5)
    x = 40.0
    assert dawson(x) == pytest.approx(1 / (2 * x) + 1 / (4 * x**3) + 3 / (8 * x**5), rel=1e-9)


def test_erfi_matches_series() -> None:
    for x in (0.05, 0.3, 1.0, 2.5):
        series = sum(x ** (2 * n + 1) / (math.factorial(n) * (2 * n + 1)) for n in range(80))
        assert erfi(x) == pytest.approx(2 / math.sqrt(math.pi) * series, rel=1e-13)
    assert erfi(-1.0) == -erfi(1.0)
    assert erfi(30.0) == math.inf
    with pytest.raises(ValueError):
        dawson(math.nan)


def test_brent_and_newton_find_the_root() -> None:
    def f(x: float) -> float:
        return x**3 - 2 * x - 5  # Newton's own example, root 2.0945514815423265

    root = 2.0945514815423265
    assert brentq(f, 2, 3) == pytest.approx(root, abs=1e-12)
    assert newton(f, lambda x: 3 * x * x - 2, 2.0, bracket=(2, 3)) == pytest.approx(root, abs=1e-11)
    # a bad start is rescued by the bracket (the derivative vanishes at sqrt(2/3))
    assert newton(f, lambda x: 3 * x * x - 2, math.sqrt(2 / 3), bracket=(-3, 3)) == pytest.approx(
        root, abs=1e-11
    )
    with pytest.raises(RootError):
        brentq(f, 3, 4)
    a, b = bracket_root(f, 0.0, 0.5)
    assert f(a) * f(b) <= 0


def test_linear_solvers_agree() -> None:
    rng = random.Random(7)
    a = [[rng.gauss(0, 1) for _ in range(5)] for _ in range(5)]
    x = [rng.gauss(0, 1) for _ in range(5)]
    b = matvec(a, x)
    assert solve(a, b) == pytest.approx(x, abs=1e-12)
    eye = matmul(a, inv(a))
    for i in range(5):
        assert eye[i] == pytest.approx([1.0 if i == j else 0.0 for j in range(5)], abs=1e-12)
    spd = [
        [v + (5.0 if i == j else 0.0) for j, v in enumerate(row)]
        for i, row in enumerate(matmul(a, transpose(a)))
    ]
    low = cholesky(spd)
    assert matmul(low, transpose(low))[2] == pytest.approx(spd[2], abs=1e-12)
    assert cho_solve(low, matvec(spd, x)) == pytest.approx(x, abs=1e-11)
    assert det([[2.0, 1.0], [7.0, 4.0]]) == pytest.approx(1.0)
    assert det([[1.0, 2.0], [2.0, 4.0]]) == 0.0
    with pytest.raises(LinAlgError):
        solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 1.0])
    with pytest.raises(LinAlgError):
        cholesky([[1.0, 2.0], [2.0, 1.0]])


def test_lstsq_recovers_a_line() -> None:
    xs = [0.0, 1.0, 2.0, 3.0, 4.0]
    rows = [[1.0, x] for x in xs]
    assert lstsq(rows, [1.0 + 2.0 * x for x in xs]) == pytest.approx([1.0, 2.0], abs=1e-12)
    # residual orthogonal to the columns for noisy data
    ys = [1.1, 2.9, 5.2, 6.8, 9.1]
    beta = lstsq(rows, ys)
    resid = [y - (beta[0] + beta[1] * x) for x, y in zip(xs, ys, strict=True)]
    assert sum(resid) == pytest.approx(0.0, abs=1e-12)
    assert sum(r * x for r, x in zip(resid, xs, strict=True)) == pytest.approx(0.0, abs=1e-12)


def test_eigh_of_a_known_matrix() -> None:
    # tridiagonal (-1, 2, -1): eigenvalues 2 - 2 cos(k pi / (n + 1))
    n = 6
    a = [
        [2.0 if i == j else (-1.0 if abs(i - j) == 1 else 0.0) for j in range(n)] for i in range(n)
    ]
    values, vectors = eigh(a)
    expected = sorted(2 - 2 * math.cos(k * math.pi / (n + 1)) for k in range(1, n + 1))
    assert values == pytest.approx(expected, abs=1e-12)
    for j in range(n):
        v = [vectors[i][j] for i in range(n)]
        assert matvec(a, v) == pytest.approx([values[j] * vi for vi in v], abs=1e-11)
    with pytest.raises(LinAlgError):
        eigh([[1.0, 2.0], [0.0, 1.0]])


def test_thomas_matches_dense_solve() -> None:
    n = 7
    lower = [0.0] + [-1.0] * (n - 1)
    diag = [4.0] * n
    upper = [-1.5] * (n - 1) + [0.0]
    rhs = [float(i) for i in range(n)]
    dense = [
        [
            diag[i] if i == j else (lower[i] if j == i - 1 else (upper[i] if j == i + 1 else 0.0))
            for j in range(n)
        ]
        for i in range(n)
    ]
    assert solve_tridiagonal(lower, diag, upper, rhs) == pytest.approx(solve(dense, rhs), abs=1e-13)


@pytest.mark.parametrize("n", [1, 2, 8, 12, 17, 64])
def test_fft_matches_the_definition(n: int) -> None:
    rng = random.Random(n)
    x = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)]
    direct = [sum(x[j] * cmath.exp(-2j * math.pi * j * k / n) for j in range(n)) for k in range(n)]
    got = fft(x)
    assert max(abs(g - d) for g, d in zip(got, direct, strict=True)) < 1e-11
    back = ifft(got)
    assert max(abs(b - v) for b, v in zip(back, x, strict=True)) < 1e-12


def test_gauss_legendre_is_exact_for_polynomials() -> None:
    nodes, weights = gauss_legendre(5, 0.0, 2.0)
    for p in range(10):  # exact through degree 2n - 1 = 9
        assert sum(w * x**p for x, w in zip(nodes, weights, strict=True)) == pytest.approx(
            2 ** (p + 1) / (p + 1), rel=1e-13
        )
    x3, _ = gauss_legendre(3)
    assert x3 == pytest.approx([-math.sqrt(0.6), 0.0, math.sqrt(0.6)], abs=1e-15)


def test_adaptive_quadrature() -> None:
    assert quad(math.exp, 0, 1) == pytest.approx(math.e - 1, abs=1e-14)
    assert quad(lambda t: math.exp(-t * t), -math.inf, math.inf) == pytest.approx(
        math.sqrt(math.pi), abs=1e-12
    )
    assert quad(lambda t: math.exp(-t), 0, math.inf) == pytest.approx(1.0, abs=1e-12)
    assert quad(lambda t: 1 / math.sqrt(t), 0, 1) == pytest.approx(2.0, rel=1e-9)
    assert quad(math.sin, math.pi, 0) == pytest.approx(-2.0, abs=1e-13)
    with pytest.raises(QuadratureError):
        quad(lambda t: 1 / t, 0, 1, max_intervals=50)


def test_levenberg_marquardt() -> None:
    rosen = levenberg_marquardt(lambda p: [10 * (p[1] - p[0] ** 2), 1 - p[0]], [-1.2, 1.0])
    assert rosen.converged
    assert rosen.x == pytest.approx((1.0, 1.0), abs=1e-8)
    ts = [0.1 * i for i in range(30)]
    ys = [2.5 * math.exp(-1.3 * t) + 0.5 for t in ts]
    fit = levenberg_marquardt(
        lambda p: [p[0] * math.exp(-p[1] * t) + p[2] - y for t, y in zip(ts, ys, strict=True)],
        [1, 1, 0],
    )
    assert fit.x == pytest.approx((2.5, 1.3, 0.5), abs=1e-8)
    bounded = levenberg_marquardt(lambda p: [p[0] - 3.0], [0.0], upper=[2.0])
    assert bounded.x == (2.0,)
    assert bounded.converged
    # decay rate capped below its true value: the other two parameters must solve the linear
    # least-squares problem at the cap
    for cap in (1.0, 0.6):
        capped = levenberg_marquardt(
            lambda p: [p[0] * math.exp(-p[1] * t) + p[2] - y for t, y in zip(ts, ys, strict=True)],
            [1, 0.5, 0],
            upper=[math.inf, cap, math.inf],
        )
        assert capped.converged, capped.message
        assert capped.x[1] == cap
        expected = lstsq([[math.exp(-cap * t), 1.0] for t in ts], ys)
        assert [capped.x[0], capped.x[2]] == pytest.approx(expected, abs=1e-7)
    with pytest.raises(ValueError):
        levenberg_marquardt(lambda p: [p[0]], [0.0], lower=[1.0], upper=[0.0])


@pytest.mark.parametrize("scale", [1.0, 1e3, 1e8])
def test_levenberg_marquardt_is_scale_invariant(scale: float) -> None:
    # a linear problem in any units (e.g. VND prices) must solve in a few iterations
    fit = levenberg_marquardt(
        lambda p: [scale * (p[0] - 1), scale * (p[1] - 2), scale * (p[0] + p[1] - 3)], [0.0, 0.0]
    )
    assert fit.converged
    assert fit.x == pytest.approx((1.0, 2.0), abs=1e-9)
    assert fit.iterations <= 5


def test_badly_scaled_rows_are_not_singular() -> None:
    a = [[1e20, 0.0], [0.0, 1.0]]
    assert solve(a, [1e20, 2.0]) == pytest.approx([1.0, 2.0])
    assert det(a) == pytest.approx(1e20)
    assert lstsq([[1e20, 0.0], [0.0, 1.0], [0.0, 0.0]], [1e20, 2.0, 0.0]) == pytest.approx(
        [1.0, 2.0]
    )


def test_nelder_mead_reports_convergence() -> None:
    def bowl(x: list[float]) -> float:
        return (x[0] - 1.0) ** 2 + 3.0 * (x[1] + 2.0) ** 2

    done = nelder_mead(bowl, [0.0, 0.0], tol=1e-14)
    assert done.converged and done.iterations < 2000
    assert done.x == pytest.approx([1.0, -2.0], abs=1e-6)
    assert done.fun == pytest.approx(0.0, abs=1e-12)
    # a budget of three iterations cannot close the simplex: the flag says so
    short = nelder_mead(bowl, [0.0, 0.0], tol=1e-14, max_iter=3)
    assert not short.converged and short.iterations == 3
    assert short.fun > 1e-3


def test_linalg_helpers_moved_from_portfolio() -> None:
    from vietquant.numerics.linalg import check_psd, inv_spd, power_iteration_max, quad_form

    a = [[4.0, 1.0], [1.0, 3.0]]
    assert quad_form(a, [1.0, 2.0]) == pytest.approx(4.0 + 2 * 2.0 + 12.0)
    ident = matmul(a, inv_spd(a))
    assert ident[0][0] == pytest.approx(1.0) and ident[0][1] == pytest.approx(0.0, abs=1e-12)
    assert power_iteration_max(a, iterations=200, tol=1e-12) == pytest.approx(
        max(eigh(a)[0]), rel=1e-8
    )
    with pytest.raises(ValueError, match="positive semi-definite"):
        check_psd([[1.0, 2.0], [2.0, 1.0]])
    # a rank-deficient matrix is refused by the LU fallback instead of inverted
    with pytest.raises(LinAlgError):
        inv_spd([[1.0, 1.0], [1.0, 1.0]])


def _spd(n: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    b = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
    return [[sum(b[i][k] * b[j][k] for k in range(n)) + (n if i == j else 0) for j in range(n)]
            for i in range(n)]  # fmt: skip


def test_eigh_numpy_backend_matches_jacobi() -> None:
    pytest.importorskip("numpy")
    a = _spd(30, 4)
    pv, pu = eigh(a)
    nv, nu = eigh(a, backend="numpy")
    assert nv == pytest.approx(pv, rel=1e-10)
    for k in range(30):  # distinct eigenvalues: vectors agree up to sign
        dot = sum(pu[i][k] * nu[i][k] for i in range(30))
        assert abs(dot) == pytest.approx(1.0, abs=1e-8)
        # the numpy path fixes the sign: its largest component is positive
        col = [nu[i][k] for i in range(30)]
        assert col[max(range(30), key=lambda i: abs(col[i]))] > 0
    av = matvec(a, [nu[i][5] for i in range(30)])
    assert av == pytest.approx([nv[5] * nu[i][5] for i in range(30)], abs=1e-9)


def test_eigh_backend_validation_and_missing_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    a = [[2.0, 1.0], [1.0, 2.0]]
    with pytest.raises(ValueError, match="backend"):
        eigh(a, backend="gpu")
    with pytest.raises(LinAlgError, match="symmetric"):
        eigh([[1.0, 2.0], [0.0, 1.0]], backend="numpy")
    monkeypatch.setitem(__import__("sys").modules, "numpy", None)
    with pytest.raises(ImportError, match="'fast' extra"):
        eigh(a, backend="numpy")
    assert eigh(a)[0] == pytest.approx([1.0, 3.0])  # the default needs no numpy
