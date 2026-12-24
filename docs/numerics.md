# Numerical core

`vietquant.numerics` is the shared numerical toolbox under the quantitative-mathematics modules ([overview](quant-math.md)). It holds what the standard library lacks: root finding, dense linear algebra, an FFT, quadrature, nonlinear least squares, a few special functions, a finite-difference PDE solver, low-discrepancy sequences with a Brownian bridge, and reverse-mode automatic differentiation. Everything is pure Python (standard library only), deterministic, and sized for model calibration, not for bulk data. `import vietquant.numerics` needs no extra and no NumPy.

Other guides use it: [Volatility models and option pricing](volatility-models.md) (COS, Lewis, PDE, Monte Carlo), [High-frequency econometrics](high-frequency-econometrics.md), [Market making and execution](market-making-and-execution.md) and [Statistical arbitrage](statistical-arbitrage.md) (Kalman filters, Johansen, Markov chains). If you want a general-purpose array library, use NumPy or SciPy; this package exists so that the research code runs and is testable without them.

All snippets below were run on this repository; the printed values are what they returned. Each runs in well under a second.

## Limits

- **Pure Python, dense, O(n³).** Matrices are `list[list[float]]`. Measured on the development machine (arm64, CPython): solving a 100×100 system took 8 ms, the Jacobi eigen-decomposition of a 60×60 symmetric matrix 0.14 s, an FFT of length 2¹⁴ 13 ms and of length 16001 (Bluestein) 82 ms, and 1000 points of a 256-dimensional Sobol sequence 22 ms. Do not feed it matrices of thousands of rows.
- **Sobol dimension is at most 256** (the embedded Joe–Kuo table) and at most 2³² points. Output is 32-bit resolution.
- **`scramble="owen"` is not nested Owen scrambling.** It is a random lower-triangular linear scramble (Matoušek 1998) plus a random digital shift, with O(1) memory per dimension.
- **Levenberg–Marquardt is a local method**: it finds the nearest minimum, so it needs a sensible start, and bounds are handled by an active-set rule (see the Levenberg–Marquardt section).
- **The PDE solver is second order with a large error constant**; the full account is in [Volatility models](volatility-models.md).
- **Quadrature raises** `QuadratureError` instead of returning a poor value when the subdivision budget runs out or the integrand returns `nan` or an infinity at a node; singular endpoints need `max_intervals` raised or a change of variables.
- Reverse-mode AD builds one tape per call and keeps it in memory, so memory is O(number of operations).

## Root finding

`brentq(f, a, b)` is Brent's bracketing method (the algorithm of `scipy.optimize.brentq`). `newton(f, fprime, x0, bracket=...)` is Newton's method; given a bracket, every step that would leave it is replaced by a bisection step. `bracket_root(f, a, b)` expands an interval geometrically until `f` changes sign. Failures raise `RootError` (a `ValueError`).

```python
import math
from vietquant.numerics import bracket_root, brentq, newton

f = lambda x: x**3 - 2 * x - 5
print(round(brentq(f, 2.0, 3.0), 12))
print(round(newton(f, lambda x: 3 * x * x - 2, 2.0, bracket=(2.0, 3.0)), 12))
lo, hi = bracket_root(lambda x: math.exp(x) - 1000.0, 0.0, 1.0)
print(round(lo, 4), round(hi, 4), round(brentq(lambda x: math.exp(x) - 1000.0, lo, hi), 10))
try:
    brentq(lambda x: x * x + 1, -1.0, 1.0)
except Exception as e:
    print(type(e).__name__, e)
```

```text
2.094551481542
2.094551481544
0.0 17.576 6.907755279
RootError brentq: f(-1.0) and f(1.0) have the same sign
```

The SABR alpha-from-ATM-volatility solver, the EVT quantile solvers and the Bertram and Leung–Li threshold solvers in [Statistical arbitrage](statistical-arbitrage.md) use `brentq`. (`implied_vol` in [`vietquant.derivatives`](derivatives.md) has its own Newton–bisection routine and does not depend on this package.)

## Dense linear algebra

| Function | Method |
|---|---|
| `solve(a, b)`, `inv(a)`, `det(a)` | LU with scaled partial pivoting: pivots are compared relative to each row's largest original entry, so badly scaled but well-conditioned matrices work (`solve([[1e20, 0], [0, 1]], [1e20, 1])` returns `[1.0, 1.0]` and `det` returns `1e+20`). `det` returns `0.0` for a numerically singular matrix; `solve` and `inv` raise `LinAlgError`. |
| `cholesky(a)`, `cho_solve(low, b)` | Lower-triangular factor of a symmetric positive-definite matrix; raises `LinAlgError` if it is not positive definite. `inv_spd(a)` inverts by Cholesky and falls back to the LU `inv`, so a rank-deficient covariance raises `LinAlgError` instead of returning huge values. |
| `lstsq(a, b)` | Householder QR; needs `rows >= columns` and full column rank. The rank test is relative to each column's norm, so columns of very different scale are not misread as rank deficient. |
| `eigh(a, backend="python")` | Cyclic Jacobi rotations for symmetric matrices. Returns ascending eigenvalues and a matrix whose column `j` is the unit eigenvector of value `j`. Raises `LinAlgError` on an asymmetric input and when the sweeps do not converge, never returning unconverged eigenpairs. `backend="numpy"` computes the same decomposition with NumPy/LAPACK for matrices of hundreds of rows: NumPy is imported only then (a missing install raises `ImportError` naming the `fast` extra), the symmetry check is the same, `tol` and `max_sweeps` are ignored, and each eigenvector's sign is fixed so its largest component is positive. Eigenvalues agree with the default to about `1e-10`; the default stays pure Python and deterministic. |
| `solve_tridiagonal(lower, diag, upper, rhs)` | Thomas algorithm; `lower[0]` and `upper[-1]` are unused. Stable for diagonally dominant systems, which is what the PDE solver produces. |
| `identity`, `transpose`, `matvec`, `matmul`, `outer`, `dot`, `quad_form(a, x)` (`x'Ax`), `submatrix`, `power_iteration_max` | Plain helpers. |
| `check_square`, `check_covariance`, `check_psd` | Argument validation for portfolio code: finite and square, symmetric with a non-negative diagonal, and positive semi-definite up to `1e-8` of the largest variance. They raise `ValueError`. |

`vietquant.portfolio` uses these functions; it has no linear algebra of its own.

Inputs are never modified.

```python
from vietquant.numerics import cho_solve, cholesky, det, eigh, inv, lstsq, solve, solve_tridiagonal

A = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
b = [1.0, 2.0, 3.0]
print([round(v, 10) for v in solve(A, b)])
print(round(det(A), 10))
L = cholesky(A)
print([round(v, 10) for v in cho_solve(L, b)])
print([[round(v, 6) for v in row] for row in inv(A)])
vals, vecs = eigh(A)
print([round(v, 10) for v in vals])
xs = [0.0, 1.0, 2.0, 3.0, 4.0]
ys = [1.1, 2.9, 5.2, 6.8, 9.1]
print([round(v, 6) for v in lstsq([[1.0, x] for x in xs], ys)])   # intercept, slope
print([round(v, 10) for v in solve_tridiagonal([0, 1, 1], [4, 3, 2], [1, 1, 0], b)])
```

```text
[0.2222222222, 0.1111111111, 1.4444444444]
18.0
[0.2222222222, 0.1111111111, 1.4444444444]
[[0.277778, -0.111111, 0.055556], [-0.111111, 0.444444, -0.222222], [0.055556, -0.222222, 0.611111]]
[1.2679491924, 3.0, 4.7320508076]
[1.04, 1.99]
[0.2222222222, 0.1111111111, 1.4444444444]
```

The eigenvalues are `3` and `3 ± √3`, as they should be for this matrix.

## FFT

`fft(x)` and `ifft(x)` follow the NumPy convention: `X_k = sum_j x_j exp(-2πi jk/n)`, and `ifft` divides by `n`. Power-of-two lengths use an iterative radix-2 Cooley–Tukey transform; every other length uses Bluestein's chirp-z algorithm, so any `n` costs O(n log n). Input may be real or complex; the output is a list of `complex`. An empty input raises `ValueError`.

```python
import cmath, math
from vietquant.numerics import fft, ifft

x = [1.0, 2.0, 0.0, -1.0, 3.0, 0.5, 0.0]          # length 7: Bluestein path
X = fft(x)
direct = [sum(v * cmath.exp(-2j * math.pi * j * k / 7) for j, v in enumerate(x)) for k in range(7)]
print(max(abs(a - b) for a, b in zip(X, direct)) < 1e-12, max(abs(a - b) for a, b in zip(ifft(X), x)) < 1e-12)
```

```text
True True
```

The Carr–Madan pricer in [Volatility models](volatility-models.md) and the Davies–Harte fractional-Gaussian-noise generator in [High-frequency econometrics](high-frequency-econometrics.md) use it.

## Quadrature

`gauss_legendre(n, a, b)` returns `n` nodes and weights on `[a, b]` (exact for polynomials up to degree `2n-1`). `quad(f, a, b)` is adaptive Gauss–Kronrod 7–15 with the QUADPACK error estimate; either limit may be `±math.inf`, in which case the integral is mapped to a finite interval (`x = t/(1-t²)` for both limits infinite). Defaults are `abs_tol=1e-12`, `rel_tol=1e-10`, `max_intervals=2000`; if the tolerance is not reached it raises `QuadratureError`.

```python
import math
from vietquant.numerics import gauss_legendre, quad

nodes, weights = gauss_legendre(5, 0.0, 2.0)
print(round(sum(w * n**9 for n, w in zip(nodes, weights)), 12), 2**10 / 10)
print(quad(lambda t: math.exp(-t * t), -math.inf, math.inf), math.sqrt(math.pi))
print(quad(lambda t: 1 / (1 + t * t), 0.0, math.inf), math.pi / 2)
print(quad(math.sin, 0.0, math.pi))
```

```text
102.4 102.4
1.7724538509055159 1.7724538509055159
1.5707963267948966 1.5707963267948966
2.0
```

## Nelder–Mead

`nelder_mead(f, x0, step=0.3, tol=1e-10, max_iter=2000)` is the derivative-free simplex search (coefficients 1, 2, 0.5, 0.5). It returns a frozen `NelderMeadResult` with `x`, `fun`, `iterations` and `converged`: `converged` is `True` when the simplex values agree to `tol * (1 + |f|)` before `max_iter` iterations run out, and `False` when the budget was spent first, in which case `x` is only the best vertex found.

## Levenberg–Marquardt

`levenberg_marquardt(fun, x0, jac=None, lower=None, upper=None)` minimises `0.5 * sum(fun(x)**2)` with Marquardt's diagonal scaling and Nielsen's damping update. The Jacobian is analytic if you pass `jac`, otherwise forward differences. It returns a frozen `LeastSquaresResult` with `x`, `cost`, `residuals`, `iterations`, `evaluations`, `converged` and `message`. It is the engine behind the Heston, SVI and SABR calibrations.

```python
import math
from vietquant.numerics import levenberg_marquardt

ts = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
ys = [2.0 * math.exp(-0.7 * t) + 0.5 for t in ts]
fit = levenberg_marquardt(
    lambda p: [p[0] * math.exp(-p[1] * t) + p[2] - y for t, y in zip(ts, ys)],
    [1.0, 1.0, 0.0], lower=[0.0, 0.0, 0.0], upper=[5.0, 5.0, 5.0],
)
print([round(v, 8) for v in fit.x], fit.converged, fit.iterations, fit.message)
box = levenberg_marquardt(lambda p: [p[0] - 3.0], [0.0], upper=[2.0])
print(box.x, box.converged)
capped = levenberg_marquardt(
    lambda p: [p[0] * math.exp(-p[1] * t) + p[2] - y for t, y in zip(ts, ys)],
    [1.0, 1.0, 0.0], lower=[0.0, 0.0, 0.0], upper=[5.0, 0.6, 5.0],
)
print([round(v, 6) for v in capped.x], capped.converged, capped.message)
```

```text
[2.0, 0.7, 0.5] True 8 step below xtol
(2.0,) True
[2.110708, 0.6, 0.360835] True step below xtol
```

Bounds use an active-set rule: a variable at a bound whose descent direction points outward is held fixed. A run ends with `converged=True` on zero residuals, on MINPACK's gradient test (the largest cosine between the residual vector and a free Jacobian column is at most `gtol`, message `projected gradient below gtol`), on a relative cost drop below `ftol`, or on a step shorter than `xtol` relative (message `step below xtol`, also when the step was rejected). It also ends with `converged=True` when the cost is below `1e-30` of its starting value and the largest cosine is at most `sqrt(gtol)` (message `cost below 1e-30 of the start`): zero residuals with a Jacobian that is singular at the solution, such as Powell's singular function, converge only linearly and would not reach the `gtol` test. The cosine condition keeps a start that is far off, whose cost falls by `1e30` long before the optimum, from ending there. The first fit has zero residuals at its optimum, where the cosine is undefined, and stops on the step length. The second case ends on its bound (`2.0`) and the third, where the decay rate is capped below its true value `0.7`, converges to the constrained optimum with the rate at `0.6`.

The damping is dimensionless (Marquardt diagonal scaling with a start of `mu = 1e-3`) and none of the stopping tests depends on the scale of the residuals, so the iteration is invariant to that scale: a linear problem whose residuals are multiplied by any factor from 1e-8 to 1e8 converges in at most 5 iterations, and the exponential fit above gives the same parameters with its residuals multiplied by 1e-7. Earlier versions over-damped at large scales, and an absolute gradient tolerance stopped them at the starting point for small residuals while reporting convergence.

## Special functions

| Function | Notes |
|---|---|
| `normal_cdf`, `normal_sf`, `normal_pdf` | Via `math.erfc`; `normal_sf` keeps relative accuracy in the right tail. |
| `normal_ppf(p)` | Acklam's rational approximation plus one Halley step; `p` strictly in `(0, 1)`. |
| `dawson(x)` | Dawson's integral `exp(-x²) ∫₀ˣ exp(t²) dt`: Maclaurin series for `|x| < 0.2`, Rybicki's sum elsewhere. |
| `erfi(x)` | Imaginary error function `2/√π · exp(x²) · dawson(x)`; returns `±inf` beyond `|x| = 26.6`. |

```python
from vietquant.numerics import dawson, erfi, normal_cdf, normal_ppf, normal_sf

print(round(dawson(0.9241), 6), round(erfi(1.0), 12), round(normal_cdf(1.96), 8),
      round(normal_sf(3.0), 10), round(normal_ppf(0.975), 10))
```

```text
0.541044 1.650425758798 0.9750021 0.001349898 1.9599639845
```

`dawson` and `erfi` exist for the Bertram and Leung–Li mean-reversion thresholds in [Statistical arbitrage](statistical-arbitrage.md).

## Crank–Nicolson PDE solver

`numerics.pde.pde_price` (also `from vietquant.numerics import pde_price`) solves the Black–Scholes-type equation in log-spot with a theta-scheme (Crank–Nicolson by default), Rannacher start-up steps, a sinh-concentrated non-uniform grid with the spot, strike and barrier on nodes, European or American exercise (Brennan–Schwartz projection or penalty), continuously monitored barriers, and a constant or `sigma(t, x)` local volatility. It returns `PDEResult(price, delta, gamma, ...)`. This section is only a pointer: the options, the barrier conventions, the local-volatility use and the measured accuracy are in [Volatility models and option pricing](volatility-models.md).

```python
from vietquant.derivatives import bs_price
from vietquant.numerics import pde_price

r = pde_price(100.0, 105.0, 1.0, 0.03, 0.2, 0.0, "call", space_steps=400, time_steps=200)
print(round(r.price, 5), round(bs_price(100, 105, 1.0, 0.03, 0.2), 5), round(r.delta, 5))
```

```text
7.12788 7.12806 0.50242
```

The 400 × 200 grid is within 2e-4 of the closed form here; the solver is second order in both directions but needs a fine grid for 1e-4 accuracy.

## Sobol and Halton sequences, Brownian bridge

- `Sobol(dim, scramble=None | "shift" | "owen", seed=0, skip=0)` generates Sobol' points with the Joe–Kuo direction numbers (`new-joe-kuo-6.21201`, dimensions 1–256) and Antonov–Saleev Gray-code updates. Methods: `next()`, `next_ints()`, `next_normals()`, `points(n)`, property `index`. `sobol_points(n, dim, ...)` is the one-call form. Unscrambled, the first point is the origin.
- `"shift"` is a random digital shift; `"owen"` adds a Matoušek linear scramble before the shift (see [Limits](#limits)). Scrambling is seeded through `random.Random(seed)`, so equal inputs give equal outputs.
- `next_normals()` maps each coordinate through the inverse normal CDF at the cell centre, so the origin maps to a finite value (|z| ≤ 6.2).
- `halton_points(n, dim, skip=0, permute=False, seed=0)` uses the first `dim` primes as bases; indices start at 1, so the origin is never produced. `permute=True` randomly permutes the digits to break correlation between high bases.
- `brownian_bridge(z, times)` builds Brownian motion at increasing `times` from standard normals in bisection order: `z[0]` fixes the terminal value, `z[1]` the midpoint, and so on. The covariance is exactly `min(t_i, t_j)`. With a Sobol sequence the leading coordinates are the best stratified, so putting the large-variance moves there makes quasi-Monte Carlo effective on path-dependent payoffs.
- `normal_from_uniform(u)` is the clamped inverse-transform helper. `MAX_SOBOL_DIM` is 256.

```python
import math
from vietquant.numerics import Sobol, brownian_bridge, halton_points, sobol_points

print(sobol_points(4, 3))
print(halton_points(3, 2))

def call(z, s=100.0, k=100.0, r=0.03, v=0.2, t=1.0):
    st = s * math.exp((r - 0.5 * v * v) * t + v * math.sqrt(t) * z)
    return math.exp(-r * t) * max(st - k, 0.0)

g = Sobol(1, scramble="owen", seed=3)
print(round(sum(call(g.next_normals()[0]) for _ in range(1024)) / 1024, 4))   # Black-Scholes: 9.4134
print([round(w, 6) for w in brownian_bridge([0.3, -0.5, 1.0, 0.2], [0.25, 0.5, 0.75, 1.0])])
```

```text
[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.75, 0.25, 0.25], [0.25, 0.75, 0.75]]
[[0.5, 0.3333333333333333], [0.25, 0.6666666666666666], [0.75, 0.1111111111111111]]
9.4078
[0.303553, -0.1, 0.170711, 0.3]
```

The 1024-point estimate is one scrambled replicate, not an error estimate; the multi-replicate standard error and the comparison with pseudo-random sampling are in the Monte Carlo section of [Volatility models](volatility-models.md). The number of points per replicate should be a power of two for the net property to hold.

## Reverse-mode automatic differentiation

`vietquant.numerics.aad` is used as a module (`from vietquant.numerics import aad`) because its elementary functions `exp`, `log`, `sqrt`, `erf`, `normal_cdf`, `normal_pdf`, `relu(x, smoothing=0.0)` and `maximum` shadow the ones in `math`; using `math.exp` inside a differentiated function silently drops the derivative. A `Var` records every operation on a `Tape`; one backward sweep returns the derivative with respect to every input, so the gradient costs a small constant times one function evaluation however many inputs there are. `value_and_grad(f, x)` calls `f(*x)`; `grad(f, x)` returns only the gradient. Inputs the output does not depend on get `0`.

`relu` and `maximum` give the pathwise derivative of a kink (almost surely correct); for a discontinuous payoff pass `smoothing=eps` to use a softplus, which is within `eps·log 2` of the kink. Comparisons, `==` included, act on values so that a payoff can branch on them. A `Var` is therefore not hashable: as a dict key, in a set or through `functools.lru_cache`, two variables with equal values would merge and part of the gradient would be lost, so these raise `TypeError`. A negative base raised to a non-integer power raises `ValueError`. The Monte Carlo Greeks in [Volatility models](volatility-models.md) use this module.

```python
import math
from vietquant.numerics import aad

def bs(s, k, t, r, v):
    sd = v * math.sqrt(t)
    d1 = (aad.log(s / k) + (r + 0.5 * v * v) * t) / sd
    return s * aad.normal_cdf(d1) - k * math.exp(-r * t) * aad.normal_cdf(d1 - sd)

val, gr = aad.value_and_grad(lambda s, v: bs(s, 100.0, 1.0, 0.03, v), [100.0, 0.2])
print(round(val, 6), [round(x, 6) for x in gr])          # price, delta, vega
print(aad.grad(lambda x, y: x * y + aad.exp(x) / y, [1.0, 2.0]))
```

```text
9.413403 [0.598706, 38.666812]
[3.3591409142295223, 0.3204295428852387]
```

Delta `0.598706` and vega `38.666812` match the Black–Scholes values in [Derivatives pricing](derivatives.md) (`0.5987`, `38.6668`). For the second function, `d/dx = y + exp(x)/y = 3.35914…` and `d/dy = x - exp(x)/y² = 0.32043…`.

Memory is O(number of operations). Build a fresh tape per Monte Carlo path.

## Validation

The oracles are in the test files and can be read there; this is what each one is against.

| Area | Oracle | Test |
|---|---|---|
| Dawson | Abramowitz & Stegun table 7.5 values to 1e-15, the maximum `F(0.9241388730) = 0.5410442246`, and the large-`x` asymptotic series | `tests/test_numerics.py` |
| `erfi` | Its Maclaurin series to relative 1e-13, and odd symmetry | same |
| Root finding | The root of a cubic; failure on a bracket with no sign change | same |
| Linear solvers | `solve`, `inv`, `cho_solve` and `lstsq` agree with each other and with a fitted line; `solve_tridiagonal` equals the dense solve to 1e-13 | same |
| `eigh` | Tridiagonal `(-1, 2, -1)` matrix with eigenvalues `2 - 2cos(kπ/(n+1))` to 1e-12, and the eigenvector equation to 1e-11 | same |
| `power_iteration_max` | `20 vv' + uu' + 0.05 I` with block and alternating sign vectors `v`: largest eigenvalue 20.05 to 1e-6; `1.5 vv' + uu'` at `n` = 100 and 120, whose eigenvalues 1.5 and 1 are close: 1.5 to 1e-6 | same |
| FFT | The O(n²) definition for `n` = 1, 2, 8, 12, 17, 64 (radix-2 and Bluestein) to 1e-11, and the `ifft` round trip to 1e-12 | same |
| Quadrature | Gauss–Legendre exact through degree `2n-1`; `∫exp = e-1`, the Gaussian over the real line, `∫exp(-t)` on `[0, ∞)`, and the endpoint singularity `∫1/√t = 2`; an integrand returning `nan` or `inf` raises | same |
| Levenberg–Marquardt | Rosenbrock to 1e-8, an exponential decay fit recovering `(2.5, 1.3, 0.5)` to 1e-8, a clipped bound, and linear and exponential fits that give the same solution with residuals scaled from 1e-8 to 1e8; Powell's singular function converges within 40 iterations at every scale, and an exact fit started 1e9 off still recovers its parameters to 1e-12 | same |
| Sobol | Identical to `scipy.stats.qmc.Sobol(scramble=False)` (scipy 1.17.1) for all dimensions 1–256 on the first 64 points, and for point 1000 reached through `skip` | `tests/test_numerics_qmc.py` |
| Halton | The first points of `scipy.stats.qmc.Halton(3, scramble=False)` | same |
| Sobol structure | Every coordinate is a (0,1)-sequence and the first two dimensions form a (0,2)-net, also after scrambling; the scrambled estimate of a smooth integral is unbiased | same |
| Brownian bridge | Covariance equals `min(t_i, t_j)` to 1e-12; the first normal fixes the terminal value | same |
| AAD | Gradient of closed-form functions to 2e-16; Black–Scholes delta and vega equal the closed forms to 1e-12; `relu` hard and smoothed; `==` compares values | same |
| QMC in use | Randomised Sobol with the Brownian bridge on a European call, RMSE over 8 seeds: 0.054, 0.0072, 0.0020 at 1024, 4096, 16384 paths, against 0.41, 0.145, 0.074 for plain Monte Carlo (an ad hoc run, not a test) | see [Volatility models](volatility-models.md) |

Beyond the numerics tests, the modules built on this core carry their own oracles against QuantLib, SciPy, statsmodels and R packages; they are tabulated in [Quantitative mathematics](quant-math.md#how-it-is-validated).

Run the checks with:

```bash
uv run --locked --no-sync pytest tests/test_numerics.py tests/test_numerics_qmc.py -q
```
