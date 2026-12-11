---
id: math_foundations
title: Maths foundations for quant work
summary: Averages and their error, Monte Carlo sizing, covariance matrices and Cholesky, least squares, and Newton's method on the Kelly problem.
exercises: mc_standard_error, parametric_var_vnd, cholesky_entry, pca_first_share, kelly_leverage, kelly_discrete
---
## What you will be able to do

- Say how the error of an average shrinks with the sample size, and size a Monte Carlo run with it.
- Turn a covariance matrix into correlated random draws (Cholesky) and read its principal components.
- Fit a line by least squares and see that its slope is `Cov(x, y) / Var(x)`.
- Treat Kelly sizing as an optimisation problem and solve it with Newton's method.

## Where this sits

This is Stage 0 of the staged path in VietQuant's research notes: probability, linear algebra,
optimisation and numerics. The code lives in `vietquant.numerics` (`cholesky`, `eigh`, `lstsq`,
`newton`, `normal_ppf`), written in pure Python for calibration-sized problems, not bulk data.

## An average has an error

For `n` independent draws with standard deviation `s`, the sample mean has standard error
`s / sqrt(n)` (the law of large numbers and the central limit theorem). To halve the error you
need four times the draws, which is why a Monte Carlo price is slow to sharpen and why variance
reduction exists.

```python
import math
import random
import statistics

rng = random.Random(8)
print("n      mean     stderr")
for n in (100, 400, 1600, 6400):
    draws = [rng.gauss(0.0, 2.0) for _ in range(n)]
    print(f"{n:<6} {statistics.fmean(draws):+.4f}  {2.0 / math.sqrt(n):.4f}")
```

```output
n      mean     stderr
100    +0.3794  0.2000
400    -0.0814  0.1000
1600   +0.0220  0.0500
6400   -0.0032  0.0250
```

The same idea turns a volatility into a loss quantile. A normal VaR over `h` days is
`z * sigma * sqrt(h) * value`, with `z` the normal quantile of the confidence level:

```python
from vietquant.numerics.special import normal_ppf

z = normal_ppf(0.95)
value, sigma, days = 1_000_000_000, 0.02, 5
print(f"z = {z:.4f}; 5-day 95% VaR = {z * sigma * math.sqrt(days) * value:,.0f} VND")
```

```output
z = 1.6449; 5-day 95% VaR = 73,560,090 VND
```

## Covariance matrices

A covariance matrix `S` is symmetric and positive semi-definite. Its **Cholesky factor** `L`
(lower triangular, `L * L^T = S`) turns independent standard normals `z` into correlated draws
`L z`; its **eigenvalues** are the variances along the principal components.

```python
from vietquant.numerics import cholesky, eigh

cov = [[0.04, 0.018], [0.018, 0.0625]]
low = cholesky(cov)
print([[round(x, 4) for x in row] for row in low])

rng = random.Random(1)
xs, ys = [], []
for _ in range(20000):
    z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
    xs.append(low[0][0] * z1)
    ys.append(low[1][0] * z1 + low[1][1] * z2)
print(f"target rho {0.018 / (0.2 * 0.25):.3f}, sample {statistics.correlation(xs, ys):.3f}")

values, _ = eigh(cov)
print(f"first component carries {max(values) / sum(values):.1%}")
```

```output
[[0.2, 0.0], [0.09, 0.2332]]
target rho 0.360, sample 0.361
first component carries 70.7%
```

The first component carries most of the variance when the assets are correlated or one of them
is much more volatile. Estimating `S` from short samples is noisy, which is why the portfolio
lesson talks about shrinkage.

## Least squares

Regressing `y` on `x` with an intercept solves `min ||y - a - b x||^2`. The slope is
`Cov(x, y) / Var(x)`; with `y` a stock and `x` its benchmark, that is the stock's beta.

```python
from vietquant.numerics import lstsq

x = [0.01, -0.02, 0.015, 0.03, -0.01, 0.005]
y = [0.012, -0.025, 0.02, 0.041, -0.008, 0.002]
a, b = lstsq([[1.0, xi] for xi in x], y)
slope = statistics.covariance(x, y) / statistics.variance(x)
print(f"intercept {a:+.5f}, slope {b:.4f}, cov/var {slope:.4f}")
```

```output
intercept +0.00066, slope 1.2688, cov/var 1.2688
```

## Optimisation: Kelly and Newton

Growing wealth over many bets means maximising the expected log growth `g(f)` of the fraction
`f` you stake. For a bet that wins `b` per unit with probability `p`,
`g(f) = p ln(1 + b f) + (1 - p) ln(1 - f)`, and the optimum is `f* = p - (1 - p) / b`.
For a continuous return it is `mu / sigma^2`. Newton's method finds the root of `g'(f)` from
the derivative and the second derivative, and it lands on the closed form:

```python
import math

from vietquant.numerics import newton
from vietquant.fund.sizing import kelly_fraction

p, odds = 0.55, 1.0


def dg(f):
    return p * odds / (1 + f * odds) - (1 - p) / (1 - f)


def d2g(f):
    return -p * odds**2 / (1 + f * odds) ** 2 - (1 - p) / (1 - f) ** 2


def growth(f):
    return p * math.log(1 + f * odds) + (1 - p) * math.log(1 - f)


f_star = newton(dg, d2g, 0.05)
print(f"Newton {f_star:.4f}, closed form {p - (1 - p) / odds:.4f}")
for k in (0.5, 1.0, 2.0, 3.0):
    print(f"{k:.1f} x Kelly: growth per bet {growth(k * f_star):+.5f}")
print(f"half Kelly of mu 8%, sigma 20%: leverage {kelly_fraction(0.08, 0.20, fraction=0.5):.4f}")
```

```output
Newton 0.1000, closed form 0.1000
0.5 x Kelly: growth per bet +0.00375
1.0 x Kelly: growth per bet +0.00501
2.0 x Kelly: growth per bet -0.00014
3.0 x Kelly: growth per bet -0.01620
half Kelly of mu 8%, sigma 20%: leverage 1.0000
```

Staking twice the Kelly fraction already earns about nothing, and three times loses. Because `p`,
`mu` and `sigma` are estimates, practitioners stake a fraction of it.

## Pitfalls

- Averages of dependent draws (a time series) have a larger error than `s / sqrt(n)`.
- A sample covariance matrix from fewer observations than assets is singular, and `cholesky`
  raises `LinAlgError` for a matrix that is not positive definite instead of returning nonsense.
- A Newton step can leave the region where the function is defined (`f >= 1` above); give it a
  bracket (`newton(..., bracket=(lo, hi))`) when that can happen.

## Reading

Pages describing the contents, as read for the research notes (formulas here are standard
definitions, not quoted from them):

- Blitzstein and Hwang, *Introduction to Probability*: https://www.routledge.com/Introduction-to-Probability-Second-Edition/Blitzstein-Hwang/p/book/9781138369917
- Strang, MIT OCW 18.06 Linear Algebra: https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/
- Boyd and Vandenberghe, *Convex Optimization* (free online): https://web.stanford.edu/~boyd/cvxbook/
- Glasserman, *Monte Carlo Methods in Financial Engineering*: https://link.springer.com/book/10.1007/978-0-387-21617-1

Do the exercises: `vietquant learn exercise math_foundations`.
