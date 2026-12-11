---
id: time_series
title: Time series: returns, autocorrelation, ARMA and GARCH
summary: Why returns look like noise while their size clusters, how to read an ACF, the ARMA family, stationarity, and GARCH(1,1) volatility forecasts.
exercises: sample_acf_lag, arma11_acf, garch_next_vol, garch_half_life
---
## What you will be able to do

- Compute and read a sample autocorrelation function (ACF), and say what a band around zero means.
- Write an ARMA(1,1) model, know when it is stationary, and compute its theoretical ACF.
- Tell a price level (unit root) from a return series with a unit-root test.
- Fit a GARCH(1,1), read its persistence and half-life, and roll its variance forecast forward.

## Where this sits

This is Stage 1 of the staged path. The library side is `vietquant.stats`: `acf`, `ljung_box`,
`adf_test`, `fit_arima` and `arma_acf`, and `fit_garch` / `GarchModel` in `stats.volatility`.
Reading for this stage is Hamilton, *Time Series Analysis*; Tsay, *Analysis of Financial Time
Series*; and Brockwell and Davis (links at the end).

## Returns are nearly unpredictable, their size is not

Daily returns have an ACF close to zero (direction is hard to predict), but the ACF of absolute
returns is positive and decays slowly (**volatility clusters**). A GARCH(1,1) captures that:
`var_t = omega + alpha * e_(t-1)^2 + beta * var_(t-1)`, with `alpha + beta < 1` for a finite
long-run variance `omega / (1 - alpha - beta)`. The block simulates such a series and fits it
back. The band for "no autocorrelation" at 1,000 points is about plus or minus 0.06.

```python
import math
import random

from vietquant.stats import acf, fit_garch


def garch_returns(n, omega, alpha, beta, seed):
    rng = random.Random(seed)
    var = omega / (1 - alpha - beta)
    out = []
    for _ in range(n):
        r = math.sqrt(var) * rng.gauss(0, 1)
        out.append(r)
        var = omega + alpha * r * r + beta * var
    return out


r = garch_returns(1000, 2e-6, 0.10, 0.85, 4)
print("acf of returns :", [round(v, 3) for v in acf(r, 3)[1:]])
print("acf of |return|:", [round(v, 3) for v in acf([abs(v) for v in r], 3)[1:]])
fit = fit_garch(r)
print(f"alpha {fit.alpha:.3f} beta {fit.beta:.3f} persistence {fit.persistence:.3f}")
print(f"half-life {fit.half_life:.1f} bars; long-run vol {fit.unconditional_vol:.4%} per bar")
```

```output
acf of returns : [-0.002, 0.009, 0.037]
acf of |return|: [0.207, 0.142, 0.206]
alpha 0.089 beta 0.876 persistence 0.965
half-life 19.2 bars; long-run vol 0.6360% per bar
```

The true values are `alpha = 0.10`, `beta = 0.85`. The half-life is the number of bars for a
variance shock to lose half of its gap from the long-run level: `ln 0.5 / ln(alpha + beta)`.
`GarchModel.forecast(h, last_returns=...)` rolls the recursion forward and returns the
per-bar volatility for the next `h` bars; it starts from the long-run variance and uses only
the returns you pass, so it looks at nothing from the future.

Jeff Yan, who ran a crypto market-making firm, gives an intuition for the clustering: "the
fundamental reason for volatility autocorrelation is information propagation"
(https://threadreaderapp.com/thread/1636350311974715393.html, Mar 16 2023). A shock is not
absorbed at once; it plays out over the following bars.

## ARMA and stationarity

An ARMA(`p`, `q`) model is `x_t = phi_1 x_(t-1) + ... + e_t + theta_1 e_(t-1) + ...`. It is
stationary when the roots of the AR polynomial lie outside the unit circle; for an AR(1) that is
`|phi| < 1`, and its ACF is `phi^k`. An ARMA(1,1) has
`rho_1 = (1 + phi theta)(phi + theta) / (1 + 2 phi theta + theta^2)` and `rho_k = phi rho_(k-1)`
after that. A **price level** is typically a unit-root process; its returns are stationary:

```python
from vietquant.stats import adf_test, arma_acf, fit_arima, simulate_arima

x = simulate_arima(1500, ar=[0.6], seed=3)
print("sample ", [round(v, 3) for v in acf(x, 4)[1:]])
print("theory ", [round(v, 3) for v in arma_acf([0.6], [], 4)[1:]])
print("fitted phi", round(fit_arima(x, (1, 0, 0)).ar[0], 3))

walk = simulate_arima(500, d=1, seed=5)
steps = [b - a for a, b in zip(walk, walk[1:])]
print(f"ADF p-value, level {adf_test(walk).pvalue:.2f}; changes {adf_test(steps).pvalue:.4f}")
```

```output
sample  [0.603, 0.373, 0.202, 0.095]
theory  [0.6, 0.36, 0.216, 0.13]
fitted phi 0.603
ADF p-value, level 0.82; changes 0.0000
```

A high ADF p-value means the unit root cannot be rejected, so regress and forecast on returns,
not on prices.

## Pitfalls

- `acf` and `fit_garch` use the whole sample: they diagnose, they do not trade. Anything you
  trade on must be computed with data up to the decision time (`GarchModel.filter` is causal).
- GARCH parameters drift; refit on a rolling window and check that `alpha + beta` stays below 1.
- A GARCH forecast is a volatility, not a direction.

## Reading

- Hamilton, *Time Series Analysis* (Princeton): https://press.princeton.edu/books/hardcover/9780691042893/time-series-analysis
- Tsay, *Analysis of Financial Time Series*, 3e: https://www.wiley.com/en-us/Analysis+of+Financial+Time+Series%2C+3rd+Edition-p-9780470414354
- Brockwell and Davis, *Introduction to Time Series and Forecasting*: https://link.springer.com/book/10.1007/978-3-319-29854-2
- MIT 18.S096 syllabus (time series, volatility modelling): https://ocw.mit.edu/courses/18-s096-topics-in-mathematics-with-applications-in-finance-fall-2013/pages/syllabus/

Do the exercises: `vietquant learn exercise time_series`.
