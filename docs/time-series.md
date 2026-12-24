# Time-series models

This page covers three modules for linear time-series analysis: ARMA and ARIMA models for one series (`vietquant.stats.arima`), vector autoregressions (`vietquant.stats.varmodel`) and the KPSS, Phillips-Perron and Zivot-Andrews tests (`vietquant.stats.unitroot`). Everything is pure Python (standard library only) and deterministic. The code is sized for research on a few hundred to a few thousand observations, not for bulk estimation. The models are linear and Gaussian. There are no seasonal terms, no exogenous regressors and no handling of missing observations. Every number is an estimate or a test statistic for the data you pass in. None of it is a forecast you should act on without your own validation.

Conventions: series are ordered oldest first and equally spaced, with no gaps. A multivariate series is a list of rows, one row per date and one column per variable. The ARMA equation is `(w_t - mu) = sum phi_i (w_{t-i} - mu) + e_t + sum theta_j e_{t-j}` with plus signs on the moving-average terms, where `w_t` is the `d`-th difference of the data. `constant` is `mu`: the mean when `d = 0` and the drift per period when `d = 1`. `sigma2` is the innovation variance. In a VAR, `coefs[l][i][j]` is the effect of variable `j` at lag `l + 1` on variable `i`. Units are those of the input. Functions are imported by module path, for example `from vietquant.stats.arima import fit_arima`.

All snippets below were run on this repository; the printed values are what they returned.

## ARMA and ARIMA

**When to use it.** You have one series and want a linear model of its autocorrelation: estimates with standard errors, a likelihood for model comparison, and forecasts with prediction intervals. Use `d = 1` when the level has a unit root (check with the tests below) and the differences are stationary.

The exact Gaussian likelihood is computed with a Kalman recursion on Harvey's state-space form of the ARMA part. The initial state covariance solves `P = T P T' + R R'`, so no observations are lost to conditioning:

```text
loglik = -n/2 log(2 pi sigma2) - 1/2 sum_t log F_t - 1/(2 sigma2) sum_t v_t^2 / F_t
```

`v_t` are the one-step innovations and `sigma2 F_t` their variances. The optimiser works on partial autocorrelations `r_k = tanh(u_k)` and maps them to coefficients with the Durbin-Levinson recursion, so every estimate is stationary and invertible. The search starts from the conditional-sum-of-squares estimate, which is also available as `method="css"`. Standard errors are the square roots of the diagonal of the inverse numerical Hessian in `(constant, phi, theta, sigma2)`. The likelihood can have more than one local maximum, so the exact estimator scans a grid of first partial autocorrelations and then climbs from five points (the conditional estimate, the origin, and the best grid point near each boundary and in the interior) and keeps the highest. Estimation and the Hessian are done on the standardised series, so results do not depend on the units of the data.

```python
from vietquant.stats.arima import (
    arma_acf, arma_psi_weights, arma_root_moduli, fit_arima, select_arima_order, simulate_arima,
)

# a synthetic ARIMA(1,1,1) with drift 0.2: the generating values are known
y = simulate_arima(300, ar=[0.5], ma=[0.3], d=1, constant=0.2, sigma=1.0, seed=7)
fit = fit_arima(y, (1, 1, 1))
for name, est, se in zip(fit.param_names, fit.params, fit.stderr):
    print(f"{name:7s} {est:8.4f}  se {se:.4f}")
print(f"loglik {fit.loglik:.4f}  aic {fit.aic:.4f}  aicc {fit.aicc:.4f}  bic {fit.bic:.4f}")
print("converged", fit.converged, " AR root moduli", [round(m, 3) for m in fit.ar_root_moduli])

fc = fit.forecast(5)
print("last value", round(y[-1], 4))
for h in range(5):
    print(f"h={h + 1}  {fc.mean[h]:8.4f}  se {fc.stderr[h]:.4f}  [{fc.lower[h]:.4f}, {fc.upper[h]:.4f}]")

# order selection on the differenced scale (d is fixed by the caller)
sel = select_arima_order(y, d=1, max_p=2, max_q=2, criterion="bic")
print("selected", sel.order, round(sel.value, 3))

# theory: ARMA(1,1) with phi = 0.5, theta = 0.3
print([round(v, 4) for v in arma_psi_weights([0.5], [0.3], 4)])
print([round(v, 4) for v in arma_acf([0.5], [0.3], 4)])
print(arma_root_moduli([0.5], [0.3]))
```

```text
const     0.2125  se 0.1711
ar.L1     0.5225  se 0.0671
ma.L1     0.3803  se 0.0757
sigma2    1.0566  se 0.0864
loglik -432.9165  aic 873.8330  aicc 873.9691  bic 888.6348
converged True  AR root moduli [1.914]
last value 61.8483
h=1   62.6065  se 1.0279  [60.5918, 64.6212]
h=2   63.1042  se 2.2096  [58.7735, 67.4349]
h=3   63.4657  se 3.2924  [57.0127, 69.9186]
h=4   63.7560  se 4.2542  [55.4180, 72.0940]
h=5   64.0091  se 5.1075  [53.9985, 74.0197]
selected (1, 1, 1) 888.635
[1.0, 0.8, 0.4, 0.2, 0.1]
[1.0, 0.6619, 0.3309, 0.1655, 0.0827]
([2.0], [3.3333333333333335])
```

The generating values (0.2, 0.5, 0.3, 1.0) are all within two standard errors of the estimates. The forecast standard error grows without bound because the model is integrated.

| Function | Returns |
|---|---|
| `fit_arima(y, order=(p, d, q), *, include_constant=True, method="mle")` | `ARIMAResult`: `constant`, `ar`, `ma`, `sigma2`, `params`, `param_names`, `stderr`, `cov`, `hessian_ok`, `loglik`, `aic`, `aicc`, `bic`, `nobs`, `residuals`, `fitted`, `converged`. `method="css"` returns the conditional-sum-of-squares estimate. |
| `ARIMAResult.forecast(steps, *, alpha=0.05)` | `ARIMAForecast`: `mean`, `stderr`, `lower`, `upper` on the scale of the data. |
| `ARIMAResult.simulate(n, *, seed=0)` | One seeded future path that continues the sample. |
| `ARIMAResult.ar_root_moduli`, `.ma_root_moduli` | Moduli of the polynomial roots, ascending. All are above one. |
| `select_arima_order(y, *, d=0, max_p=2, max_q=2, criterion="aicc", include_constant=True)` | `ARIMAOrderSelection`: best `order`, its `value`, the `table` of `(p, q, value)` and the full `result`. |
| `arma_loglik(y, ar, ma, sigma2, *, constant=0.0)` | Exact log-likelihood at given parameters. |
| `arma_psi_weights(ar, ma, n)` | `psi_0 .. psi_n` of the MA(infinity) form. |
| `arma_acovf(ar, ma, nlags, *, sigma2=1.0)`, `arma_acf(ar, ma, nlags)` | Theoretical autocovariances and autocorrelations. |
| `arma_root_moduli(ar, ma)` | `(ar_moduli, ma_moduli)` for given coefficients. |
| `simulate_arima(n, *, ar=(), ma=(), d=0, constant=0.0, sigma=1.0, seed=0, burn=200)` | A seeded Gaussian path. |

**Pitfalls.**

- `constant` is the mean of the differenced series, not the regression intercept. For an AR(1) the intercept is `constant * (1 - phi_1)`.
- Information criteria are comparable only between models with the same `d` and the same method. `select_arima_order` therefore takes `d` as an input.
- An over-parameterised model has AR and MA roots that nearly cancel. The likelihood is then flat, standard errors are large and `hessian_ok` can be false, in which case `stderr` holds `nan`. Check `converged` and `hessian_ok` before reading standard errors.
- An estimate can lie on the invertibility boundary (an MA root of modulus one, up to the cap used by the optimiser). This is common when the true MA part is weak or the sample is short: white noise fitted as ARMA(1,1) often ends at `theta = -1` with a cancelling AR root. `hessian_ok` is then false. Compare with the smaller model before using such a fit.
- A series whose differences vary only by floating-point rounding (an exact linear trend with `d = 1`) raises `ValueError` instead of fitting the rounding noise.
- `aicc` is infinite when `nobs <= k + 1`.
- Forecast intervals treat the estimated parameters as known and assume Gaussian innovations. They are too narrow for short samples and for heavy-tailed data.
- With `method="css"` the first `p` differenced observations have no residual, and `loglik` is the conditional likelihood of the remaining ones.
- `ARIMAResult.simulate` continues the sample. `simulate_arima` starts a new path from zero.

**Validation.**

- Exact ML against statsmodels 0.15.0 `ARIMA(...).fit(cov_type="approx")` on ARMA(1,1), AR(2) and MA(2) series of 250 points: parameters agree to 1.0e-5, standard errors to 2e-5 relative, the log-likelihood to 4e-11 relative and 4-step forecasts and their standard errors to 1e-5. The remaining gap is the stopping tolerance of the reference optimiser: our log-likelihood is higher by 4e-9 to 1.4e-8.
- `arma_loglik` at fixed parameters equals statsmodels `loglike` to 1e-13 and the dense multivariate normal density built from `arma_acovf` to 1e-10.
- ARIMA(1,1,1) with drift and ARIMA(2,2,1) against statsmodels: parameters to 1.3e-5 and 1.4e-4, log-likelihood to 6e-6 absolute. statsmodels uses an approximate diffuse prior for the levels; this module uses the exact likelihood of the differences.
- CSS against R 4.6.2 `arima(method = "CSS")`: coefficients to 1e-6, `sigma2` to 1e-12.
- Psi-weights and the ACF against the closed forms for AR(1), MA(1) and ARMA(1,1) (1e-14) and against statsmodels `ArmaProcess`.
- Round trip: a 3,000-point ARMA(2,1) and a 4,000-point ARIMA(1,1,1) recover their generating values within three standard errors.
- Local maxima: on 60 simulated ARMA(1,1) series of 30 points (`ar=0.9`, `ma=-0.6`) and 60 white-noise series of 250 points fitted as ARMA(1,1), the shipped fit was compared with the best of 12 climbs from random starts. A random start found a log-likelihood higher by more than 0.05 in 0 of 60 and 1 of 60 cases (largest gap 0.10). A single extra climb from the origin was never better. The regression case is frozen against statsmodels 0.15.0.
- Units: multiplying a series by 1e-9 or 1e9 scales the constant, `sigma2` and their standard errors exactly as it should and leaves the AR and MA estimates unchanged to 1e-6 relative.

## Vector autoregression

**When to use it.** You have several stationary series that may feed into each other and you want joint forecasts, tests of linear predictive content (Granger causality), or the response of each variable to a shock in another.

```text
y_t = c + d t + A_1 y_{t-1} + ... + A_p y_{t-p} + u_t,    u_t ~ (0, Sigma_u)

Sigma_u  = U'U / (T - m)   (m regressors per equation; the ML version divides by T)
AIC      = log det Sigma_ML + 2 K m / T        BIC = log det Sigma_ML + log(T) K m / T
HQ       = log det Sigma_ML + 2 log(log T) K m / T
FPE      = ((T + m) / (T - m))^K det Sigma_ML
Psi_i    = sum_{l=1..min(i,p)} Psi_{i-l} A_l,  Psi_0 = I
MSE(h)   = sum_{i<h} Psi_i Sigma_u Psi_i'
FEVD     = sum_{s<h} Theta_s[i][j]^2 / MSE(h)[i][i],  Theta_s = Psi_s chol(Sigma_u)
```

Estimation is equation-by-equation OLS on standardised columns (centred when the model has a constant, and divided by their standard deviation), mapped back to the units of the data. A large level or very different units across columns therefore do not degrade the estimates. The VAR is stable when all eigenvalues of the companion matrix are inside the unit circle. The module computes them with its own routine for general real matrices (balancing, Hessenberg reduction, Francis double-shift QR), exported as `eigenvalues`.

```python
from vietquant.stats.varmodel import eigenvalues, fit_var, select_var_order, simulate_var

# a synthetic stable VAR(1): column 0 feeds column 1, not the other way round
a1 = [[0.5, 0.0], [0.4, 0.3]]
sigma = [[1.0, 0.3], [0.3, 0.5]]
data = simulate_var([a1], sigma, 400, intercept=[1.0, 0.0], seed=11)

sel = select_var_order(data, 4)
print("selected lags", sel.selected)
fit = fit_var(data, 1)
print("A1", [[round(v, 3) for v in row] for row in fit.coefs[0]])
print("se", [[round(v, 3) for v in row[1:]] for row in fit.stderr])
print("sigma_u", [[round(v, 3) for v in row] for row in fit.sigma_u])
print(f"loglik {fit.loglik:.3f}  aic {fit.aic:.4f}  bic {fit.bic:.4f}  hqic {fit.hqic:.4f}")
print("spectral radius", round(fit.spectral_radius, 4), "stable", fit.is_stable)

g = fit.granger_causality(caused=1, causing=0)
print(f"0 -> 1: chi2({g.df}) = {g.statistic:.2f}, p = {g.pvalue:.2e}; F p = {g.f_pvalue:.2e}")
g = fit.granger_causality(caused=0, causing=1)
print(f"1 -> 0: chi2({g.df}) = {g.statistic:.2f}, p = {g.pvalue:.3f}; F p = {g.f_pvalue:.3f}")

fc = fit.forecast(3)
for h in range(3):
    print(f"h={h + 1}", [round(v, 3) for v in fc.mean[h]], "se", [round(v, 3) for v in fc.stderr[h]])
print("orth. IRF h=2", [[round(v, 3) for v in row] for row in fit.irf(2, orthogonalised=True)[2]])
print("FEVD h=8", [[round(v, 3) for v in row] for row in fit.fevd(8)[7]])

# the eigenvalue routine on its own: a rotation-scaling matrix has a complex pair
print(eigenvalues([[0.0, -0.81], [1.0, 0.0]]))
```

```text
selected lags {'aic': 1, 'bic': 1, 'hqic': 1, 'fpe': 1}
A1 [[0.398, 0.047], [0.335, 0.346]]
se [[0.055, 0.063], [0.04, 0.046]]
sigma_u [[0.997, 0.318], [0.318, 0.543]]
loglik -965.694  aic -0.8051  bic -0.7451  hqic -0.7813
spectral radius 0.4994 stable True
0 -> 1: chi2(1) = 68.51, p = 1.26e-16; F p = 5.33e-16
1 -> 0: chi2(1) = 0.56, p = 0.456; F p = 0.456
h=1 [2.651, 1.799] se [0.999, 0.737]
h=2 [2.311, 1.59] se [1.081, 0.891]
h=3 [2.167, 1.405] se [1.096, 0.942]
orth. IRF h=2 [[0.184, 0.023], [0.292, 0.09]]
FEVD h=8 [[0.999, 0.001], [0.455, 0.545]]
[0.9j, -0.9j]
```

The test finds the link that was built in (column 0 to column 1) and not the reverse. The estimate of `A_1[0][0]` (0.398) is 1.9 standard errors below the generating 0.5, which is ordinary sampling error for 400 rows.

| Function | Returns |
|---|---|
| `fit_var(data, lags, *, trend="c")` | `VARResult`: `intercept`, `trend_coef`, `coefs`, `params`, `stderr`, `tvalues`, `pvalues`, `sigma_u`, `sigma_u_mle`, `loglik`, `aic`, `bic`, `hqic`, `fpe`, `residuals`, `nobs`. `trend` is `"n"`, `"c"` or `"ct"`. |
| `select_var_order(data, max_lags, *, trend="c")` | `VAROrderSelection`: `aic`, `bic`, `hqic`, `fpe` for lags `0..max_lags` on a common sample, and the `selected` lag of each. |
| `VARResult.forecast(steps, *, alpha=0.05)` | `VARForecast`: `mean`, `mse` (one matrix per horizon), `stderr`, `lower`, `upper`. |
| `VARResult.forecast_mse(steps)` | The MSE matrices alone. |
| `VARResult.irf(steps, *, orthogonalised=False)` | `[R_0 .. R_steps]`, `R_h[i][j]` the response of `i` to a shock in `j`. |
| `VARResult.fevd(steps)` | `out[h - 1][i][j]`, the share of the `h`-step error variance of `i` due to shock `j`. Rows sum to one. |
| `VARResult.granger_causality(caused, causing)` | `GrangerResult`: Wald `statistic`, `df`, `pvalue` (chi-square) and `f_statistic`, `f_df`, `f_pvalue`. |
| `VARResult.companion()`, `.eigenvalue_moduli()`, `.spectral_radius`, `.is_stable` | Stability diagnostics. |
| `VARResult.simulate(n, *, seed=0, burn=0)` | A seeded path that continues the sample. |
| `simulate_var(coefs, sigma_u, n, *, intercept=None, seed=0, burn=200)` | A seeded Gaussian path of a stable VAR. |
| `eigenvalues(matrix)` | All eigenvalues of a real square matrix as `complex`, largest modulus first. |

**Pitfalls.**

- Orthogonalised responses and the FEVD depend on the order of the columns. The first column is assumed to react to no other shock within the period. Report the ordering with the result.
- Granger causality is a statement about predictive content inside this linear model with these variables. A third, omitted variable can produce it.
- The Wald test is not valid when the series have unit roots. Test for unit roots first, and use `johansen_vecm` for cointegrated systems.
- Information criteria are per observation (the convention statsmodels uses), so they are small numbers and can be negative. Lags are compared on a common sample: `select_var_order(data, 4).aic[1]` differs from `fit_var(data, 1).aic`.
- The number of coefficients is `K (K p + 1)`. With many variables or lags the estimates are noisy long before the regression becomes singular.
- Forecast MSE matrices ignore the estimation error of the coefficients. No confidence bands are produced for impulse responses.
- An estimated spectral radius just below one does not show that the system is stationary.

**Validation.**

- A three-variable VAR(2) on 200 rows against statsmodels 0.15.0 `VAR`: coefficients, standard errors, t-values, both covariance matrices, log-likelihood, AIC, BIC, HQ, FPE, forecasts, MSE matrices, intervals, impulse responses (plain and orthogonalised), FEVD, companion moduli and Granger statistics (Wald and F, three hypotheses) all agree to 1e-13 or better, for `trend` `"n"`, `"c"` and `"ct"`. Lag selection for lags 0 to 5 agrees to 7e-16.
- The F survival function against `scipy.stats.f.sf` (scipy 1.18.1): 1e-14.
- `eigenvalues` against known spectra (triangular, rotation, roots of unity, a Jordan block, a cubic with roots 1, 2, 3) and against `numpy.linalg.eigvals` (numpy 2.5.5): 2.4e-15 on a 6 x 6 matrix; 1.7e-13 relative in the worst of 20 badly scaled 30 x 30 matrices.
- Round trip: a 3,000-row simulated VAR(2) recovers all 21 coefficients within four standard errors. An explosive system is flagged by `is_stable`.
- Conditioning: adding 1e5 or 1e6 to one series leaves `sigma_u`, the lag coefficients, their standard errors and the Granger statistics unchanged to 1e-8 relative (the oracle is the statsmodels 0.15.0 fit of the unshifted data). Rescaling the columns by 1e-2 and 5e12 rescales the results exactly as theory says, to 1e-9. `eigenvalues` returns the same spectrum for a matrix multiplied by 1e-160 or 1e160 (checked against numpy 2.5.5).

## Unit-root and stationarity tests

**When to use it.** Before choosing `d` for an ARIMA model or fitting a VAR in levels. The tests have opposite null hypotheses, so they are read together: ADF and Phillips-Perron test the null of a unit root, KPSS tests the null of stationarity. Zivot-Andrews tests a unit root against stationarity around one break in level or trend at an unknown date.

```text
KPSS     = sum_t S_t^2 / (n^2 lrv),   S_t partial sums of the residuals on a constant (or trend)
lrv      = (1/n) [ sum e_t^2 + 2 sum_{j<=l} (1 - j/(l+1)) sum_t e_t e_{t-j} ]   (Newey-West)
Z_tau    = sqrt(g0/lam2) (rho - 1)/se - (lam2 - g0)/(2 lam) * n se / s
Z_alpha  = n (rho - 1) - n^2 se^2 / (2 s^2) * (lam2 - g0)
```

```python
from vietquant.stats.adf import adf_test
from vietquant.stats.arima import simulate_arima
from vietquant.stats.unitroot import kpss_test, phillips_perron, zivot_andrews

stationary = simulate_arima(250, ar=[0.5], constant=1.0, seed=3)
random_walk = simulate_arima(250, d=1, seed=2)
shifted = [v + (4.0 if t >= 150 else 0.0) for t, v in enumerate(stationary)]

for name, x in (("stationary", stationary), ("random walk", random_walk), ("level shift", shifted)):
    k = kpss_test(x)
    pp = phillips_perron(x)
    adf = adf_test(x)
    print(
        f"{name:12s} KPSS {k.statistic:.3f} (p {k.pvalue:.3f}, lags {k.lags}, bound {k.pvalue_bound})"
        f"  PP Z_tau {pp.z_tau:.2f} (p {pp.pvalue_tau:.3f}) Z_alpha {pp.z_alpha:.1f} (p {pp.pvalue_alpha:.3f})"
        f"  ADF {adf.statistic:.2f} (p {adf.pvalue:.3f})"
    )

za = zivot_andrews(shifted, regression="c")
print(f"Zivot-Andrews {za.statistic:.2f}  p {za.pvalue:.5f}  lag {za.used_lag}  break after index {za.break_index}")
print({k: round(v, 3) for k, v in za.critical_values.items()})
```

```text
stationary   KPSS 0.076 (p 0.100, lags 6, bound upper)  PP Z_tau -8.72 (p 0.000) Z_alpha -104.5 (p 0.000)  ADF -9.29 (p 0.000)
random walk  KPSS 1.618 (p 0.010, lags 10, bound lower)  PP Z_tau -1.15 (p 0.696) Z_alpha -4.4 (p 0.495)  ADF -0.96 (p 0.768)
level shift  KPSS 1.947 (p 0.010, lags 9, bound lower)  PP Z_tau -4.08 (p 0.001) Z_alpha -31.9 (p 0.001)  ADF -1.22 (p 0.667)
Zivot-Andrews -6.86  p 0.00001  lag 7  break after index 149
{'1%': -5.276, '5%': -4.811, '10%': -4.566}
```

The third series is stationary around a level that shifts at index 150. KPSS rejects stationarity and ADF does not reject a unit root, which is the usual effect of an ignored break. Zivot-Andrews rejects the unit root and places the break after index 149.

| Function | Returns |
|---|---|
| `kpss_test(x, *, regression="c", nlags="auto")` | `KPSSResult`: `statistic`, `pvalue`, `lags`, `nobs`, `critical_values` (10%, 5%, 2.5%, 1%), `pvalue_bound`. `regression="ct"` tests trend stationarity. `nlags` is an integer, `"auto"` or `"legacy"`. |
| `phillips_perron(x, *, regression="c", lags=None)` | `PhillipsPerronResult`: `z_tau`, `z_alpha`, `pvalue_tau`, `pvalue_alpha`, `lags`, `nobs`, `rho`, `long_run_variance`, `residual_variance`, `critical_values_tau`, `critical_values_alpha`. `regression` is `"n"`, `"c"` or `"ct"`. |
| `zivot_andrews(x, *, regression="c", trim=0.15, lags=None, autolag="aic")` | `ZivotAndrewsResult`: `statistic`, `pvalue`, `used_lag`, `break_index`, `critical_values`. `regression` is `"c"` (level break), `"t"` (slope break) or `"ct"`. |
| `newey_west_variance(x, lags, *, demean=True)` | The Bartlett-kernel long-run variance. |

**Pitfalls.**

- The KPSS p-value is interpolated in a four-point table and clipped to `[0.01, 0.10]`. A reported 0.10 means "0.10 or more"; `pvalue_bound` says when the value was clipped. This matches what statsmodels reports.
- At the 5% level one stationary series in twenty is rejected by KPSS. With `seed=1` in the snippet above the stationary series gets a p-value of 0.022.
- The KPSS statistic depends strongly on the bandwidth for persistent series. Compare `nlags="auto"` with a fixed value before drawing a conclusion.
- The `Z_tau` p-value uses MacKinnon (1994) through `mackinnon_pvalue`, as ADF does. The `Z_alpha` p-value and critical values use the response surfaces shipped with arch 9.0.0. arch itself reports slightly different `Z_tau` p-values (differences below 0.002 in the cases tested) because it uses re-simulated surfaces for that statistic too.
- Phillips-Perron has poor size when the errors have a large negative moving-average component.
- Zivot-Andrews allows a break only under the alternative. A unit-root process with a break can be rejected for the wrong reason. Its p-value is clipped to `[0.00001, 0.999]`.
- Choose `regression` from what the series can do. A trending series needs `"ct"` in KPSS and Phillips-Perron; without it the tests answer a different question.

**Validation.**

- KPSS against statsmodels 0.15.0 `kpss` on stationary, random-walk, trend-stationary and broken series (200 points), both regressions, `nlags` `"auto"`, `"legacy"`, 4 and 0: statistics, p-values and selected lags agree to 5e-16.
- Phillips-Perron against arch 9.0.0 `PhillipsPerron`: `Z_tau`, `Z_alpha`, default lags, the `Z_alpha` p-value and critical values agree to 2e-13 for all three regressions; the `Z_tau` p-value equals statsmodels `mackinnonp`.
- Zivot-Andrews against statsmodels 0.15.0 `zivot_andrews` for the three regressions with automatic, fixed and default lags and two trims: statistic, p-value, lag and break index agree to 4e-13.
- `newey_west_variance` against arch `cov_nw`: 1e-15.
- Units and level: all three tests return the same statistic to 1e-11 for a series multiplied by 1e-200, 1e-8, 1e8 or 1e200, and to 1e-8 for a series shifted by 1e7 (regressions with a constant). `adf_test` centres and rescales the series in the same way: shifted by 1e7 or 1e8, or multiplied by 1e-160, 1e-150 or 1e150, a random walk gives the statsmodels statistic of the unchanged walk to 1e-9. The reference values are arch 9.0.0 and statsmodels 0.15.0 output on the unscaled series.

## Related modules

These exist already and are not repeated on this page.

| Need | Module | Entry points |
|---|---|---|
| Augmented Dickey-Fuller test, MacKinnon p-values | `vietquant.stats.adf` | `adf_test`, `mackinnon_pvalue`, `mackinnon_critical_values` |
| Sample ACF, PACF, Ljung-Box (use on `ARIMAResult.residuals` with `model_df=p + q`) | `vietquant.stats.acf` | `acf`, `pacf`, `ljung_box` |
| Cointegration and vector error-correction models | `vietquant.stats.cointegration` | `engle_granger`, `johansen`, `johansen_vecm`; see [Statistical arbitrage](statistical-arbitrage.md) |
| GARCH conditional variance (fit it to ARIMA residuals when their variance clusters) | `vietquant.stats.volatility` | `fit_garch`; check `GarchModel.converged`, and `GarchModel.log_likelihood(returns)` scores any returns at the fitted parameters |
| General linear Gaussian state-space models, smoothing, EM, time-varying hedge ratios | `vietquant.stats.kalman` | `kalman_filter`, `kalman_smoother`, `em_state_space`, `dynamic_hedge` |
| Comparing two forecast series | `vietquant.stats.forecast` | `diebold_mariano`, `oos_r2` |

The ARIMA likelihood uses its own compact Kalman recursion for the ARMA state-space form, which has a scalar observation and no measurement noise. `vietquant.stats.kalman` is the general filter.

## Vietnam notes

- No market data ships with these modules. Every example on this page is synthetic.
- Trading calendars have gaps. The Lunar New Year closure lasts several days (`vietquant.markets.vn_calendar` holds the holiday rule and the official closures). The models here treat consecutive trading days as equally spaced, so a multi-day closure is one step.
- Exchanges apply daily price limits. The bands this library uses, with their sources, are in `vietquant.markets.vn` (see [Markets](markets.md)). A limit day censors the return, which the Gaussian likelihood does not model. Check for limit days before fitting daily returns of a single stock.
- Daily index levels and prices are usually modelled in logs, with `d = 1`. Test this with the tools above instead of assuming it.

## Limits

- Pure Python. An exact ARMA fit on a few hundred points takes a few milliseconds to a few tenths of a second; a grid search multiplies this by the number of orders.
- Univariate models have no seasonal terms, no exogenous regressors and no missing-value handling.
- Forecast intervals ignore parameter uncertainty and assume Gaussian innovations.
- The VAR has no exogenous variables, no structural identification beyond the Cholesky ordering and no confidence bands for impulse responses.
- Unit-root p-values come from tabulated or fitted asymptotic distributions. KPSS and Zivot-Andrews p-values are clipped to their tables.
- Only one structural break is handled, and only inside the Zivot-Andrews test.
- The results describe the data passed in. They are not statements about future prices.

## References

- Brockwell, P. J. and Davis, R. A. (1991), *Time Series: Theory and Methods*, Springer, doi:10.1007/978-1-4419-0320-4.
- Harvey, A. C. (1990), *Forecasting, Structural Time Series Models and the Kalman Filter*, Cambridge University Press, doi:10.1017/CBO9781107049994.
- Gardner, G., Harvey, A. C. and Phillips, G. D. A. (1980), "Algorithm AS 154: an algorithm for exact maximum likelihood estimation of autoregressive-moving average models by means of Kalman filtering", *Applied Statistics* 29(3):311, doi:10.2307/2346910.
- Jones, R. H. (1980), "Maximum likelihood fitting of ARMA models to time series with missing observations", *Technometrics* 22(3):389–395, doi:10.1080/00401706.1980.10486171.
- Monahan, J. F. (1984), "A note on enforcing stationarity in autoregressive-moving average models", *Biometrika* 71(2):403–404, doi:10.1093/biomet/71.2.403.
- Hurvich, C. M. and Tsai, C.-L. (1989), "Regression and time series model selection in small samples", *Biometrika* 76(2):297–307, doi:10.1093/biomet/76.2.297.
- Lütkepohl, H. (2005), *New Introduction to Multiple Time Series Analysis*, Springer, doi:10.1007/978-3-540-27752-1.
- Sims, C. A. (1980), "Macroeconomics and reality", *Econometrica* 48(1):1, doi:10.2307/1912017.
- Granger, C. W. J. (1969), "Investigating causal relations by econometric models and cross-spectral methods", *Econometrica* 37(3):424, doi:10.2307/1912791.
- Francis, J. G. F. (1961), "The QR transformation: a unitary analogue to the LR transformation, part 1", *The Computer Journal* 4(3):265–271, doi:10.1093/comjnl/4.3.265.
- Kwiatkowski, D., Phillips, P. C. B., Schmidt, P. and Shin, Y. (1992), "Testing the null hypothesis of stationarity against the alternative of a unit root", *Journal of Econometrics* 54(1–3):159–178, doi:10.1016/0304-4076(92)90104-Y.
- Hobijn, B., Franses, P. H. and Ooms, M. (2004), "Generalizations of the KPSS-test for stationarity", *Statistica Neerlandica* 58(4):483–502, doi:10.1111/j.1467-9574.2004.00272.x.
- Newey, W. K. and West, K. D. (1987), "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix", *Econometrica* 55(3):703, doi:10.2307/1913610.
- Phillips, P. C. B. and Perron, P. (1988), "Testing for a unit root in time series regression", *Biometrika* 75(2):335–346, doi:10.1093/biomet/75.2.335.
- MacKinnon, J. G. (1994), "Approximate asymptotic distribution functions for unit-root and cointegration tests", *Journal of Business & Economic Statistics* 12(2):167–176, doi:10.1080/07350015.1994.10510005.
- Zivot, E. and Andrews, D. W. K. (1992), "Further evidence on the great crash, the oil-price shock, and the unit-root hypothesis", *Journal of Business & Economic Statistics* 10(3):251–270, doi:10.1080/07350015.1992.10509904.
- The papers and books above name the methods. Bibliographic details and DOIs were checked against Crossref. The critical-value tables in the code were copied from library sources: the KPSS table from statsmodels 0.15.0 `kpss`, the Zivot-Andrews quantile table from statsmodels 0.15.0 `zivot_andrews`, the `Z_alpha` response surfaces from arch 9.0.0, and the `Z_tau` values from the existing `vietquant.stats.adf` module.
- Reference implementations used for validation: statsmodels 0.15.0 (Seabold and Perktold), arch 9.0.0 (Sheppard), R 4.6.2 `stats::arima`, numpy 2.5.5, scipy 1.18.1.
