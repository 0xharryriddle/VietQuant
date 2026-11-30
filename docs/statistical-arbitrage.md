# Statistical arbitrage, dependence and tail risk

Tools for trading the spread between related instruments and for measuring how bad the tails of a return series can get: cointegration tests, a linear-Gaussian state-space model with a dynamic hedge ratio, mean-reversion calibration and optimal entry levels, copulas for non-linear dependence, extreme value theory and path signatures as features for learning models. Everything is pure Python (standard library only), so no extra is needed.

| Module | Contents |
|---|---|
| `vietquant.stats.cointegration` | Engle–Granger test, Johansen trace and maximum-eigenvalue tests, VECM estimates |
| `vietquant.stats.kalman` | state-space filter, smoother, EM, `dynamic_hedge` |
| `vietquant.stats.meanreversion` | Ornstein–Uhlenbeck maximum likelihood, Bertram, Leung–Li and Avellaneda–Lee s-score rules |
| `vietquant.stats.copulas` | six copula families with rotations, fitting, selection, copula pairs signals |
| `vietquant.stats.evt` | generalised Pareto (peaks over threshold), Hill, GEV, conditional EVT |
| `vietquant.features.signature` | path signatures and log-signatures as features |

Most names are re-exported from `vietquant.stats` and `vietquant.features`; the snippets import from whichever place works, and names missing from the package namespace (`factor_residual_sscores`, `pot_var_ci`, `threshold_stability`, `levy_area`, `log_signature_dim`) come from their module. All snippets below were run on this repository with `uv run --locked --no-sync python`; the printed values are what they returned. Every random draw is seeded.

## Causal and look-ahead outputs

Read this before using any estimator in a backtest. The tests and calibrations in this page are **whole-sample** estimators unless a row below says causal: the numbers use data from after the date they describe.

| Output | Causal? |
|---|---|
| `kalman_filter`, `dynamic_hedge` fields `predicted_*`, `filtered_*`, `spread`, `spread_std`, `zscore` | causal **only when `state_var` and `obs_var` are given** (the z-score is the standardised one-step prediction error); by default the variances come from whole-sample EM and these outputs are not causal |
| `kalman_smoother`, `dynamic_hedge` fields `smoothed_*`, `smoothed_spread`, `smoothed_zscore` | **look-ahead** (`smoothed_zscore` divides by `sqrt(R - H P_(t|T) H')`, so its standard deviation is about 1 under the model, and is `nan` where that variance is not positive) |
| `em_state_space`, and `dynamic_hedge` variances left to EM | **look-ahead**; pass `state_var` and `obs_var` for a strictly causal run |
| `engle_granger`, `johansen`, `fit_ou_mle`, Bertram and Leung–Li levels, `fit_copula`, `fit_gpd`, `fit_gev` | whole-sample calibrations; refit on a rolling or expanding window before trading |
| `factor_residual_sscores`, `sscore_positions` | causal: the value at `t` uses a trailing window ending at `t`; trade the next bar |
| `copula_pairs_signals` | causal given its formation window (marginals and copula are fitted on the first `formation` bars only) |
| `conditional_evt` `var`, `es` | forecast for the bar after the sample; `var_path`, `es_path` use whole-sample parameters (diagnostic, not a backtest) |
| `signature_features` | each row depends only on its own path window |

## Cointegration (`stats.cointegration`)

`engle_granger(y, x, trend="c")` regresses `y` on `x` (one series or a list) plus the deterministic terms of `trend` (`"n"`, `"c"`, `"ct"`, `"ctt"`) and runs an augmented Dickey–Fuller test on the residuals. The residuals are estimated, so ordinary Dickey–Fuller tables do not apply: p-values use MacKinnon (1994) and critical values the MacKinnon (2010) response surface for `1 + len(x)` series. The null is no cointegration.

`johansen(data, case="uc", k_ar_diff=1)` takes a time-major table (one row per date) and returns the trace and maximum-eigenvalue statistics for `H0: rank <= r`, the 90/95/99 % asymptotic critical values, eigenvalues, eigenvectors, the rank chosen by sequential 5 % trace tests and the maximum-likelihood VECM (`alpha`, `beta` with an identity block in its first `r` rows, short-run matrices, deterministic coefficients, residual covariance, log-likelihood). `johansen_vecm(data, rank, ...)` fits any rank directly.

| `case` | Deterministic specification |
|---|---|
| `"n"` | none |
| `"rc"` | constant restricted to the cointegration space |
| `"uc"` | unrestricted constant |
| `"rt"` | unrestricted constant, restricted trend |
| `"ut"` | unrestricted constant and trend |

```python
import random

rng = random.Random(42)
n = 250
x1, x3, e = [0.0], [0.0], [0.0]
for _ in range(n - 1):
    x1.append(x1[-1] + rng.gauss(0, 1))
    x3.append(x3[-1] + rng.gauss(0, 1))
    e.append(0.6 * e[-1] + rng.gauss(0, 0.5))
x2 = [0.5 * a + b + 3 for a, b in zip(x1, e)]  # cointegrated with x1; x3 is independent

from vietquant.stats import engle_granger, johansen

eg = engle_granger(x2, x1, trend="c")
print(f"EG: t={eg.statistic:.3f} p={eg.pvalue:.2g} lag={eg.used_lag} crit5%={eg.critical_values['5%']:.3f} slope={eg.coefficients[0]:.3f}")
eg0 = engle_granger(x1, x3, trend="c")
print(f"EG (independent walks): t={eg0.statistic:.3f} p={eg0.pvalue:.3f}")

j = johansen([[a, b, c] for a, b, c in zip(x1, x2, x3)], case="uc", k_ar_diff=1)
print("rank", j.rank)
for r in range(3):
    print(r, f"trace={j.trace_stats[r]:.3f} crit95={j.trace_crit[r][1]:.3f}",
          f"maxeig={j.max_eig_stats[r]:.3f} crit95={j.max_eig_crit[r][1]:.3f}")
print("beta", [round(row[0], 3) for row in j.vecm.beta], "alpha", [round(row[0], 3) for row in j.vecm.alpha])
```

```text
EG: t=-6.831 p=2.2e-08 lag=6 crit5%=-3.361 slope=0.530
EG (independent walks): t=-1.176 p=0.864
rank 1
0 trace=52.892 crit95=29.796 maxeig=48.046 crit95=21.131
1 trace=4.847 crit95=15.494 maxeig=4.451 crit95=14.264
2 trace=0.396 crit95=3.841 maxeig=0.396 crit95=3.841
beta [1.0, -1.91, -0.019] alpha [0.005, 0.229, 0.036]
```

`x2` is `0.5 x1` plus AR(1) noise plus a constant; `x1` and `x3` are independent random walks. Engle–Granger rejects for `(x2, x1)` and does not reject for the independent walks. Johansen finds rank 1, and the recovered vector `(1, -1.91, -0.02)` is `x1 - 2 x2` up to scale and noise.

Critical values: `"n"`, `"uc"`, `"ut"` use the MacKinnon–Haug–Michelis (1999) asymptotic quantiles (up to 12 variables); `"rc"` and `"rt"` use Osterwald-Lenum (1992) Tables 1* and 2* (two decimals, up to 11 variables). They are asymptotic and ignore the sample size and lag order. In finite samples the trace test over-rejects: 9.5 % at a nominal 5 % for three variables, case `"uc"`, 250 observations (200 seeded replications), and 6.5 % for two variables, case `"n"`.

Pitfalls:

- Put levels, not returns, into both tests, and check that each series is I(1) first.
- Engle–Granger depends on which series is `y`. Run both directions when the economics does not fix it.
- Johansen needs the lag order and the deterministic case chosen up front; a wrong case changes the critical values.
- With `k_ar_diff=0` the VAR uses `y_(t-1)` (a VAR(1)); statsmodels' `coint_johansen` pairs `Δy_t` with `y_t` in that special case.
- Phillips–Ouliaris is not implemented.

### Validation

Reference runs used a throwaway virtual environment with statsmodels 0.15.0, scipy 1.17.1 and pykalman 0.11.2; they are not dependencies of VietQuant.

| Check | Case | Largest difference |
|---|---|---|
| statsmodels `coint_johansen` | trace, max-eigenvalue statistics, eigenvalues, 90/95/99 % critical values; cases `"n"` and `"uc"`; lags 1, 2, 4; three variables, 250 observations | 3.3e-13 (statistics), 6e-16 (eigenvalues), 0 (critical values) |
| statsmodels `coint_johansen` | eigenvectors, up to column sign | 7e-15 |
| statsmodels `VECM(...).fit()` | log-likelihoods and trace statistics for all five cases, all ranks, lags 1 and 2 | 2e-12 |
| statsmodels `VECM` | `alpha`, `beta` (including the restricted-term row), short-run matrices, residual covariance | 2e-14 |
| statsmodels `coint` | statistic, p-value, critical values; trends `c`/`ct`/`ctt`/`n`; one or two regressors; AIC, BIC and fixed lag | 7.7e-12 |
| MacKinnon (2010) tables | asymptotic 1/5/10 % values, `N = 1, 2, 3`, constant | equal after rounding to two decimals |
| MHM (1999) Table 2, case `"n"` | 5 % trace values for `n - r = 1..4`: 4.13, 12.32, 24.28, 40.17 | below 0.006 (table rounded) |
| Osterwald-Lenum (1992) Tables 1* and 2* | 5 % trace values, cases `"rc"` and `"rt"` | exact |

Two known differences: with `det_order=1` statsmodels' `coint_johansen` differs by about 0.1 in the statistic from its own `VECM` and from case `"ut"` here, so that case is tested against the `VECM` log-likelihood; and the Osterwald-Lenum values are slightly low against MHM (5 % trace 34.91 against 35.19 at `n - r = 3`).

## State space and dynamic hedge (`stats.kalman`)

The model is `x_1 ~ N(m0, P0)`, `y_t = H_t x_t + v_t`, `x_(t+1) = F x_t + w_t` with `v ~ N(0, R)`, `w ~ N(0, Q)`; `H_t` may vary with `t`.

- `kalman_filter(model, y)` (causal): predicted and filtered moments, innovations and their covariances, the exact log-likelihood; Joseph-form covariance update.
- `kalman_smoother(model, y)` (**look-ahead**): Rauch–Tung–Striebel with lag-one covariances `Cov(x_(t+1), x_t | y_1..T)`.
- `em_state_space(model, y)` (**look-ahead**): Shumway–Stoffer EM for `Q`, `R`, `m0` (optionally `P0`) with `F` and `H` fixed; the log-likelihood path is non-decreasing.
- `dynamic_hedge(y, x)`: `y_t = alpha_t + beta_t x_t + e_t` with random-walk coefficients. The causal and look-ahead fields are listed in the table above.

```python
import random

from vietquant.stats.kalman import StateSpaceModel, em_state_space, kalman_filter, kalman_smoother

rng = random.Random(5)
level, y = 0.0, []
for _ in range(200):
    level += rng.gauss(0, 0.3)
    y.append(level + rng.gauss(0, 1.0))
model = StateSpaceModel([[1.0]], [[1.0]], [[0.5]], [[0.5]], [0.0], [[10.0]])  # local level
f = kalman_filter(model, y)
s = kalman_smoother(model, y)
print(round(f.loglik, 3), round(f.filtered_mean[-1][0], 4), round(s.smoothed_mean[-1][0], 4))
print(round(f.filtered_mean[100][0], 4), round(s.smoothed_mean[100][0], 4))
em = em_state_space(model, y, max_iter=200)
print(round(em.model.state_cov[0][0], 3), round(em.model.obs_cov[0][0], 3), em.converged, em.iterations, round(em.loglik_path[-1], 3))
```

```text
-348.641 -0.3728 -0.3728
1.1596 0.827
0.059 1.176 True 122 -323.267
```

The filtered and smoothed means coincide at the last date and differ in the middle of the sample, where the smoother also uses later observations. EM recovers a state variance of 0.059 and an observation variance of 1.18 against true values 0.09 and 1.0 from one 200-point sample.

Dynamic hedge on the cointegrated pair from the previous section:

```python
import random

rng = random.Random(42)
n = 250
x1, x3, e = [0.0], [0.0], [0.0]
for _ in range(n - 1):
    x1.append(x1[-1] + rng.gauss(0, 1))
    x3.append(x3[-1] + rng.gauss(0, 1))
    e.append(0.6 * e[-1] + rng.gauss(0, 0.5))
x2 = [0.5 * a + b + 3 for a, b in zip(x1, e)]  # cointegrated with x1; x3 is independent

from vietquant.stats import dynamic_hedge

h = dynamic_hedge(x2, x1, state_var=[1e-5, 1e-5], obs_var=0.25, prior_state=[0.0, 0.0], prior_var=100.0)
print(round(h.filtered_beta[-1], 4), round(h.smoothed_beta[-1], 4))      # equal at the last date
print([round(z, 3) for z in h.zscore[-3:]])                             # causal
print(round(h.filtered_beta[100], 4), round(h.smoothed_beta[100], 4))   # differ: smoother looks ahead
em = dynamic_hedge(x2, x1, prior_var=100.0)                             # variances by EM: look-ahead
print([f"{v:.2e}" for v in em.state_var], f"{em.obs_var:.3f}", em.em_iterations)
```

```text
0.5228 0.5228
[-0.528, 1.351, 1.466]
0.5039 0.5149
['1.14e-06', '4.21e-05'] 0.378 50
```

`filtered_beta` at index 100 uses 101 observations, `smoothed_beta` all 250. With `state_var` and `obs_var` given the run is causal; with the variances left to EM it is not.

Pitfalls:

- The prior covariance must dominate the squared scale of the states: `prior_var=100` suits a `beta` of order one with `x` of order one. For prices in the thousands use log prices or rescale. Priors above about 1e9 lose precision.
- With `state_var = 0` the filter is recursive least squares and the smoother is batch OLS.
- A fast-moving beta absorbs the spread: the z-score then stays small whatever the mispricing. Fix `state_var` from economics (a daily beta drift of a few basis points) or choose it by out-of-sample likelihood, not by in-sample EM, when the z-score is a trading signal.
- EM converges slowly when the likelihood is flat in `Q`; check `converged`.

The `PairsTrading-v0` environment in [rl.md](rl.md#pairs-trading) uses its own causal Kalman filter (`rl/pairs.py`, `kalman_hedge`) and Bertram bands, and reads the same causal conventions as above.

### Validation

| Check | Case | Largest difference |
|---|---|---|
| statsmodels `MLEModel.smooth` | log-likelihood, filtered, predicted and smoothed means and covariances; time-varying `H`, T = 60 | 1.1e-14 |
| pykalman `em` | `Q` and `R` after 1, 2, 5, 20 and 60 iterations | 6.3e-16 |
| dense Gaussian solve (pure Python) | smoother means and covariances, lag-one covariance, log-likelihood; `F` not the identity, time-varying `H`, two-dimensional observations | 1e-10 |

## Mean reversion and optimal levels (`stats.meanreversion`)

The spread is `dX = kappa (theta - X) dt + sigma dW`. `fit_ou_mle(x, dt)` maximises the exact transition likelihood conditional on `x[0]` (closed form) and returns `kappa`, `theta`, `sigma`, the half-life `ln 2 / kappa`, `stationary_std`, delta-method standard errors, the covariance of `(kappa, theta, sigma)` and the log-likelihood. It raises when the sample AR(1) coefficient is not in `(0, 1)`. The sums are centred before they are formed, so the fit is accurate under large level shifts (a spread sitting near 1e8 gives the same `kappa` and `sigma`).

**Bertram (2010).** Buy at `a`, sell at `m`, pay a round-trip `cost` in spread units. The expected cycle time is `(pi/kappa) [erfi((m - theta) sqrt(kappa)/sigma) - erfi((a - theta) sqrt(kappa)/sigma)]` and the return rate is `(m - a - cost) / E[T]`. `bertram_optimal_return` solves the first-order condition for thresholds symmetric around `theta` (`cost > 0`); `bertram_optimal_sharpe` maximises the Sharpe ratio of the renewal-reward profit and needs a positive `risk_free_rate` (spread units per unit time). Lower-level functions: `bertram_expected_cycle_time`, `bertram_cycle_time_variance`, `bertram_return_rate`, `bertram_sharpe_ratio`.

**Leung and Li (2015).** `leung_li_thresholds(kappa, theta, sigma, rate, cost, entry_cost=..., stop_loss=...)` returns the optimal exit `b*` and entry `d*` (enter when `X <= d*`) and, with a stop-loss `L`, the take-profit `b_L` and the entry *interval* `[a_L, d_L]`. `rate` is a discount rate per unit time. The levels solve value-matching and smooth-pasting conditions for Laplace-transform functions `F` and `G` (`leung_li_f`, `leung_li_g`, evaluated by adaptive quadrature). One threshold takes milliseconds, the stop-loss entry interval about 0.2 s. It raises when waiting has no value (`L >= (kappa theta + rate cost) / (kappa + rate)`). When no entry above the stop-loss is profitable, `leung_li_thresholds` returns `stop_entry_low` and `stop_entry_high` as `None` (with `stop_exit` still set); the lower-level `leung_li_stop_loss_entry_interval` raises `NoProfitableEntryError`, a `ValueError` subclass.

```python
import math
import random

from vietquant.stats.meanreversion import (
    bertram_optimal_return,
    bertram_optimal_sharpe,
    fit_ou_mle,
    leung_li_thresholds,
)

rng = random.Random(11)
kappa, theta, sigma, dt = 12.0, 0.0, 0.8, 1 / 252
phi = math.exp(-kappa * dt)
sd = sigma * math.sqrt((1 - phi**2) / (2 * kappa))
x = [0.0]
for _ in range(749):
    x.append(theta + phi * (x[-1] - theta) + rng.gauss(0, sd))

fit = fit_ou_mle(x, dt)
print(f"kappa={fit.kappa:.2f}+-{fit.se_kappa:.2f} theta={fit.theta:.3f}+-{fit.se_theta:.3f} "
      f"sigma={fit.sigma:.3f}+-{fit.se_sigma:.3f} half-life={fit.half_life * 252:.1f} days")
b = bertram_optimal_return(fit.kappa, fit.sigma, fit.theta, cost=0.05)
print(f"buy {b.entry:.3f} sell {b.exit:.3f} cycle {b.cycle_time * 252:.1f} days rate {b.return_rate:.3f}/yr")
bs = bertram_optimal_sharpe(fit.kappa, fit.sigma, fit.theta, cost=0.05, risk_free_rate=0.05)
print(f"buy {bs.entry:.3f} sell {bs.exit:.3f} sharpe {bs.sharpe:.3f}")
ll = leung_li_thresholds(fit.kappa, fit.theta, fit.sigma, 0.1, 0.01)
print(f"exit {ll.exit:.3f} entry {ll.entry:.3f}")
L = fit.theta - 1.5 * fit.stationary_std
ls = leung_li_thresholds(fit.kappa, fit.theta, fit.sigma, 0.1, 0.01, stop_loss=L)
print(f"stop {ls.stop_loss:.3f}: exit {ls.stop_exit:.3f} entry [{ls.stop_entry_low:.3f}, {ls.stop_entry_high:.3f}]")
```

```text
kappa=10.87+-2.84 theta=0.002+-0.043 sigma=0.806+-0.021 half-life=16.1 days
buy -0.134 sell 0.138 cycle 102.1 days rate 0.549/yr
buy -0.064 sell 0.068 sharpe 2.406
exit 0.432 entry -0.384
stop -0.257: exit 0.143 entry [-0.139, -0.138]
```

The OU data are simulated with `kappa = 12`, `sigma = 0.8`; the fit recovers them within about one standard error. The standard errors are large: `kappa` is biased upwards and noisy in short samples, so thresholds need a sensitivity analysis. With the stop-loss the entry region collapses to a sliver of width 0.001: entering just above `L` is likely to be stopped out, and with costs close to the available spread move no entry exists.

**Avellaneda and Lee (2010) s-scores.** `factor_residual_sscores(returns, factor_returns, window=60)` regresses the asset on factor returns (ETF or principal components) over each trailing window, cumulates the residuals into `X`, fits `X_(k+1) = a + b X_k + zeta` and returns `s = (X - m) / sigma_eq` with `kappa = -ln(b) * 252`. Fits with `kappa < 252/30 = 8.4` are dropped, as in the paper (mean-reversion time under 30 trading days); `kappa_min=0.0` below disables that filter, and `drift_adjust=True` applies the paper's modified score. `sscore_positions(scores)` uses the paper's rules: buy to open at `s < -1.25`, sell to open at `s > +1.25`, close shorts at `s < 0.75`, close longs at `s > -0.50`. The position at `t` depends on scores up to `t`, so trade the next bar.

```python
import random

from vietquant.stats import sscore_positions
from vietquant.stats.meanreversion import factor_residual_sscores

rng = random.Random(2)
factor = [rng.gauss(0, 0.01) for _ in range(300)]
resid, x = [], 0.0                       # residual whose cumulative sum is an AR(1)
for _ in range(300):
    x_new = 0.85 * x + rng.gauss(0, 0.01)
    resid.append(x_new - x)
    x = x_new
returns = [1.1 * f + r for f, r in zip(factor, resid)]
scores = factor_residual_sscores(returns, [factor], window=60, kappa_min=0.0)
pos = sscore_positions(scores)
print(sum(p != 0 for p in pos), "bars in a position of", len(pos))
i = next(k for k, p in enumerate(pos) if p != 0)
print([round(s, 2) for s in scores[i - 1 : i + 5]], pos[i - 1 : i + 5])
```

```text
43 bars in a position of 300
[-0.54, -1.32, -1.15, -0.52, -0.45, -0.41] [0, 1, 1, 1, 0, 0]
```

Pitfalls:

- Costs are in spread units: a VN30F tick is 0.1 index point, 10,000 VND per contract at a multiplier of 100,000 VND per point.
- The OU model has no jumps and no trend. Limit-hit days, ex-dividend dates and rights issues break it; clean the spread first.
- Thresholds from parameters fitted on the whole history must be refitted on a rolling or expanding window before they are used in a backtest.

### Validation

| Check | Case | Result |
|---|---|---|
| scipy nested quadrature of the first-passage moment equations | `E[T]`, `Var[T]` for four threshold pairs | relative 1e-11 (mean), 1e-9 (variance) |
| Bertram eq. 13 solved with `brentq` and `erfi` | return-optimal entry, `kappa=2, sigma=0.5, theta=0.1, cost=0.05` | −0.07265374181233257 against −0.07265374181233253 |
| scipy `minimize_scalar` | Sharpe-optimal threshold distance | 8e-12 |
| closed form `sqrt(2 pi) e^(w^2/2) Phi(w)` | Laplace function `F` at `rate = kappa` | below 1e-15 |
| scipy Nelder–Mead and numpy Hessian | OU MLE parameters; standard errors | 2e-8; 3.5e-7 relative |
| independent finite-difference free-boundary solver | `b*`, `d*`, `b_L`, `[a_L, d_L]` | within two grid steps |
| Monte Carlo, 4 standard errors | `E[exp(-rτ)]` for `F` and `G`, round-trip value, Bertram cycle mean and variance | within the bounds |
| Avellaneda–Lee (2010) | s-score thresholds | defaults 1.25, 1.25, 0.75, 0.50 |

**Leung–Li caveat.** The paper's Figure 7 values (`b_L = 0.5570`, `d_L = 0.4978` for `theta = 0.5388`, `mu = 16.6677`, `sigma = 0.1599`, `r = 0.05`, `c = 0.05`) are **not reproduced**. This implementation gives `b_L = 0.5673`, and at `c = 0.05` with the stop-loss on it finds no profitable entry. `b_L` is near 0.557 only around `r = 0.2`, so the printed parameters probably differ from the ones stated. The stop-loss solver was therefore checked by other means: the independent finite-difference free-boundary solver, the Monte Carlo of the strategy, and the value-matching and smooth-pasting conditions themselves (rows above). Treat the stop-loss levels as verified against those, not against the paper's figure.

## Copulas (`stats.copulas`)

A copula `C(u, v)` is the joint distribution of two uniforms; with it the dependence is modelled apart from the marginals (Sklar 1959). It answers whether two assets fall together (lower-tail dependence) when correlation says little, and gives conditional-probability signals for pairs trading. Families: Gaussian, Student-t, Clayton, Gumbel, Frank, Joe, and the 90/180/270 degree rotations of Clayton, Gumbel and Joe (180 is the survival copula). Rotations 90 and 270 follow the VineCopula convention and carry negative dependence while `theta` stays positive; Frank's `theta` may be negative.

| Family | Parameter | Kendall tau | Tail dependence |
|---|---|---|---|
| Clayton | `theta > 0` | `theta / (theta + 2)` | lower `2^(-1/theta)` |
| Gumbel | `theta >= 1` | `1 - 1/theta` | upper `2 - 2^(1/theta)` |
| Frank | `theta != 0` | `1 - 4 (1 - D1(theta)) / theta` (`D1` Debye) | none |
| Joe | `theta >= 1` | `1 + 2 (psi(2) - psi(2/theta + 1)) / (2 - theta)` | upper `2 - 2^(1/theta)` |
| Gaussian | `rho` | `2 asin(rho) / pi` | none |
| Student-t | `rho, nu` | `2 asin(rho) / pi` | both tails, `2 t_(nu+1)(-sqrt((nu + 1)(1 - rho)/(1 + rho)))` |

The h-function `h(u | v) = dC/dv = P(U <= u | V = v)` is `Copula.cond_cdf(u, v, given)`; `cond_ppf` inverts it. `Copula` also has `cdf`, `pdf`, `logpdf`, `loglik`, `sample(n, seed)`, `kendall_tau`, `spearman_rho`, `tail_dependence` and `aic`. `EllipticalCopula` handles Gaussian and t in `d` dimensions (`fit_gaussian_copula`, `fit_t_copula`). Bivariate normal and t distribution functions are `bvn_cdf` (Genz 2004, absolute accuracy about 1e-15) and `bvt_cdf` (about 1e-9); for `d >= 3` `mvn_cdf` and `mvt_cdf` return `(estimate, 3-sigma error)` from a randomised lattice.

Fitting is canonical maximum likelihood on pseudo-observations `rank / (n + 1)` (Genest, Ghoudi and Rivest 1995): `fit_copula(u, v, family, rotation)`, with `select_copula` ranking candidates by AIC or BIC.

```python
import random

from vietquant.stats import Copula, copula_pairs_signals, mispricing_index, pseudo_observations, select_copula

true = Copula("gumbel", 2.0, rotation=180)           # survival Gumbel: lower-tail dependence
u, v = true.sample(500, seed=11)
pu, pv = pseudo_observations(u), pseudo_observations(v)
fits = select_copula(pu, pv, [("gaussian", 0), ("t", 0), ("frank", 0), ("clayton", 0),
                              ("clayton", 180), ("gumbel", 0), ("gumbel", 180)])
for f in fits[:4]:
    print(f.copula.family, f.copula.rotation, round(f.copula.theta, 3), f.copula.nu, round(f.aic, 1))
best = fits[0].copula
print(round(best.kendall_tau(), 4), best.tail_dependence())
print(round(best.cond_cdf(0.1, 0.1, 2), 4))   # P(U1 <= 0.1 | U2 = 0.1)
mi12, mi21 = mispricing_index(best, [0.05, 0.5], [0.9, 0.5])
print([round(m, 3) for m in mi12], [round(m, 3) for m in mi21])

rng = random.Random(3)
r1 = [rng.gauss(0, 0.01) for _ in range(400)]
r2 = [0.8 * a + rng.gauss(0, 0.006) for a in r1]
sig = copula_pairs_signals(r1, r2, 250)
c = sig.fit.copula
print(c.family, c.rotation, round(c.theta, 3), len(sig.position), sum(p != 0 for p in sig.position))
```

```text
gumbel 180 2.076 None -398.0
clayton 0 1.807 None -381.0
t 0 0.719 5.289521 -368.1
gaussian 0 0.717 None -351.5
0.5182 (0.603544328933042, 0.0)
0.3303
[-0.499, -0.03] [0.498, -0.03]
gaussian 0 0.838 150 25
```

Selection picks the generating family (survival Gumbel) and ranks the Gaussian copula, which has no tail dependence, last. The two mispricing values say asset 1 is very cheap given asset 2 (`MI_1|2 = -0.499`) and asset 2 rich given asset 1 (`MI_2|1 = 0.498`) at the first pair of probabilities.

**Copula pairs trading.** `mispricing_index(copula, u, v)` returns `MI_1|2 = P(U1 <= u | U2 = v) - 0.5` and `MI_2|1` (Liew and Wu 2013). `copula_pairs_signals(r1, r2, formation)` fits the best copula on the first `formation` bars with empirical marginals, then maps each later return through the *formation* empirical CDF (no look-ahead). It goes long 1 / short 2 when `MI_1|2 <= -entry` and `MI_2|1 >= entry` (default `entry = 0.45`, conditional probabilities 5 % and 95 %), the mirror image for the opposite sign, and exits when both indices cross `exit_level` (Xie et al. 2016 style). `position[t]` is the position to hold after the close of bar `t`. `cumulative_mispricing_index` is the running sum with reset on sign change. The pair in the snippet is simulated, so the number of bars in a position says nothing about real profitability.

Pitfalls:

- Pseudo-observations are rank based and use the whole sample: fit and evaluate on separate windows. `copula_pairs_signals` does.
- `CopulaFit.se` ignores the estimation of the margins and understates the uncertainty.
- Rotations 90/270 need negative sample tau; `select_copula` fits them anyway and they score badly if the sign is wrong. `tail_dependence()` returns `(0, 0)` for them because their dependence sits in the anti-diagonal corners.
- The `nu` of the t copula is searched on `[2.5, 100]`; above about 30 it is practically Gaussian. `bvt_cdf` is validated for `nu >= 1`; for `nu >= 1e7` it returns the normal cdf (the difference is below 1e-7) and `nu = inf` is treated as Gaussian. The t copula needs a finite `nu`; `Copula("t", rho, inf)` raises, so use the Gaussian family. Clayton `cond_ppf` and sampling work in logs and stay finite for large `theta` (seeded Clayton draws with `theta > 20` use the log sampler). The t copula's `spearman_rho` is a quadrature with absolute error about 1e-3 (others about 1e-6).
- `mvn_cdf` and `mvt_cdf` for `d >= 3` are Monte Carlo; `fit_gaussian_copula` is the normal-scores correlation, close to but not exactly the ML estimate; `fit_t_copula` uses Kendall-tau inversion for the correlation matrix and ML only for `nu`.

### Validation

pyvinecopulib 1.0.1 is the copula reference. R `copula` could not be built in the reference environment and `copulae` 0.7.9 crashed under the installed NumPy 2, so neither is used.

| Check | Case | Largest difference |
|---|---|---|
| pyvinecopulib | pdf, cdf, h-functions for an 18-copula grid (all families and rotations) at six points | pdf relative 1.1e-14; cdf 1e-16 (Gaussian t(−0.3, 7.5) 9.9e-6, likely the library's own t cdf); h 4e-15 |
| pyvinecopulib | `cond_ppf` against `hinv1`/`hinv2` | 3e-11 |
| pyvinecopulib | Kendall tau, all 18 | 7.8e-12 (Joe) |
| pyvinecopulib | canonical ML fits, n = 500, 7 cases | parameters, `nu` and log-likelihood equal to four decimals; AIC identical |
| scipy | `bvn_cdf`, 60 points with `|rho|` up to 0.999 | 1.1e-16 |
| scipy | `bvt_cdf`, `nu = 1..50` | 5.4e-7 (scipy's own quasi-Monte Carlo error) |
| scipy | `mvn_cdf`, `mvt_cdf` in four dimensions | within the reported 3-sigma error (1.3e-5) |
| closed form | `Phi2(0, 0; rho) = 1/4 + asin(rho) / (2 pi)`, eight values; Clayton and Gumbel tau; Joe tau(2) = 2 − pi²/6 | 1e-13 or exact |
| Demarta–McNeil formula | t-copula tail dependence, `rho = 0.5, nu = 4` = 0.25317 | 1e-5 |
| numerical integration | t Spearman rho; pdf grid against the double integral of `C` | 4e-7 |

The fit tests compare against pyvinecopulib fits of samples drawn by VietQuant's own seeded sampler, so a change in CPython's `random` stream would break them.

## Extreme value theory (`stats.evt`)

Losses are positive numbers for bad outcomes (pass `-returns`). `xi > 0` is a heavy tail with tail index `1/xi`.

**Peaks over threshold.** Excesses `y = x - u` over a high threshold follow a generalised Pareto distribution `G(y) = 1 - (1 + xi y / beta)^(-1/xi)` (Pickands 1975; Balkema and de Haan 1974). `fit_gpd` maximises the likelihood through Grimshaw's (1993) one-dimensional profile, searched on a grid plus golden section (including the exponential limit) and restricted to `xi > -1`; `converged=False` flags a solution on that boundary. `method="pwm"` (Hosking and Wallis 1987) and `"mom"` are available. Standard errors come from the expected information (Smith 1987; valid for `xi > -1/2`, NaN otherwise) or `se="observed"` (numerical Hessian). `fit_pot(losses, threshold=... | quantile=... | n_exceed=...)` wraps the threshold choice and the counts.

With `N_u` exceedances out of `n` (McNeil and Frey 2000):

```text
VaR_p = u + beta/xi * ( (n (1 - p) / N_u)^(-xi) - 1 )
ES_p  = VaR_p / (1 - xi) + (beta - xi u) / (1 - xi)        (xi < 1)
x_m   = u + beta/xi * ( (m N_u / n)^xi - 1 )               (m-observation return level)
```

Also: `hill_estimator` and `hill_plot` (`xi = mean log x_(i) - log x_(k+1)`, standard error `xi / sqrt(k)`); `fit_gev` (never returns `xi <= -1`; `GEVFit.converged` is `False` when the maximum sits on that boundary), `block_maxima` and `gev_return_level` (delta-method standard error); `mean_excess` (for a GPD it is linear in `u` with slope `xi / (1 - xi)`); `threshold_stability` (`xi` and `beta - xi u` across thresholds); and `conditional_evt`, the two-step GARCH(1,1)-filtered model `VaR_p = -mu + sigma_(n+1) VaR_p(Z)` with `Z` the standardised residuals.

```python
import random

from vietquant.stats import block_maxima, conditional_evt, fit_gev, fit_pot, gev_return_level, hill_estimator, pot_es, pot_var
from vietquant.stats.evt import pot_var_ci, threshold_stability

rng = random.Random(8)

def student3() -> float:                      # unit-variance Student-t with 3 d.o.f.
    z = rng.gauss(0, 1)
    chi = sum(rng.gauss(0, 1) ** 2 for _ in range(3))
    return z / (chi / 3) ** 0.5 / 3**0.5

returns = [0.01 * student3() for _ in range(2500)]
losses = [-r for r in returns]                # losses are positive for bad outcomes
pot = fit_pot(losses, quantile=0.95)
g = pot.gpd
print(f"u={pot.threshold:.5f} N_u={pot.n_exceed} xi={g.xi:.3f} ({g.se_xi:.3f}) beta={g.beta:.5f}")
var, lo, hi = pot_var_ci(pot, 0.99)
print(f"VaR99={pot_var(pot, .99):.5f} ES99={pot_es(pot, .99):.5f} CI=[{lo:.5f}, {hi:.5f}]")
print(f"Hill k=100: {hill_estimator(losses, 100).xi:.3f}")
ts = threshold_stability(losses, n_points=5)
print([(round(p.threshold, 4), p.n_exceed, round(p.xi, 3)) for p in ts])

gev = fit_gev(block_maxima(losses, 50))       # 50 blocks of 50 bars
level, se = gev_return_level(gev, 20)
print(f"GEV xi={gev.xi:.3f} ({gev.se[2]:.3f}); 20-block level {level:.4f} ({se:.4f})")

ce = conditional_evt(returns, 0.99, quantile=0.9)
print(f"conditional: xi={ce.pot.gpd.xi:.3f} sigma_next={ce.sigma_next:.5f} VaR99={ce.var:.5f} ES99={ce.es:.5f}")
```

```text
u=0.01371 N_u=125 xi=0.065 (0.095) beta=0.00772
VaR99=0.02681 ES99=0.03597 CI=[0.02395, 0.02967]
Hill k=100: 0.395
[(-0.0002, 1250, 0.033), (0.0019, 942, 0.099), (0.0044, 635, 0.185), (0.0078, 328, 0.147), (0.0288, 20, 0.11)]
GEV xi=0.098 (0.125); 20-block level 0.0489 (0.0057)
conditional: xi=0.186 sigma_next=0.00981 VaR99=0.02615 ES99=0.03710
```

The simulated returns are Student-t with three degrees of freedom, so the true `xi` is 1/3. With 125 exceedances the POT estimate is 0.065 ± 0.095, a long way below it: that is the threshold and sample-size sensitivity described below, not a bug. The Hill estimator at `k = 100` is 0.395; the GEV fit on 50 blocks has a standard error of 0.125. The conditional model, which standardises by GARCH volatility first, gives `xi = 0.186` for the innovations.

Pitfalls:

- Threshold choice dominates the answer. Read `mean_excess` and `threshold_stability` before trusting `fit_pot(quantile=0.9)`. Fewer than about 50 exceedances makes `xi` very noisy.
- The Wald interval in `pot_var_ci` is symmetric and optimistic for `p` near 1 and heavy tails.
- `xi >= 1` has no finite ES (`pot_es` raises); for `xi <= -1/2` the expected-information standard errors are NaN.
- Daily returns cluster, so raw POT on returns violates independence. `conditional_evt` declusters through the GARCH filter; its `var_path` uses whole-sample parameters (an in-sample diagnostic, not a backtest).
- The Hill estimator needs a Pareto-type tail and positive data; the plot is biased upwards away from the extreme `k` for log-normal-like tails.

### Validation

The oracles are two seeded synthetic samples built inside `tests/test_stats_evt.py` (repository fixtures are synthetic): `syn_losses()`, 109 GPD(`xi = 0.5`, `beta = 7`) excesses over `u = 10` plus 1891 losses below it (n = 2000), and `syn_maxima()`, 65 GEV(3.87, 0.2, −0.05) block maxima. The exact sample values were fitted with R evir 1.7-4, evd 2.3.7.1, ismev 1.43 and scipy 1.16, and each reference value in the test names its library and call. The fitted parameters differ from the generating ones because they are estimates from one sample.

| Check | Reference | Expected | VietQuant |
|---|---|---|---|
| GPD `xi`, `beta` | R `optim` Nelder–Mead, `reltol` 1e-15 | 0.4280038460, 6.7006639729 | 0.4280038211, 6.7006642858 |
| GPD log-likelihood | same | −362.9929434 | −362.9929434 |
| GPD observed standard errors | evd `fpot(..., std.err=TRUE)` | 0.15729770, 1.20308197 | 0.1573012, 1.2030888 |
| GPD `xi`, `beta` | scipy `genpareto.fit(floc=0)` | 0.42800787, 6.70064849 | 0.42800382, 6.70066429 |
| GPD `xi` | evir `gpd(losses, 10, "ml")` | 0.4276779 | 0.4280038 |
| VaR99, ES99 | evir `riskmeasures` | 26.6896518, 50.8706812 | 26.6926, 50.8976 |
| VaR99.9, ES99.9 | evir `riskmeasures` | 80.9620104, 145.699024 | 81.0115, 145.8614 |
| GEV `mu`, `sigma`, `xi` | ismev `gev.fit` | 3.84749389, 0.19092650, 0.08909083 | 3.84749399, 0.19092593, 0.08909890 |
| GEV log-likelihood | ismev | 1.5609366 | 1.5609366 |
| GEV standard errors | ismev | 0.02707439, 0.02049389, 0.10428778 | 0.02707441, 0.02049685, 0.10429057 |
| GEV 10- and 100-block return levels | ismev | 4.3232473, 4.9330867 | 4.3232505, 4.9331051 |
| GEV `xi` | scipy `genextreme.fit` | 0.08906994 | 0.08909890 |
| PWM and moments on 1..10 | hand computation | `xi = -1, beta = 11`; `xi = -1.15, beta = 11.825` | equal to 1e-12 |
| Hill on 1, 2, 4, 8, 16 with `k = 2` | hand computation | 1.5 ln 2 | equal to 1e-14 |

The VaR and ES gaps to evir come from evir's looser optimiser; the maximum-likelihood fit matches the tight R optimisation, and the tests pin evir's numbers with a relative tolerance of 1e-3 (99 %) and 2e-3 (99.9 %). The GEV return-level standard error is only checked to be positive and increasing, since ismev gives none here.

Outside the repository the implementer also reproduced the published Danish fire losses (VaR99 27.29 and ES99 58.24 against evir 27.3 and 58.2) and the Port Pirie sea levels (100-year level 4.688 against Coles 4.69); that real data is not shipped.

## Path signatures (`features.signature`)

The signature of a path is the collection of its iterated integrals `S^(i1..ik) = ∫_(t1<...<tk) dX^i1 ... dX^ik`. A series read as a piecewise-linear path has its signature computed exactly by Chen's identity (`S = exp(D1) ⊗ exp(D2) ⊗ ...`). Level 1 is the increment, the antisymmetric part of level 2 is the Lévy area, signatures are invariant to reparametrisation in time and to translation, and products of coefficients are sums over shuffles. Transforms, applied in this order: `basepoint` (recover the level), `lead_lag` (quadratic variation becomes Lévy area), `time_aug` (break the reparametrisation invariance and make the map injective).

```python
import random

from vietquant.features.signature import (
    levy_area,
    log_signature,
    signature,
    signature_feature_names,
    signature_features,
)

close = [100, 101.5, 100.8, 102.2, 103.0]
path = [[c / close[0] - 1.0] for c in close]
s = signature(path, 3, time_aug=True)
print(len(s.flat()), [round(v, 5) for v in s.flat()[:6]])
print(round(levy_area(signature(path, 2, lead_lag=True)), 6),
      round(0.5 * sum((b[0] - a[0]) ** 2 for a, b in zip(path, path[1:])), 6))
print(len(log_signature(path, 3, time_aug=True)))

rng = random.Random(1)
level = [0.0]
for _ in range(60):
    level.append(level[-1] + rng.gauss(0, 0.01))
windows = [[[v] for v in level[i : i + 11]] for i in range(len(level) - 10)]   # window i ends at bar i + 10
X = signature_features(windows, 2, time_aug=True)
names = signature_feature_names(2, 2, labels=["x", "t"])
print(len(X), len(X[0]), names)
```

```text
14 [0.03, 1.0, 0.00045, 0.015, 0.015, 0.5]
0.000267 0.000267
5
51 6 ['S(x)', 'S(t)', 'S(x,x)', 'S(x,t)', 'S(t,x)', 'S(t,t)']
```

The first block shows a time-augmented depth-3 signature (dimension `2 + 4 + 8 = 14`; level 1 is the total move 0.03 and the elapsed time 1.0), the Lévy area of the lead-lag path equal to half the quadratic variation, and the compact log-signature size. The second builds one feature row per rolling window.

`signature_features(paths, depth, ...)` returns one row per window (levels `1..depth`, or `log=True` for the compact log-signature); `signature_feature_names` names the columns (with `time_aug` the path has one more coordinate, so pass its label too); `expected_signature` is the batch mean; `signature_dim` and `log_signature_dim` give the feature counts `d + d^2 + ... + d^depth` and the Witt count. Use rolling windows to keep features causal: each row depends only on its own window. In pure Python keep `depth <= 4` and `d <= 6`, and normalise levels, since level `k` scales like (move)^`k`.

Pitfall: the compact log-signature is the coefficient of `log S` on Lyndon words, a valid coordinate system for the Lie element but not the Hall-basis coordinates `iisignature` returns by default. The full tensor log (`compact=False`) matches `iisignature` exactly.

### Validation

| Check | Case | Largest difference |
|---|---|---|
| iisignature 0.24 | signature, `d = 1..4`, depths 3–4 | 6e-15 |
| iisignature 0.24 | full tensor log-signature, `d = 2, 3` | 7e-15 |
| esig 1.0.0 | `stream2sig`, `d = 2`, depth 4 | 9e-16 |
| identities in the tests | Chen, shuffle product, reparametrisation invariance, Lévy area of the unit square = 1, lead-lag area = half the quadratic variation | pass |

Not matched: iisignature's default compact log-signature (Hall-basis coordinates), as noted above.

## Vietnam notes

- **Short leg.** Cash short selling is restricted ([markets.md](markets.md) models short selling only as a scenario, never as law), so the short leg of a cointegrated or copula pair is in practice VN30F, or a covered-warrant or ETF proxy, not another stock. Single-stock s-score rules therefore map to long-only stocks plus a VN30F hedge.
- **VN30F spreads.** The VN30F contract has a multiplier of 100,000 VND per index point, a tick of 0.1 point and a ±7 % daily band, and expires on the third Thursday of the contract month ([markets.md](markets.md)). A calendar spread between two VN30F months is a natural cointegration candidate; remove the final-settlement window before testing a basis relationship, and roll positions before expiry. Trading costs are in index points: two ticks per side is 0.4 points per round trip.
- **Sessions.** HOSE trades 09:15–11:30 and 13:00–14:30 with the ATO and ATC auctions; treat the auctions and the lunch gap as breaks when sampling intraday data, and compute intraday pseudo-observations and volatility inside a session.
- **Covered warrants** trade against a conversion ratio; apply it before any level regression of a warrant on its underlying.
- **Price bands truncate tails.** HOSE moves are clipped at ±7 % (HNX ±10 %), so daily returns have atoms at the band edges. EVT on band-limited returns underestimates the tail: a GPD fitted to the extreme order statistics measures the band, not the market. Prefer five-minute returns inside the session, or treat limit-hit days as censored, and report how many days hit a limit. For copulas, ranks then have ties (average ranks are used) and two stocks locked at the floor on the same day show up as exaggerated lower-tail dependence; drop limit-hit days or use intraday returns. The same limit-hit days break the OU model of a spread.
- **Scale.** VN30F losses scale with the multiplier: a one-day 99 % VaR of 1 % at an index level of 1,600 is 16 points, 1.6 million VND per contract before margin.

## Related

- [rl.md](rl.md): the `PairsTrading-v0` environment, its causal Kalman hedge and its Bertram baseline.
- [model-validation.md](model-validation.md): purged cross-validation and structural-break tests, which belong in front of any strategy built from these estimators.
- [volatility-models.md](volatility-models.md), [high-frequency-econometrics.md](high-frequency-econometrics.md), [market-making-and-execution.md](market-making-and-execution.md), [numerics.md](numerics.md) and [quant-math.md](quant-math.md) cover the neighbouring modules.

## References

Engle and Granger, *Econometrica* 55(2), 1987; MacKinnon, *J. Business & Economic Statistics* 12(2), 1994, and Queen's Economics Department Working Paper 1227, 2010; Johansen, *Econometrica* 59(6), 1991; MacKinnon, Haug and Michelis, *J. Applied Econometrics* 14(5), 1999; Osterwald-Lenum, *Oxford Bulletin of Economics and Statistics* 54(3), 1992; Rauch, Tung and Striebel, *AIAA J.* 3(8), 1965; Shumway and Stoffer, *J. Time Series Analysis* 3(4), 1982; Bertram, *Physica A* 389(11), 2010; Leung and Li, *Int. J. Theoretical and Applied Finance* 18(3), 2015 (arXiv:1411.5062); Avellaneda and Lee, *Quantitative Finance* 10(7), 2010; Sklar (1959); Genest, Ghoudi and Rivest, *Biometrika* 82, 1995; Genz, *Statistics and Computing* 14, 2004; Demarta and McNeil, *Int. Statistical Review* 73, 2005; Liew and Wu, *J. Derivatives & Hedge Funds* 19, 2013; Xie, Liew, Wu and Zou, *J. Trading* 11(3), 2016; Pickands, 1975; Balkema and de Haan, 1974; Grimshaw, *Technometrics* 35, 1993; Hosking and Wallis, *Technometrics* 29, 1987; Smith, *Annals of Statistics* 15, 1987; Hill, *Annals of Statistics* 3, 1975; Coles, *An Introduction to Statistical Modeling of Extreme Values*, Springer, 2001; McNeil and Frey, *J. Empirical Finance* 7, 2000; Chen, *Annals of Mathematics*, 1957; Lyons, ICM 2014 (arXiv:1405.4537); Chevyrev and Kormilitzin (arXiv:1603.03788).
