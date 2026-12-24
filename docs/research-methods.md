# Research methods from the literature

Seven methods from peer-reviewed papers, implemented in the standard library (only the CNN-transformer allocator needs PyTorch, through the `[drl]` extra) and mapped to the module where they live. Each section states what the code reproduces, what it simplifies, and how to call it. The examples use synthetic data; none of the numbers here say anything about a real market. [Tutorial 18](tutorials/18-research-methods.md) walks through all of them; from the shell they run as `vietquant regime jump` and `vietquant methods …` ([CLI](cli.md)), and from R as `vq_jump_regimes()`, `vq_conformal_var()`, `vq_double_selection()` and friends ([R](r.md)).

| Method | Paper | Module |
|---|---|---|
| [Statistical jump models](#statistical-jump-models) | Aydınhan, Kolm, Mulvey and Shu, *Annals of Operations Research* (2024) | `vietquant.stats.JumpModel`, `vietquant.regimes.jump_regimes` |
| [Adaptive conformal inference](#adaptive-conformal-inference) | Gibbs and Candès, *NeurIPS* (2021) | `vietquant.stats`, `vietquant.ml.conformal_prediction_intervals` |
| [Forecast evaluation](#forecast-evaluation) | Gu, Kelly and Xiu, *Review of Financial Studies* (2020); Sirignano and Cont, *Quantitative Finance* (2019) | `vietquant.stats.oos_r2`, `diebold_mariano`, `vietquant.ml.compare_predictions` |
| [Testing new factors](#testing-new-factors) | Feng, Giglio and Xiu, *Journal of Finance* (2020) | `vietquant.portfolio.double_selection`, `vietquant.stats.lasso` |
| [Cost-aware learned portfolios](#cost-aware-learned-portfolios) | Jensen, Kelly, Malamud and Pedersen, *Review of Financial Studies* (2026) | `vietquant.portfolio.learn_portfolio` |
| [Statistical arbitrage on factor residuals](#statistical-arbitrage-on-factor-residuals) | Guijarro-Ordonez, Pelger and Zanotti, *Management Science* (2026); Avellaneda and Lee, *Quantitative Finance* (2010) | `vietquant.portfolio.statarb`, `vietquant/StatArb-v0`, `vietquant.rl.deep_statarb` |
| [Rough volatility](#rough-volatility) | Gatheral, Jaisson and Rosenbaum, *Quantitative Finance* (2018); Bayer, Friz and Gatheral, *Quantitative Finance* (2016) | `vietquant.synth.rough_bergomi_paths`, `roughness_exponent` |

## Statistical jump models

A jump model clusters feature vectors into regimes and charges a fixed penalty `λ` for every change of regime, so regimes persist without a parametric transition model. `JumpModel` fits the discrete model (`min Σ ½‖x_t − θ_{s_t}‖² + λ Σ 1{s_t ≠ s_{t−1}}`) and the continuous one of Aydınhan et al. (probability vectors on a simplex grid, penalty `λ/4 ‖s_t − s_{t−1}‖₁²`, optional mode loss as in the authors' `jumpmodels` package). Fitting alternates an exact dynamic-programming state assignment with a centroid update from several k-means++ starts.

`jump_regimes` builds the reference implementation's features from closes (EWM mean return, log EWM downside deviation and their ratio for each half-life), clips and standardises them on the training rows only, fits on `ts <= train_end` and labels every bar. States are ordered by volatility, so state 0 is the calmest.

```python
from datetime import UTC, datetime
import random

from vietquant.regimes import jump_regimes
from vietquant.synth import regime_switching_returns, to_market_data

rets, _ = regime_switching_returns(
    [0.0005, -0.001], [0.006, 0.025], [[0.99, 0.01], [0.03, 0.97]], 1500, 1, random.Random(3)
)
data = to_market_data(rets[0], ["SYN"], datetime(2015, 1, 1, tzinfo=UTC), kind="returns")
result = jump_regimes(
    data, "SYN", jump_penalty=20.0, kinds=("dd_log",), halflives=(3, 10),
    train_end=datetime(2018, 6, 1, tzinfo=UTC),
)
print(result.states.to_dict())     # per-state share, mean return, volatility, mean spell
print(result.table.head(3))
```

Look-ahead: `online=True` (the default) labels bar `t` from the forward dynamic-programming value at `t`, which uses features up to `t` only. `online=False` back-tracks the whole-sample optimal path and sets `look_ahead`. The default features mix drift and downside risk, which separates bull from bear markets; `kinds=("dd_log",)` clusters on volatility alone. `λ` is in units of the standardised squared distance, so it scales with the number of features. One E step costs `O(T C²)` in pure Python, where `C` is the number of candidate states; three states on a fine continuous grid over thousands of bars are slow.

## Adaptive conformal inference

Split conformal prediction turns past absolute errors into an interval that covers the next outcome with probability `1 − α` when errors are exchangeable. Markets drift, so that guarantee breaks. Adaptive conformal inference updates the working level after each outcome, `α_{t+1} = α_t + γ (α − err_t)`, and its long-run miss rate is within `(max(α₁, 1 − α₁) + γ) / (γ T)` of `α` for any sequence, with no model assumption. `gamma=0` is ordinary rolling split conformal.

```python
import random

from vietquant.stats import adaptive_conformal_intervals, adaptive_conformal_var

rng = random.Random(4)
pred = [rng.gauss(0, 1) for _ in range(1200)]
actual = [p + rng.gauss(0, 0.5 if t < 600 else 1.5) for t, p in enumerate(pred)]
aci = adaptive_conformal_intervals(pred, actual, alpha=0.1, gamma=0.02, window=200)
split = adaptive_conformal_intervals(pred, actual, alpha=0.1, gamma=0.0, window=1000)
print(round(aci.coverage, 3), round(split.coverage, 3))

returns = [rng.gauss(0, 0.01 if t < 1000 else 0.03) for t in range(2000)]
var = adaptive_conformal_var(returns, level=0.95, gamma=0.01)
print(round(var.exceed_rate, 3), round(var.kupiec_pvalue, 3))
```

`adaptive_conformal_var` is a one-sided version for Value-at-Risk (positive losses, as in `historical_var`), reported with Kupiec's proportion-of-failures test (`kupiec_test`). For walk-forward predictions, `vietquant.ml.conformal_prediction_intervals(predictions, label)` calibrates each timestamp on residuals of labels already realised, so an `h`-bar label enters the calibration set `h` bars later.

A label counts bars of its own symbol, so a halted symbol's label is realised more than `h` timestamps later. When the predictions table carries the label's end time (`label_end=` names the column; otherwise `label_end_<h>` is used), each residual enters at the first timestamp at or after that end, and never earlier than `h` timestamps after the row. Without that column, the function counts `h` timestamps of the table. That is exact only when every symbol has a prediction at each timestamp between its first and last. If one does not, because of a halt or a skipped prediction, the function reads a generic `label_end` column or raises `ValueError`. It also raises on such a table when a realised label has no end. Walk-forward predictions do not carry the end, so copy it from the panel:

```python
from vietquant.ml import conformal_prediction_intervals
from vietquant.tables import Table

# panel from compute_features, result from fit_predict_walk_forward(panel, ..., "fwd_ret_5", ...)
ends = dict(zip(zip(panel["symbol"], panel["ts"]), panel["label_end_5"]))
preds = result.predictions
keys = zip(preds["symbol"], preds["ts"])
with_end = Table({**preds.to_dict(), "label_end_5": [ends[k] for k in keys]})
conformal_prediction_intervals(with_end, "fwd_ret_5")
```

The guarantee is on the average miss rate; it says nothing about coverage conditional on a regime, and it does not make intervals narrow.

## Forecast evaluation

Gu, Kelly and Xiu measure out-of-sample `R²` against a forecast of **zero**, not the historical mean: for single stocks the historical mean is noisy enough that beating it is easy. They compare models with a Diebold–Mariano test on the cross-sectional average loss difference per period, which keeps correlated errors across stocks from overstating the evidence.

- `oos_r2(actuals, predictions, benchmark=None)`: `R²` against zero (or a given benchmark forecast).
- `diebold_mariano(actuals, a, b, horizon=h, loss="squared")`: the test with the Harvey–Leybourne–Newbold correction and a Student-t reference; `dm_test` takes a precomputed loss differential.
- `vietquant.ml.compare_predictions(pred_a, pred_b, label)`: both statistics for two walk-forward prediction tables, on their common rows.
- `fit_predict_walk_forward(..., pooled=False)` fits one model per symbol instead of one pooled model. Sirignano and Cont found a model pooled across stocks beats asset-specific ones; compare the two on your own panel with `compare_predictions`.

## Testing new factors

Feng, Giglio and Xiu ask whether a candidate factor's risk price stays non-zero once a large set of existing factors is controlled for. Selecting controls with one LASSO drops controls that correlate with the candidate but are weakly priced, which biases the estimate. Double selection keeps the union of the controls that explain average returns and those that explain the candidate's covariances, then runs OLS.

```python
from vietquant.portfolio import double_selection

# test_assets: T x N returns, candidates and controls: {name: T returns} or Tables
result = double_selection(test_assets, {"new": new_factor}, controls)   # FGX asymptotic SE
print(result.table.to_dict())   # risk_price, naive_risk_price, se, pvalue, selected controls
```

The LASSO penalties are cross-validated over test assets (`vietquant.stats.lasso_cv`), or fixed with `penalty_returns` and `penalty_factor`. Every `LassoFit` (from `lasso`, `lasso_path` and `lasso_cv`) has a `converged` flag: `False` means coordinate descent used all `max_iter` sweeps with the largest coefficient change still at or above `tol`. The solver works on standardised columns and a target divided by its standard deviation, so the stopping rule does not depend on the units of the returns: a target of order 1e-7, such as covariances of daily returns, is solved as accurately as one of order 1. The coefficients agree with scikit-learn 1.10.0 `Lasso` (same objective, standardised columns) to 1e-7 in `tests/test_stats_lasso.py`, also with the target scaled by 1e-7 and 1e7, and they select the same controls as scikit-learn 1.9.1 on strongly correlated columns with a target of order 1e-6. Standard errors follow the paper's Theorem 2 by default (`inference="asymptotic"`): a time-series LASSO of the candidate on the controls (penalty `penalty_series`, cross-validated over contiguous blocks of periods, because shuffled folds let serially dependent factors favour a small penalty) isolates the part `ẑ_t` the controls do not span, and a Newey–West window of `lags` periods (default `⌊4 (T/100)^{2/9}⌋`) handles autocorrelation; intervals and p-values are normal. `inference="bootstrap"` swaps in a moving-block bootstrap over periods (`n_boot`, `block`) that reruns both selections with the penalties fixed; on the synthetic zoo in the test suite the two standard errors agree within a few percent. `naive_risk_price` (no controls) is reported for contrast. No factor data ships with VietQuant; bring your own test-asset and factor returns.

## Cost-aware learned portfolios

Jensen, Kelly, Malamud and Pedersen learn portfolio weights directly from signals by maximising utility *after* trading costs, instead of forecasting returns and then optimising. A signal that predicts returns but needs heavy turnover then gets less weight. `learn_portfolio` implements a linear, closed-form version: signals are ranked cross-sectionally, the investor moves a fraction `τ` of the way towards the aim portfolio `S_t β` each period, and `β` maximises mean `r − (γ/2) r² − (κ/2)‖Δw‖²` on the training periods. `τ` and a ridge penalty are chosen on a validation tail of the training window.

```python
from vietquant.portfolio import learn_portfolio

fit = learn_portfolio(panel, ["momentum", "reversal"], "fwd_ret_1", train_end=cutoff, cost=0.02)
print(fit.beta, fit.speed)
print(fit.summary["test"], fit.summary["cost_blind_test"])
```

The result holds causal weights per period, a performance table with gross and net returns, costs and turnover, the same learner without costs (`κ = 0`, `τ = 1`) evaluated with costs as a benchmark, and an economic feature importance (test-utility loss when a signal is dropped and the policy refitted).

- `random_features=P` makes the policy non-linear, as in the paper: `P` frequencies `ω ~ N(0, feature_scale²)` (fixed by `seed`) add `sin(ω'x)` and `cos(ω'x)` of each asset's ranked signal vector as extra columns next to the linear ones. Raise `ridges` when `P` is large.
- `cost_scale="column"` multiplies `κ` per asset and period by a panel column (for instance `1 / ADV`); the closed form stays exact because the cost remains quadratic.

Simplifications, stated in `fit.notes`: weight drift ignored while learning but included in evaluation, a fixed (untuned) random-feature map, quadratic costs, unconstrained long-short weights.

## Statistical arbitrage on factor residuals

`vietquant.portfolio.statarb.pca_residuals` removes `K` principal-component factors estimated on a rolling window and returns out-of-sample residual returns with the composition matrices `Φ_t` that map a residual allocation to an asset portfolio. `ou_signals` and `residual_signals` compute Avellaneda and Lee's s-score and half-life from the cumulative residual of the last `lookback` bars.

`vietquant/StatArb-v0` turns this into a decision problem: the observation holds each residual's s-score, half-life and current weight; the action is a residual allocation (normalised to unit L1 norm) that is mapped through `Φ_t` to asset weights, filled at the next close and charged costs. Without data it draws a synthetic universe per episode from `vietquant.synth.factor_residual_returns` (factor returns plus mean-reverting residuals). Baselines are the Avellaneda–Lee threshold rule (`ou_threshold`), a linear `contrarian` rule and `flat`.

Mean-reverting synthetic residuals are a best case for both; there is no borrow cost or short-sale constraint.

### The CNN-transformer allocator

Guijarro-Ordonez, Pelger and Zanotti learn the signal and the allocation jointly. `vietquant.rl.deep_statarb.deep_statarb` (PyTorch, `vietquant[drl]`) reproduces that pipeline on a `T × N` return matrix: out-of-sample PCA residuals; each residual's cumulative path over the last `lookback` bars through two 1-D convolutions and a transformer encoder; one raw weight per residual, mapped through `Φ_t'` to assets and normalised to unit L1 norm; trained end to end to maximise the Sharpe ratio net of `cost` × L1 turnover on the bars before `train_end`.

```python
import random

from vietquant.rl.deep_statarb import deep_statarb
from vietquant.synth.models import factor_residual_returns

returns = factor_residual_returns(10, 500, random.Random(3), kappa=0.15)
result = deep_statarb(returns, train_end=350, epochs=150, lr=3e-3)
print(result.summary["test"]["sharpe_net"], result.summary["benchmark_test"]["sharpe_net"])
```

The result holds per-bar gross and net returns, costs and turnover, the asset weights, the training loss and the same statistics for the Avellaneda–Lee contrarian rule (`−s`-score weights, same normalisation and costs). On this synthetic universe the run above gave a test Sharpe of 4.69 for the network against 6.40 for the contrarian rule: an OU rule is close to optimal when residuals are exactly OU, and a learned allocator has to earn its complexity on real data. Simplifications, listed in `result.notes`: one network configuration, full-batch training on CPU, turnover against the previous target weights, no borrow cost. Training is deterministic for a given `seed` on one machine and library version.

The `StatArb-v0` environment also poses the allocation as a reinforcement-learning problem, so any agent, including the PyTorch agents of `vietquant[drl]`, can learn it.

## Rough volatility

`rough_bergomi_paths` simulates the rough Bergomi model, `V_t = ξ₀ exp(η Y_t − η² t^{2H}/2)` with `Y` a Riemann–Liouville fractional Brownian motion, with the hybrid scheme of Bennedsen, Lunde and Pakkanen (`κ = 1`) and a correlated price. `roughness_exponent` estimates `H` from a log-volatility series by the scaling of absolute moments, `m(q, Δ) ∝ Δ^{qH}`.

```python
import math
import random

from vietquant.synth import rough_bergomi_paths, roughness_exponent

prices, variances = rough_bergomi_paths(252, 100, random.Random(1), hurst=0.1, eta=1.9, rho=-0.9)
estimate = roughness_exponent([0.5 * math.log(v) for v in variances[0]])
print(round(estimate.hurst, 3))
```

The convolution is `O(n²)` per path in pure Python, so long daily paths are slow. With daily realised volatility computed from daily returns the volatility proxy is noisy, and measurement error biases `H` downwards; whether volatility is rough is still debated, so treat estimates as descriptive.

## What was verified

The tests in `tests/test_regimes_jump.py`, `tests/test_stats_conformal_forecast.py`, `tests/test_factor_zoo.py`, `tests/test_portfolio_learned.py`, `tests/test_rl_statarb.py`, `tests/test_rl_deep_statarb.py` and `tests/test_synth_rough.py` check each method on synthetic data with a known answer: the jump-model state assignment equals brute force on small inputs, ACI meets its long-run bound where split conformal does not, Kupiec's statistic matches the textbook value, double selection removes the bias of a redundant factor, the FGX asymptotic standard error equals the closed form when no control is selected and agrees with the block bootstrap within 25%, the learned `β` maximises the training objective and shifts weight to the persistent signal under costs, random Fourier features capture a non-linear signal a linear rule cannot, a constant cost-scale column is equivalent to scaling `κ`, the residuals are out of sample, the CNN-transformer is deterministic, causal and raises its training Sharpe, and rough Bergomi log-variance has its theoretical mean and variance. `tests/test_regimes_study.py` and `tests/test_methods_cli.py` cover the regime-study integration and the `methods` commands. None of this was run on real market data.
