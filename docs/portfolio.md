# Portfolio construction and risk

`vietquant.portfolio` turns a matrix of returns into portfolio weights and measures the risk of those weights. It has covariance estimators, seven variance-based optimisers with weight constraints, scenario optimisers for CVaR, MAD, drawdown and other risk measures with risk budgeting, group, cardinality, tracking-error and turnover constraints, whole-lot allocation, enhanced indexing, Black–Litterman, volatility and risk contributions, VaR and CVaR, and a time-series factor model. The `optimized_portfolio` strategy re-runs the same pipeline inside a backtest.

The package uses only the standard library, so it needs no extra. Inputs are plain row matrices: `rows[t][i]` is the return of asset `i` in period `t`. Every estimate is per period; scale by the number of periods per year yourself.

```python
from datetime import UTC, datetime
import vietquant as vq
from vietquant.portfolio import (ewma_covariance, ledoit_wolf, returns_from_prices, sample_covariance)

symbols = ["AAA", "BBB", "CCC", "DDD"]
_, bars = vq.synthetic_universe(symbols, start=datetime(2020, 1, 1, tzinfo=UTC), periods=500, seed=3)
closes = [[float(b.close) for b in bars if b.symbol == s] for s in symbols]   # one list per symbol
rets = returns_from_prices(list(zip(*closes)))        # rows = periods, columns = symbols

sample = sample_covariance(rets)
shrunk, delta = ledoit_wolf(rets)                     # constant-correlation target
ewma = ewma_covariance(rets, lam=0.94)
print(len(rets), "return rows; shrinkage intensity", round(delta, 3))
for name, m in [("sample", sample), ("ledoit_wolf", shrunk), ("ewma", ewma)]:
    print(f"{name:12s}", [round(m[i][i] ** 0.5, 4) for i in range(4)])
```

```text
499 return rows; shrinkage intensity 0.49
sample       [0.0258, 0.0174, 0.0252, 0.0142]
ledoit_wolf  [0.0258, 0.0174, 0.0251, 0.0142]
ewma         [0.0259, 0.0151, 0.0216, 0.0124]
```

The output lists the daily volatility of each asset under each estimator. The later sections reuse `symbols`, `rets` and `shrunk`.

## 1. Returns and covariance

| Function | Result |
|---|---|
| `as_returns(data, columns=None)` | Normalise a `Table`, a column mapping or a row matrix to `(names, rows)`. For a `Table`, the numeric columns are used by default, so `ts` and `symbol` are skipped. Missing or non-finite values raise. |
| `returns_from_prices(prices, log=False)` | Simple (or log) returns from a price matrix. The output has one row fewer. |
| `mean_returns(rows)` | Sample mean of each column. |
| `sample_covariance(rows, ddof=1)` | Sample covariance. |
| `ewma_covariance(rows, lam=0.94, demean=False)` | RiskMetrics exponentially weighted covariance, newest row last. |
| `ledoit_wolf(rows, target="constant_correlation", *, ddof=0)` | Shrinkage covariance and its intensity `delta` on the `1/T` scale of the papers (`ddof=1` multiplies by `T/(T-1)`). The target `"identity"` shrinks towards a scaled identity matrix (scikit-learn's `LedoitWolf`). |
| `estimate_covariance(rows, method, **options)` | Dispatch by name: `sample`, `ewma`, `ledoit_wolf` (constant-correlation target), `ledoit_wolf_identity` (scaled-identity target). All but `ewma` are on the unbiased `1/(T-1)` scale; `ledoit_wolf*` accept `ddof=0` for the `1/T` scale. |
| `cov_to_corr(cov)`, `corr_to_cov(corr, vols)`, `correlation(rows)` | Convert between covariance and correlation. |

Use shrinkage when the number of assets is large compared with the number of observations. The sample covariance of a wide matrix is noisy and often singular, and optimisers exploit that noise. The Ledoit–Wolf intensity is the share of the sample estimate replaced by the target. In the example above it is 0.49. The shrinkage assumes independent observations; the EWMA estimator instead weights recent observations more.

## 2. Optimisers

`optimize(method, cov, mu=None, constraints=None, names=None, **options)` runs one of the names in `OPTIMIZERS` and returns an `Allocation`:

| Method | Objective | Needs `mu` | Options |
|---|---|---|---|
| `equal_weight` | `1/n` each | no | none |
| `inverse_volatility` | weights proportional to `1/σ`, ignoring correlation | no | none |
| `min_variance` | minimise `½ w'Σw` | no | `tol` |
| `mean_variance` | maximise `μ'w − ½ γ w'Σw` | yes | `risk_aversion` (default 1), or `target_return`, and `tol` |
| `max_sharpe` | maximise `(μ'w − rf) / √(w'Σw)` | yes | `risk_free` (default 0), `tol` |
| `risk_parity` | equal risk contributions, or given `budgets` | no | `budgets`, `tol`, `max_iter` |
| `hrp` | hierarchical risk parity (López de Prado) | no | `linkage` (default `"single"`) |

Each function is also available under its own name (`minimum_variance`, `mean_variance`, `max_sharpe`, `risk_parity`, `hierarchical_risk_parity`, `inverse_volatility`, `equal_weight`).

```python
from vietquant.portfolio import Constraints, mean_returns, optimize, risk_contributions

capped = Constraints(long_only=True, upper=0.4)       # 0 <= w <= 0.4, fully invested
mu = mean_returns(rets)
for method in ("equal_weight", "inverse_volatility", "min_variance", "mean_variance", "max_sharpe", "hrp"):
    a = optimize(method, shrunk, mu=mu, constraints=capped, names=symbols)
    print(f"{method:19s}", [round(w, 3) for w in a.weights], a.converged)

rp = optimize("risk_parity", shrunk, names=symbols)
print("risk_parity        ", [round(w, 3) for w in rp.weights])
print("risk contributions ", [round(x, 3) for x in risk_contributions(rp.weights, shrunk)])
```

```text
equal_weight        [0.25, 0.25, 0.25, 0.25] True
inverse_volatility  [0.188, 0.278, 0.192, 0.341] True
min_variance        [0.076, 0.4, 0.124, 0.4] True
mean_variance       [0.0, 0.2, 0.4, 0.4] True
max_sharpe          [0.0, 0.2, 0.4, 0.4] True
hrp                 [0.134, 0.315, 0.151, 0.4] True
risk_parity         [0.183, 0.287, 0.196, 0.334]
risk contributions  [0.25, 0.25, 0.25, 0.25]
```

`mean_variance` and `max_sharpe` happen to return the same weights here. They are different problems and generally do not.

An `Allocation` has `weights`, `names`, `method`, `budget`, `objective`, `converged`, `kkt`, `iterations` and `cash`, and `as_dict()` gives `{name: weight}`. For the quadratic-programming methods (`min_variance`, `mean_variance`, `max_sharpe`), `kkt` is the residual of the optimality conditions (primal feasibility, stationarity and multiplier signs, scaled by the gradient), which the solver keeps near `1e-9` or below; a solve that does not reach them raises `ValueError` instead of returning weights. It is `None` for the heuristics. `optimize` (and so `optimized_portfolio`) applies that rule to every method: an allocation whose solver did not converge raises; only a direct call to the optimiser function returns it, with `converged=False`.

### Constraints

`Constraints` is shared by all optimisers.

| Field | Meaning |
|---|---|
| `long_only` | Default `True`: weights in `[0, max(1, budget)]`. With `False`, the default bounds are `[-1, 1]`. |
| `lower`, `upper` | A scalar or one bound per asset. |
| `budget` | Target `Σ w`. Default 1 (fully invested). |
| `cash` | With `True`, the constraint becomes `Σ w ≤ budget` and `Allocation.cash` holds the remainder. |
| `max_gross` | Upper bound on `Σ|w|` for long-short portfolios. |
| `current`, `turnover_penalty` | Adds `τ Σ|w − current|` to the objective, as written for each method. `τ` is therefore in the units of that objective: `½ w'Σw` for minimum variance, so it is small for daily returns. |

```python
long_short = Constraints(long_only=False, lower=-0.3, upper=0.6, budget=1.0, max_gross=1.5)
a = optimize("mean_variance", shrunk, mu=mu, constraints=long_short, risk_aversion=20.0, names=symbols)
print([round(w, 3) for w in a.weights], round(sum(a.weights), 3), round(sum(abs(w) for w in a.weights), 3), a.converged)

previous = [0.25, 0.25, 0.25, 0.25]
for tau in (0.0, 1e-5, 3e-5, 1e-4):
    c = Constraints(current=previous, turnover_penalty=tau)
    a = optimize("min_variance", shrunk, constraints=c, names=symbols)
    print(tau, [round(w, 3) for w in a.weights], "turnover", round(sum(abs(w - p) for w, p in zip(a.weights, previous)), 3))
```

```text
[-0.052, 0.278, 0.174, 0.6] 1.0 1.104 True
0.0 [0.018, 0.328, 0.076, 0.579] turnover 0.813
1e-05 [0.049, 0.306, 0.105, 0.539] turnover 0.691
3e-05 [0.111, 0.264, 0.164, 0.461] turnover 0.449
0.0001 [0.25, 0.25, 0.25, 0.25] turnover 0.0
```

A large enough penalty keeps the portfolio where it is.

The heuristics (`equal_weight`, `inverse_volatility`, `risk_parity`, `hrp`) support only `budget` and per-asset bounds, which they enforce by water-filling after the fact. They raise on `max_gross`, a turnover penalty or short positions instead of ignoring them. `risk_parity` also refuses per-asset bounds and `cash`: it takes a `budget`, but only with the long-only default bounds:

```python
try:
    optimize("risk_parity", shrunk, constraints=capped)
except ValueError as err:
    print(err)
```

```text
risk_parity supports only long-only, fully invested constraints
```

## 3. Black–Litterman

`black_litterman(cov, market_weights, risk_aversion=2.5, tau=0.05, views_p=None, views_q=None, omega=None)` blends equilibrium returns `π = δ Σ w_mkt` with views `P μ = Q`. It returns a `BlackLittermanResult` with the posterior mean `mu`, a predictive covariance `cov`, the prior `equilibrium` returns and the view uncertainty `omega`. If you omit `omega`, the He–Litterman default `diag(P τΣ P')` is used. Pass `mu` and `cov` to `mean_variance` with the same `risk_aversion`:

```python
from vietquant.portfolio import black_litterman, optimize

market = [0.25, 0.25, 0.25, 0.25]                      # reference ("market") weights
view = dict(views_p=[[1, -1, 0, 0]], views_q=[0.0005])   # AAA beats BBB by 5 bp per period
prior = black_litterman(shrunk, market, risk_aversion=2.5)
post = black_litterman(shrunk, market, risk_aversion=2.5, **view)
print("equilibrium", [round(v, 6) for v in prior.equilibrium])
print("posterior  ", [round(v, 6) for v in post.mu])
for label, bl in (("no view", prior), ("view", post)):
    a = optimize("mean_variance", bl.cov, mu=bl.mu, risk_aversion=2.5, names=symbols)
    print(f"{label:8s}", [round(w, 3) for w in a.weights])
```

```text
equilibrium [0.000702, 0.000381, 0.000652, 0.000322]
posterior   [0.000769, 0.000358, 0.000662, 0.000331]
no view  [0.239, 0.254, 0.242, 0.266]
view     [0.292, 0.201, 0.242, 0.266]
```

The view tilts weight from BBB to AAA, and the other two weights barely move. The result depends on `tau` and on the view confidence. Treat both as modelling choices, not estimates.

## 4. Risk analytics

| Function | Result |
|---|---|
| `portfolio_variance(w, cov)`, `portfolio_volatility(w, cov)` | Per-period variance and volatility. |
| `marginal_risk(w, cov)`, `component_risk(w, cov)` | `∂σ/∂w` and `w · ∂σ/∂w`; the components sum to the portfolio volatility. |
| `risk_contributions(w, cov)` | Share of portfolio volatility per asset, summing to 1. A hedge can contribute a negative share. |
| `portfolio_returns(w, rows)` | Per-period portfolio return with constant weights. |
| `historical_var(series, level)`, `historical_cvar(series, level)` | Empirical VaR and expected shortfall, as positive losses. |
| `parametric_var(w, cov, mean=None, level, horizon)`, `parametric_cvar(...)` | Normal VaR and expected shortfall. |

```python
from vietquant.portfolio import (historical_cvar, historical_var, parametric_cvar, parametric_var,
                                 portfolio_returns, portfolio_volatility, risk_contributions)
w = optimize("min_variance", shrunk, names=symbols).weights
series = portfolio_returns(w, rets)
print("weights", [round(x, 3) for x in w])
print("volatility per period", round(portfolio_volatility(w, shrunk), 5))
print("risk shares", [round(x, 3) for x in risk_contributions(w, shrunk)])
print("historical 95%  VaR", round(historical_var(series, 0.95), 5), " CVaR", round(historical_cvar(series, 0.95), 5))
print("parametric 95%  VaR", round(parametric_var(w, shrunk, level=0.95), 5), " CVaR", round(parametric_cvar(w, shrunk, level=0.95), 5))
```

```text
weights [0.018, 0.328, 0.076, 0.579]
volatility per period 0.01222
risk shares [0.018, 0.328, 0.076, 0.579]
historical 95%  VaR 0.0206  CVaR 0.02623
parametric 95%  VaR 0.0201  CVaR 0.0252
```

For an unconstrained minimum-variance portfolio, every asset has the same marginal risk, so the risk shares equal the weights. This is a property of the optimiser, not a coincidence. Historical VaR and CVaR use the sample as given; the parametric versions assume normal returns and understate the tail when returns are fat-tailed.

## 5. Factor model

`fit_factor_model(asset_returns, factor_returns, intercept=True)` regresses every asset on the factors by OLS. It returns a `FactorModel` with `alpha`, `exposures`, `factor_cov`, `specific_var`, `r_squared` and `n_obs`. Its `covariance()` is `B F B' + diag(D)`. `decompose(weights)` splits portfolio variance into factor and specific parts, and `stress(weights, shocks, conditional=False)` applies factor shocks.

```python
from vietquant.portfolio import fit_factor_model
assets = {s: [r[i] for r in rets] for i, s in enumerate(symbols) if s != "AAA"}
factors = {"AAA": [r[0] for r in rets]}                 # treat AAA as the "market" factor
model = fit_factor_model(assets, factors)
print(model.assets, model.factors, [round(x, 3) for x in model.r_squared])
book = [1 / 3, 1 / 3, 1 / 3]
d = model.decompose(book)
print("factor share", round(d.factor_share, 3), {k: round(v, 3) for k, v in d.exposures.items()})
s = model.stress(book, {"AAA": -0.10})
print("stress -10% AAA:", round(s.portfolio_return, 4), {k: round(v, 4) for k, v in s.asset_returns.items()})
```

```text
('BBB', 'CCC', 'DDD') ('AAA',) [0.066, 0.088, 0.223]
factor share 0.254 {'AAA': 0.241}
stress -10% AAA: -0.0241 {'BBB': -0.0174, 'CCC': -0.0289, 'DDD': -0.026}
```

With `conditional=True`, factors you did not shock move to their Gaussian conditional mean, so correlated factors move together. Stress results ignore alphas and assume specific returns are zero.

## 6. Learned portfolios, new factors and residuals

Three further tools follow papers in [research methods](research-methods.md):

- `learn_portfolio(panel, signals, label, train_end=...)` learns portfolio weights from ranked signals (linear, plus optional random Fourier features with `random_features=P`) by maximising utility after quadratic trading costs, optionally scaled per asset with `cost_scale=`, with partial adjustment towards the aim portfolio (Jensen, Kelly, Malamud and Pedersen 2026). It reports a cost-blind benchmark and an economic feature importance.
- `double_selection(test_assets, candidates, controls)` tests whether a candidate factor's risk price survives a large set of controls (Feng, Giglio and Xiu 2020), with the paper's asymptotic standard errors (`inference="asymptotic"`, Newey–West `lags`) or a moving-block bootstrap (`inference="bootstrap"`).
- `vietquant.portfolio.statarb.pca_residuals` and `residual_signals` build out-of-sample PCA factor residuals and Avellaneda–Lee s-scores, the inputs of the `StatArb-v0` environment.

## 7. In a backtest

`optimized_portfolio` re-estimates the covariance every `rebalance_every` bars from the last `lookback` close-to-close returns, runs the chosen optimiser and moves to the target weights with `Context.rebalance`. It reads only `Context.history`, and orders fill at the next bar like those of every other strategy.

```json
{
  "data": {"synthetic": {"symbols": ["EQ01", "EQ02", "EQ03", "EQ04", "EQ05", "EQ06"], "periods": 1008, "seed": 21, "start": "2020-01-02T00:00:00Z"}},
  "strategy": {
    "name": "optimized_portfolio",
    "params": {"optimizer": "risk_parity", "covariance": "ledoit_wolf", "lookback": 126, "rebalance_every": 21, "gross": 0.95}
  },
  "account": {"initial_cash": "1000000"},
  "costs": {"commission_bps": "3"},
  "slippage": {"model": "fixed_bps", "bps": "2"}
}
```

This is [`examples/lab/backtest_portfolio.json`](../examples/lab/backtest_portfolio.json) with the title removed; run it with `vietquant lab backtest examples/lab/backtest_portfolio.json`. The parameters are listed in the [configuration reference](configuration.md). To compare optimisers on the same data and costs, change one parameter and read the summary:

```python
import json
from pathlib import Path
import vietquant as vq

base = json.loads(Path("examples/lab/backtest_portfolio.json").read_text())
print(f"{'optimizer':20s} {'sharpe':>7s} {'vol':>7s} {'max_dd':>8s} {'turnover':>9s}")
for name in ("equal_weight", "inverse_volatility", "min_variance", "risk_parity", "hrp"):
    cfg = json.loads(json.dumps(base))
    cfg["strategy"]["params"]["optimizer"] = name
    s = vq.run_backtest_config(cfg).summary
    p, t = s["performance"], s["trading"]
    print(f"{name:20s} {p['sharpe']:7.2f} {p['volatility']:7.3f} {p['max_drawdown']:8.3f} {t['turnover']:9.2f}")
```

```text
optimizer             sharpe     vol   max_dd  turnover
equal_weight            0.38   0.183   -0.311      3.11
inverse_volatility      0.42   0.173   -0.269      3.64
min_variance            0.49   0.166   -0.182      7.09
risk_parity             0.41   0.173   -0.270      3.70
hrp                     0.42   0.169   -0.234      7.08
```

On this synthetic universe the Sharpe ratios differ by at most about a tenth, which is within noise for four years of daily data. The clearest difference is turnover: the minimum-variance and HRP portfolios trade about twice as much as the others and pay more costs. Do not read the ranking as evidence that one optimiser works better. Use `turnover_penalty` (solver-based optimisers only) and `max_weight` to control trading and concentration, and test any choice with the validation methods in [methodology](methodology.md).

## 8. Risk-measure optimisation (`mean_risk`)

`vietquant.portfolio.riskmeasures` evaluates fifteen risk measures on a return series or a scenario matrix, and `vietquant.portfolio.meanrisk` optimises them. A *scenario matrix* has one row per period (or simulated period) and one column per asset, like `rows` above. The measures are `mad`, `semi_mad`, `flpm`, `slpm`, `semi_variance`, `variance`, `std`, `cvar`, `evar`, `cdar`, `mdd` (maximum drawdown), `add` (average drawdown), `ulcer`, `worst` and `gmd` (Gini mean difference). All are risks (bigger is worse).

| Function | Result |
|---|---|
| `measure_value(name, series, level=0.95, target=None)` | The measure of a return series. `level` is used by `cvar`, `evar`, `cdar`; `target` by `flpm`, `slpm`, `semi_variance` (default: the mean). |
| `portfolio_risk(name, weights, scenarios, ...)` | The measure of the series `R·w`. |
| `risk_gradient(name, weights, scenarios, ...)` | A subgradient with respect to the weights. |
| `euler_contributions(name, weights, scenarios, ...)` | Contributions `w_i ∂risk/∂w_i / degree`; they sum to the measure. Raises for a fixed non-zero `target`, where the measure is not homogeneous. |
| `mad`, `semi_mad`, `flpm`, `slpm`, `semi_variance`, `semi_deviation`, `lower_partial_moment`, `cvar`, `evar`, `worst_realization`, `gini_mean_difference`, `drawdown_path`, `max_drawdown`, `average_drawdown`, `cdar`, `ulcer_index`, `omega_ratio`, `sortino_ratio` | Series functions. `evar_with_z` also returns the optimal entropic scale. `cvar` is the library-wide Rockafellar-Uryasev definition of `analytics.conditional_value_at_risk`; `sortino_ratio` is `analytics.sortino_ratio` (per period) and is `None`, not `inf`, when there is no downside; `max_drawdown(r, compounded=True)` is the positive `-analytics.max_drawdown` of the wealth path, the default additive path is in return units. |
| `mean_risk(scenarios, measure="cvar", objective="min_risk", mu=None, level=0.95, target=None, risk_free=0.0, risk_aversion=1.0, risk_limit=None, min_return=None, constraints=None, names=None, tol=1e-9, kelley_tol=1e-7, max_cuts=800, backend="auto")` | The allocation. `objective` is `min_risk` (optionally with `min_return`), `max_return` (under `risk_limit`), `utility` (`μ'w − risk_aversion·risk`) or `ratio` (`(μ'w − risk_free)/risk`, Omega-type with `flpm`). `mu` defaults to the scenario means. |
| `risk_budgeting(scenarios, measure="cvar", budgets=None, level=0.95, budget=1.0, names=None, tol=1e-9)` | Long-only weights whose Euler risk contributions are proportional to `budgets`. |
| `optimize("min_cvar", returns=scenarios, ...)` | The registry. `SCENARIO_OPTIMIZERS` lists `mean_risk`, `risk_budget` and the shortcuts `min_cvar`, `min_mad`, `min_semi_mad`, `min_cdar`, `min_worst`, `min_evar`, `min_mdd`, `min_gmd`. `OPTIMIZERS` itself is unchanged. |

The LP measures (`cvar`, `mad`, `semi_mad`, `flpm`, `worst`, `mdd`, `add`, `cdar`) are solved exactly with Rockafellar–Uryasev style linear programmes by the bounded simplex in `vietquant.portfolio.lp`; `Allocation.kkt` is the certificate computed from the original data. The `ratio` objective is one Charnes–Cooper LP for these measures and Dinkelbach iterations otherwise. `min_risk` with `variance` or `std` (no `l2`, no turnover penalty) is the exact quadratic programme of `minimum_variance` on the scenario covariance. The other measures are minimised by cutting planes on the same LP and are labelled `approximate` in `Allocation.notes` with their certified relative gap in `info["kelley_gap"]`.

```python
import random
from vietquant.portfolio import optimize
from vietquant.portfolio.meanrisk import mean_risk, risk_budgeting
from vietquant.portfolio.riskmeasures import euler_contributions, portfolio_risk

rng = random.Random(7)
vols = [0.010, 0.015, 0.020, 0.030]
scen = []
for _ in range(120):                                   # 120 scenarios: one common factor plus noise
    f = rng.gauss(0, 1)
    scen.append([0.0004 + v * (0.6 * f + 0.8 * rng.gauss(0, 1)) for v in vols])
names = ["AAA", "BBB", "CCC", "DDD"]

a = mean_risk(scen, "cvar", "min_risk", level=0.95, names=names)
print({k: round(v, 3) for k, v in a.as_dict().items()}, "cvar", round(a.info["risk"], 4), "kkt", f"{a.kkt:.0e}")
b = mean_risk(scen, "cdar", "ratio", names=names)
print({k: round(v, 3) for k, v in b.as_dict().items()}, "ratio", round(b.info["ratio"], 3), b.notes)
c = mean_risk(scen, "evar", "min_risk", level=0.95, names=names)
print({k: round(v, 3) for k, v in c.as_dict().items()}, c.notes[0])
rb = risk_budgeting(scen, "std", [0.4, 0.3, 0.2, 0.1], names=names)
print({k: round(v, 3) for k, v in rb.as_dict().items()}, f"rc_error {rb.info['rc_error']:.0e}")
parts = euler_contributions("cvar", a.weights, scen)
print([round(x, 4) for x in parts], round(sum(parts), 4), round(portfolio_risk("cvar", a.weights, scen), 4))
d = optimize("min_cvar", returns=scen, names=names, level=0.9)
print(d.method, round(d.info["risk"], 4))
```

```text
{'AAA': 0.91, 'BBB': 0.0, 'CCC': 0.09, 'DDD': 0.0} cvar 0.0198 kkt 2e-10
{'AAA': 0.0, 'BBB': 0.043, 'CCC': 0.504, 'DDD': 0.454} ratio 0.018 ('ratio solved by Charnes-Cooper LP',)
{'AAA': 0.781, 'BBB': 0.106, 'CCC': 0.113, 'DDD': 0.0} approximate: outer approximation of evar (cutting planes) with 30 cuts, certified relative gap 5.66e-08
{'AAA': 0.524, 'BBB': 0.267, 'CCC': 0.15, 'DDD': 0.058} rc_error 1e-16
[0.018, 0.0, 0.0018, 0.0] 0.0198 0.0198
mean_risk:cvar:min_risk 0.0166
```

The kkt of `2e-10` is about the size of the anti-degeneracy perturbation: `1e-8` times the mean absolute scenario return (about `1.5e-10` here, at most `1e-8`), passed as `LPModel.solve(perturb=...)` and applied only to the measure's auxiliary variables. The Euler contributions of CVaR add up to the CVaR itself; only the two assets that appear in the tail carry any.

The LP solver is public: `LPModel` (variables with bounds and cost, sparse two-sided rows) and `solve_lp(c, a_ub, b_ub, a_eq, b_eq, lower, upper, maximize, tol, max_iter, backend, perturb)` return an `LPResult` with the primal point, duals `y`, reduced costs, `status` (`optimal`, `infeasible`, `unbounded`, `iteration_limit`), the residuals and `kkt`. It is a dense two-phase bounded simplex; it uses NumPy automatically for large tableaus (`backend="numpy"`) and runs in pure Python otherwise. Without `perturb`, highly degenerate programmes can take many pivots.

## 9. Realistic constraints

`Constraints` has these additions. All default to `None` or 0, so existing code is unchanged. They are honoured by `minimum_variance`, `mean_variance`, `max_sharpe` and `mean_risk`; `equal_weight`, `inverse_volatility`, `risk_parity` and `hrp` raise on them.

| Field | Meaning |
|---|---|
| `groups`, `group_bounds` | `{name: [asset names or positions]}` and `{name: (low, high)}` on the group weight sum; `None` leaves a side open. Satisfied to about 1e-12. |
| `net_bounds=(low, high)` | Bounds on `Σw`, replacing the `budget` equality (long/short books). `max_long`, `max_short` cap `Σ max(w,0)` and `Σ max(−w,0)`; `max_gross` caps `Σ|w|`. |
| `max_turnover` | Hard cap on `Σ|w − current|`, besides the `turnover_penalty` in the objective. Needs `current`. |
| `max_assets`, `min_weight` | At most `max_assets` non-zero weights, each with `|w| ≥ min_weight`. Exact branch-and-bound for up to `cardinality_exact_max` (16) assets, otherwise a heuristic (top-k support plus swap search). `cardinality="exact"` or `"heuristic"` overrides; `cardinality_nodes` caps the search. `Allocation.notes` says which one ran and whether the result is proven optimal. |
| `benchmark`, `tracking_error` | `sqrt((w−b)'Σ(w−b)) ≤ tracking_error` per period (the scenario covariance for `mean_risk`). A limit of 0 pins the weights to the benchmark. |
| `l2` | Adds `l2·Σw²` to the objective (exact for the QP optimisers). |

```python
import random
from vietquant.portfolio import Constraints, minimum_variance, mean_variance, sample_covariance
from vietquant.portfolio.meanrisk import mean_risk

rng = random.Random(3)
names = ["VCB", "BID", "CTG", "FPT", "VNM", "HPG"]
rows = []
for _ in range(250):
    f = rng.gauss(0, 0.01)
    rows.append([f * (1 + 0.1 * i) + rng.gauss(0, 0.012) + 0.0004 * i / 5 for i in range(6)])
cov = sample_covariance(rows)
mu = [0.0004 * (i + 1) for i in range(6)]

banks = Constraints(groups={"banks": ["VCB", "BID", "CTG"]}, group_bounds={"banks": (None, 0.5)}, upper=0.4)
w = minimum_variance(cov, banks, names).as_dict()
print("banks", round(sum(w[s] for s in ("VCB", "BID", "CTG")), 3), "<= 0.5")

top3 = minimum_variance(cov, Constraints(max_assets=3), names)
print({k: round(v, 3) for k, v in top3.as_dict().items() if v}, top3.notes[0])

held = mean_variance(cov, mu, risk_aversion=3.0, constraints=Constraints(max_assets=4, min_weight=0.1), names=names)
print({k: round(v, 3) for k, v in held.as_dict().items() if v})

cur = [1 / 6] * 6
slow = mean_risk(rows, "cvar", "utility", constraints=Constraints(current=cur, max_turnover=0.1), names=names)
print("turnover", round(sum(abs(a - b) for a, b in zip(slow.weights, cur)), 3))

bench = [0.3, 0.2, 0.2, 0.1, 0.1, 0.1]
te = mean_variance(cov, mu, risk_aversion=2.0, constraints=Constraints(benchmark=bench, tracking_error=0.002), names=names)
print(te.notes[0])
ls = Constraints(long_only=False, lower=-0.3, upper=0.6, net_bounds=(0.0, 0.2), max_gross=1.5)
w = mean_variance(cov, mu, risk_aversion=4.0, constraints=ls, names=names).weights
print("net", round(sum(w), 3), "gross", round(sum(map(abs, w)), 3))
```

```text
banks 0.5 <= 0.5
{'VCB': 0.463, 'BID': 0.318, 'VNM': 0.219} cardinality: exact branch-and-bound, proven optimal (50 relaxations)
{'VNM': 0.149, 'HPG': 0.851}
turnover 0.1
tracking_error limit enforced by Lagrangian search (te=2.000000e-03, lambda=64.42)
net 0.2 gross 1.5
```

Group, net, gross, turnover and long/short constraints use a primal active-set solver (`solve_qp_general`, exact on termination, started from a simplex vertex); `max_sharpe` under them is one homogenised (Charnes–Cooper) QP. The tracking-error limit is found by bisection on its multiplier once the smallest tracking error the other constraints allow is known; a limit below that raises `ValueError` and names it. `max_sharpe` with a turnover penalty, `l2` or a tracking-error limit, and the target-return form of `mean_variance`, re-solve the QP many times and so are slower. In the strategy, the same constraints are `max_assets`, `min_weight`, `max_turnover`, `l2`, `groups` and `group_bounds` (`{name: [low, high]}`).

## 10. Whole lots and enhanced indexing

`discrete_allocation(weights, prices, cash, lots=100, method="greedy", fees=None)` in `vietquant.portfolio.discrete` turns target weights into whole lots. Money is exact `Decimal`: `spent + leftover == cash` always, where `spent` includes fees. `lots` is one board-lot size or a per-symbol mapping (use `Instrument.lot_size`); `fees` is `None`, a proportional rate or a callable `fees(symbol, notional) -> Decimal`. The quality measure is the tracking gap `Σ|weight_i·cash − notional_i|`, ties broken by the smaller leftover. `method="greedy"` buys the floor of each target and then the best-gap lots while affordable; `"lp"` rounds an LP relaxation and repairs it greedily (heuristic); `"exact"` is a depth-first branch-and-bound that is globally optimal unless `node_limit` is hit (then `optimal=False`). The result is a `DiscreteResult` with `lots`, `shares`, `notional`, `fees`, `spent`, `leftover`, `gap`, `tracking_gap`, `weights` and `notes`.

`enhanced_index(signal, benchmark_weights, cov, te_budget, max_active=None, turnover_penalty=0.0, current=None, long_only=True, names=None)` in `vietquant.portfolio.enhanced` maximises the signal's active return `s'(w − b)` subject to the tracking-error budget, `|w_i − b_i| ≤ max_active`, `Σw = Σb` and an optional turnover penalty against `current`. A budget of 0 returns the benchmark exactly. `info` holds `tracking_error`, `active_return`, `active_share` and `lambda`.

```python
from decimal import Decimal
from vietquant.portfolio.discrete import discrete_allocation
from vietquant.portfolio.enhanced import enhanced_index

weights = {"VCB": 0.4, "FPT": 0.35, "HPG": 0.25}
prices = {"VCB": "92500", "FPT": "118000", "HPG": "27300"}
res = discrete_allocation(weights, prices, "100000000", lots=100, method="exact",
                          fees=lambda symbol, notional: max(notional * Decimal("0.0015"), Decimal(10000)))
print(res.shares, "leftover", res.leftover, "gap", round(res.tracking_gap, 4))
print(res.spent + res.leftover == res.cash, res.notes[0])
print({k: round(v, 3) for k, v in res.weights.items()})

cov = [[0.04, 0.012, 0.006], [0.012, 0.09, 0.02], [0.006, 0.02, 0.16]]
bench = [0.5, 0.3, 0.2]
for budget in (0.0, 0.03, 0.08):
    out = enhanced_index([0.01, 0.03, -0.02], bench, cov, budget, max_active=0.3)
    print(budget, [round(w, 3) for w in out.weights], round(out.info["tracking_error"], 4), out.notes[0])
```

```text
{'FPT': 300, 'HPG': 900, 'VCB': 400} leftover 2884545.0000 gap 0.0383
True exact: branch-and-bound, proven optimal (22 nodes)
{'FPT': 0.354, 'HPG': 0.246, 'VCB': 0.37}
0.0 [0.5, 0.3, 0.2] 0.0 te_budget=0: benchmark returned
0.03 [0.485, 0.375, 0.14] 0.03 tracking-error budget binding (Lagrangian bisection)
0.08 [0.46, 0.5, 0.039] 0.08 tracking-error budget binding (Lagrangian bisection)
```

The prices are illustrative, not quotes. The 0.15% commission and 10,000 VND minimum in the example are placeholders, not a broker's schedule (not verified against the source): pass your own. HOSE and HNX board lots are 100 shares; use `lots=1` for odd lots.

## 11. Strategy options

`optimized_portfolio` accepts the scenario optimisers (`mean_risk`, `risk_budget`, `min_cvar`, `min_mad`, `min_semi_mad`, `min_cdar`, `min_worst`, `min_evar`, `min_mdd`, `min_gmd`) and these extra parameters: `risk_measure` (for `mean_risk` and `risk_budget`, default `cvar`; the `min_*` shortcuts fix it), `confidence` (CVaR/EVaR/CDaR level), `scenario_window` (the most recent returns used as scenarios, default `lookback`), `objective` (`min_risk`, `max_return`, `utility`, `ratio`; the last three use `expected_returns`), `max_assets`, `min_weight`, `max_turnover`, `l2`, `groups`, `group_bounds`, `discrete` and `discrete_method`. With `discrete=true` the rebalance allocates the current equity over the target weights in whole `Instrument.lot_size` lots and orders those share targets instead of calling `Context.rebalance`; it needs `long_only` and assumes fees are covered by `gross < 1`.

```python
import vietquant as vq

cfg = {
    "data": {"synthetic": {"symbols": ["EQ01", "EQ02", "EQ03", "EQ04", "EQ05", "EQ06"], "periods": 400, "seed": 21, "start": "2020-01-02T00:00:00Z"}},
    "strategy": {"name": "optimized_portfolio", "params": {
        "optimizer": "min_cvar", "confidence": 0.9, "lookback": 120, "scenario_window": 100,
        "rebalance_every": 21, "gross": 0.95, "max_assets": 4, "max_weight": 0.4,
        "groups": {"first_half": ["EQ01", "EQ02", "EQ03"]}, "group_bounds": {"first_half": [0.2, 0.6]},
        "discrete": True, "discrete_method": "greedy"}},
    "account": {"initial_cash": "1000000"},
}
s = vq.run_backtest_config(cfg).summary
print(round(s["performance"]["sharpe"], 2), round(s["trading"]["turnover"], 2))
```

```text
-0.26 5.46
```

That run only shows that the options work together on a synthetic universe; the negative Sharpe ratio says nothing about CVaR optimisation.

## 12. Dynamic trading with costs (Gârleanu–Pedersen)

The optimisers above give the portfolio you would hold if trading were free. When trading costs and the signals decay at different speeds, the best policy is not to jump to that portfolio. Gârleanu and Pedersen (2013, *Journal of Finance*) solve it in closed form for a quadratic trading cost `½ Δx'ΛΔx`, a risk aversion `γ`, a discount rate `ρ` and expected price changes `B f_t` that load on mean-reverting signals `f_{t+1} = (1 − Φ) f_t + noise` (`Φ = diag(φ_k)`, the alpha decay per period). The optimal position **trades partially towards an aim**:

```text
x_t = x_{t−1} + M (aim_t − x_{t−1}),     aim_t = N f_t
```

The aim is a weighted average of today's and the expected future Markowitz portfolios, with more weight on persistent signals: *aim in front of the target*. `M` is a trading-rate matrix set by the cost `Λ`, the risk `Σ`, `γ` and `ρ`. With `Λ = λΣ` the rate is the scalar `a/λ`, `a` the positive root of `(1 − ρ) a² + (λρ + γ(1 − ρ)) a − λγ(1 − ρ) = 0` (the scalar closed form of the paper); for a general `Λ` the problem decouples in the basis that diagonalises `Σ` and `Λ` together, so the result is exact and needs only a Cholesky factor and a symmetric eigendecomposition. The matrix algebra here was derived and checked against an exact expected-payoff recursion (below), not against the paper's text or tables, which were not available. `vietquant.portfolio.dynamic`:

| Function | Returns |
|---|---|
| `gp_trade_rate(risk_aversion, cost, rho)` | the scalar fraction of the gap traded each period when `Λ = cost · Σ` |
| `gp_policy(cov, loadings, decay, risk_aversion=, cost=, rho=)` | a `GPPolicy`: `rate` (`M`), `aim_loadings` (`N`), `markowitz_loadings` (`(γΣ)⁻¹B`), `curvature`; methods `aim(signals)`, `markowitz(signals)`, `step(previous, signals)` |
| `gp_aim_portfolio(signals, loadings, decay, cov, ...)` | the aim for the signal values |
| `GPTrader(policy, initial=None)` | a position that follows the policy: `step(signals)`, `reset()` |
| `partial_adjust(current, target, rate)` | `current + rate (target − current)` on weight dicts |

`cost` is a number `λ` (`Λ = λΣ`) or a positive-definite matrix. Everything is per period of your rebalancing clock; positions are in the units of the price (or weights, when `cov` is the covariance of returns).

```python
from vietquant.portfolio.dynamic import GPTrader, gp_policy, gp_trade_rate

# trading rate against the cost of trading (risk aversion 2, discount rate 2 % per period, Lambda = lambda Sigma)
print({lam: round(gp_trade_rate(2.0, lam, 0.02), 4) for lam in (0.01, 0.5, 5.0, 50.0, 500.0)})

# three signals with the same loading and different alpha decay (0 = random walk, 0.9 = nearly gone next period):
# the aim loading of each, relative to the one-period Markowitz weight
for cost in (0.5, 20.0):
    p = gp_policy([[0.04]], [[0.02, 0.02, 0.02]], [0.0, 0.05, 0.9], risk_aversion=2.0, cost=cost, rho=0.02)
    markowitz = p.markowitz_loadings[0][0]
    print(cost, round(p.rate[0][0], 4), [round(v / markowitz, 4) for v in p.aim_loadings[0]])

# two correlated assets, one signal, a full cost matrix: Markowitz, the aim, and the path of the position
cov = [[0.04, 0.01], [0.01, 0.09]]
p = gp_policy(cov, [[0.02], [0.03]], [0.1], risk_aversion=2.0, cost=[[2.0, 0.3], [0.3, 4.0]], rho=0.02)
print("markowitz", [round(v, 3) for v in p.markowitz([1.0])], "aim", [round(v, 3) for v in p.aim([1.0])])
trader = GPTrader(p)
for t in range(1, 9):
    x = trader.step([1.0])
    if t in (1, 2, 4, 8):
        print(t, [round(v, 3) for v in x])
```

```text
{0.01: 0.9949, 0.5: 0.8254, 5.0: 0.4563, 50.0: 0.1721, 500.0: 0.0522}
0.5 0.8254 [1.0, 0.9898, 0.8434]
20.0 0.2617 [1.0, 0.8843, 0.298]
markowitz [0.214, 0.143] aim [0.151, 0.103]
1 [0.027, 0.019]
2 [0.048, 0.035]
4 [0.081, 0.058]
8 [0.119, 0.083]
```

(Run on 2026-12-11 with `uv run --no-sync python`.) Free trading (`λ = 0.01`) trades 99 % of the gap at once, a heavy cost (`λ = 500`) 5 %. A signal that never decays (`φ = 0`) is worth exactly its Markowitz weight, a decaying one less, and the heavier the cost the less a fast signal is worth (0.84 of its Markowitz weight at `λ = 0.5`, 0.30 at `λ = 20`). The aim of the two-asset example is smaller than the Markowitz portfolio, and the position closes the gap geometrically; it has not reached the aim after eight periods.

`tests/test_exec_sizing_kit.py` checks the algebra independently of it: for one asset and one AR(1) signal it computes the exact expected discounted payoff of every linear policy `x_t = x_{t−1} + k (c f_t − x_{t−1})` by a second-moment recursion and shows that the closed form `(k, c)` beats nearby policies, with a payoff gap that is second order in the perturbation; the scalar rate satisfies the paper's quadratic; a matrix `Λ = λΣ` gives the same policy as the number `λ`; for a random-walk signal the aim is the Markowitz portfolio for any cost matrix; and `λ → 0` gives the Markowitz portfolio in one step.

**In a backtest.** The `pipeline` strategy's `limits.partial` ([rebalancing](rebalancing.md#partial-adjustment-limitspartial)) trades a fraction of the way from the held weights to the target at each rebalance, either a number or the Gârleanu–Pedersen rate of `gp_trade_rate`. That is the scalar-rate form of the policy with the optimiser's weights as the aim; it is not the full aim of the paper (the optimiser's weights come from the sample mean over a window, not from signals with known decay), and the rate must be computed for the rebalance period.

## 13. Sizing on the evidence: fractional Kelly and the drawdown cushion

Kelly sizing multiplies a Sharpe ratio estimated from a backtest by a large leverage, so an upward bias in the estimate is multiplied too. `vietquant.fund.sizing.kelly_fraction_from_evidence(sharpe, n_obs, sigma, ...)` builds the leverage in four steps; every input is per period (`sharpe` = mean / std of the excess returns, `sigma` = their standard deviation at unit leverage):

1. **Shrink the edge for the search that found it.** Pure sampling error in the mean does not lower the growth-optimal leverage by itself (expected log growth is linear in the mean); the bias that matters is selection: the strategy was kept because its Sharpe was high. `shrink="deflated"` subtracts the expected maximum Sharpe of `n_trials` unskilled trials (`analytics.expected_max_sharpe`, the benchmark of the Deflated Sharpe Ratio of Bailey and López de Prado) and needs `sr_variance`, the variance of the per-period Sharpe across the trials (a `Study` records the trials). `"bonferroni"`, `"holm"` and `"bhy"` use the Harvey–Liu haircut (`analytics.haircut_sharpe`, which assumes normal returns); `"none"` is the naive Kelly. A negative edge keeps its sign.
2. **Kelly leverage** `f* = SR_adj / σ` (= `μ/σ²`).
3. **A fraction `c` of Kelly** (default 0.5; Thorp argues for a fraction, and Benter's rule of thumb is at most one half).
4. **A drawdown-probability cap.** With `drawdown_x` and `drawdown_probability` the multiple is capped at `c` with `x^(2/c − 1) = p`, so the chance of wealth ever touching `x` of its start stays at or below `p` (MacLean, Thorp and Ziemba), exact for a continuous GBM whose drift is the adjusted edge: a model, not a guarantee.

It returns a `KellyEvidence`: the adjusted Sharpe, the shrinkage, the DSR probability, the naive and adjusted Kelly, the multiple used, the leverage and what bound it (`binding`). `kelly_fraction_from_returns(returns, ...)` takes the excess-return series and computes the Sharpe, volatility, skew and kurtosis from it.

```python
import random
import statistics

from vietquant.fund.sizing import gz_cushion_scale, kelly_fraction_from_evidence

# a strategy with a per-period Sharpe of 0.1 (about 1.6 a year on daily data) over 500 periods and 1 % volatility
naive = kelly_fraction_from_evidence(0.1, 500, 0.01, shrink="none", fraction=0.5)
print("naive half Kelly:", naive.leverage)
e = kelly_fraction_from_evidence(0.1, 500, 0.01, n_trials=20, sr_variance=0.0004, fraction=0.5)
print("deflated, 20 trials:", round(e.adjusted_sharpe, 4), round(e.leverage, 3), "DSR", round(e.dsr, 3))
for method in ("bonferroni", "holm", "bhy"):
    h = kelly_fraction_from_evidence(0.1, 500, 0.01, n_trials=20, shrink=method, fraction=0.5)
    print(method, round(h.adjusted_sharpe, 4), round(h.leverage, 3))
d = kelly_fraction_from_evidence(0.1, 500, 0.01, n_trials=20, sr_variance=0.0004, fraction=1.0, drawdown_x=0.5, drawdown_probability=0.1)
print("capped for P(touch 50 %) <= 10 %:", round(d.fraction, 4), d.binding, round(d.leverage, 3))

# the best of 50 zero-skill strategies (250 periods each, seed 7)
rng = random.Random(7)
sharpes = []
for _ in range(50):
    r = [rng.gauss(0, 0.01) for _ in range(250)]
    sharpes.append(statistics.fmean(r) / statistics.stdev(r))
best = max(sharpes)
print("best Sharpe", round(best, 4),
      "naive half Kelly", round(kelly_fraction_from_evidence(best, 250, 0.01, shrink="none").leverage, 2),
      "deflated", kelly_fraction_from_evidence(best, 250, 0.01, n_trials=50, sr_variance=statistics.pvariance(sharpes)).leverage)
print([round(gz_cushion_scale(w, 100, 0.8), 2) for w in (100, 95, 90, 85, 80)])
```

```text
naive half Kelly: 5.0
deflated, 20 trials: 0.062 3.099 DSR 0.916
bonferroni 0.0297 1.484
holm 0.0297 1.484
bhy 0.0 0.0
capped for P(touch 50 %) <= 10 %: 0.4628 drawdown 2.868
best Sharpe 0.1151 naive half Kelly 5.76 deflated 0.0
[1.0, 0.75, 0.5, 0.25, 0.0]
```

(Run on 2026-12-11 with `uv run --no-sync python`.) Twenty tried strategies cut the edge from 0.1 to 0.062 per period and the half-Kelly leverage from 5.0 to 3.1; the Bonferroni and Holm haircuts cut it to 0.030, and the BHY haircut removes it entirely (with `M = 20` tests its multiplier `M·c(M)` is about 72, so the adjusted p-value reaches 1). The best of 50 zero-skill strategies has a Sharpe of 0.115 per period; naive half Kelly bets 5.8 times equity on it and the deflated sizing bets nothing. The deflation uses the dispersion of the trials' own Sharpe ratios, so it needs an honest count and variance of the trials; a count that omits the strategies you tried and dropped returns the bias to the estimate.

**Engine sizers.** `EvidenceKelly` is the same calculation as a `Sizer` (slot `sizers`, name `evidence_kelly`: `sizer_from_spec({"name": "evidence_kelly", "sharpe": 0.1, "n_obs": 500, "sigma": 0.01, "fraction": 0.5, "max_leverage": 1.0})`, or `EvidenceKelly.from_returns(returns, ...)`): it commits `leverage` of equity, capped at `max_leverage` (default 1) and sized to 0 when the adjusted edge is not positive. It is unsigned, like every sizer: give the Sharpe of the short side and `direction="short"` to short.

**Drawdown cushion.** Grossman and Zhou (1993) hold a risky amount proportional to the cushion `W − αM` of wealth `W` over a floor `α` times its running maximum `M`, which keeps the drawdown from the maximum below `1 − α` under continuous rebalancing and continuous paths. `gz_cushion_scale(wealth, running_max, alpha)` is that cushion over its largest value, `(W − αM)⁺ / ((1 − α) M)`: 1 at the maximum, 0 at the floor (the last line above: `α = 0.8`, wealth 100, 95, 90, 85 and 80 against a maximum of 100). `DrawdownCushion(inner, alpha=0.8)` (slot `sizers`, name `drawdown_cushion`; `inner` is any sizer or spec) multiplies the inner size by it. With `normalise=False` the function returns `(W − αM)⁺ / W`, and `μ/σ²` times `W` times it is the exact Grossman–Zhou risky amount (`gz_risky_allocation`). `DrawdownCushion` is stateful: its running maximum is the highest equity it has seen, updated when it sizes and by `observe(ctx)`, so call `observe` on every bar (a strategy that sizes only at entries sees only the equity at those moments and its cushion lags), and use a new instance per backtest or `reset()`. Gaps, costs and sizes that are set only at entries break the guarantee; a hard `MaxDrawdown` protection stays the last resort.

## Limits

- Estimation error dominates. Expected returns are plain sample means, which are noisy; prefer `min_variance`, `risk_parity` or `hrp` unless you supply a better forecast by overriding `OptimizedPortfolio.expected_returns` in a subclass.
- Returns are aligned by position, so bars must be synchronous across symbols. A symbol with fewer than `lookback + 1` bars or a constant price in the window is left out of that rebalance and sold if held. When the symbols left cannot hold `gross` under the position caps (`max_weight`, long-only or long/short; `max_assets` times `max_weight`; group upper bounds), the target is what the caps allow, the rest stays in cash and the rebalance records the uninvested weight as `cash_from_caps` in `result.records`; `max_turnover` then allows the trading forced by symbols that left. Group floors are not relaxed (a floor the remaining members cannot meet is infeasible), and caps that could not hold `gross` even with every symbol raise at the start of the run. An optimiser that fails (infeasible constraints, a solve that does not converge) stops the run with the rebalance date and the reason.
- The strategy's turnover penalty is measured against the previous *target* weights, not the drifted holdings.
- Everything is pure Python. In one run on a shared laptop with random 200-asset data and a Ledoit–Wolf covariance, `min_variance` took 0.08 s, `hrp` 0.5 s and `risk_parity` 3.2 s. At 20 and 50 assets every solve took under 0.02 s. Measure your own sizes before putting an optimiser in a loop.
- The factor model is a plain OLS regression per asset, with no shrinkage and no cross-sectional estimation. It assumes factor and specific returns are uncorrelated.
- Parametric VaR assumes normal returns.
- Not modelled: transaction-cost-aware sizing beyond the L1 turnover penalty and the hard turnover limit, factor-exposure constraints, foreign-ownership room, and T+n cash rules in `discrete_allocation` (it allocates one cash amount; the engine still decides what settles). Cardinality and minimum position are non-convex and solved by branch-and-bound or a heuristic, always labelled in `Allocation.notes`.
- `portfolio.dynamic` (section 12) solves the quadratic-cost problem for a constant `Σ`, `Λ`, `B`, Gaussian AR(1) signals and unconstrained positions; quadratic costs approximate a square-root impact only locally, and `optimized_portfolio` does not use it (the pipeline's `limits.partial` takes its rate).
- `kelly_fraction_from_evidence` shrinks only for selection (the trial count and the dispersion of the trials' Sharpe ratios); it does not model regime change, fat tails or an unstable volatility, and its drawdown bound is the GBM one.
- `mean_risk`: the LP measures are exact, but the dense simplex scales with the number of scenarios squared. Measured here (random one-factor data, NumPy installed): CVaR with 250 scenarios and 10 assets 0.07 s, 30 assets 0.3 s; CDaR 0.8 s; MAD 0.4 s. With `backend="python"` the 120-scenario, 10-asset CVaR took 0.12 s; expect minutes for thousands of scenarios and use fewer, more recent scenarios (`scenario_window`).
- `evar`, `gmd`, `ulcer`, `slpm`, `semi_variance` in `mean_risk`, `variance` and `std` outside plain `min_risk`, and `l2` / `tracking_error` combined with a scenario measure, use cutting planes: the result is labelled approximate, with the certified relative gap in `info["kelley_gap"]`. The loop aims for `kelley_tol` (default 1e-7); it also stops when the gap is within 5e-6 and no longer improving, or after `max_cuts` linear programmes. `converged` is `True` when the gap is at most 5e-6 (or `kelley_tol`, if larger). With many assets, shorts or `l2`, or fewer scenarios than assets, the gap can stay above that: `optimize` and `optimized_portfolio` then raise an error that states it (use fewer assets, more scenarios or a larger `max_cuts`).
- Scenario CVaR, MAD and drawdown optimisers fit the sample, so they inherit its noise: CVaR at 95% from 250 daily scenarios is decided by about twelve days. Risk budgeting on a piecewise-linear measure finds the optimum (`info["gap"]` bounds how far from it), but that optimum often sits on a kink where Euler contributions are not unique, so the shares of the measure's own gradient can differ from the budgets by a few percent or more (`info["rc_error"]`, noted in `notes`).
- Drawdowns are on the uncompounded cumulative-return path, which is what makes them linear; `drawdown_path(r, compounded=True)` measures the compounded one but the optimisers do not.

References: Ledoit and Wolf (2003, 2004), *Honey, I Shrunk the Sample Covariance Matrix*; Spinu (2013), *An Algorithm for Computing Risk Parity Weights*; López de Prado (2016), *Building Diversification Portfolios that Outperform Out of Sample*; He and Litterman (1999), *The Intuition Behind Black–Litterman Model Portfolios*.
References (sections 12 and 13): Gârleanu and Pedersen (2013), *Dynamic Trading with Predictable Returns and Transaction Costs*, *Journal of Finance* 68(6); Grossman and Zhou (1993), *Optimal Investment Strategies for Controlling Drawdowns*, *Mathematical Finance* 3(3); Bailey and López de Prado (2014), *The Deflated Sharpe Ratio*; Harvey and Liu (2015), *Backtesting*; MacLean, Thorp and Ziemba (2011), *The Kelly Capital Growth Investment Criterion*; Thorp (2006), *The Kelly Criterion in Blackjack, Sports Betting and the Stock Market*.
