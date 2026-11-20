# Portfolio construction and risk

`vietquant.portfolio` turns a matrix of returns into portfolio weights and measures the risk of those weights. It has covariance estimators, seven optimisers with weight constraints, Black–Litterman, volatility and risk contributions, VaR and CVaR, and a time-series factor model. The `optimized_portfolio` strategy re-runs the same pipeline inside a backtest.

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
| `ledoit_wolf(rows, target="constant_correlation")` | Shrinkage covariance and its intensity `delta`. The target `"identity"` shrinks towards a scaled identity matrix. |
| `estimate_covariance(rows, method, **options)` | Dispatch by name: `sample`, `ewma`, `ledoit_wolf`, `ledoit_wolf_identity`. |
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

An `Allocation` has `weights`, `names`, `method`, `budget`, `objective`, `converged`, `kkt`, `iterations` and `cash`, and `as_dict()` gives `{name: weight}`. For the quadratic-programming methods (`min_variance`, `mean_variance`, `max_sharpe`), `kkt` is the residual of the optimality conditions, which the solver keeps near `1e-9` or below. It is `None` for the heuristics.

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

The heuristics (`equal_weight`, `inverse_volatility`, `risk_parity`, `hrp`) support only `budget` and per-asset bounds, which they enforce by water-filling after the fact. They raise on `max_gross`, a turnover penalty or short positions instead of ignoring them. `risk_parity` accepts only the long-only, fully invested default:

```python
optimize("risk_parity", shrunk, constraints=capped)
# ValueError: risk_parity supports only long-only, fully invested constraints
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
hrp                     0.39   0.169   -0.235      6.68
```

On this synthetic universe the optimisers differ by a few hundredths of a Sharpe ratio, which is within noise for four years of daily data. The clearest difference is turnover: the minimum-variance portfolio trades about twice as much as the others and pays more costs. Do not read the ranking as evidence that one optimiser works better. Use `turnover_penalty` (solver-based optimisers only) and `max_weight` to control trading and concentration, and test any choice with the validation methods in [methodology](methodology.md).

## Limits

- Estimation error dominates. Expected returns are plain sample means, which are noisy; prefer `min_variance`, `risk_parity` or `hrp` unless you supply a better forecast by overriding `OptimizedPortfolio.expected_returns` in a subclass.
- Returns are aligned by position, so bars must be synchronous across symbols. A symbol with fewer than `lookback + 1` bars or a constant price in the window is left out of that rebalance and sold if held.
- The strategy's turnover penalty is measured against the previous *target* weights, not the drifted holdings.
- Everything is pure Python. In one run on a shared laptop with random 200-asset data and a Ledoit–Wolf covariance, `min_variance` took 0.08 s, `hrp` 0.5 s and `risk_parity` 3.2 s. At 20 and 50 assets every solve took under 0.02 s. Measure your own sizes before putting an optimiser in a loop.
- The factor model is a plain OLS regression per asset, with no shrinkage and no cross-sectional estimation. It assumes factor and specific returns are uncorrelated.
- Parametric VaR assumes normal returns.
- Not modelled: transaction-cost-aware sizing beyond the L1 turnover penalty, sector or factor-exposure constraints, integer lots in the optimiser (the engine rounds to lots afterwards) and non-convex constraints such as a cardinality limit.

References: Ledoit and Wolf (2003, 2004), *Honey, I Shrunk the Sample Covariance Matrix*; Spinu (2013), *An Algorithm for Computing Risk Parity Weights*; López de Prado (2016), *Building Diversification Portfolios that Outperform Out of Sample*; He and Litterman (1999), *The Intuition Behind Black–Litterman Model Portfolios*.
