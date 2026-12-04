---
description: "Compare covariance estimators and portfolio optimisers, read the risk decomposition and run an optimized strategy."
---

# Tutorial 10: Portfolio optimization

You estimate covariance matrices for a synthetic universe, compare five ways of turning them into weights (minimum variance, risk parity, hierarchical risk parity, maximum Sharpe and Black–Litterman), break a portfolio's risk into asset and factor contributions, stress it, and then backtest the `optimized_portfolio` strategy against `inverse_volatility` and record both runs in the experiment registry. The reference for the functions is `vietquant.portfolio`; the strategy parameters are in [Configuration](../configuration.md#strategy).

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.3.2"` (or an editable install of the repo). The portfolio module needs only the standard library. Run the commands from the repository root, because the example configs are read from `examples/lab/`. About 35 minutes. All data is synthetic.

Run the numbered blocks in order, in one script or one session. Later blocks reuse names defined earlier.

## 1. Create a universe and split it in time

Ten synthetic equities in three sectors, 1,008 daily bars. You estimate on the first 756 returns and keep the last 251 aside to see how each portfolio behaved afterwards:

```python
from datetime import UTC, datetime

import vietquant as vq
from vietquant import portfolio as pf

SYMBOLS = [f"EQ{i:02d}" for i in range(10)]
_, bars = vq.synthetic_universe(SYMBOLS, start=datetime(2019, 1, 1, tzinfo=UTC), periods=1008, seed=5, n_sectors=3)
data = vq.MarketData.from_bars(bars)
prices = [[float(c) for c in data.series(s, "close")[1]] for s in SYMBOLS]
rows = pf.returns_from_prices([list(r) for r in zip(*prices, strict=True)])
train, test = rows[:756], rows[756:]
print(len(rows), "daily returns,", len(SYMBOLS), "assets;", len(train), "to estimate,", len(test), "held out")
```

```text
1007 daily returns, 10 assets; 756 to estimate, 251 held out
```

`rows[t][i]` is the simple return of asset `i` on day `t`. The estimators take this row-major matrix. They return per-period (daily) covariances, so multiply volatilities by `sqrt(252)` to annualise.

## 2. Estimate a covariance matrix

`estimate_covariance` dispatches by name: `sample`, `ewma` (RiskMetrics decay), `ledoit_wolf` (shrinks towards a constant-correlation target) and `ledoit_wolf_identity` (shrinks towards a scaled identity):

```python
def avg_corr(corr):
    n = len(corr)
    return (sum(map(sum, corr)) - n) / (n * n - n)


for method in ("sample", "ewma", "ledoit_wolf", "ledoit_wolf_identity"):
    cov = pf.estimate_covariance(train, method)
    corr, vols = pf.cov_to_corr(cov)
    print(f"{method:22s} mean vol={sum(vols) / len(vols) * 252**0.5:.3f}  average correlation={avg_corr(corr):.3f}")
cov, delta = pf.ledoit_wolf(train)
print("Ledoit-Wolf shrinkage intensity:", round(delta, 3))
```

```text
sample                 mean vol=0.290  average correlation=0.283
ewma                   mean vol=0.286  average correlation=0.257
ledoit_wolf            mean vol=0.290  average correlation=0.283
ledoit_wolf_identity   mean vol=0.291  average correlation=0.277
Ledoit-Wolf shrinkage intensity: 0.214
```

With 756 observations of 10 assets the four estimates agree closely, and the Ledoit–Wolf intensity is modest. The constant-correlation target keeps each variance and the average correlation, so it matches the sample on both numbers and moves only the individual pairs. Shrinkage matters when the window is short compared with the number of assets. Test that directly: every 21 days, estimate on the previous 63 returns, build the minimum-variance portfolio, hold it for 21 days and measure the realised volatility:

```python
import statistics as st

LOOKBACK = 63
for method in ("sample", "ewma", "ledoit_wolf", "ledoit_wolf_identity"):
    realised, top_weight = [], []
    for t in range(LOOKBACK, len(rows) - 21, 21):
        estimate = pf.estimate_covariance(rows[t - LOOKBACK : t], method)
        alloc = pf.minimum_variance(estimate, pf.Constraints(), names=SYMBOLS)
        top_weight.append(max(alloc.weights))
        realised += pf.portfolio_returns(alloc.weights, rows[t : t + 21])
    print(f"{method:22s} realised vol={st.stdev(realised) * 252**0.5:.4f}  mean largest weight={st.fmean(top_weight):.3f}")
```

```text
sample                 realised vol=0.1321  mean largest weight=0.474
ewma                   realised vol=0.1340  mean largest weight=0.458
ledoit_wolf            realised vol=0.1317  mean largest weight=0.467
ledoit_wolf_identity   realised vol=0.1341  mean largest weight=0.332
```

The differences in realised volatility are small on this universe, and the sample estimate is not worse than the shrunk ones. The universe is simple (one market factor, three sectors and ten assets), and one draw cannot rank the estimators. What is visible is that identity shrinkage spreads the weights: the largest position falls from about 47% to 33%. Use the comparison as a template for your own data, not as a verdict.

## 3. Compare optimisers

All optimisers return an `Allocation` with `weights`, `names`, the solver status and, for the quadratic-programming methods, the KKT residual. Use the Ledoit–Wolf covariance and the sample mean returns of the estimation window. Expected returns are noisy, so `max_sharpe` is the least reliable of the five:

```python
mu = pf.mean_returns(train)
capped = pf.Constraints(long_only=True, upper=0.4)
allocs = {
    "equal_weight": pf.equal_weight(SYMBOLS),
    "inverse_vol": pf.inverse_volatility(cov, names=SYMBOLS),
    "min_variance": pf.minimum_variance(cov, capped, names=SYMBOLS),
    "risk_parity": pf.risk_parity(cov, names=SYMBOLS),
    "hrp": pf.hierarchical_risk_parity(cov, names=SYMBOLS),
    "max_sharpe": pf.max_sharpe(cov, mu, constraints=capped, names=SYMBOLS),
}
print(f"{'':14s}" + " ".join(f"{s[-2:]:>6s}" for s in SYMBOLS) + "  vol_fit  vol_held")
for name, alloc in allocs.items():
    w = alloc.weights
    held = pf.portfolio_returns(w, test)
    print(f"{name:14s}" + " ".join(f"{x:6.3f}" for x in w)
          + f"  {pf.portfolio_volatility(w, cov) * 252**.5:7.3f}  {st.stdev(held) * 252**.5:8.3f}")
for name in ("min_variance", "risk_parity", "hrp"):
    shares = pf.risk_contributions(allocs[name].weights, cov)
    print(f"{name:13s} share of risk, smallest/largest: {min(shares):.3f} / {max(shares):.3f}")
print("min_variance converged:", allocs["min_variance"].converged, "KKT residual:", allocs["min_variance"].kkt)
```

```text
                  00     01     02     03     04     05     06     07     08     09  vol_fit  vol_held
equal_weight   0.100  0.100  0.100  0.100  0.100  0.100  0.100  0.100  0.100  0.100    0.176     0.180
inverse_vol    0.129  0.171  0.100  0.094  0.098  0.109  0.107  0.083  0.054  0.056    0.155     0.159
min_variance   0.254  0.400  0.029  0.060  0.021  0.137  0.098  0.000  0.000  0.000    0.126     0.132
risk_parity    0.138  0.175  0.090  0.099  0.091  0.110  0.107  0.081  0.056  0.052    0.154     0.157
hrp            0.194  0.240  0.101  0.081  0.087  0.098  0.080  0.062  0.034  0.022    0.142     0.144
max_sharpe     0.154  0.098  0.000  0.000  0.059  0.037  0.381  0.195  0.076  0.000    0.169     0.177
min_variance  share of risk, smallest/largest: 0.000 / 0.352
risk_parity   share of risk, smallest/largest: 0.100 / 0.100
hrp           share of risk, smallest/largest: 0.042 / 0.169
min_variance converged: True KKT residual: 6.0308745844506184e-18
```

Read the columns as follows. `vol_fit` is the volatility the optimiser expected with the estimation window's covariance, and `vol_held` is what the same weights produced on the 251 days it had not seen. They are close for every method, so the covariance was a fair guide here.

- **Minimum variance** has the lowest volatility, and concentrates: 40% in `EQ01` (the cap) and zero in three names. A cap is how you keep it from putting everything in the quietest asset.
- **Risk parity** gives every asset a 10% share of risk (both ends of the printed range are 0.100), so low-volatility assets get larger weights. Its weights are close to inverse volatility's here.
- **HRP** clusters assets by correlation and splits risk down the tree. It needs no matrix inversion, and its risk shares (4% to 17%) are more uneven than risk parity's.
- **Maximum Sharpe** follows the sample means, so it holds a few names, with 38% in `EQ06`, and its volatility is higher than that of the other optimised portfolios. It is only as good as its return forecasts.

## 4. Add a view with Black–Litterman

Black–Litterman starts from the returns that would make a given portfolio optimal (the equilibrium or prior returns, `π = δ Σ w_mkt`) and moves them towards your views. The synthetic universe has no market capitalisations, so use equal weights as the stand-in market portfolio. The view is that `EQ03` outperforms `EQ07` by 10% a year:

```python
n = len(SYMBOLS)
market = [1 / n] * n
prior = pf.black_litterman(cov, market, risk_aversion=2.5)
view = [[1.0 if i == 3 else (-1.0 if i == 7 else 0.0) for i in range(n)]]
post = pf.black_litterman(cov, market, risk_aversion=2.5, tau=0.05, views_p=view, views_q=[0.10 / 252])

print("annual returns, prior :", [round(x * 252, 3) for x in prior.equilibrium])
print("annual returns, posterior:", [round(x * 252, 3) for x in post.mu])
long_only = pf.Constraints(long_only=True)
w_prior = pf.mean_variance(cov, prior.mu, risk_aversion=2.5, constraints=long_only, names=SYMBOLS)
w_post = pf.mean_variance(post.cov, post.mu, risk_aversion=2.5, constraints=long_only, names=SYMBOLS)
print("weights, prior    :", [round(x, 3) for x in w_prior.weights])
print("weights, posterior:", [round(x, 3) for x in w_post.weights])
```

```text
annual returns, prior : [0.044, 0.034, 0.075, 0.066, 0.072, 0.059, 0.06, 0.084, 0.135, 0.143]
annual returns, posterior: [0.046, 0.03, 0.071, 0.091, 0.064, 0.056, 0.062, 0.05, 0.13, 0.142]
weights, prior    : [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
weights, posterior: [0.111, 0.09, 0.089, 0.263, 0.074, 0.095, 0.099, 0.0, 0.092, 0.087]
```

Without views the optimiser returns the market weights, which is the point of the prior. With the view, the weight of `EQ03` rises from 10% to 26%, and the weight of `EQ07` falls to zero. Other assets move a little because they are correlated with the two in the view. `tau` scales the uncertainty of the prior, and `omega` (not given here, so it defaults to the He–Litterman choice) sets how much you trust the view. Both matter as much as the view itself.

## 5. Decompose and stress risk

Risk contributions say which holdings drive volatility. A factor model says which sources of return do. `fit_factor_model` regresses every asset on the factors you give it. Build three from the universe itself: the equal-weighted market return, and two sector spreads (sector return minus market). The synthetic generator assigns sector `i % 3` to asset `i`, which you use here to build the spreads:

```python
w = pf.risk_parity(cov, names=SYMBOLS).weights
market_factor = [sum(r) / len(r) for r in train]


def sector_spread(k):
    members = [i for i in range(n) if i % 3 == k]
    return [sum(r[i] for i in members) / len(members) - m for r, m in zip(train, market_factor, strict=True)]


factors = {"market": market_factor, "sector0": sector_spread(0), "sector1": sector_spread(1)}
columns = {s: list(c) for s, c in zip(SYMBOLS, zip(*train, strict=True), strict=True)}
model = pf.fit_factor_model(columns, factors)

print("R-squared per asset:", [round(x, 2) for x in model.r_squared])
print("market betas       :", [round(r[0], 2) for r in model.exposures])
dec = model.decompose(w)
print(f"volatility {dec.total_variance**0.5 * 252**0.5:.4f}; factor share of variance {dec.factor_share:.3f}")
print("portfolio exposures:", {k: round(v, 3) for k, v in dec.exposures.items()})
print("factor contributions to variance:", {k: round(v / dec.total_variance, 3) for k, v in dec.factor_contributions.items()})
```

```text
R-squared per asset: [0.35, 0.43, 0.57, 0.46, 0.65, 0.45, 0.48, 0.74, 0.78, 0.71]
market betas       : [0.54, 0.52, 0.92, 0.83, 1.13, 0.68, 0.77, 1.34, 1.4, 1.86]
volatility 0.1618; factor share of variance 0.885
portfolio exposures: {'market': 0.876, 'sector0': 0.049, 'sector1': 0.082}
factor contributions to variance: {'market': 0.895, 'sector0': 0.001, 'sector1': -0.011}
```

The risk-parity portfolio has a market beta of about 0.88 against the equal-weighted market, and the market factor explains 90% of its variance. The sector exposures are small and the specific (stock-specific) part is about 12%. Equal risk contribution per asset is not equal risk per factor: ten stocks that share a market factor are far from ten independent risks.

A stress test applies a shock to factors. With `conditional=True`, the unshocked factors also move, to their conditional mean given the shock, so factors that are correlated in the data move together:

```python
for shocks in ({"market": -0.10}, {"market": -0.10, "sector0": -0.05}):
    for conditional in (False, True):
        result = model.stress(w, shocks, conditional=conditional)
        print(shocks, "conditional" if conditional else "plain      ", round(result.portfolio_return, 4),
              {k: round(v, 3) for k, v in result.factor_moves.items()})

series = pf.portfolio_returns(w, train)
print("historical VaR/CVaR 95%:", round(pf.historical_var(series, 0.95), 4), round(pf.historical_cvar(series, 0.95), 4))
print("parametric VaR/CVaR 95%:", round(pf.parametric_var(w, cov, level=0.95), 4), round(pf.parametric_cvar(w, cov, level=0.95), 4))
```

```text
{'market': -0.1} plain       -0.0876 {'market': -0.1, 'sector0': 0.0, 'sector1': 0.0}
{'market': -0.1} conditional -0.0862 {'market': -0.1, 'sector0': -0.001, 'sector1': 0.017}
{'market': -0.1, 'sector0': -0.05} plain       -0.09 {'market': -0.1, 'sector0': -0.05, 'sector1': 0.0}
{'market': -0.1, 'sector0': -0.05} conditional -0.0867 {'market': -0.1, 'sector0': -0.05, 'sector1': 0.04}
historical VaR/CVaR 95%: 0.0148 0.0187
parametric VaR/CVaR 95%: 0.0159 0.02
```

A 10% market fall costs the portfolio 8.8%, which is its market exposure times the shock. Specific returns are assumed to be zero in a stress, and alphas are not included. VaR and CVaR are positive one-day losses. The parametric versions assume normal returns, so they sit close to the historical ones on this synthetic data and would not on real data with fat tails.

## 6. Backtest `optimized_portfolio` against `inverse_volatility`

`optimized_portfolio` re-estimates the covariance every `rebalance_every` bars from the last `lookback` returns, runs the chosen optimiser and rebalances. It reads only closed bars, and orders fill at the next bar like every other strategy. This config uses minimum variance on the Ledoit–Wolf covariance, with a 30% cap per asset, 5 bps commission and 2 bps slippage:

<!-- file: examples/lab/backtest_optimized.json -->
```json
{
  "title": "Min-variance portfolio (Ledoit-Wolf) · synthetic equities",
  "data": {
    "synthetic": {
      "symbols": ["EQ00", "EQ01", "EQ02", "EQ03", "EQ04", "EQ05", "EQ06", "EQ07", "EQ08", "EQ09"],
      "periods": 1008,
      "seed": 5,
      "n_sectors": 3,
      "start": "2019-01-01T00:00:00Z"
    }
  },
  "strategy": {
    "name": "optimized_portfolio",
    "params": {
      "optimizer": "min_variance",
      "covariance": "ledoit_wolf",
      "lookback": 126,
      "rebalance_every": 21,
      "max_weight": 0.3,
      "gross": 0.95
    }
  },
  "account": {"initial_cash": "1000000"},
  "costs": {"commission_bps": "5"},
  "slippage": {"model": "fixed_bps", "bps": "2"},
  "benchmark": "EQ00"
}
```

`examples/lab/backtest_inverse_vol.json` is the same file with the `inverse_volatility` strategy (window 126, rebalance every 21 bars). Run both:

```python
import json
from pathlib import Path

configs = {}
runs = {}
for name in ("optimized", "inverse_vol"):
    path = Path(f"examples/lab/backtest_{name}.json")
    configs[name] = json.loads(path.read_text())
    runs[name] = vq.run_backtest_config(configs[name], base_dir=path.parent)

print(f"{'':12s}{'sharpe':>8s}{'vol':>8s}{'return':>9s}{'max_dd':>9s}{'turnover':>10s}{'fills':>7s}")
for name, run in runs.items():
    p, t = run.summary["performance"], run.summary["trading"]
    print(f"{name:12s}{p['sharpe']:8.2f}{p['volatility']:8.3f}{p['total_return']:9.1%}{p['max_drawdown']:9.1%}{t['turnover']:10.1f}{run.summary['fills']:7d}")
```

```text
              sharpe     vol   return   max_dd  turnover  fills
optimized       1.20   0.118    72.0%   -20.0%       6.4    313
inverse_vol     0.95   0.141    64.4%   -29.7%       3.2    414
```

Minimum variance has the lower volatility and drawdown, and a higher Sharpe ratio in this draw. It also turns over twice as much, because its weights move more between rebalances, and the 5 bps commission and the slippage are in these numbers. One path proves nothing, so repeat on other seeds with the same two configs:

```python
import copy

print("seed  vol(opt) vol(inv)  sharpe(opt) sharpe(inv)")
for seed in range(1, 7):
    out = {}
    for name, cfg in configs.items():
        cfg = copy.deepcopy(cfg)
        cfg["data"]["synthetic"]["seed"] = seed
        out[name] = vq.run_backtest_config(cfg).summary["performance"]
    o, i = out["optimized"], out["inverse_vol"]
    print(f"{seed:4d}  {o['volatility']:8.3f} {i['volatility']:8.3f}  {o['sharpe']:10.2f} {i['sharpe']:10.2f}")
```

```text
seed  vol(opt) vol(inv)  sharpe(opt) sharpe(inv)
   1     0.169    0.190       -0.09       0.20
   2     0.116    0.125        1.00       0.67
   3     0.115    0.134        0.07       0.01
   4     0.149    0.156        1.41       1.51
   5     0.118    0.141        1.20       0.95
   6     0.156    0.181       -0.40      -0.05
```

Minimum variance has the lower volatility in all six draws, which is what it optimises. Its Sharpe ratio is higher in three of six. The lower volatility is a property of the method; the Sharpe advantage is not established. The same configs run from the CLI: `vietquant lab backtest examples/lab/backtest_optimized.json --html optimized.html`.

## 7. Record both runs and compare them

The experiment registry is one SQLite file. It stores each run's config, a hash of the config, the code version, a fingerprint of the data and the metrics. Point it at a file for this tutorial:

```bash
rm -f tutorial10.db
export VIETQUANT_EXPERIMENTS=tutorial10.db
```

`log_backtest` records a finished run together with the config that made it. Pass `base_dir` when the config reads relative files, so the run can be re-executed later:

```python
from vietquant.experiments import log_backtest

for name in ("optimized", "inverse_vol"):
    logged = log_backtest(runs[name], configs[name], name=name, tags=["tutorial-10"], base_dir="examples/lab")
    print(name, logged.id, logged.status, round(logged.metrics["sharpe"], 3))
```

```text
optimized bb6fcc6b60a9 ok 1.204
inverse_vol c8626a8dd791 ok 0.951
```

Your run ids differ from the ones printed here; use yours in the commands below. List the registry, then compare the two runs side by side. `exp compare` prints one row per field and, for two runs, a `delta` column (second minus first). The output below keeps the rows that matter:

```bash
vietquant exp ls
```

```text
id            created (UTC)        kind      status  name         sharpe    secs  tags
c8626a8dd791  2026-11-20 03:35:32  backtest  ok      inverse_vol  0.950814  -     tutorial-10
bb6fcc6b60a9  2026-11-20 03:35:32  backtest  ok      optimized    1.20434   -     tutorial-10
```

```bash
vietquant exp compare c8626a8dd791 bb6fcc6b60a9 | grep -E "^(field|name|config_hash|data_fingerprint|param.strategy.optimizer|metric.(sharpe|volatility|max_drawdown|total_return|trade_turnover))"
```

```text
field                            c8626a8dd791                                       bb6fcc6b60a9                                       delta
name                             inverse_vol                                        optimized                                          -
config_hash                      bbc6a894cce3                                       a2e386b9ef54                                       -
data_fingerprint                 24bf330d6175                                       24bf330d6175                                       -
param.strategy.optimizer         -                                                  min_variance                                       -
metric.max_drawdown              -0.2974                                            -0.199969                                          0.0974311
metric.max_drawdown_duration     407                                                305                                                -102
metric.sharpe                    0.950814                                           1.20434                                            0.253528
metric.total_return              0.643954                                           0.719667                                           0.0757132
metric.trade_turnover            3.20641                                            6.44295                                            3.23654
metric.volatility                0.141353                                           0.118497                                           -0.0228557
```

The two runs have different config hashes and the same data fingerprint, so the difference comes from the strategy and not from the data. The full output also lists every strategy parameter, such as `lookback` for one run and `window` for the other, so a changed setting does not go unnoticed.

`exp reproduce` re-runs the stored config and diffs every stored metric:

```bash
vietquant exp reproduce bb6fcc6b60a9
```

```text
run bb6fcc6b60a9: REPRODUCED
  metrics compared   35
  config hash match  True
  data match         True
```

It compares all 35 stored metrics. A match proves that the code and data still produce the same numbers on this machine, nothing more. If the code or data changed, each differing metric is listed with the stored and the re-run value. `vietquant exp show <id>` prints a run in full, and `vietquant exp rm <id>` deletes it from the registry. Remove the tutorial's registry file when you are done:

```bash
rm -f tutorial10.db
```

## What is and is not modelled

- **Estimators and optimisers:** sample, EWMA and Ledoit–Wolf covariances; equal weight, inverse volatility, minimum variance, mean–variance, maximum Sharpe, risk parity and HRP with bounds, budget, gross and turnover constraints (where the method supports them); Black–Litterman; a time-series OLS factor model with stress tests; historical and normal VaR and CVaR.
- **Backtest:** the strategy rebalances to target weights with the engine's costs, slippage and next-bar timing. The turnover penalty is measured against the previous target weights, not the drifted holdings.
- **Estimation error:** returns are aligned by position, so bars must be synchronous across symbols. Expected returns are plain sample means, so prefer the covariance-only methods unless you supply a better signal. The estimators assume independent observations, and a window of 126 days is short for ten or more assets.
- **Not included:** transaction-cost-aware optimisation beyond the turnover penalty, sector or tracking-error constraints, cross-sectional factor models, and any real market capitalisation for Black–Litterman.
- **Registry:** `exp reproduce` covers backtest, regime and RL configs. Artifacts are recorded by path and hash, not copied.
- Everything here is a simulation on synthetic prices, not evidence that any method works on a real market.

## Next steps

- [Configuration](../configuration.md#strategy): the `optimized_portfolio` parameters.
- [Tutorial 5: Market regimes](05-market-regimes.md): gate a portfolio strategy by regime.
- [Tutorial 11: A machine-learning pipeline](11-ml-pipeline.md): the next tutorial, which logs its own runs in the same registry.
- [Methodology](../methodology.md): what the simulators model and how to report results.
