---
description: "Run seven methods from recent papers on synthetic data: jump-model regimes, conformal VaR, factor tests, rough volatility and more."
---

# Tutorial 18: Research methods from the literature

You run seven methods from recent papers on synthetic data where the right answer is known: statistical jump-model regimes and their look-ahead trap, adaptive conformal Value-at-Risk through a volatility burst, a Diebold–Mariano forecast comparison, the Feng–Giglio–Xiu test of new factors, a cost-aware learned portfolio with random features and per-asset costs, rough volatility, and the CNN-transformer statistical-arbitrage allocator. Each section names its function, the command-line equivalent where there is one, and what the result does not show. The reference is [Research methods](../research-methods.md).

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (or an editable install of the repo); section 7 needs `pip install "vietquant[drl] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (PyTorch) and section 8 the R package. Run from the repository root, because section 2 reads `examples/lab/regime_study.json`. Everything is synthetic; about 30 minutes. Numbers below are from one run on macOS arm64 with Python 3.11; seeds fix them on one machine and library version.

## 1. Statistical jump-model regimes

A jump model (Aydınhan, Kolm, Mulvey and Shu, 2024) clusters exponentially weighted return and downside-risk features, paying a penalty `λ` for every switch, so regimes persist without a transition model. `train_end` fits the centroids on the past only; `online=True` labels each bar from data up to that bar.

```python
from datetime import datetime, UTC

from vietquant.data.spec import load_data
from vietquant.regimes import jump_regimes

data = load_data({"synthetic": {"symbols": ["IDX"], "periods": 3000, "seed": 21, "jump_intensity": 3}}).data
cut = datetime(2022, 12, 31, tzinfo=UTC)
online = jump_regimes(data, "IDX", jump_penalty=50, train_end=cut)
back = jump_regimes(data, "IDX", jump_penalty=50, train_end=cut, online=False)
for row in online.states.rows():
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
same = sum(a == b for a, b in zip(online.table["state"], back.table["state"])) / len(online.table)
print(f"trained on {online.n_train} bars; online agrees with the back-tracked path on {same:.1%} of bars")
```

```text
{'state': 0, 'n_train': 1132, 'share': 0.7753, 'mean_ret': 0.0019, 'vol': 0.0245, 'mean_spell': 226.4}
{'state': 1, 'n_train': 328, 'share': 0.2247, 'mean_ret': -0.0033, 'vol': 0.0268, 'mean_spell': 82.0}
trained on 1460 bars; online agrees with the back-tracked path on 91.3% of bars
```

State 0 is the calm, rising regime and state 1 the falling, more volatile one; a mean spell of 226 and 82 bars shows the penalty at work. `online=False` back-tracks the best path through the whole sample, which is look-ahead: it disagrees with what you could have known on 9% of bars. The same from the shell, on a bars file:

```bash
vietquant lab synth --symbols IDX --periods 1500 --seed 21 --out bars.csv
vietquant regime jump bars.csv --symbol IDX --penalty 50 --train-end 2021-06-30T00:00:00+00:00 --out jump.csv
head -3 jump.csv
vietquant regime jump bars.csv --symbol IDX --insample --out back.csv
```

```text
{"bars": 1500, "path": "bars.csv", "symbols": ["IDX"]}
ts,ret,state,p_state_0,p_state_1
2019-01-03T00:00:00Z,-0.010684422421802342,0,1.0,0.0
2019-01-04T00:00:00Z,0.013773673501330297,0,1.0,0.0
warning: --insample labels use the whole sample (look-ahead)
```

## 2. The jump model in the regime study

The regime study takes a `jump` block (see [Market regimes](../regimes.md#9-everything-at-once)) and adds the jump model next to the HMM: a probability panel with a back-tracked toggle, a states table and a transition matrix in the dashboard, and two rows per strategy in the look-ahead section. `examples/lab/regime_study.json` has the block:

```bash
vietquant regime study examples/lab/regime_study.json --json | python -c "
import json, sys
s = json.load(sys.stdin)
for r in s['lookahead']['rows']:
    if r['strategy'] == 'market':
        print(f\"{r['variant']:<17} look-ahead={r['look_ahead']!s:<5} sharpe={r['sharpe']:.3f}\")"
```

```text
rule_causal       look-ahead=False sharpe=-0.160
rule_full_sample  look-ahead=True  sharpe=-0.114
rule_same_bar     look-ahead=True  sharpe=-0.128
hmm_filtered      look-ahead=False sharpe=0.014
hmm_smoothed      look-ahead=True  sharpe=-0.037
jump_online       look-ahead=False sharpe=0.378
jump_insample     look-ahead=True  sharpe=0.976
```

Holding the index only in the calm jump-model state earns a Sharpe ratio of 0.38 with causal labels and 0.98 with the back-tracked path. The difference is pure look-ahead: the back-tracked path knows when each bear spell started. Only the causal row is a result; the dashboard marks the other in red.

## 3. Conformal Value-at-Risk and forecast tests

Adaptive conformal inference (Gibbs and Candès, 2021) updates the miss level after every observation, so coverage recovers when the distribution changes. The series below triples its volatility for 300 bars:

```python
import random
from pathlib import Path

from vietquant.stats import adaptive_conformal_var, diebold_mariano, oos_r2

rng = random.Random(7)
returns = [rng.gauss(0, 0.03 if 1000 <= t < 1300 else 0.01) for t in range(2000)]
Path("r.csv").write_text("ret\n" + "".join(f"{r}\n" for r in returns))  # for the shell below
for gamma in (0.0, 0.02):
    var = adaptive_conformal_var(returns, level=0.95, gamma=gamma, window=250, warmup=250)
    burst = [e for t, e in zip(var.table["t"], var.table["exceed"]) if 1000 <= t < 1100]
    print(f"gamma {gamma}: exceed rate {var.exceed_rate:.3f} overall, "
          f"{sum(burst) / len(burst):.2f} in the first 100 bars of the burst")

signal = [rng.gauss(0, 1) for _ in range(500)]
actual = [0.2 * s + rng.gauss(0, 1) for s in signal]
model = [0.2 * s for s in signal]
mean = [sum(actual[:t]) / t if t else 0.0 for t in range(500)]
dm = diebold_mariano(actual, model, mean)
print(f"R2 vs zero: model {oos_r2(actual, model):.3f}, running mean {oos_r2(actual, mean):.3f}")
print(f"DM statistic {dm.statistic:.2f}, p-value {dm.pvalue:.4f}")
```

```text
gamma 0.0: exceed rate 0.050 overall, 0.17 in the first 100 bars of the burst
gamma 0.02: exceed rate 0.051 overall, 0.05 in the first 100 bars of the burst
R2 vs zero: model 0.057, running mean -0.014
DM statistic -3.61, p-value 0.0003
```

Both versions hit 5% over the whole sample, but rolling historical VaR (`gamma = 0`) is breached on 17% of the first 100 burst days, while ACI stays at 5%. Out-of-sample `R²` is measured against a forecast of zero (Gu, Kelly and Xiu, 2020): the running historical mean scores below zero, and the Diebold–Mariano test prefers the model. With the same returns in `r.csv` (one `ret` column, written above), the shell gives the same VaR backtest:

```bash
vietquant methods conformal-var r.csv --level 0.95 --gamma 0.02
```

```text
{"exceed_rate": 0.05085714285714286, "expected": 0.050000000000000044, "gamma": 0.02, "kupiec_lr": 0.0269223842806241, "kupiec_pvalue": 0.8696678353509018, "level": 0.95, "n_scored": 1750}
```

`methods forecast-compare FILE --actual Y --a A --b B` does the same for two forecast columns. ACI guarantees the average miss rate, not coverage within a regime, and it does not make intervals narrow.

## 4. Testing new factors

Feng, Giglio and Xiu (2020) ask whether a candidate factor's risk price is non-zero once a zoo of controls is accounted for. Below, `copy` is control `h0` plus unpriced noise, and `new` is a priced factor the controls do not span:

```python
import random

from vietquant.portfolio import double_selection

rng = random.Random(4)
T, N, P, sd = 1000, 100, 10, 0.03
h = [[rng.gauss(0, sd) for _ in range(P)] for _ in range(T)]    # 10 control factors
u = [rng.gauss(0, sd) for _ in range(T)]
v = [rng.gauss(0, sd) for _ in range(T)]
copy = [h[t][0] + u[t] for t in range(T)]                       # mostly control h0, unpriced noise u
new = [v[t] for t in range(T)]                                  # a genuinely new, priced factor
bh = [[rng.gauss(1, 1) for _ in range(P)] for _ in range(N)]
bu = [rng.gauss(0, 1) for _ in range(N)]
bv = [rng.gauss(0, 1) for _ in range(N)]
mean = [sd**2 * (3 * bh[i][0] + 2 * bh[i][1] + 3 * bv[i]) for i in range(N)]
assets = [[mean[i] + sum(bh[i][k] * h[t][k] for k in range(P)) + bu[i] * u[t] + bv[i] * v[t]
           + rng.gauss(0, 0.02) for i in range(N)] for t in range(T)]
controls = {f"h{k}": [row[k] for row in h] for k in range(P)}

res = double_selection(assets, {"copy": copy, "new": new}, controls, seed=1)
print("inference:", res.inference, "| Newey-West lags:", res.lags)
for r in res.table.rows():
    print(f"{r['factor']:>4}: risk price {r['risk_price']:5.2f} (naive {r['naive_risk_price']:5.2f}), "
          f"se {r['se']:.2f}, p {r['pvalue']:.3f}, {r['n_selected']} controls")
boot = double_selection(assets, {"copy": copy, "new": new}, controls, inference="bootstrap",
                        n_boot=200, seed=1)
print("bootstrap se:", [round(s, 2) for s in boot.table["se"]])
```

```text
inference: asymptotic | Newey-West lags: 6
copy: risk price -1.33 (naive  0.34), se 1.04, p 0.198, 8 controls
 new: risk price  2.38 (naive  1.93), se 1.08, p 0.028, 7 controls
bootstrap se: [0.86, 1.14]
```

The copy is not significant once its twin control is in; the new factor is (true risk price 3). Standard errors follow the paper's Theorem 2 by default, with a Newey–West window of `⌊4 (T/100)^{2/9}⌋ = 6` periods; the moving-block bootstrap gives similar ones. `vietquant methods factor-test ASSETS --candidates F --controls F` runs the same test on CSV files with one column per asset or factor. A factor that "adds information" here has not been shown to be tradable.

## 5. A learned portfolio with random features and per-asset costs

`learn_portfolio` (Jensen, Kelly, Malamud and Pedersen, 2026) chooses the policy that maximises utility after trading costs. In this panel both tails of `carry` earn a premium, which no portfolio linear in the rank can capture, and ten names cost four times as much to trade:

```python
import random
from datetime import UTC, datetime, timedelta

from vietquant.portfolio import learn_portfolio
from vietquant.tables import Table

rng = random.Random(11)
start = datetime(2020, 1, 1, tzinfo=UTC)
cols = {"symbol": [], "ts": [], "carry": [], "fwd_ret_1": [], "illiquidity": []}
for t in range(400):
    for i in range(40):
        x = rng.gauss(0, 1)
        cols["symbol"].append(f"S{i:02d}")
        cols["ts"].append(start + timedelta(days=t))
        cols["carry"].append(x)
        cols["illiquidity"].append(4.0 if i < 10 else 1.0)  # the first ten names cost 4x to trade
        # both tails earn a premium: no linear rule in the rank can capture it
        cols["fwd_ret_1"].append(0.002 * (x * x - 1) + rng.gauss(0, 0.03))
panel = Table(cols)
cut = start + timedelta(days=280)
for p in (0, 8):
    fit = learn_portfolio(panel, ["carry"], train_end=cut, cost=0.005, random_features=p,
                          cost_scale="illiquidity", ridges=(1e-6, 1e-4), seed=3)
    test = fit.summary["test"]
    print(f"random features {p}: test utility {test['mean_utility']:.5f}, "
          f"net mean {test['mean_net']:.5f}, Sharpe {test['sharpe_net']:.2f}")
print(fit.notes[0], "|", fit.notes[2])
```

```text
random features 0: test utility -0.00033, net mean -0.00021, Sharpe -0.69
random features 8: test utility 0.00057, net mean 0.00220, Sharpe 1.95
8 random Fourier frequencies on ranked signals plus linear terms | quadratic cost scaled per asset by 'illiquidity'
```

Eight random Fourier frequencies (`sin` and `cos` of `ω'x`) let the policy buy both tails; the linear policy has nothing to learn. `cost_scale` multiplies the quadratic cost per asset and period, and the closed-form solution stays exact. The premium here is planted; on real data the random-feature map adds parameters that can overfit, so compare the test rows, and raise `ridges` with many features. `vietquant methods learn-portfolio PANEL --signals carry --train-end ISO --random-features 8 --cost-scale illiquidity` runs it on a CSV panel.

## 6. Rough volatility

The rough Bergomi model drives variance with a fractional process of Hurst exponent `H < 1/2`; realised volatility typically gives `H ≈ 0.1`. Simulate, then recover `H` from the log-volatility:

```python
import math
import random

from vietquant.synth import rough_bergomi_paths, roughness_exponent

for hurst in (0.1, 0.3):
    prices, variances = rough_bergomi_paths(3000, 1, random.Random(5), hurst=hurst)
    log_vol = [0.5 * math.log(v) for v in variances[0]]
    est = roughness_exponent(log_vol)
    print(f"simulated H = {hurst}: estimated H = {est.hurst:.3f}, final price {prices[0][-1]:.2f}")
```

```text
simulated H = 0.1: estimated H = 0.093, final price 103.60
simulated H = 0.3: estimated H = 0.298, final price 118.97
```

From the shell, `vietquant methods rough-bergomi --steps 3000 --hurst 0.1 --seed 5 --out rb.csv` writes the path and `vietquant methods roughness rb.csv --column variance` estimates `H` (0.093 again: scaling the log by ½ does not change `H`). Run the estimator on your own realised-volatility series to see how rough it is; it says nothing about what drives that roughness.

## 7. The CNN-transformer statistical-arbitrage allocator

Guijarro-Ordonez, Pelger and Zanotti (2026) learn the signal and the allocation of a residual statistical-arbitrage strategy jointly: a convolutional network and a transformer read each residual's recent cumulative path and output a weight, trained to maximise the Sharpe ratio net of costs. With `vietquant[drl]` installed:

```python
import random

from vietquant.rl.deep_statarb import deep_statarb
from vietquant.synth.models import factor_residual_returns

returns = factor_residual_returns(10, 500, random.Random(3), kappa=0.15)
result = deep_statarb(returns, train_end=350, epochs=150, lr=3e-3)
for sample in ("train", "test"):
    mine, ou = result.summary[sample], result.summary[f"benchmark_{sample}"]
    print(f"{sample}: network Sharpe {mine['sharpe_net']:.2f}, Avellaneda-Lee {ou['sharpe_net']:.2f}")
print(f"loss {result.loss[0]:.3f} -> {result.loss[-1]:.3f}, test turnover {result.summary['mean_turnover_test']:.2f}")
```

```text
train: network Sharpe 9.82, Avellaneda-Lee 4.52
test: network Sharpe 4.69, Avellaneda-Lee 6.40
loss 0.078 -> -0.619, test turnover 0.61
```

The network doubles the contrarian rule's Sharpe ratio on the training bars and loses to it on the test bars. That is the honest outcome on this data: the residuals are exactly Ornstein–Uhlenbeck, for which the contrarian rule is close to optimal, and the network overfits 260 training bars. Annualised Sharpe ratios this high come from synthetic residuals without borrow costs; they are not a forecast of anything. The `StatArb-v0` environment poses the same allocation as a reinforcement-learning problem.

## 8. From R

The R package wraps the same functions (`vq_jump_regimes`, `vq_conformal_var`, `vq_conformal_intervals`, `vq_forecast_compare`, `vq_double_selection`, `vq_learn_portfolio`, `vq_rough_bergomi`, `vq_roughness`; see [R](../r.md)):

```r
library(vietquant)
px <- vq_synthetic_bars("IDX", periods = 1500, seed = 21)
j <- vq_jump_regimes(px, "IDX", jump_penalty = 50, train_end = "2021-06-30T00:00:00+00:00")
print(j)
set.seed(7)
v <- vq_conformal_var(rnorm(2000, 0, 0.01), level = 0.95, gamma = 0.02)
cat(sprintf("exceed rate %.3f, Kupiec p %.3f\n", attr(v, "exceed_rate"), attr(v, "kupiec_pvalue")))
```

```text
<vq_jump_regimes> IDX: 2 states, penalty 50
  online labels; fitted on 911 bars up to 2021-06-30T00:00:00+00:00
 state n_train    share      mean_ret        vol mean_spell
     0     675 0.740944 -0.0004905004 0.02210213  225.00000
     1     236 0.259056  0.0062857775 0.03064629   78.66667
exceed rate 0.050, Kupiec p 0.956
```

`plot(j)` shades the price by state. Here the calm state is the one with lower volatility, not the one with higher returns: state 1 holds the volatile rallies of this path.

## What you have and have not shown

Each method recovered a planted answer on synthetic data: persistent regimes, coverage through a volatility burst, a forecast that beats the mean, a priced factor among redundant ones, a non-linear premium, the Hurst exponent of the simulator, and the limit of a deep allocator against a near-optimal rule. None of it was run on market data, and none of it is evidence of a tradable strategy. Use the causal variants, check the test rows, and treat look-ahead rows as a lesson.
