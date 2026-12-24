---
description: "Test a trained policy like any backtest: walk-forward, PBO, the deflated Sharpe ratio, stress scenarios and a selection-bias report."
---

# Tutorial 15: Validating RL strategies

You test a trained policy the way you would test any backtested strategy, with more care, because a learning algorithm is very good at finding luck. You walk it forward through time with the CLI and from Python, measure how likely your best configuration is to be an overfit with CSCV, the probability of backtest overfitting (PBO) and the deflated Sharpe ratio, stress it across scenarios and cost and latency perturbations, split its returns by market regime, and tune its hyperparameters with a report on how optimistic the winner's score is. The reference for the functions used here is [Reinforcement learning](../rl.md#validation).

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (or an editable install of the repo). Everything runs on the standard library and synthetic data. Run the commands from the repository root, because the example configs are read from `examples/rl/`. About 40 minutes. The data are simulations, so the results test the validation tools and show how a weak policy looks under them; they are not evidence about any market.

## 1. Walk-forward: retrain and test on successive folds

A single train/test split gives one number. Walk-forward trains on a window, tests on the bars right after it (with an embargo gap), moves forward and repeats, then stitches the disjoint test periods into one out-of-sample curve. `examples/rl/walk_forward.json` retrains a `linear_q` agent on a rolling 400-bar window and tests it on the next 150 bars, with 2 bars of embargo, on 1,500 synthetic bars. The agent trains on random 60-bar episodes (`episode_length` and `random_start` in the env config), but each test is one episode over the whole 150-bar window, so every one of the 1,050 test bars is in the stitched curve once.

```bash
vietquant rl walk-forward examples/rl/walk_forward.json --export /tmp/wf
```

```text
walk-forward: vietquant/Trading-v0, agent linear_q, 7 folds
  linear_q               mean fold return -0.1365  stitched -0.6569
  buy_and_hold           mean fold return -0.0030  stitched -0.1069
  flat                   mean fold return +0.0000  stitched +0.0000
exported 2 tables
```

`folds.csv` has one row per fold and policy, `comparison.csv` one row per policy. The agent loses more than buy and hold in the stitched curve (-66% against -11%). The same from Python, which also gives you the paired comparison against the first baseline:

```python
import copy, json
from pathlib import Path
from vietquant.rl.validation import run_walk_forward

config = json.loads(Path("examples/rl/walk_forward.json").read_text())

def show(result):
    for row in result.comparison.rows():
        d = row["diff_mean"]
        print(f"{row['policy']:13s} folds {row['folds']}  mean fold {row['mean_fold_return']:+.4f}  stitched {row['stitched_return']:+.4f}  "
              + ("" if d is None else f"diff {d:+.4f}  p={row['diff_pvalue']:.3f}  win {row['win_rate']:.2f}"))

result = run_walk_forward(config, base_dir="examples/rl")
show(result)
print(result.config)
print([(f["fold"], f["test_start"][:10], round(f["total_return"], 3)) for f in result.folds if f["policy"] == "linear_q"])
```

```text
linear_q      folds 7  mean fold -0.1365  stitched -0.6569  diff -0.1335  p=0.134  win 0.14
buy_and_hold  folds 7  mean fold -0.0030  stitched -0.1069  
flat          folds 7  mean fold +0.0000  stitched +0.0000  diff +0.0030  p=0.935  win 0.57
{'train_bars': 400, 'test_bars': 150, 'step': 150, 'embargo': 2, 'anchored': False, 'retrain': True, 'episodes': 60, 'seed': 0, 'n_folds': 7}
[(0, '2020-02-07', -0.237), (1, '2020-07-06', -0.118), (2, '2020-12-03', -0.005), (3, '2021-05-02', -0.17), (4, '2021-09-29', -0.015), (5, '2022-02-26', -0.134), (6, '2022-07-26', -0.276)]
```

The agent is 13.4 points per fold behind buy and hold and beats it in one fold of seven, yet the paired bootstrap p-value is 0.134: on seven folds whose returns swing this much, even a large average gap cannot be told from noise. The fold list shows every fold losing, from -0.5% to -27.6%. That is what a learner looks like when the data have no structure to find: it trades on noise and pays the costs.

With `retrain` off, the agent trained on fold 0 is frozen and tested on every fold, which measures how fast a fixed policy decays (`anchored` grows the training window instead of rolling it):

```python
frozen = copy.deepcopy(config)
frozen["walk_forward"]["retrain"] = False
show(run_walk_forward(frozen, base_dir="examples/rl"))
```

```text
linear_q      folds 7  mean fold -0.1864  stitched -0.7735  diff -0.1834  p=0.001  win 0.00
buy_and_hold  folds 7  mean fold -0.0030  stitched -0.1069  
flat          folds 7  mean fold +0.0000  stitched +0.0000  diff +0.0030  p=0.935  win 0.57
```

Frozen, the agent trained on fold 0 loses to buy and hold in every fold and ends at -77%, 18.3 points per fold behind (p = 0.001): a fixed policy fitted to one window of noise keeps paying for it. The retrained and frozen variants are two different results from the same data, which is the point of the next section. Do not choose between them after looking.

## 2. How many things did you try? CSCV, PBO and the deflated Sharpe ratio

When you pick the best of many configurations, the winner's Sharpe ratio is inflated by the selection. Combinatorially Symmetric Cross-Validation (Bailey, Borwein, López de Prado and Zhu, 2017) cuts time into blocks, picks the best configuration on half of them, and ranks it on the other half, over every split. **PBO** is the share of splits where the in-sample winner lands in the lower half out of sample. The **deflated Sharpe ratio** (DSR) discounts the winner's Sharpe for the number of configurations tried. Build 14 candidate rules on two synthetic markets, one with no drift and one with a strong trend:

```python
import random
from datetime import UTC, datetime

import vietquant.rl as rl
import vietquant.synth as sy
from vietquant.rl import policies, validation
from vietquant.rl.trading import TradingEnv

def market(spec_name, seed, n_steps=1000, **overrides):
    spec = sy.preset(spec_name, n_steps=n_steps, **overrides)
    rng = random.Random(seed)
    path = sy.sample_scenario(spec, rng).simulate(rng, 1)[0]
    return sy.to_market_data(path, ["SYN"], datetime(2020, 1, 1, tzinfo=UTC), rng=random.Random(seed + 1))

def candidates(env):
    out = {}
    for fast in (5, 10, 20):
        for slow in (30, 50, 100, 200):
            out[f"sma_{fast}_{slow}"] = policies.sma_trend(env, fast, slow)
    out["momentum"] = policies.momentum(env)
    out["buy_and_hold"] = policies.buy_and_hold(env)
    return out

for label, data in (("random walk", market("trend", 3, params={"mu": 0.0, "sigma": 0.2})),
                    ("trending", market("trend", 3))):
    env = TradingEnv(data, symbol="SYN", commission_bps=2, slippage_bps=1)
    returns = validation.policy_returns(env, candidates(env), seed=0)
    report = validation.overfitting_report(returns, n_splits=10)
    d = report.to_dict()
    print(label, "| configs", d["n_trials"], "| selected", d["selected"], "| PBO", round(d["pbo"], 3),
          "| annual Sharpe", round(d["annualized_sharpe"], 2), "| E[max SR] (daily)", round(d["expected_max_sharpe"], 4),
          "| DSR", None if d["deflated_sharpe"] is None else round(d["deflated_sharpe"], 3))
    print("   degradation", {k: (None if v is None else round(v, 3)) for k, v in report.cscv.degradation.items()})
```

```text
random walk | configs 14 | selected sma_20_30 | PBO 0.444 | annual Sharpe 0.63 | E[max SR] (daily) 0.0342 | DSR 0.568
   degradation {'slope': -0.623, 'intercept': 0.009, 'r_squared': 0.137, 'prob_oos_loss': 0.619}
trending | configs 14 | selected sma_5_200 | PBO 0.405 | annual Sharpe 3.69 | E[max SR] (daily) 0.0403 | DSR 1.0
   degradation {'slope': -0.858, 'intercept': 0.423, 'r_squared': 0.663, 'prob_oos_loss': 0.0}
```

Read the two lines side by side:

- **No edge.** The best of 14 rules on a driftless random walk shows an annualised Sharpe of 0.63, which looks like a strategy. PBO of 0.44 says the in-sample winner was in the lower half out of sample in 44% of splits, close to the 50% expected for a selection among unskilled configurations. The in-sample/out-of-sample regression has a negative slope (-0.62) and the out-of-sample performance of the winner is negative 62% of the time. The DSR of 0.57 says the Sharpe does not stand clear of what the best of 14 unskilled rules would show (a DSR above 0.95 is the usual bar).
- **A real edge.** On the trending market the winner has a Sharpe of 3.7 and a DSR of 1.0, and the out-of-sample loss probability is 0. PBO is still 0.41, which looks contradictory but is not: PBO is about ranking, and on a trending market all the moving-average rules profit, so which one comes first is close to arbitrary. PBO measures how reliable the *choice* is, DSR and `prob_oos_loss` whether the chosen one makes money. Read them together.

For your own agents, collect the per-step returns of every configuration you tried (agents, hyperparameters, reward variants) with `validation.policy_returns(env, {name: policy}, seed=...)` on a single evaluation period, and pass them to `overfitting_report`. The count of configurations must be every one you tried, including the ones you discarded.

## 3. Robustness across scenarios

The test above used one simulated market. `evaluate_robustness` plays policies on markets simulated from the stress presets of [`vietquant.synth`](../synth.md), several draws each, with every policy on the same draws. Train a small agent on a default synthetic market and compare it with two rules on five scenarios:

```python
import vietquant.rl as rl
from vietquant.rl import policies, robustness

train = rl.make("vietquant/Trading-v0", commission_bps=2, slippage_bps=1, episode_length=120, random_start=True)
agent = rl.make_agent("linear_q", train, alpha=0.05)
agent.learn(train, episodes=200, seed=1)

factory = robustness.stress_env_factory("vietquant/Trading-v0", commission_bps=2, slippage_bps=1)
result = robustness.evaluate_robustness(
    factory,
    {
        "buy_and_hold": lambda env: policies.buy_and_hold(env),
        "sma_trend": lambda env: policies.sma_trend(env),
        "linear_q": lambda env: agent.policy(),
    },
    ["crash", "vol_spike", "liquidity_drought", "trend", "mean_reverting"],
    n_draws=10,
    seed=0,
)
for row in result.table.rows():
    print(f"{row['policy']:13s} {row['scenario']:18s} mean {row['mean']:7.3f}  cvar {row['cvar']:7.3f}  worst {row['worst']:7.3f}")
print()
for row in result.summary.rows():
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
print("rank stability", round(result.rank_stability, 3))
```

```text
buy_and_hold  crash              mean  -0.052  cvar  -0.234  worst  -0.244
buy_and_hold  vol_spike          mean   0.077  cvar  -0.267  worst  -0.425
buy_and_hold  liquidity_drought  mean  -0.037  cvar  -0.300  worst  -0.301
buy_and_hold  trend              mean   0.800  cvar   0.463  worst   0.393
buy_and_hold  mean_reverting     mean   0.005  cvar  -0.105  worst  -0.109
sma_trend     crash              mean   0.041  cvar  -0.404  worst  -0.527
sma_trend     vol_spike          mean  -0.050  cvar  -0.341  worst  -0.367
sma_trend     liquidity_drought  mean  -0.007  cvar  -0.223  worst  -0.231
sma_trend     trend              mean   0.702  cvar   0.354  worst   0.301
sma_trend     mean_reverting     mean  -0.307  cvar  -0.497  worst  -0.498
linear_q      crash              mean   0.021  cvar  -0.127  worst  -0.238
linear_q      vol_spike          mean  -0.032  cvar  -0.242  worst  -0.269
linear_q      liquidity_drought  mean  -0.103  cvar  -0.420  worst  -0.502
linear_q      trend              mean  -0.009  cvar  -0.173  worst  -0.248
linear_q      mean_reverting     mean  -0.008  cvar  -0.276  worst  -0.449

{'policy': 'buy_and_hold', 'mean': 0.159, 'worst_scenario_mean': -0.052, 'cvar': -0.241, 'worst': -0.425, 'rank_mean': 1.6, 'rank_std': 0.8, 'rank_worst': 3.0}
{'policy': 'sma_trend', 'mean': 0.076, 'worst_scenario_mean': -0.307, 'cvar': -0.412, 'worst': -0.527, 'rank_mean': 2.0, 'rank_std': 0.894, 'rank_worst': 3.0}
{'policy': 'linear_q', 'mean': -0.026, 'worst_scenario_mean': -0.103, 'cvar': -0.28, 'worst': -0.502, 'rank_mean': 2.4, 'rank_std': 0.49, 'rank_worst': 3.0}
rank stability -0.05
```

`mean` is the average total return over the 10 draws, `cvar` the mean of the worst 20% of draws and `worst` the single worst one. Buy and hold wins on average (+0.16) because the presets have mostly non-negative drift. The learned agent is hardly better than staying out of the market: it does not exploit the `trend` scenario (-0.009 against +0.80), and its worst scenario is `liquidity_drought` (-0.10), where costs are five times higher. The trend rule's worst scenario is `mean_reverting` (-0.31), the case its logic is wrong for.

**Rank stability** is the mean Spearman correlation between the policy rankings of different scenarios: it is -0.05 here, so the ordering of the three policies is unrelated from one scenario to the next, and no policy dominates. A single scenario would have crowned a different winner. For randomised stress rather than fixed presets, `robustness.random_scenarios(n, seed=...)` draws volatility, drift, jump and cost levels and feeds the same function.

One parameter at a time, with `sensitivity_curve`:

```python
curve = robustness.sensitivity_curve(
    factory, lambda env: policies.sma_trend(env), "crash", "jump_intensity", [0, 4, 8, 16], n_draws=10, seed=0
)
for row in curve.rows():
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
```

```text
{'value': 0, 'n': 10, 'mean': -0.078, 'std': 0.181, 'cvar': -0.3, 'worst': -0.314}
{'value': 4, 'n': 10, 'mean': 0.047, 'std': 0.271, 'cvar': -0.295, 'worst': -0.37}
{'value': 8, 'n': 10, 'mean': 0.041, 'std': 0.371, 'cvar': -0.404, 'worst': -0.527}
{'value': 16, 'n': 10, 'mean': -0.063, 'std': 0.282, 'cvar': -0.397, 'worst': -0.418}
```

With 10 draws, the standard deviation of a draw is 0.2 to 0.4, so the mean's standard error is about 0.06 to 0.12: the apparent hump in the mean is within noise, while the worst case does deteriorate as jumps get more frequent. Use more draws before reading a curve.

## 4. Cost, latency and the worst case

`stress_evaluator` and `adversarial_stress` search a box of perturbations (a cost multiplier, a decision latency in bars) for the worst case, from the corners of the box and a local search:

```python
import random
from datetime import UTC, datetime

import vietquant.synth as sy

rng = random.Random(3)
path = sy.sample_scenario(sy.preset("vol_spike", n_steps=500), rng).simulate(rng, 1)[0]
data = sy.to_market_data(path, ["SYN"], datetime(2020, 1, 1, tzinfo=UTC), rng=random.Random(4))
evaluate = robustness.stress_evaluator(factory, lambda env: policies.sma_trend(env), data, seeds=(0,))
worst = robustness.adversarial_stress(evaluate, {"cost_multiplier": (1.0, 20.0), "latency": (0, 3)}, budget=20, seed=0)
print(worst["params"], round(worst["value"], 4), worst["evaluations"])
print("baseline (cost x1, latency 0):", round(evaluate({"cost_multiplier": 1.0, "latency": 0}), 4))
```

```text
{'cost_multiplier': 20.0, 'latency': 1} -0.085 20
baseline (cost x1, latency 0): 0.1207
```

On this market the trend rule earns +12.1% at the base cost and loses 8.5% with costs twenty times higher and one bar of latency. That is a stress test, not a forecast: costs at 20 times the assumption are a deliberately hostile corner, and the search reports the worst case it found, which can only be an upper bound on the true worst case.

## 5. Regimes: where does the return come from?

An average hides which market states pay. `regime_conditioned_metrics` splits one episode's per-step returns by the causal regime label available at each decision (from [`vietquant.regimes`](../regimes.md)):

```python
from vietquant.rl.trading import TradingEnv

env = TradingEnv(data, symbol="SYN", commission_bps=2, slippage_bps=1)
table = robustness.regime_conditioned_metrics(env, policies.sma_trend(env), data, "SYN", seed=0)
for row in table.rows():
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
```

```text
{'regime': 'range_quiet', 'steps': 130, 'share': 0.2832, 'mean_return': 0.0012, 'volatility': 0.0112, 'sharpe': 1.6318, 'hit_rate': 0.5077, 'total_return': 0.1527}
{'regime': 'range_volatile', 'steps': 71, 'share': 0.1547, 'mean_return': -0.0008, 'volatility': 0.0221, 'sharpe': -0.5973, 'hit_rate': 0.4789, 'total_return': -0.0735}
{'regime': 'trend_quiet', 'steps': 112, 'share': 0.244, 'mean_return': -0.0008, 'volatility': 0.0113, 'sharpe': -1.1239, 'hit_rate': 0.5, 'total_return': -0.0924}
{'regime': 'trend_volatile', 'steps': 42, 'share': 0.0915, 'mean_return': 0.0016, 'volatility': 0.0287, 'sharpe': 0.9089, 'hit_rate': 0.4762, 'total_return': 0.0536}
{'regime': 'unclassified', 'steps': 104, 'share': 0.2266, 'mean_return': 0.0009, 'volatility': 0.0078, 'sharpe': 1.8805, 'hit_rate': 0.4712, 'total_return': 0.0974}
```

The total return is made in `range_quiet` (+15.3%) and `unclassified` (the regime classifier's warm-up, 23% of the bars); a trend rule loses 9.2% in `trend_quiet`, a state its name would suggest it should like. Each regime has 42 to 130 steps, so these are descriptions of one path, not significant differences. Use the table to ask where a policy is exposed, then test that with a scenario in section 3.

## 6. Tuning with a selection-bias report

Hyperparameter search is the most common source of an unreported multiple-testing problem. `vietquant rl tune` runs grid, random, successive-halving or Hyperband search and attaches a selection report to the result. `examples/rl/tune.json` runs Hyperband over the learning rate and clip range of PPO on the Almgren–Chriss liquidation environment, with training and validation seeds kept apart.

```bash
vietquant rl tune examples/rl/tune.json --export /tmp/tune
```

```text
hyperband: 49 configs, 69 evaluations, total budget 4230 episodes
best score -360.4 with {"lr": 0.011159568945832412, "clip": 0.3}
  n_configs: 49
  best_score: -360.4
  score_std_across_configs: 18.2
  expected_max_null: -349
  sharpe: 1.381
  sharpe_basis: excess_over_reference
  psr_zero: 1
  dsr: 1
  bootstrap_optimism: 1.092
  corrected_score: -361.5
  pvalue_bonferroni: 0.0196
exported 1 tables
```

The score here is a negative cost, so read the report accordingly. `bootstrap_optimism` is the estimated amount by which picking the best of 49 flatters its score (1.09, so the corrected score is -361.5). `pvalue_bonferroni` is the winner's paired p-value against random actions multiplied by the number of configurations: 0.0196, so the winner still beats the random-action baseline after correcting for 49 tries. Because every raw return of a cost objective is negative, `sharpe`, `psr_zero` and `dsr` are computed on the per-episode excess over the reference policy (`sharpe_basis: excess_over_reference`): a Sharpe of 1.4 for the winner's advantage over random actions, which survives the deflation for 49 trials (dsr 1). That says the winner is better than random actions, not that it is better than the Almgren–Chriss schedule. `expected_max_null` (-349) is the best score to expect by luck alone if all 49 configurations were equally skilled: their mean score plus the expected maximum of 49 draws with the observed spread (18.2). The winner's -360.4 does not exceed it, so its lead over the average configuration is no larger than selection among equals would produce; the tuning found a configuration that beats random actions, not clearly a better learning rate. The `trials.csv` export lists every evaluation (`trial, config, bracket, rung, budget, score, seconds, params`).

To see what the report is for, give it an objective with no skill at all: 50 configurations whose "score" is the annualised Sharpe of pure noise.

```python
import json, random, statistics
from vietquant.rl.tune import Uniform, random_search, run_tune

def noise(params, budget, seed):
    rng = random.Random(f"{params['x']:.12f}")
    returns = [rng.gauss(0.0, 1.0) for _ in range(250)]
    return {"score": statistics.fmean(returns) * 15.87, "returns": returns}   # ~ annualised Sharpe of N(0, 1) noise

null = random_search(noise, {"x": Uniform(0.0, 1.0)}, n_trials=50, budget=1, seed=0)
print({k: round(v, 3) if isinstance(v, float) else v for k, v in null.selection.items()})
```

```text
{'n_configs': 50, 'best_score': 1.899, 'score_std_across_configs': 0.914, 'expected_max_null': 2.174, 'sharpe': 0.126, 'sharpe_basis': 'returns', 'psr_zero': 0.977, 'dsr': 0.454, 'bootstrap_optimism': 0.218, 'corrected_score': None, 'corrected_score_reason': 'the score is not the mean episode return, so the bootstrap optimism (in return units) cannot be subtracted from it'}
```

The best of 50 noise strategies shows an annualised Sharpe of 1.9 and a probabilistic Sharpe ratio against zero of 0.98, which taken alone looks significant. The best score to expect by luck from 50 equally skilled configurations (their mean score, 0.09, plus the expected maximum of 50 draws with this spread) is 2.17, above the winner's score; and the deflated Sharpe ratio is 0.45, well under 0.95. That is the signature of selection, not skill. There is no corrected score here: the bootstrap optimism (0.22) is measured in return units, and this score is an annualised Sharpe, so subtracting one from the other would mean nothing. Always report the number of configurations behind a result, and confirm the winner on fresh seeds or later data.

## What to take away

- One split is one draw. Walk-forward, several scenarios and several seeds turn a result into a distribution, and a paired difference with an interval tells you whether it is separable from noise.
- Report how many things you tried. PBO, the deflated Sharpe ratio and the tuning selection report all depend on it, and each of them reduces an impressive winner to what it is when the winner is the best of many.
- Stress tests show sensitivity to the *assumed* dynamics. They do not prove anything about a real market.

## Next steps

- [Reinforcement learning](../rl.md): every validation and robustness function, the walk-forward config keys and the tuning methods.
- [Tutorial 14: Offline RL and off-policy evaluation](14-offline-rl-and-ope.md): evaluating a policy from logged data, with its own failure modes.
- [Tutorial 17: Execution and deployment](17-rl-execution-and-deployment.md): taking a policy through the event runtime.
- [Tutorial 11: A machine-learning pipeline](11-ml-pipeline.md): purged walk-forward validation for supervised models.
- [Methodology](../methodology.md): the honesty rules behind these tests.
