---
description: "Price options with reference pricers, hedge under costs against Black-Scholes rules and learn American exercise against a binomial tree."
---

# Tutorial 13: Deep hedging and derivatives

You price options with the reference pricers (Black–Scholes, implied volatility, a binomial tree, Longstaff–Schwartz), hedge a short call under transaction costs with rule baselines, train a hedger with the cross-entropy method and compare it with them, and then treat early exercise of an American put as a learning problem judged against the tree and LSM. The references for the functions used here are [Derivatives pricing](../derivatives.md), [Synthetic markets](../synth.md) and [Reinforcement learning](../rl.md).

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (or an editable install of the repo). Everything here runs on the standard library and on synthetic paths, so no extra is needed. Run the commands from the repository root, because the example configs are read from `examples/rl/`. About 30 minutes. The results are simulations: they test algorithms against a known data-generating process and say nothing about a real option book. The tutorial reports the cases where the learned policy does not beat the rule, which is the usual outcome.

## 1. Price an option and recover its volatility

```python
from vietquant.derivatives import bs_delta, bs_gamma, bs_price, bs_vega, implied_vol

S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.03, 0.2
print(round(bs_price(S, K, T, R, SIG, kind="call"), 4), round(bs_price(S, K, T, R, SIG, kind="put"), 4))
print(round(bs_delta(S, K, T, R, SIG), 4), round(bs_gamma(S, K, T, R, SIG), 5), round(bs_vega(S, K, T, R, SIG), 4))

c = bs_price(S, K, T, R, SIG)
print(round(implied_vol(c, S, K, T, R), 10))
print(round(implied_vol(bs_price(S, 110, 0.5, R, 0.35, kind="put"), S, 110, 0.5, R, kind="put"), 10))
```

```text
9.4134 6.458
0.5987 0.01933 38.6668
0.2
0.35
```

A one-year at-the-money call costs 9.41, the put 6.46, and the delta of the call is 0.60. `implied_vol` inverts the price (Newton steps inside a bracket, bisection as a fallback) and returns the 0.20 and 0.35 that generated the prices. A price outside the no-arbitrage bounds raises `ValueError` instead of returning a number.

## 2. American exercise: the binomial tree and LSM

The American put is worth more than the European one because it can be exercised early. A Cox–Ross–Rubinstein tree gives the value and the exercise boundary; Longstaff–Schwartz Monte Carlo fits the exercise rule from simulated paths and prices it on independent ones.

```python
from vietquant.derivatives import crr_price, crr_tree, lsm_price

eu = crr_price(S, K, T, R, SIG, kind="put", steps=500, style="european")
am = crr_tree(S, K, T, R, SIG, kind="put", steps=500)
print(round(eu, 4), round(bs_price(S, K, T, R, SIG, kind="put"), 4), round(am.price, 4), round(am.delta, 4))
print([None if b is None else round(b, 2) for b in am.boundary[::100]])

res = lsm_price(S, K, T, R, SIG, kind="put", n_steps=50, n_train=5000, n_test=20000, seed=1)
print(round(res.price, 3), round(res.stderr, 3), round(res.in_sample, 3))
```

```text
6.454 6.458 6.7411 -0.4264
[None, 78.41, 80.11, 82.46, 85.87, 100.0]
6.742 0.058 6.629
```

The European tree matches the closed form to 0.004 (6.454 against 6.458), the American put is worth 6.741, and the exercise boundary climbs from about 78 near the start to the strike at maturity: the put is exercised once the stock falls below the boundary. LSM, with 50 exercise dates, gives 6.742 ± 0.058, consistent with the tree. Its `in_sample` value (6.629) is below the out-of-sample price here, a reminder that a single LSM estimate is noisy to the order of its standard error. These are the known answers that the two environments below are judged against.

## 3. The hedging environment

`vietquant/Hedging-v0` has the agent sell options, receive the model premium and hedge with the underlying at `n_steps` dates, paying proportional costs. The observation is `time_to_maturity`, `log_moneyness` and the current `hedge`; the action is the stock holding as a fraction of the option notional. Check the contract and look at the spaces:

```bash
vietquant rl check vietquant/Hedging-v0
```

```text
vietquant/Hedging-v0: contract OK
  observation: 3 values
  action: box(1)
  speed: 184,549 steps/s over 21 random steps
```

The step reward telescopes: the cumulative profit and loss of an episode equals terminal wealth minus the option payoff, whatever the intermediate marks. Build the environment used in `examples/rl/hedging.json` (21 daily rebalances of a one-month at-the-money call, 20 basis points of cost) and evaluate the rule baselines on 300 episodes:

```python
import vietquant.rl as rl
from vietquant.rl import hedging

env = rl.make("vietquant/Hedging-v0", model="gbm", n_steps=21, cost=0.002, reward="mean_variance")
print(env.describe()["params"])

policies = hedging.baseline_policies(env)
print(sorted(policies))
for name, policy in policies.items():
    r = hedging.evaluate_hedger(env, policy, episodes=300, seed=1000)
    print(f"{name:16s} mean {r['mean_pnl']:7.3f}  std {r['std_pnl']:6.3f}  cvar5 {r['cvar']:7.3f}  cost {r['mean_cost']:6.3f}  turnover {r['mean_turnover']:6.2f}")
```

```text
{'model': 'gbm', 'options': [['call', 100.0, 1.0]], 'maturity': 0.08333333333333333, 'n_steps': 21, 'cost': 0.002, 'reward': 'mean_variance', 'premium': 2.3029744678024286}
['bs_delta', 'leland', 'no_hedge', 'whalley_wilmott']
no_hedge         mean   0.126  std  3.489  cvar5  10.237  cost  0.000  turnover   0.00
bs_delta         mean  -0.470  std  0.444  cvar5   1.501  cost  0.479  turnover   1.90
whalley_wilmott  mean -0.354  std  0.666  cvar5   1.685  cost  0.302  turnover   1.01
leland           mean -0.461  std  0.439  cvar5   1.384  cost  0.464  turnover   1.82
```

`mean` and `std` are the terminal profit and loss including the premium, `cvar5` is the expected loss in the worst 5% of episodes (a positive number is a loss). Not hedging has the best mean but a standard deviation of 3.5 and a tail loss of 10.2. Delta hedging cuts the standard deviation eight-fold, and pays 0.48 in costs to do it. Whalley–Wilmott's no-trade band cuts turnover by about half and the cost by a third, and accepts a wider spread. Leland's adjusted delta is about the same as plain delta here. This is the cost–risk trade-off that a learned hedger has to beat, not just match.

Before trusting a hedging environment, check that the delta hedge converges in the frictionless limit. With zero cost, the error of discrete delta hedging shrinks like one over the square root of the number of dates:

```python
for n_steps in (5, 21, 84):
    env0 = rl.make("vietquant/Hedging-v0", model="gbm", n_steps=n_steps, cost=0.0, reward="pnl")
    r = hedging.evaluate_hedger(env0, hedging.baseline_policies(env0)["bs_delta"], episodes=300, seed=1000)
    print(f"n_steps {n_steps:3d}  mean {r['mean_pnl']:7.4f}  std {r['std_pnl']:6.4f}")
```

```text
n_steps   5  mean -0.0246  std 0.7858
n_steps  21  mean  0.0088  std 0.4121
n_steps  84  mean -0.0024  std 0.2317
```

The mean is zero within sampling error, as it must be when the premium is the model price, and the standard deviation falls by about 1.9 for each fourfold increase in dates (the theory says 2). The environment's accounting is therefore consistent with the pricing module.

## 4. Train a hedger and compare

`examples/rl/hedging.json` trains a cross-entropy-method hedger (a linear policy searched by a population of 24 candidates) on 3,840 episodes with a mean-variance reward, and tests it on 200 held-out episodes against all four baselines.

```bash
vietquant rl run examples/rl/hedging.json --html hedging.html
```

```text
Deep hedging · CEM hedger for a short call with 0.2% costs: vietquant/Hedging-v0, agent cem
trained 3840 episodes: mean return -15.78 (first 192) -> -1.956 (last 192)
out-of-sample, 200 episodes (reference bs_delta):
  agent                mean     -1.07  CI [-1.232, -0.9132]  diff -0.3662 (p=0.002)
  bs_delta             mean   -0.7033  CI [-0.7934, -0.6141]
  whalley_wilmott      mean   -0.7537  CI [-0.8696, -0.6376]  diff -0.05036 (p=0.358)
  leland               mean    -0.694  CI [-0.7782, -0.6083]  diff +0.009336 (p=0.348)
  no_hedge             mean    -12.24  CI [-14.24, -10.47]  diff -11.54 (p=0.002)
agent does not beat bs_delta: -0.3662, p=0.002
agent does not beat whalley_wilmott: -0.3159, p=0.002
agent does not beat leland: -0.3755, p=0.002
agent beats no_hedge: +11.17, p=0.002
warning: Simulated results on caller-supplied or synthetic data; not evidence of tradable performance, venue rules or execution quality.
warning: The agent does not beat bs_delta (mean difference -0.3662, paired p = 0.002).
warning: The agent does not beat whalley_wilmott (mean difference -0.3159, paired p = 0.002).
warning: The agent does not beat leland (mean difference -0.3755, paired p = 0.002).
```

The reward here is the mean-variance utility, so "mean" is not profit and loss. The training curve improves from -15.8 to -2.0, and the agent crushes not hedging (+11.2). It does not beat the analytic hedgers: it ends 0.37 below `bs_delta` with a paired p-value of 0.002, and the three analytic rules are statistically indistinguishable from each other at 200 episodes. Look at what it learned, in profit-and-loss terms, with the same evaluator as before:

```python
import json
from pathlib import Path

import vietquant as vq

config = json.loads(Path("examples/rl/hedging.json").read_text())
exp = vq.run_rl_experiment(config)
env = rl.make("vietquant/Hedging-v0", model="gbm", n_steps=21, cost=0.002, reward="mean_variance")
r = hedging.evaluate_hedger(env, exp.agent.policy(), episodes=300, seed=1000)
print(f"cem   mean {r['mean_pnl']:7.3f}  std {r['std_pnl']:6.3f}  cvar5 {r['cvar']:7.3f}  cost {r['mean_cost']:6.3f}  turnover {r['mean_turnover']:6.2f}")
```

```text
cem   mean  -0.366  std  0.842  cvar5   2.010  cost  0.361  turnover   1.29
```

The CEM hedger found a cheaper, looser hedge: turnover 1.29 against 1.90 and a lower cost, but a standard deviation of 0.84, almost twice the delta hedge's, and a worse 5% tail (2.01 against 1.50). A linear policy of three features cannot represent the delta's non-linear dependence on moneyness and time, which the baselines compute directly. Two things you could try, neither run here, each to be judged with the same table: pass `bs_delta_feature` in the environment config so the observation includes the reference delta, or use a neural agent (`ppo`, `torch:*`, `sb3:*`; see the agent catalog in the [guide](../rl.md#agents)). Whatever you try, it has to beat `bs_delta` on out-of-sample episodes, not on its training curve.

The dashboard written to `hedging.html` renders the learning curve, the comparison with its intervals and a test rollout; `--export DIR` writes the tables behind it (`learning_curve`, `evaluation`, `comparison`, `test_rollout`, `action_distribution`) as CSV.

## 5. American exercise as optimal stopping

`vietquant/AmericanOption-v0` poses early exercise as a two-action problem: at each date `continue` or `exercise`. The reward is the discounted payoff on the exercise date, so a policy's mean return is a lower bound on the option price, up to Monte Carlo error. The observation holds `time_to_maturity`, `moneyness` and `can_exercise`. The baselines are the rules from section 2: `lsm` (fitted on independent training paths), `binomial_boundary`, `never` (the European option) and `exercise_immediately`.

```python
from vietquant.rl import optimal_stopping as ost

env = rl.make("vietquant/AmericanOption-v0")
print(env.describe()["observation"])
print(env.describe()["action"])
print("european", round(ost.european_price(env), 3), " binomial (American, 500 steps)", round(ost.binomial_price(env), 3))

result = rl.compare_policies(env, ost.baseline_policies(env), episodes=2000, seed=1_000_000, baseline="lsm")
for row in result.rows():
    interval = f"[{row['ci_low']:6.3f}, {row['ci_high']:6.3f}]" if row["distinct_episodes"] > 1 else "one path"
    print(f"{row['policy']:22s} {row['mean_return']:6.3f}  {interval}")
```

```text
{'size': 3, 'names': ['time_to_maturity', 'moneyness', 'can_exercise']}
{'type': 'discrete', 'n': 2, 'names': ['continue', 'exercise']}
european 5.166  binomial (American, 500 steps) 5.784
lsm                     6.013  [ 5.702,  6.322]
exercise_immediately    0.000  one path
never                   5.485  [ 5.118,  5.861]
binomial_boundary       6.086  [ 5.771,  6.377]
```

The defaults are a put with strike 100, rate 6% and 50 exercise dates. The reference prices are 5.166 (European, closed form) and 5.784 (tree, exercise on the environment's 50 dates). The Monte Carlo means of 2,000 episodes bracket them with intervals of about ±0.3: `never` 5.49 against 5.17, `lsm` 6.01 and `binomial_boundary` 6.09 against 5.78 (the intervals contain the reference prices). Exercising at once, whatever the price, earns nothing for an at-the-money option; all its episodes are the same, so it has no interval. Because the three rules see the same 2,000 paths, their differences have much smaller noise than their levels.

Now let a tabular Q-learner find the exercise rule from the observation alone:

```bash
vietquant rl run examples/rl/american_option.json
```

```text
Optimal stopping · American put, tabular Q vs LSM and the binomial boundary: vietquant/AmericanOption-v0, agent q_learning
trained 5000 episodes: mean return 1.188 (first 250) -> 3.542 (last 250)
out-of-sample, 400 episodes (reference lsm):
  agent                mean      4.58  CI [3.819, 5.425]  diff -0.729 (p=0.006)
  lsm                  mean     5.309  CI [4.637, 5.994]
  binomial_boundary    mean     5.386  CI [4.76, 6.063]  diff +0.07655 (p=0.402)
  never                mean     4.901  CI [4.1, 5.714]  diff -0.4077 (p=0.122)
agent does not beat lsm: -0.729, p=0.006
agent does not beat binomial_boundary: -0.8056, p=0.006
agent does not beat never: -0.3213, p=0.222
warning: Simulated results on caller-supplied or synthetic data; not evidence of tradable performance, venue rules or execution quality.
warning: The agent does not beat lsm (mean difference -0.729, paired p = 0.006).
warning: The agent does not beat binomial_boundary (mean difference -0.8056, paired p = 0.006).
warning: The agent does not beat never (mean difference -0.3213, paired p = 0.222).
```

The learner climbs from 1.2 to 3.5 during training and reaches 4.58 on the held-out episodes, far above exercising at once (0 in the table above) but 0.73 below LSM with p = 0.006, and not distinguishable from `never`. (The 400 test episodes are different draws from the 2,000 above, so the levels of the rules differ between the two tables; only the paired differences within one table are comparable.) A plausible reason, not tested here, is that eight bins per observation dimension are too coarse to locate the exercise boundary, while LSM and the tree get their edge from structure the learner has to discover. Try more bins, a neural agent, or `exercise_every` greater than 1 (a Bermudan option, fewer decisions) and judge each by the same paired comparison.

## What to take away

- Reference prices are the test of the environments, and of your own code: the tree reproduces Black–Scholes, delta hedging converges at the theoretical rate, and Monte Carlo returns of the rule baselines bracket the reference prices.
- A learned hedger or exercise rule has to beat the analytic rule out of sample on paired episodes, with an interval. Here it did not, in both problems. The baselines are not easy to beat when the model behind them is the true model: the learner's potential edge is in markets where the model is wrong (Heston or Merton dynamics through `model=`, costs the formula ignores).
- Everything is synthetic. A hedger tuned on GBM paths says little about hedging a real book.

## Next steps

- [Derivatives pricing](../derivatives.md) and [Synthetic markets](../synth.md): the pricers, the generators and the calibration functions.
- [Reinforcement learning](../rl.md): the full environment and agent catalog, risk-sensitive agents (`cvar_pg`, `mean_variance_pg`, `exp_utility_q`) that fit hedging objectives.
- [Tutorial 15: Validating RL strategies](15-validating-rl-strategies.md): tune the hedger with a selection-bias report and stress it.
- [Methodology](../methodology.md): the honesty rules behind the baselines and paired tests.
