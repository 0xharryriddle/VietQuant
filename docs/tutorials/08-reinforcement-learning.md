---
title: "Tutorial 8: Reinforcement learning"
description: "Check the trading environments from the command line, train an agent and evaluate it against baselines on out-of-sample episodes."
---

# Tutorial 8: Reinforcement learning

You check the trading environments from the command line, drive one by hand to see exactly when orders fill, evaluate rule baselines, train a reference agent on one period and test it on another, wrap observations, compare execution and market-making policies in the order-book simulator, run a whole experiment from one config, connect the environments to Gymnasium and add an environment of your own. The reference for every function used here is [Reinforcement learning](../rl.md).

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (or an editable install of the repo); step 9 also needs the optional extra, `pip install "vietquant[rl] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`. Run the commands from the repository root, because the example configs are read from `examples/lab/`. About 40 minutes. Everything runs on synthetic data. The results are simulations, not evidence of tradable performance, and the tutorial reports the cases where an agent does not beat a baseline, which is the common outcome.

## 1. List and check the environments

```bash
vietquant rl envs
```

```text
vietquant/AmericanOption-v0: American/Bermudan exercise as optimal stopping, with LSM and binomial baselines.
  observation (3): time_to_maturity, moneyness, can_exercise
  action: 2 discrete (continue, exercise)
vietquant/Execution-v0: Optimal execution of a parent order in the limit-order-book simulator.
  observation (10): remaining_fraction, time_remaining, spread_ticks, imbalance_top, imbalance_depth5, ofi, mid_return_ticks, mid_drift_ticks, has_resting_order, own_order_distance_ticks
  action: 9 discrete (wait, post_inside, post_touch, post_touch2, post_back, cross_half, ...)
…
vietquant/MarketMaking-v0: Two-sided quoting in the limit-order-book simulator with inventory limits.
  observation (7): inventory, spread_ticks, imbalance_top, imbalance_depth5, ofi, mid_return_ticks, time_remaining
  action: 36 discrete (none, bid-1/ask+1, bid-1/ask+2, bid-1/ask+3, bid-1/ask+4, bid-1/ask+5, ...)
…
vietquant/Portfolio-v0: Multi-asset allocation: target weights, turnover costs, leverage limits.
  observation (30): AAA:returns_1, AAA:returns_5, AAA:returns_21, AAA:rsi_14, …
  action: 4-d box (softmax:AAA, softmax:BBB, softmax:CCC, softmax:DDD)
…
vietquant/Trading-v0: Single-asset position taking on OHLCV bars with costs and next-bar fills.
  observation (9): returns_1, returns_5, returns_21, rsi_14, realized_volatility_21, efficiency_ratio_20, position, time_remaining, drawdown
  action: 3 discrete (short, flat, long)
…
```

The list has 15 environments, in alphabetical order; the `…` lines stand for the ones this tutorial does not use. It works with four tasks: one asset on bars (`Trading-v0`), several assets on bars (`Portfolio-v0`), executing a parent order (`Execution-v0`) and quoting both sides of a book (`MarketMaking-v0`). Each environment ships with synthetic data, so none needs a data source to start. `vietquant rl check` runs the contract check, `rl.check_env`, on random actions:

```bash
vietquant rl check vietquant/Trading-v0
vietquant rl check vietquant/Execution-v0
```

```text
vietquant/Trading-v0: contract OK
  observation: 9 values
  action: discrete(3)
  speed: 368,896 steps/s over 1458 random steps
vietquant/Execution-v0: contract OK
  observation: 10 values
  action: discrete(9)
  speed: 4,924 steps/s over 5 random steps
```

The contract is that observations are causal, seeds are deterministic, `info` holds plain JSON scalars, and observations and rewards are finite floats. The speed depends on your machine and is only a rough guide to how many training episodes are affordable: the bar environment is about two orders of magnitude faster than the order-book ones.

## 2. Drive an environment by hand

Build `Trading-v0` on an explicit synthetic symbol with 5 bps commission, then reset it and take one step. The loop of every RL library is these two calls.

```python
from datetime import UTC, datetime

import vietquant as vq
import vietquant.rl as rl

DATA = {"synthetic": {"symbols": ["SYN"], "periods": 1500, "seed": 11}}
env = rl.make("vietquant/Trading-v0", data=DATA, commission_bps=5, slippage_bps=0, episode_length=5)

observation, info = env.reset(seed=7)
print(dict(zip(env.observation_names, (round(v, 3) for v in observation), strict=True)))
print(info)

observation, reward, terminated, truncated, info = env.step(2)  # 0 short, 1 flat, 2 long
print(round(reward, 5), terminated, truncated)
print(info)
```

```text
{'returns_1': -0.005, 'returns_5': 1.875, 'returns_21': 1.695, 'rsi_14': 1.971, 'realized_volatility_21': 1.6, 'efficiency_ratio_20': -1.522, 'position': 0.0, 'time_remaining': 1.0, 'drawdown': 0.0}
{'ts': '2019-02-11T00:00:00+00:00', 'equity': 1.0, 'position': 0.0, 'target_position': 0.0, 'price': 70.93, 'cost': 0.0, 'turnover': 0.0, 'pnl': 0.0, 'drawdown': 0.0, 'step': 0, 'episode_seed': 1515981520, 'ruined': False}
0.02544 False False
{'ts': '2019-02-12T00:00:00+00:00', 'equity': 1.0257690012785907, 'position': 1.0, 'target_position': 1.0, 'price': 72.24, 'cost': 0.0005, 'turnover': 1.0, 'pnl': 0.02626900127859072, 'drawdown': 0.0, 'step': 1, 'episode_seed': 1515981520, 'ruined': False}
```

The features are z-scored with each feature's own history up to the current bar (the default `normalize: expanding`), so nothing is fitted on future data. The observation belongs to the close of **2019-02-11** at 70.93. The agent chose to go long. That order was not filled at 70.93, which the agent has already seen. It was filled at the **open of 2019-02-12**, and the reward runs from the close of the 11th to the close of the 12th. Recompute it from the raw bars:

```python
_, bars = vq.synthetic_universe(
    ["SYN"], start=datetime(2019, 1, 1, tzinfo=UTC), periods=1500, seed=11
)
by_day = {datetime.fromtimestamp(b.ts_ns / 1e9, UTC).date().isoformat(): b for b in bars}
decision, fill = by_day["2019-02-11"], by_day["2019-02-12"]
print("close t:", decision.close, "open t+1:", fill.open, "close t+1:", fill.close)

gap = float(fill.open / decision.close - 1)
day = float(fill.close / fill.open - 1)
equity = (1 - 5e-4) * (1 + day)  # buy at the open, pay 5 bps on turnover 1, hold to the close
print(f"overnight gap {gap:+.4f}  open-to-close {day:+.4f}  equity by hand {equity:.5f}")
```

```text
close t: 70.93 open t+1: 70.39 close t+1: 72.24
overnight gap -0.0076  open-to-close +0.0263  equity by hand 1.02577
```

The equity matches `info["equity"]` (1.02577), and the reward 0.02544 is its logarithm. Because the position was flat during the overnight gap of −0.76%, the agent neither suffered it nor, had the gap been positive, earned it. It earned only the open-to-close move of +2.63% minus the 0.05% commission. The same step with a position already held would have taken the gap on the old position and the intraday move on the new one. Two more steps show the cost appearing only when the position changes:

```python
for action in (2, 1):
    observation, reward, terminated, truncated, info = env.step(action)
    print(action, info["ts"][:10], info["position"], info["turnover"], info["cost"], round(info["equity"], 5))
```

```text
2 2019-02-13 1.0 0.0 0.0 1.01043
1 2019-02-14 0.0 1.0 0.0005062107543685182 1.01192
```

Holding costs nothing, and going flat pays for turnover 1. For every step, `pnl - cost` is the change in equity, so any reward you design can be recomputed from `info`. An episode ends when `truncated` is true, here after the 5 steps of `episode_length`.

## 3. Evaluate rule baselines

A policy is any function `policy(observation, info=None) -> action`. Before training anything, find out what rules achieve. Split the data in time with `split`: the environment `train` stops at the end of 2021 and `test` is a sibling that uses the same data from 2022. Then `compare_policies` runs every policy on the same 30 episodes, each a random 120-bar window of the test period, and reports each policy's paired difference from the baseline.

```python
from vietquant.rl import policies

CONFIG = {
    "data": DATA,
    "features": ["returns:1", "returns:5", "rsi:14", "efficiency_ratio:20"],
    "commission_bps": 2,
    "slippage_bps": 1,
    "reward": "log_return",
    "episode_length": 120,
    "random_start": True,
}
train = rl.make("vietquant/Trading-v0", CONFIG, end="2021-12-31T00:00:00Z")
test = train.split(start="2022-01-03T00:00:00Z", end=None)

baselines = {
    "buy_and_hold": policies.buy_and_hold(test),
    "flat": policies.flat(test),
    "sma_trend": policies.sma_trend(test),
    "momentum": policies.momentum(test),
}
result = rl.compare_policies(test, baselines, episodes=30, seed=100, baseline="buy_and_hold")
print(result.to_pandas()[["policy", "mean_return", "ci_low", "ci_high", "diff_mean", "diff_pvalue"]].round(3))
```

```text
         policy  mean_return  ci_low  ci_high  diff_mean  diff_pvalue
0  buy_and_hold        0.122   0.073    0.170        NaN          NaN
1          flat        0.000   0.000    0.000     -0.122        0.001
2     sma_trend        0.034  -0.015    0.078     -0.088        0.001
3      momentum        0.066   0.037    0.094     -0.056        0.046
```

`mean_return` is the sum of the log returns of an episode, averaged over episodes, with a 95% bootstrap interval. The synthetic test period drifts upward, so buy-and-hold is the bar to beat and the trend rules do worse. A p-value of 0.001 is the smallest that 2,000 bootstrap resamples can report. Every policy sees the same episode seeds, which is why the difference column is meaningful with only 30 episodes.

## 4. Train on the past, test on the future

Train a linear Q-learner on `train` and compare it with the baselines on `test`. The reference agents are small pure-Python learners: they run everywhere and give a floor for comparison.

```python
agent = rl.make_agent("linear_q", train, alpha=0.05, gamma=0.9, epsilon_decay=0.998, degree=2)
records = agent.learn(train, episodes=1000, seed=1)
smoothed = rl.learning_curve(records, 100).to_dict()["reward_smoothed"]
print("training reward, first and last window:", round(smoothed[99], 3), round(smoothed[-1], 3))

contenders = {
    "buy_and_hold": baselines["buy_and_hold"],
    "sma_trend": baselines["sma_trend"],
    "agent": agent.policy(),
}
result = rl.compare_policies(test, contenders, episodes=30, seed=100, baseline="buy_and_hold")
print(result.to_pandas()[["policy", "mean_return", "diff_mean", "diff_ci_low", "diff_ci_high", "diff_pvalue"]].round(3))
```

```text
training reward, first and last window: -0.049 0.086
         policy  mean_return  diff_mean  diff_ci_low  diff_ci_high  diff_pvalue
0  buy_and_hold        0.122        NaN          NaN           NaN          NaN
1     sma_trend        0.034     -0.088       -0.137       -0.043        0.001
2         agent       -0.054     -0.176       -0.208       -0.146        0.001
```

The learning curve rises, from −0.049 to 0.086 per training episode, and the agent still loses to buy-and-hold on the test period by 0.176 per episode, with an interval that excludes zero. Read the p-value as it is: the agent is reliably *worse* than the baseline here, and also worse than the simple trend rule. A rising training curve says only that the agent fits the training period. The comparison out of sample, on the same episodes, is the result.

Two cautions about the p-value. The 30 test episodes are overlapping windows of one test period and one synthetic path, so the interval and the p-value are optimistic. And one test path says nothing about other paths: another data seed could favour a different policy. Treat a learned policy as promising only if it beats the best baseline across several data seeds, and treat 0.001 as "not by chance on this path", not as proof about a market.

## 5. Wrap an environment

Wrappers change what the agent sees without touching the simulator. `FrameStack(env, k)` concatenates the last `k` observations, so a memoryless agent can see a short history. `NormalizeObservation` standardises with running statistics that use only the observations seen so far. To show its effect, rebuild the environment with `normalize: none` and a wide `clip`, so the features arrive in their natural units:

```python
raw_train = rl.make("vietquant/Trading-v0", CONFIG, normalize="none", clip=100, end="2021-12-31T00:00:00Z")
raw_test = raw_train.split(start="2022-01-03T00:00:00Z", end=None)

stacked = rl.FrameStack(raw_train, 3)
print("observation size:", len(raw_train.reset(seed=1)[0]), "->", len(stacked.reset(seed=1)[0]))

train_n = rl.NormalizeObservation(raw_train, clip=3.0)
agent_n = rl.make_agent("linear_q", train_n, alpha=0.05, gamma=0.9, epsilon_decay=0.998, degree=2)
agent_n.learn(train_n, episodes=1000, seed=1)
state = train_n.get_state()
print("observations seen:", state["count"], " mean rsi_14:", round(state["mean"][2], 1))
```

```text
observation size: 7 -> 21
observations seen: 121000  mean rsi_14: 52.5
```

The statistics are part of the policy: the agent learned on standardised inputs, so the test environment must standardise with the training statistics. Copy them across and `freeze()` the wrapper so evaluation cannot change them:

```python
test_n = rl.NormalizeObservation(raw_test, clip=3.0)
test_n.set_state(state)
test_n.freeze()
observation, _ = test_n.reset(seed=100)
print([round(v, 2) for v in observation])
test_n.step(2)
print("statistics unchanged on the test period:", test_n.get_state()["count"] == state["count"])

result = rl.compare_policies(
    test_n,
    {"buy_and_hold": policies.buy_and_hold(raw_test), "agent": agent_n.policy()},
    episodes=30, seed=100, baseline="buy_and_hold",
)
print(result.to_pandas()[["policy", "mean_return", "diff_mean", "diff_pvalue"]].round(3))
```

```text
[-0.14, -0.39, -0.84, -0.4, -0.13, 1.72, -0.99]
statistics unchanged on the test period: True
         policy  mean_return  diff_mean  diff_pvalue
0  buy_and_hold        0.122        NaN          NaN
1         agent       -0.088      -0.21        0.001
```

Normalisation did not rescue the agent: it is again reliably below buy-and-hold on the test period (−0.088 against +0.122). It changed the numbers, not the verdict. `FrameStack` and `NormalizeObservation` compose (`rl.NormalizeObservation(rl.FrameStack(env, 4))`), and the experiment runner of step 8 builds the same chain from a `wrappers` list in the config. `rl.RecordEpisode` collects every step into a table and `rl.TimeLimit` shortens episodes.

## 6. Execution: TWAP against a trained agent

`Execution-v0` asks the agent to buy 60 units within 20 seconds, deciding every second, in a simulated limit order book. Passive orders queue behind existing liquidity and marketable orders walk the book. Whatever is left at the deadline is completed with a market order, and its cost is counted. The reward is the negative **implementation shortfall**: how much worse than the mid price at arrival the average fill price is, in ticks per unit. Run the TWAP baseline once and look at `info`:

```python
from vietquant.rl import book_policies

execution = rl.make("vietquant/Execution-v0", side="buy", quantity=60, horizon_s=20, decision_ms=1000)
observation, info = execution.reset(seed=5)
twap = book_policies.twap(execution)
total, done = 0.0, False
while not done:
    observation, reward, terminated, truncated, info = execution.step(twap(observation, info))
    total += reward
    done = terminated or truncated
print({k: info[k] for k in ("executed", "avg_price", "arrival_mid", "shortfall_bps", "shortfall_ticks", "forced_quantity")})
print(round(total, 3))
```

```text
{'executed': 60.0, 'avg_price': 100.03583333333333, 'arrival_mid': 100.005, 'shortfall_bps': 3.0831791743746524, 'shortfall_ticks': 3.0833333333333335, 'forced_quantity': 0.0}
-3.083
```

TWAP paid 100.0358 on average against an arrival mid of 100.005: 3.08 ticks (and 3.08 bps, since the tick is 0.01 at a price near 100). The rewards of the episode sum to exactly minus the shortfall, and no quantity had to be forced at the deadline. One episode says little, so compare policies over 30 episodes. The order-book simulator has no calendar. Use disjoint seed ranges for training and testing: the agent below trains with `seed=1` and is evaluated from `seed=10_000`.

```python
agent_x = rl.make_agent("reinforce", execution, alpha=0.1, bounds="observed")
agent_x.learn(execution, episodes=1500, seed=1)
schedules = {
    "twap": twap,
    "aggressive": book_policies.aggressive(execution),
    "passive": book_policies.passive(execution),
    "agent": agent_x.policy(),
}
result = rl.compare_policies(execution, schedules, episodes=30, seed=10_000, baseline="twap")
print(result.to_pandas()[["policy", "mean_return", "ci_low", "ci_high", "diff_mean", "diff_pvalue"]].round(3))
```

```text
       policy  mean_return  ci_low  ci_high  diff_mean  diff_pvalue
0        twap       -0.866  -1.861    0.169        NaN          NaN
1  aggressive       -3.223  -3.754   -2.740     -2.358        0.001
2     passive        0.149  -1.055    1.304      1.015        0.167
3       agent        0.469  -0.624    1.585      1.334        0.069
```

Sweeping everything at once (`aggressive`) pays about 2.4 ticks more than TWAP, and that difference is clear. The agent's mean shortfall is 1.3 ticks better than TWAP's, but its interval and the paired p-value of 0.069 do not rule out zero, and the passive rule (rest one slice at the touch every second) is about as good. Neither is distinguishable from TWAP with 30 episodes. The honest summary is that the agent matches a good rule here and has not been shown to beat it. `vietquant rl run examples/lab/rl_execution.json` runs the same comparison from a config. The order flow in the simulator does not react to the agent's orders beyond the liquidity they consume, and no fees are charged, so these costs are lower bounds.

## 7. Market making, briefly

`MarketMaking-v0` quotes bid and ask offsets from the mid every 500 ms and is paid the change in mark-to-mid P&L minus an inventory penalty. Quotes rest in the simulated book, so fills respect queue priority, and the inventory limit always holds.

```python
maker = rl.make("vietquant/MarketMaking-v0", episode_s=30, decision_ms=500, order_size=5, max_inventory=50)
print(maker.action_names[:3], len(maker.action_names))

agent_m = rl.make_agent("cem", maker, population=16, rollouts_per_candidate=2, bounds="observed")
agent_m.learn(maker, episodes=320, seed=1)  # a multiple of population * rollouts_per_candidate
quotes = {
    "avellaneda_stoikov": book_policies.avellaneda_stoikov(maker),
    "fixed_spread": book_policies.fixed_spread(maker, 2),
    "inventory_skew": book_policies.inventory_skew(maker),
    "agent": agent_m.policy(),
}
result = rl.compare_policies(maker, quotes, episodes=30, seed=10_000, baseline="avellaneda_stoikov")
print(result.to_pandas()[["policy", "mean_return", "ci_low", "ci_high", "diff_mean", "diff_pvalue"]].round(3))
```

```text
('none', 'bid-1/ask+1', 'bid-1/ask+2') 36
               policy  mean_return  ci_low  ci_high  diff_mean  diff_pvalue
0  avellaneda_stoikov        1.337   1.051    1.598        NaN          NaN
1        fixed_spread       -5.093  -7.920   -2.667     -6.430        0.001
2      inventory_skew       -0.057  -0.834    0.608     -1.394        0.001
3               agent       -0.527  -1.321    0.158     -1.864        0.001
```

The cross-entropy agent beats nothing that matters here. It is better than a fixed spread (its mean, −0.53, against −5.09) but reliably worse than the Avellaneda–Stoikov rule (−1.86, p = 0.001), which is the right reference for this task. A fixed spread loses here because it takes no account of inventory, which the inventory penalty and the skewing rules address. Training for 320 episodes is small; a longer run may close part of the gap, and the comparison is the same either way.

## 8. Run the whole experiment from one config

Steps 3 to 5 are what `vietquant rl run` does from one JSON file: split the data in time, train, evaluate the agent against baselines on the same test episodes, and write a dashboard. The example config trains a `linear_q` agent for 3,000 episodes on the first part of a synthetic series, standardises observations with a `normalize` wrapper, and tests on 2022 onwards.

```bash
vietquant rl run examples/lab/rl_trading.json --html rl.html --save-agent agent.json
```

```text
RL trading · linear Q-learning on synthetic bars: vietquant/Trading-v0, agent linear_q
trained 3000 episodes: mean return -0.04156 (first 150) -> 0.1761 (last 150)
out-of-sample, 30 episodes (reference buy_and_hold):
  agent                mean  -0.05688  CI [-0.1148, -0.001901]  diff -0.2224 (p=0.002)
  buy_and_hold         mean    0.1655  CI [0.1209, 0.2117]
  flat                 mean         0  CI [0, 0]  diff -0.1655 (p=0.002)
  sma_trend            mean    0.1027  CI [0.0695, 0.1352]  diff -0.06276 (p=0.004)
  random               mean  -0.08366  CI [-0.1495, -0.02035]  diff -0.2491 (p=0.002)
agent does not beat buy_and_hold: -0.2224, p=0.002
agent does not beat flat: -0.05688, p=0.030
agent does not beat sma_trend: -0.1596, p=0.002
agent does not beat random: +0.02678, p=0.545
warning: Simulated results on caller-supplied or synthetic data; not evidence of tradable performance, venue rules or execution quality.
warning: Test episodes are overlapping random windows of one test period (and one synthetic or historical path), so the confidence intervals and p-values are optimistic.
warning: The agent does not beat buy_and_hold (mean difference -0.2224, paired p = 0.002).
warning: The agent does not beat flat (mean difference -0.05688, paired p = 0.030).
warning: The agent does not beat sma_trend (mean difference -0.1596, paired p = 0.002).
warning: The agent's mean advantage over random (+0.02678) is not significant (paired p = 0.545).
```

The result is the same story as step 4, with a longer run. The mean training return rises from −0.042 to 0.176, and out of sample the agent is worse than buy-and-hold, than staying flat, and than the trend rule, and indistinguishable from random actions (p = 0.545). The runner compares the agent with every baseline in the config and states each failure as a warning, so a negative result cannot be missed. Your numbers will differ if you change a seed, but the structure of the report will not.

Open `rl.html` in a browser. The header shows the headline metrics, including the difference from the best baseline and its p-value. The panels are:

- **Environment**: the id, the observation names and the action names.
- **Learning curve**: the training reward per episode and its smoothed line, with greedy evaluation points on the training data.
- **Mean test return**: one bar per policy with a 95% bootstrap interval, and a dashed line at the reference policy.
- **Per-episode test returns**: the distribution of the 30 episodes for each policy.
- **Cumulative reward**: every policy on one test episode, step by step, with a switch to equity for the bar environments, and a panel below it with the agent's state or actions.
- **Action distribution**: how often the agent chose each action on the test episodes, next to a baseline's.
- **Policies**: the paired differences from the reference.

The panels below come from `examples/lab/rl_execution.json`:

| Mean test return | Per-episode test returns |
|---|---|
| ![Mean test return with confidence intervals](../assets/gallery/rl-test-returns.webp) | ![Per-episode test returns](../assets/gallery/rl-episode-returns.webp) |

![One test episode for the agent and every baseline](../assets/gallery/rl-execution-rollout.webp)

The agent is saved as JSON. `vietquant rl evaluate` loads it and repeats the out-of-sample evaluation without training. Use the config the agent was trained with, so the observation statistics match:

```bash
vietquant rl evaluate examples/lab/rl_trading.json --agent agent.json
```

```text
RL trading · linear Q-learning on synthetic bars: vietquant/Trading-v0, agent linear_q
out-of-sample, 30 episodes (reference buy_and_hold):
  agent                mean  -0.05688  CI [-0.1148, -0.001901]  diff -0.2224 (p=0.002)
  buy_and_hold         mean    0.1655  CI [0.1209, 0.2117]
  …
```

The numbers equal those of the training run, because the evaluation episodes are fixed by the config's seed. The same experiment from Python is `vq.run_rl_experiment(config)`, which returns an `RLExperiment` with `summary`, `tables`, the dashboard `payload` and the trained `agent`. `--json` prints the summary as JSON, `--export DIR` writes every table, and `examples/lab/rl_portfolio.json`, `rl_execution.json` and `rl_market_making.json` configure the other three environments. The **RL** page of `vietquant app` runs the same experiment interactively.

## 9. Use Gymnasium

With the optional extra, importing `vietquant.rl.gym` registers every environment of `vietquant rl envs` with [Gymnasium](https://gymnasium.farama.org/). Observations become `float32` NumPy arrays and the spaces become Gymnasium spaces:

```python
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

import vietquant.rl.gym as vq_gym  # importing registers the environments

env = gym.make("vietquant/Trading-v0", config={"actions": "continuous", "episode_length": 50})
observation, info = env.reset(seed=7)
print(type(observation).__name__, observation.dtype, observation.shape, env.action_space)
check_env(env.unwrapped)
print("check_env passed")
```

```text
ndarray float32 (9,) Box(-1.0, 1.0, (1,), float32)
check_env passed
```

Gymnasium's own checker passes. It may also print a warning that no `render_fps` is declared, because the environments do not render; ignore it. Environments with discrete actions put a boolean mask in `info["action_mask"]` and expose it as `env.unwrapped.action_masks()`, the shape that masked-action libraries expect. A vector environment takes `make_vec`:

```python
d = gym.make("vietquant/Execution-v0")
observation, info = d.reset(seed=1)
print(info["action_mask"], d.unwrapped.action_masks())

vec = vq_gym.make_vec("vietquant/MarketMaking-v0", num_envs=4)
observations, _ = vec.reset(seed=3)
print(type(vec).__name__, observations.shape)
observations, rewards, terminated, truncated, _ = vec.step(vec.action_space.sample())
print(rewards.shape)
vec.close()
```

```text
[1 1 1 1 1 1 1 1 1] [ True  True  True  True  True  True  True  True  True]
SyncVectorEnv (4, 7)
(4,)
```

`vq_gym.to_gymnasium(env)` adapts any `vietquant.rl.Env`, including your own from step 10. This tutorial has not tested the environments with deep-RL libraries such as Stable-Baselines3 or CleanRL. They follow the Gymnasium API, and the compatibility is expected but unverified. Gymnasium is a bridge to those libraries; the reference agents above need none of it.

## 10. Write your own environment

Subclass `rl.Env`. Set `observation_space`, `action_space`, `observation_names` and `action_names`, and implement `from_config`, `reset` and `step`. The toy below trades a mean-reverting spread: the reward is the position times the change of the spread. Two rules keep the contract. Observations are tuples of floats inside the observation box, and `reset(seed=s)` fixes the whole sequence of episodes, which the class does by drawing every episode seed from its own generator.

```python
import random


class SpreadEnv(rl.Env):
    id = "demo/Spread-v0"
    observation_space = rl.Box((-10.0, -1.0, 0.0), (10.0, 1.0, 1.0))
    action_space = rl.Discrete(3)
    observation_names = ("spread", "position", "time_remaining")
    action_names = ("short", "flat", "long")

    def __init__(self, length=100, reversion=0.1, noise=0.5):
        self.length, self.reversion, self.noise = length, reversion, noise
        self._seeder = random.Random(0)

    @classmethod
    def from_config(cls, config):
        unknown = set(config) - {"length", "reversion", "noise"}
        if unknown:
            raise ValueError(f"unknown keys: {sorted(unknown)}")
        return cls(**config)

    def _observe(self):
        return (min(max(self._x, -10.0), 10.0), self._position, 1.0 - self._t / self.length)

    def reset(self, seed=None, options=None):
        if seed is not None:  # reset(seed=s) fixes the whole sequence of episodes
            self._seeder = random.Random(seed)
        self._episode_seed = self._seeder.randrange(2**31)
        self._rng = random.Random(self._episode_seed)
        self._x, self._position, self._t = self._rng.gauss(0.0, 1.0), 0.0, 0
        return self._observe(), {"step": 0, "episode_seed": self._episode_seed}

    def step(self, action):
        self._position = float(action - 1)
        before = self._x
        self._x += -self.reversion * before + self.noise * self._rng.gauss(0.0, 1.0)
        self._t += 1
        info = {"step": self._t, "spread": self._x, "episode_seed": self._episode_seed}
        reward = self._position * (self._x - before)
        return self._observe(), reward, False, self._t >= self.length, info


rl.check_env(SpreadEnv())  # raises AssertionError naming the first violation
rl.register("demo/Spread-v0", SpreadEnv, "Mean-reverting spread")
spread = rl.make("demo/Spread-v0", length=100, reversion=0.2)
```

`check_env` runs two episodes from the same seed and fails if the observations, rewards, `info` values or determinism break the contract; it printed nothing because nothing failed. After `register`, the environment works with `rl.make`, agents, wrappers, `compare_policies` and, through `to_gymnasium`, Gymnasium. Compare two rules and an agent on it:

```python
def always_long(observation, info=None):
    return 2


def contrarian(observation, info=None):
    return 0 if observation[0] > 0.5 else 2 if observation[0] < -0.5 else 1


agent_s = rl.make_agent("linear_q", spread, alpha=0.05, degree=2)
agent_s.learn(spread, episodes=500, seed=1)
result = rl.compare_policies(
    spread,
    {"always_long": always_long, "contrarian": contrarian, "agent": agent_s.policy()},
    episodes=30, seed=1000, baseline="always_long",
)
print(result.to_pandas()[["policy", "mean_return", "diff_mean", "diff_pvalue"]].round(3))
```

```text
        policy  mean_return  diff_mean  diff_pvalue
0  always_long        0.071        NaN          NaN
1   contrarian       11.112     11.041        0.001
2        agent       10.965     10.894        0.001
```

Here learning works: from the spread alone the agent reaches a mean return close to the contrarian rule's (11.0 against 11.1, with overlapping intervals). This is expected. The toy mean-reverts by construction, so a signal exists, whereas the market-like environments above give a learner no such guarantee. That contrast is the point of testing against baselines.

## Where RL fits

Three habits carry over from the earlier tutorials. Compare every agent with a rule on the same episodes, and with random actions. Train and test on disjoint periods or seeds. Read the paired difference and its interval, not the training curve. An agent that does not beat `buy_and_hold`, `twap` or a fixed spread out of sample has learned nothing useful, whatever its curve looks like. The environments are simulations: the bar environments fill completely at the next open and have no financing, borrow or margin model, and the order-book simulator is illustrative and not calibrated to any venue. A policy that scores well here is a result about the simulator, not evidence of tradable performance.

## Next steps

- [Reinforcement learning](../rl.md): the full reference, including the portfolio environment, reward options, action masks and every config key.
- [Tutorial 1: Your first backtest](01-first-backtest.md): the bar simulator, costs and dashboards that the bar environments share.
- [Tutorial 4: Feature research](04-feature-research.md): the feature specs used as observations.
- [Tutorial 5: Market regimes](05-market-regimes.md): regimes as a filter or an extra observation.
- [Tutorial 6: Order books and market making](06-order-books-and-market-making.md): the simulator behind the execution and market-making environments.
- [Methodology](../methodology.md): the honesty rules behind the baselines, the paired tests and the warnings.
