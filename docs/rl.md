# Reinforcement learning

`vietquant.rl` provides trading environments for reinforcement learning: five tasks that cover the path from signal to execution, built on the same simulators as the rest of the kit. The environments, wrappers, reference agents and evaluation tools run on the standard library. Install the `rl` extra to use them through [Gymnasium](https://gymnasium.farama.org/) with NumPy arrays, and the `drl` extra for deep agents from Stable-Baselines3.

```bash
pip install "vietquant[rl] @ git+https://github.com/0xharryriddle/VietQuant.git"   # optional: Gymnasium adapters
```

For a walkthrough, see [tutorial 8](tutorials/08-reinforcement-learning.md) and [`examples/notebooks/04_reinforcement_learning.ipynb`](../examples/notebooks/04_reinforcement_learning.ipynb).

## Environments

| Id | Task | Observation | Action | Simulator |
|---|---|---|---|---|
| `vietquant/Trading-v0` | Hold a long, flat or short position in one asset. | Causal features, position, time, drawdown | Discrete positions, or a continuous target in [-1, 1] | Bars, next-bar fills |
| `vietquant/Portfolio-v0` | Allocate across several assets and cash. | Per-asset features, current weights | Continuous weight vector | Bars, next-bar fills |
| `vietquant/Execution-v0` | Buy or sell a parent order within a deadline. | Remaining quantity and time, spread, imbalance, order flow, drift | 9 discrete order choices | Limit order book |
| `vietquant/MarketMaking-v0` | Quote both sides under an inventory limit. | Inventory, spread, imbalance, order flow, time | Discrete bid/ask offsets | Limit order book |
| `vietquant/MultiAgentMarket-v0` | Make markets or trade as one participant among simulated agents. | Inventory, time, spread, imbalances, trade flow, mid return, volatility, own fills | 16 quote styles (maker) or short/flat/long (trader) | Agent-based market |

```python
import vietquant.rl as rl

env = rl.make("vietquant/Trading-v0", commission_bps=5, episode_length=250, random_start=True)
observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(2)   # 0 short, 1 flat, 2 long
env.describe()        # spaces, observation names, action names
rl.list_envs()        # {id: summary}
```

Every environment keeps the same contract, which `rl.check_env(env)` asserts:

- **Causal.** The observation at step *t* uses only information available at that decision time. The action is executed afterwards, at a price the agent has not seen.
- **Deterministic.** `reset(seed=s)` starts a reproducible sequence of episodes, and later `reset()` calls advance it. Equal seeds and actions give equal trajectories.
- **Honest accounting.** `info` reports costs and the quantities needed to recompute the reward, as JSON scalars.
- **Plain values.** Observations are tuples of floats, discrete actions are ints, and continuous actions are sequences of floats.

`rl.make(id, config)` builds an environment from a JSON-ready config. Unknown keys and invalid values raise `ValueError`. With no config, each environment runs on synthetic data.

### Trading

The agent sees features computed from bars up to and including the close of bar *t*. Its action sets a target position that is filled at the **open of bar *t + 1***, paying commission and slippage on the turnover. The reward covers close *t* to close *t + 1*: the overnight gap is earned on the old position and the open-to-close move on the new one.

| Key | Meaning (default) |
|---|---|
| `data`, `symbol` | Any [lab data source](configuration.md#data-exactly-one-source) (one synthetic symbol, 1500 bars). |
| `features` | [Feature specs](features.md#feature-specs) (`returns:1`, `returns:5`, `returns:21`, `rsi:14`, `realized_volatility:21`, `efficiency_ratio:20`). |
| `window` | Number of stacked feature rows (1). |
| `normalize`, `clip` | `expanding` z-scores each feature with its own history up to the current bar, then clips to ±`clip` (5). `none` only clips. Nothing is fitted on future data. |
| `actions` | `discrete3` (short, flat, long), `long_flat`, `{"positions": [-1, -0.5, 0, 0.5, 1]}` or `continuous`. |
| `allow_short` | Whether negative positions exist (true). |
| `commission_bps`, `slippage_bps` | Cost per unit of turnover (1 and 1). |
| `reward` | `log_return`, `pnl`, `differential_sharpe` (Moody and Saffell), or `{"type": "risk_adjusted", "drawdown_penalty": x, "turnover_penalty": y}`. |
| `episode_length`, `random_start` | Steps per episode (the whole period) and whether each episode starts at a random bar (false). |
| `start`, `end` | Restrict the tradable period. Use them to split train and test in time. |
| `stop_equity` | Fraction of initial equity at which the episode terminates (0). |

`env.split(start=..., end=...)` returns a sibling environment on the same data, restricted to another period. `info` holds `ts`, `equity`, `position`, `target_position`, `price`, `cost`, `turnover`, `pnl`, `drawdown`, `step` and `episode_seed`; per step, `pnl - cost` is the change in equity.

### Portfolio

The same timing and options as Trading, for several assets on a common timeline. The observation lists the features asset by asset (`AAA:returns_5`, …), then `weight:SYM`, `cash_weight` and `time_remaining`.

| Key | Meaning (default) |
|---|---|
| `symbols` | Assets in observation order (all, sorted; four synthetic symbols by default). |
| `weights` | How the action becomes weights. `softmax`: long-only with an implicit cash logit of 0. `long_only`: clip at 0 and scale down when the sum exceeds 1. `long_short`: scale so that gross leverage stays within `max_leverage`. |
| `max_leverage` | Gross leverage cap for `long_short` (1). |
| `rebalance_every` | Trade on every *n*-th decision (1). Weights drift with prices in between. |
| `benchmark` | `equal_weight` makes the reward the excess over an equal-weight portfolio rebalanced at no cost. |

Costs are charged on `Σ|target − drifted weight|`. There is no financing, borrow or margin model.

### Execution

The agent must buy or sell `quantity` units within `horizon_s` seconds, deciding every `decision_ms`. Its child orders enter the Hawkes order-book simulator: passive orders queue behind existing liquidity, and marketable orders walk the book. Whatever remains at the deadline is completed with a market order, and that cost is part of the reward.

| Action | Meaning |
|---|---|
| `wait` | Cancel any resting order and trade nothing. |
| `post_inside`, `post_touch`, `post_touch2`, `post_back` | Rest one slice one tick inside the touch, one or two slices at the touch, or one slice one tick behind it. |
| `cross_half`, `cross_1x`, `cross_2x`, `cross_all` | Send a marketable order of 0.5, 1 or 2 slices, or everything that remains. |

A slice is the TWAP quantity per decision. The reward is the negative **implementation shortfall** against the arrival mid, in ticks per unit, minus an optional Almgren–Chriss-style penalty `risk_aversion · (remaining / quantity)²` spread over the steps. The rewards of an episode sum exactly to minus the total shortfall and penalty. Config keys: `instrument`, `flow` ([order-book config](configuration.md#order-book-config)), `side`, `quantity`, `horizon_s`, `decision_ms`, `depth`, `risk_aversion` and `seed`.

The order flow does not react to the agent's orders beyond the liquidity they consume, and fees are not charged.

### Market making

Every `decision_ms` the agent picks bid and ask offsets from the mid, in ticks, or quotes one side only. Quotes rest in the simulated book, so fills respect queue priority, and quote sizes are capped so that `|inventory| ≤ max_inventory` always holds. `action_mask()` hides quotes on a side with no capacity left.

| `reward` | Definition |
|---|---|
| `pnl_inventory` (default) | Change in mark-to-mid P&L minus `inventory_penalty · (inventory / order_size)²`. |
| `pnl` | Change in mark-to-mid P&L. |
| `{"type": "asymmetric", "eta": x}` | Dampens gains from holding inventory, after Spooner et al. (2018), so the agent is paid for spread capture rather than speculation. |

`terminal_penalty` charges for inventory left at the end. Other keys: `instrument`, `flow`, `episode_s`, `decision_ms`, `depth`, `order_size`, `max_inventory`, `max_offset_ticks` and `seed`.

## Baselines

Compare a learned policy with a rule that needs no learning. A policy is any callable `policy(observation, info=None) -> action`.

| Environment | `vietquant.rl.policies` / `book_policies` |
|---|---|
| Trading | `buy_and_hold`, `flat`, `random_policy`, `sma_trend`, `momentum` |
| Portfolio | `equal_weight`, `inverse_volatility`, `random_policy` |
| Execution | `twap`, `aggressive`, `passive` |
| Market making | `fixed_spread`, `inventory_skew`, `avellaneda_stoikov` |

## Wrappers

```python
env = rl.NormalizeObservation(rl.FrameStack(env, 4))
```

| Wrapper | Effect |
|---|---|
| `TimeLimit(env, max_steps)` | Truncates long episodes. |
| `FrameStack(env, k)` | Stacks the last `k` observations. |
| `NormalizeObservation(env, clip=10)` | Running mean and variance from observations already seen. Call `freeze()` before evaluation, and move statistics between environments with `get_state()` and `set_state()`. |
| `ScaleReward(env, scale)` | Multiplies rewards. |
| `ClipAction(env)` | Clips continuous actions into the space. |
| `DiscretizeAction(env, bins)` | Turns a low-dimensional continuous action into a grid. |
| `RecordEpisode(env)` | Collects each step into a `Table` (`.table()`). |

## Reference agents

Small learners in pure Python. They make the environments usable with no dependency and give a floor for comparison; for deep RL, use the Gymnasium adapter with the library of your choice.

| Name | Algorithm | Actions |
|---|---|---|
| `q_learning`, `sarsa` | Tabular TD control over a binned observation, ε-greedy | Discrete |
| `linear_q` | Semi-gradient Q-learning with linear (optionally polynomial) features | Discrete |
| `reinforce` | REINFORCE with a baseline; linear softmax or Gaussian policy | Discrete and continuous |
| `cem` | Cross-entropy method over a linear policy | Discrete and continuous |
| `random` | Uniform over valid actions | Discrete and continuous |

```python
agent = rl.make_agent("linear_q", env, alpha=0.05)
records = agent.learn(env, episodes=200, seed=1)      # one record per episode
policy = agent.policy()                               # greedy, respects action masks
saved = agent.to_dict()                               # JSON-ready; Agent.from_dict restores it exactly
```

## Evaluate honestly

Train on one period and evaluate on another, on the same episodes for every policy:

```python
from vietquant.rl import policies

train = rl.make("vietquant/Trading-v0", end="2021-12-31T00:00:00Z", episode_length=250, random_start=True)
test = train.split(start="2022-01-01T00:00:00Z", end=None)

agent = rl.make_agent("reinforce", train)
agent.learn(train, episodes=300, seed=1)

rl.compare_policies(test, {"buy_and_hold": policies.buy_and_hold(test), "agent": agent.policy()},
                    episodes=20, seed=100, baseline="buy_and_hold")
```

- `rollout(env, policy, seed=...)` returns one episode as a `Table`.
- `evaluate_policy(...)` returns mean, spread and a bootstrap confidence interval of the episode return.
- `compare_policies(...)` runs every policy on the same episode seeds and reports the paired difference from the baseline with a p-value.
- `learning_curve(records, window)` smooths training records.

An agent that does not beat `buy_and_hold`, `twap` or a fixed spread out of sample has learned nothing useful, whatever its training curve looks like. Order-book environments have no calendar, so use disjoint seed ranges for training and testing.

## Experiments from one config

`vietquant rl run CONFIG` trains an agent, evaluates it out of sample against baselines, and writes a dashboard. The **RL** page of `vietquant app` does the same interactively.

```bash
vietquant rl envs                                              # environments and their spaces
vietquant rl check vietquant/Execution-v0                      # contract check and steps per second
vietquant rl run examples/lab/rl_trading.json --html rl.html --save-agent agent.json
vietquant rl evaluate examples/lab/rl_trading.json --agent agent.json
```

```json
{
  "seed": 7,
  "env": {"id": "vietquant/Trading-v0",
          "config": {"commission_bps": 2, "episode_length": 120, "random_start": true}},
  "split": {"train_end": "2021-12-31T00:00:00Z"},
  "wrappers": [{"name": "normalize", "clip": 3, "episodes": 5}],
  "agent": {"name": "linear_q", "params": {"alpha": 0.05}},
  "train": {"episodes": 200, "eval_every": 50, "eval_episodes": 5},
  "evaluate": {"episodes": 20, "baselines": ["buy_and_hold", "flat", "sma_trend"]}
}
```

| Key | Meaning |
|---|---|
| `env` | Environment id and its config. |
| `split` | Bar environments only, and required there: the agent trains on bars up to `train_end` and is tested on bars after it (`test_start` optional). Episodes need `episode_length` and `random_start`. Order-book environments use disjoint seed ranges for training, validation and testing instead. |
| `wrappers` | `normalize`, `frame_stack`, `time_limit`, `scale_reward`, `discretize`. Normalisation statistics are fitted on training episodes and frozen. |
| `agent` | A reference agent name and its parameters. |
| `train` | Episodes, and optional periodic greedy evaluation on training data. |
| `evaluate` | Test episodes, baselines (names or `{"name", "params", "label"}`) and bootstrap resamples. The first baseline is the reference for paired differences. |

The summary reports, for every policy on the same test episodes, the mean return with a confidence interval and the paired difference from the reference with a p-value. It warns for each baseline the agent does not beat. Test episodes of a bar environment are overlapping windows of one period, so their intervals are optimistic.

In Python, `vq.run_rl_experiment(config)` returns an `RLExperiment` with `summary`, `tables`, the dashboard `payload` and the trained `agent`. Examples for all four environments are in [`examples/lab`](../examples/lab) (`rl_*.json`).

## Gymnasium

```python
import gymnasium as gym
import vietquant.rl.gym as vq_gym          # importing it registers the environments

env = gym.make("vietquant/Trading-v0", config={"actions": "continuous"})
observation, info = env.reset(seed=7)      # float32 ndarray
env.unwrapped.action_masks()               # bool ndarray for discrete environments

vec = vq_gym.make_vec("vietquant/MarketMaking-v0", num_envs=4)
wrapped = vq_gym.to_gymnasium(my_env)      # adapt any vietquant.rl.Env
```

All environments pass `gymnasium.utils.env_checker.check_env`. Discrete environments put an int8 `action_mask` in `info`.

## Deep reinforcement learning

The `drl` extra adds [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) and sb3-contrib (PyTorch). `train_sb3` trains PPO, A2C, DQN, SAC, TD3 or MaskablePPO on any environment and returns an ordinary VietQuant agent, so the evaluation tools and the experiment runner treat it like the tabular ones.

```python
from vietquant.rl import book_policies, make
from vietquant.rl.evaluate import compare_policies
from vietquant.rl.sb3 import train_sb3

env = make("vietquant/Execution-v0")
agent = train_sb3(env, algo="maskable_ppo", total_timesteps=20_000, seed=3)   # 12 s on CPU
policies = {
    "twap": book_policies.twap(env),
    "passive": book_policies.passive(env),
    "sb3:maskable_ppo": agent.policy(),
}
compare_policies(env, policies, episodes=50, seed=2_000_000, baseline="twap")
```

| policy | mean_return | ci_low | ci_high | diff vs twap | p-value |
|---|---|---|---|---|---|
| twap | -0.020 | -0.992 | 0.973 | | |
| passive | 0.549 | -0.477 | 1.568 | 0.570 | 0.320 |
| sb3:maskable_ppo | 0.743 | 0.035 | 1.394 | 0.763 | 0.112 |

With 20,000 timesteps the agent is not distinguishable from TWAP or the passive rule on 50 held-out episodes; read such tables by their intervals, not their means.

- Algorithms: `ppo`, `a2c`, `dqn`, `sac`, `td3`, `maskable_ppo`; in experiment configs use the agent names `sb3:ppo` and so on.
- MaskablePPO trains and acts with the environment's action mask. The other discrete algorithms do not see the mask during training, but `act` never returns a masked action.
- Training runs on CPU with deterministic PyTorch algorithms; equal seeds give identical weights. Optional `VecNormalize` statistics are frozen for evaluation.
- `agent.to_dict()` embeds the SB3 model and normalisation statistics, so `Agent.from_dict` and `agent.save(path)` / `load_sb3(path)` round-trip it. Replay buffers of off-policy algorithms are not saved.

## Multi-agent market

`vietquant.market.multiagent` simulates a population of heterogeneous traders on the price-time priority book: noise traders, fundamentalists, chartists, ladder market makers, adaptive Avellaneda–Stoikov makers and informed traders, around a latent fundamental value with jumps and a two-state volatility regime. Accounts are zero-sum and the book is never crossed.

```python
from vietquant.market.multiagent import simulate_agents

result = simulate_agents(duration_s=1800, seed=1)
facts = result.stylised_facts()    # 1-second returns
facts["kurtosis"], facts["acf_returns"][0], facts["acf_abs"][0]
# (94.54256021448694, -0.023025026863047093, 0.32037116365503243)
```

The default population produces fat tails, near-zero return autocorrelation and volatility clustering; over 12 seeds of 1800 s the median kurtosis was 63 and the lag-1 autocorrelation of absolute returns 0.31. These facts persist without the exogenous jumps (median kurtosis 13.7). The defaults are hand-tuned, not calibrated: the tail index is heavier than in real markets. `result.book_payload()` renders in the order-book dashboard.

`vietquant/MultiAgentMarket-v0` places a learner in this market as a market maker (`role="market_maker"`) or a directional trader (`role="trader"`). Its orders join the same book, so the population trades against it and reacts to it. `vietquant.rl.multiagent.baseline_policies(env)` gives reference policies, and `ParallelMarketEnv` exposes a PettingZoo-style API for several learners without adding a dependency.

## Write your own environment

Subclass `rl.Env`, set `observation_space`, `action_space`, `observation_names` and `action_names`, and implement `reset`, `step` and `from_config`. Then:

```python
rl.check_env(MyEnv(...))                       # asserts the contract
rl.register("myorg/MyTask-v0", MyEnv, "One-line summary")
rl.make("myorg/MyTask-v0", {...})
```

## Limits

The environments are simulations. Bar environments fill completely at the next open and have no financing, borrow or margin model. The order-book simulator is illustrative, not calibrated to any venue, and its order flow does not respond to the agent beyond consumed liquidity; the agent-based market responds to the learner but has no latency, fees or self-trade prevention. A policy that scores well here is a research result about the simulator, not evidence of tradable performance. See [methodology](methodology.md).
