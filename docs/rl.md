# Reinforcement learning

`vietquant.rl` is a toolkit for reinforcement learning in quantitative finance. It has fifteen environments that cover signal-to-execution problems (trading, portfolio choice, execution, market making, hedging, optimal stopping, liquidation, routing, wealth management, pairs trading, multi-asset statistical arbitrage, Vietnamese equities, strategy selection, a runtime bridge and multi-agent markets), 47 agents from tabular learners to offline and deep methods, reward shaping, honest evaluation, validation and tuning tools, off-policy evaluation, imitation learning, vectorised environments, multi-agent training and a path to deploy a trained policy in the event runtime. The environments, wrappers, reference agents and evaluation tools run on the standard library; extras add Gymnasium, NumPy, and PyTorch and Stable-Baselines3.

```bash
pip install "vietquant[rl] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"    # Gymnasium adapters
pip install "vietquant[fast] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"  # NumPy: batched Trading-v0
pip install "vietquant[drl] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"   # PyTorch, Stable-Baselines3, sb3-contrib
```

Walkthroughs: [tutorial 8](tutorials/08-reinforcement-learning.md) (the basics), [13](tutorials/13-deep-hedging-and-derivatives.md) (hedging and derivatives), [14](tutorials/14-offline-rl-and-ope.md) (offline RL), [15](tutorials/15-validating-rl-strategies.md) (validation), [16](tutorials/16-multi-agent-markets.md) (multi-agent markets) and [17](tutorials/17-rl-execution-and-deployment.md) (execution and deployment), and [`examples/notebooks/04_reinforcement_learning.ipynb`](../examples/notebooks/04_reinforcement_learning.ipynb). Related guides: [Derivatives pricing](derivatives.md) and [Synthetic markets](synth.md).

The rule that runs through all of this: **an agent that does not beat a rule baseline out of sample has learned nothing useful**, whatever its training curve shows, and almost every example in this repository ends that way. The docs report those outcomes.

## Environment catalog

```python
import vietquant.rl as rl

env = rl.make("vietquant/Trading-v0", commission_bps=5, episode_length=250, random_start=True)
observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(2)   # 0 short, 1 flat, 2 long
env.describe()        # spaces, observation names, action names
rl.list_envs()        # {id: summary}
```

| Id | Problem class | Action | Baselines (`baseline_policies`) | Analytic reference |
|---|---|---|---|---|
| `Trading-v0` | Single-asset position taking on bars | Discrete positions or continuous target | `buy_and_hold`, `flat`, `random_policy`, `sma_trend`, `momentum` | None |
| `Portfolio-v0` | Multi-asset allocation on bars | Continuous weights | `equal_weight`, `inverse_volatility`, `random_policy` | None |
| `Execution-v0` | Execute a parent order in a limit-order book | 9 discrete order choices | `twap`, `aggressive`, `passive` | TWAP |
| `MarketMaking-v0` | Two-sided quoting with an inventory limit | Discrete bid/ask offsets | `fixed_spread`, `inventory_skew`, `avellaneda_stoikov` | Avellaneda–Stoikov quotes |
| `MultiAgentMarket-v0` | A maker or trader among simulated agents | 16 quote styles or short/flat/long | `vietquant.rl.multiagent.baseline_policies` | None |
| `Hedging-v0` | Deep hedging of a short option book with costs (GBM, Heston, Merton) | Continuous stock holding (optionally a hedge option) or discrete grid | `no_hedge`, `bs_delta`, `whalley_wilmott`, `leland`, `delta_vega` | Black–Scholes price and delta; frictionless limit |
| `AmericanOption-v0` | American/Bermudan exercise as optimal stopping | Discrete: continue or exercise (masked) | `lsm`, `binomial_boundary`, `exercise_immediately`, `never` | CRR tree price, Black–Scholes European price |
| `Liquidation-v0` | Almgren–Chriss optimal liquidation, multi-asset, stochastic liquidity | Continuous sold fraction (or discrete grid) | `ac`, `twap`, `immediate` | Almgren–Chriss trajectory and efficient frontier |
| `OrderRouting-v0` | Smart order routing across venues with drifting hidden quality | Discrete venue, or split weights | `cheapest_fee`, `round_robin`, `greedy`, `oracle` | Oracle with zero regret |
| `RuntimeTrading-v0` | Position taking through the event runtime (risk engine, OMS, simulated venue) | Discrete targets or continuous | `flat`, `long`, `momentum`, `reversal` | Parity with `TradingNode` |
| `Wealth-v0` | Merton consumption-investment and goal-based wealth management | Continuous risky fraction (and consumption rate) | `merton`, `constant_mix`, `sixty_forty`, `all_cash`, `all_risky`, `browne_goal` | Merton fraction and consumption rate; Browne's goal policy |
| `PairsTrading-v0` | Cointegrated-pair statistical arbitrage with a causal Kalman or rolling-OLS hedge | Discrete short/flat/long spread, or continuous | `flat`, `bollinger`, `bertram` | Bertram (2010) optimal bands |
| `StatArb-v0` | Multi-asset statistical arbitrage on out-of-sample PCA factor residuals (Guijarro-Ordonez, Pelger and Zanotti 2026) | Continuous residual allocation, normalised to unit L1 norm | `flat`, `ou_threshold`, `contrarian` | Avellaneda and Lee (2010) s-score rule |
| `VNTrading-v0` | Vietnamese stocks under HOSE/HNX/UPCoM rules: price bands, lots, T+2, sale tax, ATO/ATC | Discrete (per-asset levels and order types), masked | `cash`, `buy_and_hold`, `sma_trend`, `equal_weight_monthly` | None; the venue rules are enforced |
| `StrategySelection-v0` | Choose one of several strategies each period (bandit) | Discrete arm | `random`, `fixed:<name>`, `trailing_best`, `oracle_fixed`, `best_fixed_in_sample` | Regret against the best strategy in hindsight |

All ids are prefixed `vietquant/`. Baselines live in `vietquant.rl.policies` and `book_policies` (Trading, Portfolio, Execution, Market making) and in `baseline_policies(env)` of each newer environment's module (`hedging`, `optimal_stopping`, `liquidation`, `routing`, `runtime_env`, `wealth`, `pairs`, `statarb`, `vn_trading`, `bandits`, `multiagent`). A policy is any callable `policy(observation, info=None) -> action`, and baselines that read the environment must be built for the environment they play.

Every environment keeps the same contract, which `rl.check_env(env)` asserts (and `vietquant rl check ID` runs):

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
| `reward` | `log_return`, `pnl`, `differential_sharpe` (Moody and Saffell), or `{"type": "risk_adjusted", "drawdown_penalty": x, "turnover_penalty": y}`. See also [reward shaping](#reward-shaping). |
| `episode_length`, `random_start` | Steps per episode (the whole period) and whether each episode starts at a random bar (false). Without `random_start`, every episode on the same data is the same window whatever the seed, so evaluating a deterministic policy over many episodes repeats one result. |
| `start`, `end` | Restrict the tradable period. Use them to split train and test in time. |
| `stop_equity` | Fraction of initial equity at which the episode terminates (0). |

`env.split(start=..., end=...)` returns a sibling environment on the same data, restricted to another period. `info` holds `ts`, `equity`, `position`, `target_position`, `price`, `cost`, `turnover`, `pnl`, `drawdown`, `step`, `episode_seed` and `ruined` (equity at or below `stop_equity`, which ends the episode); per step, `pnl - cost` is the change in equity.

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

### Hedging

The agent has sold an option (or a portfolio of them) and received the model premium, and hedges with the underlying at `n_steps` dates under proportional costs (Buehler et al., 2019). The underlying follows `vietquant.synth` GBM, Heston or Merton dynamics. Observation: `time_to_maturity`, `log_moneyness`, the current `hedge` and optionally the variance and the reference delta (`bs_delta_feature`). Rewards: `pnl`, `mean_variance` or the sparse `entropic` utility. The cumulative P&L of an episode equals terminal wealth minus the option payoff, whatever the intermediate marks. The marks, the default premium and the reference delta are model values: Black–Scholes, Merton's series, or for Heston the semi-analytic price at the current variance (Lewis's single integral, with the characteristic-function terms of each remaining maturity computed once, and the COS method of `derivatives.heston.HestonModel` where that integral does not converge). A Heston episode of 21 dates took a median 10 ms of CPU time with the defaults and 17–67 ms with vol of vol 1–1.5, against 0.16 ms under GBM; with vol of vol 2–4 and `rho = −0.99` the variance often sits at zero, where the integral converges slowly, and an episode of 12 dates took 0.3–1 s (2–9 s with vol of vol 4, `rho = −0.999` and `kappa = 0.1`). The Greeks are only computed when something asks for them (the `bs_delta` feature or a baseline). Parameters whose at-the-money marks at zero variance cannot be computed are refused when the environment is built. Under Heston that model delta is not the minimum-variance hedge: for a 3-month at-the-money call with the default `rho = -0.7` it left a terminal P&L standard deviation of 1.46 against 1.28 for the Black–Scholes delta at the average volatility, on the same 1,000 episodes. `hedging.evaluate_hedger`, `cvar`, `entropic_risk` and `indifference_price` summarise a terminal-P&L distribution. Config keys include `model`, `s0`, `kind`, `strike`, `maturity`, `n_steps`, `rate`, `sigma`, `cost`, `hedge_option`, `action`, `reward`, `risk_aversion`, `premium` and `seed`. Limits: one underlying, no dividends and no bid-ask spread beyond proportional costs; Heston and Merton marks are model prices ([tutorial 13](tutorials/13-deep-hedging-and-derivatives.md)).

### American option exercise

At each date the agent chooses `continue` or `exercise` (exercise is masked where not allowed, and forced at maturity). The reward is the discounted payoff on the exercise date, so a policy's mean return is a lower bound on the option price up to Monte Carlo error. `kind`, `s0`, `strike`, `maturity`, `rate`, `dividend`, `model` (`gbm` or `heston`), `sigma`, `n_dates` and `exercise_every` (greater than 1 gives a Bermudan option) configure it; `optimal_stopping.european_price` and `binomial_price` give the references (GBM).

### Liquidation

Sell `shares` over `steps` periods under temporary and permanent impact (Almgren and Chriss, 2000). The action is the fraction of the remaining inventory to sell; the reward is the shortfall in basis points of notional plus a variance penalty. The closed-form optimal trajectory (`liquidation.ac_trajectory`, `ac_multi_trajectory` for correlated assets), the cost and variance of any schedule (`ac_cost_variance`) and the efficient frontier (`ac_frontier`) are exposed, and `env.ac_holdings(risk_aversion)` gives the optimum for the environment's parameters. Optional stochastic liquidity and volatility multipliers (`liquidity_vol`) are announced one period ahead, and are where an adaptive policy can beat the static schedule ([tutorial 17](tutorials/17-rl-execution-and-deployment.md)).

### Order routing

Each child order goes to one venue (`actions="venue"`) or is split across them (`"split"`). Venues have public fees and latency and hidden, randomly drifting fill probability and adverse selection; the observation holds only the agent's own running estimates. `info["regret"]` is pseudo-regret against the oracle, which reads the hidden parameters and chooses among the actions the agent can take (a split sends the whole child order or nothing).

### Runtime trading

`RuntimeTradingEnv` drives a `vietquant.runtime` node (clock, bus, cache, OMS, risk engine, ledger and simulated venue) over a replayed event stream, one decision interval per step. Observation: the last `lookback` log returns between decision points, their standard deviation and the position as a fraction of equity. Action: a target position among `targets` (default `[-1, 0, 1]`) as a fraction of `exposure` times equity, turned into at most one market order that goes through the risk engine and the venue. Reward: the equity change over the interval in percent of initial equity. Event sources: `node` (any `TradingNode` backtest config), `synth` (a fresh `vietquant.synth` path per episode, the default) or `lake`. See [deployment](#deployment).

### Wealth

An investor allocates between a risky asset (GBM, or hidden regimes) and cash over `horizon` years, optionally consuming. `mode="utility"` is the discounted CRRA objective of Merton (1971); `mode="goal"` pays 1 if terminal wealth reaches `target`. The observation holds only `time_remaining`, `wealth_ratio` and the last return, so the agent must infer the market's parameters from experience, while `baseline_policies` receives them. Keys include `gamma`, `mu`, `sigma`, `r`, `horizon`, `steps_per_year`, `consume`, `mode` and `regimes`.

### Pairs trading

Trade the spread of two cointegrated assets with a hedge ratio from a causal Kalman filter, rolling OLS or a fixed ratio. Observation: the z-score and its velocity, the half-life, the position and time remaining. Orders decided on bar *t* fill at the close of bar *t + 1*, and costs apply to both legs. Without `data` a fresh pair is drawn per episode; with `data` and two symbols it replays fixed bars and the [split rule](#experiments-from-one-config) applies.

### Vietnamese equities

A long-only cash portfolio of `K` stocks under the venue rules from [`vietquant.markets`](markets.md): price bands (HOSE ±7%, HNX ±10% as before its shares moved to HOSE after 2026-12-23, UPCoM ±15%) with locked ceilings and floors that cannot fill, board lots of 100, T+2 settlement enforced through `action_mask()`, commission and the 0.1% sale tax, and ATO and ATC orders. It runs on synthetic jump-diffusion bars or on bars you give it (the bundled `examples/lab/vn_hose_bars.csv` works), with optional `corporate_actions`. See [tutorial 9](tutorials/09-vietnamese-market.md) for the venue rules.

### Strategy selection

A bandit problem: each period pick one of several strategies and see only the chosen arm's return. The context is what is known at decision time, and the reward is next-period return. `baseline_policies` includes the oracle best fixed strategy and the best in-sample, so regret is measurable. The bandit agents below are built for it.

## Wrappers

```python
env = rl.NormalizeObservation(rl.FrameStack(env, 4))
```

| Wrapper | Effect |
|---|---|
| `TimeLimit(env, max_steps)` | Truncates long episodes. |
| `FrameStack(env, k)` | Stacks the last `k` observations. |
| `NormalizeObservation(env, clip=10)` | Running mean and variance from observations already seen. Call `freeze()` before evaluation: it stops the updates and keeps the statistics learned so far, also through the seeded resets of `evaluate_policy` and `compare_policies` (a seeded reset returns to the statistics of the last `freeze()` or `set_state()`, else to the empty start). Move statistics between environments with `get_state()` and `set_state()`. |
| `ScaleReward(env, scale)` | Multiplies rewards. |
| `ClipAction(env)` | Clips continuous actions into the space. |
| `DiscretizeAction(env, bins)` | Turns a low-dimensional continuous action into a grid. |
| `RecordEpisode(env)` | Collects each step into a `Table` (`.table()`). |
| `rewards.RewardWrapper(env, reward, **params)` | Replaces the reward with a [shaped](#reward-shaping) one. |
| `robustness.DomainRandomization`, `LatencyWrapper` | Resample environment parameters at each reset; delay the action by whole decisions (a delayed action that the action mask no longer allows becomes the neutral action, or the first allowed one, and `info["latency_replaced"]` says so). See [robustness](#robustness). |

## Agents

Names resolve through `rl.make_agent(name, env, **params)`; `vietquant rl agents [--json]` lists them and whether each is installed. Every agent has `learn(env, episodes, seed)` (one record per episode), `act`, `policy()` (greedy, respects action masks) and a JSON round trip (`to_dict()`, `Agent.from_dict`). Agents with a stdlib implementation ("core" and "extended") need no extra. Names with the `sb3:` and `torch:` prefixes need the `drl` extra and load PyTorch only when built.

| Family | Names | Actions | Extra | Notes |
|---|---|---|---|---|
| Baselines | `random` | Both | none | Uniform over valid actions. |
| Tabular and linear | `q_learning`, `sarsa`, `linear_q`, `dyna_q` | Discrete | none | TD control over binned or polynomial features; `dyna_q` adds a learned model for planning. |
| Policy search | `reinforce`, `cem` | Both | none | REINFORCE with a baseline; cross-entropy method over a linear policy. |
| Policy gradient, actor-critic | `a2c`, `ppo` | Both | none | Pure-Python MLP networks with GAE (`policy_gradient.py`). |
| Risk-sensitive | `cvar_pg`, `mean_variance_pg`, `exp_utility_q` | Both / Both / Discrete | none | Optimise CVaR, mean-variance or exponential utility of the episode return instead of its mean. |
| Model-based | `dyna_q`, `lg_mpc` | Discrete / Both | none | `lg_mpc` fits a linear-Gaussian model and plans by model-predictive control. |
| Bandits | `bandit_epsilon_greedy`, `bandit_ucb1`, `bandit_discounted_ucb`, `bandit_sliding_window_ucb`, `bandit_exp3`, `bandit_linucb`, `bandit_linear_thompson` | Discrete | none | Non-contextual, non-stationary and contextual bandits; built for `StrategySelection-v0` and routing. |
| Offline | `fitted_q`, `cql`, `behaviour_cloning` | Discrete (BC also continuous) | none | Learn from a logged `TransitionDataset`; see [offline RL](#offline-rl-and-off-policy-evaluation). |
| Stable-Baselines3 | `sb3:ppo`, `sb3:a2c`, `sb3:dqn`, `sb3:sac`, `sb3:td3`, `sb3:maskable_ppo`, plus sb3-contrib `sb3:qrdqn`, `sb3:recurrent_ppo`, `sb3:trpo`, `sb3:ars`, `sb3:tqc` | Per algorithm | `drl` | Deterministic CPU training; see [deep RL](#deep-reinforcement-learning). |
| PyTorch DQN family | `torch:dqn`, `torch:double_dqn`, `torch:dueling_dqn`, `torch:nstep_dqn`, `torch:per_dqn`, `torch:c51`, `torch:qrdqn`, `torch:rainbow_lite` | Discrete | `drl` | Value-based agents on PyTorch. |
| PyTorch offline | `torch:fqi`, `torch:cql`, `torch:bc`, `torch:bcq`, `torch:iql` | Discrete | `drl` | Deep versions of the offline learners, including IQL and discrete BCQ. |

```python
agent = rl.make_agent("linear_q", env, alpha=0.05)
records = agent.learn(env, episodes=200, seed=1)      # one record per episode
policy = agent.policy()                               # greedy, respects action masks
saved = agent.to_dict()                               # JSON-ready; Agent.from_dict restores it exactly
```

The agents differ in what they can see: the pure-Python learners have fixed, small function classes. In the examples of this repository, a linear policy could not represent the delta hedge it was trained to imitate, and a coarsely binned Q-table could not locate an exercise boundary. Choosing a richer agent is a hypothesis to be tested against the baselines, not a default improvement.

## Reward shaping

`vietquant.rl.rewards` turns the period return of an environment into a training reward with online, causal shapers. Wrap an environment with `RewardWrapper(env, name, **params)`, or set the `reward` of an environment that has the option. `info` keeps the original reward in `original_reward`.

| Name | Reward |
|---|---|
| `return`, `log_return` | `R` and `log(1 + R)` (Kelly / log utility). |
| `dsr` | Differential Sharpe ratio (Moody and Saffell, 2001). |
| `dsr_downside` | The same construction for the Sortino ratio (downside deviation). |
| `utility`, `crra`, `cara` | `u(W_t) - u(W_{t-1})` for CRRA or CARA utility. |
| `drawdown` | `R` minus a coefficient times the increase of the drawdown. |
| `cvar` | `R` minus a penalty on shortfall below the running `alpha`-quantile (the Rockafellar–Uryasev term). |
| `cost_aware` | Gross return minus a weight times costs. |

```python
from vietquant.rl.rewards import RewardWrapper

wrapped = RewardWrapper(rl.make("vietquant/Trading-v0", episode_length=60), "dsr")
obs, info = wrapped.reset(seed=1)
obs, reward, term, trunc, info = wrapped.step(2)
print(sorted(k for k in info if k in ("original_reward", "period_return", "shaped_reward", "reward_source")))
```

```text
['original_reward', 'period_return', 'reward_source', 'shaped_reward']
```

Shaping changes what is *optimised*, not what happened. Compare agents on the original reward or on equity, never on the shaped reward. For risk-sensitive objectives, an agent that optimises them directly (`cvar_pg`, `mean_variance_pg`, `exp_utility_q`) is an alternative to shaping.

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
- `evaluate_policy(...)` returns mean, spread and a bootstrap confidence interval of the episode return, and `distinct_episodes`, the number of different paths among the episodes. When every episode replays the same path (a fixed data window, a noiseless simulator) it is 1 and the interval is `None`: one path seen many times is not a sample. `compare_policies` reports the same column, and gives no interval or p-value for the difference of two policies that both replay one path.
- `compare_policies(...)` runs every policy on the same episode seeds and reports the paired difference from the baseline with a p-value.
- `learning_curve(records, window)` smooths training records.
- A stateful policy (one that remembers earlier steps, such as the policy of `sb3:recurrent_ppo`) has a `reset_state()` method. The evaluators, the experiment runner, tuning, offline evaluation, imitation and the multi-agent loops call it after every `env.reset` (`evaluate.reset_policy_state`). The recurrent policy refuses to act before its first reset, so a wrapper that drops the method fails instead of carrying memory from one episode into the next; your own wrappers must forward it.

Order-book environments have no calendar, so use disjoint seed ranges for training and testing. Several environments have analytic or oracle references (the catalog above); use them to check that an environment is right before trusting what an agent learns on it.

## Experiments from one config

`vietquant rl run CONFIG` trains an agent, evaluates it out of sample against baselines, and writes a dashboard. The **RL** page of `vietquant app` does the same interactively. `examples/rl/` has one config for each newer environment, and `examples/lab/rl_*.json` for the original four.

```bash
vietquant rl envs                                              # environments and their spaces
vietquant rl check vietquant/Execution-v0                      # contract check and steps per second
vietquant rl agents                                            # agents and whether each is installed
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
| `split` | **Required for environments that replay fixed bars:** every bar environment (`Trading-v0`, `Portfolio-v0`) and every environment that reports `uses_fixed_data` (`PairsTrading-v0`, `StatArb-v0` and `VNTrading-v0` with `data`, `StrategySelection-v0`). The agent trains on bars up to `train_end` and is tested on bars after it (`test_start` optional), and `env.config.start`/`end` are rejected next to it. Environments that draw fresh paths or books (hedging, liquidation, routing, wealth, runtime trading, the order-book environments) have no calendar to split: they use disjoint seed ranges for training, validation and testing instead. |
| `wrappers` | `normalize`, `frame_stack`, `time_limit`, `scale_reward`, `discretize`. Normalisation statistics are fitted on training episodes and frozen. |
| `agent` | An agent name and its parameters. |
| `train` | Episodes, and optional periodic greedy evaluation on training data. |
| `evaluate` | Test episodes, baselines (names or `{"name", "params", "label"}`) and bootstrap resamples. The first baseline is the reference for paired differences. |

The summary reports, for every policy on the same test episodes, the mean return with a confidence interval and the paired difference from the reference with a p-value. It warns for each baseline the agent does not beat. Test episodes of a bar environment are overlapping windows of one period, so their intervals are optimistic.

In Python, `vq.run_rl_experiment(config)` returns an `RLExperiment` with `summary`, `tables`, the dashboard `payload` and the trained `agent`. Measured example runs on this repository (one machine, default seeds; rerun them, they are deterministic):

| Config | Result |
|---|---|
| `hedging.json` | CEM mean-variance reward −1.07 against `bs_delta` −0.70, `leland` −0.69, `whalley_wilmott` −0.75 and `no_hedge` −12.24 (200 test episodes). Beats no hedging, loses to the delta rules. |
| `american_option.json` | Tabular Q 4.58 against LSM 5.31, binomial boundary 5.39 and `never` 4.90 (400 episodes). |
| `liquidation.json` | PPO −377.9 against Almgren–Chriss −375.1, TWAP −642.9 and immediate −1035. Close to the optimum, not above it. |
| `routing.json` | Linear Q −129.3 beats `greedy` −138.2, `round_robin` −142.1 and `cheapest_fee` −149.1, and trails the oracle −119.4. |
| `wealth.json` | PPO −0.190 against Merton −0.175 and sixty-forty −0.174. |
| `pairs.json` | Tabular Q −0.001 against Bollinger 0.030 and Bertram 0.045; it learns to do almost nothing. |
| `statarb.json` | CEM −0.004 against the Avellaneda–Lee `ou_threshold` rule 0.083, `contrarian` 0.083 and `flat` 0 (100 test episodes of 120 bars). The linear CEM policy does not find the reversal the rules exploit. |
| `vn_trading.json` | Linear Q stays in cash (0) against buy-and-hold −0.080 on the test window. |
| `runtime_trading.json` | Linear Q 7.59 against `long` 7.65: it learned to stay long. |

## Validation

[Tutorial 15](tutorials/15-validating-rl-strategies.md) runs all of this with outputs.

### Walk-forward

`vietquant rl walk-forward CONFIG [--json] [--export DIR] [--html FILE]` retrains and tests an agent over successive time folds (`train_bars`, `test_bars`, `step`, `embargo`, `anchored`, `retrain`, `episodes`), and compares it with baselines on the same test bars by a paired bootstrap over the per-fold returns. Training episodes keep the environment's `episode_length` and `random_start`; each test is one episode over the whole test window, deciding from the close before its first bar (the time-remaining observation counts down over that window). The test periods are disjoint (`step` must be at least `test_bars`), so the per-fold equity curves are stitched into one out-of-sample curve that holds every test bar once, in order. Bars are counted on the environment's own calendar (`env.bar_times`: its symbol's bars for `Trading-v0`, the bars all its symbols share for pairs, stat-arb and VN trading), so a day that one symbol misses, a late listing or a halt is no gap in a window. A test episode ended early by `stop_equity` stays flat to the end of its window and its fold row says `ruined`; a custom `env_factory` whose test episode misses bars of the window raises `ValueError` naming the fold. With `retrain=false` the agent from the first fold is frozen and tested on every fold, which measures how fast a fixed policy decays. In Python: `validation.run_walk_forward(config, base_dir)` or `validation.walk_forward(env_factory, agent_factory, data, ...)` with `bar_env_factory`. On the example (`examples/rl/walk_forward.json`, 7 folds) the retrained `linear_q` ends at −66% stitched against −11% for buy and hold (paired p = 0.13), and frozen after fold 0 it ends at −77% (p = 0.001): neither shows skill.

### Overfitting statistics

`validation.cscv(returns)` implements Combinatorially Symmetric Cross-Validation and the Probability of Backtest Overfitting (Bailey, Borwein, López de Prado and Zhu, 2017): how often the in-sample best of N configurations falls into the lower half out of sample. `validation.overfitting_report(returns)` adds the deflated Sharpe ratio of the selected configuration (Bailey and López de Prado, 2014), which discounts its Sharpe for the number of configurations tried, and the in-sample/out-of-sample degradation regression. `validation.policy_returns(env, policies, seed=...)` produces the input. PBO is about ranking: when every configuration profits, PBO can be high while the deflated Sharpe ratio is near 1, so read the report as a whole. Count every configuration you tried.

### Robustness

`vietquant.rl.robustness` stresses a policy against assumptions:

- `evaluate_robustness(env_factory, policy_factories, scenarios)` plays policies on markets simulated from [stress presets](synth.md#scenarios-and-stress-presets) (`crash`, `vol_spike`, `liquidity_drought`, `trend`, `mean_reverting`) or any scenario spec, with the same draws for every policy, and reports per-scenario mean, standard deviation, CVaR and worst case, and the **rank stability** across scenarios.
- `random_scenarios(n)` draws domain-randomised specs; `DomainRandomization` wraps an environment factory so an agent trains on a distribution of environments (judge it on held-out scenarios: training on a wide range is not evidence of robustness outside it).
- `LatencyWrapper`, `stress_evaluator` and `adversarial_stress` perturb costs and decision latency and search a box for the worst case found.
- `sensitivity_curve` traces a metric against one scenario parameter.
- `regime_conditioned_metrics` splits a policy's per-step returns by the causal regime labels of [`vietquant.regimes`](regimes.md).

Policies enter as factories `policy_factory(env) -> policy` because reference policies read their environment. Bar environments ignore traded volume. These tests measure sensitivity to the *assumed* dynamics, not behaviour in a real market.

## Tuning

`vietquant rl tune CONFIG [--json] [--export DIR] [--html FILE]` searches agent hyperparameters with grid, random, successive-halving or Hyperband (`vietquant.rl.tune`), over `choice`, `uniform`, `loguniform` and `int` spaces, with dotted names for nested agent parameters. The objective trains for `budget` episodes and scores the greedy policy on a validation environment (`RLObjective`), or you can pass any `objective(params, budget, seed)`. Equal seeds give equal results, also with `max_workers`.

Every result carries a **selection report** because the maximum of many noisy scores is optimistic: the number of configurations, the Sharpe, Probabilistic Sharpe Ratio and Deflated Sharpe Ratio of the winner (computed on the winner's per-episode advantage over the reference when the objective is a cost, `sharpe_basis` says which), `expected_max_null` (the best score to expect by luck if all configurations were equally skilled: their mean score plus the expected maximum of that many draws with the observed spread), a paired bootstrap *optimism* estimate in return units with a corrected score (only when the score is the mean episode return; otherwise `corrected_score` is `None` and `corrected_score_reason` says why), and a Bonferroni-adjusted p-value of the winner's difference from the reference. On `examples/rl/tune.json` (Hyperband, 49 configurations, 69 evaluations) the winner scores −360.4, the bootstrap optimism is 1.09 and the Bonferroni p-value against random actions is 0.0196. On an objective of pure noise, the best of 50 configurations shows a Sharpe of 1.9, a PSR of 0.98 and a deflated Sharpe ratio of 0.45 ([tutorial 15](tutorials/15-validating-rl-strategies.md#6-tuning-with-a-selection-bias-report)). Confirm the winner on fresh seeds or later data.

## Offline RL and off-policy evaluation

Offline RL learns from logged transitions without touching the environment, which is the normal situation in finance. [Tutorial 14](tutorials/14-offline-rl-and-ope.md) walks through it.

- **Datasets.** `offline.TransitionDataset` holds observations, actions, rewards, next observations, termination flags, the behaviour probability of each action and masks; it saves as JSONL or Parquet and converts to a `Table`. `offline.collect(env, behaviour, episodes, seed)` logs data with a behaviour policy that exposes its probabilities: `EpsilonGreedyPolicy`, `UniformPolicy`, `SoftmaxQPolicy` or a cloned `BehaviourCloningAgent`. The probabilities are what make importance sampling valid. `offline.from_runtime_recording(source)` builds a dataset from the `rl_decision` log events of a runtime node (see [deployment](#deployment)); a decision that is the last of its episode and has neither `terminal` nor `next_observation` is dropped and the episode ends truncated at the previous decision, so log `terminal` on the last decision.
- **Learners.** `fitted_q` (Fitted Q Iteration, with an optional BCQ restriction to supported actions through `bcq_threshold`), `cql` (Conservative Q-Learning), `behaviour_cloning`, and with the `drl` extra `torch:fqi`, `torch:cql`, `torch:bc`, `torch:bcq`, `torch:iql`. They fit with `agent.fit(dataset)`.
- **Off-policy evaluation.** `ope.evaluate_offline(dataset, policy, methods, gamma=, n_boot=)` estimates the value of a *different* policy from the data: importance sampling (`is`), weighted (`wis`), per-decision (`pdis`, `wpdis`), doubly robust (`dr`, with a cross-fitted fitted-Q-evaluation model) and the direct method (`fqe`), with bootstrap intervals over episodes and the Kish effective sample size (`ess_fraction`) of the importance weights. When every logged episode ends in a terminal state, FQE (and the model inside DR) is one stationary fitted Q. When some episodes were cut, the value depends on the steps left: FQE applies the fitted backup once per step from zero, each time on all transitions (assuming the dynamics do not change with time), up to the longest logged episode `H`; the FQE `iterations` option is then unused. With one time limit the estimate is the value of that many steps. With cut lengths of several values, it is the average over them: their distribution is estimated from the log (an episode that ended in a terminal state could have run longer), so the cut must be a time limit unrelated to what happens in the episode. At step `t`, DR averages over the cut lengths beyond `t`, which keeps it unbiased whatever the model; FQE itself is biased in small samples and wherever the model is wrong. `ope.monte_carlo_value(env, policy, episodes, seed=)` is the online truth on a simulator. Requirements: discrete actions, behaviour probabilities in the data, and a target that is a function of the observation and the action mask.
- **The study.** `vietquant rl offline CONFIG [--json] [--export DIR] [--html FILE]` (and `offline_study.run_offline_study(config, base_dir)`) logs or loads a dataset, fits the agents, estimates each policy off-policy and online, and checks whether OPE ranked the policies as the online values do. Config keys: `title`, `seed`, `env` (`id`, `config`), `behaviour` (`policy`: `random` or a baseline name, and `epsilon`), `dataset` (`episodes` or `file`, optional `save`), `agents` (`name`, `label`, `params`) and `evaluate` (`methods`, `gamma`, `n_boot`, `online_episodes`, `seed`). The estimates table has `policy`, `method`, `estimate`, `ci_low`, `ci_high`, `ess_fraction`, `n_episodes`, with `behaviour` and `online` rows as references. The summary's `fqe_horizon` is `H` for the finite-horizon FQE/DR model, or `None` when it is the stationary fit (or no model-based method ran).

What the example showed (`routing`, 300 logged episodes): FQE of an unconstrained fitted-Q policy said −2.6 where the online value was −23.7, effective sample sizes were 0.6% to 2.3%, and the offline ranking did not match the online one. OPE is dependable for targets close to the logger with a healthy effective sample size, and not otherwise. Look at `ess_fraction` first, and treat a large gap between FQE and the weighted estimators as a warning.

## Imitation learning

`vietquant.rl.imitation` learns from an expert, any `expert(observation, info) -> action`, typically a model-based baseline (Almgren–Chriss for execution, Avellaneda–Stoikov for market making, Black–Scholes delta for hedging). `behaviour_cloning(env, expert, agent, episodes=)` labels expert states and fits once; `dagger(env, expert, agent, rounds=, episodes_per_round=, beta_decay=)` (Ross, Gordon and Bagnell, 2011) iterates a mixture policy, asks the expert for the right action in every visited state and refits, which removes the compounding of errors of plain cloning. The learner sees only the observation, not the expert's privileged state. DAgger needs a live oracle, so it is simulator-only.

```python
from vietquant.rl import liquidation
from vietquant.rl.imitation import dagger

env = rl.make("vietquant/Liquidation-v0", actions="discrete")
expert = liquidation.baseline_policies(env)["ac"]
learner = rl.make_agent("behaviour_cloning", env, seed=0)
result = dagger(env, expert, learner, rounds=4, episodes_per_round=10, eval_episodes=10, seed=0)
for row in result.history.rows():
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
```

```text
{'round': 0, 'beta': 1.0, 'episodes': 10, 'new_samples': 100, 'total_samples': 100, 'agreement': None, 'mixture_return': -397.107, 'learner_return': -390.023}
{'round': 1, 'beta': 0.5, 'episodes': 10, 'new_samples': 100, 'total_samples': 200, 'agreement': 1.0, 'mixture_return': -412.188, 'learner_return': -390.023}
{'round': 2, 'beta': 0.25, 'episodes': 10, 'new_samples': 100, 'total_samples': 300, 'agreement': 1.0, 'mixture_return': -389.661, 'learner_return': -390.023}
{'round': 3, 'beta': 0.125, 'episodes': 10, 'new_samples': 100, 'total_samples': 400, 'agreement': 1.0, 'mixture_return': -331.768, 'learner_return': -390.023}
```

On this problem the expert is an open-loop function of time, so the learner matches it perfectly from the first round (agreement 1.0 in every later round) and DAgger has nothing to correct. Imitation helps where the expert's decisions depend on state the learner cannot reproduce from the first rounds' data.

## Vectorised environments

`vietquant.rl.vector` steps copies of an environment together. `SyncVectorEnv` runs `n` copies in plain Python; `make_vec(id, n, config, seed, backend="sync")` builds one from a registry id. The first `reset()` without a seed gives copy `i` the seed `seed + i`, where `seed` is the `seed` argument, else the config's `seed`, else 0 (`vietquant.rl.gym.make_vec` takes the config's). The copies thus get different episode seeds and differ wherever the seed changes an episode (simulated paths, a random start); a bar environment without `random_start`, such as the default `Trading-v0`, plays the same window in every copy. `backend="numpy"` (`Trading-v0` only, needs the `fast` extra) returns `BatchedTradingEnv`, which reproduces `n` `TradingEnv` copies with array arithmetic (the tests compare them step by step). Copies autoreset in the same step: the step that ends an episode already returns the first observation of the next, and `infos[i]["final_observation"]` and `["episode"]` carry the terminal observation and the episode's return and length. `benchmark_throughput(vec, steps)` measures it. Measured on this machine with random actions:

| Copies | `sync` (steps/s) | `numpy` (steps/s) |
|---|---|---|
| 8 | 358,229 | 262,575 |
| 256 | 346,412 | 6,597,017 |

The batched environment is slower than the plain one at 8 copies and about 19 times faster at 256. Gymnasium's vector API is available through `vietquant.rl.gym.make_vec`. These are throughput numbers on one machine for a simulator; they say nothing about trading performance.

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

The `drl` extra adds [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) and sb3-contrib (PyTorch). `train_sb3` trains PPO, A2C, DQN, SAC, TD3 or MaskablePPO on any environment and returns an ordinary VietQuant agent, so the evaluation tools and the experiment runner treat it like the tabular ones. The sb3-contrib algorithms (`sb3:qrdqn`, `sb3:recurrent_ppo`, `sb3:trpo`, `sb3:ars`, `sb3:tqc`) and the `torch:*` agents are available through `make_agent`.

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

- MaskablePPO trains and acts with the environment's action mask. The other discrete algorithms do not see the mask during training, but `act` never returns a masked action.
- Training runs on CPU with deterministic PyTorch algorithms; equal seeds give identical weights. Optional `VecNormalize` statistics are frozen for evaluation.
- `agent.to_dict()` embeds the SB3 model and normalisation statistics, so `Agent.from_dict` and `agent.save(path)` / `load_sb3(path)` round-trip it. Replay buffers of off-policy algorithms are not saved.
- `agent.learn(env, episodes, seed=)` trains until that many episodes have finished, even when episodes grow longer than the first one that sized the step budget; an episode that reaches 100,000 steps raises (wrap the environment in `TimeLimit`).
- Known upstream problem: with PyTorch 2.16 on macOS arm64, every LSTM forward pass without gradients fails with `RuntimeError: could not create a primitive`, so `sb3:recurrent_ppo` can neither train nor act there. PyTorch 2.15 works.

## Multi-agent reinforcement learning

`vietquant.market.multiagent` simulates a population of heterogeneous traders on the price-time priority book: noise traders, fundamentalists, chartists, ladder market makers, adaptive Avellaneda–Stoikov makers and informed traders, around a latent fundamental value with jumps and a two-state volatility regime. Accounts are zero-sum and the book is never crossed.

```python
from vietquant.market.multiagent import simulate_agents

result = simulate_agents(duration_s=1800, seed=1)
facts = result.stylised_facts()    # 1-second returns
facts["kurtosis"], facts["acf_returns"][0], facts["acf_abs"][0]
# (94.54256021448694, -0.023025026863047093, 0.32037116365503243)
```

The default population produces fat tails, near-zero return autocorrelation and volatility clustering; over 12 seeds of 1800 s the median kurtosis was 63 and the lag-1 autocorrelation of absolute returns 0.31. These facts persist without the exogenous jumps (median kurtosis 13.7). The defaults are hand-tuned, not calibrated: the tail index is heavier than in real markets. `result.book_payload()` renders in the order-book dashboard.

`vietquant/MultiAgentMarket-v0` places a learner in this market as a market maker (`role="market_maker"`) or a directional trader (`role="trader"`). Its orders join the same book, so the population trades against it and reacts to it. `ParallelMarketEnv` exposes a PettingZoo-style API for several learners without adding a dependency.

`vietquant.rl.marl` trains several learners together and `vietquant rl marl CONFIG [--json] [--export DIR] [--format csv|parquet] [--html FILE]` runs it from a config (`train_marl(config)` returns a `MARLResult`; [tutorial 16](tutorials/16-multi-agent-markets.md) shows the outputs):

| `method` | What it does |
|---|---|
| `independent` | Each learner is an ordinary agent that treats the others as part of the environment; a lock-step hub advances the shared market (Tan, 1993). |
| `fictitious_play` | Each iteration every player learns a best response to the average policy of the others and adds it to its history (Brown, 1951; Heinrich, Lanctot and Silver, 2015). Reports estimated exploitability and the empirical game. |
| `league` | Learners train against baselines and past snapshots, weighted by how often the opponent beats them (prioritised fictitious self-play); the pool is rated with Elo and TrueSkill. |
| `ctde` | Centralised training, decentralised execution: a linear softmax actor per agent on its own observation and a value baseline on the joint observation (Lowe et al., 2017). |

Evaluation tools: `play` (policies against each other, paired by seed), `empirical_game`, `nash_conv`, `fictitious_play_matrix`, `nash_2x2` (exact exploitability for matrix games), `best_response_gain`, `elo_ratings`, `rate_policies`, `market_quality` (spread, depth, volatility, trade count, and pricing error against the hidden fundamental) and `welfare_split` (profit and loss by participant kind). The result's tables are `training`, `evaluation` (learned policies against the seat's baselines with the paired error), `market_quality` and `welfare`, plus `exploitability` and `payoff`, `league_ratings` or `critic` by method. The dashboard payload is `MARLResult.payload()` (kind `marl`). A learner is only judged against the seat's baselines.

## Analytic baselines and exchange latency

`vietquant.rl.analytic` holds closed-form agents in the style of `mbt_gym`. They need no training and give a reference that a learned policy must beat. Everything is plain floats and deterministic.

```python
from vietquant.rl.analytic import (
    AvellanedaStoikov, CarteaJaimungalExecution, ac_continuous, as_maker_policy,
)

# Avellaneda–Stoikov (2008): r = s - q γ σ² τ,  spread = γ σ² τ + (2/γ) ln(1 + γ/k)
quoter = AvellanedaStoikov(gamma=0.1, sigma=2.0, k=1.5, horizon=60.0)
quotes = quoter.quotes(mid=100.0, inventory=3, t=10.0)
print(quotes.reservation, quotes.bid, quotes.ask)

# Cartea–Jaimungal liquidation: running penalty phi, terminal penalty alpha, impact k
ex = CarteaJaimungalExecution(initial=1000.0, horizon=60.0, k=0.05, phi=0.0005, alpha=5.0)
print(ex.schedule(6))                    # inventory at 7 equally spaced times
print(ex.speed(t=10.0, inventory=700.0)) # feedback trading speed

# Almgren–Chriss in continuous time (the discrete ac_trajectory, ac_cost_variance and
# ac_frontier of rl.liquidation are re-exported from the same module)
ac = ac_continuous(1000.0, 60.0, sigma=0.3, eta=0.05, risk_aversion=0.4)
print(ac["kappa"], ac["expected_cost"], ac["variance"], ac["holdings"](30.0))

# Avellaneda–Stoikov as a discrete policy for the multi-agent market maker
import vietquant.rl as rl
env = rl.make("vietquant/MultiAgentMarket-v0", {"role": "market_maker", "horizon_s": 10, "warmup_s": 5})
policy = as_maker_policy(env, gamma=0.1, k=1.5, sigma_ticks=2.0)
obs, _ = env.reset(seed=1)
print(env.action_names[policy(obs)])
```

The Cartea–Jaimungal constants are derived for the cost `∫(k ν² + φ q²)dt + α q_T²` (see the module docstring); `phi = 0` gives a constant speed and `alpha = math.inf` forces the inventory to zero at `T`. `as_maker_policy` maps the optimal depths to the styles `improve`, `touch`, `back` and `none` and needs a `role: "market_maker"` environment.

The agent-based market of `vietquant.market.multiagent` can run with ABIDES-style latency. Pass `pipeline=ExchangePipeline(...)` (or a mapping) to `AgentMarket` or `simulate_agents`:

```python
from vietquant.market.latency import ExchangePipeline, MatrixLatency
from vietquant.market.multiagent import AgentMarket

pipeline = ExchangePipeline(
    order_entry={"kind": "cubic", "min_s": 0.002, "scale_s": 0.001},  # agent -> exchange
    matching_s=0.0005,                                                  # exchange processing
    market_data=MatrixLatency({"market_maker": 0.001}, default=0.05), # exchange -> agent
)
market = AgentMarket(seed=1, pipeline=pipeline)
market.advance(30.0)

# two outside accounts send at the same instant: the smaller sampled delay reaches the book first
fast, slow = market.add_account("fast"), market.add_account("slow")
ask = market.best_ask
market.send(fast, buy=True, lots=1, price=ask)
market.send(slow, buy=True, lots=1, price=ask)
market.advance(31.0)
```

Built-in participants send their orders through the pipeline (they reach the book after `order_entry + matching_s`) and decide on the touch and mid history of `t - market_data`. Outside accounts keep the immediate gateway (`limit`, `market`, `cancel`); `send`, `send_cancel` and `quote_for` are their delayed counterparts. Latency models are `ConstantLatency`, `MatrixLatency` (by agent name, then kind), `JitterLatency` and `CubicLatency`; all draws come from a generator derived from the market seed, so equal seeds give equal runs. Without `pipeline` the market is unchanged.

Limits / not modelled: acknowledgements and own fills reach the agent without delay; the fundamental value and the volatility estimate are not delayed; there is no queueing or bandwidth model; the Avellaneda–Stoikov formulas assume Brownian prices and exponential fill intensities, which the agent-based market only approximates. The latency parameters are illustrative, not calibrated to any venue.

## Deployment

`RuntimeTradingEnv` trains through the same machinery that trades. It drives a `vietquant.runtime` node over a replayed event stream, and `PolicyStrategy` is the same agent as a runtime strategy, registered as **`rl_policy`**: any trained agent or policy plays in a `TradingNode` backtest, paper or live session through the identical observation builder, action decoder and order generator. With the same policy and the same replay, the environment and the node produce the same orders, fills and equity; the tests prove it and [tutorial 17](tutorials/17-rl-execution-and-deployment.md#5-parity-what-was-trained-is-what-trades) shows it fill by fill (24 and 87 identical fills in two runs).

```json
{"strategies": [{"name": "rl_policy",
                 "params": {"agent_file": "agent.json", "instrument": "SIM:AAA",
                            "lookback": 5, "targets": [-1, 0, 1], "exposure": 0.5}}]}
```

Give exactly one of `agent_file` (a JSON file from `vietquant rl run --save-agent` or `agent.to_dict()`; SB3 agents need the `drl` extra), `agent` or, from Python, a callable `policy`. The observation and action parameters (`lookback`, `targets`, `actions`, `exposure`, `band`, `decision_on`, `decision_every`, …) must equal the ones the agent was trained with, and the agent's spaces are checked at construction. `make_strategy("rl_policy", ...)` and `vietquant live run` register the name on first use; `register_policy_strategy()` does it explicitly. Replace `replay` with `feeds` for a paper session (see [live trading](live.md) and [tutorial 12](tutorials/12-paper-trading.md)); a policy trained on daily bars cannot be pointed at a tick feed without retraining.

Because the risk engine is part of the environment, a policy that asks for more than the limits allow is rejected in training exactly as it will be in the node (with the defaults, an agent at 100% exposure had 17 of its 18 orders rejected for the leverage limit).

To turn a node's decisions into a dataset, log one `LogEvent` per decision with the message `rl_decision` and an `observation`, `action` and `reward` (JSON strings), plus `behaviour_prob`, `episode`, `terminal` and `mask` where they apply, record `kinds: ["log"]`, and load it with `offline.from_runtime_recording(path, log_source=...)`. [Tutorial 17](tutorials/17-rl-execution-and-deployment.md#6-logging-decisions-for-offline-rl) has a working logging strategy. Evaluate any new policy off-policy first.

## Write your own environment

Subclass `rl.Env`, set `observation_space`, `action_space`, `observation_names` and `action_names`, and implement `reset`, `step` and `from_config`. Then:

```python
rl.check_env(MyEnv(...))                       # asserts the contract
rl.register("myorg/MyTask-v0", MyEnv, "One-line summary")
rl.make("myorg/MyTask-v0", {...})
```

Give it a `baseline_policies(env)` function in its module to make `walk-forward` and the experiment runner find its baselines.

## Limits

The environments are simulations. Bar environments fill completely at the next open and have no financing, borrow or margin model. The order-book simulator is illustrative, not calibrated to any venue, and its order flow does not respond to the agent beyond consumed liquidity; the agent-based market responds to the learner but has no latency, fees or self-trade prevention. The derivative environments use textbook models with constant parameters; the routing venues and the wealth, pairs, statistical-arbitrage and strategy-selection markets are synthetic processes, and the Vietnamese environment enforces venue rules on synthetic or supplied bars, not on a recorded order book. Analytic references (Black–Scholes, Almgren–Chriss, Merton, the binomial tree) hold only inside their own models. Offline estimates depend on data coverage and fail quietly when it is thin; validation statistics (PBO, deflated Sharpe, selection reports) are only as honest as the count of configurations you report; parity between `RuntimeTradingEnv` and a node is shown on the simulated venue and does not extend to a real one. A policy that scores well here is a research result about the simulator, not evidence of tradable performance. See [methodology](methodology.md).
