---
description: "Compare a learned liquidation schedule with Almgren-Chriss, route orders and deploy a trained agent as a strategy."
---

# Tutorial 17: Execution, routing and deployment

You compare a learned liquidation schedule with the closed-form Almgren–Chriss optimum, route child orders across venues with hidden, drifting quality and measure regret against an oracle, then train an agent on the environment that runs through the event runtime (risk engine, order management, simulated venue) and deploy it as the `rl_policy` strategy of a `TradingNode`. You check that the environment and the node produce identical fills and equity, and log the node's decisions as a dataset for offline RL. The references are [Reinforcement learning](../rl.md#deployment) and [Live trading](../live.md).

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (or an editable install of the repo). Everything runs on the standard library and synthetic data. Run the commands from the repository root for sections 1 and 2, because the example configs are read from `examples/rl/`; for sections 3 to 5 make a scratch directory (`mkdir vq-rl-deploy && cd vq-rl-deploy`) and refer to the example config by its path. About 40 minutes. This is simulation and a backtest replay: nothing here sends an order anywhere, and the tutorial does not run a paper session with a trained agent.

## 1. Liquidation against the Almgren–Chriss optimum

`vietquant/Liquidation-v0` sells 1,000,000 shares over 10 periods under temporary and permanent market impact (Almgren and Chriss, 2000). The action is the fraction of the remaining inventory to sell this period; the reward is the negative implementation shortfall, in basis points of the initial notional, plus a variance penalty. With constant parameters the optimal schedule has a closed form, so the environment can be judged against the truth. The risk-aversion parameter moves the schedule along the efficient frontier:

```python
import vietquant.rl as rl
from vietquant.rl import liquidation as liq

env = rl.make("vietquant/Liquidation-v0")
print(env.describe()["observation"]["names"], env.describe()["action"]["type"])
print({k: getattr(env, k) for k in ("shares", "steps", "horizon", "sigma", "eta", "gamma", "risk_aversion")})
for lam in (0.0, env.risk_aversion, 10 * env.risk_aversion):
    x = env.ac_holdings(lam)
    cost, var = liq.ac_cost_variance([row[0] for row in x], env.horizon, env.sigma[0], env.eta[0], env.gamma[0], env.epsilon[0])
    print(f"lambda {lam:9.2e}  sells first period {1 - x[1][0] / x[0][0]:6.1%}  E[cost] {cost:12.2f}  sd {var ** 0.5:12.2f}")
```

```text
['time_left', 'inventory', 'price_dev', 'eta_mult', 'sigma_mult'] box
{'shares': [1000000.0], 'steps': 10, 'horizon': 5.0, 'sigma': [0.95], 'eta': [2.5e-06], 'gamma': [2.5e-07], 'risk_aversion': 2e-06}
lambda  0.00e+00  sells first period  10.0%  E[cost] 675000.00  sd   1134046.96
lambda  2.00e-06  sells first period  34.8%  E[cost] 1216743.02  sd    577009.22
lambda  2.00e-05  sells first period  72.0%  E[cost] 2929613.32  sd    195936.97
```

With no risk aversion the best schedule is TWAP (a tenth per period): the lowest expected cost and the highest variance. As risk aversion grows, the sale front-loads (35%, then 72% in the first period), paying more impact to cut the standard deviation of the shortfall, 1.13 million down to 0.20 million. There is no best point on this frontier without a risk-aversion parameter; the environment uses `risk_aversion` in its reward. Now train PPO (a pure-Python actor-critic from the `extended` agents) against that schedule, with a stochastic liquidity multiplier (`liquidity_vol: 0.3`) that the static schedule ignores:

```bash
vietquant rl run examples/rl/liquidation.json
```

```text
Optimal liquidation · PPO vs the Almgren-Chriss schedule: vietquant/Liquidation-v0, agent ppo
trained 2000 episodes: mean return -530.3 (first 100) -> -393.1 (last 100)
out-of-sample, 200 episodes (reference ac):
  agent                mean    -377.9  CI [-398.7, -360.3]  diff -2.838 (p=0.002)
  ac                   mean    -375.1  CI [-394.6, -357.7]
  twap                 mean    -642.9  CI [-676.6, -614]  diff -267.8 (p=0.002)
  immediate            mean     -1035  CI [-1079, -994.2]  diff -659.5 (p=0.002)
agent does not beat ac: -2.838, p=0.002
agent beats twap: +265, p=0.002
agent beats immediate: +656.6, p=0.002
warning: Simulated results on caller-supplied or synthetic data; not evidence of tradable performance, venue rules or execution quality.
warning: The agent does not beat ac (mean difference -2.838, paired p = 0.002).
```

The learner improves from -530 to -393 in training and, out of sample, lands within 3 units of the analytic schedule (-377.9 against -375.1, rewards in basis points of notional) and far ahead of TWAP and selling everything at once. The paired difference from AC is small but significant (p = 0.002, it is consistently behind on the same episodes), so the honest summary is "close to optimal, not better". The environment has a stochastic liquidity multiplier, which is the one place where an adaptive policy could in principle beat the static AC schedule; at 2,000 episodes this agent has not found that edge.

## 2. Routing across venues: regret against an oracle

`vietquant/OrderRouting-v0` sends 50 child orders, each to one venue. Each venue has a public fee and latency and hidden fill probability and adverse selection that drift over the episode; the agent only sees its own running estimates of fill rate and cost. It is a non-stationary contextual bandit, and the oracle, which reads the hidden parameters, defines zero regret.

```bash
vietquant rl run examples/rl/routing.json
```

```text
Smart order routing · linear Q vs greedy, fee-based and oracle routers: vietquant/OrderRouting-v0, agent linear_q
trained 600 episodes: mean return -138.4 (first 30) -> -128.7 (last 30)
out-of-sample, 60 episodes (reference greedy):
  agent                mean    -129.3  CI [-131, -127.7]  diff +8.865 (p=0.002)
  greedy               mean    -138.2  CI [-139.9, -136.5]
  round_robin          mean    -142.1  CI [-143.2, -141.1]  diff -3.953 (p=0.002)
  cheapest_fee         mean    -149.1  CI [-150.7, -147.7]  diff -10.95 (p=0.002)
  oracle               mean    -119.4  CI [-121.2, -117.7]  diff +18.81 (p=0.002)
agent beats greedy: +8.865, p=0.002
agent beats round_robin: +12.82, p=0.002
agent beats cheapest_fee: +19.82, p=0.002
agent does not beat oracle: -9.948, p=0.002
warning: Simulated results on caller-supplied or synthetic data; not evidence of tradable performance, venue rules or execution quality.
warning: The agent does not beat oracle (mean difference -9.948, paired p = 0.002).
```

Here a learner works: the linear Q-agent beats the observation-only greedy router by 8.9 basis points per episode (p = 0.002 on the same 60 episodes), beats round robin and the naive cheapest-fee rule, and stays 9.9 behind the oracle, which no real router can match because it reads hidden state. The environment reports pseudo-regret per step in `info["regret"]`. For the rule baselines:

```python
from vietquant.rl import routing

env = rl.make("vietquant/OrderRouting-v0")
print(env.describe()["action"]["names"], "| child orders per episode:", env.n_orders)
for name, policy in routing.baseline_policies(env).items():
    regrets = []
    for seed in range(60):
        obs, info = env.reset(seed=1_000 + seed)
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(policy(obs, info))
            done = terminated or truncated
        regrets.append(info["regret"])
    print(f"{name:13s} mean regret per episode {sum(regrets) / len(regrets):6.2f} bps")
```

```text
['lit', 'maker_rebate', 'dark', 'alt_lit'] | child orders per episode: 50
cheapest_fee  mean regret per episode  27.90 bps
round_robin   mean regret per episode  22.23 bps
greedy        mean regret per episode  18.66 bps
oracle        mean regret per episode   0.00 bps
```

Chasing the lowest fee is the costliest rule: the venue with the rebate has the worst hidden fill quality. The learned agent's edge comes from the estimates in its observation. Venue quality here is synthetic and drifts as a random walk, so the lesson is about method (regret against an oracle, a non-stationary bandit), not about any venue.

## 3. Train through the event runtime

The earlier environments are models of a problem. `vietquant/RuntimeTrading-v0` takes a decision interval of a *replayed event stream* through the same machinery as a paper or live node: the clock, the cache, the risk engine, the order management system, the ledger and the simulated venue with its market rules, latency and fees. An order the risk engine rejects never reaches the venue, and the agent sees the effect in its next observation. The reward is the equity change over the decision interval, in percent of initial equity.

```bash
vietquant rl check vietquant/RuntimeTrading-v0
```

```text
vietquant/RuntimeTrading-v0: contract OK
  observation: 7 values
  action: discrete(3)
  speed: 16,203 steps/s over 245 random steps
```

The observation is the last five log returns between decision points, their standard deviation, and the signed position value as a fraction of equity. The action selects a target position (`targets`, default `[-1, 0, 1]`) as a fraction of `exposure` times equity; the environment turns the change into at most one market order. Train a linear Q-agent at 50% exposure on the environment's default data (a fresh 250-bar GBM path per episode). Save the example config with one change as `train.json`:

```json
{
  "title": "Runtime bridge · linear Q at 50% exposure",
  "seed": 8,
  "env": {"id": "vietquant/RuntimeTrading-v0", "config": {"exposure": 0.5}},
  "agent": {"name": "linear_q", "params": {"alpha": 0.05}},
  "train": {"episodes": 200, "eval_every": 50, "eval_episodes": 5},
  "evaluate": {"episodes": 20, "baselines": ["long", "flat", "momentum"], "n_boot": 1000}
}
```

```bash
vietquant rl run train.json --save-agent agent.json
```

```text
Runtime bridge · linear Q at 50% exposure: vietquant/RuntimeTrading-v0, agent linear_q
trained 200 episodes: mean return -0.3652 (first 10) -> 0.634 (last 10)
out-of-sample, 20 episodes (reference long):
  agent                mean     3.748  CI [-0.6338, 8.135]  diff +0 (p=1.000)
  long                 mean     3.748  CI [-0.6338, 8.135]
  flat                 mean         0  CI [0, 0]  diff -3.748 (p=0.082)
  momentum             mean    -1.432  CI [-4.321, 1.287]  diff -5.18 (p=0.086)
agent does not beat long: +0, p=1.000
agent does not beat flat: +3.748, p=0.082
agent does not beat momentum: +5.18, p=0.086
warning: Simulated results on caller-supplied or synthetic data; not evidence of tradable performance, venue rules or execution quality.
warning: Only 20 test episodes: confidence intervals are wide and the p-values weak.
warning: The agent does not beat long (mean difference +0, paired p = 1.000).
warning: The agent's mean advantage over flat (+3.748) is not significant (paired p = 0.082).
warning: The agent's mean advantage over momentum (+5.18) is not significant (paired p = 0.086).
```

The agent's mean is exactly the `long` rule's: it learned to stay long, which on a drifting synthetic market (`mu = 0.07`) is the benchmark, and it does not beat it (and with 20 episodes it is not significantly different from flat either). That is a normal outcome for a fresh learner on a simulator with a positive drift; the interesting part of this section is not the score but what comes next: the trained agent is now a file, `agent.json`, that the runtime can load.

## 4. Deploy it as the `rl_policy` strategy

`rl_policy` is a built-in runtime strategy name. Its parameters are those of the environment: `instrument`, `lookback`, `targets`, `exposure`, `band`, `decision_on`, and so on, and they must equal the ones the policy was trained with (the agent's observation and action spaces are checked at construction). It takes exactly one policy source: `agent_file` (the JSON from `--save-agent`), `agent` or, from Python, a callable `policy`. Save this node config as `node.json`; it replays 250 synthetic daily bars of `SIM:AAA`, charges 10 bps and records the fills:

```json
{
  "mode": "backtest",
  "account": {"initial_cash": "100000"},
  "replay": {"synthetic": {"symbols": ["AAA"], "periods": 250, "seed": 3, "start": "2025-01-01T00:00:00+00:00"}},
  "venue": {"type": "sim", "commission_bps": "10"},
  "strategies": [
    {"name": "rl_policy", "params": {"agent_file": "agent.json", "instrument": "SIM:AAA", "exposure": 0.5}}
  ],
  "record": {"dir": "runs/rl", "kinds": ["fill"]}
}
```

```bash
vietquant live run node.json
```

```text
mode: backtest   events: 250
orders: 24 {'filled': 24}   fills: 24
cash: 53479.49142   equity: 105407.77142   fees: 990.02858
position SIM:AAA: 316
```

The bare CLI knows the `rl_policy` name: it registers it on first use. The agent traded 24 times and ends at 105,407.77. In `paper` mode the same strategy entry would run with `feeds` instead of `replay` (see [tutorial 12](12-paper-trading.md) and the [node config reference](../live.md#node-config-reference)); what you train on has to have the same decision cadence as what you deploy on, and an agent trained on daily bars cannot be pointed at a tick feed without retraining. That session is not run here.

## 5. Parity: what was trained is what trades

The claim of the runtime environment is that the same policy produces the same orders in `RuntimeTradingEnv` and in the node, because both use one observation builder, one action decoder and one order generator. Check it: play the agent through the environment on the node's replay and venue (the environment re-draws a fresh path each episode by default, so `reseed` is turned off to replay the node's data), then run the node from Python and compare every fill. Save as `parity.py`:

```python
import json
from pathlib import Path

from vietquant.rl.agents import Agent
from vietquant.rl.runtime_env import RuntimeTradingEnv, baseline_policies
from vietquant.runtime.node import TradingNode

node_config = json.loads(Path("node.json").read_text())
agent = Agent.from_dict(json.loads(Path("agent.json").read_text()))
policy = agent.policy()

def fills_of(fills):
    return [(f.ts_init, f.side.value, str(f.quantity), str(f.price), str(f.fee)) for f in fills]

# 1. the policy plays one episode of the environment on the node's replay and venue
env_config = {k: node_config[k] for k in ("account", "replay", "venue")}
env = RuntimeTradingEnv.from_config({"node": env_config, "instrument": "SIM:AAA", "exposure": 0.5, "reseed": False})
obs, info = env.reset(seed=0)
done, rejects = False, 0
while not done:
    obs, reward, done, truncated, info = env.step(policy(obs, info))
    rejects += info["rejects"]
env_fills = fills_of(env.fills)
print("env :", len(env_fills), "fills", "rejects", rejects, "equity", env.runtime.accounting.equity)

# 2. the same agent as the rl_policy strategy of a TradingNode
result = TradingNode(node_config, base_dir=Path(".")).run()
node_fills = fills_of(result.fills)
print("node:", len(node_fills), "fills", "equity", result.account.equity)
print("identical fills:", env_fills == node_fills, "| identical equity:", env.runtime.accounting.equity == result.account.equity)
print(node_fills[0])

# 3. a rule with many trades: the momentum baseline, as the environment's policy and as the strategy's
momentum = baseline_policies(env)["momentum"]
obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, done, truncated, info = env.step(momentum(obs, info))
env_fills = fills_of(env.fills)
cfg = {**node_config, "strategies": [{"name": "rl_policy", "params": {"policy": momentum, "instrument": "SIM:AAA", "exposure": 0.5}}]}
result = TradingNode(cfg, base_dir=Path(".")).run()
node_fills = fills_of(result.fills)
print("momentum: env", len(env_fills), "fills / node", len(node_fills), "fills | identical:", env_fills == node_fills,
      "| equity", env.runtime.accounting.equity, result.account.equity)
```

```text
env : 24 fills rejects 0 equity 105407.77142
node: 24 fills equity 105407.77142
identical fills: True | identical equity: True
(1736208000000000000, 'buy', '299', '167.29', '50.01971')
momentum: env 87 fills / node 87 fills | identical: True | equity 69458.00292 69458.00292
```

The 24 fills of the trained agent and the 87 fills of the momentum rule (which loses 30% on this path, at 87 round trips of 10 bps) are identical, to the timestamp, quantity, price and fee, in the environment and in the node. The risk engine is part of the environment: with the default `exposure` of 1.0 the same agent's orders hit the node's default leverage limit and 17 of 18 were rejected with `leverage limit exceeded`, in the environment as in the node. If a policy's target does not fit the limits, the training environment shows you, as it does here.

The parity is between the environment and a *backtest* node on the simulated venue. It does not extend to a real venue's fills, queue position or latency; for a paper or live session the environment is only as faithful as the venue simulator is.

## 6. Logging decisions for offline RL

A node can write its own decisions as a dataset that offline RL reads. A strategy that emits one `LogEvent` per decision with the message `rl_decision` and an observation, action, reward and the probability of the action under the logger gives `vietquant.rl.offline.from_runtime_recording` what it needs. A deterministic agent has no useful probabilities, so the logger below mixes its greedy action with a uniform one (epsilon 0.2) and logs the resulting probability. Save as `logged.py`:

```python
import json
import random

from vietquant.rl.runtime_env import PolicyStrategy


class LoggingPolicy(PolicyStrategy):
    name = "rl_logged"

    def __init__(self, *args, epsilon=0.2, seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        greedy_policy, rng, n = self._policy, random.Random(seed), len(self.spec.targets)
        self._pending, self._equity, self._cash0 = None, None, None

        def logged(observation, info):
            greedy = greedy_policy(observation, info)
            action = rng.randrange(n) if rng.random() < epsilon else greedy
            prob = epsilon / n + (1.0 - epsilon if action == greedy else 0.0)
            equity = float(self.portfolio.equity)
            if self._pending is not None:  # the reward of the previous decision is the equity change since it
                previous, reward = self._pending, 100.0 * (equity - self._equity) / self._cash0
                self.log("rl_decision", observation=json.dumps(previous[0]), action=json.dumps(previous[1]),
                         reward=json.dumps(reward), behaviour_prob=json.dumps(previous[2]), episode="0")
            else:
                self._cash0 = equity
            self._pending, self._equity = (list(observation), action, prob), equity
            return action

        self._policy = logged

    def on_stop(self):
        if self._pending is not None:  # the last decision ends the episode
            obs, action, prob = self._pending
            reward = 100.0 * (float(self.portfolio.equity) - self._equity) / self._cash0
            self.log("rl_decision", observation=json.dumps(obs), action=json.dumps(action),
                     reward=json.dumps(reward), behaviour_prob=json.dumps(prob), episode="0", terminal="1")
```

Use the node config `node_log.json` (the one above with the strategy renamed `rl_logged`, an `epsilon` parameter and `"record": {"dir": "runs/decisions", "kinds": ["log"]}`) and run it from a script, because a custom strategy has to be registered in the process:

```json
{
  "mode": "backtest",
  "account": {"initial_cash": "100000"},
  "replay": {"synthetic": {"symbols": ["AAA"], "periods": 250, "seed": 3, "start": "2025-01-01T00:00:00+00:00"}},
  "venue": {"type": "sim", "commission_bps": "10"},
  "strategies": [
    {"name": "rl_logged", "params": {"agent_file": "agent.json", "instrument": "SIM:AAA", "exposure": 0.5, "epsilon": 0.2}}
  ],
  "record": {"dir": "runs/decisions", "kinds": ["log"]}
}
```

```python
import json
from pathlib import Path

from logged import LoggingPolicy

from vietquant.rl.agents import make_agent
from vietquant.rl.offline import from_runtime_recording
from vietquant.rl.runtime_env import RuntimeTradingEnv
from vietquant.runtime.node import TradingNode
from vietquant.runtime.strategy import register_strategy

register_strategy("rl_logged", LoggingPolicy)
config = json.loads(Path("node_log.json").read_text())
result = TradingNode(config, base_dir=Path(".")).run()
print(result.summary()["fills"], result.summary()["orders"])
data = from_runtime_recording("runs/decisions", log_source="rl_logged", n_actions=3)
print(data.describe())

env = RuntimeTradingEnv.from_config({"node": {k: config[k] for k in ("account", "replay", "venue")}, "instrument": "SIM:AAA", "exposure": 0.5, "reseed": False})
fitted = make_agent("fitted_q", env, seed=0)
history = fitted.fit(data)
print(len(history), "fitting iterations; greedy action on the first logged observation:", fitted.act(data.observations[0]))
```

```text
69 69
{'name': 'recording', 'transitions': 245, 'episodes': 1, 'observation_size': 7, 'n_actions': 3, 'action_counts': [18, 16, 211], 'mean_return': -7.959396290000016, 'has_behaviour_probs': True, 'min_behaviour_prob': 0.06666666666666667}
60 fitting iterations; greedy action on the first logged observation: 2
```

The exploration made the node trade 69 times instead of 24 (the cost of logging with exploration: it is real behaviour in a paper or live account, so keep epsilon small there), and gave 245 transitions in one episode with a minimum logged action probability of 0.067. That is enough to show the plumbing and not enough to learn from: one episode is one sample of the market. With real recordings you would log many sessions under distinct `episode` keys and evaluate any new policy with off-policy estimators first ([tutorial 14](14-offline-rl-and-ope.md)), because a policy fitted to a single path will fit that path.

The `on_stop` hook logs the last decision with `terminal="1"`, which marks the episode's end as terminal. If the last decision of an episode has neither `terminal` nor `next_observation`, `from_runtime_recording` drops it and ends the episode *truncated* at the previous decision; logging `terminal` is the better practice because it keeps that last decision and its reward in the data.

## What to take away

- On models with a known optimum (Almgren–Chriss, the routing oracle) the learner can be graded: close to the optimum, not above it, in the liquidation problem; a gap of 10 basis points to the oracle in routing, with a real gain over the observation-only router.
- Training through `RuntimeTradingEnv` makes risk-engine rejections, fees and venue rules part of what the agent experiences, and `rl_policy` carries the same decision code into a node. Parity with a replay backtest is checked fill by fill; parity with a real venue is not claimed.
- A deployed policy needs the exact training parameters, an agent file and a plan for logging what it does.

## Next steps

- [Reinforcement learning](../rl.md): the runtime environment keys, `PolicyStrategy` parameters and the offline tools.
- [Live trading](../live.md): node configs, the risk engine, recording and replay, and the limits of paper trading.
- [Tutorial 12: From backtest to paper trading](12-paper-trading.md): a real-feed paper session, the kill switch and the guard in front of live mode.
- [Tutorial 14: Offline RL and off-policy evaluation](14-offline-rl-and-ope.md): evaluating a policy from logged decisions.
- [Methodology](../methodology.md): the honesty rules behind the baselines.
