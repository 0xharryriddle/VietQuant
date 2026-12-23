---
description: "Log decision data, fit offline reinforcement-learning agents and check whether off-policy estimates match the online truth."
---

# Tutorial 14: Offline RL and off-policy evaluation

In finance you usually have a history of decisions and outcomes and no right to experiment. You log a dataset with a behaviour policy whose action probabilities you know, fit offline agents on it without touching the environment, and estimate how good each fitted policy is *from the logged data alone* with importance sampling, doubly robust and fitted-Q estimators. Because the environment here is a simulator, you can also measure each policy's true value online and see whether the offline estimates were right. They often are not, and this tutorial is about reading the evidence. The reference for the functions used here is [Reinforcement learning](../rl.md#offline-rl-and-off-policy-evaluation).

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (or an editable install of the repo). Everything runs on the standard library. Create a scratch directory (`mkdir vq-offline && cd vq-offline`) and run everything there. About 30 minutes. The problem is smart order routing (`vietquant/OrderRouting-v0`, shortened to 8 child orders per episode) on a synthetic simulator, so every value describes the simulator, not a market.

## 1. One config, one study

`vietquant rl offline` runs the whole workflow from a config: build a discrete-action environment, log a dataset with a behaviour policy that exposes its action probabilities, fit offline agents on the dataset only, estimate each fitted policy's value off-policy, and, since the environment is a simulator, also its online value from fresh episodes with disjoint seeds. The behaviour policy here is the `greedy` router mixed 30% with uniform random actions; the mixture keeps every action possible, which importance sampling needs. Four agents are fitted: Fitted Q Iteration, the same with a discrete-BCQ restriction to actions the data supports, Conservative Q-Learning, and behaviour cloning. Save as `offline.json`:

```json
{
  "title": "Offline routing study",
  "seed": 0,
  "env": {"id": "vietquant/OrderRouting-v0", "config": {"n_orders": 8}},
  "behaviour": {"policy": "greedy", "epsilon": 0.3},
  "dataset": {"episodes": 300, "save": "routing.jsonl"},
  "agents": [
    {"name": "fitted_q", "label": "fitted_q"},
    {"name": "fitted_q", "label": "fitted_q_bcq", "params": {"bcq_threshold": 0.3}},
    {"name": "cql", "label": "cql", "params": {"alpha": 2.0}},
    {"name": "behaviour_cloning", "label": "bc"}
  ],
  "evaluate": {"methods": ["dr", "fqe"], "n_boot": 200, "online_episodes": 100}
}
```

```bash
vietquant rl offline offline.json --export tables --html offline.html
```

```text
Offline routing study: vietquant/OrderRouting-v0, 300 logged episodes (2400 transitions), behaviour mean return -22.66
  behaviour            behaviour      -22.66  CI [-22.86, -22.47]
  behaviour            online         -22.65  CI [-22.92, -22.33]
  fitted_q             fqe            -2.556  CI [-2.869, -2.237]
  fitted_q             online         -23.74  CI [-23.94, -23.54]
  fitted_q_bcq         dr             -35.12  CI [-54.53, -22.53]
  fitted_q_bcq         fqe            -18.28  CI [-18.28, -15.36]
  fitted_q_bcq         online          -22.2  CI [-22.5, -21.85]
  cql                  dr             -28.52  CI [-36.54, -22.83]
  cql                  fqe            -18.81  CI [-18.98, -16.08]
  cql                  online         -22.64  CI [-22.91, -22.32]
  bc                   dr              -32.1  CI [-41.04, -25.54]
  bc                   fqe            -20.49  CI [-20.69, -17.51]
  bc                   online         -22.53  CI [-22.81, -22.16]
warning: fitted_q/dr: no logged trajectory has non-zero weight; the estimator is undefined (no estimate)
warning: fitted_q_bcq/dr: effective sample size is 0.6% of the episodes (< 10%); the estimate rests on a few trajectories
warning: cql/dr: effective sample size is 1.7% of the episodes (< 10%); the estimate rests on a few trajectories
warning: bc/dr: effective sample size is 2.3% of the episodes (< 10%); the estimate rests on a few trajectories
warning: OPE (dr) ranks the policies ['behaviour', 'cql', 'bc', 'fitted_q_bcq'] but online evaluation ranks them ['fitted_q_bcq', 'bc', 'cql', 'behaviour']: do not trust the offline ranking
warning: Simulation study on a synthetic environment: value estimates describe the simulator, not live markets, and are not investment advice.
exported 3 tables
```

Values are mean episode returns (negative costs: higher is better). Read the table in this order:

1. **The `online` rows are the truth** (the simulator's value from 100 fresh episodes). The logger earns -22.65. No fitted agent is clearly better: `fitted_q_bcq` is best at -22.20, 0.45 above the logger, and `fitted_q` is worst at -23.74. Behaviour cloning (-22.53) and CQL (-22.64) are, within their intervals, the logger.
2. **The offline estimates are not reliable here.** `fitted_q`'s FQE estimate is -2.56 against an online truth of -23.74: the direct method says it is nearly ten times better than it is. Unconstrained fitted Q iteration takes a maximum over actions its data barely supports, and FQE of that policy inherits the same extrapolation. The doubly robust estimates for the others (-35, -29, -32) are too low and have confidence intervals up to 20 units wide.
3. **The warnings say why.** The effective sample size of the importance weights is 0.6% to 2.3% of the episodes: a deterministic target policy has to repeat the logger's random choices for all 8 steps, and almost no logged trajectory does. For `fitted_q` no trajectory does at all, so DR is undefined and the table has no row for it.
4. **The ranking check fails.** OPE with DR puts `behaviour` ahead of the fitted agents; online evaluation puts `fitted_q_bcq` first. The summary says `ope_ranking_agrees` is false and the CLI warns not to trust the offline ranking.

The study is working as designed: it exists to show you this before money is involved. Conservative methods fared better than the unconstrained one. The BCQ-restricted and CQL agents never fell below the logger online, and their FQE estimates (-18 to -19) are far from the truth too but much closer than the unconstrained -2.6. The export holds three tables: `estimates` (the rows above, as `policy, method, estimate, ci_low, ci_high, ess_fraction, n_episodes`), `dataset` (`episode, return, steps`) and `fit` (training diagnostics per agent and iteration: `delta`, `mean_target`, `td_loss`, `cql_penalty`, `mean_q`). `--html offline.html` writes the same as a self-contained dashboard.

## 2. More data helps the weighted estimators, not the extrapolation

Change `"episodes": 300` to `1500` (and drop `"save"`) and rerun; this takes about 30 seconds:

```text
Offline routing study: vietquant/OrderRouting-v0, 1500 logged episodes (12000 transitions), behaviour mean return -22.61
  behaviour            behaviour      -22.61  CI [-22.7, -22.53]
  behaviour            online         -22.65  CI [-22.92, -22.33]
  fitted_q             fqe            -4.548  CI [-5.008, -3.798]
  fitted_q             online         -23.31  CI [-23.51, -23.11]
  fitted_q_bcq         dr             -26.08  CI [-33.55, -20.33]
  fitted_q_bcq         fqe            -18.77  CI [-18.63, -17.56]
  fitted_q_bcq         online         -22.14  CI [-22.46, -21.85]
  cql                  dr             -24.76  CI [-28.7, -22.53]
  cql                  fqe            -20.99  CI [-20.9, -20.09]
  cql                  online         -22.47  CI [-22.8, -22.11]
  bc                   dr              -22.34  CI [-23.79, -21.08]
  bc                   fqe            -21.14  CI [-21.13, -20.13]
  bc                   online          -22.6  CI [-22.88, -22.22]
```

(Warnings omitted; they are the same kind as before, and the ranking check still fails.) Five times as much data narrows the DR intervals and moves the behaviour-cloning estimate to -22.34 against a truth of -22.60, but `fitted_q`'s FQE estimate is still -4.5 against -23.3. Data coverage fixes the variance of importance sampling; it does not fix a policy that wanders to actions the logger rarely took. The ordering of the agents online barely changes: the best fitted agent is 0.5 better than the logger.

## 3. When off-policy evaluation works

The failure above comes from evaluating *deterministic, learned* targets with a short, noisy log. OPE is meant for targets that stay close to the logger. Evaluate three ε-soft rule policies on the logged dataset (the file the study wrote) and compare with their true online value from `ope.monte_carlo_value`:

```python
import vietquant.rl as rl
from vietquant.rl import offline, ope, routing

env = rl.make("vietquant/OrderRouting-v0", n_orders=8)
data = offline.TransitionDataset.load("routing.jsonl")
print(data.describe())

rules = routing.baseline_policies(env)
n = env.action_space.n
targets = {
    "greedy e=0.1": offline.EpsilonGreedyPolicy(rules["greedy"], n, 0.1),
    "round_robin e=0.1": offline.EpsilonGreedyPolicy(rules["round_robin"], n, 0.1),
    "cheapest_fee e=0.1": offline.EpsilonGreedyPolicy(rules["cheapest_fee"], n, 0.1),
}
for name, policy in targets.items():
    table = ope.evaluate_offline(data, policy, ("wis", "pdis", "dr", "fqe"), n_boot=200, seed=0)
    truth, se = ope.monte_carlo_value(env, policy, 200, seed=1_000_000)
    print(f"{name}: online {truth:.2f} +- {se:.2f}")
    for row in table.rows():
        ess = "n/a" if row["ess_fraction"] is None else f"{row['ess_fraction']:.2f}"
        print(f"   {row['method']:5s} {row['estimate']:7.2f}  [{row['ci_low']:7.2f}, {row['ci_high']:7.2f}]  ess {ess}")
```

```text
{'name': 'vietquant/OrderRouting-v0', 'transitions': 2400, 'episodes': 300, 'observation_size': 17, 'n_actions': 4, 'action_counts': [418, 768, 508, 706], 'mean_return': -22.663163454750155, 'has_behaviour_probs': True, 'min_behaviour_prob': 0.075}
greedy e=0.1: online -22.71 +- 0.11
   wis    -22.72  [ -23.06,  -22.38]  ess 0.37
   pdis   -22.07  [ -23.75,  -20.43]  ess 0.37
   dr     -22.71  [ -23.44,  -21.87]  ess 0.37
   fqe    -19.14  [ -18.97,  -18.07]  ess n/a
round_robin e=0.1: online -22.72 +- 0.09
   wis    -23.17  [ -23.61,  -21.89]  ess 0.01
   pdis   -14.60  [ -23.23,   -7.58]  ess 0.01
   dr      -6.41  [ -10.24,   -1.53]  ess 0.01
   fqe     -8.61  [  -9.36,   -7.10]  ess n/a
cheapest_fee e=0.1: online -23.50 +- 0.04
   wis    -23.25  [ -23.50,  -23.12]  ess 0.00
   pdis   -11.83  [ -18.85,   -7.66]  ess 0.00
   dr     -11.65  [ -18.01,   -8.15]  ess 0.00
   fqe     -8.16  [  -8.28,   -6.89]  ess n/a
```

The rule that the data were logged from, `greedy` with ε = 0.1, has an effective sample size of 37% of the episodes, and its importance-sampling, weighted and doubly robust estimates (-22.7, -22.1, -22.7) agree with the online truth (-22.71 ± 0.11). For `round_robin` and `cheapest_fee` the effective sample size is 1% and 0%: the data say almost nothing about them, and the estimates are far off (DR -6.4 and -11.7 against -22.7 and -23.5), with confidence intervals that do not contain the truth. Weighted importance sampling (WIS) happens to land close, but with an ESS of 0.00 that is luck; its interval is not trustworthy. The direct FQE estimates are biased in all three cases (-19.1, -8.6, -8.2), because the default tabular model is fitted from 2,400 transitions.

Rules of thumb that follow from these tables:

- **Look at `ess_fraction` first.** Below about 10% (the study's warning threshold) the importance-weighted estimates, and the DR estimates that use them, rest on a few trajectories.
- **Evaluate policies near the logger.** The more a target deviates from the behaviour, and the longer the episodes, the faster the weights degenerate. Soft targets and short horizons help; log with a behaviour policy that covers the actions you want to evaluate.
- **A direct-method estimate (FQE) has low variance and an unknowable bias.** Treat a large gap between FQE and the weighted estimators as a warning.
- **Check the ranking.** What matters for choosing a policy is the order, and `ope_ranking_agrees` tests it when you have a simulator. When you do not, you do not know.

## 4. The same study from Python

`run_offline_study(config, base_dir=None)` is what the CLI calls. It returns an `OfflineStudy` with `summary`, `tables`, the fitted `agents` and the logged `dataset`, and `study.payload()` is the dashboard payload (kind `rl_offline`):

```python
import json
from pathlib import Path

from vietquant import viz
from vietquant.rl.offline_study import run_offline_study

study = run_offline_study(json.loads(Path("offline.json").read_text()))
print(sorted(study.tables), sorted(study.agents))
print(json.dumps({k: study.summary[k] for k in ("best_online", "ope_ranking_agrees")}))
print(study.tables["fit"].columns)
viz.write_dashboard(study.payload(), "offline2.html")
```

```text
['dataset', 'estimates', 'fit'] ['bc', 'cql', 'fitted_q', 'fitted_q_bcq']
{"best_online": "fitted_q_bcq", "ope_ranking_agrees": false}
('agent', 'iteration', 'delta', 'mean_target', 'td_loss', 'cql_penalty', 'mean_q', 'samples', 'loss')
PosixPath('offline2.html')
```

The last line is the path `write_dashboard` returns, which an interactive session echoes.

Config problems raise a `ValueError` that names the field (`dataset`, `agents[2]`, …). A dataset can also come from a file instead of a fresh collection: `"dataset": {"file": "routing.jsonl"}` (JSONL or Parquet, path relative to the config) and then `behaviour` is optional, but the file must carry behaviour probabilities and, without a behaviour policy, the study has no `online` row for it. Datasets logged by a runtime node (decisions of a strategy running in a backtest, paper or live session) load with `vietquant.rl.offline.from_runtime_recording`; see [tutorial 17](17-rl-execution-and-deployment.md#6-logging-decisions-for-offline-rl).

## What to take away

- Offline RL is only as good as the data's coverage of the actions the new policy takes. An unconstrained learner extrapolates; a conservative one (CQL, BCQ-style restriction) mostly stays near the logger and, here, never fell below it.
- Estimate before you deploy, but know the estimators' failure modes: weights degenerate (read the effective sample size), the direct method is biased, and doubly robust is only as good as both its parts.
- Validate the validators. When you have a simulator, compare the offline estimates and ranking with the online truth, as the study does, before trusting them on a problem where no truth exists.

## Next steps

- [Reinforcement learning](../rl.md): the offline learners, the OPE estimators, imitation learning and the study config.
- [Tutorial 15: Validating RL strategies](15-validating-rl-strategies.md): walk-forward, PBO and robustness for policies you can run.
- [Tutorial 17: Execution and deployment](17-rl-execution-and-deployment.md): logging decisions from a node.
- [Methodology](../methodology.md): the honesty rules.
