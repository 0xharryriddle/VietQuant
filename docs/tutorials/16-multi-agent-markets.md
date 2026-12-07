---
description: "Train independent learners and self-play agents in an agent-based market and measure exploitability and market quality."
---

# Tutorial 16: Multi-agent markets

You train two market makers at the same time against a population of simulated traders, read what they learned against rule baselines and what they did to market quality, measure exploitability with a game whose answer you know, and then run the other training methods: fictitious self-play, a league with Elo and TrueSkill ratings, and a centralised critic. The reference for the functions used here is [Reinforcement learning](../rl.md#multi-agent-reinforcement-learning).

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (or an editable install of the repo). The multi-agent tools run on the standard library. Run the commands from the repository root, because the example config is read from `examples/rl/`. About 30 minutes. The market is an agent-based simulation with a hand-tuned population ([the multi-agent market](../rl.md#multi-agent-reinforcement-learning)); the results describe that simulator. With 20 to 120 short episodes per learner the agents barely train, and the tutorial says so where it matters.

## 1. Independent learners from one config

`examples/rl/marl.json` seats two market makers (`maker_a`, `maker_b`, both tabular Q-learners) and one fixed imbalance-following trader in the same 60-second market. Each learner runs its unmodified `Agent.learn` against a single-agent view of the market; a lock-step hub advances the shared book once all of them have chosen an action.

```bash
vietquant rl marl examples/rl/marl.json --export /tmp/marl
```

```text
marl (independent):
  episodes_per_learner: 120
  method: "independent"
  learners: ["maker_a", "maker_b"]
  learned_return: {"maker_a": -0.03674999999999832, "maker_b": -0.4298333333333307}
  spread_ticks: 1.784
exported 4 tables
```

The export holds four tables: `training` (per round, each learner's greedy return and the market quality), `evaluation` (the final policies against the baselines of their seat), `market_quality` and `welfare`. The same run from Python:

```python
import json
from pathlib import Path

from vietquant.rl.marl import train_marl

config = json.loads(Path("examples/rl/marl.json").read_text())
result = train_marl(config)
print(result.method, sorted(result.tables))
for name in ("training", "evaluation"):
    table = result.tables[name]
    print("==", name)
    for row in list(table.rows())[:6]:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
```

```text
independent ['evaluation', 'market_quality', 'training', 'welfare']
== training
{'iteration': 1, 'episodes': 30, 'return:maker_a': -3.339, 'return:maker_b': -0.088, 'spread_ticks': 1.727, 'depth_lots': 88.35, 'volatility_ticks': 5.632, 'trades': 1363.333, 'pricing_mae': 4.42, 'pricing_rmse': 7.832, 'pricing_bias': -0.602, 'tracking_r2': -29.477}
{'iteration': 2, 'episodes': 60, 'return:maker_a': -0.09, 'return:maker_b': -1.843, 'spread_ticks': 1.73, 'depth_lots': 89.28, 'volatility_ticks': 5.544, 'trades': 1354.833, 'pricing_mae': 4.451, 'pricing_rmse': 7.779, 'pricing_bias': -0.822, 'tracking_r2': -29.635}
{'iteration': 3, 'episodes': 90, 'return:maker_a': -0.703, 'return:maker_b': -1.179, 'spread_ticks': 1.806, 'depth_lots': 91.156, 'volatility_ticks': 5.24, 'trades': 1382.5, 'pricing_mae': 3.424, 'pricing_rmse': 5.804, 'pricing_bias': 0.694, 'tracking_r2': -20.819}
{'iteration': 4, 'episodes': 120, 'return:maker_a': -0.037, 'return:maker_b': -0.43, 'spread_ticks': 1.784, 'depth_lots': 91.667, 'volatility_ticks': 5.213, 'trades': 1374.333, 'pricing_mae': 3.402, 'pricing_rmse': 5.779, 'pricing_bias': 0.653, 'tracking_r2': -20.813}
== evaluation
{'seat': 'maker_a', 'role': 'market_maker', 'policy': 'q_learning', 'mean_return': -0.037, 'se_return': 4.973, 'mean_pnl': -0.0, 'mean_final_inventory': 0.0, 'learned_minus_policy': None, 'paired_se': None}
{'seat': 'maker_a', 'role': 'market_maker', 'policy': 'baseline:quote_touch', 'mean_return': 6.1, 'se_return': 15.592, 'mean_pnl': 0.336, 'mean_final_inventory': -8.333, 'learned_minus_policy': -6.136, 'paired_se': 18.414}
{'seat': 'maker_a', 'role': 'market_maker', 'policy': 'baseline:quote_back', 'mean_return': 10.939, 'se_return': 21.623, 'mean_pnl': 0.555, 'mean_final_inventory': 15.667, 'learned_minus_policy': -10.975, 'paired_se': 20.469}
{'seat': 'maker_a', 'role': 'market_maker', 'policy': 'baseline:inventory_skew', 'mean_return': -13.058, 'se_return': 14.188, 'mean_pnl': -0.647, 'mean_final_inventory': 4.0, 'learned_minus_policy': 13.021, 'paired_se': 15.575}
{'seat': 'maker_a', 'role': 'market_maker', 'policy': 'baseline:pause', 'mean_return': 0.0, 'se_return': 0.0, 'mean_pnl': 0.0, 'mean_final_inventory': 0.0, 'learned_minus_policy': -0.037, 'paired_se': 4.973}
{'seat': 'maker_b', 'role': 'market_maker', 'policy': 'q_learning', 'mean_return': -0.43, 'se_return': 1.426, 'mean_pnl': -0.021, 'mean_final_inventory': -2.5, 'learned_minus_policy': None, 'paired_se': None}
```

Training rows are one per round of 30 episodes. The learners' greedy returns are noisy and do not trend upward (maker A: -3.3, -0.1, -0.7, -0.04; maker B: -0.1, -1.8, -1.2, -0.4): at 120 episodes the tabular learners have not learned much. The `evaluation` table says so: against its seat's baselines on the same episodes, the learned maker A is 6.1 and 11.0 below the quote-at-touch and quote-back rules and 13.0 above inventory-skew, but with paired standard errors of 15 to 20 none of these differences is distinguishable from zero. A learner that does not beat its baselines with a margin larger than the paired error has learned nothing useful.

## 2. What the market looks like with learners in it

`market_quality` compares the learned policies with the market when the learners sit idle and with the market when their seats play the rule baselines:

```python
table = result.tables["market_quality"]
for row in table.rows():
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
```

```text
{'scenario': 'learned', 'spread_ticks': 1.784, 'depth_lots': 91.667, 'volatility_ticks': 5.213, 'trades': 1374.333, 'pricing_mae': 3.402, 'pricing_rmse': 5.779, 'pricing_bias': 0.653, 'tracking_r2': -20.813}
{'scenario': 'learners_idle', 'spread_ticks': 1.88, 'depth_lots': 89.182, 'volatility_ticks': 5.793, 'trades': 1371.333, 'pricing_mae': 4.7, 'pricing_rmse': 8.245, 'pricing_bias': -0.875, 'tracking_r2': -30.238}
{'scenario': 'baselines', 'spread_ticks': 1.374, 'depth_lots': 124.582, 'volatility_ticks': 3.135, 'trades': 1226.167, 'pricing_mae': 2.693, 'pricing_rmse': 4.809, 'pricing_bias': 1.022, 'tracking_r2': -54.099}
```

The metrics are the mean quoted spread in ticks, depth in lots (top five levels per side), the volatility of the mid change per decision, the trade count, and price efficiency against the latent fundamental that the simulator hides from the agents (`pricing_mae`, `pricing_rmse`, `pricing_bias` of mid minus fundamental in ticks, and `tracking_r2`). The learned makers tighten the spread a little compared with idling (1.78 against 1.88), add a little depth (91.7 against 89.2) and lower the mid's volatility (5.2 against 5.8 ticks) and its error against the fundamental (MAE 3.4 against 4.7 ticks). The rule baselines do all of this much more (spread 1.37, depth 124.6, volatility 3.1, MAE 2.7). `tracking_r2` is strongly negative in every scenario, and it is worse for the baselines (-54) than for idle learners (-30) although their MAE is lower; this tutorial does not explain that disagreement, so do not rank scenarios by `tracking_r2` alone.

`welfare` splits mark-to-mid profit and loss by participant kind (learner makers, noise traders, fundamentalists, chartists, informed traders, rule-based makers and the seed book), so you can see who pays for the liquidity the learners provide. The total is close to, but not exactly, zero because the accounts are marked to the mid.

## 3. Exploitability, on a game with a known answer

A policy profile is exploitable to the extent that a best-responding opponent gains against it. `nash_conv` computes the gains of a mixed profile in a two-player matrix game, exactly. Check the definition on rock–paper–scissors, where the equilibrium is the uniform mix, and see how fictitious play (each player best-responds to the opponent's average so far) approaches it:

```python
from vietquant.rl import marl

rps = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
neg = [[-v for v in row] for row in rps]
for label, x in (("uniform", [1/3, 1/3, 1/3]), ("always rock", [1.0, 0.0, 0.0])):
    r = marl.nash_conv(rps, neg, x, [1/3, 1/3, 1/3] if label == "uniform" else x)
    print(label, {k: round(v, 3) for k, v in r.items()})
fp = marl.fictitious_play_matrix(rps, neg, 500)
print("fictitious play exploitability after 10 / 100 / 500 iterations:", [round(fp.exploitability[i - 1], 3) for i in (10, 100, 500)])
print([round(p, 3) for p in fp.x])
```

```text
uniform {'value_row': 0.0, 'value_col': 0.0, 'gain_row': 0.0, 'gain_col': 0.0, 'nash_conv': 0.0, 'exploitability': 0.0}
always rock {'value_row': 0.0, 'value_col': 0.0, 'gain_row': 1.0, 'gain_col': 1.0, 'nash_conv': 2.0, 'exploitability': 1.0}
fictitious play exploitability after 10 / 100 / 500 iterations: [0.2, 0.07, 0.018]
[0.351, 0.315, 0.333]
```

The uniform profile has zero exploitability and "always rock" has 1.0 (the opponent switches to paper and wins every round). Fictitious play converges slowly towards zero (0.2, 0.07, 0.018) and its average mix is close to uniform. In the market the game is not finite, so exploitability is estimated: each player's learned best response against the opponent's average policy gives the gain.

## 4. Fictitious self-play in the market

With `method: "fictitious_play"` every iteration each learner learns an approximate best response to the *average policy* of the others, warm-started, and the best response joins the learner's history. Run it with a maker and a trader (3 iterations of 20 episodes, a small run):

```python
base = {"market": {"horizon_s": 60}, "iterations": 3, "episodes": 20, "eval_episodes": 6, "seed": 1}
seats = {
    "maker": {"role": "market_maker", "agent": "q_learning"},
    "trader": {"role": "trader", "agent": "q_learning"},
}
fp = train_marl({**base, "method": "fictitious_play", "agents": seats})
print(sorted(fp.tables))
print(json.dumps(fp.summary)[:400])
for row in fp.tables["exploitability"].rows():
    print({k: round(v, 3) for k, v in row.items()})
```

```text
['evaluation', 'exploitability', 'market_quality', 'payoff', 'training', 'welfare']
{"final_exploitability": 47.068541666666654, "first_exploitability": 97.95583333333333, "empirical_game_fp_exploitability": 0.03765335833333335, "method": "fictitious_play", "learners": ["maker", "trader"], "learned_return": {"maker": 0.5403966666666681, "trader": -22.76}, "spread_ticks": 1.2185792349726776}
{'iteration': 1, 'exploitability': 97.956, 'nash_conv': 195.912, 'gain:maker': -6.32, 'gain:trader': 195.912}
{'iteration': 2, 'exploitability': 74.602, 'nash_conv': 149.204, 'gain:maker': 3.124, 'gain:trader': 146.08}
{'iteration': 3, 'exploitability': 47.069, 'nash_conv': 94.137, 'gain:maker': 0.537, 'gain:trader': 93.6}
```

The estimated exploitability falls from 98 to 47 over three iterations, almost all of it the trader's gain from a best response (`gain:trader` 196, 146, 94), so the average trader policy gets harder to exploit as its history grows. It is far from zero, and at three iterations of 20 episodes this shows a trend, not convergence. The `payoff` table is the empirical game between the two populations (histories plus the rule baselines) that the exploitability of the empirical-game equilibrium (`empirical_game_fp_exploitability`, 0.04) is computed from; that figure measures only how well fictitious play solved the *small matrix* of policies you actually built, not the full market.

## 5. A league and its ratings

`method: "league"` trains learners against opponents drawn from a pool of baselines and past snapshots, weighted towards the opponents that beat them (prioritised fictitious self-play), and rates the whole pool with Elo (Bradley–Terry maximum likelihood) and TrueSkill. It needs at least two seats of a role to rate:

```python
league = train_marl({
    "method": "league",
    "market": {"horizon_s": 60},
    "agents": {
        "maker_a": {"role": "market_maker", "agent": "q_learning"},
        "maker_b": {"role": "market_maker", "agent": "q_learning"},
        "trader": {"role": "trader", "agent": "baseline:imbalance"},
    },
    "iterations": 3, "episodes": 20, "eval_episodes": 6, "seed": 1,
    "options": {"rating_episodes": 6},
})
print(sorted(league.tables))
print(json.dumps(league.summary)[:300])
for row in league.tables["league_ratings"].rows():
    print(f"{row['policy']:24s} elo {row['elo']:7.1f}  trueskill {row['trueskill_mu']:5.1f} ± {row['trueskill_sigma']:.2f}  W/D/L {row['wins']}/{row['draws']}/{row['losses']}  return {row['mean_return']:7.2f}")
```

```text
['evaluation', 'league_ratings', 'market_quality', 'training', 'welfare']
{"league_top": "baseline:quote_back", "pool_sizes": {"market_maker": 11, "trader": 5}, "method": "league", "learners": ["maker_a", "maker_b"], "learned_return": {"maker_a": -1.3066699999999998, "maker_b": 1.240416666666666}, "spread_ticks": 1.8060109289617488}
baseline:quote_back      elo  1417.6  trueskill  36.5 ± 1.29  W/D/L 116/0/4  return   50.28
random                   elo  1043.2  trueskill  24.8 ± 0.86  W/D/L 70/0/50  return    3.59
maker_a@2                elo  1015.7  trueskill  23.9 ± 0.81  W/D/L 48/34/38  return    3.83
maker_a@3                elo   994.1  trueskill  23.7 ± 0.81  W/D/L 44/34/42  return    3.74
baseline:pause           elo   988.7  trueskill  23.6 ± 0.80  W/D/L 40/40/40  return    0.00
maker_b@1                elo   988.7  trueskill  23.3 ± 0.81  W/D/L 42/36/42  return    0.38
maker_b@2                elo   961.9  trueskill  22.8 ± 0.82  W/D/L 43/24/53  return    0.85
maker_a@1                elo   940.5  trueskill  22.5 ± 0.80  W/D/L 30/42/48  return   -0.03
maker_b@3                elo   918.8  trueskill  21.9 ± 0.82  W/D/L 36/22/62  return   -0.29
baseline:inventory_skew  elo   885.7  trueskill  21.7 ± 0.89  W/D/L 41/0/79  return   -6.00
baseline:quote_touch     elo   845.2  trueskill  22.6 ± 1.02  W/D/L 34/0/86  return   -6.64
```

The learner snapshots (`maker_a@1`, `@2`, `@3`) sit in the middle of the pool: two of them above the idle baseline `pause`, all below the rule `quote_back`, which wins 116 of its 120 pairings and is first in both ratings. The learned makers are not better than a fixed rule that quotes two ticks behind the touch. Elo and TrueSkill agree on the broad order but not in detail (`quote_touch` is last by Elo and level with `maker_a@1` by TrueSkill), and with six rating episodes per pairing the middle of the table is not separable.

## 6. Centralised critic, decentralised execution

`method: "ctde"` gives each agent a linear softmax actor on its own observation, which is all it can use when it trades, and a linear value baseline on the *joint* observation of all agents, used only for training. The baseline does not depend on the agent's own action, so the policy gradient stays unbiased, and its variance drops when other agents' states explain the return.

```python
ctde = train_marl({**base, "method": "ctde", "agents": {
    "maker": {"role": "market_maker", "agent": "ctde"},
    "trader": {"role": "trader", "agent": "ctde"},
}})
print(sorted(ctde.tables))
print(json.dumps(ctde.summary)[:300])
for row in ctde.tables["critic"].rows():
    print({k: round(v, 1) for k, v in row.items()})
```

```text
['critic', 'evaluation', 'market_quality', 'training', 'welfare']
{"method": "ctde", "learners": ["maker", "trader"], "learned_return": {"maker": -28.892816666666658, "trader": 0.0}, "spread_ticks": 1.0737704918032787}
{'iteration': 1, 'critic_mse:maker': 2879.2, 'critic_mse:trader': 1935.5}
{'iteration': 2, 'critic_mse:maker': 6420.7, 'critic_mse:trader': 3032.0}
{'iteration': 3, 'critic_mse:maker': 1802.3, 'critic_mse:trader': 451.2}
```

Three iterations of 20 episodes are not enough for anything to converge: the critic's mean squared error moves between 450 and 6,400 and the maker ends at -28.9 (the trader's greedy return is 0.0). The point of the run is the interface; for a meaningful comparison against independent learners you need an order of magnitude more episodes, several seeds and the same paired baseline evaluation as in section 1.

## What to take away

- In a multi-agent market a learner changes the data it learns from. Always evaluate against fixed baselines on the same episodes, because return against a moving opponent proves nothing, and report the paired standard error.
- Market quality tells you what the learners did to everyone else (spread, depth, volatility, efficiency), not only what they earned.
- Exploitability, ratings and the empirical game are estimates built from a few episodes; the intervals are wide at the sizes in this tutorial.
- The market is a hand-tuned simulator. Nothing here is evidence about real markets or real counterparties.

## Next steps

- [Reinforcement learning](../rl.md): the config keys of `train_marl`, the baselines of each role and the dashboard payload (`kind: "marl"`).
- [Tutorial 6: Order books and market making](06-order-books-and-market-making.md): the order-book simulator and the single-agent market-making environment.
- [Tutorial 8: Reinforcement learning](08-reinforcement-learning.md): the baseline-first habit used here.
- [Methodology](../methodology.md): the honesty rules.
