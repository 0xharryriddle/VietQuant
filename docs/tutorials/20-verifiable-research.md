---
description: "Follow one result through the Trap Bench, dated rules, a point-in-time universe, a counted study, a single lockbox look and an agent whose tries are counted."
---

# Tutorial 20: Verifiable research end to end

A backtest result is only worth what it survives. This tutorial walks through each check VietQuant makes the result survive:
- the traps it is graded on;
- the rules of the dates it trades;
- the symbols that existed then;
- the number of tries behind it;
- one look at data it never saw;
- an AI agent that cannot hide its tries.

Every output below comes from a real run. The study steps use synthetic data from `examples/lab`.

## 1. See the traps

```bash
vietquant trapbench run
```

The search trap needs the `fast` extra: `pip install "vietquant[fast] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`.

```text
Trap Bench: vietquant 0.4.0 (2026-12-22), profile guarded, grading 2

| trap | verdict | graded metric | VietQuant | oracle | VietQuant - oracle | naive (inflated) | naive verdict | opt-in settings |
|---|---|---|---:|---:|---:|---:|---|---|
| `same_bar` | **caught** | sharpe | -0.008 | -0.008 | +0.000 | 7.568 | missed | - |
| `search` | **caught** | significant | no | no | - | yes | missed | `fast.sweep(study=Study)`, `Study.report()` |
| `survivorship` | **caught** | annual_return | 0.077 | 0.077 | +0.000 | 0.136 | missed | `BacktestConfig(universe=Universe)`, `Context.members(index)` |
| `announcement_lag` | **caught** | sharpe | 0.239 | 0.239 | +0.000 | 1.858 | missed | - |
| `limit_lock` | **caught** | final_multiple | 0.855 | 0.855 | +0.000 | 1.141 | missed | `BacktestConfig(markets={symbol: vn.hose})` |
| `settlement` | **caught** | final_multiple | 0.997 | 0.997 | +0.000 | 1.156 | missed | `BacktestConfig(markets={symbol: vn.hose})` |
| `rule_change` | **caught** | final_multiple | 0.943 | 0.943 | +0.000 | 1.023 | missed | `BacktestConfig(markets={symbol: Rulebook vn.hose})` |
| `parity` | **caught** | mismatched_fills | 0 | 0 | - | 130 | missed | `BacktestConfig(markets={symbol: vn.hose}) on the backtest side` |
| `lockbox` | **caught** | second_open_blocked | yes | yes | - | no | missed | `Study.seal`, `Study.open_lockbox` |
| `agent_search` | **caught** | verdict | not_significant | not_significant | - | unreported | missed | `vietquant mcp --max-trials 200` |
| `stop_gap` | **caught** | final_multiple | 0.625 | 0.625 | +0.000 | 0.755 | missed | - |
| `intrabar_conflict` | **caught** | final_multiple | 0.879 | 0.879 | +0.000 | 1.338 | missed | - |
| `t2_stop` | **caught** | final_multiple | 0.712 | 0.712 | +0.000 | 0.831 | missed | `BacktestConfig(markets={symbol: vn.hose})` |
| `lookahead_indicator` | **caught** | lookahead_flagged | yes | yes | - | no | missed | `research.audit_lookahead(factory)` |
| `margin_call` | **caught** | final_multiple | 1.004 | 1.004 | +0.000 | 1.292 | missed | `BacktestConfig(margin=MarginPolicy(...))` |

VietQuant caught 15/15 (profile guarded); missed 0; n/a 0. The naive path missed 15/15.
A book that never trades also lands within tolerance on `same_bar`, `announcement_lag`, `settlement`, `margin_call`: there the verdict rests on the trade count and the refusals the run records, not on the graded metric.

Scope: Seeded synthetic worlds, one task each. The oracle is a separate pure-Python reference written by the same author from the same task statement, so 'caught' means agreement with that reference on this task, profile and seed: not external validation, not a claim beyond these traps and not a ranking of frameworks.
```

Each row is a synthetic world with a known answer:
- **Oracle** is the realistic result. A small independent pure-Python simulator computes it, and that simulator shares no code with the engine.
- **Naive** is what a backtest reports when it walks into the trap. For example, `same_bar` fills at the close that produced the signal, which turns a strategy with no edge into a Sharpe of 7.6.
- **Opt-in settings** are the protections the run turned on (profile `guarded`); `-` means the trap needs none. `vietquant trapbench run --profile default` leaves them off, and then several traps are missed.

`vietquant trapbench robustness --seeds 1-20` repeats all fifteen traps over 20 seeds. The [Trap Bench guide](../trapbench.md) has that table and grades the same traps against vectorbt, backtrader, backtesting.py, bt, NautilusTrader, zipline and Qlib (measured where the framework could run the trap, from its documentation otherwise).

## 2. Trade under the rules of the date

Exchange rules change, and a backtest of 2019 must not use 2026's lot size or settlement cycle. Every venue profile is a rulebook of dated, sourced versions:

```bash
vietquant markets vn.hose --history
```

```text
2016-09-12  first documented HOSE rule set: board lot 10, ticks 10/50/100 VND, order cap 500,000, band +-7% (since 2013-01-15), shares sellable from T+3
2021-01-04  board lot 10 -> 100; sub-100 quantities have no board until 2022-09-12
2022-08-29  shares bought on T+0 sellable in the afternoon of T+2 (was T+3): settlement_days 3 -> 2
2022-09-12  odd-lot board: 1-99 share limit orders accepted
2025-05-05  KRX trading system go-live: market order MP renamed MTL (unfilled remainder becomes a limit order one tick from the last match); ATO/ATC no longer ahead of earlier ceiling/floor limits (see market.auction price_rule='vnx'); HOSE limit orders may be amended in continuous trading; odd lots also trade in the opening and closing auctions (limit price only); unfilled orders expire, not cancel
```

Each version also lists its source URLs, omitted here.

```bash
vietquant markets vn.hose --on 2019-06-03
```

```text
lot_size          10
odd_lot_allowed   False
settlement_days   3
order_types       ["LO", "ATO", "ATC", "MP"]
```

This shows only the relevant fields of the output.

**Where the rulebooks apply.** Lab configs, the engine (`BacktestConfig.markets`), the runtime's risk engine and its simulated venue all resolve the version in force on each bar's date. Every HNX-listed share moved to HOSE after the last HNX session of 2026-12-23, so `vn.hnx` rejects every order from 2026-12-24 and says what to use instead: the stock on HOSE (`vn.hose`), or `vietquant.markets.vn_history.hnx_to_hose()` for a run across the date, which switches the stock's band and ticks on 2026-12-28. In a lab, MCP or node config that book is the market id `"vn.hnx->vn.hose"` (for example `"market": "vn.hnx->vn.hose"`). The mover's orders wait through 24 and 25 December, when it does not trade, and are not rejected.

**Dates before the first version are refused:**

```text
$ vietquant markets vn.hose --on 2015-01-05
vietquant: error: rulebook 'vn.hose' has no rules in force on 2015-01-05: its first version is effective 2016-09-12. To simulate the current profile on every date anyway, ask for it explicitly: get_rulebook('vn.hose', policy='current') (lab: "market": {"id": 'vn.hose', "rules": "current"}); the run then uses today's rules, not the history.
```

The refusal is deliberate. Inventing rules for an undocumented era would be worse, so running on today's rules has to be asked for by name.

## 3. Hold only what existed

Give the engine a point-in-time `Universe`. Orders in a symbol that is not listed are rejected, and a holding is closed at its `delist_value` when its listing ends:

```python
from datetime import UTC, date, datetime
from decimal import Decimal

import vietquant as vq
from vietquant.backtest.strategy import BuyAndHold

instruments, bars = vq.synthetic_universe(
    ["AAA", "BBB", "CCC"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=250, seed=11
)
data = vq.MarketData.from_bars(bars)
universe = vq.Universe(
    listings=[
        vq.Listing("AAA", "vn.hose", date(2020, 1, 2)),
        vq.Listing("BBB", "vn.hose", date(2020, 1, 2)),
        vq.Listing("CCC", "vn.hose", date(2020, 1, 2), date(2024, 6, 3),
                   delist_value=Decimal(0), reason="bankruptcy"),
    ]
)
config = vq.BacktestConfig(initial_cash=Decimal(1_000_000), universe=universe)
result = vq.run_backtest(data, instruments, BuyAndHold(), config)
print([w for w in result.warnings if "delist" in w])
```

```text
['CCC delisted on 2024-06-03: closed 2467 at 0 (delist value)']
```

The same `Universe` restricts feature panels and factor reports to the symbols listed on each date (`compute_features(..., universe=...)`, or `index=` for index members). Fundamentals join on their announcement time through `FundamentalStore`; see [data](../data.md#point-in-time-universe-and-fundamentals).

## 4. Count every try, and seal the end

Seal the final year before you start. Then add a `study` to the config, so the run and every point of its sweep are recorded:

```bash
vietquant study --db research.db seal momentum --start 2022-01-03
```

```text
study momentum: lockbox sealed from 2022-01-03 (1641168000000000000 ns)
```

In a copy of `examples/lab/backtest_momentum.json`, add `"study": {"name": "momentum", "path": "research.db", "hypothesis": "momentum ranks predict next-month returns"}`. Then run it:

```bash
vietquant lab backtest momentum.json > /dev/null
vietquant study --db research.db report momentum
```

```text
study momentum: LIMITED
  reasons: high_pbo
  DSR diagnostic only: NOT_SIGNIFICANT
  hypothesis: momentum ranks predict next-month returns
  trials: 21 (sweep=20, user=1); distinct configs 21
  best: lookback=189, skip=21, top=6, rebalance_every=21  sharpe 0.321 annualised over 1096 obs (raw, 252/year)
  deflated Sharpe probability: 0.5269  (expected max per-period SR of 21 unskilled trials: 0.0180)
    lag-1 autocorrelation 0.088: with it 0.5269, independent returns 0.5293; the lower is judged
  PBO: 0.736 ± 0.040 (2 s.e., 496 of 12870 combinations); P(out-of-sample loss) 0.599
  SPA p 0.518, Reality Check p 0.562, StepM superior 0 of 21 (against zero)
  haircut Sharpe (BHY): 0.000 annualised (100% haircut)
  lockbox: sealed from 2022-01-03T00:00:00+00:00, opened 0x
  - Only recorded trials count. Completeness and independence are not verified.
  - Raw returns use a zero hurdle; cash carry is not evidence of skill.
  - The best per-period Sharpe 0.0202 does not clear the expected maximum 0.0180 of 21 unskilled trials with confidence 0.95 (deflated probability 0.5269).
  - The best trial's lag-1 autocorrelation 0.088 exceeds 2/sqrt(T) = 0.060: its returns hold fewer independent observations than periods. The lower deflated probability is judged: 0.5269 with it, 0.5293 for independent returns.
  - PBO 0.74 > 0.5: the in-sample winner usually ranks below the median out of sample.
  - MinTRL: the best trial has 1096 observations but needs 7850 for 95% confidence that its Sharpe is above zero (before deflating).
  - MinBTL: 21 trials need 35.8 years of data before an annualised Sharpe of 0.32 stops being expected from noise; the best trial has 4.3.
  - Haircut Sharpe (Harvey-Liu, BHY, 21 tests): annualised 0.321 becomes 0.000 (100% haircut).
  - SPA (Hansen) p = 0.518: the best of 21 aligned trials is not significantly better than zero after the search (Reality Check p = 0.562).
```

**What the report says.**
- The verdict is `LIMITED`: the record cannot support a claim, because the PBO is high. The deflated Sharpe test is shown as a diagnostic only (`NOT_SIGNIFICANT`).
- The run saw only the 1,096 bars before the seal.
- The best of 21 configurations does not beat what 21 unskilled tries would produce (deflated probability 0.5269).
- Its in-sample winner usually lands below the median out of sample (PBO 0.74).

## 5. Look once

Freeze one configuration and score it on the sealed year, exactly once:

```python
import json

from vietquant import lab
from vietquant.data.spec import load_data
from vietquant.research.study import LockboxSpent, Study, equity_returns

study = Study.open("momentum", path="research.db")
spec = json.load(open("momentum.json"))
spec.pop("study"), spec.pop("sweep")
spec["strategy"]["params"].update(lookback=189, top=6)  # the frozen choice
data = load_data(spec["data"]).data  # the full series, lockbox included


def evaluate(_full):
    run = lab.run_backtest_config(spec)
    returns, ts = equity_returns(run.result.equity, run.result.timestamps)
    return dict(zip(ts, returns, strict=True))


result = study.open_lockbox(data, evaluate, config=spec)
print(f"lockbox: sharpe {result.annualized_sharpe:.3f} over {result.n_obs} days")
try:
    study.open_lockbox(data, evaluate, config=spec)
except LockboxSpent as exc:
    print("second look refused:", exc)
```

```text
lockbox: sharpe 0.320 over 163 days
second look refused: the lockbox of study 'momentum' was already opened; a second look is not out-of-sample (force=True records it and contaminates the study)
```

The report now shows `lockbox: opened from 2022-01-03T00:00:00+00:00, opened 1x`. Forcing a second look is recorded, and every later report flags the study as contaminated.

## 6. Let an agent research, and keep the count

An AI agent with a backtest tool tries more variants in a minute than a person does in a month, and it reports the best one. To keep every try counted, serve VietQuant over the Model Context Protocol:

```bash
claude mcp add vietquant -- vietquant mcp --study agent-ideas --max-trials 200 --seal 2024-01-01
```

**What the agent gets:**
- **Recorded backtests.** Every backtest the agent runs is recorded as a trial with `source` agent.
- **A trial budget.** The 201st backtest is refused.
- **A hidden lockbox.** Tools see only the bars before the seal, and `lockbox_open` scores one frozen config once.
- **Evidence on every result.** Each result carries its config hash, data fingerprint, code version, trial number and the study's running count.

**Asking for the verdict.** Ask the agent for `study_report` at the end. It gives the same deflated verdict as step 4, over everything the agent tried. The [MCP guide](../mcp.md) has setup for Claude Desktop and Codex and a full transcript.

## What you have now

The result has a hypothesis, a trial count, a deflated significance, an overfitting probability and one out-of-sample number that nobody tuned. It also traded under the rules and the listings of its own dates. Report those with the result, following [methodology](../methodology.md#report-a-result), and publish it even when the verdict is `limited` or the diagnostic is `not_significant`.
