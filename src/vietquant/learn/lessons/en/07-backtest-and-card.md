---
id: backtest_card
title: Backtesting with VietQuant and reading a Research Card
summary: Run a backtest on synthetic bars, audit it for look-ahead and read the card that records it.
exercises: beta, correlation, information_ratio
---
## What you will be able to do

- Generate synthetic bars, run a backtest from a JSON config and read the main numbers.
- Audit the config for look-ahead.
- Read a Research Card, check its hashes and see which badge it earns.

## 1. Data and a config

Everything here is synthetic, so you can run it anywhere:

```bash
vietquant lab synth --symbols VNA,VNB --periods 400 --seed 7 --out bars.csv
```

```python
import json
from pathlib import Path

config = {
    "title": "SMA crossover on synthetic bars",
    "data": {"csv": "bars.csv"},
    "strategy": {"name": "sma_crossover", "params": {"fast": 20, "slow": 100}},
    "account": {"initial_cash": "1000000"},
    "costs": {"commission_bps": "15", "sell_tax_bps": "10"},
}
Path("config.json").write_text(json.dumps(config, indent=2))
print(sorted(config))
```

```output
['account', 'costs', 'data', 'strategy', 'title']
```

## 2. Run and read

```python
from vietquant import lab

run = lab.run_backtest_config(config, base_dir=Path("."))
perf, trading = run.summary["performance"], run.summary["trading"]
print(f"total return {perf['total_return']:+.2%} vs benchmark {perf['benchmark_return']:+.2%}")
print(
    f"Sharpe {perf['sharpe']:.2f}, max drawdown {perf['max_drawdown']:.2%}, periods {perf['periods']}"
)
print(f"trades {trading['trades']}, fees paid {trading['fees']:.0f}")
```

```output
total return -5.77% vs benchmark -10.33%
Sharpe -0.34, max drawdown -12.35%, periods 399
trades 4, fees paid 7827
```

Four trades in 400 bars is too few to conclude anything. A real read looks at the number of
trades, the benchmark, costs and the drawdown before the headline return. The file has a bar for
every day of the week, so the Sharpe ratio counts 365 bars in a year; weekday bars count 252.

The exercises compare a strategy's returns `r` with its benchmark's `b` over the same periods:

- **Correlation** is the sample (Pearson) correlation of `r` and `b`.
- **Beta** is `cov(r, b) / var(b)`, sample covariance over sample variance: how much the
  strategy moves per unit move of the benchmark.
- **Information ratio** is the mean active return `r - b` over its sample standard deviation,
  annualised with `√12` for monthly returns.

## 3. Audit for look-ahead

```bash
vietquant audit lookahead config.json
```

The audit re-runs the config with later bars removed at sampled decision times and compares the
decisions there: a decision that changes when later bars are removed used information it should
not have had. A pass covers the checked times only.

## 4. The Research Card

A card records one result so that a reader can check it: the question, a hypothesis stated
before the run, the claim, the evidence, the limits and the command that reruns it. Two hashes
make it tamper-evident: `result_sha256` covers what must reproduce exactly, and `card_sha256`
covers the whole card.

```python
from dataclasses import replace

from vietquant.card import Metric, ResearchCard, verify_card
from vietquant.card.badge import evaluate

card = ResearchCard(
    kind="backtest",
    title="SMA crossover on synthetic bars",
    question="Does a 20/100 SMA crossover beat buy and hold after costs?",
    hypothesis="The crossover has a positive Sharpe ratio after costs.",
    claim=f"Sharpe {perf['sharpe']:.2f} over {perf['periods']} days; benchmark return "
    f"{perf['benchmark_return']:+.1%}.",
    verdict="inconclusive",
    metrics=(Metric("sharpe", "Sharpe", round(perf["sharpe"], 4), headline=True),),
    evidence={"trials": {"n": 1, "budget": None}, "lookahead_audit": "pass", "lockbox": "not_used"},
    limits=("Synthetic data; one configuration; four trades.",),
    provenance={"seed": 7, "command": "vietquant lab backtest config.json"},
).sealed()

print("problems:", verify_card(card))
tampered = replace(card, claim="Sharpe 3.00 over 400 days.")
print("after editing the claim:", len(verify_card(tampered)), "problem(s)")
for level, badge in evaluate(card).items():
    print(level, "earned" if badge.earned else "not earned")
for reason in evaluate(card)["verified"].reasons:
    print("-", reason)
```

```output
problems: []
after editing the claim: 2 problem(s)
verified not earned
reproduced not earned
lockbox not earned
- dsr_pbo: a strategy card needs deflated Sharpe and PBO as probabilities in [0, 1]
```

The card is intact (no problems) and an edited copy is caught by the hashes. It does not earn
`verified` because a card that tests a strategy must also carry a deflated Sharpe and a PBO: the
rules are in `vietquant.card.badge` and are explained in `docs/badges.md`. A hash proves the
card was not changed and that a rerun matches; it does not prove the method is right.

Do the exercises: `vietquant learn exercise backtest_card`.
