---
id: multiple_testing
title: Multiple testing and the deflated Sharpe ratio
summary: Why the best of many backtests is biased, and how to correct for the number of trials.
exercises: concept_multiple_testing, deflated_sharpe, min_backtest_length
---
## What you will be able to do

- Explain why the best backtest of many is not evidence of skill.
- Compute a deflated Sharpe probability and the minimum backtest length.
- Keep the trial count that makes a result honest.

## The problem

Try 100 strategies with no skill and one of them will look good. Every parameter you tuned, every
idea you discarded, counts as a trial. A result reported without its trial count cannot be
judged.

The experiment below draws 100 strategies of pure noise (one year of daily returns each).

```python
import math
import random
import statistics

from vietquant.analytics import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    min_backtest_length,
    probabilistic_sharpe_ratio,
)

rng = random.Random(11)
trials = []
for _ in range(100):
    x = [rng.gauss(0, 0.01) for _ in range(252)]
    trials.append(statistics.mean(x) / statistics.stdev(x))  # per-day Sharpe

best = max(trials)
spread = statistics.variance(trials)
a = math.sqrt(252)
print(f"best annualised Sharpe of 100 noise strategies: {best * a:.2f}")
print(f"expected best of 100 under no skill:            {expected_max_sharpe(100, spread) * a:.2f}")
print(
    f"probabilistic Sharpe (ignores the 100 trials):   {probabilistic_sharpe_ratio(best, 0.0, 252, 0.0, 3.0):.3f}"
)
print(
    f"deflated Sharpe (counts the 100 trials):         {deflated_sharpe_ratio(best, 252, 0.0, 3.0, 100, spread):.3f}"
)
```

```output
best annualised Sharpe of 100 noise strategies: 2.64
expected best of 100 under no skill:            2.29
probabilistic Sharpe (ignores the 100 trials):   0.996
deflated Sharpe (counts the 100 trials):         0.638
```

The naive test is 99.6% sure that the best strategy has skill. The deflated Sharpe ratio (Bailey
and López de Prado, 2014) compares it with the best Sharpe you would expect from 100 unskilled
tries, and the probability falls well below 95%. The strategies were all noise.

## How long must a backtest be?

```python
print(
    f"years of data so that the best of 100 noise strategies stays below Sharpe 1.0: "
    f"{min_backtest_length(100, 1.0):.1f}"
)
```

```output
years of data so that the best of 100 noise strategies stays below Sharpe 1.0: 6.4
```

More trials need a longer history to separate skill from luck.

## Working rules

1. **Count trials** from the first idea, including the ones you threw away.
2. **Report the deflated Sharpe** (and the probability of backtest overfitting, PBO, from
   combinatorially symmetric cross-validation) next to the headline number.
3. **Hold out a lockbox**: data nobody looked at, opened once on a frozen configuration.
4. **Prefer fewer, motivated hypotheses** to a grid of parameters.

`vietquant study` records every trial in a database and reports deflated Sharpe, PBO and lockbox
state (`vietquant study report`).

Do the exercises: `vietquant learn exercise multiple_testing`.
