---
id: lookahead_survivorship
title: Look-ahead and survivorship bias
summary: Two ways a backtest uses information that did not exist, with a demo and an audit.
exercises: concept_lookahead, concept_survivorship
---
## What you will be able to do

- Recognise look-ahead and survivorship bias in a design.
- See how much profit pure noise can show when information leaks.
- Run VietQuant's look-ahead audit.

## Look-ahead bias

A backtest has look-ahead bias when a decision at time `t` uses data that was not known at `t`.
The common forms: trading at a close with a signal computed from that same close, using
financial statements as of the period end instead of the day they were published, using
today's index membership for the past, and normalising with statistics of the whole sample.

The demo trades a random walk. There is nothing to predict, so an honest rule earns nothing.

```python
import math
import random
import statistics

rng = random.Random(5)
returns = [rng.gauss(0.0, 0.01) for _ in range(1000)]


def sharpe(x):
    return statistics.mean(x) / statistics.stdev(x) * math.sqrt(252)


# Biased: the position taken on day t is the sign of day t's own return.
biased = [abs(r) for r in returns]
# Honest: the position taken on day t is the sign of day t-1's return.
honest = [(1 if returns[t - 1] > 0 else -1) * returns[t] for t in range(1, len(returns))]
print(f"biased Sharpe {sharpe(biased):.1f}, honest Sharpe {sharpe(honest):.2f}")
```

```output
biased Sharpe 20.4, honest Sharpe -0.06
```

The biased rule looks like a miracle. The cure is structural: a signal computed with data up to
bar `t` may only fill on bar `t + 1` or later. To test a strategy rather than trust it,
`vietquant audit lookahead CONFIG` re-runs a config with later bars removed at sampled decision
times and checks that the decisions there do not change (lesson 7 runs it). A pass covers the
checked times only; the report says how many were checked and how likely the sample is to miss
a fault at a few times.

## Survivorship bias

Testing on today's list of stocks (the current VN30, say) silently drops the companies that were
delisted, merged or fell out of the index. Their history is the bad part of the sample, so the
average result is too good.

```python
rng = random.Random(3)
finals = []
for _ in range(500):  # 500 stocks, three years of daily returns, no skill
    daily = [rng.gauss(0.0, 0.02) for _ in range(750)]
    finals.append(math.prod(1 + x for x in daily) - 1)
survivors = [f for f in finals if f > -0.5]  # those that did not collapse
print(f"all {len(finals)} stocks: mean {statistics.mean(finals):+.1%}")
print(f"survivors ({len(survivors)}): mean {statistics.mean(survivors):+.1%}")
```

```output
all 500 stocks: mean -2.2%
survivors (416): mean +10.0%
```

Fixes: use point-in-time membership and keep delisted names with their final prices; if you
cannot, say so in the limits of the result and expect the numbers to be optimistic.

## Related traps

- **Restated data:** use values as first published, not revised.
- **Tradability:** a backtest that buys a stock at its daily ceiling price has not shown that
  anyone could fill that order.

Do the exercises: `vietquant learn exercise lookahead_survivorship`.
