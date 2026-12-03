---
id: risk_drawdown
title: Risk and drawdown
summary: Volatility, maximum drawdown, Value-at-Risk and expected shortfall from a return series.
exercises: annualized_volatility, max_drawdown, drawdown_length, historical_var, historical_cvar
---
## What you will be able to do

- Measure risk three ways: volatility, drawdown and tail loss.
- Read a drawdown as a depth and a length.
- Say what each measure hides.

## Volatility

Volatility is the **sample standard deviation** (divide by `n - 1`) of periodic returns. To
annualise, multiply by `√k`: `√252` for daily data, `√12` for monthly. The square-root rule
assumes returns are independent from one period to the next; strategies with trending or
mean-reverting behaviour break it.

## Drawdown

The drawdown at time `t` is the fall from the highest value so far: `V_t / max(V_0..V_t) - 1`.
The **maximum drawdown** is the deepest one. Its **length** is the time from the peak to the
trough (the full underwater period also includes the climb back, and may never end).

```python
import math
import random
import statistics

from vietquant.analytics import max_drawdown

rng = random.Random(7)
returns = [rng.gauss(0.0004, 0.012) for _ in range(756)]  # three years of synthetic days
equity = [1.0]
for r in returns:
    equity.append(equity[-1] * (1 + r))

depth, peak, trough, recovery = max_drawdown(equity)
print(f"annualised volatility: {statistics.stdev(returns) * math.sqrt(252):.2%}")
print(f"maximum drawdown: {depth:.2%}, peak day {peak}, trough day {trough}")
print("recovered:", "yes, day %d" % recovery if recovery is not None else "no")
```

```output
annualised volatility: 19.10%
maximum drawdown: -25.39%, peak day 436, trough day 513
recovered: yes, day 575
```

Maximum drawdown depends on the single worst path. It rises with the length of the sample, so
two strategies are comparable only over the same window.

## Value-at-Risk and expected shortfall

Historical **VaR** at 95% is a loss that was exceeded on about 5% of days. With `T`
observations, sort the losses and take the `ceil(0.95 T)`-th smallest. **Expected shortfall**
(CVaR) is the average of the losses beyond it, so it sees how bad the bad days are.

```python
losses = sorted(-r for r in returns)  # ascending losses
t = len(losses)
k = math.ceil(0.95 * t)
var95 = losses[k - 1]
cvar95 = sum(losses[k - 1 :]) / len(losses[k - 1 :])
print(f"VaR 95%: {var95:.2%}   CVaR 95%: {cvar95:.2%}")
```

```output
VaR 95%: 2.06%   CVaR 95%: 2.52%
```

VaR says nothing about losses beyond the threshold and a quiet history gives a small VaR just
before a regime change. Treat it as one description of the past, never as a limit.

## Pitfalls

- A low volatility strategy can still have a deep drawdown (slow bleed, or a single gap).
- Daily marks of an illiquid stock understate volatility; the real exit price is worse.
- Compare risk measures on the same frequency, window and currency.

Do the exercises: `vietquant learn exercise risk_drawdown`.
