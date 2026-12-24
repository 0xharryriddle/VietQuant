---
id: sharpe
title: The Sharpe ratio and its pitfalls
summary: Compute the Sharpe ratio, put an error bar on it and know when it misleads.
exercises: sharpe_ratio, sortino_ratio, calmar_ratio
---
## What you will be able to do

- Compute an annualised Sharpe ratio and its siblings, Sortino and Calmar.
- Say how much data a Sharpe ratio needs before it means something.
- List the ways it is gamed or misread.

## Definition

With periodic returns `r`, risk-free rate per period `r_f` and `k` periods per year:

`Sharpe = mean(r - r_f) / stdev(r - r_f) × √k` (sample standard deviation). An annual rate `R_f`
becomes `r_f = R_f / k` per period; the exercises use `R_f / 12` with monthly returns.

- **Sortino** replaces the standard deviation with the downside deviation
  `√(Σ min(r, 0)² / n)`, so only losses count as risk.
- **Calmar** is the annualised return (CAGR) divided by the absolute maximum drawdown of the
  compounded value path that starts at 1, so a loss in the first period already counts.

## A Sharpe ratio is an estimate

```python
import math
import random
import statistics

from vietquant.analytics import min_track_record_length, probabilistic_sharpe_ratio

rng = random.Random(7)
returns = [rng.gauss(0.0004, 0.012) for _ in range(756)]
n = len(returns)
mu, sd = statistics.mean(returns), statistics.stdev(returns)
sr = mu / sd  # per day
skew = sum(((r - mu) / sd) ** 3 for r in returns) / n
kurt = sum(((r - mu) / sd) ** 4 for r in returns) / n

print(f"daily Sharpe {sr:.4f}, annualised {sr * math.sqrt(252):.2f}")
print(
    f"probability the true Sharpe is above 0: {probabilistic_sharpe_ratio(sr, 0.0, n, skew, kurt):.2f}"
)
print("days needed for 95% confidence:", min_track_record_length(sr, 0.0, skew, kurt))
```

```output
daily Sharpe 0.0615, annualised 0.98
probability the true Sharpe is above 0: 0.95
days needed for 95% confidence: 725
```

An annualised Sharpe near 1 over three years of data sits right at the 95% line: the
estimate needs about 725 days to clear it. The same Sharpe over one year would not come close.
The probabilistic Sharpe ratio (Bailey and López de Prado, 2012) uses the sample length,
skewness and kurtosis to turn the estimate into a probability that the true Sharpe is above a
benchmark, here 0.

## Pitfalls

1. **Short samples.** For independent returns the standard error of an annual Sharpe `SR` is
   roughly `√((1 + SR²/(2k)) / years)` with `k` periods per year (Lo, 2002): about
   `√(1 / years)`, so three years leave an error bar near 0.6.
2. **Skew and fat tails.** Selling insurance (many small wins, rare large losses) gives a high
   Sharpe until the tail arrives.
3. **Autocorrelation.** Smoothed or stale prices (illiquid stocks, appraised assets) inflate Sharpe
   and make `√k` scaling wrong.
4. **Leverage hides in the ratio.** Sharpe does not change with leverage; drawdown does.
5. **Selection.** The best of many tries has a high Sharpe by luck: the next lesson but one.
6. **Risk-free rate and currency.** Use the rate in the currency of the returns, and say which.

Do the exercises: `vietquant learn exercise sharpe`.
