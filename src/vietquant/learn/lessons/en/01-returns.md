---
id: returns
title: Returns and compounding
summary: Simple and log returns, why averages mislead, and how to annualise a result.
exercises: simple_return, log_return, compound_return, annualized_return
---
## What you will be able to do

- Compute simple and logarithmic returns from prices.
- Compound a series of returns and say why the arithmetic average is not the growth rate.
- Annualise a return over any horizon, and know which price series is safe to use.

## Two kinds of return

For prices `P` the **simple return** over one period is `r = P_t / P_{t-1} - 1`. The **log
return** is `ln(P_t / P_{t-1})`.

| | Across time | Across assets in a portfolio |
|---|---|---|
| Simple | multiply: `(1 + r1)(1 + r2) - 1` | add, weighted: `Σ w_i r_i` |
| Log | add: `Σ ln(1 + r_t)` | does not add |

Use simple returns to report what a portfolio earned, and log returns when you need to add
returns over time (volatility models, regressions). They are almost equal for small moves and
differ for large ones.

```python
import math

prices = [100.0, 110.0, 99.0, 108.9]
simple = [b / a - 1 for a, b in zip(prices, prices[1:])]
logs = [math.log(b / a) for a, b in zip(prices, prices[1:])]

print("simple returns:", [f"{r:+.4f}" for r in simple])
print("sum of simple returns:", f"{sum(simple):.4f}")
print("compounded simple returns:", f"{math.prod(1 + r for r in simple) - 1:.4f}")
print("exp(sum of log returns) - 1:", f"{math.exp(sum(logs)) - 1:.4f}")
print("last price / first price - 1:", f"{prices[-1] / prices[0] - 1:.4f}")
```

```output
simple returns: ['+0.1000', '-0.1000', '+0.1000']
sum of simple returns: 0.1000
compounded simple returns: 0.0890
exp(sum of log returns) - 1: 0.0890
last price / first price - 1: 0.0890
```

Adding simple returns (0.1000) is wrong; compounding them, or exponentiating the sum of log
returns, gives the true 8.90%.

## The average lies

A fund that gains 50% and then loses 50% has not broken even:

```python
print(f"{(1 + 0.5) * (1 - 0.5) - 1:+.2%}")
```

```output
-25.00%
```

The arithmetic mean of the two returns is 0, the wealth change is -25%. Always compound.

## Annualising

Growth over `n` periods with `k` periods per year is `(1 + R)^(k / n) - 1`. Daily data use
`k = 252` by convention (about the number of trading days in a year; the exact count differs by
market and year, so state the convention you use).

```python
total, days = 0.20, 126
print(f"{(1 + total) ** (252 / days) - 1:.2%}")
```

```output
44.00%
```

Annualising a short window is extrapolation. A 20% gain in half a year says nothing certain
about the next half year; keep the original period next to the annualised figure.

## Use adjusted prices

A bonus-share issue, a stock split or a cash dividend moves the quoted price without changing
what a holder owns. A return computed on unadjusted prices around an ex-date is a false loss.
VietQuant's backtests take corporate actions as an explicit block (see
`examples/lab/backtest_vn_hose.json`) so that returns, dividends and tax are applied once.
Public feeds also quote Vietnamese stocks in thousands of VND (`25.35` means 25,350 VND);
convert before applying tick or fee rules.

## Try it

Print a generated example with its worked steps:

```bash
vietquant training sample simple_return --seed 1 --lang en
```

Then do the exercises: `vietquant learn exercise returns`, and submit with
`vietquant learn submit returns 1 --answer "12.15%"`.
