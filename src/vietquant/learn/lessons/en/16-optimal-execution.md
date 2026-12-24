---
id: optimal_execution
title: Execution and market impact: square-root law and Almgren-Chriss
summary: How a large order moves the price, the square-root law, and the Almgren-Chriss trade-off between impact cost and the risk of waiting.
exercises: sqrt_impact_cost, almgren_chriss_first
---
## What you will be able to do

- Estimate the impact of a large order with the square-root law and calibrate its constant.
- State the Almgren-Chriss problem and see how risk aversion front-loads a schedule.
- Read an execution plan in shares per interval.

## Where this sits

This is the execution part of Stage 4. The library side is `vietquant.optimal.impact`
(`sqrt_impact`, `fit_square_root_impact`, propagator models), `vietquant.optimal.execution`
(`almgren_chriss`, Obizhaeva-Wang and others) and `vietquant.backtest.algos` (`Twap`, `Vwap`,
`Pov`). Reading: Gueant, *The Financial Mathematics of Market Liquidity*, whose execution part
is "inspired from the Almgren-Chriss approach" (https://www.routledge.com/The-Financial-Mathematics-of-Market-Liquidity-From-Optimal-Execution-to-Market-Making/Gueant/p/book/9781498725477);
Bouchaud, Bonart, Donier and Gould, whose endorsement names "the square root law of market
impact as its climax" (https://www.cambridge.org/9781107156050).

## The square-root law

A metaorder of `Q` shares in a stock with daily volume `V` and daily volatility `sigma` moves the
price on average by about `Y * sigma * sqrt(Q / V)`, with `Y` a constant of order one that you
calibrate. The impact grows with the square root of size, so doubling an order costs about 41%
more per share, not twice. The fit regresses `ln(impact / sigma)` on `ln(Q / V)`.

```python
import math
import random

from vietquant.optimal import fit_square_root_impact, sqrt_impact

print(f"{sqrt_impact(100_000, 2_000_000, 0.02) * 1e4:.1f} bps")

rng = random.Random(8)
sizes = [rng.randrange(1, 40) * 10_000 for _ in range(60)]
vols = [2_000_000] * 60
sig = [0.02] * 60
imp = [0.9 * 0.02 * math.sqrt(q / 2_000_000) * math.exp(rng.gauss(0, 0.3)) for q in sizes]
fit = fit_square_root_impact(sizes, vols, sig, imp)
print(f"Y {fit.y:.2f} (true 0.9), delta {fit.delta:.2f} (true 0.5), R2 {fit.r_squared:.2f}")
```

```output
44.7 bps
Y 1.06 (true 0.9), delta 0.54 (true 0.5), R2 0.69
```

The data here are synthetic with a known answer and lognormal noise; real impact data are noisier
and depend on how the order was executed. Impact estimated from your own orders is the one you
should trust, which is also why a historical simulation cannot tell you your own impact (see
the A/B lesson).

## Almgren-Chriss

Liquidating `X` shares over `[0, T]` in `N` intervals, trading fast costs impact (temporary
impact `eta` per unit of trading rate) and trading slowly leaves you exposed to price risk
(`sigma`). Almgren and Chriss minimise `E[cost] + lambda * Var[cost]`; the optimal holdings are
`x(t) = X sinh(kappa (T - t)) / sinh(kappa T)` with `kappa` about `sqrt(lambda sigma^2 / eta)`.
On the grid of intervals of length `tau = T / N`, `almgren_chriss` and the exercises use the exact
discrete relation `cosh(kappa tau) = 1 + lambda sigma^2 tau^2 / (2 eta_tilde)`, with
`eta_tilde = eta - gamma tau / 2` and `gamma` the permanent impact; the square root is its limit
for small `tau`. With `lambda = 0` the plan is TWAP (equal slices); a risk-averse trader
front-loads.

```python
from vietquant.optimal import almgren_chriss

for lam in (0.0, 2e-6, 2e-5):
    sol = almgren_chriss(100_000, 5, 1.0, 0.8, 2.5e-5, 0.0, lam)
    print(f"lambda {lam:g}: trades {[round(x) for x in sol.trades]}")
    print(f"   expected cost {sol.expected_cost:,.0f}, std {math.sqrt(sol.variance):,.0f}")
```

```output
lambda 0: trades [20000, 20000, 20000, 20000, 20000]
   expected cost 250,000, std 39,192
lambda 2e-06: trades [20245, 20081, 19959, 19878, 19837]
   expected cost 250,014, std 39,016
lambda 2e-05: trades [22352, 20762, 19597, 18833, 18455]
   expected cost 251,253, std 37,517
```

Raising the risk aversion trades a slightly higher expected cost for a lower spread of outcomes.
In Vietnam the plan then has to be rounded to lots of 100 shares and to the price bands, which
`optimal.round_schedule_vn` does.

## Pitfalls

- The model assumes known `sigma`, linear temporary impact and no view on the price. It is a
  baseline, not a forecast of your fills.
- Square-root impact is an average over many metaorders; a single order can be far off.
- Units: `eta` is price per share per (share per unit of time); keep time in the same unit as
  `sigma`.

Do the exercises: `vietquant learn exercise optimal_execution`.
