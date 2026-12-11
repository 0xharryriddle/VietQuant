---
id: stochastic_calculus
title: Stochastic calculus: Brownian motion, Ito and GBM
summary: Brownian motion and its quadratic variation, the Ito correction in geometric Brownian motion, mean versus median, and why the drift is hard to estimate.
exercises: gbm_fit_drift, gbm_prob_above, gbm_interval_upper, bs_call_price
---
## What you will be able to do

- State what a Brownian motion is and check its quadratic variation by simulation.
- Use Ito's lemma to solve geometric Brownian motion (GBM) and say why the mean and the median differ.
- Compute a probability or an interval for a GBM price at a future date.
- See why the volatility is easy to estimate and the drift is not, and how risk-neutral pricing sidesteps the drift.

## Where this sits

This is Stage 2 of the staged path. The library side is `vietquant.synth` (`gbm_paths`,
`fit_gbm`), `vietquant.derivatives` (`bs_price` and the Monte Carlo pricers) and
`vietquant.numerics.special` (`normal_cdf`, `normal_ppf`). Lesson 9 covers option basics; this
lesson supplies the mathematics under them.

## Brownian motion

A Brownian motion `W` starts at 0, has independent increments, and `W_t - W_s` is normal with
mean 0 and variance `t - s`. Its paths are continuous but so rough that the sum of squared
increments over `[0, T]` does not vanish as the steps shrink: it converges to `T` (the
**quadratic variation**). In differential notation `dW^2 = dt`, and that is where Ito's lemma
gets its extra term.

## Geometric Brownian motion

`dS = mu S dt + sigma S dW` is the standard model of a price. Ito's lemma applied to `ln S` gives
`d ln S = (mu - sigma^2 / 2) dt + sigma dW`, so `ln S_T` is normal with mean
`ln S_0 + (mu - sigma^2 / 2) T` and standard deviation `sigma sqrt(T)`. Consequences:

- the mean is `S_0 e^(mu T)` but the **median** is `S_0 e^((mu - sigma^2 / 2) T)`, lower;
- `P(S_T > K) = Phi(z)` with `z = [ln(S_0 / K) + (mu - sigma^2 / 2) T] / (sigma sqrt(T))`;
- the central 95% interval is `exp(ln S_0 + (mu - sigma^2 / 2) T +- 1.96 sigma sqrt(T))`.

```python
import math
import random
import statistics

from vietquant.synth.calibrate import fit_gbm
from vietquant.synth.models import gbm_paths

rng = random.Random(5)
steps, horizon = 10_000, 1.0
dt = horizon / steps
dw = [rng.gauss(0.0, math.sqrt(dt)) for _ in range(steps)]
print(f"W_T = {sum(dw):+.4f}; quadratic variation = {sum(d * d for d in dw):.4f} (T = {horizon})")

s0, mu, sigma = 100.0, 0.08, 0.20
paths = gbm_paths(s0, mu, sigma, 1 / 252, 252, 4000, random.Random(2))
end = [p[-1] for p in paths]
print(f"mean   {statistics.fmean(end):7.2f}  formula {s0 * math.exp(mu):7.2f}")
print(f"median {statistics.median(end):7.2f}  formula {s0 * math.exp(mu - sigma**2 / 2):7.2f}")
```

```output
W_T = -1.0969; quadratic variation = 0.9934 (T = 1.0)
mean    108.38  formula  108.33
median  105.93  formula  106.18
```

## The drift is hard to estimate

Over a window of `Y` years the standard error of an estimated drift is about `sigma / sqrt(Y)`,
whatever the sampling frequency: with `sigma = 20%` and ten years it is about 6 percentage
points, as large as many expected returns. The volatility, in contrast, sharpens with more
observations inside the window.

```python
one = gbm_paths(s0, mu, sigma, 1 / 252, 2520, 1, random.Random(6))[0]
fit = fit_gbm(one, 1 / 252)
print(f"ten years: sigma {fit.sigma:.3f} (true {sigma}), mu {fit.mu:.3f} (true {mu})")
print(f"standard error of mu about {sigma / math.sqrt(10):.3f}")
```

```output
ten years: sigma 0.200 (true 0.2), mu 0.160 (true 0.08)
standard error of mu about 0.063
```

## Risk-neutral pricing

An option price does not depend on `mu`. Hedging removes the drift, and the price is the
discounted expectation of the payoff when the asset grows at the risk-free rate `r`
(change of measure, Girsanov). A Monte Carlo average of discounted payoffs therefore matches the
Black-Scholes formula within its standard error:

```python
from vietquant.derivatives.pricing import bs_price

r, k = 0.03, 100.0
rn = gbm_paths(s0, r, sigma, 1 / 252, 252, 4000, random.Random(4))
pay = [math.exp(-r) * max(p[-1] - k, 0.0) for p in rn]
se = statistics.stdev(pay) / math.sqrt(len(pay))
print(
    f"Monte Carlo {statistics.fmean(pay):.2f} +- {se:.2f}; Black-Scholes {bs_price(s0, k, 1.0, r, sigma):.2f}"
)
```

```output
Monte Carlo 9.45 +- 0.23; Black-Scholes 9.41
```

## Pitfalls

- Using `mu` instead of `mu - sigma^2 / 2` as the drift of the log price overstates typical
  growth by `sigma^2 / 2` a year.
- GBM has constant volatility and no jumps; real returns have fat tails and clustering (lesson
  12). `vietquant.derivatives` has stochastic-volatility and jump models for that.
- A real-world probability like the ones in the exercises uses the real-world drift, which you do
  not know; a price uses the risk-neutral drift, which you do.

## Reading

Pages describing the contents, as read for the research notes:

- Shreve, *Stochastic Calculus for Finance I*: https://link.springer.com/book/10.1007/978-0-387-22527-2
- Joshi, *The Concepts and Practice of Mathematical Finance*: https://www.cambridge.org/gb/universitypress/subjects/mathematics/mathematical-finance/concepts-and-practice-mathematical-finance-2nd-edition
- Wilmott, *Paul Wilmott Introduces Quantitative Finance*: https://www.wiley.com/en-us/Paul+Wilmott+Introduces+Quantitative+Finance%2C+2nd+Edition-p-9780470319581
- Glasserman, *Monte Carlo Methods in Financial Engineering*: https://link.springer.com/book/10.1007/978-0-387-21617-1

Do the exercises: `vietquant learn exercise stochastic_calculus`.
