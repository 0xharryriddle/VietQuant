---
id: ab_vs_simulation
title: Testing a strategy change: simulation first, live A/B second
summary: When a historical simulation is enough, what only a live controlled test can measure, and how many blocks a live test needs.
exercises: concept_ab_vs_sim, ab_welch_t, ab_blocks_needed
---
## What you will be able to do

- Decide whether a question can be answered by simulation or needs a live test.
- Run a two-arm test in randomised blocks and compute Welch's t-statistic.
- Estimate how many blocks a test needs to detect an effect, and see why live tests are slow.

## Where this sits

This closes Stage 6 and links to the research-methods stage. The library side is
`vietquant.stats` (`bootstrap_ci` for block bootstraps, `distributions`), `vietquant.hft` (the
tick simulator and `divergence`, which compares simulation with live) and the bot's live A/B test (the `bot` package). The advice is Jeff Yan's, from one thread
(https://threadreaderapp.com/thread/1658249121520832512.html, May 15 2023); the quotes are
verbatim.

## Simulation first

"The first order answer is 'if you can simulate it, do that.'" With a simulation "You get answers
immediately, with less noise"; for "zeroth order effects like volume change, sims are a
no-brainer". Its limits: "it's nontrivial to calibrate and maintain simulation parameters so that
the sign of pnl changes reflect reality", and "you can't simulate your market impact well".

## Live A/B for what simulation cannot see

Of a live test he says "The answer you get is always real" and "your result also includes your
market impact". His claim is that "with proper experimental setup and sufficient market share, you
can glean causal insights not available in tick data". The conditions: "make sure the control and test
groups are as segregated as possible", and expect noise: "When you do it right 'academically,'
it can be extremely noisy." He writes that "Time slicing or universe slicing is better, but both
introduce a ton of noise."

Take a two-arm test where each block of time is randomly given to the test setting or to the
control, and each block yields a PnL. Welch's statistic is
`t = (mean_A - mean_B) / sqrt(s_A^2 / n_A + s_B^2 / n_B)`. The number of blocks per arm for a
two-sided test at the 5% level with 80% power is `2 (z_0.975 + z_0.80)^2 sigma^2 / delta^2`,
where `sigma` is the per-block PnL standard deviation and `delta` the effect to detect.

```python
import math
import random

from vietquant.ask.analyses import welch
from vietquant.numerics.special import normal_ppf


def experiment(rng, blocks, effect, sd=200.0):
    control = [rng.gauss(0.0, sd) for _ in range(blocks)]
    test = [rng.gauss(effect, sd) for _ in range(blocks)]
    return welch(test, control)[0]


rng = random.Random(9)
for blocks in (10, 40, 160, 640):
    hits = sum(abs(experiment(rng, blocks, 25.0)) > 1.96 for _ in range(400))
    print(f"{blocks:>4} blocks per arm: detected {hits / 400:.0%}")
need = 2 * (normal_ppf(0.975) + normal_ppf(0.8)) ** 2 * 200**2 / 25**2
print(f"formula: {math.ceil(need)} blocks per arm")
```

```output
  10 blocks per arm: detected 8%
  40 blocks per arm: detected 9%
 160 blocks per arm: detected 20%
 640 blocks per arm: detected 62%
formula: 1005 blocks per arm
```

A real effect of 25 per block against a block standard deviation of 200 is found in fewer than
one test in ten with 40 blocks per arm, and in about 60% of tests with 640. That is the sense of
"extremely noisy": a live test with a few hundred blocks cannot see a small effect. Two cautions
follow. Blocks that share a market are correlated, so the effective number is smaller than the
count; use time or universe slicing and block bootstraps, and do not add the blocks of two
correlated assets as if they were independent. And a test that you stop when it first looks
significant is not a 5% test.

## What to take from it

- Ask first whether a simulation can answer the question, and trust it for zeroth-order effects
  such as volume.
- Use a live test for effects that include your own footprint, and plan its size before you start.
- Pre-register the metric, the arms and the stopping rule; otherwise a test is another way to
  overfit. Yan's rule for research ideas applies: "Your hypotheses should be based on simple
  priors, or you will just overfit to noise" (https://threadreaderapp.com/thread/1639081513630461952.html).
- Calibrate the simulator with live results: `vietquant hft divergence` is that check.

Do the exercises: `vietquant learn exercise ab_vs_simulation`.
