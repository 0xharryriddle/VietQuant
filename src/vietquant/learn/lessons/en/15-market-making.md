---
id: market_making
title: Market making: quotes, inventory, markouts and fees
summary: Making versus taking, Avellaneda-Stoikov and GLFT quotes, markouts and adverse selection, and why fees decide whether a spread is worth quoting.
exercises: as_quotes, glft_half_spread, glft_skewed_quote, maker_markout, maker_net_edge
---
## What you will be able to do

- Explain making versus taking and why a resting order is adversely selected.
- Compute Avellaneda-Stoikov and stationary GLFT quotes and see how inventory skews them.
- Compute a markout, split it into capture and drift, and read adverse selection from it.
- Compare the edge per fill with the fee, including a rebate.

## Where this sits

This is the second half of Stage 4. The library side is `vietquant.rl.analytic` (`as_quotes`),
`vietquant.optimal` (`glft_asymptotic`, `glft_exact_depths`), `vietquant.hft.markout`
(`markouts`, `adverse_selection`) and `vietquant.hft.fees`. Nothing here is a recommendation to
trade; simulation and paper results are not live execution.

## Making versus taking

Jeff Yan's worked example (Mar 10 2023, https://threadreaderapp.com/thread/1634021048961363969.html):
bid 99, ask 100, fair price 101. Taking the offer earns `101 - 100 = 1` for sure. A resting buy
at 99 earns `Pr(fill) * E[101 - 99 | fill]`, and fills are adversely selected: "If the price moves
straight up, you miss your fill. Straight down, you get a fill but lose money." He calls making
"infra quirks, live experimentation, game theory" and taking "more statistical study and modeling
of market data", and adds that "pnl is always the market paying you to correct an efficiency"
(https://threadreaderapp.com/thread/1637986806749872128.html, Mar 21 2023).

## Quotes with inventory

Avellaneda and Stoikov (https://math.nyu.edu/inmemoriam/avellaneda//HighFrequencyTrading.pdf)
quote around a **reservation price** `r = s - q * gamma * sigma^2 * (T - t)`, where `s` is the mid,
`q` the signed inventory, `gamma` the risk aversion and `sigma` the volatility, with a total spread
`gamma sigma^2 (T - t) + (2 / gamma) ln(1 + gamma / k)`; fills arrive at the intensity
`A e^(-k delta)` at depth `delta`. A long position lowers `r`, so both quotes shift down: the
maker sells more readily and buys less readily. Gueant, Lehalle and Fernandez-Tapia
(https://arxiv.org/abs/1105.3115) solve the problem with inventory bounds; the stationary closed
form has half-spread `c1 + (Delta / 2) sigma c2` and skew `sigma c2` per unit of inventory.

```python
from vietquant.optimal import glft_asymptotic
from vietquant.rl.analytic import as_quotes

for q in (-5, 0, 5):
    quote = as_quotes(100.0, q, gamma=0.1, sigma=2.0, k=1.5, tau=1.0)
    print(
        f"q {q:+d}: reservation {quote.reservation:7.3f}  bid {quote.bid:7.3f}  ask {quote.ask:7.3f}"
    )

kw = dict(a=2.986162360812285, k=0.04235741115084049, gamma=0.05, sigma=10.69)
g = glft_asymptotic(**kw)
print(f"half-spread {g.half_spread:.3f}, skew {g.skew:.3f}")
for q in (-2, 0, 2):
    print(f"q {q:+d}:", tuple(round(x, 3) for x in g.quotes(1000.0, q)))
```

```output
q -5: reservation 102.000  bid 101.155  ask 102.845
q +0: reservation 100.000  bid  99.155  ask 100.845
q +5: reservation  98.000  bid  97.155  ask  98.845
half-spread 20.472, skew 9.763
q -2: (999.054, 1039.999)
q +0: (979.528, 1020.472)
q +2: (960.001, 1000.946)
```

The inputs `A` and `k` must be calibrated from your own fills by depth (`optimal.fit_intensity`),
and they go stale. Both models assume no view on the drift and no queue position problem; the
Albers study in the previous lesson reports that the second assumption fails.

## Markouts

For a fill on side `s` (+1 buy, -1 sell) at price `p`, the **markout** at horizon `h` is
`s * (mid(t + h) - p) / p`, in basis points. It splits exactly into the spread you
**captured** against the quote you traded at and the **drift** the market added afterwards;
a negative average drift on maker fills is adverse selection. Yan's rule: "Compute markouts to
determine if you have edge" (https://threadreaderapp.com/thread/1674922352860094465.html,
Jun 30 2023).

```python
from vietquant.hft import events as ev
from vietquant.hft.markout import Execution, MidPath, adverse_selection, markouts

MS = 1_000_000
# (bid, ask) when the order is hit, and (bid, ask) one second later; integer ticks
cases = [
    ((10_000, 10_002), (9_999, 10_001)),
    ((10_010, 10_012), (10_008, 10_010)),
    ((10_030, 10_032), (10_029, 10_031)),
    ((10_020, 10_022), (10_020, 10_022)),
    ((10_040, 10_042), (10_037, 10_039)),
    ((10_050, 10_052), (10_049, 10_051)),
]
tape, fills, previous = [], [], None
for i, (before, after) in enumerate(cases):
    start = i * 10_000
    for ms, (bid, ask) in ((start, before), (start + 600, after)):
        if previous is not None:
            tape += [ev.depth_event(ms * MS, ms * MS, 1, previous[0], 0)]
            tape += [ev.depth_event(ms * MS, ms * MS, -1, previous[1], 0)]
        tape += [ev.depth_event(ms * MS, ms * MS, 1, bid, 5)]
        tape += [ev.depth_event(ms * MS, ms * MS, -1, ask, 5)]
        previous = (bid, ask)
    fills.append(Execution((start + 300) * MS, 1, float(before[0]), 1.0, "maker", 0.5))
tape.append(ev.depth_event(70_000 * MS, 70_000 * MS, 1, previous[0], 6))

report = markouts(fills, MidPath(tape), [1_000])
g = report.overall
print(
    f"capture {g.capture[1000]:+.2f} bps, drift {g.drift[1000]:+.2f} bps, markout {g.markout[1000]:+.2f} bps"
)
a = adverse_selection(report, 1_000)
print(
    a.reading,
    f"drift t {a.drift_t:+.1f}, lost share {a.lost_share:.0%}, net after fee {a.net_edge_bps:+.2f} bps",
)
```

```output
capture +1.00 bps, drift -1.33 bps, markout -0.33 bps
adverse drift t -3.2, lost share 133%, net after fee -0.83 bps
```

The maker bought at the bid six times and captured 1 bp each time, but the mid then fell by 1.33
bps on average: the drift gave back more than the whole capture (a lost share above 100%) and
the markout is negative before the 0.5 bp fee. The fills were synthetic and chosen to show the
effect; on real data the sample is noisy and the t-statistic matters.

## Fees against spread

Edge per fill = capture + drift - fee, in the same units. On Hyperliquid's published schedule a
base-tier perpetual maker pays 1.5 bps, and a maker with more than 0.5% of the platform's maker
volume receives a rebate of 0.1 bp (https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees.md,
read for the research notes; venues change fees, so check the page before relying on a number):

```python
from vietquant.hft.fees import hyperliquid_fees

for share in (None, "0.006"):
    tier = hyperliquid_fees(0, maker_volume_share=share)
    print(f"maker {tier.maker_bps} bps, taker {tier.taker_bps} bps")
```

```output
maker 1.500 bps, taker 4.500 bps
maker -0.100 bps, taker 4.500 bps
```

At a 1.5 bp fee the half-spread must cover the fee and the adverse drift before there is any
edge; with the rebate the same fill is worth 1.6 bps more. That is why the fee tier belongs in the
quote model, not in an afterthought.

## Pitfalls

- A markout needs a mid path at the fill time and at the horizon; fills near the end of the
  tape are dropped. Use the exchange clock, not your own.
- The reservation price shift grows with `sigma^2 * tau`: a stale `sigma` skews wrongly.
- A "toxic" fill is not a bad fill by itself; compare drift with the capture and the fee.

## Reading

- Avellaneda and Stoikov: https://math.nyu.edu/inmemoriam/avellaneda//HighFrequencyTrading.pdf
- Gueant, Lehalle and Fernandez-Tapia: https://arxiv.org/abs/1105.3115
- Cartea, Jaimungal and Penalva, *Algorithmic and High-Frequency Trading*: https://www.cambridge.org/9781107091146
- Jeff Yan, Mar 21, Mar 10 and Jun 30 2023 threads: https://threadreaderapp.com/thread/1637986806749872128.html

Do the exercises: `vietquant learn exercise market_making`.
