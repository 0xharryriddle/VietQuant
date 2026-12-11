---
id: microstructure
title: Market microstructure: spread, micro-price and order-flow imbalance
summary: What the bid-ask spread pays for, how queue sizes move the fair price (weighted mid, micro-price), order-flow imbalance, and the Roll spread estimator.
exercises: weighted_mid, ofi_event, roll_spread_est
---
## What you will be able to do

- Say what the quoted spread, the mid and the effective spread are, and why the spread is not a free profit.
- Compute a size-weighted mid price and explain what the micro-price improves on.
- Compute the order-flow imbalance of a book update and say what it predicts.
- Estimate a spread from trade prices alone with Roll's formula.

## Where this sits

This is the first half of Stage 4 of the staged path. The library side is
`vietquant.optimal.microprice` (`weighted_mid`, `fit_microprice`), `vietquant.market.micro`
(`order_flow_imbalance`, `kyle_lambda`), `vietquant.features.microstructure` (`roll_spread`) and
the tick-level engine in `vietquant.hft`. Reading: Hasbrouck, *Empirical Market Microstructure*;
Bouchaud, Bonart, Donier and Gould, *Trades, Quotes and Prices* (links at the end).

## Spread and fair price

The **quoted spread** is best ask minus best bid; the **mid** is their average. A market order
pays about half the spread plus any impact; a resting order earns it only if it is filled and
the price does not move against it. The spread is therefore compensation for adverse selection,
inventory risk and fees, not a gift. On venues that pay maker rebates it can be very tight for
that reason: "The spread is only so tight because of maker rebates. [...] So the spread is
meaningless. All we know is that the fair price is within 2bps of the BBO" (Jeff Yan, Feb 28
2023, https://threadreaderapp.com/thread/1630593056612446208.html).

The mid ignores the queues. If the bid queue is large and the ask queue is small, the next
price move is more likely up. The **weighted mid** `I * ask + (1 - I) * bid`, with
`I = bid_size / (bid_size + ask_size)`, leans toward the thin side. Stoikov's **micro-price** is
the conditional expectation of the future mid given the imbalance `I` and the spread `S`; it is
a martingale by construction, and its adjustment is less than half a spread
(https://jamesstuchbery.com.au/assets/pdfs/OBI.pdf, the author's preprint). `fit_microprice`
estimates it from level-1 snapshots. The block uses a synthetic book where the quotes move up
with probability equal to the imbalance, so the fitted adjustment follows the imbalance by
construction; on real data the shape is an empirical question.

```python
import random

from vietquant.optimal.microprice import fit_microprice, weighted_mid

bid, ask = 25.00, 25.05
for qb, qa in ((500, 500), (900, 100), (100, 900)):
    print(
        f"bid size {qb:>3}, ask size {qa:>3}: mid {(bid + ask) / 2:.3f}, weighted mid {weighted_mid(bid, ask, qb, qa):.4f}"
    )

rng = random.Random(4)
tick, b, a = 0.05, 25.00, 25.05
rows = []
for _ in range(20000):
    qb, qa = rng.randrange(10, 1000), rng.randrange(10, 1000)
    rows.append((b, a, qb, qa))
    if rng.random() < 0.5:  # the quotes move; the imbalance tilts the direction
        step = tick if rng.random() < qb / (qb + qa) else -tick
        b, a = round(b + step, 2), round(a + step, 2)
model = fit_microprice(*zip(*rows), tick=tick, n_imbalance=5)
for bucket in range(5):
    print(f"imbalance bucket {bucket}: adjustment {model.adjustments[(bucket, 1)]:+.4f}")
```

```output
bid size 500, ask size 500: mid 25.025, weighted mid 25.0250
bid size 900, ask size 100: mid 25.025, weighted mid 25.0450
bid size 100, ask size 900: mid 25.025, weighted mid 25.0050
imbalance bucket 0: adjustment -0.0203
imbalance bucket 1: adjustment -0.0094
imbalance bucket 2: adjustment +0.0000
imbalance bucket 3: adjustment +0.0094
imbalance bucket 4: adjustment +0.0203
```

## Order-flow imbalance

Cont, Kukanov and Stoikov show that price changes are mainly driven by the **order-flow
imbalance** (OFI) at the best quotes, with a slope inversely proportional to market depth
(https://arxiv.org/abs/1011.6402; the study uses US equities). For each update of the best
quotes,

`e = 1[Pb' >= Pb] qb' - 1[Pb' <= Pb] qb - 1[Pa' <= Pa] qa' + 1[Pa' >= Pa] qa`

with primes for the new state: buy pressure adds to `e`, sell pressure subtracts. Summed over a
window it is the OFI, which `vietquant.hft.alpha` and `market.micro.order_flow_imbalance`
compute.

```python
from decimal import Decimal

from vietquant.market.book import BookLevel, BookSnapshot
from vietquant.market.micro import order_flow_imbalance


def snap(ts, bid, qb, ask, qa):
    level = lambda price, qty: (BookLevel(Decimal(price), Decimal(qty), 1),)
    return BookSnapshot(ts, level(bid, qb), level(ask, qa))


book = [
    snap(0, "100.0", 50, "100.1", 40),
    snap(1, "100.0", 80, "100.1", 40),  # 30 more lots join the bid
    snap(2, "100.1", 20, "100.2", 60),  # the bid steps up, the ask follows
    snap(3, "100.1", 20, "100.2", 25),  # 35 lots leave the ask
]
print(order_flow_imbalance(book))
```

```output
[0.0, 30.0, 60.0, 35.0]
```

Imbalance is also what a spoofer fakes: Yan notes that "trade messages are more informative than
book updates. Especially when book and trade messages align"
(https://threadreaderapp.com/thread/1640008280457248768.html, Mar 26 2023), so a fair price built on
book imbalance alone needs a guard. A study of 232,897 minimum-size maker orders on the Binance
Bitcoin perpetual reports a negative correlation between the chance of a fill and the return after
it (https://arxiv.org/abs/2502.18625). One mechanism it describes: "If the next price move is
against a maker order in the top-of-book queue, that order automatically fills, with probability
1", so the fills you get are biased toward the ones the market then moves through.

## The Roll spread

Roll (1984) estimates the effective spread from trades only: if prices bounce between bid and
ask, consecutive price changes are negatively correlated and the spread is
`2 * sqrt(-Cov(dp_t, dp_(t-1)))`. A non-negative covariance has no solution and gives 0.

```python
from vietquant.features.microstructure import roll_spread

rng = random.Random(6)
mid, prices = 50.0, []
for _ in range(400):
    mid += rng.choice([-0.1, 0.0, 0.0, 0.1])
    prices.append(round(mid + 0.05 * rng.choice([-1, 1]), 2))
est = roll_spread(prices, window=399)[-1]
print(f"half spread 0.05 means a spread of 0.10; Roll estimate {est:.3f}")
```

```output
half spread 0.05 means a spread of 0.10; Roll estimate 0.107
```

## Pitfalls

- The weighted mid can move the wrong way after a trade; the micro-price fixes that with the
  chain of future states, not with a bigger multiplier.
- `fit_microprice` looks at the whole sample: fit on past data and apply it to later data.
- OFI predicts best at short horizons and in the stocks studied; test it on your venue.

## Reading

- Stoikov, the micro-price (preprint mirror): https://jamesstuchbery.com.au/assets/pdfs/OBI.pdf
- Cont, Kukanov and Stoikov, the price impact of order book events: https://arxiv.org/abs/1011.6402
- Albers, Cucuringu, Howison and Shestopaloff, the market maker's dilemma: https://arxiv.org/abs/2502.18625
- Hasbrouck, *Empirical Market Microstructure* (contents): https://library.wolfram.com/infocenter/Books/7146
- Bouchaud, Bonart, Donier and Gould, *Trades, Quotes and Prices*: https://www.cambridge.org/9781107156050

Do the exercises: `vietquant learn exercise microstructure`.
