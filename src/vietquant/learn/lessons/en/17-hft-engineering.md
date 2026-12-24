---
id: hft_engineering
title: Production HFT engineering: latency, units and what to get right first
summary: Jeff Yan's engineering principles - start in Python, measure latency with matching-engine timestamps, keep units straight, and separate strict problems from loose ones.
exercises: feed_latency_quantile, queue_backlog, notional_ticks_lots, concept_strict_loose, concept_timestamp
---
## What you will be able to do

- Say what to measure first in a trading stack and which timestamp to use.
- Recognise when a strategy cannot keep up with its feed, and compute how far behind it falls.
- Keep prices, sizes and notionals in consistent units, and use integer ticks and lots.
- Split the problems of a market-making system into "strict" and "loose" and order the work.

## Where this sits

This is Stage 6 of the staged path. The principles are practitioner advice from Jeff Yan, who
founded the crypto market maker Chameleon Trading; the threads are public (mirrored on
threadreaderapp) and the quotes below are verbatim. They are one practitioner's view of crypto
markets in 2023, not rules for every venue. The library side is `vietquant.hft`
(`calibrate`, `latency`, `hotpath`), `vietquant.runtime` (event loop, reconciliation, kill switch)
and `docs/hot-path.md`.

## Start simple and measure

Yan's first system "began as a single file python script", and the production system is in
Rust (https://threadreaderapp.com/thread/1645071419724926976.html, Apr 9 2023). His advice:
"network latency dominates compute latency. Doesn't matter what language you're using, make sure
to measure latencies as early as possible"; "If I had started with rust or C++ from day 1, there
would've been no trading. Start where you're comfortable"; "Put the book building and strategy
on the same single-threaded code path"; and when you rewrite, "come into the rewrite with a
concrete spec of what the trading strategy will need". VietQuant follows that pattern: the
hot path in `vietquant.hft.hotpath` has a pure-Python reference and a Rust core that must give
identical intents on the same tape. (Yan also names PyPy as "the #1 trick" to make Python fast
enough for production; VietQuant does not document PyPy compatibility, so treat that as untested.)
Jane Street describes the same discipline in its Flex Model
post: the same feature code runs live and in historical mode
(https://blog.janestreet.com/flex-model-an-event-driven-feature-engineering-system/).

## Which timestamp, and what to plot

On latency measurement (https://threadreaderapp.com/thread/1649770610711580672.html, Apr 22
2023): "If multiple time fields exist, use the one corresponding to matching engine time. The
other fields are edge server times, which add more noise", then "plot the difference between
your clock and the matching engine clock at the time of receipt of each message". Spikes have
"two common causes: 1) the exchange is overloaded or 2) your strategy is having trouble keeping
up with incoming data". A difference of clocks is not only a delay: if your clock is behind the
exchange's, part of every sample is the offset, and some samples can be negative.

```python
import random

from vietquant.hft.calibrate import LatencyStats

rng = random.Random(21)
offset_ms = -12.0  # our clock runs 12 ms behind the exchange
true_delay = [8 + rng.expovariate(1 / 6) for _ in range(2000)]
true_delay += [rng.uniform(150, 400) for _ in range(20)]  # a spike
raw = [round((d + offset_ms) * 1e6) for d in true_delay]
stats = LatencyStats.from_samples(raw)
print(f"p50 {stats.q50 / 1e6:.1f} ms  p99 {stats.q99 / 1e6:.1f} ms  max {stats.max / 1e6:.0f} ms")
print(f"negative samples (clock skew): {stats.negative}")
```

```output
p50 0.2 ms  p99 33.3 ms  max 379 ms
negative samples (clock skew): 974
```

Use quantiles, not the mean: the spike drags the mean far above the typical message. A
`negative` count above zero is a sign of clock offset, so synchronise the clock before trusting
absolute numbers.

## When the strategy cannot keep up

If the feed delivers `rate` messages per second and the strategy needs `service` seconds per
message on one thread, the utilisation is `rho = rate * service`. For `rho > 1` nothing is
dropped but the backlog grows without bound. Starting from an empty queue, after `T` seconds
`rate * T` messages have arrived and `T / service` have been processed, so a message arriving at
`T` waits `(rho - 1) * T` before the strategy starts on it. The message being processed at `T`
arrived at `T / rho`: the data the strategy acts on is `T * (1 - 1 / rho)` old. Both grow with
`T`; say which one you mean. Yan's test is to plot your delay next to the message rate: "If the
blue line increases 1) accumulate for a bit instead of reverting and 2) line up with the red line
spikes then you know you're too slow. Simplify or parallelize." In his example the messages came in at
more than ten times the usual rate in volatile periods, and the action was to "get a lot more boxes
and split up the symbols".

```python
rate, service, t = 8_000, 150e-6, 10.0
rho = rate * service
print(f"utilisation {rho:.2f}")
print(f"wait of a message arriving at {t:.0f} s: {(rho - 1) * t * 1000:.0f} ms")
print(f"age of the message processed at {t:.0f} s: {t * (1 - 1 / rho) * 1000:.0f} ms")
```

```output
utilisation 1.20
wait of a message arriving at 10 s: 2000 ms
age of the message processed at 10 s: 1667 ms
```

## Units

Yan on units (https://threadreaderapp.com/thread/1652778366125129729.html, Apr 30 2023):
"Price(2000, USDT/BTC) * Size(2, BTC) = Notional(4000, USDT)", and "include the exchange as part
of the symbol too, so that you can't directly compare BTC on Binance with BTC on Coinbase". Adding
sizes of different assets is a dimension error, like adding metres to seconds. Two cheap
habits: keep money in `Decimal` (floats give `0.1 + 0.2 = 0.30000000000000004`), and keep prices
and sizes as integer ticks and lots, as the hot path does, so that arithmetic is exact and
identical across languages.

```python
from decimal import Decimal

from vietquant.hft.hotpath import ASK, BID, HotPathConfig, make_hotpath

print(0.1 + 0.2, Decimal("0.1") + Decimal("0.2"))
price, size = Decimal("2000"), Decimal("2")
print(f"{price} USDT/BTC x {size} BTC = {price * size} USDT")

config = HotPathConfig(
    half_spread=1_500_000,
    order_lots=2,
    max_inventory=20,
    min_requote_ns=1_000_000,
    max_orders_per_sec=10,
)
hp = make_hotpath(config, backend="python")
t = 1_000_000_000
print(hp.on_depth(t, BID, 9_999, 12))  # one side only: nothing to quote against
print(hp.on_depth(t, ASK, 10_001, 9))  # both sides placed, in integer ticks and lots
print(hp.on_fill(t + 3_000_000, BID, 1, 9_998, 2), "inventory", hp.inventory)
```

```output
0.30000000000000004 0.3
2000 USDT/BTC x 2 BTC = 4000 USDT
[]
[(1, 1, 1, 0, 9998, 2), (1, -1, 2, 0, 10002, 2)]
[(1, 1, 3, 0, 9998, 2)] inventory 2
```

## Strict and loose problems

From the practical market-making thread (https://threadreaderapp.com/thread/1674922352860094465.html,
Jun 30 2023): "in HFT there are 'strict' problems that you must get right and 'loose' problems
that you just want to 80/20 at the beginning. More problems than you think will fall into the
second bucket. Problems will migrate to the first bucket, but slower than you think." "When
getting started, only model, strategy, and latency should be part of the first problem class",
and the 80/20 treatment goes to "1) inventory management 2) sizing 3) hedging". His inventory
rule is deliberately crude: query your positions periodically, listen to the fill feed, and
"when your position changed, don't bother figuring out by how much. Instead, fade your top of
book orders and don't take until you re-query." The mega-thread index gives the attitude:
"The key here is to question your assumptions and measure, measure, measure"
(https://threadreaderapp.com/thread/1650868903114067968.html).

## Pitfalls

- A latency study on your laptop clock measures the clock as much as the network.
- Mean latency hides the spikes that cost money; report p50, p99 and the maximum.
- "Loose" is a starting point: problems migrate to strict as the strategy grows.
- Nothing in this lesson says a strategy makes money; it is about not losing to your own system.

Do the exercises: `vietquant learn exercise hft_engineering`.
