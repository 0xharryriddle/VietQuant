---
description: "Cross-venue market making in the tick simulator: reference feeds of other venues, a maker that quotes Hyperliquid at Binance's price, the ref_lead signal, and in-sample and out-of-sample results on recorded data."
---

# Cross-venue market making

One venue often moves before another. A market maker on the slower venue can then take its fair value from the faster
one and move its quotes before the slow book catches up, so fewer of its fills are the stale quotes that informed
takers pick off. This page covers the pieces VietQuant has for testing that idea, and what they show on Hyperliquid
quoted from Binance USD-M.

| Piece | What it does |
|---|---|
| `HftBacktest(refs={name: (asset, events)})` | Replays books of other venues or instruments next to the traded tape, on the local clock. The strategy reads `bt.ref(name)`; nothing about a reference reaches the matching engine. |
| `vietquant.hft.reference` | `RefFeed`, `load_ref_jsonl` (quotes of a recording, keeping only those that change a price), `clip`, and `synthetic_lead_lag` (a seeded traded tape plus a reference that leads it by a known lag). |
| `vietquant.hft.events.with_feed_latency` | Re-stamps a recording's local clock as `exch_ts + latency`, for "what if the machine were next to the venue". |
| `CrossVenueMaker` (`"cross_maker"`) | Quotes the traded book around `ref_mid * exp(basis)`, the reference price moved onto the traded venue by a slow average of the price difference, with an inventory skew. |
| `ref_lead` in `vietquant hft study --ref` | How far the reference moved over the last window beyond the traded book, judged out of sample like the [order-flow signals](crypto-alpha.md). |
| `examples/hft/cross_venue_grid.py` | Runs the maker and a reference-blind control over half spreads, queue models and latency scenarios, chosen on one half of a recording and judged on the other. |

Everything here is a simulation. It never sends an order; [live crypto](live-crypto.md) covers that side.

## Reference feeds

A reference feed is an ordinary [hft tape](hft.md#event-format-and-the-two-clocks) of market-by-price events. The engine
merges the reference tapes into one local-clock timeline and replays it as a fifth source next to the exchange feed,
the local feed and the two message queues. At a tied nanosecond the traded book's local event goes first. A
reference event changes `bt.ref(name)` (a `Depth`) at its `local_ts` and appends prints to `bt.ref_trades[name]`;
`wait_next_feed()` wakes on it. Reference feeds need the Python loop, and `native=True` with `refs` is refused.

```python
from vietquant.hft import HftBacktest
from vietquant.hft.reference import synthetic_lead_lag

asset, tape, ref = synthetic_lead_lag(seed=3, duration_s=60, lag_ms=200)
bt = HftBacktest(tape, asset, refs={"binance": ref})
bt.elapse(30_000_000_000)  # 30 s of the local clock
print(bt.ref("binance").mid_price, bt.depth.mid_price)
```

```text
49983.85 49984.5
```

A recording becomes a reference with `load_ref_jsonl(path, asset, instrument=...)`. In a recorder directory only the
`quote__<VENUE>_<SYMBOL>` files are read, and by default only the quotes that change the bid or the ask price
(`prices_only`). On a 40-minute Binance BTCUSDT recording that keeps 39 015 of 2 056 544 quotes, which makes a
reference of several hours fit in memory. `kinds=("quote", "book_delta", "book")` and `prices_only=False` keep
more.

## The maker

`CrossVenueMaker` wakes on every feed event of either book, on every order response, and after `timer_ns` (100 ms)
of silence. Each time it:

1. updates `basis`, an exponentially weighted mean of `log(mid / ref_mid)` with half-life `basis_halflife_ns` (30 s),
   so a persistent price difference between the venues is absorbed and a fast move of the reference is not;
2. sets `fair = ref_mid * exp(basis) * (1 - skew_bps * 1e-4 * position / max_position)`;
3. quotes `qty_lots` at `fair * (1 - half_spread_bps * 1e-4)` rounded down and `fair * (1 + half_spread_bps * 1e-4)`
   rounded up, post-only and never through the traded touch, and replaces a live quote once its target moves by
   `requote_ticks` (1).

It does not quote during `warmup_ns` (10 s) after both books first have prices, stops quoting a side at
`max_position`, and pulls both quotes while the reference mid has not changed for `max_ref_age_ns` (5 s). That last
rule matters on real data: a gap in the reference feed would otherwise leave quotes priced on an old fair value.
After a run, `requotes` and `stale_pulls` count the replacements and the wake-ups spent with quotes pulled.

On a seeded tape whose reference leads by 200 ms, and on the same tape with no lead (600 s, 5 ms order latency,
risk-averse queue, no maker fee):

```python
from decimal import Decimal

from vietquant.hft import ConstantLatency, FeeModel, HftBacktest
from vietquant.hft.reference import synthetic_lead_lag
from vietquant.hft.strategies import CrossVenueMaker, MarketMaker

for lag_ms in (200, 0):
    asset, tape, ref = synthetic_lead_lag(seed=3, duration_s=600, lag_ms=lag_ms)
    for name, strategy in (
        ("cross_maker", CrossVenueMaker(ref="ref", half_spread_bps=1.0, qty_lots=100, max_position=500)),
        ("market_maker", MarketMaker(half_spread_ticks=5, qty_lots=100, max_position=500,
                                     skew_ticks_per_lot=0.02)),
    ):
        bt = HftBacktest(
            tape, asset,
            latency=ConstantLatency(entry_ns=5_000_000, response_ns=5_000_000),
            queue="risk_averse", exchange="partial",
            fees=FeeModel(maker_bps=Decimal(0), taker_bps=Decimal("4.5")),
            refs={"ref": ref},
        )
        strategy(bt)
        s = bt.finish().stats
        print(f"lag {lag_ms:>3} ms  {name:<13} fills {s['num_fills']:>4}  "
              f"traded {float(s['traded_value']):>10,.0f}  pnl {float(s['pnl']):>+8.2f}")
```

```text
lag 200 ms  cross_maker   fills  223  traded  1,113,771  pnl  +124.65
lag 200 ms  market_maker  fills   52  traded    259,750  pnl    -6.20
lag   0 ms  cross_maker   fills    0  traded          0  pnl    +0.00
lag   0 ms  market_maker  fills   10  traded     49,948  pnl    +0.80
```

With a lead, the maker that reads the reference earns and the one that ignores it loses on the same tape. Without a
lead it does not trade at this half spread. The synthetic tape is a test bed with a planted answer: informed takers
sweep the traded book whenever the latent price is more than 0.5 bps beyond it, and nothing else moves. It says the
code finds a lead that is there, not that one exists in a market.

The same run from a config (`vietquant hft run examples/hft/cross_maker_lead_lag.json`) uses the data source
`lead_lag`, which brings its reference as `"ref"`. A recording takes a `refs` section:

```json
{
  "data": {"source": "jsonl", "path": "rec/hl", "instrument": "HYPERLIQUID:BTC", "local_latency_ns": 5000000},
  "asset": {"tick_size": "1", "lot_size": "0.00001"},
  "refs": {
    "binance": {"path": "rec/bn", "instrument": "BINANCE_USDM:BTCUSDT", "tick_size": "0.1",
                "lot_size": "0.001", "local_latency_ns": 5000000}
  },
  "latency": {"model": "constant", "entry_ns": 5000000, "response_ns": 5000000},
  "queue": "risk_averse",
  "exchange": "partial",
  "fees": {"venue": "hyperliquid", "volume": "0"},
  "strategy": {"name": "cross_maker", "ref": "binance", "half_spread_bps": 2,
               "qty_lots": 2106, "max_position": 10530}
}
```

A reference event after the traded tape's last local stamp cannot matter and is cut. `local_latency_ns` is optional
on both sides.

## The `ref_lead` signal

`vietquant hft study --ref DIR --ref-instrument VENUE:SYMBOL --ref-tick-size T` adds `ref_lead`:
`1e4 * (log(R_t / R_{t-w}) - log(M_t / M_{t-w}))`, the reference mid's move over the window `w` (`--window-ms`, 1 s)
minus the traded mid's. It is judged like the other [signals](crypto-alpha.md#evaluation), with the same folds,
embargo, Bonferroni threshold and look-ahead audit (which now cuts the reference too). On the seeded tape:

```bash
vietquant hft study --synthetic lead_lag --seed 1 --duration-s 600 --signal ref_lead,ofi,trade_imbalance \
    --horizons 100ms,1s,5s
```

```text
tape synthetic(lead_lag, seed=1, lag=200 ms): 108605 events, 6000 samples every 100 ms over 599.9 s
folds 6, embargo horizon, taker fee 0 bps (none given (0 bps)), legs 1, trade top 20% of |signal|
signal            horizon      n folds      IC       t        p    hit hit_net  net_bps
---------------------------------------------------------------------------------------
ref_lead            100ms   5978     6   0.480   57.84   0.0000   0.88    0.73    0.19*
ofi                 100ms   5978     6  -0.020   -1.23   0.8641   0.49    0.38   -0.11 
trade_imbalance     100ms   5978     6   0.206   35.13   0.0000   0.68    0.50    0.01*
ref_lead           1000ms   5870     6   0.298   22.41   0.0000   0.73    0.68    0.44*
ofi                1000ms   5870     6  -0.065   -1.46   0.8980   0.45    0.41   -0.21 
trade_imbalance    1000ms   5870     6   0.035    1.05   0.1705   0.53    0.49   -0.01 
ref_lead           5000ms   5390     6   0.163   14.06   0.0000   0.61    0.59    0.42*
ofi                5000ms   5390     6  -0.110   -2.70   0.9786   0.44    0.42   -0.29 
trade_imbalance    5000ms   5390     6  -0.064   -1.75   0.9298   0.48    0.45   -0.13 
* passes p < 0.05 / 9 = 0.005556
decay ref_lead        100ms:+0.480  1000ms:+0.298  5000ms:+0.163
decay ofi             100ms:-0.020  1000ms:-0.065  5000ms:-0.110
decay trade_imbalance 100ms:+0.206  1000ms:+0.035  5000ms:-0.064
look-ahead audit: pass
```

With `--lag-ms 0`, `ref_lead` still has an IC of +0.109 at 100 ms (p = 0.0002): the reference quotes on a tick of
0.1 and the traded book on a tick of 1, so the finer grid shows where the coarser book will tick next even without a
lead. On real venues the tick sizes differ too, so part of a measured lead can be this.

## Clocks

A recording made on one machine stamps both venues with that machine's receive time. The reference can then look
early only because its feed is shorter, or late because of it. Two ways to look at the same recording:

* as recorded: the local clocks the machine saw, with an order latency you choose;
* re-stamped: `with_feed_latency` (or `local_latency_ns`) puts each event `latency` after its exchange stamp, e.g.
  5 ms for a machine next to the traded venue.

Re-stamping compares the two venues' **exchange** clocks. That assumes they agree, which the recording cannot check,
and the result is a scenario, not a measurement: the feed and order latencies of a machine near a venue are not
measured here.

## Results on Hyperliquid quoted from Binance

Six hours of public data, recorded keyless on 2026-12-08 from 10:19 to 16:19 UTC with `vietquant feed record` on
a laptop in Vietnam: Hyperliquid BTC and ETH (L2 book, trades, best bid/offer, funding) and Binance USD-M BTCUSDT and
ETHUSDT (the same channels). The Hyperliquid tapes have 2 206 017 (BTC) and 1 585 167 (ETH) events; the Binance quote
files have 20 830 329 and 15 616 516 quotes, of which the references keep the ones that change a price. A system clock
correction during the run moved receive stamps back by up to 143 ms in one second; the adapters now stamp with a clock
that never goes backwards (see the changelog), and the files of this run were repaired the same way (each stamp held
at the previous one) before they were read.

### Does Binance lead?

`vietquant hft study` on the whole six hours (215 992 samples, six folds, Hyperliquid's base taker fee of 4.5 bps):

```bash
vietquant hft study rec/hl --instrument HYPERLIQUID:BTC --tick-size 1 --lot-size 0.00001 \
    --ref rec/bn --ref-instrument BINANCE_USDM:BTCUSDT --ref-tick-size 0.1 --ref-lot-size 0.001 \
    --venue hyperliquid --horizons 100ms,1s,5s,30s
```

Rank IC out of sample, Hyperliquid BTC:

| Signal | 100 ms | 1 s | 5 s | 30 s |
|---|---|---|---|---|
| `ref_lead` | 0.177 | 0.443 | 0.255 | 0.101 |
| `queue_imbalance` | 0.357 | 0.468 | 0.264 | 0.116 |
| `ofi` | 0.269 | 0.334 | 0.174 | 0.077 |

Hyperliquid ETH:

| Signal | 100 ms | 1 s | 5 s | 30 s |
|---|---|---|---|---|
| `ref_lead` | 0.180 | 0.444 | 0.263 | 0.111 |
| `queue_imbalance` | 0.311 | 0.441 | 0.286 | 0.135 |
| `ofi` | 0.244 | 0.318 | 0.177 | 0.070 |

Every `ref_lead` cell passes the Bonferroni threshold over 32 tests (fold *t* from 15.0 to 56.1), and the look-ahead
audit passes. Taking liquidity on the signal still loses: the best net return per trade of `ref_lead` is -3.10 bps
(BTC, 30 s), because the moves are a fraction of the 4.5 bps taker fee. The lead is a reason to *quote*
differently, not to take.

### Quoting Hyperliquid at Binance's price

`examples/hft/cross_venue_grid.py` ran each tape twice. The first three hours chose, for each latency scenario, the
half spread (0.5, 1, 2 or 3 bps) with the best net result under the risk-averse queue; the last three hours judged
that choice. Quotes are about 1 000 USD (2 108 lots of BTC, 6 927 of ETH), at most five quotes of inventory,
`skew_bps` equal to the half spread, Hyperliquid funding charged from the recording, and the maker fee of
Hyperliquid's base tier (1.5 bps, from `vietquant.hft.fees`) taken from every fill. `t` is the mean over the standard
error of the net result of 18 ten-minute blocks.

```bash
python examples/hft/cross_venue_grid.py --traded rec/hl --instrument HYPERLIQUID:BTC --tick 1 --lot 0.00001 \
    --ref rec/bn --ref-instrument BINANCE_USDM:BTCUSDT --ref-tick 0.1 --ref-lot 0.001 --split first --out first.json
python examples/hft/cross_venue_grid.py ... --split second --select-from first.json
```

Out of sample (last three hours), the settings chosen in the first three ("recorded" uses a 200 ms order latency):

| Setting chosen in the first half | Fills | Orders/s | Turnover (USD) | Gross | Net | *t* |
|---|---|---|---|---|---|---|
| BTC, recorded, 3 bps | 283 | 32.6 | 190 827 | 67.41 | 38.78 | 1.7 |
| BTC, near (ref. 5 ms), 2 bps | 2 007 | 31.5 | 1 116 780 | 260.76 | 93.24 | 2.9 |
| BTC, near (ref. 50 ms), 2 bps | 1 827 | 31.8 | 1 039 272 | 239.59 | 83.70 | 2.6 |
| ETH, recorded, 2 bps | 178 | 8.6 | 125 312 | 50.08 | 31.28 | 1.1 |
| ETH, near (ref. 5 ms), 1 bps | 2 122 | 7.9 | 1 007 560 | 184.60 | 33.46 | 1.2 |
| ETH, near (ref. 50 ms), 1 bps | 2 049 | 8.0 | 951 371 | 177.92 | 35.21 | 1.3 |

Gross and net are in USD over the three hours; net is after the 1.5 bps maker fee. At the best maker rebate of
Hyperliquid's table (-0.3 bps) the same rows would net 73.13, 294.26, 270.77, 53.84, 214.82 and 206.46.

All six chosen settings made money after the base-tier maker fee in the half they had not seen. Only the two "near"
BTC rows have a block *t* above 2.5; the ETH rows are positive but within noise. "Recorded" is what the laptop saw, with
a 200 ms order latency that was assumed, not measured. Its receive stamp minus the exchange stamp has a median of
210 ms for Hyperliquid BTC quotes and -24 ms for Binance BTCUSDT quotes: the negative median shows the laptop clock's
offset is in both numbers, so they are not feed delays.

The control is the same tape quoted by `MarketMaker`, which ignores Binance. On the "near, reference 5 ms" rows, out of
sample, the queue model changes the size of the result but not its sign:

| Instrument | Queue model | Cross-venue net | Its *t* | Reference-blind net | Its *t* |
|---|---|---|---|---|---|
| BTC, 2 bps | risk-averse | 93.24 | 2.9 | -319.56 | -4.3 |
| BTC, 2 bps | probabilistic, power 2 | 95.22 | 2.9 | -331.36 | -4.4 |
| BTC, 2 bps | front of the queue | 220.27 | 3.3 | -326.75 | -4.4 |
| ETH, 1 bps | risk-averse | 33.46 | 1.2 | -648.17 | -5.2 |
| ETH, 1 bps | probabilistic, power 2 | 35.83 | 1.2 | -642.35 | -5.1 |
| ETH, 1 bps | front of the queue | 58.57 | 1.4 | -652.36 | -5.4 |

Across the whole grid (both halves, both instruments, three scenarios, three queue models, four half spreads) the
reference-blind maker lost before fees in all 144 runs and the cross-venue maker made money before fees in all 144.
Fees decide the rest: at a 0.5 bps half spread the cross-venue maker is gross positive but net negative everywhere.

### Order rate

Hyperliquid's API page ([*Rate limits and user limits*](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/rate-limits-and-user-limits), read on 2026-12-08) allows, per IP address, 1 200 REST weight
per minute (an unbatched order or cancel weighs 1) and 2 000 websocket messages per minute. Per address, it allows one
request per USDC traded since the address was created, plus a buffer of 10 000, with cancels counted separately and
more generously. At 31.5 new orders a second, each with a cancel, the BTC rows above send about 3 800 messages a
minute, which is over both IP limits.

With `--requote-ticks 3` (a quote is replaced only when its target moves 3 ticks), chosen and judged the same way,
BTC sends 5.6 to 5.7 orders a second on the chosen settings in the last three hours and still clears the fee: 32.84 net (*t* 1.4) for the
recorded scenario at 3 bps, 68.50 (*t* 2.6) for "near, reference 5 ms" at 2 bps and 52.56 (*t* 2.4) for "near,
reference 50 ms" at 2 bps. That is about 670 messages a minute with the cancels, and one order for every 3 to 15 USD traded,
inside the one-request-per-USDC rule. ETH at 8 orders a second is within the IP limits as it is.

### What these numbers are and are not

* One day, six hours, two instruments, one market state. The second half was busier than the first (BTC: 1 288 197
  events against 917 820), which helps a maker that is paid for being filled.
* The traded venue's queue is a model, and the three models bracket it; only real fills say where a quote sits.
* "Near" re-stamps both feeds from their exchange clocks, which assumes Hyperliquid's and Binance's clocks agree and
  that a machine near Hyperliquid would receive Binance 5 or 50 ms after Binance stamps it. Neither was measured.
* Other makers who also read Binance are in the recorded book only as the depth they showed; a quote that would have
  changed their behaviour is not simulated.
* Nothing here was sent to a venue. The next step is the testnet ([live crypto](live-crypto.md)): real order
  latency, real fills and the [divergence report](hft-calibration.md#divergence).

## Diagnostics

With `VIETQUANT_DIAG=1` the engine counts `ref_events` next to `events`, and `vietquant.hft.alpha` times the study as
before ([diagnostics](diagnostics.md)).

## Limits

* One traded instrument per run. The reference is read-only: hedging on the reference venue, or quoting both, is not
  simulated.
* The reference feed carries only prices by default; `ref_lead` and the maker use mids, not sizes.
* With `requote_ticks=1` the maker replaces a quote on every tick of its target, which on BTC is over Hyperliquid's
  per-IP limits (see [order rate](#order-rate)); raise `requote_ticks` and check the venue's limits before reading a
  result as tradable.
* Queue position on the traded venue is a model (see [queue models](hft.md#queue-models)); the results above bracket
  it, and only real fills can pick one.
* Simulation results are not live execution.
