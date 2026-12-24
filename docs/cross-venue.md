---
description: "Cross-venue market making: reference feeds of other venues in the tick simulator, a maker that quotes Hyperliquid at Binance's price, the ref_lead signal, in-sample and out-of-sample results on recorded data, and a four-hour paper session on live feeds checked by an audit and a replay."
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
| `cross_venue_maker` (event runtime) | The same maker as a [runtime strategy](live.md#built-in-strategies), for paper, testnet and live nodes on real feeds. |
| `examples/live/paper_cross_venue.py`, `verify_paper_session.py` | Run a paper session with the venues' own rules, then audit its recording, replay it in backtest mode and run the tick simulator on it. |
| `vietquant.optimal.mm_kit.MakerKit` and its options on both makers | An alpha term on the fair value, a `quote_models` slot (`fixed`, `avellaneda_stoikov`, `glft`), measured adverse selection, cancel-on-lead and an in-flight fence, all off by default. See [the HFT kit](hft-kit.md), which also has the out-of-sample comparison with v2. |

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
Optional [regime controls](#regime-controls) (a volatility-scaled spread, a one-sided pull in a run, a breaker on
fast moves, a fill-markout guard, a cap that counts working orders) are all off by default.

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

markout of tape trades (taker view): 12423 executions, 8 unmatched
mean markout in bps of the execution price, by horizon
  group                   n     100ms    1000ms    5000ms
  side:buy             6279     +0.16     +0.49     +0.48
  side:sell            6136     +0.16     +0.48     +0.50
  liquidity:taker     12415     +0.16     +0.48     +0.49
  size:size1of2        1174     -0.10     -0.11     -0.15
  size:size2of2       11241     +0.19     +0.54     +0.56
  capture (all)       12415     -0.20     -0.20     -0.20
  drift (all)         12415     +0.36     +0.68     +0.68

verdict: supported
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
ETHUSDT (the same channels). The Hyperliquid tapes have 2 060 113 (BTC) and 1 545 316 (ETH) events; the Binance quote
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
that choice. In the rerun of 2026-12-24 this rule was applied again to the new first-half results, so a chosen half
spread can differ from the one first published. Quotes are about 1 000 USD (2 108 lots of BTC, 6 927 of ETH), at
most five quotes of inventory, `skew_bps` equal to the half spread, Hyperliquid funding charged from the recording,
and the maker fee of Hyperliquid's base tier (1.5 bps, from `vietquant.hft.fees`) taken from every fill. `t` is the
mean over the standard error of the net result of 18 ten-minute blocks.

```bash
python examples/hft/cross_venue_grid.py --traded rec/hl --instrument HYPERLIQUID:BTC --tick 1 --lot 0.00001 \
    --ref rec/bn --ref-instrument BINANCE_USDM:BTCUSDT --ref-tick 0.1 --ref-lot 0.001 --split first --out first.json
python examples/hft/cross_venue_grid.py ... --split second --select-from first.json
```

Out of sample (last three hours), the settings chosen in the first three ("recorded" uses a 200 ms order latency):

| Setting chosen in the first half | Fills | Orders/s | Turnover (USD) | Gross | Net | *t* |
|---|---|---|---|---|---|---|
| BTC, recorded, 3 bps | 236 | 32.7 | 184 186 | 57.25 | 29.63 | 1.2 |
| BTC, near (ref. 5 ms), 2 bps | 1 580 | 31.4 | 1 073 870 | 250.64 | 89.56 | 2.8 |
| BTC, near (ref. 50 ms), 2 bps | 1 429 | 31.7 | 970 815 | 229.83 | 84.21 | 3.1 |
| ETH, recorded, 3 bps | 63 | 9.2 | 55 112 | 32.89 | 24.62 | 1.6 |
| ETH, near (ref. 5 ms), 1 bps | 1 673 | 7.9 | 920 881 | 178.20 | 40.07 | 1.5 |
| ETH, near (ref. 50 ms), 1 bps | 1 601 | 8.0 | 857 062 | 162.88 | 34.32 | 1.3 |

Gross and net are in USD over the three hours; net is after the 1.5 bps maker fee. At the best maker rebate of
Hyperliquid's table (-0.3 bps) the same rows would net 62.78, 282.86, 258.95, 34.54, 205.83 and 188.59.

All six chosen settings made money after the base-tier maker fee in the half they had not seen. Only the two "near"
BTC rows have a block *t* above 2.5; the ETH rows are positive but within noise. "Recorded" is what the laptop saw, with
a 200 ms order latency that was assumed, not measured. Its receive stamp minus the exchange stamp has a median of
210 ms for Hyperliquid BTC quotes and -24 ms for Binance BTCUSDT quotes: the negative median shows the laptop clock's
offset is in both numbers, so they are not feed delays.

The control is the same tape quoted by `MarketMaker`, which ignores Binance. On the "near, reference 5 ms" rows, out of
sample, the queue model changes the size of the result but not its sign:

| Instrument | Queue model | Cross-venue net | Its *t* | Reference-blind net | Its *t* |
|---|---|---|---|---|---|
| BTC, 2 bps | risk-averse | 89.56 | 2.8 | -312.48 | -4.5 |
| BTC, 2 bps | probabilistic, power 2 | 89.52 | 2.8 | -312.69 | -4.5 |
| BTC, 2 bps | front of the queue | 207.86 | 3.2 | -334.71 | -4.4 |
| ETH, 1 bps | risk-averse | 40.07 | 1.5 | -633.84 | -5.2 |
| ETH, 1 bps | probabilistic, power 2 | 39.98 | 1.5 | -646.89 | -5.2 |
| ETH, 1 bps | front of the queue | 60.00 | 1.5 | -649.83 | -5.3 |

Across the whole grid (both halves, both instruments, three scenarios, three queue models, four half spreads) the
reference-blind maker lost before fees in 142 of 144 runs and the cross-venue maker made money before fees in all 144.
Fees decide the rest: at a 0.5 bps half spread the cross-venue maker is gross positive but net negative in 35 of 36
runs.

### Order rate

Hyperliquid's API page ([*Rate limits and user limits*](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/rate-limits-and-user-limits), read on 2026-12-08) allows, per IP address, 1 200 REST weight
per minute (an unbatched order or cancel weighs 1) and 2 000 websocket messages per minute. Per address, it allows one
request per USDC traded since the address was created, plus a buffer of 10 000, with cancels counted separately and
more generously. At 31 to 33 new orders a second, each with a cancel, the BTC rows above send about 3 800 messages a
minute, which is over both IP limits.

With `--requote-ticks 3` (a quote is replaced only when its target moves 3 ticks), chosen and judged the same way,
BTC sends 5.6 to 5.9 orders a second on the chosen settings in the last three hours and still clears the fee: 26.51 net (*t* 1.2) for the
recorded scenario at 3 bps, 67.22 (*t* 2.6) for "near, reference 5 ms" at 3 bps and 48.89 (*t* 2.2) for "near,
reference 50 ms" at 2 bps. That is about 700 messages a minute with the cancels, and one order for every 3 to 13 USD traded,
inside the one-request-per-USDC rule. ETH at 8 to 9 orders a second is within the IP limits as it is.

### What these numbers are and are not

* One day, six hours, two instruments, one market state. The second half was busier than the first (BTC: 1 189 533
  events against 870 580), which helps a maker that is paid for being filled.
* The traded venue's queue is a model, and the three models bracket it; only real fills say where a quote sits.
* "Near" re-stamps both feeds from their exchange clocks, which assumes Hyperliquid's and Binance's clocks agree and
  that a machine near Hyperliquid would receive Binance 5 or 50 ms after Binance stamps it. Neither was measured.
* Other makers who also read Binance are in the recorded book only as the depth they showed; a quote that would have
  changed their behaviour is not simulated.
* Nothing here was sent to a venue. [Paper trading on live feeds](#paper-trading-on-live-feeds) runs the same rules
  on the next day's live data with simulated fills; the step after that is the testnet ([live
  crypto](live-crypto.md)): real order latency, real fills and the [divergence report](hft-calibration.md#divergence).

## Paper trading on live feeds

`cross_venue_maker` is the maker above written as an event-runtime strategy: the same basis average, fair value,
skew, post-only quotes, `requote_ticks` threshold and pull on a quiet reference, with prices in `Decimal` and the
node's clock instead of integer ticks and the simulator's. In a `paper` node it reads live feeds and its orders go
to the simulated venue with the queue and latency models of the tick simulator; nothing leaves the process. After a
rejection a side waits `retry_s` (1 s) before it quotes again, and every minute the strategy logs its position,
equity and counters, so a recording keeps a P&L trail.

A JSON node config names a market profile, not a venue's rules, so `examples/live/paper_cross_venue.py` reads each
instrument's tick ladder, lot and fees from the public API (Hyperliquid tier 0: maker 1.5 bps, taker 4.5 bps) and
builds the node with them:

```bash
python examples/live/paper_cross_venue.py examples/live/paper_cross_venue_maker.json \
    --duration 14400 --record-dir runs/paper1 --out runs/paper1/summary.json
python examples/live/verify_paper_session.py examples/live/paper_cross_venue_maker.json \
    --recording runs/paper1 --out runs/paper1/verify.json
```

The config reads Hyperliquid BTC and ETH at block rate (best bid and offer, the `l2` book and trades; the
four-hour session below ran before this change, with the `l2Book` channel alone, a snapshot every ~12 s, see
[regime controls](#regime-controls)) and quotes them from Binance USD-M BTCUSDT and ETHUSDT quotes at
a 2 bps half spread, `requote_ticks` 3, about 1 000 USD a side (0.021 BTC, 0.7 ETH) and at most five quotes of
inventory, with the risk-averse queue, 100 ms of order latency each way, a risk limit of 30 orders a second and
`record.kinds: "all"`.

### A four-hour session

This session, its replays and the runtime replays under [out of sample](#out-of-sample) ran the paper venue
before 2026-12-15. That venue matched orders on the local arrival clock and counted the queue in whole coins, and
both favour fills on Hyperliquid's lagging feed. [Round 3](#round-3-the-exchange-clock-venue) measures how much.

Run from a laptop in Vietnam from 04:03 to 08:03 UTC on 2026-12-09, the day after the recordings above, with the
settings chosen there:

| | BTC | ETH | Total |
|---|---:|---:|---:|
| Maker fills | 444 | 195 | 639 |
| Turnover (USD) | 445 781 | 192 718 | 638 500 |
| Realized P&L before fees | 27.87 | −53.95 | −26.08 |
| Maker fees | 66.87 | 28.91 | 95.77 |
| Orders a second | 1.24 | 0.34 | at most 30 in any second |

Equity went from 20 000 to 19 878.83 USD: **−121.17 USD, −1.9 bps of turnover**. The P&L trail shows where. After
three hours the maker was 31 USD ahead before fees and 13 USD behind after them. In the next quarter hour BTC rose
1.1% (mid 47 627 to 48 141); the maker was filled 188 times, about as often on each side (BTC 70 buys and 75
sells), and lost 86 USD before fees. The last 45 minutes won back 6.64 USD after fees. The average markout of a fill against the later Hyperliquid mid was
+0.22 bps after 1 s (*t* 0.3) and −0.31 bps after 60 s (*t* −0.4): the fills earned none of the 2 bps half spread
they were quoted at, and the fee is 1.5 bps.

So on this session the strategy lost money in paper, where the six hours of recordings above showed a small
positive net result out of sample. One session of four hours is no more a verdict than six hours of recording
was; what it does show is how much one fast move can take from a maker whose edge is a fraction of a basis point
per fill.

Two behaviours to know before reading more into it:

* The reference counts as stale when its *mid has not changed* for 5 s, as in the tick simulator. On this quiet
  day Binance BTCUSDT's touch stood still for more than 5 s in 83 stretches totalling 642 s of the first 2 313 s
  (28%), and the maker pulled its quotes then. A rule on feed silence instead (no reference event for 5 s) would
  quote more; the [regime controls](#regime-controls) section tests it.
* Inventory can briefly pass `max_position`: the strategy checks its filled position, and a fill that lands while a
  replacement is in flight adds to it. BTC peaked at 0.126 against a strategy limit of 0.105; the risk engine's
  0.147 held. Over the session it refused 65 orders for the position limit and 23 for the order rate, and the
  venue refused 23 post-only quotes that would have crossed after the book moved during their 100 ms.
  `count_resting` (see [regime controls](#regime-controls)) closes this gap: on the six-hour recording the paper
  settings reach 0.109 BTC against the 0.105 limit, and 3.5 bps with `count_resting` stays at 0.063.

### What the verification checked

`verify_paper_session.py` checks the session three ways.

| | Paper session | Replay in backtest mode | Tick simulator |
|---|---:|---:|---:|
| Orders | 22 734 | 22 730 | 27 672 |
| Fills | 639 | 654 | 581 |
| Fees (USD) | 95.77 | 98.02 | 74.02 |
| Net P&L (USD, marked to the last mid) | −121.52 | −117.86 | −117.05 |
| Audit violations | 0 | 0 | not audited |

The **audit** (`vietquant.runtime.audit`, see [replay and recording](live.md#replay-and-recording)) went through
68 117 order events and 639 fills of the paper recording with no violation: every fill belongs to an acknowledged
order, none came after a cancel, none passed its limit, all were maker fills charged exactly the fee schedule,
every one had a trade or touch at its price within 0.25 s before its venue stamp, positions always equalled the sum
of fills and stayed inside the risk limit, no second saw more than 30 orders reach the venue, no order went out
with the reference unchanged for more than 5 s, and the final cash equals the starting cash plus realized P&L minus
fees.

The **replay** feeds the 14.85 million recorded market events through the same config in `backtest` mode, where the
clock is the events' own stamps instead of the wall clock. It sent 4 fewer orders, made 15 more fills and ended
3.66 USD better; the difference is the paper session's processing time (a decision made a millisecond later sees
a different book). Its own recording passes the same audit.

The **tick simulator** (`CrossVenueMaker` in `HftBacktest`, integer ticks, the risk-averse queue, the same latency)
lands within 4.5 USD of the paper result in total, with fewer BTC fills (383 against 444) and fees lower by a
quarter, so the paper session and the research engine agree on the sign and the size of the result. Both replay columns
are of that day. Today's code (guard off) gives 595 fills and −124.31 USD in the runtime replay, and 27 324 orders, 537
fills (354 BTC), 67.87 USD of fees and −117.34 USD in the tick simulator.

The audit also found a fault, fixed in the same change: the paper venue stamped a report that its clock delivered
late with the scheduled time, so 623 of 68 117 order events were recorded up to 97 ms behind events already
written, and replay refused the files as unsorted. Reports now carry the time the runtime heard them.

## Regime controls

The four-hour paper session above lost in one place. An autopsy of the session and of the six-hour recording (5-minute
blocks labelled by their realised volatility, efficiency ratio and number of reversals of the Hyperliquid mid)
found:

* **Trending blocks lose, chaotic blocks do not.** Blocks with an efficiency ratio of at least 0.30 and a net move of
  at least 15 bps lost in the paper session (−179 USD over 18 asset-blocks) and in the recording replay (−37 USD over
  28); blocks with high volatility, low efficiency and many reversals ("chaotic": whipsaw) made money in both. The
  maker is a market maker with a 0.4 bps net margin; what hurts it is a one-way run while its inventory is at the cap.
  One 5-minute block of the session (07:03 to 07:08 UTC, BTC and ETH both +1.5%) held −126 of its −121 USD.
* **The paper config fed the maker a Hyperliquid book that updates every ~12 s.** It subscribed to `book` (the
  `l2Book` channel, a push every few seconds when quiet) and no `quotes`, so the touch and the basis were seconds old.
  Replaying the six-hour recording with its Hyperliquid book thinned to that cadence turned +34 into −33 USD. The
  example config now reads Hyperliquid at block rate: `"channels": ["book", "quotes", "trades"]` with
  `"options": {"book_source": "l2"}`. The maker takes its touch from the best bid and offer when it has one
  (`_touch` prefers the `QuoteTick`), so this needs no code change. The session above and the tapes called
  `paper1` below ran with the old feed; their Hyperliquid book is a 12 s snapshot tape, so they are the stale-feed
  case, not a test of the new config.

### The controls

Every control is off by default except `max_feed_lag_s`, which is on at 2 s, and with all of them off the maker is the
one described above (the replay of the paper session in backtest mode gave −117.86 USD, as before the change, with
`max_feed_lag_s: 0`, the setting it ran with). They are implemented in both engines,
`CrossVenueMaker` in `vietquant.hft.strategies` and `cross_venue_maker` in `vietquant.runtime.cross_venue`, with the
same state machine in floats and nanoseconds, and `tests/test_regime_maker.py` feeds both the same synthetic tape (a
calm start, a run up, a 15 bps spike, a run down, a chop) and asserts that they send the same orders at the same
instants for the default, the volatility, the trend and the breaker settings. On other tapes the two can still part
with the controls on, because they do not wake at the same events: the tick maker also wakes on a trade print of its
own book, on an order acknowledgement and on a cancel that lost the race to a fill, which the runtime maker does not
hear, so a control sampled at every wake-up (the breaker range, the markout score) can take one sample more or fewer.
`tests/test_hft_engine_parity.py` lines those wake-ups up and then asserts equal fills for the plain maker and the
regime, breaker and markout settings over a grid of seeds and latencies. The runtime parameters, in seconds,
are listed in `TUNABLE` and can be changed from the [bot](bot.md) with `/set`; the tick simulator's fields have the
same names with `_ns` for `_s`.

| Parameter | Default | Rule |
|---|---|---|
| `vol_k` | 0 | The half spread is `max(half_spread_bps, vol_k * sigma)`, with `sigma` (bps) the root of the exponentially weighted sum of squared reference-mid moves over `vol_window_s` (5 s): the realised volatility of the last few seconds. |
| `trend_pull_bps`, `trend_halflife_s` | 0, 10 | `drift` is `log(ref_mid)` minus its exponential average with that half-life, in bps. The ask is pulled while `drift` is above `trend_pull_bps`, the bid while it is below minus that: the side a continuing move would run over is not quoted. |
| `breaker_bps`, `breaker_window_s`, `breaker_pause_s` | 0, 1, 5 | When the high-to-low range of the reference mid over `breaker_window_s` (sampled at every wake-up) exceeds `breaker_bps`, both quotes are pulled until `breaker_pause_s` after the last wake-up that saw it. |
| `tox_bps`, `tox_horizon_s`, `tox_fills`, `tox_pause_s` | 0, 2, 4, 30 | Each own fill is scored `tox_horizon_s` later as `side * (fair / fill price - 1)` in bps. When the mean of the last `tox_fills` scores is below `-tox_bps`, both quotes are pulled for `tox_pause_s`. |
| `count_resting` | off | A quote is sent only if the position plus every working order of its side (including a replaced one whose cancel is still in flight) plus the new quote stays within `max_position`. It trades quoting time for a hard cap. |
| `stale_on_silence` | off | The reference is stale when none of its best prices or sizes changed for `max_ref_age_s`, not when its mid alone stood still. Needs a reference that delivers every quote. |
| `max_feed_lag_s` | 2.0 (0 turns it off) | Both quotes are pulled at every wake-up (market event or timer) if the traded touch or the reference is older than this many seconds. Age is `now - ts_event` of the latest quote or book event of each instrument, with `now` the node clock, so it counts a feed that arrives late, time an event spent in the node's queue, and a feed that has gone silent. The tick simulator measures the same on its local clock (`max_feed_lag_ns`, same default). Pulls are counted as `lag_pulls` in the status line, apart from `stale_pulls`. Tunable. |

Counters: `breaker_trips`, `tox_trips`, `paused` (wake-ups spent paused) and `trend_pulls`; the runtime's status log
line carries them. A session with `stale_on_silence` on will show `reference_age` violations in the
[session audit](live.md#replay-and-recording) by design, because the audit still judges staleness by the mid.

### How they were chosen, and on which data

* **Round 1, tuned on the 2026-12-08 recording only** (six hours, `rec3fix`; `HftBacktest`, risk-averse queue, 100 ms of
  order latency each way, 1.5 bps maker fee, quotes of the paper config, `requote_ticks` 3): 40 configurations, each
  on BTC and ETH, a half spread grid (2, 2.5, 3, 3.5, 4, 5 bps) and each control at two to four levels, alone and
  on top of the best spread. The half spread was the only lever that mattered. The best result was 3.5 bps with
  `skew_bps` 3.5: +79.24 USD against +27.56 for the paper settings, positive in both halves and on both instruments.
  No control, on top of 3.5 bps, raised the net result; a breaker at 12 bps and a `skew_bps` of 5 raised its *t* a
  little (2.45 and 2.31 against 2.24). The settings frozen after round 1: **3.5 bps, skew 3.5, `requote_ticks` 3,
  every control off** ("F1").
* **Round 2, after F1 had been run on the paper session's tape.** F1 did not hold up there (next section), so a second
  round used the recording and the paper-session tape together as development data, 29 more configurations
  (trend, breaker, volatility, basis half-life, a few combinations and two settings suggested by the autopsy), and
  picked the one whose worse tape was best: a pull at 6 bps on top of F1 ("v2": `trend_pull_bps` 6,
  `trend_halflife_s` 10). That choice rests on one event, the 07:03 jump, and is a hypothesis; the clean test of it
  is the recording below. In all, **69 configurations were run on the 2026-12-08 recording and 43 on the paper tape**
  (a configuration is one setting on both instruments). Run again today, the same rule would pick the 6 bps pull with
  a 10 bps breaker (worse tape +10.5 USD against +2.4 for v2); nothing was chosen again.
* **Tests, unchanged:** the paper-session tape (`paper1`, 2026-12-09, 4 h) and a fresh three-hour recording started at
  07:11 UTC on 2026-12-10 (`rec4`) that nothing was tuned on. Same queue and latency as the paper venue.

The tables of this section and of
[Results on Hyperliquid quoted from Binance](#results-on-hyperliquid-quoted-from-binance) are a rerun of 2026-12-24
with the replay as it is now (a print and the book change of its exchange block in the right order, each print counted
once) and the feed-age guard off, as on those days. In this section nothing was chosen again: F1 and v2 are the
settings frozen then. The largest change of a net here is 26.4 USD (F1 with the 8 bps breaker in sample,
+58.39 → +32.00).

In sample (2026-12-08 recording, six hours, USD):

| Config | Fills BTC / ETH | Turnover (USD) | Gross | Fees | Net BTC | Net ETH | **Net total** | Max inventory BTC / ETH | Max drawdown BTC / ETH | *t* (10 min, both) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| paper settings: 2 bps | 561 / 235 | 685,735 | 130.42 | 102.86 | 52.19 | -24.63 | **27.56** | 0.109 / 3.43 | 23.5 / 35.6 | 0.54 |
| 2.5 bps | 376 / 104 | 391,813 | 115.10 | 58.77 | 47.62 | 8.71 | **56.33** | 0.126 / 3.19 | 17.4 / 21.1 | 1.59 |
| paper settings at 3 bps | 248 / 71 | 266,016 | 101.54 | 39.90 | 30.28 | 31.36 | **61.64** | 0.093 / 3.12 | 16.9 / 20.7 | 2.04 |
| F1: 3.5 bps | 183 / 46 | 174,732 | 105.45 | 26.21 | 49.77 | 29.47 | **79.24** | 0.093 / 3.50 | 19.0 / 18.8 | 2.24 |
| 4 bps | 124 / 37 | 122,899 | 74.94 | 18.43 | 41.90 | 14.60 | **56.51** | 0.084 / 3.50 | 21.0 / 25.1 | 1.48 |
| 5 bps | 59 / 18 | 66,343 | 55.86 | 9.95 | 35.30 | 10.61 | **45.91** | 0.063 / 3.50 | 16.3 / 24.5 | 1.70 |
| F1 + breaker 8 bps | 117 / 26 | 116,965 | 49.54 | 17.54 | 17.87 | 14.13 | **32.00** | 0.065 / 1.40 | 20.7 / 19.6 | 1.08 |
| F1 + breaker 12 bps | 159 / 30 | 151,005 | 101.59 | 22.65 | 54.86 | 24.08 | **78.94** | 0.075 / 1.42 | 12.5 / 18.2 | 2.45 |
| F1 + vol_k 0.3 | 166 / 37 | 163,290 | 101.71 | 24.49 | 48.41 | 28.81 | **77.22** | 0.075 / 2.10 | 12.9 / 19.6 | 2.20 |
| F1 + vol_k 1 | 102 / 19 | 86,271 | 48.54 | 12.94 | 27.28 | 8.32 | **35.60** | 0.066 / 1.40 | 11.5 / 19.6 | 1.13 |
| **v2**: F1 + trend pull 6 bps | 66 / 16 | 76,210 | 38.02 | 11.43 | 17.37 | 9.22 | **26.59** | 0.085 / 1.40 | 16.0 / 17.6 | 0.99 |
| F1 + markout guard 1 bps | 178 / 46 | 172,770 | 86.91 | 25.92 | 34.46 | 26.53 | **60.99** | 0.093 / 3.50 | 22.1 / 18.8 | 1.77 |
| F1 + count_resting | 160 / 40 | 154,441 | 90.73 | 23.17 | 40.97 | 26.59 | **67.56** | 0.063 / 3.50 | 13.7 / 23.1 | 1.78 |
| F1 + breaker 12 + count_resting | 145 / 25 | 134,619 | 76.66 | 20.19 | 37.47 | 19.00 | **56.47** | 0.063 / 2.10 | 15.0 / 19.6 | 1.45 |

Rows without a prefix are the paper settings at that half spread, `skew_bps` equal to it; the others are on top of F1.

The paper settings made +27.56 there but with 796 fills for a gross margin of 1.9 bps of turnover and a 1.5 bps fee;
at 3.5 bps the gross margin is 6.0 bps. Each control cuts fills, and with 183 and 46 fills a side the differences
between them are within noise; only the half spread is a clear effect.

### Out of sample

Same queue (risk-averse), same latency (100 ms each way), 1.5 bps maker fee, BTC 0.021 and ETH 0.7 a side with at most
five quotes. "Net" is marked to the last mid after fees; *t* is the mean over the standard error of the net result of
10-minute blocks (both instruments added). Rows without a prefix are the paper settings at that half spread with
`skew_bps` equal to it. **v2** is the setting chosen in round 2; F1 is the setting frozen after round 1.

**Paper session tape (`paper1`, 4 h, 2026-12-09, stale 12 s Hyperliquid book; development data for round 2):**

| Config | Fills BTC / ETH | Turnover (USD) | Gross | Fees | Net BTC | Net ETH | **Net total** | Max inventory BTC / ETH | Max drawdown BTC / ETH | *t* (10 min, both) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| paper settings: 2 bps | 354 / 183 | 452,482 | -49.47 | 67.87 | -50.14 | -67.21 | **-117.34** | 0.105 / 3.50 | 73.8 / 80.9 | -0.91 |
| paper settings at 3 bps | 174 / 80 | 201,849 | -85.67 | 30.28 | -58.60 | -57.34 | **-115.95** | 0.113 / 3.50 | 83.1 / 74.4 | -0.98 |
| F1: 3.5 bps | 111 / 66 | 145,171 | -101.10 | 21.78 | -64.99 | -57.89 | **-122.88** | 0.105 / 4.20 | 80.3 / 80.3 | -1.03 |
| **v2**: F1 + trend pull 6 bps | 78 / 40 | 106,223 | 18.35 | 15.93 | -7.97 | 10.39 | **2.42** | 0.105 / 3.50 | 25.1 / 8.5 | -0.06 |
| F1 + breaker 8 bps | 86 / 53 | 125,476 | -18.09 | 18.82 | -10.73 | -26.19 | **-36.92** | 0.105 / 3.50 | 26.5 / 42.1 | -0.97 |
| F1 + breaker 12 bps | 107 / 61 | 141,156 | -84.20 | 21.17 | -55.07 | -50.31 | **-105.38** | 0.105 / 3.50 | 70.4 / 67.7 | -1.05 |
| F1 + vol_k 1 | 85 / 52 | 113,063 | -40.98 | 16.96 | -17.13 | -40.81 | **-57.94** | 0.105 / 3.50 | 33.5 / 56.0 | -1.01 |
| F1 + markout guard 1 bps | 107 / 66 | 145,171 | -101.00 | 21.78 | -64.89 | -57.89 | **-122.77** | 0.105 / 4.20 | 80.2 / 80.3 | -1.03 |
| F1 + count_resting | 104 / 60 | 141,226 | -88.08 | 21.18 | -58.05 | -51.22 | **-109.26** | 0.105 / 3.50 | 79.2 / 70.6 | -1.04 |
| F1 + breaker 12 + count_resting | 100 / 61 | 139,202 | -72.86 | 20.88 | -45.39 | -48.35 | **-93.74** | 0.105 / 3.50 | 66.6 / 67.7 | -1.03 |

**`rec4` (3 h from 07:11 UTC on 2026-12-10, never used to choose anything; Hyperliquid book snapshots every ~12 s plus the
best bid and offer at block rate):**

| Config | Fills BTC / ETH | Turnover (USD) | Gross | Fees | Net BTC | Net ETH | **Net total** | Max inventory BTC / ETH | Max drawdown BTC / ETH | *t* (10 min, both) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| paper settings: 2 bps | 211 / 113 | 235,179 | -22.50 | 35.28 | -40.09 | -17.69 | **-57.78** | 0.115 / 3.09 | 50.5 / 23.4 | -1.67 |
| paper settings at 3 bps | 107 / 29 | 102,730 | -8.26 | 15.41 | -13.32 | -10.35 | **-23.67** | 0.101 / 2.10 | 25.3 / 19.2 | -1.00 |
| F1: 3.5 bps | 95 / 22 | 77,244 | -14.24 | 11.59 | -8.71 | -17.12 | **-25.83** | 0.101 / 2.10 | 25.7 / 19.9 | -1.38 |
| **v2**: F1 + trend pull 6 bps | 56 / 11 | 51,076 | 7.16 | 7.66 | 14.40 | -14.90 | **-0.50** | 0.066 / 2.10 | 12.5 / 19.4 | -0.20 |
| F1 + breaker 8 bps | 69 / 12 | 58,597 | -17.41 | 8.79 | -4.04 | -22.16 | **-26.20** | 0.105 / 2.10 | 18.9 / 24.9 | -1.37 |
| F1 + breaker 12 bps | 99 / 17 | 61,502 | -24.06 | 9.23 | -13.52 | -19.76 | **-33.28** | 0.091 / 2.10 | 27.0 / 22.5 | -1.57 |
| F1 + vol_k 1 | 94 / 15 | 59,446 | -20.54 | 8.92 | -3.69 | -25.76 | **-29.46** | 0.091 / 2.10 | 20.4 / 28.5 | -1.25 |
| F1 + markout guard 1 bps | 74 / 21 | 67,568 | -3.14 | 10.14 | -0.22 | -13.06 | **-13.28** | 0.091 / 2.10 | 23.1 / 15.8 | -0.96 |
| F1 + count_resting | 93 / 25 | 71,218 | -13.18 | 10.68 | -6.67 | -17.19 | **-23.86** | 0.095 / 2.10 | 23.7 / 19.9 | -1.39 |
| F1 + breaker 12 + count_resting | 89 / 17 | 57,413 | -25.41 | 8.61 | -14.19 | -19.83 | **-34.02** | 0.089 / 2.10 | 27.4 / 22.6 | -1.76 |

Plainly:

* **F1 is not shown to beat the paper settings out of sample.** On the paper tape it is worse (−122.88 against
  −117.34 USD in the tick simulator; the runtime replay has it better, see below). On `rec4` it is better (−25.83
  against −57.78), mostly from BTC (−8.71 against −40.09; ETH −17.12 against −17.69), and it loses on both
  instruments. A wider spread alone does not stop a one-way run, and ETH makes
  so few fills (22 in three hours) that its result is noise. The example config's quoting parameters were therefore
  **not** changed. Only its Hyperliquid feed was.
* **v2 is not shown to make money either, but it loses least.** On the paper tape it makes +2.42 USD (development
  data, so not evidence; the runtime replay loses 14.43); on `rec4` it loses −0.50 against −57.78 for the paper
  settings (BTC +14.40, ETH −14.90; 67 fills, *t* −0.20). The pull cut the BTC drawdown from 50.5 to 12.5 USD and the
  largest BTC inventory from
  0.115 to 0.066. On `rec4` that is a smaller loss on a day when the paper settings lost 58 USD in three hours, not
  a profit.
* **The controls that fire often protect, and charge for it.** Net result in USD, both instruments (in sample is the
  six-hour recording, the one all of round 1 was tuned on):

  | | In sample | Paper tape | `rec4` |
  |---|---:|---:|---:|
  | paper settings: 2 bps | +27.56 | −117.34 | −57.78 |
  | F1: 3.5 bps | +79.24 | −122.88 | −25.83 |
  | F1 + breaker 8 bps | +32.00 | −36.92 | −26.20 |
  | F1 + `vol_k` 1 | +35.60 | −57.94 | −29.46 |
  | **v2**: F1 + trend pull 6 bps | +26.59 | +2.42 | −0.50 |

  The breaker at 8 bps, the volatility spread at `vol_k` 1 and the trend pull each lose less than the paper
  settings on both tapes and give up 44 to 53 USD of F1's in-sample result for it. The settings that hardly ever fire
  (breaker 12 bps, `vol_k` 0.3, a trend pull of 25 bps with a 10 s half-life) stay within 18 USD of F1 on every tape.
  The markout guard at 1 bps costs 18 USD in sample and gains 13 on `rec4`; a 15 bps pull with a 10 s half-life costs
  11 USD in sample and saves 71 on the paper tape. Trend pulls of 4 to 8 bps with a half-life of 10 s, and of 6 to
  10 bps with 20 or 30 s, did better than F1 on `rec4` (up to +30.87 for 6 bps and 30 s), but they were not chosen
  and v2 was, so that is not a result.
* `count_resting` is the control that does what it says on inventory: BTC never passes its 0.105 limit with it, against
  0.109 (recording), 0.126 (paper session) and 0.115 (`rec4`) for the paper settings. It cost 12 USD of the in-sample
  result and is not a protection against a run by itself.
* **A wider spread did not stop the loss, and the gross margin per USD traded shows why.** The paper settings earn
  1.9 / −1.1 / −1.0 bps gross (recording / paper tape / `rec4`) and 3.5 bps earns 6.0 / −7.0 / −1.8: fewer fills, and
  when the market runs they lose more each. The only tape where 3.5 bps clearly pays is the one it was tuned on.

By regime (5-minute blocks, both instruments, net USD; the labels are the ones of the autopsy: *trending* has
an efficiency ratio of at least 0.30 and a net move of at least 15 bps, *chaotic* a 10 s realised volatility of at
least 22 bps, at least 12 reversals and no trend, *quiet* a volatility below 12 bps):

| Tape | Config | quiet | sideways | trending | chaotic | Total |
|---|---|---:|---:|---:|---:|---:|
| rec3 | asset-blocks | 17 | 62 | 28 | 35 | 142 |
| rec3 | paper settings (2 bps) | +2.8 | +26.8 | -36.6 | +34.4 | **+27.4** |
| rec3 | F1 (3.5 bps) | +2.4 | +43.1 | +12.5 | +22.6 | **+80.7** |
| rec3 | v2 (F1 + trend pull 6 bps) | -0.6 | +15.8 | +9.6 | +2.5 | **+27.2** |
| paper1 | asset-blocks | 24 | 50 | 18 | 4 | 96 |
| paper1 | paper settings (2 bps) | -0.0 | +22.9 | -162.4 | +22.7 | **-116.9** |
| paper1 | F1 (3.5 bps) | -2.6 | +6.1 | -135.4 | +9.1 | **-122.8** |
| paper1 | v2 (F1 + trend pull 6 bps) | -1.3 | +6.2 | -6.9 | +4.4 | **+2.4** |
| rec4 | asset-blocks | 10 | 31 | 18 | 11 | 70 |
| rec4 | paper settings (2 bps) | -1.3 | -6.9 | -26.6 | -22.7 | **-57.5** |
| rec4 | F1 (3.5 bps) | -2.5 | -4.1 | -2.3 | -17.9 | **-26.8** |
| rec4 | v2 (F1 + trend pull 6 bps) | -0.3 | -9.6 | -0.7 | +8.3 | **-2.4** |

The ordering of the autopsy, trending loses and chaotic does not, holds on the recording and the paper tape but
not on `rec4`: there the paper settings lost in chaotic blocks (−22.7 USD over 11 asset-blocks) and in trending ones (−26.6
over 18). The pull's gain on `rec4` is in the chaotic and trending blocks (+8.3 and −0.7 against −17.9 and −2.3
for F1), at the price of the sideways ones (−9.6 against −4.1) where it quotes one side only. Whether a block is
chaotic or trending is known only after it is over, so these rows say where the money was lost, not what a
filter could have avoided.

**The runtime engine.** The same three settings were replayed through the event runtime (`cross_venue_maker` in a
backtest-mode node with the paper config's venue, risk limits and 100 ms latency; `verify_paper_session.py`) on the paper
tape's recording, rerun on 2026-12-24 with the feed-age guard off.

| Setting | Runtime replay: fills / net (USD) | Tick simulator: fills / net (USD) |
|---|---|---|
| paper settings: 2 bps | 595 / −124.31 | 537 / −117.34 |
| F1: 3.5 bps | 185 / −88.04 | 177 / −122.88 |
| v2: F1 + trend pull 6 bps | 142 / −14.43 | 118 / +2.42 |

The two engines agree on the size for the paper settings only. The runtime ranks F1 above them on this tape and the tick
simulator below, and v2's result differs in sign. The session audit passes for all three runs.

As of 2026-12-10, `rec4` could not be replayed through the
runtime venue: its Hyperliquid book is a snapshot every ~12 s next to block-rate best bid and offer, which the paper
venue sees as a crossed, inconsistent book (taker fills and 21 963 rejected post-only quotes for the paper settings),
so the `rec4` numbers are the tick simulator's, which cuts the book back to the best bid and offer at every quote.

### What this does not prove

* The only tape with a real trending loss is the paper session, a single 5-minute event on a 12 s book, and v2 was
  chosen on it. Treat v2 as a hypothesis whose clean test is `rec4`.
* v2's gain in trending blocks costs most of the profit of calmer ones (on the six-hour recording it makes +26.59 where
  F1 made +79.24 and the paper settings +27.56). It is insurance with a premium, not free edge. Its pull of 6 bps is
  about two standard deviations of a 10 s move of BTC, so it fires often.
* Efficiency is not persistent from one 5-minute block to the next (autocorrelation about 0 in both datasets), so a
  rule that waits for a block to be labelled trending is too late; the controls above act on the first seconds of a
  move.
* A fill-markout guard (`tox_*`) hardly ever tripped (5 times for BTC and twice for ETH in six hours at 3.5 bps) and a joint cap over BTC and ETH,
  a passive unwind at the touch and an IOC flatten leg were not built.
* `stale_on_silence`: on two hours of the recording with every Binance quote kept, BTC at 3.5 bps made 29 fills and
  +17.74 USD with the mid rule and 30 fills and +18.93 with the silence rule. ETH made 9 fills with either rule and +13.60 against +11.15.
  It is a small effect that was not tuned. (Measured with the simulator of 2026-12-10 and not rerun.)
* Everything here is a simulation or a paper session. The tick simulator's Hyperliquid queue is a model, and the
  paper venue stamps Hyperliquid events with their local arrival.

### Applying a setting from the chat

The settings below are in the bot's `tunable` list of `examples/bot/telegram.json`; for instance
`/set half_spread_bps 3.5`, `/set skew_bps 3.5` and `/set trend_pull_bps 6` on the `xv` session, and `/ab
trend_pull_bps 0 6` to alternate them in blocks. `/set count_resting 1` turns the hard cap on.

## A small account

Capital does not limit what the maker earns. Take the [Docker paper A/B](hft-kit.md#paper-ab-in-the-docker-bot)
of 2026-12-11 (3.04 hours) on a $20,000 account:

* v2 held $801 of exposure on average (4.0 % of the account) and $6,409 at most (32 %).
* It held no position 40 % of the time.

`quote_size`, `max_position` and the risk limits set the scale, so the same parameters on a bigger account make the
same dollars. What a session earns is about:

```text
P&L ≈ fills × size of a fill × (edge per fill − fee per fill) + P&L of the inventory between fills
```

In that run, v2 had:

* 7.6 fills an hour of about $970 each;
* an edge at the fill, against Hyperliquid's mid, of 0.93 bps on average (median 0.11), below the 1.5 bps maker fee.

So what it earned came after its fills: Hyperliquid's mid moved on in the direction of Binance's, with markouts of +4
to +6 bps measured on only 23 fills. A $1,000 account has three levers, and each has a cost:

* **Use more of the account.** A larger size relative to equity scales profits and losses alike. The paper venue does
  not model the market impact of larger orders.
* **Quote more coins that Binance leads.** That buys more fills from the same capital.
* **Earn more edge per fill.** No setting has a measured edge yet. The settings tried so far are in
  [edge per fill](#edge-per-fill).

### Does Binance lead SOL as it leads BTC and ETH?

`vietquant hft study` was run on the same 50.6 minutes for all three coins: 2026-12-11, 09:30 to 10:21 UTC,
recorded by the Docker bot (Hyperliquid book, quotes and trades; Binance USD-M quotes). It used six folds and
Hyperliquid's base taker fee of 4.5 bps:

```bash
vietquant hft study rec --instrument HYPERLIQUID:SOL --tick-size 0.001 --lot-size 0.01 \
    --ref rec --ref-instrument BINANCE_USDM:SOLUSDT --ref-tick-size 0.01 --ref-lot-size 0.01 \
    --venue hyperliquid --signal ref_lead,queue_imbalance,ofi --horizons 1s,5s,30s
```

Out-of-sample rank IC of `ref_lead`. The last column is the net, in bps, of taking the top 20 % of signals at the 1 s
horizon:

| Coin | 1 s | 5 s | 30 s | Taker net, 1 s |
|---|---|---|---|---|
| BTC | 0.395 | 0.268 | 0.130 | −3.94 |
| ETH | 0.440 | 0.261 | 0.113 | −4.04 |
| SOL | 0.378 | 0.194 | 0.083 | −3.61 |

What this shows:

* **Binance leads SOL too.** Every row passes the Bonferroni threshold (p < 0.05 / 9). At one second the lead is
  about as strong as BTC's; at five and thirty seconds it is weaker.
* **The lead only pays a maker.** Taking on it loses money for all three coins after the 4.5 bps fee, so it is worth
  something only to a maker, which is how the cross-venue maker uses it.
* **Tick sizes probably do not explain SOL's lead (inference).** For BTC, Binance quotes on a finer tick than
  Hyperliquid, and that alone shows some lead ([`ref_lead`](#the-ref_lead-signal)). SOLUSDT's tick of 0.01
  (about 1.75 bps at $57) is coarser than Hyperliquid's 0.001, so that effect should not explain SOL's IC.

This is 51 minutes of one day, timed by a receive clock in Vietnam.

### The small-account config

`examples/live/paper_small_account.json` runs v2 on BTC, ETH and SOL for $1,000:

* each quote is about $50, 5 % of equity, as v2's $1,000 quotes are of $20,000;
* each coin is capped near $250;
* the daily loss limit is $15.

Hyperliquid refuses orders worth less than $10; the adapter decodes its error,
`Order must have minimum value of $10.` The paper venue does not model that filter, so keep every quote above it.
The config is a candidate, not a result. The Docker bot runs it as session `k1`, next to `xv` (v2). Since 2026-12-15 it
also runs `v3` and `k3`, the same two sessions with a 4.5 bps half spread ([edge per fill](#edge-per-fill)).

### Edge per fill

This study asked two questions: which fills lose, and does any setting of the maker remove them? It used the
Docker bot's paper sessions `xv` ($20,000) and `k1` ($1,000) on these windows. Its replays ran on the paper venue's
old arrival clock. [Round 3](#round-3-the-exchange-clock-venue) repeats them on the exchange clock, and its numbers
replace the ones below.

* **Window A, for choosing:** 2026-12-11, 10:52 to 16:16 UTC.
* **Three test windows**, never used to choose:
  * 2026-12-11, 09:30 to 10:52 UTC;
  * 2026-12-15, 02:25 to 04:15 UTC;
  * 2026-12-15, 04:38 to 07:24 UTC.

The bot's event loop stalled twice inside window A (13:15 to 14:05 and 14:30 to 14:55 UTC) and once inside the
second test window (03:50 to 04:15 UTC), with feed delays of up to 22.6 s at p99. The paper fills and the replays
both include those stretches.

**Which fills lose.** Each paper fill got a set of features, computed from what the session had received 5 ms before
the fill. Each feature is signed so that a positive value favours the position the fill opened. Each fill was then
scored by its markout: Hyperliquid's mid 10 s later against the fill price, in bps.

Window A had 1,035 fills and the test windows 365. Here are the features that predicted the markout in both:

| Feature | Rank correlation with the 10 s markout, A / test | 10 s markout (bps) of the lowest and highest fifth, A | Same, test |
|---|---|---|---|
| Distance of the fill price from the maker's fair value | +0.21 / +0.34 | −1.4 / +3.8 | −1.6 / +6.1 |
| Binance's move over the last second | +0.25 / +0.26 | −1.0 / +4.9 | +0.4 / +6.4 |
| Hyperliquid's move over the last second | +0.21 / +0.23 | −1.9 / +3.5 | −1.2 / +6.5 |

The standard error of a correlation is 0.031 on A and 0.053 on the test windows. The hour of the day predicted on A
(+0.16) and not on the test windows (+0.01).

The average fill makes +0.88 bps after 10 s and +1.71 after 60 s on A. On the test windows it makes +1.74 and +3.42.
The maker fee is 1.5 bps. The fills that lose are the ones priced close to fair, and two settings put fills there:

* **`skew_bps` 3.5, equal to the half spread,** puts the quote that reduces the inventory on fair when the
  inventory is at its cap.
* **`requote_ticks` 3** lets a quote stay up to three ticks from its target before it is replaced. That is about
  0.65 bps on BTC (tick 1 at about $45,000) and 2.1 bps on ETH (tick 0.1 at about $1,400).

**Seven settings on window A.** Each setting was replayed through the event runtime: a backtest-mode node with the
paper venue's queue (risk-averse) and 100 ms latency, and each instrument's rules from `provider_rules`. As a
check, the replay of v2 gives 449 fills and −23.38 USD, against 366 fills and −32.87 USD for the paper session.

The rule was fixed before any test replay. Take the setting with the highest net result on A, if its paired *t*
against v2 is above 1. The *t* compares the two over 10-minute blocks, BTC and ETH added. Then run that setting and
v2 once on each test window.

The `xv` config, 5.4 hours, USD:

| Setting (v2 with one change) | Fills | Fees | Net BTC | Net ETH | **Net** | Paired *t* |
|---|---:|---:|---:|---:|---:|---:|
| v2 | 449 | 65.72 | −12.56 | −10.82 | **−23.38** | |
| `skew_bps` 1.75 | 445 | 64.96 | −3.82 | −8.52 | **−12.34** | 0.36 |
| `skew_bps` 0 | 351 | 51.16 | +45.32 | −94.13 | **−48.81** | −0.38 |
| `requote_ticks` 1 | 391 | 57.13 | −31.39 | +24.11 | **−7.28** | 0.99 |
| trend pull 2 bps, 1 s half-life (not 6 bps, 10 s) | 511 | 74.17 | −4.00 | −13.33 | **−17.33** | 0.31 |
| trend pull 3 bps, 1 s half-life | 535 | 78.06 | +10.15 | −22.98 | **−12.83** | 0.57 |
| **`half_spread_bps` 4.5** | 266 | 38.81 | +21.62 | +29.43 | **+51.05** | 2.93 |

The rule picked the 4.5 bps half spread (`skew_bps` stays 3.5). It made fewer fills, and its fills were worth more
after 60 s: +2.7 bps on BTC and +2.5 on ETH, against +1.4 and +1.6 for v2.

**The test.** Net in USD, with fills in brackets. The `k1` config adds SOL, and every quote is about $50.

| Window | Hours | `xv`: v2 | `xv`: 4.5 bps | *t* | `k1`: v2 | `k1`: 4.5 bps | *t* |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (chosen on) | 5.4 | −23.38 (449) | +51.05 (266) | 2.93 | −3.30 (886) | +1.45 (577) | 2.24 |
| 2026-12-11 09:30 | 1.35 | +3.02 (6) | −2.50 (1) | −1.41 | +0.09 (19) | +0.02 (4) | −0.11 |
| 2026-12-15 02:25 | 1.83 | +6.17 (61) | +16.98 (41) | 0.96 | +1.47 (111) | +1.41 (74) | −0.12 |
| 2026-12-15 04:38 | 2.76 | +21.28 (100) | +46.11 (63) | 1.23 | +2.93 (175) | +2.34 (103) | −0.33 |
| **All test windows** (37 blocks) | 5.9 | +30.47 | +60.59 | **1.28** | +4.49 | +3.77 | **−0.38** |

What this shows:

* **The 4.5 bps half spread is not established.** For `xv` it gained 0.81 USD per 10-minute block, *t* 1.28 (the
  always-valid p of `msprt_t` is 0.52). For `k1` it lost 0.02 USD per block, *t* −0.38. Its edge on A did not
  carry over clearly to data it was not chosen on.
* **It goes against round 1.** In [round 1](#how-they-were-chosen-and-on-which-data), 4 and 5 bps did worse than
  3.5 bps, so the best half spread changes from one tape to the next. The [paper A/B](#the-small-account-config) of `v3`
  against `xv` and of `k3` against `k1` started on 2026-12-15 at 08:33 UTC. Both arms of each pair trade the same
  feeds at the same time. That A/B is the test that can settle the question.
* **Requoting ETH on every tick failed its test.** `requote_ticks` 1 helped ETH on A and hurt BTC. Seen after the
  fact, that suggested requoting ETH on every tick (0.7 bps) and leaving BTC at three ticks (0.65 bps). This second
  hypothesis was written down before it ran anywhere, and it failed:
  * On A it made −9.45 USD (*t* 0.85).
  * On the test windows it lost 0.46 USD per block (*t* −1.65), and ETH did worse than with v2 in each window.
  * It sent 76 % more orders on A, and the account's limit of 30 orders a second (`max_orders_per_second`) then
    rejected BTC orders: 484 against 153. Instruments that share an order-rate limit are not independent.
* **A predictor of bad fills is not yet a quoting rule.** A fill's distance from fair follows from where the maker
  quoted. Binance's last second is known before the fill, and the rule that acts on it is the trend pull: at 2 and
  3 bps with a 1 s half-life it gave +6 and +11 USD over v2 on A (*t* 0.31 and 0.57).

These are 5.4 hours for choosing and 5.9 for testing, all replays of paper sessions. Results on paper are not results
on the venue.

### Round 3: the exchange-clock venue

The replays above ran the paper venue as it was before 2026-12-15. It had two faults, and both favour fills:

* **It matched orders on the local arrival clock.** Hyperliquid's feed reaches the Docker bot 0.2 to 0.3 s after its
  exchange stamps. So an order could fill against a print that happened at the exchange before the order could have
  got there.
* **It counted the queue in whole coins.** With 0.3 BTC ahead of an order, the queue rounded to nothing, and the
  order stood at the front.

The venue now matches on the [exchange clock](live.md#venues) and counts the queue in lots (`match_clock` and
`queue_unit` in the venue config). Round 3 repeats the study on it. The design was written down before any replay:
the same windows, the same base configs, the same seven settings on A, the same rule and the same tests.

* `clock_offset_ns` is 120 ms. The host clock measured 0.14 s behind `time.apple.com` and the container clock 0.019 s
  ahead of the host.
* Order latency is 200 ms out and 300 ms back. **This is assumed, not measured:** no order has been sent to the venue
  yet.
* Reports still in flight when the data ends are delivered.
* **The feed-age guard was off.** These replays ran with `max_feed_lag_s: 0`, which was the default at the time (it is
  now 2.0, see [the controls](#the-controls)). To reproduce them, set `"max_feed_lag_s": 0` in every maker's `params`; with
  the default, a maker pulls its quotes whenever the Hyperliquid touch or the Binance reference is more than 2 s old, so
  the fill counts below will differ.
* **They predate the same-block rule.** The venue now matches a print before the book change of its exchange block
  ([queue models](live.md#queue-latency-and-liquidity-models-ticks)); the tables below come from the venue before
  that change. Rerun on the venue of 2026-12-15 with the guard off, v2 on A makes 419 fills for −37.78 USD (412 and −41.29
  below) and the 4.5 bps half spread 244 fills for −10.96 USD (252 and −13.25), so the conclusions stand. The venue has
  changed since how it matches a block with several prints; this window was not rerun again. With the
  guard at its 2 s default, v2 on A makes 206 fills for −40.72 USD: the Binance reference reached the bot more than
  2 s after its exchange stamp for 5.9 % of the window (up to 26 s; the Hyperliquid feeds never did), and the guard
  pulled the quotes then.

**Seven settings on window A** (`xv`, 5.4 hours, USD):

| Setting (v2 with one change) | Fills | Fees | Net BTC | Net ETH | **Net** | Paired *t* |
|---|---:|---:|---:|---:|---:|---:|
| v2 | 412 | 44.30 | −18.00 | −23.29 | **−41.29** | |
| `skew_bps` 1.75 | 377 | 39.55 | +4.88 | −34.47 | **−29.59** | 0.54 |
| `skew_bps` 0 | 308 | 34.01 | −6.97 | −97.08 | **−104.05** | −0.95 |
| `requote_ticks` 1 | 296 | 31.53 | −2.59 | −58.72 | **−61.31** | −1.21 |
| trend pull 2 bps, 1 s half-life | 460 | 45.87 | +5.83 | −43.61 | **−37.78** | 0.17 |
| trend pull 3 bps, 1 s half-life | 523 | 52.54 | +5.84 | −32.52 | **−26.68** | 1.03 |
| **`half_spread_bps` 4.5** | 252 | 26.75 | +15.25 | −28.50 | **−13.25** | 1.14 |

Every setting loses on A. The rule picks the 4.5 bps half spread again (*t* 1.14, above 1).

**The test.** Net in USD, with fills in brackets:

| Window | Hours | `xv`: v2 | `xv`: 4.5 bps | *t* | `k1`: v2 | `k1`: 4.5 bps | *t* |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (chosen on) | 5.4 | −41.29 (412) | −13.25 (252) | 1.14 | −6.53 (537) | −4.96 (332) | 0.68 |
| 2026-12-11 09:30 | 1.35 | +1.61 (12) | −0.59 (7) | −0.47 | +0.04 (12) | −0.46 (8) | −0.99 |
| 2026-12-15 02:25 | 1.83 | −9.29 (54) | −17.35 (34) | −1.09 | +0.41 (64) | −0.45 (47) | −1.30 |
| 2026-12-15 04:38 | 2.76 | −16.23 (85) | +7.99 (49) | 1.76 | −0.98 (131) | −0.72 (83) | 0.23 |
| **All test windows** (37 blocks) | 5.9 | −23.91 | −9.95 | **0.82** | −0.53 | −1.63 | **−0.82** |

What round 3 shows:

* **On a venue that does not favour fills, v2 loses.** It lost on every window but the smallest: −65.20 USD in 11.3
  hours for `xv`. Round 2 had it at −23.38 on A and +30.47 on the test windows. The arrival clock and the whole-coin
  queue made the difference.
* **The 4.5 bps half spread is not established.** On the test windows it gained 0.38 USD a block for `xv` (*t* 0.82,
  always-valid p 0.81) and lost 0.03 for `k1` (*t* −0.82, p 0.64).
* **Requoting ETH on every tick contradicts itself.** The round-2 hypothesis, run again:
  * on A it lost −76.72 USD (*t* −2.04 against v2);
  * on the test windows it gained 1.08 USD a block (*t* 2.10, p 0.45).

  It passes the declared test-window rule but loses heavily on A, so it is not established either.
* **Latency moves the result more than any setting.** This is a check of the assumption, not a choice. v2 on A:

  | Latency, out / back | Net USD | Fills |
  |---|---:|---:|
  | 100 ms / 100 ms | −62.16 | 404 |
  | 200 ms / 300 ms (assumed) | −41.29 | 412 |
  | 600 ms / 300 ms | −170.51 | 864 |

  At 600 ms out, quotes stay up long after the price has moved, and they are picked off twice as often. The Docker
  bot's paper sessions used 600 ms out and 300 ms back from 2026-12-15, so read their results in that light.

The maker has no measured edge. These are replays of paper sessions on an assumed latency. The test that decides is
real orders on the venue, starting with the testnet ([live crypto](live-crypto.md)), compared with this replay
([divergence report](hft-calibration.md#divergence)).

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
