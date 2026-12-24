---
description: "Market-making fees and the spread: a post-only maker that joins the touch, replayed once at zero fees and re-priced under fee scenarios, the break-even maker fee, the fee-to-spread ratio, and an 8-minute Binance USD-M BTCUSDT measurement."
---

# Market-making fees and the spread

Two claims travel together: "spread capture makes money" and "an exchange fee is a rounding error". Both fail when the
fee is large next to the spread. `vietquant hft fees` measures that on a recording: it replays a market maker that
joins the best bid and best ask, once with no fees, and prices every fill under any number of fee schedules. This page
covers the pieces, one measurement on Binance USD-M BTCUSDT, and why the result differs from a post that ran the same
idea in hftbacktest.

Everything here is a replay of recorded data under a queue and latency model. It never sends an order, and none of it
is a live result.

## Why the question matters

* **Project EVE.** [Anthropic's write-up](https://www.anthropic.com/research/project-eve-claude-plays-mmorpgs) (6
  Nov 2026) has Claude models trade a replay of EVE Online's market. Most runs used spread capture. Buying an item and
  selling it again costs around 5.6% in fees there, and the profit margins were 8-13%. Anthropic's own caveat: "Spread
  capture works here because EVE Online's market is less efficient than a real exchange, and we wouldn't expect the
  strategy to carry over to one."
* **A hftbacktest replay on Binance.** A widely shared post replayed a plain touch maker on a 7.6-minute recording of
  Binance USD-M BTCUSDT: post-only 0.001 BTC at the best bid and ask, inventory cap +-0.005 BTC, a risk-averse queue,
  10 ms order latency, a requote every 100 ms. As the post reports it (not reproduced here): 463 fills, $21,955 of
  volume, gross -$2.17, net -$6.56 at a 0.02% maker fee and -$1.08 with a -0.005% rebate; the median spread was $0.10,
  one tick, so the maker fee was about 95 times the spread.

The two meet in one number: the fee per side divided by the spread. The rest of the page computes it on our own data.

## What VietQuant adds

| Piece | What it does |
|---|---|
| `TouchMaker` (`"touch_maker"`) | One post-only (GTX) order per side at the current best bid and best ask. `qty_lots`, `max_position` (lots; at the cap it stops quoting the side that would grow the position) and `interval_ns` (requote cadence). A side whose touch moved is cancelled and re-quoted; a side already at the touch keeps its queue place. It uses only the strategy API, so it runs on the Python engine and on the [native core](hft.md#optional-native-core); a test checks that both give the same study. |
| `vietquant.hft.feestudy.spread_stats(events, asset)` | Median, mean and 90th percentile of the spread in price, in ticks and in bps of the mid, weighted by time and per feed update that moved the touch; the share of time the spread was one tick; the duration covered. |
| `vietquant.hft.feestudy.fee_study(events, asset, strategy_spec, ...)` | Replays once at zero fees and re-prices every fill under each scenario `{name: (maker_bps, taker_bps)}` using the fill's own maker/taker flag. Per scenario: gross, fees, net, the fee-to-spread ratio and the break-even maker fee. Also fills, maker and taker fills, traded value, the final position and its mark. |
| `vietquant hft fees` | The same from the command line, with a narrow table, the spread, the break-even fee and a one-line verdict. |

The default scenarios are `binance_regular` (read from `vietquant.hft.fees`: 2 bps maker, 5 bps taker, the regular
USDT-quoted tier, table read 2026-12-08), `zero`, `rebate` (-0.5 bps maker, 5 bps taker) and `eve_half_round_trip`
(280 bps per side). The last one is our split of EVE's ~5.6% round trip into two equal halves; Anthropic did not print a
per-side fee. It is there to show scale, not to model Binance.

### When re-pricing is exact

Fills come from the book, the queue model and the order stream. None of them reads a fee, so a strategy whose decisions
do not depend on fees, cash or P&L trades the same orders at every fee level. For such a strategy the fees and net of the
re-priced run equal a real run with that fee, to the last digit; `tests/test_hft_feestudy.py` checks this for `TouchMaker`
and for a variant that also takes liquidity. A strategy that reads `bt.state.fee`, its cash or its equity to size or stop
quotes would trade differently under each schedule, and the re-priced numbers then answer a different question than a
real run per fee.

The **break-even maker fee** is the maker rate that makes net zero given the scenario's taker rate and the taker fills of
the run: `(gross - taker fees) / maker volume`. Negative means the strategy needs a rebate. The **fee-to-spread** ratio is
the maker fee per side in bps over the time-weighted median spread in bps of the mid. A round trip that buys at the bid and
sells at the ask earns at most one spread and pays two fees, so the fees alone exceed the whole spread once the ratio passes
0.5, before any adverse selection or inventory risk.

## The measurement

Recorded on 2026-12-10 from Binance USD-M BTCUSDT's public streams (no keys), with the recorder of this package:

```bash
vietquant feed record binance-usdm --symbols BTCUSDT --channels trades,book \
  --out $HOME/vq-ft/mmfees/rec1 --duration 490
```

It started at 04:14:25 UTC and the tape covers 489.2 s (8.15 minutes): 746,772 depth updates and 13,591 trades. The book
channel is Binance's `depth@100ms` diff stream, so the replayed touch changes in 100 ms steps (limits below). The local
clock of this recording runs 29.97 to 294.7 ms *behind* the exchange stamps (mean 204.9 ms): the recording machine's clock
was off, so the recorded local clock cannot serve as the feed clock. The command re-stamps it as exchange time plus 10 ms
with `--feed-latency-ms 10`, the "machine next to the venue" assumption of
[cross-venue.md](cross-venue.md#reference-feeds).

The post's setup, as flags (0.001 BTC per order, cap 5 lots = 0.005 BTC, 10 ms entry latency, requote every 100 ms,
risk-averse queue; Python engine, 5.8 s of wall time):

```bash
vietquant hft fees $HOME/vq-ft/mmfees/rec1 --instrument BINANCE_USDM:BTCUSDT \
  --tick-size 0.1 --lot-size 0.001 --qty-lots 1 --max-position 5 \
  --latency-ms 10 --interval-ms 100 --queue risk_averse --feed-latency-ms 10 \
  --json $HOME/vq-ft/mmfees/main.json
```

```text
tape jsonl:rec1: 489.2 s, 760332 events, BTCUSDT
strategy touch_maker, queue risk_averse, exchange no_partial, entry latency 10 ms, native no

scenario              maker   taker    gross      fees        net    fee/spr
binance_regular        2.00    5.00  -2.8689    5.4306    -8.2994     97.86x
zero                   0.00    0.00  -2.8689    0.0000    -2.8689      0.00x
rebate                -0.50    5.00  -2.8689   -1.3576    -1.5112    -24.46x
eve_half_round_trip  280.00  280.00  -2.8689  760.2771  -763.1459  13699.71x
(money in quote currency, rates in bps of notional, fee/spr = maker fee / median spread)

fills 555 (maker 555, taker 0), volume 27152.75, qty 0.555
final position -0.005 (mark -244.7848), max |position| 5 lots
spread time-weighted: median 0.1 = 1 ticks = 0.020 bps; mean 0.102086; p90 0.1; one tick 99.8%
spread per update: median 0.1 = 1 ticks = 0.020 bps; mean 0.294609; p90 0.3; one tick 68.1%
break-even maker fee: -1.057 bps (taker rate 5.00 bps of binance_regular on 0 taker fills)
verdict: gross P&L is -2.8689 before any fee: even a zero maker fee loses; break-even needs a rebate of 1.06 bps. Replay, not live.
```

Rerun on 2026-12-23 with the current loader, which keeps each print of an exchange stamp once and before the book
change that shows it: every number on this page is the same as on 2026-12-10 except the event count of `rec1`
(760,332, was 760,363).

Money is in the quote currency (USDT). The same command on a second recording (`rec2`, started 04:23:12 UTC, 489.2 s,
863,013 events) printed:

| recording | fills | volume | gross | net at `binance_regular` | net at `rebate` | break-even maker fee | median spread |
|---|---|---|---|---|---|---|---|
| `rec1` | 555 | 27,152.75 | -2.8689 | -8.2994 | -1.5112 | -1.057 bps | 0.1 (1 tick, 0.020 bps) |
| `rec2` | 634 | 30,971.99 | -3.1827 | -9.3771 | -1.6341 | -1.028 bps | 0.1 (1 tick, 0.020 bps) |

### How the result reads

* **The spread is one tick and almost never wider.** The median is $0.10, 0.020 bps of the mid, and the book held a
  one-tick spread for 99.8% of the time on `rec1` (99.3% on `rec2`).
* **The fee is ~98 times the spread.** 2 bps against 0.020 bps. A round trip pays two such fees to earn at most one spread.
* **The spread was not the edge to begin with.** At the median spread, 555 fills earn at most half a spread each:
  555 x $0.05 x 0.001 BTC = $0.028 in total (arithmetic on the fill count and the median spread, an upper bound for a
  maker that always captures half a spread). Fees on the same fills are $5.43. The gross P&L is -$2.87: -1.06 bps of
  traded value. The run does not split that loss into its causes. The usual reading is adverse selection (a resting
  order is filled when the price moves through it, so fills come with the move against the maker) plus the mark of the
  inventory at the mid, but that is a reading, not something this study measured. Either way the spread is not what
  decides the sign, even at zero fee.
* **A rebate is not enough here.** At -0.5 bps net is -$1.51. The break-even is a rebate of 1.06 bps, twice that.
  The top Binance VIP 9 maker rate in `vietquant.hft.fees` is 0 bps, which is the `zero` row: still negative.
* **`eve_half_round_trip` is only a scale check.** 280 bps per side against a 0.020 bps spread is a ratio of 13,700.
  EVE's margins (8-13%) sit above its ~5.6% round-trip cost; a one-tick BTC book has no margin of that size.

### Sensitivity to the replay model

Same recording (`rec1`) and command as above, one flag changed at a time. Fills, gross and net at `binance_regular`
(2 bps maker) and the break-even maker fee, in the same units as the table above:

| change | fills | gross | net (regular) | break-even |
|---|---|---|---|---|
| none (the command above) | 555 | -2.8689 | -8.2994 | -1.057 bps |
| `--response-latency-ms 10` | 536 | -2.7951 | -8.0397 | -1.066 bps |
| `--feed-latency-ms 0` | 563 | -2.9053 | -8.4142 | -1.055 bps |
| `--feed-latency-ms 50` | 518 | -2.7094 | -7.7779 | -1.069 bps |
| `--latency-ms 0` | 581 | -2.9958 | -8.6806 | -1.054 bps |
| `--latency-ms 50` | 449 | -2.5869 | -6.9803 | -1.178 bps |
| `--queue prob` (power, n=1) | 595 | -2.8619 | -8.6839 | -0.983 bps |
| `--queue front` (optimistic: nothing ahead) | 2,274 | -2.3319 | -24.5820 | -0.210 bps |
| `--exchange partial` | 555 | -2.8689 | -8.2994 | -1.057 bps |

No setting turns the gross positive. The optimistic `front` queue fills four times as often and loses less per dollar
(-0.21 bps), and it pays more fees for it. `--exchange partial` changes nothing for one-lot orders.

## Why these numbers are not the post's

| | the post (as reported) | here (`rec1`) |
|---|---|---|
| window | a 7.6-minute recording | 8.15 minutes on 2026-12-10, plus a second one |
| fills | 463 | 555 |
| volume | $21,955 | $27,152.75 |
| gross | -$2.17 (-0.99 bps of volume, computed from the post's numbers) | -$2.87 (-1.06 bps) |
| net at 0.02% | -$6.56 | -$8.2994 |
| net at -0.005% | -$1.08 | -$1.5112 |
| median spread | $0.10, one tick | $0.10, one tick |

The two agree on what matters: a gross a little below zero, about one basis point per dollar traded, a one-tick spread,
and fees that turn it into a clear loss. The post's net follows from its gross and volume with the same arithmetic
(-2.17 - 0.0002 x 21,955 = -6.56), so the fee arithmetic of both is the same. The differences have plausible sources, and
we cannot tell their sizes apart from one run:

* **Different minutes.** Fill counts and P&L at this size are noisy. Our two recordings alone differ by 14% in fills and
  11% in gross. The mid-price drift while holding up to 0.005 BTC of inventory moves a gross of a few dollars around.
* **Different queue and fill model.** `risk_averse` here follows hftbacktest's `RiskAdverseQueueModel`, but the engines
  and the event conversion are different code. The sensitivity table shows what the model alone is worth: from 555 fills
  (`risk_averse`) to 2,274 (`front`).
* **A 100 ms book.** The recorder's `depth@100ms` stream batches the book into 100 ms steps (median gap between batches
  102 ms on the first 3,000 updates). The post's data may be a finer feed; we did not check which stream it used.
* **The latency split.** "10 ms order latency" can be 10 ms to the exchange only, or both ways. We ran 10 ms entry and
  0 ms response, and 10 ms both ways (a 3% drop in fills); the feed latency is a third, separate assumption.
* **Feed clock.** Our local clock was off by 0.2 s, so the feed latency is an assumption (10 ms); the sensitivity table
  moves it between 0 and 50 ms.

## The CLI

```text
vietquant hft fees [SOURCE] [--format auto|jsonl|lake|csv] [--instrument VENUE:SYMBOL]
    [--tick-size T] [--lot-size L] [--synthetic] [--seed N] [--duration-s S]
    [--qty-lots N] [--max-position N] [--interval-ms MS]
    [--latency-ms MS] [--response-latency-ms MS] [--feed-latency-ms MS]
    [--queue risk_averse|front|strict|prob] [--exchange no_partial|partial|partial_capped]
    [--scenario NAME=MAKER[:TAKER]]... [--json OUT]
```

`SOURCE` is a recorder JSONL file or directory (or an hft CSV), or a config JSON in the format of `vietquant hft run`
(it uses `data`, `asset`, `latency`, `queue`, `exchange`, `initial_cash` and `strategy`; its `fees` are ignored, the
scenarios set the fees). A flag beats the config, which beats the default. Defaults: 1 lot per order, cap 5 lots,
100 ms cadence, 10 ms entry latency, no response latency, the `risk_averse` queue, the `no_partial` exchange model, and the
four default scenarios. `--scenario` is repeatable and replaces the defaults; the taker rate defaults to the maker rate;
the first scenario is the reference of the break-even fee. A tape needs `--tick-size`.

`--synthetic` replays a seeded synthetic tape (offline, for demos and tests). It says nothing about Binance:

```bash
vietquant hft fees --synthetic --duration-s 120 --seed 0 --json fees.json
```

The same from Python:

```python
from vietquant.hft.asset import HftAsset
from vietquant.hft.data import load_jsonl
from vietquant.hft.events import with_feed_latency
from vietquant.hft.feestudy import fee_study
from vietquant.hft.latency import ConstantLatency

asset = HftAsset("BTCUSDT", "0.1", "0.001")
events = with_feed_latency(load_jsonl("rec1", asset, instrument="BINANCE_USDM:BTCUSDT"), 10_000_000)
study = fee_study(
    events, asset,
    {"name": "touch_maker", "qty_lots": 1, "max_position": 5, "interval_ns": 100_000_000},
    latency=ConstantLatency(entry_ns=10_000_000),
    scenarios={"regular": ("2", "5"), "vip9": ("0", "1.7")},
)
print(study.scenarios["regular"].net, study.breakeven_maker_bps)
print(study.reprice("-1.5", "5").net)  # any other rates, on the same fills
```

On `rec1` this printed `-8.29940058`, `-1.056559535810455521067994546`, and, for a -1.5 bps maker rebate,
`1.204062935`.

## Limits

* A replay under a fill model, not live trading. Nothing here says a maker at these settings would have made or lost
  this money on the exchange: the queue position, the latency and the order-book view are modelled.
* The book is Binance's `depth@100ms` stream: the touch is seen in 100 ms steps and changes inside a batch are not. A
  finer quote feed would show more touch changes and the real moment a quote became stale. Only the spread-to-fee ratio
  is robust to that; the gross P&L is not.
* No market impact: our orders never change the replayed book (see [limits](hft.md#limits-not-modelled)).
* Two 8-minute windows of one instrument on one day. This does not estimate how the result varies across days, regimes or
  symbols, and a gross within a few dollars of zero is within the noise of one window.
* The Binance rates are the regular tier of `vietquant.hft.fees` (read 2026-12-08). Fees change without notice; see
  [fees, funding and calibration](hft-calibration.md).
* Funding, borrowing and the cost of capital are not included.
* Re-pricing is exact only for strategies whose decisions do not depend on fees or cash (above).
