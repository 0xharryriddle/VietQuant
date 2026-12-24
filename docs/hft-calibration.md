---
description: "Fees, funding, calibration and sim-versus-real divergence for the tick simulator of Hyperliquid and Binance USDⓈ-M perpetuals."
---

# Fees, funding, calibration and divergence

`vietquant.hft` replays a tape against a model of the exchange. The model has four things you can
measure on a real venue instead of guessing, and this page covers all four:

| Part | Module | What it gives you |
|---|---|---|
| **Fees** | `vietquant.hft.fees` | Maker/taker tables of Hyperliquid and Binance USDⓈ-M with the tier rule of each venue, as a `FeeModel` for the engine |
| **Funding** | `vietquant.hft.fees`, `HftBacktest(funding=...)` | Settlements charged to the position, from `FundingEvent` streams |
| **Calibration** | `vietquant.hft.calibrate` | Feed latency quantiles, order latency, the queue model that predicts fills best, effective fees |
| **Divergence** | `vietquant.hft.divergence` | The orders of a paper/testnet/live run replayed through the simulator, and what differs |

Every number below is real output of the code on this page or of the tests it names. The market
is a **seeded synthetic tape** (`synthetic_queue_tape`: a market-by-order book with a known
cancellation law) and the "real" recordings are written by the engine itself with known
parameters, so the right answer is known and the page can show that the estimators find it. The
two validation tables come from the cases of `tests/test_hft_calibrate.py`. Nothing here was run
against a venue.

## Fees

Tables were read from the venues' own pages on **2026-12-08**:

| Venue | Source |
|---|---|
| Hyperliquid perps | <https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees> (perps tiers, staking tiers, maker rebates, the fee formula for developers) |
| Binance USDⓈ-M | <https://www.binance.com/en/fee/futureFee> (rendered page: USDT and USDC/USD1 columns, with and without the BNB 10% discount) |

`FeeSchedule.source_url`, `read_on` and `volume_rule` carry the same facts in code, and
`hf.tier_table("hyperliquid")` returns every row. Venues change fees without notice: re-read the page
before you trust a number.

Each venue defines the volume that selects a tier differently, and the functions follow it:

| | Hyperliquid | Binance USDⓈ-M |
|---|---|---|
| Window | rolling **14 days**, assessed at the end of each UTC day | **30 days** |
| Volume | perps + **2 × spot** ("14d weighted volume") | USDⓈ-M **and** COIN-M futures, USD |
| Tier needs | volume **strictly greater** than the threshold | volume **at least** the threshold, and (VIP 1 and up) a BNB balance at least the threshold |
| Modifiers | staking discount (HYPE staked), maker rebate by share of platform maker volume, referral | BNB 10% off, quote asset (USDT; USDC/USD1 promotion) |

```python
from vietquant.hft import fees as hf

print(hf.hyperliquid_fees(0))
print(hf.hyperliquid_fees(6_000_000, staking="gold"))
print(hf.hyperliquid_fees(2_500_000, 1_300_000))          # perps + 2 * spot = 5.1M weighted
print(hf.hyperliquid_fees(0, maker_volume_share="0.006"))  # 0.6% of platform maker volume
print(hf.binance_usdm_fees(60_000_000, bnb_balance=30))
print(hf.binance_usdm_fees(0, quote="USDC", pay_fees_in_bnb=True))
print(hf.fee_model("binance-usdm", 60_000_000, bnb_balance=30))
```

```text
FeeTier(name='tier 0', min_volume=Decimal('0'), maker_bps=Decimal('1.500'), taker_bps=Decimal('4.500'), min_bnb=None)
FeeTier(name='tier 1, staking -20%', min_volume=Decimal('5000000'), maker_bps=Decimal('0.96000'), taker_bps=Decimal('3.20000'), min_bnb=None)
FeeTier(name='tier 1', min_volume=Decimal('5000000'), maker_bps=Decimal('1.200'), taker_bps=Decimal('4.000'), min_bnb=None)
FeeTier(name='tier 0', min_volume=Decimal('0'), maker_bps=Decimal('-0.100'), taker_bps=Decimal('4.500'), min_bnb=None)
FeeTier(name='VIP 2', min_volume=Decimal('10000000'), maker_bps=Decimal('1.6000'), taker_bps=Decimal('4.0000'), min_bnb=Decimal('25'))
FeeTier(name='Regular', min_volume=Decimal('0'), maker_bps=Decimal('0.0000'), taker_bps=Decimal('3.6000'), min_bnb=Decimal('0'))
FeeModel(maker_bps=Decimal('1.6000'), taker_bps=Decimal('4.0000'), sell_tax_bps=Decimal('0'), per_lot=Decimal('0'), min_fee=Decimal('0'))
```

Rates are **basis points of notional** and a rebate is negative, the sign of `FillEvent.fee`. They
plug into the engine as `HftBacktest(..., fees=hf.fee_model("hyperliquid", volume))` or, in a
`vietquant hft run` config, as `"fees": {"venue": "hyperliquid", "volume": "5000000", "staking": "gold"}`.

Things the tables do not cover, and the code says so: HIP-3 deployer fee scale, growth mode and
aligned quote assets (the fee page gives a formula, not a table), the Hyperliquid referral discount
(its size is on the referral page, which was not read: `referral_discount=` is an input), and the
**end date of the Binance USDC/USD1 promotion** (the page states none). The Hyperliquid staking
discounts are computed exactly from the base rate; the published table rounds to four decimals of a
percent.

## Funding

Both venues settle funding to positions open at the settlement time. Sources: Hyperliquid
<https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding>, Binance
<https://www.binance.com/en/support/faq/detail/360033525031> (read 2026-12-08).

| | Hyperliquid | Binance USDⓈ-M |
|---|---|---|
| Interval | every hour, at one eighth of the 8 h rate | default every 8 h at 00:00, 08:00, 16:00 UTC (per contract) |
| Payment | `position_size * oracle_price * funding_rate`, "the spot oracle price … not the mark price" | `nominal value of positions * funding rate`, nominal value = **mark price** × size |
| Sign | positive rate: longs pay shorts | positive rate: longs pay shorts |
| Fee on funding | none | none |

The engine takes a `FundingSchedule`, built from the `FundingEvent` s a recording or the lake holds
(`hft.data.load_jsonl_with_funding`, `load_lake_with_funding`), or from points:

* a **settled** event (`settled=True`, e.g. `funding_history`) is a rate that was paid: one
  settlement at its `ts_event`;
* an **unsettled** event is the venue's current (predicted) rate: the *last* one before each
  `next_funding_ns` is charged there (when the venue sends no `next_funding_ns`, the next multiple
  of `interval_ns` is used, which is the hour on Hyperliquid and 00/08/16 UTC on Binance);
* a predicted settlement is dropped when a settled event lies within half an interval of it;
* the **price** is the event's `index_price` for Hyperliquid (map the oracle price there) and
  `mark_price` for Binance, with the other as fallback, and the exchange mid when neither is set.

```python
from decimal import Decimal as D
from vietquant.hft import HftAsset, HftBacktest, OrderType, depth_event, fees as hf
from vietquant.hft.data import funding_from_runtime
from vietquant.runtime.events import FundingEvent

HOUR = 3_600 * 10**9
asset = HftAsset("BTC", D("0.01"), D(1))
tape = [depth_event(1, 1, 1, 9999, 1000), depth_event(1, 1, -1, 10001, 1000),
        depth_event(4 * HOUR, 4 * HOUR, 1, 9999, 1000)]
events = [  # one settled event, one predicted event (rate shown a minute before the settlement)
    FundingEvent(ts_event=HOUR, ts_init=HOUR + 5, instrument="HYPERLIQUID:BTC", rate=D("0.0001"),
                 interval_ns=HOUR, mark_price=D("101"), index_price=D("100"), settled=True),
    FundingEvent(ts_event=2 * HOUR - 60 * 10**9, ts_init=2 * HOUR - 60 * 10**9 + 5,
                 instrument="HYPERLIQUID:BTC", rate=D("-0.0002"), interval_ns=HOUR,
                 mark_price=D("102"), index_price=D("103"), next_funding_ns=2 * HOUR),
]
sched = funding_from_runtime(events, "hyperliquid")
for p in sched.points: print(p)
bt = HftBacktest(tape, asset, fees=hf.fee_model("hyperliquid", 0), funding=sched, native=False)
bt.elapse(10)
bt.submit_buy_order(1, 0, 10, otype=OrderType.MARKET, wait=True)   # long 10 at the ask
bt.elapse(3 * HOUR)
for row in bt.funding_log: print(row)
res = bt.finish()
print({k: res.stats[k] for k in ("final_position_lots", "fees", "funding_pnl", "funding_settlements", "pnl")})
```

```text
FundingPoint(ts=3600000000000, rate=Decimal('0.0001'), price=Decimal('100'), settled=True)
FundingPoint(ts=7200000000000, rate=Decimal('-0.0002'), price=Decimal('103'), settled=False)
(3600000000000, 10, Decimal('100'), Decimal('0.0001'), Decimal('-0.1000'))
(7200000000000, 10, Decimal('103'), Decimal('-0.0002'), Decimal('0.2060'))
{'final_position_lots': 10, 'fees': Decimal('0.450045'), 'funding_pnl': Decimal('0.1060'), 'funding_settlements': 2, 'pnl': Decimal('-0.444045')}
```

The first row is `(ts, position_lots, price, rate, payment)`: a long of 10 pays 10 × 100 × 0.01% = 0.10; at
the second settlement the rate is negative and the long receives 10 × 103 × 0.02% = 0.206. Funding is
already in `pnl` and `equity`; `stats["funding_pnl"]` and `bt.funding_log` break it out.

* The position that pays is the exchange-truth position (`x_state`) **just before** anything else
  stamped at the settlement instant, so a fill at exactly that nanosecond does not pay. Binance says
  the actual transfer may lag by 15 s; the simulator settles at the stamp.
* Funding needs the Python loop: `native=True` with a schedule raises, the default falls back.
* `config`: `"funding": {"venue": "hyperliquid", "points": [[ts_ns, "0.0001", "100"]]}` or
  `{"venue": "binance-usdm", "source": "jsonl", "path": "rec/", "instrument": "BINANCE_USDM:BTCUSDT"}`.
* `FundingEvent` round-trips through the lake exactly (`tests/test_hft_funding.py`, runs when
  `pyarrow` and `duckdb` are installed).

## Calibration

`calibrate(events, asset)` takes the stream of a recording (recorder JSONL or lake: market data,
and, when the run had orders, `OrderEvent` / `FillEvent`) and returns a `CalibratedHft`.

### Feed latency

`ts_init - ts_event` of every market event, with quantiles, per instrument and per event kind
(`"BINANCE_USDM:BTCUSDT/trade"`), per instrument and per venue; the report shows the minimum next to
the quantiles. A negative value means the local clock runs behind the venue's: it is counted in
`negative`, flagged in the report (`NEGATIVE LAG: ... events stamped after they arrived`) and
noted in `cal.notes` with the minimum lag. Such a recording shows the strategy events before they
happened, so `HftBacktest` raises those local stamps to the exchange stamp (see
[HFT backtester](hft.md)): fix the clock (NTP/PTP) before trusting latency-sensitive results. The
synthetic tape has a constant 0.5 ms, and the quantiles say so:

```text
feed latency SIM:X: n=26151 min=0.500 ms p50=0.500 ms p90=0.500 ms p99=0.500 ms p99.9=0.500 ms max=0.500 ms
```

### Order latency

Per order: `entry = first venue ts_event − SUBMITTED ts_init`, `response = that answer's ts_init −
ts_event`. Both clocks of the engine sit on one axis, so a constant offset between the exchange and
the local clock sits inside both numbers exactly as it sits in the feed latency of the tape: the
round trip is unaffected and the two stay consistent. With at least 30 answered orders the model is
the empirical, time-varying `IntpOrderLatency` table (rows are repaired to a non-decreasing
exchange clock and counted in `monotone_fixes`); with fewer, constants at the medians; with no
order at all, the feed latency as order latency, which the output flags as an assumption. A
negative feed latency (a local clock behind the venue's) counts as 0 there, as the replay shows
those events at their exchange stamp, so on such a recording this fallback is a lower bound.

### Queue model

Which of the engine's fill models predicts best when a resting order fills, and with which
parameter? The honest answer starts with what a tape can and cannot tell. **Executions are visible
in depth and trades; where in the queue a cancellation happened is not.** Two models that disagree
only on cancellations place the same order at the same position in every feed that shows level
sizes, so the tape alone cannot choose between them. `fit_queue` therefore needs an observed
outcome, and says which one it used:

| `mode` | Observed outcome | What it means |
|---|---|---|
| `"l3"` | the tape carries market-by-order events; the truth is the exact FIFO fill (`L3FifoQueue`) | the candidates see the **market-by-price projection** of the same tape (what Hyperliquid and Binance publish) |
| `"fills"` | real resting limit orders of a recording (`OrderEvent` / `FillEvent`) | replayed through each candidate |
| `"bracket"` | none | `identified=False`, the pessimistic bound `risk_averse` is recommended, and the optimistic and pessimistic fill rates are reported |

**Estimator.** One lot is posted at the touch and 1…k ticks behind it on both sides every
`spacing_ns` of local time and cancelled after `H` (`probe_intents`); in `fills` mode the real
orders are the probes. With `T_i` the time to the first fill of probe `i` (`H` when it did not
fill), the loss of candidate `m` is

```text
loss(m) = mean_i | min(T_i^m, H_i) − min(T_i^truth, H_i) | / H_i
```

— a censored absolute fill-time error in units of the horizon (0: every fill time reproduced;
1: every probe off by its whole horizon). Candidates: `front`, `risk_averse`, `power(n)` on a
√2-spaced grid of `n`, `power2`, `power3`, `log`, `log2`. The best `power(n)` is refined by a short
multiplicative line search. Candidates whose censored fill times equal the winner's on every probe
are reported as `equivalent`: the data cannot separate them, and `identified` is false when that
is every candidate. Ties go to the earlier candidate; the list starts with `risk_averse`, so an
ambiguity resolves to the pessimistic model.

**Validation 1: real fills made by a known model.** The engine runs the probe orders on the tape
with a known queue model and writes the recording; `fit_queue` sees only the tape and the recording.

```text
{'model': 'front'}                              -> front          loss 0.0     equivalent: ('front',)
{'model': 'risk_averse'}                        -> risk_averse    loss 0.0     equivalent: ('risk_averse',)
{'model': 'prob', 'fn': 'power', 'n': 2.0}      -> prob:power(2)  loss 0.0     equivalent: ('prob:power(2)',)
{'model': 'prob', 'fn': 'power', 'n': 1.5}      -> prob:power(1.5267) loss 0.0011 equivalent: ('prob:power(1.5267)',)
{'model': 'prob', 'fn': 'power2', 'n': 2.0}     -> prob:power2(2) loss 0.0     equivalent: ('prob:power2(2)',)
{'model': 'prob', 'fn': 'log'}                  -> prob:log       loss 0.0     equivalent: ('prob:log',)
```

A model on the grid is recovered exactly, with a loss of zero and no other candidate equivalent
(`tests/test_hft_calibrate.py` also checks `power(0.7)`); an exponent off the grid (1.5) is refined
to within 2% (1.527). Tolerance stated in the test: `n` within 0.1 of the truth and a loss under
0.002.

**Validation 2: exact fills from a market-by-order tape.** `synthetic_queue_tape` draws the
cancelled order of a level with weight `rank ** cancel_bias` (rank 1 at the front): `0` cancels
uniformly over the queue, `3` cancels mostly the back of the queue. The truth is the engine's
`L3FifoQueue`; the candidates run on the projection of the same tape.

```text
cancel_bias=0.0: best=prob:power2(2) probes=624  losses: {'prob:power2(2)': 0.0024, 'prob:power(1)': 0.0028, 'risk_averse': 0.0088, 'front': 0.0105}
cancel_bias=3.0: best=risk_averse   probes=618  losses: {'risk_averse': 0.0008, 'prob:power(1)': 0.0066, 'front': 0.0133}
```

Uniform cancellations call for a probabilistic model: the best candidate is 3.5–4.5 times closer to
the exact fills than either bound, and the uniform-cancellation model `power(1)` is within noise of
the winner (the family members differ by less than the sampling error, so the page does not claim
`n = 1`). Back-heavy cancellations leave the queue ahead to executions alone, and `risk_averse`
wins by a factor of 8 over `power(1)`. The loss moves the right way with the cancellation law:
that is what is recovered, not an exponent, because no member of the family generates the data.

### Whole calibration

The "real" recording here is written by the engine: passive probe orders, plus a buy IOC at the
ask (a taker fill) beside every seventh probe at the ask, traded on a seeded 25 000-event tape with
the queue `power(2)`, 0.3 ms in and 0.2 ms back, and a maker rebate of 1 bp against a 4.5 bp taker
fee. `calibrate` sees the stream of the tape and the recording only:

```python
from decimal import Decimal
from vietquant.hft import ConstantLatency, HftAsset, HftBacktest
from vietquant.hft import fees as hf
from vietquant.hft.asset import FeeModel
from vietquant.hft.calibrate import calibrate, l2_from_l3, probe_intents, synthetic_queue_tape
from vietquant.hft.data import runtime_from_events
from vietquant.hft.divergence import OrderIntent, recording_from_sim, replay_intents

asset = HftAsset("SIM", Decimal(1), Decimal(1))
tape = l2_from_l3(synthetic_queue_tape(seed=2, n_events=25_000, cancel_bias=1.0, market_share=0.03))
intents, n = [], 0
for p in probe_intents(tape, asset, horizon_ns=8 * 10**9, spacing_ns=10**9,
                       offsets=(0, 1, 2, 3), max_probes=400):
    if p.client_order_id.startswith("a") and p.client_order_id.endswith(".0"):
        n += 1
        if n % 7 == 0:  # every 7th: a buy IOC at the ask price, a taker fill
            intents.append(OrderIntent(f"t{n}", 1, p.quantity, p.submit_ts, p.price, "ioc", None))
    intents.append(p)
latency = ConstantLatency(300_000, 200_000)
sim = replay_intents(tape, asset, intents, latency=latency,
                     queue={"model": "prob", "fn": "power", "n": 2.0},
                     fees=FeeModel(maker_bps=Decimal("-1"), taker_bps=Decimal("4.5")))
recording = recording_from_sim(sim, asset, intents, latency, instrument="SIM:X")
stream = sorted([*runtime_from_events(tape, asset, "SIM:X"), *recording], key=lambda e: e.ts_init)

cal = calibrate(stream, instrument="SIM:X", fee_schedules=hf.BINANCE_USDM_USDT)
print(cal.report())
kw = cal.backtest_kwargs(tape)                     # latency=, queue=, fees=
bt = HftBacktest(tape, asset, **kw)
```

```text
calibration of SIM:X
feed latency SIM: n=26151 min=0.500 ms p50=0.500 ms p90=0.500 ms p99=0.500 ms p99.9=0.500 ms max=0.500 ms
feed latency SIM:X: n=26151 min=0.500 ms p50=0.500 ms p90=0.500 ms p99=0.500 ms p99.9=0.500 ms max=0.500 ms
order latency: 325 answered orders, entry p50=0.300 ms response p50=0.200 ms round trip p99=0.500 ms
latency model: {"model": "intp", "table": "latency.csv"}  [325 answered orders (empirical table)]
queue model: prob:power(2)  [fills, identified, 325 probes]
  prob:power(2)      loss 0.0000  fill rate 0.862  mean fill 2114.8 ms  bias +0.000
  ...
fees: maker -1.0000 bp (275 fills), taker 4.50000 bp (5 fills); nearest tier BINANCE_USDM USDT-margined: VIP 2
note: tick 1 and lot 1 inferred from the data
```

`cal.config()` is the `latency` / `queue` / `fees` part of a `vietquant hft run` config, `cal.save(dir)`
writes `calibration.json` and `latency.csv`, and `load_calibration(path)` reads them back as engine
objects. The fee fit is the median of `fee / notional` per liquidity label; it reports the nearest
tier of the schedules you pass.

The tick and lot size come from the data when you do not give them (`infer_asset`: the greatest
common divisor of every price and size in the stream).

## Divergence

```python
from vietquant.hft.divergence import diverge, orders_from_events

real = orders_from_events(recording, instrument="SIM:X")
report = diverge(real, tape, asset, **cal.backtest_kwargs(tape))
print(report.to_text())
worse = dict(cal.backtest_kwargs(tape), queue="front", latency=ConstantLatency(1_000_000, 200_000))
print(diverge(real, tape, asset, **worse).to_text())
```

`report.to_json()` holds the same report as a dict.

`diverge` turns the recording into order **intents** (side, price, quantity, local submit time,
cancel time) and replays exactly those on the tape. Per order it reports filled or not, filled
quantity, time to first fill, average fill price and fees, real versus simulated; in aggregate the
agreement, the same sums, the signed price difference (positive: the sim paid more), funding and PnL
marked to the tape's last mid. Funding of the real run is the real position path charged with the
sim's settlement prices and rates, because a recording of orders has no funding events of its own.

What the recording gives the replay, and what it cannot:

* a limit order is replayed as GTC, a market order as a market order; `OrderEvent` carries no time
  in force, so pass `tifs={"client-id": "post_only"}` where it matters (the CLI takes `--tifs FILE`);
* the cancel is sent `round trip` before the `CANCELED` event (the median submit-to-answer time),
  because a recording has no "cancel sent" state. An order that filled before its cancel was
  recorded shows no cancel, so a more pessimistic sim lets it rest on: **a pessimistic sim of an
  optimistic world fills later, never less**;
* order ids are assigned by (submit time, client id).

**Identity and perturbation.** With the calibrated settings the replay of the recording of itself:

```text
sim vs real divergence  [identical]
orders: 325   fill agreement: 1.000   (both filled 280, only real 0, only sim 0, neither 45)
                                  real             sim      sim - real
fill rate                       0.8615          0.8615         +0.0000
filled quantity                    280             280               0
fees                         -25.23865       -25.23865         0.00000
funding                              0               0               0
pnl (mark 999.5)             644.23865       644.23865         0.00000
time to first fill (orders filled in both): mean sim - real = +0 ns   max |diff| = 0 ns
fill price (qty-weighted, + = sim worse): +0.0000 bp
...
```

and with the optimistic `front` queue and a 1 ms entry latency instead:

```text
sim vs real divergence
orders: 325   fill agreement: 0.975   (both filled 280, only real 0, only sim 8, neither 37)
                                  real             sim      sim - real
fill rate                       0.8615          0.8862         +0.0246
filled quantity                    280             288               8
fees                         -25.23865       -26.03895        -0.80030
funding                              0               0               0
pnl (mark 999.5)             644.23865       673.03895        28.80030
time to first fill (orders filled in both): mean sim - real = -80107319 ns   max |diff| = 1704800515 ns
fill price (qty-weighted, + = sim worse): +0.0000 bp
...
```

The directions the tests pin (`tests/test_hft_divergence.py`): a more optimistic queue fills more
orders and sooner (`only_real_filled` stays 0, `mean_delay_diff_ns < 0`); more entry latency delays a
taker by exactly the extra latency; a higher fee schedule lowers PnL by exactly the fee difference
when the fills are the same; funding of two different position paths differs.

## Command line

`vietquant hft calibrate` and `vietquant hft divergence` live in `vietquant.cli.hft_calib` (wiring:
`add_hft_calib_parsers(actions)` and `HANDLERS`). A recording is a recorder JSONL(.gz) file or
directory (`vietquant feed record`), a hft CSV tape, or, with `--lake`, a lake root.

```text
$ vietquant hft calibrate REC --instrument SIM:X --venue binance-usdm --horizon-ms 6000 --out CAL
wrote CAL/calibration.json
wrote CAL/latency.csv
calibration of SIM:X
...
$ vietquant hft divergence --orders REC --tape REC --instrument SIM:X --calibration CAL/calibration.json --tifs tifs.json
sim vs real divergence  [identical]
...
```

`divergence` also takes `--queue NAME_OR_JSON`, `--entry-ns`, `--response-ns` (override the
recording), `--funding-venue` (charge the `FundingEvent` s of the tape), `--json` and `--out FILE`.

Fees are fitted per notional, so a futures contract needs its multiplier. `calibrate`,
`divergence` and `hft study --fills` use 100,000 for a VN30 future (`VN30F...`, `41I1...`), else
1; `--multiplier N` sets it for any other contract.

## Diagnostics

The stages report to `vietquant.diagnostics` (off by default; `VIETQUANT_DIAG=1`): `feed_latency`,
`order_latency`, `queue_fit`, `fees`, `calibrate`, `replay`, `compare`, `parse`, and the engine's
`run` probe with the `events`, `orders`, `fills`, `cancel_races_lost` and `funding_settlements`
counters, plus `feed_lag_p50_ns` and `order_round_trip_p50_ns` gauges.

```text
components (top 8 by total time)
layer    component                 operation     calls  errors  total      self       mean
engines  vietquant.hft.calibrate   calibrate     1      0       390.22 ms  22.67 ms   390.22 ms
engines  vietquant.hft.calibrate   queue_fit     1      0       357.40 ms  6.77 ms    357.40 ms
engines  vietquant.hft.divergence  replay        18     0       339.83 ms  70.78 ms   18.88 ms
engines  vietquant.hft.engine      run           245    0       279.85 ms  279.85 ms  1.14 ms
```

## Limits

* The queue fit needs an observed outcome. Real fills must come from the **same book** as the tape:
  testnet fills against a mainnet tape say nothing about queue positions. Without outcomes the
  result is `identified=False`.
* `identified` means at least one candidate was excluded; `equivalent` lists the models the data
  could not separate, and the winner is only one of them.
* The cancel time of a divergence replay is inferred (see above), and an unrecorded cancel race is
  invisible.
* The estimators were validated on synthetic data with a known answer; no venue recording was
  calibrated here, and no real order was sent.
* Fee tables and funding rules were read on 2026-12-08; the HIP-3, growth-mode and referral rules
  of Hyperliquid and the Binance promotion end date are not modelled.
* `app.endpoints.run_hft_config` (the dashboard endpoint) builds its own backtest and does not read
  the `funding` section yet.
