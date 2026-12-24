---
description: "Short-horizon alpha research on crypto perpetual order books: causal order-flow, queue, micro-price, trade-sign and Hawkes signals, out-of-sample information coefficients with an embargo, markouts of trades and fills, and a Research Card from `vietquant hft study`."
---

# Crypto alpha research: signals, markouts and `hft study`

This page covers research on the order books of crypto perpetuals (Hyperliquid, Binance USDⓈ-M) recorded as
[hft tapes](hft.md): which book features predict the next mid-price moves, over which horizons the prediction decays,
and what a fill is worth a moment after it happens. It does **not** tell you a signal is tradable: a signal that
predicts the mid price is judged here against the spread and a taker fee, and on every tape below it loses.

Three modules and one command:

| Piece | What it does |
|---|---|
| `vietquant.hft.alpha` | Seven causal signals sampled on a time grid, plus `ref_lead` when a second venue is given; forward returns; information coefficient (IC) in blocked folds with an embargo; cost-aware hit rate; decay curve; a causality audit; a seeded tape with a known predictor. |
| `vietquant.hft.markout` | Markouts of public trades, engine fills or recorded `FillEvent`s at several horizons, by side, liquidity and size; adverse-selection reading. |
| `vietquant hft study` | Reads a tape, runs the study, prints a table and writes a Research Card with the rule stated before the run. |

Everything is standard library only. The snippets below were run on this repository (`uv run --no-sync python`) and
print what they returned; the data are seeded synthetic tapes, not market data (see [Limits](#limits)).

## The signals

All signals are computed on a **time grid** (`sample_ms`, default 100 ms), not on the event clock: books change in
bursts, and sampling per event over-weights the bursts. The grid starts when the book first has both sides. The value
at grid time `t` uses only events with `local_ts <= t`.

| Signal | Definition |
|---|---|
| `ofi` | Best-level order-flow imbalance over a trailing window (`window_ms`, default 1 s): the sum of `e_n = 1[Pb_n >= Pb_{n-1}] qb_n - 1[Pb_n <= Pb_{n-1}] qb_{n-1} - 1[Pa_n <= Pa_{n-1}] qa_n + 1[Pa_n >= Pa_{n-1}] qa_{n-1}` over the best-level changes (Cont, Kukanov and Stoikov 2014). |
| `ofi_ml` | The mean of the same flow at each of the best `levels` (default 5) price levels, level `k` being the `k`-th best price of each side (Xu, Gould and Howison 2019). Equal weights are this module's choice, not the paper's. |
| `queue_imbalance` | `(Qb - Qa) / (Qb + Qa)` at the best level. |
| `depth_imbalance` | The same over the best `levels` levels. |
| `microprice` | Micro-price minus mid in ticks (Stoikov 2018), from `vietquant.optimal.fit_microprice` fitted once on the first `fit_s` seconds. |
| `trade_imbalance` | `(buy volume - sell volume) / total` over the trailing window, by aggressor. |
| `hawkes` | `(lambda_buy - lambda_sell) / (lambda_buy + lambda_sell)` of a two-type exponential Hawkes process (`vietquant.pointprocess.fit_trade_sign_hawkes`, EM) fitted once on the first `fit_s` seconds and filtered online afterwards (Bacry, Mastromatteo and Muzy 2015). |
| `ref_lead` | Only with a reference book (`compute_signals(..., ref_events=...)`, `hft study --ref`): how far the reference mid moved over the trailing window beyond this book's mid, `1e4 * (log(R_t / R_{t-w}) - log(M_t / M_{t-w}))` in bps. Not in the default set; see [Cross-venue market making](cross-venue.md). |

`microprice` and `hawkes` need a fit. The fit happens once, at the grid time `fit_s` after the start, on events up to
that time; the signal is `NaN` before it and uses the fitted model after it, so no value depends on a later event and
every evaluation fold is out of sample for them. A tape without enough trades gives `hawkes` a note and no values;
the other signals still run.

```python
from vietquant.hft.alpha import SignalConfig, compute_signals, evaluate, planted_events

asset, tape = planted_events(seed=7, duration_s=600, strength=0.4)
panel = compute_signals(tape, SignalConfig(signals=("ofi", "queue_imbalance", "microprice"), fit_s=180))
print(len(tape), "events ->", len(panel), "samples every", panel.config.sample_ms, "ms")
print("fit:", {k: {a: round(b, 3) for a, b in v.items()} for k, v in panel.fit.items()})
res = evaluate(panel, [100, 1000, 5000], taker_fee_bps=2.0)
print("verdict:", res.verdict, "| threshold p <", round(res.threshold, 5), "over", res.n_tests, "tests")
for r in res.results:
    print(f"{r.signal:16s}{r.horizon_ms:>6} ms  IC {r.ic:+.3f}  t {r.t_stat:6.2f}  p {r.p_value:.4f}  "
          f"hit_net {r.hit_net:.2f}  net {r.mean_net_bps:+.2f} bps")
```

```text
45820 events -> 6000 samples every 100 ms
fit: {'microprice': {'rows': 4267.0, 'transitions': 4266.0, 'states': 33.0}}
verdict: supported | threshold p < 0.00556 over 9 tests
ofi                100 ms  IC +0.099  t   8.35  p 0.0002  hit_net 0.00  net -2.88 bps
queue_imbalance    100 ms  IC +0.208  t  20.56  p 0.0000  hit_net 0.00  net -2.78 bps
microprice         100 ms  IC +0.201  t   9.41  p 0.0001  hit_net 0.00  net -2.78 bps
ofi               1000 ms  IC +0.156  t   8.66  p 0.0002  hit_net 0.10  net -2.27 bps
queue_imbalance   1000 ms  IC +0.338  t  11.06  p 0.0001  hit_net 0.12  net -1.80 bps
microprice        1000 ms  IC +0.342  t  11.04  p 0.0001  hit_net 0.12  net -1.86 bps
ofi               5000 ms  IC +0.110  t   3.05  p 0.0143  hit_net 0.37  net -1.55 bps
queue_imbalance   5000 ms  IC +0.210  t   4.17  p 0.0044  hit_net 0.41  net -1.15 bps
microprice         5000 ms  IC +0.143  t   2.92  p 0.0165  hit_net 0.36  net -1.82 bps
```

`planted_events` is a seeded L2 tape in which a hidden imbalance state drives both the book sizes and the next mid
moves (`strength` is how much); `strength=0` keeps the same book and trade features with no predictor. The signals
find it: the queue imbalance has a rank IC of 0.34 at 1 s. The same tape is **not tradable**: the quoted spread is
2 ticks (about 2 bp at this price), a taker pays half of it plus 2 bp, and the mean net return of the strongest
signals is below zero at every horizon.

### Time grid and what is dropped

- Events are read in `local_ts` order (what a strategy could have seen). Events with `local_ts < 0` exist only on
  the exchange clock and are ignored; market-by-order kinds (`ADD`, `CANCEL`, `MODIFY`, `FILL`) are skipped. Both
  counts are in `panel.n_skipped`.
- OFI and trade windows start empty at the origin of the grid: the initial snapshot is not a burst of flow.
- A multiple of the grid step is required for `window_ms` and for every horizon.

## Evaluation

For every signal and horizon `h`, the label is the forward mid return in basis points, `(mid[t + h] - mid[t]) / mid[t]`.
The label looks forward by construction and is used only to judge a signal, never to compute one.

1. **Folds.** The span of grid times where both the signal and the label exist is cut into `folds` (default 6)
   contiguous blocks.
2. **Embargo.** Each block drops its last `max(h, embargo)` ms (so no forward-return window crosses into the next
   block) and every block after the first drops its first `embargo` ms. The embargo defaults to the horizon.
3. **Information coefficient.** The Spearman correlation between the signal and the label inside each fold; a fold
   with fewer than 50 samples, or shorter than 10 horizons, is dropped. Overlapping labels bias a rank correlation
   over a few horizons towards negative values, so short folds are refused rather than read.
4. **Test.** The mean of the fold ICs with a one-sided Student *t* test that it is positive (`folds - 1` degrees of
   freedom). At least 3 usable folds are needed.
5. **Multiple testing.** Bonferroni over every signal and horizon tried: a cell passes when `p < alpha / n_tests`.
6. **Costs.** Per fold, the `trade_fraction` (default 20%) of samples with the largest `|signal|` are traded in the
   signal's direction. `hit_gross` is the share of those that moved whose return had the signal's sign; `hit_net`
   is the share of all of them whose return exceeded `legs x (half the quoted spread + taker fee)`; `mean_net_bps`
   is the mean after that cost. `legs=2` charges an exit as well.
7. **Decay curve.** The IC of one signal across the horizons: `decay_curve(result, "queue_imbalance")`.

The taker fee is a parameter (`--taker-fee-bps`), or the base tier of a venue's schedule in `vietquant.hft.fees`
(`--venue hyperliquid` or `--venue binance-usdm`); `--taker-fee-bps` overrides it. With neither, the fee is 0 and the
card says so.

### Is the test calibrated?

On tapes with no predictor the test should reject at about its nominal rate. 60 seeded null tapes of 300 s (14
signal-horizon cells each, 840 tests, folds of 6):

```python
from collections import defaultdict
from vietquant.hft.alpha import SignalConfig, compute_signals, evaluate, planted_events

cfg = SignalConfig(fit_s=90)
p_values = defaultdict(list)
for seed in range(100, 160):
    _, tape = planted_events(seed=seed, duration_s=300, strength=0.0)
    for r in evaluate(compute_signals(tape, cfg), [100, 1000, 5000], folds=6).results:
        if r.p_value is not None:
            p_values[(r.signal, r.horizon_ms)].append(r.p_value)
every = [p for ps in p_values.values() for p in ps]
print(len(every), "tests; share with p < 0.05:", round(sum(p < 0.05 for p in every) / len(every), 3),
      "| < 0.01:", round(sum(p < 0.01 for p in every) / len(every), 4),
      "| < 0.002:", sum(p < 0.002 for p in every) / len(every))
```

```text
840 tests; share with p < 0.05: 0.044 | < 0.01: 0.0071 | < 0.002: 0.0
```

(5 s horizons need folds of at least 10 horizons, so a 300 s tape leaves them out: 14 of the 21 cells are tested.) A
single null tape can still pass by chance: with the settings above, whose Bonferroni threshold is 0.05 / 21, the
`hawkes` signal at 1 s passed on the 300 s null tape of seed 7 (p = 0.0015). Read one verdict as one draw, not as
proof.

## No look-ahead

- The value at a grid time is computed by `SignalEngine`, a sans-IO class that is fed events in order and asked for a
  sample; it holds no reference to the future.
- `tests/test_hft_alpha.py` rewrites every event after a cut (new prices, sizes, trade sides and order) and checks that
  each signal, the mid and the spread are identical at every grid time up to the cut, for all seven signals including
  the two fitted ones, and that the future really changed.
- `audit_causality(events, panel)` does the same on any tape: it recomputes the panel on the tape cut at half of its
  length and compares every sample. `vietquant hft study` runs it (skip with `--no-audit`) and writes the result to
  the card as `lookahead_audit`.

## Markouts

`vietquant.hft.markout` measures what an execution at price `p` and side `s` was worth `h` later, with `m` the mid:

```text
markout = s (m(t + h) - p) / p        capture = s (m(t-) - p) / p        drift = s (m(t + h) - m(t-)) / p
markout = capture + drift             (basis points of the execution price)
```

`m(t-)` is the mid of the last book change strictly before the execution (the quote it arrived at); a market maker earns
`capture` and pays for a negative `drift`: that is **adverse selection**. Executions come from public trades
(`executions_from_trades`, the aggressor's view), engine fills (`executions_from_fills(result.fills, asset)`) or
recorded `FillEvent`s (`executions_from_runtime(events, asset, instrument=...)`); executions that precede the first
two-sided book or whose horizon runs past the end of the tape are counted as unmatched and left out.

```python
from vietquant.hft.alpha import planted_events
from vietquant.hft.markout import (
    Execution, MidPath, adverse_selection, executions_from_trades, markouts,
)

_, tape = planted_events(seed=7, duration_s=600, strength=0.4)
path = MidPath(tape)                      # mid after every book change, exchange clock
# pretend we rested at the touch and were hit by every public trade: the other side of each print
ours = [Execution(x.ts_ns, -x.side, x.price, x.qty, "maker") for x in executions_from_trades(tape)]
report = markouts(ours, path, [100, 1000, 5000])
for g in (report.overall, *report.by_side):
    print(f"{g.label:8s} n={g.n_total:5d}",
          "  ".join(f"{h}ms markout {g.markout[h]:+.2f} = capture {g.capture[h]:+.2f} + drift {g.drift[h]:+.2f}"
                    for h in (1000, 5000)))
a = adverse_selection(report, 1000, liquidity="maker")
print(a.reading, f"drift {a.drift_bps:+.2f} bps (t {a.drift_t:.1f}), gives back {a.lost_share:.0%} of the {a.capture_bps:+.2f} bps captured")
```

```text
all      n= 6036 1000ms markout +0.78 = capture +1.00 + drift -0.22  5000ms markout +0.72 = capture +1.00 + drift -0.28
buy      n= 3058 1000ms markout +0.82 = capture +1.00 + drift -0.18  5000ms markout +0.95 = capture +1.00 + drift -0.05
sell     n= 2978 1000ms markout +0.73 = capture +1.00 + drift -0.26  5000ms markout +0.48 = capture +1.00 + drift -0.52
adverse drift -0.22 bps (t -8.0), gives back 22% of the +1.00 bps captured
```

On this tape the book imbalance predicts the next moves, so the trades that hit a resting order tend to come before
the mid moves against it: about a fifth of the spread is given back within a second. `markouts(...)` also splits by
`liquidity` (`maker`, `taker`, `unknown`) and by size bucket (`size_buckets=3` quantiles of the executions' own sizes,
or `size_edges=[...]` in lots); each group has the mean markout, the quantity-weighted markout, capture, drift, their
*t* statistics, the share of executions with a negative markout and the mean fee in basis points.
`vietquant hft study --fills FILE` prints the same table for recorded fills (a recorder JSONL with `FillEvent`s of
`--instrument`).

## The command

```bash
vietquant hft study TAPE --tick-size 0.1 --signal ofi,queue_imbalance --horizons 100ms,1s,5s,30s --card study.json
vietquant hft study --synthetic planted --seed 7 --duration-s 600 --signal ofi,queue_imbalance,hawkes \
    --horizons 100ms,1s,5s --taker-fee-bps 2 --card planted.json
```

`TAPE` is a recorder JSONL file or directory (`vietquant feed record`), a lake root (needs `--instrument
VENUE:SYMBOL`) or an hft CSV (`vietquant hft synth`, `save_csv`); `--format` forces one, and `--tick-size` /
`--lot-size` (the instrument's, from its venue rules) convert prices and sizes to ticks and lots. Without `TAPE`,
`--synthetic planted|null|flow|lead_lag` builds a seeded tape (`lead_lag` also brings a reference that leads it by
`--lag-ms`). `--ref DIR --ref-instrument VENUE:SYMBOL --ref-tick-size T` adds another venue's recording as the
reference of `ref_lead` (its quotes are read, and only those that change a price). Run on a planted tape:

```text
tape synthetic(planted, seed=7): 45820 events, 6000 samples every 100 ms over 599.9 s
folds 6, embargo horizon, taker fee 2 bps (--taker-fee-bps), legs 1, trade top 20% of |signal|
signal            horizon      n folds      IC       t        p    hit hit_net  net_bps
---------------------------------------------------------------------------------------
ofi                 100ms   5978     6   0.099    8.35   0.0002   0.66    0.00   -2.88*
queue_imbalance     100ms   5988     6   0.208   20.56   0.0000   0.82    0.00   -2.78*
hawkes              100ms   4188     6   0.053    3.08   0.0138   0.58    0.00   -2.94 
ofi                1000ms   5870     6   0.156    8.66   0.0002   0.67    0.10   -2.27*
queue_imbalance    1000ms   5880     6   0.338   11.06   0.0001   0.77    0.12   -1.80*
hawkes             1000ms   4080     6   0.066    1.31   0.1232   0.61    0.07   -2.54 
ofi                5000ms   5390     6   0.110    3.05   0.0143   0.62    0.37   -1.55 
queue_imbalance    5000ms   5400     6   0.210    4.17   0.0044   0.63    0.41   -1.15*
hawkes             5000ms   3600     6  -0.033   -0.50   0.6803   0.53    0.31   -2.06 
* passes p < 0.05 / 9 = 0.005556
decay ofi             100ms:+0.099  1000ms:+0.156  5000ms:+0.110
decay queue_imbalance 100ms:+0.208  1000ms:+0.338  5000ms:+0.210
decay hawkes          100ms:+0.053  1000ms:+0.066  5000ms:-0.033
look-ahead audit: pass

markout of tape trades (taker view): 6038 executions, 2 unmatched
mean markout in bps of the execution price, by horizon
  group                   n     100ms    1000ms    5000ms
  side:buy             2978     -0.96     -0.73     -0.48
  side:sell            3058     -0.97     -0.82     -0.95
  liquidity:taker      6036     -0.97     -0.78     -0.72
  size:small           1183     -0.96     -0.72     -0.63
  size:medium          2430     -0.97     -0.84     -0.72
  size:large           2423     -0.97     -0.74     -0.76
  capture (all)        6036     -1.00     -1.00     -1.00
  drift (all)          6036     +0.03     +0.22     +0.28

verdict: supported
```

The same command on `--synthetic null --seed 1` (same book and trades, no predictor) ends with `verdict:
not_supported`: the best cell is the queue imbalance at 5 s with IC +0.058 and p = 0.054, against a threshold of
0.0056.

| Option | Meaning |
|---|---|
| `--signal` | `all` (default) or any of `ofi`, `ofi_ml`, `queue_imbalance`, `depth_imbalance`, `microprice`, `trade_imbalance`, `hawkes`, `ref_lead`; repeat or comma-separate. `all` includes `ref_lead` only when there is a reference. |
| `--horizons` | Forward-return horizons, e.g. `100ms,1s,5s,30s` (default). A multiple of `--sample-ms`. |
| `--sample-ms`, `--window-ms`, `--levels` | Grid step (100), OFI and trade window (1000) and depth of `ofi_ml` / `depth_imbalance` (5). |
| `--fit-s` | Calibration time of `microprice` and `hawkes`; default is the smaller of 300 s and 30% of the tape. |
| `--folds`, `--embargo-ms`, `--alpha` | 6 folds, embargo equal to the horizon, family-wise level 0.05. |
| `--taker-fee-bps`, `--venue`, `--legs`, `--trade-fraction` | Cost model (see [Evaluation](#evaluation)). |
| `--fills` | Recorder JSONL of `FillEvent`s: also print their markouts. |
| `--ref`, `--ref-instrument`, `--ref-tick-size`, `--ref-lot-size` | A second venue's recording, read as the reference book of `ref_lead`. |
| `--lag-ms` | Lead of the `--synthetic lead_lag` reference (default 200). |
| `--card OUT`, `--json OUT` | A Research Card (`.json`, `.md`, `.html`); the full result as JSON. |

Bad input exits 2 with one line on stderr; a verdict, supported or not, exits 0.

## The Research Card

`--card` writes a card of kind `study` ([Research Cards](research-cards.md)): the claim is one sentence made of
computed numbers, `evidence.rejection_rule` is the rule above with its numbers filled in (it depends only on the
settings, so it is fixed before the data are read), `trials` counts the signal-horizon tests, `lookahead_audit` is the
audit result, `evidence.cells` lists every test, and the limits list what the number does not mean. For the planted run:

```text
study-4b1cc1a39ccb  supported
On synthetic(planted, seed=7) (600 s, 6000 samples), queue_imbalance had an out-of-sample rank IC of +0.208 with the
forward mid return at 100 ms (fold t = 20.6, p = 2.5e-06, below 0.0056 after correcting 9 tests); 5 of 9 tests
passed. Net of costs the top-signal trades averaged -2.78 bps.
```

```text
Reject unless, for at least one of 3 signals at one of 3 horizons, the mean Spearman information coefficient with the
forward mid return over 6 contiguous out-of-sample folds (embargo between folds, folds shorter than 10 horizons or 50
samples dropped) is positive and its one-sided fold t-test p-value is below 0.05 / 9 = 0.005556 (Bonferroni over the 9
tests). Fewer than 3 usable folds in every test is inconclusive. Hit rates and costs are reported but do not decide.
```

The verdict is `supported` when a cell passes, `not_supported` when none does and `inconclusive` when no cell had 3
usable folds (a tape too short for its horizons). `vietquant card verify` checks both hashes; the same command on the
same tape gives the same `result_sha256`.

## Diagnostics

Signal computation, the fits, the per-sample step and the evaluation have `vietquant.diagnostics` probes (off by
default; `VIETQUANT_DIAG=1` or `diag.enable()`):

```python
from vietquant import diagnostics as diag
from vietquant.hft.alpha import SignalConfig, compute_signals, evaluate, planted_events

diag.enable()
_, tape = planted_events(seed=7, duration_s=120, strength=0.4)
panel = compute_signals(tape, SignalConfig(fit_s=36))
evaluate(panel, [100, 1000])
print(diag.report())
```

```text
layers (by own time: a probe inside another one is not counted twice)
layer    calls  errors  time       share 
engines  1203   0       428.62 ms  100.0%

components (top 20 by total time)
layer    component            operation        calls  errors  total      self       mean       p50<=      p99<=      max      
engines  vietquant.hft.alpha  compute_signals  1      0       411.03 ms  16.58 ms   411.03 ms  411.03 ms  411.03 ms  411.03 ms
engines  vietquant.hft.alpha  fit              1      0       394.45 ms  394.45 ms  394.45 ms  394.45 ms  394.45 ms  394.45 ms
engines  vietquant.hft.alpha  evaluate         1      0       13.80 ms   13.80 ms   13.80 ms   13.80 ms   13.80 ms   13.80 ms 
engines  vietquant.hft.alpha  sample           1200   0       3.79 ms    3.79 ms    3.2 us     4.1 us     8.2 us     66.7 us  

counters
layer    component            metric           value
engines  vietquant.hft.alpha  evaluated_cells  14   
engines  vietquant.hft.alpha  events           9204 
engines  vietquant.hft.alpha  samples          1200 
```

A failed micro-price or Hawkes fit is recorded as an error (`fit_microprice`, `fit_hawkes`) and the signal says why in
`panel.notes`; `signal_unavailable.NAME` counts them. `vietquant.hft.markout` has a `markouts` probe and
`executions` / `unmatched` counters; `vietquant hft study` has a `study` probe. The per-sample time excludes the fit,
which has its own probe.

## Portability

`vietquant.hft.alpha` is the sans-IO core: `SignalEngine.on_event(event)` and `SignalEngine.sample(ts_ns)` take events
and times and return numbers, with no I/O, no clock reads (time is the event's) and no globals besides constants.
`vietquant layers deps vietquant.hft.alpha` shows a closure of three modules of its own (`diagnostics`, `hft.events`,
`hft.asset`) plus, imported inside the fitting functions, `optimal.microprice`, `pointprocess.multivariate` and
`stats.distributions`; `vietquant.hft.markout` needs `diagnostics`, `hft.depth` and `hft.events`. The same engine can
run on a live book: feed it the decoded events and call `sample` on the grid.

## Limits

- **The data here are synthetic.** `planted_events` is a tape built to contain a predictor, and `--synthetic flow` is
  the Hawkes order-flow simulator; neither says anything about Hyperliquid or Binance. Run the command on your own
  recordings before believing anything.
- **Predicting the mid is not trading.** Net returns use the quoted spread and the stated taker fee only: no queue
  position (a maker's economics need a fill model, see [HFT backtesting](hft.md)), no latency, no market impact, no
  funding, no fee tiers beyond the one given.
- **Overlapping labels.** Samples are 100 ms apart and returns overlap, so counts and hit rates overstate the
  independent observations; only the fold test decides. With 6 folds the test has little power for a weak signal,
  and a tape too short for its horizons leaves them untested (the card says `inconclusive`).
- **One tape, one period.** Signal strength changes with volatility, spread, tick size and time of day; a pass on one
  tape is a result for that tape.
- **Level 2 only.** Hidden liquidity, order-level queues and cancellations are not seen; `ofi_ml` weights levels
  equally; the Hawkes signal uses one exponential kernel fitted once, not re-fitted online.
- **Speed.** Pure Python. On a 1200 s planted tape (91,512 events) the book and trade signals take 0.06 s and all
  seven take 3.0 s with a 300 s fit window, nearly all of it the Hawkes EM fit, which grows with the number of trades
  in the window. A full-depth day of a busy symbol is a job for a cut of the tape or a shorter `--fit-s`.
- **Fills.** The markout's `m(t-)` is the mid before the execution, so a fill whose own trade moved the book is judged
  against the quote it hit. Fees are read as quote-currency cash and turned into basis points of notional.

## Sources

- Cont, R., Kukanov, A. and Stoikov, S. (2014). The Price Impact of Order Book Events. *Journal of Financial
  Econometrics* 12(1), 47-88. [doi:10.1093/jjfinec/nbt003](https://doi.org/10.1093/jjfinec/nbt003) (read through
  Crossref).
- Xu, K., Gould, M. D. and Howison, S. D. (2019). Multi-Level Order-Flow Imbalance in a Limit Order Book.
  [arXiv:1907.06230](https://arxiv.org/abs/1907.06230); *Market Microstructure and Liquidity* 4, 1950011,
  [doi:10.1142/S2382626619500114](https://doi.org/10.1142/S2382626619500114) (abstract read on arXiv, record on
  Crossref).
- Stoikov, S. (2018). The micro-price: a high-frequency estimator of future prices. *Quantitative Finance* 18(12),
  1959-1966. [doi:10.1080/14697688.2018.1489139](https://doi.org/10.1080/14697688.2018.1489139) (Crossref).
- Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes Processes in Finance. *Market Microstructure and
  Liquidity* 1, 1550005. [doi:10.1142/S2382626615500057](https://doi.org/10.1142/S2382626615500057) (Crossref).

Only the bibliographic records (title, authors, venue, year) of these papers were read in this session, not their full
text; the formulas are those the modules' docstrings state.
