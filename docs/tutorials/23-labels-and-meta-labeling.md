---
description: "Build CUSUM events and HOSE triple-barrier labels, train a meta-model on an SMA primary and test it with CPCV against a null."
---

# Tutorial 23: Labels and meta-labelling on a HOSE stock

A model that predicts "up or down" is fed labels, and the label is where most backtests quietly cheat. This tutorial follows the AFML recipe on a synthetic HOSE stock: sample events with a CUSUM filter, label them with triple barriers that respect the HOSE tick ladder, price band and T+2, then train a **meta-model** that decides whether to act on a primary SMA-crossover signal. It weights the samples by label overlap and evaluates the result with combinatorial purged cross-validation (CPCV), against a no-information null.

**Prerequisites:** [Tutorial 11](11-ml-pipeline.md) helps; the `[ml]` extra (NumPy and scikit-learn) is needed for the classifier. The outputs below were made with scikit-learn 1.9.1. About 25 minutes. All data is synthetic. Run from the repository root:

```bash
python examples/labels/meta_labeling.py
```

The script prints everything quoted below. It is deterministic (every random draw has a seed).

## 1. The data

`make_series` builds 1,500 daily bars of one stock in VND: close 24,250 at the start, regimes of upward, downward or no drift that last about 33 days, and every price snapped to the HOSE tick ladder (10 VND under 10,000, 50 up to 49,950, 100 above) and held inside the ±7% band of the previous close.

```text
bars 1500, 2019-01-02 .. 2024-10-01, close 24250 .. 33200
```

Because the drift is hidden but persistent, a trend-following primary model has something to find, and a meta-model could in principle learn when. Whether it does is what the rest measures.

## 2. Events: CUSUM instead of every bar

Labelling every bar produces heavily overlapping labels. The symmetric CUSUM filter emits an event only when the cumulative log move since the last event exceeds 3%. The primary model is long-only (HOSE retail cannot short): keep events where `SMA10 > SMA30`. In `examples/labels/meta_labeling.py`:

```python
vol = daily_vol(c, ts, span=50)
events = cusum_events(c, 0.03, log=True)
events = [i for i in events if i >= 60 and fast[i] > slow[i] and vol[i] == vol[i]]
```

```text
CUSUM events with the primary long: 139
```

## 3. Triple-barrier labels under HOSE rules

Each event enters at its close with barriers sized by the stock's own EWM volatility `vol`: take profit at 2×`vol`, stop at 1×`vol`, and a vertical barrier after 10 bars. `side=1` makes it a meta-label: 1 if the long trade made money, else 0. In `examples/labels/meta_labeling.py`:

```python
hose = get_market("vn.hose")
labels = triple_barrier(
    c,
    ts,
    events,
    target=vol,
    pt_sl=(2, 1),
    vertical_bars=10,
    side=1,
    open=o,
    high=h,
    low=lw,
    rules=hose,
    min_hold_bars=2,
    min_ret=0.005,
    symbol="AAA",
)
```

The first-touch rules are the same as the order engine's ([orders guide](../orders.md)): scanning starts the bar after the event, a gap through a barrier exits at the open, and when both barriers sit inside one bar the pessimistic one wins. `rules=hose` snaps barrier prices to the tick ladder against the position, clips them to the day's band and skips locked bars; `min_hold_bars=2` is T+2: no exit earlier than two bars after the event.

The same 138 events labelled three ways show what each assumption does:

```text
labelled events: 138
  close-only         win rate 0.391  mean ret +0.00075
  ohlc, no hold      win rate 0.326  mean ret -0.00067
  ohlc + HOSE + T+2  win rate 0.341  mean ret +0.00014
touches: {'sl': 91, 'tp': 44, 'vertical': 3} | primary win rate: 0.341
band-clipped barriers: 0 | gap exits: 30 | both barriers in one bar: 0
```

- Checking barriers only at closes looks better (39% wins) because it never sees the intraday low that stops a trade out.
- Using high and low with no hold is the harshest. With the T+2 hold, a barrier touched in the first two bars cannot be taken, so the label differs from the no-hold row; the win rate moves from 0.326 to 0.341.
- 30 exits are gap fills: the open was already beyond the barrier.
- No barrier was clipped by the band: 2×`vol` is about 3%, far inside 7%. The clipping matters for wide barriers or low-priced stocks.

## 4. Features and the meta-model panel

For every labelled event, features use only data up to the event bar: 5- and 20-day returns, volatility, the SMA gap and a volume ratio. The panel keeps `t1`, the time each label resolves, which is what CPCV needs to purge overlap. The classifier learns `P(the primary long wins)`; you act on the primary signal only when it is high enough. The primary model keeps the direction; the meta-model only sizes or vetoes.

## 5. Sample weights

Labels that last 10 bars overlap, so events are not independent samples. `sample_weights` attributes each bar's return across the labels alive at that bar (AFML ch. 4) and rescales to a mean of 1:

```text
weights: min 0.00  mean 1.00  max 2.87
```

Some events carry little unique information (weight near 0) and some up to 2.9 times the average. The weights enter the classifier's `fit` as `sample_weight`.

## 6. CPCV evaluation

CPCV cuts the timeline into 6 groups and tests every pair (15 splits). Training rows whose label window touches a test group are purged, and 5 further bars are embargoed. The predictions stitch into `phi = 5` out-of-sample paths. The metric is the mean return per trade the meta-model approves (`P >= 0.4`). The baseline, taking every primary signal, is +0.00014 per trade.

```text
mean return per trade, every primary signal: 0.00014
logistic               paths [0.0022, 0.0015, 0.0022, 0.0018, 0.0028]  mean 0.00211  std 0.00046
logistic (no weights)  paths [-0.0006, -0.0005, 0.0023, 0.0004, -0.0009]  mean 0.00012  std 0.00131
forest                 paths [0.0002, -0.0003, 0.0008, -0.0001, -0.0008]  mean -0.00004  std 0.00059
shuffled-feature null, 20 runs: min -0.00265  median 0.00013  max 0.00471
```

Reading this honestly:
- The weighted logistic model's five paths are all positive, mean +0.00211 per trade against +0.00014 for the unfiltered primary. Without weights the same model is at about zero (+0.00012), and so is the forest (-0.00004).
- **But the null says not to celebrate.** Shuffling which features go with which label and rerunning the weighted logistic CPCV 20 times gave means from -0.00265 to +0.00471. The real result (+0.00211) sits inside that range. With 138 events, the pipeline cannot separate this from chance.
- The paths are not independent (they reuse the same data), so their spread understates the uncertainty. Do not average five paths and call it a confidence interval.

That is the right ending for a tutorial on synthetic data with a modest edge: the machinery works, and it tells you when a result is not distinguishable from noise. With more events (more symbols, a lower CUSUM threshold), a clear edge in the data and more shuffles, the same script becomes a real test. Feed the per-path metrics of every model you tried into the deflated Sharpe ratio or PBO ([Tutorial 22](22-parameter-search-and-walk-forward.md), [model validation](../model-validation.md)); the three models here are three tries.

## 7. What is and is not modelled

Modelled: venue tick ladder, band clipping, locked bars, T+n holds and gap fills in the labels; purged and embargoed CPCV; overlap-based sample weights.

Not modelled: fees, slippage and queue position in the labels; the vertical exit is assumed fillable on a locked bar; the band reference is the series' previous close, not the exchange's published reference price. The CPCV metric here is a per-trade mean return, not a portfolio backtest. See [labels and bars](../labels-and-bars.md) for `trend_scanning`, fractional differentiation, information-driven bars and bet sizing (`bet_size_probability` converts a classifier probability into a position).

## Next

- [Labels, bars, weights and sizing](../labels-and-bars.md) and [model validation](../model-validation.md): the full API.
- [Tutorial 21](21-stops-and-brackets.md): the order-engine version of the same barriers.
