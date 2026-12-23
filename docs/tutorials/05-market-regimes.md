---
title: "Tutorial 5: Market regimes"
description: "Classify a synthetic market into regimes, gate a trend-following strategy by regime and validate the filter against random filters."
---

# Tutorial 5: Market regimes

You classify a synthetic market into four regimes, gate a trend-following backtest with the result, and test whether the gate adds anything beyond holding less. The reference for every function used here is [Market regimes](../regimes.md).

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (or an editable install of the repo). Run the commands from the repository root, because the example configs are read from `examples/lab/`. About 25 minutes.

## 1. Check what is predictable

Create a synthetic index with volatility clustering and occasional jumps, then compare the autocorrelation of returns with that of absolute returns.

```python
import math
from datetime import UTC, datetime

import vietquant as vq

SYMBOL = "IDX"
_, bars = vq.synthetic_universe(
    [SYMBOL], start=datetime(2019, 1, 1, tzinfo=UTC), periods=3000, seed=21, jump_intensity=3
)
data = vq.MarketData.from_bars(bars)
_, closes = data.series(SYMBOL, "close")
closes = [float(c) for c in closes]
rets = [math.log(b / a) for a, b in zip(closes, closes[1:], strict=False)]

acf_r = vq.acf_table(rets, 40)
acf_abs = vq.acf_table([abs(r) for r in rets], 40)


def outside(t):
    return sum(not lo <= v <= hi for v, lo, hi in zip(t["acf"], t["lower"], t["upper"], strict=True))


print("lags outside the band  returns:", outside(acf_r), " |returns|:", outside(acf_abs))
print("lag-1 ACF  returns:", round(acf_r["acf"][0], 3), " |returns|:", round(acf_abs["acf"][0], 3))
print("Ljung-Box p at lag 40  returns:", round(acf_r["p_value"][-1], 3), " |returns|:", acf_abs["p_value"][-1])
```

```text
lags outside the band  returns: 2  |returns|: 11
lag-1 ACF  returns: -0.022  |returns|: 0.094
Ljung-Box p at lag 40  returns: 0.091  |returns|: 3.7527419529970536e-11
```

Returns are statistically indistinguishable from white noise at the 5% level (Ljung–Box p = 0.09), while absolute returns are strongly autocorrelated (p ≈ 4e-11). Volatility clusters, so a volatility regime is forecastable. Direction is far less so, which is why you will compare any direction filter against random timing later.

## 2. Classify regimes

A `RegimeSpec` combines a volatility indicator and a directionality indicator. Each is converted to a rolling percentile rank over `percentile_window` bars, then compared with a quantile threshold. The result is one of four labels: `trend_quiet`, `trend_volatile`, `range_quiet`, `range_volatile`.

```python
base = dict(
    volatility="realized_vol",
    direction="efficiency_ratio",
    percentile_window=252,
    vol_quantile=0.7,
    dir_quantile=0.55,
)
spec = vq.RegimeSpec(**base, hysteresis=0.05, min_duration=5)
regimes = vq.classify_regimes(data, SYMBOL, spec)

print(regimes.table.to_pandas()[["ts", "close", "vol_pct", "dir_pct", "regime"]].tail(3))
print({k: round(v, 3) for k, v in regimes.share().items()})
```

```text
                            ts  close   vol_pct   dir_pct       regime
2997 2027-03-17 00:00:00+00:00  24.06  0.317460  0.873016  trend_quiet
2998 2027-03-18 00:00:00+00:00  24.70  0.376984  0.690476  trend_quiet
2999 2027-03-19 00:00:00+00:00  25.21  0.369048  0.436508  range_quiet
{'trend_quiet': 0.316, 'trend_volatile': 0.155, 'range_quiet': 0.385, 'range_volatile': 0.144}
```

The label at bar *t* uses data up to the close of *t*. The first `percentile_window` bars have no label (warm-up). `regimes.mask([...])` returns tradable flags already lagged by `spec.shift` (one bar by default).

## 3. Compare switches with and without hysteresis

A single threshold flips every time a score wobbles around its boundary. `hysteresis` (enter above `q + h`, leave below `q − h`) and `min_duration` suppress that. Classify again with both turned off and count the switches with `regime_persistence`.

```python
single = vq.classify_regimes(data, SYMBOL, vq.RegimeSpec(**base, hysteresis=0.0, min_duration=1))
print("switches with hysteresis:", vq.regime_persistence(regimes.labels).n_switches)
print("switches, single threshold:", vq.regime_persistence(single.labels).n_switches)
print(vq.regime_persistence(regimes.labels).durations.to_pandas().round(1))
```

```text
switches with hysteresis: 284
switches, single threshold: 511
           regime  spells  mean  median  max
0     range_quiet      95  11.6     8.0   50
1  range_volatile      52   7.9     7.0   23
2     trend_quiet      91   9.9     7.0   55
3  trend_volatile      47   9.4     6.0   25
```

Hysteresis removes about 45% of the switches. Even so, a typical spell lasts only 6–8 bars (the median), which is short compared with the lag of a 20-bar indicator (`vq.indicator_lag(20, min_duration=5)`). Expect the classifier to arrive late in many spells. `regime_persistence` also returns the full transition matrix as `.transition`.

## 4. Gate a backtest with a regime

Add a `regime` block to a backtest config to let the engine trade only in allowed regimes. The example config trades an SMA crossover on four synthetic symbols and allows the two trending regimes, using `IDX` to classify. Run it with and without the block:

```python
import json

cfg = json.load(open("examples/lab/backtest_regime.json"))
gated = vq.run_backtest_config(cfg)
ungated = vq.run_backtest_config({k: v for k, v in cfg.items() if k != "regime"})

for name, run in (("ungated", ungated), ("gated", gated)):
    p = run.summary["performance"]
    print(f"{name:8s} sharpe={p['sharpe']:.2f}  return={p['total_return']:.1%}  max_dd={p['max_drawdown']:.1%}")

reg = gated.summary["regime"]
print({k: round(v, 3) for k, v in reg["exposure"].items()})
for row in reg["performance"]:
    print(f"{row['regime']:15s} bars={row['bars']:4d} sharpe={row['sharpe']:6.2f}")
```

```text
ungated  sharpe=-0.50  return=-26.9%  max_dd=-34.3%
gated    sharpe=-0.29  return=-11.8%  max_dd=-13.3%
{'gated_mean_gross': 0.164, 'unfiltered_mean_gross': 0.389, 'gated_time_in_market': 0.33, 'unfiltered_time_in_market': 0.752}
trend_quiet     bars= 414 sharpe= -0.54
trend_volatile  bars= 139 sharpe=  0.33
range_quiet     bars= 404 sharpe= -0.68
range_volatile  bars= 157 sharpe= -1.54
```

The same config also runs from the CLI: `vietquant lab backtest examples/lab/backtest_regime.json --html backtest.html`.

The gated run loses less, but read the exposure line before you credit the filter: it is in the market 33% of the time, against 75% ungated. A filter that simply holds less will lose less on a losing strategy. The per-regime table is the unfiltered strategy's Sharpe in each regime. Here only `trend_volatile` is positive, and that is a handful of data points, not a finding.

To size instead of filter, replace `"mode": "filter", "allow": [...]` with `"mode": "size", "sizes": {...}` (see [Market regimes](../regimes.md#6-use-a-regime)).

All numbers in this tutorial come from synthetic data and are simulations, not evidence of tradable performance.

## 5. Analyse trades

R-multiples express each trade's profit and loss in units of the risk at entry. Indicators are read at the closed bar before entry, so there is no look-ahead. Backtest the index alone with a faster crossover, then look at whether the efficiency ratio at entry relates to the outcome:

```python
run = vq.run_backtest_config(
    {
        "data": {"synthetic": {"symbols": [SYMBOL], "periods": 3000, "seed": 21, "jump_intensity": 3}},
        "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 40}},
        "costs": {"commission_bps": "5"},
    }
)
trades = vq.trade_analysis(run, risk="atr:14", indicators={"er": "efficiency_ratio:20"})
print(len(trades), "trades")
print(trades.to_pandas()[["entry_ts", "side", "r_multiple", "mae_r", "mfe_r", "er_entry"]].head(3))
print(vq.correlation_report(trades, "er_entry", "r_multiple"))
print(vq.binned_analysis(trades, "er_entry", "r_multiple", bins=4).to_pandas().round(2).to_string())
```

```text
41 trades
                   entry_ts  side  r_multiple     mae_r     mfe_r  er_entry
0 2019-03-16 00:00:00+00:00  long    7.211253  1.995821  13.052901  0.161071
1 2019-06-30 00:00:00+00:00  long   -0.941257  1.296252   1.502901  0.133721
2 2019-08-19 00:00:00+00:00  long    4.907149  1.480037   8.530821  0.056263
{'pearson': 0.17734526280893737, 'spearman': -0.1827526132404181, 'n': 41, 'p_value': 0.2673149347203996, 'spearman_p_value': 0.25276356640515507}
   bin    lo    hi   n  mean  ci_low  ci_high  p_value  significant_bh
0    0  0.00  0.07  10  1.14   -0.58     2.90     0.21           False
1    1  0.07  0.13  10  0.26   -1.63     2.69     0.90           False
2    2  0.13  0.23  10 -0.33   -1.89     1.72     0.68           False
3    3  0.23  0.45  11  1.90   -2.67     9.44     0.69           False
```

With 41 trades, the Pearson and Spearman correlations disagree in sign and neither is significant. Every bin's bootstrap interval contains zero, and `significant_bh` is false throughout (Benjamini–Hochberg controls false discoveries across bins). There is no evidence here that entry-time efficiency ratio matters. `mae_r` and `mfe_r` are the worst and best excursions in R while the trade was open.

## 6. Validate the filter

If you did believe a filter on this indicator helps, you must test the filter and not the strategy: keep the strategy parameters fixed and select only the threshold. Build a causal score (the rolling percentile rank of the efficiency ratio), choose a threshold in-sample, then evaluate it on expanding walk-forward folds.

```python
from vietquant.stats import efficiency_ratio, rolling_percentile_rank

returns = list(run.tables()["equity"]["returns"])
score = rolling_percentile_rank(efficiency_ratio(closes, 20), 252)
ts = list(regimes.table["ts"])
is_end, holdout_start = ts[1500], ts[2500]

sel = vq.select_threshold(returns[:1500], score[:1500], hysteresis=0.05, min_duration=5)
print("in-sample choice:", {k: sel[k] for k in ("sign", "q", "sharpe", "smoothed")})

wf = vq.walk_forward_filter(
    returns, score, ts, first_is_end=is_end, step=252, holdout_start=holdout_start,
    hysteresis=0.05, min_duration=5, periods_per_year=252,  # synthetic: a 252-day year
)
print("stitched OOS sharpe:", round(wf.stitched_sharpe, 3), wf.threshold_stability)
print(wf.folds.to_pandas()[["fold", "oos_start", "q", "is_sharpe", "oos_sharpe"]].round(2).to_string())
```

```text
in-sample choice: {'sign': -1, 'q': 0.85, 'sharpe': 0.13639785486895956, 'smoothed': 0.21838472340251922}
stitched OOS sharpe: 0.01 {'q_mean': 0.6375000000000001, 'q_std': 0.31099638261561824, 'q_range': 0.75, 'sign_agreement': 1.0, 'n_changes': 3}
   fold                 oos_start     q  is_sharpe  oos_sharpe
0     0 2023-02-09 00:00:00+00:00  0.85       0.14       -0.46
1     1 2023-10-19 00:00:00+00:00  0.80       0.29        0.74
2     2 2024-06-27 00:00:00+00:00  0.10       0.29       -0.36
3     3 2025-03-06 00:00:00+00:00  0.80       0.43        0.05
```

The metric is the Sharpe ratio of the filtered returns with time out of the market counted as zero, so a filter cannot win by trading less. The selected threshold jumps between 0.10 and 0.85 across folds (`q_range` 0.75) and the stitched out-of-sample Sharpe is 0.01. That instability is a warning sign.

Finally, compare the filter with random filters that have the same exposure and the same spell lengths:

```python
mask = vq.filter_mask(score, sign=sel["sign"], q=sel["q"], hysteresis=0.05, min_duration=5)
position = [False] + mask[:-1]  # the position held on bar t uses the mask at t - 1
oos = slice(1500, 2500)
bench = vq.random_filter_benchmark(returns[oos], position[oos], n=1000, seed=0, preserve="spells")
print({k: round(bench[k], 3) for k in ("real_sharpe", "real_exposure", "percentile", "p_value")})
```

```text
{'real_sharpe': 0.437, 'real_exposure': 0.191, 'percentile': 60.7, 'p_value': 0.394}
```

The filter sits at the 61st percentile of 1,000 random filters (p = 0.39), so it is not distinguishable from random timing at 19% exposure. To count as evidence it would have to sit in the far right tail. A final untouched period is reserved for `vq.Holdout(...).evaluate(...)`, which allows exactly one evaluation.

## 7. Run the whole study from one config

`vietquant regime study` runs all of the above (ACF, indicators, rule-based and HMM regimes, persistence, per-regime performance for two strategies with filter, size and adapt variants, trade analysis and filter validation) and writes a self-contained dashboard.

```bash
vietquant regime study examples/lab/regime_study.json --html regimes.html
```

```text
Market regime study · synthetic index: IDX, 3000 bars
regimes: trend_quiet=31.6%, trend_volatile=15.5%, range_quiet=38.5%, range_volatile=14.4%
switches: 284 with hysteresis, 511 without; decision lag 14.5 bars
  trend_base             sharpe=0.32
  trend_filter           sharpe=0.05
  trend_size             sharpe=0.11
  trend_adapt            sharpe=0.32
  reversion_base         sharpe=-0.28
  reversion_filter       sharpe=-0.01
  reversion_size         sharpe=-0.12
  portfolio_static       sharpe=0.04
  portfolio_regime       sharpe=0.03
walk-forward OOS Sharpe: 0.18 over 5 folds
```

Open `regimes.html` in a browser. The switch counts match the ones you measured in step 3, because the config uses the same data and spec.

![Regime study dashboard](../assets/viz-regime.webp)

`--json` prints the summary as JSON and `--export DIR` writes every result table as CSV or Parquet. The same study is available interactively on the **Regimes** page of `vietquant app`.

## Avoid the look-ahead traps

Three mistakes produce regime filters that look good and cannot be traded:

- Using full-sample percentiles for thresholds (`full_sample=True`, flagged `look_ahead`) instead of rolling ones.
- Using smoothed HMM probabilities instead of filtered ones.
- Acting on a regime in the same bar that produced it, instead of lagging by `shift=1`.

Everything in this tutorial uses the causal defaults. The [guide](../regimes.md#4-look-ahead-traps) explains each trap.

## Next steps

- [Market regimes](../regimes.md): the full reference, including HMM regimes and position sizing.
- [Tutorial 3: Write a strategy](03-write-a-strategy.md): build your own strategy to gate.
- [Tutorial 4: Feature research](04-feature-research.md): indicators beyond the two used here.
- [Tutorial 7: R workflow](07-r-workflow.md): run the same regime workflow from R.
- [Visualization](../visualization.md) and [Configuration](../configuration.md): dashboards and the `regime` block.
