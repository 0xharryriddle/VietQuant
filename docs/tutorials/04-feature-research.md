---
description: "Build a leakage-safe feature panel, read a factor report and use time-ordered splits for feature and factor research."
---

# Tutorial 4: Feature and factor research

You build a leakage-safe feature panel, including regime indicators, test that no feature looks ahead, evaluate a factor with information coefficients (IC) and quantile returns, draw a rolling-IC chart as SVG, and split the panel in time for modeling in pandas.

**Prerequisites:** `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (pandas is used from step 3). About 25 minutes. All data is synthetic. The same workflow is available as a notebook in [`examples/notebooks/02_feature_research.ipynb`](../../examples/notebooks/02_feature_research.ipynb).

Run the numbered blocks in order, in one script or one session. Block 1 defines the data the others use.

## 1. Create data

Thirty synthetic equities, 1,260 daily bars each:

```python
from datetime import UTC, datetime

import pandas as pd
import vietquant as vq

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

instruments, bars = vq.synthetic_universe(
    [f"EQ{i:02d}" for i in range(30)], start=datetime(2018, 1, 1, tzinfo=UTC), periods=1260, seed=11
)
data = vq.MarketData.from_bars(bars)
```

To use your own bars, load them as described in [Your own data](02-your-own-data.md) and build `MarketData` the same way.

## 2. Compute a feature panel

`vq.compute_features` takes the data, a list of feature specs and the forward-return horizons to label with. A spec is `"function:arg1:arg2"`. This list mixes a trend factor, an oscillator, a volatility estimate and two regime indicators:

```python
specs = [
    "momentum:126:21",
    "rsi:14",
    "realized_volatility:21",
    "efficiency_ratio:20",
    "percentile_rank:efficiency_ratio:20:252",
]
panel = vq.compute_features(data, specs, horizons=(5, 21))
print(panel.columns)
print(len(panel), "rows")
```

```console
('symbol', 'ts', 'momentum_126_21', 'rsi_14', 'realized_volatility_21', 'efficiency_ratio_20', 'percentile_rank_efficiency_ratio_20_252', 'fwd_ret_5', 'fwd_ret_21', 'label_end_5', 'label_end_21')
37800 rows
```

Column names come from the function and its arguments. `fwd_ret_5` and `fwd_ret_21` are the forward-return labels, and `label_end_5` and `label_end_21` are the timestamps of the bars that close them. The two regime indicators are:

- `efficiency_ratio:20` is net price change over 20 bars divided by the sum of absolute bar changes. It is near 1 in a clean trend and near 0 in noise.
- `percentile_rank:efficiency_ratio:20:252` wraps another spec. It is the share of the last 252 values of the efficiency ratio at or below the current one, so it is 0.5 in a typical state and near 1 when the market is unusually trendy for that symbol.

The full list of functions is in [Features](../features.md#feature-specs); [Market regimes](05-market-regimes.md) uses the same indicators to classify market states.

`panel` is a table. `to_pandas()` converts it. Warm-up rows are `NaN`:

```python
df = panel.to_pandas()
print(df.dropna()[list(panel.columns[2:])].describe().T[["count", "mean", "std", "min", "max"]].round(3))
```

```console
                                           count    mean     std     min     max
momentum_126_21                          29040.0   0.038   0.207  -0.456   1.149
rsi_14                                   29040.0  50.777  12.025  13.459  91.583
realized_volatility_21                   29040.0   0.282   0.093   0.088   0.723
efficiency_ratio_20                      29040.0   0.224   0.164   0.000   0.965
percentile_rank_efficiency_ratio_20_252  29040.0   0.500   0.293   0.004   1.000
fwd_ret_5                                29040.0   0.002   0.043  -0.269   0.312
fwd_ret_21                               29040.0   0.011   0.087  -0.358   0.536
```

## 3. Know the leakage contract

Three rules keep research honest:

- A feature at time `ts` uses only bars at or before `ts`.
- `fwd_ret_h` is the return from the close at `ts` to the close `h` bars later. It is a **label**. Never use it as a feature.
- Splits are by time, never shuffled, with a gap at least as long as the longest horizon (step 7).

You can test the first rule instead of trusting it. Recompute the panel on bars truncated at an earlier date. If features only look backward, every feature value that exists in both panels is identical:

```python
cut_ns = sorted({b.ts_ns for b in bars})[800]
short = vq.MarketData.from_bars([b for b in bars if b.ts_ns <= cut_ns])
short_df = vq.compute_features(short, specs, horizons=(5, 21)).to_pandas()

both = df.merge(short_df, on=["symbol", "ts"], suffixes=("", "_short"))
for column in panel.columns[2:7]:
    diff = (both[column] - both[column + "_short"]).abs().max()
    print(f"{column:42s} max difference {diff}")
print(short_df.groupby("symbol").tail(1)[["symbol", "ts", "fwd_ret_5", "fwd_ret_21"]].head(2))
```

```console
momentum_126_21                            max difference 0.0
rsi_14                                     max difference 0.0
realized_volatility_21                     max difference 0.0
efficiency_ratio_20                        max difference 0.0
percentile_rank_efficiency_ratio_20_252    max difference 0.0
     symbol                        ts  fwd_ret_5  fwd_ret_21
800    EQ00 2020-03-11 00:00:00+00:00        NaN         NaN
1601   EQ01 2020-03-11 00:00:00+00:00        NaN         NaN
```

The features agree to the last bit. The labels at the cut are `NaN`, because the future they describe is not in the truncated data. Use this check on any feature you write yourself.

## 4. Evaluate a factor

`vq.factor_report` ranks symbols on a feature at each date and relates the ranking to forward returns:

```python
report = vq.factor_report(panel, "momentum_126_21", horizons=(5, 21), quantiles=5)
print(report.ic_summary.to_pandas().round(4))
print(report.quantile_returns.to_pandas().pivot(index="quantile", columns="horizon", values="mean_return").round(4))
print(report.summary["long_short_return"])
```

```console
   horizon  mean_ic  std_ic   ic_ir  t_stat  hit_rate  n_dates  p_value    skew  kurtosis
0        5  -0.0032  0.2225 -0.0142 -0.4786    0.4969     1129   0.6323  0.0272   -0.2567
1       21  -0.0174  0.2351 -0.0741 -2.4719    0.4474     1113   0.0136  0.2751   -0.2672
horizon       5       21
quantile                    
1         0.0033  0.0156
2         0.0026  0.0110
3         0.0025  0.0089
4         0.0024  0.0096
5         0.0025  0.0109
{'5': -0.0008042637107548022, '21': -0.004655812993567276}
```

Read the tables as follows:

- `mean_ic` is the average Spearman rank correlation between the factor and forward returns across dates. `ic_ir` is mean over standard deviation. `hit_rate` is the share of dates with positive IC. `p_value` is the two-sided t-test of a zero mean IC, and `skew` and `kurtosis` describe the spread of the daily ICs.
- `quantile_returns` is the mean forward return by factor quantile. A useful factor is monotonic from quantile 1 to 5.
- `long_short_return` is the top quantile minus the bottom.

Here the IC is near zero and the quantiles are not monotonic. That is the expected result for momentum on generated prices that carry no such effect, and it is a useful baseline for what "nothing" looks like. The t-statistic of $-2.47$ (p-value 0.0136) at 21 bars should not be read as significance: 21-bar forward returns overlap from one date to the next, which inflates the t-statistic and shrinks the p-value, because the test treats every date as independent. Treat them as a ranking, not as evidence. Everything here is a simulation and says nothing about tradable performance.

## 5. Use a regime indicator as a factor and as a condition

A regime indicator is an ordinary feature, so it can be evaluated like any other:

```python
rank_report = vq.factor_report(
    panel, "percentile_rank_efficiency_ratio_20_252", horizons=(5, 21), quantiles=5
)
print(rank_report.ic_summary.to_pandas().round(4))
```

```console
   horizon  mean_ic  std_ic   ic_ir  t_stat  hit_rate  n_dates  p_value    skew  kurtosis
0        5  -0.0006  0.1865 -0.0035 -0.1083    0.5203      984   0.9138 -0.0193   -0.1246
1       21   0.0175  0.1910  0.0918  2.8574    0.5021      968   0.0044  0.2137   -0.2322
```

It is also useful as a condition: does the momentum factor behave differently when the market is trending? Average the efficiency ratio across symbols per date, split the dates at its median, and compare the momentum IC on each side:

```python
ic = report.ic.to_pandas().query("horizon == 21").set_index("ts")["ic"]
efficiency = df.groupby("ts")["efficiency_ratio_20"].mean().reindex(ic.index)
trending = efficiency > efficiency.median()
print(f"mean IC, trending dates: {ic[trending].mean():.4f} ({trending.sum()} dates)")
print(f"mean IC, choppy dates:   {ic[~trending].mean():.4f} ({(~trending).sum()} dates)")
```

```console
mean IC, trending dates: -0.0286 (556 dates)
mean IC, choppy dates:   -0.0063 (557 dates)
```

`report.ic` is a per-date table (`ts`, `horizon`, `ic`), so any pandas grouping works on it. With real data, a difference between the two groups would be a hypothesis to test out of sample, not a finding; with this generated data both values are close to zero and the gap should be treated as noise. For a full regime workflow with labeled states and per-regime performance, see [Market regimes](05-market-regimes.md).

## 6. Chart the IC as SVG

`vietquant.viz.svg` renders self-contained SVG with no plotting dependency. Chart the 63-day rolling mean of the 21-bar IC:

```python
from vietquant.viz import svg

chart = svg.line_chart(
    {"IC (21d)": list(ic.rolling(63).mean())},
    list(ic.index),
    title="Rolling 63-day IC of momentum_126_21",
    y_format="{:.2f}",
)
chart.save("ic.svg")
print(chart.width, chart.height)
```

```console
720 360
```

Open `ic.svg` in a browser, or embed it in a Markdown report. In a notebook, evaluating `chart` as the last expression of a cell displays it. Other chart functions in the module include `bar_chart`, `histogram`, `heatmap` and `scatter`; see [Visualization](../visualization.md).

## 7. Split in time and hand off to pandas

`vq.train_test_split_time` splits by timestamp without shuffling. `gap` removes that many timestamps between the two sets, so a training label that looks 21 bars ahead cannot reach into the test period. It defaults to the largest `fwd_ret_<h>` horizon in the table, so the call below embargoes 21 timestamps; the panel also carries `label_end_<h>` columns for `vietquant.ml.cv`:

```python
train, test = vq.train_test_split_time(panel, test_size=0.2)
train_df, test_df = train.to_pandas(), test.to_pandas()
print("train", train_df["ts"].min().date(), "to", train_df["ts"].max().date(), train_df["ts"].nunique(), "dates")
print("test ", test_df["ts"].min().date(), "to", test_df["ts"].max().date(), test_df["ts"].nunique(), "dates")
print("all  ", df["ts"].nunique(), "dates")

features = ["momentum_126_21", "rsi_14", "realized_volatility_21", "efficiency_ratio_20"]
fit = train_df.dropna(subset=features + ["fwd_ret_21"])
X_train, y_train = fit[features], fit["fwd_ret_21"]
print(X_train.shape, y_train.shape)
```

```console
train 2018-01-01 to 2020-09-13 987 dates
test  2020-10-05 to 2021-06-13 252 dates
all   1260 dates
(25830, 4) (25830,)
```

The 987 training and 252 test dates leave 21 dates out of the 1,260. `X_train` and `y_train` can go straight into scikit-learn or any similar library. Fit on `train`, predict on `test`, and judge the model by its out-of-sample rank IC against `fwd_ret_21`. Choose features, hyperparameters and thresholds on the training period only; looking at the test period to adjust them turns it into training data.

## Next steps

- Turn a factor into a tradable rule: [Write a strategy](03-write-a-strategy.md).
- Classify and test market states: [Market regimes](05-market-regimes.md).
- Do the same work from R: [R workflow](07-r-workflow.md).
- Reference: [Features](../features.md), [Visualization](../visualization.md), [Methodology](../methodology.md).
