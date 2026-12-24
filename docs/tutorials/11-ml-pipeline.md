---
description: "Build a feature panel, train models with purged walk-forward validation, backtest a model-driven strategy and record the runs."
---

# Tutorial 11: A machine-learning pipeline

You build a feature panel, train models with purged walk-forward validation, evaluate the out-of-sample predictions with information coefficients (IC) and quantile returns, trade the predictions with the `ml_signal` strategy, record the runs in the experiment registry and reproduce one of them. At the end you run a parameter sweep on random prices to see how much a "best" Sharpe ratio is worth after you have tried many settings. The reference for the functions is `vietquant.ml`; the feature specs are in [Features and factors](../features.md).

**Prerequisites:** `pip install "vietquant[data,ml,fast] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (pandas, scikit-learn, LightGBM, numpy) or an editable install of the repo with those extras. Run the commands from the repository root, because the helper module `examples/tutorials/ml_data.py` is imported from there. The tutorial writes its files to a folder named `ml-demo/`, which you can delete at the end. About 40 minutes. All data is synthetic.

Run the numbered blocks in order, in one script or one session. Later blocks reuse names defined earlier.

## 1. Build a panel with a known answer

Random-walk prices contain nothing for a model to learn, so a correct pipeline run on them should find nothing. To check that the pipeline can also find something, you need a case where you know the answer. `examples/tutorials/ml_data.py` generates 20 synthetic equities, 1,260 daily bars each. With `signal=0.0025` it adds a slowly varying drift (an AR(1) with coefficient 0.95 and a standard deviation of 0.25% per day) to every symbol's returns. The drift is independent across symbols and hidden; only its past effect on prices is visible, which is what a momentum feature sees. With `signal=0` the data is plain random walk, the control case.

```python
import sys

sys.path.insert(0, "examples/tutorials")
import ml_data

import vietquant as vq
from vietquant import ml

FEATURES = ["momentum:126:21", "momentum:21:0", "rsi:14", "realized_volatility:21", "efficiency_ratio:20", "returns:1"]
planted_bars = ml_data.bars(signal=0.0025)
data = vq.MarketData.from_bars(planted_bars)
null_data = ml_data.universe(signal=0.0)

panel = vq.compute_features(data, FEATURES, horizons=(5,))
null_panel = vq.compute_features(null_data, FEATURES, horizons=(5,))
LABEL = "fwd_ret_5"
COLUMNS = [c for c in panel.columns if c not in ("symbol", "ts", LABEL, "label_end_5")]
print(panel.columns)
print(len(panel), "rows;", len(set(panel["ts"])), "timestamps;", len(set(panel["symbol"])), "symbols")
print(ml.available_models())
```

```text
('symbol', 'ts', 'momentum_126_21', 'momentum_21_0', 'rsi_14', 'realized_volatility_21', 'efficiency_ratio_20', 'returns_1', 'fwd_ret_5', 'label_end_5')
25200 rows; 1260 timestamps; 20 symbols
('ridge', 'lasso', 'elasticnet', 'linear', 'random_forest', 'gbr', 'logistic', …)
```

`fwd_ret_5` is the return from the close at `ts` to the close five bars later. It is the label, and the features at `ts` use only bars up to `ts`. `label_end_5` is the timestamp of the bar that closes the label; the splitters below read it, and it is not a feature, so `COLUMNS` leaves it out. Check the planted drift with a single factor report: does 21-day momentum rank symbols by their next five-day return?

```python
for name, pan in (("planted", panel), ("null", null_panel)):
    ic = vq.factor_report(pan, "momentum_21_0", horizons=(5,), quantiles=5).ic_summary.to_pandas().iloc[0]
    print(f"{name:8s} momentum_21_0: mean IC={ic.mean_ic:.3f}  t-stat={ic.t_stat:.1f}  dates={int(ic.n_dates)}")
```

```text
planted  momentum_21_0: mean IC=0.124  t-stat=17.7  dates=1234
null     momentum_21_0: mean IC=0.015  t-stat=2.0  dates=1234
```

The t-statistic of 2.0 on the control data comes from overlapping labels, not from a signal; section 4 returns to this.

## 2. Split in time, with purging

A label at time `t` is only known at `t + 5`, so a training row near the start of a test block has a label that overlaps the test period. The splitters remove those rows (purging) and optionally an embargo of rows right after a test block. Both split on timestamps, never on rows, so every symbol at one date falls on the same side. Five-fold purged cross-validation first:

```python
for split in ml.purged_kfold(panel, n_splits=5, horizon=5, embargo=5):
    print(f"fold {split.fold}: test {split.test_start:4d}-{split.test_end:4d}  train rows={len(split.train):5d}  test rows={len(split.test):5d}  purged={split.purged:3d}  embargoed={split.embargoed:3d}")
print("with horizon=0, fold 1 purges:", ml.purged_kfold(panel, n_splits=5, horizon=0)[1].purged, "rows")
```

```text
fold 0: test    0- 251  train rows=19960  test rows= 5040  purged=100  embargoed=100
fold 1: test  252- 503  train rows=19860  test rows= 5040  purged=200  embargoed=100
fold 2: test  504- 755  train rows=19860  test rows= 5040  purged=200  embargoed=100
fold 3: test  756-1007  train rows=19860  test rows= 5040  purged=200  embargoed=100
fold 4: test 1008-1259  train rows=20060  test rows= 5040  purged=100  embargoed=  0
with horizon=0, fold 1 purges: 0 rows
```

Purging removes the training rows whose label window overlaps the label window of a test row. Before the test block, those are the five timestamps whose labels reach into it; after the block, the five timestamps that start before the block's last label ends. Each side is five timestamps times 20 symbols, 100 rows, so a middle fold purges 200 rows and the first and last folds 100. The embargo then drops the next five timestamps (100 rows) after the last test label ends. With `horizon=0` nothing is purged, and the model would train on labels that already contain the test period's returns. K-fold validation trains on the future of some test blocks, which is fine for judging a model, but not for forecasting. For that, use expanding walk-forward splits, in which every model is trained only on the past:

```python
for split in ml.walk_forward_splits(panel, min_train=800, test_size=63, horizon=5, embargo=5):
    print(f"fold {split.fold}: test {split.test_start:4d}-{split.test_end:4d}  train rows={len(split.train):5d}  purged={split.purged}")
```

```text
fold 0: test  800- 862  train rows=15800  purged=200
fold 1: test  863- 925  train rows=17060  purged=200
fold 2: test  926- 988  train rows=18320  purged=200
fold 3: test  989-1051  train rows=19580  purged=200
fold 4: test 1052-1114  train rows=20840  purged=200
fold 5: test 1115-1177  train rows=22100  purged=200
fold 6: test 1178-1240  train rows=23360  purged=200
fold 7: test 1241-1259  train rows=24620  purged=200
```

The first model trains on the first 800 timestamps (minus the purged ones) and predicts the next 63; the training window grows with each fold. Pass `train_size` for a rolling window instead.

## 3. Train and predict out of sample

`fit_predict_walk_forward` refits a fresh model for each fold and predicts that fold's test block. A prediction for date `t` comes from a model fitted only on rows whose labels were known and embargoed before the block started, applied to the row's own features. Run Ridge and LightGBM on both datasets:

```python
import pandas as pd

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

WF = {"min_train": 800, "test_size": 63, "embargo": 5}
runs = {}
for dataset, pan in (("planted", panel), ("null", null_panel)):
    for model in ("ridge", "lightgbm"):
        runs[dataset, model] = ml.fit_predict_walk_forward(pan, COLUMNS, LABEL, ml.model_factory(model), **WF)

ridge = runs["planted", "ridge"]
folds = ridge.folds.to_pandas()
for column in ("train_end", "test_start", "test_end"):
    folds[column] = folds[column].dt.strftime("%Y-%m-%d")
print(folds.to_string(index=False))
print(ridge.importance.to_pandas().round(3).to_string(index=False))
```

```text
 fold  train_end test_start   test_end  train_rows  test_rows  purged  trained  abstained
    0 2020-02-29 2020-03-11 2020-05-12       13280       1260     200     True          0
    1 2020-05-02 2020-05-13 2020-07-14       14540       1260     200     True          0
    2 2020-07-04 2020-07-15 2020-09-15       15800       1260     200     True          0
    3 2020-09-05 2020-09-16 2020-11-17       17060       1260     200     True          0
    4 2020-11-07 2020-11-18 2021-01-19       18320       1260     200     True          0
    5 2021-01-09 2021-01-20 2021-03-23       19580       1260     200     True          0
    6 2021-03-13 2021-03-24 2021-05-25       20840       1260     200     True          0
    7 2021-05-15 2021-05-26 2021-06-13       22100        380     200     True          0
               feature  mean_importance  std_importance
         momentum_21_0            0.619           0.075
realized_volatility_21            0.126           0.026
             returns_1            0.121           0.095
   efficiency_ratio_20            0.106           0.036
       momentum_126_21            0.025           0.023
                rsi_14            0.003           0.002
```

`importance` is the mean and standard deviation over folds of each feature's share of importance (for Ridge, normalised absolute coefficients). Coefficients depend on feature scale, and RSI is in points while returns are fractions, so read the ranking loosely and standardise features inside your own factory. The planted drift shows up as a large weight on 21-day momentum, the feature that sees it.

## 4. Evaluate the predictions

`evaluate_predictions` scores the predictions against the realised label. `ic_pooled` is the Spearman correlation over all rows, `ic_cross_sectional` is the mean of the per-date correlations across symbols, which is the one that matters for ranking stocks, `hit_rate` is the share of correct signs, and `long_short_return` is the top-minus-bottom quintile five-day return:

```python
print(f"{'data':8s}{'model':10s}{'n':>6s}{'IC':>8s}{'IC(xs)':>8s}{'hit':>7s}{'L/S 5d':>9s}")
for (dataset, model), result in runs.items():
    ev = ml.evaluate_predictions(result.predictions, LABEL)
    print(f"{dataset:8s}{model:10s}{ev.n:6d}{ev.ic_pooled:8.3f}{ev.ic_cross_sectional:8.3f}{ev.hit_rate:7.3f}{ev.long_short_return:9.4f}")
```

```text
data    model          n      IC  IC(xs)    hit   L/S 5d
planted ridge       9100   0.023   0.111  0.526   0.0101
planted lightgbm    9100   0.027   0.074  0.528   0.0059
null    ridge       9100   0.011   0.008  0.526   0.0013
null    lightgbm    9100   0.029   0.024  0.525   0.0018
```

On the planted data, Ridge reaches a cross-sectional IC of 0.11 and LightGBM 0.07. On the control data both are close to zero. Ridge does better here because the planted signal is linear in the features, and a tree model needs more rows to find it. The pooled IC is much smaller than the cross-sectional one, because pooling mixes differences between symbols (which the model cannot predict) with differences within a date.

The per-date IC series and the quantile returns show the effect size:

```python
for dataset in ("planted", "null"):
    ev = ml.evaluate_predictions(runs[dataset, "ridge"].predictions, LABEL)
    ic = ev.report.ic_summary.to_pandas().iloc[0]
    quantiles = ev.report.quantile_returns.to_pandas().set_index("quantile").mean_return
    print(f"{dataset:8s} mean IC={ic.mean_ic:.3f}  IC IR={ic.ic_ir:.2f}  t-stat={ic.t_stat:.1f}  dates={int(ic.n_dates)}  hit={ic.hit_rate:.2f}")
    print("         mean 5-day return by prediction quintile:", [round(v, 4) for v in quantiles])
```

```text
planted  mean IC=0.111  IC IR=0.43  t-stat=9.2  dates=455  hit=0.68
         mean 5-day return by prediction quintile: [-0.0058, -0.0051, -0.001, 0.001, 0.0043]
null     mean IC=0.008  IC IR=0.03  t-stat=0.7  dates=455  hit=0.52
         mean 5-day return by prediction quintile: [-0.0036, -0.0012, -0.0044, -0.0022, -0.0024]
```

On the planted data the quintile returns rise from -0.58% to +0.43% over five days. Treat the t-statistic with care. Labels span five days and the dates are daily, so consecutive observations overlap and the statistic overstates significance by roughly a factor of the square root of five. The effect would survive that correction here, but state it as a ranking and not a p-value. On the control data there is no pattern across quintiles.

## 5. Trade the predictions

`ml_signal` is a backtest strategy that trades precomputed predictions. It reads a CSV with the columns `symbol,ts,prediction`, uses each prediction at exactly the bar it is stamped with, and orders fill at the next bar like any other order. In `rank` mode it holds the `top` highest-ranked symbols long and the `bottom` lowest short. It cannot tell whether predictions are honest, so give it only walk-forward output like the one above.

Write the predictions, the bars they were made from and a lab config into `ml-demo/`, and point the registry at a file there:

```bash
mkdir -p ml-demo
export VIETQUANT_EXPERIMENTS=ml-demo/experiments.db
```

```python
import csv
import json
from pathlib import Path

out = Path("ml-demo")
pred = ridge.predictions
with (out / "predictions.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["symbol", "ts", "prediction"])
    for symbol, ts, value in zip(pred["symbol"], pred["ts"], pred["prediction"], strict=True):
        writer.writerow([symbol, ts.isoformat(), f"{value:.8f}"])
with (out / "bars.csv").open("w", newline="") as f:
    vq.write_bars_csv(planted_bars, f)

cfg = {
    "title": "ml_signal (ridge, rank long/short) · planted synthetic equities",
    "data": {"csv": "bars.csv"},
    "strategy": {
        "name": "ml_signal",
        "params": {"predictions_file": "predictions.csv", "mode": "rank", "top": 5, "bottom": 5, "long_only": False},
    },
    "account": {"initial_cash": "1000000", "allow_short": True},
    "costs": {"commission_bps": "5"},
    "slippage": {"model": "fixed_bps", "bps": "2"},
}
(out / "backtest_ml_signal.json").write_text(json.dumps(cfg, indent=2) + "\n")
print(len(pred), "predictions written")
```

```text
9200 predictions written
```

<!-- file: ml-demo/backtest_ml_signal.json -->
```json
{
  "title": "ml_signal (ridge, rank long/short) \u00b7 planted synthetic equities",
  "data": {
    "csv": "bars.csv"
  },
  "strategy": {
    "name": "ml_signal",
    "params": {
      "predictions_file": "predictions.csv",
      "mode": "rank",
      "top": 5,
      "bottom": 5,
      "long_only": false
    }
  },
  "account": {
    "initial_cash": "1000000",
    "allow_short": true
  },
  "costs": {
    "commission_bps": "5"
  },
  "slippage": {
    "model": "fixed_bps",
    "bps": "2"
  }
}
```

The config buys the five symbols with the highest predictions and shorts the five with the lowest, at 95% gross exposure, with 5 bps commission and 2 bps slippage. Both `data.csv` and `predictions_file` are relative to the config's folder. Run it:

```python
run = vq.run_backtest_config(cfg, base_dir=out)
perf, trading = run.summary["performance"], run.summary["trading"]
print({k: round(perf[k], 3) for k in ("sharpe", "total_return", "volatility", "max_drawdown")})
print("fills:", run.summary["fills"], " turnover:", round(trading["turnover"], 1), " warnings:", list(run.result.warnings))
```

```text
{'sharpe': 1.281, 'total_return': 0.33, 'volatility': 0.066, 'max_drawdown': -0.118}
fills: 4878  turnover: 166.7  warnings: ['11 order(s) unfilled at end of data']
```

The CLI runs the same file: `vietquant lab backtest ml-demo/backtest_ml_signal.json --html ml.html`.

The statistics cover the whole 1,260 bars, including the first 800 on which there are no predictions and the strategy holds cash, so the volatility is lower than the strategy's volatility while invested. These bars fall on every day of the week and come from a file, so the run annualises with 365 periods a year ([the rule](../methodology.md#annualization)); `"analysis": {"periods_per_year": 252}` in the config would give a Sharpe ratio of 1.06. Turnover is high: the ranking changes daily and the strategy rebalances whenever it does. The result survives 7 bps of costs here, but check how it changes with your cost assumptions before you trust it.

## 6. Log the runs and reproduce one

Two runs go into the registry. The walk-forward evaluation is an `ml` run, recorded with `track`: its config, a fingerprint of the panel, its metrics and the predictions file as an artifact. The backtest is a `backtest` run, recorded with `log_backtest` together with the lab config:

```python
from vietquant.experiments import log_backtest, track

cv_config = {"model": "ridge", "features": FEATURES, "label": LABEL, **WF}
ev = ml.evaluate_predictions(pred, LABEL)
with track("ml", cv_config, name="ridge walk-forward", tags=["tutorial-11"], data=[panel]) as tracked:
    tracked.log_metrics(
        ic_cross_sectional=ev.ic_cross_sectional, ic_pooled=ev.ic_pooled, hit_rate=ev.hit_rate, long_short_5d=ev.long_short_return
    )
    tracked.log_artifact(out / "predictions.csv")
logged = log_backtest(run, cfg, name="ml_signal ridge", tags=["tutorial-11"], base_dir=out, artifacts=[out / "predictions.csv"])
print("cv_run", tracked.id)
print("backtest_run", logged.id, logged.status, round(logged.metrics["sharpe"], 3))
```

```text
cv_run cf955947ef5b
backtest_run 8e7c8a9a8a42 ok 1.281
```

Your ids differ from the printed ones; use yours below. List the registry and re-run the backtest from its stored config:

```bash
vietquant exp ls
```

```text
id            created (UTC)        kind      status  name                sharpe   secs        tags
8e7c8a9a8a42  2026-12-22 06:41:56  backtest  ok      ml_signal ridge     1.28145  -           tutorial-11
cf955947ef5b  2026-12-22 06:41:56  ml        ok      ridge walk-forward  -        0.00212096  tutorial-11
```

```bash
vietquant exp reproduce 8e7c8a9a8a42
```

```text
run 8e7c8a9a8a42: REPRODUCED
  metrics compared   35
  config hash match  True
  data match         True
```

`exp reproduce` re-runs the stored config and compares all 35 metrics. Only backtest, regime and RL runs can be re-run; asking it to reproduce the `ml` run fails with an error, because a model fit is not a config. If a file the run depends on changes, the metrics differ. To see that, flip the sign of every prediction, reproduce, and restore the file:

```python
rows = list(csv.reader((out / "predictions.csv").open()))
original = (out / "predictions.csv").read_text()
with (out / "predictions.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(rows[0])
    writer.writerows([s, ts, f"{-float(v):.8f}"] for s, ts, v in rows[1:])
```

```bash
vietquant exp reproduce 8e7c8a9a8a42 | head -8
```

```text
run 8e7c8a9a8a42: DIFFERS
  metrics compared   35
  config hash match  True
  data match         True
  DIFF alpha: stored=0.084642 rerun=-0.157974
  DIFF best_period: stored=0.0232986 rerun=0.0246443
  DIFF beta: stored=-0.00363459 rerun=0.00341721
  DIFF cagr: stored=0.0861676 rerun=-0.14824
```

```python
(out / "predictions.csv").write_text(original)
```

```bash
vietquant exp reproduce 8e7c8a9a8a42 | head -1
```

```text
run 8e7c8a9a8a42: REPRODUCED
```

Note the first three lines: the config hash and the data fingerprint still match, because the fingerprint covers the bars and not the predictions file. The change is caught by the metrics and, at the strategy level, by the `predictions_sha256` parameter that `ml_signal` stores (see `vietquant exp show <id>`). A reproduction that matches proves the code, config and files still give the same numbers on this machine. It says nothing about other platforms.

## 7. Control for multiple testing

Every parameter you try raises the chance that the best result is luck. `vietquant.fast` evaluates a whole grid of parameter sets in one vectorised pass and prices the selection with the deflated Sharpe ratio (DSR). The DSR is the probability that the best Sharpe ratio exceeds what you would expect from the best of that many trials with no skill. Sweep a z-score reversion strategy over a grid of 75 parameter sets on the control data, where no strategy can have skill:

```python
from vietquant import fast

grid = {"window": [10, 20, 30, 40, 60], "entry": [1.0, 1.5, 2.0, 2.5, 3.0], "exit": [0.0, 0.5, 1.0]}
sweep = fast.sweep(null_data, "zscore_reversion", grid, costs_bps=5, slippage_bps=2, skip_invalid=True, periods_per_year=252)
table = sweep.table.to_pandas()
print(sweep.n_trials, "trials with a defined Sharpe;", len(table), "evaluated;", len(sweep.skipped), "skipped")
print(table.sort_values("sharpe", ascending=False).head(5)[["window", "entry", "exit", "sharpe", "total_return", "dsr"]].round(3).to_string(index=False))
print("median Sharpe:", round(table.sharpe.median(), 2))
print("expected best annual Sharpe from luck alone:", round(sweep.expected_max_sharpe * 252**0.5, 2))
print("sets with DSR above 0.95:", int((table.dsr > 0.95).sum()), "of", len(table))
```

```text
67 trials with a defined Sharpe; 70 evaluated; 5 skipped
 window  entry  exit  sharpe  total_return   dsr
     30    2.0   1.0   0.739         0.189 0.492
     20    2.0   0.5   0.708         0.223 0.465
     20    2.5   0.5   0.698         0.126 0.455
     20    2.5   0.0   0.664         0.236 0.426
     20    1.5   0.5   0.658         0.253 0.421
median Sharpe: 0.31
expected best annual Sharpe from luck alone: 0.75
sets with DSR above 0.95: 0 of 70
```

Five sets are invalid (entry equal to exit) and 70 are evaluated; 67 have a defined Sharpe ratio and count as trials. The best set has an annualised Sharpe ratio of 0.74, and a reader who sees only that number might call it a result. The sweep knows better: given that many trials with this much spread between them, the best Sharpe ratio you would expect from luck alone is 0.75, so the DSR of the best set is 0.49, nowhere near 0.95, and no set clears that bar. The same check on a strategy with real skill would show a Sharpe ratio well above the luck benchmark. Neighbouring parameter sets are highly correlated and each counts as a trial, but their Sharpe ratios also differ little, which lowers the luck benchmark; on a dense grid the two effects roughly cancel, so the deflation is close to its nominal level, not conservative. The backtest summary's `probabilistic_sharpe` accounts for sample length and shape of the returns, but not for how many settings you tried; the DSR does.

Clean up the tutorial's files:

```bash
rm -r ml-demo
```

## What is and is not modelled

- **Leakage control:** features at `ts` use only bars up to `ts`. Splits are by time with purging and an optional embargo, and each walk-forward model sees only rows whose labels were known before its test block. The package tests that changing data after a date leaves earlier predictions unchanged.
- **Models:** regression on one label, with scikit-learn and LightGBM factories that are seeded and single-threaded, so reruns give the same predictions. There is no feature scaling, hyper-parameter search or classification; wrap those in your own factory.
- **Evaluation:** rank IC, quantile returns, hit rate and turnover on the predictions, with the overlap caveat for multi-day labels. `ml_signal` backtests include costs and slippage, and the sweep includes costs, but not lot sizes, participation limits or market rules.
- **Planted signal:** the control experiment tests the pipeline's plumbing. A hidden slow drift is a far easier problem than real returns, and the IC of 0.11 here has no bearing on what you can expect from real data.
- **Registry:** `ml` runs record metrics and artifacts for comparison but are not reproducible by `exp reproduce`. The fingerprint covers the inputs you pass, not every file a config reads.
- **Multiple testing:** the DSR treats the evaluated sets as independent trials, and covers only what you sweep. Models, features and thresholds that you tried by hand before the sweep are not counted.

## Next steps

- [Features and factors](../features.md): more feature functions and the factor report.
- [Tutorial 4: Feature research](04-feature-research.md): leakage tests and time-ordered splits in pandas.
- [Tutorial 10: Portfolio optimization](10-portfolio-optimization.md): turn predictions into risk-aware weights.
- [Configuration](../configuration.md#strategy): the `ml_signal` parameters.
- [Methodology](../methodology.md): selection bias and how to report results.
