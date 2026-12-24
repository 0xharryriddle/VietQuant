# Experiments and machine learning

Research produces many runs: each one a config, some code and some data. This guide covers two tools that keep that work honest. The **experiment registry** records every run with enough identity to re-run it and to tell when the result changed. The **ML kit** builds leakage-safe models on a feature panel and trades their out-of-sample predictions in the bar engine.

Everything below runs on synthetic data. The ML section needs the `ml` extra (`pip install "vietquant[ml] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`: numpy, scikit-learn, LightGBM). The registry uses only the standard library.

## 1. The experiment registry

The registry is one SQLite file with a `runs` table. Each operation opens its own short connection, so several processes can log to the same file. The location is `$VIETQUANT_EXPERIMENTS`, or `~/.vietquant/experiments.db`; `ExperimentStore(path)` and `vietquant exp --db PATH` override it. `ExperimentStore(path, create=False)` opens an existing file only and raises when it is missing, as `vietquant exp` does.

A run stores:

| Field | Content |
|---|---|
| `id`, `name`, `kind`, `created` | A random 12-digit hexadecimal id, a label, the kind (`backtest`, `regime`, `rl`, `ml`, `custom`) and the UTC creation time. |
| `config`, `config_hash` | The config as JSON and the SHA-256 of its canonical form (sorted keys, no NaN). The hash is of the JSON text, so equal numbers written differently give different hashes: `1` and `1.0`, or `0.1` and `Decimal("0.1")` (written as the text `"0.1"`). |
| `code_version` | The package version plus `+g<sha12>` for the git commit of the source tree, with `.dirty` when it has uncommitted changes. The suffix is added only when the imported package is `src/vietquant` of that git checkout: a wheel installed in a virtual environment inside another repository records the plain version. |
| `data_fingerprint` | A SHA-256 over the inputs you name: `MarketData`, a `Table`, a file, bytes or any JSON value. Empty when you name none. |
| `params`, `metrics`, `tags` | Free-form parameters, finite float metrics and tags. |
| `artifacts` | Files recorded by absolute path, size and SHA-256. They are not copied. |
| `status`, `duration_s`, `error` | `running`, `ok` or `failed`, the wall time and the exception message of a failed run. |

### Log a backtest

**Fingerprint migration.** `experiments.fingerprint` now hashes a versioned stream (`vietquant.fingerprint/2`), with separate input types and unambiguous field, row and input boundaries. The return type stays a SHA-256 hex string (or empty for no inputs). Previously, a close of 12 with volume 34 and a close of 123 with volume 4 could contribute the same bytes. Equal numbers hash alike whatever their written form: a bar volume of `1000`, `1000.0` or `1E+3`, and a table cell of `1000` or `1000.0`, give the same fingerprint, so a CSV and its Parquet copy match.

Keep the original files, run records and sealed cards. Old fingerprints are not comparable with new ones; a mismatch across versions alone does not show that prices changed. Recompute from original inputs and compare metrics and source files separately. Do not rewrite old seals or treat an old hash as a valid cache key. The bar fingerprint alone does not cover corporate actions, costs or the full execution environment.

`log_backtest(run, config, ...)` takes a finished `BacktestRun` and the config that made it. The data fingerprint hashes the bars that the run actually used. Metrics come from the summary: every `performance` key keeps its name, `trading` keys get a `trade_` prefix, and there are `probabilistic_sharpe`, `fills` and `orders`. `log_regime` fingerprints the bars the study ran on (`study.data`). `log_rl` stores the experiment's `data_fingerprint`: the `env` config together with what its environments read during the run, namely the bars of `env.config.data`, the lake files scanned for the `env.config.lake` window, and the `csv.path` and `files` of `env.config.node.replay` (in a directory, the `.jsonl` and `.jsonl.gz` recordings). Neither loads the data a second time, so a source whose bars change from one fetch to the next gives `data_match` `False` when the run is reproduced.

```python
import json
from pathlib import Path
import vietquant as vq
from vietquant.experiments import ExperimentStore, compare, log_backtest, reproduce, search, track

store = ExperimentStore()                      # $VIETQUANT_EXPERIMENTS or ~/.vietquant/experiments.db
config = json.loads(Path("examples/lab/backtest_portfolio.json").read_text())
runs = {}
for optimizer in ("min_variance", "risk_parity"):
    params = {**config["strategy"]["params"], "optimizer": optimizer}
    cfg = {**config, "strategy": {**config["strategy"], "params": params}}
    result = vq.run_backtest_config(cfg)
    r = runs[optimizer] = log_backtest(result, cfg, name=f"portfolio {optimizer}",
                                       tags=["portfolio", "demo"], store=store)
    print(r.name, r.status, round(r.metrics["sharpe"], 4), r.config_hash[:12], r.data_fingerprint[:12])
```

```text
portfolio min_variance ok 0.4909 1b3f914e9ead 87596a488f90
portfolio risk_parity ok 0.41 c276be1b3277 87596a488f90
```

Both runs share the data fingerprint and differ in the config hash, which is what you want from a comparison. Pass `duration_s=` if you time the run yourself; otherwise it stays empty. If the config reads relative files, pass `base_dir=` so that `reproduce` can find them again.

### Log anything else

`track` is a context manager for work that has no built-in logger. It stores the run as `running` on entry and finalises it as `ok`, or as `failed` with the error before re-raising it.

```python
with track("custom", {"idea": "cap weights at 30%"}, name="manual run", tags=["demo"],
           data=[{"universe": "EQ01-EQ06"}], store=store) as t:
    t.log_params(max_weight=0.3)
    t.log_metrics(score=1.25)

try:
    with track("custom", {"idea": "will fail"}, name="broken run", store=store):
        raise RuntimeError("boom")
except RuntimeError:
    pass
print([(r.name, r.status, r.error) for r in search({"status": "failed"}, store=store)])
```

```text
[('broken run', 'failed', 'RuntimeError: boom')]
```

The tracker also has `add_tags`, `set_data` and `log_artifact(path)`. Metrics must be finite numbers; a NaN or a string raises instead of being stored.

### Search and compare

`search(filters, store=, limit=)` returns runs newest first. The filter keys are `kind`, `status`, `name` (substring), `tag` (one or a list; all must be present), `config_hash`, `code_version` and `data_fingerprint` (prefixes), `since` and `until` (ISO times), `params` (exact equality) and `metrics`, a list of expressions such as `"sharpe>0.45"`. Runs that lack a metric never match it. `compare(run_ids)` returns a table with one row per field and one column per run, plus a `delta` column for two runs.

```python
best = search({"kind": "backtest", "tag": "portfolio", "metrics": ["sharpe>0.45"]}, store=store)
print([r.name for r in best])
a, b = runs["min_variance"].id, runs["risk_parity"].id
for row in compare([a, b], store=store).rows():
    if row["field"] in ("param.strategy.optimizer", "metric.sharpe", "metric.max_drawdown"):
        print(row["field"], row[a], row[b], row["delta"])
```

```text
['portfolio min_variance']
param.strategy.optimizer min_variance risk_parity None
metric.max_drawdown -0.18175300286200002 -0.269658585472192 -0.08790558261019199
metric.sharpe 0.4908537052238849 0.41000544085517493 -0.08084826436870995
```

### Reproduce

`reproduce(run_id)` re-runs the stored config, compares every stored metric within a relative tolerance (default `1e-9`) and writes nothing to the registry.

```python
report = reproduce(runs["min_variance"].id, store=store)
print(report.ok, report.compared, report.config_hash_match, report.data_match)
```

```text
True 35 True True
```

A match proves that the current code and data still give the same numbers on this machine. It says nothing about other platforms or library versions. A difference is reported per metric (`report.differences`), together with the stored and current `code_version`. Only `backtest`, `rl` and `regime` runs can be re-run; `ml` and `custom` runs raise. `report.data_match` is `None` when the stored fingerprint cannot be compared, and `report.data_note` says why: no fingerprint was stored, or an RL or regime run was logged by an older version that hashed only the data settings (such as `{"csv": "bars.csv"}`), not the bars. Log such a run again to compare its data.

## 2. From the command line

`vietquant exp` browses the same file ([reference](cli.md#vietquant-exp)):

```bash
vietquant exp ls --tag portfolio --metric 'sharpe>0.45'
vietquant exp show 226d08b72b28
vietquant exp compare 226d08b72b28 c70a14b38207
vietquant exp reproduce 226d08b72b28        # exit 1 if any metric differs
vietquant exp rm 522530db519c               # artifact files are kept
```

Add `--json` to `ls`, `show`, `compare` and `reproduce` for scripts.

## 3. Machine learning on a feature panel

The ML kit follows one rule: **a prediction for time `t` may only come from a model fitted on labels that were fully known before `t`**. A label such as `fwd_ret_5` is the return from `t` to `t + 5` bars, so a sample at `t` is not known until bar `t + 5`. Ordinary shuffled K-fold gives the model labels from the test period, and the cross-validated score becomes meaningless.

Start from a [feature panel](features.md):

```python
from datetime import UTC, datetime
import vietquant as vq
from vietquant.ml import (evaluate_predictions, fit_predict_walk_forward, model_factory,
                          purged_kfold, walk_forward_splits)

symbols = ["EQ01", "EQ02", "EQ03", "EQ04", "EQ05", "EQ06"]
_, bars = vq.synthetic_universe(symbols, start=datetime(2020, 1, 2, tzinfo=UTC), periods=700, seed=5)
data = vq.MarketData.from_bars(bars)
features = ["momentum_20_1", "rsi_14", "realized_volatility_20"]
panel = vq.compute_features(data, ["momentum:20:1", "rsi:14", "realized_volatility:20"], horizons=(5,))
print(panel.columns, len(panel))
```

```text
('symbol', 'ts', 'momentum_20_1', 'rsi_14', 'realized_volatility_20', 'fwd_ret_5', 'label_end_5') 4200
```

### Purged and walk-forward splits

Splits are by time, never by row: every symbol at one timestamp falls on the same side. `purged_kfold` cuts the timeline into contiguous blocks. For each block, it removes the training samples whose label window (from `t` to the close `horizon` bars of the sample's own symbol later) overlaps a test sample's label window (**purging**: before the block, and after it up to the block's last label end) and the `embargo` timestamps after that last label end, where serial correlation leaks backwards. `walk_forward_splits` starts the first test block at ordinal `min_train`, then moves forward `test_size` timestamps at a time with an expanding training set (or a rolling one with `train_size`).

```python
for s in purged_kfold(panel, 4, horizon=5, embargo=2):
    print(f"fold {s.fold}: train {len(s.train)} test {len(s.test)} purged {s.purged} embargoed {s.embargoed}")
for s in walk_forward_splits(panel, min_train=300, test_size=100, horizon=5):
    print(f"walk-forward {s.fold}: train {len(s.train)} test {len(s.test)} purged {s.purged}")
```

```text
fold 0: train 3108 test 1050 purged 30 embargoed 12
fold 1: train 3078 test 1050 purged 60 embargoed 12
fold 2: train 3078 test 1050 purged 60 embargoed 12
fold 3: train 3120 test 1050 purged 30 embargoed 0
walk-forward 0: train 1770 test 600 purged 30
walk-forward 1: train 2370 test 600 purged 30
walk-forward 2: train 2970 test 600 purged 30
walk-forward 3: train 3570 test 600 purged 30
```

Each split is a `Split` with row indices into the panel (`train`, `test`), the test interval and the counts of purged and embargoed rows. Here 30 rows are purged on each side of a test block that has a neighbour: 5 label bars times 6 symbols (the first and last folds have one side).

A label counts bars of its own symbol. When a symbol is halted or suspended while the others trade, its `fwd_ret_5` closes more than 5 panel timestamps later, and a window of `horizon` panel timestamps would cut it short: training rows whose label overlaps the test block would stay in. `horizon=5` therefore takes each row's real end from the panel's `label_end_5` column, with 5 timestamps as a floor. On a panel where every symbol trades every bar, as here, that is exactly the 5-timestamp window, so the splits above are unchanged. Rows without a label (`label_end_5` is `None`) keep the 5-timestamp window. Without `label_end_5`, a panel where a symbol has no row at a timestamp between its first and last rows reads a generic `label_end` column instead. A `None` in that column raises, because it cannot tell a row without a label from a missing end. A panel with neither column is refused with a `ValueError`. No other column (`t1`, or the `label_end_<k>` of another horizon) is used. Pass `label_end=` (a column with the time each label becomes known) when labels do not end a fixed number of bars later, such as triple-barrier labels; that column is used exactly as given, so every row needs a time and `horizon` is not used.

### Walk-forward prediction

`fit_predict_walk_forward` builds a fresh model for each fold, fits it on the purged training rows and predicts the following test block. Unless you pass `label_end=`, a `fwd_ret_<h>` label is purged by the panel's `label_end_<h>` as above, also when you pass a different `horizon` (which is then a floor). On a panel with a halted symbol, a row with a known label but no end raises. Only the features of each test row enter its prediction. `model_factory(name, **params)` returns a zero-argument callable for any name in `available_models()`: `ridge`, `lasso`, `elasticnet`, `linear`, `random_forest`, `gbr`, `lightgbm` and the families below. They are seeded and single-threaded, so a rerun gives identical predictions. Any callable that returns an object with `fit(X, y)` and `predict(X)` also works, for example a scikit-learn `Pipeline`.

```python
result = fit_predict_walk_forward(panel, features, "fwd_ret_5", model_factory("ridge", alpha=10.0),
                                  min_train=300, test_size=100)
print(result.predictions.columns, len(result.predictions))
for row in result.folds.rows():
    print(row["fold"], row["train_rows"], row["test_rows"], row["trained"], row["test_start"].date(), row["test_end"].date())
print(result.importance.to_pandas().round(3).to_string(index=False))
```

```text
('symbol', 'ts', 'fold', 'prediction', 'fwd_ret_5') 2400
0 1650 600 True 2020-10-28 2021-02-04
1 2250 600 True 2021-02-05 2021-05-15
2 2850 600 True 2021-05-16 2021-08-23
3 3450 600 True 2021-08-24 2021-12-01
               feature  mean_importance  std_importance
         momentum_20_1            0.506           0.243
realized_volatility_20            0.464           0.270
                rsi_14            0.030           0.033
```

`train_rows` is lower than the number of rows in the split because rows with a missing feature during warm-up are dropped. `importance` is the mean and standard deviation over folds of each feature's importance, with each fold normalised to sum to 1. For linear models it is `|coef|`, which is comparable only when the features share a scale. A large standard deviation, as here, means the ranking is unstable. The last 5 bars of the panel have no realised label yet; their predictions carry `None` as `fwd_ret_5` and `evaluate_predictions` skips them (2,370 of 2,400 rows are scored).

### Scaling, weights and classifiers

`fit_predict_walk_forward` also takes `scaler`, `sample_weight` and `recency_half_life`. A scaler (`"standard"`, `"robust"`, `"minmax"` for FreqAI's `[-1, 1]`, `"quantile"`, a `FeatureScaler(kind, clip=...)`, or a factory of objects with `fit`/`transform`) is fitted on the training rows of each fold only and applied to the train and test features. `sample_weight` is a panel column name or one weight per row, passed to `model.fit(X, y, sample_weight=w)`; `recency_half_life=h` multiplies each training weight by `0.5 ** (age / h)`, where `age` counts timeline bars before the test block.

A model with `predict_proba` is a classifier: its prediction is `P(label = 1)`. `binary_label(panel, "fwd_ret_5")` adds the 0/1 column `fwd_ret_5_up` (missing labels stay missing). Classifier names: `logistic`, `random_forest_clf`, `gbc`, `lightgbm_clf`, `xgboost_clf`, `catboost_clf`. Regressor names also include `xgboost`, `catboost` (optional packages, imported on use) and `quantile_gbr`, `quantile_linear`, `quantile_lightgbm`, which predict one quantile (`model_factory("quantile_gbr", quantile=0.9)`). A model that returns a non-finite value abstains: the row gets no prediction and `folds.abstained` counts it.

```python
from vietquant.ml import binary_label

labelled = binary_label(panel, "fwd_ret_5")
clf = fit_predict_walk_forward(labelled, features, "fwd_ret_5_up", model_factory("logistic"),
                               min_train=300, test_size=100, horizon=5, scaler="standard",
                               recency_half_life=200.0)
print(min(clf.predictions["prediction"]) > 0, max(clf.predictions["prediction"]) < 1)
```

```text
True True
```

### Sequence windows and deep models

`TSDataset(panel, features, label, step_len)` builds `(N, step_len, n_features)` windows: the `step_len` consecutive bars of one symbol ending at each sample. A window never crosses a symbol, never bridges a missing bar and, by default, holds only finite features. `ds.restrict(rows)` keeps the windows made entirely of allowed rows, and `ds.to_flat_panel()` returns a normal panel (columns `<feature>@<lag>`, lag 0 = the sample's own bar, plus the `label_end_<h>` of a `fwd_ret_<h>` label) that the walk-forward, purging and embargo handle unchanged. Windows skip the missing bars of a halted symbol, so that column is what keeps its labels purged to their real end.

`vietquant.ml.torch_models` (needs PyTorch, `vietquant[drl]`) provides `mlp`, `gru`, `lstm`, `alstm`, `tcn`, `transformer` and the `_clf` classifiers through `model_factory`. They are seeded, standardise inputs on the fitted rows, and stop early on a validation split taken from the end of the training rows (`val_fraction`, `val_gap`); the best-validation weights are restored.

```python
from vietquant.ml import TSDataset

ds = TSDataset(panel, features, "fwd_ret_5", step_len=10)
flat = ds.to_flat_panel()
deep = fit_predict_walk_forward(flat, ds.flat_features, "fwd_ret_5",
                                model_factory("gru", step_len=10, n_features=3, hidden=16,
                                              layers=1, epochs=10, batch_size=64),
                                min_train=300, test_size=100)
print(ds.X.shape[1:], len(deep.predictions) > 0)
```

```text
(10, 3) True
```

### Ensembles

`model_factory("average_ensemble", models=["ridge", "lightgbm"], weights=None)` averages member scores. `"stacking_ensemble"` fits a `meta` model (default ridge) on forward out-of-fold member scores: block `k` of the training rows is scored by members fitted on earlier blocks only. `"double_ensemble"` is a simplified DoubleEnsemble (Zhang et al., ICDM 2020, as in Qlib): `n_sub` sub-models, each trained with sample weights from the running ensemble's per-sample loss and on a feature subset chosen by shuffle importance (`base`, `n_sub`, `bins`, `decay`, `sample_ratio`, `enable_fs`). With `n_sub=1` it equals the base model exactly. It is a re-derivation, not a port, so its numbers differ from Qlib's.

```python
ens = fit_predict_walk_forward(panel, features, "fwd_ret_5",
                               model_factory("double_ensemble", base="ridge", n_sub=3),
                               min_train=300, test_size=100)
print(len(ens.predictions))
```

```text
2400
```

### Outlier gating

`dissimilarity_index(train, x)` is FreqAI's DI: the distance from each probe row to its nearest training row, divided by the mean pairwise training distance (the zero diagonal left out, as in FreqAI). `DIGate`, `IsolationForestGate` and `OneClassSVMGate` flag rows far from the training data; `gated_factory(base, gate)` wraps any model so it returns no prediction on flagged rows and drops detected outliers from training (unless that would drop more than `outlier_protection_pct`, default 30). Use a `scaler` so the features are comparable.

```python
from vietquant.ml import dissimilarity_index, gated_factory

print(dissimilarity_index([[-1.0], [1.0]], [[0.0], [1.0], [3.0]]).tolist())
gated = fit_predict_walk_forward(panel, features, "fwd_ret_5", gated_factory("ridge", "di", sigma=3.0),
                                 min_train=300, test_size=100, scaler="standard")
print(sum(gated.folds["abstained"]) >= 0)
```

```text
[0.5, 0.0, 1.0]
True
```

### Online retraining and the model registry

`RollingPlan(train_window, step, horizon, embargo)` fixes a rolling schedule. `OnlineManager(plan, panel, features, label, model_factory, registry=..., scaler=..., available_at=...)` runs it twice over: `simulate(start, end)` returns the same predictions as `fit_predict_walk_forward(min_train=train_window, test_size=step, train_size=train_window, ...)`, bit for bit; `routine(now)` is the live call and returns the predictions for rows that became visible since the last call, training a block's model once, from rows with `available_at <= now` only. `panel` may be a callable `now -> panel`. A `ModelRegistry(path)` stores each fitted pipeline under a SHA-256 of its training data and recipe, so fitting the same thing twice is a cache hit; models are pickles checked against their recorded hash, so use directories you trust.

```python
from vietquant.ml import ModelRegistry, OnlineManager, RollingPlan

plan = RollingPlan(train_window=300, step=100, horizon=5, embargo=1)
registry = ModelRegistry()
manager = OnlineManager(plan, panel, features, "fwd_ret_5", model_factory("ridge"), registry=registry)
history = manager.simulate()
live = manager.routine(max(panel["ts"]))
print(len(history.predictions), len(live) > 0, registry.fits)
```

```text
2400 True 4
```

The anchor of the block grid is the first timestamp of the data, so a live provider must return the history from the same origin. Publishing signals on the runtime bus is left to the caller.

### Evaluate before you trade

```python
evaluation = evaluate_predictions(result.predictions, "fwd_ret_5")
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in evaluation.to_dict().items()})
```

```text
{'n': 2370, 'ic_pooled': -0.0192, 'ic_cross_sectional': 0.0193, 'hit_rate': 0.4945, 'long_short_return': 0.0059}
```

`ic_pooled` is the Spearman correlation over all rows; `ic_cross_sectional` is the mean per-timestamp Spearman correlation (it needs at least 3 symbols per timestamp). `hit_rate` is the share of rows whose prediction has the sign of the label; for a 0/1 classifier, a hit is a probability above 0.5 on a label of 1. `long_short_return` is the mean forward return of the top quantile minus the bottom one, and `evaluation.report` holds the full [factor report](features.md#factor-report). On this synthetic noise, the information coefficients and the hit rate are indistinguishable from zero and 0.5, which is correct: there is nothing to find.

### Trade the predictions

The `ml_signal` strategy reads a CSV with the columns `symbol,ts,prediction`, so the predictions of any model, from any language, can be tested in the same engine and with the same costs. A prediction stamped `ts` is used at the bar at `ts` only, and the order fills at the next bar. Predictions at a time with no bar are never used.

```python
result.predictions.select("symbol", "ts", "prediction").to_csv("predictions.csv")
config = {
    "data": {"synthetic": {"symbols": symbols, "periods": 700, "seed": 5, "start": "2020-01-02T00:00:00Z"}},
    "strategy": {"name": "ml_signal", "params": {"predictions_file": "predictions.csv", "mode": "rank",
                                                  "top": 2, "bottom": 2, "long_only": False}},
    "account": {"initial_cash": "1000000", "allow_short": True},
    "costs": {"commission_bps": "3"},
    "slippage": {"model": "fixed_bps", "bps": "2"},
}
run = vq.run_backtest_config(config)
perf = run.summary["performance"]
print({k: round(perf[k], 3) for k in ("sharpe", "total_return", "max_drawdown")}, run.summary["trading"]["trades"], "trades")
```

```text
{'sharpe': -0.297, 'total_return': -0.086, 'max_drawdown': -0.168} 766 trades
```

`mode="rank"` goes long the `top` highest and short the `bottom` lowest predictions of each timestamp, dollar-neutral when `bottom > 0`. `mode="threshold"` takes each symbol on its own: long above `threshold`, short below `-threshold` unless `long_only`. The parameters are listed in the [configuration reference](configuration.md). The same run is available as [`examples/lab/backtest_ml_signal.json`](../examples/lab/backtest_ml_signal.json), with the predictions in [`examples/lab/ml_predictions.csv`](../examples/lab/ml_predictions.csv).

The strategy has no way to tell whether the predictions are honest. Feed it walk-forward output, not in-sample fits. A negative Sharpe ratio, as here, is what a noise model costs after fees. A rank portfolio that rebalances daily on noisy predictions trades a lot (766 trades in 700 bars), so costs matter more than the signal.

### Low-turnover and online signals

`mode="rank"` also takes two turnover controls, `buffer` (a hysteresis band) and `max_turnover` (a cap on the traded fraction of the book per rebalance), and `vietquant factor topn` compares them with `topk_drop` and a daily rank on the same predictions, after costs and against an index: see [Top-N picks after costs](topn-costs.md).

`mode="topk_drop"` is Qlib's `TopkDropoutStrategy`: hold `top` names at weight `gross / top` and, each scoring bar, replace at most `n_drop` of the held names that rank worst among the held names and the best new candidates. Turnover is capped at `2 * n_drop / top` of the book per bar and is zero while the ranking is static. `hold_bars` is the minimum number of bars between a buy's fill and the sell decision; set it to at least the market's settlement days (VN equities T+2: `hold_bars=2`, which is not verified against the source; keep it configurable). With `only_tradable` (default) a buy is skipped when the current bar is locked up (open = high = low = close above the previous close) and a sell when it is locked down; the engine still applies the real venue state at execution. Other keys: `method_buy="random"`, `method_sell="random"` with `seed`, and `rebalance_every`.

`signal_source="online"` with `online=OnlineManager(...)` (Python API) retrains on schedule inside the backtest and trades the rows stamped at each bar. `prediction="probability"` reads predictions as `P(up)`: `threshold` mode sizes positions by the López de Prado bet size `erf(z / sqrt(2))`, `z = (p - 0.5) / sqrt(p (1 - p))`, rounded to `size_step`; `topk_drop` buys only names with `p > 0.5` and sizes buys by the same formula.

```python
from decimal import Decimal

from vietquant.ml import MLSignalStrategy
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest

preds = history.predictions
topk = MLSignalStrategy(preds, mode="topk_drop", top=3, n_drop=1, hold_bars=2)
instruments, _ = vq.synthetic_universe(symbols, start=datetime(2020, 1, 2, tzinfo=UTC), periods=700, seed=5)
res = run_backtest(data, instruments, topk, BacktestConfig(initial_cash=Decimal(1_000_000)))
print(len(res.fills) > 0)
```

```text
True
```

### Record the experiment

Log the model evaluation and the backtest as two runs and compare them later:

```python
store = ExperimentStore()
with track("ml", {"model": "ridge", "alpha": 10.0, "features": features, "label": "fwd_ret_5",
                  "min_train": 300, "test_size": 100},
           name="ridge walk-forward", tags=["ml", "demo"], data=[panel], store=store) as t:
    t.log_metrics(**{k: v for k, v in evaluation.to_dict().items() if v is not None})
    t.log_artifact("predictions.csv")
    saved = t.id
log_backtest(run, config, name="ridge long/short", tags=["ml", "demo"], store=store)
rec = store.get(saved)
print(rec.kind, rec.status, sorted(rec.metrics), rec.artifacts[0]["name"], rec.artifacts[0]["bytes"])
```

```text
ml ok ['hit_rate', 'ic_cross_sectional', 'ic_pooled', 'long_short_return', 'n'] predictions.csv 114865
```

The backtest run stores the SHA-256 of the predictions in `params` (`strategy.predictions_sha256`), so `vietquant exp reproduce` reports a difference if the file changes. In a lab config, a relative `predictions_file` (like every strategy parameter ending in `_file`) is resolved against the config file's directory, and the run records the resolved path.

## Limits

- The registry records identity, not content. A `.dirty` code version says that the tree had uncommitted changes, not what they were. Commit before a run you care about.
- Artifacts are referenced by path and hash. If you move or delete the file, the record keeps the hash but not the file.
- The data fingerprint covers only the inputs that you name. A backtest logged with `log_backtest` fingerprints the bars; an `ml` run fingerprints whatever you pass in `data=`.
- `reproduce` covers backtest, RL and regime runs. For the ML kit, rerun the notebook or script and compare the metrics yourself.
- The ML kit has no hyper-parameter search; put one in the factory and keep it inside the training window of each fold. Quantile models predict one quantile each. The xgboost and catboost factories are untested here when those packages are not installed. Deep models are CPU-only and rarely beat gradient boosting on universes as small as Vietnam's (an inference, not benchmarked); there are no graph or cross-sectional models. `OnlineManager` treats `available_at` as the time a row's features became known and purges labels by their `label_end_<h>` column (by `horizon` timeline bars on a panel without one); late rows for a timestamp that no other row has can shift its timeline.
- Cross-symbol label overlap is purged because splits are by time. Without a `label_end` column, label windows count panel timestamps. A halted symbol is detected only as a missing row between a symbol's first and last rows. If rows were dropped (`dropna`, a universe filter), a halt at the edge of a symbol's remaining rows goes unseen and its labels are under-purged. Keep the `label_end_<h>` columns of `compute_features`.
- A walk-forward score from one synthetic or real sample is one draw. Repeating it over many model and feature choices selects noise, so count your trials and apply the corrections in [methodology](methodology.md).

References: López de Prado (2018), *Advances in Financial Machine Learning*, chapter 7 (purging and embargo).
