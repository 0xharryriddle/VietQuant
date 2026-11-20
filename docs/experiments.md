# Experiments and machine learning

Research produces many runs: each one a config, some code and some data. This guide covers two tools that keep that work honest. The **experiment registry** records every run with enough identity to re-run it and to tell when the result changed. The **ML kit** builds leakage-safe models on a feature panel and trades their out-of-sample predictions in the bar engine.

Everything below runs on synthetic data. The ML section needs the `ml` extra (`pip install "vietquant[ml]"`: numpy, scikit-learn, LightGBM). The registry uses only the standard library.

## 1. The experiment registry

The registry is one SQLite file with a `runs` table. Each operation opens its own short connection, so several processes can log to the same file. The location is `$VIETQUANT_EXPERIMENTS`, or `~/.vietquant/experiments.db`; `ExperimentStore(path)` and `vietquant exp --db PATH` override it.

A run stores:

| Field | Content |
|---|---|
| `id`, `name`, `kind`, `created` | A random 12-digit hexadecimal id, a label, the kind (`backtest`, `regime`, `rl`, `ml`, `custom`) and the UTC creation time. |
| `config`, `config_hash` | The config as JSON and the SHA-256 of its canonical form (sorted keys, no NaN). |
| `code_version` | The package version plus `+g<sha12>` for the git commit of the source tree, with `.dirty` when it has uncommitted changes. |
| `data_fingerprint` | A SHA-256 over the inputs you name: `MarketData`, a `Table`, a file, bytes or any JSON value. Empty when you name none. |
| `params`, `metrics`, `tags` | Free-form parameters, finite float metrics and tags. |
| `artifacts` | Files recorded by absolute path, size and SHA-256. They are not copied. |
| `status`, `duration_s`, `error` | `running`, `ok` or `failed`, the wall time and the exception message of a failed run. |

### Log a backtest

`log_backtest(run, config, ...)` takes a finished `BacktestRun` and the config that made it. The data fingerprint hashes the bars that the run actually used. Metrics come from the summary: every `performance` key keeps its name, `trading` keys get a `trade_` prefix, and there are `probabilistic_sharpe`, `fills` and `orders`. `log_rl` and `log_regime` do the same for RL experiments and regime studies.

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
portfolio min_variance ok 0.4909 1b3f914e9ead ae630ffee24b
portfolio risk_parity ok 0.41 c276be1b3277 ae630ffee24b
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

A match proves that the current code and data still give the same numbers on this machine. It says nothing about other platforms or library versions. A difference is reported per metric (`report.differences`), together with the stored and current `code_version`. Only `backtest`, `rl` and `regime` runs can be re-run; `ml` and `custom` runs raise.

## 2. From the command line

`vietquant exp` browses the same file ([reference](cli.md#vietquant-exp)):

```bash
vietquant exp ls --tag portfolio --metric 'sharpe>0.45'
vietquant exp show 145ec9b44bb9
vietquant exp compare 145ec9b44bb9 1be31741fbf8
vietquant exp reproduce 145ec9b44bb9        # exit 1 if any metric differs
vietquant exp rm 89e43f166b61               # artifact files are kept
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
('symbol', 'ts', 'momentum_20_1', 'rsi_14', 'realized_volatility_20', 'fwd_ret_5') 4200
```

### Purged and walk-forward splits

Splits are by time, never by row: every symbol at one timestamp falls on the same side. `purged_kfold` cuts the timeline into contiguous blocks. For each block, it removes the training samples whose label window `[t, t + horizon]` overlaps the block (**purging**) and the `embargo` timestamps after the block, where serial correlation leaks backwards. `walk_forward_splits` starts the first test block at ordinal `min_train`, then moves forward `test_size` timestamps at a time with an expanding training set (or a rolling one with `train_size`).

```python
for s in purged_kfold(panel, 4, horizon=5, embargo=2):
    print(f"fold {s.fold}: train {len(s.train)} test {len(s.test)} purged {s.purged} embargoed {s.embargoed}")
for s in walk_forward_splits(panel, min_train=300, test_size=100, horizon=5):
    print(f"walk-forward {s.fold}: train {len(s.train)} test {len(s.test)} purged {s.purged}")
```

```text
fold 0: train 3138 test 1050 purged 0 embargoed 12
fold 1: train 3108 test 1050 purged 30 embargoed 12
fold 2: train 3108 test 1050 purged 30 embargoed 12
fold 3: train 3120 test 1050 purged 30 embargoed 0
walk-forward 0: train 1770 test 600 purged 30
walk-forward 1: train 2370 test 600 purged 30
walk-forward 2: train 2970 test 600 purged 30
walk-forward 3: train 3570 test 600 purged 30
```

Each split is a `Split` with row indices into the panel (`train`, `test`), the test interval and the counts of purged and embargoed rows. Here 30 rows are purged per fold: 5 label bars times 6 symbols. Pass `label_end=` (a column with the time each label becomes known) instead of `horizon` when labels do not end exactly `horizon` bars later.

### Walk-forward prediction

`fit_predict_walk_forward` builds a fresh model for each fold, fits it on the purged training rows and predicts the following test block. Only the features of each test row enter its prediction. `model_factory(name, **params)` returns a zero-argument callable for any name in `available_models()`: `ridge`, `lasso`, `elasticnet`, `linear`, `random_forest`, `gbr` and `lightgbm`. They are seeded and single-threaded, so a rerun gives identical predictions. Any callable that returns an object with `fit(X, y)` and `predict(X)` also works, for example a scikit-learn `Pipeline` with scaling.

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

### Evaluate before you trade

```python
evaluation = evaluate_predictions(result.predictions, "fwd_ret_5")
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in evaluation.to_dict().items()})
```

```text
{'n': 2370, 'ic_pooled': -0.0192, 'ic_cross_sectional': 0.0193, 'hit_rate': 0.4945, 'long_short_return': 0.0059}
```

`ic_pooled` is the Spearman correlation over all rows; `ic_cross_sectional` is the mean per-timestamp Spearman correlation (it needs at least 3 symbols per timestamp). `hit_rate` is the share of rows whose prediction has the sign of the label. `long_short_return` is the mean forward return of the top quantile minus the bottom one, and `evaluation.report` holds the full [factor report](features.md#factor-report). On this synthetic noise, the information coefficients and the hit rate are indistinguishable from zero and 0.5, which is correct: there is nothing to find.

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
- The ML kit fits regression targets only. To classify, pass a derived label column. It has no feature scaling or hyper-parameter search; put them in the factory, and keep any search inside the training window of each fold.
- Cross-symbol label overlap is purged because splits are by time, but the timeline comes from the panel's own timestamps: a timestamp missing for every symbol shortens real label windows. Use `label_end` when that matters.
- A walk-forward score from one synthetic or real sample is one draw. Repeating it over many model and feature choices selects noise, so count your trials and apply the corrections in [methodology](methodology.md).

References: López de Prado (2018), *Advances in Financial Machine Learning*, chapter 7 (purging and embargo).
