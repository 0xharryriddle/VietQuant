# Model validation, structural breaks and microstructure features

Honest assessment of a model: combinatorial purged cross-validation (CPCV), out-of-sample feature importance, structural-break tests and bar-based microstructure, entropy and turbulence features. Everything is standard library except fitting models (`[ml]`: NumPy and scikit-learn). Every stochastic function takes a seed; rolling features at `t` use data up to `t` only.

Modules: `vietquant.ml.cv`, `vietquant.ml.importance`, `vietquant.stats.breaks`, `vietquant.features.{microstructure,entropy,turbulence}`. Import them by module path.

## Combinatorial purged CV (`ml.cv`)

Cut the timeline into `N` groups; test every choice of `k` groups. A training row is *purged* when its label window overlaps the label window of a test row (it reaches into a test group from before, or it starts after a test group no later than that group's last label end) and *embargoed* when it starts within `embargo` timestamps after that last label end. You get `C(N, k)` splits, each group is tested in `C(N-1, k-1)` of them, and the out-of-sample predictions stitch into `phi = C(N-1, k-1)` complete backtest paths, a distribution of out-of-sample results instead of one number. With `horizon=h` on a panel from `compute_features`, a label window ends at the row's `label_end_h` (at least `h` timestamps later), so the longer labels of a halted symbol are purged too; without that column, a panel where a symbol has no row at a timestamp between its first and last rows reads a generic `label_end` column, or is refused (see [experiments](experiments.md#purged-and-walk-forward-splits)).

| Function | Purpose |
|---|---|
| `combinatorial_purged(source, n_groups, n_test_groups, *, horizon=None, embargo=0, label_end=None, ts_col="ts")` | Yields `CombinatorialSplit` (a `Split` plus `groups`). `source` is a panel `Table`, `SampleWindows`, or a sample count (one sample per timestamp; `horizon` required). |
| `group_bounds(n_timestamps, n_groups)` | Inclusive ordinal bounds of the groups. |
| `cpcv_paths(n_groups, n_test_groups)` | `phi` paths, each a list of `(split_index, group)` in group order; every (split, group) pair is used once. |
| `cpcv_evaluate(source, fit_predict, metric, *, n_groups, n_test_groups, horizon, embargo, ...)` | Runs each split once, assembles each path, returns `CPCVResult` (`metrics`, `mean`, `std`, `paths`). `fit_predict(train_rows, test_rows)` returns one prediction per test row; `metric(rows, predictions)` scores a path. |
| `model_fit_predict(panel, features, label, factory)` | Builds a `fit_predict` from a model factory (needs `[ml]`). |

```python
import random
from datetime import UTC, datetime, timedelta
from vietquant.tables import Table
from vietquant.ml.cv import cpcv_evaluate, model_fit_predict
from vietquant.ml.models import model_factory

rng = random.Random(0)
xs = [rng.gauss(0, 1) for _ in range(200)]
panel = Table({"ts": [datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(200)],
               "x": xs, "y": [0.5 * x + 0.1 * rng.gauss(0, 1) for x in xs]})

def metric(rows, preds):                       # mean sign-aligned return of the path
    return sum(p * panel["y"][i] > 0 for i, p in zip(rows, preds)) / len(rows)

result = cpcv_evaluate(panel, model_fit_predict(panel, ["x"], "y", model_factory("linear")),
                       metric, n_groups=6, n_test_groups=2, horizon=3, embargo=2)
print(len(result.metrics), result.mean)       # 5 paths
```

Feed `result.metrics` of several candidates to the deflated Sharpe ratio or PBO. Limits: groups are contiguous blocks of the panel's own timestamps; the embargo is forward-only and counted from the last test label end; a test row whose features are missing gets `None` from `model_fit_predict` and your metric must handle it.

## Feature importance (`ml.importance`)

Scores are higher-is-better: `neg_mse`, `ic` (Spearman), `accuracy`, `log_loss` (negative loss; needs `predict_proba`). Importance = baseline score minus permuted score, averaged over repeats then splits; `std_err` is across splits. Pass splits from `purged_kfold`/`walk_forward_splits`.

| Function | Result |
|---|---|
| `mdi(model, features)` | `feature, importance, std_err` of a fitted tree ensemble (in-sample; normalised to sum 1). A bagged ensemble (random forest, bagging, voting) averages its members, stumps ignored, each member resolved by the same rules, and `std_err` is the error across members; a boosted model (gradient boosting, AdaBoost, LightGBM, XGBoost, `DoubleEnsemble`) weights each stage by its impurity decrease (total split gain for LightGBM and XGBoost models and their subclasses) and has no `std_err`; CatBoost and a raw `Booster` raise. |
| `clustered_mdi(model, features, clusters)` | `cluster, features, importance, std_err`, summed per tree within clusters. |
| `mda(panel, features, label, factory, *, splits, n_repeat=5, scoring="neg_mse", seed=0)` | Out-of-sample permutation importance per feature. |
| `clustered_mda(..., clusters, ...)` | Permutes each cluster's columns jointly. The permutation depends on `(seed, fold, repeat, cluster name)`, so duplicating a feature inside a cluster leaves its importance unchanged. |
| `sfi(panel, features, label, factory, *, splits, scoring)` | `feature, score, std_err`: model trained on one feature alone. |
| `feature_correlation(panel, features)` / `onc(corr, names, *, max_k, n_init, seed)` | Pearson matrix; optimal number of clusters (k-means on the correlation distance, silhouette quality, redo step). Returns `FeatureClusters` with `.as_mapping()`. |

```python
import random
from datetime import UTC, datetime, timedelta
from vietquant.tables import Table
from vietquant.ml.cv import purged_kfold
from vietquant.ml.importance import mda
from vietquant.ml.models import model_factory

rng = random.Random(0)
x1 = [rng.gauss(0, 1) for _ in range(200)]
panel = Table({"ts": [datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(200)],
               "x1": x1, "noise": [rng.gauss(0, 1) for _ in range(200)],
               "y": [0.5 * v + 0.1 * rng.gauss(0, 1) for v in x1]})
splits = purged_kfold(panel, 5, horizon=3, embargo=2)
print(mda(panel, ["x1", "noise"], "y", model_factory("linear"), splits=splits, seed=1))
print([(s.purged, s.embargoed) for s in splits])  # [(3, 2), (6, 2), (6, 2), (6, 2), (3, 0)]
```

Interpretation (oracle checked in tests): permuting a feature with linear weight `c` and variance `v` raises MSE by `2 c² v`; noise features score about 0 and can be slightly negative. Limits: MDA on strongly correlated features understates each (substitution effect), so cluster them; ONC is a heuristic and seeded, not exact; MDI is in-sample.

## Structural breaks (`stats.breaks`)

Pass log prices. Statistics are right-tailed: large positive = explosive.

| Function | Meaning |
|---|---|
| `adf_statistic(y, *, lags=0, model="constant")` | ADF t-ratio; `model` is `none`, `constant`, `trend` or `quadratic`. |
| `sadf(y, min_window=None, *, lags, model)` | Forward-expanding supremum ADF (Phillips-Wu-Yu), `BreakTest`. |
| `bsadf(...)` | Causal backward-supremum sequence per end point (what AFML calls SADF). |
| `gsadf(...)` | Supremum of `bsadf` (Phillips-Shi-Yu); `.index` dates the most explosive window end. |
| `chow_dickey_fuller(y, t0_frac=0.1)` | Supremum over break dates of the DF t-ratio after the break. |
| `cusum_ols(y, x=None, *, level=0.05)` | Brown-Durbin-Evans CUSUM of recursive residuals (levels 0.10/0.05/0.01), `CusumResult`. |
| `chu_stinchcombe_white(y, *, c_alpha)` | CUSUM on levels; `upper`/`lower` ratios above 1 / below -1 are breaks. |
| `simulate_critical_values(test, n, ...)` | Seeded random-walk critical values for `sadf`, `gsadf`, `chow_df`. |
| `csw_critical_constant(n, alpha=0.05, ...)` | Seeded calibration of `c_alpha`. |

```python
import random
from vietquant.stats.breaks import gsadf, simulate_critical_values

rng = random.Random(1)
y = [100.0]
for t in range(1, 160):
    y.append(y[-1] * (1.05 if 60 <= t < 100 else 1.0) + rng.gauss(0, 1))
res = gsadf(y, 20)
cv = simulate_critical_values("gsadf", 160, min_window=20, n_sim=30, seed=1, levels=(0.95,))
print(res.rejects(cv[0.95]), res.index)
```

Limits: critical values depend on `n`, window, lags and model, so simulate with your settings (the null is a Gaussian random walk; `n_sim` bounds tail accuracy). `c_alpha` has no default because the literature's 4.6 was not reproduced by our simulation. The Chow-type test has no constant: use log prices. Price-limit clipping (VN) distorts explosive-growth dynamics.

## Microstructure (`features.microstructure`)

All take plain sequences and return lists aligned to input (`None` for warm-up). `lock_mask` marks bars locked at floor or ceiling; pairs touching them are skipped by `corwin_schultz` and `becker_parkinson_vol` (a locked bar has H = L and corrupts both).

| Function | Notes |
|---|---|
| `tick_rule(prices)`, `signed_volume(close, volume)` | Sign from the last price change, zero change repeats. |
| `roll_spread(close, window=20)` | `2 sqrt(-cov(dp_t, dp_{t-1}))`; 0 (or `None`) when the covariance is not negative. Price units. |
| `roll_impact(close, dollar_volume, window)` | Roll spread over mean dollar volume. |
| `corwin_schultz(high, low, window=1, *, lock_mask, floor_zero)` | Relative spread; exact for constant `H = m + s/2`, `L = m - s/2`. |
| `becker_parkinson_vol(high, low, window=20, *, lock_mask)` | Spread-purged per-bar volatility. |
| `kyle_lambda_bars(close, signed_volume, window)`, `amihud_lambda(close, dollar_volume, window)`, `hasbrouck_lambda(...)` | Rolling regression slopes (through the origin by default). |
| `volume_buckets(...)`, `vpin(close, volume, bucket_volume, window=50, *, bvc=True, sigma=None)` | Flow toxicity in `[0, 1]`; bulk-volume classification `V * Phi(dp / sigma)` with causal rolling sigma, or tick rule when `bvc=False`. |

```python
from vietquant.features.microstructure import corwin_schultz, vpin
print(corwin_schultz([100.5] * 5, [99.5] * 5)[-1])          # 0.01
print(vpin([10, 11, 10, 11, 10, 11, 10], [0, 3, 5, 4, 4, 2, 6], 4.0, window=2, bvc=False)[-1])  # 0.5
```

Limits: these are proxies from daily OHLCV, not quotes; Roll and Corwin-Schultz assume a constant spread and no price-limit effects; `vpin` on daily bars splits each bar across buckets pro rata and its bulk classification is rough.

## Entropy (`features.entropy`)

Encoders: `encode_binary` (zero repeats the previous symbol), `encode_quantile(values, n_symbols, *, reference)`, `encode_sigma(values, step, *, reference)`. Estimators (bits per symbol): `plugin_entropy(msg, word=1)` (uniform `k` symbols give `log2 k`), `lempel_ziv_entropy`, `lempel_ziv_complexity`, `kontoyiannis_entropy(msg, window=None)`, dispatcher `entropy(msg, kind)`, and the causal `rolling_entropy(values, window, *, encoder, kind, ...)`.

```python
from vietquant.features.entropy import encode_binary, plugin_entropy
print(plugin_entropy(encode_binary([0.1, -0.2, 0.3, -0.1] * 50), word=4))  # 0.25: only two distinct 4-symbol words
```

Limits: plug-in is biased low unless `len(msg) >> k**word`; the LZ estimate overshoots for short random messages (compare equal lengths); quantile/sigma encodings fitted on the series look ahead unless you pass a training `reference`.

## Turbulence and absorption (`features.turbulence`)

`mahalanobis_sq(x, mean, cov, *, ridge=0.0)`; `turbulence(returns, window=252, *, min_periods, ridge)` scores each row against the mean and covariance of the **previous** `window` rows (the scored day is excluded); `absorption_ratio(returns, window=500, fraction=0.2, *, n_components, standardize, step)` is the variance share of the top eigenvectors of the trailing window including the current row. `returns` is a list of per-date asset rows.

```python
import random
from vietquant.features.turbulence import turbulence, absorption_ratio
rng = random.Random(0)
rows = [[rng.gauss(0, 0.01) for _ in range(4)] for _ in range(300)]
print(turbulence(rows, 100)[-1], absorption_ratio(rows, 100, n_components=1)[-1])
```

Limits: more assets than observations needs `ridge`; absorption ratio costs `O(N^3)` per evaluation (use `step`); price-limit clipped returns understate stress.
