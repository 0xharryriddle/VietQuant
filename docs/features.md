# Features and factor research

`vietquant.features` turns bars into a feature panel, labels it with forward returns and evaluates factors. It is pure Python; convert the output with `.to_pandas()` or `.to_polars()` (`[data]` extra) when you want to model it with scikit-learn or similar.

```python
import vietquant as vq

panel = vq.compute_features(data, ["momentum:126:21", "rsi:14", "realized_volatility:21"],
                            horizons=(5, 21))
panel.columns   # symbol, ts, momentum_126_21, rsi_14, realized_volatility_21, fwd_ret_5, fwd_ret_21

report = vq.factor_report(panel, "momentum_126_21", horizons=(5, 21), quantiles=5)
report.ic_summary.to_pandas()        # horizon, mean_ic, std_ic, ic_ir, t_stat, hit_rate, n_dates
report.quantile_returns.to_pandas()  # horizon, quantile, mean_return, count

train, test = vq.train_test_split_time(panel, test_size=0.2, gap=21)
X = train.to_pandas()
```

## Leakage contract

- A feature at time `ts` uses only bars at or before `ts`.
- `fwd_ret_h` is the symbol's return from the close at `ts` to the close `h` bars later. It is a **label**: never use it as a feature.
- `train_test_split_time` splits by timestamp without shuffling and leaves `gap` timestamps out between the two sets. Set `gap` to at least your longest horizon, so that training labels cannot overlap the test period.

## Feature specs

Write specs as `"function:arg1:arg2"`, as `{"function": "sma", "window": 50, "name": "sma_50"}`, or as a `vq.FeatureSpec`. Output columns are named after the function and its arguments (`rsi_14`). Indicators that return several series get suffixes such as `macd_line`, `macd_signal`, `macd_hist` and `bollinger_20_pct_b`.

| Group | Functions |
|---|---|
| Returns and trend | `returns`, `log_returns`, `momentum` (lookback, skip), `sma`, `ema`, `wma`, `macd`, `drawdown` |
| Oscillators | `rsi`, `stochastic`, `bollinger`, `rolling_zscore` |
| Volatility and range | `realized_volatility`, `parkinson_volatility`, `garman_klass_volatility`, `atr`, `true_range` |
| Volume and liquidity | `obv`, `vwap_rolling`, `amihud_illiquidity` |
| Regime indicators | `atr_pct`, `efficiency_ratio`, `adx`, `variance_ratio` (horizon, window), `hurst`, `regression_slope`, `regression_r2`, `garch_vol` |
| Rolling rank | `percentile_rank:<feature spec>:<window>`, for example `percentile_rank:efficiency_ratio:20:252`: the share of the last `window` values at or below the current one |

Every function also works on plain lists. `vietquant.features.rsi(closes, 14)` returns a list aligned to its input, with `None` during warm-up. `rolling_std`, `rolling_beta` and `rolling_correlation` take their input series directly and are not panel specs.

Panel helpers: `cross_sectional_rank(table, column)` and `winsorize(table, column, lower, upper)` return new tables.

## Point-in-time inputs

```python
from zoneinfo import ZoneInfo
from vietquant.data.fundamentals import load_fundamentals_csv
from vietquant.data.universe import universe_from_csv

universe = universe_from_csv("listings.csv", "memberships.csv")
store = load_fundamentals_csv("fundamentals.csv")

panel = vq.compute_features(
    data, ["momentum:126:21"], universe=universe, index="VN30", tz=ZoneInfo("Asia/Ho_Chi_Minh"),
    fundamentals=store, fundamental_fields=["eps"],
)
```

| Parameter | Effect |
|---|---|
| `universe=` | Per row date (in `tz`, default UTC), keep only symbols listed that day. A delisted symbol is in the panel before its delisting and absent after. Data symbols the universe does not know raise. Indicators and labels still use each symbol's full history; only rows are filtered. |
| `index=` | With `universe`, keep only members of that index on the date instead of all listed symbols. |
| `fundamentals=`, `fundamental_fields=` | Add one float column per field: the value of the latest period announced at or before the row's `ts` (`None` before the first announcement). A restatement shows up only from its own `available_at`. Both must be given together. |

`cross_sectional_rank`, `winsorize` and `factor_report` accept the same `universe=`, `index=` and `tz=`, for panels built without them: non-member rows are dropped before ranks, clipping quantiles, ICs or quantile buckets are computed. `restrict_to_universe(table, universe, index=...)` does the filtering on its own.

A row's `ts` is its decision time, so a fundamental announced after the bar timestamp is not visible even if announced later the same day. Daily bars stamped at midnight therefore see yesterday's announcements only.

## Factor report

| Table | Content |
|---|---|
| `ic` | Spearman rank IC per date and horizon. |
| `ic_summary` | Mean, standard deviation, IR, t-statistic, hit rate and number of dates per horizon. |
| `quantile_returns` | Mean forward return per factor quantile. `summary["long_short_return"]` gives the top-minus-bottom spread. |
| `turnover` | Quantile membership turnover per date. |

Forward returns over `h > 1` bars overlap from one date to the next, so the IC t-statistic overstates significance for longer horizons. Read it as a ranking, not a p-value.

Performance: a panel of 50 symbols × 2,520 bars with 8 features (126,000 rows) took about one second, measured once on an Apple Silicon laptop.
