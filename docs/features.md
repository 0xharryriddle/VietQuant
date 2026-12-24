# Features and factor research

`vietquant.features` turns bars into a feature panel, labels it with forward returns and evaluates factors. It is pure Python; convert the output with `.to_pandas()` or `.to_polars()` (`[data]` extra) when you want to model it with scikit-learn or similar.

```python
import vietquant as vq

panel = vq.compute_features(data, ["momentum:126:21", "rsi:14", "realized_volatility:21"],
                            horizons=(5, 21))
panel.columns   # symbol, ts, momentum_126_21, rsi_14, realized_volatility_21, fwd_ret_5, fwd_ret_21,
                # label_end_5, label_end_21

report = vq.factor_report(panel, "momentum_126_21", horizons=(5, 21), quantiles=5)
report.ic_summary.to_pandas()        # horizon, mean_ic, std_ic, ic_ir, t_stat, hit_rate, n_dates
report.quantile_returns.to_pandas()  # horizon, quantile, mean_return, count

train, test = vq.train_test_split_time(panel, test_size=0.2)   # gap defaults to 21
X = train.to_pandas()
```

## Leakage contract

- A feature at time `ts` uses only bars at or before `ts`.
- `fwd_ret_h` is the symbol's return from the close at `ts` to the close `h` bars later. It is a **label**: never use it as a feature.
- `label_end_h` is the timestamp of the bar that closes the label `fwd_ret_h` (`None` where the label is). `h` counts the symbol's own bars, so when a symbol is halted or suspended while others trade, its label closes more than `h` panel timestamps later. Keep these columns in the panel. `vietquant.ml.cv` with `horizon=h` (`purged_kfold`, `walk_forward_splits`, `combinatorial_purged`) and `fit_predict_walk_forward` read `label_end_h`, so training rows whose label reaches into a test fold are purged up to the label's real end; rows without a label may stay in the panel. Without the column, a horizon-only purge on a panel where a symbol has no row at a timestamp between its first and last rows reads a generic `label_end` column, where a `None` raises. With neither column, it raises `ValueError`. `label_end="label_end_21"` uses that column exactly as given, so every row needs a time (`dropna=True`).
- `train_test_split_time` splits by timestamp without shuffling and leaves `gap` timestamps out between the two sets. `gap` defaults to the largest `fwd_ret_<h>` horizon in the table (0 for a table without labels). When `gap` covers that horizon, it also drops the training rows whose known label ends (`label_end_<h>`) at or after the first test timestamp, so training labels cannot overlap the test period even for a halted symbol. If a symbol has a gap and a label has no `label_end_<h>` column, a generic `label_end` column stands in for it; without one, the default `gap` raises `ValueError` and an explicit one emits a `UserWarning`. A smaller explicit `gap` raises a `UserWarning`; give one only if you purge by `label_end` instead.
- `winsorize(table, column, lower, upper)` pools **all rows over all time** by default, so the clip levels include the test period if you run it before the split. Split first, or pass `by="ts"` to clip each date by its own quantiles.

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
| `universe=` | Per row date (in `tz`, default UTC), keep only symbols listed that day. A delisted symbol is in the panel before its delisting and absent after. Data symbols the universe does not know raise. Indicators still use each symbol's full history. Labels stay inside one security, as the backtest's positions do: they cross a venue transfer but not a delisting, a ticker change (`successor`) or an unexplained listing gap, where they are `None`; in the last bars before a `delist_value` the label is the return to that payoff (`-1.0` for a total loss), with `label_end_<h>` at the first bar of the data dated on or after the delisting. |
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

## Indicator breadth (`vietquant.features.ta`)

About 45 more TA-Lib / pandas-ta style indicators are panel specs and plain list functions. All are causal (tests truncate the future and compare) and return lists with `None` during warm-up; multi-output ones return tuples and get column suffixes in a panel.

| Group | Functions (panel suffixes) |
|---|---|
| Momentum | `roc` (percent), `rocp` (fraction), `williams_r`, `cci`, `aroon` (`up`, `down`), `aroon_osc`, `stoch_rsi` (`k`, `d`), `ultimate_oscillator`, `trix`, `kst` (`line`, `signal`), `coppock`, `fisher` (`fisher`, `trigger`), `dpo` |
| Moving averages | `dema`, `tema`, `t3`, `kama`, `hma`, `zlema`, `vwma`, `alma`, `linreg`, `linreg_slope`, `linreg_intercept`, `linreg_angle`, `standard_error_bands` (`mid`, `upper`, `lower`) |
| Volume | `ad_line`, `chaikin_osc`, `cmf`, `mfi`, `pvt`, `force_index`, `ease_of_movement` |
| Trend and range | `vortex` (`plus`, `minus`), `mass_index`, `donchian`, `keltner`, `choppiness`, `elder_ray` (`bull`, `bear`), `supertrend` (`line`, `direction`), `psar` (`sar`, `direction`), `ichimoku` (`tenkan`, `kijun`, `senkou_a`, `senkou_b`), `pivot_points` (`pp`, `r1`-`r3`, `s1`-`s3`) |
| Hilbert transform | `ht_dcperiod`, `ht_trendline` |

Causality choices: `ichimoku` returns the senkou spans already displaced forward (the cloud over bar `t` was computed at `t - displacement`) and has no chikou span; `dpo` is the causal form `close[t - (n // 2 + 1)] - SMA_n[t]`; `pivot_points` use the previous session only (`kind="classic"`, `"fibonacci"`, `"camarilla"`; give `session=` labels for intraday bars). `pivot_points` takes a text parameter, so use the mapping form: `{"function": "pivot_points", "kind": "fibonacci"}`.

```python
import vietquant as vq
from vietquant.features import ta

high, low, close = [11.0, 12.0, 13.0, 14.0, 13.5], [10.0, 11.0, 12.0, 13.0, 9.0], [10.5, 11.5, 12.5, 13.5, 10.0]
sar, direction = ta.psar(high, low)          # parabolic SAR, direction +1 long / -1 short
tenkan, kijun, span_a, span_b = ta.ichimoku(high, low, close, 2, 3, 4, 2)
panel_specs = ["cci:20", "mfi:14", {"function": "supertrend", "window": 10, "multiplier": 3.0}]
```

Parity with TA-Lib (0.8.3, checked with `uv run --no-sync --with "TA-Lib>=0.6" pytest tests/test_indicators_talib.py`): `roc`, `rocp`, `williams_r`, `cci`, `aroon`, `aroon_osc`, `mfi`, `ultimate_oscillator`, `trix`, `stoch_rsi` (%K), `dema`, `tema`, `t3`, `kama`, `linreg`, `linreg_slope`, `linreg_intercept`, `linreg_angle`, `donchian` (MAX/MIN), `ad_line`, `chaikin_osc` (ADOSC), `psar` (SAR), `ht_dcperiod` and `ht_trendline` equal TA-Lib to rounding wherever both are defined. `ht_dcperiod` is TA-Lib's smoothed, fractional period. `stoch_rsi` %K starts two bars earlier than TA-Lib's (which withholds it until %D exists). The remaining indicators have no TA-Lib equivalent (`ichimoku` is the causal displaced form; `dpo` the causal variant) and are checked against closed-form values. Without `talib` installed the parity tests are skipped.

Limits / not modelled: indicators are batch functions over lists, so a long panel is computed in pure Python (see the performance note above).

## Candlestick patterns (`vietquant.features.patterns`)

38 TA-Lib style `cdl_<name>` functions (`vq`-panel features too, e.g. `"cdl_engulfing"`): doji variants (`doji`, `dragonfly_doji`, `gravestone_doji`, `long_legged_doji`, `rickshaw_man`, `takuri`), `hammer`, `hanging_man`, `inverted_hammer`, `shooting_star`, `engulfing`, `harami`, `harami_cross`, `piercing`, `dark_cloud_cover`, `morning_star`, `evening_star`, `morning_doji_star`, `evening_doji_star`, `three_white_soldiers`, `three_black_crows`, `three_inside`, `three_outside`, `abandoned_baby`, `kicking`, `kicking_by_length`, `marubozu`, `closing_marubozu`, `belt_hold`, `spinning_top`, `high_wave`, `long_line`, `short_line`, `doji_star`, `matching_low`, `homing_pigeon`, `three_line_strike`, `tristar`.

Each returns `+100` (bullish), `-100` (bearish) or `0` per bar, reported on the bar that completes the pattern. Thresholds are TA-Lib's defaults (body long/short = the 10-bar average body, doji = 10% of the average range, very short shadow = 10% of the average range, near/far/equal = 20%/60%/5% of the 5-bar average range; the full table is in the module docstring). Signals start once 10 bars precede the pattern's first candle.

```python
from vietquant.features import patterns

o = [100.0] * 12 + [100.0]
h = [101.5] * 12 + [100.1]
low = [99.5] * 12 + [98.0]
c = [101.0] * 12 + [100.05]
print(patterns.cdl_dragonfly_doji(o, h, low, c)[-1])   # 100
print(patterns.detect_all(o, h, low, c, ["doji", "hammer"])["doji"][-1])
```

All 38 patterns were compared with TA-Lib 0.8.3 on 8,000 random gappy candles (`tests/test_indicators_talib.py`): signs agree on every bar after the warm-up. TA-Lib's `+/-200` strength is reported as `+/-100`. Look-backs are `9 + bars`, which can be longer than TA-Lib's, and patterns are heuristics with no statistical claim.

## Similarity search (`vietquant.features.similarity`)

`find_similar(series, query=None, window=None, k=5, metric="euclidean", band=None, as_of=None)` returns the `k` most similar past windows (`Match(start, end, distance)`). Metrics: `euclidean` (z-normalised), `pearson` (`1 - r`), `cosine` (raw), `dtw` (z-normalised, Sakoe-Chiba `band`). Only windows ending at or before `as_of` are searched; without `query`, the query is the last `window` bars and candidates end before it starts. `analog_forecast(prices, window, horizon, k)` gives the mean forward return of the `k` nearest past windows whose outcome is already known, usable as a leakage-free feature. Also `distance`, `dtw_distance`, `znorm`.

```python
from vietquant.features import similarity

series = [float((i * 7) % 11) for i in range(80)]
print(similarity.find_similar(series, window=11, k=2)[0])
print(similarity.dtw_distance([0, 1, 2, 1], [0, 0, 1, 2], band=1))
```

Limits: cost is quadratic in the series length (use `step`); no lower-bound pruning.

## Seasonality (`vietquant.features.seasonality`)

`seasonality(dates, returns, by)` gives per-bucket count, mean, median, std, hit rate and t-statistic for `by` in `month`, `weekday`, `turn_of_month` (last `tom_before` and first `tom_after` trading days, optional market `calendar`), `lunar_day`, `lunar_month`. `event_window_returns(dates, returns, events, before, after)` averages returns by trading-day offset around events or closure blocks; `holiday_blocks(holidays)` groups closure dates; `vn_event_dates(kind, first_year, last_year)` lists `tet`, `hung_kings`, `mid_autumn`, `lunar_1`, `lunar_15` dates from the Vietnamese lunar calendar. `expanding_seasonal_mean` is the leakage-safe feature (mean of earlier returns in the same bucket; `turn_of_month` needs a calendar).

```python
from datetime import date, timedelta
from vietquant.features import seasonality

dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(120)]
returns = [0.001 * d.month for d in dates]
print(seasonality.seasonality(dates, returns, "month")[0].mean)
print(seasonality.vn_event_dates("tet", 2024, 2025))
```

Limits: t-statistics assume independent observations and no multiple-testing correction; returns on the first day after a closure span the closure.

## Relative rotation (`vietquant.features.rotation`)

`rrg(prices, benchmark, window=14, momentum_window=5, smooth=1, method="pct")` returns, per asset, an `RRGSeries(ratio, momentum, quadrant)` (quadrants `leading`, `weakening`, `lagging`, `improving`); `rrg_tail` gives the recent path, `relative_strength` and `quadrant` are the building blocks. The JdK formulas are proprietary: `pct` and `zscore` are open approximations (see the module docstring), so compare quadrants, not numbers, with commercial charts.

```python
from vietquant.features import rotation

bench = [100.0 + i * 0.1 for i in range(60)]
asset = [b * (1 + 0.0004 * i * i / 10) for i, b in enumerate(bench)]
print(rotation.rrg({"A": asset}, bench, window=10)["A"].quadrant[-1])
```

## Streaming indicators (`vietquant.features.stream`)

`StreamSMA`, `StreamEMA`, `StreamRSI`, `StreamATR`, `StreamMACD`, `StreamBollinger`, `StreamStochastic`, `StreamADX` and the generic `StreamWindow(func, window)` (or `StreamWindow.from_batch(batch_fn, window)` for window-local batch indicators) take one bar at a time: `update(bar)` returns the value or `None`, with `ready`, `value`, `warmup`, `count`, `reset()` and `warm_up(history)`. A bar is a number (close), a mapping or object with `high`/`low`/`close`, or a `(high, low, close)` tuple. Values equal the batch functions at every bar (tests compare them to within rounding).

```python
from vietquant.features import stream

rsi = stream.StreamRSI(14)
rsi.warm_up([100 + (i % 5) for i in range(30)])
print(rsi.ready, rsi.update(103.0))
```

Limits: only the indicators above have streaming forms; others can use `StreamWindow` when they depend on a fixed window.

## Microstructure, entropy and turbulence features

Also panel specs (details and references in [model-validation.md](model-validation.md)): `roll_spread`, `corwin_schultz`, `becker_parkinson_vol`, `kyle_lambda_bars` (uses the tick-rule signed volume of the bars), `amihud_lambda`, `hasbrouck_lambda`, `vpin` (needs `bucket_volume`, e.g. `"vpin:50000:5"`) and `rolling_entropy` (of the one-bar log returns; parameters `window`, `encoder`, `kind`, `word`, `n_symbols`). `turbulence` is cross-sectional (it needs all symbols' returns at once), and the per-symbol panel registry cannot express that, so call `vietquant.features.turbulence.turbulence` directly.
