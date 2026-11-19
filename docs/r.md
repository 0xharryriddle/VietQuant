# Using VietQuant from R

The R package in [`r/vietquant`](../r/vietquant) wraps the Python kit through [reticulate](https://rstudio.github.io/reticulate/). You get data frames (tibbles when the tibble package is installed), S3 objects with `print`, `summary`, `plot` and `ggplot2::autoplot`, and the same HTML dashboards. The computation itself runs in Python.

## Install

```r
remotes::install_github("0xharryriddle/VietQuant", subdir = "r/vietquant")
library(vietquant)
vq_install("r-vietquant", extras = "data")   # one-time: virtualenv with vietquant[data]
vq_available()                               # TRUE
```

To use an existing Python ≥ 3.11 that already has `vietquant`, set `Sys.setenv(RETICULATE_PYTHON = "/path/to/python")` before the first call.

## Functions

| Task | Function |
|---|---|
| Backtest a config, or a data.frame of bars | `vq_backtest(config, data = NULL)` → `$summary`, `$equity`, `$weights`, `$orders`, `$fills`, `$trades`, `$positions` |
| Dashboards and reports | `vq_dashboard(x, file)`, `vq_tearsheet(x, file)`, `plot(x)`, `autoplot(x, "equity" \| "drawdown" \| "weights" \| "returns")` |
| Order book and market making | `vq_book(config, seed, duration)`, `vq_mm_eval(episodes, seed)` |
| Bars I/O | `vq_read_bars(path)`, `vq_write_bars(df, path)`, `vq_sql(query, database)`, `vq_resample(df, rule)`, `vq_synthetic_bars(symbols, periods, seed)` |
| Data quality | `vq_inspect(df)` → `$summary`, `$symbols`, `$issues`, `$coverage` |
| Features and factors | `vq_features(df, specs, horizons)`, `vq_factor_report(features, factor, horizons, quantiles)` |
| Market regimes | `vq_acf(df_or_returns, nlags, absolute)`, `vq_regimes(df, symbol, spec)`, `vq_hmm_regimes(df, symbol, n_states, features, train_end, probabilities)`, `vq_regime_persistence(labels)`, `vq_regime_performance(returns, labels)`; `plot` and `autoplot` for ACF, regimes and HMM probabilities |
| Trades and filter validation | `vq_trade_analysis(bt, risk, indicators)`, `vq_binned(table, x, y, bins)`, `vq_random_filter_benchmark(returns, mask, n, preserve)` |
| Regime study | `vq_regime_study(config, base_dir)` → `$summary`, `$tables`, `$payload`; works with `vq_dashboard()` ([guide](regimes.md)) |
| Reinforcement learning | `vq_rl_envs()`, `vq_rl_compare(env_id, config, policies, episodes, seed)`, `vq_rl_experiment(config, base_dir)` → `$summary`, `$tables`, `$payload`, `$agent`; `plot`, `autoplot` and `vq_dashboard()` ([guide](rl.md)) |
| Catalogs | `vq_strategies()`, `vq_plugins()` |

Bars data frames use the columns `symbol`, `ts` (POSIXct UTC), `open`, `high`, `low`, `close` and `volume`.

## Configs from R lists

A config is a named list that converts to the JSON described in [configuration](configuration.md):

- A length-1 vector becomes a scalar, and a longer vector becomes an array.
- Wrap a value in `I()` or `list()` to force an array. `symbols` and `values` are always arrays.
- Write decimals as strings (`initial_cash = "1000000"`) to keep them exact.

```r
bt <- vq_backtest(list(
  data     = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 504, seed = 7)),
  strategy = list(name = "sma_crossover", params = list(fast = 10, slow = 40)),
  costs    = list(commission_bps = "3")
))
summary(bt)
ggplot2::autoplot(bt, "drawdown")
```

## Errors

Errors from Python arrive as R conditions:

| Condition class | Raised for |
|---|---|
| `vq_config_error` | Invalid configs. |
| `vq_data_error` | Invalid bars. |
| `vq_error` | Everything else. Also the parent class of the other two. |

Use `tryCatch(..., vq_config_error = function(e) ...)` to handle a specific class.
