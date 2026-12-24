# Using VietQuant from R

The R package in [`r/vietquant`](../r/vietquant) wraps the Python kit through [reticulate](https://rstudio.github.io/reticulate/). You get data frames (tibbles when the tibble package is installed), S3 objects with `print`, `summary`, `plot` and `ggplot2::autoplot`, and the same HTML dashboards. The computation itself runs in Python.

## Install

```r
remotes::install_github("0xharryriddle/VietQuant@v0.4.0", subdir = "r/vietquant")
library(vietquant)
vq_install("r-vietquant", extras = "data")   # one-time: virtualenv with vietquant[data] 0.4.0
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
| Reinforcement learning | `vq_rl_envs()`, `vq_rl_agents()` (name, family, installed), `vq_rl_compare(env_id, config, policies, episodes, seed)`, `vq_rl_experiment(config, base_dir)` → `$summary`, `$tables`, `$payload`, `$agent`; `plot`, `autoplot` and `vq_dashboard()`. Both count `distinct_episodes`; a policy whose episodes all replay one path gets `NA` for its interval (and two such policies `NA` for the p-value of their difference), and `print` says why ([guide](rl.md)) |
| RL validation and search | `vq_rl_walk_forward(config, base_dir)` → `$folds`, `$comparison`, `$stitched` (`plot`, `autoplot`); `vq_rl_tune(config)` → `$trials`, `$best`, `$selection`; `vq_rl_marl(config)` → `$summary`, `$tables` |
| Venue rules | `vq_markets()`, `vq_market(id)`, `vq_price_limits(id, reference)`, `vq_trading_days(id, start, end)` ([guide](markets.md)) |
| Portfolio construction and risk | `vq_covariance(returns, method, ...)`, `vq_optimize(returns, method, mu, covariance, cov_options, constraints, ...)`, `vq_risk_contributions(returns, weights, covariance, cov_options)` ([guide](portfolio.md)) |
| Research methods | `vq_jump_regimes(df, symbol, n_states, jump_penalty, continuous, train_end, online)` (`print`, `plot`, `autoplot`), `vq_conformal_var(returns, level, gamma, window)`, `vq_conformal_intervals(predictions, actuals, alpha, gamma)`, `vq_forecast_compare(actual, a, b, horizon, loss)`, `vq_double_selection(test_assets, candidates, controls, ...)`, `vq_learn_portfolio(panel, signals, label, train_end, ...)`, `vq_rough_bergomi(n_steps, n_paths, hurst, ...)`, `vq_roughness(log_vol, max_lag)` ([guide](research-methods.md)) |
| Event runtime | `vq_node_run(config, base_dir)` → `$summary`, `$fills`, `$equity` (always a backtest; [guide](deployment.md)) |
| Experiment registry | `vq_experiments(path, kind, status, name, tag, metrics, limit)`, `vq_experiment(id, path)` ([guide](experiments.md)) |
| Parameter search | `vq_search_optimize(config, space, sampler, n_trials, objective, seed, ..., study)` → `$best_params`, `$best_score`, `$trials`; `vq_walk_forward_optimize(config, space, train, test, step, kind, purge, embargo, ...)` → `$folds`, `$oos`, `$oos_equity`, `$oos_metrics`, `$selection_percentile`, `$stability` ([guide](optimization.md)) |
| Event sampling, labels, bars | `vq_cusum_events(values, threshold, log)`, `vq_triple_barrier(df, symbol, events, target, pt, sl, vertical_bars, ...)`, `vq_information_bars(trades, kind, threshold, symbol, ...)`, `vq_frac_diff(x, d, thres, method)` ([guide](labels-and-bars.md)) |
| Model validation | `vq_cpcv(panel, features, label, n_groups, n_test_groups, horizon, embargo, ...)`, `vq_feature_importance(panel, features, label, ...)` ([guide](model-validation.md)) |
| Expressions and factor mining | `vq_expr(expr, data, ...)`, `vq_alpha360(data, window, ...)`, `vq_factor_mine(data, rounds, proposer, ...)` ([guide](expressions.md)) |
| Indicators and patterns | `vq_ta(name, df, symbol, ...)`, `vq_patterns(df, symbol, names)` ([guide](features.md)) |
| Allocation | `vq_mean_risk(returns, measure, objective, mu, constraints, ...)`, `vq_herc(returns, ...)`, `vq_nco(returns, ...)`, `vq_discrete_allocation(weights, prices, cash, lots, method, fees)` ([guide](portfolio-estimators.md)) |
| Event study and Monte Carlo | `vq_event_study(events, prices, benchmark, window, model, ...)`, `vq_montecarlo(returns, sims, bust, goal, method, seed, ...)` ([guide](analytics.md)) |
| HFT backtest | `vq_hft_run(config)` → `$stats`, `$equity`, `$fills` ([guide](hft.md)) |
| Strategy audit | `vq_audit_lookahead(config, base_dir, data, n_signals, ...)` → `$status`, `$biased_fields` ([guide](strategy-audit.md)) |
| VN futures | `vq_continuous_futures(contracts, roll, days_before, adjust)` → `$series`, `$rolls`; `vq_vn30f_settlement(data, kind, ...)` ([guide](derivatives.md)) |
| Catalogs | `vq_strategies()`, `vq_plugins()` |

Bars data frames use the columns `symbol`, `ts` (POSIXct UTC), `open`, `high`, `low`, `close` and `volume`.

## Configs from R lists

A config is a named list that converts to the JSON described in [configuration](configuration.md):

- A length-1 vector becomes a scalar, and a longer vector becomes an array.
- A named vector longer than one becomes an object: `c(value = 0.3, momentum = 0.7)` is `{"value": 0.3, "momentum": 0.7}`. A named scalar such as `quantile(x, 0.01)` or `p["fast"]` stays a number.
- Wrap a value in `I()` or `list()` to force an array. `symbols` and `values` are always arrays.
- Write decimals as strings (`initial_cash = "1000000"`) to keep them exact. Numbers are written with 17 significant digits, so Python reads the same double as R holds.
- `POSIXct`, `POSIXlt` and `Date` values become ISO-8601 UTC text, rounded to the microsecond. Where a function takes a time as text, it accepts ISO-8601 or any date `as.POSIXct()` reads (`"2021/06/30"`, `"2021-6-30 09:00"`); text without an offset is UTC.

```r
bt <- vq_backtest(list(
  data     = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 504, seed = 7)),
  strategy = list(name = "sma_crossover", params = list(fast = 10, slow = 40)),
  costs    = list(commission_bps = "3")
))
summary(bt)
ggplot2::autoplot(bt, "drawdown")
```

## Venue rules

`vq_markets()` lists the venue profiles of [markets](markets.md) as a data frame, with `suspended`, `suspended_from` and `halt_reason` for a market that ended (`vn.hnx`, whose shares moved to HOSE after 2026-12-23). Decimal quantities arrive as doubles; `vq_market(id)` keeps them as exact strings.

```r
vq_markets()[, c("id", "lot_size", "band_pct", "settlement_days", "commission_bps", "suspended_from")]
```

```text
# A tibble: 10 × 6
   id           lot_size band_pct settlement_days commission_bps suspended_from
   <chr>           <dbl>    <dbl>           <dbl>          <dbl> <chr>         
 1 crypto.perp   0.001      NA                  0           5    <NA>          
 2 crypto.spot   0.00001    NA                  0          10    <NA>          
 3 futures.cme   1          NA                  0           0    <NA>          
 4 fx.spot       1          NA                  2           0    <NA>          
 5 us.equity     1          NA                  1           0    <NA>          
 6 vn.hnx      100           0.1                2          15    2026-12-24    
 7 vn.hose     100           0.07               2          15    <NA>          
 8 vn.hose.etf 100           0.07               2          15    <NA>          
 9 vn.upcom    100           0.15               2          15    <NA>          
10 vn.vn30f      1           0.07               1           0.85 <NA>          
```

The price limits are rounded inward to the tick grid, and the calendar knows the exchange holidays (the Tet closure of 2025-01-27 to 2025-01-31 is missing below). A market without a daily band, such as `crypto.spot`, raises `vq_error`.

```r
vq_market("vn.hose")$ticks[[3]]            # lower bound and tick of the top step
vq_price_limits("vn.hose", 25350)
vq_trading_days("vn.hose", "2025-01-24", "2025-02-05")
```

```text
[1] "50000" "100"  
  floor ceiling 
  23600   27100 
[1] "2025-01-24" "2025-02-03" "2025-02-04" "2025-02-05"
```

## Portfolios

`returns` is a data frame with one numeric column per asset and one row per period (a `ts` column is ignored), or a numeric matrix. Returns are not computed from prices here, and missing values are an error. The example uses synthetic returns.

```r
set.seed(7)
n <- 500
market <- rnorm(n, 0, 0.008)
rets <- data.frame(
  EQ1 = market + rnorm(n, 0, 0.006),
  EQ2 = 0.8 * market + rnorm(n, 0, 0.010),
  EQ3 = rnorm(n, 0, 0.012),
  EQ4 = -0.2 * market + rnorm(n, 0, 0.005)
)
round(vq_covariance(rets, "ledoit_wolf") * 1e4, 3)
```

```text
       EQ1    EQ2    EQ3    EQ4
EQ1  0.992  0.633  0.018 -0.123
EQ2  0.633  1.588 -0.010 -0.056
EQ3  0.018 -0.010  1.518 -0.052
EQ4 -0.123 -0.056 -0.052  0.270
```

`vq_optimize()` estimates the covariance (`covariance = "sample"` by default, see `cov_options`), then runs the optimiser. The weights data frame carries the solver diagnostics in `attr(w, "allocation")`. `vq_risk_contributions()` splits the volatility by asset:

```r
w <- vq_optimize(rets, "risk_parity")
w
vq_risk_contributions(rets, w$weight)
```

```text
# A tibble: 4 × 2
  asset weight
  <chr>  <dbl>
1 EQ1    0.195
2 EQ2    0.138
3 EQ3    0.178
4 EQ4    0.489
# A tibble: 4 × 5
  asset weight marginal component contribution
  <chr>  <dbl>    <dbl>     <dbl>        <dbl>
1 EQ1    0.195  0.00536   0.00105        0.250
2 EQ2    0.138  0.00756   0.00105        0.250
3 EQ3    0.178  0.00587   0.00105        0.250
4 EQ4    0.489  0.00214   0.00105        0.250
```

`"mean_variance"` and `"max_sharpe"` need expected returns (`mu`, one value per asset, named or in column order); no historical mean is substituted. Constraints are a named list (`long_only`, `lower`, `upper`, `budget`, `cash`, `max_gross`, `current`, `turnover_penalty`); other arguments go to the optimiser (`risk_aversion`, `target_return`, `risk_free`, `budgets`, `linkage`). Per-asset values (`mu`, `lower`, `upper`, `current`, `budgets`) are matched by name when the vector is named, even with one element, and an unknown or missing name is an error; an unnamed vector is in column order.

```r
vq_optimize(rets, "max_sharpe",
            mu = c(EQ1 = 0.0004, EQ2 = 0.0007, EQ3 = 0.0003, EQ4 = 0.0002),
            constraints = list(upper = 0.4))
```

```text
# A tibble: 4 × 2
  asset weight
  <chr>  <dbl>
1 EQ1    0.186
2 EQ2    0.246
3 EQ3    0.168
4 EQ4    0.4  
```

## Event runtime

`vq_node_run(config)` runs a node config (the JSON of `vietquant live run`, see [deployment](deployment.md)) as a deterministic backtest through the event runtime. The mode is always `backtest`: paper and live sessions are not started from R, and a config that sets the live acknowledgement flag is rejected. `strategies` is an array, so one strategy is `list(list(...))`. Write decimals as strings. A backtest is a simulation, not evidence of tradable performance.

```r
node <- vq_node_run(list(
  mode = "backtest",
  account = list(currency = "USD", initial_cash = "100000"),
  replay = list(synthetic = list(symbols = c("AAA", "BBB", "CCC"), periods = 250, seed = 7,
                                 start = "2025-01-01T00:00:00+00:00", interval = "1d",
                                 venue = "SIM")),
  venue = list(type = "sim", commission_bps = "10", sell_tax_bps = "10", slippage_bps = "2"),
  strategies = list(list(name = "bar:sma_crossover",
                         params = list(fast = 10, slow = 40, gross = 0.9))),
  risk = list(max_order_notional = "200000", max_gross_exposure = "500000")
))
node
head(node$fills, 3)
tail(node$equity, 3)
```

```text
<vq_node_run> backtest: 750 events, 20 orders, 19 fills
equity 136328.94885  cash 5080.36885  fees 912.89115
# A tibble: 3 × 8
  ts                  client_order_id instrument side  price quantity   fee
  <dttm>              <chr>           <chr>      <chr> <dbl>    <dbl> <dbl>
1 2025-02-10 00:00:00 VQ-00000001     SIM:AAA    buy    79.2      378  29.9
2 2025-02-10 00:00:00 VQ-00000002     SIM:BBB    buy   114.       265  30.2
3 2025-02-10 00:00:00 VQ-00000003     SIM:CCC    buy   107.       275  29.5
# ℹ 1 more variable: liquidity <chr>
# A tibble: 3 × 2
  ts                   equity
  <dttm>                <dbl>
1 2025-09-05 00:00:00 137381.
2 2025-09-06 00:00:00 136008.
3 2025-09-07 00:00:00 136329.
```

`node$summary` is the run summary as a list. Money values in it (`cash`, `equity`, `fees`, `positions`) are strings and stay exact; the `fills` and `equity` data frames hold doubles.

## Experiment registry

`vq_experiments(path)` lists the runs of a [registry](experiments.md) as a data frame, newest first, with one `metric.<name>` column per logged metric. `vq_experiment(id, path)` returns one run (full id or unique prefix) with its config, params, metrics and artifacts. Both only read. Without `path` they use `$VIETQUANT_EXPERIMENTS` or `~/.vietquant/experiments.db`; set the variable before the first call into the package, because Python reads it once at start-up. Runs are written from Python (`log_backtest`, `track`) or `vietquant exp`:

```r
runs <- vq_experiments(tmp)       # tmp: a registry holding two logged backtests
as.data.frame(runs[, c("id", "name", "kind", "status", "tags", "metric.sharpe")])
vq_experiments(tmp, metrics = "sharpe>-0.3")$name
run <- vq_experiment(runs$id[1], tmp)
run$config$strategy$params$fast
```

```text
            id        name     kind status tags metric.sharpe
1 9bf65489831b sma fast=10 backtest     ok demo    -0.5306846
2 605acd1c9bcd  sma fast=5 backtest     ok demo    -0.1568922
[1] "sma fast=5"
[1] 10
```

Filters are `kind`, `status`, `name` (substring), `tag`, `metrics` (expressions such as `"sharpe>1"`) and `limit`. An explicit `path` that does not exist is an error, and the registry is never created by a read.

## Search, labels, factors and analytics

`vq_optimize()` is the portfolio optimiser, so the parameter search of [optimization](optimization.md) is `vq_search_optimize()`. Configs may carry the `execution` and `exits` blocks of [orders](orders.md); `vq_backtest()` passes them through, and the search can tune them with dotted names such as `"exits.stop_loss_pct"`.

```r
cfg <- list(
  data = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 300, seed = 5)),
  strategy = list(name = "sma_crossover", params = list(fast = 5, slow = 20)),
  exits = list(stop_loss_pct = "0.05")
)
space <- list(params = list(fast = list(type = "int", low = 3, high = 15),
                            slow = list(type = "int", low = 16, high = 60)),
              pairs = list(list("fast", "<", "slow")))
res <- vq_search_optimize(cfg, space, sampler = "tpe", n_trials = 20, seed = 1)
res$best_params
wf <- vq_walk_forward_optimize(cfg, space, train = 160, test = 60, n_trials = 8, seed = 1)
wf$oos_metrics$sharpe

bars <- vq_synthetic_bars("AAA", 400, 1)
events <- vq_cusum_events(bars$close, 0.03, log = TRUE)         # 1-based bar positions
labels <- vq_triple_barrier(bars, "AAA", events = events, vertical_bars = 10)
table(labels$label)

f <- vq_expr(c(mom = "Mean($close, 5) / Mean($close, 20) - 1"),
             vq_synthetic_bars(LETTERS[1:6], 200, 7))
attr(f, "expressions")$lookback
```

Search, walk-forward and mining wrappers take seeds, so a run is repeatable. Pass `study` (and `study_path`) to record every trial so the deflated Sharpe ratio counts them. `vq_search_optimize()`, `vq_walk_forward_optimize()` and `vq_audit_lookahead()` accept `data =` (a bars data frame), like `vq_backtest()`. The model wrappers `vq_cpcv()` and `vq_feature_importance()` need the `[ml]` extra (numpy, scikit-learn) in the Python environment and say so when it is missing. `vq_hft_run()` needs a Python `vietquant` whose `vietquant.hft` imports. Indicator and pattern outputs, expression values and fractional differences use `NA` for warm-up bars.

Numbers from Python that do not fit an R integer (epoch milliseconds or nanoseconds, such as the drawdown dates in `bt$summary$drawdowns`) arrive as doubles. A double holds a nanosecond count of today to within 128 ns, and `POSIXct` (seconds in a double) holds a time to within about 0.12 µs, so the `ts` columns of `vq_hft_run()` can differ from the exchange stamp by up to 0.25 µs; `vq_hft_run()` therefore also returns each stamp exactly, as text, in the column `ts_ns`. Positions and counters in results are numbered as in Python, from 0 (`trade_id`, `bin`, the `t` of the conformal tables, the `path` of `vq_cpcv()` and `vq_rough_bergomi()`, HMM and jump-model states); bar positions passed to or returned by `vq_cusum_events()` and `vq_triple_barrier(events = )` are 1-based.

## Errors

Errors from Python arrive as R conditions:

| Condition class | Raised for |
|---|---|
| `vq_config_error` | Invalid configs. |
| `vq_data_error` | Invalid bars. |
| `vq_error` | Every other Python exception. Also the parent class of the other two. |

Use `tryCatch(..., vq_config_error = function(e) ...)` to handle a specific class. The condition keeps the Python class name in `e$python_class` (for example `"LabConfigError"` or `"KeyError"`); the message starts with that name unless the exception is a VietQuant error, a `ValueError` or an `OSError`.
