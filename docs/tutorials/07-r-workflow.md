---
description: "Run a backtest from an R list, plot and export it, audit it and repeat the research with the VietQuant R package."
---

# Tutorial 7: A research workflow in R

You run a backtest from an R list, plot and export it, audit and analyse your own bars, and carry out the regime workflow from [Tutorial 5](05-market-regimes.md) without leaving R. The computation happens in the Python package; R receives data frames and S3 objects.

**Prerequisites:** R ≥ 4.1 with `remotes`, `reticulate`, `jsonlite`; `ggplot2` and `tibble` are optional but used below. Python ≥ 3.11 for the virtualenv. About 25 minutes.

## 1. Install and connect

Install the R package, then let it create a virtualenv with the Python kit:

```r
remotes::install_github("0xharryriddle/VietQuant", subdir = "r/vietquant")
library(vietquant)
vq_install("r-vietquant", extras = "data")   # one-time: virtualenv with vietquant[data]
vq_available()                               # TRUE
```

`vq_install()` installs `vietquant` from the GitHub repository by default. Use `source` for a different location, for example a local checkout: `vq_install("r-vietquant", extras = NULL, source = "/path/to/VietQuant")` (the path is passed to pip as a `file://` URL). If you already have a Python ≥ 3.11 with `vietquant`, skip `vq_install()` and point reticulate at it before the first call into the package:

```r
Sys.setenv(RETICULATE_PYTHON = "/path/to/python")
library(vietquant)
vq_available()
#> [1] TRUE
```

## 2. Run a backtest from a list

A config is a named R list with the same keys as the JSON configs in [Configuration](../configuration.md). Length-1 vectors become scalars, `symbols` and `values` are always arrays, and decimals are best written as strings to keep them exact.

```r
bt <- vq_backtest(list(
  data     = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 504, seed = 7)),
  strategy = list(name = "sma_crossover", params = list(fast = 10, slow = 40)),
  costs    = list(commission_bps = "3")
))
bt
```

```text
<vq_backtest> sma_crossover
  504 bars, 2019-01-01 to 2020-05-18
  total return -16.67% | CAGR -8.73% | Sharpe -0.66 | max drawdown -24.30%
  34 fills | 16 round trips | final equity 833337.46
  note: Simulated results on caller-supplied or synthetic data; not evidence of tradable performance, venue rules or execution quality.
```

The result holds the data frames `summary`, `equity`, `weights`, `orders`, `fills`, `trades` and `positions`, with `POSIXct` (UTC) timestamps.

```r
head(bt$equity, 3)
```

```text
# A tibble: 3 × 8
  ts                  equity  cash benchmark gross_exposure net_exposure returns
  <dttm>               <dbl> <dbl>     <dbl>          <dbl>        <dbl>   <dbl>
1 2019-01-01 00:00:00    1e6   1e6  1000000               0            0      NA
2 2019-01-02 00:00:00    1e6   1e6  1008025.              0            0       0
3 2019-01-03 00:00:00    1e6   1e6  1013979.              0            0       0
# ℹ 1 more variable: drawdown <dbl>
```

All results here are simulations on synthetic data, not evidence of tradable performance.

## 3. Summarise and plot

`summary()` returns the metric tables as data frames:

```r
s <- summary(bt)
names(s)
s$performance[1:6, ]
```

```text
[1] "performance"  "significance" "trading"
        metric       value
1 total_return -0.16666254
2         cagr -0.08729224
3   volatility  0.12594897
4       sharpe -0.66203146
5      sortino -0.86943862
6       calmar -0.35921972
```

`plot(bt)` draws the equity curve with base graphics. With ggplot2 installed, `autoplot()` accepts `"equity"`, `"drawdown"`, `"weights"` or `"returns"`:

```r
ggplot2::autoplot(bt, "drawdown")
```

## 4. Write a dashboard

`vq_dashboard()` writes the same self-contained HTML dashboard as the CLI, and works offline. Use `open = FALSE` in scripts so that no browser starts.

```r
vq_dashboard(bt, "backtest.html", open = FALSE)
file.exists("backtest.html")
#> [1] TRUE
```

`vq_tearsheet(bt, "tearsheet.html")` writes a static, printable one-page report with inline SVG and no JavaScript.

## 5. Use your own bars

Bars are a data frame with the columns `symbol`, `ts` (`POSIXct`, UTC), `open`, `high`, `low`, `close` and `volume`. `vq_synthetic_bars()` creates test data in that format; `vq_read_bars()` and `vq_write_bars()` read and write CSV or Parquet.

```r
bars <- vq_synthetic_bars(c("AAA", "BBB"), periods = 200, seed = 11)
head(bars, 3)
```

```text
# A tibble: 3 × 7
  symbol ts                   open  high   low close  volume
  <chr>  <dttm>              <dbl> <dbl> <dbl> <dbl>   <dbl>
1 AAA    2019-01-01 00:00:00  76.8  79.6  76.6  77.8  837634
2 AAA    2019-01-02 00:00:00  77.8  78.2  76.2  76.9 1065461
3 AAA    2019-01-03 00:00:00  77.5  78.0  75.8  75.8 1746846
```

Pass them as `data`; the config then needs only a strategy:

```r
vq_backtest(list(strategy = list(name = "buy_and_hold")), data = bars)
```

```text
<vq_backtest> buy_and_hold
  200 bars, 2019-01-01 to 2019-07-19
  total return -3.01% | CAGR -3.80% | Sharpe -0.07 | max drawdown -21.97%
  2 fills | 0 round trips | final equity 969853.24
  note: Simulated results on caller-supplied or synthetic data; not evidence of tradable performance, venue rules or execution quality.
```

Audit bars before you trust them. Here five days are removed on purpose:

```r
quality <- vq_inspect(bars[-(40:44), ])
quality
head(quality$issues)
```

```text
<vq_quality> 395 rows, 2 symbols, 2019-01-01 to 2019-07-19 (1d)
  score 97.5/100 | ok | missing bars 5
  issues: gap=1
# A tibble: 1 × 5
  symbol ts                  kind  severity detail
  <chr>  <dttm>              <chr> <chr>    <chr>
1 AAA    2019-02-14 00:00:00 gap   warning  5 missing bar(s) between 2019-02-08…
```

`$summary`, `$symbols` and `$coverage` hold the other parts of the report. See [Data](../data.md) for the quality rules.

## 6. Features and factor reports

`vq_features()` computes feature specs per symbol and attaches forward returns for the horizons you ask for. `vq_factor_report()` then measures the information coefficient (IC) of one feature at each horizon.

```r
universe <- vq_synthetic_bars(LETTERS[1:8], periods = 300, seed = 5)
feats <- vq_features(universe, c("momentum:60:5", "rsi:14"), horizons = c(1, 5))
names(feats)
vq_factor_report(feats, "momentum_60_5", horizons = c(1, 5), quantiles = 4)
```

```text
[1] "symbol"        "ts"            "momentum_60_5" "rsi_14"
[5] "fwd_ret_1"     "fwd_ret_5"
<vq_factor_report> momentum_60_5
 horizon      mean_ic    std_ic       ic_ir     t_stat  hit_rate n_dates
       1 -0.012353058 0.3780768 -0.03267341 -0.5051186 0.4602510     239
       5 -0.009219858 0.3706435 -0.02487527 -0.3813307 0.4595745     235
```

The IC is close to zero with a t-statistic far below 2: this feature carries no information on random data, as it should. See [Features](../features.md) and [Tutorial 4](04-feature-research.md).

## 7. Market regimes

This part repeats [Tutorial 5](05-market-regimes.md) in R, on the same synthetic index (seed 21, three-times the default jump intensity).

```r
px <- vq_synthetic_bars("IDX", periods = 3000, seed = 21, jump_intensity = 3)
```

**Memory in returns and absolute returns.** `vq_acf()` accepts a bars data frame or a numeric vector; `autoplot()` draws the bars with their Bartlett bands.

```r
a <- vq_acf(px, nlags = 40)
b <- vq_acf(px, nlags = 40, absolute = TRUE)
head(b, 3)
cat(sum(a$acf < a$lower | a$acf > a$upper), sum(b$acf < b$lower | b$acf > b$upper), "\n")
ggplot2::autoplot(b)
```

```text
# A tibble: 3 × 6
    lag    acf   lower  upper q_stat  p_value
  <dbl>  <dbl>   <dbl>  <dbl>  <dbl>    <dbl>
1     1 0.0973 -0.0358 0.0358   28.4 9.64e- 8
2     2 0.0551 -0.0361 0.0361   37.6 6.95e- 9
3     3 0.0710 -0.0362 0.0362   52.7 2.10e-11
2 11
```

Two of 40 lags of raw returns lie outside the band, against 11 for absolute returns.

**Classify.** The spec is a named list of `RegimeSpec` fields; omitted fields use the Python defaults.

```r
spec <- list(volatility = "realized_vol", direction = "efficiency_ratio", percentile_window = 252,
             vol_quantile = 0.7, dir_quantile = 0.55, hysteresis = 0.05, min_duration = 5)
reg <- vq_regimes(px, "IDX", spec)
reg
plot(reg)   # price shaded by regime; autoplot(reg) gives a ggplot
```

```text
<vq_regimes> IDX
  3000 bars, 2855 classified, 284 switches
  range_quiet     38.49%
  range_volatile  14.40%
  trend_quiet     31.63%
  trend_volatile  15.48%
```

`reg$table` has one row per bar (`ts`, `close`, `ret`, `vol`, `direction`, `vol_pct`, `dir_pct`, `high_vol`, `trending`, `regime`). The label at bar *t* is known at the close of *t*, so lag it before you trade on it.

**Persistence and hysteresis.**

```r
single <- vq_regimes(px, "IDX", modifyList(spec, list(hysteresis = 0, min_duration = 1)))
cat(reg$n_switches, single$n_switches, "\n")
vq_regime_persistence(reg$table$regime)$durations
```

```text
284 511
# A tibble: 4 × 5
  regime         spells  mean median   max
  <chr>           <dbl> <dbl>  <dbl> <dbl>
1 range_quiet        95 11.6       8    50
2 range_volatile     52  7.90      7    23
3 trend_quiet        91  9.92      7    55
4 trend_volatile     47  9.40      6    25
```

**Returns by regime.** Pass labels lagged by one bar, so that each return is attributed to the regime known at the previous close:

```r
lagged <- c(NA, head(reg$table$regime, -1))
vq_regime_performance(reg$table$ret, lagged)
```

```text
# A tibble: 4 × 8
  regime          bars share ann_return ann_vol  sharpe hit_rate max_drawdown
  <chr>          <dbl> <dbl>      <dbl>   <dbl>   <dbl>    <dbl>        <dbl>
1 trend_quiet      903 0.316    -0.269    0.383 -0.703     0.476       -0.794
2 trend_volatile   442 0.155     0.202    0.432  0.469     0.489       -0.392
3 range_quiet     1098 0.385     0.0841   0.384  0.219     0.513       -0.423
4 range_volatile   411 0.144    -0.0121   0.450 -0.0268    0.487       -0.556
```

**Hidden Markov model.** `train_end` is a `POSIXct`, a `Date` or ISO text (UTC when the text has no offset, so `"2024-12-31"` is the same cut). The model is fitted up to it and only filtered (causal) afterwards:

```r
h <- vq_hmm_regimes(px, "IDX", n_states = 2, train_end = as.POSIXct("2024-12-31", tz = "UTC"))
h
```

```text
<vq_hmm_regimes> IDX: 2 states, features ret+vol
  filtered probabilities; fitted on 2172 bars up to 2024-12-31T00:00:00+00:00
      [,1]  [,2]
[1,] 0.985 0.015
[2,] 0.044 0.956
```

Never switch to `probabilities = "smoothed"` for trading; it uses the whole series.

**Trades and filter benchmark.** Back-test the bars you have, analyse the trades, and compare a "trade only in trending regimes" filter with random filters of equal exposure:

```r
bt <- vq_backtest(list(strategy = list(name = "sma_crossover", params = list(fast = 10, slow = 40)),
                       costs = list(commission_bps = "5")), data = px)
tr <- vq_trade_analysis(bt, "atr:14", list(er = "efficiency_ratio:20"))
nrow(tr)
vq_binned(tr, "er_entry", "r_multiple", bins = 4)

trending <- !is.na(reg$table$regime) & reg$table$regime %in% c("trend_quiet", "trend_volatile")
position <- c(FALSE, head(trending, -1))     # lag: the label at t-1 sets the position at t
vq_random_filter_benchmark(bt$equity$returns, position, n = 1000)
```

```text
[1] 41
# A tibble: 4 × 9
    bin      lo     hi     n   mean ci_low ci_high p_value significant_bh
  <dbl>   <dbl>  <dbl> <dbl>  <dbl>  <dbl>   <dbl>   <dbl> <lgl>
1     0 0.00223 0.0675    10  1.14  -0.579    2.90   0.209 FALSE
2     1 0.0675  0.132     10  0.261 -1.63     2.69   0.898 FALSE
3     2 0.132   0.235     10 -0.327 -1.89     1.72   0.682 FALSE
4     3 0.235   0.449     11  1.90  -2.67     9.44   0.687 FALSE
<vq_random_filter> 1000 random masks (spells)
  real Sharpe 0.04 | exposure 44.83% | percentile 25.3 | p = 0.7473
```

These are the same 41 trades and the same bins as in Tutorial 5. The filter sits at the 25th percentile of random filters, so it shows no skill beyond its exposure.

## 8. The whole study in one call

`vq_regime_study()` takes the same config as `vietquant regime study` and returns the summary, all result tables and the dashboard payload. A smaller config than the shipped example is enough; omitted keys use defaults.

```r
st <- vq_regime_study(list(
  data   = list(synthetic = list(symbols = "IDX", periods = 3000, seed = 21, jump_intensity = 3)),
  symbol = "IDX",
  spec   = spec,
  strategies = list(trend = list(name = "sma_crossover", params = list(fast = 10, slow = 40)))
))
st
names(st$tables)
st$summary$regimes$n_switches
vq_dashboard(st, "regimes.html", open = FALSE)
```

```text
<vq_regime_study> 15 tables: acf, indicators, indicator_lags, indicator_correlation, regimes, regime_share, persistence_transition, persistence_durations, persistence_spells, whipsaw, regime_performance, uses_returns, uses_summary, lookahead, lookahead_labels
[1] 284
```

`regimes.html` is the same dashboard shown in Tutorial 5.

![Regime study dashboard](../assets/viz-regime.webp)

## 9. Handle errors

Errors raised in Python arrive as R conditions with three classes: `vq_config_error` for invalid configs, `vq_data_error` for invalid bars, and `vq_error`, the parent of both, for every other Python exception. `e$python_class` keeps the name of the Python exception.

```r
res <- tryCatch(vq_backtest(list(data = 1, strategy = 2)), vq_config_error = function(e) e)
class(res)
conditionMessage(res)

res2 <- tryCatch(
  vq_backtest(list(strategy = list(name = "buy_and_hold")), data = data.frame(symbol = "A", close = 1)),
  vq_data_error = function(e) e
)
class(res2)
conditionMessage(res2)
```

```text
[1] "vq_config_error" "vq_error"        "error"           "condition"
[1] "data must be an object"
[1] "vq_data_error" "vq_error"      "error"         "condition"
[1] "missing timestamp column (expected 'ts' or 'timestamp')"
```

A handler for `vq_error` catches both specific classes.

## Next steps

- [R guide](../r.md): every exported function.
- [Tutorial 1: Your first backtest](01-first-backtest.md) and [Tutorial 5: Market regimes](05-market-regimes.md): the same concepts from Python and the CLI.
- [Tutorial 4: Feature research](04-feature-research.md): features and factor reports in depth.
- [Tutorial 6: Order books and market making](06-order-books-and-market-making.md): `vq_book()` and `vq_mm_eval()`.
- [Configuration](../configuration.md) and [Regimes](../regimes.md): the config keys used above.
