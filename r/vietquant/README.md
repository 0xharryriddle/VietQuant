# vietquant for R

R bindings to [VietQuant](https://github.com/0xharryriddle/VietQuant), a local research kit
for quantitative trading: multi-asset backtests, order-book simulation, data-quality
audits, leakage-safe features and factor reports, and offline HTML dashboards. The
computation runs in the Python package through [reticulate](https://rstudio.github.io/reticulate/);
R gets data frames (tibbles when installed), S3 objects with `print`/`summary`/`plot`/`autoplot`,
and dashboards.

## Install

```r
# R package (from a checkout of the repository)
install.packages("r/vietquant", repos = NULL, type = "source")
# or: remotes::install_github("0xharryriddle/VietQuant", subdir = "r/vietquant")
```

## Configure Python

The package never touches Python at install time. Set it up once:

```r
library(vietquant)
vq_install("r-vietquant", extras = "data")   # virtualenv + vietquant[data] (Parquet, SQL)
vq_available()
```

or use an environment you already have, before the first call:

```r
Sys.setenv(RETICULATE_PYTHON = "/path/to/venv/bin/python")   # needs vietquant (Python >= 3.11)
```

## Examples

Backtest a config (a named list; `symbols` and `values` are always JSON arrays, see `?vq_to_json`):

```r
bt <- vq_backtest(list(
  data     = list(synthetic = list(symbols = c("AAA", "BBB", "CCC"), periods = 252, seed = 7)),
  strategy = list(name = "sma_crossover", params = list(fast = 10, slow = 40))
))
bt; summary(bt); plot(bt); ggplot2::autoplot(bt, "drawdown")
vq_dashboard(bt, "backtest.html")      # self-contained HTML
vq_tearsheet(bt, "tearsheet.html")     # printable inline-SVG report
```

Your own bars (`symbol`, `ts` as POSIXct, `open`, `high`, `low`, `close`, `volume`):

```r
bars <- vq_read_bars("bars.parquet")            # or vq_sql("SELECT * FROM read_parquet('...')")
vq_inspect(bars)                                # data-quality audit
vq_backtest(list(strategy = list(name = "buy_and_hold")), data = bars)
```

Features and factor evaluation:

```r
feats <- vq_features(bars, c("momentum:126:21", "rsi:14"), horizons = c(1, 5, 21))
vq_factor_report(feats, "momentum_126_21", quantiles = 5)
```

Market regimes, trade analysis and the full regime study:

```r
px  <- vq_synthetic_bars("IDX", periods = 3000, seed = 21, jump_intensity = 3)
reg <- vq_regimes(px, "IDX", list(hysteresis = 0.05, min_duration = 5))
plot(reg)                                        # price shaded by regime
ggplot2::autoplot(vq_acf(px, absolute = TRUE))  # volatility clustering
study <- vq_regime_study(jsonlite::read_json("examples/lab/regime_study.json"))
vq_dashboard(study, "regimes.html")
```

Also: `vq_hmm_regimes()`, `vq_regime_persistence()`, `vq_regime_performance()`,
`vq_trade_analysis()`, `vq_binned()`, `vq_random_filter_benchmark()`, `vq_book()`
(order-book simulation), `vq_mm_eval()`, `vq_resample()`, `vq_write_bars()`,
`vq_strategies()`, `vq_plugins()`. The
[R tutorial](https://github.com/0xharryriddle/VietQuant/blob/main/docs/tutorials/07-r-workflow.md)
walks through all of them.

Reinforcement learning: `vq_rl_envs()` lists the environments,
`vq_rl_experiment(config)` trains an agent and tests it against baselines
(`print`, `plot`, `autoplot`, `vq_dashboard()`), and `vq_rl_compare()` compares
rule baselines on shared episode seeds. Simulation results only.

Research methods from the literature: `vq_jump_regimes()` (statistical jump
models), `vq_conformal_var()` and `vq_conformal_intervals()` (adaptive
conformal inference), `vq_forecast_compare()` (out-of-sample R² and
Diebold–Mariano), `vq_double_selection()` (testing new factors),
`vq_learn_portfolio()` (cost-aware learned portfolios), `vq_rough_bergomi()`
and `vq_roughness()` (rough volatility).

Python `LabConfigError` surfaces as an R condition of class `vq_config_error`
(`vq_data_error` for bad data, `vq_error` for other vietquant errors).

## License

Apache-2.0.
