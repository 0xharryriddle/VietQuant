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

Also: `vq_book()` (order-book simulation), `vq_mm_eval()`, `vq_resample()`,
`vq_write_bars()`, `vq_strategies()`, `vq_plugins()`.

Python `LabConfigError` surfaces as an R condition of class `vq_config_error`
(`vq_data_error` for bad data, `vq_error` for other vietquant errors).

## License

Apache-2.0.
