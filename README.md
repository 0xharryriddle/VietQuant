# VietQuant

**A local research kit for quantitative trading.** It provides multi-asset backtesting, limit-order-book simulation, data-quality checks, feature and factor research, performance analytics and interactive dashboards. You can use it as a desktop-style app, a CLI, a Python library or an R package. The core is pure Python with zero runtime dependencies and runs entirely on your machine.

[Tiếng Việt](README.vi.md) · [Docs](docs/README.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

![Backtest in the VietQuant app](docs/assets/app-backtest.webp)

## Features

- **Backtesting.** An event-driven, multi-asset bar engine. Orders fill no earlier than the next bar, with exact `Decimal` accounting, commissions, taxes, slippage and market-impact models, participation caps, and leverage and short limits.
- **Strategies.** Five built-ins (buy-and-hold, SMA crossover, cross-sectional momentum, z-score reversion, inverse volatility), plus a small API for writing your own.
- **Analytics.** Sharpe, Sortino, Calmar, drawdowns, VaR/CVaR, benchmark beta and alpha, trade statistics, factor information coefficients, and parameter sweeps that report a **deflated Sharpe ratio** so overfitting stays visible.
- **Market microstructure.** An L3 price-time-priority order book, a Hawkes order-flow simulator, an Avellaneda–Stoikov market maker, and microprice, order-flow imbalance and Kyle's λ.
- **Visualization.** Self-contained HTML dashboards for backtests, order books and datasets, including a WebGL 3D book and a sweep surface. They work offline with no CDN. Also available: printable tearsheets, static SVG charts, and inline rendering in Jupyter, VS Code and Colab.
- **Data engineering.** CSV, Parquet and DuckDB SQL sources, resampling, a data-quality audit (gaps, duplicates, broken OHLC, outliers, stale prices) usable as a pipeline gate, and tidy result tables for pandas, polars and Arrow (`[data]` extra).
- **Data science.** Over 20 leakage-safe indicators, feature panels labeled with forward returns, factor IC and quantile reports, and time-ordered train/test splits with an embargo.
- **Market regimes.** Trend/range × quiet/volatile classification with hysteresis, a causal Gaussian HMM, GARCH, ADX, efficiency ratio, Hurst and variance-ratio tests, ACF diagnostics, regime persistence and indicator lag. Trade-level analysis (R-multiples, MAE/MFE, binned bootstrap CIs, heatmaps) and filter validation (walk-forward, random-filter benchmark, one-shot holdout) keep regime filters honest.
- **R.** The `vietquant` R package (via reticulate) returns tibbles and supports `autoplot` and the same dashboards.
- **App.** `vietquant app` is a fast local web UI built with vanilla JS, keyboard-first and with light and dark themes.
- **Extensible.** Strategies, data sources, cost and slippage models, and market makers can ship as plugin packages.
- **Research tooling.** Point-in-time (revision-aware) datasets, purged walk-forward folds, content-addressed snapshot stores, and a Gymnasium market-making environment (`[rl]` extra).

## Install

```bash
pip install "git+https://github.com/0xharryriddle/VietQuant.git"                   # Python ≥ 3.11, no dependencies
pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git" # + pandas, polars, pyarrow, duckdb
pip install "vietquant[all] @ git+https://github.com/0xharryriddle/VietQuant.git"  # + gymnasium as well
```

For R: `remotes::install_github("0xharryriddle/VietQuant", subdir = "r/vietquant")`, then `vietquant::vq_install()`.

## Quick start

```bash
vietquant app --open                                   # the app at http://127.0.0.1:8700
vietquant lab demo --out lab-demo --open               # demo dashboards
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html
vietquant lab book examples/lab/orderbook.json --html book.html
```

The same config, in Python:

```python
import vietquant as vq

run = vq.run_backtest_config({
    "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 756, "seed": 7}},
    "strategy": {"name": "xs_momentum", "params": {"lookback": 126, "top": 1}},
    "costs": {"commission_bps": "3"},
    "slippage": {"model": "sqrt_impact", "coefficient": "0.1"},
})
print(run.summary["performance"]["sharpe"])
vq.write_dashboard(run.payload, "report.html")
```

To use your own data, point `"data"` at a CSV, a Parquet file, a DuckDB query or a [data-source plugin](docs/plugins.md). For data workflows:

```bash
vietquant data inspect bars.parquet --html quality.html   # audit; exit 1 on errors
vietquant data export-backtest config.json --out results --format parquet
```

For market-regime research ([guide](docs/regimes.md)):

```bash
vietquant regime study examples/lab/regime_study.json --html regimes.html
```

| Order book | Data quality |
|---|---|
| ![Order book](docs/assets/app-orderbook.webp) | ![Data quality](docs/assets/viz-dataset.webp) |

![Market regime study](docs/assets/viz-regime.webp)

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Install, the app, the CLI, your own data |
| [Configuration](docs/configuration.md) | Every backtest and order-book config field |
| [Data engineering](docs/data.md) · [Features & factors](docs/features.md) | Files, SQL, quality audits, feature panels, factor reports |
| [Market regimes](docs/regimes.md) | Regime detection, persistence, filters and their validation |
| [Visualization](docs/visualization.md) · [R](docs/r.md) | Dashboards, tearsheets, SVG, notebooks; the R package |
| [CLI reference](docs/cli.md) · [Python API](docs/python-api.md) | Commands and library usage |
| [Plugins](docs/plugins.md) | Extending VietQuant through packages |
| [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) | Design, invariants, limitations |

Notebooks: [`examples/notebooks`](examples/notebooks).

## Status and limitations

VietQuant is pre-1.0 (`0.0.0.dev0`) and the API may still change. It has **no broker or exchange connectivity and never places real orders.** Bundled data is synthetic, and the order-flow simulator is illustrative, not calibrated to any venue. Results are simulations, not evidence of tradable performance, and nothing here is investment advice. See [methodology](docs/methodology.md).

## Contributing

Issues and pull requests are welcome. Read [CONTRIBUTING](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md). To report a vulnerability, follow [SECURITY](SECURITY.md).

## License

[Apache License 2.0](LICENSE) © 2026 Nguyen Thai Cong (Harry Riddle)
