<div align="center">

# VietQuant

**A local, dependency-free research kit for quantitative trading.**

Backtest multi-asset strategies, simulate limit order books, audit data, research features and market regimes, and share the results as offline dashboards. Use it as an app, a CLI, a Python library or an R package.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Runtime dependencies: none](https://img.shields.io/badge/runtime%20dependencies-none-brightgreen.svg)](docs/architecture.md#invariants)
[![R package](https://img.shields.io/badge/R-package-276DC3.svg?logo=r&logoColor=white)](docs/r.md)
[![Status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange.svg)](#project-status)

[Documentation](docs/README.md) · [Tutorials](#tutorials) · [Visual tour](#visual-tour) · [Examples](examples/README.md) · [Changelog](CHANGELOG.md) · [Tiếng Việt](README.vi.md)

![Backtest dashboard](docs/assets/viz-backtest.webp)

</div>

## Why VietQuant

- **Honest by construction.** Orders fill no earlier than the next bar, indicators only see closed bars, and look-ahead variants are labelled wherever they exist for teaching. Parameter sweeps report a deflated Sharpe ratio, and regime filters are benchmarked against random filters.
- **Zero runtime dependencies.** The core is pure Python. pandas, polars, Arrow, DuckDB and Gymnasium are optional extras, imported only when you use them.
- **Local and private.** Everything runs on your machine. The app and the live server listen on loopback only, and dashboards are single HTML files that work offline.
- **Reproducible.** Every run is described by a JSON config, every stochastic component takes a seed, and equal inputs give equal outputs.

## Features

| Area | What you get |
|---|---|
| **Backtesting** | Event-driven multi-asset bar engine with exact `Decimal` accounting, commissions and taxes, slippage and market-impact models, participation caps, leverage and short limits. Five built-in strategies and a small strategy API. |
| **Analytics** | Sharpe, Sortino, Calmar, drawdowns, VaR/CVaR, benchmark beta and alpha, trade statistics, factor ICs, and parameter sweeps with a deflated Sharpe ratio. |
| **Market regimes** | Trend/range × quiet/volatile classification with hysteresis, a causal Gaussian HMM, GARCH, ADX, efficiency ratio, Hurst and variance-ratio tests, persistence and indicator lag. |
| **Trade-level research** | R-multiples, MAE/MFE, binned bootstrap confidence intervals with false-discovery control, 2-D heatmaps, and filter validation (walk-forward, random-filter benchmark, one-shot holdout). |
| **Reinforcement learning** | Four environments on the kit's own simulators: single-asset trading, portfolio allocation, optimal execution and market making. Causal observations, next-bar or in-book fills, explicit costs, seeded episodes, wrappers, reference agents, rule baselines, paired out-of-sample evaluation, and Gymnasium adapters. |
| **Microstructure** | L3 price-time-priority order book, Hawkes order-flow simulator, Avellaneda–Stoikov market maker, microprice, order-flow imbalance and Kyle's λ. |
| **Data engineering** | CSV, Parquet and DuckDB SQL sources, resampling, a data-quality audit usable as a pipeline gate, and tidy result tables for pandas, polars and Arrow. |
| **Features and factors** | 30+ leakage-safe indicators, feature panels labelled with forward returns, factor IC and quantile reports, and time-ordered splits with an embargo. |
| **Visualization** | Self-contained HTML dashboards for backtests, order books, datasets, regime studies and RL experiments; printable tearsheets; static SVG charts; inline display in Jupyter, VS Code and Colab. |
| **Interfaces** | A keyboard-first local web app, the `vietquant` CLI, a lazily loaded Python API, and an R package that returns tibbles and supports `autoplot`. |
| **Research tooling** | Point-in-time (revision-aware) datasets, purged walk-forward folds, and content-addressed snapshot stores. |
| **Extensibility** | Strategies, data sources, cost and slippage models, and market makers ship as ordinary plugin packages. |

## Installation

VietQuant requires Python 3.11 or later. It is not on PyPI yet; install it from GitHub:

```bash
pip install "git+https://github.com/0xharryriddle/VietQuant.git"
```

| Extra | Adds | Install |
|---|---|---|
| `data` | pandas, polars, pyarrow, duckdb | `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git"` |
| `rl` | gymnasium | `pip install "vietquant[rl] @ git+https://github.com/0xharryriddle/VietQuant.git"` |
| `all` | both of the above | `pip install "vietquant[all] @ git+https://github.com/0xharryriddle/VietQuant.git"` |

For R, run `remotes::install_github("0xharryriddle/VietQuant", subdir = "r/vietquant")` and then `vietquant::vq_install()`. See [R](docs/r.md).

## Quick start

Every dashboard below comes from one command on the bundled synthetic examples:

```bash
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html  # backtest, sweep and factor report
vietquant lab book examples/lab/orderbook.json --html book.html                  # order book and market maker
vietquant regime study examples/lab/regime_study.json --html regimes.html        # market regimes and validation
vietquant rl run examples/lab/rl_execution.json --html rl.html                   # train and evaluate an RL agent
vietquant data inspect examples/data/bars_dirty.csv --html quality.html          # data-quality audit
vietquant app --open                                                             # all of the above, interactively
```

The same configs work from Python:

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

And from R:

```r
library(vietquant)
bt <- vq_backtest(list(
  data     = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 504, seed = 7)),
  strategy = list(name = "sma_crossover", params = list(fast = 10, slow = 40))
))
ggplot2::autoplot(bt, "drawdown")
```

To use your own data, point `"data"` at a CSV or Parquet file, a DuckDB query or a [data-source plugin](docs/plugins.md).

## Tutorials

Step-by-step walkthroughs; each one runs end to end on synthetic data.

| # | Tutorial | You will learn to |
|---|---|---|
| 1 | [Your first backtest](docs/tutorials/01-first-backtest.md) | Write a config, run it, read the summary and dashboard, add costs and a parameter sweep. |
| 2 | [Bring your own data](docs/tutorials/02-your-own-data.md) | Audit a CSV, convert and resample it, backtest it and export the result tables. |
| 3 | [Write a strategy](docs/tutorials/03-write-a-strategy.md) | Subclass `Strategy`, run it from configs, and ship it as a plugin package. |
| 4 | [Feature and factor research](docs/tutorials/04-feature-research.md) | Build a leakage-safe feature panel, evaluate a factor, and hand off to pandas. |
| 5 | [Market regimes](docs/tutorials/05-market-regimes.md) | Detect regimes, gate a strategy, analyse trades, and validate the filter honestly. |
| 6 | [Order books and market making](docs/tutorials/06-order-books-and-market-making.md) | Simulate Hawkes order flow, run a market maker, and stream a live book. |
| 7 | [The R workflow](docs/tutorials/07-r-workflow.md) | Do the same research from R with tibbles, `autoplot` and dashboards. |
| 8 | [Reinforcement learning](docs/tutorials/08-reinforcement-learning.md) | Drive the environments, train an agent, and compare it with baselines out of sample. |

Runnable notebooks live in [`examples/notebooks`](examples/notebooks): data to backtest, feature research, market regimes, and reinforcement learning.

## Visual tour

All panels below are exported from the dashboards produced by the [quick-start](#quick-start) commands. Dashboards are interactive (zoom, pan, orbit, sort) and fully offline.

### Backtest analytics

![Equity against the benchmark](docs/assets/gallery/backtest-equity.webp)

| Underwater curve | Rolling Sharpe |
|---|---|
| ![Underwater curve](docs/assets/gallery/backtest-underwater.webp) | ![Rolling Sharpe](docs/assets/gallery/backtest-rolling-sharpe.webp) |
| **Monthly returns** | **Return distribution** |
| ![Monthly returns](docs/assets/gallery/backtest-monthly-returns.webp) | ![Return distribution](docs/assets/gallery/backtest-return-distribution.webp) |
| **Allocation over time** | **Trade analysis** |
| ![Allocation](docs/assets/gallery/backtest-allocation.webp) | ![Trade return against holding period](docs/assets/gallery/backtest-trade-analysis.webp) |

![Price with fills](docs/assets/gallery/backtest-price-fills.webp)

### Parameter sweeps and factor research

| Sweep heatmap | Sweep surface |
|---|---|
| ![Sweep heatmap](docs/assets/gallery/sweep-heatmap.webp) | ![3-D sweep surface](docs/assets/gallery/sweep-surface.webp) |
| **Quantile mean returns** | **IC decay by horizon** |
| ![Quantile mean returns](docs/assets/gallery/factor-quantile-returns.webp) | ![IC decay](docs/assets/gallery/factor-ic-decay.webp) |

### Market regimes

![Price with causal regime bands](docs/assets/gallery/regime-price-bands.webp)

![HMM state probabilities](docs/assets/gallery/regime-hmm-probabilities.webp)

| ACF of returns | ACF of absolute returns |
|---|---|
| ![ACF of returns](docs/assets/gallery/regime-acf-returns.webp) | ![ACF of absolute returns](docs/assets/gallery/regime-acf-abs-returns.webp) |
| **Transition matrix** | **Spell durations against indicator lag** |
| ![Regime transition matrix](docs/assets/gallery/regime-transition-matrix.webp) | ![Spell durations](docs/assets/gallery/regime-spell-durations.webp) |
| **Whipsaw with and without hysteresis** | **Causal against look-ahead labels** |
| ![Whipsaw](docs/assets/gallery/regime-whipsaw.webp) | ![Look-ahead comparison](docs/assets/gallery/regime-lookahead.webp) |

![Equity under the four uses of a regime](docs/assets/gallery/regime-four-uses.webp)

### Trade-level analysis and filter validation

| R-multiple by indicator bin | Mean R by two indicators |
|---|---|
| ![R by indicator bin with bootstrap CIs](docs/assets/gallery/trades-r-by-bin.webp) | ![2-D heatmap of mean R](docs/assets/gallery/trades-heatmap.webp) |
| **MAE against MFE** | **Threshold curve** |
| ![MAE against MFE](docs/assets/gallery/trades-mae-mfe.webp) | ![Plateau-smoothed threshold curve](docs/assets/gallery/validation-threshold-curve.webp) |
| **Walk-forward, out of sample** | **Random-filter benchmark** |
| ![Stitched out-of-sample equity](docs/assets/gallery/validation-walk-forward.webp) | ![Random-filter benchmark](docs/assets/gallery/validation-random-filters.webp) |

### Order book and market making

| 3-D order book | Cumulative depth |
|---|---|
| ![3-D order book](docs/assets/gallery/book-3d.webp) | ![Cumulative depth](docs/assets/gallery/book-depth.webp) |

![Liquidity heatmap](docs/assets/gallery/book-liquidity-heatmap.webp)

![Avellaneda–Stoikov quotes on the mid](docs/assets/gallery/book-maker-quotes.webp)

| Volume profile | Maker P&L decomposition |
|---|---|
| ![Volume profile](docs/assets/gallery/book-volume-profile.webp) | ![Maker P&L decomposition](docs/assets/gallery/book-maker-pnl.webp) |

### Reinforcement learning

![RL experiment dashboard](docs/assets/viz-rl.webp)

| Mean test return against baselines | Per-episode test returns |
|---|---|
| ![Mean test return with confidence intervals](docs/assets/gallery/rl-test-returns.webp) | ![Per-episode test returns](docs/assets/gallery/rl-episode-returns.webp) |

![Execution episode: agent against TWAP, aggressive and passive baselines](docs/assets/gallery/rl-execution-rollout.webp)

![Action distribution of the agent against a baseline](docs/assets/gallery/rl-action-distribution.webp)

![Portfolio episode: agent against equal weight and inverse volatility](docs/assets/gallery/rl-portfolio-rollout.webp)

![Market-making episode: agent against Avellaneda–Stoikov and fixed-spread quoting](docs/assets/gallery/rl-market-making-rollout.webp)

### Data quality

![Data-quality dashboard](docs/assets/viz-dataset.webp)

## Documentation

| Guide | Covers |
|---|---|
| [Getting started](docs/getting-started.md) | Installation, the app, the CLI and your own data |
| [Configuration](docs/configuration.md) | Every field of the backtest and order-book configs |
| [Data engineering](docs/data.md) | Tables, file and SQL sources, resampling, quality audits, result exports |
| [Features and factors](docs/features.md) | Feature panels, the leakage contract, factor reports |
| [Market regimes](docs/regimes.md) | Regime detection, persistence, regime filters and their validation |
| [Reinforcement learning](docs/rl.md) | Environments, wrappers, agents, honest evaluation, Gymnasium |
| [Visualization](docs/visualization.md) | Dashboards, tearsheets, SVG charts, notebooks |
| [Python API](docs/python-api.md) · [CLI](docs/cli.md) · [R](docs/r.md) | Library usage, every command, the R package |
| [Plugins](docs/plugins.md) | Extending VietQuant with packages |
| [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) | Design and invariants; what the simulators model and the biases to avoid |

## Project status

VietQuant is pre-1.0 (`0.0.0.dev0`). The public API is the set of names in `vietquant.__all__`; it may still change, and every change is recorded in the [changelog](CHANGELOG.md).

> [!IMPORTANT]
> VietQuant has **no broker or exchange connectivity and never places real orders.** Bundled data is synthetic, and the order-flow simulator is illustrative rather than calibrated to any venue. Results are simulations, not evidence of tradable performance, and nothing here is investment advice. Read the [methodology](docs/methodology.md) before drawing conclusions.

## Contributing

Bug reports, feature requests and pull requests are welcome. Start with [CONTRIBUTING](CONTRIBUTING.md), which covers setup, the local verification gate and the code rules, and follow the [Code of Conduct](CODE_OF_CONDUCT.md). Report vulnerabilities privately as described in [SECURITY](SECURITY.md).

## Citation

If VietQuant supports your research, please cite it. GitHub's **Cite this repository** button reads [`CITATION.cff`](CITATION.cff).

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright © 2026 Nguyen Thai Cong (Harry Riddle). See [NOTICE](NOTICE).
