# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project is pre-1.0, so any release may contain breaking changes; each one is listed here.

## [Unreleased]

### Added

- `vietquant app`: a local web app (loopback only, vanilla HTML/CSS/JS) for backtests, parameter sweeps, order-book simulation, live streaming, market-making evaluation and workspace data management.
- Plugin system (`vietquant.plugins`) with entry-point groups for strategies, data sources, cost models, slippage models and market makers, plus `register_*` helpers for in-process registration and `vietquant plugins` to list them.
- An example plugin package in `examples/plugin_package`.
- A curated, lazily loaded public API on `import vietquant`, with `py.typed` and `python -m vietquant`.
- The `data` extra (pandas, polars, pyarrow, duckdb) and the `all` extra.
- `vietquant.Table`: a columnar interchange format with pandas, polars, Arrow, Parquet, CSV and R conversion.
- Data engineering:
  - Parquet and DuckDB SQL data sources (`read_bars`, `read_bars_sql`, and the `parquet`/`sql` config forms).
  - `resample_bars`, and the `inspect_bars` OHLCV quality audit.
  - `BacktestRun.tables()` result tables.
  - `vietquant data inspect|convert|resample|query|export-backtest`.
- `vietquant.features`: leakage-safe indicators, feature panels with forward-return labels, `factor_report` and `train_test_split_time`.
- Visualization:
  - New backtest panels: drawdown table, annual returns, rolling beta and correlation, allocation, contribution, trade analysis, QQ plot, turnover and fees, sweep 3D surface, and IC decay.
  - New order-book panels: volume profile, spread histogram, maker P&L split and trade tape.
  - A `dataset` dashboard.
  - Static SVG charts and tearsheets.
  - Inline notebook display (`BacktestRun`, `simulate_book`, `show`).
  - App data inspection and tearsheet export.
- The R package `r/vietquant` (via reticulate) and example notebooks in `examples/notebooks`.
- The Lab: an event-driven multi-asset bar backtester, cost and slippage models, built-in strategies, parameter sweeps with deflated Sharpe ratios, performance and factor analytics, an L3 order book, a Hawkes order-flow simulator with an Avellaneda–Stoikov maker, a market-making RL environment, self-contained HTML dashboards and a live order-book server.
- Point-in-time research tooling: revision-aware observations, decision-time datasets, purged walk-forward folds, content-addressed snapshot stores, stream journals, quote-tape simulators and local JSON tools.
- Project documentation and open-source files: license, contributing guide, code of conduct and security policy.

### Changed

- Source moved from flat `vq_*` modules into the `vietquant` package (`vietquant.core`, `.data`, `.market`, `.backtest`, `.sim`, `.rl`, `.viz`, `.app`, …). The old module names are gone and no compatibility shims remain.
- The console script now points to `vietquant.cli.main:main`.
