# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project is pre-1.0, so any release may contain breaking changes; each one is listed here.

## [Unreleased]

### Added

- `vietquant app`: a local web app (loopback only, vanilla HTML/CSS/JS) for backtests, parameter sweeps, order-book simulation, live streaming, market-making evaluation and workspace data management.
- Plugin system (`vietquant.plugins`) with entry-point groups for strategies, data sources, cost models, slippage models and market makers, plus `register_*` helpers for in-process registration and `vietquant plugins` to list them.
- An example plugin package in `examples/plugin_package`.
- A curated, lazily loaded public API on `import vietquant`, with `py.typed` and `python -m vietquant`.
- The `all` extra.
- The Lab: an event-driven multi-asset bar backtester, cost and slippage models, built-in strategies, parameter sweeps with deflated Sharpe ratios, performance and factor analytics, an L3 order book, a Hawkes order-flow simulator with an Avellaneda–Stoikov maker, a market-making RL environment, self-contained HTML dashboards and a live order-book server.
- Point-in-time research tooling: revision-aware observations, decision-time datasets, purged walk-forward folds, content-addressed snapshot stores, stream journals, quote-tape simulators and local JSON tools.
- Project documentation and open-source files: license, contributing guide, code of conduct and security policy.

### Changed

- Source moved from flat `vq_*` modules into the `vietquant` package (`vietquant.core`, `.data`, `.market`, `.backtest`, `.sim`, `.rl`, `.viz`, `.app`, …). The old module names are gone and no compatibility shims remain.
- The console script now points to `vietquant.cli.main:main`.
