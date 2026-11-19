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
- `vietquant.stats`: pure-Python ACF/PACF with Ljung–Box, rolling percentile ranks, efficiency ratio, ADX, variance-ratio test, Hurst exponent, rolling regression, GARCH(1,1), a Gaussian HMM (filter, smoother, Viterbi), bootstrap confidence intervals and Benjamini–Hochberg control. The new indicators are also feature specs, plus `percentile_rank:<spec>:<window>`.
- Market regimes (`vietquant.regimes`, [guide](docs/regimes.md)):
  - Rule-based trend/range × quiet/volatile classification on rolling percentiles, with hysteresis and minimum duration; causal HMM regimes.
  - Transition matrices, spell durations, indicator lag and per-regime performance.
  - A `regime` block in backtest configs that filters or sizes positions using closed-bar regimes (`RegimeGatedStrategy`).
  - `vietquant regime study|classify`, a regime dashboard, a **Regimes** page in the app, `examples/notebooks/03_market_regimes.ipynb`, and R wrappers (`vq_regimes`, `vq_hmm_regimes`, `vq_regime_study`, …).
- Trade-level analysis (`trade_analysis`, R-multiples, MAE/MFE, binned bootstrap CIs, heatmaps, data-snooping demo) and regime-filter validation (threshold plateaus, anchored walk-forward, random-filter benchmark, one-shot `Holdout`).
- Reinforcement learning (`vietquant.rl`, [guide](docs/rl.md)):
  - A dependency-free environment contract (`Env`, `Discrete`, `Box`, `check_env`) and a registry (`make`, `list_envs`, `register`).
  - Environments `vietquant/Trading-v0`, `vietquant/Portfolio-v0`, `vietquant/Execution-v0` and `vietquant/MarketMaking-v0`, with causal observations, explicit costs and seeded episodes.
  - Wrappers, reference agents (tabular Q-learning, SARSA, linear Q, REINFORCE, cross-entropy method), rule baselines, and paired out-of-sample evaluation.
  - `run_rl_experiment`, `vietquant rl envs|check|run|evaluate`, an RL dashboard, an **RL** page in the app, `examples/lab/rl_*.json`, `examples/notebooks/04_reinforcement_learning.ipynb`, and R wrappers (`vq_rl_experiment`, …).
  - Gymnasium adapters for every environment (`GymnasiumEnv`, `to_gymnasium`, `make_vec`; `[rl]` extra).
  - Market-making reward variants (`pnl`, asymmetric dampening, terminal penalty), and marketable agent orders in the order-flow simulator (`Quote.market_buy`, `Quote.market_sell`).
- The R package `r/vietquant` (via reticulate) and example notebooks in `examples/notebooks`.
- The Lab: an event-driven multi-asset bar backtester, cost and slippage models, built-in strategies, parameter sweeps with deflated Sharpe ratios, performance and factor analytics, an L3 order book, a Hawkes order-flow simulator with an Avellaneda–Stoikov maker, a market-making RL environment, self-contained HTML dashboards and a live order-book server.
- Point-in-time research tooling: revision-aware observations, decision-time datasets, purged walk-forward folds, content-addressed snapshot stores, stream journals, quote-tape simulators and local JSON tools.
- Project documentation and open-source files: license, contributing guide, code of conduct, security policy, citation metadata (`CITATION.cff`), eight step-by-step tutorials in `docs/tutorials`, and a visual tour of every dashboard in the README.

### Changed

- Source moved from flat `vq_*` modules into the `vietquant` package (`vietquant.core`, `.data`, `.market`, `.backtest`, `.sim`, `.rl`, `.viz`, `.app`, …). The old module names are gone and no compatibility shims remain.
- The console script now points to `vietquant.cli.main:main`.
