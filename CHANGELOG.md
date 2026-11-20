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
- Market rules (`vietquant.markets`, [guide](docs/markets.md)): calendars with session and auction phases, tick ladders, lot sizes, daily price bands, settlement cycles, short-selling and fee schedules for HOSE, HNX, UPCoM and VN30F futures (official 2023–2026 holiday lists plus a lunar-calendar baseline), US equities (rule-based NYSE holidays and early closes), crypto spot and perpetuals, 24/5 FX and CME futures; `vietquant markets`.
- Backtests under venue rules: a `market` config block enforcing lots, ticks, price bands with limit-locked bars, T+n settlement of sellable shares, venue fees and sale taxes; `ATO`/`ATC` (`MOO`/`MOC`) orders; corporate actions (cash dividends with withholding, bonus shares, splits; rights issues for price adjustment) with `adjust_bars`.
- Call auctions (`vietquant.market.auction.uncross`) and session phases, price bands and ATO/ATC orders in the order book and the order-flow simulator.
- The event runtime (`vietquant.runtime`, [guide](docs/live.md)): normalised events, clocks, a message bus, order management, pre-trade risk with a kill switch, accounting with settlement, simulated, paper and broker venues, replay and recording, and `TradingNode` running one strategy code path in backtest, paper and live mode; existing bar strategies run unchanged and reproduce the bar engine's fills; `vietquant live run|replay` and `vietquant feed record|tail`.
- Data and broker adapters (`vietquant.adapters`, [guide](docs/providers.md)): Binance (with testnet broker), Coinbase, Kraken, CCXT, yfinance, Stooq, Alpaca (with paper broker), Finnhub, OANDA (with practice broker), FRED, SSI FastConnect, DNSE LightSpeed and a vnstock bridge; `vietquant providers` lists what each offers and what was verified against the real service.
- A data lake (`vietquant.lake`, [guide](docs/lake.md)): partitioned Parquet with exact decimals, DuckDB views, idempotent writes, incremental ingestion from providers, event recording, compaction and content hashes; `vietquant lake`.
- Portfolio construction (`vietquant.portfolio`, [guide](docs/portfolio.md)): sample, EWMA and Ledoit–Wolf covariances; minimum-variance, mean–variance, maximum-Sharpe, risk-parity, HRP and Black–Litterman optimisers with constraints; risk contributions, VaR/CVaR, a factor risk model and stress tests; the `optimized_portfolio` strategy.
- Experiments and machine learning (`vietquant.experiments`, `vietquant.ml`, [guide](docs/experiments.md)): a SQLite run registry with reproduction checks (`vietquant exp`), purged and walk-forward cross-validation, scikit-learn and LightGBM model factories (`[ml]` extra) and the `ml_signal` strategy.
- Performance (`vietquant.fast`, [guide](docs/performance.md)): a NumPy vectorised backtester with the event engine's timing, batched parameter sweeps with deflated Sharpe ratios, and `vietquant bench`; an optional Rust core (`rust/vietquant-core`) for the order book and call auction with output identical to the Python implementation.
- Deep and multi-agent reinforcement learning: Stable-Baselines3 agents (`vietquant.rl.sb3`, `sb3:*` agent names, `[drl]` extra), an agent-based market (`vietquant.market.multiagent`) and `vietquant/MultiAgentMarket-v0`.
- Deployment ([guide](docs/deployment.md)): an authenticated REST and WebSocket API server (`vietquant serve`) with roles, rate limits and trading-node control, a Dockerfile and Compose file, an MkDocs site configuration, and CI, docs and release workflows kept disabled.
- Extras `live`, `fast`, `ml`, `providers` and `drl`, and the `docs` dependency group.
- Tutorials 9–12: the Vietnamese market, portfolio optimization, a machine-learning pipeline and paper trading.
- Project documentation and open-source files: license, contributing guide, code of conduct, security policy, citation metadata (`CITATION.cff`), eight step-by-step tutorials in `docs/tutorials`, and a visual tour of every dashboard in the README.

### Changed

- `BacktestConfig.cost` defaults to `None`: venue fees when a market is configured, no fees otherwise.
- Relative strategy parameters ending in `_file` are resolved against the config file's directory.
- Source moved from flat `vq_*` modules into the `vietquant` package (`vietquant.core`, `.data`, `.market`, `.backtest`, `.sim`, `.rl`, `.viz`, `.app`, …). The old module names are gone and no compatibility shims remain.
- The console script now points to `vietquant.cli.main:main`.
