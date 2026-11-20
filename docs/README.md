# VietQuant documentation

New to VietQuant? Install it with [getting started](getting-started.md), then work through the tutorials in order. The guides explain each subsystem in depth, and the reference pages list every option.

## Tutorials

Step-by-step lessons that run end to end on synthetic data.

1. [Your first backtest](tutorials/01-first-backtest.md): write a config, read the summary and dashboard, add costs and a sweep.
2. [Bring your own data](tutorials/02-your-own-data.md): audit, convert, resample, backtest and export your files.
3. [Write a strategy](tutorials/03-write-a-strategy.md): subclass `Strategy` and ship it as a plugin.
4. [Feature and factor research](tutorials/04-feature-research.md): leakage-safe panels, factor reports and splits.
5. [Market regimes](tutorials/05-market-regimes.md): detect regimes, gate a strategy, and validate the filter.
6. [Order books and market making](tutorials/06-order-books-and-market-making.md): Hawkes order flow, a market maker and a live book.
7. [The R workflow](tutorials/07-r-workflow.md): the same research from R.
8. [Reinforcement learning](tutorials/08-reinforcement-learning.md): drive the environments, train an agent, evaluate it against baselines.
9. [The Vietnamese market](tutorials/09-vietnamese-market.md): backtest under HOSE rules: price bands, lots, T+2, ATC orders, taxes and corporate actions.
10. [Portfolio optimization](tutorials/10-portfolio-optimization.md): covariance estimators, optimisers, risk decomposition and an optimized strategy.
11. [A machine-learning pipeline](tutorials/11-ml-pipeline.md): purged walk-forward models, evaluation, a model-driven backtest and the experiment registry.
12. [From backtest to paper trading](tutorials/12-paper-trading.md): parity with the bar engine, a tick strategy, a real-feed paper session recorded and replayed, risk limits and the kill switch.

## Guides

| Guide | Covers |
|---|---|
| [Getting started](getting-started.md) | Installation, the app, the CLI and your own data. |
| [Data engineering](data.md) | Tables, CSV/Parquet/SQL sources, resampling, quality audits and result exports. |
| [Features and factors](features.md) | Leakage-safe feature panels, factor reports and time-ordered splits. |
| [Market regimes](regimes.md) | Regime detection, persistence, regime filters and their validation. |
| [Reinforcement learning](rl.md) | Trading, portfolio, execution, market-making and multi-agent environments, wrappers, agents, deep RL, evaluation and Gymnasium. |
| [Markets](markets.md) | Venue rules for Vietnam, US equities, crypto, FX and futures: calendars, sessions, ticks, lots, price bands, settlement and fees. |
| [Live trading](live.md) | The event runtime: one strategy code path for backtest, replay, paper and live trading, with order management and pre-trade risk. |
| [Providers](providers.md) | Data feeds and brokers: what is free, what needs a key, what was verified, and the credentials each one reads. |
| [Data lake](lake.md) | Parquet and DuckDB storage, incremental ingestion, event recording, compaction and content hashes. |
| [Portfolio construction](portfolio.md) | Covariance estimators, optimisers and constraints, Black–Litterman, risk analytics, factor model and the `optimized_portfolio` strategy. |
| [Experiments and ML](experiments.md) | The run registry and reproduction, purged and walk-forward validation, model factories and the `ml_signal` strategy. |
| [Performance](performance.md) | The fast vectorised engine, parameter sweeps, event-versus-fast parity, the native core and the benchmark suite. |
| [Deployment](deployment.md) | The authenticated API server, Docker, the docs site and the release workflows. |
| [Visualization](visualization.md) | Dashboards, tearsheets, SVG charts and notebook display. |
| [Plugins](plugins.md) | Shipping strategies, data sources, cost and slippage models, and market makers as packages. |
| [Methodology](methodology.md) | What the simulators model, the biases to avoid, and how to report results. |

## Reference

| Reference | Covers |
|---|---|
| [Configuration](configuration.md) | Every field of the backtest and order-book JSON configs. |
| [CLI](cli.md) | All commands, grouped by workflow. |
| [Python API](python-api.md) | Using VietQuant as a library and writing strategies. |
| [R](r.md) | The R package. |
| [Architecture](architecture.md) | Package layout, invariants and data flow. |

## Project

[Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) · [Code of Conduct](../CODE_OF_CONDUCT.md) · [Changelog](../CHANGELOG.md) · [Citation](../CITATION.cff)
