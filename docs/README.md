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
13. [Deep hedging and derivatives](tutorials/13-deep-hedging-and-derivatives.md): price options, hedge under costs against Black–Scholes rules, and learn American exercise against a binomial tree and LSM.
14. [Offline RL and off-policy evaluation](tutorials/14-offline-rl-and-ope.md): log data, fit offline agents and check whether off-policy estimates match the online truth.
15. [Validating RL strategies](tutorials/15-validating-rl-strategies.md): walk-forward, PBO and the deflated Sharpe ratio, stress scenarios, regimes and tuning with a selection-bias report.
16. [Multi-agent markets](tutorials/16-multi-agent-markets.md): independent learners, self-play, leagues and centralised critics in the agent-based market, with exploitability and market quality.
17. [Execution, routing and deployment](tutorials/17-rl-execution-and-deployment.md): Almgren–Chriss liquidation, order routing, and a trained agent as the `rl_policy` strategy of a node.
18. [Research methods from the literature](tutorials/18-research-methods.md): jump-model regimes, conformal VaR, forecast and factor tests, learned portfolios with random features, rough volatility and the CNN-transformer statistical-arbitrage allocator.
19. [Publishable market reports with Studio](tutorials/19-studio-reports.md): a daily market report, a myth check, an index history and an independent strategy review as verified bilingual threads, TikTok carousels, articles and charts.
20. [Verifiable research end to end](tutorials/20-verifiable-research.md): the Trap Bench, rules of the trading date, a point-in-time universe, a counted and sealed study, one lockbox look and an AI agent whose tries are counted.

## Guides

| Guide | Covers |
|---|---|
| [Getting started](getting-started.md) | Installation, the app, the CLI and your own data. |
| [Trap Bench](trapbench.md) | Ten synthetic traps (same-bar fills, search, survivorship, announcement lag, limit locks, T+2, dated rules, parity, holdout reuse, agent p-hacking) with independent oracles, and how VietQuant and other frameworks score on them. |
| [Studies and the lockbox](studies.md) | Search accounting: every trial recorded, the best result deflated by the true trial count (DSR) and checked for overfitting (PBO), and a holdout that opens once. |
| [AI agents (MCP)](mcp.md) | The guard-railed MCP server: agents research through VietQuant tools, every backtest is a counted trial, budgets are enforced and the lockbox stays sealed. |
| [Data engineering](data.md) | Tables, CSV/Parquet/SQL sources, resampling, quality audits and result exports. |
| [Features and factors](features.md) | Leakage-safe feature panels, factor reports and time-ordered splits. |
| [Alpha158 features](alpha158.md) | Qlib's Alpha158 feature set in pure Python, matched against Qlib itself. |
| [Market regimes](regimes.md) | Regime detection, persistence, regime filters and their validation. |
| [Reinforcement learning](rl.md) | Fifteen environments (trading, portfolio, execution, market making, hedging, optimal stopping, liquidation, routing, runtime, wealth, pairs, multi-asset statistical arbitrage, Vietnamese equities, strategy selection, multi-agent), 47 agents, reward shaping, evaluation, validation, tuning, offline RL and off-policy evaluation, imitation, vectorised environments, multi-agent training, deployment and Gymnasium. |
| [Synthetic markets](synth.md) | Path generators (GBM, Heston, rough Bergomi, Merton, OU, GARCH, regimes, cointegration, factor models with mean-reverting residuals), calibration, bootstraps, stress scenarios and OHLCV construction. |
| [Derivatives pricing](derivatives.md) | Black–Scholes, implied volatility, Merton jumps, binomial trees and Longstaff–Schwartz, the references for the derivative environments. |
| [Markets](markets.md) | Venue rules for Vietnam, US equities, crypto, FX and futures: calendars, sessions, ticks, lots, price bands, settlement and fees. |
| [Live trading](live.md) | The event runtime: one strategy code path for backtest, replay, paper and live trading, with order management and pre-trade risk. |
| [Providers](providers.md) | Data feeds and brokers: what is free, what needs a key, what was verified, and the credentials each one reads. |
| [Data lake](lake.md) | Parquet and DuckDB storage, incremental ingestion, event recording, compaction and content hashes. |
| [Portfolio construction](portfolio.md) | Covariance estimators, optimisers and constraints, Black–Litterman, risk analytics, factor model, cost-aware learned portfolios, the double-selection factor test, PCA residuals and the `optimized_portfolio` strategy. |
| [Experiments and ML](experiments.md) | The run registry and reproduction, purged and walk-forward validation, model factories and the `ml_signal` strategy. |
| [Performance](performance.md) | The fast vectorised engine, parameter sweeps, event-versus-fast parity, the native core and the benchmark suite. |
| [Deployment](deployment.md) | The authenticated API server, Docker, the docs site and the release workflows. |
| [Visualization](visualization.md) | Dashboards, tearsheets, SVG charts and notebook display. |
| [Plugins](plugins.md) | Shipping strategies, data sources, cost and slippage models, and market makers as packages. |
| [Research methods](research-methods.md) | Seven methods from peer-reviewed papers: statistical jump models, adaptive conformal inference, forecast evaluation, testing new factors, cost-aware learned portfolios, residual statistical arbitrage and rough volatility. |
| [Studio](studio.md) | Publishable Vietnamese market reports: data sources, bundles, the number and compliance checks, myth checks, strategy reviews and the optional LLM rewrite. |
| [Methodology](methodology.md) | What the simulators model, the biases to avoid, and how to report results. |

## Reference

| Reference | Covers |
|---|---|
| [Configuration](configuration.md) | Every field of the backtest and order-book JSON configs. |
| [CLI](cli.md) | All commands, grouped by workflow. |
| [Python API](python-api.md) | Using VietQuant as a library and writing strategies. |
| [R](r.md) | The R package. |
| [Architecture](architecture.md) | Package layout, invariants and data flow. |
| [Interface design](design.md) | The design contract for the app and the dashboards: tokens, components, states and the anti-slop rules. |

## Project

[Contributing](../CONTRIBUTING.md) · [Security](../SECURITY.md) · [Code of Conduct](../CODE_OF_CONDUCT.md) · [Changelog](../CHANGELOG.md) · [Citation](../CITATION.cff)
