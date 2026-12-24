# VietQuant documentation

New to VietQuant? Install it with [getting started](getting-started.md), then work through the tutorials in order. The guides explain each subsystem in depth, and the reference pages list every option.

Also on this website: the public [research registry](https://0xharryriddle.github.io/VietQuant/research/) ([tiếng Việt](https://0xharryriddle.github.io/VietQuant/research/vi/)) of sealed Research Cards, and the [Evalbench leaderboard](https://0xharryriddle.github.io/VietQuant/leaderboard/) ([tiếng Việt](https://0xharryriddle.github.io/VietQuant/leaderboard/vi.html)).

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
21. [Protective stops and brackets on HOSE](tutorials/21-stops-and-brackets.md): an emulated stop under T+2 and price bands, gap-through fills, the four intrabar policies and the lab `exits` block.
22. [Parameter search and walk-forward optimisation](tutorials/22-parameter-search-and-walk-forward.md): random against TPE against grid, `vietquant optimize --wfo`, selection percentile, and every trial counted in a study with the deflated Sharpe ratio.
23. [Labels and meta-labelling](tutorials/23-labels-and-meta-labeling.md): CUSUM events, HOSE triple-barrier labels, a meta-model on an SMA primary, sample weights and CPCV against a null.
24. [Portfolio risk measures](tutorials/24-portfolio-risk-measures.md): minimum variance against minimum CVaR against HERC out of sample, sector caps and whole 100-share lots.
25. [Tick-level backtesting](tutorials/25-tick-level-backtesting.md): a synthetic tape, a market maker, and how the queue model and latency move fills.
26. [Factor research with expressions](tutorials/26-factor-mining-with-expressions.md): Qlib-style expressions, Alpha360, a pre-registered factor against mining, and the deflated verdict.
27. [World macro data, point in time](tutorials/27-world-macro-data.md): a point-in-time store, live sources, a macro gate in a backtest, risk-free and USD reporting, growth/inflation quadrants.
28. [AI agents, data and charts](tutorials/28-ai-agents-data-and-charts.md): connect an agent over MCP, read run tables as resources, get charts as PNG images, chart macro series as of a date from the shell.
29. [Quant mathematics on a VN30F day](tutorials/29-quant-mathematics.md): realized variance under bounce noise and jump tests, Hawkes order flow, GLFT quotes and execution schedules on the tick grid, a Heston-priced covered warrant and its SVI smile, and a cointegrated pair.
30. [A global multi-strategy hedge fund](tutorials/30-global-hedge-fund.md): a synthetic global universe, four strategy pods, a platform with a drawdown ladder, an administrator with fees, equalisation and a gate, a risk report, smoothing-adjusted Sharpe and HAC alpha, and an HTML report.

## Guides

| Guide | Covers |
|---|---|
| [Getting started](getting-started.md) | Installation, the app, the CLI and your own data. |
| [Trap Bench](trapbench.md) | Fifteen synthetic traps (same-bar fills, search, survivorship, announcement lag, limit locks, T+2, dated rules, parity, holdout reuse, agent p-hacking, stop gaps, intrabar stop/target conflicts, T+2 stops, look-ahead indicators, margin calls) with independent oracles, and how VietQuant and other frameworks score on them. |
| [Studies and the lockbox](studies.md) | Search accounting: every trial recorded, the best result deflated by the true trial count (DSR) and checked for overfitting (PBO), and a holdout that opens once. |
| [AI agents (MCP)](mcp.md) | The guard-railed MCP server: agents research through VietQuant tools, every backtest is a counted trial, budgets are enforced and the lockbox stays sealed. |
| [Data engineering](data.md) | Tables, CSV/Parquet/SQL sources, resampling, quality audits and result exports. |
| [Features and factors](features.md) | Leakage-safe feature panels, 51 TA-Lib-style indicators and 38 candlestick patterns (compared with TA-Lib 0.8.3 by an optional test that is skipped when TA-Lib is not installed), similarity search, seasonality, rotation graphs, streaming indicators, factor reports and time-ordered splits. |
| [Expressions and factor mining](expressions.md) | A Qlib-compatible expression language, processors, an expression cache, point-in-time screens and factor mining whose every candidate is a counted trial. |
| [Alpha158 and Alpha360](alpha158.md) | Qlib's Alpha158 and Alpha360 feature sets in pure Python, matched against Qlib itself. |
| [Bars, events and labels](labels-and-bars.md) | Streaming consolidators (time, tick, volume, dollar, imbalance, run, Renko, range bars), CUSUM events, triple-barrier and meta labels with VN rules, sample uniqueness, fractional differencing, ADF and bet sizing. |
| [Model validation](model-validation.md) | Combinatorial purged cross-validation, feature importance (MDI, MDA, SFI, clustered), structural-break tests, microstructure, entropy and turbulence features. |
| [Analytics and robustness](analytics.md) | Risk and performance metrics, drawdown records, Monte Carlo risk of ruin, time-weighted returns, factor tearsheets, event studies, permutation tests and trade breakdowns. |
| [Market regimes](regimes.md) | Regime detection, persistence, regime filters and their validation. |
| [Reinforcement learning](rl.md) | Fifteen environments (trading, portfolio, execution, market making, hedging, optimal stopping, liquidation, routing, runtime, wealth, pairs, multi-asset statistical arbitrage, Vietnamese equities, strategy selection, multi-agent), 47 agents, reward shaping, evaluation, validation, tuning, offline RL and off-policy evaluation, imitation, vectorised environments, multi-agent training, deployment and Gymnasium. |
| [Synthetic markets](synth.md) | Path generators (GBM, Heston, rough Bergomi, Merton, OU, GARCH, regimes, cointegration, factor models with mean-reverting residuals), calibration, bootstraps, stress scenarios and OHLCV construction. |
| [Derivatives pricing](derivatives.md) | Black–Scholes, implied volatility, Merton jumps, binomial trees and Longstaff–Schwartz, the references for the derivative environments. |
| [Quantitative mathematics](quant-math.md) | Overview of the quant-maths modules, how each is validated against published values and reference libraries, and their limits. |
| [Volatility models and option pricing](volatility-models.md) | Characteristic-function pricing (COS, Carr–Madan, Lewis) for Heston, Bates, Kou, VG, NIG and CGMY; Heston calibration; SVI/SSVI, SABR and Dupire local volatility; the Crank–Nicolson PDE; Monte Carlo with QMC, variance reduction, AAD Greeks and MLMC; rough Heston. |
| [High-frequency econometrics and order flow](high-frequency-econometrics.md) | Realized measures under microstructure noise (TSRV, MSRV, realized kernel, pre-averaging, Hayashi–Yoshida), jump tests, Hawkes processes with goodness of fit, and fractional Brownian motion. |
| [Optimal market making and execution](market-making-and-execution.md) | GLFT and Cartea–Jaimungal–Penalva quotes, micro-price, queue models, Almgren–Chriss, Obizhaeva–Wang, transient-impact and Cartea–Jaimungal execution, impact calibration and an HJB solver. |
| [Statistical arbitrage, dependence and tail risk](statistical-arbitrage.md) | Engle–Granger and Johansen cointegration, Kalman smoothing and EM, OU bands (Bertram, Leung–Li, s-scores), copulas, extreme value theory and path signatures. |
| [Fixed income and rates](fixed-income.md) | Bonds, day counts, zero curves and bootstrapping, Nelson–Siegel and Svensson, swaps, caps, floors and swaptions, Vasicek, CIR and Hull–White. |
| [Credit risk](credit-risk.md) | Merton and Black–Cox, hazard curves and CDS pricing, the Vasicek portfolio model, the Basel IRB formula, copula loss simulation and CVA. |
| [Market risk validation and liquidity](market-risk.md) | VaR and expected-shortfall backtests, the Basel traffic light, scoring rules and forecast comparison, liquidity-adjusted VaR. |
| [Exotic options, FX and forwards](exotic-options.md) | Closed-form barrier, digital, lookback, Asian and spread options, FX options and delta conventions, quantos, cost-of-carry forwards. |
| [Time-series models](time-series.md) | ARMA and ARIMA by exact likelihood, vector autoregressions, and the KPSS, Phillips–Perron and Zivot–Andrews tests. |
| [Numerical core](numerics.md) | The pure-Python numerical layer: roots, linear algebra, FFT, quadrature, least squares, special functions, PDE, Sobol QMC and AAD. |
| [LLM training data](training-data.md) | `vietquant.training`: the exercise bank, grader and reward functions, preference pairs, tool-use conversations, pre-training corpus and the recipe build. |
| [Post-training](post-training.md) | Data, one reward core for TRL, verl, OpenRLHF and `verifiers`, the OpenRLHF reward server, LLaMA-Factory and Axolotl files, rejection sampling, decontamination, and the evaluate-compare-gate loop. |
| [Video material](video.md) | `vietquant.video`: from an agent's brief to analysis, storyboard, narration, captions, frames, animation components and an export bundle. |
| [Video design](video-design.md) | The design contract for video frames: tokens, type, grid, safe zones, charts, motion and the audit. |
| [Hedge fund simulation](hedge-fund.md) | `vietquant.fund`: a fund run from one JSON spec (`run_fund`, `vietquant fund`, the MCP `fund_run` tool): universe, pods, platform, accounting, risk and report. Global first (US equities and ETFs, CME futures, G10 FX, crypto perpetuals), Vietnam as one market. |
| [Global markets and data](global-markets.md) | The futures, FX, perpetual and ETF catalogue with its verification status, FX translation, calendar alignment, continuous futures, the synthetic global universe, the Kenneth French parser and data licensing. |
| [Systematic strategies](systematic-strategies.md) | Time-series momentum, trend, carry, value, risk parity and volatility management; Fama–French, momentum, quality and betting-against-beta factors; variance swaps, merger arbitrage and crypto basis. |
| [Fund platform](fund-platform.md) | Multi-manager pods: allocation, drawdown ladders, volatility targets, manager payouts, netting and factor monitoring. |
| [Fund accounting](fund-accounting.md) | Gates, lock-ups, management and performance fees with hurdles and high-water marks, equalisation, the `Decimal` administrator and its invariants. |
| [Fund risk, performance and attribution](fund-risk.md) | Smoothing-adjusted and Lo Sharpe ratios, HAC alpha, style and Brinson attribution, VaR and ES, stress tests, liquidity, limits and Kelly sizing. |
| [Markets](markets.md) | Venue rules for Vietnam, US equities, crypto, FX and futures: calendars, sessions, ticks, lots, price bands, settlement and fees; VN30F settlement, continuous futures, stock status, KRX auction priority, ETFs and covered warrants, foreign room. |
| [Orders and execution](orders.md) | Stop, stop-limit, MIT/LIT, trailing, bracket, OCO/OUO/OTO, GTD, MTL/MOK/MAK, post-only and reduce-only orders, intrabar policies, emulation on venues without native stops, T+n pending exits and lab `exits`. |
| [Financing, margin and settlement](financing.md) | Margin-loan and cash interest, borrow fees, perpetual funding, T+n cash settlement with advances, margin calls with forced liquidation, cash flows and time-weighted returns, initial positions, VN30F variation margin, expiry, limits and rolls, rights issues, foreign room and stock status. |
| [Strategy time features](strategies.md) | Multi-timeframe data with completed bars only, calendar schedules, warm-up, consolidators and position lifecycle hooks, identical in the bar engine and the runtime. |
| [Executors](executors.md) | Hummingbot-style position (triple barrier with trailing), DCA, grid, TWAP, arbitrage and cross-exchange market-making executors with controllers, identical in the bar engine and the runtime. |
| [Algorithm framework, sizers and nested execution](framework.md) | LEAN-style insights with scoring, portfolio construction, risk and execution models; backtrader-style sizers; Qlib-style nested execution of daily decisions on intraday bars with implementation shortfall. |
| [Live trading](live.md) | The event runtime: one strategy code path for backtest, replay, paper and live trading, with order management and pre-trade risk. |
| [Providers](providers.md) | Data feeds and brokers: what is free, what needs a key, what was verified, and the credentials each one reads. |
| [Hyperliquid](hyperliquid.md) · [Binance USD-M futures](binance-usdm.md) | Perpetual order books, trades and funding over websockets, history over REST, and testnet brokers with signed orders. |
| [Crypto perpetuals live](live-crypto.md) | Paper, testnet and live modes, reconciliation with the venue, and the kill switch. |
| [World macro and micro data](macro.md) | Official macro sources for Vietnam, the US, China, Japan, ASEAN, Europe, the Americas and every country the IMF, World Bank, OECD, BIS, ILO and DBnomics cover, plus company filings (SEC EDGAR, EDINET, ESEF), in a point-in-time store; concepts, dated regions, world panels, `Context.macro` and the World data page. |
| [Data lake](lake.md) | Parquet and DuckDB storage, incremental ingestion, event recording, compaction and content hashes. |
| [Portfolio construction](portfolio.md) | Covariance estimators, optimisers and constraints, Black–Litterman, risk analytics, factor model, cost-aware learned portfolios, the double-selection factor test, PCA residuals and the `optimized_portfolio` strategy. |
| [Portfolio estimators](portfolio-estimators.md) | Shrinkage, denoising and robust covariances, expected-return estimators, entropy pooling and Black–Litterman priors, and hierarchical allocation (HERC, NCO, Schur). |
| [Rebalancing and composition](rebalancing.md) | Calendar date and time rules, drift triggers and weight transforms, the `pipeline` algo-stack strategy and multi-strategy composition. |
| [Experiments and ML](experiments.md) | The run registry and reproduction, purged and walk-forward validation, model factories and the `ml_signal` strategy. |
| [Performance](performance.md) | The fast vectorised engine with signals, orders, stops and band locks, parameter sweeps, event-versus-fast parity, the native core and the benchmark suite. |
| [Parameter search and walk-forward](optimization.md) | Grid, random, Latin hypercube, Hyperband, TPE, Gaussian-process, genetic and CMA-ES search, parallel runs identical to serial, a result cache and walk-forward optimisation, with every trial counted. |
| [Tick-level (HFT) backtesting](hft.md) | Tick, L2 and L3 replay with two clocks, queue-position and latency models, partial-fill exchange models and accelerated fill screening. |
| [Fees, funding, calibration and divergence](hft-calibration.md) | Venue fee tiers, funding settlement in the tick simulator, latency and queue calibration from recordings, and simulated against real fills. |
| [Crypto order-flow alpha](crypto-alpha.md) | Order-flow imbalance, queue imbalance, micro-price, trade-sign and Hawkes signals with out-of-sample tests, markouts and a Research Card (`vietquant hft study`). |
| [Cross-venue market making](cross-venue.md) | Reference feeds of other venues in the tick simulator, a maker that quotes one venue at another's price, the `ref_lead` signal, and results on Hyperliquid quoted from Binance. |
| [Native hot path](hot-path.md) | Book, signal and quoting decisions in Rust with an identical Python reference, and the benchmark. |
| [Operations and protections](operations.md) | Trading protections, point-in-time universe filters and webhook/Telegram notifications. |
| [Telegram bot](bot.md) | Run, watch, pause, tune and A/B-test trading sessions and start research jobs from Telegram, with roles, confirmations and an audit log. |
| [Strategy audits](strategy-audit.md) | Look-ahead and recursive-indicator audits of any bar strategy. |
| [Deployment](deployment.md) | The authenticated API server, Docker, the docs site and the release workflows. |
| [Visualization](visualization.md) | Dashboards, tearsheets, SVG charts and notebook display. |
| [Layers and slots](layers.md) | The seven layers, the slots of each layer, and how to plug a component in, switch one off or run without the upper layers. |
| [Diagnostics](diagnostics.md) | Per-component timings, counters and errors rolled up by layer; `layers doctor`, `deps`, `extract`; `vietquant diag`. |
| [Plugins](plugins.md) | Shipping strategies, data sources, cost and slippage models, and market makers as packages. |
| [Research methods](research-methods.md) | Seven methods from peer-reviewed papers: statistical jump models, adaptive conformal inference, forecast evaluation, testing new factors, cost-aware learned portfolios, residual statistical arbitrage and rough volatility. |
| [Studio](studio.md) | Publishable Vietnamese market reports: data sources, bundles, the number and compliance checks, myth checks, strategy reviews and the optional LLM rewrite. |
| [Research Cards](research-cards.md) | The unit of output: one self-checking record per question with a claim built from computed numbers, a verdict, the rejection rule stated before the run, evidence, limits, cost and two hashes; `vietquant card show\|verify\|render\|reproduce`. |
| [Badges](badges.md) | What the `verified`, `reproduced` and `lockbox` badges check mechanically, from the rule table in code, and what they do not mean. |
| [Ask a question](ask.md) | `vietquant ask`, `quickstart` and `research-auto`: a question in Vietnamese or English becomes a pre-registered plan, runs on seeded synthetic data or your CSV, and writes a card; no network or key needed. |
| [Recipes](recipes.md) | `vietquant recipes`: 76 classic research questions as data (calendar effects, trend, momentum, costs, factors, regimes, look-ahead audits, Vietnam rules), each producing a sealed card. |
| [Products from a card](products.md) | `vietquant product`: an X thread, an article, a video brief, a paper-trading config or a research pitch, built from one card with the compliance lint. |
| [Signal feed](signal-feed.md) | `vietquant feed init\|publish\|close\|sign\|verify\|track\|show`: pre-registered exposures in a hash-chained log with optional SSH signatures, and a realised track record as a card. |
| [Research registry](registry.md) | `vietquant registry`: a git-hostable directory of sealed cards with an index, recorded reproductions and a static website. |
| [News and events](news-events.md) | `vietquant news`: a point-in-time news store, ingest from files and RSS, an event study that writes a card, and a video brief. |
| [Data catalog](data-catalog.md) | `vietquant data catalog`: every data source with its authentication, licence, redistribution terms, point-in-time dating and what was verified. |
| [Data packs](data-packs.md) | `vietquant data pack`: a content-hashed description of a dataset with a licence per file, cited by cards, that never redistributes licensed data. |
| [Plugin marketplace](marketplace.md) | `vietquant marketplace`: a JSON index of plugin packages with hash and SSH-signature checks and hash-pinned install plans; nothing is downloaded or installed for you. |
| [Publishing](publishing.md) | `vietquant publish`: push a training dataset or a model folder to the Hugging Face Hub with the standard library, as a dry run unless you pass `--yes`. |
| [Course](learn.md) | `vietquant learn`: eighteen lessons in Vietnamese and English with exercises seeded from your student id and graded by VietQuant. |
| [Evalbench](evalbench.md) | `vietquant evalbench`: a versioned benchmark of quant, research-method, trap and Vietnamese-rule questions whose keys VietQuant computes, with bootstrap intervals and a leaderboard. |
| [Evals](evals.md) | `vietquant evals`: 48 public quant, finance and business benchmarks at pinned revisions, rule and LLM-judge scorers, pass@k, maj@n, cluster-bootstrap intervals, paired checkpoint comparison, sweeps and CI gates. |
| [Agent skills](agent-skills.md) | `vietquant agent`: playbooks in the open Agent Skills format for Claude Code, Codex, Cursor and `AGENTS.md`, and the MCP configuration. |
| [Fine-tuning on the exercise bank](finetune.md) | An optional LoRA fine-tune of a small model on the training exercise bank with MLX on Apple silicon, in a separate environment. |
| [Vietnamese and English app](app-vietnamese.md) | The local web app in Vietnamese and English, and its Ask page. |
| [Methodology](methodology.md) | What the simulators model, the biases to avoid, and how to report results. |

## Playbooks

One-person businesses built on Research Cards. Each is about statistics and simulations, never investment advice, and each has a compliance section for Vietnam.

- [A weekly market research newsletter](playbooks/newsletter.md)
- [A finance explainer video channel](playbooks/video-channel.md)
- [A simulated fund and its pitch](playbooks/simulated-fund.md)
- [A paid backtest and research service](playbooks/research-service.md)

## Reference

| Reference | Covers |
|---|---|
| [Configuration](configuration.md) | Every field of the backtest and order-book JSON configs. |
| [CLI](cli.md) | All commands, grouped by workflow. |
| [Python API](python-api.md) | Using VietQuant as a library and writing strategies. |
| [R](r.md) | The R package. |
| [Architecture](architecture.md) | Package layout, invariants and data flow. |
| [Interface design](design.md) | The design contract for the app and the dashboards: tokens, components, states and the rules against generic, default-driven interfaces. |

## Project

[Contributing](https://github.com/0xharryriddle/VietQuant/blob/main/CONTRIBUTING.md) · [Security](https://github.com/0xharryriddle/VietQuant/blob/main/SECURITY.md) · [Code of Conduct](https://github.com/0xharryriddle/VietQuant/blob/main/CODE_OF_CONDUCT.md) · [Changelog](https://github.com/0xharryriddle/VietQuant/blob/main/CHANGELOG.md) · [Citation](https://github.com/0xharryriddle/VietQuant/blob/main/CITATION.cff)
