<div align="center">

# VietQuant

**Quantitative research and trading infrastructure where every number is verifiable.**

Backtests lie in known ways: they trade on prices you could not have traded, keep stocks that went bankrupt, read earnings before they were announced, apply today's exchange rules to last decade, and report the best of a thousand tries as if it were the only one. VietQuant is built so that each of these is either impossible or flagged. It is a research-to-fund platform for global markets: US equities and ETFs, CME futures, G10 FX and crypto perpetuals. Research, backtests, paper trading and broker adapters cover those markets and Vietnam; the hedge-fund layer (investor terms, accounting, pods, risk and reporting) is a simulation only and does not trade live. Vietnam (HOSE, HNX, UPCoM, VN30F) is a fully supported market with dated, sourced venue rules, not the only one. Everything the fund layer produces is a simulation on synthetic or user-supplied data, not a track record. Built in Vietnam, for every market. Use it as a Python library, a CLI, an app, an API server, an MCP server for AI agents, or an R package.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Core dependencies: none](https://img.shields.io/badge/core%20dependencies-none-brightgreen.svg)](docs/architecture.md#invariants)
[![R package](https://img.shields.io/badge/R-package-276DC3.svg?logo=r&logoColor=white)](docs/r.md)
[![Status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange.svg)](#project-status)

[Documentation](docs/README.md) · [Tutorials](#tutorials) · [Visual tour](#visual-tour) · [Examples](examples/README.md) · [Changelog](CHANGELOG.md) · [Tiếng Việt](README.vi.md)

![Backtest dashboard](docs/assets/viz-backtest.webp)

</div>

## Why VietQuant

- **Every trial counts.** A [`Study`](docs/studies.md) records every backtest, sweep point, model and agent run, deflates the best result by the number of trials actually run (deflated Sharpe ratio) and estimates the probability of backtest overfitting. A sealed holdout opens once.
- **Point-in-time by construction.** A [`Universe`](docs/data.md#point-in-time-universe-and-fundamentals) of listings, delistings and index memberships as of each date, fundamentals that become visible on their announcement date (restatements on theirs), and orders that fill no earlier than the next bar.
- **Venue rules as dated data.** Price bands, tick ladders, board lots, T+n settlement, auctions, taxes, holidays, corporate actions and futures margin, as sourced [versions with effective dates](docs/markets.md#rule-history): a backtest of 2017 runs under 2017's rules, and the 299 HNX stocks moving to HOSE on 2026-12-28 switch rules that day. CME futures contract specifications ship with their source URL and a per-contract verification flag (11 of 24 confirmed from CME search snippets; margins and perpetual-futures filters are placeholders).
- **From strategy to fund.** [`vietquant.fund`](docs/hedge-fund.md) runs a multi-strategy hedge fund as a simulation: investor terms with high-water marks, hurdles, gates and side pockets, share-class and series [accounting](docs/fund-accounting.md), pods with drawdown ladders on a [platform](docs/fund-platform.md), [systematic strategies](docs/systematic-strategies.md), [risk and attribution](docs/fund-risk.md) and an investor report, over [global markets](docs/global-markets.md). Every number comes from a seeded run on synthetic or user-supplied data.
- **One code path.** A bar strategy runs unchanged in the backtest engine, the event runtime's replay, a paper venue on a live feed, and a broker; the simulated venue enforces the same market rules and reproduces the engine's fills.
- **AI agents with guard rails.** `vietquant mcp` lets Claude, Codex or any MCP client research with VietQuant, over stdio or Streamable HTTP. Every backtest the agent runs is a counted trial under a budget, the lockbox stays sealed and every result carries its evidence. The agent can also read the data behind a result (dataset bars, run tables, point-in-time macro series) and look at PNG charts of it. MCP Apps hosts get an interactive dashboard ([guide](docs/mcp.md)).
- **Measured, not claimed.** The [Trap Bench](docs/trapbench.md) runs fifteen research and execution traps through VietQuant and other frameworks against independent oracles, Alpha158 and Alpha360 are [checked against Qlib](docs/alpha158.md) itself, indicators against TA-Lib and tick-level fills against hftbacktest, and [speed](docs/performance.md#5-versus-other-frameworks) is measured against backtrader, backtesting.py, NautilusTrader, vectorbt and Optuna on the same workload, losses included.
- **Zero core dependencies, local and reproducible.** The core is pure Python with exact `Decimal` money; pandas, NumPy, scikit-learn, LightGBM, PyTorch and the Rust core are optional. Every run is a JSON config with a seed, and the registry records config hashes, code versions and data fingerprints.

## Measured against other frameworks

The [Trap Bench](docs/trapbench.md) builds fifteen seeded synthetic worlds, each hiding one way a backtest can lie, and computes the realistic result with a small independent oracle that shares no code with the engine. Each framework then does the task the way its documentation does it, with default settings. `✓` reports the realistic result or refuses the trade; `✗` reports the inflated one; `–` has no way to express the task; *not run* could express it (Qlib's point-in-time operators, zipline's Pipeline loaders) but was not set up. The first ten rows were run on 2026-11-26 (zipline-reloaded 3.0.4) and the last five on 2026-11-27 (zipline-reloaded 3.2.1), except cells marked *doc*, which are read from the framework's documentation.

| Trap | VietQuant | vectorbt 1.2.1 | backtrader 1.9.78 | backtesting.py 0.6.6 | bt 1.4.1 | NautilusTrader 1.231 | zipline-reloaded | Qlib 0.9.7 |
|---|---|---|---|---|---|---|---|---|
| `same_bar`: fill at the close that made the signal | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | – |
| `search`: best of 500 noise strategies | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ *doc* | ✗ *doc* | ✗ *doc* |
| `survivorship`: delisted stocks dropped | ✓ | ✗ | ✗ | – | ✗ | – | ✗ | *not run* |
| `announcement_lag`: earnings read at period end | ✓ | – | – | – | – | – | *not run* | *not run* |
| `limit_lock`: buying a stock locked at its ceiling | ✓ | ✗ | ✗ | – | ✗ | ✗ | ✗ | ✗ |
| `settlement`: selling before T+2 | ✓ | ✗ | ✗ | – | ✗ | ✗ | ✗ | – |
| `rule_change`: today's rules applied to 2022 | ✓ | ✗ | ✗ | – | ✗ | ✗ | ✗ | – |
| `parity`: backtest and simulated venue disagree | ✓ | – | – | – | – | – | – | – |
| `lockbox`: holdout evaluated twice | ✓ | ✗ *doc* | ✗ *doc* | ✗ *doc* | ✗ *doc* | ✗ *doc* | ✗ *doc* | ✗ *doc* |
| `agent_search`: an AI agent's 200 tries | ✓ | – | – | – | – | – | – | – |
| `stop_gap`: a stop the market gaps through, filled at the stop price | ✓ | ✓ | ✓ | ✓ | – | ✓ | ✗ | – |
| `intrabar_conflict`: stop and target in one bar, the optimistic one taken | ✓ | ✗ | ✗ | ✗ | – | ✗ | ✗ | – |
| `t2_stop`: a protective stop on shares not yet settled (T+2) | ✓ | ✗ | ✗ | – | – | ✗ | ✗ | – |
| `lookahead_indicator`: a centred indicator that peeks ahead, unflagged | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | – |
| `margin_call`: a 1.9× margin loan never called in a crash | ✓ | – | – | ✗ | ✗ | ✗ | ✗ | – |

Several of these frameworks can pass a trap with custom code, and NautilusTrader and LEAN share one code path between backtest and live by design; the per-cell remarks ([first ten](benchmarks/trapbench/results/2026-11-26.md), [last five](benchmarks/trapbench/results/2026-11-27.md)) say how. The limit, settlement, rule-change and `t2_stop` traps test Vietnamese venue rules that the others do not model, which is exactly the inflation a researcher would get using them for HOSE. In `intrabar_conflict`, backtrader and backtesting.py are pessimistic but miss that an open already beyond the target fills the target. QuantConnect's MCP server, checked from its documentation, has no trial ledger for `agent_search`. Reproduce with `vietquant trapbench run` and [`benchmarks/trapbench`](benchmarks/trapbench/README.md).

The verdicts do not depend on a lucky seed: `vietquant trapbench robustness --seeds 1-20` rebuilds every world on 20 seeds, and VietQuant matches the oracle on all 300 runs while the naive path misses all 300.

## Features

| Area | What you get |
|---|---|
| **Verifiable research** | Search accounting with deflated Sharpe ratios and PBO across every trial, a one-shot lockbox, a point-in-time universe with delistings and index membership, announcement-dated fundamentals with a look-ahead audit, and the [Trap Bench](docs/trapbench.md). |
| **Markets** | Global first: US equities and ETFs (NYSE calendar, T+1), CME futures (contract specifications, sessions, placeholder margins), 24/5 G10 FX, and crypto spot and perpetuals ([global markets](docs/global-markets.md)). Vietnam is fully supported: venue profiles for HOSE, HNX, UPCoM, HOSE ETFs, covered warrants and VN30F (official holiday lists, lunar calendar, price bands with the wide listing-day band, lots, T+2, ATO/ATC, taxes, futures margin, settlement and expiry, stock status and restricted-stock auctions, foreign room). The Vietnam venues carry a sourced, dated rule history; global profiles carry their source and verification status. |
| **Hedge fund** | A simulated multi-strategy fund ([overview](docs/hedge-fund.md)): investor terms with equalisation, high-water marks, hurdles, gates and side pockets and the fund [accounting](docs/fund-accounting.md) behind them; a pod [platform](docs/fund-platform.md) with drawdown ladders and capital allocation; [systematic strategies](docs/systematic-strategies.md) (time-series momentum, trend following, cross-sectional long/short with an optional Daniel–Moskowitz crash guard, residual momentum, value–momentum and multi-factor blends, carry, risk-parity volatility targeting); a factor library and relative-value tools; [risk and attribution](docs/fund-risk.md); and an investor report in Markdown, HTML or JSON. Run it with `vietquant fund run` or the MCP `fund_run` tool. |
| **LLM training data** | `vietquant training` builds datasets for training models on quantitative finance and the Vietnamese market ([guide](docs/training-data.md)): 75 exercise generators whose answer keys VietQuant functions compute, with worked steps in Vietnamese and English (SFT); prompts with a grader and TRL-compatible reward functions (RLVR); preference pairs with eight named defects such as look-ahead, advice and wrong units (DPO/KTO); tool-use conversations over the real MCP tools; and a pre-training pipeline with a bilingual glossary, rulebooks, PII scrubbing, quality filters and near-duplicate removal. Recipes give byte-identical datasets with a dataset card and manifest. |
| **Post-training and evals** | [Post-training](docs/post-training.md): one reward for TRL, verl, OpenRLHF and `verifiers`, an OpenRLHF reward server, LLaMA-Factory and Axolotl files, rejection sampling (`training rft`), RL data from benchmark train splits with licences recorded and question-level decontamination. [Evals](docs/evals.md): 46 public quant, finance and business benchmarks (FinQA, TAT-QA, FinanceMath, FinanceReasoning, BizBench, MMLU-Pro business, FinBen, BizFinBench.v2, VMLU, Vals Finance Agent, FinSearchComp, GDPval and others) at pinned revisions, rule and LLM-judge scoring, pass@k and maj@n, paired checkpoint comparison, sweeps and CI gates |
| **Video material for agents** | `vietquant video` turns the data and news an agent collected into what its own video tool needs ([guide](docs/video.md), [design contract](docs/video-design.md)): an analysis of facts and ranked insights that reports news moves as coincidences, never causes; template storyboards for market wraps, news briefs and explainers; narration ready for TTS, SRT and WebVTT captions and retiming to measured voice-over; designed SVG frames per build, animated SVG and HTML components and an animation spec; and an audit of wording, number provenance, pacing, fit, contrast and safe zones. Also as the MCP `video` toolset. VietQuant does not encode the video. |
| **Research Cards and Ask** | The unit of output is a [Research Card](docs/research-cards.md): one claim built only from computed numbers, a verdict, the rejection rule stated before the run, evidence, limits, cost and two hashes that `vietquant card verify` re-checks. `vietquant ask` turns a Vietnamese or English question into a pre-registered plan and runs it with no network, model or key ([guide](docs/ask.md)); `research-auto` counts every hypothesis in one study. 76 [recipes](docs/recipes.md) are classic questions as data. [Badges](docs/badges.md) record what was checked mechanically. |
| **Data catalog and packs** | `vietquant data catalog` lists every data source with its authentication, licence, redistribution terms and point-in-time dating ([catalog](docs/data-catalog.md)); a [data pack](docs/data-packs.md) describes a dataset by content hash, with a licence per file, and cards cite it without redistributing licensed data. |
| **News and events** | A point-in-time news store (`published_at` against `captured_at`), ingest from JSONL, CSV and RSS/Atom, an event study that writes a card, and a video brief ([guide](docs/news-events.md)). |
| **Track record, registry and products** | A hash-chained [signal feed](docs/signal-feed.md) of pre-registered exposures with optional SSH signatures and a realised track record; a git-hostable [registry](docs/registry.md) of sealed cards with a static site; [products](docs/products.md) (thread, article, video brief, paper-trading config, pitch) made from one card. Four [playbooks](docs/playbooks/newsletter.md) show one-person businesses built on cards. |
| **Agents, benchmark and course** | [Agent skills](docs/agent-skills.md) for Claude Code, Codex and Cursor with the MCP configuration; [Evalbench](docs/evalbench.md), 316 computed questions that score an assistant on quant methods, traps and Vietnamese rules; a ten-lesson eighteen-lesson [course](docs/learn.md) in Vietnamese and English with graded exercises, from research hygiene to the mathematics of market making and production HFT engineering. |
| **Publishing and plugins** | [Hugging Face publishing](docs/publishing.md) as a dry run unless `--yes`; a [plugin marketplace](docs/marketplace.md) index with hash and SSH-signature checks and hash-pinned install plans. Plugins are not sandboxed. An optional [LoRA fine-tune](docs/finetune.md) on the exercise bank runs with MLX in its own environment. |
| **Backtesting** | Event-driven multi-asset bar engine with exact `Decimal` accounting, dated venue rules, a point-in-time universe, corporate actions with listing dates and simulated rights issues, commissions and taxes, slippage and market-impact models, participation caps, leverage and short limits. Opt-in account realism: margin interest and margin calls with forced liquidation, borrow fees, funding, T+n cash settlement with advances, deposits and withdrawals, VN30F variation margin, expiry and rolls, and foreign room ([financing](docs/financing.md)). A NumPy vectorised engine with the same timing for large sweeps, and an optional Numba-compiled one. |
| **Orders and execution** | Market, limit, stop, stop-limit, MIT, LIT, trailing, MTL/MOK/MAK, GTD, post-only and reduce-only orders; brackets, OCO/OUO/OTO groups and all-or-none baskets; HNX PLO, negotiated put-through orders and the odd-lot board; netting or hedging position modes; stops emulated where the venue has none, pending until T+2 shares settle; intrabar conflict policies; touch, through, probabilistic and queue-aware limit fills; seeded venue rejections; square-root, Almgren–Chriss and transient impact calibrated from your own fills; TWAP, VWAP, POV and iceberg algos, Almgren–Chriss, Obizhaeva–Wang and Gatheral–Schied–Slynko schedules as an algo, and implementation-shortfall TCA; Hummingbot-style position, DCA, grid, arbitrage and market-making executors. |
| **Parameter search** | Grid, random, Latin hypercube, successive halving, Hyperband, TPE, Gaussian-process, genetic and CMA-ES samplers with constraints, caching and parallel workers; walk-forward optimisation with purge and embargo; every trial counted for the deflated Sharpe ratio; stop grids on the vectorised engine. |
| **Strategy frameworks** | LEAN-style insights with scoring, portfolio construction, risk and execution models; backtrader-style sizers; Qlib-style nested execution of daily decisions on intraday bars with implementation shortfall; bt-style algo stacks; multi-timeframe data, schedules and warm-up identical in backtest and runtime ([framework](docs/framework.md)). |
| **Tick-level backtesting** | Tick, L2 and L3 replay with exchange and local clocks, hftbacktest-compatible queue and latency models, partial fills, fees with rebates and variable tick ladders, cross-checked fill for fill against hftbacktest; your own taker fills deplete the replayed book and can move later fill prices; an optional Rust core. Calibrated from your own recordings: feed and order latency, queue model, venue fees and perpetual funding, plus a report of simulated against real fills ([guide](docs/hft-calibration.md)). |
| **Crypto perpetuals** | Hyperliquid and Binance USD-M: order books, trades and funding recorded over websockets into the lake, order-flow alpha studies with markouts and a Research Card (`vietquant hft study`), market making on one venue priced from another (Binance leads Hyperliquid) with the result split in and out of sample and a four-hour paper session on live feeds checked by a session audit and a replay ([cross-venue](docs/cross-venue.md)), an HFT market-making kit for the simulator and the live runtime: a fair value with an online alpha from order-flow signals, pluggable quote models (GLFT, Avellaneda–Stoikov), an adverse-selection premium measured from markouts and a cancel-on-lead guard ([HFT kit](docs/hft-kit.md)), a fee study that replays a touch market maker once and re-prices its fills under fee scenarios against the spread (`vietquant hft fees`, [guide](docs/market-making-fees.md)), a Telegram bot that starts, watches (P&L, markouts, latency, lead-lag), pauses, tunes and A/B-tests sessions from a phone, with paired blocks and always-valid sequential statistics ([bot](docs/bot.md)), testnet brokers with signed orders, reconciliation and a kill switch, a mainnet gate, and a Rust quoting hot path ([Hyperliquid](docs/hyperliquid.md), [Binance USD-M](docs/binance-usdm.md), [live](docs/live-crypto.md)). |
| **Trading runtime** | Event bus, order management, pre-trade risk with a kill switch, accounting with settlement, financing and margin calls as in the bar engine, simulated, paper and broker venues, runtime TWAP/VWAP/POV/iceberg algos, TradingView-style signed webhook alerts, recording and deterministic replay. Adapters for Binance, Coinbase, Kraken, CCXT, Alpaca, OANDA, Finnhub, yfinance, FRED, SSI and DNSE, plus Vietnamese reference and flow data (listings, index members, price limits, status, foreign and proprietary flows, block trades) from the official SSI and DNSE APIs. |
| **Data lake** | Partitioned Parquet with exact decimals, DuckDB SQL, incremental ingestion from providers that never stores a forming bar as final, point-in-time reference snapshots, citations with content hashes for every fetched table, event recording and compaction. |
| **World macro and micro data** | Connectors to official sources, 33 of 40 without an API key: the IMF, World Bank, OECD, BIS, ECB, Eurostat, ILO, DBnomics (China NBS and 90+ others), UN Comtrade, FRED/ALFRED and the Philadelphia Fed real-time data set, national statistics offices and central banks (US Treasury, NY Fed, Federal Reserve Board, BLS, UK, Switzerland, Germany, Norway, Sweden, Canada, Japan, Korea, Hong Kong, Malaysia, Brazil, Mexico, Australia, France), Cboe volatility indices, World Bank commodity prices, and Vietnam's SBV, GSO, HNX yield curve and Vietcombank quotes. Company filings come from SEC EDGAR, EDINET and ESEF. Every value lands in a point-in-time store dated by when it became known (provider vintage, release calendar, first capture or a marked estimate), and `macro watch` polls latest-only sources so history accumulates. On top: canonical concepts with keyless-first source chains per country, regions with dated memberships, world panels, `Context.macro` in backtests, a macro filter strategy, time-varying risk-free rates, USD reporting and the World data page. Nothing is bundled; data downloads under each source's terms. |
| **Portfolio construction** | Ledoit–Wolf, OAS, EWMA, semicovariance, Gerber, graphical-lasso and denoised covariances; minimum-variance, mean–variance, maximum-Sharpe, risk-parity, risk-budgeting, HRP, HERC, NCO and Black–Litterman optimisers; mean-risk optimisation over 15 risk measures (CVaR, CDaR, MAD, EVaR and more) with group, cardinality, turnover and tracking-error constraints; entropy pooling; the Gârleanu–Pedersen aim portfolio with partial adjustment; evidence-aware fractional Kelly and a Grossman–Zhou drawdown cushion as sizers; whole-lot allocation; calendar and drift rebalancing and algo-stack strategies; portfolio weights learned from signals net of trading costs, the double-selection test of new factors, and out-of-sample PCA residuals for statistical arbitrage, traded by the `stat_arb_pca` (Avellaneda–Lee) and `pairs_trading` strategies ([statistical arbitrage](docs/statistical-arbitrage.md)). |
| **Machine learning** | Purged, walk-forward and combinatorial purged cross-validation, triple-barrier and meta-labels, information-driven bars, fractional differentiation, sample uniqueness weights and bet sizing; MDI, MDA, SFI and clustered feature importance; structural-break tests; scikit-learn, LightGBM and PyTorch models, plus XGBoost and CatBoost when you install them; ensembles and online learners; IC and quantile evaluation, out-of-sample R² and a panel Diebold–Mariano test, adaptive conformal intervals, top-k-drop model strategies, top-N picks against an index after costs with a rank buffer and a turnover cap (`vietquant factor topn`, [guide](docs/topn-costs.md)), and an experiment registry with reproduction checks. |
| **Reinforcement learning** | Fifteen environments with analytic or rule references: trading, portfolio allocation, optimal execution, Almgren–Chriss liquidation, smart order routing, market making, deep hedging, American-option stopping, Merton wealth management, pairs trading, multi-asset statistical arbitrage on factor residuals, Vietnamese equities under HOSE rules, strategy selection, the event runtime and a multi-agent market. Tabular, linear, policy-gradient, actor-critic (A2C, PPO), risk-sensitive, model-based, bandit, offline (FQI, CQL, IQL) and imitation agents, plus Stable-Baselines3 and PyTorch DQN-family agents. Off-policy evaluation, RL walk-forward, CSCV/PBO and deflated Sharpe, robustness and stress tests, hyperparameter search with a selection-bias report, multi-agent training, and Gymnasium adapters. |
| **Microstructure** | L3 price-time-priority order book with call auctions, Hawkes order-flow simulator, agent-based market with ABIDES-style per-agent latency and exchange delays, Avellaneda–Stoikov market maker and Cartea–Jaimungal execution in closed form, microprice, order-flow imbalance and Kyle's λ. An optional Rust core for the book and the auction. |
| **Analytics and regimes** | Sharpe, Sortino, Calmar, drawdown records, VaR/CVaR, Monte Carlo risk of ruin, adaptive conformal VaR with a Kupiec backtest, alphalens-style factor tear sheets, event studies, deflated Sharpe ratios; trend/range × quiet/volatile regimes, a causal HMM, statistical jump models, GARCH; trade-level research, filter validation, and look-ahead and recursive-feature audits of strategies. |
| **Simulation and pricing** | Synthetic markets (GBM, Heston, rough Bergomi, Merton jumps, OU, GARCH, regime switching, cointegrated pairs, factor models with mean-reverting residuals), a roughness estimator, bootstrap resampling, calibration and stress scenarios; Black–Scholes, implied volatility, binomial trees for American options and Longstaff–Schwartz. |
| **Quant mathematics** | Pure-Python, cross-checked against QuantLib, statsmodels, R `highfrequency`, hawkeslib, pyvinecopulib and iisignature: Heston, Bates, Kou, variance gamma, NIG and CGMY priced by COS, Carr–Madan FFT and Lewis; Heston calibration and QE paths; SVI/SSVI with arbitrage checks, SABR, Dupire local volatility and a Crank–Nicolson PDE; Sobol QMC, variance reduction, AAD Greeks and multilevel Monte Carlo; rough Heston and exact fractional Brownian motion; realized kernels, TSRV, pre-averaging, Hayashi–Yoshida and jump tests; Hawkes MLE, EM and goodness of fit; GLFT market making, micro-price, queue models, Obizhaeva–Wang and Cartea–Jaimungal execution; Johansen, Kalman EM, Bertram and Leung–Li bands, copulas, EVT and path signatures; bonds, zero curves, Nelson–Siegel, swaps, caps and swaptions, Vasicek, CIR and Hull–White; Merton, hazard curves and CDS, the Vasicek portfolio model, the Basel IRB formula and CVA; VaR and expected-shortfall backtests, scoring rules and liquidity-adjusted VaR; closed-form barrier, digital, lookback, Asian and spread options, FX options and quantos; ARIMA, VAR and unit-root tests ([overview](docs/quant-math.md)). |
| **Data engineering** | CSV, Parquet and DuckDB SQL sources, resampling and streaming bar consolidators, a data-quality audit usable as a pipeline gate, continuous futures, a Qlib-compatible expression language with Alpha158 and Alpha360, factor mining with every candidate counted, 51 TA-Lib-style indicators and 38 candlestick patterns, and tidy result tables for pandas, polars and Arrow. |
| **Visualization** | Self-contained HTML dashboards for backtests, parameter searches, factors, tick-level runs, event studies, order books, datasets, regimes, RL experiments, RL walk-forward, tuning, offline RL and multi-agent training, portfolios and efficient frontiers, trading sessions and market calendars; tearsheets; SVG charts; notebook display. |
| **Interfaces** | A local web app in Vietnamese and English with an Ask page ([guide](docs/app-vietnamese.md)), the `vietquant` CLI, an MCP server for AI agents (47 tools, including `ask` and `evals` toolsets), an authenticated REST and WebSocket API server with research endpoints, Docker images, a lazily loaded Python API, and an R package. |
| **Layers and extensibility** | Seven layers with imports that only point downward, checked by `vietquant layers check`. Every component kind is one of 32 slots (strategies, quote models, covariance estimators, optimizers, risk measures, features, ML models, RL agents, providers, benchmarks, MCP toolsets and more): plug a component in from your code or an installed package, switch any component off, or run a process with the upper layers removed ([guide](docs/layers.md)). `vietquant layers doctor` checks every layer and component, `layers extract` copies a module with what it needs into another project, and `vietquant diag` shows which layer and component is slow or failing ([diagnostics](docs/diagnostics.md)). Strategies, data sources, cost and slippage models, market makers, market profiles and providers ship as ordinary plugins; operations add freqtrade-style protections and webhook or Telegram notifications. |

## Installation

VietQuant requires Python 3.11 or later. The current release is [0.4.0](https://github.com/0xharryriddle/VietQuant/releases/tag/v0.4.0). It is not on PyPI yet, so install it from GitHub:

```bash
pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"
# or the wheel attached to the release
pip install "https://github.com/0xharryriddle/VietQuant/releases/download/v0.4.0/vietquant-0.4.0-py3-none-any.whl"
```

Drop `@v0.4.0` from the first command to install the latest `main` instead.

VietQuant is two distributions built from one source tree. `vietquant` is the quant core: data, backtesting, order books, models, the runtime, the app, the API server and the chat bot. `vietquant-agents` adds what builds on it: Research Cards, `ask` and `recipes`, news, products, the signal feed, the registry and marketplace, Studio, video, the MCP server, agent skills, training data, Evalbench, evals, the course and Hugging Face publishing. Install both for everything in this README:

```bash
pip install \
  "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0" \
  "vietquant-agents @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0#subdirectory=packages/vietquant-agents"
```

`vietquant-agents` requires the same version of `vietquant`. With the core alone, `vietquant --help` still lists every command and marks the ones that need `vietquant-agents` (`ask`, `card`, `studio`, `mcp`, `evals`, ...); running one prints one line that names the distribution and the install command, and exits 2. Core options that write a card (`vietquant lab backtest --card`, `fund --card`), the app's Ask page and the Trap Bench's MCP trap say the same. Both wheels install into the same `vietquant/` directory, and no file belongs to both ([architecture](docs/architecture.md#two-distributions)). The Docker bot image includes `vietquant-agents`; the API server image does not need it.

| Extra | Adds | Install |
|---|---|---|
| `data` | pandas, polars, pyarrow, duckdb (file sources, data lake) | `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` |
| `live` | websockets, msgpack (streaming feeds and brokers) | `pip install "vietquant[live] @ git+…"` |
| `providers` | ccxt, yfinance | `pip install "vietquant[providers] @ git+…"` |
| `fast` | numpy (vectorised engine) | `pip install "vietquant[fast] @ git+…"` |
| `jit` | numba (compiled vectorised engine, `engine="numba"`) | `pip install "vietquant[jit] @ git+…"` |
| `ml` | numpy, scikit-learn, lightgbm | `pip install "vietquant[ml] @ git+…"` |
| `rl` | gymnasium (Gymnasium adapters) | `pip install "vietquant[rl] @ git+…"` |
| `studio` (of `vietquant-agents`) | matplotlib (PNG charts for Studio reports) | `pip install "vietquant-agents[studio] @ git+…#subdirectory=packages/vietquant-agents"` |
| `drl` | PyTorch, Stable-Baselines3, sb3-contrib | `pip install "vietquant[drl] @ git+…"` |
| `agents` | the `vietquant-agents` distribution, pinned to this version (resolved from an index or `--find-links`; from GitHub use the two-requirement command above) | `pip install "vietquant[agents]"` |
| `all` | every extra of the core except `agents`, `drl` and `jit` | `pip install "vietquant[all] @ git+…"` |

The optional Rust core builds with `maturin develop --release -m rust/vietquant-core/Cargo.toml`; a Docker image runs the API server (see [deployment](docs/deployment.md)).

For R, run `remotes::install_github("0xharryriddle/VietQuant@v0.4.0", subdir = "r/vietquant")` and then `vietquant::vq_install()`. See [R](docs/r.md).

## Quick start

Ask a question and get one self-checking [Research Card](docs/research-cards.md). `vietquant quickstart` runs the 20/50 SMA crossover recipe on seeded synthetic data, with no network, key or data file, and writes `card.json`, `card.md` and `card.html`:

```console
$ vietquant quickstart --lang en --out card-demo
SMA 20/50 crossover
===================

Verdict: Not supported
Question: Does the 20/50 SMA crossover work?
Hypothesis: The SMA crossover 20/50 strategy earns a positive Sharpe ratio that remains statistically significant after costs and after counting every configuration tried.
  → Reject if the deflated Sharpe probability of the best of the 3 configurations tried is below 0.95, or PBO exceeds 0.5, or the look-ahead audit fails. Inconclusive if the sample is shorter than the minimum track record length.

On seeded synthetic data (seed 7, 756 days), SMA crossover 20/50 had a Sharpe ratio of 0.72 and a maximum drawdown of −15.0%; after counting 3 trials, the deflated Sharpe probability of the best configuration is 86% and the probability of backtest overfitting (PBO) is 88%, above the 50% bar, so the hypothesis is not supported.
…
Trials counted: 3 · Deflated Sharpe probability: 0.86 · Probability of backtest overfitting: 0.88 · Look-ahead audit: pass
…
result_sha256 71ca31929d39f479  card_sha256 6f7a34bc58508707
hashes OK
Rerun command: vietquant recipes run sma-20-50 --lang en --seed 7
Statistics on historical or simulated data, not investment advice.
```

Then ask your own question in Vietnamese or English, check the card and rerun it:

```bash
vietquant ask "Is there a January effect?" --card january.html     # plan, run, card
vietquant ask "Hiệu ứng tháng 1 có tồn tại không?" --lang vi --plan   # only the pre-registered plan
vietquant card verify card-demo/card.json                          # re-hash: exit 1 if edited
vietquant card reproduce card-demo/card.json                       # rerun and compare hashes
vietquant recipes list                                             # 76 ready-made research questions
```

A card says what was tested, how many trials it took, and what the result does not show; it is a statistic or a simulation, never advice. See [ask](docs/ask.md), [recipes](docs/recipes.md) and [badges](docs/badges.md).

### More commands

Every dashboard below comes from one command on the bundled synthetic examples. Add `--card OUT` to `lab backtest`, `fund run|demo`, `video export` or `training build` to also write a Research Card:

```bash
vietquant trapbench run                                                          # fifteen research traps, each against an independent oracle
vietquant trapbench robustness --seeds 1-20                                      # every trap again on 20 seeds
vietquant markets vn.hose --history                                              # dated, sourced venue rule versions
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html  # backtest, sweep and factor report
vietquant lab backtest examples/lab/backtest_vn_hose.json                        # the same engine under HOSE rules
vietquant live run examples/live/backtest_sma.json                               # the event runtime, same fills
vietquant lab book examples/lab/orderbook.json --html book.html                  # order book and market maker
vietquant regime study examples/lab/regime_study.json --html regimes.html        # market regimes and validation
vietquant rl run examples/lab/rl_execution.json --html rl.html                   # train and evaluate an RL agent
vietquant rl walk-forward examples/rl/walk_forward.json --html wf.html           # retrain and test an agent fold by fold
vietquant rl offline examples/rl/offline.json --html offline.html                # offline RL checked by off-policy evaluation
vietquant data inspect examples/data/bars_dirty.csv --html quality.html          # data-quality audit
vietquant fund demo --html fund.html                                             # a simulated global multi-strategy fund and its investor report
vietquant training build examples/training/recipe.json --out quant-data          # LLM training data with a dataset card
vietquant video export examples/video/brief.json --out video-kit                 # storyboard, frames, captions, animation for a finance video
vietquant app --open                                                             # all of the above, interactively
```

The fund demo needs no data and no account: it runs a seeded multi-strategy fund on synthetic global markets and writes a self-contained HTML investor report (`vietquant fund demo --seed N` changes the seed; without `--html` it prints the report as Markdown). To run your own fund, write a JSON spec like [`examples/fund/global_multistrat.json`](examples/fund/global_multistrat.json) and run `vietquant fund run SPEC --html report.html`. The [hedge-fund guide](docs/hedge-fund.md) explains the spec.

Live market data and paper trading need no account on the public crypto feeds:

```bash
vietquant providers                                                   # what each provider offers and needs
vietquant feed tail binance --symbols BTCUSDT --channels trades --limit 5
vietquant live run examples/live/paper_binance_market_maker.json --duration 60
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

Step-by-step walkthroughs; each one runs end to end on synthetic data (tutorial 12 also uses a public live feed).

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
| 9 | [The Vietnamese market](docs/tutorials/09-vietnamese-market.md) | Backtest under HOSE rules: price bands, lots, T+2, ATC orders, the sale tax and corporate actions. |
| 10 | [Portfolio optimization](docs/tutorials/10-portfolio-optimization.md) | Compare covariance estimators and optimisers, decompose risk, and backtest an optimized portfolio. |
| 11 | [A machine-learning pipeline](docs/tutorials/11-ml-pipeline.md) | Train with purged walk-forward validation, evaluate, backtest the predictions and track the experiment. |
| 12 | [From backtest to paper trading](docs/tutorials/12-paper-trading.md) | Check runtime parity, write a tick strategy, paper-trade a real feed, record and replay it, and use the kill switch. |
| 13 | [Deep hedging and derivatives](docs/tutorials/13-deep-hedging-and-derivatives.md) | Price options, hedge a short call under costs against delta and Whalley–Wilmott, and exercise American options against LSM. |
| 14 | [Offline RL and off-policy evaluation](docs/tutorials/14-offline-rl-and-ope.md) | Learn from logged decisions with FQI, CQL and behaviour cloning, and check them with IS, WIS, doubly robust and FQE estimates. |
| 15 | [Validating RL strategies](docs/tutorials/15-validating-rl-strategies.md) | Walk-forward retraining, the probability of backtest overfitting, deflated Sharpe ratios, stress tests and honest tuning. |
| 16 | [Multi-agent markets](docs/tutorials/16-multi-agent-markets.md) | Train market makers together, run fictitious self-play and leagues, and measure exploitability and market quality. |
| 17 | [RL execution and deployment](docs/tutorials/17-rl-execution-and-deployment.md) | Liquidate against Almgren–Chriss, route orders across venues, and run a trained agent in a paper trading node. |
| 18 | [Research methods from the literature](docs/tutorials/18-research-methods.md) | Jump-model regimes and their look-ahead trap, conformal VaR, forecast and factor tests, learned portfolios with random features, rough volatility and a CNN-transformer statistical-arbitrage allocator. |
| 19 | [Publishable market reports with Studio](docs/tutorials/19-studio-reports.md) | Build a daily market report, a myth check, an index history and an independent strategy review as verified bilingual X threads, TikTok carousels, articles and charts. |
| 20 | [Verifiable research end to end](docs/tutorials/20-verifiable-research.md) | See the traps that make backtests lie, trade under the rules and listings of each date, count every try, open a sealed lockbox once, and let an AI agent research without hiding its tries. |
| 21 | [Stops and brackets on HOSE](docs/tutorials/21-stops-and-brackets.md) | Protect a position with an emulated stop and a bracket under T+2 and ±7% bands, see gap-through fills, compare intrabar policies and wrap a whole strategy in `exits`. |
| 22 | [Parameter search and walk-forward](docs/tutorials/22-parameter-search-and-walk-forward.md) | Compare random, TPE and grid search, run walk-forward optimisation, and count every trial in a study with the deflated Sharpe ratio. |
| 23 | [Labels and meta-labelling](docs/tutorials/23-labels-and-meta-labeling.md) | Build CUSUM events and HOSE triple-barrier labels, meta-label an SMA primary, weight samples and evaluate with CPCV. |
| 24 | [Portfolio risk measures](docs/tutorials/24-portfolio-risk-measures.md) | Compare minimum variance, minimum CVaR and HERC, add sector caps and turn weights into whole 100-share lots. |
| 25 | [Tick-level backtesting](docs/tutorials/25-tick-level-backtesting.md) | Run a market maker on a synthetic tape and compare queue models and latency. |
| 26 | [Factor research with expressions](docs/tutorials/26-factor-mining-with-expressions.md) | Write Qlib-style expressions, build Alpha360, and mine factors with every try counted. |
| 27 | [World macro data](docs/tutorials/27-world-macro-data.md) | Fetch official macro series point in time, gate a backtest on them without look-ahead, and report Sharpe and USD returns against them. |
| 28 | [AI agents, data and charts](docs/tutorials/28-ai-agents-data-and-charts.md) | Connect an agent over MCP, let it read the tables behind a backtest and look at charts of them, and chart macro series as of a date. |
| 29 | [Quant mathematics on a VN30F day](docs/tutorials/29-quant-mathematics.md) | Measure noisy intraday variance and jumps, fit Hawkes order flow, quote and execute on the 0.1-point tick, price a covered warrant under Heston and fit its smile, and test a cointegrated pair. |
| 30 | [A global multi-strategy hedge fund](docs/tutorials/30-global-hedge-fund.md) | Run a simulated multi-strategy fund on global markets: investor terms and accounting, pods with drawdown ladders, systematic strategies, risk and attribution, and the investor report. |

Runnable notebooks live in [`examples/notebooks`](examples/notebooks): data to backtest, feature research, market regimes, and reinforcement learning.

## Visual tour

All panels below are exported from dashboards built on the bundled synthetic examples: the [quick-start](#quick-start) commands, and for the market, runtime, portfolio and agent views the builders in the [visualization guide](docs/visualization.md#portfolio-runtime-market-and-agent-dashboards). Dashboards are interactive (zoom, pan, orbit, sort) and fully offline.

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

![Deep hedging: a CEM hedger against Black–Scholes delta, Whalley–Wilmott, Leland and no hedge under 0.2% costs](docs/assets/gallery/viz-rl-hedging.webp)

![RL walk-forward: per-fold returns and stitched out-of-sample equity of a retrained agent against buy-and-hold and flat](docs/assets/gallery/viz-rl-walk-forward.webp)

![Offline RL: importance-sampling, doubly robust and fitted-Q estimates against the online truth, with effective sample sizes](docs/assets/gallery/viz-rl-offline.webp)

![Hyperband tuning: score against budget per bracket and a selection-bias report](docs/assets/gallery/viz-rl-tune.webp)

![Multi-agent training: two learning market makers among a trader, with spread, depth and volatility per round](docs/assets/gallery/viz-rl-marl.webp)

### Market rules

![HOSE in 2026: official closures, session phases, the tick ladder and the ±7% price band around a 48,000 VND reference](docs/assets/gallery/viz-markets.webp)

### Trading runtime

![A momentum backtest on the event runtime: a daily loss limit arms the kill switch (dashed line) and later orders are rejected](docs/assets/gallery/viz-runtime.webp)

### Portfolio construction

![Eight synthetic sectors: efficient frontier with six optimisers, HRP-ordered correlations, weights, risk contributions and factor risk decomposition](docs/assets/gallery/viz-portfolio.webp)

### Agent-based market

![A simulated multi-agent market: spread, imbalance and order flow, fat-tailed returns against a normal fit, and autocorrelation of absolute returns above the white-noise band](docs/assets/gallery/viz-agents.webp)

### Data quality

![Data-quality dashboard](docs/assets/viz-dataset.webp)

## Documentation

The documentation is also published as a website at [https://0xharryriddle.github.io/VietQuant/](https://0xharryriddle.github.io/VietQuant/), with the public [research registry](https://0xharryriddle.github.io/VietQuant/research/) of sealed cards and the [Evalbench leaderboard](https://0xharryriddle.github.io/VietQuant/leaderboard/). The `Docs` workflow rebuilds it on every push to `main`; `tools/build_site.sh` builds the same pages locally.

| Guide | Covers |
|---|---|
| [Getting started](docs/getting-started.md) | Installation, the app, the CLI and your own data |
| [Strategy and mathematics atlas](docs/atlas.md) · [Crypto HFT playbook](docs/hft-playbook.md) · [Curriculum](docs/curriculum.md) | Thirteen families of trading strategies and their mathematics, from academic papers to industrial practice, each mapped to the VietQuant module that implements it; Jeff Yan's crypto HFT principles mapped to VietQuant tools; a staged path from mathematics to production HFT with books, courses and lessons |
| [Trap Bench](docs/trapbench.md) · [Studies](docs/studies.md) · [AI agents (MCP)](docs/mcp.md) | The traps and how frameworks score; search accounting and the lockbox; the guard-railed agent server, its data resources and its charts |
| [Configuration](docs/configuration.md) | Every field of the backtest and order-book configs, including market rules and corporate actions |
| [Markets](docs/markets.md) | Venue rules for Vietnam, US equities, crypto, FX and futures |
| [Hedge fund](docs/hedge-fund.md) · [Fund accounting](docs/fund-accounting.md) · [Fund platform](docs/fund-platform.md) | The simulated fund layer: terms, accounting, equalisation, pods, drawdown ladders and reports |
| [Systematic strategies](docs/systematic-strategies.md) · [Fund risk](docs/fund-risk.md) · [Global markets](docs/global-markets.md) | Registered strategies and factors; risk, sizing and attribution; US equities, CME futures, G10 FX and crypto perpetuals |
| [Live trading](docs/live.md) · [Providers](docs/providers.md) | The event runtime, risk and venues; data feeds and brokers |
| [Hyperliquid](docs/hyperliquid.md) · [Binance USD-M](docs/binance-usdm.md) · [Crypto live](docs/live-crypto.md) | Perpetual futures data and brokers, reconciliation and the kill switch |
| [HFT calibration](docs/hft-calibration.md) · [Crypto alpha](docs/crypto-alpha.md) · [Cross-venue](docs/cross-venue.md) · [HFT kit](docs/hft-kit.md) · [Hot path](docs/hot-path.md) · [Telegram bot](docs/bot.md) | Fees, funding, latency and queue calibration; order-flow signals and markouts; quoting one venue from another's prices; the native quoting core; operating sessions from Telegram |
| [Data engineering](docs/data.md) · [Data lake](docs/lake.md) | Tables, file and SQL sources, quality audits; Parquet and DuckDB storage and ingestion |
| [Features and factors](docs/features.md) · [Alpha158](docs/alpha158.md) · [Market regimes](docs/regimes.md) | Feature panels, point-in-time inputs and factor reports; Qlib's Alpha158 checked against Qlib; regime detection and validation |
| [Research Cards](docs/research-cards.md) · [Badges](docs/badges.md) · [Ask](docs/ask.md) · [Recipes](docs/recipes.md) | The unit of output and its hashes; what the badges check; asking a question; 76 questions as data |
| [Products](docs/products.md) · [Signal feed](docs/signal-feed.md) · [Registry](docs/registry.md) · [News and events](docs/news-events.md) | Thread, article, video brief, paper config and pitch from a card; a hash-chained track record; sealed cards and a static site; a point-in-time news store and event studies |
| [Data catalog](docs/data-catalog.md) · [Data packs](docs/data-packs.md) | Sources with their licences; content-hashed datasets with a licence per file |
| [Playbooks](docs/playbooks/newsletter.md) | [Newsletter](docs/playbooks/newsletter.md), [video channel](docs/playbooks/video-channel.md), [simulated fund](docs/playbooks/simulated-fund.md) and [research service](docs/playbooks/research-service.md), with Vietnam compliance notes |
| [Course](docs/learn.md) · [Evalbench](docs/evalbench.md) · [Agent skills](docs/agent-skills.md) | A Vietnamese and English course; a benchmark for AI assistants; skills for coding assistants |
| [Publishing](docs/publishing.md) · [Marketplace](docs/marketplace.md) · [Fine-tuning](docs/finetune.md) | Hugging Face publishing; a signed plugin index; an optional MLX LoRA fine-tune |
| [Vietnamese and English app](docs/app-vietnamese.md) | The local app in two languages |
| [Studio](docs/studio.md) | Publishable, verifiable Vietnamese market reports: X threads, articles and charts in Vietnamese and English, with number and compliance checks |
| [LLM training data](docs/training-data.md) | Exercise bank, grader and reward functions, preference pairs, tool-use conversations, pre-training corpus and recipes |
| [Post-training](docs/post-training.md) · [Evals](docs/evals.md) | Rewards and framework files, rejection sampling, decontamination; public benchmarks, checkpoint comparison and gating |
| [Video material](docs/video.md) · [Video design](docs/video-design.md) | Briefs, analysis, storyboards, narration, captions, frames, animation components and the design contract |
| [Portfolio construction](docs/portfolio.md) · [Experiments and ML](docs/experiments.md) | Optimisers and risk models; the run registry and model validation |
| [Reinforcement learning](docs/rl.md) | Environments, agents, deep RL, offline RL and off-policy evaluation, validation and tuning, multi-agent training, deployment, Gymnasium |
| [Synthetic markets](docs/synth.md) · [Derivatives](docs/derivatives.md) | Stochastic models, bootstrap, calibration and scenarios; option pricing, Greeks, American exercise |
| [Performance](docs/performance.md) · [Deployment](docs/deployment.md) | Vectorised engine, Rust core, benchmarks and measured comparisons with other frameworks; API server, Docker and workflows |
| [Visualization](docs/visualization.md) | Dashboards, tearsheets, SVG charts, notebooks |
| [Python API](docs/python-api.md) · [CLI](docs/cli.md) · [R](docs/r.md) | Library usage, every command, the R package |
| [Layers and slots](docs/layers.md) · [Plugins](docs/plugins.md) | The layer stack, plugging components in and switching them off; extending VietQuant with packages |
| [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) | Design and invariants; what the simulators model and the biases to avoid |

## Project status

VietQuant is pre-1.0; the current release is `0.4.0` ([release notes](https://github.com/0xharryriddle/VietQuant/releases/tag/v0.4.0)). The public API is the set of names in `vietquant.__all__`; it may still change between minor versions, and every change is recorded in the [changelog](CHANGELOG.md).

> [!IMPORTANT]
> Results from backtests, simulators and paper trading are not evidence of tradable performance, and nothing here is investment advice. Broker adapters (SSI, DNSE, Alpaca, OANDA, Binance testnet) follow the providers' documentation but **have not been exercised against real accounts**; public crypto feeds and yfinance were checked live, as recorded in `vietquant providers`. Orders reach a real broker only in `live` mode with both `--live` and an acknowledgement in the config. Read the [methodology](docs/methodology.md) and [live trading](docs/live.md) limits before relying on any of it.

## Contributing

Bug reports, feature requests and pull requests are welcome. Start with [CONTRIBUTING](CONTRIBUTING.md), which covers setup, the local verification gate and the code rules, and follow the [Code of Conduct](CODE_OF_CONDUCT.md). Report vulnerabilities privately as described in [SECURITY](SECURITY.md).

## Citation

If VietQuant supports your research, please cite it. GitHub's **Cite this repository** button reads [`CITATION.cff`](CITATION.cff).

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright © 2026 Nguyen Thai Cong (Harry Riddle). See [NOTICE](NOTICE).
