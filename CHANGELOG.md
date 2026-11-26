# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project is pre-1.0, so any release may contain breaking changes; each one is listed here.

## [Unreleased]

### Changed

- The app and the dashboards are redesigned on a written design contract ([Interface design](docs/design.md)), built from published rules against generic AI-generated interfaces (Anthropic's frontend-design skill, Impeccable, Vercel's web interface guidelines, NN/g, Tufte and Few, among others).
  - Light and dark themes from one set of colour tokens shared by the app and the standalone dashboards. The theme follows the system, or System, Light or Dark in the sidebar. Gain and loss are always signed, never colour alone.
  - Every run page has settings on the left and results on the right. Before a run, the page describes in plain words what will run. While it runs, it shows the elapsed time and Cancel. Afterwards it says when the run finished, offers the exports and flags a result made with settings you have since changed. Errors say what to change.
  - Settings use plain labels with units instead of parameter names. They are checked when you leave the field, and Run takes you to the first invalid one. Presets ("Start from"), "Edit as JSON", and Reset with Undo are available on every run page.
  - Dashboards open with a run statement (one sentence on what happened compared with the benchmark) and the provenance needed to reproduce the run. At most four headline figures come with context; the rest are in a list. Legends sit above the plot instead of over the data, and the 3-D views (order book, sweep surface) open on request with "Show 3-D view". Sentence case everywhere, no glow.
  - Payload labels read as words: "Walk-forward Sharpe" (was "WF OOS Sharpe"), "Trend Sharpe, gated", "Maker P&L", "Realized volatility (session)", "Agent minus best baseline". The regime study's look-ahead note starts "Look-ahead, for teaching only" instead of "LOOK-AHEAD".
  - The Runs page replaces the home card grid with a list of what you can start and a table of recent runs.
  - The RL page lists only the environments that have app defaults, which fixes a crash when another environment was selected.

## [0.1.0] - 2026-11-26

First public release, published on [GitHub](https://github.com/0xharryriddle/VietQuant/releases/tag/v0.1.0) (wheel and sdist attached; not on PyPI). The `Changed` entries below are relative to earlier development snapshots on `main`.

### Added

- Verifiable research: every result checked against the traps that make backtests lie.
  - Point-in-time universe (`Universe`, `Listing`, `Membership`, CSV loaders; [guide](docs/data.md#point-in-time-universe-and-fundamentals)): listings, venue transfers, delistings with a `delist_value`, and index memberships queried as of a date.
  - Announcement-dated fundamentals (`FundamentalStore`, `load_fundamentals_csv`): `asof` sees a value only from its `available_at`, restatements only from their own announcement, and `audit_lookahead` flags any value used before it was published.
  - `compute_features`, `cross_sectional_rank`, `winsorize` and `factor_report` take `universe=`/`index=` (rows restricted to the symbols listed, or index members, on each date) and `fundamentals=` with `fundamental_fields=` (as-of join on announcement time); `restrict_to_universe`.
  - Search accounting (`Study`, [guide](docs/studies.md)): every backtest, sweep point, model and agent run is a recorded trial in the experiment database; `report()` deflates the best Sharpe by the true trial count (DSR), estimates the probability of backtest overfitting (CSCV/PBO) and gives a verdict. `seal`, `research_view` and `open_lockbox` keep a final holdout that opens once (`LockboxSpent`; a forced reopening marks the study contaminated). `fast.sweep(..., study=)`, lab configs with a `study` key, and `vietquant study list|show|report|seal`.
  - `vietquant mcp` ([guide](docs/mcp.md)): a Model Context Protocol server on stdio for AI agents, with markets, datasets, strategies, backtests, study reports, the lockbox and the trial budget as tools. Every backtest is a counted trial, the sealed period is invisible to research tools, and every result carries its config hash, data fingerprint and code version.
  - Qlib's Alpha158 feature set in pure Python (`alpha158`, `alpha158_names`; [guide](docs/alpha158.md)), checked against Qlib 0.9.7's own output to float32 precision.
  - Dated venue rules (`Rulebook`, `RuleVersion`, `get_rulebook`, `list_rulebooks`, `venue_transfer`; [guide](docs/markets.md#rule-history)): every venue's rules as sourced, effective-dated versions; `at(day)` returns the version in force. Vietnam's history covers HOSE from 2016-09-12 (lot 10 → 100 on 2021-01-04, shares sellable from the afternoon of T+2 instead of T+3 on 2022-08-29, the odd-lot board on 2022-09-12, KRX's `MP` → `MTL` on 2025-05-05), HNX and UPCoM from 2022-08-29, and `hnx_to_hose` for the 299 stocks that move to HOSE on 2026-12-28. Lab configs use the rulebooks, so a backtest of 2017 runs under 2017's lot size and settlement.
  - Engine: `BacktestConfig.markets` takes a `Rulebook` per symbol; `BacktestConfig.universe` rejects orders in unlisted symbols and closes holdings at their `delist_value` when the listing ends; `Context.is_listed`, `listed` and `members`; the wide price band on a listing day and after a suspension of `wide_band_after_days` (`MarketRules.wide_band`); bonus and split shares unsellable before `CorporateAction.listing_date`; futures positions count at their initial margin in the leverage check (`MarketRules.margin`).
  - The runtime's simulated venue applies the bar engine's market rules on bar-fed instruments (fill windows, price bands, locked limits, T+n, lot and tick conformance), and the risk engine checks bar-fed sells against settlement at the session the order can trade, so both give the engine's fills under Vietnamese rules.
  - Trap Bench (`vietquant.trapbench`, `vietquant trapbench run|export|robustness`; [guide](docs/trapbench.md)): ten synthetic worlds with a known answer (same-bar fills, multiple testing, survivorship, announcement lag, locked limits, settlement, a rule change, backtest/runtime parity, the lockbox, agent search). Each world is graded against an independent oracle simulator. VietQuant catches 10/10 on every seed from 1 to 20. `benchmarks/trapbench` grades the same traps on vectorbt, backtrader, backtesting.py, bt, NautilusTrader, zipline and Qlib with each framework's idiomatic defaults.
  - `vietquant markets ID --history` lists a venue's dated rule versions with their sources; `--on YYYY-MM-DD` shows the rules in force that day.
  - Lab runs on a study with a sealed lockbox see only the bars before the seal.
  - [Tutorial 20](docs/tutorials/20-verifiable-research.md): verifiable research end to end, covering the traps, dated rules, a point-in-time universe, a counted and sealed study, one lockbox look and an MCP agent.
- Speed benchmarks (`benchmarks/speed`, [results](docs/performance.md#5-versus-other-frameworks)): the same SMA-crossover work timed on VietQuant, backtesting.py, backtrader, NautilusTrader and vectorbt, losses included. Engine hot paths are faster, with byte-identical fills, equity and warnings on an 840-configuration golden:
  - `MarketData.rows`, `Portfolio.exposures` and `Portfolio.mark_bar_closes`;
  - `MarketData.view` and `Context.view`, which read a symbol's history without copying;
  - `SmaCrossover` with exact O(1) running sums that fall back to the original formula whenever an update would round;
  - cheaper `CrossSectionalMomentum`, `ZScoreMeanReversion` and `InverseVolatility`;
  - `fast.sweep`'s batched SMA grid.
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
- Reinforcement learning for quantitative finance, across problem classes, algorithms and evaluation ([guide](docs/rl.md)):
  - Environments with analytic or rule references: `Hedging-v0` (deep hedging under GBM, Heston or Merton with costs; Black–Scholes delta, Whalley–Wilmott, Leland), `AmericanOption-v0` (optimal stopping; LSM and binomial boundary), `Liquidation-v0` (Almgren–Chriss, multi-asset, stochastic liquidity), `OrderRouting-v0` (venue selection with hidden drifting fill quality; regret vs an oracle), `Wealth-v0` (Merton consumption-investment and goal-based), `PairsTrading-v0` (Kalman or rolling-OLS hedge; Bollinger and Bertram bands), `VNTrading-v0` (HOSE/HNX/UPCoM bands, lots, T+2, sell tax, ATO/ATC), `StrategySelection-v0` (bandit over trading rules) and `RuntimeTrading-v0` (decisions routed through the event runtime's risk engine, OMS and simulated venue, with fill-for-fill parity against `TradingNode`).
  - Pure-Python agents: A2C and PPO, CVaR and mean-variance policy gradients, exponential-utility Q-learning, Dyna-Q, linear-Gaussian MPC, seven bandits (ε-greedy, UCB1, discounted and sliding-window UCB, EXP3, LinUCB, linear Thompson), fitted Q iteration, CQL and behaviour cloning; `vietquant rl agents`.
  - Deep agents (`[drl]`): `sb3:qrdqn|recurrent_ppo|trpo|ars|tqc` (sb3-contrib) and PyTorch `torch:dqn|double_dqn|dueling_dqn|nstep_dqn|per_dqn|c51|qrdqn|rainbow_lite|fqi|cql|bc|bcq|iql`.
  - Reward shaping (`vietquant.rl.rewards`): differential Sharpe and downside-deviation ratios, CRRA/CARA utility increments, drawdown and CVaR penalties, `RewardWrapper`.
  - Offline RL and off-policy evaluation: `TransitionDataset`, logging from runtime recordings, IS, WIS, PDIS, doubly robust and fitted-Q evaluation with bootstrap intervals and effective sample sizes; imitation by behaviour cloning and DAgger.
  - Validation: RL walk-forward with embargo and retraining (`vietquant rl walk-forward`), CSCV probability of backtest overfitting, deflated Sharpe ratios, scenario robustness tables, domain randomization, latency and adversarial stress, regime-conditioned metrics.
  - Hyperparameter search (grid, random, successive halving, Hyperband) with a selection-bias report: PSR, DSR, bootstrap optimism and Bonferroni p-values (`vietquant rl tune`).
  - Multi-agent RL (`vietquant.rl.marl`): independent learners, fictitious self-play, leagues with Elo/TrueSkill ratings, a centralised critic, empirical games with exploitability, market-quality and welfare accounting (`vietquant rl marl`).
  - Vectorised environments (`SyncVectorEnv`, a NumPy batched `Trading-v0`) and the `rl_policy` runtime strategy to deploy a trained agent in backtest, paper or live nodes.
  - Example configs in `examples/rl/`.
- Synthetic markets (`vietquant.synth`, [guide](docs/synth.md)): GBM, Heston, Merton jump-diffusion, Ornstein–Uhlenbeck, GARCH, regime-switching and cointegrated-pair generators, block and stationary bootstrap, maximum-likelihood calibration, stress scenario presets and OHLCV bar construction.
- Derivatives pricing (`vietquant.derivatives`, [guide](docs/derivatives.md)): Black–Scholes prices and Greeks, implied volatility, Merton jump-diffusion prices, CRR binomial trees for European, American and Bermudan options with exercise boundaries, and Longstaff–Schwartz.
- Research methods from peer-reviewed papers ([guide](docs/research-methods.md), [tutorial 18](docs/tutorials/18-research-methods.md)); everything is standard-library only except the CNN-transformer allocator (`[drl]`):
  - Statistical jump models, discrete and continuous (`vietquant.stats.JumpModel`, `vq.jump_regimes`, `vq.JumpRegimeResult`; Aydınhan, Kolm, Mulvey and Shu 2024), with causal online labels. The regime study takes a `jump` block (tables, a dashboard panel with a back-tracked look-ahead toggle, `jump_online`/`jump_insample` look-ahead rows) and the app's **Regimes** page has a jump-model section.
  - Adaptive conformal inference (Gibbs and Candès 2021): `adaptive_conformal_intervals`, `adaptive_conformal_var` with `kupiec_test`, and `vietquant.ml.conformal_prediction_intervals` for walk-forward predictions.
  - Forecast evaluation (Gu, Kelly and Xiu 2020): `oos_r2` against a zero forecast, `diebold_mariano`/`dm_test`, and `vietquant.ml.compare_predictions` on the per-timestamp cross-sectional loss; `fit_predict_walk_forward(pooled=False)` fits one model per symbol.
  - The LASSO (`lasso`, `lasso_path`, `lasso_cv`) and the double-selection test of new factors (`vietquant.portfolio.double_selection`; Feng, Giglio and Xiu 2020) with the paper's asymptotic standard errors (Theorem 2, Newey–West `lags`) by default and a moving-block bootstrap as an option.
  - Cost-aware learned portfolios (`vietquant.portfolio.learn_portfolio`; after Jensen, Kelly, Malamud and Pedersen 2026): weights on ranked signals with partial adjustment, optional random Fourier features (`random_features`), a per-asset cost multiplier column (`cost_scale`), a cost-blind benchmark and economic feature importance.
  - Out-of-sample PCA factor residuals and Avellaneda–Lee s-scores (`vietquant.portfolio.statarb`), the `vietquant/StatArb-v0` environment with `ou_threshold`, `contrarian` and `flat` baselines, `synth.factor_residual_returns`, and `examples/rl/statarb.json`.
  - The CNN-transformer statistical-arbitrage allocator of Guijarro-Ordonez, Pelger and Zanotti (2026), trained end to end on the net Sharpe ratio and reported against the Avellaneda–Lee contrarian rule (`vietquant.rl.deep_statarb.deep_statarb`, `[drl]`).
  - Rough volatility: `synth.rough_bergomi_paths` (hybrid scheme) and `synth.roughness_exponent`.
  - Command line: `vietquant regime jump` and `vietquant methods conformal-var|forecast-compare|factor-test|learn-portfolio|roughness|rough-bergomi`.
  - R wrappers: `vq_jump_regimes`, `vq_conformal_var`, `vq_conformal_intervals`, `vq_forecast_compare`, `vq_double_selection`, `vq_learn_portfolio`, `vq_rough_bergomi` and `vq_roughness`.
- Studio (`vietquant.studio`, [guide](docs/studio.md), [tutorial 19](docs/tutorials/19-studio-reports.md)): publishable, verifiable reports on the Vietnamese market for manual posting, built on the framework:
  - `MarketDataset`: a hashed panel of VN stocks (OHLCV, reference price, ceiling and floor, foreign flows, sector) and indices, with reference-chained adjusted closes, a synthetic `demo_dataset`, and loaders for SSI FastConnect Data, DNSE and CSV exports.
  - Fact sheets, deterministic bilingual templates, X weighted-length counting, a number check that ties every number in the text to a fact, an advisory-phrase lint, disclaimers, an optional OpenAI-compatible LLM rewrite held to the same checks, and hashed bundles with `verify_bundle`.
  - Charts sized for X (`[studio]` extra, matplotlib) and evidence-based templates (`studio.formats`): takeaway-title frames, annotated lines, ranked bars, tables, treemap market maps in Vietnamese board colours, small multiples, calendar heatmaps, belief-versus-data cards, covers and closing slides, at 16:9, 4:5 and 9:16.
  - TikTok photo carousels (`studio.carousel`): 1080×1920 JPEG slides inside TikTok's safe zone, a caption within TikTok's title and description limits, and slide text and captions re-checked by `verify_bundle`.
  - Reports: the daily market report (with a market map and estimated index points contributed), myth checks of six popular trading beliefs under VN trading rules and costs against same-day random entries, an index history (drawdown episodes, largest moves, monthly returns), and an independent strategy review with VN rule checks.
  - Command line: `vietquant studio data demo|fetch|import`, `market`, `myth`, `myths`, `history`, `audit` and `verify`.
- The `studio` extra (matplotlib), included in `all`.
- Deployment ([guide](docs/deployment.md)): an authenticated REST and WebSocket API server (`vietquant serve`) with roles, rate limits and trading-node control, a Dockerfile and Compose file, an MkDocs site configuration, and CI, docs and release workflows kept disabled.
- Extras `live`, `fast`, `ml`, `providers` and `drl`, and the `docs` dependency group.
- Tutorials 9–12: the Vietnamese market, portfolio optimization, a machine-learning pipeline and paper trading.
- Project documentation and open-source files: license, contributing guide, code of conduct, security policy, citation metadata (`CITATION.cff`), eight step-by-step tutorials in `docs/tutorials`, and a visual tour of every dashboard in the README.

### Changed

- `BacktestConfig.cost` defaults to `None`: venue fees when a market is configured, no fees otherwise.
- Relative strategy parameters ending in `_file` are resolved against the config file's directory.
- Source moved from flat `vq_*` modules into the `vietquant` package (`vietquant.core`, `.data`, `.market`, `.backtest`, `.sim`, `.rl`, `.viz`, `.app`, …). The old module names are gone and no compatibility shims remain.
- The console script now points to `vietquant.cli.main:main`.
- `cscv` and `CSCVResult` moved from `vietquant.rl.validation` to `vietquant.stats.overfitting`; `vietquant.rl.validation` imports them from there.
- Lab configs and the runtime resolve venue rules from dated rulebooks. A backtest dated before a rulebook's first sourced version (for example `vn.hose` before 2016-09-12) is now an error instead of silently using today's rules.

[Unreleased]: https://github.com/0xharryriddle/VietQuant/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/0xharryriddle/VietQuant/releases/tag/v0.1.0
