# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The project is pre-1.0, so any release may contain breaking changes; each one is listed here.

## [Unreleased]

### Added

- **Research map** ([atlas](docs/atlas.md), [crypto HFT playbook](docs/hft-playbook.md), [curriculum](docs/curriculum.md)): thirteen families of trading strategies and their mathematics, from academic papers to industrial practice, with the evidence on costs, capacity and decay and the VietQuant module, slot and command that implements each one; Jeff Yan's published principles on crypto HFT (fair price, making vs taking, latency, markouts, A/B tests, strict vs loose problems, manipulation defence) quoted and mapped to VietQuant tools; a staged path from mathematics to production HFT with books, courses, tutorials and lessons.
- **HFT market-making kit** ([guide](docs/hft-kit.md)): `vietquant.optimal` gains `AlphaModel`/`OnlineRidge` (an online fair-value alpha trained on an embargoed forward return), `AdverseSelectionBook` (a per-side premium from fill markouts), `OnlineIntensity`, `LeadGuard`, `FlickerGuard`, `PendingFence`, `MakerKit` and the new `quote_models` slot (`fixed`, `avellaneda_stoikov`, `glft`); `vietquant.hft.kit.SignalFeed` feeds order-flow signals to it. Both cross-venue makers take `quote_model`, `alpha`, `as_premium`, `intensity`, `cancel_on_lead_bps`, `lead_window_ms` and `pending_fence` (all off by default) through the same code. The guide reports a tune-on-one-tape, test-on-three validation in which no setting frozen on the tuning tape beat the v2 settings out of sample; `examples/live/paper_hft_kit.json` ran as a three-hour paper A/B against v2 in the Docker bot, which measured no difference between the arms.
- **Small-account cross-venue config** (`examples/live/paper_small_account.json`, [guide](docs/cross-venue.md#a-small-account)): the v2 maker on Hyperliquid BTC, ETH and SOL for a $1,000 paper account, with quotes of about $50 and caps near $250 a coin. The guide shows why capital does not limit the maker's revenue and which levers a small account has. It also measures Binance's lead over Hyperliquid for the three coins on the same 51 minutes: the 1 s rank IC of `ref_lead` is 0.395, 0.440 and 0.378, and taking on it loses after the taker fee for all three. An [edge-per-fill study](docs/cross-venue.md#edge-per-fill) of the Docker bot's paper fills finds that the fills that lose are those priced close to fair and those that follow a move of Binance or Hyperliquid against them. Of seven settings replayed on 5.4 hours, a 4.5 bps half spread was chosen (paired *t* 2.93). On 5.9 hours it was not chosen on, the result was mixed: *t* 1.28 on the $20,000 config and −0.38 on the $1,000 one. Requoting ETH on every tick failed its test.
- **Statistical-arbitrage strategies** ([guide](docs/statistical-arbitrage.md)): `stat_arb_pca` (Avellaneda–Lee residual reversion with out-of-sample PCA or ETF-factor loadings, s-score rules, speed and cost filters) and `pairs_trading` (distance or Engle–Granger selection with a Benjamini–Hochberg guard, z-score, Bertram or Leung–Li bands, Kalman hedge, divergence stop, maximum holding time), plus `portfolio.statarb.select_pairs`, `StatArbModel` and `OnlineHedge`; both run live as `bar:<name>`.
- **Momentum and factor upgrades** ([guide](docs/systematic-strategies.md)): `fund.momentum` with the Daniel–Moskowitz dynamic momentum crash guard (opt-in `crash_guard` on `xs_momentum_ls`), Blitz–Huij–Martens residual momentum (`residual_momentum_ls`) and Asness–Moskowitz–Pedersen value–momentum and multi-factor blends (`value_momentum_ls`, `multi_factor_blend`).
- **Multiple-testing haircuts** in `analytics`: `haircut_t_stat`, `t_stat_hurdle`, `adjust_p_values` (Bonferroni, Holm, BHY), `multiple_testing_discoveries` and `post_publication_decay`.
- **Sequential statistics** (`vietquant.stats.sequential`): always-valid mixture SPRT tests with known and unknown variance, a sign-test variant, confidence sequences, power, MDE and sample-size helpers, paired differences and CUPED.
- **Execution and sizing**: `ScheduleAlgo` (Almgren–Chriss, Obizhaeva–Wang and Gatheral–Schied–Slynko schedules as a backtestable algo, also in `AlgoExecutor`), `vietquant.optimal.tca` (Perold implementation shortfall, arrival, VWAP and TWAP benchmarks, a square-root-law pre-trade estimate), `vietquant.portfolio.dynamic` (the Gârleanu–Pedersen aim portfolio and partial adjustment, also as the pipeline step `limits.partial`), and the sizers `evidence_kelly` and `drawdown_cushion`.
- **Course**: `vietquant learn` has eighteen lessons. Eight new lessons cover mathematical foundations, time series, stochastic calculus, microstructure, market making, optimal execution, HFT engineering and A/B testing against simulation, with 26 new exercise generators whose answer keys VietQuant functions compute.
- **Regime controls for the cross-venue maker** ([guide](docs/cross-venue.md)): `cross_venue_maker` and the tick simulator's `CrossVenueMaker` gain opt-in controls, identical in both engines and off by default: a volatility-scaled half spread (`vol_k`), pulling the side a trend would run over (`trend_pull_bps`), a circuit breaker on fast reference moves (`breaker_bps`), a pause after adverse fill markouts (`tox_bps`), an inventory cap that counts working orders (`count_resting`) and staleness judged by feed silence (`stale_on_silence`). All are tunable from the bot. The guide reports the tuning protocol and an out-of-sample test on two unseen tapes in which no frozen setting beat the paper settings on both; the trend pull lost least on both.
- **Market-making fee study** (`vietquant hft fees`, `vietquant.hft.feestudy`, [guide](docs/market-making-fees.md)): the `touch_maker` strategy (post-only, joins the best bid and ask, Python engine and native core); `spread_stats` (time-weighted spread in price, ticks and bps); `fee_study` replays once at zero fees and re-prices every fill under fee scenarios (Binance regular, zero, rebate, EVE-style), with the break-even maker fee and the fee-to-spread ratio. Includes an 8-minute Binance USD-M BTCUSDT replay measured on 2026-12-10.
- **Top-N picks after costs** (`vietquant factor topn`, `vietquant.ml.topn`, [guide](docs/topn-costs.md)): walk-forward Alpha158 predictions traded as a daily rank, Qlib-style top-k dropout, a rank buffer and a turnover cap on the same predictions, with gross and net returns, fees and slippage, turnover, annual excess over an index and a per-year table; `--model random` as a noise control. `MLSignalStrategy`'s `rank` mode gains `buffer` and `max_turnover` (both off by default). Needs `vietquant[ml]`.
- **Hyperliquid** (`hyperliquid`, `hyperliquid-testnet`, [guide](docs/hyperliquid.md)) and **Binance USD-M futures** (`binance-usdm`, `binance-usdm-testnet`, [guide](docs/binance-usdm.md)) providers: order books, trades, best bid/offer and funding over websockets with book resynchronisation after a gap or reconnect, candles, funding history and venue rules over REST, and testnet brokers (limit, IOC and post-only orders, reduce-only, cancel all, open orders, positions, account, fills with fees). Each adapter is a sans-IO core (`*_wire`) plus an I/O shell. Hyperliquid orders are signed with a standard-library Keccak-256, secp256k1 and EIP-712 implementation (`vietquant.adapters.eth_sign`) whose signatures equal the official SDK's. Mainnet trading is refused unless `VIETQUANT_ALLOW_MAINNET=1` is set and the broker has an order-size cap.
- `FundingEvent` (perpetual funding rate, mark, index and open interest), recorded by `vietquant feed record --channels ...,funding` and stored in the lake's `funding` dataset.
- **Calibration** (`vietquant hft calibrate`, `vietquant hft divergence`, [guide](docs/hft-calibration.md)): venue fee tiers for Hyperliquid and Binance USD-M, funding settlement in the tick simulator, feed and order latency from recordings, the queue model that best matches observed fills, and a report of simulated against real fills.
- **Order-flow alpha** (`vietquant hft study`, `vietquant.hft.alpha`, `vietquant.hft.markout`, [guide](docs/crypto-alpha.md)): order-flow imbalance, queue and depth imbalance, micro-price, trade-sign and Hawkes signals sampled causally, out-of-sample information coefficients with an embargo, cost-aware hit rates, markouts, and a Research Card.
- **Cross-venue market making** ([guide](docs/cross-venue.md)): reference feeds of other venues in the tick simulator (`HftBacktest(refs=...)`, `vietquant.hft.reference`, the `refs` key of `vietquant hft run`), a maker that quotes one venue at another venue's price (`CrossVenueMaker`, strategy `cross_maker`), the `ref_lead` signal and `--ref` in `vietquant hft study`, a seeded lead-lag tape (`--synthetic lead_lag`, data source `lead_lag`), re-stamping a recording's local clock (`with_feed_latency`, `local_latency_ns`), and an example that splits a recording in and out of sample (`examples/hft/cross_venue_grid.py`).
- **Paper trading across venues** ([guide](docs/cross-venue.md#paper-trading-on-live-feeds)): the event-runtime strategy `cross_venue_maker` (`vietquant.runtime.cross_venue.CrossVenueMaker`) quotes one venue post-only at another venue's price on live feeds, with a status line of position and P&L every minute; `examples/live/paper_cross_venue.py` runs it with the venues' own rules and `examples/live/verify_paper_session.py` checks a recorded session.
- **Session audit** (`vietquant.runtime.audit`, [guide](docs/live.md#replay-and-recording)): `audit_recording` checks every order, fill, position and account event of a recording against order lifecycles, limit prices, the market events behind each fill, maker liquidity, the fee schedule, positions against fills, position and order-rate limits, reference age and final cash, and reports turnover, fees, P&L and markouts.
- `FeeSchedule.maker_bps`: a separate rate for fills that added liquidity, used by the simulated and paper venues; `crypto.perpetual_for(..., maker_bps=...)`.
- **Live controls** ([guide](docs/live-crypto.md)): reconciliation of open orders and positions with the venue, a kill switch with manual and automatic triggers that cancels every open order (`vietquant live kill`), node modes `paper`, `testnet` and `live` (live refuses to start without position, order, exposure and loss limits), several brokers in one node, and margin limits.
- **Native hot path** (`vietquant.hft.hotpath`, [guide](docs/hot-path.md)): book, order-flow and micro-price signals, a GLFT-style quote and order throttles in Rust, with a Python reference that produces identical intents.
- **Diagnostics** (`vietquant.diagnostics`, `vietquant diag run|report|compare`, [guide](docs/diagnostics.md)): per-component timings, counters, gauges and errors, rolled up by layer. `vietquant layers doctor` imports every module of each layer, loads every component and runs its offline `selftest()`; `layers deps` and `layers extract` show and copy what a module needs into another project.

- **Telegram bot** (`vietquant bot telegram|check`, `vietquant.bot`, [guide](docs/bot.md)): start, watch, pause, tune and stop paper and testnet sessions from a chat, with views of P&L, positions, orders, fills, markouts at 1, 10 and 60 s, feed and order latency, event-loop lag and lead-lag, a self-updating dashboard, an equity chart, alerts with cooldowns, live A/B tests of one parameter in randomised paired blocks, and research jobs (`ask`, recipes, the session audit, an order-flow study) run as subprocesses. Users have roles, risky commands ask for a button confirmation, old commands are refused, every command is logged, and a live session needs three separate gates. The Bot API client uses the standard library and paces messages per chat.
- **The bot in Docker** ([guide](docs/bot.md#docker)): `docker build --target bot` (270 MB, only the `live` extra) and `docker-compose.bot.yml` (read-only, non-root, no capabilities, no port, memory and process limits, log rotation, a 60 s grace period). `vietquant bot health` is its health check, fed by a heartbeat file. Sessions stopped by a restart start again for the minutes they had left, unless paused or live. Old recordings are deleted beyond `recordings_max_gb` and old research folders beyond 100. The token may come from a file (`VQ_TELEGRAM_TOKEN_FILE`).
- `vietquant live audit RECORDING… [--config] [--provider-rules]` and `vietquant.runtime.audit.options_from_config`: audit a recording with the limits of the config that made it.
- `vietquant.adapters.rules.provider_rules(instruments)`: each instrument's tick, lot and fees from its venue's public API.
- `BinanceUsdmData.book_ticker(symbol)` and `premium_index(symbol)`: best bid and ask, and mark, index and funding snapshots over REST.
- `CrossVenueMaker.params()` and `set_param(name, value)`: change a running maker's spread, size, limits and timing with the constructor's checks.
- `read_jsonl(path, kinds=..., instruments=...)` reads only the matching files of a recorder directory (`vietquant.runtime.recorder.instrument_tag` gives the file name part).

### Changed

- The bot's `/ab` analyses paired adjacent blocks with an always-valid p-value and confidence sequence, reports the minimum detectable effect and a time forecast, can stop early (`auto=on`), takes the options `outcome=pnl|markout`, `stat=mean|median`, `alpha`, `effect` and `cuped`, and records each finished test in `ab_tests.jsonl` and as a study trial so selection counts toward the deflated Sharpe.
- `haircut_sharpe` now shares its adjustment with `haircut_t_stat`; its output is unchanged.
- `examples/live/paper_cross_venue_maker.json` reads Hyperliquid's best bid/offer and `l2` book diffs instead of an `l2Book` snapshot that arrived about every 12 s; with the snapshot, the maker quoted from a stale touch and basis (a replay of the 2026-12-08 tape at that cadence turned +34 USD into −33 USD).
- **Telegram bot screens**: every monitoring command answers with a screen and buttons that switch screens in place (P&L, positions, latency, markouts, orders, fills, parameters, the chart) and, for traders, run, pause, resume and stop the session. Screens use short lines with icons and narrow tables, fold explanations into collapsed quotes, and are fully translated (`lang: vi` no longer keeps English table labels); alerts are localized too. Clock times follow the new `timezone` key (`Asia/Ho_Chi_Minh` for `vi`, `UTC` for `en`). `/chart` draws net P&L against minutes.
- The Docker image installs the versions pinned in `uv.lock` (with `uv`), with dependencies in their own layer and bytecode compiled at build time.
- The Hyperliquid and Binance USD-M adapters' `rules()` set the maker fee (1.5 bps and 2 bps) next to the taker fee (4.5 bps and 5 bps), so a resting order filled in the simulated or paper venue pays the maker rate instead of the taker rate.
- `vietquant live run --mode` accepts `testnet`; a live-mode config must set per-instrument position limits, an order cap, a gross-exposure limit and a daily loss limit.
- `events_from_runtime` orders a trade just before the book change at the same price and timestamp, so replays of recordings are deterministic.

### Security

- Local app: a refused `POST` closes its connection, so its unread body can no longer be parsed as a smuggled second request that dodged the Origin, Host and `X-VietQuant` checks (an unauthenticated CSV write from any web page).
- Notifier: webhook and Telegram channels no longer follow redirects (no https→http downgrade, no signature header sent to an unvetted URL), and errors no longer quote a webhook URL's secret path.
- LLM bearer keys (`ask`, `bench`/`evals`, `studio`) are no longer forwarded on a redirect to another host, and a malformed key no longer appears in an error.
- HTTP adapter and OANDA stream errors no longer quote API keys or signed query strings; a bad header no longer kills the OANDA stream thread silently.
- Marketplace index text fields refuse line breaks and control characters, so an entry cannot inject lines into `install-plan`; hash, entry-point and principal checks no longer accept a trailing newline.
- `feed verify` checks the chain before trusting a signed head (an edited log with unchanged stored hashes was reported valid) and exits 1 when a requested signature file is missing.
- XML from macro providers is parsed with a parser that refuses any DOCTYPE, whatever the encoding or position.
- `BinanceTestnetBroker` refuses hosts other than the testnet's.
- MCP HTTP: control characters in the request line are escaped in the log.
- Telegram bot: a strategy's own `"id.param"` bounds hold when `/set` or `/ab` names no strategy; `/flatten` of a live session needs `admin`; setup mode runs no command; `/command@other_bot` is ignored; a user may have 2 research jobs queued or running and the queue holds 20; the audit log rotates while the bot runs; numbers with absurd exponents are refused; `tunable` bounds must be finite.

### Fixed

- A negative `maker_bps` (rebate) is no longer floored by `min_commission`, so simulated maker fills receive the rebate.
- Simulated venue: amending a resting limit to a marketable price takes liquidity at once (taker, at the book) instead of filling later as a maker at the limit; a post-only amend that would cross is refused. A trade print better than the quoted opposite side no longer fills the rest of a market order.
- Simulated and paper venues fed both a best bid/offer channel and a slower depth channel keep one book: the newer of the two holds the touch, and a quote removes the depth levels through it. Before, the post-only check read the quote while matching read the older depth, so post-only orders filled as taker at prices the latest quote no longer showed. In a 1.2-hour Hyperliquid paper session on 2026-12-11, 343 of 907 fills were such taker fills, each better than the latest quote (by 2.2 bps on BTC and 2.5 bps on ETH on average); paper results recorded with both channels before this fix overstate what a venue would fill.
- Paper, testnet and live nodes no longer keep every order of a session in memory. The OMS, the cache, the simulated venue and the node result keep the last `run.retain_orders` finished orders (default 10,000; unlimited in backtests), and `summary()` still counts every order, fill and log. `OrderManager.open_orders()` reads an index of open orders instead of scanning every order of the run. The Docker paper bot of 2026-12-11, with two makers placing about 12,000 orders an hour each, grew by about 40 MB an hour before this fix and would have hit its 1 GiB limit within a day.
- The Telegram bot keeps its sessions' feeds and its alerts going through a DNS outage: it remembers the last good address of every host it looked up and connects to it while lookups fail with a temporary resolver error, logging a warning ([bot](docs/bot.md#docker)). Before, a resolver that stopped answering (Docker Desktop's did for 65 hours during a paper run of 2026-12-11) left every feed that dropped unable to reconnect until a restart, while the sessions kept running on no data.
- Risk: `max_gross_exposure`, `max_leverage` and `require_buying_power` count working orders, as `max_position` did.
- Tick engine (Python and Rust): a capped partial-fill exchange no longer fills more than one print's size across orders at one price; a modify that crosses and fills no longer leaves a request pending.
- Bar engine: participation-capped partial fills on a ruled symbol are cut to the board lot; AT_CLOSE orders with intrabar `detail` fill at the main bar's close; maker fills pay `maker_bps`; a reused `BacktestConfig` no longer carries `TouchFill("queue")` state between runs; margin-call orders are planned in board lots.
- Fast engine: `sweep(tradable=…)` is applied when no stops are set; `zscore` gives exactly zero variance on flat windows, so `zscore_reversion` no longer trades on them; the numba kernel keeps the leverage cap when another symbol's array price is NaN; a due time or blocked stop waits for a priced bar instead of producing NaN equity; the indicator cache is keyed by symbol names and timeline; `slippage_bps >= 10000` is refused.
- Webhook intake refuses an ISO `ts` outside the UTC range with `bad_timestamp` instead of raising; the API server answers more than 50 query parameters with 400 and the app a non-ASCII `Content-Length` with 411, instead of 500.
- `feed verify` reports `NaN` or deeply nested lines as problems instead of raising.
- Telegram bot: the current drawdown no longer exceeds the maximum between samples; `/audit` works with a bot config given by a relative path.
- `TradingNode.request_stop()` called while `run_live` is still starting is kept and honoured once it runs; it used to be dropped, so a session stopped while connecting ran until its duration ended.
- The bot confirms the updates it handled when it stops; Telegram would otherwise deliver the last batch again, and a restarted bot ran those commands a second time.
- `vietquant hft study` and the tick-data loaders read only the market-data files of the instrument from a recorder directory. On a recording made with `kinds: "all"` they had also read the order files, whose events a paper node may write up to a millisecond out of order, and refused the recording.
- The simulated venue stamps an order report that a wall clock delivers late (a paper node under load) with the time the runtime hears it, not the scheduled time. A four-hour paper session had recorded 623 of 68 117 order events up to 97 ms behind events already written, and replay refused the files as unsorted.
- Data adapters stamp `ts_init` with a wall clock that never goes backwards (`vietquant.runtime.clock.wall_ns`). A system clock correction during a six-hour recording had moved stamps back by up to 143 ms, and replay refused the files as unsorted.

## [0.4.0] - 2026-12-07

### Added

- **Layers** (`vietquant.layers`, `vietquant layers`, [guide](docs/layers.md)): the package is described as seven layers (`foundation`, `data`, `models`, `engines`, `runs`, `cards`, `agents`). A module imports only its own layer and the layers below; `vietquant layers check` and the test suite read the source and fail on an import that points upward. Imports made inside a function toward a higher layer are listed in `layers.DEFERRED`.
- **Slots**: every component kind that is chosen by name is one `plugins.Registry`, 31 in total. New slots next to the five existing ones: `markets`, `universe_filters`, `covariance_estimators`, `optimizers`, `risk_measures`, `day_counts`, `features`, `feature_processors`, `expr_operators`, `ml_models`, `samplers`, `sizers`, `runtime_strategies`, `protections`, `providers`, `macro_providers`, `universe_sources`, `rl_environments`, `rl_agents`, `reward_shapers`, `recipes`, `products`, `mcp_toolsets`, `benchmarks`, `scorers` and `task_generators`. Each accepts in-process registration (`layers.plug`) and entry points in the group `vietquant.<slot id>`; `vietquant layers show SLOT` lists the components with their source.
- **Switching off**: `layers.disable(slot, name)`, `VIETQUANT_DISABLE`, or a profile file (`VIETQUANT_PROFILE`, written by `vietquant layers disable|enable|top`) switches components off; `VIETQUANT_TOP_LAYER` or the profile's `top_layer` removes the layers above one layer, enforced on import. For every layer the tests import all modules at or below it with the layers above switched off.
- **Fixed income and rates** (`vietquant.rates`, [guide](docs/fixed-income.md)): bond price, yield, duration, convexity and day counts; zero curves with bootstrapping, Nelson–Siegel and Svensson fits and key-rate durations; swaps and FRAs; Black-76 and Bachelier caps, floors and swaptions; Vasicek, Cox–Ingersoll–Ross and Hull–White bond prices, bond options, exact simulation and maximum-likelihood calibration.
- **Credit risk** (`vietquant.credit`, [guide](docs/credit-risk.md)): Merton and Black–Cox models and distance to default; hazard curves bootstrapped from CDS spreads and CDS pricing; the Vasicek one-factor loss distribution, the Basel IRB capital formula and Gaussian and t copula loss simulation; exposure profiles and unilateral CVA.
- **Market risk validation and liquidity** (`vietquant.risk`, [guide](docs/market-risk.md)): Kupiec, Christoffersen, duration and dynamic-quantile VaR backtests, the Basel traffic light, the Acerbi–Székely and McNeil–Frey expected-shortfall backtests, pinball and Fissler–Ziegel scores with forecast comparison, and spread-adjusted and horizon-adjusted liquidity VaR.
- **Exotic options, FX and forwards** (`vietquant.derivatives`, [guide](docs/exotic-options.md)): closed-form barrier, digital, touch, lookback, Asian, chooser, forward-start, exchange, spread and power options; Garman–Kohlhagen, FX delta conventions, a three-point smile and quantos; cost-of-carry forwards, implied repo and dividend rates and arbitrage bounds.
- **Time-series models** (`vietquant.stats`, [guide](docs/time-series.md)): exact-likelihood ARMA and ARIMA with forecasts and order selection; VAR(p) with lag selection, Granger tests, impulse responses and variance decompositions; the KPSS, Phillips–Perron and Zivot–Andrews tests.
- **Evals for post-training** (`vietquant evals`, [guide](docs/evals.md)): 46 public quantitative-finance, finance and business benchmarks in one registry, with their licence, gating and published scores (each with its source):
  - numerical QA over filings: FinQA, ConvFinQA, TAT-QA, MultiHiertt, DocFinQA, FinanceMath, FinanceReasoning, BizBench, FinanceBench, FinanceQA, XFinBench, SecQue;
  - knowledge: the MMLU-Pro business and economics categories, MMLU business subjects, CFLUE, FinEval, FinanceIQ, BizFinBench.v2, VMLU and two Vietnamese finance sets;
  - FinBen NLP tasks;
  - agent benchmarks: Vals Finance Agent, FinSearchComp, WorfBench, plus result import for tau2-bench, GDPval, CRMArena-Pro, Finch, TheAgentCompany, StockBench, Vending-Bench 2 and FinGAIA;
  - Evalbench v1 and a held-out exercise-bank set.
- Data is fetched at pinned revisions into a local cache with a SHA-256 manifest; gated sets use `HF_TOKEN`. Scorers: numeric (with an explicit decimal convention), token F1, FinQA program execution, choice, label (macro-F1, MCC), entity F1, ROUGE, BizFinBench rules, workflow-graph F1 and an LLM judge with voting.
- `vietquant evals run|score|report|leaderboard|compare|gate|sweep`: `n` samples per item from any OpenAI-compatible endpoint, reasoning blocks removed before grading, pass@k (unbiased estimator) and maj@n with cluster-bootstrap intervals, paired-bootstrap and McNemar comparison of checkpoints, CI gates with floors and maximum drops, and checkpoint sweeps.
- **Post-training** ([guide](docs/post-training.md)): one reward core (`vietquant.training.rewards`) for evals targets and bank answers; TRL reward functions, a verl `compute_score` and verl rows, an OpenRLHF reward server (`training reward-server`), LLaMA-Factory `dataset_info.json`, Axolotl snippets and a `verifiers` v1 taskset (`training integrate`).
- `training from-evals` builds RLVR, verl, TRL and SFT-prompt data from benchmark train splits, records each licence, refuses non-commercial sets unless allowed, and decontaminates against evaluation splits on the question (`--scope question`) plus exact (context, question) pairs; `training decontam` checks any dataset.
- `training rft`: rejection sampling from your own model, writing accepted completions as SFT rows and accepted-versus-rejected pairs as DPO rows.
- `evals run|score|export|sweep --sample N [--sample-seed S]`: a seeded subset that keeps item groups whole and does not depend on file order; `--limit` (the first N items of the file) stays for smoke tests.
- `evals run|score|sweep --judge-n N` sets the judge's votes per answer, and `evals score` accepts a judge. The judge's own endpoint (`--judge-base-url`, then `VIETQUANT_JUDGE_BASE_URL`) takes precedence over the model's.
- `evals leaderboard --lang vi`: the Markdown table and the HTML page in Vietnamese, with comma decimals.
- MCP toolset `evals` (six read-only tools; 47 tools in total).

### Changed

- Names registered in a slot are checked against the slot's name rule when they are registered.
- The plugin message `built into vietquant.lab` is now `built into vietquant`.
- `vietquant optimize --sampler` and the app accept the `bayes` alias and any sampler plugged into the `samplers` slot.
- `apply_weights` and the pipeline weigh step accept the scenario optimizers.
- `nelder_mead`, `bfgs_minimize` and `MinimizeResult` moved to `vietquant.numerics.optimize`; `vietquant.synth.calibrate` and `vietquant.pointprocess.hawkes` still export them. The Almgren–Chriss closed forms moved to `vietquant.optimal.almgren_chriss`.
- `vietquant.ml` and `vietquant.regimes` load their backtest strategies (`MLSignalStrategy`, `register_ml_signal`, `RegimeGatedStrategy`) on first use instead of on import.
- CI tests a pull-request branch once instead of twice and runs the tests on all cores of the runner (pytest-xdist, a new development dependency; `PYTEST_ADDOPTS="-n auto --dist loadfile"` does the same for a local `./verify.sh`).
- The console script points to `vietquant.cli:main`. When a profile switches the top layer off, only `vietquant layers` runs and other commands exit 2.
- A marketplace index entry may declare entry points in any slot group, and entry-point names may contain letters, digits and `_ . / : -`.
- Removed private tables that the registries replace: `runtime.strategy._LAZY_STRATEGIES`, `runtime.protections._REGISTRY` and `features.expr._CUSTOM`.

### Fixed

- **Paper and live shutdown**: strategy timers kept firing on the event loop after the node had started to shut down. A market maker could requote while its orders were being cancelled, or after `on_stop`, and leave a working order behind. The node now stops delivering strategy timers before it cancels open orders (`Runtime.close_timers`).

## [0.3.2] - 2026-12-04

### Added

- **Website** at https://0xharryriddle.github.io/VietQuant/: a home page built around a real card's claim, a Vietnamese home page (`/vi/`), a gallery of dashboards, navigation in eight sections, a language switch, light and dark themes on the VietQuant colour tokens with system fonts, and links into the research registry and the Evalbench leaderboard.
- Registry site and leaderboard pages: a top navigation (VietQuant, research registry, leaderboard, language switch), branded titles, meta descriptions, a favicon, and with `--base-url` canonical, `hreflang` and Open Graph links. New options: `registry site --base-url/--docs-url/--leaderboard-url` and `evalbench leaderboard --base-url/--docs-url/--registry-url`.
- Card pages show the decision rule under the verdict and, for recipe cards with an equity series, a small equity chart; the registry index explains the verdicts.
- Website: Open Graph and Twitter preview metadata, PNG favicons, `lang="vi"` on the Vietnamese home page, clickable gallery images, and the registry and leaderboard pages in `sitemap.xml`. Getting started opens with "Your first Research Card".
- Website: diagrams load a pinned, integrity-checked mermaid shipped with the site instead of a CDN script; the Vietnamese home page uses Vietnamese interface strings (search, table of contents); `robots.txt` at the domain root points crawlers at the sitemap.

### Fixed

- `optimize` (and the server's `/optimize`) failed with "no trial produced a usable score" when the timeout passed during setup, before the first trial; the soft deadline is now checked after the first batch, so a search always returns a result marked `timed_out`.
- Card claims now state the rule that decided the verdict: the probability of backtest overfitting (PBO), the look-ahead audit, a sample shorter than the minimum track record, or the deflated Sharpe probability; comparison cards name the bootstrap bar. Before, a card could say "deflated Sharpe probability 96%, so not supported" without the reason.
- Each registry site tree lists only the cards in its language (plus the benchmark cards); before, both trees listed every card twice, once per language.
- Vietnamese card pages: diagnostics, evidence labels and values, provenance, cost limits and kinds are in Vietnamese; Vietnamese CLI output uses decimal commas and “” quotes.
- The `verified` badge's `trials` rule applies to strategy cards only, so descriptive, audit and benchmark cards no longer show "none"; the lockbox reason no longer prints `None`.
- Source links in card limits no longer keep trailing punctuation, and a time such as 14:30 no longer cuts a source title.
- The cost limit says no slippage or market impact is modelled when none is configured, instead of citing a slippage model that is not there.
- Docs: the home Quick start and MCP commands run as shown, install commands use the GitHub form (VietQuant is not on PyPI), Trap Bench counts fifteen traps, and pages no longer describe shipped features as missing.

### Changed

- Comparison cards drop the `sharpe_treat` and `sharpe_base` metrics, which repeated the headline numbers with different rounding.
- `quickstart`, `trapbench` and `mcp --toolsets` help text show computed counts and the full toolset list.
- CI runs the tests with `VIETQUANT_TEST_TIME_SCALE=3`, which widens the few wall-clock budgets in the suite on slower hosted runners; the guard test passes `UV_PYTHON` to its nested gate.
- Card pages (`card render`, registry pages) show extra evidence numbers to three decimals in the card's language instead of the raw float.
- GitHub Actions is on: `CI` (lint, the offline test suite with every extra, and `./verify.sh` on Linux and macOS, Python 3.11–3.13) and `Docs` (builds the website with `tools/build_site.sh` and pushes `gh-pages`). `release.yml` stays disabled until PyPI publishing is requested ([deployment](docs/deployment.md#continuous-integration-and-releases)).

## [0.3.1] - 2026-12-04

### Added

- **Public website**: the documentation, the project's research registry (`research/`, `research/vi/`) and the Evalbench leaderboard (`leaderboard/`) at https://0xharryriddle.github.io/VietQuant/, built by `tools/build_site.sh` from `public/` and pushed to the `gh-pages` branch; GitHub Pages serves it only once Actions are enabled for the repository, which is the owner's decision ([deployment](docs/deployment.md#docs-site)).
- **Seed research registry** in `public/registry`: 154 sealed cards, every recipe in Vietnamese and English plus the published Evalbench runs ([public data](public/README.md)).
- **Published Evalbench results** in `public/evalbench`: Qwen2.5-0.5B-Instruct 0.9%, the same model with the VietQuant LoRA 22.8%, and the first-option baseline 9.5%, run through a local OpenAI-compatible server; the guide states why the tuned model is not independent of the benchmark ([Evalbench](docs/evalbench.md#published-results)).
- `vietquant evalbench run --label NAME` records a readable model name when the server's model name says nothing.

### Changed

- `vietquant ask --llm`: a rejected model proposal now says that nothing ran and points to the built-in planner. Tested live against a local `mlx_lm server`; a 0.5B model does not follow the proposal schema ([ask](docs/ask.md)).
- `vietquant registry reproduce` reruns cards through `vietquant card reproduce` only; the separate fallback for `ask` and `recipes run` is gone.
- `news fetch` was run against five real feeds (VnExpress, CafeF, Vietstock, MarketWatch, Federal Reserve) with no rejected row ([news](docs/news-events.md)).

## [0.3.0] - 2026-12-03

### Added

- **Research Cards**, the unit of output ([guide](docs/research-cards.md), [badges](docs/badges.md)): `vietquant.card`, a self-checking record with a one-sentence claim built from computed numbers, a verdict (`supported`, `not_supported`, `inconclusive`, `descriptive`, `refused`), the rejection rule stated before the run, evidence, limits, provenance, cost metering (`Meter`: wall and CPU time, trials, model tokens) and two hashes.
  - `vietquant card show|verify|render|reproduce`; cards render as terminal text, Markdown, HTML and JSON.
  - Mechanical badges `verified`, `reproduced` and `lockbox` from a rule table in code, which the badges page embeds.
  - `--card OUT` on `lab backtest`, `fund run|demo`, `video export` and `training build`.
- **Ask and recipes** ([ask](docs/ask.md), [recipes](docs/recipes.md)): `vietquant ask "question"` plans a falsifiable hypothesis from a Vietnamese or English question, runs it on seeded synthetic data, a CSV or a data pack, and writes a card; no network, model or key is needed. `vietquant quickstart` writes a first card, `vietquant research-auto` varies a question's family and counts every trial in one study, and `vietquant recipes list|show|run` offers 76 classic research questions as data.
- **Data catalog and data packs** ([catalog](docs/data-catalog.md), [packs](docs/data-packs.md)): `vietquant data catalog` lists every data source with its authentication, licence, redistribution terms, point-in-time dating and what was verified. `vietquant data pack build|verify|show|export` describes a dataset by content hash with a licence per file, cards record the pack hash, and only files whose licence allows it are exported.
- **News and events** ([guide](docs/news-events.md)): `vietquant.news`, a point-in-time news store, ingest from JSONL, CSV and RSS/Atom, `news query|stats` as of a time, `news event-study` (abnormal returns, CAR, t-test and sign test) that writes a card, `news brief` for a video brief, and `news fetch` as the only command that uses the network.
- **Signal feed with a track record** ([guide](docs/signal-feed.md)): `vietquant feed init|publish|close|sign|verify|track|show` keeps a hash-chained log of pre-registered exposures with optional `ssh-keygen` signatures and turns it with a price file into a `feed` card. Advisory wording in a rationale is refused. `feed record|tail` are unchanged.
- **Products from a card** ([guide](docs/products.md)): `vietquant product make CARD --as thread|article|video-brief|paper|pitch`, each deterministic, built from the card's numbers and checked for advisory wording.
- **Research registry** ([guide](docs/registry.md)): `vietquant registry add|verify|list|site|reproduce`, a git-hostable directory of sealed cards with an index, an append-only record of reproductions and a static website.
- **Evalbench** ([guide](docs/evalbench.md)): `vietquant evalbench info|export|run|score|leaderboard`, a versioned set of 316 items (quant exercises, research-method questions, trap diagnoses, Vietnamese market rules computed from `vietquant.markets`) with a grader, bootstrap intervals, a leaderboard and a card per run.
- **Agent skills** ([guide](docs/agent-skills.md)): playbooks in the open Agent Skills format for research, data, video, training data, cards and Vietnamese market rules; `vietquant agent skills|show|install|mcp-config` writes them for Claude Code, Codex, Cursor or `AGENTS.md` and refuses to overwrite files you edited.
- **MCP `ask` toolset** ([guide](docs/mcp.md)): `ask_plan`, `ask_run`, `recipes_list`, `recipe_run` and `card_verify`, bringing the server to 41 tools.
- **Hugging Face publishing** ([guide](docs/publishing.md)): `vietquant publish hf-dataset|hf-model` with the standard library only; it prints the plan unless `--yes` is given and reads the token from an environment variable.
- **Plugin marketplace** ([guide](docs/marketplace.md)): `vietquant marketplace index|verify|list|show|install-plan`, a JSON index of plugin packages with hash and SSH-signature checks and hash-pinned install commands. It downloads and installs nothing, and plugins are not sandboxed.
- **Course** ([guide](docs/learn.md)): `vietquant learn list|lesson|exercise|submit|progress`, ten lessons in Vietnamese and English with exercises seeded from a student id and graded by VietQuant.
- **One-person business playbooks**: a [weekly newsletter](docs/playbooks/newsletter.md), a [video channel](docs/playbooks/video-channel.md), a [simulated fund](docs/playbooks/simulated-fund.md) and a [research service](docs/playbooks/research-service.md), each with Vietnam compliance notes.
- **Web app in Vietnamese and English** with an Ask page ([guide](docs/app-vietnamese.md)).
- **Optional fine-tune example**: `examples/training/finetune_mlx.py`, a LoRA fine-tune of Qwen2.5-0.5B-Instruct on the training exercise bank with MLX on Apple silicon, in a separate environment, that grades the base and tuned model on held-out exercises. One measured run: every tuned answer follows the required format, and held-out accuracy rose from 0% to 5.9% (95% interval 2.4% to 9.4%); the guide explains why a 0.5B model stays weak at arithmetic ([guide](docs/finetune.md)).
- **`vietquant.training`**, LLM training data for quantitative finance and the Vietnamese market ([guide](docs/training-data.md)); inputs are seeded simulations and every answer is computed by VietQuant code:
  - An exercise bank of 49 generators across 12 domains (returns, risk, portfolio, sizing, VN market rules, VN30 futures, derivatives, research methods, fund fees, microstructure, execution, statistics) with worked steps in Vietnamese and English.
  - A grader for final answers in either language's number format, and `trl_reward`/`format_reward` with TRL's reward-function signature.
  - Preference pairs with eight named defects (`wrong_arithmetic`, `wrong_units`, `advice`, `overclaim`, `lookahead`, `ignores_costs`, `no_steps`, `wrong_rule`).
  - Tool-use conversations whose MCP tool calls run in process, with every number in the final answer traced to a tool result.
  - A pre-training pipeline: a 164-term bilingual glossary, rulebooks rendered from `vietquant.markets`, method notes and simulated commentary; ingestion of Markdown, text, HTML and JSONL with a required licence, PII scrubbing, quality filters, MinHash near-duplicate removal and hashed shards; n-gram decontamination.
  - `vietquant training list|sample|recipe|build|verify|score|corpus`: recipes build byte-identical dataset directories (chat, ShareGPT, Alpaca, RLVR, DPO, KTO, OpenAI tool calls) with group-wise splits, a dataset card and a manifest. Example: `examples/training/recipe.json`.
- **`vietquant.video`**, material for finance and quant explainer videos made with an agent's own video tool ([guide](docs/video.md), [design contract](docs/video-design.md)); VietQuant does not encode video:
  - A strict brief (series, news, sources) with a JSON Schema; an analysis into facts and ranked insights that reports news moves as coincidences, never causes.
  - Templates (`market_wrap`, `news_brief`, `explainer`, `deep_dive`) that plan a storyboard of typed scenes; narration converted for TTS in Vietnamese and English, SRT and WebVTT captions, and retiming to measured voice-over.
  - Designed SVG frames per build for landscape, portrait, square and feed canvases with platform safe zones; animated SVG and HTML components and an animation spec; a preview player.
  - An audit of advisory wording, number provenance, sources, disclaimer, reading and caption speed, text fit, contrast and safe zones.
  - `vietquant video schema|example|analyze|plan|check|frame|export|retime|guide` and the read-only MCP `video` toolset (`video_brief_schema`, `video_guide`, `video_analyze`, `video_plan`, `video_check`, `video_frame`). Example: `examples/video/brief.json`.
- **`vietquant.fund`**, a simulated hedge-fund layer over global markets ([overview](docs/hedge-fund.md), [tutorial 30](docs/tutorials/30-global-hedge-fund.md)); every number comes from a seeded run on synthetic or user-supplied data:
  - Universe, data and global markets (US equities and ETFs, CME futures, G10 FX, crypto perpetuals; [guide](docs/global-markets.md)).
  - Registered systematic strategies `tsmom`, `trend_following`, `xs_momentum_ls`, `carry` and `risk_parity_vol_target` ([guide](docs/systematic-strategies.md)), a factor library and relative-value tools.
  - The pod platform with drawdown ladders ([guide](docs/fund-platform.md)).
  - Investor terms, fund accounting, equalisation and an administrator ([guide](docs/fund-accounting.md)): high-water marks, hurdles, gates and side pockets.
  - Performance, attribution, risk and sizing ([guide](docs/fund-risk.md)).
  - `run_fund`, `demo_spec` and `FundSimulation`, and the `FundReport` investor report in Markdown, HTML and JSON.
- **Fund CLI and MCP**: `vietquant fund run SPEC [--json|--html|--markdown]`, `vietquant fund demo [--seed]` and the `fund_run` MCP tool in the `fund` toolset. Example spec: `examples/fund/global_multistrat.json`.
- **Tutorial 30**, [A global multi-strategy hedge fund](docs/tutorials/30-global-hedge-fund.md).
- **Quant mathematics** ([overview](docs/quant-math.md), [tutorial 29](docs/tutorials/29-quant-mathematics.md)), all standard-library only and checked against published values and reference libraries:
  - `vietquant.numerics`: Brent and safeguarded Newton roots, LU/Cholesky/QR/Jacobi linear algebra, radix-2 and Bluestein FFT, Gauss–Legendre and adaptive Gauss–Kronrod quadrature, bounded Levenberg–Marquardt, Dawson and `erfi`, a Crank–Nicolson PDE solver with American exercise and barriers, Sobol (Joe–Kuo, 256 dimensions, scrambled) and Halton points with a Brownian bridge, and reverse-mode AD. The normal-distribution helpers moved here; `stats.distributions` re-exports them.
  - `derivatives`: characteristic functions for Black–Scholes, Merton, Kou, Heston, Bates, variance gamma, NIG and CGMY priced by COS, Carr–Madan FFT and Lewis; Heston Greeks, calibration and Andersen QE paths; raw/natural/jump-wings SVI, SSVI and their no-arbitrage checks; Hagan SABR (lognormal, normal, Obłój, shifted) and its calibration; Dupire local volatility; Monte Carlo with antithetic, control-variate and QMC sampling, pathwise, likelihood-ratio and AAD Greeks, barrier closed forms and multilevel Monte Carlo; the rough Heston characteristic function.
  - `stats`: realized variance, semivariances, bipower and MinRV/MedRV, TSRV, MSRV, the Parzen realized kernel, pre-averaging and Hayashi–Yoshida with session segments; BNS, Lee–Mykland, Aït-Sahalia–Jacod and ABD jump tests; Engle–Granger with MacKinnon p-values, Johansen and VECM; Kalman filter, RTS smoother, EM and a dynamic hedge ratio; OU MLE, Bertram and Leung–Li bands and Avellaneda–Lee s-scores; six copula families with rotations, fitting, selection and copula pairs signals; GPD/POT VaR and ES, Hill, GEV and conditional EVT.
  - `pointprocess`: univariate, sum-of-exponentials, power-law and multivariate Hawkes processes with likelihood, MLE, EM, exact simulation and time-rescaling goodness of fit.
  - `optimal`: GLFT (exact and asymptotic) and Cartea–Jaimungal–Penalva market making, intensity fitting, Stoikov's micro-price, Cont–de Larrard and queue-reactive models; Almgren–Chriss, Obizhaeva–Wang, Gatheral–Schied–Slynko and Cartea–Jaimungal execution with HOSE lot and band rounding; square-root and propagator impact; an inventory HJB solver.
  - `synth.fbm` (exact fractional Brownian motion and Whittle Hurst estimation) and `features.signature` (path signatures and log-signatures).
- **Data-snooping tests** ([studies](docs/studies.md)):
  - `stats.overfitting` adds White's Reality Check, Hansen's SPA and Romano–Wolf StepM over a stationary bootstrap.
  - `analytics` adds haircut Sharpe (Bonferroni, Holm, BHY), minimum track record length and minimum backtest length.
  - `Study.report()` shows all of them next to the deflated Sharpe and PBO.
  - CSCV now samples combinations in complementary pairs.
- **Backtest diagnostics** ([strategy audits](docs/strategy-audit.md)): `research.diagnostics.diagnose` returns ranked, structured findings with evidence and a fix.
  - Checks: few trades, concentrated profit, a lucky equity curve (block bootstrap), band-locked, T+2-blocked and lot rejections, leverage rejects, margin calls, cost drag, idle capital, a benchmark beating the strategy, warm-up trades, many parameters, and named stress windows.
  - They appear in the lab summary (`diagnostics`) and in the MCP `backtest` result.
- **MCP toolsets**: `vietquant mcp --toolsets core,research,data,macro,charts` and `--read-only` (or `VIETQUANT_MCP_TOOLSETS`) expose only part of the tools ([guide](docs/mcp.md#toolsets)).

### Changed

- **Global-first positioning.** The README presents VietQuant as a research-to-fund platform for US equities and ETFs, CME futures, G10 FX and crypto perpetuals, with Vietnam (HOSE, HNX, UPCoM, VN30F) as one fully supported market. Nothing in Vietnam support was removed.
- **Data licensing (fund layer).** Binance Vision data (CC BY-NC-SA, whose terms forbid hedge-fund tools) is not used. The Kenneth French Data Library parser ships, but you download the data yourself under the library's terms. Fung–Hsieh factors are user-supplied. Fund examples use synthetic data only.
- **CME contract specifications are partly unverified.** 11 of the 24 contract roots were confirmed from CME search snippets (the `verified` flag); the other specifications are standard published figures not individually confirmed. Margins and crypto perpetual filters are placeholders, not exchange values.

### Fixed

An audit of every module against independent references found these. The references were statsmodels, arch, quantstats, empyrical, cvxpy, PyPortfolioOpt, riskfolio-lib, scikit-learn, vectorbt, backtrader, hftbacktest, exchange_calendars, the papers and official schedules. Each fix has a regression test.

- **Security:**
  - Search spaces sent to `/optimize`, `/walk-forward`, the app and the MCP `optimize`/`walk_forward` tools could reach file, SQL and URL readers (`execution.detail.bars`, `corporate_actions.path`, `study`, `macro`, nested `*_file`). Search spaces are now allowlists, and every trial's config is re-checked after the search parameters are applied.
  - Untrusted SQL runs in DuckDB with external access off, and error text never echoes file contents.
  - The API server without tokens now requires a loopback Host and a matching Origin, which blocks cross-site requests and DNS rebinding.
  - Search expressions bound `**` and `*`.
  - `vietquant tool lab_backtest` accepts only an explicit key set.
  - MCP HTTP has a 30 s timeout, a connection cap and strict `Content-Length` parsing.
  - Adapter HTTP drops credential headers on cross-host redirects and refuses https→http.
  - `live` caps concurrent streams.
- **Bar engine:**
  - Slippage, trailing levels and the `through` fill policy now snap to the venue's tick ladder, not the flat instrument tick (HOSE above 10,000 VND).
  - A cash dividend on the same ex-date as a bonus issue is paid on the pre-bonus shares, whatever the input order. The same holds for price adjustment in `data.corporate`.
  - `order_target_*` and `rebalance` net the strategy's own resting orders, so a target re-issued while bars are missing no longer doubles the position. The runtime matches.
  - A NaN order size raises `ValueError`.
- **Model validation:** `purged_kfold` and `combinatorial_purged` now purge training rows that start after a test block but inside its last label's span. The embargo is counted from the last test label end (AFML 7.1). This changes the purged and embargoed counts.
- **Analytics:**
  - Non-finite inputs raise instead of returning plausible numbers.
  - ADF `autolag="t-stat"` compares all lags on one sample, as statsmodels does.
  - Ljung–Box accepts an integer `lags` with `model_df`.
  - `random_signal_baseline` places trades uniformly.
  - Study annualisation of intraday bars uses observed bars per year, not 24-hour days.
  - The lockbox report counts trials recorded without timestamps.
- **Portfolio:**
  - `max_sharpe` no longer stalls on a flat stretch of the Sharpe curve.
  - `graphical_lasso` no longer penalises the diagonal.
  - Mean-risk LPs are optimal at small return scales and respect `risk_limit`.
  - `enhanced_index` is exact when the tracking budget is slack.
  - An indefinite covariance matrix is rejected.
  - A zero tracking error can no longer bypass weight bounds.
  - `discrete_allocation` accepts NumPy floats.
- **Fast engine:**
  - With `direction="both"`, a long entry/exit tie no longer cancels a short entry.
  - `sma_crossover` signals ignore floating-point ties.
- **Runtime:**
  - The daily-loss baseline includes overnight gaps.
  - Orders that reduce a position pass a lowered position limit.
  - Webhook numbers are range-checked.
- **Calendars and point-in-time data:**
  - NYSE closures of 2004-06-11 and 2007-01-02 and the pre-2004 early closes are corrected.
  - The 2027 Vietnamese National Day closures are corrected.
  - NSO release instants roll over holidays, so macro values are not available a day early.
  - Ambiguous or nonexistent local times in DataFrame bars raise.

## [0.2.0] - 2026-11-27

Published on [GitHub](https://github.com/0xharryriddle/VietQuant/releases/tag/v0.2.0) (wheel and sdist attached; not on PyPI).

### Added

- **AI agents read data and see charts** ([guide](docs/mcp.md)).
  - The MCP server speaks protocol `2025-11-25` (older versions still work).
    - It serves resources, resource templates, prompts, completion and `logging/setLevel` besides tools.
    - Every tool declares annotations (`readOnlyHint`, `destructiveHint`, ...).
  - Agents can read what they research. Everything comes from the research view, so a sealed lockbox is never served.
    - Resources cover datasets (summary and bars CSV), in-memory runs (summary, equity, trades, orders, positions, dashboard payload), the study report and trials, and the agent guide.
    - Tools page that data: `runs`, `run_table`, `dataset_bars`, `dataset_stats`.
    - `backtest` results link to their tables and charts with `resource_link` blocks.
  - Point-in-time macro data over MCP:
    - Tools: `macro_providers`, `macro_concepts`, `macro_regions`, `macro_search`, `macro_series`, `macro_world`.
    - `macro_fetch` downloads only with `--allow-network`.
    - The macro store is opened read-only (`MacroStore.open_readonly`) and set with `--macro-store` or `$VIETQUANT_MACRO`.
  - Charts as images. `chart` draws runs, datasets, macro series or the agent's own numbers.
    - It returns MCP image content (PNG) with a text description of the numbers, plus PNG and SVG resources.
    - `dashboard` opens the interactive backtest dashboard as an [MCP Apps](https://modelcontextprotocol.io/extensions/apps/overview) view (`ui://vietquant/dashboard.html`) and falls back to an equity PNG on other hosts.
  - Prompts `research_plan`, `backtest_review`, `macro_brief` and `chart_explain`, and a Markdown agent guide at `vietquant://guide`.
  - `vietquant mcp --http HOST:PORT` serves Streamable HTTP at `/mcp`:
    - session ids;
    - `403` for a foreign Origin;
    - a bearer token required off loopback (`--token-env`);
    - a 4 MiB body limit.
  - PNG without dependencies: `viz.raster.svg_to_png` and `SvgChart.png()` rasterise every SVG chart (anti-aliased, deterministic). They use embedded public-domain X11 bitmap fonts that cover Vietnamese, and `SvgChart.save("x.png")` writes PNG.
  - Charts outside MCP:
    - `vietquant chart csv|macro|run|data --out F.png|F.svg` draws from the shell, for agents that read image files.
    - `vietquant tool` gains `chart_render`.
  - `vietquant serve --macro-store PATH` adds read-only REST routes `/macro/providers`, `/macro/concepts`, `/macro/regions`, `/macro/series` and `/macro/series/{id}` (JSON or CSV, point in time), plus `/macro/series/{id}/chart.png` and `chart.svg`. All are in `/openapi.json` with their media types.

Competitor parity: features researched from LEAN, NautilusTrader, backtrader, zipline, vectorbt, backtesting.py, bt, quantstats, PyPortfolioOpt, Riskfolio-Lib, skfolio, Qlib, mlfinlab, alphalens, FinRL, ABIDES, hftbacktest, freqtrade, Hummingbot, Jesse, vnstock and FiinQuantX, rebuilt on VietQuant's rules (dated venue rules, causality, every trial counted).

- **Orders** ([guide](docs/orders.md)): stop, stop-limit, MIT, LIT, trailing stop and trailing stop-limit, MTL, MOK and MAK orders, GTD, post-only and reduce-only, OCO/OUO/OTO groups and brackets, `Context.modify`, `order_target_risk` and `order_exclusive`. One shared module drives the bar engine and the runtime simulated venue, so their fills match. Intrabar policies (`pessimistic`, `ohlc`, `olhc`, `nearest`) settle a stop and a target hit in the same bar. A stop that gaps through fills at the open. Conditional orders are emulated on venues without native stops (HOSE, HNX). A triggered exit on unsettled T+2 shares stays pending, and locked bars fill nothing. Lab configs gain an `execution` block and an `exits` block (stop loss, take profit, trailing, time stop, break-even) that applies to any strategy.
- **Fast engine** ([performance](docs/performance.md)): `from_signals` and `from_orders` with long, short or both directions, accumulation, stop-loss, take-profit, trailing and time stops on OHLC (same rules as the event engine, parity-tested), `tradable` masks computed from the sourced price bands, cash flows with time-weighted returns, `init_cash="auto"`, trade records, and an indicator factory with parameter grids and caching. `fast.sweep` sweeps stop parameters and runs random subsets, conditions and thread or process workers identical to serial.
- **Parameter search** ([guide](docs/optimization.md)): `vietquant optimize` and `research.optimize` with grid, random, Latin hypercube, successive halving, Hyperband, TPE, Gaussian-process, genetic and CMA-ES samplers over lab configs, fast-engine signals or callables. Parallel runs are identical to serial and use a persistent process pool with shared-memory panels; `engine="auto"` stays serial when fanning out would not pay for itself. There is a result cache. Walk-forward optimisation reports stitched out-of-sample returns, selection percentile and parameter stability. Every trial is recorded in a `Study`.
- **Bars, events and labels** ([guide](docs/labels-and-bars.md)): streaming consolidators for time (session-aware), tick, volume, dollar, imbalance, run, Renko and range bars; CUSUM events; triple-barrier, meta, fixed-horizon and trend-scanning labels with tick, band and T+n rules; sample uniqueness, sequential bootstrap and sample weights; fractional differencing with an ADF test checked against statsmodels; bet sizing.
- **Model validation** ([guide](docs/model-validation.md)): combinatorial purged cross-validation with backtest paths; MDI, MDA, SFI and clustered importance; SADF/GSADF, Chow–DF and CUSUM break tests; Roll, Corwin–Schultz, Becker–Parkinson, Kyle/Amihud/Hasbrouck lambdas and VPIN; entropy estimators; turbulence and absorption ratio.
- **Machine learning** ([guide](docs/experiments.md)): classifiers, scalers fitted on training data only, sample weights, XGBoost, CatBoost and quantile models, `TSDataset` windows, PyTorch MLP/GRU/LSTM/ALSTM/TCN/Transformer models, DoubleEnsemble, averaging and stacking, FreqAI-style dissimilarity and outlier gating, `OnlineManager` and `ModelRegistry` for scheduled retraining (simulation equals the walk-forward bit for bit), and `topk_drop`, online and probability-sized modes in `ml_signal`.
- **Expressions and factor mining** ([guide](docs/expressions.md)): a Qlib-compatible expression language with cross-sectional operators and an optional NumPy evaluator, Alpha360 (matched against Qlib 0.9.7) and Alpha158 as expressions, fit/transform processors, a verified expression cache, point-in-time screens, trial-counted factor mining and `vietquant factor eval|mine`.
- **Indicators** ([guide](docs/features.md)): 51 TA-Lib-style indicators and 38 candlestick patterns, checked against TA-Lib 0.8.3 where TA-Lib has them; similarity search (z-normalised, Pearson, cosine, DTW); seasonality with VN lunar holidays; relative rotation graphs; streaming indicators with warm-up; microstructure and entropy features in feature panels.
- **Analytics and robustness** ([guide](docs/analytics.md)): quantstats-, empyrical- and pyfolio-style metrics, drawdown records, Monte Carlo risk of ruin, time-weighted returns; alphalens-style group-neutral, monthly-IC, rank-autocorrelation, factor-return and spread-CI options on `factor_report`; event studies; permutation tests over a whole search, execution sensitivity, random-signal baselines and OHLC perturbation; trade breakdowns, a stop-expectancy scan and Monte Carlo rule significance.
- **Portfolio construction** ([portfolio](docs/portfolio.md), [estimators](docs/portfolio-estimators.md), [rebalancing](docs/rebalancing.md)):
  - Optimisers: scenario mean-risk optimisation over 15 risk measures (CVaR, MAD, semi-MAD, CDaR, drawdown, worst case, EVaR and more), solved by a bundled simplex LP solver; risk budgeting.
  - Constraints and allocation: group, cardinality, minimum-position, tracking-error, hard-turnover and long/short constraints; whole-lot `discrete_allocation`; `enhanced_index`.
  - Estimators and priors: semicovariance, OAS, single-factor Ledoit–Wolf, nearest PSD, Marchenko–Pastur denoising and detoning, Gerber, graphical lasso; entropy pooling, Black–Litterman with Idzorek confidences and opinion pooling.
  - Hierarchical allocation: HERC, NCO and Schur.
  - Rebalancing and strategies: calendar date and time rules on market calendars, drift triggers and weight transforms, the `pipeline` algo-stack strategy and multi-strategy composition. `optimized_portfolio` accepts every new optimiser, estimator and constraint.
- **Tick-level backtesting** ([guide](docs/hft.md)): `vietquant.hft` replays tick, L2 and L3 data with exchange and local clocks. It has hftbacktest's queue models (risk-averse, probabilistic power/log family), an exact L3 FIFO, latency models (constant, interpolated table, feed-derived, ABIDES cubic), no-partial and partial fill exchanges, fees with rebates, variable tick ladders and accelerated fill screening. Fills are cross-checked against hftbacktest 2.4.4 on the same tape, and its speed is benchmarked in `benchmarks/hft`. The optional Rust core runs market-by-price replay, the stock queue models and resting-order matching natively when it is installed (`HftBacktest(native=None)`), with output identical to the Python engine.
- **Operations** ([operations](docs/operations.md), [audits](docs/strategy-audit.md)): freqtrade-style protections (cooldown, stoploss guard, max drawdown, low-profit symbols, consecutive limit-down from the sourced bands) with `ProtectedStrategy`; point-in-time universe filter chains; `vietquant audit lookahead|recursive` strategy audits; webhook and Telegram notifiers with redaction and rate limits.
- **Vietnamese market** ([markets](docs/markets.md), [data](docs/data.md)): VN30F final and daily settlement, expiry, position limits and margin helpers; continuous futures with roll logs; stock status timelines and restricted-stock periodic auctions; KRX-era auction priority (the default keeps the existing output and the Rust parity); the `vn.hose.etf` profile and covered-warrant bands and pricing; a foreign-room ledger and foreign-flow features; VAS statement items and point-in-time ratios; labelled what-if scenario rulebooks (short selling, T+0) that never enter the official history.
- **Financing, margin and settlement** ([guide](docs/financing.md)), all opt-in so existing results are unchanged: margin-loan and cash interest, borrow fees and locates, perpetual funding, T+n cash settlement with a priced advance, a margin model that warns, calls and force-liquidates (waiting for T+2 settlement on HOSE), deposits and withdrawals with time-weighted returns, initial positions, VN30F daily variation margin, expiry, position limits and rolls, simulated rights issues, foreign-room limits and stock status timelines in the bar engine. The runtime `Accounting` applies the same financing, advance and margin rules. `lab.strategy_spec` and `lab.resolve_file_params` are public.
- **Fills and impact** ([guide](docs/orders.md)): touch, through, probabilistic and queue-aware fill policies for limit orders; slippage models (fixed spread, volume share, square-root impact, Almgren–Chriss and transient impact) with per-order-type participation and intraday volume profiles; TWAP, VWAP, POV, iceberg and spread-gated execution algos that pause on price-limit locks from the sourced bands; `vietquant calibrate impact` fits impact coefficients from your own fills; intrabar execution on a finer bar file.
- **Strategy time** ([guide](docs/strategies.md)): multi-timeframe data that only exposes completed bars, calendar schedules, warm-up, consolidators and position lifecycle hooks, identical in the bar engine and the runtime and preserved under protections, exit rules, regime gating and look-ahead audits.
- **Executors** ([guide](docs/executors.md)): Hummingbot-style position (triple barrier with trailing), DCA, grid, TWAP, arbitrage and cross-exchange market-making executors with an orchestrator, controllers and `executor_report`. Fills are identical in the bar engine and the runtime, and the position executor's exits equal the triple-barrier labels. The `executor_controller` strategy runs them from a lab config.
- **Simulated and paper venue** ([live trading](docs/live.md)): hftbacktest-style queue (`risk_averse`, `front`, `strict`, `prob`) and latency (`constant`, `intp`, `cubic`, separate entry and response, negative means rejected) models, `consume_liquidity`, stop latency and tick-mode T+n pending exits. Pre-trade risk gains open-order limits, a price collar and per-instrument position limits. Nodes accept `protections` and `notify` blocks. `BrokerVenue.modify` and `link` use the broker's capabilities when it has them.
- **Research dashboards** ([guide](docs/visualization.md)): `optimization`, `factor`, `hft`, `event_study` and `portfolio_opt` dashboard kinds with builders, schemas and renderers (parallel coordinates, walk-forward folds, quantile returns, fills on price and queue waits, cumulative abnormal returns, efficient frontiers and cluster trees).
- **API server and MCP** ([deployment](docs/deployment.md), [MCP](docs/mcp.md)): `POST /optimize`, `/walk-forward`, `/factor/eval`, `/factor/mine`, `/hft`, `/portfolio/optimize` and `/audit/lookahead` return results with request and data hashes; `vietquant serve --max-trials --max-workers --research-timeout` bound them. The MCP server gains `optimize`, `walk_forward`, `factor_eval`, `factor_mine`, `audit_lookahead`, `labels`, `portfolio_optimize` and `analytics` tools; multi-trial tools reserve their trials against `--max-trials`, record every evaluation in the study and never read the sealed lockbox.
- **Benchmarks** ([performance](docs/performance.md)): stop, bracket, stop-grid and optimiser benchmarks against vectorbt, backtrader, backtesting.py and Optuna, with parity checks of the fills.
- **Compiled vectorised engine**: `from_signals`, `from_orders` and `run_weights` take `engine="numba"` (new `jit` extra) or `"auto"`, and `fast.sweep` and `FastEvaluator` take `sim_engine`; the compiled loop matches the NumPy engine to 1e-12 on equity and every trade record. On the stop benchmarks it beats vectorbt 2.2–6× on single runs and 1.9–4.3× on stop grids (compile time excluded for both); the NumPy engine stays the default and still loses to vectorbt on single runs.
- **R package** ([guide](docs/r.md)): `vq_search_optimize`, `vq_walk_forward_optimize`, `vq_triple_barrier`, `vq_cusum_events`, `vq_information_bars`, `vq_frac_diff`, `vq_cpcv`, `vq_feature_importance`, `vq_expr`, `vq_alpha360`, `vq_factor_mine`, `vq_ta`, `vq_patterns`, `vq_mean_risk`, `vq_herc`, `vq_nco`, `vq_discrete_allocation`, `vq_event_study`, `vq_montecarlo`, `vq_hft_run`, `vq_audit_lookahead`, `vq_continuous_futures` and `vq_vn30f_settlement`; `vq_backtest` passes `execution` and `exits` blocks.
- **Trap Bench** ([guide](docs/trapbench.md)): five execution traps (`stop_gap`, `intrabar_conflict`, `t2_stop`, `lookahead_indicator`, `margin_call`) with independent oracles and robustness over seeds, measured on vectorbt, backtrader, backtesting.py, bt, NautilusTrader and zipline-reloaded (`benchmarks/trapbench/results/2026-11-27.*`).
- **Tutorials 21–26**: stops and brackets on HOSE, parameter search and walk-forward optimisation, labels and meta-labelling, portfolio risk measures, tick-level backtesting, and factor research with expressions, each with a runnable example folder.
- **App pages** ([getting started](docs/getting-started.md)): Optimize (search and walk-forward with every trial counted, "Open best in Backtest"), Factor lab (expressions validated inline, evaluation and mining with the deflated verdict), Portfolio (mean-risk, hierarchical and risk-parity allocation with whole-lot sizing) and Tick-level (queue, latency and exchange models on a synthetic or workspace tape). The Backtest page gains "Orders and exits", "Fills and slippage", "Financing and margin" and "Boards and venue" sections and presets for `pipeline`, `executor_controller`, `framework` and `nested`. `vietquant optimize`, `factor eval`, `factor mine` and `hft run` take `--html`.
- **Algorithm framework** ([guide](docs/framework.md)): LEAN-style `FrameworkStrategy` with insights and insight scoring, equal, insight-weighted, mean-variance and Black–Litterman portfolio construction, risk models (per-security drawdown, trailing stop, sector cap) and execution models (immediate, VWAP, POV, spread-gated); backtrader-style sizers (fixed, percent of equity, all-in, fixed risk, capped Kelly, volatility target) rounded to lots; Qlib-style `NestedStrategy` that executes daily decisions on intraday bars and reports implementation shortfall per day. Lab names `framework` and `nested`.
- **Runtime node**: `financing` and `margin` config books interest, borrow fees, funding, margin calls and liquidation fees like the bar engine (parity-tested); `algo_executor` runs the engine's TWAP, VWAP, POV, iceberg and spread-gated algos on the runtime; the `webhook` strategy accepts TradingView-style signed alerts (HMAC, replay window, idempotency, allow-list, size caps) and sends them through the normal risk checks. `vietquant serve` exposes it as `POST /nodes/{name}/webhook` for nodes that have one (authenticated by the alert's signature, 16 KiB cap, rate-limited).
- **Tick-level market impact**: `ImpactModel` (`impact` in `vietquant hft run`) makes your own taker fills deplete the replayed book until the level recovers or the feed refreshes it, adds optional transient price impact, and with `visible` shows the depletion to the strategy after the feed latency. The Rust core matches the Python engine bit for bit.
- **Agent-based market latency** ([RL guide](docs/rl.md)): ABIDES-style per-agent latency (constant, matrix, jitter, cubic) and an exchange pipeline with order-entry, matching and market-data delays (`pipeline=`, also in `MultiAgentMarket-v0`); `vietquant.rl.analytic` with Avellaneda–Stoikov quotes, Cartea–Jaimungal optimal execution and continuous Almgren–Chriss, used as baselines.
- **Vietnam reference and flow data** ([providers](docs/providers.md), [data](docs/data.md)): `SsiVnData` and `DnseVnData` (providers `ssi-vn`, `dnse-vn`) built from the official SSI and DNSE documentation (listings, index members, industries, corporate events, price limits, status, trading days, foreign and proprietary flows, foreign room, block trades, volume profiles), every table cited and stamped with `available_at`; `data.provenance` (`cite`, partial last bars, resampled-from flags), `lake.reference.ReferenceStore` for point-in-time snapshots, `vietquant vndata` and `vietquant lake ingest --partial-last-bar`.
- **Sourced VN rules** ([markets](docs/markets.md)): VSDC clearing regimes (Decisions 12 and 26, dated), VN30F position counting (netting per month, omnibus accounts) and 80/90/100% alert levels, covered-warrant settlement price and call-only band (Circular 122/2025), dated financial-statement filing deadlines (`data.vn_disclosure`, Circulars 52/2012, 155/2015, 96/2020), dated accounting regimes (Circular 200/2014 and 99/2025), and the foreign-ownership rule of Decree 155/2020 in place of a flat 49% default. Every rule still marked `[unverified]` lists what was searched.
- **Order boards** ([guide](docs/orders.md)): HNX PLO (after-hours at the closing price), negotiated put-through orders with venue minimums (HOSE 20,000, HNX 5,000 shares) and a block counterparty model, a separate odd-lot board, a hedging OMS mode with long and short legs per contract, seeded random venue rejections, and all-or-none basket orders (`ctx.basket`), identical in the bar engine and the simulated venue. Lab keys `execution.plo`, `execution.negotiated`, `execution.odd_lot`, `execution.reject_prob`, `execution.reject_seed` and `account.oms`.
- **Faster bar engine** ([performance](docs/performance.md)): per-bar bookkeeping trimmed, objects freed when a run ends and the bar heap kept out of garbage-collection passes during a run, with results bit-identical on a 224-config golden test. A 1 × 10,000-bar bracket run went from 0.045 s to 0.032 s (backtesting.py: 0.018 s, measured on a different run) and 50 × 2,520 bars from 0.296 s to 0.236 s.
- **World macro and micro data** ([guide](docs/macro.md)): `vietquant.macro` with 40 providers, 33 of them keyless.
  - International: the IMF, OECD, BIS, ECB, Eurostat, ILO, ABS and INSEE through one stdlib SDMX client, plus the World Bank, DBnomics (China NBS, SAFE, METI, MOSPI, Bank Indonesia, BEA and STATJP mirrors and others), FRED/ALFRED, UN Comtrade and the World Bank Pink Sheet commodity prices.
  - National: BLS, BEA, US Treasury FiscalData and daily par yield curve, NY Fed reference rates (dated by their stated release times), the Federal Reserve Board Data Download Program (H.15, H.10, G.17, H.8, Z.1), the Philadelphia Fed Real-Time Data Set (keyless vintages), Cboe volatility indices, the Bank of England, SNB, Bundesbank, Norges Bank, Riksbank, Bank of Canada, BCB, Banxico, BOJ, e-Stat, BOK ECOS, HKMA and BNM.
  - Vietnam: SBV central, reference and policy rates, interbank rates and OMO results; GSO CPI and IIP releases dated by publication; the HNX government yield curve; Vietcombank exchange-rate quotes dated by the bank's quote time.
  - Polling: `vietquant macro watch` polls latest-only sources within each provider's stated limits, so true point-in-time history accumulates (cron and launchd examples).
  - Company filings: SEC EDGAR facts dated by acceptance time, EDINET and ESEF, with a bridge to point-in-time fundamentals.
  - Storage: a point-in-time SQLite store keeps every revision with `available_at` and how it was dated (`vintage`, `release`, `captured`, `estimated`). WDI archive editions, IMF WEO snapshots and ALFRED vintages are read where they exist.
  - Concepts and regions: canonical concepts with per-country source chains, world panels and baskets; regions with dated memberships (ASEAN with Timor-Leste from 2025-10-26, euro area with Bulgaria from 2026-01-01, EU, G20, BRICS, OECD, APEC, CPTPP, RCEP).
  - Backtests: `Context.macro(name)` through a lab `macro` block, the `macro_filter` strategy, growth/inflation quadrants, a time-varying risk-free rate (`analysis.risk_free` series) and reporting in a second currency (`analysis.report_currency`).
  - Interfaces: the World data app page, `vietquant macro` and `vietquant filings`.

### Changed

- HTTPS requests of every adapter also trust the `certifi` bundle when that package is installed, so Python builds whose CA file lacks newer roots verify `api.imf.org` and `data-api.ecb.europa.eu`. The default store is still trusted. `adapters._http.request` takes `extra_ca_pem` for servers that omit a public intermediate certificate.
- `features.fundamental_ratios.statement_available_at` takes its deadlines from the circular in force at the period end when `lags` is not given; `kind="reviewed"` with `parent=True` is 60 days from 2021 (was 45), and period ends before 2012-06-01 raise `RulebookDateError`.
- `lake ingest` warns about a last bar fetched before its session closed and does not mark that range as covered, so the next run replaces the forming bar.
- `vietquant serve`: `POST /backtest` now requires every file a config reads (corporate actions, statuses, intrabar detail bars and `*_file` strategy parameters) to be inside the workspace.
- `fit_predict_walk_forward` scores each fold per timestamp, and a model that returns a non-finite prediction abstains on that row (`folds.abstained` counts them) instead of producing a NaN signal.
- `ml_signal` with `prediction="probability"` raises on a probability outside [0, 1].
- Rights issues in `corporate_actions` are simulated (subscribe, sell or lapse by `rights_policy`) instead of rejected.
- `vietquant.ml` model factories name the right install for missing packages (`vietquant[ml]`, `vietquant[drl]` for PyTorch, or the `xgboost` and `catboost` packages).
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

[Unreleased]: https://github.com/0xharryriddle/VietQuant/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/0xharryriddle/VietQuant/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/0xharryriddle/VietQuant/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/0xharryriddle/VietQuant/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/0xharryriddle/VietQuant/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/0xharryriddle/VietQuant/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/0xharryriddle/VietQuant/releases/tag/v0.1.0
