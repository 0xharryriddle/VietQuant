---
description: "VietQuant's package layout in seven bands, the import rules between them and the data flow from data to cards, agents and the CLI."
---

# Architecture

VietQuant is a pure-Python package with an optional Rust core. Lower layers never import higher ones; `vietquant.lab` orchestrates research runs and `vietquant.runtime` orchestrates event-driven trading.

| Band | Packages | Role |
|---|---|---|
| 1. Foundation | `core`, `tables`, `stats`, `analytics`, `_native` (optional Rust) | Identity and domain types, table interchange, statistics and metrics |
| 2. Data and markets | `data`, `markets`, `adapters` | Bars, universes, fundamentals, calendars, tick sizes, price bands and rulebooks |
| 3. Models and research methods | `features`, `regimes`, `ml`, `portfolio`, `research` | Indicators and factors, regimes, validated models, optimisers, studies and the lockbox |
| 4. Engines | `backtest`, `fast`, `market`, `rl`, `runtime`, `macro`, `fund` | Event and vectorised backtests, order books, reinforcement learning, the live runtime, macro data and fund simulation |
| 5. Runs, stores and reports | `lab`, `experiments`, `trapbench`, `lake`, `studio`, `viz`, `app`, `server` | Research runs, the experiment registry, the Trap Bench, the Parquet lake, reports, dashboards, the app and the API server |
| 6. Cards and products | `card`, `ask`, `recipes`, `news`, `products`, `feed`, `registry`, `marketplace`, `video` | Research Cards, questions and recipes, products made from a card, the signal feed, the registry |
| 7. Agents, training and the CLI | `agents`, `mcp`, `training`, `bench`, `evals`, `learn`, `publish`, `cli` | The MCP server, agent skills, training data and post-training rewards, Evalbench, public benchmarks, the course, publishing and the command line |

Each band uses only itself and the bands above it, in the order listed. The package-level graph below has every import edge, with arrows from a dependency to its users; the [Packages](#packages) table says what each package does.

<details markdown>
<summary>Full package dependency graph</summary>

```mermaid
flowchart LR
  tables[tables<br/>Table interchange] --> data
  core[core<br/>identity · domain · jsonio] --> data[data<br/>bars · universe · fundamentals · corporate · stores]
  core --> markets[markets<br/>calendars · ticks · bands · rulebooks · fees]
  data --> features[features<br/>indicators · panels · factors]
  stats[stats<br/>ACF · HMM · GARCH · bootstrap] --> features
  features --> regimes[regimes<br/>classify · gating · study]
  features --> ml[ml<br/>purged CV · models · ml_signal]
  stats --> research[research<br/>study · lockbox · decision · validation]
  data --> research
  markets --> backtest[backtest<br/>engine · venue · portfolio · execution]
  data --> backtest
  markets --> market[market<br/>book · auction · flow · multiagent]
  native[_native<br/>optional Rust core] -.-> market
  market --> rl[rl<br/>environments · agents · sb3 · evaluation]
  data --> portfolio[portfolio<br/>covariance · optimisers · risk]
  data --> fast[fast<br/>vectorised engine · sweeps · bench]
  markets --> runtime[runtime<br/>bus · OMS · risk · venues · node]
  backtest --> runtime
  adapters[adapters<br/>data feeds · brokers] --> runtime
  runtime --> lake[lake<br/>Parquet · DuckDB]
  adapters --> lake
  adapters --> macro[macro<br/>world data · PIT store · concepts · regions]
  data --> macro
  backtest --> macro
  macro --> lab
  macro --> app
  backtest --> fund[fund<br/>universe · platform · accounting · risk · runner]
  portfolio --> fund
  analytics --> fund
  markets --> fund
  fund --> mcp
  fund --> cli
  backtest --> lab[lab<br/>config → run → payload]
  regimes --> lab
  rl --> lab
  portfolio --> lab
  ml --> lab
  lab --> experiments[experiments<br/>run registry]
  research --> lab
  lab --> mcp[mcp<br/>agent server: tools · resources · charts]
  research --> mcp
  macro --> mcp
  viz --> mcp
  mcp --> cli
  lab --> trapbench[trapbench<br/>traps · oracles · report]
  runtime --> trapbench
  trapbench --> cli
  lab --> viz[viz<br/>HTML dashboards]
  lab --> app[app<br/>local web UI]
  lab --> server[server<br/>REST · WebSocket · auth]
  runtime --> server
  viz --> cli[cli]
  app --> cli
  server --> cli
  runtime --> cli
  lake --> cli
  experiments --> cli
  regimes --> studio[studio<br/>datasets · facts · reports · bundles]
  markets --> studio
  adapters --> studio
  studio --> cli
  studio --> video[video<br/>brief · analysis · storyboard · scenes · animation]
  viz --> video
  video --> mcp
  video --> cli
  mcp --> training[training<br/>exercises · grader · preferences · trajectories · corpus]
  markets --> training
  analytics --> training
  training --> cli
  lab --> card[card<br/>Research Card · hashes · badges · meter]
  studio --> card
  experiments --> card
  card --> ask[ask<br/>planner · engine · research-auto]
  ask <--> recipes[recipes<br/>76 questions as data]
  ask --> mcp
  ask --> cli
  recipes --> cli
  card --> cli
  card --> products[products<br/>thread · article · video brief · paper · pitch]
  video --> products
  products --> cli
  card --> feed[feed<br/>hash-chained signal log · track record]
  feed --> cli
  card --> registry[registry<br/>sealed cards · reproductions · static site]
  registry --> cli
  card --> news[news<br/>PIT store · event study · brief]
  video --> news
  data --> news
  news --> cli
  card --> bench[bench<br/>evalbench items · grader · leaderboard]
  training --> bench
  trapbench --> bench
  bench --> cli
  card --> learn[learn<br/>lessons · seeded exercises · progress]
  analytics --> learn
  training --> learn
  learn --> cli
  markets --> agents[agents<br/>skills · MCP config]
  agents --> cli
  training --> publish[publish<br/>Hugging Face Hub, dry run]
  publish --> cli
  marketplace[marketplace<br/>plugin index · hash and ssh checks] --> cli
```

</details>

## Packages

| Package | Responsibility |
|---|---|
| `core` | Value types shared by every layer: instruments, bars, orders, fills, time helpers (`domain`), resource identity and capability records (`identity`), strict JSON parsing (`jsonio`). |
| `tables` | `Table`, the columnar interchange format, which converts to pandas, polars, Arrow, Parquet, CSV and R data frames. |
| `data` | Market data containers and I/O: OHLCV `MarketData` and CSV (`bars`), the point-in-time universe of listings, delistings and index memberships (`universe`), announcement-dated fundamentals with restatements and a look-ahead audit (`fundamentals`), DataFrame conversion (`frames`), Parquet and DuckDB SQL plus resampling (`io`), the bar quality audit (`inspect`), corporate actions and price adjustment (`corporate`), revision-aware observations (`temporal`), quality policies, content-addressed snapshot stores and stream journals. |
| `markets` | Venue rules as data: trading calendars and session phases, tick ladders, lot sizes, daily price bands (with the wide band after a listing or a long suspension), settlement cycles, short-selling, margin and fee schedules for Vietnam, US equities, crypto, FX and CME futures, plus the Vietnamese lunar holiday calendar. `rulebook` dates them: a `Rulebook` holds every sourced version of a venue's rules and `at(day)` returns the one in force, so a backtest of 2015 runs under 2015's rules. |
| `market` | Microstructure: a price-time-priority L3 `OrderBook` with session phases and price bands, call auctions (`auction`), a Hawkes order-flow simulator with pluggable market makers (`flow`), an agent-based market (`multiagent`), and microstructure statistics (`micro`). |
| `backtest` | The event-driven bar engine: portfolio and ledger, cost and slippage models, bar execution rules, venue rule enforcement (`venue`), the strategy base class with built-in strategies, and tidy result tables (`tables`). |
| `runtime` | The event-driven trading runtime: normalised events, clocks, the message bus, cache, order management, pre-trade risk with a kill switch, accounting with settlement, simulated/paper/broker venues, replay, recording and `TradingNode`. The same strategy code runs in backtest, paper and live mode. |
| `adapters` | Data-feed and broker adapters (crypto exchanges, US and FX providers, SSI and DNSE for Vietnam) behind the `DataProvider` and `Broker` protocols, with a registry that records what each provider offers and what was verified. |
| `macro` | World macro and micro data: provider connectors (international organisations over SDMX, World Bank, DBnomics, FRED/ALFRED, UN Comtrade, national statistics offices and central banks, Vietnam's SBV and GSO, and company filings from SEC EDGAR, EDINET and ESEF), a point-in-time SQLite store that dates every value by when it became known (`vintage`, `release`, `captured`, `estimated`), canonical concepts with per-country source chains, dated region memberships, panels and as-of alignment, the backtest feed behind `Context.macro`, the `macro_filter` strategy and growth/inflation quadrants. It sits above `adapters` and `backtest`; `backtest`, `features` and `analytics` never import it, and only `lab`, `app`, `mcp`, `server` and `cli` wire it in. |
| `lake` | A local data lake: Hive-partitioned Parquet with exact decimals, DuckDB views, idempotent writes, incremental ingestion, compaction and content hashes. |
| `portfolio` | Covariance estimators, constrained optimisers (minimum variance, mean–variance, maximum Sharpe, risk parity, HRP, Black–Litterman), risk contributions, VaR/CVaR, a factor risk model, cost-aware learned portfolios (`learned`), the double-selection factor test (`factor_zoo`), out-of-sample PCA residuals (`statarb`) and the `optimized_portfolio` strategy, in pure Python. |
| `experiments` / `ml` | A SQLite run registry with config hashes, code versions, data fingerprints and reproduction; purged and walk-forward cross-validation, model factories (`[ml]`), forecast comparison and conformal intervals (`ml.forecast`, pure Python) and the `ml_signal` strategy. |
| `research.study` | Search accounting: a `Study` records every trial (backtests, sweep points, models, agent runs) in the experiment database, deflates the best Sharpe by the true trial count, estimates PBO with CSCV (`stats.overfitting`) and keeps a sealed lockbox that opens once. |
| `mcp` | A Model Context Protocol server for AI agents over stdio or Streamable HTTP (`http`). Markets, datasets, strategies, backtests, research searches, study reports and the lockbox are tools. Every backtest is a recorded trial under a budget, and every result carries its evidence. The same session serves the data an agent may read: research-view datasets, in-memory runs and macro series, as resources and paging tools (`data_tools`, `macro_tools`). It also serves PNG/SVG charts as image content (`viz_tools`), an MCP Apps dashboard view (`app_view`), and the agent guide and prompts (`guide`). `registry` holds the shared content, resource and prompt types; `server` only speaks the protocol. |
| `trapbench` | The Trap Bench: seeded synthetic worlds for fifteen research traps, independent oracles, the VietQuant runners, the naive baselines and the report. A top layer like `studio`. |
| `fast` | A NumPy vectorised backtester and parameter sweeps with the event engine's timing (`[fast]`), and the benchmark suite. |
| `_native` | Loader for the optional Rust core (`rust/vietquant-core`): order book and call auction with output identical to the Python implementation. |
| `analytics` | Performance, risk, significance (probabilistic and deflated Sharpe) and factor statistics as pure functions. |
| `features` | Leakage-safe indicators, feature panels with forward-return labels, point-in-time restriction to listed symbols or index members, as-of fundamentals, Qlib's Alpha158 set (`alpha158`), factor reports and time-ordered splits. |
| `stats` | Pure-Python statistics: ACF/PACF and Ljung–Box, rolling percentile ranks, directionality (efficiency ratio, ADX, variance ratio, Hurst, rolling regression), GARCH(1,1), a Gaussian HMM, statistical jump models, adaptive conformal inference, `R²_oos` and Diebold–Mariano, the LASSO, bootstrap confidence intervals and Benjamini–Hochberg control; realized measures and noise-robust estimators (`realized`), jump tests (`jumps`), cointegration (`cointegration`), state space models (`kalman`), OU mean reversion (`meanreversion`), copulas (`copulas`) and extreme value theory (`evt`). |
| `numerics` | The shared numerical core every quant-maths module builds on: root finding, dense linear algebra, FFT, quadrature, Levenberg–Marquardt, special functions, a Crank–Nicolson PDE solver (`pde`), Sobol/Halton points with a Brownian bridge (`sobol`) and reverse-mode AD (`aad`). It imports nothing from VietQuant. |
| `derivatives` | Option pricing and volatility models: Black–Scholes, trees and Longstaff–Schwartz (`pricing`), characteristic-function pricing by COS, Carr–Madan and Lewis (`fourier`), Heston calibration and QE paths (`heston`), SVI/SSVI (`smile`), SABR (`sabr`), Dupire local volatility (`localvol`), Monte Carlo with variance reduction and AAD Greeks (`montecarlo`) and rough Heston (`rough_heston`). |
| `pointprocess` | Hawkes processes for order flow: univariate and multivariate exponential, sum-of-exponentials and power-law kernels, likelihood, MLE and EM, simulation, and time-rescaling goodness of fit. |
| `optimal` | Optimal control for trading: Guéant–Lehalle–Fernandez-Tapia and Cartea–Jaimungal–Penalva market making, Stoikov's micro-price, queue models, Almgren–Chriss, Obizhaeva–Wang, Gatheral–Schied–Slynko and Cartea–Jaimungal execution, impact models and an inventory HJB solver. |
| `regimes` | Market regimes: rule-based, HMM and jump-model classification, persistence and indicator lag, per-regime performance, `RegimeGatedStrategy`, and the end-to-end regime study (which runs backtests through `lab`). |
| `research` / `sim` | Point-in-time decision research, purged walk-forward folds, trade-level analysis (`trades`), regime-filter validation (`validation`), and quote-tape and temporal simulators. |
| `rl` | Reinforcement learning on the standard library: the `Env` contract and spaces, five environments (trading, portfolio, execution, market making, multi-agent market), wrappers, reference agents, baseline policies, paired evaluation, and the experiment runner (which loads data through `lab`). `rl.gym` holds the Gymnasium adapters (`[rl]` extra), `rl.sb3` the Stable-Baselines3 agents and `rl.deep_statarb` the CNN-transformer statistical-arbitrage allocator (both `[drl]`). |
| `fund` | The hedge-fund layer: a catalogue of CME futures, G10 FX, crypto perpetuals, US ETFs and Vietnam members (`universe`) with a data layer (`data`: FX translation, calendar alignment, continuous futures, a seeded synthetic global universe, a Kenneth French parser); pure signals and five registered engine strategies (`signals`, `strategies`), cross-sectional factors and relative-value trades (`factors`, `relative_value`); a multi-manager pod platform (`platform`); investor terms, fees, equalisation and a `Decimal` administrator (`terms`, `accounting`, `equalization`, `administrator`); smoothing-adjusted performance, attribution, risk and sizing (`performance`, `attribution`, `risk`, `sizing`); and the JSON-spec `runner` and `report`. It sits above `backtest`, `portfolio`, `analytics` and `markets`, is imported by `cli` and `mcp`, and imports `lab` only to open a study and `viz` only to draw report charts. Every module is stdlib-only and its names resolve lazily. |
| `data.catalog`, `data.pack` | Inside `data`. The catalog (`vietquant data catalog`) is derived by walking the adapter registry, the macro and filings providers, the studio Vietnam loaders and the file formats the readers accept, and records each source's authentication, licence, redistribution and point-in-time dating. A data pack is a content-hashed description of a dataset (SHA-256 per file, a licence per file) that a card cites in `provenance.pack`; it never copies a file whose licence does not allow it ([catalog](data-catalog.md), [packs](data-packs.md)). |
| `card` | The Research Card, the unit of output: a self-checking record (`model`, `vietquant.card/1`) with two hashes, built from lab, fund, study, video, training, news, feed and evalbench results (`adapters`), rendered as terminal text, Markdown, HTML and JSON (`render`), with mechanical badges (`badge`) and cost metering (`meter`). It sits above `studio` and `experiments` ([cards](research-cards.md), [badges](badges.md)). |
| `ask` | `vietquant ask`: a rule-based planner turns a Vietnamese or English question into a pre-registered plan (`intents`, `plan`), `run` executes it on seeded synthetic data, a CSV or a data pack and builds a card, `auto` is `research-auto` (hypothesis families counted in one study), and `llm` is an optional model planner. It needs no network or key by default ([ask](ask.md)). |
| `recipes` | 76 classic research questions as data, each with a bilingual title and a plan that runs through `ask` ([recipes](recipes.md)). |
| `news` | A point-in-time news store (`published_at` and `captured_at`), ingest from JSONL, CSV and RSS/Atom, an event study that writes a card, and a bridge to a `video` brief. Only `news fetch` touches the network ([news and events](news-events.md)). |
| `agents` | Agent skills in the open Agent Skills format and the install and MCP-config writers for Claude Code, Codex, Cursor and `AGENTS.md` ([agent skills](agent-skills.md)). |
| `bench` | The evaluation benchmark `vietquant evalbench`: versioned items with computed answer keys, a grader, bootstrap intervals, a leaderboard and a card per run. It is not the performance benchmark of `fast` ([evalbench](evalbench.md)). |
| `evals` | Public benchmarks for post-training: specs pinned to source revisions (`registry`, `benchmarks/*`), the cached fetcher (`fetch`), scorers (`core`, `program`, `ner`, `rouge`, `bizfin`, `graph`, `judge`), sampling and grading (`run`), metrics, leaderboards and cards (`report`), paired comparison and gates (`compare`), sweeps (`sweep`), outside harnesses (`external`) and training rows from train splits (`to_training`). It uses `bench` and `training`; only `cli`, `mcp` and `training` import it, lazily ([evals](evals.md)). |
| `evals` | Public benchmarks for post-training (`vietquant evals`): shared types and scorers (`core`), pinned fetching (`fetch`), the registry and suites (`registry`, `benchmarks/*`), generation with `n` samples (`run`), the LLM judge (`judge`), reports with pass@k and cluster-bootstrap intervals (`report`), paired comparison and gating (`compare`), sweeps (`sweep`), outside harnesses (`external`) and benchmark train splits as training data (`to_training`). Imports `bench`, `training` and `card`; only `cli`, `mcp` and `training.rewards` (lazily) import it ([evals](evals.md)). |
| `products` | Thread, article, video brief, paper-trading config and pitch, each made from one card with the compliance lint ([products](products.md)). |
| `feed` | The signal feed: a hash-chained JSONL log of pre-registered exposures, optional SSH signatures and a realised track record as a card. The live-event `feed record|tail` commands stay in `adapters` ([signal feed](signal-feed.md)). |
| `publish` | Hugging Face Hub publishing over `urllib`, a dry run unless `--yes` ([publishing](publishing.md)). |
| `registry` | A directory of sealed cards with an index, an append-only reproduction record and a static site generator ([registry](registry.md)). |
| `marketplace` | A JSON index of plugin packages with hash and SSH-signature checks and hash-pinned install plans. It never downloads or installs ([marketplace](marketplace.md)). |
| `learn` | A ten-lesson course in Vietnamese and English with exercises seeded from a student id and graded by the training verifier ([learn](learn.md)). |
| `plugins` | Registries that merge built-ins, in-process registrations and entry points. |
| `lab` | Strict config parsing and orchestration: data → strategy → engine → analytics → dashboard payload, and book spec → simulation → frames. |
| `viz` | Self-contained HTML dashboards (backtest, order book, dataset), payload computations (`insights`), static SVG charts and tearsheets (`svg`), a stdlib SVG-to-PNG rasteriser with embedded public-domain bitmap fonts (`raster`), chart builders for agents with text descriptions (`agent_charts`), and notebook display (`notebook`). |
| `app`, `live` | Loopback-only HTTP servers: the interactive app and a live order-book stream (server-sent events). |
| `server` | The authenticated API server: REST and WebSocket on asyncio, bearer tokens with roles, rate limits, a bounded job pool, and extension routes for trading nodes. |
| `tools` | Allow-listed JSON request/response methods for scripts and AI agents (`vietquant tool`, `vietquant tool-session`). |
| `studio` | Publishable research: a hashed VN market dataset (`panel`, `sources`), typed bilingual facts (`facts`), templates and checks for numbers, X length and advisory wording (`writer`, `textcheck`, `llm`), images (`charts`, `formats`, `[studio]`), TikTok carousels (`carousel`), the market, myth, index-history and strategy-review reports (`market`, `myth`, `history`, `audit`) and hashed bundles (`bundle`). It may import any package below it; only `cli` and `video` (for `facts` and `textcheck`) import it. |
| `video` | Material for finance and quant explainer videos made by an agent's own video tool: the strict brief (`brief`), its analysis into facts and ranked insights (`analyze`), template storyboards (`plan`, `storyboard`), narration for TTS, captions and retiming (`narration`), the wording, number and pacing audit (`checks`), design tokens, text fitting and layout audit (`design`, `layout`), SVG frames per build (`scenes`), animated SVG and HTML components and an animation spec (`animation`), and the export bundle, preview player and JSON Schemas (`render`, `player`, `schema`, `guide`). It encodes no video. It sits above `studio` and `viz`; `mcp` (the `video` toolset, imported in handlers) and `cli` use it. |
| `training` | LLM training data: the exercise bank whose answer keys VietQuant functions compute (`tasks`), the grader and TRL reward functions (`verify`), preference pairs with named defects (`preference`), tool-use conversations over in-process MCP tools (`trajectories`), the pre-training pipeline and glossary (`corpus`, `glossary`, `decontam`), and the recipe build with formats and dataset card (`records`, `export`, `build`), the reward core (`rewards`), the OpenRLHF reward server (`reward_server`), framework adapters (`integrations`) and rejection sampling (`rft`). A top layer: it may import any package; only `cli` imports it. |
| `cli` | The `vietquant` command. |

## Invariants

- **Stdlib-only runtime.** pandas, polars, pyarrow and DuckDB (`[data]`), NumPy and Gymnasium (`[rl]`, `[fast]`), scikit-learn and LightGBM (`[ml]`), websockets and msgpack (`[live]`), ccxt and yfinance (`[providers]`), matplotlib (`[studio]`), and PyTorch with Stable-Baselines3 (`[drl]`) are imported lazily, only by the functions that need them. A missing extra raises an error that names it. The Rust core is optional; every native path has a pure-Python equivalent.
- **Top layers.** `card`, `ask`, `recipes`, `news`, `agents`, `bench`, `products`, `feed`, `publish`, `registry`, `marketplace` and `learn` sit above `lab`, `studio`, `video` and `training`. `cli` imports them, and `mcp` loads `ask`, `recipes` and `card` inside its handlers; no lower package imports them. The packages use only the standard library: `feed sign` and `marketplace verify` call the system `ssh-keygen` only when you ask for a signature, and the optional fine-tune example `examples/training/finetune_mlx.py` ([finetune](finetune.md)) runs in its own virtual environment outside the package.
- **Light import.** `import vietquant` loads only `vietquant/__init__.py`. Public names resolve on first access.
- **Exact money.** Backtest and runtime prices, quantities, cash and fees, order-book prices and sizes, and lake price columns are `Decimal` (or `decimal128` in Parquet). Floats are used in analytics, optimisation, the vectorised engine and the stochastic models of the simulators.
- **One account currency, FX translation at the data layer.** The bar engine requires every instrument's currency to equal its rules' currency and the account's. The fund layer does not widen that: `fund.universe` catalogues only USD-quoted instruments, and `fund.data` translates local-currency series with `(1 + r_base) = (1 + r_local)(1 + r_fx)` before they reach the engine. A VND or EUR account is a separate run.
- **Fund accounting is exact, fund analytics is float.** `fund.terms`, `accounting`, `equalization` and `administrator` use `Decimal` with documented rounding and check four reconciliation identities; `platform`, `performance`, `attribution`, `risk` and `sizing` use floats. `fund` imports no third-party package.
- **Determinism.** Every stochastic component takes an explicit seed, and equal inputs give equal results. Replays merge events by `ts_init` with stable tie-breaking.
- **Causality.** Orders fill no earlier than the bar after the decision. Point-in-time research only sees observations whose `available_at` is at or before the decision time; feature panels and the engine see only the symbols listed (or index members) on each date when given a `Universe`.
- **One rule set.** `MarketRules` (or a dated `Rulebook`) are enforced by the bar engine, the runtime's risk engine and the simulated venue alike.
- **Every trial counts.** Significance is reported against the number of trials a `Study` recorded, not the number in the last sweep.
- **Credentials.** Adapters read secrets from environment variables only and never put them in events, logs or files.
- **Live orders need two keys.** A node sends orders to a real broker only in `live` mode with both the `--live` flag and an acknowledgement in its config.
- **Servers.** `app` and `live` bind to `127.0.0.1`/`localhost` and reject non-loopback `Host` headers. The API server refuses a non-loopback bind without tokens (see [SECURITY](../SECURITY.md) and [deployment](deployment.md)).

## Dashboard payloads

`lab`, `data inspect`, the regime study and the RL experiment runner produce JSON payloads of `kind` `backtest`, `orderbook`, `dataset`, `regime` or `rl`. `viz.validate_payload` checks their schema before rendering. The app mounts the same renderer in the page through `window.VietQuantDashboard.mount(element, payload)`, so the CLI, the app and exported HTML files all show identical views.
