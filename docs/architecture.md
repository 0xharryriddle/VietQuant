# Architecture

VietQuant is a single pure-Python package. Lower layers never import higher ones, and only `vietquant.lab` knows every subsystem.

```mermaid
flowchart LR
  tables[tables<br/>Table interchange] --> data
  core[core<br/>identity · domain · jsonio] --> data[data<br/>bars · frames · io · inspect · temporal · stores]
  data --> features[features<br/>indicators · panels · factors]
  stats[stats<br/>ACF · HMM · GARCH · bootstrap] --> features
  features --> regimes[regimes<br/>classify · persistence · gating · study]
  backtest --> regimes
  regimes --> lab
  core --> market[market<br/>book · flow · micro · profile]
  data --> backtest[backtest<br/>engine · portfolio · execution · strategy]
  data --> research[research<br/>decision · manifest · trades · validation]
  market --> sim[sim<br/>quote & temporal simulators]
  market --> rl[rl<br/>environments · wrappers · agents · evaluation]
  features --> rl
  rl --> lab
  backtest --> lab[lab<br/>config → run → payload]
  market --> lab
  analytics --> lab
  plugins --> lab
  lab --> viz[viz<br/>HTML dashboards]
  lab --> app[app<br/>local web UI]
  lab --> live[live<br/>SSE server]
  lab --> tools[tools<br/>JSON tool protocol]
  viz --> cli[cli]
  app --> cli
  live --> cli
  tools --> cli
  research --> cli
  sim --> cli
```

## Packages

| Package | Responsibility |
|---|---|
| `core` | Value types shared by every layer: instruments, bars, orders, fills, time helpers (`domain`), resource identity and capability records (`identity`), strict JSON parsing (`jsonio`). |
| `tables` | `Table`, the columnar interchange format, which converts to pandas, polars, Arrow, Parquet, CSV and R data frames. |
| `data` | Market data containers and I/O: OHLCV `MarketData` and CSV (`bars`), DataFrame conversion (`frames`), Parquet and DuckDB SQL plus resampling (`io`), the bar quality audit (`inspect`), revision-aware observations (`temporal`), quality policies, content-addressed snapshot stores and stream journals. |
| `market` | Microstructure: a price-time-priority L3 `OrderBook`, a Hawkes order-flow simulator with pluggable market makers (`flow`), and microstructure statistics (`micro`). |
| `backtest` | The event-driven bar engine: portfolio and ledger, cost and slippage models, bar execution rules, the strategy base class with built-in strategies, and tidy result tables (`tables`). |
| `analytics` | Performance, risk, significance (probabilistic and deflated Sharpe) and factor statistics as pure functions. |
| `features` | Leakage-safe indicators, feature panels with forward-return labels, factor reports and time-ordered splits. |
| `stats` | Pure-Python time-series statistics: ACF/PACF and Ljung–Box, rolling percentile ranks, directionality (efficiency ratio, ADX, variance ratio, Hurst, rolling regression), GARCH(1,1), a Gaussian HMM, bootstrap confidence intervals and Benjamini–Hochberg control. |
| `regimes` | Market regimes: rule-based and HMM classification, persistence and indicator lag, per-regime performance, `RegimeGatedStrategy`, and the end-to-end regime study (which runs backtests through `lab`). |
| `research` / `sim` | Point-in-time decision research, purged walk-forward folds, trade-level analysis (`trades`), regime-filter validation (`validation`), and quote-tape and temporal simulators. |
| `rl` | Reinforcement learning on the standard library: the `Env` contract and spaces, four environments (trading, portfolio, execution, market making), wrappers, reference agents, baseline policies, paired evaluation, and the experiment runner (which loads data through `lab`). `rl.gym` holds the Gymnasium adapters (`[rl]` extra). |
| `plugins` | Registries that merge built-ins, in-process registrations and entry points. |
| `lab` | Strict config parsing and orchestration: data → strategy → engine → analytics → dashboard payload, and book spec → simulation → frames. |
| `viz` | Self-contained HTML dashboards (backtest, order book, dataset), payload computations (`insights`), static SVG charts and tearsheets (`svg`), and notebook display (`notebook`). |
| `app`, `live` | Loopback-only HTTP servers: the interactive app and a live order-book stream (server-sent events). |
| `tools` | Allow-listed JSON request/response methods for scripts and AI agents (`vietquant tool`, `vietquant tool-session`). |
| `cli` | The `vietquant` command. |

## Invariants

- **Stdlib-only runtime.** pandas, polars, pyarrow and DuckDB (`[data]`) and NumPy and Gymnasium (`[rl]`) are imported lazily, only by the functions that need them. A missing extra raises an error that names it.
- **Light import.** `import vietquant` loads only `vietquant/__init__.py`. Public names resolve on first access.
- **Exact money.** Backtest prices, quantities, cash and fees, and order-book prices and sizes, are `Decimal`. Floats are used in analytics and in the stochastic models of the order-flow simulator, including maker quotes, which are rounded to the tick grid.
- **Determinism.** Every stochastic component takes an explicit seed, and equal inputs give equal results.
- **Causality.** Orders fill no earlier than the bar after the decision. Point-in-time research only sees observations whose `available_at` is at or before the decision time.
- **Loopback servers.** `app` and `live` bind to `127.0.0.1`/`localhost` and reject non-loopback `Host` headers (see [SECURITY](../SECURITY.md)).

## Dashboard payloads

`lab`, `data inspect`, the regime study and the RL experiment runner produce JSON payloads of `kind` `backtest`, `orderbook`, `dataset`, `regime` or `rl`. `viz.validate_payload` checks their schema before rendering. The app mounts the same renderer in the page through `window.VietQuantDashboard.mount(element, payload)`, so the CLI, the app and exported HTML files all show identical views.
