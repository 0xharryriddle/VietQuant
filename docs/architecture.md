# Architecture

VietQuant is a single pure-Python package. Lower layers never import higher ones, and only `vietquant.lab` knows every subsystem.

```mermaid
flowchart LR
  core[core<br/>identity · domain · jsonio] --> data[data<br/>bars · temporal · stores]
  core --> market[market<br/>book · flow · micro · profile]
  data --> backtest[backtest<br/>engine · portfolio · execution · strategy]
  data --> research[research<br/>decision · manifest]
  market --> sim[sim<br/>quote & temporal simulators]
  market --> rl[rl<br/>gymnasium envs]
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
| `data` | Market data containers and I/O: OHLCV `MarketData` and CSV (`bars`), revision-aware observations (`temporal`), quality policies, content-addressed snapshot stores and stream journals. |
| `market` | Microstructure: a price-time-priority L3 `OrderBook`, a Hawkes order-flow simulator with pluggable market makers (`flow`), and microstructure statistics (`micro`). |
| `backtest` | The event-driven bar engine: portfolio and ledger, cost and slippage models, bar execution rules, and the strategy base class with built-in strategies. |
| `analytics` | Performance, risk, significance (probabilistic and deflated Sharpe) and factor statistics as pure functions. |
| `research` / `sim` | Point-in-time decision research, purged walk-forward folds, and quote-tape and temporal simulators. These back the research CLI. |
| `rl` | Gymnasium environments for market making and quote tapes (`[rl]` extra), and a tabular-Q baseline. |
| `plugins` | Registries that merge built-ins, in-process registrations and entry points. |
| `lab` | Strict config parsing and orchestration: data → strategy → engine → analytics → dashboard payload, and book spec → simulation → frames. |
| `viz` | Self-contained HTML dashboards. CSS, JS and the payload are inlined, there are no network requests, and the book is rendered with Canvas 2D and WebGL. |
| `app`, `live` | Loopback-only HTTP servers: the interactive app and a live order-book stream (server-sent events). |
| `tools` | Allow-listed JSON request/response methods for scripts and AI agents (`vietquant tool`, `vietquant tool-session`). |
| `cli` | The `vietquant` command. |

## Invariants

- **Stdlib-only runtime.** NumPy and Gymnasium are needed only by `vietquant.rl` and are imported lazily.
- **Light import.** `import vietquant` loads only `vietquant/__init__.py`. Public names resolve on first access.
- **Exact money.** Backtest prices, quantities, cash and fees, and order-book prices and sizes, are `Decimal`. Floats are used in analytics and in the stochastic models of the order-flow simulator, including maker quotes, which are rounded to the tick grid.
- **Determinism.** Every stochastic component takes an explicit seed, and equal inputs give equal results.
- **Causality.** Orders fill no earlier than the bar after the decision. Point-in-time research only sees observations whose `available_at` is at or before the decision time.
- **Loopback servers.** `app` and `live` bind to `127.0.0.1`/`localhost` and reject non-loopback `Host` headers (see [SECURITY](../SECURITY.md)).

## Dashboard payloads

`lab` produces JSON payloads of `kind` `backtest` or `orderbook`. `viz.validate_payload` checks their schema before rendering. The app mounts the same renderer in the page through `window.VietQuantDashboard.mount(element, payload)`, so the CLI, the app and exported HTML files all show identical views.
