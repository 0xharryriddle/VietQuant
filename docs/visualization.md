# Visualization

VietQuant draws charts in three ways. Each one works offline and needs no plotting library. The [visual tour](../README.md#visual-tour) shows panels from every dashboard kind.

| Output | Best for | How |
|---|---|---|
| Interactive dashboard | Exploring a run: zoom, pan, synced cursors, 3D | `vq.write_dashboard(run.payload, "x.html")`, CLI `--html`, the app, or displaying `run` in a notebook |
| Tearsheet | Printing, email, PDF | `run.tearsheet()` → standalone HTML with inline SVG and no JavaScript |
| SVG charts | Reports, notebooks, R Markdown | `vietquant.viz.svg.line_chart(...)` and friends |

## Dashboards

**Backtest** dashboards show:

- KPIs, equity against the benchmark, an underwater curve and the five worst drawdowns.
- Annual and monthly returns, rolling Sharpe, volatility, beta and correlation.
- Allocation over time, per-symbol P&L contribution, turnover and cumulative fees.
- Trade analysis (return against holding period), the return distribution with a QQ plot, and return correlations.
- A sweep heatmap when the config has a `sweep`, with a 3-D surface behind "Show 3-D view".
- Factor IC, IC decay and quantile returns when it has an `analysis.factor`.

**Order-book** dashboards show:

- A price ladder and cumulative depth, with a 3-D book behind "Show 3-D view".
- A liquidity heatmap, spread and imbalance series, and a spread histogram.
- A volume profile and a trade tape.
- The maker's inventory and P&L, split into spread capture and inventory P&L. This split is approximate at snapshot resolution.

**Dataset** dashboards (`vietquant data inspect FILE --html`, `vq.dataset_payload(report, data, title=...)`, or **Data → Inspect** in the app) show the quality score, coverage by symbol and month, issues by kind, prices with issue markers, the return distribution and correlations.

**Regime** dashboards (`vietquant regime study CONFIG --html`, or **Regimes** in the app) show prices with causal regime bands, HMM state probabilities and transitions, ACF of returns and of |returns|, indicator correlations, spell durations and whipsaw, per-regime performance, the four uses of a regime (filter, sizing, adaptation, allocation), R-multiples by indicator bin, MAE/MFE, data snooping, the threshold curve, walk-forward folds, the random-filter benchmark, the holdout, and a look-ahead comparison marked "Look-ahead". See the [regimes guide](regimes.md).

**RL** dashboards (`vietquant rl run CONFIG --html`, or **RL** in the app) show the environment's observation and action spaces, the learning curve with periodic validation, mean test return per policy with confidence intervals, per-episode test returns, one test episode replayed for the agent and every baseline, the action distribution, and the paired comparison table. See the [RL guide](rl.md).

Every dashboard is a single HTML file with its data embedded, so you can share one as an attachment.

## Portfolio, runtime, market and agent dashboards

Four builders in `vietquant.viz` turn results from other modules into dashboard payloads. Each payload goes through `write_dashboard(payload, "x.html")`, `render_dashboard(payload)` and `show(payload)` like any other, and `validate_payload` checks it against the documented schema. From the CLI, `vietquant live run|replay CONFIG --html run.html` writes the runtime dashboard (with bar closes or trade prices under the fills) and `vietquant markets vn.hose --html hose.html --year 2026 --reference 48000` writes the market dashboard; the portfolio and agent dashboards are Python calls.

### Portfolio

`portfolio_payload(returns, ...)` runs the optimisers of [`vietquant.portfolio`](portfolio.md) on periodic asset returns and plots them together. `returns` is anything `vietquant.portfolio.as_returns` accepts: a table, a mapping of columns or a row matrix.

```python
import random
from vietquant.viz import portfolio_payload, write_dashboard

rng = random.Random(7)
market = [rng.gauss(0.0004, 0.009) for _ in range(500)]
betas = {"Banks": 1.2, "Retail": 0.9, "Steel": 1.1, "Tech": 0.7}
returns = {name: [b * m + rng.gauss(0.0001, 0.007) for m in market] for name, b in betas.items()}

payload = portfolio_payload(returns, factors={"market": market})
write_dashboard(payload, "portfolio.html")
for p in payload["portfolios"]:
    print(f'{p["name"]:<19} vol {p["volatility"]:6.1%}  sharpe {p["sharpe"]:5.2f}  weights', [round(w, 2) for w in p["weights"]])
print(payload["correlation"]["assets"])
```

```text
equal_weight        vol  15.3%  sharpe  1.05  weights [0.25, 0.25, 0.25, 0.25]
inverse_volatility  vol  15.0%  sharpe  1.02  weights [0.22, 0.25, 0.22, 0.3]
min_variance        vol  13.9%  sharpe  0.77  weights [0.0, 0.3, 0.05, 0.66]
risk_parity         vol  14.9%  sharpe  1.02  weights [0.21, 0.25, 0.22, 0.31]
hrp                 vol  14.6%  sharpe  0.99  weights [0.18, 0.26, 0.18, 0.37]
max_sharpe          vol  18.0%  sharpe  1.27  weights [0.68, 0.32, 0.0, 0.0]
['Tech', 'Retail', 'Banks', 'Steel']
```

![Portfolio dashboard](assets/gallery/viz-portfolio.webp)

The dashboard shows:

- the efficient frontier (minimum-variance return up to the best single-asset return) with every optimiser's portfolio and every asset marked;
- a correlation heatmap in hierarchical-clustering order, the one hierarchical risk parity uses (single linkage on `sqrt((1 - rho) / 2)`);
- weights and risk contributions per optimiser, with the equal-risk level marked;
- with `factors=...`, the share of model variance from each factor and from specific risk per portfolio, plus the factor exposures (time-series OLS betas) per asset;
- a table of expected return, volatility, Sharpe ratio and effective number of positions.

Options: `optimizers` (default `equal_weight`, `inverse_volatility`, `min_variance`, `risk_parity`, `hrp`, `max_sharpe`), `options` per optimiser (for example `{"mean_variance": {"risk_aversion": 3.0}}`), `constraints` (a `vietquant.portfolio.Constraints`), `covariance` (default `ledoit_wolf`), `mu` (per-period expected returns, default the sample means), `periods_per_year` and an annual `risk_free`. Volatility and returns are annualised; `frontier_points` sets the frontier resolution. If a constraint makes high target returns unattainable, the frontier stops there and the dashboard says so in its warnings.

Weights are fitted in sample on the returns you pass. They are not forecasts, and the dashboard says so.

### Runtime

`node_payload(result)` plots the `NodeResult` of a backtest, paper or live [trading node](live.md). `prices` optionally maps an instrument to `(ts_ns, price)` pairs so fills are drawn on a real price path; without it the price panel connects the fill prices.

```python
import json

from vietquant.runtime.events import BarEvent
from vietquant.runtime.node import TradingNode
from vietquant.runtime.recorder import MemorySink
from vietquant.viz import node_payload, write_dashboard

config = json.load(open("examples/live/backtest_momentum_risk.json"))
config.pop("record")  # do not write a recording
config["risk"]["daily_loss_limit"] = "1500"  # tight enough to arm the kill switch

sink = MemorySink()
result = TradingNode(config, sinks=[sink]).run()
prices = {}
for event in sink.events:
    if isinstance(event, BarEvent):
        prices.setdefault(event.instrument, []).append((event.ts_event, event.close))

payload = node_payload(result, prices=prices)
write_dashboard(payload, "run.html")
print(payload["subtitle"])
print(result.kill_reason)
print(sum(e["kind"] == "reject" for e in payload["events"]), "rejected orders")
```

```text
mode backtest · 1,500 events · 108 orders · 22 fills · USD
daily loss limit 1500 breached (pnl -1718.207845)
86 rejected orders
```

![Runtime dashboard](assets/gallery/viz-runtime.webp)

The dashboard shows the equity curve with the kill switch (dashed line) and rejected orders (ticks), orders by final state, order events over time stacked by state, fills on the price with an instrument selector, positions over time, a table of risk and operational events, and the order table. Positions are rebuilt from the fills, starting flat.

A latency histogram appears only when the venue acknowledged some order after it was submitted (a nonzero `latency_ns` in simulation, or real round trips in paper and live runs). A zero-latency simulation has nothing to show, so the panel is left out rather than drawn empty. Simulation and paper runs carry the simulation warning; they are not live trading.

### Markets

`market_payload(market_id, year, reference=None)` draws one venue profile from [`vietquant.markets`](markets.md): the year's calendar with holidays and early closes, the session phases through the day, the tick ladder and the daily price band around a reference price. `reference` defaults to a typical price for the built-in venues.

```python
from vietquant.viz import market_payload, write_dashboard

payload = market_payload("vn.hose", 2026, reference="48000")
write_dashboard(payload, "hose-2026.html")
print(payload["subtitle"])
print(payload["prices"]["band"])
print([(e["date"], e["label"]) for e in payload["calendar"]["exceptions"]][:3])

us = market_payload("us.equity", 2026)
print([(e["date"], e["label"]) for e in us["calendar"]["exceptions"] if e["kind"] == "early"])
```

```text
vn.hose · VND · Asia/Ho_Chi_Minh · calendar source: official
{'pct': 0.07, 'floor': '44650', 'ceiling': '51300', 'ticks_to_ceiling': 53, 'ticks_to_floor': 67, 'tick_boundaries': ['50000']}
[('2026-01-01', 'New Year'), ('2026-01-02', 'New Year bridge day (Saturday 10 Jan is a non-trading make-up day)'), ('2026-02-16', 'Tet')]
[('2026-11-27', 'Day after Thanksgiving'), ('2026-12-24', 'Christmas Eve')]
```

![Markets dashboard](assets/gallery/viz-markets.webp)

Calendar days are closed (a full-day closure on a weekday), early (a shorter regular session), special (another schedule) or weekends. Holiday names appear where the profile knows them (HOSE's official lists and the NYSE rules); other venues mark the days without a name. For Vietnam the `calendar source` is `official` for years with an announced list and `computed` otherwise, as described in the [markets guide](markets.md). The price band is drawn with the floor and ceiling the exchange would publish for the reference, the number of ticks to each, and the places where the tick size changes inside the band.

### Agent-based markets

`agents_payload(result)` takes the result of `vietquant.market.multiagent.simulate_agents`. It is the [order-book dashboard](#dashboards) of `result.book_payload()`, with a `stylised` section added: the log returns of the mid price over `horizon_s`, the autocorrelations of returns and of absolute returns, and extra KPI tiles for kurtosis, the Hill tail index and the lag-1 autocorrelation of absolute returns.

```python
from vietquant.market.multiagent import simulate_agents
from vietquant.viz import agents_payload, write_dashboard

run = simulate_agents(1200, seed=7, snapshot_interval_ms=500, depth=8)
payload = agents_payload(run, horizon_s=1.0)
write_dashboard(payload, "agents.html")

st = payload["stylised"]
print(f'{st["n_returns"]} one-second returns, kurtosis {st["kurtosis"]:.1f}, Hill alpha {st["hill_alpha"]:.2f}')
print(f'ACF lag 1: returns {st["acf_returns"][0]:.2f}, absolute returns {st["acf_abs"][0]:.2f}')
print("fat tails:", st["fat_tails"], "| volatility clustering:", st["volatility_clustering"])
```

```text
1199 one-second returns, kurtosis 53.5, Hill alpha 1.91
ACF lag 1: returns -0.17, absolute returns 0.54
fat tails: True | volatility clustering: True
```

![Stylised facts of an agent-based market](assets/gallery/viz-agents.webp)

The image is the analytics half of the page (scrolled below the 3D book, ladder and heatmap). *Return distribution vs normal* bins the returns over mean ± 6 sd and says how many fall outside; *Autocorrelation* compares returns with absolute returns against the 95% white-noise band. Fat tails and volatility clustering are properties of this simulated population, not evidence about any real market. The optional `stylised` section also works on any order-book payload you build yourself: it needs `horizon_s`, `returns`, `acf_returns`, `acf_abs` and `white_noise_band`.

### Payload fields

Every payload has `kind`, `title`, `metrics` (`key`, `label`, `value`, `format`) and optional `subtitle`, `warnings` and `generated_at`, like the other kinds. Kind-specific fields:

| Kind | Fields |
|---|---|
| `portfolio` | `assets` (`name`, `volatility`, `expected_return`), `portfolios` (`name`, `weights`, `risk_contributions`, `volatility`, `expected_return`, `sharpe`, `effective_n`, `converged`), `frontier` (`volatility`, `return`), `correlation` (`assets`, `matrix`, `order`), `factor` or `null`, `periods_per_year`, `risk_free`, `covariance` |
| `runtime` | `run`, `instruments`, `equity` (`t`, `value`), `orders` and `fills` (parallel columns), `order_states`, `order_events`, `prices` (`source`, `series`), `positions`, `events` (`kill`, `reject` or `log`), `latency` or `null` |
| `markets` | `market`, `calendar` (`year`, `weekmask`, `source`, `exceptions`), `sessions` (`regular`, `special`), `prices` (`reference`, `steps`, `band`, `ladder`) |
| `orderbook` | the existing fields, plus optional `stylised` |

Times are epoch milliseconds (UTC), session times are minutes from local midnight, and prices that come from exact decimals (`markets`) stay strings.

## Notebooks

In Jupyter, VS Code and Colab, the last expression of a cell renders the full dashboard when it is one of these:

- a `BacktestRun`, returned by `vq.run_backtest_config`;
- a `BookRun`, returned by `vq.simulate_book(config)`;
- `vq.show(payload)`, which accepts any dashboard payload, including `node_payload(result)` and `market_payload("vn.hose", 2026)`.

The dashboard runs inside a sandboxed `<iframe srcdoc>`, so the notebook does not need to be trusted.

## SVG charts

```python
from vietquant.viz import svg

eq = run.tables()["equity"]
chart = svg.line_chart({"equity": eq["equity"]}, eq["ts"], title="Equity", y_format="{:,.0f}")
chart.save("equity.svg")       # notebooks show it automatically
```

`line_chart`, `area_chart`, `bar_chart`, `histogram`, `heatmap` and `scatter` take plain sequences and return an `SvgChart`. They accept `theme="light"` (the default) or `"dark"`. Output is deterministic, so a regenerated report diffs cleanly.
