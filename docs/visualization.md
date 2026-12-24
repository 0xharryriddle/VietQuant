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

**Dataset** dashboards (`vietquant data inspect FILE --html`, `vq.dataset_payload(report, data, title=...)`, or **Data → Inspect** in the app, where **Trading calendar for Inspect** dates daily bars on a venue's calendar like `--market`) show the quality score, coverage by symbol and month, issues by kind, prices with issue markers, the return distribution and correlations.

**Regime** dashboards (`vietquant regime study CONFIG --html`, or **Regimes** in the app) show prices with causal regime bands, HMM state probabilities and transitions, ACF of returns and of |returns|, indicator correlations, spell durations and whipsaw, per-regime performance, the four uses of a regime (filter, sizing, adaptation, allocation), R-multiples by indicator bin, MAE/MFE, data snooping, the threshold curve, walk-forward folds, the random-filter benchmark, the holdout, and a look-ahead comparison marked "Look-ahead". See the [regimes guide](regimes.md).

**RL** dashboards (`vietquant rl run CONFIG --html`, or **RL** in the app) show the environment's observation and action spaces, the learning curve with periodic validation, mean test return per policy with confidence intervals, per-episode test returns, one test episode replayed for the agent and every baseline, the action distribution, and the paired comparison table. See the [RL guide](rl.md).

Every dashboard is a single HTML file with its data embedded, so you can share one as an attachment.

Dashboards show time in UTC. When every stamp of a chart falls at one time of day, as daily bars stamped at the 15:00 ICT close do, tooltips and the cursor label show the date only. Other times carry "UTC" in the tooltip and the cursor label, and the first clock label of the time axis says "UTC" for the rest. The date shown is the UTC date of the stamp, so a feed that stamps days at local midnight east of UTC reads one day early.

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
min_variance        vol  13.9%  sharpe  0.76  weights [0.0, 0.3, 0.05, 0.66]
risk_parity         vol  14.9%  sharpe  1.02  weights [0.21, 0.25, 0.22, 0.31]
hrp                 vol  14.6%  sharpe  0.99  weights [0.18, 0.26, 0.18, 0.37]
max_sharpe          vol  18.0%  sharpe  1.27  weights [0.68, 0.32, 0.0, 0.0]
['Tech', 'Retail', 'Banks', 'Steel']
```

![Portfolio dashboard](assets/gallery/viz-portfolio.webp)

The dashboard shows:

- the efficient frontier (from the minimum-variance return up to the highest expected return the constraints allow) with every optimiser's portfolio and every asset marked;
- a correlation heatmap in hierarchical-clustering order, the one hierarchical risk parity uses (single linkage on `sqrt((1 - rho) / 2)`);
- weights and risk contributions per optimiser, with the equal-risk level marked;
- with `factors=...`, the share of model variance from each factor and from specific risk per portfolio, plus the factor exposures (time-series OLS betas) per asset;
- a table of expected return, volatility, Sharpe ratio and effective number of positions.

Options: `optimizers` (default `equal_weight`, `inverse_volatility`, `min_variance`, `risk_parity`, `hrp`, `max_sharpe`), `options` per optimiser (for example `{"mean_variance": {"risk_aversion": 3.0}}`), `constraints` (a `vietquant.portfolio.Constraints`), `covariance` (default `ledoit_wolf`), `mu` (per-period expected returns, default the sample means), `periods_per_year` and an annual `risk_free`. Volatility and returns are annualised; `frontier_points` is the number of points on the frontier. Their return targets are evenly spaced up to the highest return the constraints allow, and each point is the least volatile portfolio with at least its target return, so under a cardinality limit returns can be unevenly spaced or repeat. When the highest return is below the best single asset, a warning says so; a point that cannot be solved is left out and reported too.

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
mode backtest · 1,500 events · 114 orders · 4 fills · USD
daily loss limit 1500 breached (pnl -2484.020000)
110 rejected orders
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

Every payload has `kind`, `title`, `metrics` (`key`, `label`, `value`, `format`) and optional `subtitle`, `warnings`, `generated_at` and `data_provenance`, like the other kinds. Kind-specific fields:

| Kind | Fields |
|---|---|
| `portfolio` | `assets` (`name`, `volatility`, `expected_return`), `portfolios` (`name`, `weights`, `risk_contributions`, `volatility`, `expected_return`, `sharpe`, `effective_n`, `converged`), `frontier` (`volatility`, `return`), `correlation` (`assets`, `matrix`, `order`), `factor` or `null`, `periods_per_year`, `risk_free`, `covariance` |
| `runtime` | `run`, `instruments`, `equity` (`t`, `value`), `orders` and `fills` (parallel columns), `order_states`, `order_events`, `prices` (`source`, `series`), `positions`, `events` (`kill`, `reject` or `log`), `latency` or `null` |
| `markets` | `market`, `calendar` (`year`, `weekmask`, `source`, `exceptions`), `sessions` (`regular`, `special`), `prices` (`reference`, `steps`, `band`, `ladder`) |
| `orderbook` | the existing fields, plus optional `stylised` |
| `optimization` | `objective`, `sampler`, `param_kinds`, `trials` (columns `trial`, `budget`, `score`, `cached`, `params`, `metrics`) or `null`, `best`, `importance`, `marginal`, `study` or `null`, `walk_forward` (`stitched`, `folds`, `param_kinds`, `stability`, `selection_percentile`, `oos_metrics`) or `null` |
| `factor` | `factor`, `horizons`, `quantiles`, `ic` (`t`, `horizon`, `ic`), `summary`, `quantile_returns`, `cumulative` or `null`, `turnover`, `ic_monthly`, and when present `rank_autocorr`, `ic_by_group`, `factor_returns`, `spread_ci`, `factor_alpha_beta` |
| `hft` | `run` (`symbol`, `tick_size`, `lot_size`, `multiplier`, `currency`, `events`, `start_ms`, `end_ms`), `equity` (`t`, `value`, `position`, `mid`), `fills`, `orders` (status, size, entry latency, queue ahead, wait), `stats` |
| `event_study` | `model`, `window`, `groups` (`name`, `offset`, `avg_ar`, `ar_t_stat`, `car`, `se`, `t_stat`, `p_value`, `ci_low`, `ci_high`, `n`), `events` (`symbol`, `t`, `group`, `car`), `skipped` |
| `portfolio_opt` | `assets`, `allocations` (`name`, `method`, `weights`, `risk_contributions`, `volatility`, `expected_return`, `effective_n`, `converged`, `notes`), `frontiers` (`measure`, `label`, `annualised`, `risk`, `return`, `points`), `tree` (`order`, `merges`, `clusters`, `clusters_from`), `correlation`, `volatility`, `periods_per_year`, `covariance` |

Times are epoch milliseconds (UTC), session times are minutes from local midnight, and prices that come from exact decimals (`markets`) stay strings.

### Data provenance

Backtest results identify the annualisation clock and the sweep winner's DSR separately from
the displayed strategy. With no benchmark symbol, the comparison buys equal capital slices
at each symbol's first close with no costs. Core dashboard number formats follow the selected
language. Use Tab to reach sortable headers or row actions, and Enter or Space to activate
them; replay shortcuts leave focused controls alone.

`data_provenance` says where a payload's data came from: `{"source", "seed", "name"}`, where `source` is `synthetic`, `csv`, `parquet`, `sql` or `plugin`, `seed` is the generator seed of synthetic data and `name` is a file's base name or a plugin's name. `vietquant.viz.provenance.attach_data_provenance(payload, data)` fills it from the run's `data` block (the lab form or the tick-level form) and returns the payload:

```python
from vietquant.viz.provenance import attach_data_provenance

payload = {"kind": "backtest", "title": "t", "metrics": [], "warnings": []}
attach_data_provenance(payload, {"synthetic": {"symbols": ["AAA"], "periods": 300, "seed": 11}})
print(payload["data_provenance"])
print(payload["warnings"][0])
```

```text
{'source': 'synthetic', 'seed': 11}
Synthetic data, seed 11: generated by a random model, not recorded from a market. Symbol names are labels only.
```

Synthetic data also puts that sentence first in `warnings`, so the dashboard's note, the tearsheet and the JSON download all carry it. The provenance line shows `synthetic data, seed 11` (or `csv:bars.csv`) in place of the bare `synthetic` label. Only what the data block states is recorded: a seed is never filled in from a default, a path keeps its base name only and SQL keeps no query text. A payload that already has the field keeps it, and a payload without it, such as a report written by an older version, is shown without a source or seed. The app, `vietquant lab demo` and the app's HTML exports fill it in.

`render_dashboard(payload, lang="vi")` writes a page that translates its labels and notes into Vietnamese when it opens, as the app does; the default `"en"` keeps them English. The tearsheet is English only.

## Research dashboards

Five more builders in `vietquant.viz` cover the research outputs. They follow the rules of the other kinds: each payload opens with a one-sentence run statement and a provenance line, carries at most four headline figures, and goes through `write_dashboard`, `render_dashboard`, `show` and `validate_payload`. None of them imports its engine until it is called, so `import vietquant.viz` stays light. The examples below write into the current directory.

### Parameter search

`optimization_payload(result=None, *, walk_forward=None, study=None, title=..., subtitle=None)` takes the result of [`optimize`](optimization.md), the result of `walk_forward_optimize`, or both, and optionally the `Study` (or its `StudyReport`) that recorded the trials. At least one of the two results is required.

```python
import random
import tempfile
from pathlib import Path

from vietquant.research.optimize import optimize, walk_forward_optimize
from vietquant.research.search import Categorical, Int, Space
from vietquant.research.splitter import Splitter
from vietquant.research.study import Study
from vietquant.viz import optimization_payload, write_dashboard

bars = 900
worlds = {}
for k in range(6):  # one return series per value of ``a``; only a = 4 has a drift
    rng = random.Random(k)
    worlds[k] = [rng.gauss(0.003 if k == 4 else 0.0, 0.01) for _ in range(bars)]

def strategy(params, window=None):
    lo, hi = window or (0, bars)
    return {"returns": worlds[params["a"]][lo + 1 : hi]}

space = Space({"a": Int(0, 5), "b": Categorical(["x", "y"])})
study = Study.open("demo", path=Path(tempfile.mkdtemp()) / "study.db")
result = optimize(strategy, space, n_trials=30, seed=3, study=study)
stamps = [1_600_000_000 * 10**9 + i * 86_400 * 10**9 for i in range(bars)]
walk = walk_forward_optimize(
    strategy, space, Splitter.rolling(300, 100), timestamps=stamps, n_trials=10, seed=1
)

payload = optimization_payload(result, walk_forward=walk, study=study)
write_dashboard(payload, "search.html")
print(payload["best"]["params"], [(e["param"], round(e["importance"], 2)) for e in payload["importance"]])
print(round(payload["study"]["deflated_sharpe"], 3), payload["study"]["verdict"])
```

```text
{'a': 4, 'b': 'y'} [('a', 1.0), ('b', 0.2)]
0.989 significant
```

![Objective by trial](assets/gallery/optimization-objective.webp)

The dashboard shows:

- the objective against the trial number with the best-so-far line, the best configuration and the full trials table;
- parameter importance, the mean score per parameter value, a two-parameter slice with its own pickers, and parallel coordinates;
- the deflated Sharpe ratio, the probability of backtest overfitting, the numerical verdict of the study and its eligibility (`blocked`, `limited` or `eligible_within_record`, with the reasons), next to the winner;
- for a walk-forward result: the stitched out-of-sample equity, the selection percentile of the chosen set in every fold, the chosen parameters per fold, their stability and a table of the folds.

![Parallel coordinates](assets/gallery/optimization-parallel-coordinates.webp)

![Walk-forward equity](assets/gallery/optimization-walk-forward.webp)

The verdict is a numerical label (`significant` needs a deflated Sharpe of at least 0.95); the eligibility says how far it may be relied on, and the dashboard never states one without the other. A study report written before eligibility labels existed reads as `limited`, with a reason that says so.

Importance is the share of the score variance that one parameter's bins explain on the trials at the highest budget (one bin per distinct value up to six values, otherwise five equal-count bins). The mean-score plot averages over the other parameters as the sampler drew them. Both describe main effects only; two parameters that matter together can both look unimportant. The study counts only the trials recorded in it, so the deflation is a floor. The selection percentile is the winner's mid-rank among the candidates of its fold on test data: about 0.5 means the choice carried no information.

### Factor study

`factor_payload(report, *, table=None, title=None, subtitle=None, tz=UTC)` takes the `FactorReport` of [`factor_report`](features.md). Pass `extended=True` and `groups=...` to `factor_report` for the monthly IC, rank autocorrelation, group IC, spread interval and factor-portfolio tables. Pass the panel `table` it was computed from to add cumulative quantile returns.

```python
import random
from datetime import UTC, datetime, timedelta

from vietquant.features import factor_report
from vietquant.tables import Table
from vietquant.viz import factor_payload, write_dashboard

rng = random.Random(3)
dates = [datetime(2023, 1, 2, tzinfo=UTC) + timedelta(days=i) for i in range(150)]
cols = {"symbol": [], "ts": [], "momentum": [], "fwd_ret_1": [], "fwd_ret_5": []}
level = {s: rng.gauss(0, 1) for s in range(20)}
for ts in dates:
    for s in range(20):
        level[s] = 0.9 * level[s] + 0.44 * rng.gauss(0, 1)  # a persistent signal
        cols["symbol"].append(f"S{s:02d}")
        cols["ts"].append(ts)
        cols["momentum"].append(level[s])
        cols["fwd_ret_1"].append(0.0015 * level[s] + rng.gauss(0, 0.015))
        cols["fwd_ret_5"].append(0.004 * level[s] + rng.gauss(0, 0.033))
panel = Table(cols)

groups = {f"S{s:02d}": ("Banks", "Retail", "Steel", "Tech")[s % 4] for s in range(20)}
report = factor_report(panel, "momentum", horizons=(1, 5), groups=groups, extended=True)
payload = factor_payload(report, table=panel)
write_dashboard(payload, "factor.html")
print(payload["horizons"], len(payload["cumulative"]), sorted(set(payload["ic_by_group"]["group"])))
```

```text
[1, 5] 2 ['Banks', 'Retail', 'Steel', 'Tech']
```

![Cumulative return by quantile](assets/gallery/factor-cumulative-quantiles.webp)

The dashboard shows mean return and cumulative return per quantile, the rank IC by date with a rolling mean, its distribution, a month-by-year heatmap and the IC by horizon with a 95% interval, turnover per quantile and over time, rank autocorrelation, the IC by group, and tables for the IC summary, the top-minus-bottom spread, the alpha and beta of the factor portfolio and its mean return. A horizon picker keeps the panels in step.

![Rank IC by date](assets/gallery/factor-ic-series.webp)

Cumulative quantile returns compound the mean return of each quantile on every `h`-th date for horizon `h`, so overlapping `h`-period returns are not counted twice. The monthly IC is rebuilt from the IC series when the report has no `ic_monthly`. Quantile and IC figures use no costs, no capacity limits and no price-band constraints.

### High-frequency backtest

`hft_payload(result, asset, *, title=..., subtitle=None, currency="")` takes the `HftResult` of a [`HftBacktest`](hft.md) and its `HftAsset`, which converts ticks to prices and lots to shares. The backtest must have a `record_interval_ns`, because equity, position and the mid price come from the recorded samples.

```python
from decimal import Decimal

from vietquant.hft import ConstantLatency, HftAsset, HftBacktest, RiskAverseQueue, depth_event, trade_event
from vietquant.viz import hft_payload, write_dashboard

asset = HftAsset("VN30F", tick_size=Decimal("0.5"), lot_size=Decimal(100))
ms = 1_000_000
tape = [
    depth_event(0, 0, 1, 100, 1),
    depth_event(0, 0, -1, 102, 1),
    trade_event(400 * ms, 400 * ms, -1, 99, 1),  # trades through a bid at 100
    depth_event(2_000 * ms, 2_000 * ms, 1, 110, 1),
    depth_event(2_000 * ms, 2_000 * ms, -1, 102, 0),
    depth_event(2_000 * ms, 2_000 * ms, -1, 112, 1),
    depth_event(3_000 * ms, 3_000 * ms, 1, 110, 1),
]
bt = HftBacktest(
    tape, asset, latency=ConstantLatency(entry_ns=300_000, response_ns=200_000),
    queue=RiskAverseQueue(), initial_cash=1000, record_interval_ns=1_000 * ms,
)
bt.elapse(1 * ms)
bt.submit_buy_ticks(1, 100, 2)
while bt.elapse(1_000 * ms):
    pass
payload = hft_payload(bt.finish(), asset, currency="VND")
write_dashboard(payload, "hft.html")
print(payload["fills"]["price"], payload["fills"]["qty"], payload["orders"]["entry_latency_us"])
```

```text
[50.0] [200.0] [300.0]
```

![Fills on price](assets/gallery/hft-fills-on-price.webp)

The dashboard shows equity, position and fills on the mid price on one shared time axis, orders by final state, the fill ratio over time (orders with a fill, and share of ordered size), histograms of entry latency, queue ahead on arrival and the wait from resting to the first fill, the run statistics, and the fills table. The image is the fills panel of a 240-second market-making run on the synthetic order flow of the HFT config runner.

![Wait from resting to first fill](assets/gallery/hft-queue-wait.webp)

Fills, queue position and latency follow the models you chose; your own orders do not move the replayed book. The page marks the run as simulated.

### Event study

`event_study_payload(result, *, model=None, title=..., subtitle=None)` takes the `EventStudyResult` of [`event_study`](analytics.md). `model` names the expected-return model for the provenance line, because the result does not store it.

```python
import random

from vietquant.research.event_study import event_study
from vietquant.tables import Table
from vietquant.viz import event_study_payload, write_dashboard

stamps = [1_600_000_000 * 10**9 + i * 86_400 * 10**9 for i in range(120)]
rng = random.Random(8)
bench_ret = [0.0] + [rng.gauss(0.0004, 0.008) for _ in range(119)]
bench = [100.0]
for r in bench_ret[1:]:
    bench.append(bench[-1] * (1 + r))
prices, symbols, times = {}, [], []
for s in range(8):
    bar = 40 + 7 * s  # each stock jumps 2% on its event bar
    close = [50.0]
    for t in range(1, 120):
        close.append(close[-1] * (1 + bench_ret[t] + (0.02 if t == bar else 0.0)))
    prices[f"S{s}"] = (stamps, close)
    symbols.append(f"S{s}")
    times.append(stamps[bar])
events = Table({"symbol": symbols, "ts": times})

result = event_study(events, prices, benchmark=(stamps, bench), model="market_adjusted", window=(-3, 6), n_boot=100, seed=1)
payload = event_study_payload(result, model="market_adjusted")
write_dashboard(payload, "event-study.html")
group = payload["groups"][0]
print(group["offset"][3], round(group["car"][3], 4), round(group["car"][-1], 4))
```

```text
0 0.02 0.02
```

![Cumulative abnormal return](assets/gallery/event-study-car.webp)

The dashboard shows the mean CAR by bar from the event with its bootstrap interval (one line per group when you pass `by_quantile` to `event_study`), the average abnormal return by bar, the distribution of event-level CARs, the CAR at the last bar, a table by bar and group, the events and the events that were skipped with their reasons. The image splits the events into three groups by a column value.

Standard errors and t-statistics are cross-sectional, so events that cluster on one date overstate the evidence. HOSE and HNX price limits truncate the reaction on day 0.

### Portfolio optimisation

`portfolio_opt_payload(returns, allocations=None, *, covariance="ledoit_wolf", mu=None, frontier_measures=("variance", "cvar"), frontier_points=15, linkage_method="ward", constraints=None, periods_per_year=252, title=..., subtitle=None)` takes the same returns as `portfolio_payload` and a mapping of display names to `Allocation` objects (or a list of them). With `allocations=None` it runs `equal_weight`, `inverse_volatility`, `min_variance`, `risk_parity`, `hrp`, `herc` and `nco`.

```python
import random

from vietquant.portfolio.covariance import as_returns
from vietquant.portfolio.hierarchical import herc
from vietquant.viz import portfolio_opt_payload, write_dashboard

rng = random.Random(11)
f1 = [rng.gauss(0.0004, 0.01) for _ in range(400)]
f2 = [rng.gauss(0.0003, 0.01) for _ in range(400)]
returns = {}
for name, factor in (("A1", f1), ("A2", f1), ("A3", f1), ("B1", f2), ("B2", f2), ("B3", f2)):
    returns[name] = [x + rng.gauss(0.0, 0.004) for x in factor]

names, rows = as_returns(returns)
allocations = {"herc, 2 clusters": herc(rows, names=names, n_clusters=2)}
payload = portfolio_opt_payload(returns, allocations, frontier_measures=("variance", "cvar"))
write_dashboard(payload, "portfolio-opt.html")
print(payload["tree"]["clusters"], [f["measure"] for f in payload["frontiers"]])
```

```text
[0, 0, 0, 1, 1, 1] ['variance', 'cvar']
```

![Efficient frontier](assets/gallery/portfolio-opt-frontier.webp)

The dashboard shows weights and Euler risk contributions per allocation, an efficient frontier per risk measure (`variance`, `cvar`, `mad` or `semi_variance`) with the allocations marked, the asset dendrogram (coloured by the cluster cut of the HERC or NCO allocation when there is one), the correlation matrix in leaf order, the assets with their cluster and volatility, and tables of the allocations and their weights.

![Asset tree](assets/gallery/portfolio-opt-tree.webp)

The volatility frontier is annualised. Frontiers of the other measures use the historical scenarios of the same sample and are per-period figures; `semi_variance` uses a cutting-plane solver and is slow on long samples. The tree always uses correlation distance with `linkage_method`; if a HERC allocation was built with another distance, the colours may not match its own tree. Allocations are fitted in sample, are not forecasts, and the page says so.

## Notebooks

In Jupyter, VS Code and Colab, the last expression of a cell renders the full dashboard when it is one of these:

- a `BacktestRun`, returned by `vq.run_backtest_config`;
- a `BookRun`, returned by `vq.simulate_book(config)`;
- `vq.show(payload)`, which accepts any dashboard payload, including `node_payload(result)` and `market_payload("vn.hose", 2026)`.

The dashboard runs inside a sandboxed `<iframe srcdoc>`, so the notebook does not need to be trusted.

## SVG charts

```python
import json

import vietquant as vq
from vietquant.viz import svg

run = vq.run_backtest_config(json.load(open("examples/lab/backtest_momentum.json")))
eq = run.tables()["equity"]
chart = svg.line_chart({"equity": eq["equity"]}, eq["ts"], title="Equity", y_format="{:,.0f}")
chart.save("equity.svg")       # notebooks show it automatically
```

`line_chart`, `area_chart`, `bar_chart`, `histogram`, `heatmap` and `scatter` take plain sequences and return an `SvgChart`. They accept `theme="light"` (the default) or `"dark"`. Output is deterministic, so a regenerated report diffs cleanly.

Screen readers read every chart by a name. The name is `label=` when you pass it, otherwise the title. A chart with neither gets a name built from its kind and data, such as "Line chart of equity over time" or "Histogram of returns, 250 in 20 bins". The generated name is always English. Pass `decorative=True` for a chart that only repeats nearby text: it is then hidden from screen readers.

### PNG output

Every SVG chart also renders to PNG, without extra dependencies. PNG is what an AI agent with vision reads, and what an image viewer or a chat window shows.

```python
png_bytes = chart.png()  # scale=2.0 by default: sharp tick labels for vision models
chart.save("equity.png")  # the suffix picks the format; any other suffix writes SVG

from vietquant.viz.raster import svg_to_png

svg_to_png(chart.svg, scale=1.0, background=None)
```

`svg_to_png` renders the SVG subset these charts emit. That subset covers rectangles, lines, polylines, polygons, circles, text with anchors and rotation, rectangular clip paths, dash arrays, opacity and transforms. Lines and fills are anti-aliased, and the output is byte-identical for equal input. Output is capped at 16 megapixels; a larger image raises `ValueError`. Text uses the X11 "misc-fixed" bitmap fonts, which are public domain and embedded in the package. They cover ASCII, Latin-1, Latin Extended-A, Vietnamese and common symbols. A 900x480 line chart with 3,000 points takes about 0.1 s at scale 1 and 0.3 s at scale 2.

[Agents](mcp.md#charts-and-images) get the same charts as MCP image content. `vietquant chart` draws them from the command line, and `vietquant tool` draws them with `chart.render`.
