# Hedge fund simulation

`vietquant.fund` runs a hedge fund end to end on **global markets**: US equities and ETFs, CME futures, G10 foreign exchange and crypto perpetuals, with Vietnam as one supported market among them. From one JSON spec it builds a synthetic universe, backtests a set of strategy pods, runs them on a multi-manager platform (allocation, drawdown ladder, volatility target, manager payouts), keeps the books of a fund with investors, fees and gates, and reports risk and return quality.

**Everything is a simulation.** The built-in universe is a seeded generator, not market data; the strategies are textbook rules; the fund terms are parameters. A result says whether the machinery behaves as documented, not what a real fund would earn. Nothing here is investment advice.

The standard-library-only runtime applies: `vietquant.fund` imports no third-party package, and `import vietquant.fund` is light (names resolve lazily on first access).

## Why global first

Vietnam's market is largely driven by policy, retail flows and daily price limits, and its instruments are hard to model quantitatively: short selling cash equities is practically unavailable and there are no listed index options. The fund layer therefore starts from liquid, deep markets where the research literature on trend, carry, value and factor premia was written, and treats Vietnam (VN30F, HOSE equities) as one more member of the universe (`vietquant.fund.universe.vietnam_member`). A VND instrument needs a VND account, because the engine has one account currency (see [global markets](global-markets.md#fx-translation)).

## The layers

| Layer | Modules | What it does | Page |
|---|---|---|---|
| Markets | `universe`, `data` | CME, FX, perp and ETF catalogue; FX translation, calendars, continuous futures, a synthetic global universe, a Kenneth French parser | [Global markets](global-markets.md) |
| Strategies | `signals`, `strategies`, `factors`, `relative_value` | Time-series momentum, trend, carry, value, risk parity, cross-sectional factors, variance swaps, merger arbitrage, crypto basis | [Systematic strategies](systematic-strategies.md) |
| Platform | `platform` | Pods, allocation, drawdown ladder, volatility target, payouts, netting, factor monitor | [Fund platform](fund-platform.md) |
| Accounting | `terms`, `accounting`, `equalization`, `administrator` | Gates, lock-ups, fees, equalisation, the `Decimal` administrator and its invariants | [Fund accounting](fund-accounting.md) |
| Analytics and risk | `performance`, `attribution`, `risk`, `sizing` | Smoothing-adjusted Sharpe, HAC alpha, style and Brinson attribution, VaR, stress, liquidity, limits, Kelly | [Fund risk](fund-risk.md) |
| Orchestration | `runner`, `report` | One JSON spec to a `FundSimulation`; a `FundReport` in Markdown, HTML and JSON | this page |

[Tutorial 30](tutorials/30-global-hedge-fund.md) walks through one fund from universe to report.

## Quick start: Python

`demo_spec()` returns the example fund of [`examples/fund/global_multistrat.json`](../examples/fund/global_multistrat.json): four pods on twelve synthetic symbols, a Millennium-style ladder, 2 % management and 20 % performance fees with a high-water mark, three investors and one gated redemption.

```python
from vietquant.fund.runner import demo_spec, run_fund

sim = run_fund(demo_spec())
print(sim.title, "| seed", sim.seed)
print(len(sim.dates), "valuation dates,", sim.dates[0], "to", sim.dates[-1])
print("pods:", [p.name for p in sim.pods])
net = sim.analytics["net"]
print(f"net return {net['total_return']:+.2%}, volatility {net['volatility']:.2%}, max drawdown {net['max_drawdown']:.2%}")
print("fees by kind:", {k: f"{v:,.0f}" for k, v in sim.admin.fees_by_kind().items()})
print("accounting invariants hold:", max(sim.admin.invariants().values()) < 1e-12)
```

```text
Global multi-strategy fund (simulation) | seed 7
715 valuation dates, 2022-01-03 to 2024-09-27
pods: ['tsmom_futures', 'carry_fx_futures', 'trend_following', 'crypto_risk_parity']
net return -16.95%, volatility 5.09%, max drawdown -18.77%
fees by kind: {'management': '75,818,480', 'expenses': '3,369,863', 'performance_accrual': '0'}
accounting invariants hold: True
```

`run_fund` is deterministic per seed: the universe and every pod are seeded and nothing reads the clock. `sim.report()` returns a `FundReport`:

```python
report = sim.report()
print(sorted(report.to_dict()))
print([line[3:] for line in report.to_markdown().splitlines() if line.startswith("## ")])
```

```text
['disclaimer', 'fees', 'invariants', 'investors', 'meta', 'monthly', 'nav', 'nav_path', 'performance', 'pods', 'research', 'risk', 'title', 'transactions', 'warnings']
['Letter to investors', 'NAV path', 'Monthly net returns', 'Fees', 'Investors', 'Dealing', 'Pods', 'Risk report', 'Return quality', 'Research integrity', 'Reproducibility and checks']
```

## Quick start: CLI

```console
$ vietquant fund demo --markdown /tmp/vq-fund-demo.md && head -n 14 /tmp/vq-fund-demo.md
```

```text
wrote /tmp/vq-fund-demo.md
# Global multi-strategy fund (simulation)

> SIMULATION. Every number in this report comes from a simulation on synthetic (or user-supplied) data with simplified fills, costs and fund terms. Simulated results do not predict future results and are not investment advice, an offer or a solicitation.

**Warnings**

- tsmom_futures, carry_fx_futures, trend_following, crypto_risk_parity: book no collateral interest, but analysis.risk_free 0.03 is deducted in Sharpe and alpha, so their excess return is understated; the hypothetical interest in each pod's carry scope is not added to NAV (set pods[].financing.cash_apr to book it)

## Letter to investors

From launch on 2022-06-30 to 2024-09-27 the fund returned **−16.95%** net of all fees (−7.68% a year) with annualised volatility 5.09%, a Sharpe ratio of −2.13 and a maximum drawdown of −18.77%.
 Over the same dates the benchmark (ES) returned 3.25%; the fund's beta to it was −0.09.

Net asset value at 2024-09-27: **1,671,569,840.83**; subscriptions 2,250,000,000.00, redemptions 389,776,620.02. Fees charged: management 75,818,479.90, expenses 3,369,863.01, performance 0.00.
```

The report opens with the title, the simulation disclaimer and the run's warnings (`sim.warnings`) as one list, each line naming the pods it applies to first. Read them before the letter: they name what the numbers leave out.

The Sharpe ratio of −2.13 is in excess of the demo's `analysis.risk_free` of 3 %, but no demo pod books interest on its cash (no `financing.cash_apr`): the returns are measured against 3 % a year that the pods never earn, which is what the warning says. With `risk_free` 0 the same run has a Sharpe ratio of −1.54; with `"financing": {"cash_apr": "0.03"}` on every pod it returns −4.48 % and has a Sharpe ratio of −0.80. All three are measurements of one synthetic path, not an estimate of skill, and the path is fragile. The futures have a daily bar on each CME trade date: none on a US holiday, whose sessions CME books on the next business day, and one on the short Good Friday session of 2023-04-07. With these bars every 21-bar rebalance of the three futures pods falls on another day (the first of the momentum pods on 2022-07-07 instead of 2022-06-30). The drawdown ladder then halves the momentum pod in August 2022 and closes the carry pod in September 2022, before the +54 % that pod's strategy made afterwards. The net return falls from +1.04 %, with a bar on every day the futures traded, to −16.95 %.

`vietquant fund run SPEC` reads a spec file, `vietquant fund demo` runs the built-in one; both take `--seed N` to override the seed and one or more of `--json OUT`, `--html OUT` and `--markdown OUT`. Without an output flag the Markdown report goes to stdout. A bad spec exits with code 2 and a message that names the offending field (see [CLI](cli.md#vietquant-fund)).

```console
$ vietquant fund run examples/fund/global_multistrat.json --html /tmp/vq-fund.html --json /tmp/vq-fund.json
```

```text
wrote /tmp/vq-fund.json
wrote /tmp/vq-fund.html
```

## Quick start: MCP

The `fund` toolset of the [MCP server](mcp.md#fund-simulation) exposes one tool, `fund_run`. It takes the same spec, runs it as counted trials of the session study (one trial per pod) and returns the report as structured JSON plus the Markdown report as an embedded resource. It is bounded: at most 8 pods, 2,000 calendar days of history and 50 investors, and a spec may not read files, a study or the macro store.

```python
import json
import tempfile
from pathlib import Path

from vietquant.mcp.server import McpServer
from vietquant.mcp.tools import ResearchSession
from vietquant.research.study import Study

study = Study.open("fund-docs", path=Path(tempfile.mkdtemp()) / "study.db")
server = McpServer(ResearchSession(study))
spec = demo_spec()
spec["universe"]["synthetic_global"]["periods"] = 400
spec["fund"]["investors"] = [
    {"name": "Alpha Pension", "orders": [{"date": "2022-03-31", "kind": "subscribe", "amount": 10_000_000}]}
]
message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
           "params": {"name": "fund_run", "arguments": {"spec": spec}}}
reply = server.handle_line(json.dumps(message).encode())
result = reply["result"]
payload = result["structuredContent"]
print("isError:", result["isError"], "| content items:", [c["type"] for c in result["content"]])
print("trials recorded:", payload["evidence"]["n_trials"], "| seed:", payload["evidence"]["seed"])
print("nav keys:", sorted(payload["nav"])[:6])
```

```text
isError: False | content items: ['text', 'resource']
trials recorded: 4 | seed: 7
nav keys: ['accrued_performance_fee', 'assets', 'capital_total', 'carried_redemptions', 'initial_price', 'launch']
```

## The fund spec

A spec is strict JSON: unknown keys, wrong types and out-of-range values raise `FundConfigError` (a `ValueError`) with the path of the first offending field, for example `pods[1].strategy.name must be one of [...]`. `parse_fund_spec(spec)` validates without running.

Top level: `universe`, `pods` and `fund` are required; `title`, `seed` (default 0), `platform`, `risk`, `analysis` and `study` are optional.

### `universe`

Exactly one registered source. The only built-in source is `synthetic_global`; `register_universe_source` adds others (for example one built from vendor bars you are licensed to use).

| Field | Meaning |
|---|---|
| `start` (required), `periods` (required) | First calendar day (`YYYY-MM-DD`) and number of calendar days (3 to 20,000) |
| `symbols` | Roots and symbols to generate: CME roots (`ES`, `ZN`, `6E`, ...), FX pairs, perps (`BTCUSDT`), ETFs; default `DEFAULT_SYMBOLS` |
| `etfs`, `annual_vol`, `start_prices`, `base_volume` | ETF proxies, per-symbol volatility and price overrides, base daily volume |
| `regime` | `null` to disable the stress regime, or `p_stay_calm`, `p_stay_stress`, `vol_mult`, `eq_drift_z` |

### `pods[]`

| Field | Meaning |
|---|---|
| `name`, `symbols`, `capital` (required) | Distinct pod name, symbols from the universe, capital in the account currency |
| `strategy` (required) | `{"name": ..., "params": {...}}`; a registered strategy (below) |
| `costs` | `commission_bps`, `min_commission`, `per_unit`, `sell_tax_bps` (decimal strings or numbers) |
| `max_leverage`, `risk_budget` | Engine cap on the pod's margin requirement as a multiple of its equity (default 5): ETFs, FX and other unmargined positions count their full market value, futures and perps only their initial margin, so the notional can be far larger (with the 6 % placeholder margin of equity-index futures, a cap of 5 lets a pod hold about 83 times its equity in ES); weight for the `risk_budget` allocation rule |
| `financing` | Opt-in booked carry: `cash_apr` (annual interest on the pod's positive cash, the collateral of its futures and perps), `margin_apr` (annual interest charged on negative cash, the margin loan of a pod that buys more than its cash) and `borrow_apr` (annual fee on short ETF and equity market value); rates from 0 to 1, accrued per calendar day over 365. Absent or 0: not booked, and a pod that borrows without `margin_apr` adds a run warning |

Registered fund strategies and their parameters (defaults in the guide for each):

| `name` | Parameters |
|---|---|
| `tsmom` | `lookback`, `vol_target`, `center_of_mass`, `annualisation`, `max_leverage`, `rebalance_every` |
| `trend_following` | `lookbacks`, `vol_target`, `center_of_mass`, `annualisation`, `max_leverage`, `target` (`portfolio` or `instrument`), `rebalance_every` |
| `xs_momentum_ls` | `lookback`, `skip`, `gross`, `rebalance_every`, `crash_guard` (`true` or a mapping of the dynamic-momentum options), `market_symbol` |
| `carry` | `carry` (`"universe"` takes the generator's carry panel, or a symbol mapping) or `carry_macro`, `mode` (`rank` or `sign`), `gross`, `rebalance_every` |
| `risk_parity_vol_target` | `window`, `method` (`inverse_vol` or `erc`), `target_vol`, `max_leverage`, `periods_per_year`, `rebalance_every` |
| `residual_momentum_ls` | `window`, `lookback`, `skip`, `gross`, `factor_symbols`, `rebalance_every` |
| `value_momentum_ls` | `lookback`, `skip`, `value_years`, `periods_per_year`, `weights`, `scale`, `vol_target`, `max_leverage`, `gross`, `rebalance_every` |
| `multi_factor_blend` | `signals` (from `momentum`, `residual_momentum`, `value`), `coefficients`, `lookback`, `skip`, `window`, `value_years`, `periods_per_year`, `factor_symbols`, `scale`, `vol_target`, `max_leverage`, `gross`, `rebalance_every` |

Any other registered strategy name also works, including your own plugins. See [systematic strategies](systematic-strategies.md).

### `platform`

| Block | Fields |
|---|---|
| `allocation` | `kind` (`fixed`, `equal`, `inverse_vol`, `risk_budget`, `performance`), `window`, `min_obs`, `max_weight`, `perf_floor`, `periods_per_year` |
| `ladder` | `"millennium"` (default: cut to 0.5 at a 5 % loss, terminate at 7.5 %), `null` for no ladder, or `cut_loss`, `terminate_loss`, `cut_factor`, `basis`, `peak`, `window`, `capital_base`, `reinstate_gain`, `restart_after`, `restart_multiplier` |
| `vol_target` | `target` (required), `window`, `min_obs`, `max_leverage`, `min_leverage`, `initial_leverage` |
| `costs` | `payout_rate`, `payout_period`, `payout_carry_losses`, `pass_through_bps`, `ladder_net_of_costs` |

See [fund platform](fund-platform.md).

### `fund`

`investors` is required: a list of `{"name": ..., "orders": [...]}`, where an order is `{"date", "kind": "subscribe" | "redeem", "amount"}` or `{"date", "kind": "redeem", "fraction"}`. At least one subscription is needed.

| Field | Meaning |
|---|---|
| `terms` | Fee terms: `management_rate`, `management_base` (`GAV`/`NAV`), `day_count` (`ACT/365`, `ACT/360`, `BUS/252`, `monthly`), `accrual_frequency`, `performance_rate`, `hurdle_kind` (`none`, `hard`, `soft`, `catch_up`), `hurdle_rate`, `hurdle_compounding`, `catch_up`, `crystallisation` (`monthly`, `quarterly`, `annual`), `crystallise_on_redemption`, `high_water_mark` |
| `method` | `series` (default) or an equalisation method of the administrator |
| `convention` | Equalisation convention, `trinity` (default) or `crowe` |
| `initial_price` | Price per share at launch (default 100) |
| `dealing` | `daily`, `monthly`, `quarterly` or an explicit list of dates |
| `fund_gate`, `investor_gate` | Fraction of NAV per dealing day, fraction of one holding |
| `lockup` | `hard_months`, `soft_months`, `soft_fee`, `rolling` |
| `notice_days`, `expenses`, `crystallise_at_end` | Notice period, named pass-through expenses, force a final crystallisation |

Money amounts are decimal strings or numbers and become `Decimal`. See [fund accounting](fund-accounting.md).

### `risk` and `analysis`

`risk`: `level`, `horizon`, `method` (`historical`, `parametric`, `ewma`, `fhs`), `window`, `ewma_lambda`, `participation`, `impact_y`, `stress` (your own asset-shock scenarios) and `limits[]` (`name`, `kind`, `bound`, optional `scope`, `direction`, `basis`, `horizon_days`, `warn_fraction`). `analysis`: `benchmark` (a universe symbol), `risk_free`, `periods_per_year`, `lags` (HAC lags; default Newey–West rule) and `unsmooth_order`. See [fund risk](fund-risk.md).

`study` (`name`, optional `path`, `hypothesis`) records every pod backtest as a counted trial in a [study](studies.md); `run_fund(..., study=...)` does the same from Python. Every pod trial of a run stores the same `data_fingerprint`: the hash of the whole universe the fund saw, after a sealed study's research view.

Each pod's backtest and its study trial use the same annual `analysis.risk_free` and clock
(explicit `periods_per_year`, otherwise inferred from the pod's native timestamps). A crypto
pod and a weekday pod can therefore have different clocks. In that case there is no pooled
study winner. The fund compounds pod returns onto its separate valuation timeline.

## What the run returns

`run_fund` returns a frozen `FundSimulation`: `pods` (each with its `BacktestResult`, returns on the fund timeline and summary), `platform` (a `PlatformResult`), `admin` (a `FundRun` with the NAV points, transactions, fee ledger and statements), `risk` (the final book's `RiskSnapshot`), `analytics` (a JSON-safe dict), `warnings` and the seeds and trial ids. `sim.report()` renders it.

The timeline is the set of weekdays any pod trades (all days if the pods hold only perpetuals); pods' returns are compounded onto it. The administrator starts at the first dealing date with a subscription; before that the fund has no NAV.

### Carry scope

Each `PodRun.carry` (and each pod row of the report, `pods[].carry`, plus the "Carry scope" table under Pods) lists which carry and financing flows the pod's P&L contains. Every line is a `CarryLine` with a `component`, a `status`, the `symbols` it covers and, when booked, the `amount` posted by the pod's backtest ledger.

| Component | Status | What it means |
|---|---|---|
| `perp_funding` | `booked` | Funding on perpetuals is posted by the engine from the universe's funding series (three settlements a day) |
| `futures_carry` | `in_price` | The continuous futures price earns the basis; there is no separate posting |
| `futures_roll` | `not_modelled` | Futures are continuous back-adjusted series: no roll trades, roll costs or calendar-spread risk |
| `collateral_interest` | `booked` with `financing.cash_apr`, otherwise `not_booked` | Cash and margin collateral earn nothing unless the pod sets a rate |
| `short_borrow` | `booked` with `financing.borrow_apr`, otherwise `not_booked` | Short ETF and equity positions pay no borrow fee unless the pod sets a rate |
| `margin_loan` | `booked` with `financing.margin_apr`; `not_booked` when the pod's cash went negative and no rate is set (no line if it never borrowed) | Negative cash is a loan; without a rate it costs nothing, the note gives the bars borrowed and the largest loan |
| `fx_rollover` | `not_booked` | FX spot rollover (the interest differential) is never posted; the universe's carry panel is a signal only |

Two omissions also raise a run warning, shown at the top of the report: a pod that borrowed without `margin_apr` (its return and the fund NAV leave out the loan interest; set a rate to charge it) and a pod that traded FX spot (the rollover it would earn or pay is missing). `margin_apr` has no default rate: set the rate your financing would charge, or read the borrowing pod's numbers as overstated.

A component that is not booked is never estimated into a NAV, return or Sharpe ratio. When `analysis.risk_free` is above zero and a pod does not book collateral interest, its `collateral_interest` line carries a `hypothetical` amount: the first-order interest its positive cash would have earned at that rate (calendar days over 365, no compounding, no change in sizing). It sizes the omission and nothing more. The run also adds a warning, because Sharpe ratios and alpha subtract `risk_free` from returns whose futures carry is already in excess of cash. Set `financing.cash_apr` on the pods to book the interest instead.

## Limits

- Synthetic data only in the built-in source; the generator is uncalibrated. Vendor data requires your own licence (see [global markets](global-markets.md#licensing)).
- One account currency: pods trade USD-quoted instruments. JPY, CAD and similar exposure comes through futures (`6J`, `6C`).
- FX spot pods earn no rollover and futures pods never roll (see [carry scope](#carry-scope)); collateral interest, margin-loan interest and short borrow are booked only when a pod's `financing` sets them.
- Fills follow the bar engine: orders decided at a close fill at the next open. Orders still pending at the end of the data are reported as warnings.
- The platform deals in returns per unit of pod capital. Position-level netting is a measurement (`PlatformResult.netting`), not a change to the pods' own trades.
- Fund fees, gates and equalisation follow the documented conventions; offering documents vary, so confirm each choice against the document you are modelling.
