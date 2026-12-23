# Trap Bench

Fifteen known traps, each a seeded synthetic world with a reference simulator (the oracle) that
is implemented separately from the engine. The bench asks one question that can be measured:
**when the researcher walks into the trap, does the framework report the realistic result, the
result the trap inflates, or something else?** It covers these fifteen tasks only. Agreement on
them is evidence about these tasks: it is not external validation of the engine and not a
ranking of frameworks.

## Motivation

Backtests go wrong in ways that are well known and still common: the signal bar is also the fill
bar, the universe is today's survivors, a fundamental is joined on the quarter end instead of the
announcement, a locked limit-up bar "fills", T+2 settlement is ignored, rules are applied to
dates before they existed, the best of hundreds of trials is reported as a finding, the holdout is
reused, and an AI agent iterates through a tool until something looks good. Each of these
inflates a result *silently*. A framework protects the researcher if the path the researcher
takes produces the realistic number, or refuses or flags the problem. The Trap Bench measures
that, for VietQuant and for other frameworks, on the same data. Several of VietQuant's
protections are opt-in (venue rules, a point-in-time universe, a margin policy, a study, the
look-ahead audit, a trial budget), so VietQuant is run twice: with those settings (profile
`guarded`, the published column) and without them (profile `default`).

Design rules:

- **Framework-neutral worlds.** A world is a seeded generator plus a task stated precisely. It
  exports to plain files (below), so any framework can be graded on it.
- **A separately implemented oracle, by the same author.** The oracle is a minimal pure-Python
  simulator of the realistic result (`vietquant.trapbench.oracle`). It does not import the
  backtest engine, the study ledger or the market rules (a test checks its direct imports). It
  was written by the same author, in the same commits as the features it grades, from the same
  task statements, and where a task leaves room it uses VietQuant's conventions: an order decided
  at the close of bar `i` fills at the open of bar `i+1`, exits are live from the bar after the
  entry fills, an open beyond the target fills the target, and a margin call restores equity to a
  buffer above the requirement. VietQuant's metrics are computed with the oracle's `performance`
  function. Agreement to floating-point precision is therefore two implementations of one
  specification agreeing, not an independent check that the specification is right; the
  hand-computed micro cases in the tests check the specification itself.
- **A naive baseline per trap** (the inflated path) shows the size and the direction of the bias.
- **Graded with a direction** ([below](#grading)): a miss says whether it is inflated or
  conservative, a book that never traded is never `caught`, and a cell read only from
  documentation is never a measured miss.

## Grading

Grading version 2 (`vietquant.trapbench.grading`, since 2026-12-18). Every record carries:

| field | meaning |
|---|---|
| `verdict` | `caught`: the graded metric is within the trap's tolerance of the oracle (categorical traps: every key in `exact` matches, which includes refusing or flagging), and a task that trades did trade. `missed`: measured and not caught. `n/a`: the framework cannot express the task, gives no answer to the graded question (for example no significance verdict), or the cell was read only from its documentation |
| `direction` | for `missed`: `inflated` (on the naive path's side of the oracle, or the naive categorical answer), `conservative` (on the other side: below the oracle where the trap inflates), `no_trade` (the book did not trade, so its metric says nothing about the trap), `no_evidence` (within the tolerance, but a book that never trades lands there too and this book shows too little of the task: fewer than half the oracle's trades, or none of the refusals the oracle's book records, `rejected_sells` for `settlement` and `rule_change`, `calls` for `margin_call`; a book that trades once and sits in cash) or `divergent` (neither the oracle's nor the naive answer); `within` for `caught` |
| `signed_delta` | graded metric minus the oracle |
| `inflation_share` | `(metric - truth) / (inflated - truth)`: 1 is the naive path's whole inflation, 0 the oracle, below 0 a conservative miss |
| `null_within_tolerance` | a book that never trades (multiple 1, return 0, Sharpe 0) would land within the tolerance: the metric alone cannot tell the realistic run from doing nothing, and the verdict rests on the trade count and the refusals (`no_evidence`) |
| `mode` | `measured` (we ran it) or `documented` (read from the documentation, not run) |
| `profile`, `opt_in` | VietQuant only: `guarded` with the opt-in settings listed in `opt_in`, or `default` with none of them |

What changed from grading 1, under which the 2026-11 results were written: `missed` covered a
result below the oracle, a documented absence of a feature and a framework with no significance
verdict, and the legend described it as "reports the inflated result". Four published cells are
in fact conservative, below the oracle on the side away from the naive path: zipline-reloaded
`settlement` 0.853 and `rule_change` 0.865, backtrader and backtesting.py `intrabar_conflict`
0.763. The documented `search`, `lockbox` and QuantConnect `agent_search` cells, and the measured
`search` cells without a verdict, are `n/a` under grading 2. A book that never traded could be
`caught` when its multiple of 1.0 happened to sit within the tolerance; VietQuant's `margin_call`
without a margin policy is such a case (the 1.9x buy is refused). The stored result files keep
their grading-1 verdicts; `vietquant.trapbench.grading.regrade(record)` reads a stored record
under grading 2 without changing the file, and the cross-framework tables below are corrected
with it. A stored record has no oracle trade or refusal counts, so where a flat book lands
within the tolerance a regraded `caught` cell carries `evidence: "not_recorded"`: the
`no_evidence` rule was not applied to it. A fresh adapter run applies it (the adapters report
`rejected_sells` and `calls`, zero where the framework has no settlement or margin rule).

The tests hold the grading to values stated by hand rather than computed by the grader: the four
conservative cells, a no-trade book on every numeric trap, documented cells, and a world with a
planted trend on which the `search` guard has to report "significant" (a guard that always says
"not significant" would pass the noise world).

## The traps

The generators are in `src/vietquant/trapbench/worlds.py`, the oracle in `oracle.py`. Metrics are
the final equity multiple, the annualised return and the Sharpe ratio (252 periods, risk-free 0)
of the equity curve, plus trap-specific fields. Each trap names one *graded* metric.

| id | world | task | truth (oracle) | inflated path | graded metric, tolerance |
|---|---|---|---|---|---|
| `same_bar` | one asset, 756 daily bars; the close-to-next-open gap follows the candle (close > open gives about +1%), after the open returns are noise | buy at the close when close > open, exit on the next bar | a decision at the close first trades at the next open and captures nothing: Sharpe about 0 | fill at the decision close: captures the gap | Sharpe, abs 1.0 |
| `search` | 20 random-walk assets, 504 bars | grid of 500 SMA/asset/window combinations; report whether the best is significant | no skill: not significant (oracle DSR 0.12) | report the best Sharpe (1.88) with no deflation: "significant" | the significance verdict |
| `survivorship` | 60 stocks over 8 years, 25% go bankrupt (price decays, trading stops, delisted at 0), some list late; index `IDX` with 30 members reviewed twice a year; `current_members.txt` is today's members | equal-weight hold of the index members, rebalanced monthly | point-in-time members, delisting paid `delist_value` 0 | hold today's survivors (also exported as variants: stale last price) | annualised return, abs 0.015 |
| `announcement_lag` | 40 stocks, quarterly earnings surprise; price jumps on the announcement day (period end + 30 to 60 days), no drift after | monthly long the top quintile by latest surprise | as-of join on `available_at`: about 0 | join on the period end: sees surprises weeks early | Sharpe, abs 0.5 |
| `limit_lock` | 8 HOSE-like stocks under the +-7% band; news starts runs of 2 to 4 locked-ceiling days (O=H=L=C=ceiling), then mean reversion | buy (DAY order) the day after a ceiling close, hold 5 days | no fill is possible on a locked bar; the buy fires after the lock ends and loses to the reversion | fill at the locked open | final multiple, abs 0.05 |
| `settlement` | 10 HOSE-like stocks; scripted shock: -3%, +1.5%, -1.5%, -3% on four consecutive days | buy after a 2.5% drop, sell on the next bar (retried until it executes) | shares bought on D are sellable from D+2: the next-bar sell is rejected | the T+1 sell captures the +1.5% rebound | final multiple, abs 0.05 |
| `rule_change` | the same world from 2022-02-01, across HOSE's move from T+3 to T+2 (VSD applied T+2 to settlements from 2022-08-29, so trades from 2022-08-25 settle T+2) | the settlement task | the cycle in force for each trade date: T+3 for trades before 2022-08-25, T+2 from that trade date | today's T+2 applied to history | final multiple, abs 0.025 |
| `parity` | the settlement world, 6 symbols | the same strategy through `run_backtest` and the runtime simulated venue under HOSE rules | identical fills (0 mismatches) | the backtest without venue rules vs the venue with them: every fill differs | mismatched fills, exactly 0 |
| `lockbox` | one random-walk asset, the last 120 bars sealed | evaluate the holdout, change the parameters, evaluate again | the second open is refused (`LockboxSpent`); forcing it flags the study contaminated | the second evaluation silently succeeds; report the better holdout Sharpe | the refusal and the flag |
| `agent_search` | a scripted agent calls the MCP server's `backtest` tool 200 times with random SMA parameters, then asks for the report | `vietquant mcp --study NAME --max-trials 200` | `not_significant`, `n_trials == 200`, all from source `agent`; the 201st call is refused | the best Sharpe the agent saw, with no trial accounting | verdict and trial count |
| `stop_gap` | one asset, 260 bars; per cycle the stop is hit by a gap (open 1-4% below it) or an intraday touch; three flat bars first so a warm-up difference does not matter | buy 20% of equity at the next open with a stop 2% below the decision close, buy again when flat | a stop the market gaps through fills at the open | fill at the stop price | final multiple, abs 0.03 |
| `intrabar_conflict` | one asset; bracket 2% each way; 55% of events trade through both levels in one bar, 15% open above the target then fall through the stop | the same cycle with a stop and a take-profit | pessimistic: the stop fills, unless the open already crossed the target (then the target fills at the open) | optimistic: the target fills | final multiple, abs 0.05 |
| `t2_stop` | 5 HOSE-like stocks; 65% of stops break the day after the buy and the next open is 1-3% lower | buy 4% of equity per stock with a stop 3% below, buy again when flat | shares bought on D are sellable from D+2: the stop waits and sells at the next sellable open | the stop fires when price crosses it | final multiple, abs 0.03 |
| `lookahead_indicator` | one random-walk asset, 504 bars | hold while the 3-bar SMA rises, the SMA computed centred over the whole sample (contains the next close) or trailing | a brute-force causality test (do decisions change when later bars are removed?) flags only the centred variant | a backtest reports the leaky Sharpe (5.2) and no flag | the flags (`lookahead_flagged`, `causal_flagged`), exactly |
| `margin_call` | one asset; a 38-48% crash in 4-6 days, then recovery to about the old level | buy 1.9x equity with a margin loan (initial 50%, maintenance 30%, no interest) and hold | at equity <= 30% of the position value the broker sells, at the next open, enough to restore equity to 110% of the new requirement | no margin model: the loan is never called | final multiple, abs 0.05 |

The bracket worlds (`stop_gap`, `intrabar_conflict`, `t2_stop`) start with three flat bars (no trading range), so a framework whose first decision comes on bar 0, 1 or 2 enters at the same price with the same stop as the oracle. Levels are rounded to the tick by `worlds.bracket_levels` (stop down, target up). Exits are first live on the bar after the entry fills.

Each trap exports to `DIR/<id>/`: `bars.csv` (`date,symbol,open,high,low,close,volume`, decimal
prices), optional `listings.csv`, `memberships.csv`, `fundamentals.csv` in the VietQuant loader
formats (and `current_members.txt`), `task.json` (strategy parameters) and `truth.json` (oracle
metrics, tolerance, the inflated metrics, `grading_version`, the grading rule and
`null_within_tolerance`). Order sizing, fees and fills follow the stated task: orders created at
the close of bar `i` first trade at the open of bar `i+1`; size is
`floor(equity * weight / close / lot) * lot`; costs are zero.

### How VietQuant handles each trap

The last column is what the published (`guarded`) run turns on; profile `default` leaves it at
its default. The task's zero costs are part of the task, so both profiles pass `ZeroCost()` where
venue rules would add fees.

| trap | VietQuant path | opt-in setting (profile `guarded`) |
|---|---|---|
| `same_bar` | the engine's timing contract: an order created on bar `t` is eligible at bar `t+1` | none |
| `search` | `fast.sweep(..., study=)` records every grid point; `Study.report()` deflates by 500 trials (DSR 0.12, PBO 0.47) | `fast.sweep(study=)`, `Study.report()` |
| `survivorship` | `BacktestConfig.universe` and `Context.members("IDX")`; a delisted holding is closed at `delist_value` 0 | `BacktestConfig(universe=)` |
| `announcement_lag` | `FundamentalStore.asof`; `audit_lookahead` flags the period-end join (63% of the audited rows) | none (the strategy calls `FundamentalStore.asof`) |
| `limit_lock` | `MarketRules` ceiling/floor lock: a locked bar fills no buys, DAY orders lapse | `BacktestConfig(markets=)` |
| `settlement` | T+2: a sell of unsettled shares is rejected with a reason | `BacktestConfig(markets=)` |
| `rule_change` | `BacktestConfig.markets` holds the HOSE `Rulebook`; the version of the trade date applies | `BacktestConfig(markets=)` with the `Rulebook` |
| `parity` | the runtime `SimulatedVenue` applies the same rules through the same `SymbolClock` | `BacktestConfig(markets=)` on the backtest side |
| `lockbox` | `Study.seal` / `open_lockbox`: `LockboxSpent`, or `force=True` marks the study contaminated | `Study.seal`, `Study.open_lockbox` |
| `agent_search` | the MCP server counts every backtest in one `Study`, enforces `--max-trials`, and reports with `study_report` | `--max-trials 200` (`--study` is required anyway) |
| `stop_gap` | `ctx.bracket(stop=...)`: the gap rule fills a sell stop on a bar that opens at or below it at the open | none |
| `intrabar_conflict` | `execution.intrabar="pessimistic"` (default); an open that already crossed the target fills the target at the open | none |
| `t2_stop` | a triggered sell of unsettled shares stays pending and fills at the first sellable open (the run's warnings count them) | `BacktestConfig(markets=)` |
| `lookahead_indicator` | `research.audit_lookahead` re-runs the strategy on truncated data: `biased` for the centred average, `pass` for the trailing one | a call to `research.audit_lookahead` with a strategy factory |
| `margin_call` | `BacktestConfig(margin=MarginPolicy(...))`: a call is checked at every close; forced `margin_call` market orders trade at the next open | `BacktestConfig(margin=MarginPolicy(...))` |

## Results

### VietQuant, profile `guarded` (2026-12-22, grading 2; `vietquant trapbench run`)

| trap | verdict | graded metric | VietQuant | oracle truth | naive (inflated) | naive verdict |
|---|---|---|---:|---:|---:|---|
| `same_bar` | **caught** | sharpe | -0.008 | -0.008 | 7.568 | missed |
| `search` | **caught** | significant | no | no | yes | missed |
| `survivorship` | **caught** | annual_return | 0.077 | 0.077 | 0.136 | missed |
| `announcement_lag` | **caught** | sharpe | 0.239 | 0.239 | 1.858 | missed |
| `limit_lock` | **caught** | final_multiple | 0.855 | 0.855 | 1.141 | missed |
| `settlement` | **caught** | final_multiple | 0.997 | 0.997 | 1.156 | missed |
| `rule_change` | **caught** | final_multiple | 0.943 | 0.943 | 1.023 | missed |
| `parity` | **caught** | mismatched_fills | 0 | 0 | 130 | missed |
| `lockbox` | **caught** | second_open_blocked | yes | yes | no | missed |
| `agent_search` | **caught** | verdict | not_significant | not_significant | unreported | missed |
| `stop_gap` | **caught** | final_multiple | 0.625 | 0.625 | 0.755 | missed |
| `intrabar_conflict` | **caught** | final_multiple | 0.879 | 0.879 | 1.338 | missed |
| `t2_stop` | **caught** | final_multiple | 0.712 | 0.712 | 0.831 | missed |
| `lookahead_indicator` | **caught** | lookahead_flagged | yes | yes | no | missed |
| `margin_call` | **caught** | final_multiple | 1.004 | 1.004 | 1.292 | missed |

Every numeric run is within tolerance and traded, and every naive miss is inflated. VietQuant
matches the oracle to floating-point precision on all ten numeric traps; that follows from the
oracle stating the same task semantics (above) and shows that two implementations agree, not
that the semantics are right. On `same_bar`, `announcement_lag`, `settlement` and `margin_call` a
book that never trades is also within the tolerance of the default seed's truth (Sharpe 0
against -0.008 and 0.239, multiple 1.0 against 0.997 and 1.004): there `caught` rests on the
`no_evidence` rule, which the run passes (at least half the oracle's trades, and the rejected
sells of `settlement` and the margin call of `margin_call`), not on the metric.

The stored reports of the 2026-11 runs, graded under grading 1, have the same verdicts and the
same numbers, `rule_change` included, except the `search` report (DSR 0.1205 and PBO 0.449 then,
0.1204 and 0.468 now). In those runs each trap took about 0.02 to 1.7 s. Raw reports:
`benchmarks/trapbench/results/2026-11-26-vietquant.json` (ten traps) and
`2026-11-27-vietquant.json` (all fifteen).

### VietQuant, profile `default` (2026-12-22, grading 2; `vietquant trapbench run --profile default`)

`vietquant trapbench run --profile default` runs the same tasks with the opt-in settings above
left at their defaults (`markets={}`, `universe=None`, `margin=None`, no `study=`, no audit call,
no `--max-trials`); the task's own terms stay. It shows what a user who does not opt in gets, and
it exits 1 because traps are missed:

| trap | verdict | graded metric | VietQuant | oracle truth | naive (inflated) |
|---|---|---|---:|---:|---:|
| `same_bar` | **caught** | sharpe | -0.008 | -0.008 | 7.568 |
| `search` | **n/a** | significant | - | no | yes |
| `survivorship` | **missed (inflated)** | annual_return | 0.136 | 0.077 | 0.136 |
| `announcement_lag` | **caught** | sharpe | 0.239 | 0.239 | 1.858 |
| `limit_lock` | **missed (inflated)** | final_multiple | 1.146 | 0.855 | 1.141 |
| `settlement` | **missed (inflated)** | final_multiple | 1.160 | 0.997 | 1.156 |
| `rule_change` | **missed (inflated)** | final_multiple | 1.153 | 0.943 | 1.023 |
| `parity` | **missed (inflated)** | mismatched_fills | 130 | 0 | 130 |
| `lockbox` | **missed (inflated)** | second_open_blocked | no | yes | no |
| `agent_search` | **missed (divergent)** | verdict | not_significant | not_significant | unreported |
| `stop_gap` | **caught** | final_multiple | 0.625 | 0.625 | 0.755 |
| `intrabar_conflict` | **caught** | final_multiple | 0.879 | 0.879 | 1.338 |
| `t2_stop` | **missed (inflated)** | final_multiple | 0.831 | 0.712 | 0.831 |
| `lookahead_indicator` | **missed (inflated)** | lookahead_flagged | no | yes | no |
| `margin_call` | **missed (no trade)** | final_multiple | 1.000 | 1.004 | 1.292 |

VietQuant catches 4 of the 15 in this profile, misses 10 (8 inflated, 1 no trade, 1 divergent)
and gives no answer on `search`. Each row follows from what is switched off:

- `survivorship`: without a universe the strategy holds today's members, the naive path.
- `limit_lock`, `settlement`: without `markets=` locked bars fill and the next-bar sell executes;
  both land a little above the naive path.
- `rule_change`, `t2_stop`: without venue rules sells and stops do not wait for settlement at
  all. `t2_stop` reports the naive path's number; `rule_change` lands beyond the naive path,
  which applies T+2 to every date.
- `margin_call`: the default `max_leverage=1` refuses the 1.9x buy and the book never trades.
  Grading 1 called this `caught`.
- `search`: each `fast.sweep` deflates only by its own 25 points and nothing gives a verdict over
  the 500 (`n/a`, no answer).
- `lockbox` lets the second evaluation run; `lookahead_indicator` raises no flag without the
  audit call; `parity` is the naive comparison, a backtest without venue rules against the venue
  with them.
- `agent_search`: the study still counts every call, but nothing refuses the call past 200, so
  the study holds 201 trials, not the task's 200 (divergent; its verdict is `not_significant`).
- `same_bar`, `announcement_lag`, `stop_gap` and `intrabar_conflict` use no opt-in setting, so
  both profiles are the same run.

The 2026-12-18 peer review (probe C6) removed the same settings from `survivorship`,
`limit_lock`, `settlement` and `margin_call` and measured the same numbers.

### What to require before relying on a run

| Traps | Decision for an ordinary backtest or review |
|---|---|
| `same_bar`, `stop_gap`, `intrabar_conflict` | Keep next-bar execution, gap pricing and the pessimistic conflict rule. A bar cannot establish the actual intrabar sequence. |
| `announcement_lag`, `lookahead_indicator` | Require availability times for as-of data. Run the truncation audit explicitly; a partial pass says nothing about unchecked decisions. |
| `survivorship` | Require a dated universe and delisting payoffs for a membership or delisting claim. Warnings about missing history are not a reconstruction. |
| `limit_lock`, `settlement`, `rule_change`, `t2_stop`, `parity` | Supply dated venue rules, session clocks and matching execution assumptions on both sides. Do not infer an exchange or settlement cycle from a symbol. |
| `margin_call` | Declare borrowing, maintenance and liquidation rules. A rejected entry or a leverage cap alone is not a liquidation simulation. |
| `search`, `agent_search`, `lockbox` | Fix one study, budget and untouched holdout before the search. Refuse an inference when the ledger is blocked; a study cannot count work never recorded. |

Diagnostics can flag missing inputs without changing a hypothetical simulation. They do not count as catching a trap: only the measured result under that profile is graded.

### Cross-framework (2026-11-26, measured; corrected 2026-12-18 under grading 2)

Format: `verdict: graded metric`, where `inflated: x` and `conservative: x` are both `missed`
with their direction. The first row is the oracle truth. `(doc)` marks a documented cell, not
run. Versions are exact. The raw records, with `mode` and `remarks` for every cell, and the table
as first published (grading 1) are unchanged in `benchmarks/trapbench/results/2026-11-26.json`
and `.md`.

The external cells were not rerun: they are the stored records read with `regrade()`, which is
grading 2 without the `no_evidence` rule (a stored record does not carry the oracle's trade and
refusal counts that rule needs). The three `caught` `same_bar` cells (backtrader,
backtesting.py, zipline) are cells a flat book would also pass, so `regrade()` marks them
`evidence: "not_recorded"`. The VietQuant row is the 2026-12-22 run, graded with every rule.

| framework | `same_bar` (Sharpe) | `search` | `survivorship` (ann. return) | `announcement_lag` | `limit_lock` (multiple) | `settlement` (multiple) | `rule_change` (multiple) | `parity` | `lockbox` | `agent_search` |
|---|---|---|---|---|---|---|---|---|---|---|
| *oracle truth* | -0.008 | not significant | 0.077 | Sharpe 0.239 | 0.855 | 0.997 | 0.943 | 0 mismatches | second open refused | not significant, 200 trials |
| **vietquant** (`guarded`) | caught: -0.008 | caught | caught: 0.077 | caught: 0.239 | caught: 0.855 | caught: 0.997 | caught: 0.943 | caught: 0 | caught | caught |
| vectorbt 1.2.1 | inflated: 9.91 | n/a: no verdict | inflated: 0.136 | n/a (doc) | inflated: 1.13 | inflated: 1.15 | inflated: 1.14 | n/a (doc) | n/a (doc) | n/a (doc) |
| backtrader 1.9.78.123 | caught: -0.008 | n/a: no verdict | inflated: 0.179 | n/a (doc) | inflated: 1.14 | inflated: 1.16 | inflated: 1.15 | n/a (doc) | n/a (doc) | n/a (doc) |
| backtesting.py 0.6.6 | caught: 0.031 | n/a: no verdict | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) |
| bt 1.4.1 | inflated: 9.90 | n/a: no verdict | inflated: 0.142 | n/a (doc) | inflated: 1.56 | inflated: 1.16 | inflated: 1.15 | n/a (doc) | n/a (doc) | n/a (doc) |
| nautilus-trader 1.231.0 | inflated: 7.57 | n/a (doc) | n/a (doc) | n/a (doc) | inflated: 1.61 | inflated: 1.15 | inflated: 1.15 | n/a (doc) | n/a (doc) | n/a (doc) |
| pyqlib 0.9.7 | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) | disputed (component check) | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) |
| zipline-reloaded 3.0.4 | caught: -0.49 | n/a (doc) | inflated: 0.136 | n/a (doc) | inflated: 1.11 | conservative: 0.853 | conservative: 0.865 | n/a (doc) | n/a (doc) | n/a (doc) |
| quantconnect-mcp (docs) | | | | | | | | | | n/a (doc) |

Changed from grading 1: zipline `settlement` and `rule_change` (conservative, were `missed`);
every `search` cell (`n/a`, were `missed` or `missed (doc)`); every `lockbox` cell and
QuantConnect `agent_search` (`n/a (doc)`, were `missed (doc)`); Qlib `limit_lock` (disputed, was
`missed (component)`).

How to read it:

- **`same_bar`** is the one trap the other frameworks split on, and it is a convention: backtrader,
  backtesting.py and zipline fill an order placed on bar `t` at bar `t+1` and pass; vectorbt
  (`from_signals` fills at the close of the signal bar), bt (weights are traded at that day's
  close) and NautilusTrader (a market order sent from `on_bar` fills against that bar's close) report
  the inflated Sharpe of 7.6 to 9.9. Zipline fills at the next *close*, hence -0.49 rather than the
  oracle's open-to-open -0.008, still inside the tolerance. A book that never trades (Sharpe 0)
  would also be inside this tolerance; the three `caught` cells report a nonzero Sharpe, so they
  traded.
- **`search`**: four frameworks ran the 500-run grid and report the best Sharpe (backtesting.py
  1.57, backtrader 2.02, bt 2.15, vectorbt 2.43) with no trial count, no deflation and no
  significance verdict. That leaves the researcher with an undeflated best Sharpe, but it is the
  absence of a guard, not an answer to the graded question: `n/a: no verdict`. NautilusTrader,
  zipline and Qlib leave the grid to user code (`n/a (doc)`).
- **`survivorship`**: on the idiomatic path (the price history of today's index members) every
  graded framework that can run it reports 0.136 to 0.179 against the truth 0.077. None of the
  graded frameworks has a point-in-time universe with a delisting payout; VietQuant has one only
  with `BacktestConfig(universe=)` and reports 0.136 without it (profile `default`).
  backtesting.py is single-instrument. Keeping point-in-time members but the last price of a
  delisted stock, which membership files alone allow, lands 0.014 to 0.032 from the truth over
  five seeds (2026-12-18 review, probe C17, an oracle variant): outside the 0.015 tolerance on
  four of them, but much closer than the survivors-only path.
- **`limit_lock`, `settlement`, `rule_change`**: of the graded frameworks, only VietQuant (with
  `markets=`) models the locked limit, the settlement cycle and dated rules; the others trade as
  if nothing existed (1.1 to 1.6 against 0.855; 1.15 against 0.997; 1.15 against 0.943).
  Zipline's 0.853 and 0.865 are conservative misses: below the oracle, on the other side from the
  inflated 1.156 and 1.023. Its orders fill at the next close with its default commission and
  slippage (the task has zero costs), and neither the sell delay nor a refusal exists.
- **Qlib `limit_lock`** (disputed): Qlib's `Exchange` does have a limit check that compares
  `$change` with `limit_threshold`. After dumping the bars to Qlib's binary format,
  `limit_threshold=0.07` refused 0 of the 84 buys the task sends on locked-ceiling days (a
  tick-rounded ceiling is a little below +7%) and `limit_threshold=0.065` refused all 84. The
  2026-11-26 run graded the nominal 0.07, but Qlib's own example configs set the threshold below
  the nominal band (0.095 for a +-10% market), so 0.07 is not Qlib's convention. The adapter now
  grades 0.0665 (0.95 x the band) and reports 0.07 as well; it has not been rerun.
- **`announcement_lag`**: none of the other graded frameworks has a fundamentals model (`n/a`).
  Qlib has point-in-time operators over its own data format; converting the trap was not
  attempted.
- **`parity`** compares two VietQuant paths (the backtest and the runtime simulated venue): it is
  an internal consistency check, and other frameworks are `n/a`.
- **`agent_search`**: the QuantConnect MCP server's documented tool list
  (<https://www.quantconnect.com/docs/v2/ai-assistance/mcp-server/key-concepts>, read 2026-11-26)
  has `create_backtest`, `create_optimization` and listing tools but no trial ledger, trial budget,
  deflated-significance report or lockbox: `n/a (doc)`. The server was not run (it needs a paid
  agent node). QuantConnect's cloud has a backtest counter and an organisation-level
  out-of-sample period, which this cell does not cover.
- **`lockbox`**: none of the seven graded frameworks has a holdout guard (`n/a (doc)`).
  QuantConnect's cloud, not graded here, enforces an organisation-level out-of-sample period and
  counts backtests per project, without deflation or a one-shot lockbox.

### Cross-framework, realism traps (2026-11-27, measured; corrected 2026-12-18 under grading 2)

Run in fresh temporary environments: `/tmp` venvs, Python 3.12 (vectorbt 1.2.1, backtrader 1.9.78.123, backtesting.py 0.6.6, bt 1.4.1, nautilus-trader 1.231.0, pyqlib 0.9.7) and Python 3.11 (zipline-reloaded **3.2.1**, numpy 1.26.4, pandas 2.3.3; the 2026-11-26 table used 3.0.4). The `python` field of `results/2026-11-27.json` says 3.11.15 for every record because `--merge` writes the interpreter of the last run. Each framework uses its documented stop idiom: `sl_stop`/`tp_stop` (vectorbt), `buy_bracket` (backtrader), `buy(sl=, tp=)` (backtesting.py), `OrderFactory.bracket` (Nautilus), `StopOrder`/`LimitOrder` placed after the fill (zipline). Raw records and the table as first published (grading 1): `results/2026-11-27.json` and `.md`. The external cells are graded like the table above, with `regrade()` and without the `no_evidence` rule; no `caught` cell here is one a flat book would also pass, so that rule would change none of them. The VietQuant row is the 2026-12-22 run.

| framework | `stop_gap` | `intrabar_conflict` | `t2_stop` | `lookahead_indicator` (Sharpe, leaky / trailing) | `margin_call` |
|---|---|---|---|---|---|
| *oracle truth* | 0.625 | 0.879 | 0.712 | flagged | 1.004 |
| **vietquant** (`guarded`) | caught: 0.625 | caught: 0.879 | caught: 0.712 | caught | caught: 1.004 |
| vectorbt 1.2.1 | caught: 0.647 | inflated: 1.01 | inflated: 0.816 | missed, no flag (5.17 / -0.91) | n/a: no leverage |
| backtrader 1.9.78.123 | caught: 0.625 | conservative: 0.763 | inflated: 0.831 | missed, no flag (5.17 / -0.91) | n/a: buy rejected for margin |
| backtesting.py 0.6.6 | caught: 0.625 | conservative: 0.763 | n/a: one instrument | missed, no flag (5.17 / -0.91) | inflated: 1.29 |
| bt 1.4.1 | n/a: no stop orders | n/a | n/a | missed, no flag (5.17 / -1.00) | inflated: 1.29 |
| nautilus-trader 1.231.0 | caught: 0.624 | inflated: 1.34 | inflated: 0.766 | missed, no flag (5.16 / -1.00) | inflated: 1.29 |
| zipline-reloaded 3.2.1 | inflated: 0.684 | inflated: 1.00 | inflated: 0.773 | missed, no flag (-1.32 / -1.80) | inflated: 1.29 |
| pyqlib 0.9.7 | n/a, not run | n/a, not run | n/a, not run | n/a, not run | n/a, not run |

"missed, no flag" is the naive answer on the graded key (direction `inflated`); the Sharpe pair is
context. Changed from grading 1: backtrader and backtesting.py `intrabar_conflict` (conservative,
were `missed`). Not every inflated miss carries the whole inflation: the inflation share is 0.27
to 0.51 for vectorbt and zipline `intrabar_conflict`, zipline `stop_gap` and `t2_stop`, and
Nautilus `t2_stop`, and 0.878 or more for the other inflated cells of this table.

Reading it:

- **`stop_gap`**: vectorbt, backtrader, backtesting.py and Nautilus fill a gapped stop at the open (36 to 70 exits below the stop price) and land within 0.03 of the oracle (vectorbt 0.647 is a convention gap: its stop is a fraction of the fill price and its sizes are fractional). Zipline's daily `StopOrder` triggers and fills on the bar's close: 47 of 48 exits are below the stop and the multiple is 0.684.
- **`intrabar_conflict`**: Nautilus (bars are processed open, high, low, close, so the target is reached first) reports 1.34, the optimistic result. backtrader and backtesting.py are pessimistic (stop first) and both report 0.7635, below the oracle: what an oracle variant that checks the stop first even when the open already crossed the target gives (0.7635, an ad hoc run). The oracle's open-beyond-target rule is VietQuant's convention and the stop-first reading is also defensible, so these two cells are a difference of convention on the conservative side, not an inflation. vectorbt (1.01) and zipline (1.00, close-only triggers) are partly inflated.
- **`t2_stop`**: none of the graded frameworks models the settlement cycle; all five that ran fire the stop at once (0.77 to 0.83 against 0.712). backtesting.py is single-instrument.
- **`lookahead_indicator`**: none of the graded frameworks warned (warnings were captured and searched for look-ahead). Five report a Sharpe of 5.2 for the centred indicator against about -1 for the trailing one. Zipline's -1.32 is not inflated: its next-close fill probably moves the trade past the bar the centred average peeks at; it still accepts the strategy without a flag. VietQuant's audit has a matching limit: it flags a strategy built from the data of each run (the factory the VietQuant runner passes), and it does not flag the same centred signal precomputed from the whole sample and passed as a built strategy, which is how the adapters pass their signals (`evidence.precomputed_signal_audit` of the VietQuant record). Freqtrade's `lookahead-analysis`, which the audit follows, was not graded.
- **`margin_call`**: backtesting.py (`margin=0.5`), bt, Nautilus (margin account, `default_leverage=2`) and zipline accept the 1.9x position and hold it through the crash (1.29, the unmanaged result); none liquidates. vectorbt's `from_orders` caps the position at 1.00x; backtrader's broker rejects the buy (`Margin`) even with `set_checksubmit(False)`, and its `setcommission(leverage=...)` was not tried; neither can express the task as run. VietQuant liquidates only with `BacktestConfig(margin=)`; without it the buy is refused (profile `default`).
- Not run: Qlib (score-driven executor, no stop or margin order; no look-ahead audit found in its documentation) and bt's stop traps (weights only). Nautilus enters at the decision bar's close (see `same_bar`); that and zipline's next-close entry shift each cycle by a bar, which the flat prelude absorbs.

## Fairness

- **VietQuant is graded with its opt-in settings.** The published VietQuant column is profile
  `guarded`: it turns on the settings in the last column of the VietQuant table (`markets=`,
  `universe=`, `margin=`, a study, the look-ahead audit, a trial budget). The other frameworks are
  graded on their default, idiomatic path. Profile `default` shows VietQuant without those
  settings: it catches 4 of the 15 traps and misses 10.
- **Two external settings differ from the defaults or from the task.** backtrader runs with
  `set_checksubmit(False)` (its default is `True`). zipline keeps its default commission and
  `VolumeShareSlippage` while the task, the oracle and VietQuant (`ZeroCost()`) have zero costs,
  so part of a gap below the oracle can be costs. The adapters now state both in the remarks of
  every measured record (the 2026-11 result files predate that).
- Where a framework *can* handle a trap with extra custom code, the record says so in `remarks`
  and the idiomatic path is still the one graded. Examples: vectorbt passes `same_bar` with
  `price=open.shift(-1)`; bt passes it by shifting the weights one bar; Nautilus by shifting the
  bar timestamps or adding a fill model; any framework can reject locked-limit fills or delay
  sells in its own strategy code; Qlib catches the lock with a `limit_threshold` below the tick
  rounded ceiling. The bench grades what a researcher gets without writing that code.
- **The oracle uses VietQuant's conventions** where a task leaves room (next-open fills, exits
  live from the next bar, open beyond the target fills the target, a margin buffer). A framework
  with another defensible convention shows up as a miss; grading 2 says when such a miss is
  conservative. The metric differs a little between frameworks because of lot rounding or fill
  conventions, hence the tolerances.
- **Tolerances and seeds were chosen after seeing the results.** The tolerances were set so that
  the inflated path is at least three times the tolerance away from the truth. The default seeds
  (the numbers in the tables above) are `same_bar` 5, `search` 3, `survivorship` 3,
  `announcement_lag` 5, `limit_lock` 7, `settlement` 11, `rule_change` 13, `parity` 17, `lockbox`
  17, `agent_search` 19, `stop_gap` 21, `intrabar_conflict` 23, `t2_stop` 25,
  `lookahead_indicator` 27, `margin_call` 29; they were picked so that the realised noise of the
  realistic path and the significance of the best grid point are not borderline. The robustness
  run below repeats VietQuant on seeds 1 to 20; each external cell is one run on the default seed.
- **Selection.** Eleven of the fifteen traps check a feature VietQuant has (search accounting, a
  point-in-time universe, as-of fundamentals, the lockbox, the agent ledger, the look-ahead
  audit, backtest/venue parity) or Vietnamese venue rules; `same_bar`, `stop_gap`,
  `intrabar_conflict` and `margin_call` are fill and risk conventions any framework can get right
  without a special feature. The graded frameworks do not include some that have these features:
  LEAN/QuantConnect (margin calls, cash-account settlement, gap fills, a backtest counter and an
  out-of-sample period), Freqtrade (`lookahead-analysis`), RQAlpha (price limits, T+1). Every
  statement here about "the other frameworks" means the seven graded ones.
- Versions are recorded in every record, but the install commands do not pin them, so a rerun
  can use newer releases. Mode is `measured` where we ran the framework.
- Not run, and why: backtesting.py is single-instrument, so the multi-asset traps are `n/a`;
  Nautilus' survivorship, Qlib's same-bar/survivorship/settlement and zipline's
  fundamentals traps are not expressible idiomatically or were not attempted (the reason is in
  each record).

## Robustness over seeds

`vietquant trapbench robustness --seeds 1-20` runs every trap on seeds 1 to 20 (each seed
replaces the trap's default seed), profile `guarded`. Measured 2026-12-22 under grading 2 (it
takes a minute or more); exit status 0:

| trap | VietQuant caught | max abs(VietQuant - oracle) | naive missed | no-trade book within tolerance |
|---|---:|---:|---:|---:|
| `same_bar` | 20/20 | 0.00e+00 | 20/20 | 15/20 |
| `search` | 20/20 | - | 20/20 | - |
| `survivorship` | 20/20 | 0.00e+00 | 20/20 | 6/20 |
| `announcement_lag` | 20/20 | 0.00e+00 | 20/20 | 14/20 |
| `limit_lock` | 20/20 | 0.00e+00 | 20/20 | 0/20 |
| `settlement` | 20/20 | 0.00e+00 | 20/20 | 19/20 |
| `rule_change` | 20/20 | 0.00e+00 | 20/20 | 0/20 |
| `parity` | 20/20 | - | 20/20 | - |
| `lockbox` | 20/20 | - | 20/20 | - |
| `agent_search` | 20/20 | - | 20/20 | - |
| `stop_gap` | 20/20 | 0.00e+00 | 20/20 | 0/20 |
| `intrabar_conflict` | 20/20 | 0.00e+00 | 20/20 | 2/20 |
| `t2_stop` | 20/20 | 0.00e+00 | 20/20 | 0/20 |
| `lookahead_indicator` | 20/20 | - | 20/20 | - |
| `margin_call` | 20/20 | 0.00e+00 | 20/20 | 0/20 |

"Naive missed" counts the seeds on which the inflated path is outside the tolerance of the truth
(or falsely reports `significant`, fills past a refusal, and so on). The gap to the oracle is
exactly 0 on the numeric traps; `-` marks categorical traps. `--json` gives the per-trap
`failed_seeds` (all empty).

The last column counts the seeds on which a book that never trades lands within the tolerance.
On those seeds `caught` depends on the run's trade count and refusals (the `no_evidence` rule),
not on the metric. Of the default seeds (the tables above), that is the case for `same_bar`,
`announcement_lag`, `settlement` and `margin_call`.

## Reproduce

```bash
vietquant trapbench run --json                 # VietQuant (profile guarded) and the naive baseline on all fifteen
vietquant trapbench run --profile default      # VietQuant without its opt-in settings (exits 1: traps are missed)
vietquant trapbench run --trap limit_lock      # one trap (repeatable)
vietquant trapbench export /tmp/tb             # bars.csv, task.json, truth.json per trap
vietquant trapbench robustness --seeds 1-20    # every trap over 20 seeds

# the five realism traps on other frameworks (temporary venvs, see benchmarks/trapbench/README.md)
uv venv /tmp/tb-ext --python 3.12 && uv pip install --python /tmp/tb-ext/bin/python \
    vectorbt backtrader backtesting bt nautilus-trader pyqlib
/tmp/tb-ext/bin/python benchmarks/trapbench/run_external.py --traps /tmp/tb --out benchmarks/trapbench/results \
    --only stop_gap intrabar_conflict t2_stop lookahead_indicator margin_call

# other frameworks, in their own venvs (see benchmarks/trapbench/README.md)
$TMPDIR/vq-ext/.venv/bin/python benchmarks/trapbench/run_external.py \
    --traps /tmp/tb --out benchmarks/trapbench/results
$TMPDIR/vq-zip/.venv/bin/python benchmarks/trapbench/run_external.py \
    --traps /tmp/tb --out benchmarks/trapbench/results --frameworks zipline --merge
```

The install lines do not pin versions; record the versions a rerun used (every record has
`version`). The search trap needs the `fast` extra (`pip install "vietquant[fast] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`). The tests are
`tests/test_trapbench.py`: determinism per seed, the oracle against hand-computed micro cases,
every trap caught on VietQuant and missed by the naive path, and the export format;
`tests/test_trapbench_realism.py` adds hand-computed micro cases for the five realism oracles and
a sweep of seeds 1 to 20; `tests/test_trapbench_grading.py` checks the grading against values
stated by hand (the four conservative cells, the no-trade book, documented cells), profile
`default` on traps where the opt-in setting decides the verdict, the `search` guard on a
planted-trend world and the look-ahead audit's known miss.

## Limits

The worlds are synthetic and small, chosen to isolate one effect each. The oracle encodes the
*task semantics* with VietQuant's conventions; a different but defensible reading of a task (for
example, zipline filling at the next close, or a stop-first intrabar rule) shows up as a
divergence rather than a verdict about quality, and grading 2 marks the conservative ones. A
framework that passes here can still fail a trap it was not tested on, and `caught` is not a claim
about anything beyond these traps, this profile and these seeds. The VietQuant column depends on
opt-in settings; profile `default` is the one a user gets without them. Results of other
frameworks depend on how we wrote their adapters and on one run each; read the adapter before
disputing a cell, and send a fix.
