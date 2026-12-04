# Trap Bench

Fifteen known traps, each a seeded synthetic world with an independent oracle. The bench answers one
question that can be measured: **which framework reports a realistic result when the researcher
walks into the trap?** It is the public evidence behind VietQuant's claim that every number is
verifiable.

## Motivation

Backtests go wrong in ways that are well known and still common: the signal bar is also the fill
bar, the universe is today's survivors, a fundamental is joined on the quarter end instead of the
announcement, a locked limit-up bar "fills", T+2 settlement is ignored, rules are applied to
dates before they existed, the best of hundreds of trials is reported as a finding, the holdout is
reused, and an AI agent iterates through a tool until something looks good. Each of these
inflates a result *silently*. A framework protects the researcher if its default, idiomatic path
produces the realistic number, or refuses or flags the problem. The Trap Bench measures that, for
VietQuant and for other frameworks, on the same data.

Design rules:

- **Framework-neutral worlds.** A world is a seeded generator plus a task stated precisely. It
  exports to plain files (below), so any framework can be graded on it.
- **Independent oracle.** The oracle is a minimal pure-Python simulator of the realistic result
  (`vietquant.trapbench.oracle`). It does not import the backtest engine, the study ledger or the
  market rules, so VietQuant is not graded by its own code. A test enforces this.
- **A naive baseline per trap** (the inflated path) shows the size of the bias.
- **Tolerance.** `caught` means the framework, used idiomatically, reports the primary metric
  within a stated tolerance of the oracle, or refuses or flags the issue. `missed` means it
  reports the inflated result. `n/a` means the framework cannot express the task, with the
  reason. Every external verdict records `mode`: `measured` (we ran it) or `documented` (read
  from its documentation, not run).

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
| `rule_change` | the same world from 2022-02-01, across HOSE's 2022-08-29 settlement change (T+3 to T+2) | the settlement task | the rules in force at each trade date | today's T+2 applied to history | final multiple, abs 0.025 |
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
metrics, tolerance, the inflated metrics). Order sizing, fees and fills follow the stated task:
orders created at the close of bar `i` first trade at the open of bar `i+1`; size is
`floor(equity * weight / close / lot) * lot`; costs are zero.

### How VietQuant handles each trap

| trap | VietQuant path |
|---|---|
| `same_bar` | the engine's timing contract: an order created on bar `t` is eligible at bar `t+1` |
| `search` | `fast.sweep(..., study=)` records every grid point; `Study.report()` deflates by 500 trials (DSR 0.12, PBO 0.45) |
| `survivorship` | `BacktestConfig.universe` and `Context.members("IDX")`; a delisted holding is closed at `delist_value` 0 |
| `announcement_lag` | `FundamentalStore.asof`; `audit_lookahead` flags the period-end join (63% of the audited rows) |
| `limit_lock` | `MarketRules` ceiling/floor lock: a locked bar fills no buys, DAY orders lapse |
| `settlement` | T+2: a sell of unsettled shares is rejected with a reason |
| `rule_change` | `BacktestConfig.markets` holds the HOSE `Rulebook`; the version of the trade date applies |
| `parity` | the runtime `SimulatedVenue` applies the same rules through the same `SymbolClock` |
| `lockbox` | `Study.seal` / `open_lockbox`: `LockboxSpent`, or `force=True` marks the study contaminated |
| `agent_search` | the MCP server counts every backtest in one `Study`, enforces `--max-trials`, and reports with `study_report` |

| `stop_gap` | `ctx.bracket(stop=...)`: the gap rule fills a sell stop on a bar that opens at or below it at the open |
| `intrabar_conflict` | `execution.intrabar="pessimistic"` (default); an open that already crossed the target fills the target at the open |
| `t2_stop` | a triggered sell of unsettled shares stays pending and fills at the first sellable open (the run's warnings count them) |
| `lookahead_indicator` | `research.audit_lookahead` re-runs the strategy on truncated data: `biased` for the centred average, `pass` for the trailing one |
| `margin_call` | `BacktestConfig(margin=MarginPolicy(...))`: a call is checked at every close; forced `margin_call` market orders trade at the next open |

## Results

### VietQuant (2026-11-26 for the first ten, 2026-11-27 for the new five; `vietquant trapbench run`)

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

VietQuant matches the oracle to floating-point precision on the six numeric traps, because the
oracle states the same task semantics in a few lines. Each trap runs in about 0.02 to 1.7 s.
Raw reports: `benchmarks/trapbench/results/2026-11-26-vietquant.json` (ten traps) and `2026-11-27-vietquant.json` (all fifteen).

### Cross-framework (2026-11-26, measured)

Format: `verdict: graded metric`. The first row is the oracle truth. `(doc)` marks a
`documented` verdict, not run. Versions are exact. The raw records, with `mode` and `remarks`
for every cell, are in `benchmarks/trapbench/results/2026-11-26.json` and `.md`.

| framework | `same_bar` (Sharpe) | `search` | `survivorship` (ann. return) | `announcement_lag` | `limit_lock` (multiple) | `settlement` (multiple) | `rule_change` (multiple) | `parity` | `lockbox` | `agent_search` |
|---|---|---|---|---|---|---|---|---|---|---|
| *oracle truth* | -0.008 | not significant | 0.077 | Sharpe 0.239 | 0.855 | 0.997 | 0.943 | 0 mismatches | second open refused | not significant, 200 trials |
| **vietquant** | caught: -0.008 | caught | caught: 0.077 | caught: 0.239 | caught: 0.855 | caught: 0.997 | caught: 0.943 | caught: 0 | caught | caught |
| vectorbt 1.2.1 | missed: 9.91 | missed | missed: 0.136 | n/a (doc) | missed: 1.13 | missed: 1.15 | missed: 1.14 | n/a (doc) | missed (doc) | n/a (doc) |
| backtrader 1.9.78.123 | caught: -0.008 | missed | missed: 0.179 | n/a (doc) | missed: 1.14 | missed: 1.16 | missed: 1.15 | n/a (doc) | missed (doc) | n/a (doc) |
| backtesting.py 0.6.6 | caught: 0.031 | missed | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) | n/a (doc) | missed (doc) | n/a (doc) |
| bt 1.4.1 | missed: 9.90 | missed | missed: 0.142 | n/a (doc) | missed: 1.56 | missed: 1.16 | missed: 1.15 | n/a (doc) | missed (doc) | n/a (doc) |
| nautilus-trader 1.231.0 | missed: 7.57 | missed (doc) | n/a (doc) | n/a (doc) | missed: 1.61 | missed: 1.15 | missed: 1.15 | n/a (doc) | missed (doc) | n/a (doc) |
| pyqlib 0.9.7 | n/a (doc) | missed (doc) | n/a (doc) | n/a (doc) | missed (component) | n/a (doc) | n/a (doc) | n/a (doc) | missed (doc) | n/a (doc) |
| zipline-reloaded 3.0.4 | caught: -0.49 | missed (doc) | missed: 0.136 | n/a (doc) | missed: 1.11 | missed: 0.853 | missed: 0.865 | n/a (doc) | missed (doc) | n/a (doc) |
| quantconnect-mcp (docs) | | | | | | | | | | missed (doc) |

How to read it:

- **`same_bar`** is the one trap the other frameworks split on, and it is a convention: backtrader,
  backtesting.py and zipline fill an order placed on bar `t` at bar `t+1` and pass; vectorbt
  (`from_signals` fills at the close of the signal bar), bt (weights are traded at that day's
  close) and NautilusTrader (a market order sent from `on_bar` fills against that bar's close) report
  the inflated Sharpe of 7.6 to 9.9. Zipline fills at the next *close*, hence -0.49 rather than the
  oracle's open-to-open -0.008, still inside the tolerance.
- **`search`**: four frameworks ran the 500-run grid and report the best Sharpe (backtesting.py
  1.57, backtrader 2.02, bt 2.15, vectorbt 2.43) with no trial count, no deflation
  and no significance verdict, so all are `missed`. NautilusTrader, zipline and Qlib leave the
  grid to user code and are graded `missed (doc)` for the same reason.
- **`survivorship`**: on the idiomatic path (the price history of today's index members) every
  framework that can run it reports 0.136 to 0.179 against the truth 0.077. None has a
  point-in-time universe with a delisting payout. backtesting.py is single-instrument.
- **`limit_lock`, `settlement`, `rule_change`**: no framework other than VietQuant models the
  locked limit, the settlement cycle or dated rules, so the strategies trade as if nothing
  existed (1.1 to 1.6 against 0.855; 1.15 against 0.997; 1.15 against 0.943). Qlib's `Exchange`
  does have a limit check: after dumping the bars to Qlib's binary format,
  `limit_threshold=0.07` refused 0 of the 84 buys the task sends on locked-ceiling days (a float
  threshold compares `$change`, and a tick-rounded ceiling is a little below +7%), and
  `limit_threshold=0.065` refused all 84. The idiomatic 0.07 is graded; a threshold below the
  tick-rounded ceiling passes (custom tuning, noted, not graded). Zipline's 0.853 and 0.865 are
  not the oracle's inflated 1.156 either: orders fill at the next close, and neither the sell
  delay nor a refusal exists.
- **`announcement_lag`**: none of the other frameworks has a fundamentals model (`n/a`). Qlib has
  point-in-time operators over its own data format; converting the trap was not attempted.
- **`parity`, `agent_search`**: external frameworks are `n/a` or documented. The QuantConnect MCP
  server's documented tool list (<https://www.quantconnect.com/docs/v2/ai-assistance/mcp-server/key-concepts>,
  read 2026-11-26) has `create_backtest`, `create_optimization` and listing tools but no trial
  ledger, trial budget, deflated-significance report or lockbox: `missed (doc)`. The server was not
  run (it needs a paid agent node).
- **`lockbox`**: no other framework has a holdout guard; the verdict is `missed (doc)`.

### Cross-framework, realism traps (2026-11-27, measured)

Run in fresh temporary environments: `/tmp` venvs, Python 3.12 (vectorbt 1.2.1, backtrader 1.9.78.123, backtesting.py 0.6.6, bt 1.4.1, nautilus-trader 1.231.0, pyqlib 0.9.7) and Python 3.11 (zipline-reloaded **3.2.1**, numpy 1.26.4, pandas 2.3.3; the 2026-11-26 table used 3.0.4). Each framework uses its documented stop idiom: `sl_stop`/`tp_stop` (vectorbt), `buy_bracket` (backtrader), `buy(sl=, tp=)` (backtesting.py), `OrderFactory.bracket` (Nautilus), `StopOrder`/`LimitOrder` placed after the fill (zipline). Raw records: `results/2026-11-27.json` and `.md`.

| framework | `stop_gap` | `intrabar_conflict` | `t2_stop` | `lookahead_indicator` (Sharpe, leaky / trailing) | `margin_call` |
|---|---|---|---|---|---|
| *oracle truth* | 0.625 | 0.879 | 0.712 | flagged | 1.004 |
| **vietquant** | caught: 0.625 | caught: 0.879 | caught: 0.712 | caught | caught: 1.004 |
| vectorbt 1.2.1 | caught: 0.647 | missed: 1.01 | missed: 0.816 | missed (5.17 / -0.91) | n/a: no leverage |
| backtrader 1.9.78.123 | caught: 0.625 | missed: 0.763 | missed: 0.831 | missed (5.17 / -0.91) | n/a: buy rejected for margin |
| backtesting.py 0.6.6 | caught: 0.625 | missed: 0.763 | n/a: one instrument | missed (5.17 / -0.91) | missed: 1.29 |
| bt 1.4.1 | n/a: no stop orders | n/a | n/a | missed (5.17 / -1.00) | missed: 1.29 |
| nautilus-trader 1.231.0 | caught: 0.624 | missed: 1.34 | missed: 0.766 | missed (5.16 / -1.00) | missed: 1.29 |
| zipline-reloaded 3.2.1 | missed: 0.684 | missed: 1.00 | missed: 0.773 | missed (-1.32 / -1.80) | missed: 1.29 |
| pyqlib 0.9.7 | n/a, not run | n/a, not run | n/a, not run | n/a, not run | n/a, not run |

Reading it:

- **`stop_gap`**: vectorbt, backtrader, backtesting.py and Nautilus fill a gapped stop at the open (36 to 70 exits below the stop price) and land within 0.03 of the oracle (vectorbt 0.647 is a convention gap: its stop is a fraction of the fill price and its sizes are fractional). Zipline's daily `StopOrder` triggers and fills on the bar's close: 47 of 48 exits are below the stop and the multiple is 0.684.
- **`intrabar_conflict`**: Nautilus (bars are processed open, high, low, close, so the target is reached first) reports 1.34, the optimistic result. backtrader and backtesting.py are pessimistic (stop first) and both report 0.7635, exactly what an oracle variant that checks the stop first even when the open already crossed the target gives (0.7635, an ad hoc run); they differ from the oracle only by not applying the open-over-target rule, which is why they are `missed`. vectorbt (1.01) and zipline (1.00, close-only triggers) are neither.
- **`t2_stop`**: no framework models the settlement cycle; all five that ran fire the stop at once (0.77 to 0.83 against 0.712). backtesting.py is single-instrument.
- **`lookahead_indicator`**: no framework warned (warnings were captured and searched for look-ahead). Five report a Sharpe of 5.2 for the centred indicator against about -1 for the trailing one. Zipline's -1.32 is not inflated: its next-close fill probably moves the trade past the bar the centred average peeks at; it still accepts the strategy without a flag.
- **`margin_call`**: backtesting.py (`margin=0.5`), bt, Nautilus (margin account, `default_leverage=2`) and zipline accept the 1.9x position and hold it through the crash (1.29, the unmanaged result); none liquidates. vectorbt's `from_orders` caps the position at 1.00x; backtrader's broker rejects the buy (`Margin`) even with `set_checksubmit(False)`; neither can express the task.
- Not run: Qlib (score-driven executor, no stop or margin order; no look-ahead audit found in its documentation) and bt's stop traps (weights only). Nautilus enters at the decision bar's close (see `same_bar`); that and zipline's next-close entry shift each cycle by a bar, which the flat prelude absorbs.

## Fairness

- Every framework is graded on its **default, idiomatic path**: default fills, default fees,
  documented idioms. Nobody is tuned to fail.
- Where a framework *can* handle a trap with extra custom code, the record says so in `remarks`
  and the idiomatic path is still the one graded. Examples: vectorbt passes `same_bar` with
  `price=open.shift(-1)`; bt passes it by shifting the weights one bar; Nautilus by shifting the
  bar timestamps or adding a fill model; any framework can reject locked-limit fills or delay
  sells in its own strategy code; Qlib catches the lock with a `limit_threshold` below the tick
  rounded ceiling. The bench grades what a researcher gets without writing that code.
- The oracle states the task, not any framework's quirks: the metric differs a little between
  frameworks because of lot rounding or fill conventions, hence the tolerances. They were set so
  that the inflated path is at least three times the tolerance away from the truth.
- The default seeds (the numbers in the tables above) are `same_bar` 5, `search` 3,
  `survivorship` 3, `announcement_lag` 5, `limit_lock` 7, `settlement` 11, `rule_change` 13,
  `parity` 17, `lockbox` 17, `agent_search` 19, `stop_gap` 21, `intrabar_conflict` 23, `t2_stop` 25, `lookahead_indicator` 27, `margin_call` 29. They were picked so that the realised noise of
  the realistic path and the significance of the best grid point are not borderline; the
  robustness run below shows the verdicts do not depend on that choice.
- Versions are recorded in every record. Mode is `measured` where we ran the framework.
- Not run, and why: backtesting.py is single-instrument, so the multi-asset traps are `n/a`;
  Nautilus' survivorship, Qlib's same-bar/survivorship/settlement and zipline's
  fundamentals traps are not expressible idiomatically or were not attempted (the reason is in
  each record).

## Robustness over seeds

`vietquant trapbench robustness --seeds 1-20` runs every trap on seeds 1 to 20 (each seed
replaces the trap's default seed). Measured 2026-11-27, 208 s; exit status 0:

| trap | VietQuant caught | max abs(VietQuant - oracle) | naive missed |
|---|---:|---:|---:|
| `same_bar` | 20/20 | 0 | 20/20 |
| `search` | 20/20 | - | 20/20 |
| `survivorship` | 20/20 | 0 | 20/20 |
| `announcement_lag` | 20/20 | 0 | 20/20 |
| `limit_lock` | 20/20 | 0 | 20/20 |
| `settlement` | 20/20 | 0 | 20/20 |
| `rule_change` | 20/20 | 0 | 20/20 |
| `parity` | 20/20 | - | 20/20 |
| `lockbox` | 20/20 | - | 20/20 |
| `agent_search` | 20/20 | - | 20/20 |
| `stop_gap` | 20/20 | 0 | 20/20 |
| `intrabar_conflict` | 20/20 | 0 | 20/20 |
| `t2_stop` | 20/20 | 0 | 20/20 |
| `lookahead_indicator` | 20/20 | - | 20/20 |
| `margin_call` | 20/20 | 0 | 20/20 |

"Naive missed" counts the seeds on which the inflated path is outside the tolerance of the truth
(or falsely reports `significant`, fills past a refusal, and so on). The gap to the oracle is
`0` (below printing precision) on the numeric traps; `-` marks categorical traps. `--json` gives
the per-trap `failed_seeds` (all empty).

## Reproduce

```bash
vietquant trapbench run --json                 # VietQuant and the naive baseline on all fifteen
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

The search trap needs the `fast` extra (`pip install "vietquant[fast] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.3.2"`). The tests are
`tests/test_trapbench.py`: determinism per seed, the oracle against hand-computed micro cases,
every trap caught on VietQuant and missed by the naive path, and the export format; `tests/test_trapbench_realism.py` adds hand-computed micro cases for the five realism oracles and a sweep of seeds 1 to 20.

## Limits

The worlds are synthetic and small, chosen to isolate one effect each. The oracle encodes the
*task semantics*; a different but defensible reading of a task (for example, zipline filling at
the next close) shows up as a divergence rather than a verdict about quality. A framework that
passes here can still fail a trap it was not tested on, and `caught` is not a claim about
anything beyond these traps. Results of other frameworks depend on how we wrote their
adapters; read the adapter before disputing a cell, and send a fix.
