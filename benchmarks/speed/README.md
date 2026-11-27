# Speed comparison with other frameworks

Measures VietQuant against backtrader, backtesting.py, NautilusTrader and vectorbt on the same
seeded synthetic daily OHLCV data. Nothing here ships in the wheel and nothing here is a
dependency of VietQuant: the other frameworks live in a separate virtual environment.

| file | role |
|---|---|
| `make_data.py` | exports the three CSV datasets once (`data/`, git-ignored) |
| `bench_vietquant.py` | times VietQuant (repo environment); also holds the shared timing helpers |
| `bench_external.py` | times the other frameworks (external environment), cross-checks them against VietQuant, writes `results/<date>.json` and `.md` |
| `results/` | `raw-<date>-vietquant.json` (VietQuant timings) and the merged `<date>.json` / `<date>.md` |

## Workloads

- **(a) event-driven, one run.** SMA(10)/SMA(50) crossover on the close, long 100 shares while
  the fast average is above the slow one, flat otherwise. The decision is made at the bar close
  and the market order fills at the next bar's open. Zero commission, zero slippage,
  100,000,000 starting cash (so cash never limits a position). Shapes: 1 symbol x 10,000 bars
  and 50 symbols x 2,520 bars.
- **(b) vectorised sweep.** The same crossover over 120 (fast, slow) pairs
  (10 fast values 5..50 x 12 slow values 60..200) on 1 symbol x 5,000 bars: `vietquant.fast.sweep` against
  `vectorbt.Portfolio.from_signals`.

Protocol: one warm-up run, then 5 timed runs. Reported: best of the first 3, and median of all 5.
Only the run is timed; CSV loading and framework-specific conversion are recorded separately
as `load_seconds` / `convert_seconds` in the JSON. Seeds are fixed in `make_data.py`.

## Reproduce

Run from the repository root. The external environment needs vectorbt, backtrader, backtesting,
nautilus-trader and pandas/numpy (the results were measured with the versions listed in
`results/<date>.md`); it is not a project dependency.

```bash
DATE=$(date +%F)
EXT=$TMPDIR/vq-ext/.venv/bin/python            # the environment that holds the other frameworks

uv run --locked --no-sync python benchmarks/speed/make_data.py
uv run --locked --no-sync python benchmarks/speed/bench_vietquant.py --date "$DATE"
"$EXT" benchmarks/speed/bench_external.py --date "$DATE"
```

`bench_external.py` needs the `raw-<date>-vietquant.json` of the same `--date`. Use
`--only backtrader|backtesting|nautilus|vectorbt` (repeatable) for a subset and `--dry` to print
the table without writing files. Run on an otherwise idle machine: the load average at the start
and the end is recorded in the JSON, and results taken under load are noisy.

## Fairness rules and the cross-check

- Every framework gets the same signal and the same fixed size. Workload (a) is cross-checked:
  entry count, exit count and final equity must equal VietQuant's (tolerance 1.0 on 100,000,000,
  float rounding only). The result table prints the outcome per framework.
- Shortcuts that are needed to get identical signals are documented in the code:
  backtesting.py compares exact integer sums (pandas' rolling mean flips exact ties) and has
  zero-filled warm-up values (it would otherwise delay the first entry by one bar); NautilusTrader
  fills market orders at the close of the triggering bar, so fills are driven by one open quote
  per bar and a 2 h order latency to land on the next open.
- Workload (b) cannot match to rounding: the two frameworks size an entry differently (VietQuant
  uses equity / close of the signal bar, vectorbt cash / open of the fill bar). Entry counts are
  compared per pair and each framework's final equity is checked against an untimed float64
  reference of its own sizing rule.
- VietQuant is also timed with its built-in `SmaCrossover` (95% of equity sizing). That row is
  timing only and is excluded from the cross-check.
- The VietQuant strategy keeps running sums of the last 10 and 50 closes (exact `Decimal`,
  updated in O(1) per bar via `Context.view`), the way a user who cares about speed would write
  it; backtesting.py precomputes its indicators with pandas, backtrader and NautilusTrader use
  their own incremental indicators. It is a comparison of each framework's idiomatic fast path,
  not of identical code. The same rule recomputed from `ctx.history` on every bar is timed as a
  third VietQuant row ("ctx.history each bar", timing only; trades identical to the main row).
- `golden_engine.py` is not a benchmark: it digests full `BacktestResult`s of the event engine over
  840 configurations. Run it before and after an engine or strategy change and `cmp` the outputs.

## Stops, brackets, stop sweeps and optimisation (second benchmark set)

Four additional scenarios compare the order-driven fast engine, the event engine's conditional
orders and `research.optimize` with vectorbt, backtrader, backtesting.py and Optuna. They reuse the
timing protocol above (one warm-up, five timed runs, best of the first three, median of five) and
the existing datasets.

| file | role |
|---|---|
| `stops_common.py` | data loading, signals and stop/target levels shared by every framework (NumPy only); the signals are computed once, outside every timed region |
| `bench_stops_vietquant.py` | times VietQuant (repo environment); writes `results/stops-raw-<date>-vietquant.json` |
| `bench_stops_external.py` | times vectorbt, backtrader and backtesting.py, cross-checks them against the raw VietQuant output, writes `results/stops-<date>.json` and `.md` |
| `bench_stops_optimize.py` | `research.optimize` TPE against Optuna TPE in one interpreter; writes `results/stops-optimize-<date>.json` and `.md` |
| `check_stops_parity.py` | untimed: classifies every trade on which the fast engine and vectorbt disagree on the stop grids (stops only); exits 1 if any is not the documented gap-through-target case |

Scenarios:

1. **`from_signals` with stops, one run.** SMA(10) > SMA(50) crossover entries/exits, fixed 100
   shares, zero costs, 1,000,000,000 cash. Cases: stop-loss 3% + take-profit 5%; the same with the
   signal exits removed ("stops only"); trailing stop 4% + take-profit 5%. Shapes 1 x 5,000 and
   50 x 2,520 bars. VietQuant `fast.from_signals(..., size_type="amount", stops=StopSpec(...),
   engine="numpy" | "numba")` (the compiled engine needs numba: `uv run --with numba`)
   against `vectorbt.Portfolio.from_signals(sl_stop, tp_stop, sl_trail=True)` with
   `stop_entry_price="fillprice"`.
2. **Stop grid.** 10 x 10 = 100 and 25 x 40 = 1,000 (sl, tp) pairs on 1 x 5,000 bars. VietQuant:
   one `from_signals` call with `StopSpec(sl=[P], tp=[P])`, and `fast.sweep("sma_crossover",
   {sl, tp})` with `workers=1, 4, 10` (process pool). vectorbt: entries tiled to one column per
   pair, `sl_stop`/`tp_stop` as arrays (the tiling is inside the timed run). `fast.sweep` has no
   compiled engine (its `engine` argument only chooses serial/thread/process/auto workers), so the
   numba rows are `from_signals` calls with a stop axis.
3. **Event engine bracket orders.** Long 100 shares at the next open after each SMA up-cross while
   flat, with a stop at `round(close * 0.97, 2)` and a target at `round(close * 1.05, 2)` of the
   decision bar, no signal exit. VietQuant `ctx.bracket(stop=, target=)`; backtrader
   `buy_bracket(exectype=Market, stopprice=, limitprice=)`; backtesting.py `buy(size, sl=, tp=)`.
   Shapes 1 x 10,000 and 50 x 2,520 (backtesting.py as 50 independent runs, PnL summed).
4. **Optimiser overhead.** `research.optimize(fn, space, sampler={"name": "tpe", "n_startup": 10})`
   against `optuna.samplers.TPESampler(n_startup_trials=10)`, same space and objective, serial.
   Objectives: a closed-form 5-parameter function (sampler overhead dominates) and a fast-engine
   backtest (4 parameters, milliseconds per trial). Reported: total wall time, ms per trial,
   objective time and the remainder (sampler overhead). Best values per seed are recorded but are
   not a quality claim.

### Reproduce

Run from the repository root. Install the competitors into a throwaway environment, never into the
project:

```bash
DATE=$(date +%F)
uv venv --python 3.12 /tmp/vq-ext2 && uv pip install --python /tmp/vq-ext2/bin/python \
    vectorbt backtrader backtesting optuna
EXT=/tmp/vq-ext2/bin/python

uv run --locked --no-sync python benchmarks/speed/bench_stops_vietquant.py --date "$DATE"
"$EXT" benchmarks/speed/bench_stops_external.py --date "$DATE"
PYTHONPATH=src "$EXT" benchmarks/speed/bench_stops_optimize.py --date "$DATE"
PYTHONPATH=src "$EXT" benchmarks/speed/check_stops_parity.py            # or: ... check_stops_parity.py numba

# engines of the VietQuant side (re-runnable independently of the competitors)
uv run --locked --no-sync --with numba python benchmarks/speed/bench_stops_vietquant.py --date "$DATE" --engine numpy
uv run --locked --no-sync --with numba python benchmarks/speed/bench_stops_vietquant.py --date "$DATE" --engine numba --only fs --only sweep
```

`--engine numba` writes `results/stops-raw-<date>-vietquant-numba.json` (cold first-call compile time
and `matches_numpy`, an exact trade/PnL comparison with the NumPy-engine file of the same date, are
recorded in it); `bench_stops_external.py` merges only the NumPy-engine file.

`--only fs|sweep|event` (repeatable) restricts the VietQuant script; `--only
vbt-fs|vbt-sweep|backtrader|backtesting` the external one (`--dry` prints without writing).
vectorbt compiles with numba on its first call; the first call in the process is timed once and
kept as `cold_first_call_seconds` in the JSON and is not part of the table (the warm-up absorbs it).
Run on an otherwise idle machine; the load average at start and end is in the JSON.

### Parity checks and known semantic differences

- **vectorbt, `from_signals`:** trade lists are compared as `(symbol, entry bar, exit bar)` sets and
  exit prices per trade; the PnL difference is reconciled against the summed exit-price differences
  of matching trades (`pnl_difference_unexplained` is float rounding, about 1e-6 on 1e9 cash).
  Sizing is a fixed 100 shares on both sides so the engines' equity-based sizing rules do not
  enter. Stop-loss + take-profit: identical entry and exit bars. Difference 1: when a signal exit
  and a stop trigger on the same bar, VietQuant fills the signal exit at the open (market order
  first), vectorbt fills at the stop price; "stops only" removes the overlap and agrees exactly.
  Difference 2: a trailing stop in VietQuant starts from the entry *bar's* high, vectorbt's
  from the entry price and later bars only (a pure-NumPy replay of the second rule reproduced all
  62 vectorbt exit bars on 1 x 5,000); vectorbt also has no combined stop-loss + trailing stop in
  the open-source `from_signals`, so the trailing case pairs `tsl` with `tp`. Difference 3: a bar
  that opens at or beyond the take-profit and also reaches the stop fills the target at the open in
  VietQuant (repository contract) and the stop in vectorbt; `check_stops_parity.py` shows these are
  the only disagreeing trades on the stop grids.
- **Stop grid:** per-set trade counts and PnL are compared to vectorbt's.
  `fast.sweep` sizes entries by equity (`gross=1.0`), so its row is timing only.
- **Event engines:** fills `(symbol, bar, signed quantity, price)` are compared one by one. backtesting.py
  evaluates a new trade's stop and target on the entry bar itself, VietQuant and backtrader from the
  next bar (the repository's conditional-order contract); the parity column counts those trades.
