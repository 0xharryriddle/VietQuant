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
