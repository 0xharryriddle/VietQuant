# Parameter search and walk-forward optimisation

`vietquant.research.search` (spaces, samplers, objectives), `vietquant.research.optimize`
(`optimize`, `walk_forward_optimize`, evaluators, cache), `vietquant.research.splitter`
(`Splitter`) and `vietquant.fast.sweep` (grid/random sweeps) search strategy parameters. All
runtime code is stdlib only; NumPy is used when installed (GP sampler, fast engine).
Record every evaluation in a [`Study`](studies.md). DSR uses the recorded trials, PBO the
aligned cohort; check `eligibility` first. Lab searches fix `analysis.periods_per_year` (inferred
once from the whole timeline when the config has none, so every window shares it) and
`analysis.risk_free` before ranking. Sharpe and Sortino use that hurdle in train and test
windows, not in the stitched equity. A macro series must cover every period to rank a
candidate. A lab config is scored as `lab.run_backtest_config` runs it: its `exits`, `regime`
gate and `macro` feed apply to every evaluation, so the score of the config's own parameters is
the lab's Sharpe ratio. Every result-cache key carries `SCORING_VERSION` (now 3), which changes
whenever the same config and data would score differently, so scores cached by an older version
are not reused.

## Spaces

```python
from vietquant.research.search import Space, Int, Float, Categorical

space = Space(
    {"fast": Int(3, 30), "slow": Int(20, 120, step=5), "mode": Categorical(["a", "b"]),
     "lr": Float(1e-4, 1e-1, log=True)},
    conditions=["fast < slow"],          # expression or callable params -> bool
    pairs=[("fast", "<", "slow")],       # (a, op, b), op in < <= > >= != ==
    derived={"exit": "fast * 2"},        # computed after sampling: tied parameters
)
space.grid(points=3)                     # feasible Cartesian product
```

* `Int(low, high, step=1, log=False)`, `Float(low, high, log=False, step=None)`,
  `Categorical(choices)`; a plain list is categorical.
* Conditions/derived expressions allow operators, comparisons and `abs min max round int float
  sqrt log exp floor ceil` only (`%` and `*` refuse strings and lists). Infeasible draws are
  rejected (`max_tries`, default 1000, clamped to 10,000).
* A grid is sized before it is enumerated and refused above 100,000 points (a dimension with
  `points` never builds its full range); inside `optimize` the search `timeout` also stops the
  draw and grid loops.
* `Space.from_spec(json)` accepts `{"fast": {"type": "int", "low": 3, "high": 30}, ...}` or
  `{"params": {...}, "conditions": [...], "pairs": [...], "derived": {...}}` (the CLI format).

## Samplers

`make_sampler(name_or_dict_or_instance)`; every sampler is seeded and *maximises* scores.

| name | notes |
|---|---|
| `grid` | Cartesian product, first key slowest; `points`, `shuffle`; stops when exhausted |
| `random` | iid uniform draws |
| `lhs` | Latin hypercube: one point per stratum per dimension |
| `halving`, `hyperband` | multi-fidelity; budget = fraction of the data prefix; `n_trials` = total evaluations; `eta`, `min_budget` |
| `tpe` | Parzen estimators (`n_startup`, `gamma`, `n_candidates`, `batch_size`) |
| `gp` (`bayes`) | exact GP + expected improvement; `backend="auto"/"numpy"/"python"`, `batch_size` (kriging believer) |
| `genetic` | tournament selection, uniform crossover, Gaussian mutation |
| `cmaes` | separable (diagonal) CMA-ES |

Adaptive samplers propose `batch_size` points per round (default 1), independent of the number
of workers, so parallel runs equal serial runs. The GP's NumPy and pure-Python backends agree
only to rounding; results are reproducible per backend.

## Objectives

`make_objective(spec, min_trades=None)`: a metric name from the backtest summary (`sharpe`,
`sortino`, `calmar`, `cagr`, `total_return`, `max_drawdown`, `profit_factor`, `win_rate`,
`expectancy`, `trades`, ...; `volatility`-like metrics are minimised, `"-name"` flips
direction), a loss name, or a callable `metrics -> float`. Losses (defined here, inspired by
freqtrade hyperopt; formulas are not byte-compatible): `sharpe`, `sortino`, `calmar`,
`only_profit` (total return), `max_drawdown` (minus depth), `max_drawdown_relative`
(`total_return / max(|max_drawdown|, 1e-4)`), `profit_drawdown` (`total_return - multiplier *
|max_drawdown|`), `multi_metric` (`weights` dict), `expectancy`, `profit_factor`,
`trade_count_normalised` (`base` metric times `min(1, trades / optimal_total)`, unusable below
`min_trades`, default 5). Unusable results (`None`/non-finite) never become the best.

## optimize

```python
from vietquant.research.optimize import optimize
from vietquant.research.search import Space, Int

config = {
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 300, "seed": 5}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
}
space = Space({"fast": Int(3, 15), "slow": Int(16, 60)})
result = optimize(config, space, sampler="tpe", n_trials=20, objective="sharpe", seed=1)
print(result.best_params, result.n_trials)
```

`optimize(config, space, *, sampler, n_trials, objective, workers=1, engine=None, study=None,
seed=0, cache=None, timeout=None, base_dir=None, fingerprint=None, min_trades=None,
window=None) -> OptimizeResult`.

* `config`: a lab backtest config (a bare parameter name sets `strategy.params.<name>`, a
  dotted name such as `"costs.bps"` sets that path; `data` cannot be searched), a
  `FastEvaluator`, or a callable `fn(params[, budget][, window]) -> float | mapping`. A mapping
  may hold metrics and `returns`; a float is the metric `value`.
* `workers > 1` fans evaluations out to a persistent process pool. The default
  `engine="auto"` times the first evaluation and stays serial unless the remaining work is long
  enough to repay the pool start-up; `engine="process"` always uses the pool (callables must be
  module-level), `engine="thread"` threads. Results equal the serial run exactly (tested). See
  "When do workers help?" below.
* `study`: every trial, cache hits and repeated points included, is recorded (`kind="sweep"`,
  `source="optimize:<sampler>"`). Parameter sets the engine rejects as invalid are counted in
  `n_invalid` but not recorded (they have no returns). A scalar-only callable cannot be recorded.
  Trials of a lab config store the [data fingerprint](studies.md#python) of the bars searched;
  `FastEvaluator` and callable trials store none.
  On a sealed study the search sees only the bars before the lockbox, like
  `lab.run_backtest_config(..., study=)`: the default window ends at the seal and a `window`
  that reaches it is refused. Only a lab config or a `FastEvaluator` whose panel has market
  timestamps can be cut there; a callable, a custom `Evaluator` or a panel with row-number
  timestamps (`Panel.from_arrays` without `ts_ns`) is refused before anything runs.
* A lab config evaluated on a window that ends before the data (a `window`, a walk-forward
  train or test window) does not learn what happens to a listing after the window's last bar:
  a delisting, payoff or ticker change dated later is not applied, as in the research view of a
  sealed study ([studies](studies.md)). A window that reaches the end of the data settles a
  later delisting at its last bar, as any run does.
* `cache`: `True` (memory), a path (JSON lines) or `ResultCache`; the key is the applied config,
  budget, window, whether trade statistics were computed (an objective such as
  `profit_factor` needs them) and a data fingerprint. A Python function is not identified by
  its name: a callable needs `fingerprint=`, which must change when the function does, and a
  `FastEvaluator` with a signal function caches only with `signal_fingerprint=` (without it
  each parameter set is still evaluated once per search, but nothing is stored). A lab config's
  `corporate_actions.path`, `universe.listings_file` and `universe.memberships_file` files are
  keyed by their SHA-256 (the path resolved against `base_dir`, as the engine resolves it), so
  editing a file misses and an unchanged file hits. Any other file a config names
  (`statuses.path`, `*_file` strategy parameters, intrabar `detail` bars) is not
  identified by the key: those evaluations are never stored in or served from the cache. On a
  sealed study a cached result is reused only if it ends before the seal. Lab searches take a fresh snapshot of
  the configured bars per search, including when the same evaluator is used again. Workers
  use that snapshot. Keep auxiliary files unchanged while a search runs.
* `timeout`: no new evaluation starts after the deadline; `timed_out` is set.
* Result: `best_params, best_score, best_metrics, trials, table(), to_dict()`, counts
  `n_trials, n_evaluated, n_cached, n_invalid, n_recorded`.

`FastEvaluator(prices, signal, fixed=None, costs_bps=..., ...)` runs a fast-engine signal; any
`fn(panel, **params)` returning `(T, N)` weights works. Without `periods_per_year` it infers the
clock from the panel's market timestamps; a panel stamped with row numbers gets 252, and so do
daily bars on every day of the week, since a panel does not say whether its bars are real: they
also raise a `UserWarning` (pass 365 for a market that trades every day, 252 for calendar-day
synthetic bars). A lab config's evaluator knows its data source and gives real daily bars on
every day of the week 365.

## Walk-forward optimisation

```python
from vietquant.research.optimize import walk_forward_optimize
from vietquant.research.splitter import Splitter

wf = walk_forward_optimize(config, space, Splitter.rolling(160, 60),
                           sampler="random", n_trials=8, seed=1)
print(wf.selection_percentile, wf.oos_metrics["sharpe"], wf.stability["fast"]["stability"])
```

`Splitter.rolling(train, test, step=None, purge=0, embargo=0, anchored=False)`,
`Splitter.expanding(initial, test, step=None, ...)`, `Splitter.calendar(freq, train_periods,
test_periods, step_periods=None, ...)` with `freq` in week/month/quarter/year (UTC dates);
`.split(n_or_timestamps)` returns `Fold(index, train, test)` half-open index windows and
`Fold.warm`. `purge` trims the train end, `embargo` skips bars before the test window.

For each fold the search runs on the train window only (seed derived per fold); the winner runs
over train+test (warm indicators) and only test-bar returns are kept and stitched
(`oos_returns`, `oos_timestamps`, `oos_equity`, `oos_metrics`). With `rank_candidates=True` every
distinct candidate is also run on the test window; `selection_percentile` is the winner's
mid-rank among them (about 0.5 when selection carries no information). `stability[name]` gives
values, change rate and a 0..1 score per parameter. `test_objective` may use return-based metrics
only. All search trials of all folds are recorded in `study`; the confirmation runs are not.
Callables must accept `window=(lo, hi)`, return `returns` for bars `lo+1..hi-1`, and
`timestamps=` (timeline or bar count) must be given. On a sealed study the folds split only the
bars before the lockbox, with the evaluator rules of `optimize`.

## fast.sweep

`sweep(..., search="grid"|"random", n=None, seed=0, condition=None, workers=1,
engine=None)` (`engine` is `"auto"` when `workers > 1`):
`condition` (callable or expression) filters sets, `search="random"` evaluates a seeded subset
of `n` in grid order, `workers`/`engine` run chunks on threads or processes with rows identical
to serial. Defaults keep the old behaviour. With a sealed `study` the panel must carry market
timestamps (from `MarketData` or `ts_ns=`) and end before the seal; otherwise the sweep is
refused before any set runs. It is not cut for you: sweep `study.research_view(data)`.

```python
import numpy as np
from vietquant.fast import Panel, sweep

close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, (300, 2)), axis=0))
panel = Panel.from_arrays(close, close, ["A", "B"])
res = sweep(panel, "sma_crossover", {"fast": [3, 5, 8, 13], "slow": [10, 20, 40]},
            condition="fast < slow", search="random", n=6, seed=1)
print(res.n_trials)
```

### Simulation engine (`sim_engine`)

`sweep(..., sim_engine="numpy"|"numba"|"auto")` and `FastEvaluator(..., sim_engine=...)` choose
the simulator; `engine` (above) only distributes chunks over workers. `"numpy"` (default) is
the dense engine, or the order-driven NumPy core when stops are present. `"numba"` runs every
set through the compiled order-driven kernel (install the `jit` extra: `pip install
"vietquant[jit] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`; without it a clear error names the extra); `"auto"` uses numba when
installed. Rows equal the NumPy path to 1e-12 relative on equity (tested, including
`workers > 1`), but are not bit-identical to `"numpy"` runs of plain weights (different
summation order); with a fixed `sim_engine` they are bit-identical across `workers`/`engine`.

### Stop parameters

Grid keys `sl`, `tp`, `tsl`, `tsl_activation` and `time_bars` are exit rules, not signal
parameters. Each set gets its own entry of a `StopSpec` and the chunk runs through the
order-driven core, so a set equals `fast.backtest(..., stops=StopSpec(...))` with the same
values (tested); `stops=StopSpec(delta="absolute")` or static scalar rules apply to every set and
`tradable=` passes a tradability mask. Stops need a Panel built with `high`/`low`. Invalid stop
values raise naming the set, or are skipped with `skip_invalid=True`. `FastEvaluator` accepts
the same keys in `optimize`/`walk_forward_optimize` spaces (and `stops=` for static rules):

```python
import numpy as np
from vietquant.fast import Panel, sweep

c = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.015, (250, 2)), axis=0))
p = Panel.from_arrays(c, c, ["A", "B"], high=c * 1.01, low=c * 0.99)
res = sweep(p, "sma_crossover", {"fast": [5, 10], "slow": [30], "sl": [0.03, 0.06], "tp": [0.05, 0.1]})
print(res.n_trials)
```

Not modelled in sweeps: `cash_flows`, and batched signals combined with a grid that has no signal
parameter.

## When do workers help?

A process pool costs 0.3-0.5 s to start the first time (interpreter, NumPy and VietQuant
imports); later sweeps in the same process reuse it (pools persist until exit, one per worker
count). The panel is copied once per sweep into shared memory (not pickled per task) and tasks
are sized to about 100 ms or more.

* **`fast.sweep`**: a chunk costs `a + b * n` (a Python loop over orders shared by the chunk, plus
  a per-set part), so one big chunk is far more efficient than many small ones. `engine="auto"`
  stays serial below `2e7` sets x bars x symbols; above it, it runs two small probe chunks,
  fits `a` and `b`, and fans out only if the estimated parallel time is under 75 % of the serial
  time. `engine="process"` always uses the pool, so it loses on small grids; `engine="thread"`
  is much slower than serial for this NumPy path (GIL contention on many small array operations)
  and is only there for evaluators that release the GIL.
* **`sim_engine="numba"`**: the kernel releases the GIL, so `engine="auto"` fans out to threads
  (no start-up, no shared memory) and uses a lower size floor (`5e6` cells). The simulation itself
  is already 7-10x faster than NumPy on 50-symbol stop grids, so what is left to parallelise is
  small: measured gains from workers were 1.1-1.6x (threads and processes were within noise of
  each other), and on small grids serial numba is fastest.
* **`optimize`**: `auto` times the first evaluation. Slow evaluations (lab backtests of seconds,
  large fast panels) benefit; evaluations of a few milliseconds do not. Adaptive samplers
  propose `batch_size=1` by default, which cannot run in parallel: raise `batch_size` (TPE, GP)
  to give workers something to do.
* Gains are bounded by memory bandwidth and the number of physical cores, and by other load on
  the machine: measure with `benchmarks/speed/bench_stops_vietquant.py --only sweep
  --sweep-workers 1,4:auto,4:process`.

Measured (one 10-core arm64 machine, load average 13-20 from other jobs, best of two runs;
indicative only), seconds, serial / `auto` 4 workers / `auto` 8 / `process` 4:

| grid | serial | auto 4 | auto 8 | process 4 |
|---|---|---|---|---|
| 100 sets, 1 symbol x 5,000 bars | 0.10 | 0.10 | 0.11 | 0.23 |
| 1,000 sets, 1 x 5,000 | 0.26 | 0.25 | 0.31 | 0.39 |
| 10,000 sets, 1 x 5,000 | 4.34 | 1.94 | 1.75 | 1.37 |
| 48 sets, 50 x 2,520 | 0.99 | 0.88 | 0.87 | 1.51 |
| 1,000 sets, 50 x 2,520 | 10.73 | 5.05 | 6.68 | 6.04 |

Before this change (fresh pool per call, panel shipped per worker, one task per worker) 4 and 10
workers were slower than serial on 100 and 1,000 sets of 1 symbol (0.31 and 0.48 s vs 0.10 and
0.34 s) and on 42 sets of 50 symbols (0.78 s vs 0.60 s), and 4 threads were 6x slower there.
`auto` now stays serial on small sweeps and 4 processes give 2.2-2.4x on the large ones; 8
workers are not better than 4 here (memory bandwidth and the other jobs on the machine).

Measured with numba 0.68 (same machine, load 10-12, best of two, seconds; `np` = `sim_engine=
"numpy"` serial, `nb` = numba serial, then numba with 4 workers by thread, process and `auto`):

| grid | np | nb | nb thread 4 | nb process 4 | nb auto 4 |
|---|---|---|---|---|---|
| 1,000 sets, 1 x 5,000 | 0.21 | 0.29 | 0.22 | 0.17 | 0.20 |
| 10,000 sets, 1 x 5,000 | 2.24 | 3.03 | 1.59 | 1.17 | 1.46 |
| 48 sets, 50 x 2,520 | 0.54 | 0.06 | 0.06 | 0.07 | 0.06 |
| 1,000 sets, 50 x 2,520 | 8.44 | 1.35 | 1.08 | 0.85 | 0.94 |

On 1 symbol the numba kernel is no faster than NumPy (the time is in signal generation and
metrics, not the simulator); on 50 symbols it is 9-10x faster.

## CLI

`vietquant optimize CONFIG --space SPACE.json --sampler tpe --trials 100 --workers 4
[--objective calmar] [--study DB --study-name NAME] [--wfo TRAIN,TEST[,STEP]] [--anchored]
[--purge N] [--embargo N] [--cache FILE] [--timeout S] [--json]`.

## Limits / not modelled

* Trial counts: a repeated point counts as a trial (cheap via the memo/cache). DSR counts trials
  as independent. Neighbouring parameters are correlated, but their Sharpe ratios then also
  differ little, which lowers the luck benchmark, so the DSR is not conservative on a dense grid
  (see [performance](performance.md)).
* Multi-fidelity budgets are data prefixes; halving's partial-budget trials are recorded too.
* TPE is per-dimension (no joint model); CMA-ES is diagonal; the GP uses an isotropic
  Matern-5/2 kernel with a coarse hyper-parameter grid and a capped history.
* Walk-forward test scores come from stitched return slices, so trade statistics (`trades`,
  `win_rate`) are not available there. Lab data cannot be a search dimension.
* No Sobol sampler or Optuna wrapper.
