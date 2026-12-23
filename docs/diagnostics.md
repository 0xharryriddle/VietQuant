---
description: "Find the layer or component that is slow, failing or misbehaving: probes, vietquant diag, layers doctor, and how to pull a component out with layers deps and layers extract."
---

# Diagnostics, doctor and extraction

Three questions come up when VietQuant runs against a live venue or a long research job: *which layer is slow*, *which component fails*, and *can I take this one piece into another project*. This page answers them with `vietquant.diagnostics` (timings, counters and errors per component, rolled up by layer), `vietquant diag` (run a command with them on, read and compare reports) and `vietquant layers doctor | deps | extract`.

Everything on this page uses the standard library only. Every output below was produced by the command shown, on one run; the durations differ from machine to machine.

## Probes

A *component* is a module name (`vietquant.adapters.hyperliquid`) and an *operation* inside it (`decode`). The layer comes from `vietquant.layers`, so a report names the layer too. A component outside VietQuant (a plugin, another project) is listed under the layer `external`.

```python
from vietquant import diagnostics as diag

diag.enable()                                    # or VIETQUANT_DIAG=1 in the environment
decode = diag.probe("vietquant.adapters.hyperliquid", "decode")   # create once, at module scope
for i in range(1000):
    with decode:                                 # times the block; an exception counts as an error
        pass
    diag.count("vietquant.adapters.hyperliquid", "messages")
diag.gauge("vietquant.adapters.hyperliquid", "feed_lag_ns", 1_800_000)
try:
    with diag.probe("myfeed.parser", "parse"):
        int("x")
except ValueError:
    pass
print(diag.report(top=5))
```

```text
layers (by own time: a probe inside another one is not counted twice)
layer     calls  errors  time      share
engines   1000   0       306.2 us  99.2%
external  1      1       2.4 us    0.8% 

components (top 5 by total time)
layer     component                       operation  calls  errors  total     self      mean    p50<=   p99<=   max   
engines   vietquant.adapters.hyperliquid  decode     1000   0       306.2 us  306.2 us  306 ns  511 ns  511 ns  2.2 us
external  myfeed.parser                   parse      1      1       2.4 us    2.4 us    2.4 us  2.4 us  2.4 us  2.4 us

errors
layer     component      operation  type        count  last message                               
external  myfeed.parser  parse      ValueError  1      invalid literal for int() with base 10: 'x'

counters
layer    component                       metric    value
engines  vietquant.adapters.hyperliquid  messages  1000 

gauges
layer    component                       metric       last     min      max      samples
engines  vietquant.adapters.hyperliquid  feed_lag_ns  1.8e+06  1.8e+06  1.8e+06  1      
```

| Call | Records |
|---|---|
| `with probe:` | duration of the block; an exception is counted as an error of that component and raised again |
| `diag.observe(component, operation, ns)` | a duration measured elsewhere (a queue wait, an exchange round trip) |
| `diag.count(component, metric, n=1)` | a counter: messages, reconnects, gaps, rejects |
| `diag.gauge(component, metric, value)` | the last value with its minimum, maximum and sample count: feed lag, queue depth |
| `diag.record_error(component, operation, error)` | a handled error: a dropped message, a refused order |
| `diag.snapshot()`, `diag.dump(path)`, `diag.load(path)`, `diag.report(data, top=20)` | read what was collected, save it and print it |
| `diag.select(data, layer=, top=)`, `diag.compare(a, b)`, `diag.compare_report(changes)` | filter a report and compare two runs |

How the numbers behave:

- **Quantiles are bucket edges.** Durations go into power-of-two nanosecond buckets, so `p50<=` and `p99<=` are exact to a factor of two (the upper edge of the bucket, never above the maximum seen). `mean`, `total` and `self` are exact.
- **Probes nest.** A probe that runs inside another one, also in another component, counts toward the outer `total` but not toward its `self` time. The per-layer table adds `self`, so each nanosecond is counted once and the shares add up to 100%.
- **Thread safe.** Probes, counters and gauges can be used from any number of threads; a probe keeps a stack of open blocks per thread, so it is re-entrant.
- **Switch between blocks.** `diag.enable()` and `diag.disable()` act on blocks that start afterwards. A block that began while collection was off is not timed.

### What it costs

Collection is off by default. Measured on one machine, minimum over nine runs of 200 000 blocks, Python 3.11:

| | cost per call |
|---|---|
| an empty `with` block (the reference) | 69 ns |
| `with probe:` while off | 69 ns |
| `with probe:` while on | 643 ns |
| `diag.count(...)` off / on | 23 ns / 123 ns |

The test suite asserts that a disabled probe costs at most twice an empty `with` block. In a loop that does real work per iteration (decode a frame, update a book), leave the probes in; put them around a function call, not around single arithmetic operations.

### Where VietQuant places probes

| Component | Operations |
|---|---|
| `vietquant.backtest.engine` | `run`, `strategy.on_bar` (timed per bar; wrapped only while diagnostics are on); counters `bars`, `fills` |
| `vietquant.lab` | `load_data`, `summarize`, `payload` |
| `vietquant.research.search` | `<Sampler>.ask` and `<Sampler>.tell` of every sampler, built in or plugged in |
| `vietquant.cli` | `command <name>`, set by `vietquant diag run` |

The venue adapters, brokers and the live runtime add their own (decode, book sync, reconnects, feed lag, submit to ack latency, rejects, reconciliation mismatches, engine step time, signal computation); see their pages.

## `vietquant diag`

```text
vietquant diag run [--out FILE] [--top N] -- <vietquant arguments>
vietquant diag report FILE [--top N] [--layer L] [--json]
vietquant diag compare A B [--top N] [--json] [--fail-on-regression PERCENT]
```

`diag run` runs the command that follows `--` in this process with diagnostics on, prints the report on stderr when it ends and returns the command's own exit code, so it can sit in front of anything. Save a small backtest as `config.json`:

```json
{
  "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 40, "seed": 1}},
  "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}}
}
```

Run it under `diag run`; the backtest's own summary goes to `summary.json`, the report to the terminal:

```bash
vietquant diag run --out after.json -- lab backtest config.json > summary.json
```

```text
layers (by own time: a probe inside another one is not counted twice)
layer    calls  errors  time       share
agents   1      0       346.98 ms  98.7%
runs     3      0       4.22 ms    1.2% 
engines  41     0       524.5 us   0.1% 

components (top 20 by total time)
layer    component                  operation        calls  errors  total      self       mean       p50<=      p99<=      max      
agents   vietquant.cli              command lab      1      0       351.72 ms  346.98 ms  351.72 ms  351.72 ms  351.72 ms  351.72 ms
runs     vietquant.lab              summarize        1      0       3.45 ms    3.45 ms    3.45 ms    3.45 ms    3.45 ms    3.45 ms  
engines  vietquant.backtest.engine  run              1      0       524.5 us   367.2 us   524.5 us   524.5 us   524.5 us   524.5 us 
runs     vietquant.lab              load_data        1      0       497.5 us   497.5 us   497.5 us   497.5 us   497.5 us   497.5 us 
runs     vietquant.lab              payload          1      0       265.5 us   265.5 us   265.5 us   265.5 us   265.5 us   265.5 us 
engines  vietquant.backtest.engine  strategy.on_bar  40     0       157.3 us   157.3 us   3.9 us     4.1 us     55.6 us    55.6 us  

counters
layer    component                  metric  value
engines  vietquant.backtest.engine  bars    40   
engines  vietquant.backtest.engine  fills   4    
diagnostics written to after.json
```

The `agents` row is the command line itself: the time of the process that no probe below it explains (parsing, imports, printing). The engine ran 40 bars in 524 µs, of which the strategy took 157 µs.

`diag report` prints a saved file again, for one layer with `--layer` (any layer id, or `external`), or as JSON:

```bash
vietquant diag report after.json --layer engines
```

```text
layers (by own time: a probe inside another one is not counted twice)
layer    calls  errors  time      share 
engines  41     0       524.5 us  100.0%

components (top 20 by total time)
layer    component                  operation        calls  errors  total     self      mean      p50<=     p99<=     max     
engines  vietquant.backtest.engine  run              1      0       524.5 us  367.2 us  524.5 us  524.5 us  524.5 us  524.5 us
engines  vietquant.backtest.engine  strategy.on_bar  40     0       157.3 us  157.3 us  3.9 us    4.1 us    55.6 us   55.6 us 

counters
layer    component                  metric  value
engines  vietquant.backtest.engine  bars    40   
engines  vietquant.backtest.engine  fills   4    
```

`diag compare A B` shows, per component, what changed from run A to run B: total time, the ratio of mean times, the p99 bucket edge and the error counts, with the biggest increase in total time first, then the counters that changed. A component present in one run only is marked `new` or `gone`. Here run A used 30 bars and run B 40:

```bash
sed 's/"periods": 40/"periods": 30/' config.json > short.json
vietquant diag run --out before.json -- lab backtest short.json > /dev/null 2>&1
vietquant diag compare before.json after.json --top 6
```

```text
components (top 6 by change in total time, run A -> run B)
layer    component                  operation        state  total A    total B    change     mean   p99<= A    p99<= B    errors A->B
runs     vietquant.lab              summarize        both   2.73 ms    3.45 ms    +726.7 us  x1.27  2.73 ms    3.45 ms    0->0       
runs     vietquant.lab              load_data        both   352.8 us   497.5 us   +144.8 us  x1.41  352.8 us   497.5 us   0->0       
engines  vietquant.backtest.engine  run              both   450.7 us   524.5 us   +73.8 us   x1.16  450.7 us   524.5 us   0->0       
runs     vietquant.lab              payload          both   219.7 us   265.5 us   +45.8 us   x1.21  219.7 us   265.5 us   0->0       
engines  vietquant.backtest.engine  strategy.on_bar  both   123.9 us   157.3 us   +33.5 us   x0.95  57.6 us    55.6 us    0->0       
agents   vietquant.cli              command lab      both   357.06 ms  351.72 ms  -5.35 ms   x0.99  357.06 ms  351.72 ms  0->0       

counters that changed
layer    component                  metric  A   B   change
engines  vietquant.backtest.engine  bars    30  40  +10   
engines  vietquant.backtest.engine  fills   3   4   +1    
```

The strategy's mean time per bar barely moved (`x0.95`); its total grew because there were more bars. Compare mean times, not totals, when the amount of work differs. `--fail-on-regression PERCENT` exits 1 when a component's mean time grew by more than that or when it has more errors, for a CI step that compares a run with a stored baseline. The p99 columns move in factors of two (see above), so use `mean` for small changes.

## `vietquant layers doctor`

```text
vietquant layers doctor [--layer L] [--no-selftest] [--strict] [--json]
```

For each layer, in order, `doctor`:

1. imports every module of the layer and reports each failure with its module, layer and the first line of the error;
2. loads every component of every slot of the layer, so a broken entry point or a missing target shows up;
3. calls `selftest()` on every loaded component that defines it (offline) and reports the problems it returns.

A layer above the profile's top layer, and a component the profile switches off, are reported as `off`, not as failed (see [Layers and slots](layers.md)). A module that needs a third-party package which a `pyproject.toml` extra provides (`numpy` for `fast`, `gymnasium` for `rl`) and which is not installed is `skipped`, with the extra named; `--strict` counts it as a failure. The exit code is 1 when anything failed. On the core install, with no extras:

```bash
vietquant layers doctor
```

```text
1  foundation  ok     modules 53/53  components 0/0  selftests 0/0
2  data        ok     modules 39/39  components 17/17  selftests 0/0
3  models      ok     modules 131/131  components 273/273  selftests 0/0
4  engines     ok     modules 263/274 (11 skipped)  components 188/188  selftests 4/4
     skip vietquant.fast._kernel: needs numpy (extra fast/jit/ml)
     skip vietquant.fast._np: needs numpy (extra fast/jit/ml)
     [...]
     skip vietquant.rl.gym: needs gymnasium (extra drl/rl)
     skip vietquant.rl.tabular_q: needs numpy (extra fast/jit/ml)
5  runs        ok     modules 93/93  components 0/0  selftests 0/0
6  cards       ok     modules 88/88  components 90/90  selftests 0/0
7  agents      ok     modules 126/126  components 135/135  selftests 0/0
ok: every module imports, every component loads, every selftest passes
```

(The `[...]` stands for seven more `skip` lines. With `numpy` installed, only three modules are skipped.) A failing selftest is reported with the component and what it returned:

```text
4  engines     failed modules 263/274 (11 skipped)  components 189/189  selftests 4/5
     FAIL selftest  cost_models:demo_venue: book checksum differs from the vector in the fixture; decoded 3 of 4 messages
     [...]
1 problem(s) found
```

### The `selftest()` contract

A venue provider or broker class defines a `staticmethod` that runs offline, with no network, no clock and no credentials, and returns a list of problems; an empty list is healthy:

```python
class MyVenue:
    @staticmethod
    def selftest() -> list[str]:
        problems = []
        if decode(FIXTURE) != EXPECTED:
            problems.append("decoded fixture differs from the recorded events")
        return problems
```

A `selftest()` that raises is reported as a failure with the first line of the exception; one that returns anything but a list of strings is reported as a failure too. `doctor` reaches a component through its slot (for example `providers`), so the class must be registered there.

## `vietquant layers deps` and `extract`

Every component can be pulled out and plugged into another project, because a layer imports only itself and the layers below it. `deps` tells you what you would be taking; `extract` takes it.

```bash
vietquant layers deps vietquant.rates.bonds
```

```text
vietquant.rates.bonds (models): 4 modules, 2056 lines in 4 files
imports at module level (what an import runs):
  vietquant.layers                             foundation    884 lines
  vietquant.numerics.roots                     foundation    146 lines
  vietquant.plugins                            foundation    419 lines
  vietquant.rates.bonds                        models        607 lines
  vietquant                                    foundation      0 lines  [generated empty __init__]
  vietquant.numerics                           foundation      0 lines  [generated empty __init__]
  vietquant.rates                              models          0 lines  [generated empty __init__]
imported inside functions, not copied unless --deferred: vietquant.backtest.executors, vietquant.backtest.framework, vietquant.backtest.nested, vietquant.backtest.pipeline, vietquant.backtest.statarb, vietquant.backtest.strategy, vietquant.distribution, vietquant.fund.strategies, and 3 more
  following those too adds 91 modules and 48428 lines (--json lists them)
third-party:
  numpy            guarded   extra 'fast', 'jit', 'ml' (numpy>=1.26,<3)
layers touched: foundation (3), models (1)
```

`needed` is `required` for an import that runs when the module is imported, `guarded` for one inside `try: ... except ImportError`, and `deferred` for one inside a function. The extra and the requirement string come from the optional dependencies of `pyproject.toml`.

The closure follows what the module imports at module level, with these rules:

- Importing `vietquant.a.b` first runs `vietquant/__init__.py` and `vietquant/a/__init__.py`, and those normally import their whole package. The copy therefore gets an **empty** `__init__.py` for each package, so the root's lazy exports and a package's re-exports do not drag in everything.
- A package keeps its **real** `__init__.py` only when the closure takes a name from it (`from vietquant.numerics import inv`), or from the root (`from vietquant import Bar`: the root stays lazy and the module that defines the name is added).
- Imports inside functions are listed, and copied only with `--deferred`: they run only when that feature is used.
- `if TYPE_CHECKING:` imports are not followed; a literal `import_module("vietquant.x")` is.

```bash
vietquant layers extract vietquant.diagnostics vietquant.stats.arima vietquant.rates.bonds --out /tmp/dd/vq
```

```text
copied 18 files (7376 lines) and 3 empty __init__.py to /tmp/dd/vq
source: vietquant 0.4.0, commit 6b53a1477e51 (modified); see MANIFEST.json
optional (inside functions): numpy>=1.26,<3
not copied (imported inside functions): 12 modules; pass --deferred to copy them
  ok   import vietquant.diagnostics in python -I
  ok   import vietquant.stats.arima in python -I
  ok   import vietquant.rates.bonds in python -I
```

`vq/vietquant/...` holds the copy, and `vq/MANIFEST.json` the source version and commit (and whether the copied files were modified), every file with its `sha256`, line count and origin, the third-party requirements (`requirements` are needed to import, `optional_requirements` only inside functions) and the modules that were not copied. Then `extract` imports each requested module in a fresh interpreter, `python -I` with only the standard library and the output directory on `sys.path`; a module that needs a third-party package is retried with the environment's packages and reported with the package it needs. Exit code 1 when an import fails. Use it from the other project by putting `vq` on `sys.path`:

```bash
cd /tmp && python3 -I -c "
import sys; sys.path.insert(0, '/tmp/dd/vq')
from vietquant.rates.bonds import FixedCouponBond, dirty_price
print(round(dirty_price(FixedCouponBond(0.06, 7.0), 0.05), 4))
"
```

```text
105.8455
```

`--force` replaces an earlier extraction in the same directory (only one that has a `MANIFEST.json` of this tool). Extracting `vietquant.diagnostics` alone gives one file and works without `vietquant.layers`; every component is then reported under the layer `external`.

### Keeping a component portable

`layers deps` is also the way to see that a component stayed small. A venue component should split into a **sans-IO core** (decoding, book sync, signing, risk checks; no network, no `asyncio`, no clock reads, no globals besides constants) and a thin I/O shell. The core imports only the standard library, `vietquant.core`, `vietquant.runtime.events`, `vietquant.numerics`, `vietquant.diagnostics` and its own sibling modules, and then `vietquant layers extract` of the core is a handful of files with no third-party requirement.

## Limits

- Diagnostics are per process. `diag run` covers the command it runs in-process, not the subprocesses that command starts, and probes in other processes (workers, a Rust hot path) report through their own process.
- Quantiles are bucket edges, exact to a factor of two; use mean and total time for finer changes.
- `doctor` imports every module of the process it runs in, so side effects of an import happen. It does not start a network connection; `selftest()` must not either.
- `deps` and `extract` read `import` statements. A module name built at run time is not visible to them, and neither is a data file a module opens next to its source; the verification import catches the first kind only when the import runs at import time.
