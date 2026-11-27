# Trap Bench: external adapters

Grades other frameworks on the exported Trap Bench worlds (not shipped in the wheel). The
specification, the traps and the measured table are in [`docs/trapbench.md`](../../docs/trapbench.md).

```bash
# 1. export the worlds (stdlib only; any interpreter with vietquant)
PYTHONPATH=src python -c "from vietquant.trapbench import export_all; export_all('/tmp/tb')"
#    or: vietquant trapbench export /tmp/tb

# 2. main external venv (python 3.12): vectorbt, backtrader, backtesting, bt, nautilus-trader, pyqlib
$TMPDIR/vq-ext/.venv/bin/python benchmarks/trapbench/run_external.py \
    --traps /tmp/tb --out benchmarks/trapbench/results

# 3. zipline needs its own venv (python 3.11, zipline-reloaded 3.0.4, numpy 1.26, pandas 2.1)
$TMPDIR/vq-zip/.venv/bin/python benchmarks/trapbench/run_external.py \
    --traps /tmp/tb --out benchmarks/trapbench/results --frameworks zipline --merge
```

`results/<date>.json` has one record per framework and trap
`{framework, version, trap, verdict, primary, metric, truth, inflated, tolerance, mode, remarks, metrics}`;
`results/<date>.md` is the table. `mode` is `measured` (the adapter ran the framework) or
`documented` (read from the framework's documentation, not run).

Adapters never import vietquant: they read `bars.csv`, `task.json`, `truth.json` and the side
files of each trap directory. Each uses the framework's default settings and documented idiom;
where custom code could make a framework pass, the record's `remarks` say so but the idiomatic
path is graded. `python benchmarks/trapbench/run_external.py --help` lists the options.

Adapters: `vectorbt`, `backtrader`, `backtesting`, `bt`, `nautilus`, `qlib` (binary-format dump
plus the `Exchange` limit check), `zipline` (custom bundle and calendar), `quantconnect`
(documented only: the MCP server's documented tool list).

Realism traps (`stop_gap`, `intrabar_conflict`, `t2_stop`, `lookahead_indicator`, `margin_call`):
run `run_external.py --only <those ids>`; the results of 2026-11-27 are in `results/2026-11-27.*`.
Use fresh environments (`uv venv /tmp/tb-ext --python 3.12`, `uv venv /tmp/tb-zip --python 3.11`
with `zipline-reloaded "numpy<2"`).
