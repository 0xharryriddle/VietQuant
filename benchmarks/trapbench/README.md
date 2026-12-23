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
`{framework, version, trap, verdict, direction, signed_delta, inflation_share, grading, primary, metric, truth, inflated, tolerance, mode, remarks, metrics}`;
`results/<date>.md` is the table. `mode` is `measured` (the adapter ran the framework) or
`documented` (read from the framework's documentation, not run).

Grading 2 (the rules are in [`docs/trapbench.md`](../../docs/trapbench.md#grading)): `caught`
is within the trap's tolerance of the oracle; a measured `missed` carries a `direction`,
`inflated` (on the naive path's side of the oracle) or `conservative` (on the other side), or
`no_trade`; `n/a` is a task the framework cannot express, a question it gives no answer to (no
significance verdict), or a cell read only from documentation. A documented cell is never a
miss: `_common.record` refuses `missed` with `mode="documented"`. The result files of
2026-11-26 and 2026-11-27 were written under grading 1 (`missed` for every measured miss and
for documented absences) and are kept as they were; `vietquant.trapbench.grading.regrade` reads
a stored record under grading 2 without changing the file.

Adapters never import vietquant: they read `bars.csv`, `task.json`, `truth.json` and the side
files of each trap directory. Each uses the framework's default settings and documented idiom,
with two disclosed exceptions: backtrader runs with `set_checksubmit(False)` (its default is
`True`), and zipline keeps its default commission and slippage while the task has zero costs;
both say so in the `remarks` of every measured record. Where custom code could make a framework
pass, the record's `remarks` say so but the idiomatic path is graded. Each cell is one run on the trap's
default seed, and the install commands below do not pin versions: a rerun can use newer
releases. `python benchmarks/trapbench/run_external.py --help` lists the options.

Adapters: `vectorbt`, `backtrader`, `backtesting`, `bt`, `nautilus`, `qlib` (binary-format dump
plus the `Exchange` limit check, graded at `limit_threshold=0.0665`, the 0.95 x band convention
of Qlib's example configs, with the nominal 0.07 reported too), `zipline` (custom bundle and
calendar), `quantconnect` (documented only: the MCP server's documented tool list).

Realism traps (`stop_gap`, `intrabar_conflict`, `t2_stop`, `lookahead_indicator`, `margin_call`):
run `run_external.py --only <those ids>`; the results of 2026-11-27 are in `results/2026-11-27.*`.
Use fresh environments (`uv venv /tmp/tb-ext --python 3.12`, `uv venv /tmp/tb-zip --python 3.11`
with `zipline-reloaded "numpy<2"`).
