"""Checkpoint sweeps: evaluate several checkpoints over a suite and tabulate the trend.

The checkpoints file is JSON: a list (or ``{"checkpoints": [...]}``) of
``{"label": ..., "model": ..., "base_url": ...}``; the first one is the reference.  Every
checkpoint is evaluated on every benchmark through its own OpenAI-compatible endpoint (a base
URL per checkpoint, or one shared ``--base-url``).  The sweep writes
``<out>/<label>/<benchmark>.json`` for each pair, ``sweep.json`` and ``sweep.md``.  Each cell
of the table shows the mean, the change against the first checkpoint, and whether that change is
significant at 5% after Holm's step-down correction over every change in the table: each change
has the two-sided p-value of :func:`vietquant.evals.compare.compare` (``p_value``: Student's t
with k - 1 degrees of freedom on the paired-bootstrap standard error, never below 2 ** (1 - k),
the exact sign-test p-value of k items that all moved the same way; 25 identical checkpoints,
24 cells, showed a false star in 0, 2, 5, 7 and 3 of 100 sweeps at 5, 10, 20, 50 and 200 items),
adjusted for the number of cells compared (``p_holm``).  Ten checkpoints of one model on one
benchmark mark a false change in about one sweep in twenty, and a collapse from 100% to 0% is
marked in a table of any size.  The trend column is the least-squares slope of the means in
points per checkpoint; it stays empty when a checkpoint has failed items, which count as 0.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vietquant.analytics import adjust_p_values
from vietquant.evalbench.runners import Transport, _load_cache
from vietquant.evals.compare import compare, graded_in_both
from vietquant.evals.core import EvalError
from vietquant.evals.report import failed_items, write_json
from vietquant.evals.run import GenConfig, RunOptions, load_run, run_benchmark

_ALPHA = 0.05

__all__ = ["SWEEP_SCHEMA", "load_checkpoints", "run_sweep", "sweep_markdown", "sweep_table"]

SWEEP_SCHEMA = "vietquant.evals.sweep/1"
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def load_checkpoints(path: Path | str) -> list[dict[str, str]]:
    """Read and check a checkpoints file."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalError(f"{path}: invalid JSON ({exc.msg})") from None
    if isinstance(raw, dict):
        raw = raw.get("checkpoints")
    if not isinstance(raw, list) or not raw:
        raise EvalError(f"{path}: expected a non-empty list of checkpoints")
    out, seen = [], set()
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise EvalError(f"{path}: checkpoint {i} must be an object")
        label, model = entry.get("label"), entry.get("model")
        if not isinstance(label, str) or not _LABEL.match(label):
            raise EvalError(f"{path}: checkpoint {i}: label must be letters, digits, . _ -")
        if not isinstance(model, str) or not model.strip():
            raise EvalError(f"{path}: checkpoint {label}: model is required")
        base = entry.get("base_url")
        if base is not None and not isinstance(base, str):
            raise EvalError(f"{path}: checkpoint {label}: base_url must be text")
        if label in seen:
            raise EvalError(f"{path}: duplicate label {label}")
        seen.add(label)
        out.append({"label": label, "model": model, **({"base_url": base} if base else {})})
    return out


def _slope(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mx, my = (n - 1) / 2, sum(values) / n
    num = sum((i - mx) * (v - my) for i, v in enumerate(values))
    return num / sum((i - mx) ** 2 for i in range(n))


def sweep_table(
    results: Mapping[str, Mapping[str, Mapping[str, Any]]], order: Sequence[str]
) -> dict[str, Any]:
    """The sweep table from ``results[label][benchmark]`` for the labels in ``order``."""
    if not order:
        raise EvalError("a sweep needs at least one checkpoint")
    benches = sorted({b for label in order for b in results[label]})
    first = order[0]
    table: dict[str, Any] = {}
    compared: list[dict[str, Any]] = []
    for bench in benches:
        rows = []
        for label in order:
            r = results[label].get(bench)
            if r is None:
                rows.append({"label": label, "mean": None})
                continue
            row: dict[str, Any] = {
                "label": label,
                "mean": r["metrics"]["mean"],
                "ci_low": r["metrics"]["ci_low"],
                "ci_high": r["metrics"]["ci_high"],
                "n_items": r.get("n_items"),
            }
            if failed := failed_items(r):
                row["failed"] = len(failed)
            ref = results[first].get(bench)
            if label != first and ref is not None and graded_in_both(ref, r):
                c = compare(ref, r)
                row.update(
                    {
                        "delta": c["diff"],
                        "delta_ci_low": c["ci_low"],
                        "delta_ci_high": c["ci_high"],
                        "p_better": c["p_b_better"],
                        "p_value": c["p_value"],
                    }
                )
                compared.append(row)
            rows.append(row)
        whole = all(r["mean"] is not None and "failed" not in r for r in rows)
        trend = _slope([r["mean"] for r in rows]) * 100 if whole else None
        table[bench] = {"rows": rows, "trend_pts_per_step": trend}
    adjusted = adjust_p_values([row["p_value"] for row in compared], "holm")
    for row, p_holm in zip(compared, adjusted, strict=True):
        row["p_holm"] = p_holm
        row["significant"] = p_holm <= _ALPHA
    return {
        "schema": SWEEP_SCHEMA,
        "reference": first,
        "checkpoints": list(order),
        "benchmarks": table,
    }


def sweep_markdown(table: Mapping[str, Any]) -> str:
    order = table["checkpoints"]
    lines = [
        f"# Checkpoint sweep (reference: {table['reference']})",
        "",
        "| Benchmark | " + " | ".join(order) + " | Trend (pts/step) |",
        "| --- | " + " | ".join("---:" for _ in order) + " | ---: |",
    ]
    for bench, data in sorted(table["benchmarks"].items()):
        cells = []
        for row in data["rows"]:
            if row["mean"] is None:
                cells.append("—")
                continue
            star = "*" if row.get("significant") else ""
            notes = [f"{row['delta'] * 100:+.1f}{star}"] if "delta" in row else []
            notes += [f"{row['failed']} failed"] if "failed" in row else []
            text = f"{row['mean'] * 100:.1f}%"
            cells.append(text + (f" ({', '.join(notes)})" if notes else ""))
        trend = data["trend_pts_per_step"]
        cells.append("—" if trend is None else f"{trend:+.2f}")
        lines.append(f"| `{bench}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Deltas are in points against the reference checkpoint on the shared items; * marks a "
        "change whose paired-bootstrap p-value stays at or below 5% after Holm's correction over "
        "all the changes in this table. The trend is the least-squares slope of the means over "
        "the checkpoint order.",
        "",
    ]
    if any("failed" in r for data in table["benchmarks"].values() for r in data["rows"]):
        lines += [
            "Failed items (a request or the judge failed) score 0 in the mean and are left out of "
            "the delta; a benchmark that has some gets no trend. Rerun with the same --cache file "
            "to retry them.",
            "",
        ]
    return "\n".join(lines)


def run_sweep(
    checkpoints: Sequence[Mapping[str, str]],
    benchmarks: Sequence[str],
    out_dir: Path | str,
    *,
    base_url: str | None = None,
    gen: Mapping[str, Any] | None = None,
    options: RunOptions | None = None,
    transport: Transport | None = None,
    on_progress: Callable[[str, str, int, int], None] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Run every checkpoint on every benchmark, write the files, return the sweep table.

    ``gen`` holds :class:`GenConfig` keyword arguments shared by all checkpoints (temperature,
    max_tokens, ...).  Progress is reported as ``(label, benchmark, done, total)``.
    """
    if not benchmarks:
        raise EvalError("a sweep needs at least one benchmark")
    options = options or RunOptions()
    urls: dict[str, set[str]] = defaultdict(set)
    for cp in checkpoints:
        urls[cp["model"]].add(cp.get("base_url") or base_url or "")
    shared = [model for model, found in urls.items() if len(found) > 1]
    if shared and options.cache and _load_cache(Path(options.cache), ""):
        raise EvalError(
            f"{options.cache} has rows of an earlier version, which do not say which of the "
            f"servers of model {shared[0]} they are from; use a new --cache file"
        )
    for bench in benchmarks:  # a benchmark that cannot run stops the sweep before it starts
        load_run(bench, options)
    out = Path(out_dir)
    results: dict[str, dict[str, Mapping[str, Any]]] = {}
    extra = {} if sleep is None else {"sleep": sleep}
    for cp in checkpoints:
        label = cp["label"]
        config = GenConfig.from_env(
            cp["model"], base_url=cp.get("base_url") or base_url, **dict(gen or {})
        )
        results[label] = {}
        for bench in benchmarks:

            def progress(done: int, total: int, label: str = label, bench: str = bench) -> None:
                if on_progress:
                    on_progress(label, bench, done, total)

            result = run_benchmark(
                bench,
                config,
                options,
                label=label,
                transport=transport,
                on_progress=progress,
                **extra,
            )
            write_json(out / label / f"{bench}.json", result)
            results[label][bench] = result
    table = sweep_table(results, [cp["label"] for cp in checkpoints])
    write_json(out / "sweep.json", table)
    (out / "sweep.md").write_text(sweep_markdown(table), encoding="utf-8")
    return table
