"""Checkpoint sweeps: evaluate several checkpoints over a suite and tabulate the trend.

The checkpoints file is JSON: a list (or ``{"checkpoints": [...]}``) of
``{"label": ..., "model": ..., "base_url": ...}``; the first one is the reference.  Every
checkpoint is evaluated on every benchmark through its own OpenAI-compatible endpoint (a base
URL per checkpoint, or one shared ``--base-url``).  The sweep writes
``<out>/<label>/<benchmark>.json`` for each pair, ``sweep.json`` and ``sweep.md``.  Each cell
of the table shows the mean, the change against the first checkpoint, and whether a paired
bootstrap finds that change significant; the trend column is the least-squares slope of the
means in points per checkpoint.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vietquant.evalbench.runners import Transport
from vietquant.evals.compare import compare
from vietquant.evals.core import EvalError
from vietquant.evals.report import write_json
from vietquant.evals.run import GenConfig, RunOptions, run_benchmark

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
            ref = results[first].get(bench)
            if label != first and ref is not None:
                c = compare(ref, r)
                row.update(
                    {
                        "delta": c["diff"],
                        "delta_ci_low": c["ci_low"],
                        "delta_ci_high": c["ci_high"],
                        "p_better": c["p_b_better"],
                        "significant": c["significant"],
                    }
                )
            rows.append(row)
        means = [r["mean"] for r in rows if r["mean"] is not None]
        table[bench] = {"rows": rows, "trend_pts_per_step": _slope(means) * 100}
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
            text = f"{row['mean'] * 100:.1f}%"
            if "delta" in row:
                star = "*" if row["significant"] else ""
                text += f" ({row['delta'] * 100:+.1f}{star})"
            cells.append(text)
        lines.append(
            f"| `{bench}` | " + " | ".join(cells) + f" | {data['trend_pts_per_step']:+.2f} |"
        )
    lines += [
        "",
        "Deltas are in points against the reference checkpoint on the shared items; * marks a "
        "paired-bootstrap 95% interval that excludes 0. The trend is the least-squares slope of "
        "the means over the checkpoint order.",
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
