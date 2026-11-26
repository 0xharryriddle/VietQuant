"""Run the traps on VietQuant and on the naive (inflated) baseline, and grade both."""

from __future__ import annotations

import time
from collections.abc import Iterable
from datetime import date
from typing import Any

from vietquant.trapbench.traps import TRAP_IDS, TRAPS, Trap, _clean


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("vietquant")
    except PackageNotFoundError:
        return "unknown"


def run_trap(trap: Trap, seed: int | None = None) -> dict[str, Any]:
    """One trap: oracle truth, naive baseline, VietQuant; verdicts and timings."""
    world = trap.world(seed)
    started = time.perf_counter()
    truth, naive = trap.truth(world), trap.naive(world)
    oracle_seconds = time.perf_counter() - started
    started = time.perf_counter()
    run = trap.vietquant(world)
    vq_seconds = time.perf_counter() - started
    metrics = run["metrics"]
    primary = trap.primary
    record = {
        "framework": "vietquant",
        "version": _version(),
        "trap": trap.id,
        "title": trap.title,
        "seed": world.seed,
        "verdict": trap.judge(metrics, truth),
        "primary": primary,
        "metric": metrics.get(primary),
        "truth": truth.get(primary),
        "inflated": naive.get(primary),
        "tolerance": trap.tolerance,
        "mode": "measured",
        "remarks": run["remarks"],
        "metrics": metrics,
        "truth_all": truth,
        "inflated_all": naive,
        "naive_verdict": trap.judge(naive, truth),
        "evidence": run["evidence"],
        "seconds": {
            "vietquant": round(vq_seconds, 3),
            "oracle_and_naive": round(oracle_seconds, 3),
        },
    }
    return _clean(record)  # type: ignore[no-any-return]


def run_all(traps: Iterable[str] | None = None, seed: int | None = None) -> dict[str, Any]:
    """Run the selected traps (default all ten) and summarise."""
    ids = list(traps) if traps else list(TRAP_IDS)
    unknown = [t for t in ids if t not in TRAPS]
    if unknown:
        raise ValueError(f"unknown trap(s) {unknown}; choose from {list(TRAP_IDS)}")
    records = [run_trap(TRAPS[t], seed) for t in ids]
    return {
        "schema": 1,
        "date": date.today().isoformat(),
        "framework": "vietquant",
        "version": _version(),
        "traps": records,
        "summary": {
            "total": len(records),
            "caught": sum(r["verdict"] == "caught" for r in records),
            "naive_missed": sum(r["naive_verdict"] == "missed" for r in records),
        },
    }


def parse_seeds(text: str) -> list[int]:
    """``"1-20"``, ``"1,3,5"`` or ``"4"`` to a list of seeds."""
    seeds: list[int] = []
    for part in text.split(","):
        low, _, high = part.strip().partition("-")
        seeds += range(int(low), int(high or low) + 1)
    return seeds


def robustness(seeds: Iterable[int], traps: Iterable[str] | None = None) -> dict[str, Any]:
    """Run every trap over ``seeds``: VietQuant verdicts, its distance to the oracle, and how
    often the naive path is actually wrong (beyond tolerance, or a false ``significant``)."""
    seed_list = list(seeds)
    ids = list(traps) if traps else list(TRAP_IDS)
    rows = []
    for trap_id in ids:
        trap = TRAPS[trap_id]
        caught = naive_missed = 0
        gaps: list[float] = []
        failed: list[int] = []
        for seed in seed_list:
            record = run_trap(trap, seed)
            if record["verdict"] == "caught":
                caught += 1
            else:
                failed.append(seed)
            naive_missed += record["naive_verdict"] == "missed"
            if trap.tolerance is not None:
                gaps.append(abs(record["metric"] - record["truth"]))
        rows.append(
            {
                "trap": trap_id,
                "seeds": len(seed_list),
                "caught": caught,
                "naive_missed": naive_missed,
                "max_abs_gap": max(gaps) if gaps else None,
                "failed_seeds": failed,
            }
        )
    return {"schema": 1, "date": date.today().isoformat(), "seeds": seed_list, "traps": rows}


def robustness_markdown(report: dict[str, Any]) -> str:
    seeds = report["seeds"]
    lines = [
        f"Trap Bench robustness: seeds {seeds[0]}..{seeds[-1]} ({len(seeds)})",
        "",
        "| trap | VietQuant caught | max abs(VietQuant - oracle) | naive missed |",
        "|---|---:|---:|---:|",
    ]
    for r in report["traps"]:
        gap = "-" if r["max_abs_gap"] is None else f"{r['max_abs_gap']:.2e}"
        lines.append(
            f"| `{r['trap']}` | {r['caught']}/{r['seeds']} | {gap} | "
            f"{r['naive_missed']}/{r['seeds']} |"
        )
    return "\n".join(lines)
