"""Run the traps on VietQuant and on the naive (inflated) baseline, and grade both."""

from __future__ import annotations

import time
from collections.abc import Iterable
from datetime import date
from typing import Any

from vietquant.experiments.registry import code_version
from vietquant.trapbench.grading import DIRECTIONS, GRADING_VERSION, PROFILES, SCOPE
from vietquant.trapbench.traps import TRAP_IDS, TRAPS, Trap, _clean


def _check_profile(profile: str) -> None:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; choose from {list(PROFILES)}")


def run_trap(trap: Trap, seed: int | None = None, profile: str = "guarded") -> dict[str, Any]:
    """One trap: oracle truth, naive baseline, VietQuant; graded verdicts and timings.

    ``profile="guarded"`` runs VietQuant with the trap's opt-in settings (``trap.guards``);
    ``"default"`` leaves them at their defaults."""
    _check_profile(profile)
    world = trap.world(seed)
    started = time.perf_counter()
    truth, naive = trap.truth(world), trap.naive(world)
    oracle_seconds = time.perf_counter() - started
    guarded = profile == "guarded"
    runner = trap.vietquant if guarded or trap.default is None else trap.default
    started = time.perf_counter()
    run = runner(world)
    vq_seconds = time.perf_counter() - started
    metrics = run["metrics"]
    primary = trap.primary
    remarks = list(run["remarks"])
    if not guarded and trap.default is None:
        remarks.append("This trap uses no opt-in setting: the default profile is the same run.")
    grade = trap.grade(metrics, truth, naive)
    record = {
        "framework": "vietquant",
        "version": code_version(),
        "trap": trap.id,
        "title": trap.title,
        "seed": world.seed,
        "profile": profile,
        "opt_in": list(trap.guards) if guarded else [],
        "verdict": grade["verdict"],
        "direction": grade["direction"],
        "signed_delta": grade["signed_delta"],
        "inflation_share": grade["inflation_share"],
        "primary": primary,
        "metric": metrics.get(primary),
        "truth": truth.get(primary),
        "inflated": naive.get(primary),
        "tolerance": trap.tolerance,
        "null_within_tolerance": trap.null_within_tolerance(truth),
        "mode": "measured",
        "grading": GRADING_VERSION,
        "remarks": remarks,
        "metrics": metrics,
        "truth_all": truth,
        "inflated_all": naive,
        "naive_verdict": trap.judge(naive, truth, naive),
        "evidence": run["evidence"],
        "seconds": {
            "vietquant": round(vq_seconds, 3),
            "oracle_and_naive": round(oracle_seconds, 3),
        },
    }
    return _clean(record)  # type: ignore[no-any-return]


def run_all(
    traps: Iterable[str] | None = None, seed: int | None = None, profile: str = "guarded"
) -> dict[str, Any]:
    """Run the selected traps (default all fifteen) under ``profile`` and summarise."""
    _check_profile(profile)
    ids = list(traps) if traps else list(TRAP_IDS)
    unknown = [t for t in ids if t not in TRAPS]
    if unknown:
        raise ValueError(f"unknown trap(s) {unknown}; choose from {list(TRAP_IDS)}")
    records = [run_trap(TRAPS[t], seed, profile) for t in ids]
    return {
        "schema": 2,
        "grading": GRADING_VERSION,
        "date": date.today().isoformat(),
        "framework": "vietquant",
        "version": code_version(),
        "profile": profile,
        "scope": SCOPE,
        "traps": records,
        "summary": {
            "total": len(records),
            "caught": sum(r["verdict"] == "caught" for r in records),
            "missed": {d: sum(r["direction"] == d for r in records) for d in DIRECTIONS},
            "not_applicable": sum(r["verdict"] == "n/a" for r in records),
            "naive_missed": sum(r["naive_verdict"] == "missed" for r in records),
            "null_within_tolerance": [r["trap"] for r in records if r["null_within_tolerance"]],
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
    """Run every trap over ``seeds``: VietQuant verdicts, its distance to the oracle, how often
    the naive path is actually wrong (beyond tolerance, or a false ``significant``), and on how
    many seeds a book that never trades lands within tolerance (``null_within_tolerance``: there
    the verdict rests on the trade count, not on the metric)."""
    seed_list = list(seeds)
    ids = list(traps) if traps else list(TRAP_IDS)
    rows = []
    for trap_id in ids:
        trap = TRAPS[trap_id]
        caught = naive_missed = null_within = 0
        gaps: list[float] = []
        failed: list[int] = []
        for seed in seed_list:
            record = run_trap(trap, seed)
            if record["verdict"] == "caught":
                caught += 1
            else:
                failed.append(seed)
            naive_missed += record["naive_verdict"] == "missed"
            null_within += bool(record["null_within_tolerance"])
            if trap.tolerance is not None:
                gaps.append(abs(record["metric"] - record["truth"]))
        rows.append(
            {
                "trap": trap_id,
                "seeds": len(seed_list),
                "caught": caught,
                "naive_missed": naive_missed,
                "null_within_tolerance": null_within if trap.tolerance is not None else None,
                "max_abs_gap": max(gaps) if gaps else None,
                "failed_seeds": failed,
            }
        )
    return {
        "schema": 2,
        "grading": GRADING_VERSION,
        "date": date.today().isoformat(),
        "seeds": seed_list,
        "traps": rows,
    }


def robustness_markdown(report: dict[str, Any]) -> str:
    seeds = report["seeds"]
    lines = [
        f"Trap Bench robustness: seeds {seeds[0]}..{seeds[-1]} ({len(seeds)})",
        "",
        "| trap | VietQuant caught | max abs(VietQuant - oracle) | naive missed "
        "| no-trade book within tolerance |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in report["traps"]:
        gap = "-" if r["max_abs_gap"] is None else f"{r['max_abs_gap']:.2e}"
        null = r["null_within_tolerance"]
        null_text = "-" if null is None else f"{null}/{r['seeds']}"
        lines.append(
            f"| `{r['trap']}` | {r['caught']}/{r['seeds']} | {gap} | "
            f"{r['naive_missed']}/{r['seeds']} | {null_text} |"
        )
    return "\n".join(lines)
