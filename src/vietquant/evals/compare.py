"""Paired comparison of two results and regression gating of checkpoints.

:func:`compare` resamples item groups (the same cluster bootstrap as the reports) and reports the
difference of the mean scores ``B - A`` on the items both results graded, with a 95% percentile
interval, the share of resamples where B beats A and a two-sided p-value of a zero difference,
``2 Φ(-|B - A| / s)`` with ``s`` the standard deviation of the resampled differences (the
bootstrap standard error).  Its smallest value is not bounded by the number of resamples, so it
stays usable after a multiple-testing correction over many comparisons; resamples that never
vary give 0 for a nonzero difference and 1 for none.  For binary scores it adds McNemar's exact
test.  :func:`gate` checks
results against rules (a floor per benchmark, a maximum drop from a baseline) and is what
``vietquant evals gate`` runs in CI.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vietquant.evals.core import EvalError
from vietquant.evals.report import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    failed_items,
    item_scores,
    label_of,
    load_result,
)
from vietquant.stats.distributions import t_sf

__all__ = ["compare", "compare_markdown", "gate", "gate_markdown", "load_rules", "mcnemar"]

_LEVEL = 0.95


def mcnemar(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts (``a_only``: A right and B
    wrong; ``b_only``: the reverse)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1))
    return min(1.0, 2 * tail / 2**n)


def _binary(result: Mapping[str, Any]) -> bool:
    return all(float(s["score"]) in (0.0, 1.0) for rows in result["samples"].values() for s in rows)


def graded_in_both(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """The items of both results on which no request, and no judge, failed in either."""
    failed = failed_items(a) | failed_items(b)
    return [i for i in a["samples"] if i in b["samples"] and i not in failed]


def compare(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired bootstrap of ``mean(B) - mean(A)`` over the items graded in both results.  An item
    whose request or judge failed scores 0 in its result, which says nothing about the model: it is
    left out here and counted in ``n_failed_a`` and ``n_failed_b``."""
    if a["benchmark"] != b["benchmark"]:
        raise EvalError(
            f"results are for different benchmarks ({a['benchmark']}, {b['benchmark']})"
        )
    if n_resamples < 100:
        raise EvalError("n_resamples must be at least 100")
    sa, sb = item_scores(a), item_scores(b)
    if not any(i in sb for i in sa):
        raise EvalError("the results share no items")
    shared = graded_in_both(a, b)
    if not shared:
        raise EvalError("every shared item failed in A or B; rerun with the same --cache file")
    groups_a, groups_b = a.get("groups", {}), b.get("groups", {})
    clusters: dict[str, list[float]] = {}
    for ident in shared:
        key = groups_a.get(ident) or groups_b.get(ident) or ident
        slot = clusters.setdefault(key, [0.0, 0])
        slot[0] += sb[ident] - sa[ident]
        slot[1] += 1
    sums = [s for s, _ in clusters.values()]
    counts = [int(c) for _, c in clusters.values()]
    rng = random.Random(seed)
    k = len(sums)
    diffs = []
    for _ in range(n_resamples):
        picks = rng.choices(range(k), k=k)
        diffs.append(sum(sums[i] for i in picks) / sum(counts[i] for i in picks))
    diffs.sort()
    lo = diffs[int(((1 - _LEVEL) / 2) * n_resamples)]
    hi = diffs[min(n_resamples - 1, int((1 - (1 - _LEVEL) / 2) * n_resamples))]
    mean_a = sum(sa[i] for i in shared) / len(shared)
    mean_b = sum(sb[i] for i in shared) / len(shared)
    names = label_of(a), label_of(b)
    if names[0] == names[1] and a["model"] != b["model"]:  # two directories of one name
        names = a["model"], b["model"]
    out: dict[str, Any] = {
        "benchmark": a["benchmark"],
        "a": names[0],
        "b": names[1],
        "n_shared": len(shared),
        "n_a": len(sa),
        "n_b": len(sb),
        "n_failed_a": len(failed_items(a)),
        "n_failed_b": len(failed_items(b)),
        "same_items": a["items_sha256"] == b["items_sha256"],
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff": mean_b - mean_a,
        "ci_low": min(lo, mean_b - mean_a),
        "ci_high": max(hi, mean_b - mean_a),
        "p_b_better": sum(1 for d in diffs if d > 0) / n_resamples,
        "p_value": _two_sided_p(mean_b - mean_a, diffs, k),
        "significant": not lo <= 0 <= hi,
        "bootstrap": {"resamples": n_resamples, "seed": seed, "level": _LEVEL},
    }
    if _binary(a) and _binary(b):
        a_only = sum(1 for i in shared if sa[i] >= 0.5 > sb[i])
        b_only = sum(1 for i in shared if sb[i] >= 0.5 > sa[i])
        out["mcnemar"] = {"a_only": a_only, "b_only": b_only, "p": mcnemar(a_only, b_only)}
    return out


def _two_sided_p(diff: float, diffs: Sequence[float], k: int) -> float:
    """Two-sided p-value of a zero difference over ``k`` paired clusters: Student's t with
    ``k - 1`` degrees of freedom on ``diff`` over the standard deviation of the resampled
    ``diffs``, never below ``2 ** (1 - k)``, the exact sign-test p-value of ``k`` clusters that
    all moved the same way (5 flipped items cannot give less than 0.0625)."""
    if k < 2 or diff == 0.0:
        return 1.0
    se = statistics.stdev(diffs)
    p = 0.0 if se == 0.0 else 2.0 * t_sf(abs(diff) / se, k - 1)
    return max(p, 2.0 ** (1 - k))


def compare_markdown(c: Mapping[str, Any]) -> str:
    verdict = "significant" if c["significant"] else "not significant"
    lines = [
        f"## {c['benchmark']}: {c['a']} (A) vs {c['b']} (B)",
        "",
        f"- shared items: {c['n_shared']}" + ("" if c["same_items"] else " (item sets differ)"),
        f"- A {c['mean_a'] * 100:.1f}%, B {c['mean_b'] * 100:.1f}%",
        f"- B - A = {c['diff'] * 100:+.1f} pts (95% CI {c['ci_low'] * 100:+.1f} to "
        f"{c['ci_high'] * 100:+.1f}), {verdict}",
        f"- share of resamples where B > A: {c['p_b_better'] * 100:.1f}%",
    ]
    if c["n_failed_a"] or c["n_failed_b"]:
        lines.insert(
            3,
            f"- left out: {c['n_failed_a']} item(s) that failed in A, {c['n_failed_b']} in B; "
            "rerun with the same --cache file to retry them",
        )
    if "mcnemar" in c:
        m = c["mcnemar"]
        lines.append(
            f"- McNemar exact: A only {m['a_only']}, B only {m['b_only']}, p = {m['p']:.4f}"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------- gating

_RULE_KEYS = {"min", "max_drop", "baseline"}


def load_rules(path: Path | str) -> dict[str, Any]:
    """Read gate rules from JSON and resolve ``baseline`` relative to the rules file."""
    path = Path(path)
    try:
        rules = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalError(f"{path}: invalid JSON ({exc.msg})") from None
    if not isinstance(rules, dict):
        raise EvalError(f"{path}: rules must be a JSON object")
    base = rules.get("baseline")
    if isinstance(base, str) and not Path(base).is_absolute():
        rules = {**rules, "baseline": str(path.parent / base)}
    return rules


def _number_map(rules: Mapping[str, Any], key: str) -> dict[str, float]:
    raw = rules.get(key, {})
    if not isinstance(raw, dict):
        raise EvalError(f"rules.{key} must map benchmark ids to numbers")
    out = {}
    for name, value in raw.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise EvalError(f"rules.{key}.{name} must be a number")
        out[str(name)] = float(value)
    return out


def _load_baselines(spec: Any) -> dict[str, dict[str, Any]]:
    paths: list[Path] = []
    for entry in spec if isinstance(spec, list) else [spec]:
        if not isinstance(entry, str):
            raise EvalError("rules.baseline must be a path (or a list of paths)")
        p = Path(entry)
        if p.is_dir():
            paths += sorted(p.glob("*.json"))
        elif p.is_file():
            paths.append(p)
        else:
            raise EvalError(f"baseline not found: {entry}")
    found: dict[str, dict[str, Any]] = {}
    for p in paths:
        try:
            result = load_result(p)
        except EvalError:
            continue  # other JSON in a baseline directory (suite files, sweep tables)
        found[result["benchmark"]] = result
    if not found:
        raise EvalError("baseline holds no result files")
    return found


def _zeros(failed: set[str]) -> str:
    return f"; {len(failed)} item(s) failed and count as 0" if failed else ""


def gate(
    results: Sequence[Mapping[str, Any]],
    rules: Mapping[str, Any],
) -> dict[str, Any]:
    """Check ``results`` against ``rules``; ``ok`` is False if any check fails.

    * ``min``: ``{benchmark: floor}``; the mean must be at least the floor (a fraction, 0 to 1).
    * ``max_drop``: ``{benchmark: points}``; the mean may fall at most this many percentage
      points below the ``baseline`` result of the same benchmark (which must hold the same items).
    * ``baseline``: path to a result file, a directory of result files, or a list of paths.

    The benchmark ``"*"`` applies to every result that has no rule of its own.  A benchmark named
    in the rules without a result fails.  Failed requests never help a result to pass: its own
    failed items count as 0, those of the baseline are left out of the drop.
    """
    unknown = set(rules) - _RULE_KEYS
    if unknown:
        raise EvalError(f"unknown rule key(s): {', '.join(sorted(unknown))}")
    floors = _number_map(rules, "min")
    drops = _number_map(rules, "max_drop")
    if not floors and not drops:
        raise EvalError("rules need 'min' or 'max_drop'")
    if drops and "baseline" not in rules:
        raise EvalError("max_drop needs a baseline")
    baselines = _load_baselines(rules["baseline"]) if drops else {}
    checks: list[dict[str, Any]] = []
    present = {r["benchmark"] for r in results}
    for name in sorted((set(floors) | set(drops)) - {"*"} - present):
        checks.append(
            {
                "benchmark": name,
                "model": None,
                "rule": "present",
                "ok": False,
                "detail": "no result for this benchmark",
            }
        )
    for r in results:
        bench, model, mean = r["benchmark"], label_of(r), r["metrics"]["mean"]
        failed = failed_items(r)
        floor = floors.get(bench, floors.get("*"))
        if floor is not None:
            checks.append(
                {
                    "benchmark": bench,
                    "model": model,
                    "rule": "min",
                    "value": mean,
                    "threshold": floor,
                    "ok": mean >= floor,
                    "detail": f"{mean * 100:.1f}% vs floor {floor * 100:.1f}%{_zeros(failed)}",
                }
            )
        drop = drops.get(bench, drops.get("*"))
        if drop is not None:
            base = baselines.get(bench)
            if base is None:
                checks.append(
                    {
                        "benchmark": bench,
                        "model": model,
                        "rule": "max_drop",
                        "ok": False,
                        "detail": "no baseline result for this benchmark",
                    }
                )
            elif base["items_sha256"] != r["items_sha256"]:
                checks.append(
                    {
                        "benchmark": bench,
                        "model": model,
                        "rule": "max_drop",
                        "ok": False,
                        "detail": "baseline was graded on different items",
                    }
                )
            else:
                before, now = base["metrics"]["mean"], mean
                skipped = failed_items(base)
                note = _zeros(failed - skipped)
                if skipped:
                    old, new = item_scores(base), item_scores(r)
                    graded = [i for i in old if i not in skipped]
                    if not graded:
                        raise EvalError(f"{bench}: every item of the baseline failed")
                    before = sum(old[i] for i in graded) / len(graded)
                    now = sum(new[i] for i in graded) / len(graded)
                    note += f"; {len(skipped)} item(s) that failed in the baseline left out"
                lost = (before - now) * 100
                checks.append(
                    {
                        "benchmark": bench,
                        "model": model,
                        "rule": "max_drop",
                        "value": lost,
                        "threshold": drop,
                        "ok": lost <= drop + 1e-9,
                        "detail": f"{now * 100:.1f}% vs baseline {before * 100:.1f}% "
                        f"(drop {lost:+.1f} pts, allowed {drop:.1f}){note}",
                    }
                )
    if not checks:
        raise EvalError("no rule applied to any result")
    return {"ok": all(c["ok"] for c in checks), "checks": checks}


def gate_markdown(outcome: Mapping[str, Any]) -> str:
    lines = []
    for c in outcome["checks"]:
        mark = "PASS" if c["ok"] else "FAIL"
        who = f" {c['model']}" if c.get("model") else ""
        lines.append(f"{mark} {c['benchmark']}{who} [{c['rule']}]: {c['detail']}")
    lines.append("gate: " + ("passed" if outcome["ok"] else "FAILED"))
    return "\n".join(lines) + "\n"
