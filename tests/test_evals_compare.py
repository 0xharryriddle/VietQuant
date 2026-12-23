"""Paired comparison and gating (``vietquant.evals.compare``) and the checkpoint sweep table."""

from __future__ import annotations

import copy
import json
import random

import pytest
from test_evals_run import make_items, result_for

from vietquant.evals import compare as cmp
from vietquant.evals import sweep
from vietquant.evals.core import EvalError


def pair(right_a, right_b, n_items: int = 20, per_group: int = 1):
    items = make_items(n_items, per_group=per_group)
    return (
        result_for(right_a, items=items, label="a"),
        result_for(right_b, items=items, label="b"),
    )


def test_mcnemar_exact_values() -> None:
    assert cmp.mcnemar(0, 0) == 1.0
    assert cmp.mcnemar(5, 5) == 1.0
    assert cmp.mcnemar(0, 10) == pytest.approx(2 / 1024)
    assert cmp.mcnemar(2, 8) == pytest.approx(2 * (1 + 10 + 45) / 1024)
    assert cmp.mcnemar(8, 2) == cmp.mcnemar(2, 8)


def test_clear_improvement_is_significant_with_exact_counts() -> None:
    a, b = pair(lambda i, k: i < 10, lambda i, k: i < 18)
    c = cmp.compare(a, b)
    assert c["n_shared"] == 20 and c["same_items"]
    assert c["mean_a"] == 0.5 and c["mean_b"] == 0.9
    assert c["diff"] == pytest.approx(0.4)
    assert c["ci_low"] > 0 and c["significant"] and c["p_b_better"] == 1.0
    assert c["mcnemar"] == {"a_only": 0, "b_only": 8, "p": pytest.approx(2 / 256)}
    assert "significant" in cmp.compare_markdown(c)


def test_p_value_of_a_clear_change_of_no_change_and_of_a_collapse() -> None:
    # B is right on 8 more of 20 items: the bootstrap standard error of the paired mean
    # difference is about sqrt(8/20 * 12/20 / 20) = 0.11, so t is about 3.65 and Student's t
    # with 19 degrees of freedom gives p about 1.7e-3, below the 2/2001 a count of resamples gives
    clear = cmp.compare(*pair(lambda i, k: i < 10, lambda i, k: i < 18))
    assert 1e-5 < clear["p_value"] < 2e-3
    assert cmp.compare(*pair(lambda i, k: i % 2 == 0, lambda i, k: i % 2 == 0))["p_value"] == 1.0
    # 20 items that all flipped: the exact two-sided sign test gives 2 * 0.5**20
    collapse = cmp.compare(*pair(lambda i, k: True, lambda i, k: False))
    assert collapse["p_value"] == pytest.approx(2 * 0.5**20)


def test_identical_results_show_no_difference() -> None:
    a, b = pair(lambda i, k: i % 2 == 0, lambda i, k: i % 2 == 0)
    c = cmp.compare(a, b)
    assert c["diff"] == 0 and not c["significant"] and c["p_b_better"] == 0.0
    assert c["mcnemar"]["p"] == 1.0


def test_swapped_order_flips_the_sign_and_seed_is_deterministic() -> None:
    a, b = pair(lambda i, k: i < 8, lambda i, k: i < 12)
    ab, ba = cmp.compare(a, b), cmp.compare(b, a)
    assert ab == cmp.compare(a, b)
    assert ab["diff"] == pytest.approx(-ba["diff"]) and ba["ci_high"] < 0
    assert cmp.compare(a, b, seed=1)["diff"] == ab["diff"]


def test_two_directories_of_one_name_are_told_apart() -> None:
    a, b = pair(lambda i, k: i < 8, lambda i, k: i < 12)
    assert (cmp.compare(a, b)["a"], cmp.compare(a, b)["b"]) == ("a", "b")
    paths = ["/ckpts/sft/checkpoint-500", "/ckpts/dpo/checkpoint-500"]
    for result, path in zip((a, b), paths, strict=True):
        result.update(model=path, label="checkpoint-500")
    c = cmp.compare(a, b)
    assert [c["a"], c["b"]] == paths


def test_only_shared_items_are_compared() -> None:
    a, b = pair(lambda i, k: True, lambda i, k: i % 2 == 0, n_items=10)
    for ident in ("syn-000", "syn-001"):
        del b["samples"][ident]
    b["items_sha256"] = "f" * 64
    c = cmp.compare(a, b)
    assert c["n_shared"] == 8 and not c["same_items"]
    b["samples"].clear()
    with pytest.raises(EvalError, match="share no items"):
        cmp.compare(a, b)
    other = copy.deepcopy(a) | {"benchmark": "other"}
    with pytest.raises(EvalError, match="different benchmarks"):
        cmp.compare(a, other)


def test_groups_are_resampled_together() -> None:
    # every pair of items shares a group and a score difference, so groups carry the evidence
    a, b = pair(lambda i, k: False, lambda i, k: i % 4 < 2, n_items=40, per_group=2)
    grouped = cmp.compare(a, b)
    flat_a, flat_b = copy.deepcopy(a), copy.deepcopy(b)
    flat_a.pop("groups"), flat_b.pop("groups")
    flat = cmp.compare(flat_a, flat_b)
    assert grouped["diff"] == flat["diff"] == 0.5
    assert (grouped["ci_high"] - grouped["ci_low"]) >= (flat["ci_high"] - flat["ci_low"])


def failing(result: dict, n: int, *, first: int = 0) -> dict:
    """``result`` as it is when the requests of ``n`` items failed."""
    result = copy.deepcopy(result)
    failed = sorted(result["samples"])[first : first + n]
    for ident in failed:
        result["samples"][ident] = [{"response": "", "score": 0.0, "read": None, "label": None}]
    result["errors"], result["missing"] = failed, n
    scores = [rows[0]["score"] for rows in result["samples"].values()]
    result["metrics"]["mean"] = sum(scores) / len(scores)
    return result


def test_items_whose_requests_failed_are_no_wrong_answers() -> None:
    a, b = pair(lambda i, k: i < 15, lambda i, k: i < 15)
    c = cmp.compare(failing(a, 2, first=1), failing(b, 6))
    assert (c["diff"], c["p_value"], c["significant"]) == (0.0, 1.0, False)
    assert (c["n_shared"], c["n_failed_a"], c["n_failed_b"]) == (14, 2, 6)
    assert "- left out: 2 item(s) that failed in A, 6 in B" in cmp.compare_markdown(c)
    assert "left out" not in cmp.compare_markdown(cmp.compare(a, b))
    with pytest.raises(EvalError, match="every shared item failed"):
        cmp.compare(a, failing(b, 20))


def test_mcnemar_only_for_binary_scores() -> None:
    a, b = pair(lambda i, k: True, lambda i, k: True)
    for r in (a, b):
        r["samples"]["syn-000"][0]["score"] = 0.5
    assert "mcnemar" not in cmp.compare(a, b)


# ---------------------------------------------------------------------- gate


def write(path, doc):
    path.write_text(json.dumps(doc))
    return path


def test_gate_min_and_max_drop(tmp_path) -> None:
    base, now = pair(lambda i, k: i < 16, lambda i, k: i < 14)  # 80% then 70%
    base_path = write(tmp_path / "base.json", base)
    ok = cmp.gate(
        [now], {"min": {"syn-num": 0.7}, "max_drop": {"syn-num": 10}, "baseline": str(base_path)}
    )
    assert ok["ok"] and [c["rule"] for c in ok["checks"]] == ["min", "max_drop"]
    bad = cmp.gate([now], {"max_drop": {"syn-num": 5}, "baseline": str(base_path)})
    assert not bad["ok"] and "drop +10.0 pts" in bad["checks"][0]["detail"]
    low = cmp.gate([now], {"min": {"syn-num": 0.71}})
    assert not low["ok"] and "FAILED" in cmp.gate_markdown(low)
    assert "passed" in cmp.gate_markdown(ok)


def test_failed_requests_never_help_a_result_through_the_gate(tmp_path) -> None:
    base, now = pair(lambda i, k: i < 20, lambda i, k: i < 14)  # 100% then 70%
    rules = {"max_drop": {"syn-num": 5}}
    # 8 failed requests bring the baseline down to 60%, but it was right on all it was asked
    broken = write(tmp_path / "base.json", failing(base, 8))
    (check,) = cmp.gate([now], rules | {"baseline": str(broken)})["checks"]
    assert not check["ok"] and check["value"] == pytest.approx(50.0)  # items 8 to 19
    assert "50.0% vs baseline 100.0%" in check["detail"] and "8 item(s)" in check["detail"]
    # the failures of the result itself count as 0
    whole = write(tmp_path / "whole.json", now)
    (check,) = cmp.gate([failing(now, 2)], rules | {"baseline": str(whole)})["checks"]
    assert not check["ok"] and "2 item(s) failed and count as 0" in check["detail"]
    # what failed in both is left out, so it does not count as 0
    (check,) = cmp.gate([failing(now, 8)], rules | {"baseline": str(broken)})["checks"]
    assert "8 item(s) that failed in the baseline left out" in check["detail"]
    assert "count as 0" not in check["detail"]
    dead = write(tmp_path / "dead.json", failing(base, 20))
    with pytest.raises(EvalError, match="every item of the baseline failed"):
        cmp.gate([now], rules | {"baseline": str(dead)})


def test_gate_wildcard_missing_and_mismatched_items(tmp_path) -> None:
    base, now = pair(lambda i, k: True, lambda i, k: True)
    assert cmp.gate([now], {"min": {"*": 1.0}})["ok"]
    missing = cmp.gate([now], {"min": {"syn-num": 0.1, "never-run": 0.1}})
    assert not missing["ok"] and missing["checks"][0]["rule"] == "present"
    base["items_sha256"] = "0" * 64
    p = write(tmp_path / "b.json", base)
    out = cmp.gate([now], {"max_drop": {"*": 1}, "baseline": str(p)})
    assert not out["ok"] and "different items" in out["checks"][0]["detail"]
    # a baseline directory may hold other JSON files
    write(tmp_path / "suite.json", {"schema": "vietquant.evals.suite/1"})
    base["items_sha256"] = now["items_sha256"]
    write(tmp_path / "b.json", base)
    assert cmp.gate([now], {"max_drop": {"syn-num": 0}, "baseline": str(tmp_path)})["ok"]


@pytest.mark.parametrize(
    "rules",
    [
        {},
        {"min": {"x": 0.5}, "typo": 1},
        {"min": {"x": "high"}},
        {"max_drop": {"x": 3}},
        {"max_drop": {"x": 3}, "baseline": "/nonexistent/base.json"},
    ],
)
def test_gate_rejects_bad_rules(rules) -> None:
    _, now = pair(lambda i, k: True, lambda i, k: True)
    with pytest.raises(EvalError):
        cmp.gate([now], rules)


def test_load_rules_resolves_baseline_next_to_the_file(tmp_path) -> None:
    rules = write(tmp_path / "rules.json", {"max_drop": {"*": 1}, "baseline": "base"})
    assert cmp.load_rules(rules)["baseline"] == str(tmp_path / "base")
    write(tmp_path / "list.json", [1])
    with pytest.raises(EvalError):
        cmp.load_rules(tmp_path / "list.json")


# ---------------------------------------------------------------------- sweep table


def test_sweep_table_trend_and_significance_against_the_first() -> None:
    items = make_items(40)
    runs = {
        "step-1": result_for(lambda i, k: i < 10, items=items, label="step-1"),
        "step-2": result_for(lambda i, k: i < 11, items=items, label="step-2"),
        "step-3": result_for(lambda i, k: i < 30, items=items, label="step-3"),
    }
    table = sweep.sweep_table({k: {"syn-num": v} for k, v in runs.items()}, list(runs))
    rows = table["benchmarks"]["syn-num"]["rows"]
    assert [r["mean"] for r in rows] == [0.25, 0.275, 0.75]
    assert "delta" not in rows[0]
    assert rows[1]["delta"] == pytest.approx(0.025) and not rows[1]["significant"]
    assert rows[2]["delta"] == pytest.approx(0.5) and rows[2]["significant"]
    assert table["benchmarks"]["syn-num"]["trend_pts_per_step"] == pytest.approx(25.0)
    text = sweep.sweep_markdown(table)
    assert "75.0% (+50.0*)" in text and "27.5% (+2.5)" in text


def test_a_sweep_table_does_not_take_failed_requests_for_a_change() -> None:
    items = make_items(40)
    runs = {
        label: result_for(lambda i, k: i < 30, items=items, label=label)
        for label in ("base", "flaky", "down")
    }
    runs["flaky"], runs["down"] = failing(runs["flaky"], 20), failing(runs["down"], 40)
    table = sweep.sweep_table({k: {"syn-num": v} for k, v in runs.items()}, list(runs))
    base, flaky, down = table["benchmarks"]["syn-num"]["rows"]
    assert "failed" not in base and flaky["failed"] == 20 and down["failed"] == 40
    assert flaky["delta"] == 0.0 and not flaky["significant"] and "delta" not in down
    text = sweep.sweep_markdown(table)
    assert "| 75.0% | 25.0% (+0.0, 20 failed) | 0.0% (40 failed) | — |" in text
    assert "Failed items" in text and table["benchmarks"]["syn-num"]["trend_pts_per_step"] is None
    # a checkpoint without the benchmark leaves a gap, not a shorter line
    table = sweep.sweep_table({"base": {"syn-num": runs["base"]}, "next": {}}, ["base", "next"])
    assert "| 75.0% | — | — |" in sweep.sweep_markdown(table)


def _flat(label: str, bench: str, scores: list[float]) -> dict:
    """A result of ``scores`` on items ``bench-0`` ... (one item per group)."""
    mean = sum(scores) / len(scores)
    return {
        "benchmark": bench,
        "model": label,
        "label": label,
        "items_sha256": "x",
        "n_items": len(scores),
        "groups": {},
        "metrics": {"mean": mean, "ci_low": mean, "ci_high": mean},
        "samples": {f"{bench}-{i}": [{"score": s}] for i, s in enumerate(scores)},
    }


@pytest.mark.parametrize(("checkpoints", "benches"), [(61, 1), (101, 2)])
def test_a_collapse_is_starred_in_a_table_of_60_and_200_cells(checkpoints, benches) -> None:
    # every later checkpoint falls from 100% to 0% (total) or to 1 right item of 20 (near): Holm
    # multiplies the smallest p-value by the number of cells, which a p-value floored at 2/2001
    # by 2,000 resamples cannot survive beyond 50 cells
    order = [f"c{j}" for j in range(checkpoints)]
    for later in ([0.0] * 20, [1.0] + [0.0] * 19):
        results = {
            label: {
                f"b{k}": _flat(label, f"b{k}", [1.0] * 20 if j == 0 else later)
                for k in range(benches)
            }
            for j, label in enumerate(order)
        }
        table = sweep.sweep_table(results, order)
        cells = [r for b in table["benchmarks"].values() for r in b["rows"] if "delta" in r]
        assert len(cells) == (checkpoints - 1) * benches
        assert all(r["significant"] for r in cells)


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_a_few_flipped_items_are_no_more_significant_than_the_exact_sign_test(n):
    # n items right in A, wrong in B: the exact two-sided sign test gives 2 * 0.5**n (1 at n=1)
    a, b = (_flat(label, "flip", [score] * n) for label, score in (("a", 1.0), ("b", 0.0)))
    assert cmp.compare(a, b)["p_value"] == pytest.approx(min(1.0, 2 * 0.5**n))


def test_identical_checkpoints_rarely_get_a_false_star() -> None:
    # 6 checkpoints of one model (5 cells), 60 paired items with independent 50% right answers,
    # 60 seeded sweeps: Holm keeps the family-wise rate near 5%
    rng = random.Random(7)
    starred = 0
    for _ in range(60):
        order = [f"c{j}" for j in range(6)]
        results = {
            label: {"b": _flat(label, "b", [float(rng.random() < 0.5) for _ in range(60)])}
            for label in order
        }
        rows = sweep.sweep_table(results, order)["benchmarks"]["b"]["rows"]
        starred += any(r.get("significant") for r in rows)
    assert starred / 60 <= 0.1


def test_sweep_stars_survive_holm_correction_over_every_cell(monkeypatch) -> None:
    # three cells over two benchmarks with raw p 0.01, 0.04 and 0.03: Holm multiplies the
    # ascending p-values by 3, 2 and 1 and keeps the running maximum, 0.03, 0.06 and 0.06,
    # so only the first change stays below 5% although all three are below it alone
    raw = {("b1", "c2"): 0.01, ("b1", "c3"): 0.04, ("b2", "c2"): 0.03}

    def fake_compare(ref: dict, result: dict) -> dict:
        return {
            "diff": 0.1,
            "ci_low": 0.01,
            "ci_high": 0.2,
            "p_b_better": 0.99,
            "p_value": raw[result["benchmark"], result["label"]],
            "significant": True,
        }

    monkeypatch.setattr(sweep, "compare", fake_compare)

    def run(bench: str, label: str) -> dict:
        metrics = {"mean": 0.5, "ci_low": 0.4, "ci_high": 0.6}
        samples = {"i": [{"score": 0.5}]}
        return {"benchmark": bench, "label": label, "metrics": metrics, "samples": samples}

    results = {
        "c1": {"b1": run("b1", "c1"), "b2": run("b2", "c1")},
        "c2": {"b1": run("b1", "c2"), "b2": run("b2", "c2")},
        "c3": {"b1": run("b1", "c3")},
    }
    table = sweep.sweep_table(results, ["c1", "c2", "c3"])
    cells = {
        (bench, row["label"]): (row["p_holm"], row["significant"])
        for bench, data in table["benchmarks"].items()
        for row in data["rows"]
        if "p_holm" in row
    }
    assert cells == {
        ("b1", "c2"): (pytest.approx(0.03), True),
        ("b1", "c3"): (pytest.approx(0.06), False),
        ("b2", "c2"): (pytest.approx(0.06), False),
    }
    assert "Holm" in sweep.sweep_markdown(table)


def test_load_checkpoints_validation(tmp_path) -> None:
    good = write(
        tmp_path / "c.json",
        {
            "checkpoints": [
                {"label": "a", "model": "m1", "base_url": "http://x/v1"},
                {"label": "b", "model": "m2"},
            ]
        },
    )
    assert sweep.load_checkpoints(good) == [
        {"label": "a", "model": "m1", "base_url": "http://x/v1"},
        {"label": "b", "model": "m2"},
    ]
    for bad in (
        [],
        [{"label": "a/b", "model": "m"}],
        [{"label": "a"}],
        [{"label": "a", "model": "m"}, {"label": "a", "model": "n"}],
        ["x"],
    ):
        with pytest.raises(EvalError):
            sweep.load_checkpoints(write(tmp_path / "bad.json", bad))
