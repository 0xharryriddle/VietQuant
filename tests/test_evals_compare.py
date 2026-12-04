"""Paired comparison and gating (``vietquant.evals.compare``) and the checkpoint sweep table."""

from __future__ import annotations

import copy
import json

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
