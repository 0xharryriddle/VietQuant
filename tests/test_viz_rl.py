"""Dashboards of the RL studies: walk-forward, tuning, multi-agent and offline evaluation."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
import shutil
import subprocess
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

import pytest

from vietquant.rl.marl import train_marl
from vietquant.rl.tune import TuneResult, run_tune
from vietquant.rl.validation import run_walk_forward
from vietquant.tables import Table
from vietquant.viz import render_dashboard
from vietquant.viz.builders import offline_payload, tune_payload, walk_forward_payload
from vietquant.viz.dashboard import validate_payload


@pytest.fixture(scope="module")
def walk_forward() -> dict[str, Any]:
    config = {
        "env": {
            "id": "vietquant/Trading-v0",
            "config": {
                "symbol": "SYN",
                "features": ["returns:1", "rsi:14"],
                "episode_length": 30,
                "random_start": True,
            },
        },
        "data": {"synthetic": {"symbols": ["SYN"], "periods": 600, "seed": 5}},
        "symbols": ["SYN"],
        "agent": {"name": "linear_q", "params": {"alpha": 0.05}},
        "walk_forward": {"train_bars": 200, "test_bars": 100, "episodes": 4, "n_boot": 100},
    }
    return walk_forward_payload(run_walk_forward(config), title="Tiny walk-forward")


@pytest.fixture(scope="module")
def tune_result() -> TuneResult:
    return run_tune(
        {
            "env": {"id": "vietquant/Liquidation-v0"},
            "agent": {"name": "ppo", "params": {}},
            "space": {"lr": {"loguniform": [0.001, 0.1]}},
            "method": "random",
            "options": {"n_trials": 4, "budget": 8},
            "validation": {"episodes": 6, "n_boot": 50},
        }
    )


@pytest.fixture(scope="module")
def tune(tune_result: TuneResult) -> dict[str, Any]:
    return tune_payload(tune_result)


@pytest.fixture(scope="module")
def marl() -> dict[str, Any]:
    result = train_marl(
        {
            "method": "independent",
            "market": {"horizon_s": 30},
            "agents": {
                "maker": {"role": "market_maker", "agent": "q_learning"},
                "trader": {"role": "trader", "agent": "baseline:imbalance"},
            },
            "iterations": 2,
            "episodes": 4,
            "eval_episodes": 2,
            "seed": 1,
        }
    )
    return result.payload()


@dataclass
class FakeStudy:
    summary: dict[str, Any]
    tables: dict[str, Table]


@pytest.fixture(scope="module")
def offline() -> dict[str, Any]:
    policies = ["fitted_q", "cql"]
    rows: list[tuple[Any, ...]] = [("behaviour", "behaviour", -8.5, -9.5, -7.5, None, 30)]
    for k, policy in enumerate(policies):
        for method in ["is", "wis", "dr", "fqe", "online"]:
            base = -10.0 + k
            ess = None if method in ("fqe", "online") else 0.4 / (k + 1)
            rows.append((policy, method, base + 0.3 * len(method), base - 1.0, base + 1.0, ess, 40))
    names = ["policy", "method", "estimate", "ci_low", "ci_high", "ess_fraction", "n_episodes"]
    estimates = Table({name: [r[i] for r in rows] for i, name in enumerate(names)})
    dataset = Table(
        {
            "episode": list(range(30)),
            "return": [-10.0 + (i % 7) * 0.5 for i in range(30)],
            "steps": [20] * 30,
        }
    )
    fit = Table(
        {
            "agent": ["fitted_q"] * 3 + ["cql"] * 3,
            "iteration": [0, 1, 2] * 2,
            "td_loss": [3.0, 2.0, 1.5, 3.5, 2.5, 2.0],
            "cql_penalty": [None, None, None, 0.9, 0.7, 0.6],
        }
    )
    summary = {
        "title": "Fake offline study",
        "env_id": "vietquant/Liquidation-v0",
        "seed": 0,
        "behaviour": {"policy": "twap", "epsilon": 0.2},
        "dataset": {"episodes": 30, "transitions": 600, "mean_return": -8.5, "n_actions": 5},
        "policies": policies,
        "methods": ["is", "wis", "dr", "fqe"],
        "gamma": 1.0,
        "best_online": "cql",
        "ope_ranking_agrees": True,
        "warnings": ["tiny fixture"],
    }
    return offline_payload(
        FakeStudy(summary, {"estimates": estimates, "dataset": dataset, "fit": fit})
    )


def test_builders_produce_valid_json_safe_payloads(walk_forward, tune, marl, offline) -> None:
    kinds = {"rl_walk_forward", "rl_tune", "marl", "rl_offline"}
    seen = set()
    for payload in (walk_forward, tune, marl, offline):
        validate_payload(payload)
        json.dumps(payload, allow_nan=False)
        seen.add(payload["kind"])
    assert seen == kinds


def test_walk_forward_payload_shape(walk_forward) -> None:
    p = walk_forward
    assert p["policies"][0] == "linear_q" and p["reference"] in p["policies"]
    n_folds = p["comparison"]["folds"][0]
    assert len(p["folds"]["fold"]) == n_folds * len(p["policies"])
    assert [s["policy"] for s in p["stitched"]["series"]] == p["policies"]
    assert all(s["equity"][0] == 1.0 for s in p["stitched"]["series"])
    assert {m["key"] for m in p["metrics"]} >= {"folds", "stitched_return", "diff_pvalue"}


def test_tune_payload_shape(tune) -> None:
    p = tune
    assert len(p["trials"]["trial"]) == 4 and p["best"]["trial"] in p["trials"]["trial"]
    assert set(p["selection"]) >= {"psr_zero", "dsr", "bootstrap_optimism", "pvalue_bonferroni"}
    assert json.loads(p["trials"]["params"][0]).keys() == {"lr"}


def test_non_finite_numbers_become_null() -> None:
    @dataclass
    class Study:
        summary: dict[str, Any]
        tables: dict[str, Table]

    estimates = Table(
        {
            "policy": ["a"],
            "method": ["is"],
            "estimate": [math.nan],
            "ci_low": [None],
            "ci_high": [math.inf],
            "ess_fraction": [None],
            "n_episodes": [3],
        }
    )
    dataset = Table({"episode": [0], "return": [1.0], "steps": [2]})
    summary = {
        "title": "t",
        "dataset": {"episodes": 1, "transitions": 2, "mean_return": math.nan},
        "policies": ["a"],
        "methods": ["is"],
        "best_online": None,
        "ope_ranking_agrees": None,
    }
    payload = offline_payload(Study(summary, {"estimates": estimates, "dataset": dataset}))
    validate_payload(payload)
    json.dumps(payload, allow_nan=False)
    assert payload["estimates"]["estimate"] == [None] and payload["estimates"]["ci_high"] == [None]


@pytest.mark.parametrize("fixture", ["walk_forward", "tune", "marl", "offline"])
def test_rendered_html_embeds_kind_and_renderer(fixture, request) -> None:
    payload = request.getfixturevalue(fixture)
    html = render_dashboard(payload)
    assert f'"kind":"{payload["kind"]}"' in html
    assert "buildWalkForward" in html and "buildOffline" in html
    assert "</script><script" not in html.split('id="vq-data"', 1)[1].split("</script>", 1)[0]


def broken(payload: dict[str, Any], *path: Any, value: Any) -> dict[str, Any]:
    out = copy.deepcopy(payload)
    node: Any = out
    for key in path[:-1]:
        node = node[key]
    if value is KeyError:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return out


@pytest.mark.parametrize(
    ("fixture", "path", "value"),
    [
        ("walk_forward", ("folds", "fold"), [0]),  # unequal columns
        ("walk_forward", ("policies",), []),
        ("walk_forward", ("reference",), "nope"),
        ("walk_forward", ("stitched", "series", 0, "equity"), [1.0]),
        ("walk_forward", ("stitched", "series"), []),
        ("walk_forward", ("comparison", "policy"), ["x"]),
        ("walk_forward", ("config",), KeyError),
        ("tune", ("trials", "score", 0), "high"),
        ("tune", ("trials", "params"), []),
        ("tune", ("best", "trial"), -1),
        ("tune", ("best", "params"), [1]),
        ("tune", ("maximize",), "yes"),
        ("tune", ("selection",), {"n_configs": 1}),
        ("offline", ("estimates", "estimate", 0), "x"),
        ("offline", ("estimates", "policy", 0), "ghost"),
        ("offline", ("estimates", "ci_low"), []),
        ("offline", ("summary", "ope_ranking_agrees"), "yes"),
        ("offline", ("dataset", "return", 0), math.nan),
        ("offline", ("fit", "td_loss"), [1.0]),
        ("marl", ("tables",), {}),
        ("marl", ("tables", "training", "rows", 0), [1]),
        ("marl", ("series", "training", "y"), ["no_such_column"]),
        ("marl", ("method",), 3),
        ("marl", ("summary",), []),
    ],
)
def test_validators_reject_malformed_payloads(request, fixture, path, value) -> None:
    payload = request.getfixturevalue(fixture)
    with pytest.raises(ValueError, match="invalid dashboard payload"):
        validate_payload(broken(payload, *path, value=value))


def test_marl_payload_needs_no_metrics(marl) -> None:
    assert "metrics" not in marl
    validate_payload(marl)


def test_javascript_is_syntactically_valid(tmp_path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = files("vietquant.viz").joinpath("assets", "dashboard.js").read_text(encoding="utf-8")
    target = tmp_path / "dashboard.js"
    target.write_text(script, encoding="utf-8")
    done = subprocess.run([node, "--check", str(target)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_real_offline_study_renders() -> None:
    study_module = pytest.importorskip("vietquant.rl.offline_study")
    study = study_module.run_offline_study(
        {
            "seed": 1,
            "env": {"id": "vietquant/OrderRouting-v0", "config": {"n_orders": 3}},
            "behaviour": {"policy": "greedy", "epsilon": 0.5},
            "dataset": {"episodes": 20},
            "agents": [{"name": "fitted_q", "params": {}}],
            "evaluate": {"methods": ["is", "fqe"], "n_boot": 20, "online_episodes": 5},
        }
    )
    payload = study.payload()
    validate_payload(payload)
    assert payload["kind"] == "rl_offline"
    assert '"kind":"rl_offline"' in render_dashboard(payload)


def test_tune_payload_says_why_the_corrected_score_is_empty(tune_result: TuneResult) -> None:
    why = (
        "the score is not the mean episode return, so the bootstrap optimism "
        "(in return units) cannot be subtracted from it"
    )
    report = {**tune_result.selection, "corrected_score": None, "corrected_score_reason": why}
    payload = tune_payload(dataclasses.replace(tune_result, selection=report))
    validate_payload(payload)
    assert payload["selection"]["corrected_score"] is None
    assert payload["selection"]["corrected_score_reason"] == why
    assert tune_payload(tune_result)["selection"]["corrected_score_reason"] is None
    with pytest.raises(ValueError, match="corrected_score_reason"):
        validate_payload(broken(payload, "selection", "corrected_score_reason", value=3))


def test_rl_verdict_calls_a_difference_without_p_value_untested(tmp_path) -> None:
    """One test path each leaves nothing to pair: the run statement and its KPI say the difference
    is untested, in English and Vietnamese, instead of reading the missing p-value as not
    significant."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = files("vietquant.viz").joinpath("assets", "dashboard.js").read_text(encoding="utf-8")
    parts = [
        script[script.index("const VI = {") : script.index("const L10N_ATTRS")],  # tr and its table
        re.search(r"^const isNum = .*$", script, re.M).group(0),
        re.search(r"^function rlVerdict\(.*?^\}$", script, re.S | re.M).group(0),
    ]
    probe = tmp_path / "verdict.js"
    probe.write_text(
        "\n".join(parts)
        + """
const say = (v) => [v.said, v.ctx, tr(v.said), tr(v.ctx)];
console.log(JSON.stringify({
  none: say(rlVerdict(null, 'n/a')), missing: say(rlVerdict(NaN, 'n/a')),
  low: say(rlVerdict(0.01, '0.010')).slice(0, 2), high: say(rlVerdict(0.4, '0.400')).slice(0, 2),
}));
""",
        encoding="utf-8",
    )
    done = subprocess.run([node, str(probe)], capture_output=True, text=True, check=True)
    untested = [
        " is untested: one path each, no p-value.",
        "untested, one path each",
        " chưa được kiểm định: mỗi bên một đường, không có p-value.",
        "chưa kiểm định, mỗi bên một đường",
    ]
    assert json.loads(done.stdout) == {
        "none": untested,
        "missing": untested,
        "low": [" is significant", "paired p = 0.010"],
        "high": [" is not significant", "paired p = 0.400"],
    }


def test_tune_selection_accepts_sharpe_basis(tune) -> None:
    assert "sharpe_basis" in tune["selection"]
    ok = broken(tune, "selection", "sharpe_basis", value="excess_over_reference")
    validate_payload(ok)
    with pytest.raises(ValueError, match="sharpe_basis"):
        validate_payload(broken(tune, "selection", "sharpe_basis", value=3))
