"""``vietquant rl``: envs, run, evaluate and check commands, outputs and exit codes."""

from __future__ import annotations

import copy
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from vietquant.cli.main import main
from vietquant.rl.registry import list_envs

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "lab"
SMALL: dict[str, Any] = {
    "title": "cli experiment",
    "seed": 1,
    "env": {
        "id": "vietquant/Trading-v0",
        "config": {
            "data": {"synthetic": {"symbols": ["SYN"], "periods": 400, "seed": 3}},
            "features": ["returns:1", "rsi:14"],
            "episode_length": 20,
            "random_start": True,
        },
    },
    "split": {"train_end": "2019-10-01T00:00:00Z"},
    "agent": {"name": "q_learning", "params": {"bins": 3}},
    "train": {"episodes": 20, "eval_every": 10, "eval_episodes": 2},
    "evaluate": {"episodes": 6, "n_boot": 100},
}


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["rl", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def write_json(path: Path, value: Any) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- envs


def test_envs_lists_every_registered_environment(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "envs")
    assert code == 0 and err == ""
    for env_id in ("Trading-v0", "Portfolio-v0", "Execution-v0", "MarketMaking-v0"):
        assert f"vietquant/{env_id}:" in out
    assert "observation (10):" in out and "action: 9 discrete" in out
    assert "box" in out  # the portfolio environment has a continuous action


def test_envs_json_describes_spaces(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = run(capsys, "envs", "--json")
    rows = {row["id"]: row for row in json.loads(out)}
    assert code == 0 and len(rows) == len(list_envs())
    trading = rows["vietquant/Trading-v0"]
    assert trading["action"] == {"type": "discrete", "n": 3, "names": ["short", "flat", "long"]}
    assert trading["observation"]["size"] == len(trading["observation"]["names"])
    portfolio = rows["vietquant/Portfolio-v0"]["action"]
    assert portfolio["type"] == "box" and len(portfolio["low"]) == len(portfolio["names"]) == 4
    assert rows["vietquant/MarketMaking-v0"]["action"]["n"] == 36


# --------------------------------------------------------------------------- run


def test_run_prints_summary_and_writes_every_output(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config = write_json(tmp_path / "exp.json", SMALL)
    html, export, agent = tmp_path / "out" / "rl.html", tmp_path / "tables", tmp_path / "agent.json"
    code, out, err = run(
        capsys, "run", str(config), "--html", str(html), "--export", str(export),
        "--save-agent", str(agent),
    )  # fmt: skip
    assert code == 0 and err == ""
    assert "cli experiment: vietquant/Trading-v0, agent q_learning" in out
    assert (
        "trained 20 episodes" in out and "out-of-sample, 6 episodes (reference buy_and_hold)" in out
    )
    assert "agent " in out and "warning: Simulated results" in out and "exported 5 tables" in out
    page = html.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and '"kind":"rl"' in page
    assert json.loads(agent.read_text())["type"] == "q_learning"
    with (export / "comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["policy"] for r in rows][0] == "agent" and len(rows) == 5
    assert (export / "learning_curve.csv").is_file() and (export / "test_rollout.csv").is_file()


def test_run_json_output_is_strict_json(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, out, _ = run(capsys, "run", str(write_json(tmp_path / "e.json", SMALL)), "--json")
    summary = json.loads(out)
    assert code == 0 and summary["env"]["id"] == "vietquant/Trading-v0"
    assert summary["test"]["reference"] == "buy_and_hold" and summary["warnings"]


def test_run_parquet_export(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    export = tmp_path / "parquet"
    code, _, _ = run(
        capsys, "run", str(write_json(tmp_path / "e.json", SMALL)), "--export", str(export),
        "--format", "parquet",
    )  # fmt: skip
    assert code == 0 and (export / "evaluation.parquet").is_file()


@pytest.mark.parametrize("name", ["trading", "portfolio", "execution", "market_making"])
def test_example_configs_run_from_the_cli(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, name: str
) -> None:
    config = json.loads((EXAMPLES / f"rl_{name}.json").read_text())
    params = config["agent"]["params"]
    per = params.get("population", 1) * params.get("rollouts_per_candidate", 1)
    config["train"] = {"episodes": 2 * per, "eval_every": per, "eval_episodes": 2}
    config["evaluate"] = {**config["evaluate"], "episodes": 3, "n_boot": 100}
    path = write_json(tmp_path / f"{name}.json", config)
    code, out, err = run(capsys, "run", str(path), "--html", str(tmp_path / "x.html"), "--json")
    assert code == 0 and err == ""
    assert json.loads(out)["test"]["episodes"] == 3


def test_portfolio_example_runs_in_full_within_budget(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    started = time.perf_counter()
    code, out, err = run(
        capsys, "run", str(EXAMPLES / "rl_portfolio.json"), "--html", str(tmp_path / "p.html")
    )
    assert code == 0 and err == ""
    assert time.perf_counter() - started < 60 * _TIME_SCALE
    assert "trained 1600 episodes" in out and "out-of-sample, 30 episodes" in out


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({**SMALL, "bogus": 1}, "bogus"),
        ({**SMALL, "split": {}}, "train_end"),
        ({**SMALL, "agent": {"name": "nope"}}, "agent.name"),
        ({**SMALL, "evaluate": {"baselines": ["twap"]}}, "evaluate.baselines[0]"),
        ([], "config"),
    ],
)
def test_run_rejects_invalid_config(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, config: Any, message: str
) -> None:
    code, out, err = run(capsys, "run", str(write_json(tmp_path / "bad.json", config)))
    assert code == 2 and out == ""
    assert err.startswith("vietquant: error: ") and message in err


def test_run_rejects_missing_and_malformed_files(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    missing = tmp_path / "missing.json"
    code, _, err = run(capsys, "run", str(missing))
    assert code == 2
    assert err == f"vietquant: error: cannot read {missing}: No such file or directory\n"
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    code, _, err = run(capsys, "run", str(broken))
    assert code == 2 and err == (
        f"vietquant: error: invalid JSON in {broken} at line 1, column 2: "
        "Expecting property name enclosed in double quotes\n"
    )
    duplicate = tmp_path / "dup.json"
    duplicate.write_text('{"env": {}, "env": {}}', encoding="utf-8")
    assert run(capsys, "run", str(duplicate))[0] == 2


def test_run_requires_a_config_argument(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["rl", "run"])
    assert caught.value.code == 2
    assert "config" in capsys.readouterr().err


# --------------------------------------------------------------------------- evaluate


def test_evaluate_reproduces_the_trained_agents_test_results(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config = write_json(tmp_path / "exp.json", SMALL)
    agent = tmp_path / "agent.json"
    code, out, _ = run(capsys, "run", str(config), "--json", "--save-agent", str(agent))
    trained = json.loads(out)
    code2, out2, err2 = run(capsys, "evaluate", str(config), "--agent", str(agent), "--json")
    assert code == code2 == 0 and err2 == ""
    evaluated = json.loads(out2)
    assert evaluated["train"] is None and evaluated["test"] == trained["test"]
    code3, text, _ = run(capsys, "evaluate", str(config), "--agent", str(agent))
    assert code3 == 0 and "trained" not in text and "out-of-sample, 6 episodes" in text


def test_evaluate_rejects_bad_agents(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    config = write_json(tmp_path / "exp.json", SMALL)
    code, _, err = run(capsys, "evaluate", str(config), "--agent", str(tmp_path / "nope.json"))
    assert code == 2 and f"cannot read {tmp_path / 'nope.json'}" in err
    for payload in ({"type": "q_learning"}, [1], {"type": "ppo", "version": 1}):
        bad = write_json(tmp_path / "bad_agent.json", payload)
        code, out, err = run(capsys, "evaluate", str(config), "--agent", str(bad))
        assert code == 2 and out == "" and err.startswith("vietquant: error: ")


def test_evaluate_rejects_an_agent_for_another_environment(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config = write_json(tmp_path / "exp.json", SMALL)
    agent = tmp_path / "agent.json"
    run(capsys, "run", str(config), "--save-agent", str(agent))
    other = copy.deepcopy(json.loads((EXAMPLES / "rl_execution.json").read_text()))
    code, _, err = run(
        capsys, "evaluate", str(write_json(tmp_path / "ex.json", other)), "--agent", str(agent)
    )
    assert code == 2 and "observation values" in err


# --------------------------------------------------------------------------- check


@pytest.mark.parametrize(
    "env_id",
    ["vietquant/Trading-v0", "vietquant/Portfolio-v0", "vietquant/Execution-v0",
     "vietquant/MarketMaking-v0"],
)  # fmt: skip
def test_check_reports_contract_and_speed(capsys: pytest.CaptureFixture[str], env_id: str) -> None:
    code, out, err = run(capsys, "check", env_id)
    assert code == 0 and err == ""
    assert f"{env_id}: contract OK" in out and "observation:" in out and "steps/s" in out


def test_check_accepts_an_env_config(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    config = write_json(tmp_path / "env.json", {"horizon_s": 4, "quantity": 20})
    code, out, _ = run(capsys, "check", "vietquant/Execution-v0", "--config", str(config))
    assert code == 0 and "action: discrete(9)" in out


def test_check_rejects_unknown_envs_and_bad_configs(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, out, err = run(capsys, "check", "vietquant/Nope-v0")
    assert code == 2 and out == "" and err == "vietquant: error: invalid rl input\n"
    bad = write_json(tmp_path / "bad.json", {"horizon_s": -1})
    assert run(capsys, "check", "vietquant/Execution-v0", "--config", str(bad))[0] == 2
    listy = write_json(tmp_path / "list.json", [1])
    assert run(capsys, "check", "vietquant/Execution-v0", "--config", str(listy))[0] == 2
