"""``vietquant diag run | report | compare``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from vietquant import diagnostics as diag
from vietquant.cli.diag import add_diag_parser, run_diag_command

BACKTEST = {
    "data": {"synthetic": {"symbols": ["AAA"], "periods": 40, "seed": 1}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 10}},
}


@pytest.fixture(autouse=True)
def clean_state():
    was_on = diag.enabled()
    diag.disable()
    diag.reset()
    yield
    diag.disable()
    diag.reset()
    if was_on:
        diag.enable()


def diag_command(*argv: str) -> int:
    """Parse ``vietquant diag ARGV`` with a parser that holds only ``diag``."""
    parser = argparse.ArgumentParser(prog="vietquant")
    add_diag_parser(parser.add_subparsers(dest="command", required=True))
    return run_diag_command(parser.parse_args(["diag", *argv]))


def save_run(path: Path, ns: int, *, calls: int = 10, errors: int = 0, bars: int = 10) -> Path:
    """A saved diagnostics file with one engine timing, one lab timing and a counter."""
    diag.reset()
    diag.enable()
    for _ in range(calls):
        diag.observe("vietquant.backtest.engine", "run", ns)
    diag.observe("vietquant.lab", "payload", 500)
    for _ in range(errors):
        diag.record_error("vietquant.backtest.engine", "run", RuntimeError("boom"))
    diag.count("vietquant.backtest.engine", "bars", bars)
    diag.disable()
    diag.dump(path)
    diag.reset()
    return path


# ----------------------------------------------------------------------------- run


def test_run_executes_the_command_and_reports_its_layers_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps(BACKTEST), "utf-8")
    saved = tmp_path / "diag.json"
    code = diag_command("run", "--out", str(saved), "--", "lab", "backtest", str(config))
    captured = capsys.readouterr()
    assert code == 0
    assert json.loads(captured.out)["annual_returns"]  # the command's own output, untouched
    for needle in ("engines", "runs", "agents", "vietquant.backtest.engine", "strategy.on_bar"):
        assert needle in captured.err
    data = diag.load(saved)
    timings = {(r["component"], r["operation"]): r for r in data["timings"]}
    assert timings["vietquant.backtest.engine", "strategy.on_bar"]["calls"] == 40
    assert timings["vietquant.cli", "command lab"]["layer"] == "agents"
    assert {c["metric"]: c["value"] for c in data["counters"]}["bars"] == 40
    assert not diag.enabled()  # the switch is put back


def test_run_returns_the_exit_code_of_the_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert diag_command("run", "--", "layers", "show", "no_such_layer") == 2
    captured = capsys.readouterr()
    assert "unknown layer" in captured.err and "layers (by own time" in captured.err
    assert diag_command("run", "--", "layers", "bogus") == 2  # an argparse exit, not a crash
    assert diag_command("run", "--", "layers", "check") == 0


def test_run_starts_from_nothing_and_leaves_a_user_switch_alone(
    capsys: pytest.CaptureFixture[str],
) -> None:
    diag.enable()
    diag.observe("vietquant.lab", "older", 1)
    assert diag_command("run", "--", "layers", "list") == 0
    assert "older" not in capsys.readouterr().err
    assert diag.enabled()  # it was on before, so it stays on


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["run"], "needs a command"),
        (["run", "--"], "needs a command"),
        (["run", "--", "diag", "report", "x"], "cannot wrap"),
    ],
)
def test_run_refuses_nothing_to_run_and_itself(
    argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert diag_command(*argv) == 2
    assert message in capsys.readouterr().err


# ----------------------------------------------------------------------------- report


def test_report_prints_one_layer_and_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    saved = save_run(tmp_path / "a.json", 2_000, errors=1)
    assert diag_command("report", str(saved)) == 0
    text = capsys.readouterr().out
    assert "vietquant.backtest.engine" in text and "vietquant.lab" in text
    assert diag_command("report", str(saved), "--layer", "engines") == 0
    text = capsys.readouterr().out
    assert "vietquant.backtest.engine" in text and "vietquant.lab" not in text
    assert "RuntimeError" in text
    assert diag_command("report", str(saved), "--layer", "runs", "--json") == 0
    document = json.loads(capsys.readouterr().out)
    assert [r["component"] for r in document["timings"]] == ["vietquant.lab"]
    assert document["errors"] == [] and document["schema"] == diag.SCHEMA
    assert diag_command("report", str(saved), "--top", "1", "--json") == 0
    assert len(json.loads(capsys.readouterr().out)["timings"]) == 1


def test_report_rejects_a_bad_file_and_an_unknown_layer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    saved = save_run(tmp_path / "a.json", 100)
    assert diag_command("report", str(saved), "--layer", "basement") == 2
    assert "unknown layer" in capsys.readouterr().err
    other = tmp_path / "other.json"
    other.write_text("{}", "utf-8")
    assert diag_command("report", str(other)) == 2
    assert "not a vietquant.diagnostics/1" in capsys.readouterr().err
    assert diag_command("report", str(tmp_path / "missing.json")) == 2
    assert diag_command("report", str(saved), "--layer", "external") == 0


# ----------------------------------------------------------------------------- compare


def test_compare_lists_what_got_slower_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = save_run(tmp_path / "before.json", 1_000, bars=10)
    after = save_run(tmp_path / "after.json", 5_000, errors=3, bars=25)
    assert diag_command("compare", str(before), str(after)) == 0
    text = capsys.readouterr().out
    first = next(line for line in text.splitlines() if "vietquant" in line)
    assert "vietquant.backtest.engine" in first  # +40 us beats the unchanged lab stage
    assert "x5.00" in first and "0->3" in first and "+40.0 us" in first
    assert "bars" in text and "+15" in text  # the counter that changed
    assert diag_command("compare", str(before), str(after), "--json") == 0
    document = json.loads(capsys.readouterr().out)
    row = document["components"][0]
    assert (row["total_a"], row["total_b"], row["mean_ratio"]) == (10_000, 50_000, 5.0)
    assert document["regressions"] == []


def test_compare_can_fail_a_build_on_a_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = save_run(tmp_path / "before.json", 1_000)
    slower = save_run(tmp_path / "slower.json", 1_500)
    broken = save_run(tmp_path / "broken.json", 1_000, errors=1)
    same = save_run(tmp_path / "same.json", 1_000)
    assert diag_command("compare", str(before), str(slower), "--fail-on-regression", "60") == 0
    assert diag_command("compare", str(before), str(slower), "--fail-on-regression", "40") == 1
    assert "regression: vietquant.backtest.engine run: mean x1.50" in capsys.readouterr().out
    assert diag_command("compare", str(before), str(broken), "--fail-on-regression", "500") == 1
    assert diag_command("compare", str(before), str(same), "--fail-on-regression", "0") == 0
    capsys.readouterr()
    assert (
        diag_command("compare", str(before), str(slower), "--fail-on-regression", "10", "--json")
        == 1
    )
    assert json.loads(capsys.readouterr().out)["regressions"] == [
        ["vietquant.backtest.engine", "run"]
    ]


# ----------------------------------------------------------------------------- the real parser


def _wired() -> bool:
    from vietquant.cli.parser import build_parser

    try:
        build_parser().parse_args(["diag", "report", "x"])
    except SystemExit:
        return False
    return True


@pytest.mark.skipif(not _wired(), reason="the integrator adds `diag` to cli/parser.py and main.py")
def test_diag_is_a_top_level_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from vietquant.cli.main import main

    saved = save_run(tmp_path / "a.json", 100)
    assert main(["diag", "report", str(saved), "--layer", "engines"]) == 0
    assert "vietquant.backtest.engine" in capsys.readouterr().out
    assert main(["diag", "run", "--", "layers", "check"]) == 0
