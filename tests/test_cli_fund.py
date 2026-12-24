"""``vietquant fund run|demo``: outputs, exit codes and error messages."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_fund_runner import small_spec

from vietquant.cli.main import main


def _write_spec(tmp_path: Path, spec: dict | str) -> Path:
    path = tmp_path / "fund.json"
    path.write_text(spec if isinstance(spec, str) else json.dumps(spec), encoding="utf-8")
    return path


def test_run_writes_json_html_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    spec = _write_spec(tmp_path, small_spec())
    out = tmp_path / "out"
    code = main(
        [
            "fund", "run", str(spec),
            "--json", str(out / "r.json"),
            "--html", str(out / "r.html"),
            "--markdown", str(out / "r.md"),
        ]
    )  # fmt: skip
    assert code == 0
    printed = capsys.readouterr().out
    assert all(name in printed for name in ("r.json", "r.html", "r.md"))
    report = json.loads((out / "r.json").read_text())
    assert report["meta"]["seed"] == 11 and report["disclaimer"].startswith("SIMULATION")
    assert (out / "r.html").read_text().startswith("<!doctype html>")
    md = (out / "r.md").read_text()
    assert md.startswith("# Test fund") and "## Risk report" in md


def test_run_without_outputs_prints_markdown_and_seed_override(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    spec = _write_spec(tmp_path, small_spec())
    assert main(["fund", "run", str(spec)]) == 0
    first = capsys.readouterr().out
    assert first.startswith("# Test fund") and "SIMULATION" in first
    assert main(["fund", "run", str(spec), "--seed", "12", "--json", str(tmp_path / "a.json")]) == 0
    assert json.loads((tmp_path / "a.json").read_text())["meta"]["seed"] == 12
    assert main(["fund", "run", str(spec)]) == 0
    assert capsys.readouterr().out.endswith(first)  # deterministic stdout


def test_demo_runs_the_example_fund(tmp_path: Path) -> None:
    out = tmp_path / "demo.json"
    assert main(["fund", "demo", "--seed", "3", "--json", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["meta"]["seed"] == 3
    assert len(report["pods"]) == 4 and len(report["investors"]) == 3
    assert all(float(v) < 1e-12 for v in report["invariants"].values())
    assert {t["status"] for t in report["transactions"]} >= {"filled", "carried"}


def test_run_refuses_to_write_a_report_over_its_spec(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    spec = _write_spec(tmp_path, small_spec())
    before = spec.read_bytes()
    hard = tmp_path / "hard.json"
    hard.hardlink_to(spec)
    for flag, target in (("--json", spec), ("--markdown", hard), ("--html", spec)):
        assert main(["fund", "run", str(spec), flag, str(target)]) == 2
        assert f"{flag} {target} is an input of this command" in capsys.readouterr().err
    assert spec.read_bytes() == before


def test_errors_exit_2_with_one_line_message(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    bad = small_spec()
    bad["pods"][1]["capital"] = -1
    cases = {
        "missing": tmp_path / "nope.json",
        "not json": _write_spec(tmp_path, "{not json"),
        "wrong type": _write_spec(tmp_path, "[1, 2]"),
        "bad field": _write_spec(tmp_path, bad),
    }
    for label, path in cases.items():
        assert main(["fund", "run", str(path)]) == 2, label
        err = capsys.readouterr().err
        assert err.startswith("vietquant: error: ") and err.count("\n") == 1, (label, err)
    assert main(["fund", "run", str(cases["bad field"])]) == 2
    assert "pods[1].capital" in capsys.readouterr().err


def test_subcommand_is_required() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["fund"])
    assert exc.value.code == 2
