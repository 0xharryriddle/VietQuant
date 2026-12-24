"""``vietquant regime``: study and classify commands, outputs and exit codes."""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from vietquant.cli.main import main
from vietquant.research import validation

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "lab" / "regime_study.json"
SMALL: dict[str, Any] = {
    "title": "cli study",
    "data": {"synthetic": {"symbols": ["IDX"], "periods": 400, "seed": 5}},
    "spec": {
        "vol_window": 10,
        "dir_window": 10,
        "percentile_window": 80,
        "min_duration": 3,
    },
    "strategies": {"trend": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}}},
}


@pytest.fixture(autouse=True)
def fresh_holdouts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validation, "_USED", {})


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["regime", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def write_config(tmp_path: Path, config: Any) -> Path:
    path = tmp_path / "study.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def test_study_prints_summary_and_writes_outputs(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config = write_config(tmp_path, SMALL)
    html, export = tmp_path / "out" / "study.html", tmp_path / "tables"
    code, out, err = run(capsys, "study", str(config), "--html", str(html), "--export", str(export))
    assert code == 0 and err == ""
    assert "cli study: IDX, 400 bars" in out and "switches:" in out and "exported" in out
    page = html.read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>") and '"kind":"regime"' in page
    assert (export / "regimes.csv").is_file() and (export / "regime_performance.csv").is_file()
    with (export / "regimes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 400 and "regime" in rows[0]


def test_study_json_output_is_strict_json(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, out, _ = run(capsys, "study", str(write_config(tmp_path, SMALL)), "--json")
    assert code == 0
    summary = json.loads(out)
    assert summary["symbol"] == "IDX" and "regimes" in summary and "uses" in summary


def test_study_parquet_export(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    export = tmp_path / "parquet"
    code, _, _ = run(
        capsys, "study", str(write_config(tmp_path, SMALL)), "--export", str(export),
        "--format", "parquet",
    )  # fmt: skip
    assert code == 0 and (export / "regimes.parquet").is_file()


def test_example_config_runs_within_budget(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    started = time.perf_counter()
    code, out, err = run(capsys, "study", str(EXAMPLE), "--html", str(tmp_path / "e.html"))
    assert code == 0 and err == ""
    assert time.perf_counter() - started < 60 * _TIME_SCALE
    assert "walk-forward OOS Sharpe" in out


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({**SMALL, "bogus": 1}, "bogus"),
        ({**SMALL, "spec": {**SMALL["spec"], "shift": 0}}, "spec.shift"),
        ({"spec": {}}, "data"),
        ([], "config"),
    ],
)
def test_study_rejects_invalid_config(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, config: Any, message: str
) -> None:
    code, out, err = run(capsys, "study", str(write_config(tmp_path, config)))
    assert code == 2 and out == ""
    assert err.startswith("vietquant: error: ") and message in err


def test_study_rejects_missing_and_malformed_files(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    missing = tmp_path / "missing.json"
    code, _, err = run(capsys, "study", str(missing))
    assert code == 2
    assert err == f"vietquant: error: cannot read {missing}: No such file or directory\n"
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    code, _, err = run(capsys, "study", str(broken))
    assert code == 2 and err == (
        f"vietquant: error: invalid JSON in {broken} at line 1, column 2: "
        "Expecting property name enclosed in double quotes\n"
    )
    duplicate = tmp_path / "dup.json"
    duplicate.write_text('{"data": {}, "data": {}}', encoding="utf-8")
    assert run(capsys, "study", str(duplicate))[0] == 2


@pytest.fixture
def bars_csv(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> Path:
    path = tmp_path / "bars.csv"
    code = main(["lab", "synth", "--symbols", "IDX,TECH", "--periods", "300", "--out", str(path)])
    capsys.readouterr()
    assert code == 0
    return path


def test_classify_prints_and_writes_csv(
    capsys: pytest.CaptureFixture[str], bars_csv: Path, tmp_path: Path
) -> None:
    code, out, _ = run(capsys, "classify", str(bars_csv), "--symbol", "IDX")
    assert code == 0
    rows = list(csv.DictReader(out.splitlines()))
    assert len(rows) == 300 and rows[-1]["regime"].split("_")[0] in {"trend", "range"}
    target = tmp_path / "labels.csv"
    spec = json.dumps({"vol_window": 10, "percentile_window": 60, "hysteresis": 0.1})
    code, out, _ = run(
        capsys, "classify", str(bars_csv), "--symbol", "TECH", "--spec", spec, "--out", str(target)
    )
    assert code == 0 and out == "" and target.read_text().startswith("ts,close,ret")


@pytest.mark.parametrize(
    ("extra", "cause"),
    [
        (["--symbol", "NOPE"], "unknown symbol 'NOPE'"),
        (["--symbol", "IDX", "--spec", "{bad"], "--spec: Expecting property name"),
        (["--symbol", "IDX", "--spec", '{"bogus": 1}'], "--spec: unknown field 'bogus'"),
        (["--symbol", "IDX", "--spec", '{"vol_quantile": 5}'], "--spec: vol_quantile must be"),
        (["--symbol", "IDX", "--spec", "[]"], "--spec: spec must be an object"),
    ],
)
def test_classify_rejects_invalid_input_and_names_the_cause(
    capsys: pytest.CaptureFixture[str], bars_csv: Path, extra: list[str], cause: str
) -> None:
    code, out, err = run(capsys, "classify", str(bars_csv), *extra)
    assert code == 2 and out == "" and err.startswith(f"vietquant: error: {cause}")


def test_classify_rejects_missing_file(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, _, err = run(capsys, "classify", str(tmp_path / "x.csv"), "--symbol", "IDX")
    assert code == 2 and err.startswith("vietquant: error: ")


def test_jump_prints_online_labels_and_flags_insample(
    capsys: pytest.CaptureFixture[str], bars_csv: Path, tmp_path: Path
) -> None:
    with bars_csv.open(newline="") as stream:
        stamps = [r["timestamp"] for r in csv.DictReader(stream) if r["symbol"] == "IDX"]
    cut = stamps[200]
    code, out, err = run(
        capsys, "jump", str(bars_csv), "--symbol", "IDX", "--penalty", "20", "--train-end", cut
    )
    assert code == 0 and err == ""
    rows = list(csv.DictReader(out.splitlines()))
    assert rows and set(rows[0]) == {"ts", "ret", "state", "p_state_0", "p_state_1"}
    assert {r["state"] for r in rows} <= {"0", "1"}
    target = tmp_path / "jump.csv"
    code, out, err = run(
        capsys, "jump", str(bars_csv), "--symbol", "IDX", "--insample", "--out", str(target)
    )
    assert code == 0 and out == "" and "look-ahead" in err
    assert target.read_text().startswith("ts,ret,state")


@pytest.mark.parametrize("command", ["classify", "jump"])
def test_out_refuses_to_replace_the_bars(
    capsys: pytest.CaptureFixture[str], bars_csv: Path, command: str
) -> None:
    before = bars_csv.read_bytes()
    code, out, err = run(capsys, command, str(bars_csv), "--symbol", "IDX", "--out", str(bars_csv))
    assert code == 2 and out == ""
    assert err == (
        f"vietquant: error: --out {bars_csv} is an input of this command; "
        "choose another output path\n"
    )
    assert bars_csv.read_bytes() == before


def test_study_html_refuses_to_replace_the_config(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config = write_config(tmp_path, SMALL)
    before = config.read_bytes()
    code, out, err = run(capsys, "study", str(config), "--html", str(config))
    assert code == 2 and out == "" and f"--html {config} is an input of this command" in err
    assert config.read_bytes() == before


@pytest.mark.parametrize("command", ["classify", "jump"])
def test_out_path_that_cannot_be_looked_at_is_a_file_error(
    capsys: pytest.CaptureFixture[str], bars_csv: Path, command: str
) -> None:
    target = bars_csv.parent / ("x" * 300 + ".csv")  # longer than any file system allows
    code, out, err = run(capsys, command, str(bars_csv), "--symbol", "IDX", "--out", str(target))
    assert code == 2 and out == ""
    assert err.startswith("vietquant: error: cannot read or write")


@pytest.mark.parametrize(
    ("extra", "cause"),
    [
        (["--symbol", "NOPE"], "unknown symbol 'NOPE'"),
        (["--symbol", "IDX", "--n-states", "9"], "n_states must be an integer in [2, 4]"),
        (["--symbol", "IDX", "--train-end", "2020-13-01"], "--train-end: month must be in 1..12"),
    ],
)
def test_jump_rejects_invalid_input_and_names_the_cause(
    capsys: pytest.CaptureFixture[str], bars_csv: Path, extra: list[str], cause: str
) -> None:
    code, out, err = run(capsys, "jump", str(bars_csv), *extra)
    assert code == 2 and out == "" and err == f"vietquant: error: {cause}\n"
