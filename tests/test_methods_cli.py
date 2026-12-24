"""``vietquant methods``: research methods on local CSV files, outputs and exit codes."""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_factor_zoo import zoo

from vietquant.cli.main import main


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["methods", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def write(path: Path, columns: dict[str, list[object]]) -> Path:
    names = list(columns)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows(zip(*(columns[n] for n in names), strict=True))
    return path


def test_conformal_var_reports_the_backtest(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rng = random.Random(1)
    data = write(tmp_path / "r.csv", {"ret": [rng.gauss(0, 0.01) for _ in range(800)]})
    table = tmp_path / "var.csv"
    code, out, err = run(
        capsys, "conformal-var", str(data), "--level", "0.95", "--gamma", "0.01",
        "--out", str(table),
    )  # fmt: skip
    assert code == 0 and err == ""
    summary = json.loads(out)
    assert summary["n_scored"] == 550 and abs(summary["exceed_rate"] - 0.05) < 0.03
    assert table.read_text().startswith("t,loss,var")


def test_out_refuses_to_replace_the_input(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rng = random.Random(1)
    data = write(tmp_path / "r.csv", {"ret": [rng.gauss(0, 0.01) for _ in range(300)]})
    before = data.read_bytes()
    same = tmp_path / "." / "r.csv"  # another spelling of the same file
    code, out, err = run(capsys, "conformal-var", str(data), "--warmup", "50", "--out", str(same))
    assert code == 2 and out == "" and f"--out {same} is an input of this command" in err
    assert data.read_bytes() == before


def test_forecast_compare_prefers_the_better_forecast(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rng = random.Random(2)
    signal = [rng.gauss(0, 1) for _ in range(400)]
    y = [s + rng.gauss(0, 1) for s in signal]
    data = write(
        tmp_path / "f.csv",
        {"y": y, "good": signal, "bad": [rng.gauss(0, 1) for _ in signal], "note": ["x"] * 400},
    )
    code, out, _ = run(capsys, "forecast-compare", str(data), "--actual", "y", "--a", "good",
                       "--b", "bad")  # fmt: skip
    summary = json.loads(out)
    assert code == 0 and summary["n"] == 400
    assert summary["oos_r2_a"] > 0 > summary["oos_r2_b"]
    assert summary["mean_loss_diff"] < 0 and summary["dm_pvalue"] < 0.01


def test_factor_test_runs_the_double_selection(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    returns, cand, controls = zoo(2, priced=True, t=400, n=40, p=6)
    assets = write(tmp_path / "a.csv", {f"a{i}": [r[i] for r in returns] for i in range(40)})
    g = write(tmp_path / "g.csv", {"ts": list(range(400)), **cand})
    h = write(tmp_path / "h.csv", controls)
    table = tmp_path / "zoo.csv"
    code, out, err = run(capsys, "factor-test", str(assets), "--candidates", str(g),
                         "--controls", str(h), "--seed", "1", "--out", str(table))  # fmt: skip
    assert code == 0 and err == ""
    summary = json.loads(out)
    assert summary["inference"] == "asymptotic" and summary["n_assets"] == 40
    row = summary["factors"][0]
    assert row["factor"] == "g" and row["se"] > 0 and "h0" in row["selected"].split(";")
    assert table.read_text().startswith("factor,risk_price")


def test_learn_portfolio_from_a_panel(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    rng = random.Random(3)
    start = datetime(2020, 1, 1, tzinfo=UTC)
    cols: dict[str, list[object]] = {"symbol": [], "ts": [], "sig": [], "fwd_ret_1": []}
    for t in range(150):
        for i in range(10):
            s = rng.gauss(0, 1)
            cols["symbol"].append(f"S{i}")
            cols["ts"].append((start + timedelta(days=t)).isoformat())
            cols["sig"].append(s)
            cols["fwd_ret_1"].append(0.003 * s + rng.gauss(0, 0.01))
    panel = write(tmp_path / "p.csv", cols)
    end = (start + timedelta(days=100)).isoformat()
    code, out, err = run(capsys, "learn-portfolio", str(panel), "--signals", "sig",
                         "--train-end", end, "--random-features", "2")  # fmt: skip
    assert code == 0 and err == ""
    summary = json.loads(out)
    assert summary["beta"]["sig"] > 0 and "rff_cos_1" in summary["beta"]
    assert summary["summary"]["test_periods"] == 50


def test_roughness_and_rough_bergomi_round_trip(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    paths = tmp_path / "rb.csv"
    code, _, _ = run(capsys, "rough-bergomi", "--steps", "2000", "--hurst", "0.1", "--seed", "4",
                     "--out", str(paths))  # fmt: skip
    assert code == 0
    with paths.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2001 and float(rows[0]["price"]) == 100.0
    code, out, _ = run(capsys, "roughness", str(paths), "--column", "variance")
    hurst = json.loads(out)["hurst"]
    assert code == 0 and math.isfinite(hurst) and 0.0 < hurst < 0.3


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["conformal-var", "{data}", "--column", "nope"], "no column 'nope'"),
        (["forecast-compare", "{data}", "--actual", "ret", "--a", "ret", "--b", "x"], "'x'"),
        (["roughness", "{data}", "--column", "ret"], "positive"),
        (["learn-portfolio", "{data}", "--signals", "ret", "--train-end", "2020"], "symbol"),
    ],
)
def test_invalid_input_exits_2(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, argv: list[str], message: str
) -> None:
    data = write(tmp_path / "d.csv", {"ret": [0.01, -0.02, 0.0]})
    code, out, err = run(capsys, *(a.replace("{data}", str(data)) for a in argv))
    assert code == 2 and out == "" and err.startswith("vietquant: error: ") and message in err
    code, _, err = run(capsys, "conformal-var", str(tmp_path / "missing.csv"))
    assert code == 2 and f"cannot read {tmp_path / 'missing.csv'}: No such file" in err
