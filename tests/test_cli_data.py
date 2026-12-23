from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from vietquant.cli.main import main
from vietquant.data.io import read_bars

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "data"
CLEAN = EXAMPLES / "bars_clean.csv"
DIRTY = EXAMPLES / "bars_dirty.csv"
CONFIG = {
    "data": {"csv": "bars.csv"},
    "strategy": {"name": "buy_and_hold", "params": {}},
}


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["data", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_inspect_clean_file(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run(capsys, "inspect", str(CLEAN))
    assert code == 0 and err == ""
    assert "30 rows, 2 symbols" in out and "score 100/100" in out and "issues: none" in out


def test_inspect_dirty_file_exits_1_and_reports_findings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, _ = run(capsys, "inspect", str(DIRTY), "--json")
    assert code == 1
    report = json.loads(out)
    assert report["ok"] is False
    issues = report["summary"]["issues"]
    assert (issues["duplicate"], issues["invalid_ohlc"], issues["gap"], issues["zero_volume"]) == (
        1, 1, 1, 1,
    )  # fmt: skip
    assert set(report["issues"]["kind"]) == {"duplicate", "invalid_ohlc", "gap", "zero_volume"}
    code, out, _ = run(capsys, "inspect", str(DIRTY))
    assert code == 1 and "duplicate=1" in out


def test_inspect_fail_on_makes_gaps_fail_a_pipeline(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    path = tmp_path / "hole.csv"
    days = ["2026-03-02", "2026-03-03", "2026-03-05", "2026-03-06"]  # Wednesday 4 is missing
    lines = ["symbol,timestamp,open,high,low,close,volume"]
    lines += [f"AAA,{d}T08:00:00Z,100,101,99,100,1000" for d in days]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code, out, err = run(capsys, "inspect", str(path), "--market", "vn.hose")
    assert code == 0 and "gap=1" in out and err == ""  # a gap is a warning: no failure
    code, _, err = run(capsys, "inspect", str(path), "--market", "vn.hose", "--fail-on", "gap")
    assert code == 1 and "failing on gap: 1 found" in err
    code, _, _ = run(capsys, "inspect", str(CLEAN), "--fail-on", "gap", "--fail-on", "stale_price")
    assert code == 0
    code, _, err = run(capsys, "inspect", str(path), "--fail-on", "holes")
    assert code == 2 and "unknown issue kind 'holes'" in err
    hourly = tmp_path / "hourly.csv"  # 3 days of a 24/7 market; 2 March 12:00 is missing
    stamps = [f"2026-03-0{2 + k // 24}T{k % 24:02d}:00:00Z" for k in range(72) if k != 12]
    lines = ["symbol,timestamp,open,high,low,close,volume"]
    lines += [f"BTCUSDT,{t},100,101,99,100,1000" for t in stamps]
    hourly.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code, _, err = run(
        capsys, "inspect", str(hourly), "--market", "crypto.spot", "--fail-on", "gap"
    )
    assert code == 1 and "failing on gap: 1 found" in err


def test_inspect_frequency_flag_and_html_dashboards(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, out, _ = run(capsys, "inspect", str(CLEAN), "--frequency", "1h")
    assert code == 0 and "frequency 1h" in out  # a coarser file just has fewer bars than expected
    clean_html, dirty_html = tmp_path / "clean.html", tmp_path / "dirty.html"
    assert run(capsys, "inspect", str(CLEAN), "--html", str(clean_html))[0] == 0
    assert run(capsys, "inspect", str(DIRTY), "--html", str(dirty_html))[0] == 1
    for path in (clean_html, dirty_html):
        text = path.read_text(encoding="utf-8")
        assert text.lstrip().lower().startswith("<!doctype html") and '"dataset"' in text
    assert "invalid_ohlc" in dirty_html.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["inspect", "missing.csv"], "cannot read missing.csv: No such file or directory"),
        (["inspect", "x.txt"], "unsupported file format"),
        (["inspect", "{clean}", "--frequency", "soon"], "invalid rule"),
        (["resample", "{clean}", "out.csv", "--rule", "5x"], "invalid rule"),
        (["convert", "{clean}", "out.txt"], "unsupported file format"),
    ],
)
def test_invalid_input_exits_2_with_message(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    message: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x.txt").write_text("hello")
    code, out, err = run(capsys, *(a.format(clean=CLEAN) for a in args))
    assert (code, out) == (2, "")
    assert err.startswith(f"vietquant: error: {message}") and err.count("\n") == 1


def test_inspect_rejects_malformed_rows(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("symbol,timestamp,open,high,low,close\nAAA,not-a-time,1,2,1,2\n")
    code, _, err = run(capsys, "inspect", str(bad))
    assert code == 2 and "row 0: column 'timestamp' is not an ISO-8601 timestamp" in err
    bad.write_text("symbol,timestamp,open\nAAA,2024-01-02T00:00:00Z,1\n")
    assert run(capsys, "inspect", str(bad))[0] == 2


def test_convert_round_trip_through_parquet(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    pytest.importorskip("pyarrow")
    parquet, back = tmp_path / "bars.parquet", tmp_path / "back.csv"
    assert run(capsys, "convert", str(CLEAN), str(parquet))[0] == 0
    assert run(capsys, "convert", str(parquet), str(back))[0] == 0
    original, restored = read_bars(CLEAN), read_bars(back)
    assert original.symbols == restored.symbols
    assert original.series("AAA", "close") == restored.series("AAA", "close")
    assert run(capsys, "inspect", str(parquet))[0] == 0


def test_resample_writes_coarser_bars(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    out = tmp_path / "weekly.csv"
    assert run(capsys, "resample", str(CLEAN), str(out), "--rule", "1w")[0] == 0
    with out.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    # 15 weekdays from Tue 2024-01-02 fall in weeks ending Mon Jan 8, 15, 22 and 29 (00:00 UTC)
    assert [r["timestamp"] for r in rows if r["symbol"] == "AAA"] == [
        "2024-01-08T00:00:00+00:00",
        "2024-01-15T00:00:00+00:00",
        "2024-01-22T00:00:00+00:00",
        "2024-01-29T00:00:00+00:00",
    ]
    source = read_bars(CLEAN)
    assert sum(float(r["volume"]) for r in rows if r["symbol"] == "AAA") == float(
        sum(source.series("AAA", "volume")[1])
    )


def test_query_prints_csv_and_writes_files(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    sql = f"SELECT symbol, count(*) AS n FROM read_csv('{CLEAN}') GROUP BY symbol ORDER BY symbol"
    code, out, _ = run(capsys, "query", sql)
    assert code == 0 and out.splitlines() == ["symbol,n", "AAA,15", "BBB,15"]
    target = tmp_path / "counts.parquet"
    assert run(capsys, "query", sql, "--out", str(target))[0] == 0
    code, out, _ = run(capsys, "query", f"SELECT sum(n) AS total FROM '{target}'")
    assert code == 0 and out.splitlines() == ["total", "30.0"]  # SUM(bigint) is DECIMAL -> float
    as_csv = tmp_path / "counts.csv"
    assert run(capsys, "query", sql, "--out", str(as_csv))[0] == 0
    assert as_csv.read_text().splitlines() == ["symbol,n", "AAA,15", "BBB,15"]


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE x",
        "SELECT 1; SELECT 2",
        "SELEC 1",
        "SELECT * FROM nowhere",
        "COPY (SELECT 1) TO 'x.csv'",
    ],
)
def test_query_rejects_non_select_and_bad_sql(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sql: str
) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    monkeypatch.chdir(tmp_path)
    code, out, err = run(capsys, "query", sql)
    assert (code, out) == (2, "") and err.startswith("vietquant: error:")
    assert not (tmp_path / "x.csv").exists()


def test_export_backtest_writes_every_table(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    (tmp_path / "bars.csv").write_text(CLEAN.read_text())
    config = tmp_path / "config.json"
    config.write_text(json.dumps(CONFIG))
    out_dir = tmp_path / "tables"
    code, out, _ = run(capsys, "export-backtest", str(config), "--out", str(out_dir))
    assert code == 0
    summary = json.loads(out)["files"]
    assert sorted(summary) == ["equity", "fills", "orders", "positions", "trades", "weights"]
    assert summary["equity"]["rows"] == 15  # one row per distinct bar close
    with (out_dir / "equity.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == summary["equity"]["rows"]
    assert rows[0]["ts"].endswith("Z") and rows[0]["returns"] == ""
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(f"{n}.csv" for n in summary)
    pytest.importorskip("pyarrow")
    code, out, _ = run(
        capsys, "export-backtest", str(config), "--out", str(tmp_path / "pq"), "--format", "parquet"
    )
    assert code == 0 and (tmp_path / "pq" / "fills.parquet").is_file()


def test_export_backtest_rejects_bad_config(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"data": {"csv": "x.csv", "sql": {}}, "strategy": {"name": "x"}}))
    code, _, err = run(capsys, "export-backtest", str(config), "--out", str(tmp_path / "o"))
    assert code == 2 and "exactly one of" in err
    assert not (tmp_path / "o").exists()


def test_optional_packages_missing_exit_2_with_install_hint(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("pandas", "polars", "pyarrow", "duckdb"):
        monkeypatch.setitem(sys.modules, name, None)
    from vietquant.distribution import extra_install_command

    hint = extra_install_command("data")
    assert hint.startswith('pip install "vietquant[data] @ git+https://github.com/')
    expected = f"vietquant: error: this command needs optional packages: {hint}"
    for args in (
        ["convert", str(CLEAN), str(tmp_path / "x.parquet")],
        ["query", "SELECT 1"],
        ["inspect", str(tmp_path / "x.parquet")],
    ):
        code, out, err = run(capsys, *args)
        assert (code, out, err.strip()) == (2, "", expected)
    # everything that is standard-library only still works
    assert run(capsys, "inspect", str(CLEAN))[0] == 0
    assert run(capsys, "resample", str(CLEAN), str(tmp_path / "w.csv"), "--rule", "1w")[0] == 0
    assert run(capsys, "convert", str(CLEAN), str(tmp_path / "c.csv"))[0] == 0


def test_help_lists_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        main(["data", "--help"])
    assert stop.value.code == 0
    out = capsys.readouterr().out
    for name in ("inspect", "convert", "resample", "query", "export-backtest"):
        assert name in out
