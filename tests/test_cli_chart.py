"""``vietquant chart``: CSV, macro store, lab payload and inline-data specs to PNG and SVG."""

from __future__ import annotations

import io
import json
import struct
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.cli.main import main
from vietquant.data.provenance import Citation
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.store import MacroStore

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data.startswith(PNG_MAGIC)
    return struct.unpack(">II", data[16:24])


def write_csv(path: Path, rows: int = 12) -> Path:
    lines = ["date,close,volume"]
    for i in range(rows):
        lines.append(f"2024-01-{i % 28 + 1:02d},{100 + i * 1.5},{1000 + 10 * i}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_csv_to_png_and_svg(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = write_csv(tmp_path / "p.csv")
    png = tmp_path / "out" / "close.png"
    code = main(
        ["chart", "csv", str(source), "--x", "date", "--y", "close", "--out", str(png)]
        + ["--title", "Close (VND)", "--scale", "1", "--width", "500", "--height", "300"]
    )
    assert code == 0
    assert png_size(png) == (500, 300)
    out = capsys.readouterr().out
    assert f"wrote {png}" in out and "Close (VND)" in out and "first 100" in out
    svg = tmp_path / "close.svg"
    args = ["chart", "csv", str(source), "--x", "date", "--y", "close,volume", "--out", str(svg)]
    assert main(args) == 0
    text = svg.read_text(encoding="utf-8")
    assert text.lstrip().startswith(("<svg", "<?xml")) and "volume" in text


@pytest.mark.parametrize("kind", ["line", "area", "bar", "scatter", "histogram"])
def test_csv_kinds(tmp_path: Path, kind: str) -> None:
    source = write_csv(tmp_path / "p.csv")
    out = tmp_path / f"{kind}.png"
    args = ["chart", "csv", str(source), "--y", "close", "--kind", kind, "--out", str(out)]
    args += ["--scale", "1", "--theme", "dark"]
    if kind != "histogram":
        args += ["--x", "volume" if kind == "scatter" else "date"]
    assert main(args) == 0
    assert png_size(out) == (800, 420)


@pytest.mark.parametrize(
    "extra",
    [
        ["--x", "nope", "--y", "close"],
        ["--x", "date", "--y", "nope"],
        ["--x", "date", "--y", "date"],
        ["--y", "close", "--kind", "scatter"],
    ],
)
def test_csv_bad_input_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    source = write_csv(tmp_path / "p.csv")
    out = tmp_path / "x.png"
    assert main(["chart", "csv", str(source), *extra, "--out", str(out)]) == 2
    assert capsys.readouterr().err.startswith("vietquant: error: ")
    assert not out.exists()


def test_csv_without_data_rows_or_with_too_many_points(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "e.csv"
    empty.write_text("date,close\n", encoding="utf-8")
    out = tmp_path / "x.png"
    assert main(["chart", "csv", str(empty), "--x", "date", "--y", "close", "--out", str(out)]) == 2
    assert "header row" in capsys.readouterr().err
    big = write_csv(tmp_path / "big.csv", rows=10_001)
    assert main(["chart", "csv", str(big), "--x", "date", "--y", "close", "--out", str(out)]) == 2
    assert "10,000" in capsys.readouterr().err


def test_out_is_required_and_must_be_png_or_svg(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_csv(tmp_path / "p.csv")
    with pytest.raises(SystemExit) as stopped:
        main(["chart", "csv", str(source), "--x", "date", "--y", "close"])
    assert stopped.value.code == 2
    capsys.readouterr()
    bad = tmp_path / "x.jpg"
    args = ["chart", "csv", str(source), "--x", "date", "--y", "close", "--out", str(bad)]
    assert main(args) == 2
    assert ".png or .svg" in capsys.readouterr().err
    assert not bad.exists()


def test_png_budget_is_enforced(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = write_csv(tmp_path / "p.csv")
    args = ["chart", "csv", str(source), "--x", "date", "--y", "close", "--scale", "3"]
    out = tmp_path / "x.png"
    assert main([*args, "--width", "2000", "--height", "1500", "--out", str(out)]) == 2
    assert "pixels" in capsys.readouterr().err


# --------------------------------------------------------------------------- data


def test_data_spec_file_and_stdin(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = {"categories": ["Q1", "Q2", "Q3"], "values": [3, -1, 2], "title": "Profit (VND bn)"}
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    png = tmp_path / "bar.png"
    args = ["chart", "data", str(path), "--kind", "bar", "--out", str(png), "--scale", "1"]
    assert main(args) == 0
    assert png_size(png) == (800, 420)
    assert "Profit (VND bn)" in capsys.readouterr().out
    wrapped = {"kind": "heatmap", "data": {"matrix": [[1, -1], [0, 2]], "labels": ["a", "b"]}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(wrapped)))
    svg = tmp_path / "heat.svg"
    assert main(["chart", "data", "-", "--out", str(svg)]) == 0
    assert "<svg" in svg.read_text(encoding="utf-8")


def test_data_bad_specs_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "x.png"
    path = tmp_path / "spec.json"
    path.write_text('{"values": [1, 2]}', encoding="utf-8")
    assert main(["chart", "data", str(path), "--out", str(out)]) == 2
    assert "--kind" in capsys.readouterr().err
    assert main(["chart", "data", str(path), "--kind", "scatter", "--out", str(out)]) == 2
    assert capsys.readouterr().err.startswith("vietquant: error:")
    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    assert main(["chart", "data", "-", "--kind", "bar", "--out", str(out)]) == 2
    assert "not valid JSON" in capsys.readouterr().err
    missing = str(tmp_path / "missing.json")
    assert main(["chart", "data", missing, "--kind", "bar", "--out", str(out)]) == 2
    assert "cannot read" in capsys.readouterr().err
    assert not out.exists()


# --------------------------------------------------------------------------- macro


def macro_store(path: Path) -> Path:
    meta = SeriesMeta("clichart", "CPI", "Consumer prices", "M", "index", "VNM")
    points = tuple(
        MacroPoint(
            f"2024-{m:02d}",
            Decimal(100 + m),
            datetime(2024, m, 28, tzinfo=UTC),
            "vintage",
            "r1",
        )
        for m in range(1, 10)
    )
    cite = Citation("clichart", "/CPI", {}, datetime(2026, 1, 1, tzinfo=UTC), "0" * 64)
    with MacroStore(path) as store:
        store.ingest(FetchResult(meta, points, cite), fetched_at=datetime(2026, 6, 1, tzinfo=UTC))
    return path


def test_macro_chart_from_the_store(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = macro_store(tmp_path / "m.sqlite")
    png = tmp_path / "cpi.png"
    code = main(["chart", "macro", "clichart:CPI", "--store", str(store), "--out", str(png)])
    assert code == 0
    assert png_size(png) == (1600, 840)
    assert "9 observations" in capsys.readouterr().out
    svg = tmp_path / "cpi.svg"
    args = ["chart", "macro", "clichart:CPI", "--store", str(store), "--as-of", "2024-04-15"]
    assert main([*args, "--out", str(svg)]) == 0
    out = capsys.readouterr().out
    assert "3 observations" in out and "as of 2024-04-15" in out
    assert "(index)" in svg.read_text(encoding="utf-8")
    ranged = tmp_path / "r.svg"
    args = ["chart", "macro", "clichart:CPI", "--store", str(store), "--start", "2024-05"]
    assert main([*args, "--end", "2024-07", "--out", str(ranged)]) == 0
    assert "3 observations" in capsys.readouterr().out


def test_macro_errors_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    store = macro_store(tmp_path / "m.sqlite")
    out = tmp_path / "x.png"
    assert main(["chart", "macro", "clichart:NOPE", "--store", str(store), "--out", str(out)]) == 2
    assert capsys.readouterr().err.startswith("vietquant: error:")
    missing = tmp_path / "none.sqlite"
    assert main(["chart", "macro", "clichart:CPI", "--store", str(missing), "--out", str(out)]) == 2
    assert "does not exist" in capsys.readouterr().err
    assert not missing.exists()
    args = ["chart", "macro", "clichart:CPI", "--store", str(store), "--as-of", "soon"]
    assert main([*args, "--out", str(out)]) == 2
    assert "ISO" in capsys.readouterr().err


# --------------------------------------------------------------------------- run payload


@pytest.fixture(scope="module")
def payload_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("run")
    config = {
        "title": "chart cli",
        "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 300, "seed": 5}},
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        "benchmark": "AAA",
    }
    (base / "config.json").write_text(json.dumps(config), encoding="utf-8")
    payload = base / "payload.json"
    assert main(["lab", "backtest", str(base / "config.json"), "--payload", str(payload)]) == 0
    return payload


@pytest.mark.parametrize("name", ["equity", "drawdown", "returns", "monthly", "exposure", "trades"])
def test_run_charts_from_a_lab_payload(
    payload_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    capsys.readouterr()
    out = tmp_path / f"{name}.png"
    args = ["chart", "run", str(payload_file), "--name", name, "--out", str(out), "--scale", "1"]
    assert main(args) == 0
    assert png_size(out)[0] == 800
    assert capsys.readouterr().out.startswith(f"wrote {out}")


def test_run_rejects_other_payloads(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "p.json"
    bad.write_text('{"kind": "orderbook"}', encoding="utf-8")
    out = tmp_path / "x.png"
    assert main(["chart", "run", str(bad), "--out", str(out)]) == 2
    assert "backtest" in capsys.readouterr().err
    bad.write_text("[1]", encoding="utf-8")
    assert main(["chart", "run", str(bad), "--out", str(out)]) == 2
    assert "JSON object" in capsys.readouterr().err
