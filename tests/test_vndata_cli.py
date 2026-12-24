"""``vietquant vndata``: offline, through the fixtures' fake transports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from test_vndata_dnse import make as make_dnse
from test_vndata_ssi import make as make_ssi

from vietquant.cli import vndata
from vietquant.lake.reference import ReferenceStore


@pytest.fixture(autouse=True)
def transports(monkeypatch: pytest.MonkeyPatch) -> None:
    makers = {"ssi-vn": make_ssi, "dnse-vn": make_dnse}
    monkeypatch.setattr(vndata, "make_provider", lambda name: makers[name]()[0])


def run(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="vietquant")
    vndata.add_vndata_parser(parser.add_subparsers(dest="command", required=True))
    return vndata.run_vndata(parser.parse_args(["vndata", *argv]))


def test_reference_prints_csv(capsys: pytest.CaptureFixture[str]) -> None:
    assert run("reference", "ssi-vn", "listing", "HOSE", "cw") == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("symbol,exchange,kind")
    assert len(lines) == 2 and lines[1].startswith("CHPG2601,HOSE,cw")


def test_reference_json_format_and_options(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        run(
            "reference",
            "ssi-vn",
            "price_limits",
            "--on",
            "2026-10-12",
            "--symbols",
            "HPG",
            "--format",
            "json",
        )
        == 0
    )
    [row] = json.loads(capsys.readouterr().out)
    assert row["symbol"] == "HPG" and row["ceiling"] == 27500.0
    assert row["date"] == "2026-10-12"


def test_flows_with_positional_dates(capsys: pytest.CaptureFixture[str]) -> None:
    assert run("flows", "ssi-vn", "foreign_flow", "HPG", "2026-10-08", "2026-10-09") == 0
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 3 and ",60000.0," in rows[1]


def test_dnse_volume_profile_takes_a_board_option(capsys: pytest.CaptureFixture[str]) -> None:
    assert run("flows", "dnse-vn", "volume_profile", "ACB", "2026-08-04", "--board", "G1") == 0
    assert capsys.readouterr().out.splitlines()[1].split(",")[3] == "24500.0"


def test_out_writes_csv_and_a_citation_sidecar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "flow.csv"
    assert (
        run("flows", "ssi-vn", "foreign_flow", "HPG", "2026-10-08", "2026-10-09", "--out", str(out))
        == 0
    )
    assert out.read_text().splitlines()[0].startswith("symbol,date")
    meta = json.loads((tmp_path / "flow.csv.cite.json").read_text())
    assert meta["source"] == "ssi" and meta["params"]["symbol"] == "HPG"
    capsys.readouterr()
    assert run("cite", str(out)) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["content_hash"] == meta["content_hash"]
    assert "not verifiable" in captured.err


def test_out_honours_the_json_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ("reference", "ssi-vn", "price_limits", "--on", "2026-10-12", "--symbols", "HPG")
    assert run(*args, "--format", "json") == 0
    printed = json.loads(capsys.readouterr().out)
    out = tmp_path / "limits.json"
    assert run(*args, "--format", "json", "--out", str(out)) == 0
    assert json.loads(out.read_text()) == printed  # the file holds what stdout would show
    assert printed[0]["ceiling"] == 27500.0
    assert run(*args, "--format", "json", "--out", str(tmp_path / "limits.parquet")) == 2
    assert "--format json cannot write a .parquet file" in capsys.readouterr().err


def test_cite_verifies_a_parquet_file_and_detects_changes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("pyarrow")
    out = tmp_path / "flow.parquet"
    assert (
        run("flows", "ssi-vn", "foreign_flow", "HPG", "2026-10-08", "2026-10-12", "--out", str(out))
        == 0
    )
    capsys.readouterr()
    assert run("cite", str(out)) == 0
    assert "hash: match" in capsys.readouterr().err
    sidecar = tmp_path / "flow.parquet.cite.json"
    meta = json.loads(sidecar.read_text())
    meta["content_hash"] = "0" * 64
    sidecar.write_text(json.dumps(meta))
    assert run("cite", str(out)) == 1
    assert "does not match" in capsys.readouterr().err


def test_snapshot_writes_a_point_in_time_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("pyarrow")
    assert run("snapshot", "ssi-vn", "index_members", "VN30", "--root", str(tmp_path)) == 0
    folder = Path(capsys.readouterr().out.strip())
    assert folder.parent == tmp_path / "kind=reference" / "name=index_members" / "key=VN30"
    table = ReferenceStore(tmp_path).read("index_members", key="VN30")
    assert table["symbol"] == ("HPG", "SSI")
    assert run("cite", str(folder)) == 0
    assert json.loads(capsys.readouterr().out)["params"] == {"index": "VN30"}


def test_snapshot_name_and_key_overrides(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    assert (
        run(
            "snapshot",
            "dnse-vn",
            "index_members",
            "VN30",
            "--root",
            str(tmp_path),
            "--name",
            "members",
            "--key",
            "k",
        )
        == 0
    )
    assert ReferenceStore(tmp_path).read("members", key="k") is not None


def test_undocumented_method_is_a_provider_failure(capsys: pytest.CaptureFixture[str]) -> None:
    assert run("reference", "dnse-vn", "industries") == 1
    assert "ICB" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ("reference", "ssi-vn", "listing"),  # missing exchange
        ("reference", "ssi-vn", "corporate_events", "2026-10-01"),  # missing end
        ("flows", "ssi-vn", "foreign_flow", "HPG", "10/08/2026", "2026-10-09"),  # bad date
        ("reference", "ssi-vn", "listing", "NYSE"),  # bad exchange
        ("snapshot", "ssi-vn", "listing", "HOSE", "--root", "x", "--key"),  # argparse error
    ],
)
def test_usage_errors_exit_2(argv: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> None:
    try:
        code = run(*argv)
    except SystemExit as exc:  # argparse
        code = int(exc.code)
    assert code == 2


def test_cite_without_a_sidecar(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "a.csv").write_text("x\n1\n")
    assert run("cite", str(tmp_path / "a.csv")) == 2
    assert "no citation" in capsys.readouterr().err


def test_unknown_provider_and_method_are_rejected_by_the_parser() -> None:
    for argv in (("reference", "vnstock", "listing"), ("reference", "ssi-vn", "bars")):
        with pytest.raises(SystemExit):
            run(*argv)


def test_flows_methods_are_not_reference_methods() -> None:
    with pytest.raises(SystemExit):
        run("reference", "ssi-vn", "foreign_flow")
    assert vndata.PROVIDERS == ("ssi-vn", "dnse-vn")
