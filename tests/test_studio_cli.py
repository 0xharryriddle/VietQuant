"""``vietquant studio``: dataset building, report bundles, verification and exit codes."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from vietquant.cli.main import main


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["studio", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Path:
    out = tmp_path / "data"
    code, stdout, _ = run(
        capsys, "data", "demo", "--out", str(out), "--symbols", "14", "--days", "320"
    )
    assert code == 0
    assert "14 symbols, 320 sessions" in stdout
    return out


def test_market_report_round_trips_through_verify(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, data: Path
) -> None:
    bundle = tmp_path / "market"
    code, stdout, _ = run(capsys, "market", str(data), "--out", str(bundle), "--lang", "vi")
    assert code == 0
    assert (bundle / "thread.vi.txt").is_file()
    assert not (bundle / "thread.en.txt").exists()
    assert run(capsys, "verify", str(bundle))[0] == 0

    thread = bundle / "thread.vi.txt"
    thread.write_text(thread.read_text(encoding="utf-8") + "\nNên mua ngay.\n", encoding="utf-8")
    code, stdout, _ = run(capsys, "verify", str(bundle))
    assert code == 1
    assert "FAIL" in stdout


def test_market_report_is_causal_in_the_as_of_day(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, data: Path
) -> None:
    with (data / "panel.csv").open(encoding="utf-8") as stream:
        days = sorted({row["date"] for row in csv.DictReader(stream)})
    bundle = tmp_path / "early"
    code, _, _ = run(capsys, "market", str(data), "--out", str(bundle), "--date", days[250])
    assert code == 0
    facts = json.loads((bundle / "facts.json").read_text(encoding="utf-8"))
    assert facts["as_of"] == days[250]


def test_myth_report_and_listing(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, data: Path
) -> None:
    code, stdout, _ = run(capsys, "myths")
    assert code == 0
    assert "ceiling_follow_through" in stdout

    bundle = tmp_path / "myth"
    code, _, _ = run(
        capsys,
        "myth",
        str(data),
        "ceiling_follow_through",
        "--out",
        str(bundle),
        "--n-random",
        "40",
    )
    assert code == 0
    assert run(capsys, "verify", str(bundle))[0] == 0


def test_history_report_verifies(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, data: Path
) -> None:
    bundle = tmp_path / "history"
    code, _, err = run(capsys, "history", str(data), "--out", str(bundle), "--lang", "en")
    assert code == 0, err
    assert (bundle / "thread.en.txt").is_file()
    assert run(capsys, "verify", str(bundle))[0] == 0


def test_audit_report_from_returns(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    returns = tmp_path / "returns.csv"
    rows = ["date,return"] + [
        f"2024-{1 + i // 20:02d}-{1 + i % 20:02d},{0.001 * ((i * 7) % 5 - 2)}" for i in range(200)
    ]
    returns.write_text("\n".join(rows) + "\n", encoding="utf-8")
    bundle = tmp_path / "audit"
    code, _, err = run(
        capsys, "audit", "--returns", str(returns), "--n-trials", "5", "--out", str(bundle)
    )
    assert code == 0, err
    assert (bundle / "article.vi.md").is_file()
    assert run(capsys, "verify", str(bundle))[0] == 0


@pytest.mark.parametrize(
    "argv, message",
    [
        (["audit", "--out", "x"], "--trades, --returns"),
        (["myth", "missing-dir", "no_such_myth", "--out", "x"], "unknown myth"),
        (["market", "missing-dir", "--out", "x", "--lang", "fr"], "--lang"),
        (["history", "missing-dir", "--out", "x", "--threshold", "10"], "--threshold"),
        (
            ["data", "fetch", "--source", "ssi", "--start", "2025-01-02", "--end", "2025-01-09"],
            "--index or --symbols",
        ),
    ],
)
def test_invalid_input_exits_2(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, argv: list[str], message: str
) -> None:
    if argv[:2] == ["data", "fetch"]:
        argv = [*argv, "--out", str(tmp_path / "d")]
    code, _, err = run(capsys, *argv)
    assert code == 2
    assert message in err


def test_fetch_without_keys_fails_cleanly(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SSI_API_KEY", raising=False)
    monkeypatch.delenv("SSI_API_SECRET", raising=False)
    code, _, err = run(
        capsys,
        "data",
        "fetch",
        "--source",
        "ssi",
        "--start",
        "2025-01-02",
        "--end",
        "2025-01-09",
        "--index",
        "VN30",
        "--out",
        str(tmp_path / "d"),
    )
    assert code == 2
    assert "SSI_API_KEY" in err
