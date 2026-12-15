"""``vietquant feed`` signal commands, sharing the parser with ``feed record|tail``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from feed_support import write_prices
from products_support import make_card

from vietquant.cli.feed import add_feed_parser, run_feed_command
from vietquant.cli.live import add_feed_parser as add_stream_parser
from vietquant.cli.parser import FEED_SIGNAL_COMMANDS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    add_stream_parser(commands)
    add_feed_parser(commands)
    return parser


def _run(*argv: str) -> int:
    args = _parser().parse_args(["feed", *argv])
    assert args.feed_command in FEED_SIGNAL_COMMANDS
    return run_feed_command(args)


def test_stream_commands_survive_next_to_signal_commands() -> None:
    args = _parser().parse_args(["feed", "tail", "binance", "--symbols", "BTCUSDT"])
    assert args.feed_command == "tail"


def test_full_flow(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    log, card = tmp_path / "f.jsonl", make_card().write(tmp_path / "card.json")
    prices = write_prices(tmp_path / "p.csv")
    assert _run("init", str(log), "--name", "demo", "--at", "2026-01-01T08:00:00+07:00") == 0
    assert _run("publish", str(log), "--id", "s1", "--instrument", "AAA", "--exposure", "0.5",
                "--horizon-days", "5", "--rationale", "Trend filter positive.",
                "--card", str(card), "--at", "2026-01-05T09:00:00+07:00") == 0  # fmt: skip
    assert (
        _run("close", str(log), "--id", "s1", "--price", "105", "--at", "2026-01-08T15:00:00+07:00")
        == 0
    )
    capsys.readouterr()
    assert _run("verify", str(log)) == 0
    out = capsys.readouterr().out
    assert "chain: ok · 3 entries · 1 signals · 1 closed · 0 open" in out
    assert _run("show", str(log)) == 0
    assert "s1" in capsys.readouterr().out
    assert _run("verify", str(log), "--json") == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    out_card = tmp_path / "track.json"
    assert _run("track", str(log), "--prices", str(prices), "--out", str(out_card)) == 0
    assert json.loads(out_card.read_text())["kind"] == "feed"
    assert _run("track", str(log), "--prices", str(prices)) == 0
    assert "Signal feed track record: demo" in capsys.readouterr().out


def test_failures_exit_with_the_right_code(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    log, card = tmp_path / "f.jsonl", make_card().write(tmp_path / "card.json")
    assert _run("init", str(log), "--name", "demo", "--at", "2026-01-01T08:00:00+07:00") == 0
    assert _run("init", str(log), "--name", "demo") == 2
    assert "never overwritten" in capsys.readouterr().err
    assert _run("publish", str(log), "--id", "s1", "--instrument", "AAA", "--exposure", "1",
                "--horizon-days", "5", "--rationale", "You should buy now",
                "--card", str(card)) == 2  # fmt: skip
    assert "advisory" in capsys.readouterr().err
    text = log.read_text().replace("demo", "demx")
    log.write_text(text, encoding="utf-8")
    assert _run("verify", str(log)) == 1
    assert "problem:" in capsys.readouterr().out
    assert _run("verify", str(log), "--principal", "p") == 2
    assert _run("show", str(tmp_path / "missing.jsonl")) == 2
