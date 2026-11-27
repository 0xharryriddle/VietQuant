"""Statistics and the CLI/config runner."""

from __future__ import annotations

import argparse
import json
import math
from decimal import Decimal

import pytest

from vietquant.cli.hft import add_hft_parser, run_hft
from vietquant.hft import HftAsset, HftBacktest, RiskAverseQueue, depth_event, trade_event
from vietquant.hft.config import run_config
from vietquant.hft.stats import max_drawdown, sharpe, sortino


def test_sharpe_sortino_drawdown_closed_forms() -> None:
    inc = [1.0, -1.0, 2.0, 0.0]
    mean, sd = 0.5, math.sqrt(((0.5) ** 2 + 1.5**2 + 1.5**2 + 0.5**2) / 3)
    assert sharpe(inc, 4.0) == pytest.approx(mean / sd * 2.0)
    assert sortino(inc, 4.0) == pytest.approx(mean / math.sqrt(1 / 4) * 2.0)
    assert sharpe([1.0, 1.0], 4.0) is None and sharpe([1.0], 4.0) is None
    assert max_drawdown([1, 5, 3, 4, 2, 6]) == 3


def test_equity_stats_on_a_scripted_run() -> None:
    asset = HftAsset(tick_size=Decimal(1))
    tape = [
        depth_event(0, 0, 1, 100, 1),
        depth_event(0, 0, -1, 102, 1),
        trade_event(10, 10, -1, 99, 1),  # fills our bid 100
        depth_event(2_000, 2_000, 1, 110, 1),  # mid jumps to 106
        depth_event(2_000, 2_000, -1, 102, 0),
        depth_event(2_000, 2_000, -1, 112, 1),
        depth_event(3_000, 3_000, 1, 110, 1),
    ]
    bt = HftBacktest(tape, asset, queue=RiskAverseQueue(), record_interval_ns=1_000)
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 2)
    while bt.elapse(1_000):
        pass
    res = bt.finish()
    assert res.stats["num_fills"] == 1 and res.stats["maker_fills"] == 1
    assert (
        res.stats["final_position_lots"] == 2
    )  # NoPartialFill: filled in full on the through-trade
    # equity = cash + position * mid; cash = -100 * filled lots
    for (_ts, pos, cash, mid), eq in zip(res.samples, res.equity, strict=True):
        assert eq == cash + pos * (mid if mid is not None else 0)
    assert res.stats["orders_by_status"]


def test_run_config_is_deterministic_and_reports_queue_stats() -> None:
    cfg = {
        "data": {"seed": 4, "duration_s": 20, "flow": {"limit_rate": 40.0, "market_rate": 30.0}},
        "latency": {"model": "cubic", "min_entry_ns": 500_000, "seed": 2},
        "queue": {"model": "prob", "fn": "log2"},
        "exchange": "partial",
        "fees": {"maker_bps": "-1", "taker_bps": "3"},
        "record_interval_ns": 1_000_000_000,
        "strategy": {"name": "market_maker", "half_spread_ticks": 1},
    }
    a, b = run_config(cfg), run_config(cfg)
    assert a.to_dict() == b.to_dict()
    assert a.stats["resting_orders"] > 0 and a.stats["samples"] >= 19
    assert a.stats["events_processed"] > 0
    with pytest.raises(ValueError, match="unknown keys"):
        run_config({"bogus": 1})
    with pytest.raises(ValueError, match="unknown latency"):
        run_config({**cfg, "latency": {"model": "nope"}})


def _parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_hft_parser(parser.add_subparsers(dest="command"))
    return parser.parse_args(["hft", *argv])


def test_cli_synth_validate_run(tmp_path, capsys) -> None:
    tape = tmp_path / "tape.csv"
    assert run_hft(_parse("synth", str(tape), "--seed", "1", "--duration-s", "5")) == 0
    assert run_hft(_parse("validate", str(tape))) == 0
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"data": {"source": "csv", "path": str(tape)}, "queue": "front"}))
    out = tmp_path / "out.json"
    capsys.readouterr()
    assert run_hft(_parse("run", str(cfg), "--out", str(out))) == 0
    assert "events_processed" in capsys.readouterr().out
    assert "stats" in json.loads(out.read_text())
    cfg.write_text(json.dumps({"queue": "nope"}))
    assert run_hft(_parse("run", str(cfg))) == 2
    assert run_hft(_parse("run", str(tmp_path / "missing.json"))) == 2
