"""Hypothetical fills, stream episodes and quote-tape backtests."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from research_simulation_support import ARGS, HEADER, R1, ROOT, SERIES

from vietquant import (
    CsvInputError,
    TemporalAdapterRegistry,
    backtest_temporal_observations,
    encode_temporal_snapshot,
    invoke_local_tool,
    load_temporal_csv,
)
from vietquant.sim.quote_backtest import (
    cost_sensitivity,
    moving_average_backtest,
    select_backtest,
    walk_forward_backtest,
)
from vietquant.sim.stream import (
    MarketProfile,
    QuoteTapeEnvironment,
    SimulationError,
    replay_numeric_stream,
    replay_policy_tape,
    replay_stream_episode,
    simulate_scenario,
)


def test_registered_user_adapter_and_declared_profiles() -> None:
    registry = TemporalAdapterRegistry()

    def external_adapter(stream, series):
        return load_temporal_csv(stream, series, columns={"available_at": "published"})

    registry.register("user-csv", "1", external_adapter)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("user-csv", "1", external_adapter)
    with pytest.raises(ValueError, match="not registered"):
        registry.load("user-csv", "2", io.StringIO(), SERIES)
    rows = registry.load(
        "user-csv", "1", io.StringIO((HEADER + R1).replace("available_at", "published")), SERIES
    )
    assert rows[0].observation.value == Decimal("100")
    profile = {
        "name": "synthetic-sessions",
        "version": "1",
        "coverage_start": "2025-01-06T00:00:00Z",
        "coverage_end": "2025-01-07T00:00:00Z",
        "sessions": [["2025-01-06T09:00:00Z", "2025-01-06T11:00:00Z"]],
    }
    scenario = json.loads((ROOT / "examples/synthetic_scenario.json").read_text())
    scenario["profile"] = profile
    assert simulate_scenario(scenario)["profile"]["name"] == "synthetic-sessions"
    profile["sessions"][0][1] = "2025-01-06T10:01:00Z"
    with pytest.raises(SimulationError, match="outside declared session"):
        simulate_scenario(scenario)
    profile["sessions"] = None
    assert simulate_scenario(scenario)["cash"] == "799"
    continuous = MarketProfile.from_dict(profile)
    assert continuous.is_open(datetime(2025, 1, 7, tzinfo=UTC)) is None


def test_declared_profile_tick_and_lot_are_enforced(tmp_path: Path) -> None:
    scenario = json.loads((ROOT / "examples/synthetic_scenario.json").read_text())
    profile = {
        "name": "synthetic-increments",
        "version": "1",
        "coverage_start": "2025-01-06T00:00:00Z",
        "coverage_end": "2025-01-07T00:00:00Z",
        "sessions": None,
        "tick_size": "0.05",
        "lot_size": "0.5",
    }
    scenario["profile"] = profile
    result = simulate_scenario(scenario)
    assert result["profile"]["tick_size"] == "0.05"
    assert result["profile"]["lot_size"] == "0.5"
    assert result["cash"] == "799"
    without_increments = json.loads(json.dumps(scenario))
    del without_increments["profile"]["tick_size"]
    del without_increments["profile"]["lot_size"]
    warnings = simulate_scenario(without_increments)["warnings"]
    assert "quantity increment not checked: no lot_size declared" in warnings
    assert "fill price increment not checked: no tick_size declared" in warnings
    invalid_lot = json.loads(json.dumps(scenario))
    invalid_lot["events"][0]["quantity"] = "3.1"
    with pytest.raises(SimulationError, match="lot_size"):
        simulate_scenario(invalid_lot)
    invalid_fill_lot = json.loads(json.dumps(scenario))
    invalid_fill_lot["events"][1]["quantity"] = "1.1"
    with pytest.raises(SimulationError, match="lot_size"):
        simulate_scenario(invalid_fill_lot)
    invalid_tick = json.loads(json.dumps(scenario))
    invalid_tick["events"][1]["price"] = "100.01"
    with pytest.raises(SimulationError, match="tick_size"):
        simulate_scenario(invalid_tick)
    with pytest.raises(SimulationError, match="tick_size"):
        MarketProfile.from_dict(dict(profile, tick_size="0"))
    path = tmp_path / "invalid-profile.json"
    path.write_text(json.dumps(invalid_tick), encoding="utf-8")
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert cli.returncode == 2 and cli.stdout == ""
    with pytest.raises(SimulationError, match="tick_size"):
        invoke_local_tool({"method": "simulate", "params": invalid_tick})


def test_synthetic_fill_tape_ledger_and_invalid_fills() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_scenario.json").read_text())
    result = simulate_scenario(scenario)
    assert Decimal(result["cash"]) == Decimal("799")
    assert Decimal(result["position"]) == 2
    assert result["orders"][0]["status"] == "cancelled"
    assert result["pnl_when_flat"] is None
    assert result["events"][1]["details"]["fee"] == "1"
    assert result["accounting"]["gross_unrealized_pnl"] == "10"
    assert result["accounting"]["economic_pnl_after_fees"] == "9"
    scenario["events"][1]["ingested_at"] = "2025-01-07T00:00:00Z"
    with pytest.raises(SimulationError, match="unavailable"):
        simulate_scenario(scenario)
    scenario["events"][1]["ingested_at"] = "2025-01-06T10:00:00Z"
    scenario["events"][1]["quantity"] = "4"
    with pytest.raises(SimulationError, match="exceeds"):
        simulate_scenario(scenario)


def test_hypothetical_order_expiry_boundaries_and_cli(tmp_path: Path) -> None:
    from copy import deepcopy

    fixture = ROOT / "examples/synthetic_expiry.json"
    scenario = json.loads(fixture.read_text())
    report = simulate_scenario(scenario)
    assert [event["type"] for event in report["events"]] == ["submit", "fill", "expire", "submit"]
    assert report["events"][2]["source"] == "simulator"
    assert report["events"][2]["event_id"] is None
    assert report["events"][2]["remaining"] == "1"
    assert report["events"][2]["at"] == "2025-01-06T10:02:00+00:00"
    assert [(order["order_id"], order["status"]) for order in report["orders"]] == [
        ("order-1", "expired"),
        ("order-2", "open"),
    ]
    assert (report["cash"], report["position"]) == ("799", "2")
    assert report["accounting"]["economic_pnl_after_fees"] == "9"
    assert simulate_scenario(scenario) == report
    assert invoke_local_tool({"method": "simulate", "params": scenario}) == report
    altered_future = deepcopy(scenario)
    altered_future["events"][-1]["quantity"] = "7"
    assert simulate_scenario(altered_future)["events"][:3] == report["events"][:3]
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(fixture)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(cli.stdout) == report

    cutoff = deepcopy(scenario)
    cutoff["events"] = cutoff["events"][:2]
    cutoff["events"][0]["expires_at"] = "2025-01-06T17:02:00+07:00"
    cutoff["mark"] = {
        key: "2025-01-06T10:01:30Z" for key in ("at", "effective_at", "available_at", "ingested_at")
    } | {"price": "105"}
    pending = simulate_scenario(cutoff)
    assert pending["orders"][0]["status"] == "open"
    cutoff["mark"]["at"] = "2025-01-06T10:02:00Z"
    exact = simulate_scenario(cutoff)
    assert exact["orders"][0]["status"] == "expired"
    assert exact["events"][-1]["type"] == "expire"

    no_mark = deepcopy(cutoff)
    del no_mark["mark"]
    assert simulate_scenario(no_mark)["orders"][0]["status"] == "open"
    for invalid_time in (None, "2025-01-06T10:00:00Z", "2025-01-06T10:02:00.0000001Z"):
        bad = deepcopy(no_mark)
        bad["events"][0]["expires_at"] = invalid_time
        with pytest.raises(SimulationError):
            simulate_scenario(bad)

    late_fill = deepcopy(no_mark)
    late_fill["events"].append(
        {**late_fill["events"][1], "id": "late", "at": "2025-01-06T10:02:00Z", "quantity": "1"}
    )
    with pytest.raises(SimulationError, match="closed order"):
        simulate_scenario(late_fill)
    bad_path = tmp_path / "late-fill.json"
    bad_path.write_text(json.dumps(late_fill))
    rejected = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(bad_path)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert rejected.returncode == 2 and not rejected.stdout
    with pytest.raises(SimulationError, match="closed order"):
        invoke_local_tool({"method": "simulate", "params": late_fill})
    late_cancel = deepcopy(no_mark)
    late_cancel["events"].append(
        {
            "id": "cancel",
            "type": "cancel",
            "order_id": "order-1",
            "at": "2025-01-06T10:02:00Z",
            "sequence": 0,
        }
    )
    with pytest.raises(SimulationError, match="closed order"):
        simulate_scenario(late_cancel)

    cancelled = deepcopy(late_cancel)
    cancelled["events"][-1]["at"] = "2025-01-06T10:01:30Z"
    cancelled["mark"] = scenario["mark"]
    cancelled_report = simulate_scenario(cancelled)
    assert cancelled_report["orders"][0]["status"] == "cancelled"
    assert not any(event["type"] == "expire" for event in cancelled_report["events"])
    filled = deepcopy(cutoff)
    filled["events"][1]["quantity"] = "3"
    filled_report = simulate_scenario(filled)
    assert filled_report["orders"][0]["status"] == "filled"
    assert not any(event["type"] == "expire" for event in filled_report["events"])

    tied = deepcopy(scenario)
    second = {**tied["events"][0], "id": "other", "order_id": "other", "sequence": 1}
    tied["events"].insert(1, second)
    tied_report = simulate_scenario(tied)
    assert [event["order_id"] for event in tied_report["events"] if event["type"] == "expire"] == [
        "order-1",
        "other",
    ]
    session = deepcopy(cutoff)
    session["profile"] = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": "2025-01-06T00:00:00Z",
        "coverage_end": "2025-01-07T00:00:00Z",
        "sessions": [["2025-01-06T10:00:00Z", "2025-01-06T10:01:30Z"]],
    }
    assert simulate_scenario(session)["orders"][0]["status"] == "expired"


def test_fifo_fill_tape_and_optional_final_mark(tmp_path: Path) -> None:
    events = []
    for day, side, qty, price, fee in (
        (1, "buy", "3", "100", "1"),
        (2, "buy", "2", "110", "1"),
        (3, "sell", "4", "120", "2"),
    ):
        at = f"2025-01-{day:02d}T10:00:00Z"
        events.extend(
            [
                {
                    "id": f"s{day}",
                    "type": "submit",
                    "at": at,
                    "sequence": 0,
                    "order_id": str(day),
                    "side": side,
                    "quantity": qty,
                },
                {
                    "id": f"f{day}",
                    "type": "fill",
                    "at": at,
                    "sequence": 1,
                    "order_id": str(day),
                    "quantity": qty,
                    "price": price,
                    "fee": fee,
                    "effective_at": at,
                    "available_at": at,
                    "ingested_at": at,
                },
            ]
        )
    stamp = "2025-01-04T10:00:00Z"
    scenario = {
        "initial_cash": "1000",
        "currency": "SYNTH",
        "instrument": "example:asset",
        "events": events,
        "mark": {
            "at": stamp,
            "effective_at": stamp,
            "available_at": stamp,
            "ingested_at": stamp,
            "price": "130",
        },
    }
    report = simulate_scenario(scenario)
    accounting = report["accounting"]
    assert report["cash"] == "956" and report["position"] == "1"
    assert accounting["gross_realized_pnl"] == "70"
    assert accounting["open_cost_basis"] == "110"
    assert accounting["gross_unrealized_pnl"] == "20"
    assert accounting["total_fees"] == "4"
    assert accounting["marked_equity"] == "1086"
    assert accounting["economic_pnl_after_fees"] == "86"
    without_mark = dict(scenario)
    del without_mark["mark"]
    assert simulate_scenario(without_mark)["accounting"]["economic_pnl_after_fees"] is None
    invalid = dict(scenario, mark=dict(scenario["mark"], ingested_at="2025-01-05T10:00:00Z"))
    with pytest.raises(SimulationError, match="unavailable"):
        simulate_scenario(invalid)

    close_at = "2025-01-05T10:00:00Z"
    close_events = [
        {
            "id": "s4",
            "type": "submit",
            "at": close_at,
            "sequence": 0,
            "order_id": "4",
            "side": "sell",
            "quantity": "1",
        },
        {
            "id": "f4",
            "type": "fill",
            "at": close_at,
            "sequence": 1,
            "order_id": "4",
            "quantity": "1",
            "price": "130",
            "fee": "1",
            "effective_at": close_at,
            "available_at": close_at,
            "ingested_at": close_at,
        },
    ]
    closed = simulate_scenario(dict(without_mark, events=[*events, *close_events]))
    assert closed["position"] == "0" and closed["pnl_when_flat"] == "85"
    assert closed["accounting"]["gross_realized_pnl"] == "90"
    assert closed["accounting"]["economic_pnl_after_fees"] == "85"

    file = tmp_path / "scenario.json"
    file.write_text(json.dumps(scenario), encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-m", "vietquant", "simulate", str(file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(run.stdout)["accounting"] == accounting
    assert invoke_local_tool({"method": "simulate", "params": scenario})["accounting"] == accounting


def test_stream_gap_quarantines_updates_until_new_snapshot() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_stream.json").read_text())
    result = replay_numeric_stream(scenario)
    assert [row["state"] for row in result["events"]] == [
        "synchronized",
        "synchronized",
        "sequence_gap",
        "awaiting_snapshot",
        "synchronized",
    ]
    assert [row["value"] for row in result["events"]] == ["100", "101", None, None, "104"]
    scenario["events"][-1]["event_at"] = "2025-01-06T10:00:03Z"
    stale = replay_numeric_stream(scenario)
    assert stale["events"][-1]["state"] == "stale_event"
    assert not stale["synchronized"]
    scenario["events"][2]["sequence"] = 2
    with pytest.raises(SimulationError, match="without duplicates"):
        replay_numeric_stream(scenario)


def test_stream_episode_halts_before_gap_and_never_executes_later_actions(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_stream_episode.json"
    request = json.loads(fixture.read_text())
    result = replay_stream_episode(request)
    assert result["trusted_sequences"] == [1, 2]
    assert result["halt"]["sequence"] == 4 and result["halt"]["state"] == "sequence_gap"
    assert result["trusted_events"][0]["event_at"] == "2025-01-06T10:00:00+00:00"
    assert result["trusted_events"][0]["received_at"] == "2025-01-06T10:00:01+00:00"
    assert result["episode"]["steps"][-1]["info"]["economic_pnl"] == "1"
    assert result["episode"]["steps"][-1]["observation"]["position"] == "2"
    assert result["episode"]["steps"][-1]["terminated"] is False
    assert result["episode"]["steps"][-1]["truncated"] is True
    assert result["stop_reason"] == "untrusted_stream"
    changed = json.loads(fixture.read_text())
    changed["stream"]["events"][-1]["value"] = "999"
    assert replay_stream_episode(changed)["episode"] == result["episode"]
    changed["actions"].append("sell")
    with pytest.raises(SimulationError, match="one action"):
        replay_stream_episode(changed)
    changed = json.loads(fixture.read_text())
    changed["stream"]["events"][2]["type"] = "snapshot"
    assert replay_stream_episode(changed)["halt"]["state"] == "sequence_gap_before_snapshot"
    changed["stream"]["events"][2]["value"] = "not-a-number"
    with pytest.raises(SimulationError):
        replay_stream_episode(changed)
    completed = json.loads(fixture.read_text())
    completed["stream"]["events"] = completed["stream"]["events"][:2]
    complete_report = replay_stream_episode(completed)
    assert complete_report["stop_reason"] == "input_exhausted"
    assert complete_report["episode"]["steps"][-1]["terminated"] is True
    assert complete_report["episode"]["steps"][-1]["truncated"] is False
    stale = json.loads(fixture.read_text())
    stale["stream"]["events"][2]["sequence"] = 3
    stale["stream"]["events"][2]["event_at"] = stale["stream"]["events"][0]["event_at"]
    assert replay_stream_episode(stale)["halt"]["state"] == "stale_event"
    empty = json.loads(fixture.read_text())
    empty["stream"]["events"][0]["type"] = "update"
    empty["actions"] = []
    assert replay_stream_episode(empty)["episode"] is None
    empty["account"]["fee"] = "bad"
    with pytest.raises(SimulationError):
        replay_stream_episode(empty)
    assert invoke_local_tool({"method": "stream_episode", "params": request}) == result
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "stream-episode", str(fixture)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout) == result


def test_episode_reward_fees_causality_and_flags() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_episode.json").read_text())
    result = replay_policy_tape(scenario)
    assert [step["reward"] for step in result["steps"]] == ["19", "-1"]
    assert result["steps"][-1]["info"]["economic_pnl"] == "18"
    assert result["steps"][-1]["terminated"] is True
    assert result["steps"][-1]["truncated"] is False
    scenario["quotes"][-1]["price"] = "999"
    mutated = replay_policy_tape(scenario)
    assert mutated["steps"][0] == result["steps"][0]
    scenario["max_steps"] = 1
    scenario["actions"] = ["buy"]
    limited = replay_policy_tape(scenario)
    assert limited["steps"][-1]["terminated"] is False
    assert limited["steps"][-1]["truncated"] is True
    scenario["max_steps"] = 2
    scenario["actions"] = ["buy", "sell"]
    simultaneous = replay_policy_tape(scenario)["steps"][-1]
    assert simultaneous["terminated"] is simultaneous["truncated"] is True
    config = {key: value for key, value in scenario.items() if key != "actions"}
    env = QuoteTapeEnvironment(config)
    before, _ = env.reset()
    with pytest.raises(SimulationError, match="short selling"):
        env.step("sell")
    assert env.reset()[0] == before


def test_backtest_decision_delay_ledger_and_future_isolation() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_backtest.json").read_text())
    report = moving_average_backtest(scenario)
    assert report["economic_pnl"] == "-36"
    assert report["final_cash"] == "964"
    assert report["final_position"] == "0"
    assert report["total_fees"] == "2"
    assert report["max_drawdown_absolute"] == "36"
    assert report["baseline_buy_and_hold"]["economic_pnl"] == "-19"
    assert report["baseline_buy_and_hold"]["final_position"] == "2"
    assert [row["action"] for row in report["steps"]] == [
        "hold",
        "hold",
        "hold",
        "buy",
        "hold",
        "sell",
    ]
    assert report["steps"][3]["applied_decision"]["decision_at"] == report["steps"][2]["at"]
    changed = json.loads((ROOT / "examples/synthetic_backtest.json").read_text())
    changed["quotes"][-1]["price"] = "999"
    mutated = moving_average_backtest(changed)
    assert mutated["steps"][:-1] == report["steps"][:-1]
    changed["quotes"][3]["available_at"] = "2025-01-08T00:00:00Z"
    with pytest.raises(SimulationError, match="unavailable"):
        moving_average_backtest(changed)
    scenario["quotes"] = scenario["quotes"][:4]
    with pytest.raises(SimulationError, match="not enough quotes"):
        moving_average_backtest(scenario)


def test_unrepresentable_timestamp_precision_rejected_across_workflows(tmp_path: Path) -> None:
    precise = "2025-01-02T10:00:00.123456900Z"
    csv_text = HEADER + (f"p1,r1,2025-01-02T10:00:00.123456Z,{precise},{precise},102\n")
    with pytest.raises(CsvInputError):
        load_temporal_csv(io.StringIO(csv_text), SERIES)
    with pytest.raises(CsvInputError):
        encode_temporal_snapshot(csv_text.encode(), SERIES, {})
    valid = csv_text.replace(precise, "2025-01-02T10:00:00.123456Z")
    assert load_temporal_csv(io.StringIO(valid), SERIES)[0].observation.value == Decimal("102")
    source = tmp_path / "precise.csv"
    source.write_text(csv_text)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "research",
            str(source),
            *ARGS,
            "--at",
            "2025-01-02T10:00:00.123456Z",
            "--at",
            "2025-01-03T10:00:00Z",
            "--test-size",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and not result.stdout
    scenario = json.loads((ROOT / "examples/synthetic_episode.json").read_text())
    scenario["quotes"][0]["available_at"] = precise
    with pytest.raises(SimulationError):
        QuoteTapeEnvironment({key: value for key, value in scenario.items() if key != "actions"})
    scenario["quotes"][0]["available_at"] = "2025-01-06T10:00:00.0000001+00:00"
    with pytest.raises(SimulationError):
        QuoteTapeEnvironment({key: value for key, value in scenario.items() if key != "actions"})
    episode_file = tmp_path / "precise-episode.json"
    episode_file.write_text(json.dumps(scenario))
    public_episode = subprocess.run(
        [sys.executable, "-m", "vietquant", "episode", str(episode_file)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert public_episode.returncode == 2 and not public_episode.stdout
    public_tool = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps({"method": "episode", "params": scenario}),
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert public_tool.returncode == 2 and json.loads(public_tool.stdout)["ok"] is False
    valid_source = ROOT / "examples/synthetic_temporal_prices.csv"
    decision_args = [
        value for day in range(1, 8) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")
    ]
    decision_args[1] = "2025-01-01T10:00:00.0000001Z"
    strategy_args = [
        "--initial-cash",
        "1000",
        "--currency",
        "SYNTH",
        "--instrument",
        "x",
        "--quantity",
        "1",
        "--fee",
        "0",
        "--fast-window",
        "1",
        "--slow-window",
        "3",
    ]
    rejected = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "backtest-csv",
            str(valid_source),
            *ARGS,
            *decision_args,
            *strategy_args,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert rejected.returncode == 2 and not rejected.stdout


def test_backtest_signal_does_not_lose_precision_before_mean() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_backtest.json").read_text())
    scenario.update(fast_window=2, slow_window=4, initial_cash="1000", quantity="1", fee="0")
    prices = ["1000000000000E12", "1E-10", "1000000000000E12", "3E-10", "100", "200"]
    scenario["quotes"] = scenario["quotes"][: len(prices)]
    for quote, price in zip(scenario["quotes"], prices, strict=True):
        quote["price"] = price
    report = moving_average_backtest(scenario)
    assert report["steps"][3]["generated_decision"]["target"] == "long"
    assert report["steps"][4]["action"] == "buy"
    assert report["economic_pnl"] == "100"


def test_cost_sensitivity_library_cli_tool_and_invalid_cases(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_backtest.json"
    scenario = json.loads(fixture.read_text())
    costs = [
        {"fee": "1", "slippage": "0"},
        {"fee": "1", "slippage": "0.5"},
        {"fee": "2", "slippage": "0.5"},
    ]
    request = {"scenario": scenario, "costs": costs}
    report = cost_sensitivity(request)
    assert report["first_quote_at"] == "2025-01-01T10:00:00+00:00"
    assert report["final_mark_at"] == "2025-01-07T10:00:00+00:00"
    assert any("not checked" in warning for warning in report["warnings"])
    assert [Decimal(case["economic_pnl"]) for case in report["cases"]] == [-36, -38, -40]
    assert [Decimal(case["pnl_change_from_first"]) for case in report["cases"]] == [0, -2, -4]
    assert [Decimal(case["baseline_buy_and_hold"]["economic_pnl"]) for case in report["cases"]] == [
        -19,
        -20,
        -21,
    ]
    assert [case["fill_count"] for case in report["cases"]] == [2, 2, 2]
    for case, cost in zip(report["cases"], costs, strict=True):
        individual = moving_average_backtest({**scenario, **cost})
        assert case["economic_pnl"] == individual["economic_pnl"]
        assert case["baseline_buy_and_hold"] == individual["baseline_buy_and_hold"]
    assert invoke_local_tool({"method": "cost_sensitivity", "params": request}) == report
    tool_cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps({"method": "cost_sensitivity", "params": request}),
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(tool_cli.stdout) == {"ok": True, "result": report}
    assert (
        "cost_sensitivity" in invoke_local_tool({"method": "capabilities", "params": {}})["methods"]
    )
    command = [sys.executable, "-m", "vietquant", "sensitivity", str(fixture)]
    cli = subprocess.run(
        [*command, "--cost", "1:0", "--cost", "1:0.5", "--cost", "2:0.5"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout) == report
    invalid = subprocess.run(
        [*command, "--cost", "1:0", "--cost", "1.0:0.0"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == 2 and invalid.stdout == ""
    with pytest.raises(SimulationError, match="between 1 and 16"):
        cost_sensitivity({"scenario": scenario, "costs": []})
    with pytest.raises(SimulationError, match="work limit"):
        cost_sensitivity(
            {
                "scenario": {**scenario, "quotes": [scenario["quotes"][0]] * 256},
                "costs": [costs[0]] * 16,
            }
        )
    with pytest.raises(SimulationError):
        cost_sensitivity({"scenario": scenario, "costs": [{"fee": "-1", "slippage": "0"}]})


def test_train_selected_backtest_holdout_and_public_paths(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_selection.json"
    request = json.loads(fixture.read_text())
    result = select_backtest(request)
    selection = result["selection"]
    assert [Decimal(trial["training_economic_pnl"]) for trial in selection["trials"]] == [
        -32,
        -36,
        -36,
    ]
    assert selection["selected_candidate"] == 0
    assert result["split"]["train_quotes"] == result["split"]["test_quotes"] == 7
    assert result["split"]["gap_quotes"] == 1
    expected = moving_average_backtest(
        {
            **request["scenario"],
            **request["candidates"][0],
            "quotes": request["scenario"]["quotes"][8:],
        }
    )
    assert result["test"] == expected
    assert Decimal(result["test"]["economic_pnl"]) == 19

    changed = json.loads(json.dumps(request))
    changed["scenario"]["quotes"][-1]["price"] = "200"
    modified = select_backtest(changed)
    assert modified["selection"] == selection
    assert modified["test"]["economic_pnl"] != result["test"]["economic_pnl"]
    tie = json.loads(json.dumps(request))
    tie["candidates"] = [request["candidates"][1], request["candidates"][2]]
    assert select_backtest(tie)["selection"]["selected_candidate"] == 0

    assert invoke_local_tool({"method": "select_backtest", "params": request}) == result
    assert (
        "select_backtest" in invoke_local_tool({"method": "capabilities", "params": {}})["methods"]
    )
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "select-backtest", str(fixture)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout) == result
    duplicate = {**request, "candidates": [request["candidates"][0]] * 2}
    with pytest.raises(SimulationError, match="duplicate window candidate"):
        select_backtest(duplicate)
    with pytest.raises(SimulationError, match="support every candidate"):
        select_backtest({**request, "test_size": 4})
    changed["scenario"]["quotes"][-1]["available_at"] = "2026-01-01T00:00:00Z"
    with pytest.raises(SimulationError, match="unavailable"):
        select_backtest(changed)


def test_walk_forward_reselection_and_trailing_holdout(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_walk_forward.json"
    request = json.loads(fixture.read_text())
    result = walk_forward_backtest(request)
    assert len(result["folds"]) == 2
    assert [fold["test"]["economic_pnl"] for fold in result["folds"]] == ["19", "7"]
    assert result["final_holdout"]["test"]["economic_pnl"] == "7"
    assert (
        result["folds"][0]["split"]["test_final_mark_at"]
        < result["folds"][1]["split"]["test_first_at"]
    )
    assert (
        result["folds"][1]["split"]["test_final_mark_at"]
        < result["final_holdout"]["split"]["test_first_at"]
    )
    changed = json.loads(json.dumps(request))
    changed["scenario"]["quotes"][-1]["price"] = "200"
    later = walk_forward_backtest(changed)
    assert later["folds"] == result["folds"]
    assert later["final_holdout"]["selection"] == result["final_holdout"]["selection"]
    assert (
        later["final_holdout"]["test"]["economic_pnl"]
        != result["final_holdout"]["test"]["economic_pnl"]
    )
    with pytest.raises(SimulationError, match="overlap"):
        walk_forward_backtest({**request, "step_size": 4})
    assert invoke_local_tool({"method": "walk_forward_backtest", "params": request}) == result
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "walk-forward", str(fixture)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli.stdout) == result

    quotes = request["scenario"]["quotes"]
    csv_text = HEADER + "".join(
        f"{row['at']},r1,{row['effective_at']},{row['available_at']},"
        f"{row['ingested_at']},{row['price']}\n"
        for row in quotes
    )
    temporal = {
        "series": SERIES.to_dict(),
        "csv": csv_text,
        "decisions": [row["at"] for row in quotes],
        "candidates": request["candidates"],
        "train_size": 5,
        "test_size": 5,
        "holdout_size": 5,
        **{
            key: request["scenario"][key]
            for key in ("initial_cash", "currency", "instrument", "quantity", "fee")
        },
    }
    tool = invoke_local_tool({"method": "walk_forward_temporal_backtest", "params": temporal})
    assert [fold["selection"] for fold in tool["folds"]] == [
        fold["selection"] for fold in result["folds"]
    ]
    assert [fold["test"] for fold in tool["folds"]] == [fold["test"] for fold in result["folds"]]
    assert tool["final_holdout"]["selection"] == result["final_holdout"]["selection"]
    assert tool["final_holdout"]["test"] == result["final_holdout"]["test"]
    csv_file = tmp_path / "walk.csv"
    csv_file.write_text(csv_text)
    options = [value for row in quotes for value in ("--at", row["at"])]
    options += [
        "--candidate",
        "1:2",
        "--candidate",
        "1:3",
        "--train-size",
        "5",
        "--test-size",
        "5",
        "--holdout-size",
        "5",
        "--initial-cash",
        "1000",
        "--currency",
        "SYNTH",
        "--instrument",
        "example:asset",
        "--quantity",
        "2",
        "--fee",
        "1",
    ]
    command = [sys.executable, "-m", "vietquant"]

    def run(*args: str) -> dict:
        out = subprocess.run(
            [*command, *args], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return json.loads(out.stdout)

    csv_report = run("walk-forward-csv", str(csv_file), *ARGS, *options)
    database = str(tmp_path / "walk.sqlite")
    run("store-init", database, "--retain-local")
    snapshot = run("store-put", database, str(csv_file), *ARGS, "--retain-local")
    stored = run("store-walk-forward", database, snapshot["snapshot_id"], *options)
    assert csv_report["folds"] == stored["folds"] == tool["folds"]
    assert csv_report["final_holdout"] == stored["final_holdout"] == tool["final_holdout"]


def test_temporal_selection_csv_snapshot_and_tool(tmp_path: Path) -> None:
    request = json.loads((ROOT / "examples/synthetic_selection.json").read_text())
    quotes = request["scenario"]["quotes"]
    fixture = ROOT / "examples/synthetic_selection_prices.csv"
    text = fixture.read_text()
    command = [sys.executable, "-m", "vietquant"]
    options = [value for row in quotes for value in ("--at", row["at"])]
    options += [
        "--candidate",
        "1:2",
        "--candidate",
        "1:3",
        "--candidate",
        "2:3",
        "--test-size",
        "7",
        "--gap",
        "1",
        "--initial-cash",
        "1000",
        "--currency",
        "SYNTH",
        "--instrument",
        "example:asset",
        "--quantity",
        "2",
        "--fee",
        "1",
    ]

    def run(*args: str) -> dict:
        result = subprocess.run(
            [*command, *args], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return json.loads(result.stdout)

    direct = run("select-csv", str(fixture), *ARGS, *options)
    database = str(tmp_path / "snapshot.sqlite")
    run("store-init", database, "--retain-local")
    snapshot = run("store-put", database, str(fixture), *ARGS, "--retain-local")
    stored = run("store-select", database, snapshot["snapshot_id"], *options)
    assert direct["selection"] == stored["selection"]
    assert direct["test"] == stored["test"]
    assert direct["input"]["selected_revisions"] == stored["input"]["selected_revisions"]
    assert direct["test"]["economic_pnl"] == "19"
    tool_params = {
        "series": SERIES.to_dict(),
        "csv": text,
        "decisions": [row["at"] for row in quotes],
        "candidates": request["candidates"],
        "test_size": 7,
        "gap": 1,
        **{
            key: request["scenario"][key]
            for key in ("initial_cash", "currency", "instrument", "quantity", "fee")
        },
    }
    tool = invoke_local_tool({"method": "select_temporal_backtest", "params": tool_params})
    assert tool["selection"] == direct["selection"]
    assert tool["test"] == direct["test"]
    invalid = subprocess.run(
        [*command, "select-csv", str(fixture), *ARGS, *options, "--candidate", "bad"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert invalid.returncode == 2 and not invalid.stdout


def test_adverse_slippage_is_applied_once_to_fills_and_baseline() -> None:
    scenario = json.loads((ROOT / "examples/synthetic_backtest.json").read_text())
    scenario["slippage"] = "0.5"
    report = moving_average_backtest(scenario)
    assert Decimal(report["economic_pnl"]) == Decimal("-38")
    assert Decimal(report["total_slippage_cost"]) == Decimal("2")
    assert Decimal(report["total_fees"]) == Decimal("2")
    assert Decimal(report["max_drawdown_absolute"]) == Decimal("38")
    fills = [step for step in report["steps"] if step["action"] != "hold"]
    assert [(row["action"], Decimal(row["fill_price"])) for row in fills] == [
        ("buy", Decimal("106.5")),
        ("sell", Decimal("88.5")),
    ]
    assert Decimal(report["baseline_buy_and_hold"]["economic_pnl"]) == Decimal("-20")
    assert Decimal(report["baseline_buy_and_hold"]["initial_fill_price"]) == Decimal("100.5")
    constrained = dict(scenario, initial_cash="213")
    refused = moving_average_backtest(constrained)
    assert refused["steps"][3]["refusal"] == "insufficient_cash_at_assumed_fill"
    assert refused["steps"][3]["slippage_cost"] == "0"
    assert refused["steps"][3]["fill_price"] is None
    assert refused["steps"][4]["action"] == "buy"
    assert refused["baseline_buy_and_hold"]["status"] == "available"

    episode = json.loads((ROOT / "examples/synthetic_episode.json").read_text())
    episode["slippage"] = "0.5"
    result = replay_policy_tape(episode)
    assert [Decimal(row["reward"]) for row in result["steps"]] == [Decimal("18"), Decimal("-2")]
    assert Decimal(result["steps"][-1]["info"]["economic_pnl"]) == Decimal("16")
    assert Decimal(result["steps"][-1]["info"]["fill_price"]) == Decimal("109.5")
    episode["profile"] = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": "2025-01-06T00:00:00Z",
        "coverage_end": "2025-01-07T00:00:00Z",
        "sessions": None,
        "tick_size": "1",
        "lot_size": "1",
    }
    env = QuoteTapeEnvironment({k: v for k, v in episode.items() if k != "actions"})
    assert env.action_mask() == (True, False, False)
    before, _ = env.reset()
    with pytest.raises(SimulationError, match="tick_size"):
        env.step("buy")
    after, _, _, _, _ = env.step("hold")
    assert before["cash"] == after["cash"] and after["position"] == "0"
    scenario["profile"] = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": "2025-01-01T00:00:00Z",
        "coverage_end": "2025-01-08T00:00:00Z",
        "sessions": None,
        "tick_size": "1",
        "lot_size": "1",
    }
    rejected = moving_average_backtest(scenario)
    assert rejected["steps"][3]["refusal"] == "profile_constraint"
    assert rejected["steps"][3]["fill_price"] is None
    assert rejected["baseline_buy_and_hold"]["reason"] == "profile_constraint"
    del episode["profile"]
    episode["slippage"] = "110"
    env = QuoteTapeEnvironment({k: v for k, v in episode.items() if k != "actions"})
    env.step("buy")
    assert env.action_mask() == (True, True, False)
    with pytest.raises(SimulationError, match="unsupported assumed fill price"):
        env.step("sell")
    assert env.step("hold")[0]["position"] == "2"
    with pytest.raises(SimulationError, match="slippage"):
        QuoteTapeEnvironment(
            {**{k: v for k, v in episode.items() if k != "actions"}, "slippage": "-1"}
        )


def test_profile_constraints_across_episode_and_backtest() -> None:
    episode = json.loads((ROOT / "examples/synthetic_episode.json").read_text())
    episode["profile"] = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": "2025-01-06T00:00:00Z",
        "coverage_end": "2025-01-07T00:00:00Z",
        "sessions": [["2025-01-06T09:00:00Z", "2025-01-06T11:00:00Z"]],
        "tick_size": "1",
        "lot_size": "1",
    }
    config = {key: value for key, value in episode.items() if key != "actions"}
    env = QuoteTapeEnvironment(config)
    assert env.action_mask() == (True, True, False)
    env.step("buy")
    assert env.action_mask() == (True, False, False)
    with pytest.raises(SimulationError, match="outside declared session"):
        env.step("sell")
    assert env.step("hold")[0]["position"] == "2"
    with pytest.raises(SimulationError, match="outside declared session"):
        replay_policy_tape(episode)
    episode["actions"] = ["buy", "hold"]
    assert replay_policy_tape(episode)["profile"]["name"] == "synthetic"

    scenario = json.loads((ROOT / "examples/synthetic_backtest.json").read_text())
    scenario["profile"] = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": "2025-01-01T00:00:00Z",
        "coverage_end": "2025-01-08T00:00:00Z",
        "sessions": None,
        "tick_size": "1",
        "lot_size": "1",
    }
    assert moving_average_backtest(scenario)["economic_pnl"] == "-36"
    scenario["quotes"][3]["price"] = "106.01"
    refused = moving_average_backtest(scenario)
    assert refused["steps"][3]["action"] == "hold"
    assert refused["steps"][3]["refusal"] == "profile_constraint"
    assert "tick_size" in refused["steps"][3]["profile_refusal"]
    assert refused["final_position"] == "0"
    scenario["quotes"][3]["price"] = "106"
    scenario["profile"]["sessions"] = [["2025-01-01T00:00:00Z", "2025-01-06T10:00:00Z"]]
    open_at_close = moving_average_backtest(scenario)
    assert open_at_close["steps"][5]["refusal"] == "profile_constraint"
    assert open_at_close["final_position"] == "2"
    assert open_at_close["economic_pnl"] == "-31"
    scenario["profile"]["lot_size"] = "1.5"
    assert (
        moving_average_backtest(scenario)["baseline_buy_and_hold"]["reason"] == "profile_constraint"
    )


def test_temporal_backtest_csv_snapshot_and_revision_boundary(tmp_path: Path) -> None:
    fixture = ROOT / "examples/synthetic_temporal_prices.csv"
    rows = load_temporal_csv(io.StringIO(fixture.read_text()), SERIES)
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    options = {
        "initial_cash": "1000",
        "currency": "SYNTH",
        "instrument": "example:asset",
        "quantity": "2",
        "fee": "1",
        "fast_window": 1,
        "slow_window": 3,
    }
    baseline = backtest_temporal_observations(rows, SERIES, times, **options)
    assert baseline["economic_pnl"] == "-36"
    assert baseline["input"]["selected_revisions"][2]["revision"] == "r1"

    future_changed = fixture.read_text().replace(",999\n", ",888\n")
    future_report = backtest_temporal_observations(
        load_temporal_csv(io.StringIO(future_changed), SERIES), SERIES, times, **options
    )
    assert future_report["steps"][:3] == baseline["steps"][:3]
    with pytest.raises(ValueError, match="one unique price"):
        backtest_temporal_observations(
            rows, SERIES, [*times[:3], datetime(2025, 1, 3, 12, tzinfo=UTC), *times[3:]], **options
        )

    command = [sys.executable, "-m", "vietquant"]
    common = ["--at", *(value for instant in times for value in (instant.isoformat(), "--at"))]
    common.pop()
    common += [
        "--initial-cash",
        "1000",
        "--currency",
        "SYNTH",
        "--instrument",
        "example:asset",
        "--quantity",
        "2",
        "--fee",
        "1",
        "--fast-window",
        "1",
        "--slow-window",
        "3",
    ]

    def run(*args):
        return subprocess.run(
            [*command, *map(str, args)], cwd=tmp_path, text=True, capture_output=True, check=True
        )

    direct = json.loads(run("backtest-csv", fixture, *ARGS, *common).stdout)
    early = tmp_path / "early.csv"
    early.write_text(fixture.read_text().replace("2025-01-06T09:00:00Z", "2025-01-03T10:00:00Z"))
    changed = json.loads(run("backtest-csv", early, *ARGS, *common).stdout)
    assert changed["steps"][:2] == direct["steps"][:2]
    assert changed["input"]["selected_revisions"][2]["revision"] == "r2"
    assert changed["steps"][2]["quote"] == "999"
    database = tmp_path / "backtest.sqlite"
    run("store-init", database, "--retain-local")
    snapshot = json.loads(run("store-put", database, fixture, *ARGS, "--retain-local").stdout)
    replay = json.loads(run("store-backtest", database, snapshot["snapshot_id"], *common).stdout)
    assert direct["steps"] == replay["steps"] == baseline["steps"]
    assert direct["input"]["selected_revisions"] == replay["input"]["selected_revisions"]
    assert replay["input"]["snapshot_id"] == snapshot["snapshot_id"]
    slip_direct = json.loads(
        run("backtest-csv", fixture, *ARGS, *common, "--slippage", "0.5").stdout
    )
    slip_stored = json.loads(
        run(
            "store-backtest", database, snapshot["snapshot_id"], *common, "--slippage", "0.5"
        ).stdout
    )
    assert slip_direct["steps"] == slip_stored["steps"]
    assert Decimal(slip_direct["economic_pnl"]) == Decimal("-38")
    assert Decimal(slip_stored["total_slippage_cost"]) == Decimal("2")
    profile_file = tmp_path / "profile.json"
    profile_file.write_text(
        json.dumps(
            {
                "name": "synthetic",
                "version": "1",
                "sessions": None,
                "coverage_start": "2025-01-01T00:00:00Z",
                "coverage_end": "2025-01-08T00:00:00Z",
                "tick_size": "5",
                "lot_size": "1",
            }
        )
    )
    direct_profile = json.loads(
        run("backtest-csv", fixture, *ARGS, *common, "--profile", profile_file).stdout
    )
    stored_profile = json.loads(
        run(
            "store-backtest", database, snapshot["snapshot_id"], *common, "--profile", profile_file
        ).stdout
    )
    assert direct_profile["steps"] == stored_profile["steps"]
    assert direct_profile["steps"][3]["refusal"] == "profile_constraint"
    profile_file.write_text('{"name":"first","name":"second"}')
    invalid = subprocess.run(
        [*command, "backtest-csv", str(fixture), *ARGS, *common, "--profile", str(profile_file)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert invalid.returncode == 2 and not invalid.stdout


def test_temporal_backtest_sampled_tape_and_future_duplicate_policy() -> None:
    from vietquant import decode_temporal_snapshot

    fixture = (ROOT / "examples/synthetic_temporal_prices.csv").read_text()
    inserted = (
        "2025-01-03-extra,r1,2025-01-03T10:00:01Z,2025-01-03T10:00:01Z,2025-01-03T10:00:01Z,999\n"
    )
    text = fixture + inserted
    rows = load_temporal_csv(io.StringIO(text), SERIES)
    times = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    options = {
        "initial_cash": "1000",
        "currency": "SYNTH",
        "instrument": "example:asset",
        "quantity": "2",
        "fee": "1",
        "fast_window": 1,
        "slow_window": 3,
    }
    sampled = backtest_temporal_observations(rows, SERIES, times, **options)
    assert sampled["input"]["tape_selection"] == "caller_supplied_decision_times_only"
    assert sampled["steps"][3]["action"] == "buy"
    assert sampled["steps"][3]["quote"] == "106"
    extra = datetime(2025, 1, 3, 10, 0, 1, tzinfo=UTC)
    denser = backtest_temporal_observations(
        rows, SERIES, [*times[:3], extra, *times[3:]], **options
    )
    assert denser["steps"][3]["quote"] == "999"
    assert denser["steps"][3]["refusal"] == "insufficient_cash_at_assumed_fill"
    payload, _ = encode_temporal_snapshot(text.encode(), SERIES, {})
    _, _, _, stored_rows = decode_temporal_snapshot(payload)
    assert backtest_temporal_observations(stored_rows, SERIES, times, **options) == sampled

    duplicate_future = fixture + fixture.splitlines(keepends=True)[-1]
    future_rows = load_temporal_csv(io.StringIO(duplicate_future), SERIES)
    early = backtest_temporal_observations(future_rows, SERIES, times[:5], **options)
    assert early["input"]["selected_revisions"][2]["revision"] == "r1"
    with pytest.raises(ValueError, match="duplicate revision or availability in snapshot"):
        encode_temporal_snapshot(duplicate_future.encode(), SERIES, {})


def test_installed_surface_research_and_simulation_cli(tmp_path: Path) -> None:
    command = [sys.executable, "-m", "vietquant"]
    research = subprocess.run(
        [
            *command,
            "research",
            str(ROOT / "examples/synthetic_temporal.csv"),
            *ARGS,
            "--at",
            "2025-01-06T00:00:00Z",
            "--at",
            "2025-01-08T00:00:00Z",
            "--test-size",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(research.stdout)
    assert result["train"][0]["observations"][-1]["revision"] == "r1"
    assert result["test"][0]["observations"][-1]["revision"] == "r2"
    simulation = subprocess.run(
        [*command, "simulate", str(ROOT / "examples/synthetic_scenario.json")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(simulation.stdout)["cash"] == "799"
    bad = tmp_path / "duplicate.json"
    bad.write_text('{"initial_cash":"1","initial_cash":"1000"}', encoding="utf-8")
    refused = subprocess.run(
        [*command, "simulate", str(bad)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode != 0 and not refused.stdout
