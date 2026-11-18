"""Exercise bounded offline stream continuation, not real feed recovery."""

from __future__ import annotations

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from vietquant import invoke_local_tool, replay_numeric_stream, replay_numeric_stream_chunk
from vietquant.sim.stream import SimulationError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def stream() -> dict:
    return json.loads((ROOT / "examples/synthetic_stream.json").read_text(encoding="utf-8"))


def test_every_chunk_boundary_matches_one_shot_and_preserves_input(stream: dict) -> None:
    expected = replay_numeric_stream(stream)
    original = deepcopy(stream)
    for split in range(1, len(stream["events"])):
        first = {"source": stream["source"], "events": stream["events"][:split]}
        left = replay_numeric_stream_chunk(first)
        checkpoint = json.loads(json.dumps(left["checkpoint"]))
        second = {
            "source": stream["source"],
            "events": stream["events"][split:],
            "checkpoint": checkpoint,
        }
        frozen = deepcopy(second)
        right = replay_numeric_stream_chunk(second)
        assert left["events"] + right["events"] == expected["events"]
        assert right["synchronized"] == expected["synchronized"]
        assert right["checkpoint"]["last_sequence"] == stream["events"][-1]["sequence"]
        assert replay_numeric_stream_chunk(second) == right
        assert second == frozen
        with pytest.raises(SimulationError):
            replay_numeric_stream_chunk({**second, "checkpoint": right["checkpoint"]})
        with pytest.raises(SimulationError, match="without duplicates"):
            replay_numeric_stream_chunk(
                {**second, "events": stream["events"][-1:], "checkpoint": right["checkpoint"]}
            )
    assert stream == original


def test_stale_high_water_and_quarantine_survive_checkpoint() -> None:
    events = [
        {
            "type": "snapshot",
            "sequence": 1,
            "event_at": "2025-01-01T00:00:04Z",
            "received_at": "2025-01-01T00:00:05Z",
            "value": "1",
        },
        {
            "type": "update",
            "sequence": 2,
            "event_at": "2025-01-01T00:00:02Z",
            "received_at": "2025-01-01T00:00:06Z",
            "value": "2",
        },
        {
            "type": "snapshot",
            "sequence": 3,
            "event_at": "2025-01-01T00:00:03Z",
            "received_at": "2025-01-01T00:00:07Z",
            "value": "3",
        },
        {
            "type": "update",
            "sequence": 4,
            "event_at": "2025-01-01T00:00:05Z",
            "received_at": "2025-01-01T00:00:08Z",
            "value": "4",
        },
        {
            "type": "snapshot",
            "sequence": 5,
            "event_at": "2025-01-01T00:00:06Z",
            "received_at": "2025-01-01T00:00:09Z",
            "value": "5",
        },
    ]
    request = {"source": "synthetic", "events": events}
    full = replay_numeric_stream(request)
    assert [e["state"] for e in full["events"]] == [
        "synchronized",
        "stale_event",
        "stale_event",
        "awaiting_snapshot",
        "synchronized",
    ]
    assert [e["value"] for e in full["events"]] == ["1", None, None, None, "5"]
    left = replay_numeric_stream_chunk({"source": "synthetic", "events": events[:2]})
    assert left["checkpoint"]["event_high_water"] == "2025-01-01T00:00:04+00:00"
    assert left["checkpoint"]["synchronized"] is False
    right = replay_numeric_stream_chunk(
        {"source": "synthetic", "events": events[2:], "checkpoint": left["checkpoint"]}
    )
    assert left["events"] + right["events"] == full["events"]
    assert right["checkpoint"]["synchronized"] is True


def test_malformed_checkpoint_and_failed_chunk_do_not_mutate_request(stream: dict) -> None:
    first = replay_numeric_stream_chunk(
        {"source": stream["source"], "events": stream["events"][:2]}
    )
    checkpoint = first["checkpoint"]
    base = {"source": stream["source"], "events": stream["events"][2:], "checkpoint": checkpoint}
    malformed = [
        None,
        {},
        {**checkpoint, "schema": "bad"},
        {**checkpoint, "source": "other"},
        {**checkpoint, "last_sequence": True},
        {**checkpoint, "last_sequence": -1},
        {**checkpoint, "synchronized": 1},
        {**checkpoint, "last_received_at": "2025-01-06T10:00:03Z"},
        {**checkpoint, "event_high_water": "2025-01-06T10:00:04+00:00"},
        {**checkpoint, "extra": "unexpected"},
    ]
    for bad in malformed:
        candidate = {**base, "checkpoint": bad}
        frozen = deepcopy(candidate)
        with pytest.raises(SimulationError):
            replay_numeric_stream_chunk(candidate)
        assert candidate == frozen
    invalid_late = deepcopy(base)
    invalid_late["events"][-1]["value"] = "not-a-number"
    before = deepcopy(invalid_late)
    with pytest.raises(SimulationError):
        replay_numeric_stream_chunk(invalid_late)
    assert invalid_late == before and replay_numeric_stream_chunk(base)["synchronized"] is True
    for bad_events in ([], [stream["events"][0]] * 10_001):
        with pytest.raises(SimulationError, match="10000"):
            replay_numeric_stream_chunk({"source": stream["source"], "events": bad_events})
    older_receive = deepcopy(stream["events"][2])
    older_receive["received_at"] = "2025-01-06T10:00:02Z"
    older_receive["event_at"] = "2025-01-06T10:00:02Z"
    with pytest.raises(SimulationError, match="ordered by receive time"):
        replay_numeric_stream_chunk({**base, "events": [older_receive]})


def test_chunk_cli_tool_and_untrusted_checkpoint_boundary(tmp_path: Path, stream: dict) -> None:
    first = {"source": stream["source"], "events": stream["events"][:2]}
    report = replay_numeric_stream_chunk(first)
    request = {
        "source": stream["source"],
        "events": stream["events"][2:],
        "checkpoint": report["checkpoint"],
    }
    expected = replay_numeric_stream_chunk(request)
    fixture = tmp_path / "chunk.json"
    fixture.write_text(json.dumps(request), encoding="utf-8")
    before = fixture.read_bytes()
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "stream-chunk", str(fixture)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(cli.stdout) == expected and not cli.stderr and fixture.read_bytes() == before
    tool_request = {"method": "stream_chunk", "params": request}
    assert invoke_local_tool(tool_request) == expected
    tool = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps(tool_request),
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(tool.stdout) == {"ok": True, "result": expected}
    assert "stream_chunk" in invoke_local_tool({"method": "capabilities", "params": {}})["methods"]
    bad = deepcopy(request)
    bad["events"][0]["sequence"] = report["checkpoint"]["last_sequence"]
    fixture.write_text(json.dumps(bad), encoding="utf-8")
    denied = subprocess.run(
        [sys.executable, "-m", "vietquant", "stream-chunk", str(fixture)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert denied.returncode == 2 and denied.stdout == ""
    # A structurally valid forged checkpoint cannot be distinguished from real state.
    first_update = deepcopy(stream["events"][0])
    first_update["type"] = "update"
    awaiting = replay_numeric_stream_chunk({"source": stream["source"], "events": [first_update]})
    assert awaiting["checkpoint"]["synchronized"] is False
    forged = {**awaiting["checkpoint"], "synchronized": True}
    accepted = replay_numeric_stream_chunk(
        {"source": stream["source"], "events": [stream["events"][1]], "checkpoint": forged}
    )
    assert accepted["events"][0]["state"] == "synchronized"
    assert any("unauthenticated" in warning for warning in accepted["warnings"])


def test_cli_processes_continue_only_from_the_saved_checkpoint(
    tmp_path: Path, stream: dict
) -> None:
    """A fresh CLI process consumes the previous process's serialized state."""
    chunk = tmp_path / "chunk.json"
    first = {"source": stream["source"], "events": stream["events"][:2]}
    chunk.write_text(json.dumps(first), encoding="utf-8")

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "vietquant", "stream-chunk", str(chunk)],
            cwd=tmp_path,
            text=True,
            capture_output=True,
        )

    process_one = run()
    assert process_one.returncode == 0 and not process_one.stderr
    left = json.loads(process_one.stdout)
    checkpoint_file = tmp_path / "checkpoint.json"
    checkpoint_file.write_text(json.dumps(left["checkpoint"]), encoding="utf-8")
    saved = checkpoint_file.read_bytes()
    second = {
        "source": stream["source"],
        "events": stream["events"][2:],
        "checkpoint": json.loads(saved),
    }
    chunk.write_text(json.dumps(second), encoding="utf-8")
    process_two = run()
    assert process_two.returncode == 0 and not process_two.stderr
    right = json.loads(process_two.stdout)
    assert left["events"] + right["events"] == replay_numeric_stream(stream)["events"]
    retried = run()
    assert retried.returncode == 0 and retried.stdout == process_two.stdout and not retried.stderr
    assert checkpoint_file.read_bytes() == saved
