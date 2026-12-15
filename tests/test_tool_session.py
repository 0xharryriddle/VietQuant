"""Bounded local tool-session behavior through library and real CLI boundaries."""

from __future__ import annotations

import base64
import io
import json
import os
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import pytest

from vietquant import invoke_local_tool
from vietquant.localtool import session as tool_session
from vietquant.localtool.session import LocalToolSession

ROOT = Path(__file__).resolve().parents[1]
STREAM = json.loads((ROOT / "examples/synthetic_stream.json").read_text(encoding="utf-8"))
CAPABILITIES = '{"method":"capabilities","params":{}}'


def test_session_runs_real_dispatch_and_filters_discovery() -> None:
    session = LocalToolSession(["capabilities", "stream_replay"], max_attempts=3)
    discovery = session.handle_line(CAPABILITIES)
    assert discovery["ok"] and discovery["remaining"] == 2
    assert discovery["result"]["methods"] == ["capabilities", "stream_replay"]
    request = {"method": "stream_replay", "params": STREAM}
    expected = invoke_local_tool(request)
    actual = session.handle_line(json.dumps(request))
    assert actual == {"ok": True, "result": expected, "remaining": 1}
    assert actual["result"]["events"][2]["state"] == "sequence_gap"
    assert session.remaining == 1


def test_session_runs_real_research_and_simulation() -> None:
    research = {
        "method": "research",
        "params": {
            "series": {"kind": "series", "namespace": "synthetic", "name": "CPI", "version": "v1"},
            "csv": (ROOT / "examples/synthetic_temporal.csv").read_text(encoding="utf-8"),
            "decisions": ["2025-01-06T00:00:00Z", "2025-01-08T00:00:00Z"],
            "test_size": 1,
        },
    }
    scenario = json.loads((ROOT / "examples/synthetic_scenario.json").read_text(encoding="utf-8"))
    simulate = {"method": "simulate", "params": scenario}
    session = LocalToolSession(["research", "simulate"], max_attempts=2)
    for request in (research, simulate):
        response = session.handle_line(json.dumps(request))
        assert response["ok"] and response["result"] == invoke_local_tool(request)
    assert response["result"]["cash"] == "799"
    assert response["result"]["accounting"]["economic_pnl_after_fees"] == "9"


@pytest.mark.parametrize(
    "methods,attempts",
    [
        ([], 1),
        (["nonexistent"], 1),
        (["capabilities", "capabilities"], 1),
        ("capabilities", 1),
        (["capabilities"], 0),
        (["capabilities"], True),
        (["capabilities"], 1001),
    ],
)
def test_session_requires_valid_explicit_host_policy(methods, attempts) -> None:
    with pytest.raises((ValueError, TypeError)):
        LocalToolSession(methods, max_attempts=attempts)


def test_denial_and_malformed_requests_consume_budget_without_dispatch(monkeypatch) -> None:
    session = LocalToolSession(["stream_replay"], max_attempts=5)
    calls = []
    real = tool_session.invoke_local_tool

    def spy(request):
        calls.append(request)
        return real(request)

    monkeypatch.setattr(tool_session, "invoke_local_tool", spy)
    denied = session.handle_line('{"method":"simulate","params":{"secret":"fake-canary"}}')
    assert denied == {"ok": False, "error": {"code": "method_not_allowed"}, "remaining": 4}
    assert session.handle_line('{"method":"submit_order","params":{}}')["error"]["code"] == (
        "method_not_allowed"
    )
    assert (
        session.handle_line('{"method":"stream_replay","method":"simulate","params":{}}')["error"][
            "code"
        ]
        == "invalid_request"
    )
    assert (
        session.handle_line('{"method":"stream_replay","params":{"x":"\\ud800"}}')["error"]["code"]
        == "invalid_request"
    )
    assert (
        session.handle_line('{"method":"stream_replay","params":{"x":NaN}}')["error"]["code"]
        == "invalid_request"
    )
    exhausted = session.handle_line(json.dumps({"method": "stream_replay", "params": STREAM}))
    assert exhausted == {"ok": False, "error": {"code": "budget_exhausted"}, "remaining": 0}
    assert calls == [] and "fake-canary" not in json.dumps(denied)


def test_session_redacts_errors_and_counts_failed_operation(monkeypatch) -> None:
    session = LocalToolSession(["stream_replay"], max_attempts=2)

    def failure(request):
        raise RuntimeError("fake-secret-from-implementation")

    monkeypatch.setattr(tool_session, "invoke_local_tool", failure)
    result = session.handle_line('{"method":"stream_replay","params":{}}')
    assert result == {"ok": False, "error": {"code": "operation_failed"}, "remaining": 1}
    assert "fake-secret" not in json.dumps(result)


def test_session_classifies_result_serialization_failures_separately(monkeypatch) -> None:
    session = LocalToolSession(["stream_replay"], max_attempts=6)
    real_dispatch = tool_session.invoke_local_tool
    cyclic = []
    cyclic.append(cyclic)
    injected = iter((object(), float("nan"), float("inf"), cyclic))

    def producer(request):
        if request["params"].get("produce_bad_result"):
            return {"canary": "not-for-error-output", "value": next(injected)}
        return real_dispatch(request)

    monkeypatch.setattr(tool_session, "invoke_local_tool", producer)
    request = json.dumps({"method": "stream_replay", "params": {"produce_bad_result": True}})
    for remaining in (5, 4, 3, 2):
        response = session.handle_line(request)
        assert response == {
            "ok": False,
            "error": {"code": "operation_failed"},
            "remaining": remaining,
        }
        assert "not-for-error-output" not in json.dumps(response)
    invalid = session.handle_line('{"method":"stream_replay","params":{}}')
    assert invalid == {
        "ok": False,
        "error": {"code": "invalid_or_unsupported_request"},
        "remaining": 1,
    }
    valid = session.handle_line(json.dumps({"method": "stream_replay", "params": STREAM}))
    assert valid == {
        "ok": True,
        "result": real_dispatch({"method": "stream_replay", "params": STREAM}),
        "remaining": 0,
    }


def test_session_jsonl_continues_after_result_serialization_failure(monkeypatch) -> None:
    session = LocalToolSession(["stream_replay"], max_attempts=2)
    real_dispatch = tool_session.invoke_local_tool

    def producer(request):
        if request["params"].get("produce_bad_result"):
            return {"canary": "not-for-error-output", "bad": object()}
        return real_dispatch(request)

    monkeypatch.setattr(tool_session, "invoke_local_tool", producer)
    requests = [
        {"method": "stream_replay", "params": {"produce_bad_result": True}},
        {"method": "stream_replay", "params": STREAM},
    ]
    source = io.BytesIO("".join(json.dumps(item) + "\n" for item in requests).encode())
    output = io.StringIO()
    assert tool_session.run_tool_session(session, source, output) == 0
    first, second = map(json.loads, output.getvalue().splitlines())
    assert first == {"ok": False, "error": {"code": "operation_failed"}, "remaining": 1}
    assert second == {"ok": True, "result": real_dispatch(requests[1]), "remaining": 0}
    assert "not-for-error-output" not in output.getvalue()
    assert not source.closed and not output.closed


def test_cli_ascii_output_adapter_handles_short_writes_without_closing_stream() -> None:
    class ShortBinary(io.BytesIO):
        def write(self, value: bytes) -> int:
            return super().write(value[:3])

    binary = ShortBinary()
    output = tool_session._AsciiJsonlWriter(binary)
    source = io.BytesIO(CAPABILITIES.encode("ascii") + b"\n")
    session = LocalToolSession(["capabilities"], max_attempts=1)
    assert tool_session.run_tool_session(session, source, output) == 0
    assert json.loads(binary.getvalue().decode("utf-8"))["ok"] is True
    assert not binary.closed and not source.closed


@pytest.mark.parametrize("count", [None, 0, -1, True, 10**9])
def test_cli_ascii_output_adapter_refuses_invalid_write_count(count: object) -> None:
    class InvalidBinary(io.BytesIO):
        def write(self, value: bytes) -> int:
            return count

    binary = InvalidBinary()
    session = LocalToolSession(["capabilities"], max_attempts=1)
    with pytest.raises(OSError, match="invalid write count"):
        tool_session.run_tool_session(
            session,
            io.BytesIO(CAPABILITIES.encode() + b"\n"),
            tool_session._AsciiJsonlWriter(binary),
        )
    assert not binary.closed and session.remaining == 0


def test_cli_ascii_output_adapter_propagates_flush_failure() -> None:
    class BrokenFlush(io.BytesIO):
        def flush(self) -> None:
            raise OSError("synthetic binary flush failure")

    binary = BrokenFlush()
    session = LocalToolSession(["capabilities"], max_attempts=1)
    with pytest.raises(OSError, match="synthetic binary flush failure"):
        tool_session.run_tool_session(
            session,
            io.BytesIO(CAPABILITIES.encode() + b"\n"),
            tool_session._AsciiJsonlWriter(binary),
        )
    assert not binary.closed and session.remaining == 0


def test_request_and_result_bounds_return_fixed_errors(monkeypatch) -> None:
    session = LocalToolSession(
        ["stream_replay"], max_attempts=3, max_request_chars=128, max_response_chars=128
    )
    calls = []

    def result(request):
        calls.append(request)
        return {"data": "x" * 200}

    monkeypatch.setattr(tool_session, "invoke_local_tool", result)
    assert session.handle_line("x" * 129) == {
        "ok": False,
        "error": {"code": "request_too_large"},
        "remaining": 2,
    }
    response = session.handle_line('{"method":"stream_replay","params":{}}')
    assert response == {"ok": False, "error": {"code": "response_too_large"}, "remaining": 1}
    assert len(calls) == 1
    assert len(json.dumps(response, ensure_ascii=True, separators=(",", ":"))) <= 128


def test_request_limit_is_in_characters_and_accepts_exact_boundary() -> None:
    session = LocalToolSession(["stream_replay"], max_attempts=2, max_request_chars=128)
    raw = '{"method":"stream_replay","params":{"value":"đ"}}'
    exact = raw + " " * (128 - len(raw))
    assert len(exact) == 128 and len(exact.encode("utf-8")) == 129
    assert session.handle_line(exact)["error"]["code"] == "invalid_or_unsupported_request"
    assert session.handle_line(exact + " ")["error"]["code"] == "request_too_large"


def test_budget_is_atomic_across_concurrent_callers(monkeypatch) -> None:
    session = LocalToolSession(["stream_replay"], max_attempts=5)
    calls = []
    guard = Lock()

    def operation(request):
        with guard:
            calls.append(request)
        return {"status": "executed"}

    monkeypatch.setattr(tool_session, "invoke_local_tool", operation)
    with ThreadPoolExecutor(max_workers=12) as pool:
        requests = ['{"method":"stream_replay","params":{}}'] * 20
        results = list(pool.map(session.handle_line, requests))
    successes = [r for r in results if r["ok"]]
    denied = [r for r in results if not r["ok"]]
    assert len(calls) == len(successes) == 5
    assert len(denied) == 15 and all(r["error"]["code"] == "budget_exhausted" for r in denied)
    assert sorted(r["remaining"] for r in successes) == [0, 1, 2, 3, 4]
    assert session.remaining == 0


def run_cli(tmp_path: Path, data: str, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, "-m", "vietquant", "tool-session", *args],
        cwd=tmp_path,
        env=env,
        input=data,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def test_real_cli_session_executes_then_stops_at_budget(tmp_path: Path) -> None:
    request = {"method": "stream_replay", "params": STREAM}
    requests = [CAPABILITIES, json.dumps(request), CAPABILITIES]
    result = run_cli(
        tmp_path,
        "\n".join(requests) + "\n",
        "--allow",
        "capabilities",
        "--allow",
        "stream_replay",
        "--max-attempts",
        "2",
    )
    assert result.returncode == 0 and not result.stderr
    responses = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(responses) == 2 and responses[0]["result"]["methods"] == [
        "capabilities",
        "stream_replay",
    ]
    assert responses[1]["result"] == invoke_local_tool(request)
    assert [response["remaining"] for response in responses] == [1, 0]


def test_cli_oversized_frame_closes_without_resynchronizing(tmp_path: Path) -> None:
    data = "x" * 129 + "\n" + CAPABILITIES + "\n"
    result = run_cli(
        tmp_path,
        data,
        "--allow",
        "capabilities",
        "--max-attempts",
        "3",
        "--max-request-chars",
        "128",
    )
    assert result.returncode == 2 and not result.stderr
    assert [json.loads(line) for line in result.stdout.splitlines()] == [
        {"ok": False, "error": {"code": "request_too_large"}, "remaining": 2}
    ]


def test_cli_refuses_unknown_or_missing_host_policy(tmp_path: Path) -> None:
    for args in [(), ("--allow", "submit_order", "--max-attempts", "1")]:
        result = run_cli(tmp_path, CAPABILITIES + "\n", *args)
        assert result.returncode == 2 and not result.stdout


def test_cli_accepts_multiple_lines_with_separate_responses(tmp_path: Path) -> None:
    lines = [CAPABILITIES, "{invalid json", CAPABILITIES]
    result = run_cli(
        tmp_path,
        "\n".join(lines) + "\n",
        "--allow",
        "capabilities",
        "--max-attempts",
        "3",
    )
    assert result.returncode == 0 and result.stderr == ""
    first, invalid, last = map(json.loads, result.stdout.splitlines())
    assert first["ok"] and first["remaining"] == 2
    assert invalid == {"ok": False, "error": {"code": "invalid_request"}, "remaining": 1}
    assert last["ok"] and last["remaining"] == 0


def test_cli_invalid_utf8_returns_safe_error_and_stops(tmp_path: Path) -> None:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8:strict"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "tool-session",
            "--allow",
            "capabilities",
            "--max-attempts",
            "2",
        ],
        cwd=tmp_path,
        env=env,
        input=b"\xff\n",
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 2 and not result.stderr
    assert json.loads(result.stdout) == {
        "ok": False,
        "error": {"code": "invalid_request"},
        "remaining": 1,
    }


def _run_bytes_cli(
    tmp_path: Path, data: bytes, *, encoding: str = "utf-8:strict", method: str = "capabilities"
) -> subprocess.CompletedProcess[bytes]:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = encoding
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant",
            "tool-session",
            "--allow",
            method,
            "--max-attempts",
            "3",
            "--max-request-chars",
            "1024",
        ],
        cwd=tmp_path,
        env=env,
        input=data,
        capture_output=True,
        timeout=15,
        check=False,
    )


def test_cli_preserves_valid_frame_before_invalid_utf8(tmp_path: Path) -> None:
    good = CAPABILITIES.encode() + b"\n"
    result = _run_bytes_cli(tmp_path, good + b"\xff\n" + good)
    assert result.returncode == 2 and not result.stderr
    first, invalid = [json.loads(line) for line in result.stdout.splitlines()]
    assert first["ok"] and first["remaining"] == 2
    assert invalid == {"ok": False, "error": {"code": "invalid_request"}, "remaining": 1}


@pytest.mark.parametrize("encoding", ["utf-8:strict", "ascii:strict", "latin-1:strict"])
def test_cli_decodes_utf8_independent_of_host_stdio_encoding(tmp_path: Path, encoding: str) -> None:
    stream = {**STREAM, "source": "đ😀"}
    request = json.dumps({"method": "stream_replay", "params": stream}, ensure_ascii=False)
    result = _run_bytes_cli(
        tmp_path, request.encode("utf-8") + b"\n", encoding=encoding, method="stream_replay"
    )
    assert result.returncode == 0 and not result.stderr
    response = json.loads(result.stdout)
    assert response["ok"] and response["result"]["source"] == "đ😀"


@pytest.mark.parametrize(
    "encoding", ["utf-8:strict", "ascii:strict", "latin-1:strict", "utf-16:strict", "utf-32:strict"]
)
def test_cli_response_jsonl_is_utf8_independent_of_stdio_encoding(
    tmp_path: Path, encoding: str
) -> None:
    stream = {**STREAM, "source": "đ😀"}
    success = json.dumps({"method": "stream_replay", "params": stream}, ensure_ascii=False)
    requests = success.encode("utf-8") + b"\n" + b"{bad}\n" + success.encode("utf-8") + b"\n"
    result = _run_bytes_cli(tmp_path, requests, encoding=encoding, method="stream_replay")
    assert result.returncode == 0 and not result.stderr
    text = result.stdout.decode("utf-8")
    first, bad, last = map(json.loads, text.splitlines())
    assert first["ok"] and first["result"]["source"] == "đ😀" and first["remaining"] == 2
    assert bad == {"ok": False, "error": {"code": "invalid_request"}, "remaining": 1}
    assert last["ok"] and last["result"] == first["result"] and last["remaining"] == 0


def test_cli_rejects_non_utf8_even_when_stdio_accepts_latin1(tmp_path: Path) -> None:
    request = json.dumps(
        {"method": "stream_replay", "params": {**STREAM, "source": "é"}}, ensure_ascii=False
    ).encode("latin-1")
    result = _run_bytes_cli(
        tmp_path, request + b"\n", encoding="latin-1:strict", method="stream_replay"
    )
    assert result.returncode == 2 and not result.stderr
    assert json.loads(result.stdout) == {
        "ok": False,
        "error": {"code": "invalid_request"},
        "remaining": 2,
    }


@pytest.mark.parametrize("terminator", [b"\n", b"\r\n", b""])
def test_cli_exact_character_limit_with_multibyte_frames(tmp_path: Path, terminator: bytes) -> None:
    prefix = '{"method":"capabilities","params":{"x":"'
    suffix = '"}}'
    exact = prefix + "😀" * (1024 - len(prefix) - len(suffix)) + suffix
    assert len(exact) == 1024 and len(exact.encode("utf-8")) > 1024
    result = _run_bytes_cli(tmp_path, exact.encode("utf-8") + terminator)
    assert result.returncode == 0 and not result.stderr
    assert json.loads(result.stdout) == {
        "ok": False,
        "error": {"code": "invalid_or_unsupported_request"},
        "remaining": 2,
    }
    over = _run_bytes_cli(tmp_path, (exact + " ").encode("utf-8") + terminator)
    assert over.returncode == 2 and not over.stderr
    assert json.loads(over.stdout) == {
        "ok": False,
        "error": {"code": "request_too_large"},
        "remaining": 2,
    }


def test_library_jsonl_runner_preserves_caller_owned_streams() -> None:
    source = io.BytesIO(CAPABILITIES.encode() + b"\n\xff\n" + CAPABILITIES.encode() + b"\n")
    output = io.StringIO()
    session = LocalToolSession(["capabilities"], max_attempts=3)
    assert tool_session.run_tool_session(session, source, output) == 2
    assert not source.closed and not output.closed
    first, invalid = [json.loads(line) for line in output.getvalue().splitlines()]
    assert first["ok"] and first["remaining"] == 2
    assert invalid == {"ok": False, "error": {"code": "invalid_request"}, "remaining": 1}


def test_library_jsonl_runner_preserves_streams_on_output_failure() -> None:
    class BrokenOutput(io.StringIO):
        def write(self, value: str) -> int:
            raise OSError("synthetic output failure")

    source = io.BytesIO(CAPABILITIES.encode() + b"\n")
    output = BrokenOutput()
    session = LocalToolSession(["capabilities"], max_attempts=1)
    with pytest.raises(OSError, match="synthetic output failure"):
        tool_session.run_tool_session(session, source, output)
    assert not source.closed and not output.closed and session.remaining == 0


def test_nonblocking_pipe_never_dispatches_unterminated_prefix(tmp_path: Path) -> None:
    if not hasattr(os, "set_blocking"):
        pytest.skip("nonblocking pipe control is unavailable")
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    os.write(write_fd, CAPABILITIES.encode())
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "vietquant",
            "tool-session",
            "--allow",
            "capabilities",
            "--max-attempts",
            "2",
            "--max-request-chars",
            "128",
        ],
        cwd=tmp_path,
        stdin=read_fd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    os.close(read_fd)
    try:
        stdout, stderr = process.communicate(timeout=10)
    finally:
        os.close(write_fd)
        if process.poll() is None:
            process.kill()
            process.communicate()
    assert process.returncode == 2 and not stdout
    assert stderr == b"vietquant: error: tool-session input would block\n"


def test_blocking_pipe_waits_for_frame_and_responds_while_open(tmp_path: Path) -> None:
    import select

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "vietquant",
            "tool-session",
            "--allow",
            "capabilities",
            "--max-attempts",
            "2",
        ],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        process.stdin.write(CAPABILITIES.encode())
        process.stdin.flush()
        assert not select.select([process.stdout], [], [], 0.2)[0]
        process.stdin.write(b"\r\n")
        process.stdin.flush()
        assert select.select([process.stdout], [], [], 5)[0]
        first = json.loads(process.stdout.readline())
        assert first["ok"] is True and first["remaining"] == 1
        process.stdin.write(b"\xff\n")
        process.stdin.flush()
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 2 and not stderr
        assert json.loads(stdout) == {
            "ok": False,
            "error": {"code": "invalid_request"},
            "remaining": 0,
        }
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


def test_would_block_is_not_eof_and_does_not_consume_attempt() -> None:
    class WouldBlockReader(io.RawIOBase):
        def __init__(self) -> None:
            self.sent = False

        def readable(self) -> bool:
            return True

        def readinto(self, buffer) -> int | None:
            if self.sent:
                return None
            self.sent = True
            data = CAPABILITIES.encode()
            buffer[: len(data)] = data
            return len(data)

    source = WouldBlockReader()
    output = io.StringIO()
    session = LocalToolSession(["capabilities"], max_attempts=2)
    with pytest.raises(BlockingIOError):
        tool_session.run_tool_session(session, source, output)
    assert not source.closed and not output.closed
    assert output.getvalue() == "" and session.remaining == 2


def test_would_block_after_a_complete_frame_preserves_the_earlier_response() -> None:
    class WouldBlockAfterGood(io.RawIOBase):
        def __init__(self) -> None:
            self.sent = False

        def readable(self) -> bool:
            return True

        def readinto(self, buffer) -> int | None:
            if self.sent:
                return None
            self.sent = True
            data = (CAPABILITIES + "\n" + CAPABILITIES).encode()
            buffer[: len(data)] = data
            return len(data)

    source = WouldBlockAfterGood()
    output = io.StringIO()
    session = LocalToolSession(["capabilities"], max_attempts=3)
    with pytest.raises(BlockingIOError):
        tool_session.run_tool_session(session, source, output)
    response = json.loads(output.getvalue())
    assert response["ok"] is True and response["remaining"] == 2
    assert session.remaining == 2 and not source.closed and not output.closed


def test_session_handles_short_output_writes_and_rejects_no_progress() -> None:
    class ShortWriter(io.StringIO):
        def write(self, value: str) -> int:
            return super().write(value[:1])

    source = io.BytesIO(CAPABILITIES.encode() + b"\n")
    output = ShortWriter()
    session = LocalToolSession(["capabilities"], max_attempts=1)
    assert tool_session.run_tool_session(session, source, output) == 0
    assert json.loads(output.getvalue())["ok"] is True
    assert output.getvalue().endswith("\n")
    assert not source.closed and not output.closed

    class StalledWriter(io.StringIO):
        def write(self, value: str) -> int:
            return 0

    source = io.BytesIO((CAPABILITIES + "\n" + CAPABILITIES + "\n").encode())
    stalled = StalledWriter()
    session = LocalToolSession(["capabilities"], max_attempts=2)
    with pytest.raises(OSError):
        tool_session.run_tool_session(session, source, stalled)
    assert session.remaining == 1 and not source.closed and not stalled.closed


@pytest.mark.parametrize("count", [None, True, -1, 1_000_000])
def test_session_refuses_invalid_writer_counts(count: object) -> None:
    class InvalidWriter(io.StringIO):
        def write(self, value: str) -> int:
            return count

    source = io.BytesIO((CAPABILITIES + "\n" + CAPABILITIES + "\n").encode())
    output = InvalidWriter()
    session = LocalToolSession(["capabilities"], max_attempts=2)
    with pytest.raises(OSError, match="invalid write count"):
        tool_session.run_tool_session(session, source, output)
    assert session.remaining == 1 and not source.closed and not output.closed


def test_output_error_is_not_masked_by_input_cleanup_error() -> None:
    class BrokenInputFlush(io.BytesIO):
        def flush(self) -> None:
            raise OSError("source cleanup failure")

    class BrokenOutput(io.StringIO):
        def write(self, value: str) -> int:
            raise OSError("output failure")

    source = BrokenInputFlush(CAPABILITIES.encode() + b"\n")
    output = BrokenOutput()
    session = LocalToolSession(["capabilities"], max_attempts=1)
    with pytest.raises(OSError, match="output failure"):
        tool_session.run_tool_session(session, source, output)
    assert not source.closed and not output.closed and session.remaining == 0


CHART = {
    "method": "chart_render",
    "params": {
        "kind": "line",
        "data": {"x": ["2024-01-01", "2024-01-02", "2024-01-03"], "series": {"a": [1, 3, 2]}},
        "width": 400,
        "height": 240,
        "scale": 1,
        "title": "Price (VND)",
    },
}


def test_chart_render_returns_png_svg_and_alt() -> None:
    assert "chart_render" in invoke_local_tool({"method": "capabilities", "params": {}})["methods"]
    result = invoke_local_tool(CHART)
    assert set(result) == {"png_base64", "svg", "alt", "width", "height"}
    png = base64.b64decode(result["png_base64"], validate=True)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert struct.unpack(">II", png[16:24]) == (400, 240)
    assert (result["width"], result["height"]) == (400, 240)
    assert result["svg"].lstrip().startswith(("<svg", "<?xml"))
    assert "Price (VND)" in result["svg"] and "first 1" in result["alt"]
    assert invoke_local_tool(CHART) == result
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "params",
    [
        {"kind": "line"},
        {**CHART["params"], "path": "/etc/passwd"},
        {**CHART["params"], "kind": "pie"},
        {**CHART["params"], "data": {"series": {"a": [0.0] * 10_001}}},
        {**CHART["params"], "scale": 4},
        {**CHART["params"], "scale": True},
        {**CHART["params"], "width": 2000, "height": 1500, "scale": 3},
        {**CHART["params"], "title": 5},
        {**CHART["params"], "theme": "neon"},
    ],
)
def test_chart_render_rejects_bad_params(params: dict) -> None:
    with pytest.raises(ValueError):
        invoke_local_tool({"method": "chart_render", "params": params})


def test_chart_render_through_session_and_cli() -> None:
    session = LocalToolSession(["chart_render"], max_attempts=2)
    reply = session.handle_line(json.dumps(CHART))
    assert reply["ok"] and reply["result"] == invoke_local_tool(CHART)
    run = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps(CHART),
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout) == {"ok": True, "result": reply["result"]}
    bad = subprocess.run(
        [sys.executable, "-m", "vietquant", "tool"],
        input=json.dumps({**CHART, "params": {**CHART["params"], "kind": "pie"}}),
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert bad.returncode == 2
    assert json.loads(bad.stdout) == {
        "ok": False,
        "error": {"code": "invalid_or_unsupported_request"},
    }
