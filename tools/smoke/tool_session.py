"""Installed tool-session wire protocol, framing and failure classification."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import vietquant.localtool.session as session_module

if not Path(session_module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("tool session did not come from installed wheel")
stream = {
    "source": "fixture",
    "events": [
        {
            "type": "snapshot",
            "sequence": 1,
            "event_at": "2025-01-01T00:00:00Z",
            "received_at": "2025-01-01T00:00:00Z",
            "value": "5",
        }
    ],
}
requests = [
    {"method": "capabilities", "params": {}},
    {"method": "submit_order", "params": {}},
    {"method": "stream_replay", "params": stream},
]
wire = "".join(json.dumps(request) + "\n" for request in requests)
args = [
    "tool-session",
    "--allow",
    "capabilities",
    "--allow",
    "stream_replay",
    "--max-attempts",
    "3",
]
for command in (
    [str(Path(sys.executable).with_name("vietquant")), *args],
    [sys.executable, "-I", "-m", "vietquant", *args],
):
    run = subprocess.run(command, input=wire, text=True, capture_output=True, check=True)
    responses = [json.loads(line) for line in run.stdout.splitlines()]
    if (
        run.stderr
        or len(responses) != 3
        or responses[0]["result"]["methods"] != ["capabilities", "stream_replay"]
        or responses[1]["error"]["code"] != "method_not_allowed"
        or responses[2]["result"]["events"][0]["value"] != "5"
        or [item["remaining"] for item in responses] != [2, 1, 0]
    ):
        raise SystemExit("wheel tool-session execution or refusal failed")
    raw = json.dumps(requests[0]).encode("utf-8") + b"\n\xff\n"
    bad = subprocess.run(command, input=raw, capture_output=True)
    frames = [json.loads(line) for line in bad.stdout.splitlines()]
    if (
        bad.returncode != 2
        or bad.stderr
        or len(frames) != 2
        or not frames[0]["ok"]
        or frames[0]["remaining"] != 2
        or frames[1] != {"ok": False, "error": {"code": "invalid_request"}, "remaining": 1}
    ):
        raise SystemExit("wheel tool-session malformed UTF-8 framing failed")
    if hasattr(os, "set_blocking"):
        read_fd, write_fd = os.pipe()
        os.set_blocking(read_fd, False)
        os.write(write_fd, json.dumps(requests[0]).encode("utf-8"))
        child = subprocess.Popen(
            command, stdin=read_fd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        os.close(read_fd)
        try:
            premature, error = child.communicate(timeout=10)
        finally:
            os.close(write_fd)
            if child.poll() is None:
                child.kill()
                child.communicate()
        if (
            child.returncode != 2
            or premature
            or error != b"vietquant: error: tool-session input would block\n"
        ):
            raise SystemExit("wheel tool-session dispatched an incomplete nonblocking frame")
    utf16_env = dict(os.environ, PYTHONIOENCODING="utf-16:strict")
    utf16_wire = json.dumps(requests[0]).encode("utf-8") + b"\n"
    utf16_stdio = subprocess.run(command, input=utf16_wire, capture_output=True, env=utf16_env)
    try:
        stable = json.loads(utf16_stdio.stdout.decode("utf-8"))
    except (ValueError, UnicodeError):
        raise SystemExit("wheel tool-session stdout is not UTF-8 JSONL") from None
    if utf16_stdio.returncode != 0 or utf16_stdio.stderr or not stable["ok"]:
        raise SystemExit("wheel tool-session stdout is not UTF-8 JSONL")


class ShortWriter(io.StringIO):
    def write(self, value):
        return super().write(value[:1])


source = io.BytesIO(json.dumps(requests[0]).encode("utf-8") + b"\n")
output = ShortWriter()
session = session_module.LocalToolSession(["capabilities"], max_attempts=1)
if (
    session_module.run_tool_session(session, source, output) != 0
    or not json.loads(output.getvalue())["ok"]
    or source.closed
    or output.closed
):
    raise SystemExit("wheel tool-session short-write handling failed")
session = session_module.LocalToolSession(["stream_replay"], max_attempts=2)
dispatch = session_module.invoke_local_tool


def injected_dispatch(request):
    if request["params"].get("inject_bad_result"):
        return {"canary": "not-for-output", "value": float("nan")}
    return dispatch(request)


session_module.invoke_local_tool = injected_dispatch
try:
    failed = session.handle_line(
        json.dumps({"method": "stream_replay", "params": {"inject_bad_result": True}})
    )
    good = session.handle_line(json.dumps(requests[2]))
finally:
    session_module.invoke_local_tool = dispatch
if (
    failed != {"ok": False, "error": {"code": "operation_failed"}, "remaining": 1}
    or not good["ok"]
    or good["remaining"] != 0
    or "not-for-output" in json.dumps(failed)
):
    raise SystemExit("wheel tool-session result serialization failure classification failed")
print("Wheel tool-session: OK")
