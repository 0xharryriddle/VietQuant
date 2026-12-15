"""Host-configured local tool sessions; not an authorization or sandbox boundary."""

from __future__ import annotations

import json
from io import RawIOBase, TextIOWrapper
from threading import Lock
from typing import Any, BinaryIO, TextIO

from vietquant.core.jsonio import _load_strict_json
from vietquant.localtool.dispatch import invoke_local_tool
from vietquant.research.decision import _UnsupportedResearchOptions

_MAX_CHARS = 16 * 1024 * 1024


class _InputWouldBlock(BlockingIOError):
    """Input was temporarily unavailable, not at EOF."""


class _WouldBlockCheckedSource(RawIOBase):
    """Expose caller-owned binary input without translating would-block to EOF."""

    def __init__(self, source: BinaryIO) -> None:
        super().__init__()
        self._source = source

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        read = getattr(self._source, "readinto1", None) or self._source.readinto
        try:
            count = read(buffer)
        except BlockingIOError as exc:
            raise _InputWouldBlock("tool-session input would block") from exc
        if count is None:
            raise _InputWouldBlock("tool-session input would block")
        if type(count) is not int or not 0 <= count <= len(buffer):
            raise OSError("tool-session source returned an invalid read count")
        return count


class _AsciiJsonlWriter:
    """Write ASCII JSONL to caller-owned bytes without depending on text encoding."""

    def __init__(self, output: BinaryIO) -> None:
        self._output = output

    def write(self, value: str) -> int:
        return self._output.write(value.encode("ascii"))

    def flush(self) -> None:
        self._output.flush()


def _write_response(output: TextIO, response: dict[str, Any]) -> None:
    line = json.dumps(response, ensure_ascii=True, separators=(",", ":")) + "\n"
    position = 0
    while position < len(line):
        written = output.write(line[position:])
        if type(written) is not int or not 0 < written <= len(line) - position:
            raise OSError("tool-session output returned an invalid write count")
        position += written
    output.flush()


def _response(ok: bool, remaining: int, *, value: Any) -> dict[str, Any]:
    if ok:
        return {"ok": True, "result": value, "remaining": remaining}
    return {"ok": False, "error": {"code": value}, "remaining": remaining}


class LocalToolSession:
    """Serialize a bounded number of JSON calls through an explicit host allowlist.

    The caller controls this object and can bypass it via other public APIs; it
    does not authenticate, sandbox, enforce data rights, or preempt operations.
    """

    def __init__(
        self,
        allowed_methods: list[str] | tuple[str, ...],
        *,
        max_attempts: int,
        max_request_chars: int = _MAX_CHARS,
        max_response_chars: int = _MAX_CHARS,
    ) -> None:
        supported = invoke_local_tool({"method": "capabilities", "params": {}})["methods"]
        if not isinstance(allowed_methods, (list, tuple)) or not allowed_methods:
            raise ValueError("allowed methods must be a nonempty list or tuple")
        if len(allowed_methods) > len(supported) or any(
            not isinstance(method, str) or method not in supported for method in allowed_methods
        ):
            raise ValueError("allowed methods must name existing local tools")
        if len(set(allowed_methods)) != len(allowed_methods):
            raise ValueError("allowed methods must be unique")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 1000:
            raise ValueError("max_attempts must be an integer between 1 and 1000")
        for bound in (max_request_chars, max_response_chars):
            if type(bound) is not int or not 128 <= bound <= _MAX_CHARS:
                raise ValueError("character limits must be integers between 128 and 16777216")
        self._allowed = frozenset(allowed_methods)
        self._remaining = max_attempts
        self._max_request_chars = max_request_chars
        self._max_response_chars = max_response_chars
        self._lock = Lock()

    @property
    def remaining(self) -> int:
        with self._lock:
            return self._remaining

    @property
    def max_request_chars(self) -> int:
        return self._max_request_chars

    def handle_line(self, line: str) -> dict[str, Any]:
        """Consume an attempt, dispatch if admitted and return a bounded response."""
        with self._lock:
            if self._remaining == 0:
                return _response(False, 0, value="budget_exhausted")
            self._remaining -= 1
            remaining = self._remaining
            if not isinstance(line, str):
                return _response(False, remaining, value="invalid_request")
            if len(line) > self._max_request_chars:
                return _response(False, remaining, value="request_too_large")
            try:
                request = _load_strict_json(line)
                if (
                    not isinstance(request, dict)
                    or set(request) != {"method", "params"}
                    or not isinstance(request["method"], str)
                    or not isinstance(request["params"], dict)
                ):
                    return _response(False, remaining, value="invalid_request")
            except (ValueError, TypeError, RecursionError, UnicodeError):
                return _response(False, remaining, value="invalid_request")
            method = request["method"]
            if method not in self._allowed:
                return _response(False, remaining, value="method_not_allowed")
            try:
                result = invoke_local_tool(request)
                if method == "capabilities":
                    result["methods"] = [
                        item for item in result["methods"] if item in self._allowed
                    ]
            except _UnsupportedResearchOptions:
                return _response(False, remaining, value="unsupported_research_options")
            except (ValueError, TypeError, RecursionError, UnicodeError):
                return _response(False, remaining, value="invalid_or_unsupported_request")
            except Exception:
                return _response(False, remaining, value="operation_failed")
            response = _response(True, remaining, value=result)
            try:
                encoded = json.dumps(
                    response, ensure_ascii=True, allow_nan=False, separators=(",", ":")
                )
            except Exception:
                return _response(False, remaining, value="operation_failed")
            if len(encoded) > self._max_response_chars:
                return _response(False, remaining, value="response_too_large")
            return response


def run_tool_session(session: LocalToolSession, source: BinaryIO, output: TextIO) -> int:
    """Read UTF-8 JSON lines without closing caller-owned streams.

    Surrogate escape keeps malformed bytes in their own frame even if the text
    decoder reads ahead. Those bytes are rejected before any later dispatch.
    A would-block read raises BlockingIOError rather than dispatching a prefix;
    a failed input stream must not be resumed. Output errors do not undo calls.
    """
    text = TextIOWrapper(
        _WouldBlockCheckedSource(source), encoding="utf-8", errors="surrogateescape", newline="\n"
    )
    try:
        while session.remaining:
            line = text.readline(session.max_request_chars + 2)
            if not line:
                return 0
            if line.endswith("\n"):
                line = line[:-1]
                if line.endswith("\r"):
                    line = line[:-1]
            response = session.handle_line(line)
            _write_response(output, response)
            if len(line) > session.max_request_chars or any(
                "\udc80" <= char <= "\udcff" for char in line
            ):
                return 2
        return 0
    finally:
        text.detach()
