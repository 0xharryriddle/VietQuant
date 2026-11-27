"""MCP over stdio: JSON-RPC 2.0, one JSON message per line, stdlib only.

Implements ``initialize``, ``notifications/initialized``, ``ping``, ``tools/list`` and
``tools/call``.  stdout carries protocol messages only; diagnostics go to stderr, and while
serving ``sys.stdout`` is pointed at stderr so a stray ``print`` cannot corrupt the stream.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, BinaryIO

from vietquant.mcp.schema import validate
from vietquant.mcp.tools import ResearchSession, Tool, ToolError, sanitize

LATEST_PROTOCOL = "2025-06-18"
SUPPORTED_PROTOCOLS = (LATEST_PROTOCOL, "2025-03-26", "2024-11-05")
MAX_LINE_BYTES = 1 << 20

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = (
    -32700,
    -32600,
    -32601,
    -32602,
    -32603,
)

INSTRUCTIONS = (
    "VietQuant research harness. Every backtest, search evaluation, factor candidate and "
    "portfolio allocation is counted as a trial in one study; results carry evidence (config "
    "hash, data fingerprint, trial ids). Tools that run many trials (optimize, walk_forward, "
    "factor_eval, factor_mine) reserve their trials from the budget first and refuse when they "
    "do not fit. Judge findings with study_report, not with the best single backtest. A sealed "
    "lockbox is hidden from every tool; open it once, with one frozen config."
)


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _log(message: str) -> None:
    print(f"vietquant-mcp: {message}", file=sys.stderr, flush=True)


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


class McpServer:
    """Protocol handler around one :class:`ResearchSession`."""

    def __init__(self, session: ResearchSession) -> None:
        self.session = session
        self.protocol = LATEST_PROTOCOL
        self.initialized = False

    # ------------------------------------------------------------------ dispatch
    def handle_line(self, raw: bytes) -> dict[str, Any] | None:
        """One input line to at most one response object."""
        try:
            message = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            return _error(None, PARSE_ERROR, "parse error: not valid JSON")
        if not isinstance(message, dict):
            return _error(None, INVALID_REQUEST, "invalid request: expected one JSON object")
        has_id = "id" in message
        request_id = message.get("id")
        if has_id and (isinstance(request_id, bool) or not isinstance(request_id, str | int)):
            return _error(None, INVALID_REQUEST, "invalid request: id must be a string or integer")
        method = message.get("method")
        if method is None and ("result" in message or "error" in message):
            return None  # a response to a server request; this server sends none
        if message.get("jsonrpc") != "2.0" or not isinstance(method, str):
            return _error(request_id if has_id else None, INVALID_REQUEST, "invalid request")
        params = message.get("params", {})
        if not isinstance(params, dict):
            if not has_id:
                return None
            return _error(request_id, INVALID_PARAMS, "params must be an object")
        try:
            result = self._dispatch(method, params, notification=not has_id)
        except _RpcError as exc:
            return _error(request_id, exc.code, exc.message) if has_id else None
        except Exception as exc:
            _log(traceback.format_exc())
            if not has_id:
                return None
            return _error(request_id, INTERNAL_ERROR, f"internal error: {type(exc).__name__}")
        if not has_id:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _dispatch(self, method: str, params: dict[str, Any], *, notification: bool) -> Any:
        if notification:
            if method == "notifications/initialized":
                self.initialized = True
            return None
        if method == "initialize":
            return self._initialize(params)
        if method == "ping":
            return {}
        if method == "tools/list":
            return self._tools_list()
        if method == "tools/call":
            return self._tools_call(params)
        raise _RpcError(METHOD_NOT_FOUND, f"method not found: {method}")

    # ------------------------------------------------------------------ methods
    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        if not isinstance(requested, str):
            raise _RpcError(INVALID_PARAMS, "initialize needs a string protocolVersion")
        if not isinstance(params.get("capabilities", {}), dict) or not isinstance(
            params.get("clientInfo", {}), dict
        ):
            raise _RpcError(INVALID_PARAMS, "capabilities and clientInfo must be objects")
        self.protocol = requested if requested in SUPPORTED_PROTOCOLS else LATEST_PROTOCOL
        try:
            server_version = version("vietquant")
        except PackageNotFoundError:
            server_version = "unknown"
        info: dict[str, Any] = {"name": "vietquant", "version": server_version}
        if self.protocol == LATEST_PROTOCOL:
            info["title"] = "VietQuant research harness"
        return {
            "protocolVersion": self.protocol,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": info,
            "instructions": INSTRUCTIONS,
        }

    def _describe(self, tool: Tool) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
            "inputSchema": tool.input_schema,
        }
        if self.protocol == LATEST_PROTOCOL:
            entry["title"] = tool.title
            if tool.output_schema is not None:
                entry["outputSchema"] = tool.output_schema
        return entry

    def _tools_list(self) -> dict[str, Any]:
        return {"tools": [self._describe(t) for t in self.session.tools.values()]}

    def _tools_call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        if not isinstance(name, str):
            raise _RpcError(INVALID_PARAMS, "tools/call needs a string name")
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            raise _RpcError(INVALID_PARAMS, "arguments must be an object")
        tool = self.session.tools.get(name)
        if tool is None:
            raise _RpcError(INVALID_PARAMS, f"unknown tool: {name}")
        problem = validate(arguments, tool.input_schema)
        if problem:
            return self._failure(f"invalid arguments: {problem}")
        try:
            payload = tool.handler(arguments)
        except ToolError as exc:
            return self._failure(str(exc))
        except Exception as exc:
            _log(traceback.format_exc())
            return self._failure(f"internal error in {name}: {type(exc).__name__}: {exc}")
        payload = sanitize(payload)
        content = [{"type": "text", "text": json.dumps(payload, separators=(",", ":"))}]
        result: dict[str, Any] = {"content": content, "isError": False}
        if self.protocol == LATEST_PROTOCOL and tool.output_schema is not None:
            result["structuredContent"] = payload
        return result

    @staticmethod
    def _failure(message: str) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": message}], "isError": True}

    # ------------------------------------------------------------------ loop
    def serve(self, stdin: BinaryIO, stdout: BinaryIO) -> None:
        """Read lines until EOF; each response is one line, flushed immediately."""

        def send(message: dict[str, Any]) -> None:
            line = json.dumps(message, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
            stdout.write(line.encode("ascii") + b"\n")
            stdout.flush()

        while True:
            line = stdin.readline(MAX_LINE_BYTES + 1)
            if not line:
                return
            if len(line) > MAX_LINE_BYTES and not line.endswith(b"\n"):
                while (rest := stdin.readline(MAX_LINE_BYTES)) and not rest.endswith(b"\n"):
                    pass
                send(_error(None, INVALID_REQUEST, f"line exceeds {MAX_LINE_BYTES} bytes"))
                continue
            line = line.strip()
            if not line:
                continue
            response = self.handle_line(line)
            if response is not None:
                send(response)


# ---------------------------------------------------------------------- CLI plumbing


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Options shared by ``vietquant mcp`` and ``python -m vietquant.mcp``."""
    parser.add_argument("--study", required=True, help="study name; every backtest is a trial")
    parser.add_argument("--db", type=Path, help="study database path (default: experiment store)")
    parser.add_argument("--hypothesis", default="", help="hypothesis stored with a new study")
    parser.add_argument(
        "--root",
        action="append",
        default=[],
        type=Path,
        metavar="DIR",
        help="directory bars CSVs may be loaded from (repeatable; default: file loading off)",
    )
    parser.add_argument("--max-trials", type=int, metavar="N", help="study-wide trial budget")
    parser.add_argument("--seal", metavar="YYYY-MM-DD", help="hide bars from this date (lockbox)")


def run(
    args: argparse.Namespace, stdin: BinaryIO | None = None, stdout: BinaryIO | None = None
) -> int:
    """Open the study, then serve MCP on stdin/stdout until EOF.  Returns an exit status."""
    from vietquant.research.study import Study, StudyError

    if args.max_trials is not None and args.max_trials < 1:
        _log("error: --max-trials must be at least 1")
        return 2
    for root in args.root:
        if not Path(root).is_dir():
            _log(f"error: --root {root} is not a directory")
            return 2
    try:
        study = Study.open(args.study, path=args.db, hypothesis=args.hypothesis)
        if args.seal:
            study.seal(args.seal)
    except (StudyError, ValueError, OSError) as exc:
        _log(f"error: {exc}")
        return 2
    session = ResearchSession(study, roots=args.root, max_trials=args.max_trials)
    server = McpServer(session)
    real_stdout = sys.stdout
    if stdin is None:
        stdin = sys.stdin.buffer
    if stdout is None:
        stdout = sys.stdout.buffer
        sys.stdout = sys.stderr  # stray prints must not corrupt the protocol stream
    _log(f"serving study {study.name!r} ({study.path})")
    try:
        server.serve(stdin, stdout)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        sys.stdout = real_stdout
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vietquant mcp", description=__doc__)
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
