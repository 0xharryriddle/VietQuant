"""MCP over stdio (and Streamable HTTP, see :mod:`vietquant.mcp.http`), stdlib only.

Implements ``initialize``, ``ping``, ``tools/*``, ``resources/*``, ``prompts/*``,
``completion/complete`` and ``logging/setLevel``.  Over stdio, JSON-RPC 2.0 messages are one per
line; stdout carries protocol messages only; diagnostics go to stderr, and while serving
``sys.stdout`` is pointed at stderr so a stray ``print`` cannot corrupt the stream.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import dataclasses
import json
import os
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, BinaryIO

from vietquant.mcp.registry import (
    APP_EXTENSION,
    APP_MIME,
    ResourceNotFound,
    SessionOptions,
    ToolOutput,
)
from vietquant.mcp.schema import validate
from vietquant.mcp.tools import (
    ResearchSession,
    Tool,
    ToolError,
    parse_toolsets,
    sanitize,
    toolset_names,
)

LATEST_PROTOCOL = "2025-11-25"
SUPPORTED_PROTOCOLS = (LATEST_PROTOCOL, "2025-06-18", "2025-03-26", "2024-11-05")
MAX_LINE_BYTES = 1 << 20
PAGE_SIZE = 100
MAX_COMPLETIONS = 100
LOG_LEVELS = (
    "debug",
    "info",
    "notice",
    "warning",
    "error",
    "critical",
    "alert",
    "emergency",
)

PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = (
    -32700,
    -32600,
    -32601,
    -32602,
    -32603,
)
RESOURCE_NOT_FOUND = -32002

INSTRUCTIONS = (
    "VietQuant research harness. Every backtest, search evaluation, factor candidate and "
    "portfolio allocation is a counted trial in one study; results carry evidence (config "
    "hash, data fingerprint, trial ids). Tools that run many trials reserve them from the "
    "budget first and refuse when they do not fit. Judge findings with study_report, not the "
    "best single backtest. A sealed lockbox is hidden from every tool; open it once, with one "
    "frozen config.\n"
    "Read data with resources/list and resources/read (vietquant://study, datasets, runs, "
    "macro; research view only). Start with vietquant://guide. Get charts with the chart "
    "tools: they return image content plus resource links to PNG/SVG under "
    "vietquant://runs/{id}/charts/. Prompts: research_plan, backtest_review, macro_brief, "
    "chart_explain."
)


class _RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data


def _log(message: str) -> None:
    print(f"vietquant-mcp: {message}", file=sys.stderr, flush=True)


def _error(request_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


def _paginate(items: list[Any], cursor: Any) -> tuple[list[Any], str | None]:
    """One page of ``items``; the cursor is an opaque base64 offset."""
    offset = 0
    if cursor is not None:
        try:
            if not isinstance(cursor, str):
                raise ValueError
            offset = int(json.loads(base64.urlsafe_b64decode(cursor.encode("ascii")))["o"])
            if offset < 0:
                raise ValueError
        except (ValueError, KeyError, TypeError, binascii.Error, UnicodeError):
            raise _RpcError(INVALID_PARAMS, "invalid cursor") from None
    page = items[offset : offset + PAGE_SIZE]
    end = offset + PAGE_SIZE
    if end >= len(items):
        return page, None
    token = base64.urlsafe_b64encode(json.dumps({"o": end}).encode()).decode("ascii")
    return page, token


def _strings(arguments: Any) -> dict[str, str]:
    if arguments is None:
        return {}
    if not isinstance(arguments, dict) or not all(isinstance(v, str) for v in arguments.values()):
        raise _RpcError(INVALID_PARAMS, "arguments must be an object of strings")
    return dict(arguments)


class McpServer:
    """Protocol state (version, client capabilities) around one :class:`ResearchSession`.

    Several servers (one per HTTP session) may share one research session.
    """

    def __init__(self, session: ResearchSession) -> None:
        self.session = session
        self.protocol = LATEST_PROTOCOL
        self.initialized = False
        self.client_ui = False
        self.log_level = "warning"

    def _since(self, version_: str) -> bool:
        """True when the negotiated protocol is ``version_`` or newer (ISO dates sort)."""
        return self.protocol >= version_

    # ------------------------------------------------------------------ dispatch
    def handle_line(self, raw: bytes) -> dict[str, Any] | None:
        """One input line to at most one response object."""
        try:
            message = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            return _error(None, PARSE_ERROR, "parse error: not valid JSON")
        return self.handle_message(message)

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """One decoded JSON-RPC message to at most one response object."""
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
            return _error(request_id, exc.code, exc.message, exc.data) if has_id else None
        except ResourceNotFound as exc:
            uri = str(exc.args[0]) if exc.args else ""
            if not has_id:
                return None
            return _error(
                request_id, RESOURCE_NOT_FOUND, f"resource not found: {uri}", {"uri": uri}
            )
        except ToolError as exc:
            return _error(request_id, INVALID_PARAMS, str(exc)) if has_id else None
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
        handlers = {
            "initialize": self._initialize,
            "ping": lambda _p: {},
            "tools/list": self._tools_list,
            "tools/call": self._tools_call,
            "resources/list": self._resources_list,
            "resources/templates/list": self._templates_list,
            "resources/read": self._resources_read,
            "prompts/list": self._prompts_list,
            "prompts/get": self._prompts_get,
            "completion/complete": self._complete,
            "logging/setLevel": self._set_level,
        }
        handler = handlers.get(method)
        if handler is None:
            raise _RpcError(METHOD_NOT_FOUND, f"method not found: {method}")
        return handler(params)

    # ------------------------------------------------------------------ wire shaping
    def _shape(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Drop fields the negotiated protocol does not have (``title``, ``_meta``)."""
        if self._since("2025-06-18"):
            return entry
        return {k: v for k, v in entry.items() if k not in ("title", "_meta")}

    def _blocks(self, blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Content blocks for the negotiated protocol (old ones lack ``resource_link``)."""
        if self._since("2025-06-18"):
            return blocks
        out = []
        for block in blocks:
            if block.get("type") != "resource_link":
                out.append(block)
                continue
            line = f"{block.get('uri', '')} ({block.get('mimeType', 'unknown')})"
            if block.get("description"):
                line += f" \u2013 {block['description']}"
            out.append({"type": "text", "text": line})
        return out

    # ------------------------------------------------------------------ methods
    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        if not isinstance(requested, str):
            raise _RpcError(INVALID_PARAMS, "initialize needs a string protocolVersion")
        capabilities = params.get("capabilities", {})
        if not isinstance(capabilities, dict) or not isinstance(params.get("clientInfo", {}), dict):
            raise _RpcError(INVALID_PARAMS, "capabilities and clientInfo must be objects")
        self.protocol = requested if requested in SUPPORTED_PROTOCOLS else LATEST_PROTOCOL
        extensions = capabilities.get("extensions")
        ui = extensions.get(APP_EXTENSION) if isinstance(extensions, dict) else None
        mimes = ui.get("mimeTypes") if isinstance(ui, dict) else None
        self.client_ui = isinstance(mimes, list) and APP_MIME in mimes
        if self.client_ui and not self.session.options.client_ui:
            self.session.options = dataclasses.replace(self.session.options, client_ui=True)
        try:
            server_version = version("vietquant")
        except PackageNotFoundError:
            server_version = "unknown"
        info: dict[str, Any] = {"name": "vietquant", "version": server_version}
        if self._since("2025-06-18"):
            info["title"] = "VietQuant research harness"
        caps: dict[str, Any] = {
            "tools": {"listChanged": False},
            "resources": {"subscribe": False, "listChanged": False},
            "prompts": {"listChanged": False},
            "logging": {},
        }
        if self._since("2025-03-26"):
            caps["completions"] = {}
        return {
            "protocolVersion": self.protocol,
            "capabilities": caps,
            "serverInfo": info,
            "instructions": INSTRUCTIONS,
        }

    def _describe(self, tool: Tool) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
            "inputSchema": tool.input_schema,
        }
        if self._since("2025-06-18"):
            entry["title"] = tool.title
            if tool.output_schema is not None:
                entry["outputSchema"] = tool.output_schema
            if tool.meta:
                entry["_meta"] = tool.meta
        if tool.annotations and self._since("2025-03-26"):
            entry["annotations"] = tool.annotations
        return entry

    def _tools_list(self, params: dict[str, Any]) -> dict[str, Any]:
        page, cursor = _paginate(list(self.session.tools.values()), params.get("cursor"))
        result: dict[str, Any] = {"tools": [self._describe(t) for t in page]}
        if cursor:
            result["nextCursor"] = cursor
        return result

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
            output = tool.handler(arguments)
        except ToolError as exc:
            return self._failure(str(exc))
        except Exception as exc:
            _log(traceback.format_exc())
            return self._failure(f"internal error in {name}: {type(exc).__name__}: {exc}")
        if not isinstance(output, ToolOutput):
            output = ToolOutput(output)
        payload = sanitize(output.payload)
        text = output.text
        if text is None:
            text = json.dumps(payload, separators=(",", ":"))
        content = self._blocks([{"type": "text", "text": text}, *output.content])
        result: dict[str, Any] = {"content": content, "isError": False}
        structured = tool.output_schema is not None or bool((tool.meta or {}).get("ui"))
        if structured and self._since("2025-06-18"):
            result["structuredContent"] = payload
        if output.meta and self._since("2025-06-18"):
            result["_meta"] = output.meta
        return result

    @staticmethod
    def _failure(message: str) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": message}], "isError": True}

    # ------------------------------------------------------------------ resources
    def _resources_list(self, params: dict[str, Any]) -> dict[str, Any]:
        page, cursor = _paginate(self.session.registry.list_resources(), params.get("cursor"))
        result: dict[str, Any] = {"resources": [self._shape(r.to_wire()) for r in page]}
        if cursor:
            result["nextCursor"] = cursor
        return result

    def _templates_list(self, params: dict[str, Any]) -> dict[str, Any]:
        page, cursor = _paginate(list(self.session.registry.templates), params.get("cursor"))
        result: dict[str, Any] = {"resourceTemplates": [self._shape(t.to_wire()) for t in page]}
        if cursor:
            result["nextCursor"] = cursor
        return result

    def _resources_read(self, params: dict[str, Any]) -> dict[str, Any]:
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            raise _RpcError(INVALID_PARAMS, "resources/read needs a string uri")
        contents = self.session.registry.read(uri)
        return {"contents": [self._shape(c.to_wire()) for c in contents]}

    # ------------------------------------------------------------------ prompts
    def _prompts_list(self, params: dict[str, Any]) -> dict[str, Any]:
        page, cursor = _paginate(list(self.session.registry.prompts.values()), params.get("cursor"))
        result: dict[str, Any] = {"prompts": [self._shape(p.to_wire()) for p in page]}
        if cursor:
            result["nextCursor"] = cursor
        return result

    def _prompts_get(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        prompt = self.session.registry.prompts.get(name) if isinstance(name, str) else None
        if prompt is None:
            raise _RpcError(INVALID_PARAMS, f"unknown prompt: {name}")
        arguments = _strings(params.get("arguments"))
        known = {a.name for a in prompt.arguments}
        missing = [a.name for a in prompt.arguments if a.required and not arguments.get(a.name)]
        if missing:
            raise _RpcError(INVALID_PARAMS, f"missing required argument: {', '.join(missing)}")
        messages = prompt.render({k: v for k, v in arguments.items() if k in known})
        for message in messages:
            content = message.get("content")
            if isinstance(content, dict):
                message["content"] = self._blocks([content])[0]
        return {"description": prompt.description, "messages": messages}

    # ------------------------------------------------------------------ completion, logging
    def _complete(self, params: dict[str, Any]) -> dict[str, Any]:
        ref = params.get("ref")
        argument = params.get("argument")
        if not isinstance(ref, dict) or not isinstance(argument, dict):
            raise _RpcError(INVALID_PARAMS, "completion/complete needs ref and argument objects")
        arg_name, value = argument.get("name"), argument.get("value", "")
        if not isinstance(arg_name, str) or not isinstance(value, str):
            raise _RpcError(INVALID_PARAMS, "argument needs a string name and value")
        registry = self.session.registry
        found: list[str] = []
        if ref.get("type") == "ref/prompt":
            prompt = registry.prompts.get(ref.get("name"))  # type: ignore[arg-type]
            if prompt is None:
                raise _RpcError(INVALID_PARAMS, f"unknown prompt: {ref.get('name')}")
            for spec in prompt.arguments:
                if spec.name == arg_name and spec.complete is not None:
                    found = list(spec.complete(value))
        elif ref.get("type") == "ref/resource":
            template = next(
                (t for t in registry.templates if t.uri_template == ref.get("uri")), None
            )
            if template is None:
                raise _RpcError(INVALID_PARAMS, f"unknown resource template: {ref.get('uri')}")
            if template.complete is not None:
                found = list(template.complete(arg_name, value))
        else:
            raise _RpcError(INVALID_PARAMS, "ref.type must be ref/prompt or ref/resource")
        return {
            "completion": {
                "values": found[:MAX_COMPLETIONS],
                "total": len(found),
                "hasMore": len(found) > MAX_COMPLETIONS,
            }
        }

    def _set_level(self, params: dict[str, Any]) -> dict[str, Any]:
        level = params.get("level")
        if level not in LOG_LEVELS:
            raise _RpcError(INVALID_PARAMS, f"level must be one of {', '.join(LOG_LEVELS)}")
        self.log_level = level
        return {}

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
    parser.add_argument(
        "--http",
        metavar="HOST:PORT",
        help="serve Streamable HTTP at /mcp instead of stdio (port 0: pick a free one)",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="URL",
        help="extra Origin accepted over HTTP (repeatable; default: loopback origins only)",
    )
    parser.add_argument(
        "--token-env",
        metavar="NAME",
        help="env var holding a bearer token HTTP clients must send (required off loopback)",
    )
    parser.add_argument(
        "--macro-store",
        type=Path,
        metavar="PATH",
        help="point-in-time macro store (default: $VIETQUANT_MACRO if set, else none)",
    )
    parser.add_argument(
        "--allow-network", action="store_true", help="let macro tools contact data providers"
    )
    parser.add_argument(
        "--max-runs", type=int, default=32, metavar="N", help="backtest runs kept in memory"
    )
    parser.add_argument(
        "--toolsets",
        metavar="A,B",
        help=f"expose only these tool groups: {', '.join(toolset_names())} "
        "(default: all; env VIETQUANT_MCP_TOOLSETS)",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="expose only tools annotated readOnlyHint=true",
    )


def run(
    args: argparse.Namespace, stdin: BinaryIO | None = None, stdout: BinaryIO | None = None
) -> int:
    """Open the study, then serve MCP (stdio until EOF, or HTTP) and return an exit status."""
    from vietquant.research.study import Study, StudyError

    if args.max_trials is not None and args.max_trials < 1:
        _log("error: --max-trials must be at least 1")
        return 2
    if args.max_runs < 1:
        _log("error: --max-runs must be at least 1")
        return 2
    toolsets_text = args.toolsets
    if toolsets_text is None:
        toolsets_text = os.environ.get("VIETQUANT_MCP_TOOLSETS") or None
    toolsets = None
    if toolsets_text is not None:
        try:
            toolsets = parse_toolsets(toolsets_text)
        except ToolError as exc:
            _log(f"error: {exc}")
            return 2
    http_target = None
    if args.http is not None:
        from vietquant.mcp.http import HttpConfigError, parse_http_target, resolve_token

        try:
            http_target = parse_http_target(args.http)
            token = resolve_token(http_target[0], args.token_env, os.environ)
        except HttpConfigError as exc:
            _log(f"error: {exc}")
            return 2
    elif args.allow_origin or args.token_env:
        _log("error: --allow-origin and --token-env need --http")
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
    macro_store = args.macro_store
    if macro_store is None and os.environ.get("VIETQUANT_MACRO"):
        macro_store = Path(os.environ["VIETQUANT_MACRO"])
    options = SessionOptions(
        macro_store=macro_store, allow_network=args.allow_network, max_runs=args.max_runs
    )
    try:
        session = ResearchSession(
            study, roots=args.root, max_trials=args.max_trials, options=options
        )
    except ToolError as exc:
        _log(f"error: {exc}")
        return 2
    session.restrict(toolsets, read_only=args.read_only)
    if http_target is not None:
        from vietquant.mcp.http import serve_http

        _log(f"serving study {study.name!r} ({study.path})")
        return serve_http(session, *http_target, allow_origins=args.allow_origin, token=token)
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
