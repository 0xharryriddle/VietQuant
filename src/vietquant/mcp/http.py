"""MCP Streamable HTTP transport (stdlib ``http.server``), one endpoint: ``/mcp``.

``POST`` carries one JSON-RPC message; requests are answered with ``application/json`` (no SSE),
notifications and responses with ``202``.  ``GET`` is ``405`` (no server-to-client stream);
``DELETE`` ends a session.  ``initialize`` issues an ``Mcp-Session-Id``; every session has its
own protocol state over ONE shared :class:`ResearchSession`.  Loopback by default; a
non-loopback bind needs a bearer token.  Not a sandbox: for trusted use.
"""

from __future__ import annotations

import hmac
import json
import re
import secrets
import socket
import sys
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from vietquant.core.net import is_loopback, is_loopback_host_header
from vietquant.mcp.server import (
    INVALID_REQUEST,
    PARSE_ERROR,
    SUPPORTED_PROTOCOLS,
    McpServer,
    _error,
    _log,
)
from vietquant.mcp.tools import ResearchSession

ENDPOINT = "/mcp"
MAX_BODY_BYTES = 4 << 20
MAX_SESSIONS = 256
MAX_CONNECTIONS = 64  # concurrent connections (one thread each); the rest are closed unanswered
REQUEST_TIMEOUT_S = 30.0  # a client may not hold a connection while sending nothing
_DRAIN_LIMIT = 32 << 20
_JSON = "application/json"
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class HttpConfigError(ValueError):
    """Bad ``--http`` / ``--token-env`` combination."""


def parse_http_target(text: str) -> tuple[str, int]:
    """``HOST:PORT`` (``[::1]:8080`` for IPv6) to ``(host, port)``; port 0 picks a free one."""
    host, sep, port_text = text.rpartition(":")
    if not sep or not port_text.isdigit() or int(port_text) > 65535:
        raise HttpConfigError(f"--http expects HOST:PORT, got {text!r}")
    host = host.strip("[]") or "127.0.0.1"
    return host, int(port_text)


def resolve_token(host: str, token_env: str | None, environ: Mapping[str, str]) -> str | None:
    """The bearer token from ``environ[token_env]``; required when ``host`` is not loopback."""
    if token_env is None:
        if not is_loopback(host):
            raise HttpConfigError(
                f"binding {host!r} (not loopback) needs --token-env NAME with a bearer token"
            )
        return None
    token = environ.get(token_env, "")
    if not token:
        raise HttpConfigError(f"environment variable {token_env} is empty or unset")
    return token


def _origin_key(origin: str) -> str:
    return origin.strip().rstrip("/").lower()


class McpHttpServer(ThreadingHTTPServer):
    """Threaded HTTP server holding the sessions; dispatch is serialized by ``lock``."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        session: ResearchSession,
        host: str,
        port: int,
        *,
        allow_origins: tuple[str, ...] | list[str] = (),
        token: str | None = None,
    ) -> None:
        if ":" in host:
            self.address_family = socket.AF_INET6
        super().__init__((host, port), _Handler)
        self.research = session
        self.token = token
        self.lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        self.sessions: dict[str, McpServer] = {}
        bound = self.server_address[1]
        allowed = {_origin_key(o) for o in allow_origins}
        for name in ("localhost", "127.0.0.1", "[::1]"):
            allowed.add(f"http://{name}")
            allowed.add(f"http://{name}:{bound}")
        self.allowed_origins = allowed

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        shown = f"[{host}]" if ":" in str(host) else str(host)
        return f"http://{shown}:{port}{ENDPOINT}"


class _Handler(BaseHTTPRequestHandler):
    server: McpHttpServer
    protocol_version = "HTTP/1.1"
    server_version = "vietquant-mcp"
    timeout = REQUEST_TIMEOUT_S

    def log_message(self, format: str, *args: Any) -> None:
        # the request line is client-controlled: escape control characters so it cannot rewrite
        # the operator's terminal (the stdlib default does the same)
        line = _CONTROL.sub(lambda m: f"\\x{ord(m.group()):02x}", format % args)
        print(f"vietquant-mcp: {self.address_string()} {line}", file=sys.stderr, flush=True)

    # ------------------------------------------------------------------ replies
    def _reply(
        self, status: int, body: bytes = b"", headers: Mapping[str, str] | None = None
    ) -> None:
        self.send_response(status)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        if body:
            self.send_header("Content-Type", _JSON)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: Any, headers: Mapping[str, str] | None = None) -> None:
        text = json.dumps(payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        self._reply(status, text.encode("ascii"), headers)

    def _fail(self, status: int, code: int, message: str, **headers: str) -> None:
        self._json(status, _error(None, code, message), headers)

    # ------------------------------------------------------------------ gates
    def _admit(self) -> bool:
        """Path, Origin and bearer checks shared by every method; replies when refusing."""
        if self.path.split("?", 1)[0] != ENDPOINT:
            self._fail(404, INVALID_REQUEST, f"not found: only {ENDPOINT} is served")
            return False
        token = self.server.token
        if token is None and not is_loopback_host_header(self.headers.get("Host")):
            # a no-token server is loopback only: a foreign Host is a DNS-rebinding page, which
            # may omit Origin (same-origin GET) and so would pass the Origin check below
            self._fail(403, INVALID_REQUEST, "host not allowed: this server is loopback only")
            return False
        origin = self.headers.get("Origin")
        if origin is not None and _origin_key(origin) not in self.server.allowed_origins:
            self._fail(403, INVALID_REQUEST, f"origin not allowed: {origin} (see --allow-origin)")
            return False
        if token is not None:
            header = self.headers.get("Authorization", "")
            scheme, _, supplied = header.partition(" ")
            good = scheme.lower() == "bearer" and hmac.compare_digest(
                supplied.strip().encode("utf-8"), token.encode("utf-8")
            )
            if not good:
                self._fail(
                    401, INVALID_REQUEST, "bearer token required", **{"WWW-Authenticate": "Bearer"}
                )
                return False
        return True

    def _session(self) -> tuple[str, McpServer] | None:
        """The session named by ``Mcp-Session-Id``; replies 400/404 and returns None otherwise."""
        sid = self.headers.get("Mcp-Session-Id")
        if not sid:
            self._fail(400, INVALID_REQUEST, "missing Mcp-Session-Id header; initialize first")
            return None
        server = self.server.sessions.get(sid)
        if server is None:
            self._fail(404, INVALID_REQUEST, "unknown or expired session; initialize again")
            return None
        return sid, server

    # ------------------------------------------------------------------ methods
    def do_GET(self) -> None:
        if self._admit():
            self._reply(405, headers={"Allow": "POST, DELETE"})

    def do_DELETE(self) -> None:
        if not self._admit() or (found := self._session()) is None:
            return
        self.server.sessions.pop(found[0], None)
        self._reply(204)

    def do_POST(self) -> None:
        if not self._admit():
            self.close_connection = True
            return
        body = self._read_body()
        if body is None:
            return
        version = self.headers.get("MCP-Protocol-Version")
        if version is not None and version not in SUPPORTED_PROTOCOLS:
            self._fail(400, INVALID_REQUEST, f"unsupported MCP-Protocol-Version: {version}")
            return
        try:
            message = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            self._fail(400, PARSE_ERROR, "parse error: not valid JSON")
            return
        if isinstance(message, list):
            self._batch(message)
        elif isinstance(message, dict) and message.get("method") == "initialize":
            self._initialize(message)
        else:
            found = self._session()
            if found is None:
                return
            with self.server.lock:
                response = found[1].handle_message(message)
            self._answer(response)

    def _read_body(self) -> bytes | None:
        length_text = self.headers.get("Content-Length")
        if length_text is None or not (length_text.isascii() and length_text.isdigit()):
            self.close_connection = True
            self._fail(411, INVALID_REQUEST, "Content-Length is required")
            return None
        length = int(length_text)
        if length > MAX_BODY_BYTES:
            remaining = min(length, _DRAIN_LIMIT)  # let the client finish sending, then refuse
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 1 << 16))
                if not chunk:
                    break
                remaining -= len(chunk)
            self.close_connection = True
            self._fail(413, INVALID_REQUEST, f"body exceeds {MAX_BODY_BYTES} bytes")
            return None
        return self.rfile.read(length)

    def _answer(self, response: dict[str, Any] | None) -> None:
        if response is None:
            self._reply(202)
        else:
            self._json(200, response)

    def _initialize(self, message: dict[str, Any]) -> None:
        server = McpServer(self.server.research)
        with self.server.lock:
            response = server.handle_message(message)
        if response is None or "result" not in response:
            self._answer(response)
            return
        sid = secrets.token_urlsafe(24)
        sessions = self.server.sessions
        while len(sessions) >= MAX_SESSIONS:
            sessions.pop(next(iter(sessions)))  # evict the oldest
        sessions[sid] = server
        self._json(200, response, {"Mcp-Session-Id": sid})

    def _batch(self, messages: list[Any]) -> None:
        found = self._session()
        if found is None:
            return
        server = found[1]
        if server.protocol >= "2025-06-18":
            self._fail(400, INVALID_REQUEST, "JSON-RPC batches are not supported by this protocol")
            return
        if not messages or any(
            isinstance(m, dict) and m.get("method") == "initialize" for m in messages
        ):
            self._fail(400, INVALID_REQUEST, "invalid batch")
            return
        with self.server.lock:
            replies = [r for m in messages if (r := server.handle_message(m)) is not None]
        if not replies:
            self._reply(202)
        else:
            self._json(200, replies)


def make_server(
    session: ResearchSession,
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    allow_origins: tuple[str, ...] | list[str] = (),
    token: str | None = None,
) -> McpHttpServer:
    """Bind (not yet serving) an HTTP server; ``.url`` is the endpoint."""
    return McpHttpServer(session, host, port, allow_origins=allow_origins, token=token)


def serve_http(
    session: ResearchSession,
    host: str,
    port: int,
    *,
    allow_origins: tuple[str, ...] | list[str] = (),
    token: str | None = None,
) -> int:
    """Serve until Ctrl-C; prints the bound URL to stderr.  Returns an exit status."""
    try:
        httpd = make_server(session, host, port, allow_origins=allow_origins, token=token)
    except OSError as exc:
        _log(f"error: cannot bind {host}:{port}: {exc}")
        return 2
    _log(f"listening on {httpd.url}" + (" (bearer token required)" if token else ""))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        _log("shutting down")
    finally:
        httpd.server_close()
    return 0
