"""Asyncio HTTP + WebSocket API server (stdlib only; one port, JSON everywhere).

Why a hand-rolled HTTP layer: the ``websockets`` ``process_request`` hook only sees headers, not
request bodies, so ``POST`` could not be served through it.  This module therefore speaks a
deliberately small HTTP/1.1 subset (``Content-Length`` bodies only, no chunked uploads, no
pipelining, keep-alive) and RFC 6455 text frames for ``/ws``.  It needs no optional package.

Security model
--------------
* binds ``127.0.0.1`` by default; any other host requires configured bearer tokens;
* ``Authorization: Bearer <token>`` checked against sha256 digests in constant time
  (:mod:`vietquant.server.auth`); roles ``read`` / ``trader`` / ``risk`` and a permission per
  route (re-arming a node's kill switch needs a ``risk`` token, so a server without tokens
  cannot re-arm over HTTP);
* head (16 KiB) and body (``max_body_bytes``) limits, connection and WebSocket caps, per-token
  token-bucket rate limits and a per-IP limiter for failed authentication;
* CORS is off unless origins are configured; browsers' cross-site WebSocket upgrades are refused
  unless their ``Origin`` is allowed;
* heavy work runs on a bounded thread pool (``max_jobs`` workers, ``max_queue`` waiting).  Python
  threads cannot be killed, so a running job always runs to completion; limits bound *admission*.
  Run-size caps are those of the desktop app (:mod:`vietquant.app.server`).
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import http
import json
import logging
import re
import signal
import struct
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from vietquant.core.net import is_loopback, is_loopback_host_header
from vietquant.runtime.events import LogEvent
from vietquant.server.auth import Principal, RateLimiter, TokenStore, role_allows
from vietquant.server.routes import (
    ApiError,
    Request,
    Response,
    RouteTable,
    dumps,
    register_builtin_routes,
)

__all__ = [
    "ApiServer",
    "BackgroundServer",
    "Hub",
    "Job",
    "JobManager",
    "ServerConfig",
    "ServerConfigError",
    "serve",
]

log = logging.getLogger("vietquant.server")

MAX_HEAD_BYTES = 16 * 1024
MAX_HEADERS = 100
MAX_REQUESTS_PER_CONNECTION = 100
_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_TOKEN_RE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_TOPIC_RE = re.compile(r"[A-Za-z0-9._:-]{1,160}")
_UNIQUE_HEADERS = frozenset({"authorization", "content-length", "content-type", "host"})
_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}


class ServerConfigError(ValueError):
    """The configuration is unsafe or inconsistent (for example remote bind without tokens)."""


@dataclass(frozen=True, slots=True)
class ServerConfig:
    """Everything that shapes one server instance; validated by :meth:`validate`."""

    host: str = "127.0.0.1"
    port: int = 8800
    tokens: TokenStore = field(default_factory=lambda: TokenStore([]))
    workspace: str | None = None  # directory of CSV bars that configs may reference
    experiments_dir: str | None = None
    macro_store: str | None = None  # SQLite point-in-time macro store served read-only on /macro
    max_body_bytes: int = 1 << 20
    rate_per_minute: float = 120.0
    rate_burst: int | None = None
    max_jobs: int = 2  # concurrently running jobs
    max_queue: int = 8  # additional queued jobs
    job_history: int = 100
    cors_origins: tuple[str, ...] = ()  # empty: CORS off; "*" allows any origin explicitly
    max_connections: int = 256
    max_ws: int = 64
    ws_ping_s: float = 30.0
    ws_max_message: int = 64 * 1024
    read_timeout_s: float = 30.0
    max_trials: int = 200  # search trials, mining candidates and audit reruns per research job
    max_workers: int = 2  # parallel evaluations inside one /optimize or /walk-forward job
    research_timeout_s: float = 120.0  # soft wall-clock budget of one search (no new trials after)

    def validate(self) -> None:
        if not is_loopback(self.host) and not len(self.tokens):
            raise ServerConfigError(
                f"binding {self.host!r} exposes the server beyond this machine: configure "
                "bearer tokens (VIETQUANT_SERVER_TOKENS or --tokens)"
            )
        if not 0 <= self.port <= 65535:
            raise ServerConfigError("port must be 0-65535")
        for name, low in (
            ("max_body_bytes", 1),
            ("max_jobs", 1),
            ("max_queue", 0),
            ("job_history", 1),
            ("max_connections", 1),
            ("max_ws", 0),
            ("ws_max_message", 125),
            ("max_trials", 1),
            ("max_workers", 1),
        ):
            if getattr(self, name) < low:
                raise ServerConfigError(f"{name} must be at least {low}")
        if self.rate_per_minute <= 0 or self.ws_ping_s <= 0 or self.read_timeout_s <= 0:
            raise ServerConfigError("rate_per_minute, ws_ping_s and read_timeout_s must be > 0")
        if self.research_timeout_s <= 0:
            raise ServerConfigError("research_timeout_s must be > 0")
        if "*" in self.cors_origins and not len(self.tokens):
            raise ServerConfigError(
                "cors origin '*' needs bearer tokens: without them every principal is "
                "'trader', and any web page could drive the server (name the dashboard's origin "
                "instead, or configure VIETQUANT_SERVER_TOKENS / --tokens)"
            )
        for origin in self.cors_origins:
            if origin != "*" and not re.fullmatch(r"https?://[^/\s]+", origin):
                raise ServerConfigError(
                    f"cors origin {origin!r} must be '*' or scheme://host[:port]"
                )
        for name in ("workspace", "experiments_dir"):
            value = getattr(self, name)
            if value is not None and not Path(value).is_dir():
                raise ServerConfigError(f"{name} {value!r} is not a directory")
        if self.macro_store is not None and not Path(self.macro_store).is_file():
            raise ServerConfigError(f"macro_store {self.macro_store!r} is not a file")

    def warnings(self) -> list[str]:
        out = []
        if self.host in ("0.0.0.0", "::"):
            out.append(
                f"listening on all interfaces ({self.host}); traffic is plain HTTP: put TLS "
                "(a reverse proxy) in front before exposing it beyond a trusted network"
            )
        if not len(self.tokens):
            out.append(
                "no tokens configured: every local client has the 'trader' role; re-arming a "
                "node's kill switch needs a 'risk' token"
            )
        if "*" in self.cors_origins:
            out.append("CORS allows any origin")
        return out


# --------------------------------------------------------------------------------- hub and jobs


@dataclass(eq=False)
class WsClient:
    principal: Principal
    outbox: asyncio.Queue[tuple[int, bytes]] = field(
        default_factory=lambda: asyncio.Queue(maxsize=256)
    )
    topics: set[str] = field(default_factory=set)
    closing: bool = False

    def send(self, opcode: int, payload: bytes) -> bool:
        if self.closing:
            return False
        try:
            self.outbox.put_nowait((opcode, payload))
        except asyncio.QueueFull:
            self.shutdown(1013, "client too slow")
            return False
        return True

    def shutdown(self, code: int, reason: str = "") -> None:
        """Replace anything queued by one close frame; the writer closes the socket after it."""
        if self.closing:
            return
        self.closing = True
        while not self.outbox.empty():
            self.outbox.get_nowait()
        self.outbox.put_nowait((0x8, struct.pack(">H", code) + reason.encode()[:100]))


class Hub:
    """Topic fan-out to WebSocket clients.  Topics are exact strings; a *prefix* ``p`` admits
    the topics ``p`` and ``p:<suffix>``.  Events are ``runtime.events`` JSON dicts."""

    def __init__(self) -> None:
        self._prefixes: set[str] = {"jobs"}
        self._clients: set[WsClient] = set()

    def add_topic(self, prefix: str) -> None:
        if not _TOPIC_RE.fullmatch(prefix) or ":" in prefix:
            raise ValueError("topic prefix must match [A-Za-z0-9._-]+ (no ':')")
        self._prefixes.add(prefix)

    def topics(self) -> list[str]:
        return sorted(self._prefixes)

    def valid(self, topic: object) -> bool:
        return (
            isinstance(topic, str)
            and _TOPIC_RE.fullmatch(topic) is not None
            and topic.split(":", 1)[0] in self._prefixes
        )

    def add(self, client: WsClient) -> None:
        self._clients.add(client)

    def remove(self, client: WsClient) -> None:
        self._clients.discard(client)

    def __len__(self) -> int:
        return len(self._clients)

    def publish(
        self, topic: str, event: dict[str, Any], *, owner: str | None = None, **extra: Any
    ) -> int:
        """Send ``{"topic", "event", **extra}`` to subscribers of ``topic``; returns the count.
        With ``owner`` set only that principal's clients receive it."""
        if not self.valid(topic):
            raise ValueError(f"unknown topic {topic!r}")
        data = dumps({"topic": topic, "event": event, **extra})
        sent = 0
        for client in list(self._clients):
            if topic in client.topics and (owner is None or client.principal.name == owner):
                sent += client.send(0x1, data)
        return sent

    def close_all(self) -> None:
        for client in list(self._clients):
            client.shutdown(1001, "server shutting down")


@dataclass(eq=False)
class Job:
    id: str
    kind: str
    owner: str
    created: str
    state: str = "queued"
    error: tuple[int, str, str] | None = None
    result: dict[str, Any] | None = None
    finished: asyncio.Event = field(default_factory=asyncio.Event)

    def public(self, *, include_result: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "state": self.state,
            "created": self.created,
            "error": None
            if self.error is None
            else {"code": self.error[1], "message": self.error[2]},
        }
        if include_result:
            out["result"] = self.result
        return out


def _classify(exc: BaseException) -> tuple[int, str, str]:
    from vietquant.data.frames import DataError
    from vietquant.lab import LabConfigError

    if isinstance(exc, ApiError):
        return exc.status, exc.code, exc.message
    if isinstance(exc, LabConfigError | DataError):
        return 400, "invalid_config", str(exc)
    if isinstance(exc, ModuleNotFoundError):
        package = (exc.name or "").split(".")[0] or "a dependency"
        return 501, "missing_dependency", f"This run needs the optional package {package!r}."
    log.error("job failed", exc_info=exc)
    return 500, "run_failed", "The run failed. Check the configuration and try again."


class JobManager:
    """Bounded thread pool plus a ring of recent jobs; call from the event-loop thread only."""

    def __init__(self, server: ApiServer) -> None:
        self._server = server
        cfg = server.config
        self._pool = ThreadPoolExecutor(max_workers=cfg.max_jobs, thread_name_prefix="vq-job")
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._tasks: set[asyncio.Task[None]] = set()

    def active(self) -> int:
        return sum(job.state in ("queued", "running") for job in self._jobs.values())

    def submit(self, kind: str, fn: Callable[[], dict[str, Any]], owner: str) -> Job:
        cfg = self._server.config
        if self.active() >= cfg.max_jobs + cfg.max_queue:
            raise ApiError(
                429, "busy", "Too many jobs are queued; try again shortly.", {"Retry-After": "5"}
            )
        job = Job(uuid.uuid4().hex[:16], kind, owner, _iso_now())
        self._jobs[job.id] = job
        self._evict()
        self._publish(job)
        task = asyncio.get_running_loop().create_task(self._execute(job, fn))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    def get(self, job_id: str, owner: str) -> Job | None:
        job = self._jobs.get(job_id)
        return job if job is not None and job.owner == owner else None

    def owned_by(self, owner: str) -> list[Job]:
        return [job for job in reversed(self._jobs.values()) if job.owner == owner]

    def _evict(self) -> None:
        limit = self._server.config.job_history
        for job_id in [j.id for j in self._jobs.values() if j.finished.is_set()]:
            if len(self._jobs) <= limit:
                break
            del self._jobs[job_id]

    async def _execute(self, job: Job, fn: Callable[[], dict[str, Any]]) -> None:
        loop = asyncio.get_running_loop()

        def runner() -> dict[str, Any]:
            loop.call_soon_threadsafe(self._transition, job, "running")
            return fn()

        try:
            result = await loop.run_in_executor(self._pool, runner)
        except asyncio.CancelledError:
            job.error = (503, "cancelled", "The server stopped before the job finished.")
            self._transition(job, "failed")
            raise
        except Exception as exc:
            job.error = _classify(exc)
            self._transition(job, "failed")
        else:
            job.result = result
            self._transition(job, "done")

    def _transition(self, job: Job, state: str) -> None:
        if job.finished.is_set():
            return
        job.state = state
        self._publish(job)
        if state in ("done", "failed"):
            job.finished.set()

    def _publish(self, job: Job) -> None:
        now = time.time_ns()
        failed = job.state == "failed"
        data = {"job": job.id, "kind": job.kind, "state": job.state}
        if failed and job.error is not None:
            data["error"] = job.error[2]
        event = LogEvent(
            ts_event=now,
            ts_init=now,
            level="error" if failed else "info",
            message=f"job {job.id} {job.state}",
            source="server.jobs",
            data=data,
        ).to_dict()
        hub = self._server.hub
        hub.publish("jobs", event, owner=job.owner)
        extra = {"result": job.result} if job.state == "done" else {}
        hub.publish(f"jobs:{job.id}", event, owner=job.owner, **extra)

    def shutdown(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)


def _iso_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------------------------- server


def _reason(status: int) -> str:
    try:
        return http.HTTPStatus(status).phrase
    except ValueError:
        return "Unknown"


def _error_response(exc: ApiError) -> Response:
    body = dumps({"error": {"code": exc.code, "message": exc.message}})
    return Response(exc.status, body, headers=dict(exc.headers))


class ApiServer:
    """One server instance.  ``extensions`` are ``register_routes(table, server)`` callables
    (see :mod:`vietquant.server.routes`) run after the built-in routes are added."""

    def __init__(
        self,
        config: ServerConfig,
        *,
        extensions: Iterable[Callable[[RouteTable, ApiServer], None]] = (),
    ) -> None:
        config.validate()
        self.config = config
        self.routes = RouteTable()
        register_builtin_routes(self.routes)
        self.hub = Hub()
        self.jobs: JobManager | None = None  # created in start(): needs a running loop
        self._extensions = list(extensions)
        self._limiter = RateLimiter(config.rate_per_minute, config.rate_burst)
        self._auth_failures = RateLimiter(30, 10)
        self._server: asyncio.Server | None = None
        self._connections: set[asyncio.Task[None]] = set()
        self.port = config.port
        self.workspace_root = Path(config.workspace).resolve() if config.workspace else None
        for extension in self._extensions:
            extension(self.routes, self)

    # -- lifecycle

    async def start(self) -> ApiServer:
        # Worker threads are created lazily by the executor; the manager needs no loop yet,
        # but is built here so a server object can be inspected before starting.
        self.jobs = JobManager(self)
        self._server = await asyncio.start_server(
            self._connection, self.config.host, self.config.port, limit=MAX_HEAD_BYTES
        )
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
        self.hub.close_all()
        if self.jobs is not None:
            self.jobs.shutdown()
        for task in list(self._connections):
            task.cancel()
        if self._connections:
            await asyncio.gather(*self._connections, return_exceptions=True)
        if self._server is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 2)

    # -- HTTP plumbing

    async def _connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        if len(self._connections) >= self.config.max_connections:
            await self._write(
                writer, _error_response(ApiError(503, "busy", "Too many connections.")), False
            )
            writer.close()
            return
        self._connections.add(task)
        peer = writer.get_extra_info("peername")
        ip = str(peer[0]) if peer else "unknown"
        try:
            for _ in range(MAX_REQUESTS_PER_CONNECTION):
                if not await self._serve_one(reader, writer, ip):
                    break
        except (ConnectionError, asyncio.IncompleteReadError, TimeoutError):
            pass
        except asyncio.CancelledError:
            pass
        except Exception:
            log.exception("connection failed")
        finally:
            self._connections.discard(task)
            with contextlib.suppress(Exception):
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), 2)

    async def _serve_one(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, ip: str
    ) -> bool:
        """Serve one request; returns whether the connection may be reused."""
        timeout = self.config.read_timeout_s
        try:
            head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout)
        except asyncio.LimitOverrunError:
            await self._write(
                writer,
                _error_response(ApiError(431, "head_too_large", "Headers too large.")),
                False,
            )
            return False
        method, target, headers = None, "", {}
        try:
            method, target, headers = _parse_head(head)
            if "transfer-encoding" in headers:
                raise ApiError(
                    501, "unsupported", "Transfer-Encoding is not supported; send Content-Length."
                )
            limit = self.config.max_body_bytes
            route = self.routes.match(method, urlsplit(target).path)[0]
            if route is not None and route.max_body is not None:
                limit = min(limit, route.max_body)  # refused before the body is read
            length = _content_length(headers, limit)
        except ApiError as exc:
            await self._write(writer, _error_response(exc), False)
            return False
        if length and headers.get("expect", "").lower() == "100-continue":
            writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
            await writer.drain()
        body = await asyncio.wait_for(reader.readexactly(length), timeout) if length else b""
        split = urlsplit(target)
        if (
            method == "GET"
            and split.path == "/ws"
            and headers.get("upgrade", "").lower() == "websocket"
        ):
            await self._websocket(reader, writer, headers, split.query, ip)
            return False
        response = await self._respond(method, split.path, split.query, headers, body, ip)
        http10 = head.split(b"\r\n", 1)[0].endswith(b"HTTP/1.0")
        keep = headers.get("connection", "").lower() != "close" and not http10
        await self._write(writer, response, keep, cors=self._cors(headers))
        return keep

    def _cors(self, headers: dict[str, str]) -> str | None:
        origin = headers.get("origin")
        if origin is None or not self.config.cors_origins:
            return None
        if "*" in self.config.cors_origins:
            return "*"
        return origin if origin in self.config.cors_origins else None

    async def _write(
        self,
        writer: asyncio.StreamWriter,
        response: Response,
        keep: bool,
        *,
        cors: str | None = None,
    ) -> None:
        lines = [f"HTTP/1.1 {response.status} {_reason(response.status)}"]
        merged = {
            **_SECURITY_HEADERS,
            "Content-Type": response.content_type,
            "Content-Length": str(len(response.body)),
            "Connection": "keep-alive" if keep else "close",
            **response.headers,
        }
        if cors is not None:
            merged["Access-Control-Allow-Origin"] = cors
            if cors != "*":
                merged["Vary"] = "Origin"
        lines += [f"{name}: {value}" for name, value in merged.items()]
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + response.body)
        with contextlib.suppress(ConnectionError):
            await writer.drain()

    def authenticate(self, headers: dict[str, str], ip: str) -> Principal:
        """Resolve the caller or raise 401/429.  With no tokens configured (loopback only)
        everyone is ``anonymous`` with the ``trader`` role."""
        if not len(self.config.tokens):
            return Principal("anonymous", "trader")
        header = headers.get("authorization", "")
        scheme, _, token = header.partition(" ")
        principal = (
            self.config.tokens.authenticate(token.strip())
            if scheme.lower() == "bearer" and token.strip()
            else None
        )
        if principal is not None:
            return principal
        wait = self._auth_failures.check(ip)
        if wait > 0:
            raise ApiError(
                429, "rate_limited", "Too many failed authentication attempts.",
                {"Retry-After": str(int(wait) + 1)},
            )  # fmt: skip
        raise ApiError(
            401, "unauthorized", "A valid bearer token is required.",
            {"WWW-Authenticate": 'Bearer realm="vietquant"'},
        )  # fmt: skip

    def check_browser_request(self, headers: dict[str, str]) -> None:
        """Refuse DNS rebinding and cross-site requests while the server has no tokens.

        Without tokens every local client is ``trader``, so a web page the operator visits could
        otherwise drive the API (a body-less ``POST`` needs no CORS preflight; a rebound host
        name is same-origin).  ``Host`` must name the loopback interface; a browser ``Origin``
        must be the server itself or one of ``cors_origins``.  With tokens configured the bearer
        token authenticates, so no check applies."""
        if len(self.config.tokens):
            return
        host = headers.get("host")
        if host is not None and not is_loopback_host_header(host):
            raise ApiError(403, "forbidden_host", "Forbidden host.")
        origin = headers.get("origin")
        if origin is None or origin in self.config.cors_origins or "*" in self.config.cors_origins:
            return
        if host is None or origin != f"http://{host}":
            raise ApiError(403, "forbidden_origin", "Cross-origin request refused.")

    def _authorize(self, principal: Principal, role: str) -> None:
        if not role_allows(principal.role, role):
            raise ApiError(403, "forbidden", f"This endpoint needs the {role!r} role.")
        wait = self._limiter.check(principal.name)
        if wait > 0:
            raise ApiError(
                429, "rate_limited", "Rate limit exceeded.", {"Retry-After": str(int(wait) + 1)}
            )

    async def _respond(
        self,
        method: str,
        path: str,
        query: str,
        headers: dict[str, str],
        body: bytes,
        ip: str,
    ) -> Response:
        try:
            self.check_browser_request(headers)
            if method == "OPTIONS":
                return self._preflight(headers)
            route, params, allowed = self.routes.match(method, path)
            if route is None:
                if allowed:
                    raise ApiError(
                        405,
                        "method_not_allowed",
                        "Method not allowed.",
                        {"Allow": ", ".join(allowed)},
                    )
                raise ApiError(404, "not_found", "Not found.")
            principal = Principal("public", "read")
            if not route.public:
                principal = self.authenticate(headers, ip)
                self._authorize(principal, route.role)
            if body and route.request is not None:
                kind = headers.get("content-type", "").split(";")[0].strip().lower()
                if kind != "application/json":
                    raise ApiError(
                        415, "unsupported_media_type", "Content-Type must be application/json."
                    )
            try:
                fields = parse_qs(query, keep_blank_values=True, max_num_fields=50)
            except ValueError:
                raise ApiError(400, "invalid_query", "Too many query parameters.") from None
            request = Request(
                method=method,
                path=path,
                params={k: unquote(v) for k, v in params.items()},
                query=fields,
                headers=headers,
                body=body,
                principal=principal,
                server=self,
                ip=ip,
            )
            result = await route.handler(request)
            if isinstance(result, Response):
                return result
            return Response(route.status, dumps(result))
        except ApiError as exc:
            return _error_response(exc)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("request failed")
            return _error_response(ApiError(500, "internal", "Internal error."))

    def _preflight(self, headers: dict[str, str]) -> Response:
        cors = self._cors(headers)
        if cors is None or "access-control-request-method" not in headers:
            raise ApiError(405, "method_not_allowed", "Method not allowed.")
        return Response(
            204,
            b"",
            headers={
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Authorization, Content-Type",
                "Access-Control-Max-Age": "600",
            },
        )

    # -- WebSocket

    async def _websocket(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: dict[str, str],
        query: str,
        ip: str,
    ) -> None:
        try:
            self.check_browser_request(headers)
            if "upgrade" not in headers.get("connection", "").lower():
                raise ApiError(400, "bad_upgrade", "Connection: Upgrade is required.")
            if headers.get("sec-websocket-version") != "13":
                raise ApiError(
                    426,
                    "bad_upgrade",
                    "Sec-WebSocket-Version must be 13.",
                    {"Sec-WebSocket-Version": "13"},
                )
            key = headers.get("sec-websocket-key", "")
            try:
                if len(base64.b64decode(key, validate=True)) != 16:
                    raise ValueError
            except ValueError:
                raise ApiError(400, "bad_upgrade", "Invalid Sec-WebSocket-Key.") from None
            origin = headers.get("origin")
            if origin is not None and self._cors(headers) is None:
                raise ApiError(403, "forbidden_origin", "Cross-origin WebSocket refused.")
            principal = self.authenticate(headers, ip)
            self._authorize(principal, "read")
            if len(self.hub) >= self.config.max_ws:
                raise ApiError(503, "busy", "Too many WebSocket clients.")
        except ApiError as exc:
            await self._write(writer, _error_response(exc), False)
            return
        accept = base64.b64encode(hashlib.sha1(key.encode() + _WS_GUID).digest()).decode()
        writer.write(
            (
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode()
        )
        await writer.drain()
        client = WsClient(principal)
        self.hub.add(client)
        sender = asyncio.get_running_loop().create_task(self._ws_sender(writer, client))
        try:
            await self._ws_receive(reader, client)
        finally:
            self.hub.remove(client)
            client.shutdown(1000)
            try:
                await asyncio.wait_for(sender, 2)
            except (TimeoutError, asyncio.CancelledError):
                sender.cancel()

    async def _ws_sender(self, writer: asyncio.StreamWriter, client: WsClient) -> None:
        try:
            while True:
                try:
                    opcode, payload = await asyncio.wait_for(
                        client.outbox.get(), self.config.ws_ping_s
                    )
                except TimeoutError:
                    opcode, payload = 0x9, b""
                writer.write(_frame(opcode, payload))
                await writer.drain()
                if opcode == 0x8:
                    return
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            writer.close()

    async def _ws_receive(self, reader: asyncio.StreamReader, client: WsClient) -> None:
        cfg = self.config
        buffer = bytearray()
        text = False
        while not client.closing:
            try:
                fin, opcode, payload = await asyncio.wait_for(
                    _read_frame(reader, cfg.ws_max_message), cfg.ws_ping_s * 3
                )
            except (asyncio.IncompleteReadError, ConnectionError, TimeoutError):
                return
            except _WsProtocolError as exc:
                client.shutdown(exc.code, exc.reason)
                return
            if opcode == 0x8:
                client.shutdown(1000)
                return
            if opcode == 0x9:
                client.send(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode in (0x1, 0x2):
                if buffer:
                    client.shutdown(1002, "unexpected data frame")
                    return
                text = opcode == 0x1
            elif opcode != 0x0 or not buffer:
                client.shutdown(1002, "unexpected frame")
                return
            buffer += payload
            if len(buffer) > cfg.ws_max_message:
                client.shutdown(1009, "message too big")
                return
            if not fin:
                continue
            message, buffer = bytes(buffer), bytearray()
            if not text:
                self._ws_reply(
                    client, "error", code="binary_unsupported", message="Send JSON text."
                )
                continue
            try:
                self._ws_message(client, message.decode("utf-8"))
            except UnicodeDecodeError:
                client.shutdown(1007, "invalid UTF-8")
                return

    def _ws_reply(self, client: WsClient, op: str, **fields: Any) -> None:
        client.send(0x1, dumps({"op": op, **fields}))

    def _ws_message(self, client: WsClient, text: str) -> None:
        wait = self._limiter.check(client.principal.name)
        if wait > 0:
            self._ws_reply(
                client,
                "error",
                code="rate_limited",
                message="Rate limit exceeded.",
                retry_after=wait,
            )
            return
        try:
            message = json.loads(text)
        except (ValueError, RecursionError):
            message = None
        if not isinstance(message, dict) or "op" not in message:
            self._ws_reply(
                client, "error", code="invalid_message", message="Send a JSON object with an 'op'."
            )
            return
        op = message["op"]
        if op == "ping":
            self._ws_reply(client, "pong")
        elif op in ("subscribe", "unsubscribe"):
            topics = message.get("topics")
            if not isinstance(topics, list) or not 1 <= len(topics) <= 32:
                self._ws_reply(
                    client,
                    "error",
                    code="invalid_topics",
                    message="topics must be a list of 1-32 topics.",
                )
                return
            bad = [t for t in topics if not self.hub.valid(t)]
            if bad:
                self._ws_reply(
                    client, "error", code="invalid_topic",
                    message=f"Unknown topics {bad!r}; valid prefixes: {self.hub.topics()}",
                )  # fmt: skip
                return
            if op == "subscribe":
                client.topics.update(topics)
            else:
                client.topics.difference_update(topics)
            self._ws_reply(client, "subscribed", topics=sorted(client.topics))
        else:
            self._ws_reply(client, "error", code="unknown_op", message=f"Unknown op {op!r}.")


# ---------------------------------------------------------------------- parsing and framing


def _parse_head(head: bytes) -> tuple[str, str, dict[str, str]]:
    try:
        text = head[:-4].decode("latin-1")
    except UnicodeDecodeError:  # pragma: no cover - latin-1 decodes every byte
        raise ApiError(400, "bad_request", "Malformed request.") from None
    lines = text.split("\r\n")
    parts = lines[0].split(" ")
    if len(parts) != 3 or not _TOKEN_RE.fullmatch(parts[0]):
        raise ApiError(400, "bad_request", "Malformed request line.")
    method, target, version = parts
    if version not in ("HTTP/1.1", "HTTP/1.0"):
        raise ApiError(505, "bad_request", "Only HTTP/1.0 and HTTP/1.1 are supported.")
    if not target.startswith("/") or target.startswith("//"):
        raise ApiError(400, "bad_request", "The request target must be an absolute path.")
    if len(lines) - 1 > MAX_HEADERS:
        raise ApiError(431, "head_too_large", "Too many headers.")
    headers: dict[str, str] = {}
    for line in lines[1:]:
        name, sep, value = line.partition(":")
        if not sep or not _TOKEN_RE.fullmatch(name):
            raise ApiError(400, "bad_request", "Malformed header.")
        name = name.lower()
        value = value.strip()
        if name in headers:
            if name in _UNIQUE_HEADERS:
                raise ApiError(400, "bad_request", f"Duplicate {name} header.")
            value = f"{headers[name]}, {value}"
        headers[name] = value
    if version == "HTTP/1.1" and "host" not in headers:
        raise ApiError(400, "bad_request", "Host header is required.")
    return method, target, headers


def _content_length(headers: dict[str, str], limit: int) -> int:
    raw = headers.get("content-length")
    if raw is None:
        return 0
    if not raw.isascii() or not raw.isdigit():
        raise ApiError(400, "bad_request", "Invalid Content-Length.")
    length = int(raw)
    if length > limit:
        raise ApiError(413, "body_too_large", f"The request body may be at most {limit} bytes.")
    return length


class _WsProtocolError(Exception):
    def __init__(self, code: int, reason: str) -> None:
        super().__init__(reason)
        self.code, self.reason = code, reason


def _frame(opcode: int, payload: bytes) -> bytes:
    n = len(payload)
    if n < 126:
        head = struct.pack(">BB", 0x80 | opcode, n)
    elif n < 1 << 16:
        head = struct.pack(">BBH", 0x80 | opcode, 126, n)
    else:
        head = struct.pack(">BBQ", 0x80 | opcode, 127, n)
    return head + payload


async def _read_frame(reader: asyncio.StreamReader, limit: int) -> tuple[bool, int, bytes]:
    b0, b1 = await reader.readexactly(2)
    fin, rsv, opcode = bool(b0 & 0x80), b0 & 0x70, b0 & 0x0F
    if rsv or opcode not in (0x0, 0x1, 0x2, 0x8, 0x9, 0xA):
        raise _WsProtocolError(1002, "unsupported frame")
    if not b1 & 0x80:
        raise _WsProtocolError(1002, "client frames must be masked")
    length = b1 & 0x7F
    if length == 126:
        (length,) = struct.unpack(">H", await reader.readexactly(2))
    elif length == 127:
        (length,) = struct.unpack(">Q", await reader.readexactly(8))
    if opcode >= 0x8 and (length > 125 or not fin):
        raise _WsProtocolError(1002, "bad control frame")
    if length > limit:
        raise _WsProtocolError(1009, "message too big")
    mask = await reader.readexactly(4)
    data = bytearray(await reader.readexactly(length))
    if length:
        keystream = (mask * (length // 4 + 1))[:length]
        data = bytearray(
            (int.from_bytes(data, "big") ^ int.from_bytes(keystream, "big")).to_bytes(length, "big")
        )
    return fin, opcode, bytes(data)


# ------------------------------------------------------------------------------ entry points


async def serve(
    config: ServerConfig,
    *,
    extensions: Iterable[Callable[[RouteTable, ApiServer], None]] = (),
    on_ready: Callable[[ApiServer], None] | None = None,
) -> None:
    """Run until SIGINT/SIGTERM."""
    server = ApiServer(config, extensions=extensions)
    await server.start()
    if on_ready is not None:
        on_ready(server)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, stop.set)
    try:
        await stop.wait()
    finally:
        await server.close()


class BackgroundServer:
    """Run an :class:`ApiServer` on its own thread/loop (tests, notebooks, embedding)."""

    def __init__(
        self,
        config: ServerConfig,
        *,
        extensions: Iterable[Callable[[RouteTable, ApiServer], None]] = (),
    ) -> None:
        self._config = config
        self._extensions = list(extensions)
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="vq-server", daemon=True)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self.server: ApiServer | None = None

    @property
    def port(self) -> int:
        assert self.server is not None
        return self.server.port

    @property
    def url(self) -> str:
        host = self._config.host
        return f"http://{'[::1]' if host == '::1' else host}:{self.port}"

    def __enter__(self) -> BackgroundServer:
        self._thread.start()
        if not self._ready.wait(10):
            raise RuntimeError("server did not start")
        if self._error is not None:
            raise self._error
        return self

    def __exit__(self, *exc: object) -> None:
        if self._loop is not None and self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(10)

    def _run(self) -> None:
        async def main() -> None:
            self._loop = asyncio.get_running_loop()
            self._stop = asyncio.Event()
            try:
                self.server = ApiServer(self._config, extensions=self._extensions)
                await self.server.start()
            except BaseException as exc:
                self._error = exc
                self._ready.set()
                return
            self._ready.set()
            await self._stop.wait()
            await self.server.close()

        asyncio.run(main())
