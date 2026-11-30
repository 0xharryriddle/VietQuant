"""Loopback-only HTTP server streaming a live simulated order book over SSE.

``GET /`` serves the live dashboard, ``GET /stream`` emits one ``meta`` event
then paced ``frame`` events produced incrementally by :func:`vietquant.lab.stream_frames`.
Each connection gets its own deterministic simulation; when a run ends the
stream continues with the next seed.  The server binds loopback addresses only
and rejects foreign ``Host`` headers (DNS-rebinding guard).
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from vietquant.lab import BookSpec, stream_frames
from vietquant.viz.dashboard import render_live_page

# IPv4 loopback only for binding (the stdlib server is AF_INET); browsers may still send
# any loopback spelling in the Host header.
BIND_HOSTS = frozenset({"127.0.0.1", "localhost"})
LOOPBACK_HOSTS = frozenset({*BIND_HOSTS, "::1"})


MAX_STREAMS = 4  # concurrent /stream connections; each runs one simulation thread


class LiveServer:
    """Serve ``spec`` as a paced live stream; ``speed`` > 1 replays faster than real time."""

    def __init__(
        self,
        spec: BookSpec,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        speed: float = 1.0,
        max_frames: int | None = None,
    ) -> None:
        if host not in BIND_HOSTS:
            raise ValueError("live server binds loopback addresses only")
        if not 0 < speed <= 1000:
            raise ValueError("speed must be in (0, 1000]")
        self.spec = spec
        self.speed = speed
        self.max_frames = max_frames
        self._httpd = ThreadingHTTPServer((host, port), _handler_for(self))
        self._httpd.daemon_threads = True
        self._streams = threading.BoundedSemaphore(MAX_STREAMS)
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        host = f"[{host}]" if ":" in str(host) else host
        return f"http://{host}:{port}/"

    def frames(self):
        """Endless (or ``max_frames``-bounded) frame iterator across successive seeds."""
        emitted = 0
        seed = self.spec.seed
        while True:
            for frame in stream_frames(replace(self.spec, seed=seed)):
                yield frame
                emitted += 1
                if self.max_frames is not None and emitted >= self.max_frames:
                    return
            seed = (seed + 1) % 2**32

    def start(self) -> LiveServer:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)


def _handler_for(server: LiveServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "VietQuantLive"

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            """Silence per-request logging; the CLI prints the URL once."""

        def _host_allowed(self) -> bool:
            host = (self.headers.get("Host") or "").strip()
            if host.startswith("["):
                name = host[1 : host.find("]")] if "]" in host else ""
            else:
                name = host.rsplit(":", 1)[0] if host.count(":") <= 1 else host
            return name in LOOPBACK_HOSTS

        def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if not self._host_allowed():
                self._send(HTTPStatus.FORBIDDEN, b"forbidden host\n", "text/plain")
                return
            path = self.path.split("?", 1)[0]
            if path == "/":
                page = render_live_page(title=server.spec.title, stream_path="/stream")
                self._send(HTTPStatus.OK, page.encode("utf-8"), "text/html; charset=utf-8")
            elif path == "/healthz":
                self._send(HTTPStatus.OK, b"ok\n", "text/plain")
            elif path == "/stream":
                self._stream()
            else:
                self._send(HTTPStatus.NOT_FOUND, b"not found\n", "text/plain")

        def _event(self, name: str, data: object) -> None:
            payload = json.dumps(data, separators=(",", ":"), allow_nan=False)
            self.wfile.write(f"event: {name}\ndata: {payload}\n\n".encode())
            self.wfile.flush()

        def _stream(self) -> None:
            if not server._streams.acquire(blocking=False):  # noqa: SLF001
                self._send(HTTPStatus.TOO_MANY_REQUESTS, b"too many streams\n", "text/plain")
                return
            try:
                self._serve_stream()
            finally:
                server._streams.release()  # noqa: SLF001

        def _serve_stream(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            spec = server.spec
            interval = spec.snapshot_interval_ms / 1000 / server.speed
            try:
                self._event(
                    "meta",
                    {
                        "title": spec.title,
                        "instrument": {
                            "symbol": spec.instrument.symbol,
                            "tick_size": float(spec.instrument.tick_size),
                            "currency": spec.instrument.currency,
                        },
                        "snapshot_interval_ms": spec.snapshot_interval_ms,
                    },
                )
                deadline = time.monotonic()
                for frame in server.frames():
                    deadline += interval
                    delay = deadline - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    self._event("frame", frame)
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler
