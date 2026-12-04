"""A threaded HTTP reward server for OpenRLHF (and anything else that can POST JSON).

``POST /get_reward`` takes the OpenRLHF body (``query``, ``prompts``, ``labels``) and returns
``rewards``, ``scores`` and ``extra_logs`` (see :mod:`vietquant.training.integrations.openrlhf`).
``GET /health`` answers ``{"status": "ok"}`` and needs no token.

Safety defaults:

* binds ``127.0.0.1``; a non-loopback bind without a token prints a warning;
* ``Authorization: Bearer <token>`` is required on ``/get_reward`` when a token is set
  (``--token`` or ``$VIETQUANT_REWARD_TOKEN``); OpenRLHF's own client sends no auth header, so use
  a token only behind a proxy that adds it;
* the request body is capped (``--max-bytes``, default 1 MiB, answered 413) and must carry a
  ``Content-Length`` (411 otherwise); malformed JSON, a malformed label or a missing field is 400.

The server never executes anything from a request: it parses numbers and text and compares.
"""

from __future__ import annotations

import hmac
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from vietquant.training.integrations.openrlhf import score_request
from vietquant.training.rewards import RewardConfig, RewardError

__all__ = ["DEFAULT_MAX_BYTES", "make_server", "serve"]

DEFAULT_MAX_BYTES = 1 << 20
_PATH = "/get_reward"
_DRAIN_BYTES = 1 << 20


def _handler(
    token: str | None,
    max_bytes: int,
    config: RewardConfig | None,
    marker: str | None,
    verbose: bool,
) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "VietQuantReward"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if verbose:
                super().log_message(format, *args)

        def _send(self, status: int, payload: dict[str, Any], *, close: bool = False) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] == "/health":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != _PATH:
                self._send(404, {"error": "not found"}, close=True)
                return
            length_header = self.headers.get("Content-Length")
            if length_header is None or self.headers.get("Transfer-Encoding"):
                self._send(411, {"error": "Content-Length is required"}, close=True)
                return
            try:
                length = int(length_header)
            except ValueError:
                length = -1
            if length < 0:
                self._send(400, {"error": "invalid Content-Length"}, close=True)
                return
            if length > max_bytes:
                # Drain a little so the client still sees the answer instead of a reset.
                self.rfile.read(min(length, _DRAIN_BYTES))
                self._send(413, {"error": f"body exceeds {max_bytes} bytes"}, close=True)
                return
            raw = self.rfile.read(length)
            if token is not None:
                given = self.headers.get("Authorization", "")
                if not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
                    self._send(401, {"error": "missing or wrong bearer token"}, close=True)
                    return
            try:
                payload = json.loads(raw)
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send(400, {"error": "body is not valid JSON"})
                return
            if not isinstance(payload, dict):
                self._send(400, {"error": "body must be a JSON object"})
                return
            try:
                result = score_request(payload, config=config, marker=marker)
            except RewardError as exc:
                self._send(400, {"error": str(exc)})
                return
            self._send(200, result)

    return Handler


def make_server(
    host: str = "127.0.0.1",
    port: int = 5000,
    *,
    token: str | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    config: RewardConfig | None = None,
    marker: str | None = None,
    verbose: bool = False,
) -> ThreadingHTTPServer:
    """A bound, not yet serving, server; ``port=0`` picks a free port (``server.server_port``).
    Call ``serve_forever()`` (and ``shutdown()`` / ``server_close()`` to stop)."""
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    server = ThreadingHTTPServer(
        (host, port), _handler(token or None, max_bytes, config, marker, verbose)
    )
    server.daemon_threads = True
    return server


def serve(
    host: str = "127.0.0.1",
    port: int = 5000,
    *,
    token: str | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    config: RewardConfig | None = None,
    marker: str | None = None,
    verbose: bool = False,
) -> None:
    """Run the reward server until interrupted."""
    server = make_server(
        host, port, token=token, max_bytes=max_bytes, config=config, marker=marker, verbose=verbose
    )
    bound_host, bound_port = server.server_address[:2]
    if not token and bound_host not in ("127.0.0.1", "::1", "localhost"):
        print(
            f"warning: listening on {bound_host} without a token; anyone who can reach the "
            "port can query it",
            file=sys.stderr,
        )
    print(f"reward server listening on http://{bound_host}:{bound_port}{_PATH}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
