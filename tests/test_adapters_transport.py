"""The shared HTTP client (kept-alive connections, transport errors) and the websocket reader
(backoff after a connection that carried nothing, no path secret in error text), against local
servers: no network."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vietquant.adapters import _http, _ws
from vietquant.adapters.base import AdapterError


class Stats:
    def __init__(self) -> None:
        self.connections = 0
        self.requests = 0
        self.lock = threading.Lock()


def serve(handler_for):
    stats = Stats()
    handler = handler_for(stats)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, stats, f"http://127.0.0.1:{server.server_address[1]}"


def keepalive_handler(stats: Stats, *, status: int = 200, close_after: bool = False):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            super().setup()
            with stats.lock:
                stats.connections += 1

        def _answer(self) -> None:
            with stats.lock:
                stats.requests += 1
            length = int(self.headers.get("Content-Length") or 0)
            if length:
                self.rfile.read(length)
            body = json.dumps({"path": self.path}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            if close_after:
                self.close_connection = True

        do_GET = do_POST = do_DELETE = _answer

        def log_message(self, *args) -> None:
            pass

    return Handler


@pytest.fixture(autouse=True)
def _fresh_pool(monkeypatch):
    monkeypatch.setattr(_http, "_proxied", lambda scheme, host: False)
    _http.close_idle_connections()
    yield
    _http.close_idle_connections()


def test_requests_to_one_host_share_a_kept_alive_connection():
    server, stats, url = serve(lambda s: keepalive_handler(s))
    try:
        for i in range(5):
            assert _http.get_json(f"{url}/x{i}") == {"path": f"/x{i}"}
        assert _http.post_json(f"{url}/order", {"a": 1}) == {"path": "/order"}
        assert stats.requests == 6 and stats.connections == 1
    finally:
        server.shutdown()


def test_concurrent_requests_are_thread_safe_and_the_idle_pool_is_bounded():
    server, stats, url = serve(lambda s: keepalive_handler(s))
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            for i in range(20):
                assert _http.get_json(f"{url}/{n}/{i}") == {"path": f"/{n}/{i}"}
        except BaseException as exc:
            errors.append(exc)

    # no more callers than idle slots: every finished request can park its connection, so the
    # number of connections is bounded by the callers in flight, whatever the scheduling
    callers = _http._MAX_IDLE
    try:
        threads = [threading.Thread(target=worker, args=(n,)) for n in range(callers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        assert not errors and stats.requests == 20 * callers
        assert stats.connections <= callers
        idle = sum(len(v) for v in _http._POOL.values())
        assert idle <= _http._MAX_IDLE
    finally:
        server.shutdown()


def test_a_server_that_closes_the_connection_is_reconnected_transparently():
    server, stats, url = serve(lambda s: keepalive_handler(s, close_after=True))
    try:
        for _ in range(3):
            _http.get_json(f"{url}/x")
        assert stats.connections == 3 and stats.requests == 3  # `will_close`: never reused
    finally:
        server.shutdown()


def test_a_connection_the_server_dropped_while_idle_is_not_reused():
    server, stats, url = serve(lambda s: keepalive_handler(s))
    try:
        _http.get_json(f"{url}/a")
        for conn in [c for idle in _http._POOL.values() for c, _ in idle]:
            conn.sock.shutdown(2)  # as if the server's idle timeout had closed it
        # the server saw our FIN; reading from the dead socket would fail: the pool must notice
        time.sleep(0.05)
        assert _http.get_json(f"{url}/b") == {"path": "/b"}
        assert stats.connections == 2
    finally:
        server.shutdown()


def test_http_5xx_and_resets_are_transport_errors_but_4xx_is_not():
    server, _, url = serve(lambda s: keepalive_handler(s, status=503))
    try:
        with pytest.raises(_http.TransportError, match="HTTP 503"):
            _http.post_json(f"{url}/order", {})
    finally:
        server.shutdown()
    server, _, url = serve(lambda s: keepalive_handler(s, status=400))
    try:
        with pytest.raises(AdapterError, match="HTTP 400") as caught:
            _http.post_json(f"{url}/order", {})
        assert not isinstance(caught.value, _http.TransportError)
    finally:
        server.shutdown()
    with pytest.raises(_http.TransportError):  # nothing listens: connection refused
        _http.get_json("http://127.0.0.1:9/x", timeout=2)


def test_a_timeout_is_a_transport_error_and_the_connection_is_dropped():
    class Slow(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            time.sleep(1.0)

        def log_message(self, *args) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with pytest.raises(_http.TransportError):
            _http.post_json(f"http://127.0.0.1:{server.server_address[1]}/o", {}, timeout=0.2)
        assert not any(_http._POOL.values())
    finally:
        server.shutdown()


# -- websocket reader ---------------------------------------------------------------------------


def run_ws(coro):
    return asyncio.run(coro)


async def ws_server(handler):
    import websockets

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, f"ws://127.0.0.1:{port}"


def test_a_connection_that_delivers_nothing_backs_off_instead_of_spinning(monkeypatch):
    pytest.importorskip("websockets")
    connections = []

    async def handler(ws):
        connections.append(time.monotonic())
        await ws.close(code=1001)  # a clean close right after the handshake

    async def main() -> int:
        server, url = await ws_server(handler)
        try:

            async def consume():
                async for _ in _ws.stream_messages(url + "/private/ws/SECRETKEY", max_backoff=2.0):
                    pass

            task = asyncio.create_task(consume())
            await asyncio.sleep(1.5)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        finally:
            server.close()
        return len(connections)

    count = run_ws(main())
    assert 2 <= count <= 6  # unthrottled this was ~1500 connections a second


def test_a_connection_that_delivered_resets_the_backoff():
    pytest.importorskip("websockets")

    async def handler(ws):
        await ws.send(json.dumps({"n": 1}))
        await ws.close(code=1001)

    async def main() -> list[object]:
        server, url = await ws_server(handler)
        got: list[object] = []
        try:

            async def consume():
                async for message in _ws.stream_messages(url):
                    got.append(message)

            task = asyncio.create_task(consume())
            await asyncio.sleep(0.6)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        finally:
            server.close()
        return got

    got = run_ws(main())
    assert sum(1 for m in got if isinstance(m, dict)) >= 5  # reconnects at once after traffic
    assert any(m is _ws.RECONNECTED for m in got)


def test_the_give_up_error_names_the_host_not_the_url_path_or_query():
    pytest.importorskip("websockets")

    async def handler(ws):
        await ws.close(code=1001)

    async def main() -> str:
        server, url = await ws_server(handler)
        try:
            with pytest.raises(AdapterError) as caught:
                async for _ in _ws.stream_messages(
                    url + "/private/ws/SECRETKEY?token=T", max_reconnects=1, max_backoff=0.05
                ):
                    pass
            return str(caught.value)
        finally:
            server.close()

    text = run_ws(main())
    assert "SECRETKEY" not in text and "token=T" not in text and "127.0.0.1" in text
    assert "failed after 1 retries" in text

    async def labelled() -> str:
        server, url = await ws_server(handler)
        try:
            with pytest.raises(AdapterError) as caught:
                async for _ in _ws.stream_messages(
                    url + "/k", max_reconnects=0, label="user data stream"
                ):
                    pass
            return str(caught.value)
        finally:
            server.close()

    assert "websocket user data stream failed" in run_ws(labelled())
