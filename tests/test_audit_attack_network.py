"""Security audit L2/L3/L4: MCP HTTP hardening, credential-safe redirects, live stream cap."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from vietquant.adapters import _http
from vietquant.adapters.base import AdapterError
from vietquant.app import AppServer
from vietquant.app.server import MAX_LIVE_STREAMS
from vietquant.ask.llm import _urllib_transport as ask_transport
from vietquant.ask.plan import AskError
from vietquant.evalbench.runners import TransportError
from vietquant.evalbench.runners import urllib_transport as bench_transport
from vietquant.market.spec import book_spec
from vietquant.mcp import http as mcp_http
from vietquant.mcp.http import make_server
from vietquant.mcp.tools import ResearchSession
from vietquant.news.ingest import fetch_feed
from vietquant.news.store import NewsError
from vietquant.publish.hf import PublishError, _Client
from vietquant.research.study import Study
from vietquant.studio.llm import LLMError
from vietquant.studio.llm import _urllib_transport as studio_transport

# ------------------------------------------------------------------------------------ L2


@pytest.fixture
def mcp(tmp_path: Path) -> Iterator:
    session = ResearchSession(Study.open("t", path=tmp_path / "s.db"))
    httpd = make_server(session, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)


def raw(port: int, payload: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(payload)
        sock.settimeout(5)
        out = b""
        try:
            while chunk := sock.recv(4096):
                out += chunk
        except TimeoutError:
            pass
        return out


def test_l2_non_ascii_content_length_is_a_clean_411(mcp, capfd):
    port = mcp.server_address[1]
    reply = raw(
        port,
        b"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        b"Content-Length: \xb2\r\n\r\n",
    )
    assert reply.startswith(b"HTTP/1.1 411") or reply.startswith(b"HTTP/1.1 400"), reply[:80]
    assert "Traceback" not in capfd.readouterr().err


def test_l2_handler_has_a_socket_timeout():
    assert 0 < mcp_http._Handler.timeout <= 30


def test_l2_connection_cap_refuses_excess_connections(mcp):
    port = mcp.server_address[1]
    held = []
    try:
        for _ in range(mcp_http.MAX_CONNECTIONS):
            held.append(socket.create_connection(("127.0.0.1", port), timeout=5))
        time.sleep(0.3)
        extra = socket.create_connection(("127.0.0.1", port), timeout=5)
        extra.settimeout(3)
        extra.sendall(b"GET /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        try:
            data = extra.recv(100)
        except ConnectionResetError:
            data = b""
        assert data == b""  # closed without being served
        extra.close()
    finally:
        for sock in held:
            sock.close()


# ------------------------------------------------------------------------------------ L3


class _Sink(BaseHTTPRequestHandler):
    seen: list[dict[str, str]] = []

    def do_GET(self) -> None:
        type(self).seen.append({k.lower(): v for k, v in self.headers.items()})
        body = b"x" * 2000
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def _serve(handler) -> tuple[ThreadingHTTPServer, str]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def test_l3_redirect_to_another_host_drops_custom_headers():
    class Sink(_Sink):
        seen: list[dict[str, str]] = []

    target, target_url = _serve(Sink)

    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", f"{target_url}/landing")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args) -> None:
            pass

    origin, origin_url = _serve(Redirect)
    try:
        body = _http.request("GET", origin_url + "/x", headers={"Bmx-Token": "SECRET-TOKEN"})
        assert len(body) == 2000
        assert len(Sink.seen) == 1
        assert "bmx-token" not in Sink.seen[0]
        assert Sink.seen[0]["user-agent"] == _http.USER_AGENT
    finally:
        origin.shutdown()
        target.shutdown()


def test_l3_same_host_redirect_keeps_headers():
    class Sink(_Sink):
        seen: list[dict[str, str]] = []

    httpd, url = _serve(
        type(
            "Both",
            (Sink,),
            {
                "seen": Sink.seen,
                "do_GET": lambda self: (
                    (
                        self.send_response(302),
                        self.send_header("Location", "/final"),
                        self.send_header("Content-Length", "0"),
                        self.end_headers(),
                    )
                    if self.path == "/first"
                    else _Sink.do_GET(self)
                ),
            },
        )
    )
    try:
        _http.request("GET", url + "/first", headers={"Bmx-Token": "SECRET-TOKEN"})
        assert Sink.seen[-1]["bmx-token"] == "SECRET-TOKEN"
    finally:
        httpd.shutdown()


def _published(url: str) -> None:
    client = _Client(SimpleNamespace(endpoint=url), "token")
    status, _, data = client.call("GET", url)
    client.ok(status, data, "test")


def test_l3_https_to_http_redirect_is_refused():
    handler = _http._SafeRedirects()
    req = _http.urllib.request.Request("https://example.test/a", headers={"X-Key": "k"})
    with pytest.raises(_http.urllib.error.HTTPError):
        handler.redirect_request(req, None, 302, "Found", {}, "http://example.test/b")


@pytest.mark.parametrize(
    "sent",
    [
        b"nonsense\r\n\r\n",
        b'HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{"choices": [',
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n40\r\n<rss",
        b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 500\r\n\r\n<html>",
        b'HTTP/1.1 400 Bad Request\r\nContent-Length: 500\r\n\r\n{"error": ',
    ],
    ids=["no http", "short", "short chunk", "short error page", "short refusal"],
)
@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda url: bench_transport(5)(url, {}, b"{}"), TransportError),
        (lambda url: ask_transport(url, {}, b"{}", 5), AskError),
        (lambda url: studio_transport(5)(url, {}, b"{}"), LLMError),
        (lambda url: fetch_feed(url, timeout=5), NewsError),
        (lambda url: _published(url), PublishError),
    ],
    ids=["evalbench", "ask", "studio", "news", "publish"],
)
def test_a_reply_that_breaks_off_is_an_error_of_its_client(call, error, sent: bytes) -> None:
    # the errors of http.client are no OSErrors: they used to escape as a traceback
    def serve(server: socket.socket) -> None:
        connection, _ = server.accept()
        with connection:
            connection.recv(65_536)
            connection.sendall(sent)

    with socket.create_server(("127.0.0.1", 0)) as server:
        threading.Thread(target=serve, args=(server,), daemon=True).start()
        with pytest.raises(error):
            call(f"http://127.0.0.1:{server.getsockname()[1]}/v1")


def test_l3_response_size_is_capped(monkeypatch):
    monkeypatch.setattr(_http, "MAX_RESPONSE_BYTES", 1000)
    httpd, url = _serve(_Sink)
    try:
        with pytest.raises(AdapterError, match="exceeds"):
            _http.request("GET", url + "/big")
    finally:
        httpd.shutdown()


# ------------------------------------------------------------------------------------ L4


def test_l4_fifth_stream_gets_429(tmp_path):
    spec = book_spec({"duration_s": 5, "seed": 1})
    live = AppServer(port=0, workspace=tmp_path, live=(spec, 1.0)).start()
    port = live._httpd.server_address[1]
    socks = []
    try:
        for _ in range(MAX_LIVE_STREAMS):
            sock = socket.create_connection(("127.0.0.1", port), timeout=5)
            sock.sendall(b"GET /api/live HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            assert b"200" in sock.recv(200).split(b"\r\n")[0]
            socks.append(sock)
        extra = socket.create_connection(("127.0.0.1", port), timeout=5)
        extra.sendall(b"GET /api/live HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        assert b"429" in extra.recv(200).split(b"\r\n")[0]
        extra.close()
    finally:
        for sock in socks:
            sock.close()
        live.shutdown()
