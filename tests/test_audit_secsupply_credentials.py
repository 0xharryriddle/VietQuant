"""Security audit (credentials): secrets stay out of exceptions and off redirect targets."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from vietquant.adapters import _http
from vietquant.adapters.base import AdapterError
from vietquant.adapters.oanda import stream_lines
from vietquant.ask.llm import _urllib_transport as ask_transport
from vietquant.bench.runners import TransportError
from vietquant.bench.runners import urllib_transport as bench_transport
from vietquant.studio.llm import _urllib_transport as studio_transport

SECRET = "SUPERSECRETKEY123"


# ------------------------------------------------- request errors never quote the request


def test_http_request_error_for_a_bad_header_does_not_quote_the_key() -> None:
    # a key read from a file keeps its trailing newline; http.client then raises
    # ValueError("Invalid header value b'<key>\n'") which used to escape request() untouched
    with pytest.raises(AdapterError) as caught:
        _http.request("GET", "https://127.0.0.1:9/x", headers={"X-MBX-APIKEY": SECRET + "\n"})
    assert SECRET not in str(caught.value)


def test_http_request_error_for_a_bad_target_does_not_quote_the_query() -> None:
    # http.client.InvalidURL quotes the whole request target, signature and tokens included
    with pytest.raises(AdapterError) as caught:
        _http.request("GET", f"https://127.0.0.1:9/a b?signature={SECRET}")
    assert SECRET not in str(caught.value)


def test_oanda_stream_error_for_a_bad_token_is_raised_and_does_not_quote_it() -> None:
    async def run() -> None:
        async for _ in stream_lines(
            "http://127.0.0.1:9/v3/stream", {"Authorization": f"Bearer {SECRET}\n"}
        ):
            pass

    # before the fix the worker thread died on the ValueError and the generator never returned
    with pytest.raises(AdapterError) as caught:
        asyncio.run(asyncio.wait_for(run(), timeout=10))
    assert SECRET not in str(caught.value)


# ------------------------------------------- bearer keys do not follow a redirect elsewhere


class _Servers:
    def __init__(self) -> None:
        self.seen: list[tuple[str, str | None]] = []
        seen = self.seen

        class Target(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # the redirected POST arrives as a GET
                seen.append((self.path, self.headers.get("Authorization")))
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            do_POST = do_GET

            def log_message(self, *args: object) -> None:
                pass

        self.target = HTTPServer(("127.0.0.1", 0), Target)
        target_port = self.target.server_address[1]

        class Redirect(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{target_port}/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args: object) -> None:
                pass

        self.redirect = HTTPServer(("127.0.0.1", 0), Redirect)
        for server in (self.target, self.redirect):
            threading.Thread(target=server.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.redirect.server_address[1]}/v1/chat/completions"

    def close(self) -> None:
        for server in (self.target, self.redirect):
            server.shutdown()
            server.server_close()


@pytest.fixture
def servers() -> Iterator[_Servers]:
    s = _Servers()
    try:
        yield s
    finally:
        s.close()


HEADERS = {"Authorization": f"Bearer {SECRET}", "Content-Type": "application/json"}


def test_bench_transport_does_not_forward_the_bearer_key_on_a_redirect(servers: _Servers) -> None:
    try:
        bench_transport(5)(servers.url, dict(HEADERS), b"{}")
    except TransportError:
        pass
    assert all(auth is None for _, auth in servers.seen), servers.seen


def test_ask_transport_does_not_forward_the_bearer_key_on_a_redirect(servers: _Servers) -> None:
    ask_transport(servers.url, dict(HEADERS), b"{}", 5)
    assert servers.seen and all(auth is None for _, auth in servers.seen), servers.seen


def test_studio_transport_does_not_forward_the_bearer_key_on_a_redirect(servers: _Servers) -> None:
    studio_transport(5)(servers.url, dict(HEADERS), b"{}")
    assert servers.seen and all(auth is None for _, auth in servers.seen), servers.seen


@pytest.mark.parametrize("send", ["bench", "ask", "studio"])
def test_llm_transports_do_not_quote_a_malformed_key(send: str) -> None:
    headers = {"Authorization": f"Bearer {SECRET}\n"}
    url = "http://127.0.0.1:9/v1/chat/completions"
    with pytest.raises(Exception) as caught:  # noqa: PT011 - each transport has its own error
        if send == "bench":
            bench_transport(5)(url, headers, b"{}")
        elif send == "ask":
            ask_transport(url, headers, b"{}", 5)
        else:
            studio_transport(5)(url, headers, b"{}")
    assert caught.type.__name__ in {"TransportError", "AskError", "LLMError"}
    assert SECRET not in str(caught.value)
