"""Security audit (network): the local app must not let a refused request's unread body be parsed
as the next request on the same keep-alive connection (that smuggles a request past the
Origin / Host / ``X-VietQuant`` CSRF guards)."""

from __future__ import annotations

import socket

import pytest

from vietquant.app.server import AppServer

CSV = b"symbol,timestamp,open,high,low,close,volume\nAAA,2024-01-02T00:00:00Z,1,2,0.5,1.5,100\n"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    app = AppServer(port=0, workspace=tmp_path_factory.mktemp("workspace")).start()
    yield app
    app.shutdown()


def _exchange(server, request: bytes) -> bytes:
    host, port = server._httpd.server_address[:2]
    with socket.create_connection((host, port), timeout=10) as sock:
        sock.sendall(request)
        sock.shutdown(socket.SHUT_WR)
        chunks = []
        while chunk := sock.recv(65536):
            chunks.append(chunk)
    return b"".join(chunks)


def _smuggler(server, outer_headers: bytes) -> tuple[bytes, bytes]:
    host, port = server._httpd.server_address[:2]
    inner = (
        b"POST /api/data?name=pwned.csv HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n"
        b"Content-Type: text/csv\r\nX-VietQuant: 1\r\nContent-Length: %d\r\n\r\n" % (port, len(CSV))
    ) + CSV
    outer = (
        b"POST /api/data?name=x.csv HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n" % port
        + outer_headers
        + b"Content-Length: %d\r\n\r\n" % len(inner)
        + inner
    )
    return outer, inner


@pytest.mark.parametrize(
    "outer_headers",
    [
        b"Origin: http://evil.example\r\nContent-Type: text/plain\r\n",  # cross-site simple POST
        b"Content-Type: text/plain\r\n",  # no X-VietQuant / wrong type
    ],
)
def test_refused_post_body_is_not_parsed_as_a_second_request(server, outer_headers):
    outer, _ = _smuggler(server, outer_headers)
    answer = _exchange(server, outer)
    assert b" 403 " in answer.split(b"\r\n", 1)[0]
    assert not (server.workspace / "pwned.csv").exists()
    assert answer.count(b"HTTP/1.1 ") == 1


def test_unknown_post_route_does_not_leave_its_body_on_the_connection(server):
    outer, _ = _smuggler(server, b"Content-Type: application/json\r\nX-VietQuant: 1\r\n")
    outer = outer.replace(b"POST /api/data?name=x.csv", b"POST /api/nope")
    answer = _exchange(server, outer)
    assert answer.count(b"HTTP/1.1 ") == 1
    assert not (server.workspace / "pwned.csv").exists()


def test_get_with_a_body_does_not_leave_it_on_the_connection(server):
    outer, inner = _smuggler(server, b"")
    outer = outer.replace(b"POST /api/data?name=x.csv", b"GET /api/nope")
    answer = _exchange(server, outer)
    assert answer.count(b"HTTP/1.1 ") == 1


def test_non_ascii_content_length_is_a_clean_411(server):
    host, port = server._httpd.server_address[:2]
    request = (
        f"POST /api/backtest HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
        "Content-Type: application/json\r\nX-VietQuant: 1\r\nContent-Length: \u00b2\r\n\r\n{}"
    ).encode("latin-1")
    assert b" 411 " in _exchange(server, request).split(b"\r\n", 1)[0]
