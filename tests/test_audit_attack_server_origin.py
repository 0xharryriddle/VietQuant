"""Security audit H2: the token-less loopback API server must refuse cross-site requests (CSRF)
and DNS rebinding; a configured token keeps working from any origin (it authenticates)."""

from __future__ import annotations

import http.client

import pytest

from vietquant.server import BackgroundServer, ServerConfig, TokenStore, hash_token


def raw(srv, method, path, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
    try:
        conn.request(method, path, headers=headers or {})
        response = conn.getresponse()
        response.read()
        return response.status
    finally:
        conn.close()


@pytest.fixture(scope="module")
def open_srv():
    with BackgroundServer(ServerConfig(port=0)) as running:
        yield running


def test_h2_cross_site_post_without_body_is_refused(open_srv):
    # fetch(url, {method: "POST", mode: "no-cors"}) needs no preflight and sends no body
    status = raw(open_srv, "POST", "/nodes/x/halt", {"Origin": "http://evil.example"})
    assert status == 403


def test_h2_dns_rebinding_host_is_refused(open_srv):
    status = raw(open_srv, "GET", "/health", {"Host": f"evil.example:{open_srv.port}"})
    assert status == 403


def test_h2_foreign_origin_on_get_is_refused(open_srv):
    assert raw(open_srv, "GET", "/health", {"Origin": "http://evil.example"}) == 403


def test_h2_same_origin_and_plain_clients_still_work(open_srv):
    port = open_srv.port
    assert raw(open_srv, "GET", "/health") == 200
    assert raw(open_srv, "GET", "/health", {"Origin": f"http://127.0.0.1:{port}"}) == 200
    assert raw(open_srv, "GET", "/health", {"Host": f"localhost:{port}"}) == 200


def test_h2_websocket_origin_is_still_checked(open_srv):
    headers = {
        "Origin": "http://evil.example",
        "Upgrade": "websocket",
        "Connection": "Upgrade",
        "Sec-WebSocket-Version": "13",
        "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
    }
    assert raw(open_srv, "GET", "/ws", headers) == 403


def test_h2_tokens_authenticate_any_origin(tmp_path):
    token = "t0ken-for-origin-test"
    config = ServerConfig(port=0, tokens=TokenStore.parse(f"a:trader:{hash_token(token)}"))
    with BackgroundServer(config) as srv:
        headers = {"Authorization": f"Bearer {token}", "Origin": "http://dash.example"}
        assert raw(srv, "GET", "/health", headers) == 200
