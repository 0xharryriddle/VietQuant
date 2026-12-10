"""Security audit (network): the API server answers hostile requests with clean 4xx errors."""

from __future__ import annotations

import http.client

import pytest

from vietquant.server import BackgroundServer, ServerConfig


@pytest.fixture(scope="module")
def srv():
    with BackgroundServer(ServerConfig(port=0)) as running:
        yield running


def get(srv, path):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def test_too_many_query_parameters_is_a_400_not_a_logged_500(srv, caplog):
    status, body = get(srv, "/health?" + "&".join(f"a{i}=1" for i in range(60)))
    assert status == 400
    assert b"invalid_query" in body
    assert not [r for r in caplog.records if r.exc_info]
