"""MCP Streamable HTTP transport over a real loopback socket."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from vietquant.mcp.http import (
    MAX_BODY_BYTES,
    HttpConfigError,
    make_server,
    parse_http_target,
    resolve_token,
)
from vietquant.mcp.tools import ResearchSession
from vietquant.research.study import Study

INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-11-25",
        "capabilities": {},
        "clientInfo": {"name": "t"},
    },
}


def post(
    url: str, body: Any, headers: dict[str, str] | None = None, raw: bytes | None = None
) -> tuple[int, dict[str, str], bytes]:
    data = raw if raw is not None else json.dumps(body).encode()
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    return send(request)


def send(request: urllib.request.Request) -> tuple[int, dict[str, str], bytes]:
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def serving(tmp_path: Path, **kwargs: Any) -> Iterator[Any]:
    session = ResearchSession(Study.open("http", path=tmp_path / "s.db"))
    httpd = make_server(session, "127.0.0.1", 0, **kwargs)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)


@pytest.fixture
def httpd(tmp_path: Path) -> Iterator[Any]:
    yield from serving(tmp_path)


def start(url: str, headers: dict[str, str] | None = None) -> dict[str, str]:
    status, got, body = post(url, INIT, headers)
    assert status == 200, body
    return {"Mcp-Session-Id": got["Mcp-Session-Id"], **(headers or {})}


def test_session_lifecycle(httpd) -> None:
    url = httpd.url
    assert url.startswith("http://127.0.0.1:") and url.endswith("/mcp")
    status, headers, body = post(url, INIT)
    assert status == 200 and headers["Content-Type"] == "application/json"
    sid = headers["Mcp-Session-Id"]
    assert len(sid) >= 20
    assert json.loads(body)["result"]["protocolVersion"] == "2025-11-25"
    session_headers = {"Mcp-Session-Id": sid, "MCP-Protocol-Version": "2025-11-25"}
    status, _, _ = post(
        url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, session_headers
    )
    assert status == 202
    status, _, body = post(
        url, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, session_headers
    )
    names = {t["name"] for t in json.loads(body)["result"]["tools"]}
    assert "backtest" in names
    status, _, body = post(
        url,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "vietquant://guide"},
        },
        session_headers,
    )
    assert "agent guide" in json.loads(body)["result"]["contents"][0]["text"]
    # a response object from the client is accepted without a reply
    assert post(url, {"jsonrpc": "2.0", "id": 9, "result": {}}, session_headers)[0] == 202
    # batches are refused on 2025-06-18+ protocols
    assert post(url, [{"jsonrpc": "2.0", "id": 4, "method": "ping"}], session_headers)[0] == 400
    delete = urllib.request.Request(url, method="DELETE", headers=session_headers)
    assert send(delete)[0] == 204
    assert post(url, {"jsonrpc": "2.0", "id": 5, "method": "ping"}, session_headers)[0] == 404
    assert send(delete)[0] == 404


def test_sessions_share_one_research_session(httpd) -> None:
    first, second = start(httpd.url), start(httpd.url)
    assert first["Mcp-Session-Id"] != second["Mcp-Session-Id"]
    call = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "dataset_synthetic", "arguments": {"seed": 3, "days": 60}},
    }
    _, _, body = post(httpd.url, call, first)
    handle = json.loads(body)["result"]["structuredContent"]["dataset"]
    _, _, body = post(
        httpd.url,
        {
            **call,
            "params": {
                "name": "backtest",
                "arguments": {
                    "dataset": handle,
                    "strategy": "sma_crossover",
                    "params": {"fast": 5, "slow": 20},
                },
            },
        },
        second,
    )
    assert json.loads(body)["result"]["isError"] is False


def test_old_protocol_batch_and_downgrade(httpd) -> None:
    init = {**INIT, "params": {**INIT["params"], "protocolVersion": "2025-03-26"}}
    _, headers, _ = post(httpd.url, init)
    session = {"Mcp-Session-Id": headers["Mcp-Session-Id"]}
    batch = [
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
    ]
    status, _, body = post(httpd.url, batch, session)
    assert status == 200 and json.loads(body) == [{"jsonrpc": "2.0", "id": 1, "result": {}}]
    assert post(httpd.url, [], session)[0] == 400


def test_session_header_errors(httpd) -> None:
    ping = {"jsonrpc": "2.0", "id": 2, "method": "ping"}
    assert post(httpd.url, ping)[0] == 400
    assert post(httpd.url, ping, {"Mcp-Session-Id": "nope"})[0] == 404
    assert send(urllib.request.Request(httpd.url, method="DELETE"))[0] == 400


def test_protocol_header(httpd) -> None:
    session = start(httpd.url)
    ping = {"jsonrpc": "2.0", "id": 2, "method": "ping"}
    assert post(httpd.url, ping, {**session, "MCP-Protocol-Version": "1999-01-01"})[0] == 400
    assert post(httpd.url, ping, {**session, "MCP-Protocol-Version": "2025-06-18"})[0] == 200


def test_get_and_paths_and_bad_json(httpd) -> None:
    status, headers, _ = send(urllib.request.Request(httpd.url, method="GET"))
    assert status == 405 and headers["Allow"] == "POST, DELETE"
    other = httpd.url.replace("/mcp", "/other")
    assert post(other, INIT)[0] == 404
    status, _, body = post(httpd.url, None, raw=b"{nope")
    assert status == 400 and json.loads(body)["error"]["code"] == -32700


def test_origin(httpd) -> None:
    port = httpd.server_address[1]
    assert post(httpd.url, INIT, {"Origin": "https://evil.example"})[0] == 403
    assert post(httpd.url, INIT, {"Origin": f"http://localhost:{port}"})[0] == 200
    assert post(httpd.url, INIT, {"Origin": "http://127.0.0.1"})[0] == 200
    assert post(httpd.url, INIT, {"Origin": "http://[::1]:" + str(port)})[0] == 200
    assert (
        send(
            urllib.request.Request(
                httpd.url, method="GET", headers={"Origin": "http://evil.example"}
            )
        )[0]
        == 403
    )


def test_extra_allowed_origin(tmp_path: Path) -> None:
    for httpd in serving(tmp_path, allow_origins=["https://app.example.com/"]):
        assert post(httpd.url, INIT, {"Origin": "https://app.example.com"})[0] == 200
        assert post(httpd.url, INIT, {"Origin": "https://other.example.com"})[0] == 403


def test_body_limit(httpd) -> None:
    padding = b" " * (MAX_BODY_BYTES + 1)
    status, _, body = post(httpd.url, None, raw=padding)
    assert status == 413 and json.loads(body)["error"]["code"] == -32600
    assert post(httpd.url, INIT)[0] == 200  # the server is still healthy


def test_bearer_token(tmp_path: Path) -> None:
    for httpd in serving(tmp_path, token="s3cret"):
        status, headers, _ = post(httpd.url, INIT)
        assert status == 401 and headers["WWW-Authenticate"] == "Bearer"
        assert post(httpd.url, INIT, {"Authorization": "Bearer wrong"})[0] == 401
        assert post(httpd.url, INIT, {"Authorization": "Basic s3cret"})[0] == 401
        assert post(httpd.url, INIT, {"Authorization": "Bearer s3cret"})[0] == 200
        assert send(urllib.request.Request(httpd.url, method="GET"))[0] == 401


def test_target_and_token_rules() -> None:
    assert parse_http_target("127.0.0.1:0") == ("127.0.0.1", 0)
    assert parse_http_target("[::1]:8080") == ("::1", 8080)
    assert parse_http_target(":9000") == ("127.0.0.1", 9000)
    for bad in ("nope", "host:", "host:99999", "host:x"):
        with pytest.raises(HttpConfigError):
            parse_http_target(bad)
    assert resolve_token("127.0.0.1", None, {}) is None
    assert resolve_token("localhost", "T", {"T": "abc"}) == "abc"
    with pytest.raises(HttpConfigError, match="needs --token-env"):
        resolve_token("0.0.0.0", None, {})
    with pytest.raises(HttpConfigError, match="empty or unset"):
        resolve_token("0.0.0.0", "T", {})


def test_cli_refuses_public_bind_without_token(tmp_path: Path) -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vietquant.mcp",
            "--study",
            "s",
            "--db",
            str(tmp_path / "x.db"),
            "--http",
            "0.0.0.0:0",
        ],
        capture_output=True,
        timeout=60,
    )
    assert result.returncode == 2 and b"--token-env" in result.stderr
