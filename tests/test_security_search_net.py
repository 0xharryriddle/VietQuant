"""Security audit SEC-1, SEC-2, SEC-4 and S8: search DoS limits, CORS without tokens, the DuckDB
lock inside parallel trials and the shared loopback / Host guard."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import pickle
import random
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest

from vietquant.core.net import host_header_name, is_loopback, is_loopback_host_header
from vietquant.data.io import sql_untrusted, untrusted_sql
from vietquant.mcp.http import make_server
from vietquant.mcp.tools import ResearchSession
from vietquant.research import optimize as ro
from vietquant.research.search import (
    MAX_DRAW_TRIES,
    MAX_GRID_POINTS,
    Categorical,
    Float,
    GridSampler,
    Int,
    SearchError,
    Space,
    check_untrusted_spec,
    compile_expression,
)
from vietquant.research.study import Study
from vietquant.server import BackgroundServer, ServerConfig, TokenStore, hash_token
from vietquant.server.app import ServerConfigError

# hosted runners are slower and share their cores between test workers
_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))


def fast(started: float, limit: float = 2.0) -> None:
    assert time.monotonic() - started < limit * _SCALE, "the request was not refused quickly"


# ------------------------------------------------------------------------------ SEC-1: library


def test_max_tries_is_clamped_and_a_hopeless_draw_ends_quickly():
    space = Space({"a": Int(1, 2)}, conditions=["a < 0"], max_tries=10**12)
    assert space.max_tries == MAX_DRAW_TRIES
    started = time.monotonic()
    with pytest.raises(SearchError, match="no feasible point"):
        space.draw(random.Random(0))
    fast(started)


def test_a_grid_over_many_dimensions_is_refused_before_it_is_enumerated():
    dims = {f"p{i}": Int(0, 99) for i in range(16)}  # 100**16 points, always-false condition
    space = Space(dims, conditions=["p0 < 0"])
    started = time.monotonic()
    with pytest.raises(SearchError, match="grid has more than"):
        space.grid()
    with pytest.raises(SearchError, match="grid has more than"):
        GridSampler().setup(space, 10, 0)
    fast(started)


def test_a_huge_integer_range_never_materialises_its_levels():
    started = time.monotonic()
    space = Space({"a": Int(0, 10**12)})
    with pytest.raises(SearchError, match="grid has more than"):
        space.grid()
    with pytest.raises(SearchError, match="levels"):
        Int(0, 10**12).levels()
    assert space.size == 10**12 + 1  # arithmetic, no list
    assert len(Int(0, 10**12).levels(points=5)) == 5
    assert len(Space({"a": Int(0, 10**12)}).grid(points=7)) == 7
    with pytest.raises(SearchError, match="levels"):
        Int(0, 10**12).levels(points=10**9)
    fast(started)


def test_a_fine_float_step_or_huge_points_is_refused():
    started = time.monotonic()
    with pytest.raises(SearchError, match="levels"):
        Float(0.0, 1.0, step=1e-12).levels()
    with pytest.raises(SearchError, match="levels"):
        Float(0.0, 1e300, step=1e-300).levels()
    with pytest.raises(SearchError, match="levels"):
        Float(0.0, 1.0).levels(points=10**9)
    assert Space({"a": Float(0.0, 1.0, step=0.25)}).size == 5
    fast(started)


def test_grid_within_the_cap_still_works():
    space = Space({"a": Int(1, 3), "b": Categorical(["x", "y"])}, conditions=["a != 2"])
    assert len(space.grid()) == 4
    assert len(Space({"a": Int(1, 100), "b": Int(1, 100)}).grid()) == 10_000
    assert len(Space({"a": Int(0, 10**12)}).grid(points=MAX_GRID_POINTS)) <= MAX_GRID_POINTS


@pytest.mark.parametrize("text", ["'%999999999d' % a", "b'%999999999d' % a"])
def test_percent_string_formatting_is_refused_at_compile_time(text):
    with pytest.raises(SearchError, match="format strings"):
        compile_expression(text)


def test_percent_with_a_string_parameter_is_refused_when_evaluated():
    run = compile_expression("mode % 5")
    started = time.monotonic()
    with pytest.raises(SearchError, match="modulo needs numbers"):
        run({"mode": "%999999999d"})
    fast(started)
    assert compile_expression("a % 3 == 1")({"a": 7}) is True
    assert compile_expression("a % 3")({"a": 7.5}) == 1.5


def test_deadline_stops_the_draw_and_grid_loops():
    space = Space({"a": Int(1, 2)}, conditions=["a < 0"])
    space.deadline = time.monotonic() - 1
    with pytest.raises(SearchError, match="deadline"):
        space.draw(random.Random(0))
    big = Space({"a": Int(0, 999), "b": Int(0, 99)}, conditions=["a > b"])
    big.deadline = time.monotonic() - 1
    with pytest.raises(SearchError, match="deadline"):
        big.grid()
    big.deadline = None
    assert big.grid()


def test_optimize_sets_the_deadline_on_the_space_and_restores_it():
    space = Space({"a": Int(1, 5)})
    seen = []

    def objective(params):
        seen.append(space.deadline)
        return float(params["a"])

    ro.optimize(objective, space, n_trials=3, timeout=60, engine="serial")
    assert seen and all(d is not None for d in seen)
    assert space.deadline is None


def test_untrusted_spec_limits():
    check_untrusted_spec({"a": [1, 2]})  # bare dimensions carry nothing to check
    base = {"params": {"a": [1, 2]}}
    check_untrusted_spec({**base, "conditions": ["a > 0"], "max_tries": MAX_DRAW_TRIES})
    for bad in (
        {"max_tries": 10**12},
        {"max_tries": 0},
        {"max_tries": True},
        {"max_tries": "9"},
        {"conditions": ["a > 0"] * 33},
        {"pairs": [["a", "<", "a"]] * 33},
        {"derived": {f"d{i}": "a" for i in range(33)}},
        {"conditions": ["a > 0 or " * 200 + "a > 0"]},
        {"conditions": [{"x": 1}]},
        {"derived": {"d": 5}},
        {"conditions": "a > 0"},
    ):
        with pytest.raises(SearchError):
            check_untrusted_spec({**base, **bad})


# ------------------------------------------------------------------------------ SEC-1: API


TOKEN = "trader-secret-token"
LAB = {
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 3}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
}


def call(srv, path, body, token=TOKEN):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=60)
    try:
        conn.request(
            "POST",
            path,
            body=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        response = conn.getresponse()
        return response.status, json.loads(response.read() or b"null")
    finally:
        conn.close()


@pytest.fixture(scope="module")
def srv(tmp_path_factory) -> Iterator[BackgroundServer]:
    config = ServerConfig(
        port=0,
        tokens=TokenStore.parse(f"alice:trader:{hash_token(TOKEN)}"),
        rate_per_minute=100_000,
        workspace=str(tmp_path_factory.mktemp("ws")),
        max_trials=6,
        max_jobs=2,
    )
    with BackgroundServer(config) as running:
        yield running


def attacks() -> dict[str, dict]:
    return {
        "huge max_tries": {
            "params": {"a": [1, 2]},
            "conditions": ["a < 0"],
            "max_tries": 10**12,
        },
        "format string": {
            "params": {"a": [1, 2]},
            "conditions": ["'%999999999d' % a == 'x'"],
        },
        "too many conditions": {"params": {"a": [1, 2]}, "conditions": ["a > 0"] * 33},
        "long derived": {"params": {"a": [1, 2]}, "derived": {"b": "a + " * 500 + "1"}},
    }


@pytest.mark.parametrize("name", sorted(attacks()))
def test_server_refuses_oversized_search_spaces_fast(srv, name):
    started = time.monotonic()
    status, body = call(srv, "/optimize", {"config": LAB, "space": attacks()[name], "n_trials": 2})
    assert status == 400, body
    assert body["error"]["code"] == "invalid_config"
    fast(started)


def test_server_refuses_a_giant_grid_and_the_pool_stays_usable(srv):
    giant = {f"p{i}": {"type": "int", "low": 0, "high": 99} for i in range(16)}
    wide = {"fast": {"type": "int", "low": 0, "high": 10**9}}
    started = time.monotonic()
    for space in (giant, wide):
        status, body = call(
            srv,
            "/optimize",
            {"config": LAB, "space": space, "sampler": "grid", "n_trials": 2},
        )
        assert status == 400, body
    # two refused jobs must not have used up max_jobs
    ok = {"fast": {"type": "int", "low": 3, "high": 8}, "slow": [15, 20]}
    status, body = call(srv, "/optimize", {"config": LAB, "space": ok, "n_trials": 2})
    assert status == 200, body
    fast(started, 30.0)


def test_server_rejects_the_trial_that_never_ends_in_a_bounded_time(srv):
    """An always-false condition with the largest allowed ``max_tries`` ends, it does not hang."""
    started = time.monotonic()
    status, body = call(
        srv,
        "/optimize",
        {
            "config": LAB,
            "space": {
                "params": {"a": [1, 2]},
                "conditions": ["a < 0"],
                "max_tries": MAX_DRAW_TRIES,
            },
            "n_trials": 2,
        },
    )
    assert status == 400 and "no feasible point" in body["error"]["message"]
    fast(started, 10.0)


@pytest.fixture
def research_tools(tmp_path):
    from vietquant.mcp import research_tools as rt

    return rt


def test_mcp_space_cleaner_bounds_dimensions(research_tools):
    from vietquant.mcp.tools import ToolError

    clean = research_tools._clean_space
    assert clean({"a": {"type": "int", "low": 1, "high": 10**9}})  # sized, not enumerated
    for bad in (
        {"a": {"type": "int", "low": 0, "high": 10**20}},
        {"a": {"type": "float", "low": 0, "high": float("inf")}},
        {"a": {"type": "float", "low": 0, "high": float("nan")}},
        {"a": {"type": "int", "low": True, "high": 5}},
        {"a": {"type": "int", "low": 5, "high": 1}},
        {"a": {"type": "int", "low": 0, "high": 10, "step": "1"}},
        {"a": {"type": "int", "low": 0, "high": 10, "step": 0}},
    ):
        with pytest.raises(ToolError):
            clean(bad)


def test_mcp_huge_integer_grid_is_an_error_result_not_a_hang(tmp_path):
    from vietquant.mcp.server import McpServer

    study = Study.open("t", path=tmp_path / "s.db")
    server = McpServer(ResearchSession(study))

    def call_tool(name, arguments):
        message = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        reply = server.handle_line(json.dumps(message).encode())
        assert reply is not None and "result" in reply, reply
        return reply["result"]

    handle = call_tool("dataset_synthetic", {"seed": 7, "days": 300, "start": "2020-01-01"})[
        "structuredContent"
    ]["dataset"]
    started = time.monotonic()
    result = call_tool(
        "optimize",
        {
            "dataset": handle,
            "strategy": "sma_crossover",
            "params": {"fast": 10, "slow": 40},
            "space": {"fast": {"type": "int", "low": 0, "high": 10**12}},
            "sampler": "grid",
            "n_trials": 2,
        },
    )
    assert result["isError"] is True
    assert study.n_trials == 0
    fast(started, 10.0)


def test_app_space_cleaner_refuses_oversized_specs():
    from vietquant.app.endpoints import _space_names
    from vietquant.app.errors import ApiError

    assert _space_names({"params": {"fast": [1, 2]}, "conditions": ["fast > 0"]}) == ["fast"]
    for extra in (
        {"max_tries": 10**12},
        {"conditions": ["fast > 0"] * 33},
        {"derived": {"slow": "fast * 2 + " * 200 + "1"}},
    ):
        with pytest.raises(ApiError) as info:
            _space_names({"params": {"fast": [1, 2]}, **extra})
        assert info.value.status == 400


# ------------------------------------------------------------------------------ SEC-2


def test_wildcard_cors_needs_tokens():
    with pytest.raises(ServerConfigError, match=r"cors origin '\*' needs bearer tokens"):
        ServerConfig(cors_origins=("*",)).validate()
    with pytest.raises(ServerConfigError, match="needs bearer tokens"):
        ServerConfig(cors_origins=("https://dash.example", "*")).validate()
    ServerConfig(cors_origins=("https://dash.example",)).validate()  # a named origin is fine
    ServerConfig(
        cors_origins=("*",), tokens=TokenStore.parse(f"alice:trader:{hash_token(TOKEN)}")
    ).validate()


def _serve_args(*argv):
    from vietquant.cli.serve import add_serve_parser

    root = argparse.ArgumentParser()
    add_serve_parser(root.add_subparsers(dest="command"))
    return root.parse_args(["serve", "--port", "0", *argv])


def test_cli_refuses_wildcard_cors_without_tokens(monkeypatch, capsys):
    from vietquant.cli.serve import run_serve

    monkeypatch.delenv("VIETQUANT_SERVER_TOKENS", raising=False)
    assert run_serve(_serve_args("--cors-origin", "*")) == 2
    assert "needs bearer tokens" in capsys.readouterr().err


def test_cli_refuses_allow_live_with_a_live_node_without_tokens(tmp_path, monkeypatch, capsys):
    from vietquant.cli.serve import run_serve

    monkeypatch.delenv("VIETQUANT_SERVER_TOKENS", raising=False)
    live = tmp_path / "real.json"
    live.write_text(json.dumps({"mode": "live"}))
    assert run_serve(_serve_args("--allow-live", "--node", str(live))) == 2
    err = capsys.readouterr().err
    assert "needs bearer tokens" in err and "real" in err


# ------------------------------------------------------------------------------ SEC-4


def _flag(params):
    return {"value": float(params["a"]), "untrusted": 1.0 if sql_untrusted() else 0.0}


def test_thread_trials_inherit_the_untrusted_sql_lock():
    space = Space({"a": Int(1, 20)})
    with untrusted_sql():
        locked = ro.optimize(
            _flag, space, n_trials=8, workers=2, engine="thread", sampler="random", seed=1
        )
    assert [t.metrics["untrusted"] for t in locked.trials] == [1.0] * 8
    free = ro.optimize(_flag, space, n_trials=8, workers=2, engine="thread", seed=1)
    assert [t.metrics["untrusted"] for t in free.trials] == [0.0] * 8  # trusted callers unchanged


def test_process_pool_task_enters_the_lock_when_the_caller_was_untrusted():
    evaluator = ro.CallableEvaluator(_flag)
    blob = pickle.dumps(evaluator)
    tasks = [({"a": 1}, 1.0, None)]
    locked = ro._pool_eval("sec4-locked", blob, tasks, True)
    free = ro._pool_eval("sec4-free", blob, tasks, False)
    assert locked[0].metrics["untrusted"] == 1.0 and free[0].metrics["untrusted"] == 0.0
    assert not sql_untrusted()  # the worker's own context is restored


# ------------------------------------------------------------------------------ S8


def test_loopback_helper():
    for host in ("127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.2"):
        assert is_loopback(host), host
    for host in ("0.0.0.0", "::", "example.com", "127.0.0.1.evil.test", "", None, "10.0.0.1"):
        assert not is_loopback(host), host


@pytest.mark.parametrize(
    ("header", "name", "ok"),
    [
        ("127.0.0.1", "127.0.0.1", True),
        ("127.0.0.1:8800", "127.0.0.1", True),
        ("localhost:80", "localhost", True),
        ("[::1]:8800", "::1", True),
        ("[::1]", "::1", True),
        ("::1", "::1", True),
        ("evil.example:8800", "evil.example", False),
        ("127.0.0.1.evil.example", "127.0.0.1.evil.example", False),
        ("[::1", "", False),
        ("", "", False),
    ],
)
def test_host_header_parsing(header, name, ok):
    assert host_header_name(header) == name
    assert is_loopback_host_header(header) is ok
    assert not is_loopback_host_header(None)


def test_only_loopback_http_targets_for_notifiers_and_telegram():
    from vietquant.bot.telegram import TelegramApi
    from vietquant.runtime.notify import WebhookNotifier

    assert WebhookNotifier("U", environ={"U": "http://127.0.0.1:9/hook"}).enabled
    assert WebhookNotifier("U", environ={"U": "http://[::1]:9/hook"}).enabled
    with pytest.raises(ValueError, match="https"):
        WebhookNotifier("U", environ={"U": "http://example.com/hook"})
    TelegramApi("t", api_base="http://localhost:9")
    with pytest.raises(ValueError, match="https"):
        TelegramApi("t", api_base="http://10.0.0.1:9")


def _raw(port: int, host: str | None, extra: str = "") -> int:
    import socket

    lines = ["GET /mcp HTTP/1.1"]
    if host is not None:
        lines.append(f"Host: {host}")
    lines.append("Connection: close")
    request = "\r\n".join(lines) + "\r\n" + extra + "\r\n"
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(request.encode())
        return int(sock.recv(64).split()[1])


@pytest.fixture
def mcp_http(tmp_path):
    session = ResearchSession(Study.open("http", path=tmp_path / "s.db"))
    httpd = make_server(session, "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)


def test_mcp_http_refuses_a_rebound_host_without_origin(mcp_http):
    port = mcp_http.server_address[1]
    init = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "t"},
        },
    }

    def post(host):
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            data=json.dumps(init).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "Host": host},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status
        except urllib.error.HTTPError as exc:
            return exc.code

    # no Origin header, as a same-origin request from a DNS-rebound page
    assert post(f"attacker.example:{port}") == 403
    assert post(f"127.0.0.1.attacker.example:{port}") == 403
    assert post(f"127.0.0.1:{port}") == 200
    assert post(f"localhost:{port}") == 200
    assert _raw(port, f"attacker.example:{port}") == 403  # GET is gated too
    assert _raw(port, f"127.0.0.1:{port}") == 405


def test_mcp_http_with_a_token_does_not_need_a_loopback_host(tmp_path):
    session = ResearchSession(Study.open("http", path=tmp_path / "s.db"))
    httpd = make_server(session, "127.0.0.1", 0, token="s3cret")
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        port = httpd.server_address[1]
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/mcp",
            method="GET",
            headers={"Host": "proxy.example", "Authorization": "Bearer s3cret"},
        )
        with pytest.raises(urllib.error.HTTPError) as info:
            urllib.request.urlopen(request, timeout=10)
        assert info.value.code == 405  # past the gates: the bearer token is what protects it
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)


def test_app_and_pinned_live_servers_use_the_shared_host_guard(tmp_path):
    import socket

    from vietquant.app import AppServer
    from vietquant.market.spec import book_spec

    def status(port, host):
        with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
            sock.sendall(
                f"GET /healthz HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode()
            )
            return int(sock.recv(64).split()[1])

    live = AppServer(
        port=0,
        workspace=tmp_path,
        live=(book_spec({"duration_s": 5, "seed": 1}), 1000.0),
        max_frames=1,
    ).start()
    app = AppServer(port=0, workspace=tmp_path).start()
    try:
        for server, port in (
            (live, live._httpd.server_address[1]),
            (app, app._httpd.server_address[1]),
        ):
            assert status(port, f"evil.example:{port}") == 403, server
            assert status(port, f"[::1]:{port}") != 403, server
    finally:
        live.shutdown()
        app.shutdown()
