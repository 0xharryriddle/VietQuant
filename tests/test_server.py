"""API server: auth and roles, limits, endpoints, OpenAPI, WebSocket job stream, bind guard."""

from __future__ import annotations

import base64
import http.client
import json
import socket
import threading

import pytest

from vietquant.runtime.events import event_from_dict
from vietquant.server import (
    AuthError,
    BackgroundServer,
    RateLimiter,
    ServerConfig,
    ServerConfigError,
    TokenStore,
    hash_token,
)
from vietquant.server.routes import Request, RouteTable

TRADER = "trader-secret-token"
VIEWER = "viewer-secret-token"
OTHER = "other-secret-token"
TOKENS = ",".join(
    [
        f"alice:trader:{hash_token(TRADER)}",
        f"bob:{hash_token(VIEWER)}",
        f"carol:trader:{hash_token(OTHER)}",
    ]
)
SMALL_BACKTEST = {
    "title": "tiny",
    "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 80, "seed": 3}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "costs": {"commission_bps": "5"},
}
SMALL_STUDY = {
    "title": "tiny study",
    "data": {"synthetic": {"symbols": ["IDX"], "periods": 300, "seed": 4}},
    "spec": {"vol_window": 10, "dir_window": 10, "percentile_window": 60, "min_duration": 3},
    "indicators": ["realized_vol", "efficiency_ratio"],
    "strategies": {"trend": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}}},
}
SMALL_RL = {
    "title": "tiny rl",
    "seed": 1,
    "env": {
        "id": "vietquant/Trading-v0",
        "config": {
            "data": {"synthetic": {"symbols": ["SYN"], "periods": 400, "seed": 3}},
            "features": ["returns:1", "rsi:14"],
            "episode_length": 20,
            "random_start": True,
        },
    },
    "split": {"train_end": "2019-10-01T00:00:00Z"},
    "agent": {"name": "q_learning", "params": {"bins": 3}},
    "train": {"episodes": 20, "eval_every": 10, "eval_episodes": 2},
    "evaluate": {"episodes": 6, "n_boot": 100},
}


def call(srv, method, path, body=None, token=TRADER, headers=None, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=60)
    try:
        sent = dict(headers or {})
        if token is not None:
            sent["Authorization"] = f"Bearer {token}"
        payload = raw
        if body is not None:
            payload = json.dumps(body).encode()
            sent.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=sent)
        response = conn.getresponse()
        data = response.read()
        parsed = json.loads(data) if data and "json" in response.getheader("Content-Type") else data
        return response.status, parsed, response
    finally:
        conn.close()


def make_config(tmp_path=None, **overrides):
    options = {"port": 0, "tokens": TokenStore.parse(TOKENS), "rate_per_minute": 100_000}
    options.update(overrides)
    return ServerConfig(**options)


def register_extra(table: RouteTable, server) -> None:
    gate = threading.Event()
    server.gate = gate

    async def slow(req: Request):
        def work():
            gate.wait(10)
            return {"summary": {"slept": True}}

        job = req.server.jobs.submit("slow", work, req.principal.name)
        return {"job": job.public()}

    async def echo(req: Request):
        req.server.hub.publish(
            "node",
            {"kind": "log", "ts_event": 1, "ts_init": 1, "level": "info", "message": "hi"},
        )
        return {"name": req.params["name"]}

    table.add("POST", "/slow", slow, role="trader", summary="Slow test job")
    table.add("POST", "/nodes/{name}/echo", echo, role="trader", summary="Echo", tags=("nodes",))
    server.hub.add_topic("node")


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("workspace")
    (workspace / "bars.csv").write_text("symbol,ts,open,high,low,close,volume\n")
    with BackgroundServer(
        make_config(workspace=str(workspace)), extensions=[register_extra]
    ) as running:
        yield running


# ------------------------------------------------------------------------------------ auth


def test_token_store_parses_specs_and_files(tmp_path):
    store = TokenStore.parse(TOKENS)
    assert len(store) == 3
    assert (
        store.authenticate(TRADER).name == "alice" and store.authenticate(TRADER).role == "trader"
    )
    assert store.authenticate(VIEWER).role == "read"  # role defaults to read
    assert store.authenticate("nope") is None and store.authenticate("") is None
    path = tmp_path / "tokens"
    path.write_text(f"# comment\n\nzed:trader:{hash_token('zz').upper()}\n")
    assert TokenStore.parse(str(path)).authenticate("zz").name == "zed"
    assert len(TokenStore.parse("")) == 0


@pytest.mark.parametrize(
    "spec",
    [
        "justname",
        "a:" + "0" * 63,  # short digest
        "a:root:" + "0" * 64,  # unknown role
        "bad name:" + "0" * 64,
        f"a:{'1' * 64},a:{'2' * 64}",  # duplicate name
        f"a:{'1' * 64},b:{'1' * 64}",  # shared digest
    ],
)
def test_token_store_rejects_bad_entries(spec):
    with pytest.raises(AuthError):
        TokenStore.parse(spec)


def test_missing_invalid_and_valid_token(srv):
    assert call(srv, "GET", "/version", token=None)[0] == 401
    status, body, response = call(srv, "GET", "/version", token="wrong")
    assert status == 401 and body["error"]["code"] == "unauthorized"
    assert response.getheader("WWW-Authenticate").startswith("Bearer")
    assert (
        call(srv, "GET", "/version", headers={"Authorization": "Basic abc"}, token=None)[0] == 401
    )
    status, body, _ = call(srv, "GET", "/version")
    assert status == 200 and body["api"] == 1
    assert call(srv, "GET", "/health", token=None)[:2] == (200, {"status": "ok"})


def test_roles_read_only_cannot_submit(srv):
    assert call(srv, "GET", "/strategies", token=VIEWER)[0] == 200
    status, body, _ = call(srv, "POST", "/backtest", SMALL_BACKTEST, token=VIEWER)
    assert status == 403 and body["error"]["code"] == "forbidden"
    assert call(srv, "POST", "/backtest", SMALL_BACKTEST)[0] == 200


def test_repeated_bad_tokens_are_rate_limited():
    with BackgroundServer(make_config()) as srv:
        _bad_tokens(srv)


def _bad_tokens(srv):
    codes = {
        call(srv, "GET", "/version", token="bad", headers={"X-T": str(i)})[0] for i in range(15)
    }
    assert codes == {401, 429}
    assert call(srv, "GET", "/version")[0] == 200  # valid callers are unaffected


def test_rate_limiter_token_bucket():
    now = [0.0]
    limiter = RateLimiter(60, burst=2, clock=lambda: now[0])
    assert limiter.check("a") == 0 and limiter.check("a") == 0
    assert limiter.check("a") == pytest.approx(1.0)
    assert limiter.check("b") == 0  # keys are independent
    now[0] += 1.0
    assert limiter.check("a") == 0
    with pytest.raises(ValueError):
        RateLimiter(0)


def test_per_token_rate_limit_over_http():
    with BackgroundServer(make_config(rate_per_minute=60, rate_burst=3)) as small:
        codes = [call(small, "GET", "/version")[0] for _ in range(6)]
        assert codes[:3] == [200, 200, 200] and codes[-1] == 429
        status, _, response = call(small, "GET", "/version")
        assert status == 429 and int(response.getheader("Retry-After")) >= 1
        assert call(small, "GET", "/version", token=VIEWER)[0] == 200  # other token has its own
        assert call(small, "GET", "/health", token=None)[0] == 200  # probes are exempt


# --------------------------------------------------------------------------------- bind guard


def test_remote_bind_requires_tokens_and_warns():
    with pytest.raises(ServerConfigError, match="tokens"):
        ServerConfig(host="0.0.0.0").validate()
    config = ServerConfig(host="0.0.0.0", tokens=TokenStore.parse(TOKENS))
    config.validate()
    assert any("all interfaces" in w for w in config.warnings())
    assert any("no tokens" in w for w in ServerConfig().warnings())
    ServerConfig().validate()  # loopback without tokens is allowed
    with pytest.raises(ServerConfigError, match="cors"):
        ServerConfig(cors_origins=("example.com",)).validate()
    with pytest.raises(ServerConfigError, match="workspace"):
        ServerConfig(workspace="/definitely/not/here").validate()


def test_cli_refuses_remote_bind_without_tokens(monkeypatch, capsys):
    import argparse

    from vietquant.cli.main import build_parser  # noqa: F401  (parser import must keep working)
    from vietquant.cli.serve import add_serve_parser, run_serve

    monkeypatch.delenv("VIETQUANT_SERVER_TOKENS", raising=False)
    root = argparse.ArgumentParser()
    add_serve_parser(root.add_subparsers(dest="command"))
    args = root.parse_args(["serve", "--host", "0.0.0.0", "--port", "0"])
    assert run_serve(args) == 2
    assert "tokens" in capsys.readouterr().err
    monkeypatch.setenv("VIETQUANT_SERVER_TOKENS", "broken")
    assert run_serve(args) == 2
    assert "token entry" in capsys.readouterr().err


def test_default_server_is_loopback_only(srv):
    assert srv.url.startswith("http://127.0.0.1:")
    assert ServerConfig().host == "127.0.0.1"


# ------------------------------------------------------------------------------------ limits


def test_body_and_header_limits():
    with BackgroundServer(make_config(max_body_bytes=200)) as small:
        status, body, _ = call(small, "POST", "/backtest", raw=b"{" + b" " * 300 + b"}",
                               headers={"Content-Type": "application/json"})  # fmt: skip
        assert status == 413 and body["error"]["code"] == "body_too_large"
        sock = socket.create_connection(("127.0.0.1", small.port), timeout=10)
        sock.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\nX-Big: " + b"a" * 20_000 + b"\r\n\r\n")
        assert sock.recv(64).startswith(b"HTTP/1.1 431")
        sock.close()


def test_malformed_requests(srv):
    assert (
        call(
            srv, "POST", "/backtest", raw=b"{not json", headers={"Content-Type": "application/json"}
        )[0]
        == 400
    )
    status, _, _ = call(srv, "POST", "/backtest", raw=b"{}", headers={"Content-Type": "text/plain"})
    assert status == 415
    assert call(srv, "POST", "/backtest", [1, 2])[0] == 400  # config must be an object
    assert call(srv, "POST", "/backtest")[0] == 400  # missing body
    assert call(srv, "GET", "/nope")[0] == 404
    status, _, response = call(srv, "DELETE", "/version")
    assert status == 405 and response.getheader("Allow") == "GET"
    for raw in (
        b"GET /version HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n",
        b"GET /version HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n",
        b"NONSENSE\r\n\r\n",
        b"GET http://evil/ HTTP/1.1\r\nHost: x\r\n\r\n",
    ):
        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
        sock.sendall(raw)
        assert sock.recv(64).split()[1] in (b"400", b"501")
        sock.close()


def test_cors_off_by_default_and_opt_in(srv):
    _, _, response = call(
        srv, "GET", "/health", token=None, headers={"Origin": "https://a.example"}
    )
    assert response.getheader("Access-Control-Allow-Origin") is None
    status, _, _ = call(srv, "OPTIONS", "/backtest", token=None, headers={
        "Origin": "https://a.example", "Access-Control-Request-Method": "POST"})  # fmt: skip
    assert status == 405
    with BackgroundServer(make_config(cors_origins=("https://a.example",))) as open_srv:
        _, _, response = call(
            open_srv, "GET", "/health", token=None, headers={"Origin": "https://a.example"}
        )
        assert response.getheader("Access-Control-Allow-Origin") == "https://a.example"
        _, _, response = call(
            open_srv, "GET", "/health", token=None, headers={"Origin": "https://b.example"}
        )
        assert response.getheader("Access-Control-Allow-Origin") is None
        status, _, response = call(open_srv, "OPTIONS", "/backtest", token=None, headers={
            "Origin": "https://a.example", "Access-Control-Request-Method": "POST"})  # fmt: skip
        assert status == 204 and "Authorization" in response.getheader(
            "Access-Control-Allow-Headers"
        )


# ---------------------------------------------------------------------------------- endpoints


def test_reference_endpoints(srv):
    from vietquant import markets

    status, body, _ = call(srv, "GET", "/markets")
    assert status == 200
    assert [m["id"] for m in body["markets"]] == markets.list_markets()
    market_id = next(m["id"] for m in body["markets"] if "error" not in m)
    status, body, _ = call(srv, "GET", f"/markets/{market_id}")
    assert status == 200 and body["id"] == market_id and "sessions" in body
    status, body, _ = call(srv, "GET", "/markets/nowhere.nothing")
    assert status == 404
    status, body, _ = call(srv, "GET", "/providers")
    assert status in (200, 501)
    if status == 200:
        assert all("name" in p for p in body["providers"])
    status, body, _ = call(srv, "GET", "/strategies")
    assert status == 200 and "sma_crossover" in body["strategies"]


def test_backtest_summary_and_html(srv):
    status, body, _ = call(srv, "POST", "/backtest", SMALL_BACKTEST)
    assert status == 200 and "html" not in body
    assert body["summary"]["strategy"] if "strategy" in body["summary"] else body["summary"]
    status, with_html, _ = call(srv, "POST", "/backtest?html=1", SMALL_BACKTEST)
    assert status == 200 and with_html["html"].lstrip().lower().startswith("<!doctype html")
    assert with_html["summary"] == body["summary"]  # deterministic
    assert call(srv, "POST", "/backtest?html=maybe", SMALL_BACKTEST)[0] == 400


def test_invalid_configs_are_client_errors(srv):
    bad = dict(SMALL_BACKTEST, strategy={"name": "no_such_strategy"})
    status, body, _ = call(srv, "POST", "/backtest", bad)
    assert status == 400 and body["error"]["code"] == "invalid_config"
    assert "strategy.name" in body["error"]["message"]


def test_data_sources_are_restricted(srv):
    def with_data(data):
        return dict(SMALL_BACKTEST, data=data)

    for data, text in (
        ({"parquet": "x.parquet"}, "synthetic"),
        ({"sql": {"query": "select 1"}}, "synthetic"),
        ({"source": {"name": "x"}}, "synthetic"),
        ({"csv": "../etc/passwd"}, "relative"),
        ({"csv": "/etc/passwd"}, "relative"),
        ({"csv": "missing.csv"}, "not found"),
    ):
        status, body, _ = call(srv, "POST", "/backtest", with_data(data))
        assert status == 400 and text in body["error"]["message"], (data, body)
    with BackgroundServer(make_config()) as no_workspace:
        status, body, _ = call(no_workspace, "POST", "/backtest", with_data({"csv": "bars.csv"}))
        assert status == 400 and "--workspace" in body["error"]["message"]


def test_regime_study_endpoint(srv):
    status, body, _ = call(srv, "POST", "/regime-study", SMALL_STUDY)
    assert status == 200 and "regimes" in body["summary"]


def test_rl_experiment_endpoint_and_limits(srv):
    status, body, _ = call(srv, "POST", "/rl-experiment", SMALL_RL)
    assert status == 200 and body["summary"]["test"]["episodes"] == 6
    huge = json.loads(json.dumps(SMALL_RL))
    huge["train"]["episodes"] = 10**6
    status, body, _ = call(srv, "POST", "/rl-experiment", huge)
    assert status == 400 and "episodes" in body["error"]["message"]


def test_experiments_endpoints(srv, tmp_path):
    from vietquant.experiments import ExperimentStore

    status, body, _ = call(srv, "GET", "/experiments")  # the shared server has no store dir
    assert status == 501 and body["error"]["code"] == "not_available"
    store = ExperimentStore(tmp_path / "experiments.db")
    run_id = store.create("backtest", {"title": "one"}, name="alpha", tags=["t1"])
    store.create("rl", {"title": "two"}, name="beta")
    with BackgroundServer(make_config(experiments_dir=str(tmp_path))) as exp:
        status, body, _ = call(exp, "GET", "/experiments")
        assert status == 200 and {r["name"] for r in body["experiments"]} == {"alpha", "beta"}
        status, body, _ = call(exp, "GET", "/experiments?kind=rl")
        assert [r["name"] for r in body["experiments"]] == ["beta"]
        assert call(exp, "GET", "/experiments?kind=nonsense")[0] == 400
        assert call(exp, "GET", "/experiments?limit=0")[0] == 400
        status, body, _ = call(exp, "GET", f"/experiments/{run_id}")
        assert status == 200 and body["experiment"]["config"] == {"title": "one"}
        assert call(exp, "GET", "/experiments/ffffffffffff")[0] == 404
        assert call(exp, "GET", "/experiments/bad%20id")[0] == 400


# ---------------------------------------------------------------------------- jobs and OpenAPI


def test_async_jobs_are_owned_and_pollable(srv):
    status, body, response = call(srv, "POST", "/backtest?async=1", SMALL_BACKTEST)
    assert status == 202 and response.getheader("Location") == f"/jobs/{body['job']['id']}"
    job_id = body["job"]["id"]
    for _ in range(200):
        status, polled, _ = call(srv, "GET", f"/jobs/{job_id}")
        if polled["job"]["state"] in ("done", "failed"):
            break
        threading.Event().wait(0.05)
    assert polled["job"]["state"] == "done" and "summary" in polled["job"]["result"]
    assert any(j["id"] == job_id for j in call(srv, "GET", "/jobs")[1]["jobs"])
    assert call(srv, "GET", f"/jobs/{job_id}", token=OTHER)[0] == 404  # not carol's job
    assert all(j["id"] != job_id for j in call(srv, "GET", "/jobs", token=OTHER)[1]["jobs"])
    assert call(srv, "GET", "/jobs/ffffffffffffffff")[0] == 404


def test_job_queue_is_bounded():
    with BackgroundServer(make_config(max_jobs=1, max_queue=1), extensions=[register_extra]) as one:
        try:
            first = call(one, "POST", "/slow")
            second = call(one, "POST", "/slow")
            third = call(one, "POST", "/slow")
            assert (first[0], second[0], third[0]) == (200, 200, 429)
            assert third[1]["error"]["code"] == "busy" and third[2].getheader("Retry-After")
        finally:
            one.server.gate.set()


def test_openapi_lists_every_route(srv):
    status, spec, _ = call(srv, "GET", "/openapi.json", token=None)
    assert status == 200 and spec["openapi"].startswith("3.1")
    documented = {(method.upper(), path) for path, ops in spec["paths"].items() for method in ops}
    routed = {(route.method, route.path) for route in srv.server.routes}
    assert documented == routed | {("GET", "/ws")}
    for path in (
        "/health", "/version", "/markets", "/markets/{id}", "/providers", "/strategies",
        "/backtest", "/regime-study", "/rl-experiment", "/experiments", "/experiments/{id}",
        "/jobs", "/jobs/{id}", "/ws", "/nodes/{name}/echo",
    ):  # fmt: skip
        assert path in spec["paths"], path
    post = spec["paths"]["/backtest"]["post"]
    assert post["security"] == [{"bearerAuth": []}] and post["x-vietquant-role"] == "trader"
    assert {p["name"] for p in post["parameters"]} == {"async", "html"}
    assert spec["paths"]["/health"]["get"]["security"] == []
    assert set(spec["paths"]["/ws"]["get"]["x-vietquant-websocket"]["topics"]) == {"jobs", "node"}
    refs = json.dumps(spec).count("#/components/schemas/")
    assert refs and all(
        name in spec["components"]["schemas"] for name in ("Error", "Job", "RunResult")
    )


# ------------------------------------------------------------------------------------ WebSocket


def ws_connect(srv, token=TRADER, **kwargs):
    pytest.importorskip("websockets")
    from websockets.sync.client import connect

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return connect(
        f"ws://127.0.0.1:{srv.port}/ws", additional_headers=headers, open_timeout=10, **kwargs
    )


def recv_json(ws, timeout=30):
    return json.loads(ws.recv(timeout=timeout))


def test_websocket_streams_job_progress_and_result(srv):
    with ws_connect(srv) as ws, ws_connect(srv, OTHER) as stranger:
        for client in (ws, stranger):
            client.send(json.dumps({"op": "subscribe", "topics": ["jobs"]}))
            assert recv_json(client) == {"op": "subscribed", "topics": ["jobs"]}
        srv.server.gate.clear()
        status, body, _ = call(srv, "POST", "/slow")  # blocks on the gate until released
        job_id = body["job"]["id"]
        ws.send(json.dumps({"op": "subscribe", "topics": [f"jobs:{job_id}"]}))
        states, results = [], []
        while (ack := recv_json(ws)).get("op") != "subscribed":
            assert ack["topic"] == "jobs"  # progress that raced the subscription
            states.append(event_from_dict(ack["event"]).data["state"])
        assert ack["topics"] == sorted(["jobs", f"jobs:{job_id}"])
        srv.server.gate.set()
        while not results:
            message = recv_json(ws)
            event = event_from_dict(message["event"])  # runtime.events JSON form
            assert event.kind == "log" and event.data["job"] == job_id
            if message["topic"] == "jobs":
                states.append(event.data["state"])
            if "result" in message:
                results.append(message["result"])
        assert states[:1] == ["queued"] and results == [{"summary": {"slept": True}}]
        stranger.send(json.dumps({"op": "ping"}))
        assert recv_json(stranger) == {"op": "pong"}  # alice's job events never reached carol


def upgrade_status(srv, token=TRADER, origin=None, version="13"):
    """Status code of a raw WebSocket upgrade attempt (deterministic, no client library)."""
    lines = [
        "GET /ws HTTP/1.1",
        "Host: x",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {base64.b64encode(b'0123456789abcdef').decode()}",
        f"Sec-WebSocket-Version: {version}",
    ]
    if token:
        lines.append(f"Authorization: Bearer {token}")
    if origin:
        lines.append(f"Origin: {origin}")
    with socket.create_connection(("127.0.0.1", srv.port), timeout=10) as sock:
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        return int(sock.recv(64).split()[1])


def test_websocket_upgrade_auth_and_origin(srv):
    assert upgrade_status(srv, token="wrong") == 401
    assert upgrade_status(srv, token=None) == 401
    assert upgrade_status(srv, origin="https://evil.example") == 403  # cross-site upgrade
    assert upgrade_status(srv, version="8") == 426
    assert upgrade_status(srv) == 101
    assert upgrade_status(srv, token=VIEWER) == 101  # read-only role may subscribe


def test_websocket_protocol_errors(srv):
    with ws_connect(srv, VIEWER) as ws:
        ws.send(json.dumps({"op": "subscribe", "topics": ["nonsense"]}))
        assert recv_json(ws)["code"] == "invalid_topic"
        ws.send("not json")
        assert recv_json(ws)["code"] == "invalid_message"
        ws.send(json.dumps({"op": "teleport"}))
        assert recv_json(ws)["code"] == "unknown_op"
        ws.send(b"\x00")
        assert recv_json(ws)["code"] == "binary_unsupported"
        ws.send(json.dumps({"op": "subscribe", "topics": ["jobs:abc", "node"]}))
        assert recv_json(ws)["topics"] == ["jobs:abc", "node"]
        ws.send(json.dumps({"op": "unsubscribe", "topics": ["node"]}))
        assert recv_json(ws)["topics"] == ["jobs:abc"]


def test_websocket_oversized_message_closes_connection():
    pytest.importorskip("websockets")
    from websockets.exceptions import ConnectionClosed

    with BackgroundServer(make_config(ws_max_message=1000)) as small, ws_connect(small) as ws:
        ws.send("x" * 5000)
        with pytest.raises(ConnectionClosed) as exc:
            ws.recv(timeout=10)
        assert exc.value.rcvd.code == 1009


def test_extension_routes_and_topics(srv):
    with ws_connect(srv) as ws:
        ws.send(json.dumps({"op": "subscribe", "topics": ["node:alpha"]}))
        recv_json(ws)
        assert call(srv, "POST", "/nodes/alpha/echo")[1] == {"name": "alpha"}
        assert call(srv, "POST", "/nodes/alpha/echo", token=VIEWER)[0] == 403
        # published to the bare "node" topic: the node:alpha subscriber must not receive it
        ws.send(json.dumps({"op": "ping"}))
        assert recv_json(ws) == {"op": "pong"}
        ws.send(json.dumps({"op": "subscribe", "topics": ["node"]}))
        recv_json(ws)
        call(srv, "POST", "/nodes/alpha/echo")
        message = recv_json(ws)
        assert message["topic"] == "node" and event_from_dict(message["event"]).message == "hi"
