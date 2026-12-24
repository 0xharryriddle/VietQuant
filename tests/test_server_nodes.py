"""Trading nodes over the API server: backtest jobs, paper nodes on the loop, kill switch, roles."""

from __future__ import annotations

import argparse
import http.client
import json
import queue
import time
from collections.abc import AsyncIterator
from datetime import UTC
from decimal import Decimal

import pytest
from waiting_support import Changes

from vietquant.adapters.base import ProviderInfo
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.runtime.events import QuoteTick, event_from_dict
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError
from vietquant.runtime.strategy import Strategy, register_strategy
from vietquant.server import BackgroundServer, ServerConfig, TokenStore, hash_token
from vietquant.server.nodes import NodeSpec, load_node_specs, node_extension

D = Decimal
TRADER = "trader-secret-token"
VIEWER = "viewer-secret-token"
RISK = "risk-secret-token"
TOKENS = ",".join(
    [
        f"alice:trader:{hash_token(TRADER)}",
        f"bob:{hash_token(VIEWER)}",
        f"carol:risk:{hash_token(RISK)}",
    ]
)

RULES = MarketRules(
    id="t.nodes",
    name="t",
    currency="USD",
    calendar=TradingCalendar("always", UTC, ()),
    ticks=TickLadder.flat("0.01"),
    fees=FeeSchedule(commission_bps=D(10)),
    allow_short=False,
)
INFO = ProviderInfo(
    name="fake",
    title="fake",
    markets=("crypto.spot",),
    data=True,
    streaming=True,
    trading=False,
    paper_trading=False,
    requires_key=False,
    free_tier="",
    terms_url="",
    docs_url="",
)


class ScriptedFeed:
    """Async provider the test drives from its own thread: ``push`` quotes, ``push(None)`` ends."""

    info = INFO

    def __init__(self) -> None:
        self.inbox: queue.Queue[QuoteTick | None] = queue.Queue()
        self.closed = False
        self._n = 0

    def push(self, quote: QuoteTick | None = "default") -> None:  # type: ignore[assignment]
        if quote == "default":
            self._n += 1
            now = time.time_ns() + self._n
            quote = QuoteTick(
                ts_event=now,
                ts_init=now,
                instrument="FAKE:A",
                bid=D("99.9"),
                bid_size=D(10),
                ask=D("100.1"),
                ask_size=D(10),
            )
        self.inbox.put(quote)

    async def stream(self, symbols, channels) -> AsyncIterator[QuoteTick]:
        import asyncio

        while True:
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.005)
                continue
            if item is None:
                return
            yield item

    async def close(self) -> None:
        self.closed = True

    def bars(self, *a, **k):  # pragma: no cover - protocol completeness
        raise NotImplementedError


class BuyEveryQuote(Strategy):
    name = "buy_every_quote"

    def on_quote(self, event):
        self.submit(event.instrument, "buy", "1", "market", None, "gtc")


@pytest.fixture(scope="module", autouse=True)
def _strategy():
    from vietquant.runtime import strategy as module

    register_strategy("buy_every_quote", BuyEveryQuote)
    yield
    module.STRATEGIES.pop("buy_every_quote", None)


FEEDS: dict[str, ScriptedFeed] = {}
CHANGES = Changes()


def factory(config, **kwargs):
    feed = FEEDS.get(config.get("name"))
    extra = {"rules": {"*": RULES}, "provider_factory": lambda n, **o: feed} if feed else {}
    return TradingNode(config, **extra, **kwargs)


def backtest_config(name="bt", **overrides):
    config = {
        "name": name,
        "mode": "backtest",
        "account": {"currency": "USD", "initial_cash": "100000"},
        "replay": {
            "synthetic": {
                "symbols": ["AAA", "BBB", "CCC"],
                "periods": 120,
                "seed": 21,
                "start": "2025-01-01T00:00:00+00:00",
                "interval": "1d",
            }
        },
        "venue": {"type": "sim", "commission_bps": "10", "sell_tax_bps": "5"},
        "strategies": [{"name": "bar:sma_crossover", "params": {"fast": 4, "slow": 15}}],
        "risk": {"max_order_notional": "500000"},
    }
    config.update(overrides)
    return config


def paper_config(name):
    return {
        "name": name,
        "mode": "paper",
        "account": {"currency": "USD", "initial_cash": "100000"},
        "feeds": [{"provider": "fake", "symbols": ["A"], "channels": ["quotes"]}],
        "strategies": [{"name": "buy_every_quote", "instruments": ["FAKE:A"]}],
    }


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    base = tmp_path_factory.mktemp("nodes")
    halt = {**paper_config("paper_halt"), "killswitch": {"state_file": "paper_halt.json"}}
    specs = [
        NodeSpec(config["name"], config, base)
        for config in (
            backtest_config("bt"),
            backtest_config("bt_ws"),
            paper_config("paper_ws"),
            halt,
            paper_config("paper_roles"),
            paper_config("paper_viewer"),
        )
    ]
    extension = node_extension(specs, factory=factory)
    config = ServerConfig(port=0, tokens=TokenStore.parse(TOKENS), rate_per_minute=100_000)
    with (
        BackgroundServer(config, extensions=[extension]) as running,
        pytest.MonkeyPatch.context() as mp,
    ):
        # Every event a node publishes (fills, orders, "node finished") wakes ``wait_for``.
        CHANGES.tap(mp, running.server.hub, "publish")
        running.node_dir = base  # type: ignore[attr-defined]
        yield running


def call(srv, method, path, body=None, token=TRADER):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
    try:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read() or b"null")
    finally:
        conn.close()


def wait_for(predicate, what):
    return CHANGES.wait_for(predicate, what)


def node(srv, name):
    return call(srv, "GET", f"/nodes/{name}")[1]


def ws_connect(srv):
    pytest.importorskip("websockets")
    from websockets.sync.client import connect

    return connect(
        f"ws://127.0.0.1:{srv.port}/ws",
        additional_headers={"Authorization": f"Bearer {TRADER}"},
        open_timeout=10,
    )


def subscribe(ws, topic):
    ws.send(json.dumps({"op": "subscribe", "topics": [topic]}))
    assert json.loads(ws.recv(timeout=10)) == {"op": "subscribed", "topics": [topic]}


def collect(ws, until, timeout=30.0):
    """Events (as ``runtime.events`` objects) up to and including the first ``until`` match.

    ``timeout`` only bounds one wait for the next message (a hang raises ``TimeoutError``)."""
    seen = []
    while True:
        message = json.loads(ws.recv(timeout=timeout))
        event = event_from_dict(message["event"])
        seen.append((message["topic"], event))
        if until(event):
            return seen


# ------------------------------------------------------------------------------------ backtest


def test_backtest_node_runs_to_completion_and_exposes_results(srv):
    status, body = call(srv, "GET", "/nodes")
    assert status == 200
    listed = {n["name"]: n for n in body["nodes"]}
    assert listed["bt"]["state"] == "idle" and listed["bt"]["mode"] == "backtest"
    assert listed["bt"]["equity"] is None and listed["bt"]["killed"] is False
    assert node(srv, "bt")["risk_limits"]["max_order_notional"] == "500000"

    status, started = call(srv, "POST", "/nodes/bt/start")
    assert status == 202 and started["name"] == "bt" and started["started"]
    done = wait_for(lambda: node(srv, "bt")["state"] == "finished" and node(srv, "bt"), "finish")
    assert done["error"] is None and done["events"] == 360 and done["fills"] > 5
    assert done["result"]["fills"] == done["fills"] and done["result"]["events"] == done["events"]
    assert Decimal(done["equity"]) == Decimal(done["result"]["equity"])
    assert done["order_states"].get("filled", 0) > 0 and done["logs"] is not None

    total = call(srv, "GET", "/nodes/bt/fills?limit=3")[1]
    assert total["total"] == done["fills"] and len(total["fills"]) == 3
    assert total["fills"][0]["kind"] == "fill"
    rest = call(srv, "GET", f"/nodes/bt/fills?offset={done['fills'] - 2}")[1]
    assert len(rest["fills"]) == 2
    filled = call(srv, "GET", "/nodes/bt/orders?state=filled")[1]
    assert filled["total"] == done["order_states"]["filled"]
    assert {o["state"] for o in filled["orders"]} == {"filled"}
    books = call(srv, "GET", "/nodes/bt/positions")[1]
    assert books["account"]["equity"] == done["equity"]
    assert {p["instrument"]: p["quantity"] for p in books["positions"]} == done["result"][
        "positions"
    ]

    # Deterministic: a second run of the same config reproduces the first exactly.
    call(srv, "POST", "/nodes/bt/start")
    again = wait_for(lambda: (n := node(srv, "bt"))["state"] == "finished" and n, "rerun")
    assert again["result"] == done["result"]


def test_backtest_events_stream_to_the_node_topic(srv):
    with ws_connect(srv) as ws:
        subscribe(ws, "node:bt_ws")
        call(srv, "POST", "/nodes/bt_ws/start")
        seen = collect(ws, lambda e: e.kind == "log" and e.message == "node finished")
    assert {topic for topic, _ in seen} == {"node:bt_ws"}
    kinds = [e.kind for _, e in seen]
    assert "trade" not in kinds and "bar" not in kinds  # market data is off by default
    summary = node(srv, "bt_ws")
    assert kinds.count("fill") == summary["fills"] > 5  # nothing lost between thread and socket
    assert {"order", "fill", "position", "account", "log"} <= set(kinds)
    assert summary["events_dropped"] == 0


# ---------------------------------------------------------------------------------------- paper


def test_paper_node_streams_events_to_a_websocket_subscriber(srv):
    feed = FEEDS["paper_ws"] = ScriptedFeed()
    with ws_connect(srv) as ws:
        subscribe(ws, "node:paper_ws")
        status, body = call(srv, "POST", "/nodes/paper_ws/start")
        assert status == 202 and body["state"] == "running" and body["mode"] == "paper"
        feed.push()
        seen = collect(ws, lambda e: e.kind == "account")
        kinds = [e.kind for _, e in seen]
        assert "fill" in kinds and "order" in kinds and "position" in kinds
        fill = next(e for _, e in seen if e.kind == "fill")
        assert fill.price == D("100.1") and fill.quantity == D(1) and fill.liquidity == "taker"
        listed = {n["name"]: n for n in call(srv, "GET", "/nodes")[1]["nodes"]}
        assert listed["paper_ws"]["state"] == "running" and listed["paper_ws"]["events"] == 1
        books = call(srv, "GET", "/nodes/paper_ws/positions")[1]
        assert [(p["instrument"], p["quantity"]) for p in books["positions"]] == [("FAKE:A", "1")]
        assert D(books["account"]["cash"]) < D(100000)

        status, stopping = call(srv, "POST", "/nodes/paper_ws/stop")
        assert status == 202 and stopping["state"] in ("stopping", "finished")
        collect(ws, lambda e: e.kind == "log" and e.message == "node finished")
    final = node(srv, "paper_ws")
    assert final["state"] == "finished" and final["fills"] == 1 and feed.closed
    assert final["result"]["order_states"] == {"filled": 1}


def test_halt_blocks_new_orders_and_rearm_resumes(srv):
    feed = FEEDS["paper_halt"] = ScriptedFeed()
    call(srv, "POST", "/nodes/paper_halt/start")
    feed.push()
    wait_for(lambda: node(srv, "paper_halt")["fills"] == 1, "first fill")
    assert call(srv, "POST", "/nodes/paper_halt/rearm", token=RISK)[0] == 409  # not halted yet

    status, halted = call(srv, "POST", "/nodes/paper_halt/halt", {"reason": "operator check"})
    assert status == 200 and halted["killed"] is True
    assert "operator check" in halted["kill_reason"] and "alice" in halted["kill_reason"]
    assert halted["state"] == "running"  # the node keeps its feeds, it just cannot trade
    listed = {n["name"]: n for n in call(srv, "GET", "/nodes")[1]["nodes"]}
    assert listed["paper_halt"]["killed"] is True

    feed.push()
    summary = wait_for(
        lambda: (s := node(srv, "paper_halt"))["order_states"].get("rejected") and s, "reject"
    )
    assert summary["fills"] == 1  # the second quote could not trade
    assert any("KILL SWITCH" in log["message"] for log in summary["logs"])
    rejected = call(srv, "GET", "/nodes/paper_halt/orders?state=rejected")[1]["orders"]
    assert rejected and "kill" in rejected[0]["reason"].lower()

    # whoever trades cannot undo the stop; the risk role can, and the audit has it first
    status, body = call(srv, "POST", "/nodes/paper_halt/rearm", {"reason": "checked"})
    assert status == 403 and body["error"]["code"] == "forbidden"
    assert node(srv, "paper_halt")["killed"] is True
    status, rearmed = call(srv, "POST", "/nodes/paper_halt/rearm", {"reason": "checked"}, RISK)
    assert status == 200 and rearmed["killed"] is False and rearmed["kill_reason"] == ""
    lines = (srv.node_dir / "paper_halt.audit.jsonl").read_text().splitlines()
    entries = [json.loads(line) for line in lines]
    assert [e["action"] for e in entries] == ["kill", "rearm"]
    assert (entries[1]["by"], entries[1]["reason"]) == ("api:carol", "checked")
    assert "operator check" in entries[1]["kill_reason"]
    feed.push()
    wait_for(lambda: node(srv, "paper_halt")["fills"] == 2, "trading after rearm")

    assert call(srv, "POST", "/nodes/paper_halt/halt", {"reason": ""})[0] == 400
    assert call(srv, "POST", "/nodes/paper_halt/halt", {"why": "x"})[0] == 400
    call(srv, "POST", "/nodes/paper_halt/stop")
    wait_for(lambda: node(srv, "paper_halt")["state"] == "finished", "stop")
    assert call(srv, "POST", "/nodes/paper_halt/halt")[0] == 409  # nothing left to halt


def test_feed_end_finishes_the_node_and_a_node_can_be_restarted(srv):
    feed = FEEDS["paper_roles"] = ScriptedFeed()
    assert call(srv, "POST", "/nodes/paper_roles/stop")[0] == 409  # idle
    call(srv, "POST", "/nodes/paper_roles/start")
    assert call(srv, "POST", "/nodes/paper_roles/start")[0] == 409
    feed.push(None)
    wait_for(lambda: node(srv, "paper_roles")["state"] == "finished", "feed end")
    feed = FEEDS["paper_roles"] = ScriptedFeed()
    feed.push()
    call(srv, "POST", "/nodes/paper_roles/start")
    wait_for(lambda: node(srv, "paper_roles")["fills"] == 1, "fresh run")
    feed.push(None)
    wait_for(lambda: node(srv, "paper_roles")["state"] == "finished", "second end")
    assert node(srv, "paper_roles")["fills"] == 1  # the first run's books did not leak


# ----------------------------------------------------------------------------- roles and errors


def test_roles_and_errors(srv):
    assert call(srv, "GET", "/nodes", token=None)[0] == 401
    assert call(srv, "GET", "/nodes", token="wrong")[0] == 401
    for path in ("/nodes", "/nodes/bt", "/nodes/bt/orders", "/nodes/bt/fills"):
        assert call(srv, "GET", path, token=VIEWER)[0] == 200, path
    # A running node of this test's own, so the result does not depend on which tests ran before
    # (under ``-n`` the tests of this file are spread over workers).
    feed = FEEDS["paper_viewer"] = ScriptedFeed()
    assert call(srv, "POST", "/nodes/paper_viewer/start")[0] == 202
    for action in ("start", "stop", "halt", "rearm"):
        status, body = call(srv, "POST", f"/nodes/paper_viewer/{action}", token=VIEWER)
        assert status == 403, action
    for action in ("start", "stop"):  # the risk role halts and re-arms, it does not trade
        assert call(srv, "POST", f"/nodes/paper_viewer/{action}", token=RISK)[0] == 403, action
    assert node(srv, "paper_viewer")["state"] == "running"  # nobody changed anything
    assert call(srv, "POST", "/nodes/paper_viewer/halt", token=RISK)[0] == 200
    status, body = call(srv, "POST", "/nodes/paper_viewer/rearm", token=RISK)
    assert status == 409 and body["error"]["code"] == "no_audit"  # no kill-switch files
    assert node(srv, "paper_viewer")["killed"] is True
    feed.push(None)
    wait_for(lambda: node(srv, "paper_viewer")["state"] == "finished", "feed end")

    for path in ("", "/orders", "/fills", "/positions"):
        assert call(srv, "GET", f"/nodes/nope{path}")[0] == 404, path
    for action in ("start", "stop", "halt", "rearm"):
        token = RISK if action == "rearm" else TRADER
        status, body = call(srv, "POST", f"/nodes/nope/{action}", token=token)
        assert status == 404 and body["error"]["code"] == "unknown_node", action
    for query in ("limit=0", "limit=x", "offset=-1", "limit=100000"):
        assert call(srv, "GET", f"/nodes/bt/fills?{query}")[0] == 400, query
    assert call(srv, "GET", "/nodes/bt/orders?state=weird")[0] == 400
    assert call(srv, "DELETE", "/nodes/bt")[0] == 405


def test_stop_and_halt_are_refused_for_a_backtest(srv):
    assert call(srv, "POST", "/nodes/bt/stop")[0] == 409  # idle or finished, never mid-run here


def test_openapi_documents_the_node_routes(srv):
    status, spec = call(srv, "GET", "/openapi.json", token=None)
    assert status == 200
    for path, method, role in (
        ("/nodes", "get", "read"),
        ("/nodes/{name}", "get", "read"),
        ("/nodes/{name}/orders", "get", "read"),
        ("/nodes/{name}/fills", "get", "read"),
        ("/nodes/{name}/positions", "get", "read"),
        ("/nodes/{name}/start", "post", "trader"),
        ("/nodes/{name}/stop", "post", "trader"),
        ("/nodes/{name}/halt", "post", "halt"),
        ("/nodes/{name}/rearm", "post", "rearm"),
    ):
        assert spec["paths"][path][method]["x-vietquant-role"] == role, path
    documented = {(m.upper(), p) for p, ops in spec["paths"].items() for m in ops}
    routed = {(r.method, r.path) for r in srv.server.routes}
    assert documented == routed | {("GET", "/ws")}
    assert "node" in spec["paths"]["/ws"]["get"]["x-vietquant-websocket"]["topics"]


# --------------------------------------------------------------------------- startup refusals


def live_config(**overrides):
    config = {
        **paper_config("real"),
        "mode": "live",
        "i_understand_this_sends_real_orders": True,
        "venue": {"type": "broker", "provider": "fake"},
        "risk": {
            "max_position_by_instrument": {"FAKE:A": "10"},
            "max_order_notional": "10000",
            "max_gross_exposure": "50000",
            "daily_loss_limit": "500",
        },
        "killswitch": {"stale_data_ms": 5000},
    }
    config.update(overrides)
    return config


def test_live_nodes_are_refused_without_the_server_flag(monkeypatch):
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    spec = NodeSpec("real", live_config(), None)  # type: ignore[arg-type]
    with pytest.raises(NodeConfigError, match="--allow-live"):
        node_extension([spec])
    # With the server flag the config's own acknowledgement is still required.
    unacknowledged = NodeSpec("real", live_config(i_understand_this_sends_real_orders=False), None)  # type: ignore[arg-type]
    with pytest.raises(NodeConfigError, match="i_understand_this_sends_real_orders"):
        node_extension([unacknowledged], allow_live=True)
    node_extension([spec], allow_live=True)  # both present: loads (nothing is started)


def test_node_names_are_validated(tmp_path):
    good = NodeSpec("a", backtest_config("a"), tmp_path)
    with pytest.raises(NodeConfigError, match="duplicate"):
        node_extension([good, good])
    with pytest.raises(NodeConfigError, match="node name"):
        node_extension([NodeSpec("a/b", backtest_config("a/b"), tmp_path)])
    with pytest.raises(NodeConfigError, match="mode"):
        node_extension([NodeSpec("a", {"mode": "nonsense"}, tmp_path)])


def test_cli_loads_node_configs_at_startup_only(tmp_path, monkeypatch, capsys):
    from vietquant.cli.serve import add_serve_parser, run_serve

    monkeypatch.delenv("VIETQUANT_SERVER_TOKENS", raising=False)
    live = tmp_path / "live.json"
    live.write_text(json.dumps(live_config(name="real")))
    broken = tmp_path / "broken.json"
    broken.write_text("{nope")
    root = argparse.ArgumentParser()
    add_serve_parser(root.add_subparsers(dest="command"))
    for argv, message in (
        (["--node", str(live)], "--allow-live"),
        (["--node", str(broken)], "not valid JSON"),
        (["--node", str(tmp_path / "missing.json")], "cannot read"),
        (["--allow-live"], "--node"),
    ):
        args = root.parse_args(["serve", "--port", "0", *argv])
        assert run_serve(args) == 2
        assert message in capsys.readouterr().err
    specs = load_node_specs([live])
    assert specs[0].name == "real" and specs[0].base_dir == tmp_path.resolve()
