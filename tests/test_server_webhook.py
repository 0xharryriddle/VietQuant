"""TradingView-style webhook route: self-authenticating alerts, size limit, 404s, OpenAPI."""

from __future__ import annotations

import http.client
import json
import queue
import threading
import time
from collections.abc import AsyncIterator
from datetime import UTC
from decimal import Decimal

import pytest
from waiting_support import Changes

from vietquant.adapters.base import ProviderInfo
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.runtime.events import QuoteTick
from vietquant.runtime.node import TradingNode
from vietquant.runtime.webhook import sign
from vietquant.server import BackgroundServer, ServerConfig, TokenStore, hash_token
from vietquant.server.nodes import NodeSpec, node_extension

D = Decimal
TRADER = "trader-secret-token"
SECRET = "webhook-shared-secret-123"
RULES = MarketRules(
    id="t.hook",
    name="t",
    currency="USD",
    calendar=TradingCalendar("always", UTC, ()),
    ticks=TickLadder.flat("0.01"),
    fees=FeeSchedule(commission_bps=D(10)),
    allow_short=False,
)
INFO = ProviderInfo(
    name="fake", title="fake", markets=("crypto.spot",), data=True, streaming=True,
    trading=False, paper_trading=False, requires_key=False, free_tier="", terms_url="",
    docs_url="",
)  # fmt: skip


class Feed:
    info = INFO

    def __init__(self) -> None:
        self.inbox: queue.Queue[QuoteTick | None] = queue.Queue()

    def push(self) -> None:
        now = time.time_ns()
        self.inbox.put(
            QuoteTick(
                ts_event=now, ts_init=now, instrument="FAKE:A", bid=D("99.9"), bid_size=D(10),
                ask=D("100.1"), ask_size=D(10),
            )
        )  # fmt: skip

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
        pass


FEED = Feed()
CHANGES = Changes()


def paper(name, strategies):
    return {
        "name": name,
        "mode": "paper",
        "account": {"currency": "USD", "initial_cash": "100000"},
        "feeds": [{"provider": "fake", "symbols": ["A"], "channels": ["quotes"]}],
        "strategies": strategies,
    }


HOOK = {
    "name": "webhook",
    "instruments": ["FAKE:A"],
    "params": {"secret": SECRET, "venue": "FAKE", "poll_ms": 10},
}


def factory(config, **kwargs):
    return TradingNode(config, rules={"*": RULES}, provider_factory=lambda n, **o: FEED, **kwargs)


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    base = tmp_path_factory.mktemp("hook")
    specs = [
        NodeSpec("hooked", paper("hooked", [HOOK]), base),
        NodeSpec("idle", paper("idle", [HOOK]), base),  # never started
        NodeSpec("plain", paper("plain", []), base),
    ]
    config = ServerConfig(
        port=0, tokens=TokenStore.parse(f"alice:trader:{hash_token(TRADER)}"),
        rate_per_minute=100_000,
    )  # fmt: skip
    with BackgroundServer(config, extensions=[node_extension(specs, factory=factory)]) as running:
        with pytest.MonkeyPatch.context() as mp:  # every published node event wakes ``wait_for``
            CHANGES.tap(mp, running.server.hub, "publish")
            yield running


def request(srv, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        raw = response.read()
        return response.status, json.loads(raw) if raw else None
    finally:
        conn.close()


def alert(**fields):
    body = {"symbol": "A", "side": "buy", "qty": "1", "ts": int(time.time()), **fields}
    return json.dumps(body).encode()


def post(srv, name, raw, signature=None, content_type="application/json"):
    headers = {"Content-Type": content_type}
    if signature is not None:
        headers["X-VQ-Signature"] = signature
    return request(srv, "POST", f"/nodes/{name}/webhook", raw, headers)


def bearer(srv, method, path):
    return request(srv, method, path, None, {"Authorization": f"Bearer {TRADER}"})


def wait_for(predicate, what):
    return CHANGES.wait_for(predicate, what)


def started(srv):
    """The ``hooked`` node running: whichever test runs first starts it (the order is shuffled
    weekly, and the module shares one server)."""
    if bearer(srv, "GET", "/nodes/hooked")[1]["state"] != "running":
        assert bearer(srv, "POST", "/nodes/hooked/start")[0] == 202
    return srv


def test_alerts_are_accepted_only_while_the_node_runs_and_become_orders(srv):
    raw = alert(id="before")
    status, body = post(srv, "idle", raw, "sha256=" + sign(SECRET, raw))
    assert status == 503 and body["error"]["code"] == "node_not_running"

    started(srv)
    # quotes keep coming: the paper venue matches on the exchange clock, so the order fills
    # against a quote stamped after it reached the venue, not one from before
    stop = threading.Event()

    def tick() -> None:
        FEED.push()
        while not stop.wait(0.02):
            FEED.push()

    ticker = threading.Thread(target=tick, daemon=True)
    ticker.start()
    try:
        raw = alert(id="a1")
        status, body = post(srv, "hooked", raw, "sha256=" + sign(SECRET, raw))
        assert status == 200 and body["code"] == "accepted" and body["key"] == "a1"
        summary = wait_for(
            lambda: (s := bearer(srv, "GET", "/nodes/hooked")[1])["fills"] >= 1 and s, "fill"
        )
    finally:
        stop.set()
        ticker.join()
    assert summary["order_states"].get("filled", 0) >= 1

    status, again = post(srv, "hooked", raw, sign(SECRET, raw))  # bare hex, replayed key
    assert status == 409 or again["code"] == "duplicate"


def test_bad_or_missing_signature_is_refused(srv):
    started(srv)
    raw = alert(id="x1")
    for signature in (None, "sha256=" + "0" * 64, sign("another-secret-value-1", raw)):
        status, body = post(srv, "hooked", raw, signature)
        assert status in (401, 403) and body["status"] == status and body["code"]
    status, _ = post(srv, "hooked", b"{not json", sign(SECRET, b"{not json"))
    assert status == 400


def test_content_type_and_size_limits(srv):
    started(srv)
    raw = alert(id="ct")
    assert post(srv, "hooked", raw, sign(SECRET, raw), content_type="text/plain")[0] == 415
    big = b'{"symbol": "A", "pad": "' + b"x" * 17_000 + b'"}'
    status, body = post(srv, "hooked", big, sign(SECRET, big))
    assert status == 413 and body["error"]["code"] == "body_too_large"
    edge = b" " * 16_384
    assert post(srv, "hooked", edge, sign(SECRET, edge))[0] == 400  # at the limit: read, then bad


def test_unknown_node_and_node_without_webhook_are_404(srv):
    raw = alert()
    sig = sign(SECRET, raw)
    assert post(srv, "nope", raw, sig)[0] == 404
    assert post(srv, "plain", raw, sig)[0] == 404


def test_route_is_public_and_listed_in_openapi(srv):
    spec = request(srv, "GET", "/openapi.json")[1]
    op = spec["paths"]["/nodes/{name}/webhook"]["post"]
    assert op["security"] == [] and "413" in op["responses"]
    assert "401" not in op["responses"]


def test_route_absent_when_no_node_has_a_webhook(tmp_path):
    specs = [NodeSpec("plain", paper("plain", []), tmp_path)]
    config = ServerConfig(port=0, rate_per_minute=100_000)
    with BackgroundServer(config, extensions=[node_extension(specs, factory=factory)]) as bare:
        assert post(bare, "plain", alert(), "x")[0] == 404
        spec = request(bare, "GET", "/openapi.json")[1]
        assert "/nodes/{name}/webhook" not in spec["paths"]


def test_per_ip_rate_limit(tmp_path):
    specs = [NodeSpec("hooked", paper("hooked", [HOOK]), tmp_path)]
    config = ServerConfig(port=0, rate_per_minute=60, rate_burst=3)
    with BackgroundServer(config, extensions=[node_extension(specs, factory=factory)]) as lim:
        codes = [post(lim, "hooked", alert(), "bad")[0] for _ in range(6)]
        assert codes[:3] != [429] * 3 and 429 in codes[3:]
