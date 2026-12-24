"""A node restarts after its order was filled in part while no node ran, then the rest fills.

The node seeds its ledger from the broker's positions at start, so those positions hold what
filled while it was down; every broker adapter must report the later fills so that the runtime
books only them.  Each case below runs two nodes on the same state directory over one venue
(``FakeBroker``'s positions, cash and open orders) whose order reports come from the adapter's
own decoding of what its stream sends, after the adapter's own ``restore_orders``.
"""

from __future__ import annotations

import asyncio
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest
from test_adapters_vn import ICT, SECRET, Http, fixture
from test_runtime_reconcile import FakeBroker, FakeFeed, drive, factory, node_config, quote, until

from vietquant.adapters import alpaca, binance, binance_usdm, dnse, hyperliquid, oanda, ssi
from vietquant.adapters import hyperliquid_wire as hl_wire
from vietquant.adapters.base import OrderRequest
from vietquant.core.domain import Side
from vietquant.markets.crypto import spot_for
from vietquant.runtime.events import Event, OrderEvent, OrderState
from vietquant.runtime.node import TradingNode

# Buy 100 at a limit of 100: 60 fill at 100 while no node runs, 40 at 101 after the restart.
CASH = D(1_000_000)
AFTER_RESTART = CASH - 60 * 100  # the broker's cash when the second node reads it
AFTER_ALL = AFTER_RESTART - 40 * 101
SPOT = spot_for("0.01", "1", taker_bps=0)  # cash pays for what is bought; no modelled fee


@dataclass(frozen=True)
class Case:
    """One broker: its instrument and venue order id, how to build the adapter (``make``, after
    ``install`` patched its network), and what its stream sends once the order filled 60 at
    ``down`` (ns, before the restart) and 40 at ``later`` (ns, after it).  ``decode`` turns one
    message into events the way the adapter's stream does."""

    name: str
    instrument: str
    venue_id: str
    make: Callable[[], Any]
    messages: Callable[[str, int, int], list[Any]]
    decode: Callable[[Any, Any, int], Any]
    install: Callable[[pytest.MonkeyPatch, int, int], None] = lambda *_: None


def _iso(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, UTC).isoformat().replace("+00:00", "Z")


def _drain(adapter: Any) -> list[Event]:
    out: list[Event] = []
    while not adapter._queue.empty():
        out.append(adapter._queue.get_nowait())
    return out


async def _handled(adapter: Any, message: Any, _: int) -> list[Event]:
    adapter._handle(message)
    return _drain(adapter)


async def _awaited(adapter: Any, message: Any, now: int) -> list[Event]:
    return list(await adapter._map_update(message, now))


async def _called(function: Callable[[Any, int], list[Event]], message: Any, now: int) -> Any:
    return function(message, now)


def _hl_fill(cid: str, size: str, price: str, at: int, tid: int) -> dict[str, Any]:
    return {"coin": "BTC", "px": price, "sz": size, "side": "B", "time": at // 1_000_000,
            "oid": 4242, "crossed": False, "fee": "0", "tid": tid,
            "cloid": hl_wire.cloid_for(cid)}  # fmt: skip


def _hl_messages(cid: str, down: int, later: int) -> list[Any]:
    user = "0x" + "11" * 20
    before, after = _hl_fill(cid, "60", "100", down, 1), _hl_fill(cid, "40", "101", later, 2)
    return [  # the snapshot a new subscription starts with, then the later fill
        {"channel": "userFills", "data": {"isSnapshot": True, "user": user, "fills": [before]}},
        {"channel": "userFills", "data": {"isSnapshot": False, "user": user, "fills": [after]}},
    ]


def _binance_report(cid: str, later: int) -> dict[str, Any]:
    return {"e": "executionReport", "E": later // 1_000_000, "s": "BTCUSDT", "c": cid,
            "S": "BUY", "o": "LIMIT", "f": "GTC", "q": "100", "p": "100", "x": "TRADE",
            "X": "FILLED", "i": 5151, "l": "40", "z": "100", "L": "101", "n": "0", "N": None,
            "T": later // 1_000_000, "t": 2, "m": False, "r": "NONE"}  # fmt: skip


def _usdm_update(cid: str, later: int) -> dict[str, Any]:
    ms = later // 1_000_000
    order = {"s": "BTCUSDT", "c": cid, "S": "BUY", "o": "LIMIT", "f": "GTC", "q": "100",
             "p": "100", "x": "TRADE", "X": "FILLED", "i": 6161, "l": "40", "z": "100",
             "L": "101", "n": "0", "N": "USDT", "T": ms, "t": 2, "m": False}  # fmt: skip
    return {"e": "ORDER_TRADE_UPDATE", "E": ms, "T": ms, "o": order}


def _oanda_fill(cid: str, later: int) -> dict[str, Any]:
    return {"type": "ORDER_FILL", "id": "9002", "time": _iso(later), "clientOrderID": cid,
            "orderID": "7171", "instrument": "EUR_USD", "units": "40", "price": "101",
            "commission": "0"}  # fmt: skip


def _alpaca_fill(cid: str, later: int) -> dict[str, Any]:
    order = {"id": "a-1", "client_order_id": cid, "symbol": "AAPL", "side": "buy", "qty": "100",
             "filled_qty": "100", "type": "limit", "limit_price": "100",
             "time_in_force": "gtc"}  # fmt: skip
    return {"stream": "trade_updates",
            "data": {"event": "fill", "timestamp": _iso(later), "price": "101", "qty": "40",
                     "execution_id": "x-2", "order": order}}  # fmt: skip


def _ssi_match(cid: str, later: int) -> dict[str, Any]:
    stamp = datetime.fromtimestamp(later / 1e9, ICT).strftime("%Y/%m/%d %H:%M:%S")
    return {"channel": "TRADING",
            "data": {"eventType": "orderMatchEvent", "notifyId": 2, "clientRequestId": cid,
                     "orderId": "ORD1", "symbol": "VNM", "side": "B", "accountNo": "0901351",
                     "matchPrice": "101", "matchQty": 40, "matchTime": stamp}}  # fmt: skip


def _ssi_install(monkeypatch: pytest.MonkeyPatch, down: int, later: int) -> None:
    monkeypatch.setenv("SSI_API_KEY", "ssi-key")
    monkeypatch.setenv("SSI_API_SECRET", SECRET)
    monkeypatch.setenv("SSI_ACCOUNT", "0901351")
    rest = fixture("ssi_rest")
    routes = {
        ("POST", "/api/v3/auth/token"): rest["token_far"],
        ("GET", "/api/v3/data/securitiesByBoard"): [rest["securities_by_board"]],
    }
    monkeypatch.setattr(ssi, "request", Http(routes))


def _dnse_update(status: str, filled: int, average: str, at: int) -> dict[str, Any]:
    return {"id": 77, "symbol": "FPT", "side": "NB", "orderType": "LO", "price": 100,
            "quantity": 100, "orderStatus": status, "fillQuantity": filled,
            "averagePrice": average, "modifiedDate": _iso(at)}  # fmt: skip


def _dnse_messages(cid: str, down: int, later: int) -> list[Any]:
    return [{"T": "do", "order": _dnse_update("Filled", 100, "100.4", later)}]


def _dnse_install(monkeypatch: pytest.MonkeyPatch, down: int, later: int) -> None:
    monkeypatch.setenv("DNSE_API_KEY", "test-key")
    monkeypatch.setenv("DNSE_API_SECRET", SECRET)
    updates = [  # 60 at 100, then 40 at 101: the average of 100 is 10,040 / 100
        _dnse_update("New", 0, "0", down - 1_000_000_000),
        _dnse_update("PartiallyFilled", 60, "100", down),
        _dnse_update("Filled", 100, "100.4", later),
    ]
    history = {**updates[-1], "reports": updates}
    routes = {("GET", "/accounts/0001000115/executions/77"): history}
    monkeypatch.setattr(dnse, "request", Http(routes))


CASES = [
    Case("hyperliquid", "HYPERLIQUID:BTC", "4242", hyperliquid.HyperliquidBroker, _hl_messages,
         lambda a, m, now: _called(a._ufeed.feed, m, now)),
    Case("binance-spot", "BINANCE:BTCUSDT", "5151", binance.BinanceTestnetBroker,
         lambda cid, down, later: [{"event": _binance_report(cid, later)}], _handled),
    Case("binance-usdm", "BINANCE_USDM:BTCUSDT", "6161", binance_usdm.BinanceUsdmBroker,
         lambda cid, down, later: [_usdm_update(cid, later)], _handled),
    Case("oanda", "OANDA:EUR_USD", "7171", oanda.OandaPracticeBroker,
         lambda cid, down, later: [_oanda_fill(cid, later)],
         lambda a, m, now: _called(a.transaction_events, m, now)),
    Case("alpaca", "ALPACA:AAPL", "a-1", lambda: None,
         lambda cid, down, later: [_alpaca_fill(cid, later)],
         lambda a, m, now: _called(alpaca.trade_update_events, m, now)),
    Case("ssi", "HOSE:VNM", "ORD1", lambda: ssi.SsiBroker("0901351"),
         lambda cid, down, later: [_ssi_match(cid, later)], _awaited, _ssi_install),
    Case("dnse", "HOSE:FPT", "77", lambda: dnse.DnseBroker("0001000115", loan_package_id=1),
         _dnse_messages, _awaited, _dnse_install),
]  # fmt: skip


class Restarted(FakeBroker):
    """The venue of one order, reported through a real adapter: the venue takes the order
    under the case's venue order id, ``restore_orders`` goes to the adapter, and
    :meth:`deliver` passes one stream message through the adapter's decoding."""

    def __init__(self, case: Case) -> None:
        super().__init__(cash=str(CASH))
        self.case = case
        self.adapter = case.make()

    def restore_orders(self, orders: Any) -> None:
        hook = getattr(self.adapter, "restore_orders", None)
        if hook is not None:
            hook(orders)

    async def submit(self, order: OrderRequest) -> None:
        self.submitted.append(order)
        now = time.time_ns()
        accepted = OrderEvent(
            ts_event=now, ts_init=now, client_order_id=order.client_order_id,
            instrument=order.instrument, state=OrderState.ACCEPTED, side=order.side,
            quantity=order.quantity, order_type=order.order_type, price=order.price,
            venue_order_id=self.case.venue_id,
        )  # fmt: skip
        self.resting[order.client_order_id] = accepted
        self._out.put_nowait(accepted)

    async def deliver(self, message: Any) -> None:
        for event in await self.case.decode(self.adapter, message, time.time_ns()):
            self._out.put_nowait(event)


def restart_node(base: Path, broker: Restarted) -> TradingNode:
    """A testnet node on ``base`` that leaves its orders at the broker when it stops (as a
    crash would) and reconciles positions every 0.1 s (a difference kills it)."""
    node = TradingNode(
        node_config(
            reconcile={"interval_s": 0.1, "recheck_s": 0.1},
            run={"duration_s": 20, "cancel_on_shutdown": False},
        ),
        base_dir=base,
        rules={"*": SPOT},
        provider_factory=factory(FakeFeed([quote(), 30.0]), **{"fake-broker": broker}),
    )
    node._slots[0].venue._delays = (0, 0)
    return node


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_a_restart_books_only_the_fills_the_broker_positions_do_not_hold(
    case: Case, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broker = Restarted(case)
    live, crashed = tmp_path / "live", tmp_path / "crashed"
    live.mkdir()
    first = restart_node(live, broker)
    ids: list[str] = []

    async def place_then_crash() -> None:
        rt = first.runtime
        cid = rt.submit_order("s", case.instrument, Side.BUY, D(100), "limit", D(100), "gtc")
        ids.append(cid)
        await until(lambda: rt.oms.get(cid).state is OrderState.ACCEPTED)
        shutil.copytree(live, crashed)  # what the disk holds if the process dies now

    with asyncio.Runner() as runner:  # the venue and its event queue outlive the first node
        runner.run(drive(first, place_then_crash))
        (cid,) = ids
        down, later = time.time_ns(), time.time_ns() + 2_000_000_000
        broker.set_position(case.instrument, "60", "100")  # filled while no node runs
        broker.cash = AFTER_RESTART
        case.install(monkeypatch, down, later)
        broker.adapter = case.make()  # the second node is a new process
        second = restart_node(crashed, broker)
        rt = second.runtime

        async def restart_then_fill() -> None:
            assert rt.accounting.quantity(case.instrument) == 60
            assert rt.accounting.cash == AFTER_RESTART
            *at_start, last = case.messages(cid, down, later)
            for message in at_start:
                await broker.deliver(message)
            broker.set_position(case.instrument, "100", "100.4")
            broker.cash = AFTER_ALL
            del broker.resting[cid]
            await broker.deliver(last)
            await until(lambda: rt.accounting.quantity(case.instrument) != 60)
            await asyncio.sleep(0.05)  # anything booked twice would arrive by now
            assert rt.accounting.quantity(case.instrument) == 100
            assert rt.accounting.cash == AFTER_ALL
            checks = rt.reconciler.checks
            await until(lambda: rt.reconciler.checks >= checks + 3)
            assert not rt.risk.killed, rt.risk.kill_reason

        runner.run(drive(second, restart_then_fill))
