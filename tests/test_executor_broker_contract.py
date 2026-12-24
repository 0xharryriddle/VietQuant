"""What an executor or a plain strategy sends, every shipped broker takes: a position
executor's market, limit and post-only entries, its reduce-only take profit and its reduce-only
market close, and a plain strategy's market and limit orders with the default time in force,
either pass the adapter's own request building unchanged in meaning (market or limit, post-only,
reduce-only where the broker enforces it) or are refused by the runtime before they reach the
broker, with the reason.  Where the broker has no market order (UPCoM through SSI and DNSE) an
executor's market order is a limit at the far end of the day's band.  The runtime answers for
each broker from its real ``ProviderInfo``; the adapters build their requests without network
(Hyperliquid through its fake transport)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import NamedTuple

import pytest
from test_adapters_hyperliquid import (  # noqa: F401  (http and keyed are fixtures)
    RESTING,
    _connected,
    _pending,
    _run,
    _with,
    http,
    keyed,
)
from test_runtime_reconcile import StubVenue
from test_watched_exits import ict

from vietquant import markets
from vietquant.adapters import (
    alpaca,
    binance,
    binance_usdm,
    binance_usdm_wire,
    dnse,
    list_providers,
    oanda,
    provider_info,
    ssi,
)
from vietquant.adapters import hyperliquid as hl
from vietquant.adapters.base import OrderRequest, ProviderInfo
from vietquant.backtest.executors import Barriers, PositionConfig
from vietquant.core.domain import Side, to_ns
from vietquant.markets.base import MarketRules
from vietquant.runtime.events import (
    FillEvent,
    InstrumentStatus,
    OrderEvent,
    OrderState,
    StatusEvent,
    TradeTick,
    split_instrument,
)
from vietquant.runtime.executors import RuntimeExecutorStrategy
from vietquant.runtime.kernel import Runtime

D = Decimal
NS = 1_000_000_000
US_OPEN = to_ns(datetime(2026, 3, 9, 14, 30, tzinfo=UTC))  # Monday, 10:30 in New York


class Sent(NamedTuple):
    """What the adapter's request asks the venue for."""

    market: bool
    post_only: bool
    reduce_only: bool


@dataclass(frozen=True)
class Broker:
    info: ProviderInfo
    instrument: str
    market: str  # market id of the rules (Hyperliquid: the adapter's own rules)
    start: int  # a moment of continuous trading
    price: str  # the entry's fill price
    quantity: str
    limit: str  # a limit entry under the market
    band: tuple[str, str] | None = None  # the day's (floor, ceiling), sent as a status

    @property
    def at_band(self) -> bool:
        """Whether the broker has no market order for the instrument."""
        return split_instrument(self.instrument)[0] in self.info.limit_only


VN_BAND = ("17000", "23000")
BROKERS = {
    "ssi-trading": Broker(
        ssi.SsiBroker.info, "HOSE:AAA", "vn.hose", ict(9, 10), "20000", "100", "19900", VN_BAND
    ),
    "ssi-trading upcom": Broker(
        ssi.SsiBroker.info, "UPCOM:BBB", "vn.upcom", ict(9, 10), "20000", "100", "19900", VN_BAND
    ),
    "dnse-trading": Broker(
        dnse.DnseBroker.info, "HOSE:AAA", "vn.hose", ict(9, 10), "20000", "100", "19900", VN_BAND
    ),
    "dnse-trading upcom": Broker(
        dnse.DnseBroker.info, "UPCOM:BBB", "vn.upcom", ict(9, 10), "20000", "100", "19900", VN_BAND
    ),
    "binance-testnet": Broker(
        binance.BinanceTestnetBroker.info,
        "BINANCE:BTCUSDT",
        "crypto.spot",
        US_OPEN,
        "47044.5",
        "0.001",
        "46000",
    ),
    "binance-usdm-testnet": Broker(
        binance_usdm.BinanceUsdmBroker.info,
        "BINANCE_USDM:BTCUSDT",
        "crypto.perp",
        US_OPEN,
        "47044.5",
        "0.001",
        "46000",
    ),
    "hyperliquid-testnet": Broker(
        hl.HyperliquidBroker.info, "HYPERLIQUID:BTC", "", US_OPEN, "47044.5", "0.001", "46000"
    ),
    "oanda-practice": Broker(
        oanda.OandaPracticeBroker.info,
        "OANDA:EUR_USD",
        "fx.spot",
        US_OPEN,
        "1.08345",
        "1000",
        "1.08",
    ),
    "alpaca-paper": Broker(
        alpaca.AlpacaPaperBroker.info, "ALPACA:AAPL", "us.equity", US_OPEN, "201.37", "3", "199.5"
    ),
}
CASES = {
    "market entry": Sent(market=True, post_only=False, reduce_only=False),
    "limit entry": Sent(market=False, post_only=False, reduce_only=False),
    "post-only entry": Sent(market=False, post_only=True, reduce_only=False),
    "take profit": Sent(market=False, post_only=False, reduce_only=True),
    "market close": Sent(market=True, post_only=False, reduce_only=True),
    "plain market": Sent(market=True, post_only=False, reduce_only=False),
    "plain limit": Sent(market=False, post_only=False, reduce_only=False),
}
# what the runtime refuses before the broker sees it, and the start of its reason
REFUSED = (
    {
        (name, "post-only entry"): f"post-only orders are not taken by the broker of {b.instrument}"
        for name, b in BROKERS.items()
        if not b.info.post_only
    }
    | {
        (name, "plain limit"): (
            f"time in force 'day' is not taken by the broker of {b.instrument}, which takes "
            f"{', '.join(b.info.time_in_force)} only: use tif='gtc'"
        )
        for name, b in BROKERS.items()
        if b.info.time_in_force and "day" not in b.info.time_in_force
    }
    | {
        (name, "plain market"): f"market orders are not taken by the broker of {b.instrument}: "
        for name, b in BROKERS.items()
        if b.at_band
    }
)


# -- the adapters' own request building ------------------------------------------------------


def _ssi(order: OrderRequest) -> Sent:
    _, body = ssi.build_order(order, account_no="0001234567", device_id="vietquant")
    return Sent(body["orderType"] != "LO", False, False)


def _dnse(order: OrderRequest) -> Sent:
    _, body = dnse.build_order(order, loan_package_id=1)
    return Sent(body["orderType"] != "LO", False, False)


def _binance(order: OrderRequest) -> Sent:
    params = binance.order_params(order)
    return Sent(params["type"] == "MARKET", params["type"] == "LIMIT_MAKER", False)


def _binance_usdm(order: OrderRequest) -> Sent:
    params = binance_usdm_wire.order_params(order)
    return Sent(
        params["type"] == "MARKET",
        params.get("timeInForce") == "GTX",
        params.get("reduceOnly") == "true",
    )


def _oanda(order: OrderRequest) -> Sent:
    body = oanda.build_order(order)["order"]
    return Sent(body["type"] == "MARKET", False, False)


def _alpaca(order: OrderRequest) -> Sent:
    body = alpaca.build_order(order)
    return Sent(body["type"] == "market", False, False)


BUILDERS: dict[str, Callable[[OrderRequest], Sent]] = {
    "ssi-trading": _ssi,
    "dnse-trading": _dnse,
    "binance-testnet": _binance,
    "binance-usdm-testnet": _binance_usdm,
    "oanda-practice": _oanda,
    "alpaca-paper": _alpaca,
}


def _hyperliquid(
    monkeypatch: pytest.MonkeyPatch, transport: object
) -> tuple[MarketRules, Callable[[OrderRequest], Sent]]:
    """The adapter's own rules for BTC, and a submit through the fake transport (a market order
    is an IOC limit beyond the mid, as the official SDK sends it)."""

    def build(order: OrderRequest) -> Sent:
        broker, _ = _connected(monkeypatch)
        transport.exchange_replies = [RESTING]  # type: ignore[attr-defined]

        async def submit() -> list[object]:
            await broker.submit(order)
            return _pending(broker)

        events = _run(_with(broker, submit))
        refused = [
            e.reason for e in events if isinstance(e, OrderEvent) and e.state is OrderState.REJECTED
        ]
        if refused:
            raise ValueError(refused[0])
        payload = transport.exchange_calls()[-1]  # type: ignore[attr-defined]
        (wire_order,) = payload["action"]["orders"]
        tif = wire_order["t"]["limit"]["tif"]
        return Sent(tif == "Ioc", tif == "Alo", wire_order["r"])

    return hl.HyperliquidData(network="testnet").rules("BTC"), build


# -- a runtime that answers as the node does for that broker ----------------------------------


def _drive(broker: Broker, rules: MarketRules, case: str) -> tuple[OrderRequest | None, str]:
    """Run a plain order, or a long position executor (stop and take profit 5% away), to the
    order of ``case``.  Returns that order as the broker gets it, or ``None`` and the reason
    when the runtime refused it before the broker."""
    info = broker.info
    venue = StubVenue()
    rt = Runtime(
        rules={"*": rules},
        venue=venue,
        initial_cash=D(10**12),
        currency=rules.currency,
        order_prefix="VQ0123abcd",  # a node's prefix: VQ and 8 hex digits
    )
    rt.risk.native_reduce_only = lambda _instrument: info.reduce_only
    rt.risk.venue_holds = lambda _instrument, kind: kind in info.conditional_orders
    rt.risk.holds_exits = lambda _instrument: False
    rt.risk.venue_tifs = lambda _instrument: info.time_in_force
    rt.risk.venue_post_only = lambda _instrument: info.post_only
    rt.risk.venue_market_orders = lambda instrument: (
        split_instrument(instrument)[0] not in info.limit_only
    )
    strategy = rt.add_strategy(RuntimeExecutorStrategy("ex", (broker.instrument,)))
    rt.start(broker.start)

    def day_band() -> None:  # the day's band, as the broker's feed sends it
        if broker.band is not None:
            now = rt.clock.now_ns
            floor, ceiling = (D(p) for p in broker.band)
            rt.process(
                [
                    StatusEvent(
                        ts_event=now,
                        ts_init=now,
                        instrument=broker.instrument,
                        status=InstrumentStatus.TRADING,
                        floor=floor,
                        ceiling=ceiling,
                    )
                ]
            )

    day_band()
    sent = venue.submitted
    if case.startswith("plain"):  # the default time in force of Strategy.submit
        kind = case.removeprefix("plain ")
        price = D(broker.limit) if kind == "limit" else None
        cid = strategy.submit(broker.instrument, Side.BUY, D(broker.quantity), kind, price)
        return (sent[0] if sent else None), rt.oms.get(cid).reason
    entry = {"limit entry": "limit", "post-only entry": "limit_maker"}.get(case, "market")
    executor = strategy.start(
        PositionConfig(
            broker.instrument,
            "buy",
            D(broker.quantity),
            entry=entry,
            entry_price=None if entry == "market" else D(broker.limit),
            barriers=Barriers(stop_loss=D("0.05"), take_profit=D("0.05")),
        )
    )
    if case not in ("take profit", "market close"):
        return (sent[0] if sent else None), executor.reason
    now = rt.clock.now_ns
    venue.sink(
        FillEvent(
            ts_event=now,
            ts_init=now,
            client_order_id=sent[0].client_order_id,
            instrument=broker.instrument,
            side=sent[0].side,
            price=D(broker.price),
            quantity=D(broker.quantity),
            trade_id="T1",
        )
    )
    while len(sent) < 2 and executor.wake_ns is not None:  # shares released on T+2 at 13:00
        rt.clock.advance_to(executor.wake_ns)
    take_profit = sent[1]
    if case == "take profit":
        return take_profit, executor.reason
    day_band()  # the band of the day the shares were released
    now = rt.clock.now_ns + NS
    price = D(broker.price) * D("0.9")  # through the stop
    trade = TradeTick(
        ts_event=now, ts_init=now, instrument=broker.instrument, price=price, size=D(1)
    )
    rt.process([trade])
    if len(sent) == 2:  # the broker does not enforce reduce-only: the close waits for the cancel
        venue.sink(
            OrderEvent(
                ts_event=now,
                ts_init=now,
                client_order_id=take_profit.client_order_id,
                instrument=broker.instrument,
                state=OrderState.CANCELED,
                side=take_profit.side,
                quantity=take_profit.quantity,
                order_type=take_profit.order_type,
                price=take_profit.price,
            )
        )
    return sent[2], executor.reason


def test_every_trading_provider_is_in_the_contract() -> None:
    trading = {name for name in list_providers() if provider_info(name).trading}
    assert trading == {broker.info.name for broker in BROKERS.values()}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("name", BROKERS)
def test_what_an_executor_sends_the_broker_takes_or_the_runtime_refuses_first(
    name: str, case: str, request: pytest.FixtureRequest
) -> None:
    broker = BROKERS[name]
    if broker.info.name == "hyperliquid-testnet":
        request.getfixturevalue("keyed")
        rules, build = _hyperliquid(
            request.getfixturevalue("monkeypatch"), request.getfixturevalue("http")
        )
    else:
        rules, build = markets.get_market(broker.market), BUILDERS[broker.info.name]
    order, reason = _drive(broker, rules, case)
    refused = REFUSED.get((name, case))
    if refused is not None:
        assert order is None and reason.startswith(refused)
        return
    assert order is not None, reason
    want = CASES[case]
    if not broker.info.reduce_only:  # the runtime caps the size itself; the broker reads no tag
        want = want._replace(reduce_only=False)
    if want.market and broker.at_band:  # an executor's market order: a limit at the band's end
        assert broker.band is not None
        assert order.price == D(broker.band[1] if order.side is Side.BUY else broker.band[0])
        want = want._replace(market=False)
    assert build(order) == want
