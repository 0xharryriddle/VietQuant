"""Exchange fill models, order types, fees and edge conversions."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant.hft import (
    ConstantLatency,
    FeeModel,
    HftAsset,
    HftBacktest,
    NoPartialFill,
    OrderType,
    PartialFill,
    RiskAverseQueue,
    TimeInForce,
    depth_event,
    trade_event,
)

ASSET = HftAsset(tick_size=Decimal(1))


def _asks():
    return [
        depth_event(0, 0, 1, 99, 10),
        depth_event(0, 0, -1, 101, 5),
        depth_event(0, 0, -1, 102, 5),
        depth_event(0, 0, -1, 103, 20),
    ]


def _run(tape, exchange, action, **kw):
    bt = HftBacktest(tape, ASSET, exchange=exchange, queue=RiskAverseQueue(), **kw)
    bt.elapse(1)
    action(bt)
    while bt.elapse(10):
        pass
    return bt


def test_marketable_buy_no_partial_vs_partial() -> None:
    buy15 = lambda bt: bt.submit_buy_ticks(1, 103, 15)  # noqa: E731
    bt = _run(_asks(), NoPartialFill(), buy15)
    assert [(f.price, f.qty, f.maker) for f in bt.fills] == [(101, 15, False)]  # full at the touch
    bt = _run(_asks(), PartialFill(), buy15)
    assert [(f.price, f.qty) for f in bt.fills] == [(101, 5), (102, 5), (103, 5)]
    assert bt.orders[1].status.name == "FILLED"
    assert bt.orders[1].traded_value == 101 * 5 + 102 * 5 + 103 * 5


def test_marketable_gtc_sweeps_better_levels_then_trades_rest_at_limit() -> None:
    """hftbacktest: the remainder never rests; it executes at the limit price."""
    bt = _run(_asks(), PartialFill(), lambda b: b.submit_buy_ticks(1, 102, 15))
    assert [(f.price, f.qty) for f in bt.fills] == [(101, 5), (102, 10)]
    assert bt.x_orders == {} and bt.orders[1].status.name == "FILLED"
    bt = _run(_asks(), PartialFill(), lambda b: b.submit_buy_ticks(1, 102, 15, TimeInForce.IOC))
    assert bt.orders[1].status.name == "EXPIRED" and bt.orders[1].exec_qty == 10


def test_fok_all_or_nothing_under_partial() -> None:
    bt = _run(_asks(), PartialFill(), lambda b: b.submit_buy_ticks(1, 102, 11, TimeInForce.FOK))
    assert bt.fills == [] and bt.orders[1].status.name == "EXPIRED"
    bt = _run(_asks(), PartialFill(), lambda b: b.submit_buy_ticks(1, 102, 10, TimeInForce.FOK))
    assert sum(f.qty for f in bt.fills) == 10


def test_post_only_expires_if_it_would_cross_and_rests_otherwise() -> None:
    bt = _run(_asks(), NoPartialFill(), lambda b: b.submit_buy_ticks(1, 101, 1, TimeInForce.GTX))
    assert bt.orders[1].status.name == "EXPIRED" and bt.fills == []
    bt = _run(_asks(), NoPartialFill(), lambda b: b.submit_buy_ticks(1, 100, 1, TimeInForce.GTX))
    assert bt.orders[1].status.name == "NEW"


def test_ioc_not_marketable_expires_and_market_order() -> None:
    bt = _run(_asks(), NoPartialFill(), lambda b: b.submit_buy_ticks(1, 100, 1, TimeInForce.IOC))
    assert bt.orders[1].status.name == "EXPIRED"
    bt = _run(
        _asks(), PartialFill(), lambda b: b.submit_sell_ticks(1, 0, 4, otype=OrderType.MARKET)
    )
    assert [(f.price, f.qty) for f in bt.fills] == [(99, 4)]
    empty = [depth_event(0, 0, 1, 99, 10)]
    bt = _run(empty, NoPartialFill(), lambda b: b.submit_buy_ticks(1, 0, 1, otype=OrderType.MARKET))
    assert bt.orders[1].status.name == "REJECTED"


def _two_asks():
    return [
        depth_event(0, 0, 1, 99, 10),
        depth_event(0, 0, -1, 105, 3),
        depth_event(10, 10, -1, 104, 3),
    ]


def test_trade_budget_only_with_liquidity_cap() -> None:
    """Buyer-initiated trade of 6 at 106; resting sells of 3 and 5 lots at 104/105 are through."""
    tape = _two_asks()[:2] + [trade_event(20, 20, 1, 106, 6)]

    def act(bt):
        bt.submit_sell_ticks(1, 104, 3)
        bt.submit_sell_ticks(2, 105, 5)

    for exchange in (NoPartialFill(), PartialFill()):  # hftbacktest: through fills the whole rest
        bt = _run(tape, exchange, act)
        assert sorted((f.order_id, f.qty) for f in bt.fills) == [(1, 3), (2, 5)]
    bt = _run(tape, PartialFill(liquidity_cap=True), act)  # extension: 6 lots of budget
    assert sorted((f.order_id, f.qty) for f in bt.fills) == [(1, 3), (2, 3)]
    assert bt.x_orders[2].leaves == 2


def test_cross_fills_whole_remainder_unless_capped() -> None:
    # our bid 100 rests; the best ask falls to 100 showing only 2 lots
    tape = [
        depth_event(0, 0, 1, 99, 5),
        depth_event(0, 0, -1, 105, 5),
        depth_event(50, 50, -1, 100, 2),
    ]
    for exchange in (NoPartialFill(), PartialFill()):
        bt = _run(tape, exchange, lambda b: b.submit_buy_ticks(1, 100, 5))
        assert [(f.price, f.qty, f.maker) for f in bt.fills] == [(100, 5, True)]
    bt = _run(tape, PartialFill(liquidity_cap=True), lambda b: b.submit_buy_ticks(1, 100, 5))
    assert [(f.price, f.qty) for f in bt.fills] == [(100, 2)]


def test_partial_fill_at_level_is_the_executable_queue_excess() -> None:
    tape = _book_for_excess()

    def act(b):
        b.submit_buy_ticks(1, 100, 5)

    bt = _run(tape, PartialFill(), act)  # queue 2 ahead, trade 5 -> excess 3
    assert [(f.qty, f.maker) for f in bt.fills] == [(3, True)]
    assert bt.x_orders[1].leaves == 2 and bt.x_orders[1].front == 0.0
    bt = _run(tape, NoPartialFill(), act)
    assert [f.qty for f in bt.fills] == [5]


def _book_for_excess():
    return [
        depth_event(0, 0, 1, 100, 2),
        depth_event(0, 0, -1, 105, 5),
        trade_event(50, 50, -1, 100, 5),
    ]


def test_modify_keeps_priority_when_size_shrinks_and_loses_it_otherwise() -> None:
    tape = [
        depth_event(0, 0, 1, 100, 4),
        depth_event(0, 0, -1, 105, 5),
        trade_event(100, 100, -1, 100, 3),
    ]
    bt = HftBacktest(tape, ASSET, queue=RiskAverseQueue())
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 3)
    bt.elapse(1)
    bt.modify_ticks(1, 100, 2)  # shrink: queue kept (front 4)
    bt.elapse(1)
    assert bt.x_orders[1].front == 4.0 and bt.x_orders[1].leaves == 2
    bt.modify_ticks(1, 99, 2)  # new price: new queue position behind nothing at 99
    bt.elapse(1)
    assert bt.x_orders[1].price == 99 and bt.x_orders[1].front == 0.0
    # modify of an unknown/finished order is reported as rejected on the strategy side
    bt.cancel(1)
    bt.elapse(1)
    with pytest.raises(ValueError):
        bt.cancel(1)


def test_fees_and_rebates_use_decimal_notional() -> None:
    asset = HftAsset(tick_size=Decimal("0.05"), lot_size=Decimal(100))
    fees = FeeModel(maker_bps=Decimal("-2"), taker_bps=Decimal("15"), sell_tax_bps=Decimal("10"))
    tape = [depth_event(0, 0, 1, 500, 5), depth_event(0, 0, -1, 502, 5)]  # 25.00 / 25.10
    bt = HftBacktest(
        tape + [trade_event(10, 10, -1, 499, 1)], asset, fees=fees, queue=RiskAverseQueue()
    )
    bt.elapse(1)
    bt.submit_buy_order(1, Decimal("25.00"), Decimal(200))  # maker buy, 200 shares
    bt.submit_sell_order(
        2, Decimal("25.00"), Decimal(100), otype=OrderType.LIMIT, tif=TimeInForce.IOC
    )
    while bt.elapse(10):
        pass
    by_id = {f.order_id: f for f in bt.fills}
    # buy: notional 25.00 * 200 = 5000, maker rebate -2 bps -> -1.00
    assert by_id[1].fee == Decimal("-1")
    assert by_id[1].maker and by_id[1].qty == 2
    # sell IOC at 25.00 crosses the bid at 25.00: taker, notional 2500, 15 bps + 10 bps tax
    assert by_id[2].fee == Decimal("2500") * Decimal("25") / 10_000
    assert bt.exchange_state.position == 1  # 2 bought, 1 sold (lots of 100)
    assert bt.exchange_state.fee == by_id[1].fee + by_id[2].fee


def test_decimal_edge_conversions_reject_off_grid_and_floats() -> None:
    asset = HftAsset(tick_size=Decimal("0.05"), lot_size=Decimal(100))
    bt = HftBacktest([depth_event(0, 0, 1, 500, 5)], asset)
    with pytest.raises(ValueError):
        bt.submit_buy_order(1, Decimal("25.01"), Decimal(100))
    with pytest.raises(ValueError):
        bt.submit_buy_order(1, Decimal("25.00"), Decimal(150))
    with pytest.raises(TypeError):
        bt.submit_buy_order(1, 25.0, Decimal(100))  # type: ignore[arg-type]
    assert asset.to_ticks("25.05") == 501 and asset.price(501) == Decimal("25.05")


def test_duplicate_active_order_id_is_refused_and_inactive_ids_reusable() -> None:
    bt = HftBacktest([depth_event(0, 0, 1, 100, 5), depth_event(0, 0, -1, 102, 5)], ASSET)
    bt.elapse(1)
    bt.submit_buy_ticks(1, 100, 1)
    with pytest.raises(ValueError):
        bt.submit_buy_ticks(1, 100, 1)
    bt.wait_order_response(1)
    bt.cancel(1, wait=True)
    assert bt.orders[1].status.name == "CANCELED"
    bt.submit_buy_ticks(1, 100, 1)  # id free again


def test_same_run_is_deterministic() -> None:
    from vietquant.hft.data import synthetic_events

    asset, tape = synthetic_events(seed=3, duration_s=15)

    def run():
        from vietquant.hft.strategies import MarketMaker

        bt = HftBacktest(
            tape,
            asset,
            queue={"model": "prob", "fn": "power", "n": 2},
            latency=ConstantLatency(1_000_000, 1_000_000),
        )
        MarketMaker(half_spread_ticks=1)(bt)
        r = bt.finish()
        return [(f.exch_ts, f.order_id, f.price, f.qty) for f in r.fills], r.stats["pnl"]

    assert run() == run()


def test_a_cancel_sent_before_the_new_ack_arrives_stays_pending_until_it_is_answered() -> None:
    tape = [
        depth_event(0, 0, 1, 99, 5),
        depth_event(0, 0, -1, 101, 5),
        depth_event(1_000, 1_000, 1, 98, 5),  # keeps the tape alive
    ]
    bt = HftBacktest(tape, ASSET, latency=ConstantLatency(100, 100))
    bt.submit_buy_ticks(1, 99, 1, TimeInForce.GTX)  # arrives at 100, its ack is back at 200
    bt.elapse(50)
    bt.cancel(1)  # arrives at 150 (the order rests), its answer is back at 250
    assert bt.orders[1].req.name == "CANCEL"
    bt.elapse(170)  # t = 220: the NEW ack is in, the cancel is not answered yet
    order = bt.orders[1]
    assert order.status.name == "NEW" and order.req.name == "CANCEL"
    assert bt.orders[1].status.active
    bt.elapse(50)  # t = 270: the CANCELED ack
    assert order.status.name == "CANCELED" and order.req.name == "NONE"
    bt.clear_inactive_orders()
    assert 1 not in bt.orders


def test_a_cancel_of_an_order_that_expired_on_arrival_is_answered_by_its_reject() -> None:
    tape = [depth_event(0, 0, 1, 99, 5), depth_event(0, 0, -1, 101, 5)]
    bt = HftBacktest(tape, ASSET, latency=ConstantLatency(100, 100))
    bt.submit_buy_ticks(1, 101, 1, TimeInForce.GTX)  # crosses: expires at 100, response at 200
    bt.elapse(50)
    bt.cancel(1)  # arrives at 150, after the expiry: rejected, the reject is back at 250
    bt.elapse(170)
    order = bt.orders[1]
    assert order.status.name == "EXPIRED" and order.req.name == "CANCEL"  # the cancel is open
    bt.elapse(50)
    assert order.status.name == "EXPIRED" and order.req.name == "NONE"
