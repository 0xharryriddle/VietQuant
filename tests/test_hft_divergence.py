"""Sim-vs-real divergence: zero against a recording of itself, the right sign when perturbed.

The "real" recordings are written by the engine itself with known latency, queue and fee
parameters (``hft_calib_support``), so the expected divergence is known in advance.
"""

from __future__ import annotations

import json
from decimal import Decimal

import pytest
from hft_calib_support import ASSET, FEES, INSTRUMENT, LATENCY, SEC, real_orders, simulate, world

from vietquant.core.domain import Side
from vietquant.hft import ConstantLatency, FeeModel
from vietquant.hft import fees as hf
from vietquant.hft.divergence import (
    ObservedFill,
    OrderIntent,
    RealOrder,
    diverge,
    implied_fee_model,
    latency_from_orders,
    orders_from_events,
    replay_intents,
)
from vietquant.runtime import events as rt

D = Decimal
TRUE_QUEUE = {"model": "prob", "fn": "power", "n": 2.0}


@pytest.fixture(scope="module")
def w():
    return world(seed=2, n_events=30_000)


@pytest.fixture(scope="module")
def recorded(w):
    return real_orders(w, queue="risk_averse")


def test_recording_parses_back_into_the_intents_that_made_it(w, recorded) -> None:
    _, orders = recorded
    by_id = {o.intent.client_order_id: o.intent for o in orders}
    assert set(by_id) == {i.client_order_id for i in w.intents}
    canceled = 0
    for i in w.intents:
        got = by_id[i.client_order_id]
        assert (got.side, got.quantity, got.price, got.submit_ts, got.tif) == (
            i.side,
            i.quantity,
            i.price,
            i.submit_ts,
            i.tif,
        )
    for o in orders:
        if o.state == "canceled":
            canceled += 1
            sent = next(i for i in w.intents if i.client_order_id == o.intent.client_order_id)
            assert o.intent.cancel_ts == sent.cancel_ts  # recovered from CANCELED - round trip
    assert canceled > 20
    # latency and fees are what the world used
    lat = latency_from_orders(orders)
    assert (lat.entry_ns, lat.response_ns) == (LATENCY.entry_ns, LATENCY.response_ns)
    assert implied_fee_model(orders, multiplier=D(1)) == FEES


def test_implied_fees_are_bps_of_the_contract_notional() -> None:
    """VN30F: 1,300.0 points * 100,000 VND * 1 contract; 39,000 VND is 3 bps, 65,000 VND 5."""

    def order(fee, liquidity):
        fill = ObservedFill(1, 2, D("1300.0"), D(1), D(fee), liquidity)
        return RealOrder(OrderIntent("a", 1, D(1), 0, D("1300.0")), "filled", 1, 2, (fill,))

    fees = implied_fee_model(
        [order(39_000, "maker"), order(65_000, "taker")], multiplier=D(100_000)
    )
    assert (fees.maker_bps, fees.taker_bps) == (D(3), D(5))


def test_a_simulation_compared_with_itself_diverges_nowhere(w, recorded) -> None:
    _, orders = recorded
    assert sum(1 for o in orders if o.fills) > 200 and any(o.state == "canceled" for o in orders)
    # explicit settings
    rep = diverge(orders, w.l2, ASSET, latency=LATENCY, queue="risk_averse", fees=FEES)
    # and the settings the recording implies (latency and fees read back from the events)
    implied = diverge(orders, w.l2, ASSET, queue="risk_averse")
    for r in (rep, implied):
        a = r.aggregate
        assert r.identical
        assert a["fill_agreement"] == 1.0 and a["only_real_filled"] == a["only_sim_filled"] == 0
        assert all(D(a[k]) == 0 for k in ("qty_diff", "fee_diff", "pnl_diff", "funding_diff"))
        assert a["mean_delay_diff_ns"] == 0 and a["max_abs_delay_diff_ns"] == 0
        assert D(a["price_diff_bps"]) == 0
        assert all(o.fill_match and o.real_state == o.sim_state for o in r.orders)
    assert D(rep.aggregate["real"]["fees"]) != 0 and D(rep.aggregate["real"]["pnl"]) != 0


def test_a_more_optimistic_queue_fills_more_and_sooner(w, recorded) -> None:
    _, orders = recorded
    base = diverge(orders, w.l2, ASSET, latency=LATENCY, queue="risk_averse", fees=FEES)
    for queue in ("front", {"model": "prob", "fn": "power", "n": 1.0}):
        rep = diverge(orders, w.l2, ASSET, latency=LATENCY, queue=queue, fees=FEES)
        a = rep.aggregate
        assert not rep.identical
        assert a["only_real_filled"] == 0  # nothing the pessimistic world filled is missed
        assert a["only_sim_filled"] > 0 and a["fill_rate_diff"] > 0
        assert D(a["qty_diff"]) > 0
        assert a["mean_delay_diff_ns"] < 0  # fills come earlier than in the recording
        assert a["mean_sim_delay_ns"] < a["mean_real_delay_ns"]
        assert base.aggregate["fill_agreement"] > a["fill_agreement"]
    # and the reverse: a pessimistic sim of an optimistic world fills later (an order that
    # filled is never cancelled in the recording, so the sim cannot fill *less* than it did)
    _, front_orders = real_orders(w, queue="front")
    rep = diverge(front_orders, w.l2, ASSET, latency=LATENCY, queue="risk_averse", fees=FEES)
    a = rep.aggregate
    assert a["only_sim_filled"] == 0 and D(a["qty_diff"]) <= 0
    assert a["mean_delay_diff_ns"] > 0 and a["mean_sim_delay_ns"] > a["mean_real_delay_ns"]


def test_more_latency_delays_takers_by_exactly_the_extra_entry(w, recorded) -> None:
    _, orders = recorded
    extra = 1_000_000
    slow = ConstantLatency(LATENCY.entry_ns + extra, LATENCY.response_ns)
    rep = diverge(orders, w.l2, ASSET, latency=slow, queue="risk_averse", fees=FEES)
    takers = [o for o in rep.orders if o.client_order_id.startswith("t")]
    assert takers and all(o.delay_diff_ns == extra for o in takers if o.delay_diff_ns is not None)
    assert rep.aggregate["max_abs_delay_diff_ns"] >= extra
    fast = ConstantLatency(0, LATENCY.response_ns)
    rep = diverge(orders, w.l2, ASSET, latency=fast, queue="risk_averse", fees=FEES)
    takers = [o for o in rep.orders if o.client_order_id.startswith("t")]
    assert all(o.delay_diff_ns == -LATENCY.entry_ns for o in takers if o.delay_diff_ns is not None)


def test_higher_fees_lower_pnl_by_the_fee_difference(w, recorded) -> None:
    _, orders = recorded
    dearer = FeeModel(maker_bps=FEES.maker_bps, taker_bps=FEES.taker_bps + 1)
    rep = diverge(orders, w.l2, ASSET, latency=LATENCY, queue="risk_averse", fees=dearer)
    a = rep.aggregate
    assert a["fill_agreement"] == 1.0 and D(a["qty_diff"]) == 0  # same fills
    taker_notional = sum(
        f.price * f.quantity for o in orders for f in o.fills if f.liquidity == "taker"
    )
    assert D(a["fee_diff"]) == taker_notional / 10_000 > 0
    assert D(a["pnl_diff"]) == -D(a["fee_diff"])
    # a schedule tier is a plug-in: the Hyperliquid base taker rate (4.5 bp) equals the recording
    same = diverge(
        orders,
        w.l2,
        ASSET,
        latency=LATENCY,
        queue="risk_averse",
        fees=hf.fee_model("hyperliquid", 0),
    )
    assert D(same.aggregate["fee_diff"]) != 0  # its maker rate is +1.5 bp, the recording -1 bp


def test_funding_is_charged_to_both_paths_and_follows_the_position(w) -> None:
    points = [(w.l2[0].exch_ts + k * 5 * SEC, "0.02") for k in range(1, 12)]
    sched = hf.FundingSchedule.from_points(points, "binance-usdm")
    _, orders = real_orders(w, queue="risk_averse", funding=sched)
    same = diverge(
        orders, w.l2, ASSET, latency=LATENCY, queue="risk_averse", fees=FEES, funding=sched
    )
    assert same.identical and D(same.aggregate["real"]["funding"]) != 0
    assert D(same.aggregate["funding_diff"]) == 0  # settled on the very same positions
    other = diverge(orders, w.l2, ASSET, latency=LATENCY, queue="front", fees=FEES, funding=sched)
    assert D(other.aggregate["funding_diff"]) != 0  # a different position path pays differently
    pnl_gap = D(other.aggregate["pnl_diff"])
    assert pnl_gap != 0 and not other.identical


def test_reports_serialise_and_read(w, recorded) -> None:
    _, orders = recorded
    rep = diverge(orders, w.l2, ASSET, latency=LATENCY, queue="risk_averse", fees=FEES)
    data = json.loads(rep.to_json())
    assert data["schema"] == "vietquant.hft.divergence/1" and data["identical"] is True
    assert len(data["orders"]) == len(orders) and data["aggregate"]["orders"] == len(orders)
    first = data["orders"][0]
    assert {"client_order_id", "real_filled", "sim_filled", "real_delay_ns", "sim_delay_ns"} <= set(
        first
    )
    assert "[identical]" in rep.to_text() and "fill agreement: 1.000" in rep.to_text()
    off = diverge(orders, w.l2, ASSET, latency=LATENCY, queue="front", fees=FEES)
    text = off.to_text(max_orders=3)
    assert "[identical]" not in text and "differing" in text and "only sim" in text
    assert json.loads(off.to_json())["identical"] is False


def test_replay_validation_and_cancel_races(w) -> None:
    a = OrderIntent("x", 1, D(1), 5 * SEC, D(999), "gtc", None)
    with pytest.raises(ValueError, match="unique"):
        replay_intents(w.l2, ASSET, [a, a])
    with pytest.raises(ValueError, match="time in force"):
        replay_intents(w.l2, ASSET, [OrderIntent("y", 1, D(1), 5 * SEC, D(999), "day", None)])
    # a market order is filled at once; its later cancel is skipped instead of raising
    m = OrderIntent("m", 1, D(1), 5 * SEC, None, "gtc", 5 * SEC + 10_000_000)
    run = replay_intents(w.l2, ASSET, [m], latency=LATENCY)
    assert run.orders["m"].state == "filled" and run.orders["m"].fills


def test_orders_without_an_answer_cannot_set_latency() -> None:
    submitted = rt.OrderEvent(
        ts_event=10,
        ts_init=10,
        client_order_id="a",
        instrument=INSTRUMENT,
        state=rt.OrderState.SUBMITTED,
        side=Side.BUY,
        quantity=D(1),
        order_type="limit",
        price=D(100),
    )
    (only,) = orders_from_events([submitted])
    assert only.state == "submitted" and only.entry_ns is None
    with pytest.raises(ValueError, match="no answered order"):
        latency_from_orders([only])


def test_the_true_simulator_run_is_deterministic(w) -> None:
    a = simulate(w, queue=TRUE_QUEUE)
    b = simulate(w, queue=TRUE_QUEUE)
    assert {c: o.fills for c, o in a.orders.items()} == {c: o.fills for c, o in b.orders.items()}
