"""Variable tick ladders (HOSE 10/50/100 VND by price band) across a band boundary."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant.hft import (
    HftAsset,
    HftBacktest,
    RiskAverseQueue,
    depth_event,
    trade_event,
)
from vietquant.hft.data import load_csv, save_csv
from vietquant.markets import get_market
from vietquant.markets.base import TickLadder

HOSE = HftAsset.from_rules(get_market("vn.hose"), symbol="HPG")  # prices in VND, lot 100


def test_asset_from_ladder_has_base_tick_and_band_grid() -> None:
    assert HOSE.tick_size == Decimal(10) and HOSE.lot_size == Decimal(100)
    assert HOSE.ladder is not None
    # band steps in base ticks: 1 below 10_000 VND, 5 up to 50_000, 10 above
    assert [HOSE.tick_at(p) for p in (999, 1000, 4999, 5000, 5001)] == [1, 5, 5, 10, 10]
    assert HOSE.to_ticks(Decimal(9990)) == 999 and HOSE.to_ticks(Decimal(10_050)) == 1005
    with pytest.raises(ValueError, match="ladder"):
        HOSE.to_ticks(Decimal(10_010))  # 10 VND is finer than the 50 VND band allows
    with pytest.raises(ValueError, match="ladder"):
        HOSE.to_ticks(Decimal(50_050))  # the 100 VND band
    assert HOSE.to_ticks(Decimal(50_100)) == 5010
    assert HOSE.to_ticks(Decimal(49_950)) == 4995


def test_steps_and_snapping_cross_band_boundaries() -> None:
    t = HOSE.to_ticks
    assert HOSE.step(t(Decimal(9990)), 1) == t(Decimal(10_000))
    assert HOSE.step(t(Decimal(10_000)), 1) == t(Decimal(10_050))
    assert HOSE.step(t(Decimal(10_000)), -1) == t(Decimal(9990))  # back into the 10 VND band
    assert HOSE.step(t(Decimal(49_950)), 1) == t(Decimal(50_000))
    assert HOSE.step(t(Decimal(50_000)), 1) == t(Decimal(50_100))
    assert HOSE.step(t(Decimal(50_000)), -1) == t(Decimal(49_950))
    assert HOSE.step(t(Decimal(10_000)), 3) == t(Decimal(10_150))
    # passive snapping: buys down, sells up, also into the coarser band
    assert HOSE.snap(1003, True) == 1000 and HOSE.snap(1003, False) == 1005
    assert HOSE.snap(5003, True) == 5000 and HOSE.snap(5003, False) == 5010
    assert HOSE.snap(999, False) == 999
    with pytest.raises(ValueError):
        HOSE.step(1001)  # 10_010 VND is not a valid price


def test_ladder_validation_rejects_bad_ladders_and_prices() -> None:
    with pytest.raises(ValueError, match="band step"):
        HftAsset(ladder=TickLadder(((Decimal(0), Decimal(1)), (Decimal(10), Decimal(3)))))
    flat = HftAsset(ladder=TickLadder.flat("0.5"))
    assert flat.tick_size == Decimal("0.5") and flat.is_valid(3)
    assert not HOSE.is_valid(0) and not HOSE.is_valid(1001)


def _boundary_tape():
    # bids and asks straddle 10_000 VND: 9_990 / 10_000 (10 VND then 50 VND bands)
    t = HOSE.to_ticks
    return [
        depth_event(0, 0, 1, t(Decimal(9990)), 10),
        depth_event(0, 0, 1, t(Decimal(9980)), 10),
        depth_event(0, 0, -1, t(Decimal(10_050)), 10),
        depth_event(0, 0, -1, t(Decimal(10_100)), 10),
        trade_event(100, 100, -1, t(Decimal(9990)), 10),
        trade_event(200, 200, 1, t(Decimal(10_050)), 10),
    ]


def test_engine_enforces_ladder_on_order_entry_and_converts_depth_prices() -> None:
    bt = HftBacktest(_boundary_tape(), HOSE, queue=RiskAverseQueue())
    bt.elapse(1)
    assert bt.depth.best_bid_price == Decimal(9990)
    assert bt.depth.best_ask_price == Decimal(10_050)
    assert bt.depth.mid_price == Decimal(10_020)
    assert bt.depth.to_ticks(Decimal(10_000)) == 1000
    with pytest.raises(ValueError, match="ladder"):
        bt.depth.to_ticks(Decimal(10_010))
    # valid on each side of the boundary
    bt.submit_buy_order(1, Decimal(10_000), Decimal(100))  # 50 VND band lower bound
    bt.submit_buy_order(2, Decimal(9990), Decimal(100))  # 10 VND band
    with pytest.raises(ValueError):
        bt.submit_buy_order(3, Decimal(10_010), Decimal(100))  # 10 VND step inside the 50 band
    with pytest.raises(ValueError):
        bt.submit_buy_order(3, Decimal(9995), Decimal(100))  # not a multiple of 10 at all
    with pytest.raises(ValueError):
        bt.submit_sell_order(4, Decimal(10_020), Decimal(100))
    with pytest.raises(ValueError, match="lot"):
        bt.submit_buy_order(5, Decimal(9990), Decimal(150))
    with pytest.raises(ValueError):
        bt.submit_buy_ticks(6, 1001, 1)  # integer API is validated too


def test_quote_across_the_boundary_fills_through_the_book() -> None:
    """Our bid at 10_000 (inside the spread, above the 9_990 bid) fills when a seller prints at the
    9_990 level below it: strictly through; a bid one 50-VND step lower than best does not."""
    t = HOSE.to_ticks
    tape = _boundary_tape()
    bt = HftBacktest(tape, HOSE, queue=RiskAverseQueue())
    bt.elapse(1)
    bt.submit_buy_order(1, Decimal(10_000), Decimal(100))
    bt.submit_buy_order(2, Decimal(9980), Decimal(100))
    while bt.elapse(50):
        pass
    by_id = {f.order_id: f for f in bt.fills}
    assert set(by_id) == {1}  # the 9_990 print is through 10_000 and at (not through) 9_980? no
    assert by_id[1].price == t(Decimal(10_000))
    # notional is exact Decimal arithmetic on the base tick: 10_000 VND x 100 shares
    assert bt.exchange_state.balance == Decimal(-1_000_000)


def test_step_based_quote_crosses_from_the_coarse_into_the_fine_band() -> None:
    bt = HftBacktest(_boundary_tape(), HOSE, queue=RiskAverseQueue())
    bt.elapse(1)
    ask = bt.depth.best_ask_tick  # 10_050, 50 VND band
    one_below = HOSE.step(ask, -1)  # 10_000 (band bound), still valid
    two_below = HOSE.step(ask, -2)  # 9_990 (back in the 10 VND band)
    assert (HOSE.price(one_below), HOSE.price(two_below)) == (Decimal(10_000), Decimal(9990))
    bt.submit_sell_ticks(1, HOSE.step(bt.depth.best_bid_tick, 1), 1)  # sell at 10_000
    while bt.elapse(50):
        pass
    # a buyer lifted 10 lots at 10_050 (through our 10_000 ask): we are filled at our price
    assert [(f.price, f.maker) for f in bt.fills] == [(1000, True)]


def test_csv_roundtrip_with_ladder_rejects_off_ladder_price(tmp_path) -> None:
    tape = _boundary_tape()
    path = tmp_path / "hose.csv"
    save_csv(tape, path, HOSE)
    assert load_csv(path, HOSE) == tape
    text = path.read_text().replace("9990", "9985", 1)
    bad = tmp_path / "bad.csv"
    bad.write_text(text)
    with pytest.raises(ValueError, match="bad.csv"):
        load_csv(bad, HOSE)


def test_market_maker_quotes_snap_to_the_ladder() -> None:
    from vietquant.hft import ConstantLatency
    from vietquant.hft.data import synthetic_events
    from vietquant.hft.strategies import MarketMaker

    asset = HftAsset.from_rules(get_market("vn.hose"), symbol="HPG")
    # the Hawkes generator quotes on the base tick, so keep its book inside one band (10 VND)
    _, tape = synthetic_events(asset=asset, seed=2, duration_s=15, initial_price="9500")
    bt = HftBacktest(tape, asset, latency=ConstantLatency(1_000_000, 1_000_000))
    MarketMaker(half_spread_ticks=15, interval_ns=200_000_000)(bt)
    res = bt.finish()
    assert res.stats["orders_submitted"] > 5
    assert all(asset.is_valid(o.price) for o in bt.orders.values())
