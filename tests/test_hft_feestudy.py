"""Fee study: TouchMaker, spread statistics and fee re-pricing against real runs."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant import _native as nat
from vietquant.cli.hft_fees import parse_scenarios
from vietquant.cli.main import main
from vietquant.hft import (
    ConstantLatency,
    FeeModel,
    HftAsset,
    HftBacktest,
    TimeInForce,
    depth_event,
    trade_event,
)
from vietquant.hft.data import save_csv, synthetic_events
from vietquant.hft.events import Event
from vietquant.hft.fees import fee_tier
from vietquant.hft.feestudy import default_scenarios, fee_study, spread_stats
from vietquant.hft.strategies import STRATEGIES, TouchMaker, make_strategy

S = 1_000_000_000  # one second in ns
ASSET = HftAsset(tick_size=Decimal(1))


def _touch_tape(extra: list[Event]) -> list[Event]:
    return [depth_event(0, 0, 1, 100, 5), depth_event(0, 0, -1, 101, 5), *extra]


def _run(tape: list[Event], strategy: object, seconds: int) -> HftBacktest:
    bt = HftBacktest(tape + [depth_event(seconds * S, seconds * S, 1, 50, 1)], ASSET)
    strategy(bt)  # type: ignore[operator]
    return bt


def test_touch_maker_is_registered_and_validated() -> None:
    assert STRATEGIES["touch_maker"] is TouchMaker
    assert isinstance(
        make_strategy({"name": "touch_maker", "qty_lots": 2, "max_position": 4}), TouchMaker
    )
    for bad in ({"qty_lots": 0}, {"qty_lots": 3, "max_position": 2}, {"interval_ns": 0}):
        with pytest.raises(ValueError):
            TouchMaker(**bad)


def test_touch_maker_joins_the_touch_and_requotes_when_it_moves() -> None:
    tape = [
        depth_event(0, 0, 1, 100, 5),
        depth_event(0, 0, -1, 102, 5),
        depth_event(0, 0, -1, 104, 5),
        depth_event(S, S, 1, 101, 5),  # bid touch moves to 101
        depth_event(2 * S, 2 * S, -1, 102, 0),  # ask 102 gone: ask touch moves to 104
    ]
    bt = _run(tape, TouchMaker(qty_lots=2, max_position=4, interval_ns=100_000_000), 3)
    result = bt.finish()
    rows = [(r[1], r[2], r[3], r[5]) for r in result.orders]  # side, price, qty, status
    resting = sorted((o.side, o.price, o.qty, o.tif) for o in bt.x_orders.values())
    # one live order per side, sized qty_lots, post-only, at the new touch
    assert resting == [(-1, 104, 2, TimeInForce.GTX), (1, 101, 2, TimeInForce.GTX)]
    # the stale quotes at the old touch were cancelled, not left behind
    cancelled = sorted((side, price) for side, price, _, status in rows if status == 4)
    assert cancelled == [(-1, 102), (1, 100)]
    assert not result.fills


@pytest.mark.parametrize("aggressor", [-1, 1])
def test_touch_maker_stops_quoting_the_growing_side_at_the_cap(aggressor: int) -> None:
    # a seller hitting 99 sweeps through our bid at 100; a buyer lifting 102 sweeps our ask at 101
    px = 99 if aggressor < 0 else 102
    trades = [trade_event(k * S, k * S, aggressor, px, 1) for k in range(1, 9)]
    bt = _run(_touch_tape(trades), TouchMaker(max_position=3), 10)
    result = bt.finish()
    side = 1 if aggressor < 0 else -1
    assert bt.position == side * 3
    assert result.stats["max_abs_position_lots"] == 3
    assert len(result.fills) == 3  # the 4th..8th trades find no order on that side
    grew = [r for r in result.orders if r[1] == side]
    assert len(grew) == 3 and all(r[4] == 1 for r in grew)  # three orders, each fully filled
    opposite = [o for o in bt.x_orders.values() if o.side == -side]
    assert len(opposite) == 1  # the other side keeps quoting


def test_final_position_and_mark_of_a_scripted_run() -> None:
    # the 3 buys fill at 100; the exchange mid at the end is 100.5, so the position is worth 301.5
    trades = [trade_event(k * S, k * S, -1, 99, 1) for k in range(1, 6)]
    tape = _touch_tape(trades) + [depth_event(10 * S, 10 * S, 1, 50, 1)]
    study = fee_study(tape, ASSET, TouchMaker(max_position=3), scenarios={"zero": (0, 0)})
    assert (study.final_position_lots, study.final_position) == (3, Decimal(3))
    assert study.final_mark == Decimal("301.5") and study.gross == Decimal("1.5")
    assert study.traded_value == 300 and study.maker_value == 300 and study.taker_value == 0


def test_spread_stats_on_a_hand_built_tape() -> None:
    asset = HftAsset(tick_size=Decimal("0.1"))
    tape = [
        depth_event(0, 0, 1, 1000, 1),  # one-sided book: no spread yet
        depth_event(0, 0, -1, 1002, 1),  # spread 2 ticks from t=0 ...
        depth_event(1 * S, 1 * S, -1, 1001, 1),  # ... 1 tick from t=1 ...
        depth_event(4 * S, 4 * S, -1, 1003, 1),  # deeper level: the touch did not move
        trade_event(4 * S, 4 * S, 1, 1001, 1),
        depth_event(5 * S, 5 * S, -1, 1001, 0),  # ... 2 ticks again from t=5
        depth_event(6 * S, 6 * S, 1, 900, 1),  # a level below the touch: tape ends at t=6
        Event(1, -1, 3 * S, 1, 1, 1),  # local-only event: not on the exchange clock
    ]
    st = spread_stats(tape, asset)
    assert st.duration_s == 6.0 and st.quoted_s == 6.0 and st.updates == 3
    tw = st.time_weighted  # 1 tick for 4 s, 2 ticks for 2 s
    assert (tw.ticks.median, tw.ticks.p90) == (1.0, 2.0)
    assert tw.ticks.mean == pytest.approx(8 / 6)
    assert tw.price.median == pytest.approx(0.1) and tw.price.mean == pytest.approx(0.1 * 8 / 6)
    assert tw.one_tick_share == pytest.approx(4 / 6)
    assert tw.bps.median == pytest.approx(1 / 1000.5 * 1e4)  # in bps of the mid, 1000.5 ticks
    pu = st.per_update  # spreads 2, 1, 2 at three touch changes
    assert (pu.ticks.median, pu.ticks.p90) == (2.0, 2.0)
    assert pu.ticks.mean == pytest.approx(5 / 3) and pu.one_tick_share == pytest.approx(1 / 3)


def test_spread_stats_rejects_tapes_it_cannot_measure() -> None:
    with pytest.raises(ValueError, match="never has a bid and an ask"):
        spread_stats([depth_event(0, 0, 1, 100, 1), depth_event(S, S, 1, 101, 1)], ASSET)
    with pytest.raises(ValueError, match="no events with an exchange"):
        spread_stats([Event(1, -1, 0, 1, 100, 1)], ASSET)
    with pytest.raises(ValueError, match="market-by-price"):
        spread_stats([depth_event(0, 0, 1, 100, 1), Event(5, S, S, 1, 100, 1, 7)], ASSET)


def _mixed(bt: HftBacktest) -> None:
    """TouchMaker quotes plus an IOC buy at the ask every 7th wake-up (taker fills); it reads no
    fee, cash or P&L, so a fee study's re-pricing applies to it."""
    TouchMaker(max_position=4)(_Spy(bt))


class _Spy:
    """Wraps the backtest so that every 7th ``elapse`` also lifts the ask."""

    def __init__(self, bt: HftBacktest) -> None:
        self._bt = bt
        self._n = 0
        self._oid = 1_000

    def __getattr__(self, name: str) -> object:
        return getattr(self._bt, name)

    def elapse(self, ns: int) -> bool:
        more = self._bt.elapse(ns)
        self._n += 1
        d = self._bt.depth
        if self._n % 7 == 0 and d.has_ask and self._bt.position < 3:
            self._oid += 1
            self._bt.submit_buy_ticks(self._oid, d.best_ask_tick, 1, TimeInForce.IOC)
        return more


@pytest.fixture(scope="module")
def tape() -> tuple[HftAsset, list[Event]]:
    return synthetic_events(seed=5, duration_s=60)


def _real_run(asset: HftAsset, tape: list[Event], strategy: object, fees: FeeModel):
    bt = HftBacktest(
        tape, asset, latency=ConstantLatency(10_000_000, 0), queue="risk_averse", fees=fees
    )
    strategy(bt)  # type: ignore[operator]
    return bt.finish()


@pytest.mark.parametrize("strategy", [TouchMaker(max_position=4), _mixed], ids=["touch", "mixed"])
def test_repriced_fees_and_net_equal_a_real_run(
    tape: tuple[HftAsset, list[Event]], strategy: object
) -> None:
    asset, events = tape
    scenarios = {"a": (Decimal(2), Decimal(5)), "b": (Decimal("-0.5"), Decimal(7))}
    study = fee_study(
        events,
        asset,
        strategy,
        latency=ConstantLatency(10_000_000, 0),
        scenarios=scenarios,  # type: ignore[arg-type]
    )
    assert study.fills > 50
    if strategy is _mixed:
        assert study.taker_fills > 0 and study.maker_fills > 0
    else:
        assert study.taker_fills == 0
    for name, (maker, taker) in scenarios.items():
        real = _real_run(asset, events, strategy, FeeModel(maker_bps=maker, taker_bps=taker))
        got = study.scenarios[name]
        assert got.fees == real.stats["fees"] != 0
        assert got.net == real.stats["pnl"]
        assert study.fills == real.stats["num_fills"]
        assert study.traded_value == real.stats["traded_value"]
    zero = _real_run(asset, events, strategy, FeeModel())
    assert study.gross == zero.stats["pnl"] and zero.stats["fees"] == 0
    assert study.final_position_lots == zero.stats["final_position_lots"]


@pytest.mark.native
@pytest.mark.skipif(not nat.hft_available(), reason="vietquant_core is not built")
@pytest.mark.parametrize("strategy", [TouchMaker(max_position=4), _mixed], ids=["touch", "mixed"])
def test_native_core_gives_the_same_study(
    tape: tuple[HftAsset, list[Event]], strategy: object
) -> None:
    asset, events = tape
    lat = ConstantLatency(10_000_000, 0)
    py = fee_study(events, asset, strategy, latency=lat, native=False)  # type: ignore[arg-type]
    nt = fee_study(events, asset, strategy, latency=lat, native=True)  # type: ignore[arg-type]
    assert not py.native and nt.native and py.fills > 50
    assert {**nt.to_dict(), "native": False} == py.to_dict()


def test_break_even_maker_fee_makes_net_zero(tape: tuple[HftAsset, list[Event]]) -> None:
    asset, events = tape
    study = fee_study(
        events,
        asset,
        _mixed,
        latency=ConstantLatency(10_000_000, 0),
        scenarios={"ref": (Decimal(2), Decimal(5))},
    )
    be = study.breakeven_maker_bps
    assert be is not None and study.taker_fills > 0
    assert study.scenarios["ref"].breakeven_maker_bps == be
    at_be = study.reprice(be, study.scenarios["ref"].taker_bps)
    assert abs(at_be.net) < Decimal("1e-18")
    # below the break-even the maker earns, above it it loses
    assert study.reprice(be - 1, 5).net > 0 > study.reprice(be + 1, 5).net


def test_fee_to_spread_ratio_and_defaults(tape: tuple[HftAsset, list[Event]]) -> None:
    asset, events = tape
    study = fee_study(events, asset, latency=ConstantLatency(10_000_000, 0))
    tier = fee_tier("binance-usdm")
    assert default_scenarios()["binance_regular"] == (tier.maker_bps, tier.taker_bps)
    assert list(study.scenarios) == ["binance_regular", "zero", "rebate", "eve_half_round_trip"]
    sc = study.scenarios
    assert (sc["zero"].maker_bps, sc["zero"].taker_bps) == (0, 0) and sc["zero"].fees == 0
    assert sc["rebate"].fees < 0 < sc["binance_regular"].fees
    assert sc["eve_half_round_trip"].maker_bps == sc["eve_half_round_trip"].taker_bps == 280
    spread = study.spread.time_weighted.bps.median
    assert sc["binance_regular"].fee_to_spread == pytest.approx(float(tier.maker_bps) / spread)
    assert sc["zero"].fee_to_spread == 0
    assert study.reference == "binance_regular"
    with pytest.raises(ValueError, match="empty"):
        fee_study(events, asset, scenarios={})
    with pytest.raises(TypeError):
        fee_study(events, asset, scenarios={"x": (2.0, 5.0)})  # type: ignore[dict-item]


def test_parse_scenarios() -> None:
    assert parse_scenarios(None) is None
    assert parse_scenarios(["a=2:5", "b=-0.5", " c = 1 : 2"]) == {
        "a": (Decimal(2), Decimal(5)),
        "b": (Decimal("-0.5"), Decimal("-0.5")),
        "c": (Decimal(1), Decimal(2)),
    }
    for bad in ("2", "=2", "a=x", "a=1:y", "a=NaN", "a=1,a=2"):
        with pytest.raises(ValueError):
            parse_scenarios([bad])
    with pytest.raises(ValueError, match="twice"):
        parse_scenarios(["a=1", "a=2"])


def test_cli_synthetic_writes_every_scenario(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "fees.json"
    argv = ["hft", "fees", "--synthetic", "--duration-s", "40", "--seed", "2", "--json", str(out)]
    assert main(argv) == 0
    text = capsys.readouterr().out
    payload = json.loads(out.read_text())
    assert list(payload["scenarios"]) == [
        "binance_regular",
        "zero",
        "rebate",
        "eve_half_round_trip",
    ]
    assert all(name in text for name in payload["scenarios"])
    assert "break-even maker fee" in text and "verdict:" in text
    assert payload["fills"] > 0 and payload["maker_fills"] == payload["fills"]
    assert payload["setup"]["entry_latency_ns"] == 10_000_000
    assert payload["spread"]["time_weighted"]["bps"]["median"] > 0
    # the same command twice gives the same result (seeded, offline)
    again = tmp_path / "again.json"
    assert main([*argv[:-1], str(again)]) == 0
    assert json.loads(again.read_text()) == payload


def test_cli_custom_scenarios_replace_the_defaults(tmp_path: Path) -> None:
    out = tmp_path / "fees.json"
    argv = ["hft", "fees", "--synthetic", "--duration-s", "40", "--json", str(out)]
    argv += ["--scenario", "mine=3:9", "--scenario", "free=0", "--latency-ms", "0"]
    assert main(argv) == 0
    payload = json.loads(out.read_text())
    assert list(payload["scenarios"]) == ["mine", "free"]
    assert payload["reference"] == "mine" and payload["setup"]["entry_latency_ns"] == 0
    assert Decimal(payload["scenarios"]["free"]["net"]) == Decimal(payload["gross"])


def test_cli_reads_a_csv_tape_and_a_config(tmp_path: Path) -> None:
    asset, events = synthetic_events(seed=4, duration_s=30)
    csv_path = tmp_path / "tape.csv"
    save_csv(events, csv_path, asset)
    out = tmp_path / "csv.json"
    base = ["hft", "fees", str(csv_path), "--tick-size", "0.01", "--qty-lots", "2"]
    assert main([*base, "--max-position", "4", "--json", str(out)]) == 0
    from_csv = json.loads(out.read_text())
    assert from_csv["setup"]["strategy"] == {
        "name": "touch_maker",
        "qty_lots": 2,
        "max_position": 4,
        "interval_ns": 100_000_000,
    }
    assert 0 < from_csv["fills"] and from_csv["max_abs_position_lots"] <= 4 + 2
    out50 = tmp_path / "csv50.json"
    assert main([*base, "--interval-ms", "50", "--json", str(out50)]) == 0
    assert json.loads(out50.read_text())["setup"]["strategy"]["interval_ns"] == 50_000_000
    cfg = tmp_path / "cfg.json"
    cfg.write_text(
        json.dumps(
            {
                "data": {"source": "csv", "path": str(csv_path)},
                "asset": {"tick_size": "0.01"},
                "latency": {"model": "constant", "entry_ns": 10_000_000},
                "strategy": {"name": "touch_maker", "qty_lots": 2, "max_position": 4},
                "fees": {"maker_bps": "9", "taker_bps": "9"},
            }
        )
    )
    out2 = tmp_path / "cfg-out.json"
    assert main(["hft", "fees", str(cfg), "--json", str(out2)]) == 0
    from_cfg = json.loads(out2.read_text())
    # the same tape, strategy and latency give the same replay whether named by flags or config
    for key in ("fills", "gross", "final_position_lots", "traded_value"):
        assert from_cfg[key] == from_csv[key]
    assert {s["maker_bps"] for s in from_cfg["scenarios"].values()}.isdisjoint({"9"})


def test_cli_rejects_bad_input(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["hft", "fees"]) == 2
    assert main(["hft", "fees", "--synthetic", "--scenario", "nope"]) == 2
    assert main(["hft", "fees", str(tmp_path / "missing.csv"), "--tick-size", "0.01"]) == 2
    asset, events = synthetic_events(seed=1, duration_s=10)
    csv_path = tmp_path / "t.csv"
    save_csv(events, csv_path, asset)
    assert main(["hft", "fees", str(csv_path)]) == 2  # a tape needs --tick-size
    assert main(["hft", "fees", str(csv_path), "--synthetic"]) == 2
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"data": {"source": "synthetic", "duration_s": 5}, "strategy": {}}))
    assert main(["hft", "fees", str(cfg), "--qty-lots", "2"]) == 2  # flags vs config strategy
    assert "vietquant: error" in capsys.readouterr().err
