"""Node config for ``oms``, ``reject_prob`` / ``reject_seed`` and the extra boards: a replayed
node gives the bar engine's fills on the same bars; live (broker) configs are refused."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal as D

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import build_strategy
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.runtime.node import TradingNode
from vietquant.runtime.nodeconfig import NodeConfigError

START = datetime(2025, 1, 1, tzinfo=UTC)
PARAMS = {"window": 10, "entry": 1.0, "exit": 0.3}


def config(**extra) -> dict:
    cfg = {
        "mode": "backtest",
        "account": {"currency": "USD", "initial_cash": "100000"},
        "replay": {
            "synthetic": {
                "symbols": ["AAA", "BBB"],
                "periods": 120,
                "seed": 11,
                "start": START.isoformat(),
            }
        },
        "venue": {"type": "sim", "max_leverage": "2"},
        "strategies": [{"name": "bar:zscore_reversion", "params": PARAMS}],
    }
    for key, value in extra.items():
        section, _, name = key.partition("__")
        cfg.setdefault(section, {})[name] = value
    return cfg


def engine(**kw):
    instruments, bars = synthetic_universe(["AAA", "BBB"], start=START, periods=120, seed=11)
    return run_backtest(
        MarketData.from_bars(bars),
        instruments,
        build_strategy("zscore_reversion", PARAMS),
        BacktestConfig(initial_cash=D(100_000), base_currency="USD", max_leverage=D(2), **kw),
    )


def node_fills(cfg: dict):
    result = TradingNode(cfg).run()
    return [
        (f.instrument.split(":")[1], f.side, f.quantity, f.price, f.ts_init, f.fee)
        for f in result.fills
    ], result


def engine_fills(result):
    return [(f.symbol, f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in result.fills]


@pytest.mark.parametrize("seed", [1, 2])
def test_reject_prob_node_equals_engine(seed: int) -> None:
    expected = engine(reject_prob=0.3, reject_seed=seed)
    got, _ = node_fills(config(venue__reject_prob=0.3, venue__reject_seed=seed))
    assert got == engine_fills(expected)
    plain, _ = node_fills(config())
    assert plain != got  # the seeded rejections change the fills
    assert any(o.status.value == "rejected" for o in expected.orders)


def test_hedging_node_equals_engine() -> None:
    expected = engine(oms="hedging")
    got, result = node_fills(config(account__oms="hedging"))
    assert got == engine_fills(expected)
    assert expected.fills


def test_node_builds_hedging_oms_and_faults() -> None:
    node = TradingNode(config(account__oms="hedging", venue__reject_prob=0.5, venue__reject_seed=4))
    assert node.runtime.oms.oms == "hedging"


@pytest.mark.parametrize(
    ("extra", "fragment"),
    [
        ({"account__oms": "both"}, "account.oms"),
        ({"venue__reject_prob": 2}, "venue.reject_prob"),
        ({"venue__reject_seed": -1}, "venue.reject_seed"),
        ({"venue__plo": {"participation": "7"}}, "venue.plo"),
    ],
)
def test_bad_values_name_the_key(extra: dict, fragment: str) -> None:
    with pytest.raises(NodeConfigError, match=fragment):
        TradingNode(config(**extra))


@pytest.mark.parametrize(
    "extra", [{"venue__reject_prob": 0.1}, {"account__oms": "hedging"}, {"venue__plo": True}]
)
def test_broker_venue_refuses_simulation_only_keys(extra: dict) -> None:
    cfg = config(**extra)
    cfg.update(mode="paper")
    cfg["venue"].update(type="broker", provider="x")
    del cfg["venue"]["max_leverage"]
    with pytest.raises(NodeConfigError, match="broker decides"):
        TradingNode(cfg)
