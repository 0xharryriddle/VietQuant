"""ABIDES-style latency and exchange pipeline of the agent-based market."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.market.latency import (
    ConstantLatency,
    CubicLatency,
    ExchangePipeline,
    JitterLatency,
    MatrixLatency,
    latency_from_spec,
)
from vietquant.market.multiagent import AgentMarket, Population

_QUIET = Population.from_mapping(
    {
        name: {"count": 0}
        for name in (
            "noise",
            "fundamentalists",
            "chartists",
            "market_makers",
            "avellaneda_stoikov",
            "informed",
        )
    }
)


def _quiet(pipeline, *, seed_size: int = 1) -> AgentMarket:
    return AgentMarket(population=_QUIET, seed=1, seed_size=seed_size, pipeline=pipeline)


# ------------------------------------------------------------------------------- models
def test_matrix_looks_up_name_then_kind_then_default():
    model = MatrixLatency({"noise3": 0.5, "noise": 0.2}, default=0.1)
    rng = random.Random(0)
    assert model.sample("noise3", "noise", rng) == 0.5
    assert model.sample("noise4", "noise", rng) == 0.2
    assert model.sample("mm0", "market_maker", rng) == 0.1
    assert model.bound() == 0.5


def test_jitter_stays_in_its_band_and_is_seeded():
    model = JitterLatency(base_s=0.01, jitter_s=0.004)
    a = [model.sample("x", "k", random.Random(5)) for _ in range(3)]
    b = [model.sample("x", "k", random.Random(5)) for _ in range(3)]
    assert a == b
    rng = random.Random(1)
    draws = [model.sample("x", "k", rng) for _ in range(2000)]
    assert min(draws) >= 0.01 and max(draws) <= 0.014 + 1e-15


def test_cubic_latency_has_floor_bound_and_closed_form_mean():
    model = CubicLatency(min_s=0.001, scale_s=0.0005, clip=0.2)
    rng = random.Random(2)
    draws = [model.sample("x", "k", rng) for _ in range(200_000)]
    assert min(draws) >= 0.001 - 1e-15
    assert max(draws) <= model.bound() + 1e-12
    # mean by independent numerical integration of min + scale (x^-3 - 1) over U(clip, 1)
    n = 100_000
    grid = [0.2 + 0.8 * (i + 0.5) / n for i in range(n)]
    expected = sum(0.001 + 0.0005 * (x**-3 - 1.0) for x in grid) / n
    assert model.mean() == pytest.approx(expected, rel=1e-6)
    assert sum(draws) / len(draws) == pytest.approx(expected, rel=0.02)


def test_specs_and_validation_name_the_key():
    assert latency_from_spec("k", 0.25) == ConstantLatency(0.25)
    pipe = ExchangePipeline.from_mapping(
        {"order_entry": {"kind": "jitter", "base_s": 0.01, "jitter_s": 0.01}, "matching_s": 0.001}
    )
    assert isinstance(pipe.order_entry, JitterLatency) and pipe.active
    assert not ExchangePipeline().active
    with pytest.raises(ValueError, match="pipeline.order_entry"):
        ExchangePipeline(order_entry=-1.0)
    with pytest.raises(ValueError, match="pipeline.matching_s"):
        ExchangePipeline(matching_s=float("nan"))
    with pytest.raises(ValueError, match="unknown keys"):
        ExchangePipeline.from_mapping({"order_entry": 0.1, "bogus": 1})
    with pytest.raises(ValueError, match=r"pipeline.market_data.kind"):
        ExchangePipeline.from_mapping({"market_data": {"kind": "warp"}})
    with pytest.raises(ValueError, match=r"pipeline.market_data: latency.clip"):
        ExchangePipeline.from_mapping({"market_data": {"kind": "cubic", "clip": 1.5}})


# -------------------------------------------------------------------------- the pipeline
def test_zero_latency_pipeline_reproduces_the_default_market():
    plain, piped = AgentMarket(seed=7), AgentMarket(seed=7, pipeline=ExchangePipeline())
    plain.advance(40.0)
    piped.advance(40.0)
    assert plain.trades == piped.trades
    assert plain.snapshot(10) == piped.snapshot(10)
    assert plain.account_summary() == piped.account_summary()


def test_lower_latency_wins_a_race_for_the_last_lot_at_the_touch():
    def race(fast_name: str, slow_name: str) -> tuple[int, int]:
        market = _quiet(
            ExchangePipeline(order_entry=MatrixLatency({fast_name: 0.001, slow_name: 0.005}))
        )
        a, b = market.add_account("a"), market.add_account("b")
        ask = market.best_ask
        assert ask is not None
        # both see the same ask holding one lot and send a buy limit at it at the same instant
        t_a = market.send(a, buy=True, lots=1, price=ask)
        t_b = market.send(b, buy=True, lots=1, price=ask)
        assert (t_a < t_b) == (fast_name == "a")
        market.advance(1.0)
        return a.inventory, b.inventory

    assert race("a", "b") == (1, 0)
    assert race("b", "a") == (0, 1)


def test_equal_latency_ties_go_to_the_first_sender_and_matching_delay_is_added():
    market = _quiet(ExchangePipeline(order_entry=0.002, matching_s=0.001))
    a, b = market.add_account("a"), market.add_account("b")
    ask = market.best_ask
    assert market.send(a, buy=True, lots=1, price=ask) == pytest.approx(0.003)
    market.send(b, buy=True, lots=1, price=ask)
    market.advance(0.0029)
    assert a.inventory == 0  # not yet arrived
    market.advance(1.0)
    assert (a.inventory, b.inventory) == (1, 0)


def test_market_data_delay_serves_the_touch_of_an_earlier_time():
    market = _quiet(ExchangePipeline(market_data=MatrixLatency({"slow": 0.5, "fast": 0.0})))
    slow, fast, maker = (market.add_account(n) for n in ("slow", "fast", "maker"))
    market.advance(1.0)
    old_ask = market.best_ask
    market.market(maker, True, 1)  # the touch ask is lifted at t = 1.0
    new_ask = market.best_ask
    assert new_ask == old_ask + 1
    market.advance(1.2)
    assert market.quote_for(fast)[1] == new_ask
    assert market.quote_for(slow)[1] == old_ask  # 1.2 - 0.5 = 0.7 < 1.0
    market.advance(1.6)
    assert market.quote_for(slow)[1] == new_ask  # 1.6 - 0.5 = 1.1 >= 1.0


def test_quote_for_without_a_pipeline_is_the_live_touch_and_send_needs_a_pipeline():
    market = AgentMarket(population=_QUIET, seed=1)
    acct = market.add_account("x")
    assert market.quote_for(acct)[:2] == (market.best_bid, market.best_ask)
    with pytest.raises(ValueError, match="ExchangePipeline"):
        market.send(acct, buy=True, lots=1)


def test_order_entry_delay_postpones_the_orders_of_built_in_participants():
    free = AgentMarket(seed=2)
    slow = AgentMarket(seed=2, pipeline=ExchangePipeline(order_entry=5.0))
    free.advance(4.0)
    slow.advance(4.0)
    assert free.counts["limit"] + free.counts["market"] > 0
    assert slow.counts == {"limit": 0, "market": 0, "cancel": 0, "trade": 0}  # all in flight
    slow.advance(30.0)
    assert slow.counts["limit"] > 0


@pytest.mark.parametrize(
    "pipeline",
    [
        {"order_entry": {"kind": "cubic", "min_s": 0.002, "scale_s": 0.001}, "market_data": 0.05},
        {"order_entry": {"kind": "jitter", "base_s": 0.01, "jitter_s": 0.02}, "matching_s": 0.001},
    ],
)
def test_seeded_runs_with_random_latency_reproduce_and_seeds_differ(pipeline):
    def run(seed: int):
        market = AgentMarket(seed=seed, pipeline=pipeline)
        market.advance(30.0)
        return market.trades, market.snapshot(5)

    assert run(3) == run(3)
    assert run(3) != run(4)


def test_market_data_delay_changes_what_agents_trade_on():
    base = AgentMarket(seed=5, pipeline=ExchangePipeline())
    lagged = AgentMarket(seed=5, pipeline=ExchangePipeline(market_data=0.5))
    base.advance(60.0)
    lagged.advance(60.0)
    assert base.trades != lagged.trades


def test_pipeline_accepts_a_mapping_and_rejects_a_bad_one():
    market = AgentMarket(seed=1, pipeline={"order_entry": 0.01})
    market.advance(5.0)
    with pytest.raises(ValueError, match="pipeline"):
        AgentMarket(seed=1, pipeline={"nope": 1})


def test_state_is_finite_after_latency_run():
    market = AgentMarket(seed=9, pipeline={"order_entry": 0.02, "market_data": 0.1})
    market.advance(60.0)
    assert math.isfinite(market.mid_ticks)
    inventory = sum(a.inventory for a in market.accounts)
    assert inventory == 0  # every fill has a buyer and a seller
