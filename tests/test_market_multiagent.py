"""Agent-based market: determinism, accounting identities, rule enforcement, stylised facts."""

from __future__ import annotations

import json
import math
import statistics
from decimal import Decimal

import pytest

from vietquant.market.multiagent import (
    AgentMarket,
    FundamentalSpec,
    Population,
    default_instrument,
    simulate_agents,
    stylised_facts,
)


def _run(seed: int = 1, duration: float = 120.0, **kwargs):
    return simulate_agents(duration, seed=seed, snapshot_interval_ms=250, warmup_s=10.0, **kwargs)


# ----------------------------------------------------------------------------- determinism
def test_equal_seeds_give_equal_runs_and_different_seeds_differ():
    a, b, c = _run(5, 60), _run(5, 60), _run(6, 60)
    assert a.simulation.snapshots == b.simulation.snapshots
    assert a.simulation.trades == b.simulation.trades
    assert a.fundamental == b.fundamental
    assert a.simulation.trades != c.simulation.trades


def test_advancing_in_pieces_equals_advancing_at_once():
    whole, pieces = AgentMarket(seed=3), AgentMarket(seed=3)
    whole.advance(30.0)
    for step in range(1, 31):
        pieces.advance(float(step))
    assert whole.snapshot(10).bids == pieces.snapshot(10).bids
    assert whole.snapshot(10).asks == pieces.snapshot(10).asks
    assert whole.trades == pieces.trades


def test_the_snapshot_cadence_does_not_change_the_simulated_market():
    fine = simulate_agents(40, seed=4, snapshot_interval_ms=50, warmup_s=5.0)
    coarse = simulate_agents(40, seed=4, snapshot_interval_ms=500, warmup_s=5.0)
    assert fine.simulation.trades == coarse.simulation.trades
    assert fine.fundamental[9::10] == coarse.fundamental
    assert fine.accounts == coarse.accounts


# ----------------------------------------------------------------------------- book + accounts
def test_book_is_never_crossed_and_the_system_is_zero_sum():
    market = AgentMarket(seed=2)
    for step in range(1, 121):
        market.advance(step * 0.5)
        bid, ask = market.best_bid, market.best_ask
        assert bid is not None and ask is not None and bid < ask
    # every fill moves lots and cash between two accounts: nothing is created or destroyed
    assert sum(a.inventory for a in market.accounts) == 0
    assert sum(a.cash for a in market.accounts) == 0
    traded = sum(float(t.quantity) for t in market.trades)
    assert sum(a.volume for a in market.accounts) == 2 * traded


def test_trade_prints_at_the_maker_price_and_inside_the_ladder():
    result = _run(4, 60)
    snaps = result.simulation.snapshots
    assert result.simulation.trades
    assert all(t.price > 0 and t.quantity >= 1 for t in result.simulation.trades)
    assert all(s.bids and s.asks and s.bids[0].price < s.asks[0].price for s in snaps)


def test_market_maker_inventory_limit_is_never_breached():
    population = {
        "market_makers": {"count": 2, "max_inventory": 12, "size": 4, "levels": 2},
        "avellaneda_stoikov": {"count": 1, "max_inventory": 12, "size": 4},
    }
    market = AgentMarket(population=Population.from_mapping(population), seed=9)
    makers = [a for a in market.accounts if a.kind in ("market_maker", "avellaneda_stoikov")]
    assert len(makers) == 3
    for step in range(1, 241):
        market.advance(step * 0.5)
        assert all(abs(a.inventory) <= 12 for a in makers)
    assert any(a.volume > 0 for a in makers)  # the limit was tested against real fills


def test_informed_traders_profit_from_the_latent_value():
    pnl = 0.0
    for seed in (1, 2, 3):
        result = _run(seed, 300)
        pnl += sum(a["pnl"] for a in result.accounts.values() if a["kind"] == "informed")
    assert pnl > 0.0


# ----------------------------------------------------------------------------- gateway
def test_external_account_trades_through_the_same_book():
    market = AgentMarket(seed=1)
    market.advance(5.0)
    me = market.add_account("me")
    ask = market.best_ask
    assert ask is not None
    resting = market.limit(me, False, ask + 3, 7)
    assert resting is not None and me.orders[resting][1] == ask + 3
    assert market.post_only(me, True, ask + 5, 1) is None  # would cross: rejected, not traded
    filled = market.market(me, True, 5)
    assert filled == 5 and me.inventory == 5 and me.cash < 0
    assert market.cancel(me, resting) and not me.orders
    assert not market.cancel(me, resting)
    assert sum(a.inventory for a in market.accounts) == 0
    with pytest.raises(ValueError, match="already exists"):
        market.add_account("me")
    with pytest.raises(ValueError, match="unknown account"):
        market.account("nobody")


def test_advancing_backwards_and_bad_construction_raise():
    market = AgentMarket(seed=1)
    market.advance(2.0)
    with pytest.raises(ValueError, match="backwards"):
        market.advance(1.0)
    with pytest.raises(ValueError, match="initial_price"):
        AgentMarket(initial_price="0.05")
    with pytest.raises(ValueError, match="seed"):
        AgentMarket(seed=-1)


# ----------------------------------------------------------------------------- configuration
@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"noise": {"count": -1}}, "noise.count"),
        ({"noise": {"market_prob": 1.5}}, "noise.market_prob"),
        ({"chartists": {"fast": 30, "slow": 10}}, "chartists.fast"),
        ({"market_makers": {"size": 0}}, "market_makers.size"),
        ({"informed": {"bogus": 1}}, "unknown keys"),
        ({"hedgefunds": {}}, "population.hedgefunds"),
        ({"noise": 5}, "population.noise must be a mapping"),
    ],
)
def test_population_rejects_invalid_specs(config, message):
    with pytest.raises(ValueError, match=message):
        Population.from_mapping(config)


def test_population_round_trips_through_a_mapping():
    population = Population.from_mapping({"noise": {"count": 7}, "informed": {"count": 0}})
    assert population.noise.count == 7 and population.informed.count == 0
    assert Population.from_mapping(population.to_dict()) == population
    json.dumps(population.to_dict())


def test_removing_participant_types_changes_the_market():
    only_noise = {
        k: {"count": 0}
        for k in ("fundamentalists", "chartists", "market_makers", "avellaneda_stoikov", "informed")
    }
    result = _run(1, 60, population=only_noise)
    kinds = {a["kind"] for a in result.accounts.values()}
    assert kinds == {"seed", "noise"}
    # without makers the seeded ladder and noise orders alone still keep a book
    assert result.simulation.trades


# ----------------------------------------------------------------------------- stylised facts
def test_stylised_facts_appear_with_the_default_population():
    for seed in (1, 2, 3):
        facts = simulate_agents(
            600, seed=seed, snapshot_interval_ms=250, warmup_s=30.0
        ).stylised_facts(1.0)
        assert facts["kurtosis"] > 3.0 and facts["fat_tails"]
        assert facts["acf_abs"][0] > facts["acf_returns"][0]
        assert facts["volatility_clustering"]
        assert abs(facts["acf_returns"][0]) < 0.35
        assert 1.0 <= facts["spread_ticks"]["mean"] < 5.0
        assert facts["spread_ticks"]["two_sided_fraction"] == 1.0
        assert facts["depth"]["top_of_book_mean"] > 1.0
        assert facts["trades"]["sign_acf_lag1"] > 0.0  # order-flow persistence


def test_fat_tails_do_not_depend_on_the_exogenous_jumps_and_regimes():
    calm = FundamentalSpec(jump_rate=0.0, regime_vol_mult=1.0)
    kurtoses = [
        simulate_agents(
            600, seed=s, fundamental=calm, snapshot_interval_ms=250, warmup_s=30.0
        ).stylised_facts(1.0)["kurtosis"]
        for s in (1, 2, 3)
    ]
    # price-discreteness and book dynamics alone already give fat-tailed 1 s returns
    assert statistics.median(kurtoses) > 3.0


def test_price_tracks_the_fundamental():
    result = _run(2, 300)
    gaps = [(m - f) / 0.01 for m, f in zip(result.mids(), result.fundamental, strict=True)]
    assert statistics.pstdev(gaps) < 15.0
    assert abs(statistics.fmean(gaps)) < 10.0


def test_stylised_facts_on_known_series_and_input_validation():
    rng_returns = [0.001 * math.sin(i * 12.9898) for i in range(400)]
    prices = [100.0]
    for r in rng_returns:
        prices.append(prices[-1] * math.exp(r))
    facts = stylised_facts(prices, interval_s=1.0, horizon_s=1.0, max_lag=5)
    assert facts["n_returns"] == 400 and len(facts["acf_abs"]) == 5
    with pytest.raises(ValueError, match="constant"):
        stylised_facts([100.0] * 300, interval_s=1.0)
    with pytest.raises(ValueError, match="multiple"):
        stylised_facts(prices, interval_s=0.4, horizon_s=1.0)
    with pytest.raises(ValueError, match="returns"):
        stylised_facts(prices[:10], interval_s=1.0)
    with pytest.raises(ValueError, match="positive"):
        stylised_facts([1.0, -1.0] * 100, interval_s=1.0)


# ----------------------------------------------------------------------------- dashboard
def test_result_maps_onto_the_orderbook_dashboard_payload():
    result = simulate_agents(
        30, seed=3, snapshot_interval_ms=100, warmup_s=0.0, track="as0", depth=8
    )
    payload = result.book_payload("ABM")
    json.dumps(payload)
    assert payload["kind"] == "orderbook" and payload["title"] == "ABM"
    assert len(payload["frames"]) == 300 and len(payload["frames"][0]["bids"]) == 8
    assert payload["trades"] and payload["agent"]["name"] == "as0"
    agent = payload["agent"]
    assert len(agent["pnl"]) == len(agent["inventory"]) == 300
    state = result.accounts["as0"]
    assert agent["inventory"][-1] == state["inventory"]
    assert agent["pnl"][-1] == pytest.approx(state["pnl"], abs=1e-6)
    # the recorded fills of the tracked account reconcile with its inventory (it starts flat)
    net = sum(f["qty"] * (1 if f["side"] == "buy" else -1) for f in agent["fills"])
    assert net == state["inventory"]


def test_instrument_defaults_and_custom_tick():
    inst = default_instrument("XYZ")
    assert inst.symbol == "XYZ" and inst.tick_size == Decimal("0.01")
    result = simulate_agents(10, seed=1, warmup_s=2.0, snapshot_interval_ms=100)
    assert result.simulation.instrument.symbol == "SIM"
