"""Order-book runs: simulate, stream frames and build the ``kind = "orderbook"`` payload."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from vietquant.core.domain import AssetClass, Instrument
from vietquant.core.spec import _int, _number
from vietquant.market import micro
from vietquant.market.book import BookSnapshot
from vietquant.market.flow import FlowParams, MarketSimulation, iter_market
from vietquant.market.payload import book_payload, frame_dict, price_or_none, trade_dict
from vietquant.market.spec import BookSpec, book_spec


def run_book(spec: BookSpec) -> MarketSimulation:
    from vietquant.market.flow import simulate_market

    return simulate_market(
        spec.instrument,
        spec.params,
        duration_s=spec.duration_s,
        seed=spec.seed,
        snapshot_interval_ms=spec.snapshot_interval_ms,
        depth=spec.depth,
        agent=spec.agent,
    )


@dataclass(frozen=True, slots=True)
class BookRun:
    """A completed order-book simulation; renders as the interactive dashboard in notebooks."""

    spec: BookSpec
    simulation: MarketSimulation
    payload: dict[str, Any]

    def _repr_html_(self) -> str:
        from vietquant.viz.notebook import show

        return show(self.payload)._repr_html_()


def simulate_book(config: object) -> BookRun:
    """Validate an order-book config, simulate it, and keep spec, raw result and payload."""
    spec = book_spec(config)
    simulation = run_book(spec)
    return BookRun(spec, simulation, book_payload(spec, simulation))


def stream_frames(spec: BookSpec) -> Iterator[dict[str, Any]]:
    """Frames for live streaming, produced incrementally by the same simulator."""
    previous: BookSnapshot | None = None
    last: float | None = None
    agent = spec.agent
    for snapshot, trades, state in iter_market(
        spec.instrument,
        spec.params,
        duration_s=spec.duration_s,
        seed=spec.seed,
        snapshot_interval_ms=spec.snapshot_interval_ms,
        depth=spec.depth,
        agent=agent,
    ):
        ofi = 0.0 if previous is None else micro.order_flow_imbalance([previous, snapshot])[1]
        frame = frame_dict(snapshot, trades, ofi, last)
        last = frame["last_price"]
        frame["trades"] = [trade_dict(trade) for trade in trades]
        frame["agent"] = _agent_state(state)
        previous = snapshot
        yield frame


def _agent_state(state: Any) -> dict[str, Any] | None:
    if state is None:
        return None
    return {
        "inventory": float(state.inventory),
        "pnl": float(state.pnl),
        "bid": price_or_none(state.bid),
        "ask": price_or_none(state.ask),
    }


def evaluate_market_making(
    *, episodes: int = 5, seed: int = 0, episode_s: float = 60.0
) -> dict[str, dict[str, float]]:
    """Score reference quoting policies on the market-making environment.

    These baselines anchor any learned policy: a trained agent is only interesting if it
    beats the inventory-aware heuristic on the same seeds.
    """
    from vietquant.rl import book_policies
    from vietquant.rl.market_making import MarketMakingEnv, run_policy

    _int(episodes, "episodes", 1, 100)
    env = MarketMakingEnv(
        Instrument("SIM-PERP", AssetClass.PERPETUAL),
        FlowParams(),
        episode_s=_number(episode_s, "episode_s", 1.0, 3_600.0),
        seed=_int(seed, "seed", 0, 2**32 - 1),
    )
    widest = max(bid for bid, _ in env.action_table if bid is not None)
    policies = {
        "tight_symmetric": book_policies.fixed_spread(env, 1),
        "wide_symmetric": book_policies.fixed_spread(env, widest - 1),
        "inventory_skew": book_policies.inventory_skew(env),
    }
    return {name: run_policy(env, policy, episodes, seed) for name, policy in policies.items()}
