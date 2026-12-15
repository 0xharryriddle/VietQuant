"""Order-book runs: simulate, stream frames and build the ``kind = "orderbook"`` payload."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from vietquant.core.domain import AssetClass, Instrument, to_ms
from vietquant.core.spec import _int, _number
from vietquant.lab.summary import SIMULATION_WARNING, _metric
from vietquant.market import micro
from vietquant.market.book import BookSnapshot, Trade
from vietquant.market.flow import (
    FlowParams,
    MarketSimulation,
    iter_market,
)
from vietquant.market.spec import BookSpec, book_spec
from vietquant.viz import insights


def _price(value: Decimal | None) -> float | None:
    return None if value is None else float(value)


def frame_dict(
    snapshot: BookSnapshot, trades: Sequence[Trade], ofi: float, previous_last: float | None
) -> dict[str, Any]:
    """One snapshot interval in the dashboard frame schema."""
    volume = sum(float(trade.quantity) for trade in trades)
    last = float(trades[-1].price) if trades else previous_last
    return {
        "t": to_ms(snapshot.ts_ns),
        "bids": [[float(level.price), float(level.quantity)] for level in snapshot.bids],
        "asks": [[float(level.price), float(level.quantity)] for level in snapshot.asks],
        "mid": _price(snapshot.mid),
        "microprice": _price(snapshot.microprice),
        "spread": _price(snapshot.spread),
        "imbalance": snapshot.imbalance(1),
        "ofi": ofi,
        "last_price": last,
        "volume": volume,
    }


def trade_dict(trade: Trade) -> dict[str, Any]:
    return {
        "t": to_ms(trade.ts_ns),
        "price": float(trade.price),
        "qty": float(trade.quantity),
        "side": trade.aggressor.value,
    }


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


def book_payload(spec: BookSpec, simulation: MarketSimulation) -> dict[str, Any]:
    """Map a market simulation onto the ``kind = "orderbook"`` dashboard schema."""
    snapshots = simulation.snapshots
    ofi = micro.order_flow_imbalance(snapshots)
    trades_by_frame = _bucket_trades(snapshots, simulation.trades)
    frames = []
    last: float | None = None
    for snapshot, frame_ofi, trades in zip(snapshots, ofi, trades_by_frame, strict=True):
        frame = frame_dict(snapshot, trades, frame_ofi, last)
        last = frame["last_price"]
        frames.append(frame)
    summary = micro.microstructure_summary(snapshots, simulation.trades)
    metrics = [_metric(key, label, summary.get(key), fmt) for key, label, fmt in _BOOK_METRICS]
    trades = [trade_dict(trade) for trade in simulation.trades]
    tick = float(spec.instrument.tick_size)
    agent = None
    report = simulation.agent_report
    if report is not None:
        agent = {
            "name": report.name,
            "t": [to_ms(t) for t in report.ts_ns],
            "inventory": [float(v) for v in report.inventory],
            "pnl": [float(v) for v in report.pnl],
            "bid": [_price(v) for v in report.bid],
            "ask": [_price(v) for v in report.ask],
            "fills": [
                {
                    "t": to_ms(fill.ts_ns),
                    "price": float(fill.price),
                    "qty": float(fill.quantity),
                    "side": fill.side.value,
                }
                for fill in report.fills
            ],
        }
        final_pnl = agent["pnl"][-1] if agent["pnl"] else None
        agent["spread_pnl"], agent["inventory_pnl"] = insights.maker_decomposition(
            list(report.ts_ns),
            agent["pnl"],
            [
                {
                    "ts_ns": fill.ts_ns,
                    "price": float(fill.price),
                    "qty": float(fill.quantity),
                    "side": fill.side.value,
                }
                for fill in report.fills
            ],
            [snapshot.ts_ns for snapshot in snapshots],
            [_price(snapshot.mid) for snapshot in snapshots],
        )
        metrics.append(_metric("agent_pnl", "Maker P&L", final_pnl, "money"))
        metrics.append(_metric("agent_fills", "Maker fills", len(report.fills), "int"))
        final_inventory = agent["inventory"][-1] if agent["inventory"] else None
        metrics.append(_metric("agent_inventory", "Maker inventory", final_inventory, "num"))
    return {
        "kind": "orderbook",
        "title": spec.title,
        "subtitle": (
            f"{spec.instrument.symbol} · {spec.duration_s:g}s · seed {spec.seed} · "
            f"{len(frames)} snapshots @ {spec.snapshot_interval_ms}ms"
        ),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warnings": [SIMULATION_WARNING],
        "instrument": {
            "symbol": spec.instrument.symbol,
            "tick_size": float(spec.instrument.tick_size),
            "currency": spec.instrument.currency,
        },
        "metrics": metrics,
        "frames": frames,
        "trades": trades,
        "agent": agent,
        "volume_profile": insights.volume_profile(trades, tick),
        "spread_hist": insights.spread_histogram([frame["spread"] for frame in frames], tick),
    }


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


_BOOK_METRICS = (
    ("trades", "Trades", "int"),
    ("volume", "Volume", "num"),
    ("vwap", "VWAP", "num"),
    ("mean_spread", "Mean spread", "num"),
    ("mean_spread_bps", "Mean spread", "bps"),
    ("mean_depth_imbalance", "Depth imbalance (5 lvl)", "ratio"),
    ("realized_volatility", "Realized volatility (session)", "pct"),
    ("trade_sign_autocorrelation_lag1", "Trade-sign autocorr", "ratio"),
    ("kyle_lambda", "Kyle λ", "num"),
    ("kyle_r2", "Kyle R²", "ratio"),
)


def _bucket_trades(snapshots: Sequence[BookSnapshot], trades: Sequence[Trade]) -> list[list[Trade]]:
    """Assign each trade to the first snapshot at or after it."""
    buckets: list[list[Trade]] = [[] for _ in snapshots]
    index = 0
    for trade in trades:
        while index < len(snapshots) - 1 and snapshots[index].ts_ns < trade.ts_ns:
            index += 1
        if snapshots and trade.ts_ns <= snapshots[index].ts_ns:
            buckets[index].append(trade)
    return buckets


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
        "bid": _price(state.bid),
        "ask": _price(state.ask),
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
