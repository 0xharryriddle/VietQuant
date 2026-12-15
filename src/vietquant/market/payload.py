"""The ``kind = "orderbook"`` dashboard payload of a market simulation, and its chart series.

:func:`book_payload` maps a :class:`~vietquant.market.flow.MarketSimulation` (from the
single-agent order-flow simulator or the agent-based market) onto the frame schema the
order-book dashboard renders; :func:`volume_profile`, :func:`spread_histogram` and
:func:`maker_decomposition` are the pure chart series it embeds.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from vietquant.core.domain import to_ms
from vietquant.core.payload import SIMULATION_WARNING, metric
from vietquant.market import micro
from vietquant.market.book import BookSnapshot, Trade
from vietquant.market.flow import MarketSimulation
from vietquant.market.spec import BookSpec

__all__ = [
    "book_payload",
    "frame_dict",
    "price_or_none",
    "maker_decomposition",
    "spread_histogram",
    "trade_dict",
    "volume_profile",
]


def price_or_none(value: Decimal | None) -> float | None:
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
        "mid": price_or_none(snapshot.mid),
        "microprice": price_or_none(snapshot.microprice),
        "spread": price_or_none(snapshot.spread),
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
    metrics = [metric(key, label, summary.get(key), fmt) for key, label, fmt in _BOOK_METRICS]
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
            "bid": [price_or_none(v) for v in report.bid],
            "ask": [price_or_none(v) for v in report.ask],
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
        agent["spread_pnl"], agent["inventory_pnl"] = maker_decomposition(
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
            [price_or_none(snapshot.mid) for snapshot in snapshots],
        )
        metrics.append(metric("agent_pnl", "Maker P&L", final_pnl, "money"))
        metrics.append(metric("agent_fills", "Maker fills", len(report.fills), "int"))
        final_inventory = agent["inventory"][-1] if agent["inventory"] else None
        metrics.append(metric("agent_inventory", "Maker inventory", final_inventory, "num"))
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
        "volume_profile": volume_profile(trades, tick),
        "spread_hist": spread_histogram([frame["spread"] for frame in frames], tick),
    }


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


def volume_profile(
    trades: Sequence[Mapping[str, Any]], tick: float, max_bins: int = 80
) -> dict[str, list[float]]:
    """Traded quantity by price bucket, split by aggressor side.

    Buckets are whole multiples of ``tick`` (widened to keep at most ``max_bins``); the
    reported ``price`` is the bucket's lower edge.
    """
    if not tick > 0.0:
        raise ValueError("tick must be positive")
    if not trades:
        return {"price": [], "buy": [], "sell": []}
    lo = min(float(t["price"]) for t in trades)
    hi = max(float(t["price"]) for t in trades)
    span = round((hi - lo) / tick) + 1
    width = max(1, math.ceil(span / max_bins))
    origin = math.floor(lo / tick + 1e-9)
    buy: dict[int, float] = {}
    sell: dict[int, float] = {}
    for trade in trades:
        bucket = (math.floor(float(trade["price"]) / tick + 1e-9) - origin) // width
        side = buy if trade["side"] == "buy" else sell
        side[bucket] = side.get(bucket, 0.0) + float(trade["qty"])
    last = max([*buy, *sell])
    return {
        "price": [round((origin + k * width) * tick, 10) for k in range(last + 1)],
        "buy": [buy.get(k, 0.0) for k in range(last + 1)],
        "sell": [sell.get(k, 0.0) for k in range(last + 1)],
    }


def spread_histogram(spreads: Sequence[float | None], tick: float) -> dict[str, list]:
    """Distribution of the quoted spread in whole ticks (the top bucket is open ended)."""
    if not tick > 0.0:
        raise ValueError("tick must be positive")
    counts: dict[int, int] = {}
    for spread in spreads:
        if spread is None or not math.isfinite(spread) or spread < 0.0:
            continue
        key = max(1, round(spread / tick))
        counts[min(key, 20)] = counts.get(min(key, 20), 0) + 1
    if not counts:
        return {"ticks": [], "count": []}
    ticks = list(range(1, max(counts) + 1))
    return {"ticks": ticks, "count": [counts.get(k, 0) for k in ticks]}


def maker_decomposition(
    report_ns: Sequence[int],
    pnl: Sequence[float],
    fills: Sequence[Mapping[str, Any]],
    snapshot_ns: Sequence[int],
    snapshot_mid: Sequence[float | None],
) -> tuple[list[float], list[float]]:
    """Cumulative spread capture and the inventory / mark-to-market remainder.

    Each fill earns ``±(mid - price) * qty`` (``+`` for a maker buy) against the mid of the
    latest snapshot at or before it; the remainder ``pnl - spread capture`` is what
    inventory carried through price moves earned.  Both are aligned to ``report_ns``.
    """
    if len(report_ns) != len(pnl) or len(snapshot_ns) != len(snapshot_mid):
        raise ValueError("report and snapshot columns must have equal length")
    events: list[tuple[int, float]] = []
    for fill in fills:
        stamp = int(fill["ts_ns"])
        index = bisect_right(snapshot_ns, stamp) - 1
        mid = None
        while index >= 0 and mid is None:
            mid = snapshot_mid[index]
            index -= 1
        if mid is None:
            continue
        sign = 1.0 if fill["side"] == "buy" else -1.0
        events.append((stamp, sign * (mid - float(fill["price"])) * float(fill["qty"])))
    events.sort()
    capture: list[float] = []
    total = 0.0
    cursor = 0
    for stamp in report_ns:
        while cursor < len(events) and events[cursor][0] <= stamp:
            total += events[cursor][1]
            cursor += 1
        capture.append(total)
    return capture, [p - c for p, c in zip(pnl, capture, strict=True)]
