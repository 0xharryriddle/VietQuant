"""Run results and statistics of the HFT backtester.

Equity is the exchange-truth mark ``cash + position * mid`` sampled on a time grid
(``record_interval_ns``).  Sharpe and Sortino use the *increments* of equity per bucket (currency
units, so they need no capital base) annualised with ``sqrt(periods_per_year)``; the default
``periods_per_year`` treats time as continuous (365 days).  Pass a session-aware value for
venues that trade a few hours a day.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.hft.orders import Fill, Status

if TYPE_CHECKING:
    from vietquant.hft.engine import HftBacktest

NS_PER_YEAR = 365 * 86_400 * 1_000_000_000


@dataclass(slots=True)
class HftResult:
    """Everything a run produced.

    ``samples`` rows are ``(ts_ns, position_lots, cash, mid_price)``; ``equity`` is the matching
    list of ``Decimal`` marks.  ``orders`` rows are ``(order_id, side, price_ticks, qty_lots,
    exec_qty, status, local_ts, arrival_ts, rest_ts, first_fill_ts, final_ts, front_at_arrival)``.
    """

    samples: list[tuple[int, int, Decimal, Decimal | None]]
    equity: list[Decimal]
    fills: list[Fill]
    orders: list[tuple]
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stats": {k: _plain(v) for k, v in self.stats.items()},
            "equity": [
                {"ts_ns": s[0], "position": s[1], "equity": str(e)}
                for s, e in zip(self.samples, self.equity, strict=True)
            ],
            "fills": [
                {
                    "exch_ts": f.exch_ts,
                    "order_id": f.order_id,
                    "side": f.side,
                    "price_ticks": f.price,
                    "qty_lots": f.qty,
                    "maker": f.maker,
                    "fee": str(f.fee),
                }
                for f in self.fills
            ],
        }


def _plain(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sharpe(increments: list[float], periods_per_year: float) -> float | None:
    """Mean over sample standard deviation of increments times ``sqrt(periods_per_year)``;
    ``None`` with fewer than two increments or zero variance."""
    if len(increments) < 2:
        return None
    sd = statistics.stdev(increments)
    if sd == 0.0:
        return None
    return statistics.fmean(increments) / sd * math.sqrt(periods_per_year)


def sortino(increments: list[float], periods_per_year: float) -> float | None:
    if len(increments) < 2:
        return None
    downside = math.sqrt(sum(min(x, 0.0) ** 2 for x in increments) / len(increments))
    if downside == 0.0:
        return None
    return statistics.fmean(increments) / downside * math.sqrt(periods_per_year)


def max_drawdown(equity: list[float]) -> float:
    """Largest peak-to-trough fall of the equity curve, in currency units (>= 0)."""
    peak = -math.inf
    worst = 0.0
    for value in equity:
        peak = max(peak, value)
        worst = max(worst, peak - value)
    return worst


def build_result(bt: HftBacktest, *, periods_per_year: float | None = None) -> HftResult:
    """Finalise a run: flush the last equity sample, log still-resting orders, compute stats."""
    asset = bt.asset
    mid = bt.x_depth.mid_price
    if mid is not None:
        bt._last_mid = mid
    last_ts = bt.now
    for ts in bt._tape_end_ts():
        last_ts = max(last_ts, ts)
    if bt.record_interval_ns is not None:
        bt._record_until(last_ts)
    samples = list(bt.samples)
    final_equity = bt.equity()
    equity = [
        state_equity
        for state_equity in (
            bal + pos * asset.lot_size * m * asset.multiplier if m is not None and pos else bal
            for _, pos, bal, m in samples
        )
    ]
    orders = list(bt.order_log)
    for o in bt.x_orders.values():
        orders.append(bt._record(o))

    interval = bt.record_interval_ns
    ppy = periods_per_year
    if ppy is None and interval:
        ppy = NS_PER_YEAR / interval
    series = [float(x) for x in equity]
    incs = [b - a for a, b in zip(series, series[1:], strict=False)]
    stats: dict[str, Any] = {
        "events_processed": bt.events_processed,
        "start_ts": bt.start_ts,
        "end_ts": last_ts,
        "final_equity": final_equity,
        "pnl": final_equity - bt.initial_cash,
        "fees": bt.x_state.fee,
        "final_position_lots": bt.x_state.position,
        "num_fills": len(bt.fills),
        "maker_fills": sum(1 for f in bt.fills if f.maker),
        "taker_fills": sum(1 for f in bt.fills if not f.maker),
        "traded_lots": bt.x_state.trading_volume,
        "traded_value": bt.x_state.trading_value,
        "max_abs_position_lots": _max_abs_position(bt.fills),
        "sharpe": sharpe(incs, ppy) if ppy else None,
        "sortino": sortino(incs, ppy) if ppy else None,
        "max_drawdown": max_drawdown(series) if series else 0.0,
        "samples": len(samples),
    }
    if bt.initial_cash:
        stats["return"] = float(stats["pnl"] / bt.initial_cash)
    stats.update(order_stats(orders, bt.counters))
    stats.update(queue_stats(orders))
    ent, resp = bt.entry_latencies, bt.response_latencies
    stats["mean_entry_latency_ns"] = statistics.fmean(ent) if ent else None
    stats["mean_response_latency_ns"] = statistics.fmean(resp) if resp else None
    return HftResult(samples, equity, list(bt.fills), orders, stats)


def _max_abs_position(fills: list[Fill]) -> int:
    pos = peak = 0
    for f in fills:
        pos += f.side * f.qty
        peak = max(peak, abs(pos))
    return peak


def order_stats(orders: list[tuple], counters: dict[str, int]) -> dict[str, Any]:
    """Order counts by outcome and fill ratios.

    ``fill_ratio`` is the share of orders that executed anything; ``qty_fill_ratio`` the share of
    ordered size executed.
    """
    n = len(orders)
    by_status: dict[str, int] = {}
    ordered = executed = traded = 0
    for row in orders:
        name = Status(row[5]).name.lower()
        by_status[name] = by_status.get(name, 0) + 1
        ordered += row[3]
        executed += row[4]
        traded += 1 if row[4] else 0
    return {
        "orders_submitted": counters.get("submitted", 0),
        "orders_logged": n,
        "orders_by_status": by_status,
        "fill_ratio": traded / n if n else None,
        "qty_fill_ratio": executed / ordered if ordered else None,
        "cancel_rejects": counters.get("cancel_rejects", 0),
        "cancel_races_lost": counters.get("cancel_races_lost", 0),
    }


def queue_stats(orders: list[tuple]) -> dict[str, Any]:
    """Queue statistics over orders that rested: queue ahead at arrival and the time from resting
    to the first fill (``wait``) for those that filled."""
    resting = [r for r in orders if r[8] >= 0]
    waits = [r[9] - r[8] for r in resting if r[9] >= 0]
    fronts = [r[11] for r in resting if math.isfinite(r[11])]
    return {
        "resting_orders": len(resting),
        "resting_filled": len(waits),
        "queue_fill_ratio": len(waits) / len(resting) if resting else None,
        "mean_queue_ahead_lots": statistics.fmean(fronts) if fronts else None,
        "median_wait_to_fill_ns": statistics.median(waits) if waits else None,
        "mean_wait_to_fill_ns": statistics.fmean(waits) if waits else None,
    }
