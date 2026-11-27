"""Reference strategies for the HFT backtester (also what ``vietquant hft run`` drives)."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from vietquant.hft.engine import HftBacktest
from vietquant.hft.orders import TimeInForce


@dataclass(slots=True)
class MarketMaker:
    """Two-sided inventory-skewed quoter.

    Every ``interval_ns`` of local time it quotes ``qty_lots`` at ``mid - skew - half`` and
    ``mid + skew + half`` (ticks; ``skew = skew_ticks_per_lot * position``), snapped passively to
    the grid, and keeps at most one live order per side: a quote whose target price moved is
    cancelled and replaced under a fresh id.  Quoting a side stops at ``max_position`` lots.
    ``post_only`` sends GTX orders so a quote that would cross is rejected instead of taking.
    Only the strategy's local view (depth, position) is used.
    """

    half_spread_ticks: float = 2.0
    qty_lots: int = 1
    max_position: int = 5
    interval_ns: int = 100_000_000
    skew_ticks_per_lot: float = 0.5
    post_only: bool = True

    def __call__(self, bt: HftBacktest) -> None:
        tif = TimeInForce.GTX if self.post_only else TimeInForce.GTC
        live: dict[int, int] = {}  # side -> order id
        next_id = 1
        while bt.elapse(self.interval_ns):
            d = bt.depth
            if not (d.has_bid and d.has_ask):
                continue
            mid = (d.best_bid_tick + d.best_ask_tick) / 2.0
            skew = self.skew_ticks_per_lot * bt.position
            bid = int((mid - skew - self.half_spread_ticks) // 1)
            ask = -int(-(mid - skew + self.half_spread_ticks) // 1)
            asset = bt.asset  # snap to the venue's (possibly band-dependent) tick grid
            bid = asset.snap(min(bid, asset.step(d.best_ask_tick, -1)), True)
            ask = asset.snap(max(ask, asset.step(d.best_bid_tick, 1)), False)
            for side, price, allowed in (
                (1, bid, bt.position + self.qty_lots <= self.max_position),
                (-1, ask, bt.position - self.qty_lots >= -self.max_position),
            ):
                oid = live.get(side)
                order = bt.orders.get(oid) if oid is not None else None
                if order is not None and order.status.active:
                    if order.price == price and allowed:
                        continue
                    if order.req.name != "CANCEL":
                        bt.cancel(oid)  # type: ignore[arg-type]
                if not allowed or price < 1:
                    continue
                live[side] = next_id
                send = bt.submit_buy_ticks if side > 0 else bt.submit_sell_ticks
                send(next_id, price, self.qty_lots, tif)
                next_id += 1
            bt.clear_inactive_orders()


STRATEGIES: dict[str, Callable[..., Callable[[HftBacktest], None]]] = {"market_maker": MarketMaker}


def make_strategy(spec: dict[str, Any]) -> Callable[[HftBacktest], None]:
    """Build a strategy callable from config: ``{"name": "market_maker", ...params}`` or
    ``{"callable": "package.module:function", "params": {...}}`` (called ``fn(bt, **params)``)."""
    cfg = dict(spec)
    if "callable" in cfg:
        module, _, attr = str(cfg["callable"]).partition(":")
        if not module or not attr:
            raise ValueError("callable must look like 'package.module:function'")
        fn = getattr(importlib.import_module(module), attr)
        params = dict(cfg.get("params", {}))
        return lambda bt: fn(bt, **params)
    name = str(cfg.pop("name", "market_maker"))
    if name not in STRATEGIES:
        raise ValueError(
            f"unknown strategy {name!r}; choose from {sorted(STRATEGIES)} or use 'callable'"
        )
    return STRATEGIES[name](**cfg)
