"""Market-by-price book (integer ticks / lots) used by both clocks of the backtester."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vietquant.hft.asset import HftAsset

NO_ASK = 1 << 62  # best_ask_tick when there are no asks (so ``price >= best_ask`` is false)
NO_BID = 0  # best_bid_tick when there are no bids


class Depth:
    """Price -> size maps per side with cached best prices.

    ``best_bid_tick`` is 0 and ``best_ask_tick`` is ``NO_ASK`` on an empty side.  Also keeps the
    ``orders`` map of market-by-order feeds (``order_id -> (side, price, qty)``).
    """

    __slots__ = ("asks", "asset", "best_ask", "best_bid", "bids", "lot_size", "orders", "tick_size")

    def __init__(
        self, tick_size: Decimal, lot_size: Decimal, asset: HftAsset | None = None
    ) -> None:
        self.tick_size = tick_size
        self.lot_size = lot_size
        self.asset = asset
        self.bids: dict[int, int] = {}
        self.asks: dict[int, int] = {}
        self.best_bid = NO_BID
        self.best_ask = NO_ASK
        self.orders: dict[int, tuple[int, int, int]] = {}

    # ---- mutation -----------------------------------------------------------------------

    def set_level(self, side: int, price: int, qty: int) -> int:
        """Set a level's absolute size (0 deletes) and return the previous size.

        A bid at or above the best ask (or an ask at or below the best bid) purges the opposite
        levels it crosses: a consistent feed never rests crossed, so those levels are stale.
        """
        if side > 0:
            levels = self.bids
            prev = levels.get(price, 0)
            if qty > 0:
                levels[price] = qty
                if price > self.best_bid:
                    self.best_bid = price
                if price >= self.best_ask:
                    self._purge(False, price)
            elif prev:
                del levels[price]
                if price == self.best_bid:
                    self.best_bid = max(levels) if levels else NO_BID
        else:
            levels = self.asks
            prev = levels.get(price, 0)
            if qty > 0:
                levels[price] = qty
                if price < self.best_ask:
                    self.best_ask = price
                if price <= self.best_bid:
                    self._purge(True, price)
            elif prev:
                del levels[price]
                if price == self.best_ask:
                    self.best_ask = min(levels) if levels else NO_ASK
        return prev

    def _purge(self, bids: bool, price: int) -> None:
        if bids:
            for p in [p for p in self.bids if p >= price]:
                del self.bids[p]
            self.best_bid = max(self.bids) if self.bids else NO_BID
        else:
            for p in [p for p in self.asks if p <= price]:
                del self.asks[p]
            self.best_ask = min(self.asks) if self.asks else NO_ASK

    def clear(self, side: int = 0) -> None:
        """Drop one side (1 bids, -1 asks) or both (0), including market-by-order state."""
        if side >= 0:
            self.bids.clear()
            self.best_bid = NO_BID
        if side <= 0:
            self.asks.clear()
            self.best_ask = NO_ASK
        if side == 0:
            self.orders.clear()
        else:
            self.orders = {k: v for k, v in self.orders.items() if v[0] != side}

    # ---- strategy-facing reads -----------------------------------------------------------

    @property
    def best_bid_tick(self) -> int:
        return self.best_bid

    @property
    def best_ask_tick(self) -> int:
        return self.best_ask if self.asks else NO_ASK

    @property
    def has_bid(self) -> bool:
        return bool(self.bids)

    @property
    def has_ask(self) -> bool:
        return bool(self.asks)

    @property
    def best_bid_price(self) -> Decimal | None:
        return self.best_bid * self.tick_size if self.bids else None

    @property
    def best_ask_price(self) -> Decimal | None:
        return self.best_ask * self.tick_size if self.asks else None

    @property
    def mid_price(self) -> Decimal | None:
        if not (self.bids and self.asks):
            return None
        return (self.best_bid + self.best_ask) * self.tick_size / 2

    @property
    def spread_ticks(self) -> int | None:
        if not (self.bids and self.asks):
            return None
        return self.best_ask - self.best_bid

    def bid_qty_at_tick(self, tick: int) -> int:
        return self.bids.get(tick, 0)

    def ask_qty_at_tick(self, tick: int) -> int:
        return self.asks.get(tick, 0)

    def bid_levels(self, n: int = 10) -> list[tuple[int, int]]:
        """Best-first ``(tick, lots)`` pairs."""
        return [(p, self.bids[p]) for p in sorted(self.bids, reverse=True)[:n]]

    def ask_levels(self, n: int = 10) -> list[tuple[int, int]]:
        return [(p, self.asks[p]) for p in sorted(self.asks)[:n]]

    def to_ticks(self, price: Decimal) -> int:
        """Price to integer ticks; with an asset the tick ladder is enforced."""
        if self.asset is not None:
            return self.asset.to_ticks(price)
        steps = price / self.tick_size
        if steps != steps.to_integral_value():
            raise ValueError(f"price {price} is not on the {self.tick_size} tick grid")
        return int(steps)
