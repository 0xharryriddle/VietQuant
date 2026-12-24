"""Latest-state cache, event-sourced: feed it every event and ask for the newest of each kind.

Per instrument it keeps the last quote, trade and status (and the last status that carried
prices, so a session flag does not erase the day's price band), an order book built from snapshots
and deltas, and a bounded history of closed bars per interval.  Orders, positions, the account
and recent fills are kept from ``OrderEvent`` / ``PositionEvent`` / ``AccountEvent`` /
``FillEvent`` as the runtime publishes them.  Nothing here looks ahead: the cache holds
exactly what has been delivered so far.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from decimal import Decimal

from vietquant.core.domain import Side
from vietquant.runtime.events import (
    AccountEvent,
    BarEvent,
    BookDelta,
    BookLevel,
    BookSnapshot,
    Event,
    FillEvent,
    OrderEvent,
    PositionEvent,
    QuoteTick,
    StatusEvent,
    TradeTick,
    interval_ns,
)


class OrderBook:
    """Price-level book rebuilt from ``BookSnapshot`` and ``BookDelta`` events."""

    __slots__ = ("asks", "bids", "sequence", "ts_event", "ts_init")

    def __init__(self) -> None:
        self.bids: dict[Decimal, Decimal] = {}
        self.asks: dict[Decimal, Decimal] = {}
        self.sequence = 0
        self.ts_event = 0  # the newest exchange stamp applied
        self.ts_init = 0

    def apply_snapshot(self, event: BookSnapshot) -> None:
        self.bids = {lv.price: lv.size for lv in event.bids if lv.size > 0}
        self.asks = {lv.price: lv.size for lv in event.asks if lv.size > 0}
        self.sequence = event.sequence
        self.ts_event = max(self.ts_event, event.ts_event)
        self.ts_init = event.ts_init

    def apply_delta(self, event: BookDelta) -> None:
        side = self.bids if event.side is Side.BUY else self.asks
        if event.size > 0:
            side[event.price] = event.size
        else:
            side.pop(event.price, None)
        self.sequence = event.sequence or self.sequence
        self.ts_event = max(self.ts_event, event.ts_event)
        self.ts_init = event.ts_init

    def best_bid(self) -> BookLevel | None:
        if not self.bids:
            return None
        price = max(self.bids)
        return BookLevel(price=price, size=self.bids[price])

    def best_ask(self) -> BookLevel | None:
        if not self.asks:
            return None
        price = min(self.asks)
        return BookLevel(price=price, size=self.asks[price])

    def levels(self, side: Side, depth: int | None = None) -> list[BookLevel]:
        """Levels best first: bids descending, asks ascending."""
        book = self.bids if side is Side.BUY else self.asks
        prices = sorted(book, reverse=side is Side.BUY)[:depth]
        return [BookLevel(price=p, size=book[p]) for p in prices]

    def size_at(self, side: Side, price: Decimal) -> Decimal:
        return (self.bids if side is Side.BUY else self.asks).get(price, Decimal(0))

    @property
    def mid(self) -> Decimal | None:
        bid, ask = self.best_bid(), self.best_ask()
        return None if bid is None or ask is None else (bid.price + ask.price) / 2


class Cache:
    """Latest market and order state; ``bar_history`` bounds the bars kept per series and
    ``retain_orders`` (``None``: all) the finished orders kept, oldest forgotten first."""

    def __init__(
        self, bar_history: int = 1000, fill_history: int = 1000, retain_orders: int | None = None
    ) -> None:
        if bar_history < 1 or fill_history < 1:
            raise ValueError("bar_history and fill_history must be positive")
        if retain_orders is not None and retain_orders < 1:
            raise ValueError("retain_orders must be positive or None")
        self._bar_history = bar_history
        self._quotes: dict[str, QuoteTick] = {}
        self._trades: dict[str, TradeTick] = {}
        self._status: dict[str, StatusEvent] = {}
        self._bands: dict[str, StatusEvent] = {}  # the latest status with a price, by instrument
        self._books: dict[str, OrderBook] = {}
        self._bars: dict[tuple[str, str], deque[BarEvent]] = {}
        self._orders: dict[str, OrderEvent] = {}
        self._retain_orders = retain_orders
        self._done_orders: deque[str] = deque()
        self._positions: dict[str, PositionEvent] = {}
        self._account: AccountEvent | None = None
        self._fills: deque[FillEvent] = deque(maxlen=fill_history)
        self.last_ts_init = 0

    def update(self, event: Event) -> None:
        """Fold one event into the cache (unknown event kinds are ignored)."""
        self.last_ts_init = max(self.last_ts_init, event.ts_init)
        kind = type(event)
        if kind is TradeTick:
            if not event.off_book:  # type: ignore[attr-defined]  # no price of the book
                last = self._trades.get(event.instrument)  # type: ignore[attr-defined]
                # a late print does not replace a newer one; a stamp ahead of the node clock
                # counts as its arrival, so that it cannot hold the price for ever
                if last is None or min(event.ts_event, event.ts_init) >= min(
                    last.ts_event, last.ts_init
                ):
                    self._trades[event.instrument] = event  # type: ignore[attr-defined]
        elif kind is QuoteTick:
            self._quotes[event.instrument] = event  # type: ignore[attr-defined]
        elif kind is BarEvent:
            key = (event.instrument, event.interval)  # type: ignore[attr-defined]
            series = self._bars.get(key)
            if series is None:
                series = self._bars[key] = deque(maxlen=self._bar_history)
            series.append(event)  # type: ignore[arg-type]
        elif kind is BookSnapshot or kind is BookDelta:
            book = self._books.get(event.instrument)  # type: ignore[attr-defined]
            if book is None:
                book = self._books[event.instrument] = OrderBook()  # type: ignore[attr-defined]
            if kind is BookSnapshot:
                book.apply_snapshot(event)  # type: ignore[arg-type]
            else:
                book.apply_delta(event)  # type: ignore[arg-type]
        elif kind is StatusEvent:
            status: StatusEvent = event  # type: ignore[assignment]
            self._status[status.instrument] = status
            if any(p is not None for p in (status.reference, status.floor, status.ceiling)):
                self._bands[status.instrument] = status
        elif kind is OrderEvent:
            cid = event.client_order_id  # type: ignore[attr-defined]
            self._orders[cid] = event  # type: ignore[assignment]
            if self._retain_orders is not None and event.state.is_terminal:  # type: ignore[attr-defined]
                done = self._done_orders
                done.append(cid)
                while len(done) > self._retain_orders:
                    self._orders.pop(done.popleft(), None)
        elif kind is FillEvent:
            self._fills.append(event)  # type: ignore[arg-type]
        elif kind is PositionEvent:
            self._positions[event.instrument] = event  # type: ignore[attr-defined]
        elif kind is AccountEvent:
            self._account = event

    # -- market data ------------------------------------------------------------------

    def quote(self, instrument: str) -> QuoteTick | None:
        return self._quotes.get(instrument)

    def trade(self, instrument: str) -> TradeTick | None:
        """The newest trade of the main order book (``TradeTick.off_book`` ones are not kept)."""
        return self._trades.get(instrument)

    def book(self, instrument: str) -> OrderBook | None:
        return self._books.get(instrument)

    def prints(self, of: str, since_ns: int) -> Iterator[int]:
        """Times after ``since_ns`` at which a main order book is known to have traded: the
        newest trade, and the open of each bar with volume, of the instrument ``of`` or, for
        ``"VENUE:"``, of every instrument of the venue."""
        venue = of.endswith(":")
        for name, trade in self._trades.items():
            if (name.startswith(of) if venue else name == of) and trade.ts_event > since_ns:
                yield trade.ts_event
        for (name, interval), series in self._bars.items():
            length = interval_ns(interval)
            if length is None or not (name.startswith(of) if venue else name == of):
                continue
            for bar in reversed(series):
                if bar.ts_event - length <= since_ns:
                    break
                if bar.volume > 0:
                    yield bar.ts_event - length

    def venue_data_since(self, venue: str, since_ns: int, quotes: bool = True) -> bool:
        """Whether an instrument of ``venue`` has traded on the main book (:meth:`prints`), or
        with ``quotes`` had a quote or a book change, stamped by the exchange at or after
        ``since_ns``.  Looked up on demand."""
        prefix = f"{venue}:"
        if next(self.prints(prefix, since_ns - 1), None) is not None:
            return True
        return quotes and any(
            name.startswith(prefix) and item.ts_event >= since_ns
            for items in (self._quotes, self._books)
            for name, item in items.items()
        )

    def status(self, instrument: str) -> StatusEvent | None:
        return self._status.get(instrument)

    def band(self, instrument: str) -> StatusEvent | None:
        """The latest status of ``instrument`` that carried a reference, floor or ceiling price.
        A status that changes only the trading state (a session flag, an auction) leaves it."""
        return self._bands.get(instrument)

    def bar(self, instrument: str, interval: str | None = None) -> BarEvent | None:
        """Latest closed bar; without ``interval`` the most recently closed across intervals."""
        if interval is not None:
            series = self._bars.get((instrument, interval))
            return series[-1] if series else None
        latest = [s[-1] for (i, _), s in self._bars.items() if i == instrument and s]
        return max(latest, key=lambda b: b.ts_init) if latest else None

    def bars(self, instrument: str, interval: str, n: int | None = None) -> list[BarEvent]:
        """Up to ``n`` latest closed bars, oldest first."""
        series = self._bars.get((instrument, interval))
        if not series:
            return []
        return list(series) if n is None else list(series)[-n:]

    def mid(self, instrument: str) -> Decimal | None:
        """Mid of the best quote (or of the book); ``None`` without a two-sided market."""
        quote = self._quotes.get(instrument)
        if quote is not None and quote.bid is not None and quote.ask is not None:
            return (quote.bid + quote.ask) / 2
        book = self._books.get(instrument)
        return None if book is None else book.mid

    def price(self, instrument: str) -> Decimal | None:
        """Best available price: last trade, else last bar close, else mid."""
        trade = self._trades.get(instrument)
        bar = self.bar(instrument)
        if trade is not None and (bar is None or trade.ts_init >= bar.ts_init):
            return trade.price
        if bar is not None:
            return bar.close
        return self.mid(instrument)

    def reference_price(self, instrument: str) -> Decimal | None:
        """The reference price of the latest status that carried prices (:meth:`band`)."""
        status = self._bands.get(instrument)
        return None if status is None else status.reference

    # -- orders, positions, account ---------------------------------------------------

    def order(self, client_order_id: str) -> OrderEvent | None:
        return self._orders.get(client_order_id)

    def orders(self, instrument: str | None = None, *, open_only: bool = False) -> list[OrderEvent]:
        return [
            o
            for o in self._orders.values()
            if (instrument is None or o.instrument == instrument)
            and not (open_only and o.state.is_terminal)
        ]

    def position(self, instrument: str) -> PositionEvent | None:
        return self._positions.get(instrument)

    def positions(self) -> list[PositionEvent]:
        return [p for _, p in sorted(self._positions.items())]

    def account(self) -> AccountEvent | None:
        return self._account

    def fills(self, instrument: str | None = None) -> list[FillEvent]:
        return [f for f in self._fills if instrument is None or f.instrument == instrument]
