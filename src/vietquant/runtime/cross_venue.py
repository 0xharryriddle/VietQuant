"""Event-runtime market maker that quotes one venue at another venue's price.

:class:`CrossVenueMaker` is the paper / testnet / live counterpart of
:class:`vietquant.hft.strategies.CrossVenueMaker`: the same fair value
(``ref_mid * exp(basis)`` with an inventory skew), the same post-only quotes, the same
replacement threshold and the same pull on a quiet reference, written against
:class:`vietquant.runtime.strategy.Strategy` so it runs in a
:class:`~vietquant.runtime.node.TradingNode` with real feeds,
the risk engine, the OMS and the recorder.  The tick simulator uses integer
ticks and its own clock; this one uses ``Decimal`` prices and the node's clock, so the two give
the same decisions only up to rounding and event timing (see ``docs/cross-venue.md``).

Config name ``cross_venue_maker``::

    {"name": "cross_venue_maker", "params": {"instrument": "HYPERLIQUID:BTC",
     "reference": "BINANCE_USDM:BTCUSDT", "half_spread_bps": "2", "quote_size": "0.0001",
     "max_position": "0.0005", "requote_ticks": 3}}
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal

from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import Side
from vietquant.runtime.events import (
    BookDelta,
    BookSnapshot,
    FillEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    TimerEvent,
)
from vietquant.runtime.strategy import Strategy, to_decimal

_POST_ONLY = OrderSpec(post_only=True)
_NS = 1_000_000_000


class CrossVenueMaker(Strategy):
    """Quote ``instrument`` around a fair value taken from ``reference``.

    On every quote or book event of either instrument, every own fill, and a ``timer_ms`` timer
    (default 100 ms), it updates ``basis``, an exponentially weighted mean of
    ``log(mid / ref_mid)`` with half-life ``basis_halflife_s`` on the node clock, sets
    ``fair = ref_mid * exp(basis) * (1 - skew_bps / 1e4 * position / max_position)`` and wants a
    post-only bid at ``fair * (1 - half_spread_bps / 1e4)`` (rounded down to the tick ladder)
    and an ask at ``fair * (1 + half_spread_bps / 1e4)`` (rounded up), never through the touch.
    A working quote is cancelled and replaced once its price is ``requote_ticks`` ticks or more
    from the target.  Quoting a side stops when the position would pass ``max_position``.
    Nothing is quoted for ``warmup_s`` after both prices first exist, and both quotes are
    pulled while the reference mid has not changed for ``max_ref_age_s`` (0 turns this off).

    Counters: ``quotes_sent``, ``replaced``, ``stale_pulls`` (wake-ups with quotes pulled for a
    stale reference), ``fills``, ``rejected``.  After a rejection (a post-only quote that would
    cross, a risk limit) that side waits ``retry_s`` seconds (default 1) before quoting again, so
    a refusal cannot turn into an order storm.  Every ``report_s`` seconds (default 60; 0 turns
    it off) and at stop it logs ``cross_venue_maker status`` with the position, equity, realized
    and unrealized P&L, both mids, the basis and the counters, so a recording with
    ``kinds: "all"`` keeps a P&L trail.
    """

    name = "cross_venue_maker"

    def __init__(
        self,
        strategy_id: str | None = None,
        instruments: Sequence[str] = (),
        *,
        instrument: str | None = None,
        reference: str,
        half_spread_bps: Decimal | int | str = 2,
        quote_size: Decimal | int | str = 1,
        max_position: Decimal | int | str = 5,
        skew_bps: Decimal | int | str | None = None,
        basis_halflife_s: float = 30.0,
        warmup_s: float = 10.0,
        requote_ticks: int = 1,
        max_ref_age_s: float = 5.0,
        timer_ms: float = 100.0,
        report_s: float = 60.0,
        retry_s: float = 1.0,
    ) -> None:
        instrument = instrument or (instruments[0] if instruments else None)
        if instrument is None:
            raise ValueError("cross_venue_maker needs an instrument")
        if reference == instrument:
            raise ValueError("reference must be another instrument")
        super().__init__(strategy_id, tuple(dict.fromkeys([instrument, reference, *instruments])))
        self.instrument = instrument
        self.reference = reference
        self.half_spread_bps = to_decimal(half_spread_bps, "half_spread_bps")
        self.quote_size = to_decimal(quote_size, "quote_size")
        self.max_position = to_decimal(max_position, "max_position")
        self.skew_bps = (
            self.half_spread_bps if skew_bps is None else to_decimal(skew_bps, "skew_bps")
        )
        if not (self.half_spread_bps > 0 and self.quote_size > 0):
            raise ValueError("half_spread_bps and quote_size must be positive")
        if self.max_position < self.quote_size:
            raise ValueError("max_position must be at least quote_size")
        if isinstance(requote_ticks, bool) or not isinstance(requote_ticks, int):
            raise ValueError("requote_ticks must be a positive integer")
        if requote_ticks < 1:
            raise ValueError("requote_ticks must be a positive integer")
        for label, value in (
            ("basis_halflife_s", basis_halflife_s),
            ("warmup_s", warmup_s),
            ("max_ref_age_s", max_ref_age_s),
            ("timer_ms", timer_ms),
            ("report_s", report_s),
            ("retry_s", retry_s),
        ):
            if not (isinstance(value, int | float) and math.isfinite(value) and value >= 0):
                raise ValueError(f"{label} must be a finite number >= 0")
        if basis_halflife_s <= 0 or timer_ms <= 0:
            raise ValueError("basis_halflife_s and timer_ms must be positive")
        self.requote_ticks = requote_ticks
        self._tau_ns = basis_halflife_s * _NS / math.log(2.0)
        self._warmup_ns = int(warmup_s * _NS)
        self._max_age_ns = int(max_ref_age_s * _NS)
        self._timer_ns = max(1, int(timer_ms * 1_000_000))
        self._report_ns = int(report_s * _NS)
        self._retry_ns = int(retry_s * _NS)
        self._hold_until: dict[Side, int] = {}
        self._live: dict[Side, tuple[str, Decimal]] = {}
        self._basis: float | None = None
        self._t_basis = self._start = self._ref_t = 0
        self._last_ref: Decimal | None = None
        self.quotes_sent = 0
        self.replaced = 0
        self.stale_pulls = 0
        self.fills = 0
        self.rejected = 0

    # -- live tuning ----------------------------------------------------------------------

    #: Parameters :meth:`set_param` changes while the strategy runs.
    TUNABLE: tuple[str, ...] = (
        "half_spread_bps",
        "quote_size",
        "max_position",
        "skew_bps",
        "requote_ticks",
        "max_ref_age_s",
        "basis_halflife_s",
        "retry_s",
    )

    def params(self) -> dict[str, Decimal | int | float]:
        """The tunable parameters as they are now."""
        return {
            "half_spread_bps": self.half_spread_bps,
            "quote_size": self.quote_size,
            "max_position": self.max_position,
            "skew_bps": self.skew_bps,
            "requote_ticks": self.requote_ticks,
            "max_ref_age_s": self._max_age_ns / _NS,
            "basis_halflife_s": self._tau_ns * math.log(2.0) / _NS,
            "retry_s": self._retry_ns / _NS,
        }

    def set_param(self, name: str, value: Decimal | int | float | str) -> Decimal | int | float:
        """Change one of :attr:`TUNABLE` with the constructor's checks; returns the value now
        in force.  The next wake-up quotes with it (a working quote is replaced once its target
        moves ``requote_ticks``)."""
        if name not in self.TUNABLE:
            raise ValueError(f"{name!r} is not tunable; choose from {', '.join(self.TUNABLE)}")
        if name == "requote_ticks":
            ticks = int(Decimal(str(value)))
            if ticks < 1 or Decimal(str(value)) != ticks:
                raise ValueError("requote_ticks must be a positive integer")
            self.requote_ticks = ticks
            return ticks
        if name in ("max_ref_age_s", "basis_halflife_s", "retry_s"):
            seconds = float(value)
            if not (math.isfinite(seconds) and seconds >= 0):
                raise ValueError(f"{name} must be a finite number >= 0")
            if name == "basis_halflife_s":
                if seconds <= 0:
                    raise ValueError("basis_halflife_s must be positive")
                self._tau_ns = seconds * _NS / math.log(2.0)
            elif name == "max_ref_age_s":
                self._max_age_ns = int(seconds * _NS)
            else:
                self._retry_ns = int(seconds * _NS)
            return seconds
        number = to_decimal(value, name)
        if name in ("half_spread_bps", "quote_size") and number <= 0:
            raise ValueError(f"{name} must be positive")
        if name == "skew_bps" and number < 0:
            raise ValueError("skew_bps must be >= 0")
        size = number if name == "quote_size" else self.quote_size
        cap = number if name == "max_position" else self.max_position
        if cap < size:
            raise ValueError("max_position must be at least quote_size")
        setattr(self, name, number)
        return number

    # -- events ---------------------------------------------------------------------------

    def on_start(self) -> None:
        self.set_timer("requote", self._timer_ns)
        if self._report_ns > 0:
            self.set_timer("report", self._report_ns)

    def on_quote(self, event: QuoteTick) -> None:
        self._requote()

    def on_book(self, event: BookSnapshot | BookDelta) -> None:
        self._requote()

    def on_timer(self, event: TimerEvent) -> None:
        if event.name == "requote":
            self._requote()
        elif event.name == "report":
            self._report()

    def on_fill(self, event: FillEvent) -> None:
        if event.instrument == self.instrument:
            self.fills += 1
            self._requote()

    def on_order(self, event: OrderEvent) -> None:
        live = self._live.get(event.side)
        if live is None or live[0] != event.client_order_id or not event.state.is_terminal:
            return
        del self._live[event.side]
        if event.state is OrderState.REJECTED:
            self.rejected += 1
            self._hold_until[event.side] = self.clock.now_ns + self._retry_ns

    def on_stop(self) -> None:
        self.cancel_timer("requote")
        self.cancel_timer("report")
        self._report()

    def _report(self) -> None:
        book = self.portfolio
        self.log(
            "cross_venue_maker status",
            position=book.quantity(self.instrument),
            equity=book.equity,
            realized=book.realized_pnl,
            unrealized=book.unrealized_pnl,
            mid=self.cache.mid(self.instrument),
            ref_mid=self.cache.mid(self.reference),
            basis_bps=None if self._basis is None else round(self._basis * 1e4, 3),
            quotes_sent=self.quotes_sent,
            replaced=self.replaced,
            stale_pulls=self.stale_pulls,
            fills=self.fills,
            rejected=self.rejected,
        )

    # -- decisions ------------------------------------------------------------------------

    def _touch(self) -> tuple[Decimal, Decimal] | None:
        quote = self.cache.quote(self.instrument)
        if quote is not None and quote.bid is not None and quote.ask is not None:
            return quote.bid, quote.ask
        book = self.cache.book(self.instrument)
        if book is None:
            return None
        bid, ask = book.best_bid(), book.best_ask()
        return None if bid is None or ask is None else (bid.price, ask.price)

    def _requote(self) -> None:
        touch = self._touch()
        ref_mid = self.cache.mid(self.reference)
        if touch is None or ref_mid is None or ref_mid <= 0:
            return
        best_bid, best_ask = touch
        if best_ask <= best_bid:
            return
        now = self.clock.now_ns
        x = math.log(float((best_bid + best_ask) / 2) / float(ref_mid))
        if self._basis is None:
            self._basis, self._t_basis, self._start, self._ref_t = x, now, now, now
            self._last_ref = ref_mid
        else:
            dt = max(0, now - self._t_basis)
            self._basis += (1.0 - math.exp(-dt / self._tau_ns)) * (x - self._basis)
            self._t_basis = now
            if ref_mid != self._last_ref:
                self._last_ref, self._ref_t = ref_mid, now
        if now - self._start < self._warmup_ns:
            return
        stale = self._max_age_ns > 0 and now - self._ref_t > self._max_age_ns
        if stale:
            self.stale_pulls += 1
        position = self.portfolio.quantity(self.instrument)
        skew = 1 - self.skew_bps / 10_000 * position / self.max_position
        fair = Decimal(repr(float(ref_mid) * math.exp(self._basis))) * skew
        rules = self.rules(self.instrument)
        hs = self.half_spread_bps / 10_000
        bid = rules.ticks.round(fair * (1 - hs), Side.BUY)
        ask = rules.ticks.round(fair * (1 + hs), Side.SELL)
        bid = min(bid, best_ask - rules.ticks.tick(best_ask))
        ask = max(ask, best_bid + rules.ticks.tick(best_bid))
        lot = rules.lot_size
        size = (self.quote_size // lot) * lot
        if size <= 0:
            return
        self._place(Side.BUY, bid, size, not stale and position + size <= self.max_position)
        self._place(Side.SELL, ask, size, not stale and position - size >= -self.max_position)

    def _place(self, side: Side, price: Decimal, size: Decimal, allowed: bool) -> None:
        live = self._live.get(side)
        if live is not None:
            cid, working = live
            tick = self.rules(self.instrument).ticks.tick(working)
            if allowed and abs(working - price) < tick * self.requote_ticks:
                return
            self.cancel(cid)
            del self._live[side]
            if allowed:
                self.replaced += 1
        if not allowed or price <= 0 or self.clock.now_ns < self._hold_until.get(side, 0):
            return
        cid = self.submit(self.instrument, side, size, "limit", price, "gtc", spec=_POST_ONLY)
        self._live[side] = (cid, price)
        self.quotes_sent += 1
