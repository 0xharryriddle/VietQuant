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
from collections import deque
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
_POSITIVE_SECONDS = frozenset(
    ("basis_halflife_s", "vol_window_s", "trend_halflife_s", "breaker_window_s")
)
_SECONDS = _POSITIVE_SECONDS | frozenset(
    (
        "max_ref_age_s",
        "retry_s",
        "breaker_pause_s",
        "tox_horizon_s",
        "tox_pause_s",
    )
)


class _Regime:
    """Regime state of :class:`CrossVenueMaker`: short-term volatility and drift of the reference
    mid, the fast-move breaker and the fill-markout guard.

    Plain floats and nanoseconds, the same arithmetic as ``_Regime`` of
    :class:`vietquant.hft.strategies.CrossVenueMaker` (``tests/test_regime_maker.py`` holds the
    two engines to the same quotes).  ``x`` is ``log(ref_mid)``.
    """

    __slots__ = (
        "breaker_bps",
        "breaker_ns",
        "breaker_pause_ns",
        "breaker_trips",
        "hi",
        "lo",
        "pause_until",
        "pending",
        "recent",
        "sig2",
        "t_last",
        "tox_bps",
        "tox_horizon_ns",
        "tox_n",
        "tox_pause_ns",
        "tox_trips",
        "trend",
        "trend_tau",
        "vol_tau",
        "x_last",
    )

    def __init__(
        self,
        vol_window_ns: float,
        trend_halflife_ns: float,
        breaker_bps: float,
        breaker_ns: int,
        breaker_pause_ns: int,
        tox_bps: float,
        tox_horizon_ns: int,
        tox_n: int,
        tox_pause_ns: int,
    ) -> None:
        self.vol_tau = vol_window_ns
        self.trend_tau = trend_halflife_ns / math.log(2.0)
        self.breaker_bps, self.breaker_ns, self.breaker_pause_ns = (
            breaker_bps,
            breaker_ns,
            breaker_pause_ns,
        )
        self.tox_bps, self.tox_horizon_ns, self.tox_n = tox_bps, tox_horizon_ns, tox_n
        self.tox_pause_ns = tox_pause_ns
        self.sig2 = 0.0
        self.trend = self.x_last = 0.0
        self.t_last = -1
        self.pause_until = 0
        self.breaker_trips = self.tox_trips = 0
        self.hi: deque[tuple[int, float]] = deque()
        self.lo: deque[tuple[int, float]] = deque()
        self.pending: deque[tuple[int, int, float]] = deque()
        self.recent: deque[float] = deque(maxlen=max(1, tox_n))

    def observe(self, now: int, x: float) -> None:
        """Fold in the reference ``log(mid)`` seen at ``now``."""
        if self.t_last < 0:
            self.trend = self.x_last = x
            self.t_last = now
            return
        dt = now - self.t_last
        moved = x != self.x_last
        if self.vol_tau > 0 and (moved or self.sig2 > 0.0):
            self.sig2 *= math.exp(-dt / self.vol_tau)
            if moved:
                r = (x - self.x_last) * 1e4
                self.sig2 += r * r
        if self.trend_tau > 0 and dt > 0:
            self.trend += (1.0 - math.exp(-dt / self.trend_tau)) * (x - self.trend)
        if self.breaker_bps > 0:
            hi, lo = self.hi, self.lo
            while hi and hi[-1][1] <= x:
                hi.pop()
            hi.append((now, x))
            while lo and lo[-1][1] >= x:
                lo.pop()
            lo.append((now, x))
            cut = now - self.breaker_ns
            while hi and hi[0][0] < cut:
                hi.popleft()
            while lo and lo[0][0] < cut:
                lo.popleft()
            if hi and (hi[0][1] - lo[0][1]) * 1e4 > self.breaker_bps:
                if now >= self.pause_until:
                    self.breaker_trips += 1
                self.pause_until = max(self.pause_until, now + self.breaker_pause_ns)
        self.x_last, self.t_last = x, now

    @property
    def sigma_bps(self) -> float:
        return math.sqrt(self.sig2)

    def drift_bps(self, x: float) -> float:
        return (x - self.trend) * 1e4

    def fill(self, now: int, side: int, price: float) -> None:
        """Register an own fill the strategy learned of at ``now``."""
        self.pending.append((now, side, price))

    def mature(self, now: int, fair: float) -> None:
        """Score fills older than the horizon against ``fair`` and pause on adverse markouts."""
        pending = self.pending
        scored = False
        while pending and now - pending[0][0] >= self.tox_horizon_ns:
            _, side, price = pending.popleft()
            self.recent.append(side * (fair / price - 1.0) * 1e4)
            scored = True
        if scored and len(self.recent) >= self.tox_n:
            if sum(self.recent) / len(self.recent) < -self.tox_bps:
                if now >= self.pause_until:
                    self.tox_trips += 1
                self.pause_until = max(self.pause_until, now + self.tox_pause_ns)
                self.recent.clear()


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

    Regime controls, all off by default and the same as in the tick simulator
    (:class:`vietquant.hft.strategies.CrossVenueMaker`; ``docs/cross-venue.md`` explains each):
    ``vol_k`` widens the half spread to ``vol_k`` times the realised volatility of the reference
    mid over ``vol_window_s``; ``trend_pull_bps`` pulls the ask while the reference is that far
    above its ``trend_halflife_s`` average and the bid while it is that far below; ``breaker_bps``
    pulls both quotes when the reference mid's range over the last ``breaker_window_s`` is that
    large, until ``breaker_pause_s`` after the last wake-up that saw it; ``tox_bps`` pulls
    both quotes for ``tox_pause_s`` when the mean markout of the last ``tox_fills`` own fills,
    scored ``tox_horizon_s`` after the fill against the fair value, is below ``-tox_bps``;
    ``count_resting`` sends a quote only if the position plus every working order of its side
    plus the new quote stays within ``max_position``; ``stale_on_silence`` calls the reference
    stale when none of its best prices or sizes changed for ``max_ref_age_s``, not only its mid.

    Counters: ``quotes_sent``, ``replaced``, ``stale_pulls`` (wake-ups with quotes pulled for a
    stale reference), ``fills``, ``rejected``, ``breaker_trips``, ``tox_trips``, ``paused``
    (wake-ups spent paused by the breaker or the markout guard), ``trend_pulls``.  After a
    rejection (a post-only quote that would cross, a risk limit) that side waits ``retry_s``
    seconds (default 1) before quoting again, so a refusal cannot turn into an order storm.
    Every ``report_s`` seconds (default 60; 0 turns it off) and at stop it logs
    ``cross_venue_maker status`` with the position, equity, realized and unrealized P&L, both
    mids, the basis and the counters, so a recording with ``kinds: "all"`` keeps a P&L trail.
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
        vol_k: float = 0.0,
        vol_window_s: float = 5.0,
        trend_pull_bps: float = 0.0,
        trend_halflife_s: float = 10.0,
        breaker_bps: float = 0.0,
        breaker_window_s: float = 1.0,
        breaker_pause_s: float = 5.0,
        tox_bps: float = 0.0,
        tox_horizon_s: float = 2.0,
        tox_fills: int = 4,
        tox_pause_s: float = 30.0,
        count_resting: bool = False,
        stale_on_silence: bool = False,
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
            ("vol_k", vol_k),
            ("vol_window_s", vol_window_s),
            ("trend_pull_bps", trend_pull_bps),
            ("trend_halflife_s", trend_halflife_s),
            ("breaker_bps", breaker_bps),
            ("breaker_window_s", breaker_window_s),
            ("breaker_pause_s", breaker_pause_s),
            ("tox_bps", tox_bps),
            ("tox_horizon_s", tox_horizon_s),
            ("tox_pause_s", tox_pause_s),
        ):
            if not (isinstance(value, int | float) and math.isfinite(value) and value >= 0):
                raise ValueError(f"{label} must be a finite number >= 0")
        if basis_halflife_s <= 0 or timer_ms <= 0:
            raise ValueError("basis_halflife_s and timer_ms must be positive")
        if vol_window_s <= 0 or trend_halflife_s <= 0 or breaker_window_s <= 0:
            raise ValueError("vol_window_s, trend_halflife_s and breaker_window_s must be positive")
        if isinstance(tox_fills, bool) or not isinstance(tox_fills, int) or tox_fills < 1:
            raise ValueError("tox_fills must be a positive integer")
        for label, flag in (
            ("count_resting", count_resting),
            ("stale_on_silence", stale_on_silence),
        ):
            if not isinstance(flag, bool):
                raise ValueError(f"{label} must be true or false")
        self.requote_ticks = requote_ticks
        self._tau_ns = basis_halflife_s * _NS / math.log(2.0)
        self._warmup_ns = int(warmup_s * _NS)
        self._max_age_ns = int(max_ref_age_s * _NS)
        self._timer_ns = max(1, int(timer_ms * 1_000_000))
        self._report_ns = int(report_s * _NS)
        self._retry_ns = int(retry_s * _NS)
        self.vol_k = float(vol_k)
        self.trend_pull_bps = float(trend_pull_bps)
        self.tox_bps = float(tox_bps)
        self.tox_fills = tox_fills
        self.count_resting = count_resting
        self.stale_on_silence = stale_on_silence
        self._regime = _Regime(
            vol_window_s * _NS,
            trend_halflife_s * _NS,
            float(breaker_bps),
            int(breaker_window_s * _NS),
            int(breaker_pause_s * _NS),
            float(tox_bps),
            int(tox_horizon_s * _NS),
            tox_fills,
            int(tox_pause_s * _NS),
        )
        self._open: dict[str, list] = {}  # client order id -> [side, quantity still working]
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
        self.paused = 0
        self.trend_pulls = 0

    @property
    def breaker_trips(self) -> int:
        return self._regime.breaker_trips

    @property
    def tox_trips(self) -> int:
        return self._regime.tox_trips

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
        "vol_k",
        "vol_window_s",
        "trend_pull_bps",
        "trend_halflife_s",
        "breaker_bps",
        "breaker_window_s",
        "breaker_pause_s",
        "tox_bps",
        "tox_horizon_s",
        "tox_fills",
        "tox_pause_s",
        "count_resting",
        "stale_on_silence",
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
            "vol_k": self.vol_k,
            "vol_window_s": self._regime.vol_tau / _NS,
            "trend_pull_bps": self.trend_pull_bps,
            "trend_halflife_s": self._regime.trend_tau * math.log(2.0) / _NS,
            "breaker_bps": self._regime.breaker_bps,
            "breaker_window_s": self._regime.breaker_ns / _NS,
            "breaker_pause_s": self._regime.breaker_pause_ns / _NS,
            "tox_bps": self.tox_bps,
            "tox_horizon_s": self._regime.tox_horizon_ns / _NS,
            "tox_fills": self.tox_fills,
            "tox_pause_s": self._regime.tox_pause_ns / _NS,
            "count_resting": int(self.count_resting),
            "stale_on_silence": int(self.stale_on_silence),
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
        if name == "tox_fills":
            count = int(Decimal(str(value)))
            if count < 1 or Decimal(str(value)) != count:
                raise ValueError("tox_fills must be a positive integer")
            self.tox_fills = self._regime.tox_n = count
            self._regime.recent = deque(self._regime.recent, maxlen=count)
            return count
        if name in ("count_resting", "stale_on_silence"):
            flag = Decimal(str(value))
            if flag not in (0, 1):
                raise ValueError(f"{name} must be 0 or 1")
            setattr(self, name, bool(flag))
            return int(flag)
        if name in _SECONDS:
            seconds = float(value)
            if not (math.isfinite(seconds) and seconds >= 0):
                raise ValueError(f"{name} must be a finite number >= 0")
            if name in _POSITIVE_SECONDS and seconds <= 0:
                raise ValueError(f"{name} must be positive")
            regime = self._regime
            if name == "basis_halflife_s":
                self._tau_ns = seconds * _NS / math.log(2.0)
            elif name == "max_ref_age_s":
                self._max_age_ns = int(seconds * _NS)
            elif name == "retry_s":
                self._retry_ns = int(seconds * _NS)
            elif name == "vol_window_s":
                regime.vol_tau = seconds * _NS
            elif name == "trend_halflife_s":
                regime.trend_tau = seconds * _NS / math.log(2.0)
            elif name == "breaker_window_s":
                regime.breaker_ns = int(seconds * _NS)
            elif name == "breaker_pause_s":
                regime.breaker_pause_ns = int(seconds * _NS)
            elif name == "tox_horizon_s":
                regime.tox_horizon_ns = int(seconds * _NS)
            else:  # tox_pause_s
                regime.tox_pause_ns = int(seconds * _NS)
            return seconds
        if name in ("vol_k", "trend_pull_bps", "breaker_bps", "tox_bps"):
            level = float(value)
            if not (math.isfinite(level) and level >= 0):
                raise ValueError(f"{name} must be a finite number >= 0")
            if name == "breaker_bps":
                self._regime.breaker_bps = level
            elif name == "tox_bps":
                self.tox_bps = self._regime.tox_bps = level
            else:
                setattr(self, name, level)
            return level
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
            if self.tox_bps > 0:
                side = 1 if event.side is Side.BUY else -1
                self._regime.fill(self.clock.now_ns, side, float(event.price))
            working = self._open.get(event.client_order_id)
            if working is not None:
                working[1] -= event.quantity
            self._requote()

    def on_order(self, event: OrderEvent) -> None:
        if not event.state.is_terminal:
            return
        freed = self._open.pop(event.client_order_id, None) is not None
        live = self._live.get(event.side)
        if live is not None and live[0] == event.client_order_id:
            del self._live[event.side]
            if event.state is OrderState.REJECTED:
                self.rejected += 1
                self._hold_until[event.side] = self.clock.now_ns + self._retry_ns
        if freed and self.count_resting:
            self._requote()  # a finished order frees room for the replacement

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
            breaker_trips=self.breaker_trips,
            tox_trips=self.tox_trips,
            paused=self.paused,
            trend_pulls=self.trend_pulls,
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
        alive: object = ref_mid
        if self.stale_on_silence and (q := self.cache.quote(self.reference)) is not None:
            alive = (q.bid, q.ask, q.bid_size, q.ask_size)
        if self._basis is None:
            self._basis, self._t_basis, self._start, self._ref_t = x, now, now, now
            self._last_ref = alive
        else:
            dt = max(0, now - self._t_basis)
            self._basis += (1.0 - math.exp(-dt / self._tau_ns)) * (x - self._basis)
            self._t_basis = now
            if alive != self._last_ref:
                self._last_ref, self._ref_t = alive, now
        ref = float(ref_mid)
        regime = self._regime
        regime.observe(now, math.log(ref))
        if now - self._start < self._warmup_ns:
            return
        stale = self._max_age_ns > 0 and now - self._ref_t > self._max_age_ns
        if stale:
            self.stale_pulls += 1
        position = self.portfolio.quantity(self.instrument)
        pull_bid = pull_ask = False
        vol_bps = 0.0
        if self.vol_k > 0:
            vol_bps = self.vol_k * regime.sigma_bps
        if self.trend_pull_bps > 0:
            drift = regime.drift_bps(math.log(ref))
            pull_ask, pull_bid = drift > self.trend_pull_bps, drift < -self.trend_pull_bps
            if pull_ask or pull_bid:
                self.trend_pulls += 1
        if self.tox_bps > 0:
            regime.mature(now, ref * math.exp(self._basis))
        if now < regime.pause_until:
            stale = True
            self.paused += 1
        skew = 1 - self.skew_bps / 10_000 * position / self.max_position
        fair = Decimal(repr(ref * math.exp(self._basis))) * skew
        rules = self.rules(self.instrument)
        hs = self.half_spread_bps / 10_000
        if vol_bps > 0:
            hs = max(hs, Decimal(repr(vol_bps * 1e-4)))
        bid = rules.ticks.round(fair * (1 - hs), Side.BUY)
        ask = rules.ticks.round(fair * (1 + hs), Side.SELL)
        bid = min(bid, best_ask - rules.ticks.tick(best_ask))
        ask = max(ask, best_bid + rules.ticks.tick(best_bid))
        lot = rules.lot_size
        size = (self.quote_size // lot) * lot
        if size <= 0:
            return
        room_buy = position + size <= self.max_position
        room_sell = position - size >= -self.max_position
        self._place(Side.BUY, bid, size, not stale and not pull_bid and room_buy, position)
        self._place(Side.SELL, ask, size, not stale and not pull_ask and room_sell, position)

    def _place(
        self, side: Side, price: Decimal, size: Decimal, allowed: bool, position: Decimal
    ) -> None:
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
        if self.count_resting:
            sign = 1 if side is Side.BUY else -1
            working = sum(w[1] for w in self._open.values() if w[0] == sign)
            if abs(position + sign * (working + size)) > self.max_position:
                return
        cid = self.submit(self.instrument, side, size, "limit", price, "gtc", spec=_POST_ONLY)
        self._live[side] = (cid, price)
        self._open[cid] = [1 if side is Side.BUY else -1, size]
        self.quotes_sent += 1
