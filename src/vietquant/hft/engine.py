"""Event-driven tick/L2/L3 backtest engine with separate exchange and local clocks.

:class:`HftBacktest` replays a list of :class:`~vietquant.hft.events.Event` through four
time-ordered sources and always advances to the earliest one:

1. the **exchange feed** (events with ``exch_ts >= 0``, in ``exch_ts`` order) updates the book the
   matching engine uses and drives queue models and fills;
2. **order requests in flight** to the exchange (arrival = send + entry latency);
3. the **local feed** (events with ``local_ts >= 0``, in ``local_ts`` order) updates the book the
   strategy sees;
4. **responses in flight** to the strategy (acks, fills, cancels, rejects; arrival = exchange
   time + response latency).

Ties at the same nanosecond are resolved in that order (exchange feed before an arriving order,
so an order never benefits from a trade stamped at its own arrival; local feed before responses).
Everything is causal: nothing the strategy does at local time ``t`` is seen by the exchange before
``t + entry``, and nothing the exchange does at ``t`` is seen by the strategy before
``t + response``.  The strategy API mirrors hftbacktest's (``elapse``, ``wait_order_response``,
``submit_buy_order``, ``cancel``, ``modify``, ``depth``, ``position``, ``orders``,
``last_trades``).

Order semantics, fill rules and queue models are described in :mod:`vietquant.hft.exchange` and
:mod:`vietquant.hft.queue`.  Sizes are in lots and prices in ticks inside; the ``*_order`` methods
take ``Decimal`` prices/sizes and convert at the edge, the ``*_ticks`` methods take integers.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable
from decimal import Decimal

from vietquant.hft import events as ev
from vietquant.hft import native as hft_native
from vietquant.hft.asset import FeeModel, HftAsset, State
from vietquant.hft.depth import Depth
from vietquant.hft.exchange import NoPartialFill, PartialFill, make_exchange
from vietquant.hft.latency import ConstantLatency, LatencyModel
from vietquant.hft.orders import Fill, Order, OrderType, Request, Status, TimeInForce
from vietquant.hft.queue import L3FifoQueue, QueueModel, make_queue

A_NEW, A_CANCEL, A_MODIFY = 0, 1, 2
R_ACK, R_FILL, R_REQ_REJECT = 0, 1, 2
_INF = 1 << 62
_FINAL = (Status.FILLED, Status.CANCELED, Status.EXPIRED, Status.REJECTED)


class HftBacktest:
    """One asset, one exchange, one strategy.  See the module docstring."""

    def __init__(
        self,
        events: Iterable[ev.Event],
        asset: HftAsset,
        *,
        latency: LatencyModel | None = None,
        queue: str | dict[str, object] | QueueModel | None = None,
        exchange: str | NoPartialFill | PartialFill | None = None,
        fees: FeeModel | None = None,
        initial_cash: Decimal | int | str = 0,
        record_interval_ns: int | None = None,
        on_disorder: str = "sort",
        native: bool | None = None,
    ) -> None:
        if on_disorder not in ("sort", "raise"):
            raise ValueError("on_disorder must be 'sort' or 'raise'")
        self.asset = asset
        self.latency: LatencyModel = latency if latency is not None else ConstantLatency(0, 0)
        self.queue: QueueModel = make_queue(queue)
        self.exchange = make_exchange(exchange)
        self.fees = fees if fees is not None else FeeModel()
        self._partial = self.exchange.partial
        self._cap = self.exchange.liquidity_cap
        self._l3 = bool(self.queue.l3)
        self._l3q: L3FifoQueue | None = self.queue if getattr(self.queue, "l3", False) else None  # type: ignore[assignment]

        tape = events if isinstance(events, list) else list(events)
        if record_interval_ns is not None and record_interval_ns < 1:
            raise ValueError("record_interval_ns must be positive")
        self._core = None
        if native is not False:
            self._core = hft_native.build_core(
                self, tape, record_interval_ns, required=bool(native)
            )
        if self._core is not None:
            moved_x, moved_l = self._core.moved
        else:
            (self._ex, self._ex_ts, self._lc, self._lc_ts, moved_x, moved_l) = ev.split_timelines(
                tape
            )
        self.disorder = {"exch": moved_x, "local": moved_l}
        if on_disorder == "raise" and (moved_x or moved_l):
            raise ValueError(
                f"events are not time-ordered ({moved_x} exchange / {moved_l} local inversions); "
                "run correct_event_order or pass on_disorder='sort'"
            )
        self._ie = 0
        self._il = 0

        self.x_depth: Depth
        self.l_depth: Depth
        if self._core is not None:
            self.x_depth = hft_native.NativeDepth(self._core, False, asset)  # type: ignore[assignment]
            self.l_depth = hft_native.NativeDepth(self._core, True, asset)  # type: ignore[assignment]
        else:
            self.x_depth = Depth(asset.tick_size, asset.lot_size, asset)
            self.l_depth = Depth(asset.tick_size, asset.lot_size, asset)
        self.x_state = State(Decimal(initial_cash))
        self.l_state = State(Decimal(initial_cash))
        self.initial_cash = Decimal(initial_cash)
        self._tlm = asset.tick_size * asset.lot_size * asset.multiplier

        self.orders: dict[int, Order] = {}  # strategy's view
        self.last_trades: list[tuple[int, int, int, int]] = []  # (local_ts, aggressor, tick, lots)
        self._x_orders: dict[int, Order] = {}  # resting on the exchange
        self._x_buys: dict[int, Order] = {}
        self._x_sells: dict[int, Order] = {}
        self._x_bid_px: dict[int, list[Order]] = {}
        self._x_ask_px: dict[int, list[Order]] = {}
        self._x_final: dict[int, Order] = {}
        self._to_exch: list[tuple[int, int, int, Order]] = []
        self._to_local: list[tuple[int, int, int, Order]] = []
        self._seq = 0

        self.fills: list[Fill] = []
        self.order_log: list[tuple] = []
        self.counters = {"submitted": 0, "cancel_rejects": 0, "cancel_races_lost": 0, "late_new": 0}
        self._entry_lat: list[int] = []
        self._resp_lat: list[int] = []

        if self._core is not None:
            first = self._core.first_ts()
            first = _INF if first < 0 else first
        else:
            first = min(
                (self._lc_ts[0] if self._lc_ts else _INF),
                (self._ex_ts[0] if self._ex_ts else _INF),
            )
        self.now = 0 if first == _INF else first
        self.start_ts = self.now
        self.record_interval_ns = record_interval_ns
        self._next_rec = (
            _INF
            if record_interval_ns is None
            else (self.now // record_interval_ns + 1) * record_interval_ns
        )
        self.samples: list[tuple[int, int, Decimal, Decimal | None]] = []
        self._last_mid: Decimal | None = None
        self.events_processed = 0

    # ===================================================================================
    # strategy API
    # ===================================================================================

    @property
    def current_timestamp(self) -> int:
        """Local clock in ns."""
        return self.now

    @property
    def depth(self) -> Depth:
        """The book as the strategy currently sees it (local clock)."""
        return self.l_depth

    @property
    def position(self) -> int:
        """Position in lots as reported to the strategy (updated when fills are *received*)."""
        return self.l_state.position

    @property
    def state(self) -> State:
        """Strategy-visible account state (cash, fees, volume)."""
        return self.l_state

    @property
    def exchange_state(self) -> State:
        """Exchange-side truth; leads :attr:`state` by the response latency."""
        return self.x_state

    @property
    def native(self) -> bool:
        """Whether the replay loop runs in the Rust core (``vietquant_core``)."""
        return self._core is not None

    @property
    def entry_latencies(self) -> list[int]:
        """Entry latency of every request sent to the exchange, in ns."""
        if self._core is not None:
            return hft_native.latency_list(self._core, self.latency.entry_ns, 0)  # type: ignore[attr-defined]
        return self._entry_lat

    @property
    def response_latencies(self) -> list[int]:
        """Response latency of every exchange response, in ns."""
        if self._core is not None:
            return hft_native.latency_list(self._core, self.latency.response_ns, 1)  # type: ignore[attr-defined]
        return self._resp_lat

    def _tape_end_ts(self) -> list[int]:
        """Last timestamps of the exchange and local feeds (empty feeds omitted)."""
        if self._core is not None:
            return [t for t in self._core.last_ts() if t >= 0]
        return (self._ex_ts[-1:] or []) + (self._lc_ts[-1:] or [])

    @property
    def x_orders(self) -> dict[int, Order]:
        """Orders resting on the exchange, in resting order (a snapshot copy when native)."""
        if self._core is not None:
            return hft_native.resting_orders(self._core)
        return self._x_orders

    @property
    def done(self) -> bool:
        if self._core is not None:
            return bool(self._core.done())
        return (
            self._ie >= len(self._ex)
            and self._il >= len(self._lc)
            and not self._to_exch
            and not self._to_local
        )

    def elapse(self, duration_ns: int) -> bool:
        """Advance the local clock by ``duration_ns`` processing everything due; ``False`` once the
        data (and all in-flight messages) are exhausted."""
        if duration_ns < 0:
            raise ValueError("duration_ns must not be negative")
        target = self.now + duration_ns
        self._run(target)
        self.now = target
        return not self.done

    def wait_order_response(self, order_id: int, timeout_ns: int = -1) -> bool:
        """Run until any response for ``order_id`` reaches the strategy (or the timeout)."""
        until = _INF if timeout_ns < 0 else self.now + timeout_ns
        hit = self._run(until, stop_resp=order_id)
        if not hit and timeout_ns >= 0:
            self.now = until
        return hit

    def wait_next_feed(self, include_order_resp: bool = False, timeout_ns: int = -1) -> bool:
        """Run until the next local feed event (optionally also any order response)."""
        until = _INF if timeout_ns < 0 else self.now + timeout_ns
        hit = self._run(until, stop_feed=True, stop_any_resp=include_order_resp)
        if not hit and timeout_ns >= 0:
            self.now = until
        return hit

    def submit_buy_ticks(
        self,
        order_id: int,
        price: int,
        qty: int,
        tif: TimeInForce = TimeInForce.GTC,
        otype: OrderType = OrderType.LIMIT,
    ) -> Order:
        return self._submit(1, order_id, price, qty, tif, otype)

    def submit_sell_ticks(
        self,
        order_id: int,
        price: int,
        qty: int,
        tif: TimeInForce = TimeInForce.GTC,
        otype: OrderType = OrderType.LIMIT,
    ) -> Order:
        return self._submit(-1, order_id, price, qty, tif, otype)

    def submit_buy_order(
        self,
        order_id: int,
        price: Decimal | int | str,
        qty: Decimal | int | str,
        tif: TimeInForce = TimeInForce.GTC,
        otype: OrderType = OrderType.LIMIT,
        wait: bool = False,
    ) -> Order:
        """Send a buy; ``price`` and ``qty`` are ``Decimal`` (floats are refused).  With
        ``wait`` the call returns after the response arrives."""
        order = self._submit(
            1, order_id, self._ticks(price, otype), self.asset.to_lots(qty), tif, otype
        )
        if wait:
            self.wait_order_response(order_id)
        return order

    def submit_sell_order(
        self,
        order_id: int,
        price: Decimal | int | str,
        qty: Decimal | int | str,
        tif: TimeInForce = TimeInForce.GTC,
        otype: OrderType = OrderType.LIMIT,
        wait: bool = False,
    ) -> Order:
        order = self._submit(
            -1, order_id, self._ticks(price, otype), self.asset.to_lots(qty), tif, otype
        )
        if wait:
            self.wait_order_response(order_id)
        return order

    def cancel(self, order_id: int, wait: bool = False) -> None:
        """Request cancellation.  If the order fills before the request arrives the cancel is
        rejected (a lost cancel race)."""
        order = self._active(order_id)
        order.req = Request.CANCEL
        self._send(A_CANCEL, order, order.copy())
        if wait:
            self.wait_order_response(order_id)

    def modify_ticks(self, order_id: int, price: int, qty: int) -> None:
        """Re-price/resize; ``qty`` is the new *total* size.  Same price and a smaller size keeps
        queue priority; anything else loses it (re-evaluated like a new order)."""
        order = self._active(order_id)
        if qty < 1 or not self.asset.is_valid(price):
            raise ValueError("qty must be positive and price a valid price on the tick grid")
        order.req = Request.MODIFY
        snap = order.copy()
        snap.price, snap.qty = price, qty
        self._send(A_MODIFY, order, snap)

    def modify(
        self,
        order_id: int,
        price: Decimal | int | str,
        qty: Decimal | int | str,
        wait: bool = False,
    ) -> None:
        self.modify_ticks(order_id, self.asset.to_ticks(price), self.asset.to_lots(qty))
        if wait:
            self.wait_order_response(order_id)

    def clear_last_trades(self) -> None:
        self.last_trades.clear()

    def clear_inactive_orders(self) -> None:
        """Forget finished orders the strategy no longer needs (frees their ids)."""
        for oid in [
            k for k, o in self.orders.items() if o.status in _FINAL and o.req == Request.NONE
        ]:
            del self.orders[oid]

    @property
    def mid_price(self) -> Decimal | None:
        """Exchange-side mid (what the equity curve is marked to)."""
        return self.x_depth.mid_price

    def equity(self) -> Decimal:
        """Exchange-truth equity: cash + position valued at the exchange mid."""
        mid = self.x_depth.mid_price
        if mid is not None:
            self._last_mid = mid
        return self.x_state.equity(self._last_mid, self.asset)

    def finish(self) -> object:
        """Close the run and return a :class:`~vietquant.hft.stats.HftResult`."""
        from vietquant.hft.stats import build_result

        return build_result(self)

    # ===================================================================================
    # local submission
    # ===================================================================================

    def _ticks(self, price: Decimal | int | str, otype: OrderType) -> int:
        if otype is OrderType.MARKET:
            return 0
        return self.asset.to_ticks(price)

    def _active(self, order_id: int) -> Order:
        order = self.orders.get(order_id)
        if order is None:
            raise ValueError(f"unknown order {order_id}")
        if order.status in _FINAL:
            raise ValueError(f"order {order_id} is already {order.status.name}")
        return order

    def _submit(
        self, side: int, order_id: int, price: int, qty: int, tif: TimeInForce, otype: OrderType
    ) -> Order:
        old = self.orders.get(order_id)
        if old is not None and (old.status not in _FINAL or old.req != Request.NONE):
            raise ValueError(f"order id {order_id} is still in use")
        if qty < 1:
            raise ValueError("qty must be at least one lot")
        if otype is OrderType.LIMIT and not self.asset.is_valid(price):
            raise ValueError(f"limit price {price} ticks is not a valid price on the tick grid")
        if otype is OrderType.MARKET and tif is TimeInForce.GTX:
            raise ValueError("a market order cannot be post-only")
        order = Order(order_id, side, price, qty, tif, otype, self.now)
        self.orders[order_id] = order
        self.counters["submitted"] += 1
        self._send(A_NEW, order, order.copy())
        return order

    def _send(self, action: int, local: Order, snap: Order) -> None:
        if self._core is not None:
            row = self._core.send(
                action, self.now, snap.order_id, snap.side, snap.price, snap.qty,
                int(snap.tif), int(snap.otype),
            )  # fmt: skip
            if row is not None:
                self.order_log.append(row)
            return
        lat = self.latency.entry(self.now, local)
        self._seq += 1
        if lat < 0:
            snap.status = Status.REJECTED if action == A_NEW else snap.status
            snap.seq = 1
            kind = R_ACK if action == A_NEW else R_REQ_REJECT
            if action == A_NEW:
                snap.req = Request.NONE
                snap.reason = "rejected on entry"
                snap.final_ts = self.now - lat
                self.order_log.append(self._record(snap))
            heapq.heappush(self._to_local, (self.now - lat, self._seq, kind, snap))
            return
        self._entry_lat.append(lat)
        heapq.heappush(self._to_exch, (self.now + lat, self._seq, action, snap))

    # ===================================================================================
    # main loop
    # ===================================================================================

    def _run(
        self, until: int, stop_feed: bool = False, stop_resp: int = -1, stop_any_resp: bool = False
    ) -> bool:
        if self._core is not None:
            return hft_native.run(self, until, stop_feed, stop_resp, stop_any_resp)
        ex, ex_ts, lc, lc_ts = self._ex, self._ex_ts, self._lc, self._lc_ts
        nex, nlc = len(ex), len(lc)
        to_exch, to_local = self._to_exch, self._to_local
        ie, il = self._ie, self._il
        hit = False
        count = 0
        try:
            while True:
                a = ex_ts[ie] if ie < nex else _INF
                b = to_exch[0][0] if to_exch else _INF
                c = lc_ts[il] if il < nlc else _INF
                d = to_local[0][0] if to_local else _INF
                m = a if a <= b else b
                if c < m:
                    m = c
                if d < m:
                    m = d
                if m > until or m == _INF:
                    break
                if m >= self._next_rec:
                    self._record_until(m)
                if a == m:
                    self._x_event(ex[ie], m)
                    ie += 1
                    count += 1
                elif b == m:
                    _, _, action, order = heapq.heappop(to_exch)
                    self._x_request(action, order, m)
                elif c == m:
                    self._l_event(lc[il], m)
                    il += 1
                    count += 1
                    self.now = m
                    if stop_feed:
                        hit = True
                        break
                else:
                    _, _, kind, order = heapq.heappop(to_local)
                    self.now = m
                    self._l_response(kind, order, m)
                    if stop_any_resp or order.order_id == stop_resp:
                        hit = True
                        break
        finally:
            self._ie, self._il = ie, il
            self.events_processed += count
        return hit

    def _record_until(self, t: int) -> None:
        if self._core is not None:
            hft_native.record_until(self, t)
            return
        step = self.record_interval_ns
        assert step is not None
        mid = self.x_depth.mid_price
        if mid is not None:
            self._last_mid = mid
        while self._next_rec <= t:
            self.samples.append(
                (self._next_rec, self.x_state.position, self.x_state.balance, self._last_mid)
            )
            self._next_rec += step

    # ===================================================================================
    # local side
    # ===================================================================================

    def _l_event(self, e: ev.Event, ts: int) -> None:
        kind, _, _, side, px, qty, oid = e
        d = self.l_depth
        if kind == ev.DEPTH or kind == ev.SNAPSHOT:
            d.set_level(side, px, qty)
        elif kind == ev.TRADE:
            self.last_trades.append((ts, side, px, qty))
        elif kind == ev.CLEAR:
            d.clear(side)
        else:
            self._apply_l3(d, kind, side, px, qty, oid, ts, local=True)

    def _l_response(self, kind: int, snap: Order, ts: int) -> None:
        local = self.orders.get(snap.order_id)
        if local is None:
            return
        if kind == R_REQ_REJECT:
            local.req = Request.NONE
            return
        if snap.seq >= local.seq:
            local.status = snap.status
            local.leaves = snap.leaves
            local.exec_qty = snap.exec_qty
            local.traded_value = snap.traded_value
            local.price = snap.price
            local.qty = snap.qty
            local.last_price = snap.last_price
            local.last_qty = snap.last_qty
            local.last_maker = snap.last_maker
            local.exch_ts = snap.exch_ts
            local.seq = snap.seq
            local.reason = snap.reason
        if kind == R_FILL:
            notional = snap.last_price * snap.last_qty * self._tlm
            fee = self.fees.fee(snap.side, notional, snap.last_qty, snap.last_maker)
            self.l_state.apply_fill(snap.side, notional, snap.last_qty, fee)
        else:
            local.req = Request.NONE

    # ===================================================================================
    # exchange side
    # ===================================================================================

    def _respond(self, ts: int, kind: int, order: Order) -> None:
        order.seq += 1
        snap = order.copy()
        lat = self.latency.response(ts, order)
        if lat < 0:
            raise ValueError("a latency model returned a negative response latency")
        self._seq += 1
        self._resp_lat.append(lat)
        heapq.heappush(self._to_local, (ts + lat, self._seq, kind, snap))

    def _x_request(self, action: int, order: Order, ts: int) -> None:
        if action == A_NEW:
            order.exch_ts = ts
            self._x_arrive(order, ts)
        elif action == A_CANCEL:
            self._x_cancel(order, ts)
        else:
            self._x_modify(order, ts)

    def _x_arrive(self, o: Order, ts: int) -> None:
        d = self.x_depth
        buy = o.side > 0
        if o.order_id in self._x_orders:
            self._x_end(o, ts, Status.REJECTED, "duplicate order id")
            return
        if o.otype is OrderType.MARKET:
            if not (d.asks if buy else d.bids):
                self._x_end(o, ts, Status.REJECTED, "no liquidity for market order")
                return
            self._x_take(o, ts)
            return
        marketable = o.price >= d.best_ask if buy else o.price <= d.best_bid
        if marketable:
            if o.tif is TimeInForce.GTX:
                self._x_end(o, ts, Status.EXPIRED, "post-only order would cross")
            else:
                self._x_take(o, ts)
        elif o.tif is TimeInForce.IOC or o.tif is TimeInForce.FOK:
            self._x_end(o, ts, Status.EXPIRED, "not marketable")
        else:
            self._x_rest(o, ts)

    def _x_rest(self, o: Order, ts: int) -> None:
        o.status = Status.PARTIALLY_FILLED if o.exec_qty else Status.NEW
        o.rest_ts = ts
        self._x_orders[o.order_id] = o
        (self._x_buys if o.side > 0 else self._x_sells)[o.order_id] = o
        (self._x_bid_px if o.side > 0 else self._x_ask_px).setdefault(o.price, []).append(o)
        levels = self.x_depth.bids if o.side > 0 else self.x_depth.asks
        self.queue.new_order(o, levels.get(o.price, 0))
        self._respond(ts, R_ACK, o)

    def _x_unrest(self, o: Order) -> None:
        self._x_orders.pop(o.order_id, None)
        (self._x_buys if o.side > 0 else self._x_sells).pop(o.order_id, None)
        index = self._x_bid_px if o.side > 0 else self._x_ask_px
        bucket = index.get(o.price)
        if bucket is not None:
            bucket.remove(o)
            if not bucket:
                del index[o.price]
        if self._l3q is not None:
            self._l3q.remove(o)

    def _x_end(self, o: Order, ts: int, status: Status, reason: str) -> None:
        o.status = status
        o.reason = reason
        o.final_ts = ts
        o.leaves = 0 if status is Status.FILLED else o.leaves
        self._x_final[o.order_id] = o
        self.order_log.append(self._record(o))
        self._respond(ts, R_ACK, o)

    def _record(self, o: Order) -> tuple:
        return (
            o.order_id,
            o.side,
            o.price,
            o.qty,
            o.exec_qty,
            int(o.status),
            o.local_ts,
            o.exch_ts,
            o.rest_ts,
            o.first_fill_ts,
            o.final_ts,
            o.front0,
        )

    def _x_take(self, o: Order, ts: int) -> None:
        """Marketable order: execute against the exchange book as a taker."""
        d = self.x_depth
        buy = o.side > 0
        if not self._partial:
            price = d.best_ask if buy else d.best_bid
            self._x_fill(o, price, o.leaves, False, ts)
            return
        levels = d.asks if buy else d.bids
        is_limit = o.otype is OrderType.LIMIT
        if is_limit and o.tif is TimeInForce.GTC:
            # hftbacktest: sweep strictly better levels, then the remainder trades at the limit
            # price (the order cannot rest in the opposite book of a replayed feed)
            sweep = sorted(p for p in levels if (p < o.price if buy else p > o.price))
            if not buy:
                sweep.reverse()
            for p in sweep:
                self._x_fill(o, p, min(o.leaves, levels[p]), False, ts)
                if o.leaves <= 0:
                    return
            self._x_fill(o, o.price, o.leaves, False, ts)
            return
        best = d.best_ask if buy else d.best_bid
        if is_limit:
            prices = [p for p in levels if (p <= o.price if buy else p >= o.price)]
        else:  # market order: at most 100 ticks from the touch
            prices = [p for p in levels if abs(p - best) < 100]
        prices.sort(reverse=not buy)
        if o.tif is TimeInForce.FOK and sum(levels[p] for p in prices) < o.leaves:
            self._x_end(o, ts, Status.EXPIRED, "fill-or-kill not fully fillable")
            return
        for p in prices:
            self._x_fill(o, p, min(o.leaves, levels[p]), False, ts)
            if o.leaves <= 0:
                return
        self._x_end(o, ts, Status.EXPIRED, "remainder not executable")

    def _x_fill(self, o: Order, price: int, qty: int, maker: bool, ts: int) -> None:
        o.exec_qty += qty
        o.leaves -= qty
        o.traded_value += price * qty
        o.last_price = price
        o.last_qty = qty
        o.last_maker = maker
        if o.first_fill_ts < 0:
            o.first_fill_ts = ts
        notional = price * qty * self._tlm
        fee = self.fees.fee(o.side, notional, qty, maker)
        self.x_state.apply_fill(o.side, notional, qty, fee)
        self.fills.append(Fill(ts, o.order_id, o.side, price, qty, maker, fee))
        if o.leaves <= 0:
            if o.order_id in self._x_orders:
                self._x_unrest(o)
            o.status = Status.FILLED
            o.final_ts = ts
            self._x_final[o.order_id] = o
            self.order_log.append(self._record(o))
        else:
            o.status = Status.PARTIALLY_FILLED
        self._respond(ts, R_FILL, o)

    def _x_cancel(self, snap: Order, ts: int) -> None:
        o = self._x_orders.get(snap.order_id)
        if o is None:
            self.counters["cancel_rejects"] += 1
            done = self._x_final.get(snap.order_id)
            if done is not None and done.status is Status.FILLED:
                self.counters["cancel_races_lost"] += 1
            snap.exch_ts = ts
            self._respond(ts, R_REQ_REJECT, snap)
            return
        self._x_unrest(o)
        self._x_end(o, ts, Status.CANCELED, "")

    def _x_modify(self, snap: Order, ts: int) -> None:
        o = self._x_orders.get(snap.order_id)
        new_leaves = snap.qty - (o.exec_qty if o is not None else 0)
        if o is None or new_leaves <= 0 or snap.price < 1:
            snap.exch_ts = ts
            self._respond(ts, R_REQ_REJECT, snap)
            return
        if snap.price == o.price and new_leaves <= o.leaves:
            o.qty, o.leaves = snap.qty, new_leaves
            if self._l3q is not None:
                self._l3q.levels[(o.side, o.price)][o] = new_leaves
            self._respond(ts, R_ACK, o)
            return
        self._x_unrest(o)
        o.price, o.qty, o.leaves = snap.price, snap.qty, new_leaves
        self._x_arrive(o, ts)

    # ---- exchange feed -------------------------------------------------------------------

    def _x_event(self, e: ev.Event, ts: int) -> None:
        kind, _, _, side, px, qty, oid = e
        if kind == ev.DEPTH or kind == ev.SNAPSHOT:
            d = self.x_depth
            prev_best = d.best_bid if side > 0 else d.best_ask
            prev = d.set_level(side, px, qty)
            if self._x_orders:
                self._x_depth_changed(side, px, prev, qty, ts, prev_best)
        elif kind == ev.TRADE:
            if self._x_orders and not self._l3:
                self._x_trade(side, px, qty, ts)
        elif kind == ev.CLEAR:
            self.x_depth.clear(side)
            if self._l3q is not None:
                self._l3q.feed_clear(side)
        else:
            self._apply_l3(self.x_depth, kind, side, px, qty, oid, ts, local=False)

    def _x_trade(self, aggressor: int, px: int, qty: int, ts: int) -> None:
        partial, cap = self._partial, self._cap
        q = self.queue
        orders = self._x_sells if aggressor > 0 else self._x_buys
        if not orders:
            return
        cand = list(orders.values())
        if len(cand) > 1:
            cand.sort(key=(lambda o: o.price) if aggressor > 0 else (lambda o: -o.price))
        budget = qty
        for o in cand:
            p = o.price
            if p == px:
                q.on_trade(o, qty)
                exe = q.filled_lots(o)
                if exe > 0:
                    o.front = 0.0  # hftbacktest ``is_filled`` resets the queue on execution
                    n = min(o.leaves, exe) if partial else o.leaves
                    if cap:
                        n = min(n, budget)
                    if n > 0:
                        self._x_fill(o, p, n, True, ts)
            elif (p < px) if aggressor > 0 else (p > px):
                n = min(o.leaves, budget) if cap else o.leaves
                if n > 0:
                    self._x_fill(o, p, n, True, ts)
                    budget -= n
            else:
                break

    def _x_depth_changed(
        self, side: int, px: int, prev: int, new: int, ts: int, prev_best: int
    ) -> None:
        """Queue models see the level change; a *better* best price crosses resting orders.

        As in hftbacktest, depth changes never fill an order by themselves (only trades and
        a crossing best price do)."""
        if not self._l3:
            bucket = (self._x_bid_px if side > 0 else self._x_ask_px).get(px)
            if bucket:
                q = self.queue
                for o in bucket:
                    q.on_depth(o, prev, new)
        d = self.x_depth
        if side > 0:
            if self._x_sells and d.best_bid > prev_best:
                self._x_cross(False, prev_best, d.best_bid, ts)
        elif self._x_buys and d.best_ask < prev_best:
            self._x_cross(True, d.best_ask, prev_best, ts)

    def _x_cross(self, buys: bool, lo: int, hi: int, ts: int) -> None:
        """The opposite best moved through resting orders: they trade at their own price.

        Sells with ``lo < price <= hi`` (best bid rose from ``lo`` to ``hi``) or buys with
        ``lo <= price < hi`` (best ask fell from ``hi`` to ``lo``)."""
        if buys:
            cand = [o for o in self._x_buys.values() if lo <= o.price < hi]
            cand.sort(key=lambda o: -o.price)
            levels = self.x_depth.asks
        else:
            cand = [o for o in self._x_sells.values() if lo < o.price <= hi]
            cand.sort(key=lambda o: o.price)
            levels = self.x_depth.bids
        used = 0
        for o in cand:
            if not self._cap:
                self._x_fill(o, o.price, o.leaves, True, ts)
                continue
            avail = (
                sum(v for p, v in levels.items() if (p <= o.price if buys else p >= o.price)) - used
            )
            n = min(o.leaves, avail)
            if n > 0:
                self._x_fill(o, o.price, n, True, ts)
                used += n

    # ---- market-by-order feeds -------------------------------------------------------------

    def _apply_l3(
        self, d: Depth, kind: int, side: int, px: int, qty: int, oid: int, ts: int, *, local: bool
    ) -> None:
        orders = d.orders
        q = None if local else self._l3q
        if kind == ev.ADD:
            if oid in orders:
                raise ValueError(f"duplicate market-by-order id {oid}")
            orders[oid] = (side, px, qty)
            self._l3_level(d, side, px, qty, ts, local)
            if q is not None:
                q.feed_add(side, px, oid, qty)
        elif kind == ev.CANCEL:
            info = orders.pop(oid, None)
            if info is None:
                return
            s, p, old = info
            self._l3_level(d, s, p, -old, ts, local)
            if q is not None:
                q.feed_cancel(s, p, oid)
        elif kind == ev.MODIFY:
            info = orders.get(oid)
            if info is None:
                self._apply_l3(d, ev.ADD, side, px, qty, oid, ts, local=local)
                return
            s, p, old = info
            orders[oid] = (s, px, qty)
            self._l3_level(d, s, p, -old, ts, local)
            self._l3_level(d, s, px, qty, ts, local)
            if q is not None:
                q.feed_modify(s, p, oid, px, qty)
        elif kind == ev.FILL:
            info = orders.get(oid)
            if info is None:
                return
            s, p, old = info
            done = min(qty, old)
            if done >= old:
                del orders[oid]
            else:
                orders[oid] = (s, p, old - done)
            hit: list[Order] | tuple[()] = ()
            if local:
                self.last_trades.append((ts, -s, p, done))
            elif q is not None:
                hit = q.feed_fill(s, p, oid, done)
            elif self._x_orders and not self._l3:
                self._x_trade(-s, p, done, ts)
            self._l3_level(d, s, p, -done, ts, local)
            if not local and q is not None:
                for o in hit:
                    if o.order_id in self._x_orders and o.leaves > 0:
                        self._x_fill(o, o.price, o.leaves, True, ts)
        else:
            raise ValueError(f"unknown event kind {kind}")

    def _l3_level(self, d: Depth, side: int, px: int, delta: int, ts: int, local: bool) -> None:
        levels = d.bids if side > 0 else d.asks
        prev = levels.get(px, 0)
        new = max(prev + delta, 0)
        prev_best = d.best_bid if side > 0 else d.best_ask
        d.set_level(side, px, new)
        if not local and self._x_orders:
            self._x_depth_changed(side, px, prev, new, ts, prev_best)
