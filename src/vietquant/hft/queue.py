"""Queue-position models for resting orders.

Each model tracks, per resting order, ``front`` (lots queued ahead of it) and, for the
probabilistic family, ``cum_trade`` (lots traded at the level since the last depth update).  The
exchange processor calls:

* ``new_order(order, level_qty)``: at exchange arrival, ``level_qty`` is the displayed size at
  the order's price on the *exchange* book (so entry latency matters).
* ``on_trade(order, qty)``: a trade printed exactly at the order's price.
* ``on_depth(order, prev_qty, new_qty)``: the displayed size at the order's price changed.
* ``filled_lots(order)``: lots executable now; ``round(-front)`` as hftbacktest, positive means
  the queue ahead is exhausted (a trade strictly through the price fills outright and never
  asks the model).

Formulas follow hftbacktest (``hftbacktest/src/backtest/models/queue.rs`` and
https://hftbacktest.readthedocs.io/en/latest/order_fill.html).  With ``f`` = lots in front and
``b`` = lots behind, the probability that a size decrease happened *behind* the order is

* ``Power(n)``:  ``b**n / (b**n + f**n)``
* ``Power2(n)``: ``b**n / (b + f)**n``
* ``Power3(n)``: ``1 - (f / (f + b))**n``
* ``Log``:       ``ln(1 + b) / (ln(1 + b) + ln(1 + f))``
* ``Log2``:      ``ln(1 + b) / ln(1 + b + f)``

They are evaluated with IEEE-754 semantics exactly as the Rust code (no clamping): ``p = 1`` at
``f = 0``
and ``p = 0`` at ``b = 0`` follow from the formulas, ``0/0`` is NaN and is absorbed by the NaN-aware
``min`` of the update, and a *negative* ``front`` (queue exhausted by less than half a lot, so not
yet filled) goes through the formulas unchanged.  ``Power(1)`` is the "cancellations are uniform
over queue positions" model.  Fills are only evaluated after a *trade* at the price, never right
after a depth update (as in hftbacktest).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from vietquant.hft.orders import Order

ProbFn = Callable[[float, float], float]


@runtime_checkable
class QueueModel(Protocol):
    l3: bool

    def new_order(self, order: Order, level_qty: int) -> None: ...

    def on_trade(self, order: Order, qty: int) -> None: ...

    def on_depth(self, order: Order, prev_qty: int, new_qty: int) -> None: ...

    def filled_lots(self, order: Order) -> int: ...


def _executable(front: float) -> int:
    """hftbacktest ``round(-front / lot_size)`` in lot units, rounding half away from zero."""
    return math.floor(-front + 0.5)


class RiskAverseQueue:
    """Pessimistic: only trades move the order forward; a shrinking level never helps.

    ``front`` starts at the displayed size; trades at the price subtract from it; a depth
    decrease only clamps ``front`` to the new displayed size.  The order fills on a trade strictly
    through its price, or when trades at its price exhaust the queue ahead.
    """

    l3 = False

    def new_order(self, order: Order, level_qty: int) -> None:
        order.front = float(level_qty)
        order.cum_trade = 0.0
        order.front0 = order.front

    def on_trade(self, order: Order, qty: int) -> None:
        order.front -= qty

    def on_depth(self, order: Order, prev_qty: int, new_qty: int) -> None:
        if new_qty < order.front:
            order.front = float(new_qty)

    def filled_lots(self, order: Order) -> int:
        return _executable(order.front)


class FrontQueue(RiskAverseQueue):
    """Optimistic bound: nothing is ahead of the order on arrival (first trade at the price
    fills it).  Depth changes are ignored."""

    def new_order(self, order: Order, level_qty: int) -> None:
        order.front = 0.0
        order.cum_trade = 0.0
        order.front0 = 0.0

    def on_depth(self, order: Order, prev_qty: int, new_qty: int) -> None:
        return None


class StrictCrossQueue(RiskAverseQueue):
    """Infinite queue ahead: fills only on a trade strictly through the price or when the
    opposite book crosses it (the accelerated-backtest rule)."""

    def new_order(self, order: Order, level_qty: int) -> None:
        order.front = math.inf
        order.cum_trade = 0.0
        order.front0 = math.inf

    def on_trade(self, order: Order, qty: int) -> None:
        return None

    def on_depth(self, order: Order, prev_qty: int, new_qty: int) -> None:
        return None

    def filled_lots(self, order: Order) -> int:
        return 0


def _fmin(a: float, b: float) -> float:
    """Rust ``f64::min``: a NaN operand yields the other one."""
    if a != a:
        return b
    if b != b:
        return a
    return a if a < b else b


def _div(a: float, b: float) -> float:
    """IEEE-754 division (Python raises on a zero divisor)."""
    try:
        return a / b
    except ZeroDivisionError:
        if a == 0.0 or a != a:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)


def _pow(x: float, n: float) -> float:
    """``x.powf(n)`` with IEEE results (NaN for a negative base with a fractional exponent)."""
    try:
        return math.pow(x, n)
    except ValueError:
        return math.nan
    except OverflowError:
        return math.inf if x > 0 or float(n).is_integer() and int(n) % 2 == 0 else -math.inf


def _ln1(x: float) -> float:
    """``(1.0 + x).ln()``: -inf at -1, NaN below."""
    v = 1.0 + x
    if v > 0.0:
        return math.log(v)
    return -math.inf if v == 0.0 else math.nan


def _tag(fn: ProbFn, code: int, n: float) -> ProbFn:
    """Record which closed-form family ``fn`` is so the native core can run the same formula
    (``code`` 0 power, 1 power2, 2 power3, 3 log, 4 log2); the Python ``fn`` stays the reference."""
    fn.native_spec = (code, n)  # type: ignore[attr-defined]
    return fn


def power(n: float) -> ProbFn:
    """``f(b) / (f(b) + f(f))`` with ``f(x) = x**n``."""
    return _tag(lambda f, b: _div(_pow(b, n), _pow(b, n) + _pow(f, n)), 0, n)


def power2(n: float) -> ProbFn:
    """``f(b) / f(b + f)`` with ``f(x) = x**n``."""
    return _tag(lambda f, b: _div(_pow(b, n), _pow(b + f, n)), 1, n)


def power3(n: float) -> ProbFn:
    """``1 - f(f / (f + b))`` with ``f(x) = x**n``."""
    return _tag(lambda f, b: 1.0 - _pow(_div(f, f + b), n), 2, n)


def log_prob() -> ProbFn:
    """``f(b) / (f(b) + f(f))`` with ``f(x) = ln(1 + x)``."""
    return _tag(lambda f, b: _div(_ln1(b), _ln1(b) + _ln1(f)), 3, 0.0)


def log2_prob() -> ProbFn:
    """``f(b) / f(b + f)`` with ``f(x) = ln(1 + x)``."""
    return _tag(lambda f, b: _div(_ln1(b), _ln1(b + f)), 4, 0.0)


def prob_function(name: str, n: float = 1.0) -> ProbFn:
    """Look a probability function up by name: power, power2, power3, log, log2."""
    key = name.lower()
    if key in ("power", "power2", "power3"):
        if not n > 0:
            raise ValueError("n must be positive")
        return {"power": power, "power2": power2, "power3": power3}[key](n)
    if key == "log":
        return log_prob()
    if key == "log2":
        return log2_prob()
    raise ValueError(f"unknown probability function {name!r}; use power, power2, power3, log, log2")


class ProbQueue(RiskAverseQueue):
    """Probabilistic queue: a decrease of the level not explained by trades is split between
    the front and the back of the queue by ``prob(front, back)``.

    On ``on_depth(prev, new)``: ``chg = prev - new - cum_trade`` (the part not already applied by
    trades; ``cum_trade`` resets).  If ``chg < 0`` (net add) ``front = min(front, new)``.  Else with
    ``back = prev - front`` and ``p = prob(front, back)``::

        front = min(front - (1 - p) * chg + min(back - p * chg, 0), new)

    i.e. ``(1 - p) * chg`` leaves the front, ``p * chg`` the back, and whatever exceeds the back
    spills to the front.
    """

    def __init__(self, prob: ProbFn | None = None) -> None:
        self.prob: ProbFn = prob if prob is not None else power(1.0)

    @classmethod
    def power(cls, n: float = 1.0) -> ProbQueue:
        return cls(power(n))

    @classmethod
    def power2(cls, n: float = 1.0) -> ProbQueue:
        return cls(power2(n))

    @classmethod
    def power3(cls, n: float = 1.0) -> ProbQueue:
        return cls(power3(n))

    @classmethod
    def log(cls) -> ProbQueue:
        return cls(log_prob())

    @classmethod
    def log2(cls) -> ProbQueue:
        return cls(log2_prob())

    def on_trade(self, order: Order, qty: int) -> None:
        order.front -= qty
        order.cum_trade += qty

    def on_depth(self, order: Order, prev_qty: int, new_qty: int) -> None:
        chg = prev_qty - new_qty - order.cum_trade
        order.cum_trade = 0.0
        front = order.front
        if chg < 0:
            if new_qty < front:
                order.front = float(new_qty)
            return
        back = prev_qty - front
        p = self.prob(front, back)
        if math.isinf(p):
            p = 1.0
        est = front - (1.0 - p) * chg + _fmin(back - p * chg, 0.0)
        order.front = _fmin(est, float(new_qty))


class L3FifoQueue:
    """Exact FIFO for market-by-order feeds (hftbacktest ``L3FIFOQueueModel``).

    Our orders sit in the level's FIFO behind every feed order already there.  Feed ADD/CANCEL/
    MODIFY/FILL events are mirrored; when a **feed order is filled, every order of ours ahead of
    it in the FIFO is filled** (in a real FIFO they would have executed first), and so are our
    orders at strictly better prices.  A feed MODIFY that raises the size or changes the price
    sends the order to the back of its level.  With zero latency this reproduces the matching of
    :class:`vietquant.market.book.OrderBook` on the same order stream (up to the usual
    no-market-impact caveat: our fills do not reduce what the feed later fills).
    """

    l3 = True

    def __init__(self) -> None:
        self.levels: dict[tuple[int, int], dict[object, int]] = {}

    # ---- own orders -----------------------------------------------------------------------

    def new_order(self, order: Order, level_qty: int) -> None:
        level = self.levels.setdefault((order.side, order.price), {})
        order.front0 = float(sum(level.values()))
        order.front = order.front0
        level[order] = order.leaves

    def remove(self, order: Order) -> None:
        key = (order.side, order.price)
        level = self.levels.get(key)
        if level is not None:
            level.pop(order, None)
            if not level:
                del self.levels[key]

    def on_trade(self, order: Order, qty: int) -> None:
        return None

    def on_depth(self, order: Order, prev_qty: int, new_qty: int) -> None:
        return None

    def filled_lots(self, order: Order) -> int:
        return 0

    # ---- feed mirroring -------------------------------------------------------------------

    def feed_add(self, side: int, price: int, order_id: int, qty: int) -> None:
        self.levels.setdefault((side, price), {})[order_id] = qty

    def feed_cancel(self, side: int, price: int, order_id: int) -> None:
        level = self.levels.get((side, price))
        if level is not None:
            level.pop(order_id, None)
            self._drop_if_empty(side, price, level)

    def feed_modify(self, side: int, old_price: int, order_id: int, price: int, qty: int) -> None:
        level = self.levels.get((side, old_price))
        if (
            level is not None
            and order_id in level
            and price == old_price
            and qty <= level[order_id]
        ):
            level[order_id] = qty
            return
        self.feed_cancel(side, old_price, order_id)
        self.feed_add(side, price, order_id, qty)

    def feed_fill(self, side: int, price: int, order_id: int, qty: int) -> list[Order]:
        """Apply a feed execution; returns our orders that are now fully executed.

        ``side`` is the resting (maker) side of the filled feed order."""
        hit: list[Order] = []
        level = self.levels.get((side, price))
        if level is not None and order_id in level:
            for key in level:
                if key == order_id:
                    break
                if isinstance(key, Order):
                    hit.append(key)
            left = level[order_id] - qty
            if left > 0:
                level[order_id] = left
            else:
                del level[order_id]
        for (s, p), lv in self.levels.items():
            if s == side and (p < price if side < 0 else p > price):
                hit.extend(k for k in lv if isinstance(k, Order))
        return hit

    def feed_clear(self, side: int) -> None:
        for (s, p), level in list(self.levels.items()):
            if side == 0 or s == side:
                for key in [k for k in level if not isinstance(k, Order)]:
                    del level[key]
                self._drop_if_empty(s, p, level)

    def _drop_if_empty(self, side: int, price: int, level: dict[object, int]) -> None:
        if not level:
            self.levels.pop((side, price), None)


def make_queue(spec: str | dict[str, object] | QueueModel | None) -> QueueModel:
    """Build a queue model from a name or config mapping.

    Accepts ``"risk_averse"`` (default), ``"front"``, ``"strict"``, ``"l3"``, ``"prob"`` (power
    with n=1) or ``{"model": "prob", "fn": "power2", "n": 2}``.
    """
    if spec is None:
        return RiskAverseQueue()
    if isinstance(spec, QueueModel):
        return spec
    cfg: dict[str, object] = {"model": spec} if isinstance(spec, str) else dict(spec)
    model = str(cfg.pop("model", "risk_averse")).lower()
    if model in ("risk_averse", "risk_adverse", "back"):
        return RiskAverseQueue()
    if model == "front":
        return FrontQueue()
    if model == "strict":
        return StrictCrossQueue()
    if model == "l3":
        return L3FifoQueue()
    if model == "prob":
        fn = str(cfg.pop("fn", "power"))
        n = float(cfg.pop("n", 1.0))  # type: ignore[arg-type]
        if cfg:
            raise ValueError(f"unknown queue options {sorted(cfg)}")
        return ProbQueue(prob_function(fn, n))
    raise ValueError(f"unknown queue model {model!r}")
