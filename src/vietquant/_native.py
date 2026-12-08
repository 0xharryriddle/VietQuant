"""Optional native (Rust) core: lazy loader and backend-neutral helpers.

The extension module ``vietquant_core`` lives in ``rust/vietquant-core`` and is never imported
by ``import vietquant``.  Build and install it with::

    maturin develop --release -m rust/vietquant-core/Cargo.toml

``VIETQUANT_NATIVE=0`` disables it even when installed.  Everything here also works without it:
:func:`make_book` / :func:`run_ops` / :func:`uncross` fall back to the pure-Python
:class:`vietquant.market.book.OrderBook` and :func:`vietquant.market.auction.uncross`, behind the
same normalized interface (integer ticks and lots, plain tuples), so callers can opt in later.

Normalized interface (identical for the native book and :class:`PythonBook`):

* op tuples: ``(SUBMIT, id, buy, price|None, qty[, tif[, post_only]])``, ``(CANCEL, id)``,
  ``(MODIFY, id, qty)``; build them with :func:`submit_op`, :func:`cancel_op`, :func:`modify_op`;
* trades: ``(taker_id, maker_id, price, quantity, buy_aggressor)``;
* per-op ``codes`` (``reason_code * 8 + status``), decoded by :func:`decode`;
* depth levels: ``(price, quantity, orders)``, best first.
"""

from __future__ import annotations

import importlib
import os
from types import ModuleType
from typing import Any, NamedTuple

ENV_VAR = "VIETQUANT_NATIVE"
BUILD_COMMAND = "maturin develop --release -m rust/vietquant-core/Cargo.toml"

# op codes
SUBMIT, CANCEL, MODIFY = 0, 1, 2
# time-in-force codes
GTC, DAY, IOC, FOK = 0, 1, 2, 3
# status codes
ACCEPTED, PARTIALLY_FILLED, FILLED, CANCELLED, REJECTED = 0, 1, 2, 3, 4
STATUS_NAMES = ("accepted", "partially_filled", "filled", "cancelled", "rejected")
# phase codes (index = code)
PHASE_NAMES = (
    "pre_open",
    "opening_auction",
    "continuous",
    "break",
    "closing_auction",
    "post_close",
    "closed",
)
PRE_OPEN, OPENING_AUCTION, CONTINUOUS, BREAK, CLOSING_AUCTION, POST_CLOSE, CLOSED = range(7)

_module: ModuleType | None = None


def load() -> ModuleType:
    """Return the ``vietquant_core`` extension module or raise a descriptive ``ImportError``."""
    global _module
    if os.environ.get(ENV_VAR, "").strip() == "0":
        raise ImportError(f"the native core is disabled by {ENV_VAR}=0")
    if _module is None:
        try:
            _module = importlib.import_module("vietquant_core")
        except ImportError as exc:
            raise ImportError(
                "the optional native core 'vietquant_core' is not installed; "
                f"build it with: {BUILD_COMMAND} (needs a Rust toolchain and maturin)"
            ) from exc
    return _module


def available() -> bool:
    """``True`` when the native core can be loaded and is not disabled."""
    try:
        load()
    except ImportError:
        return False
    return True


# ---- op builders and decoding -------------------------------------------------------------


def submit_op(
    order_id: int,
    buy: bool,
    price: int | None,
    quantity: int,
    tif: int = GTC,
    post_only: bool = False,
) -> tuple[Any, ...]:
    return (SUBMIT, order_id, buy, price, quantity, tif, post_only)


def cancel_op(order_id: int) -> tuple[int, int]:
    return (CANCEL, order_id)


def modify_op(order_id: int, quantity: int) -> tuple[int, int, int]:
    return (MODIFY, order_id, quantity)


def _reasons() -> tuple[str, ...]:
    """Reason strings by code, built from the Python book's own constants."""
    from vietquant.market import book as b

    return (
        "",
        b.REJECT_DUPLICATE,
        b.REJECT_QUANTITY,
        b.REJECT_PRICE,
        b.REJECT_POST_ONLY_KIND,
        b.REJECT_CLOSED,
        b.REJECT_BAND,
        b.REJECT_AUCTION_POST_ONLY,
        b.REJECT_AUCTION_TIF,
        b.REJECT_POST_ONLY_CROSS,
        b.REJECT_NO_LIQUIDITY,
        b.CANCEL_FOK,
        b.CANCEL_REMAINDER,
        b.REJECT_UNKNOWN,
        b.REJECT_MARKET_MODIFY,
        "increased: priority lost",
        "reduced",
        "unchanged",
    )


_REASONS: tuple[str, ...] | None = None


def reasons() -> tuple[str, ...]:
    global _REASONS
    if _REASONS is None:
        _REASONS = _reasons()
    return _REASONS


def decode(code: int) -> tuple[str, str]:
    """``(status_name, reason)`` of a per-op result code from ``apply_batch``."""
    return STATUS_NAMES[code & 7], reasons()[code >> 3]


# ---- pure-Python book behind the native interface -------------------------------------------


class PythonBook:
    """:class:`vietquant.market.book.OrderBook` (tick = lot = 1) with the ``NativeBook`` API."""

    def __init__(self) -> None:
        from decimal import Decimal

        from vietquant.core.domain import Instrument
        from vietquant.market.book import OrderBook

        self._inst = Instrument("NATIVE", tick_size=Decimal(1), lot_size=Decimal(1))
        self._book = OrderBook(self._inst)
        self._status: dict[Any, int] = {}
        self._tif: tuple[Any, ...] = ()
        self._phases: tuple[Any, ...] = ()
        self._reason_code = {r: i for i, r in enumerate(reasons())}
        self._setup()

    def _setup(self) -> None:
        from vietquant.core.domain import OrderStatus, TimeInForce
        from vietquant.markets.base import Phase

        self._status = {
            OrderStatus.ACCEPTED: ACCEPTED,
            OrderStatus.PARTIALLY_FILLED: PARTIALLY_FILLED,
            OrderStatus.FILLED: FILLED,
            OrderStatus.CANCELLED: CANCELLED,
            OrderStatus.REJECTED: REJECTED,
        }
        self._tif = (TimeInForce.GTC, TimeInForce.DAY, TimeInForce.IOC, TimeInForce.FOK)
        self._phases = tuple(Phase(name) for name in PHASE_NAMES)

    def __len__(self) -> int:
        return len(self._book)

    @property
    def phase(self) -> int:
        return self._phases.index(self._book.phase)

    def set_phase(self, phase: int) -> None:
        self._book.set_phase(self._phases[phase])

    def set_price_band(self, floor: int | None = None, ceiling: int | None = None) -> None:
        self._book.set_price_band_ticks(floor, ceiling)

    def is_crossed(self) -> bool:
        return self._book.is_crossed()

    def best_bid(self) -> int | None:
        return self._book.best_bid_ticks()

    def best_ask(self) -> int | None:
        return self._book.best_ask_ticks()

    def order(self, order_id: int) -> tuple[bool, int, int, int] | None:
        o = self._book.order(order_id)
        if o is None:
            return None
        return (o.side.value == "buy", int(o.price), int(o.remaining), int(o.filled))

    def depth(
        self, levels: int = 10
    ) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
        snap = self._book.snapshot(0, levels)
        return (
            [(int(x.price), int(x.quantity), x.orders) for x in snap.bids],
            [(int(x.price), int(x.quantity), x.orders) for x in snap.asks],
        )

    def submit(
        self,
        order_id: int,
        buy: bool,
        price: int | None,
        quantity: int,
        tif: int = GTC,
        post_only: bool = False,
    ) -> tuple[int, str, list[tuple[int, int, int, int, int]], int]:
        out = self._book.submit_ticks(order_id, buy, price, quantity, self._tif[tif], post_only)
        return (self._status[out.status], out.reason, [tuple(f) for f in out.fills], out.filled)  # type: ignore[misc]

    def cancel(self, order_id: int) -> bool:
        return self._book.cancel_ticks(order_id)

    def modify(self, order_id: int, quantity: int) -> tuple[bool, str]:
        from decimal import Decimal

        from vietquant.core.domain import OrderStatus

        update = self._book.modify(order_id, Decimal(quantity), 0).updates[0]
        return (update.status is OrderStatus.ACCEPTED, update.reason)

    def indicative(
        self, reference: int, market_only_shift: bool = False
    ) -> tuple[int | None, int, int]:
        r = self._book.indicative_ticks(reference, market_only_shift=market_only_shift)
        return (r.price, r.volume, r.imbalance)

    def uncross(
        self, reference: int, market_only_shift: bool = False
    ) -> tuple[int | None, int, list[tuple[int, int, int, int]], int, int]:
        r = self._book.uncross_ticks(reference, market_only_shift=market_only_shift)
        fills = [tuple(f) for f in r.fills]
        return (r.price, r.volume, fills, r.imbalance, r.reference)  # type: ignore[return-value]

    def apply_batch(self, ops: Any) -> tuple[list[tuple[int, int, int, int, bool]], list[int]]:
        trades: list[tuple[int, int, int, int, bool]] = []
        codes: list[int] = []
        rc = self._reason_code
        for op in ops:
            kind = op[0]
            if kind == SUBMIT:
                oid, buy = op[1], bool(op[2])
                tif = op[5] if len(op) > 5 else GTC
                post_only = bool(op[6]) if len(op) > 6 else False
                status, reason, fills, _ = self.submit(oid, buy, op[3], op[4], tif, post_only)
                trades.extend((oid, f[0], f[1], f[2], buy) for f in fills)
                codes.append(rc[reason] * 8 + status)
            elif kind == CANCEL:
                if self.cancel(op[1]):
                    codes.append(CANCELLED)
                else:
                    codes.append(13 * 8 + REJECTED)
            elif kind == MODIFY:
                ok, reason = self.modify(op[1], op[2])
                codes.append(rc[reason] * 8 + (ACCEPTED if ok else REJECTED))
            else:
                raise ValueError("unknown op code")
        return trades, codes


# ---- backend selection and helpers ----------------------------------------------------------


def resolve_backend(backend: str = "auto") -> str:
    """``"python"`` or ``"native"``; ``"auto"`` picks native when it is available."""
    if backend == "auto":
        return "native" if available() else "python"
    if backend == "native":
        load()
        return "native"
    if backend == "python":
        return "python"
    raise ValueError("backend must be 'auto', 'native' or 'python'")


def make_book(backend: str = "auto") -> Any:
    """A fresh book on the chosen backend (``NativeBook`` or :class:`PythonBook`)."""
    if resolve_backend(backend) == "native":
        return load().NativeBook()
    return PythonBook()


class RunResult(NamedTuple):
    """Normalized outcome of :func:`run_ops`."""

    trades: list[tuple[int, int, int, int, bool]]
    codes: list[int]
    bids: list[tuple[int, int, int]]
    asks: list[tuple[int, int, int]]
    size: int


def run_ops(ops: Any, backend: str = "auto", levels: int = 10, book: Any = None) -> RunResult:
    """Apply an op stream to a (new) book and return trades, per-op codes and final depth."""
    book = make_book(backend) if book is None else book
    trades, codes = book.apply_batch(ops)
    bids, asks = book.depth(levels)
    return RunResult(trades, codes, bids, asks, len(book))


def uncross(
    bids: Any,
    asks: Any,
    reference: int,
    tick: int | None = None,
    floor: int | None = None,
    ceiling: int | None = None,
    market_only_shift: bool = False,
    backend: str = "auto",
    priority: str = "legacy",
) -> tuple[int | None, int, list[tuple[int, int, int, int]], int, int]:
    """Call auction on ``(id, quantity, price|None)`` tuples: ``(price, volume, fills,
    imbalance, reference)`` with fills ``(bid_id, ask_id, price, quantity)``.

    ``priority="krx"`` (see :mod:`vietquant.market.auction`) always runs on the Python
    implementation, even with ``backend="native"``; the default ``"legacy"`` keeps the Rust
    path unchanged."""
    if priority == "legacy" and resolve_backend(backend) == "native":
        return load().uncross(
            list(bids), list(asks), reference, tick, floor, ceiling, market_only_shift
        )
    from vietquant.market.auction import AuctionOrder
    from vietquant.market.auction import uncross as py_uncross

    r = py_uncross(
        [AuctionOrder(*o) for o in bids],
        [AuctionOrder(*o) for o in asks],
        reference,
        tick=tick,
        floor=floor,
        ceiling=ceiling,
        market_only_shift=market_only_shift,
        priority=priority,
    )
    return (r.price, r.volume, [tuple(f) for f in r.fills], r.imbalance, r.reference)  # type: ignore[misc]


# ---- HFT replay core ------------------------------------------------------------------------


def hft_available() -> bool:
    """``True`` when the native HFT replay core (``HftCore``) can be used.

    The pure-Python engine (:class:`vietquant.hft.HftBacktest` with ``native=False``) is the
    reference and the fallback; it gives identical results, only slower.
    """
    return available() and hasattr(load(), "HftCore")


def hotpath_available() -> bool:
    """``True`` when the native quoting hot path (``NativeHotPath``) can be used.

    :mod:`vietquant.hft.hotpath` has a pure-Python reference with identical intents.
    """
    return available() and hasattr(load(), "NativeHotPath")


def make_hft_core(
    tape: list[Any],
    *,
    queue_kind: int,
    prob_fn: int = 0,
    prob_n: float = 1.0,
    partial: bool = False,
    cap: bool = False,
    entry_ns: int = 0,
    resp_ns: int = 0,
    record_interval: int | None = None,
    impact: tuple[bool, int, float, float, bool] | None = None,
) -> Any:
    """Build a native replay core over ``tape`` (a list of 7-tuple ``hft.events.Event``).

    ``queue_kind``: 0 risk-averse, 1 front, 2 strict, 3 probabilistic (``prob_fn``: 0 power,
    1 power2, 2 power3, 3 log, 4 log2, with exponent ``prob_n``).  ``impact`` is the market-impact
    overlay ``(consume, recovery_ns or -1, shift_ticks_per_lot, decay_ns, visible)``; it is passed
    to the core only when set, so a core built without the overlay still serves overlay-free runs
    and raises ``TypeError`` for an overlay run.  Raises ``ImportError`` when the module is missing
    and ``ValueError`` for an event kind it does not support (market-by-order).
    """
    if not hft_available():
        raise ImportError(
            "the native HFT core is not available; "
            f"build it with: {BUILD_COMMAND} (needs a Rust toolchain and maturin)"
        )
    args: list[Any] = [
        tape,
        queue_kind,
        prob_fn,
        prob_n,
        partial,
        cap,
        entry_ns,
        resp_ns,
        record_interval,
    ]
    if impact is not None:
        args.append(impact)
    return load().HftCore(*args)
