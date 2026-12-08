"""Sans-IO quoting hot path on integer ticks and lots, in pure Python and (optionally) Rust.

One object holds the L2 book of one instrument and turns events into order intents::

    from vietquant.hft.hotpath import HotPathConfig, make_hotpath

    hp = make_hotpath(HotPathConfig(half_spread=1_500_000, order_lots=2, max_inventory=20))
    hp.on_depth(now, 1, 9_999, 12)          # a bid level is now 12 lots (0 deletes the level)
    intents = hp.on_depth(now, -1, 10_001, 9)
    # [(PLACE, 1, 1, 0, 9_999, 2), (PLACE, -1, 2, 0, 10_001, 2)]

Events in: :meth:`on_depth`, :meth:`on_clear`, :meth:`on_trade`, :meth:`on_fill` (our order
executed), :meth:`on_closed` (the venue closed an order of ours), :meth:`on_timer` (re-evaluate,
which releases quotes the throttles held back) and :meth:`process` (a batch of
:class:`vietquant.hft.events.Event` rows).  Each returns the list of intents the event produced.
An intent is the tuple ``(kind, side, cid, old_cid, price, qty)`` (:class:`Intent` names the
fields): ``PLACE`` a new order ``cid``; ``CANCEL`` the live order ``cid``; ``REPLACE`` cancel
``old_cid`` and place ``cid`` on the same side.  Sides are ``BID`` = 1 and ``ASK`` = -1.

There is no I/O, no clock read and no randomness: time is the ``now`` argument (nanoseconds, the
strategy-side clock, ``local_ts`` of a feed row).  All arithmetic is integer, so
:class:`PyHotPath` (the reference) and the Rust core (:class:`NativeHotPath`, from
``rust/vietquant-core``) produce identical intents for the same events (checked by
``tests/test_hft_hotpath.py``).  Signals and quote offsets are fixed point with scale
:data:`SCALE` (one million); every division floors.  The model and its parameters are in
``docs/hot-path.md``.

Diagnostics: :meth:`process` of both backends is timed as ``(vietquant.hft.hotpath, batch)`` and
counts ``events`` and ``intents`` when :mod:`vietquant.diagnostics` is enabled.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from vietquant import _native
from vietquant import diagnostics as diag

__all__ = [
    "ASK",
    "BID",
    "CANCEL",
    "PLACE",
    "REPLACE",
    "SCALE",
    "HotPathConfig",
    "Intent",
    "NativeHotPath",
    "PyHotPath",
    "glft_config",
    "make_hotpath",
    "native_available",
    "pack_events",
]

SCALE = 1_000_000
MAX_PRICE = 1 << 40
MAX_QTY = 1 << 40
MAX_FIXED = 1 << 50
_MAX_INVENTORY = 1 << 62
_NEVER = -(1 << 62)
_MIN_NOW = -(1 << 63)
_SECOND_NS = 1_000_000_000

PLACE = 1
CANCEL = 2
REPLACE = 3
BID = 1
ASK = -1

_DEPTH, _SNAPSHOT, _CLEAR, _TRADE = 1, 2, 3, 4

_BATCH = diag.probe(__name__, "batch")


class Intent(NamedTuple):
    """Field names of an intent tuple (``cid`` of ``REPLACE`` is the new order)."""

    kind: int
    side: int
    cid: int
    old_cid: int
    price: int
    qty: int


@dataclass(frozen=True, slots=True)
class HotPathConfig:
    """Parameters of the hot path, all integers.

    ``*_alpha``, ``micro_coefs``, ``*_coef``, ``half_spread`` and ``skew`` are fixed point with
    scale :data:`SCALE`.  :func:`glft_config` fills ``half_spread`` and ``skew`` from the GLFT
    model of :mod:`vietquant.optimal`.
    """

    micro_coefs: tuple[int, ...] = (500_000,)
    """Micro-price ``mid + spread * sum_k c_k I^k`` (``I`` queue imbalance in [-1, 1]); the
    default ``(1/2,)`` is the size-weighted mid."""
    ofi_alpha: int = 200_000
    """Weight of each best-level OFI event in its EWMA, in ``1..=SCALE``."""
    ofi_coef: int = 0
    """Ticks per lot of smoothed OFI added to the fair price."""
    flow_alpha: int = 100_000
    """Weight of each trade in the signed trade-flow EWMA."""
    flow_coef: int = 0
    """Ticks per lot of smoothed signed trade flow added to the fair price."""
    half_spread: int = 1_500_000
    """Quote half-spread in ticks (1.5)."""
    skew: int = 20_000
    """Inventory skew in ticks per lot (0.02): bid depth ``+ skew * q``, ask ``- skew * q``."""
    order_lots: int = 1
    """Quote size in lots."""
    max_inventory: int = 10
    """A side that would take the inventory past this many lots is not quoted."""
    min_requote_ns: int = 1_000_000
    """Minimum time between two actions on one side."""
    max_orders_per_sec: int = 20
    """Placements and replacements per second (cancels are never held back)."""
    min_price_change: int = 1
    """A live quote is replaced only when its target moved by this many ticks."""
    first_cid: int = 1
    """First client order id; ids count up by one per place or replace."""
    max_levels: int = 256
    """Levels kept per side; the farthest is dropped beyond this."""

    def validate(self) -> None:
        """Raise ``ValueError`` for a parameter outside its range (same rules as the Rust core)."""
        coefs = self.micro_coefs
        if not 1 <= len(coefs) <= 8:
            raise ValueError("micro_coefs must have 1 to 8 entries")
        fixed = (*coefs, self.ofi_coef, self.flow_coef, self.skew)
        if any(abs(v) > MAX_FIXED for v in fixed):
            raise ValueError("fixed-point parameter out of range")
        if not (1 <= self.ofi_alpha <= SCALE and 1 <= self.flow_alpha <= SCALE):
            raise ValueError("alpha must be in 1..=1_000_000")
        if not 0 <= self.half_spread <= MAX_FIXED:
            raise ValueError("half_spread must be in 0..=2^50")
        if not 1 <= self.order_lots <= MAX_QTY:
            raise ValueError("order_lots must be in 1..=2^40")
        if not 0 <= self.max_inventory <= MAX_QTY:
            raise ValueError("max_inventory must be in 0..=2^40")
        if self.min_requote_ns < 0:
            raise ValueError("min_requote_ns must not be negative")
        if not 1 <= self.max_orders_per_sec <= 1 << 20:
            raise ValueError("max_orders_per_sec must be in 1..=2^20")
        if not 1 <= self.min_price_change <= MAX_PRICE:
            raise ValueError("min_price_change must be in 1..=2^40")
        if not 2 <= self.max_levels <= 1 << 20:
            raise ValueError("max_levels must be in 2..=2^20")
        if not 1 <= self.first_cid <= 1 << 62:
            raise ValueError("first_cid must be in 1..=2^62")

    def native_args(self) -> tuple[Any, ...]:
        """Positional arguments of the native constructor."""
        return (
            list(self.micro_coefs),
            self.ofi_alpha,
            self.ofi_coef,
            self.flow_alpha,
            self.flow_coef,
            self.half_spread,
            self.skew,
            self.order_lots,
            self.max_inventory,
            self.min_requote_ns,
            self.max_orders_per_sec,
            self.min_price_change,
            self.first_cid,
            self.max_levels,
        )


def glft_config(
    *,
    tick_size: float,
    lot_size: float,
    a: float,
    k: float,
    gamma: float,
    sigma: float,
    delta: float = 1.0,
    xi: float | None = None,
    base: HotPathConfig | None = None,
) -> HotPathConfig:
    """A config whose ``half_spread`` and ``skew`` come from the closed-form GLFT quotes.

    ``a``, ``k``, ``gamma``, ``sigma``, ``delta`` and ``xi`` are those of
    :func:`vietquant.optimal.glft_asymptotic` (depths in price units, ``skew`` per unit of
    quantity); they are converted to ticks (``tick_size``) and to lots (``lot_size`` units of
    quantity) and rounded to the nearest fixed-point unit.  Other parameters come from ``base``.
    """
    from vietquant.optimal import glft_asymptotic  # the one import outside this module's core

    if tick_size <= 0 or lot_size <= 0:
        raise ValueError("tick_size and lot_size must be positive")
    quotes = glft_asymptotic(a=a, k=k, gamma=gamma, sigma=sigma, delta=delta, xi=xi)
    half = round(quotes.half_spread / tick_size * SCALE)
    skew = round(quotes.skew * lot_size / tick_size * SCALE)
    return replace(base or HotPathConfig(), half_spread=half, skew=skew)


def pack_events(events: Sequence[Any]) -> bytes:
    """``Event`` rows as seven native-endian ``int64`` each, the input of ``process_packed``."""
    from array import array

    flat = array("q")
    for ev in events:
        flat.extend(ev)
    return flat.tobytes()


def _check_side(side: int) -> None:
    if side != 1 and side != -1:
        raise ValueError("side must be 1 or -1")


def _check_price(price: int) -> None:
    if not 1 <= price <= MAX_PRICE:
        raise ValueError("price must be in 1..=2^40")


def _check_qty(qty: int, low: int) -> None:
    if not low <= qty <= MAX_QTY:
        raise ValueError("qty must be in 0..=2^40" if low == 0 else "qty must be in 1..=2^40")


class _Base:
    """Batch entry point with diagnostics, shared by both backends."""

    backend = ""

    def process(self, events: Sequence[Any]) -> list[Any]:
        """Feed ``Event`` rows, in order, and return every intent they produced."""
        with _BATCH:
            intents = self._process(events)
        if diag.enabled():
            diag.count(__name__, "events", len(events))
            diag.count(__name__, "intents", len(intents))
            diag.gauge(__name__, f"{self.backend}_intents_per_batch", len(intents))
        return intents

    def _process(self, events: Sequence[Any]) -> list[Any]:
        raise NotImplementedError


class PyHotPath(_Base):
    """The reference implementation; the Rust core mirrors it operation by operation."""

    backend = "python"

    def __init__(self, config: HotPathConfig | None = None) -> None:
        cfg = config or HotPathConfig()
        cfg.validate()
        self.config = cfg
        self._bid_keys: list[int] = []  # key = price (bids) or -price (asks), ascending, best last
        self._bid_qty: list[int] = []
        self._ask_keys: list[int] = []
        self._ask_qty: list[int] = []
        self._now = _MIN_NOW
        self._top: tuple[int, int, int, int] | None = None
        self._ofi_last = 0
        self._ofi_ewma = 0
        self._flow_ewma = 0
        self._inventory = 0
        self._live: list[tuple[int, int, int] | None] = [None, None]  # [bid, ask]: cid, price, qty
        self._last_action = [_NEVER, _NEVER]
        self._ring = [_NEVER] * cfg.max_orders_per_sec
        self._head = 0
        self._next_cid = cfg.first_cid
        self._dirty = False
        self._blocked = False
        self._stats = [0, 0, 0, 0, 0]  # events, places, cancels, replaces, throttled

    # ---- state ---------------------------------------------------------------------------

    @property
    def inventory(self) -> int:
        """Signed position in lots, from :meth:`on_fill`."""
        return self._inventory

    def best_bid(self) -> tuple[int, int] | None:
        """``(price, lots)`` of the best bid, ``None`` when the side is empty."""
        return (self._bid_keys[-1], self._bid_qty[-1]) if self._bid_keys else None

    def best_ask(self) -> tuple[int, int] | None:
        return (-self._ask_keys[-1], self._ask_qty[-1]) if self._ask_keys else None

    def live(self, side: int) -> tuple[int, int, int] | None:
        """``(cid, price, lots)`` of the live quote on ``side``, or ``None``."""
        return self._live[0 if side == BID else 1]

    def signals(self) -> tuple[int, int, int, int | None]:
        """``(last OFI, OFI EWMA, trade-flow EWMA, fair price)``; the last three are fixed point
        (scale :data:`SCALE`) and the fair price is ``None`` without a two-sided book."""
        fair = None
        if self._bid_keys and self._ask_keys:
            fair = self._fair(
                self._bid_keys[-1], self._bid_qty[-1], -self._ask_keys[-1], self._ask_qty[-1]
            )
        return self._ofi_last, self._ofi_ewma, self._flow_ewma, fair

    def stats(self) -> tuple[int, int, int, int, int]:
        """``(events, places, cancels, replaces, throttled)``."""
        s = self._stats
        return s[0], s[1], s[2], s[3], s[4]

    # ---- events --------------------------------------------------------------------------

    def on_depth(self, now: int, side: int, price: int, qty: int) -> list[tuple[int, ...]]:
        """A level's absolute size changed (``qty`` 0 removes it)."""
        _check_side(side)
        _check_price(price)
        _check_qty(qty, 0)
        out: list[tuple[int, ...]] = []
        self._depth(now, side, price, qty, out)
        return out

    def on_clear(self, now: int, side: int = 0) -> list[tuple[int, ...]]:
        """Drop one side (``1`` bids, ``-1`` asks) or both (``0``)."""
        if side != 0:
            _check_side(side)
        out: list[tuple[int, ...]] = []
        self._clear(now, side, out)
        return out

    def on_trade(self, now: int, aggressor: int, price: int, qty: int) -> list[tuple[int, ...]]:
        """A print; ``aggressor`` is ``1`` for a buyer lifting asks, ``-1`` for a seller."""
        _check_side(aggressor)
        _check_price(price)
        _check_qty(qty, 1)
        out: list[tuple[int, ...]] = []
        self._trade(now, aggressor, qty, out)
        return out

    def on_fill(self, now: int, side: int, cid: int, price: int, qty: int) -> list[tuple[int, ...]]:
        """Our order ``cid`` bought (``side`` 1) or sold (-1) ``qty`` lots at ``price``."""
        _check_side(side)
        _check_price(price)
        _check_qty(qty, 1)
        inventory = self._inventory + side * qty
        if abs(inventory) > _MAX_INVENTORY:
            raise ValueError("inventory out of range")
        self._advance(now)
        self._stats[0] += 1
        self._inventory = inventory
        slot = 0 if side == BID else 1
        live = self._live[slot]
        if live is not None and live[0] == cid:
            left = live[2] - qty
            self._live[slot] = (cid, live[1], left) if left > 0 else None
        self._dirty = True
        out: list[tuple[int, ...]] = []
        self._decide(False, out)
        return out

    def on_closed(self, now: int, cid: int) -> list[tuple[int, ...]]:
        """The venue closed order ``cid`` (cancel acknowledged, rejected or expired)."""
        self._advance(now)
        self._stats[0] += 1
        for slot in (0, 1):
            live = self._live[slot]
            if live is not None and live[0] == cid:
                self._live[slot] = None
        self._dirty = True
        out: list[tuple[int, ...]] = []
        self._decide(False, out)
        return out

    def on_timer(self, now: int) -> list[tuple[int, ...]]:
        """Re-evaluate at ``now``; releases quotes held back by the throttles."""
        self._advance(now)
        self._stats[0] += 1
        out: list[tuple[int, ...]] = []
        self._decide(True, out)
        return out

    def _process(self, events: Sequence[Any]) -> list[tuple[int, ...]]:
        out: list[tuple[int, ...]] = []
        for ev in events:
            kind = ev[0]
            local = ev[2]
            if local < 0:
                continue
            if kind == _DEPTH or kind == _SNAPSHOT:
                _check_side(ev[3])
                _check_price(ev[4])
                _check_qty(ev[5], 0)
                self._depth(local, ev[3], ev[4], ev[5], out)
            elif kind == _TRADE:
                _check_side(ev[3])
                _check_price(ev[4])
                _check_qty(ev[5], 1)
                self._trade(local, ev[3], ev[5], out)
            elif kind == _CLEAR:
                if ev[3] != 0:
                    _check_side(ev[3])
                self._clear(local, ev[3], out)
            else:
                raise ValueError("unsupported event kind")
        return out

    # ---- internals -----------------------------------------------------------------------

    def _advance(self, now: int) -> None:
        if now > self._now:
            self._now = now

    def _depth(self, now: int, side: int, price: int, qty: int, out: list[tuple[int, ...]]) -> None:
        self._advance(now)
        self._stats[0] += 1
        if side == BID:
            self._set(self._bid_keys, self._bid_qty, price, qty)
        else:
            self._set(self._ask_keys, self._ask_qty, -price, qty)
        self._update_top()
        self._decide(False, out)

    def _set(self, keys: list[int], qtys: list[int], key: int, qty: int) -> None:
        i = bisect_left(keys, key)
        if i < len(keys) and keys[i] == key:
            if qty == 0:
                del keys[i]
                del qtys[i]
            else:
                qtys[i] = qty
        elif qty > 0:
            keys.insert(i, key)
            qtys.insert(i, qty)
            if len(keys) > self.config.max_levels:
                del keys[0]
                del qtys[0]

    def _clear(self, now: int, side: int, out: list[tuple[int, ...]]) -> None:
        self._advance(now)
        self._stats[0] += 1
        if side >= 0:
            self._bid_keys.clear()
            self._bid_qty.clear()
        if side <= 0:
            self._ask_keys.clear()
            self._ask_qty.clear()
        self._update_top()
        self._decide(False, out)

    def _trade(self, now: int, aggressor: int, qty: int, out: list[tuple[int, ...]]) -> None:
        self._advance(now)
        self._stats[0] += 1
        cfg = self.config
        x = aggressor * qty * SCALE
        self._flow_ewma += (x - self._flow_ewma) * cfg.flow_alpha // SCALE
        if cfg.flow_coef != 0:
            self._dirty = True
        self._decide(False, out)

    def _update_top(self) -> None:
        if self._bid_keys and self._ask_keys:
            new: tuple[int, int, int, int] | None = (
                self._bid_keys[-1],
                self._bid_qty[-1],
                -self._ask_keys[-1],
                self._ask_qty[-1],
            )
        else:
            new = None
        old = self._top
        if new != old:
            if old is not None and new is not None:
                pb, pbq, pa, paq = old
                nb, nbq, na, naq = new
                e = (
                    (nbq if nb >= pb else 0)
                    - (pbq if nb <= pb else 0)
                    + (paq if na >= pa else 0)
                    - (naq if na <= pa else 0)
                )
                self._ofi_last = e
                self._ofi_ewma += (e * SCALE - self._ofi_ewma) * self.config.ofi_alpha // SCALE
            self._top = new
            self._dirty = True

    def _fair(self, bp: int, bq: int, ap: int, aq: int) -> int:
        cfg = self.config
        imb = (bq - aq) * SCALE // (bq + aq)
        power = imb
        acc = 0
        for c in cfg.micro_coefs:
            acc += c * power // SCALE
            power = power * imb // SCALE
        return (
            (bp + ap) * (SCALE // 2)
            + (ap - bp) * acc
            + cfg.ofi_coef * self._ofi_ewma // SCALE
            + cfg.flow_coef * self._flow_ewma // SCALE
        )

    def _targets(self) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        if not (self._bid_keys and self._ask_keys):
            return None, None
        bp, bq = self._bid_keys[-1], self._bid_qty[-1]
        ap, aq = -self._ask_keys[-1], self._ask_qty[-1]
        if bp >= ap:
            return None, None
        cfg = self.config
        fair = self._fair(bp, bq, ap, aq)
        inv = self._inventory
        skew = cfg.skew * inv
        bid = (fair - (cfg.half_spread + skew)) // SCALE
        ask = -((-(fair + (cfg.half_spread - skew))) // SCALE)
        bid = min(bid, ap - 1)
        ask = max(ask, bp + 1)
        if bid >= ask:
            ask = bid + 1
        bid_qty = min(cfg.order_lots, cfg.max_inventory - inv)
        ask_qty = min(cfg.order_lots, cfg.max_inventory + inv)
        return (
            (bid, bid_qty) if bid_qty > 0 and 1 <= bid <= MAX_PRICE else None,
            (ask, ask_qty) if ask_qty > 0 and 1 <= ask <= MAX_PRICE else None,
        )

    def _allowed(self, slot: int) -> bool:
        return (
            self._now - self._last_action[slot] >= self.config.min_requote_ns
            and self._now - self._ring[self._head] >= _SECOND_NS
        )

    def _record(self, slot: int) -> None:
        self._last_action[slot] = self._now
        self._ring[self._head] = self._now
        self._head += 1
        if self._head == len(self._ring):
            self._head = 0

    def _hold(self) -> None:
        self._blocked = True
        self._stats[4] += 1

    def _take_cid(self) -> int:
        cid = self._next_cid
        self._next_cid += 1
        return cid

    def _decide(self, force: bool, out: list[tuple[int, ...]]) -> None:
        if not (force or self._dirty or self._blocked):
            return
        self._dirty = False
        self._blocked = False
        targets = self._targets()
        stats = self._stats
        for slot in (0, 1):
            side = BID if slot == 0 else ASK
            live = self._live[slot]
            target = targets[slot]
            if live is None:
                if target is None:
                    continue
                if self._allowed(slot):
                    price, qty = target
                    cid = self._take_cid()
                    out.append((PLACE, side, cid, 0, price, qty))
                    stats[1] += 1
                    self._live[slot] = (cid, price, qty)
                    self._record(slot)
                else:
                    self._hold()
            elif target is None:
                out.append((CANCEL, side, live[0], 0, live[1], live[2]))
                stats[2] += 1
                self._live[slot] = None
                self._record(slot)
            else:
                price, qty = target
                moved = abs(price - live[1]) >= self.config.min_price_change
                if moved or live[2] > qty:
                    if self._allowed(slot):
                        cid = self._take_cid()
                        out.append((REPLACE, side, cid, live[0], price, qty))
                        stats[3] += 1
                        self._live[slot] = (cid, price, qty)
                        self._record(slot)
                    else:
                        self._hold()


class NativeHotPath(_Base):
    """The Rust core behind the same interface (``vietquant_core.NativeHotPath``).

    The ``on_*`` methods are the native ones, bound directly, so a call costs no Python wrapper.
    ``process_packed(pack_events(events))`` is the fastest path for a recorded tape.
    """

    backend = "native"

    def __init__(self, config: HotPathConfig | None = None) -> None:
        cfg = config or HotPathConfig()
        cfg.validate()
        self.config = cfg
        core = _native.load().NativeHotPath(*cfg.native_args())
        self._core = core
        self.on_depth = core.on_depth
        self.on_clear = core.on_clear
        self.on_trade = core.on_trade
        self.on_fill = core.on_fill
        self.on_closed = core.on_closed
        self.on_timer = core.on_timer
        self.best_bid = core.best_bid
        self.best_ask = core.best_ask
        self.live = core.live
        self.signals = core.signals
        self.stats = core.stats
        self.process_packed = core.process_packed

    @property
    def inventory(self) -> int:
        return int(self._core.inventory)

    def _process(self, events: Sequence[Any]) -> list[tuple[int, ...]]:
        rows = events if isinstance(events, list) else list(events)
        return self._core.process(rows)  # type: ignore[no-any-return]


def native_available() -> bool:
    """``True`` when the extension is built, enabled (``VIETQUANT_NATIVE``) and has the hot path."""
    return _native.hotpath_available()


def make_hotpath(
    config: HotPathConfig | None = None, *, backend: str = "auto"
) -> PyHotPath | NativeHotPath:
    """``"python"``, ``"native"`` or ``"auto"`` (native when built, Python otherwise)."""
    if backend == "auto":
        backend = "native" if native_available() else "python"
    if backend == "python":
        return PyHotPath(config)
    if backend == "native":
        if not native_available():
            raise ImportError(
                "the native hot path is not available; build it with: "
                f"{_native.BUILD_COMMAND} (needs a Rust toolchain and maturin)"
            )
        return NativeHotPath(config)
    raise ValueError("backend must be 'auto', 'native' or 'python'")
