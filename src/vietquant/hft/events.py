"""Tick event format of the HFT backtester and its two-clock ordering checks.

Every event is an :class:`Event` tuple in integer units: prices in ticks, quantities in lots,
timestamps in nanoseconds.  Each event carries **two clocks**, as in hftbacktest's data
format (``EXCH_EVENT`` / ``LOCAL_EVENT`` flags, https://hftbacktest.readthedocs.io/en/latest/data.html):

* ``exch_ts``: when the exchange matching engine processed it.  The exchange processor consumes
  events in ``exch_ts`` order; a negative value means "the strategy side only".
* ``local_ts``: when the strategy's machine received it.  The local processor (what the
  strategy sees) consumes events in ``local_ts`` order; negative means "the exchange only".

``local_ts - exch_ts`` is the *feed latency*.  Kinds:

========== ===== =====================================================================
kind       value meaning
========== ===== =====================================================================
DEPTH      1     market-by-price level: ``qty`` is the new absolute size (0 deletes)
SNAPSHOT   2     like DEPTH, flags a level of a snapshot (applied identically)
CLEAR      3     drop one side (``side`` 1 bids, -1 asks, 0 both)
TRADE      4     print; ``side`` is the aggressor (1 buyer lifts asks, -1 seller hits bids)
ADD        5     market-by-order: new resting order ``order_id`` (L3)
CANCEL     6     market-by-order: order ``order_id`` removed
MODIFY     7     market-by-order: order re-priced/resized to ``price``/``qty``
FILL       8     market-by-order: resting ``order_id`` executes ``qty`` at ``price``
========== ===== =====================================================================
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

DEPTH = 1
SNAPSHOT = 2
CLEAR = 3
TRADE = 4
ADD = 5
CANCEL = 6
MODIFY = 7
FILL = 8

KIND_NAMES = {
    DEPTH: "depth",
    SNAPSHOT: "snapshot",
    CLEAR: "clear",
    TRADE: "trade",
    ADD: "add",
    CANCEL: "cancel",
    MODIFY: "modify",
    FILL: "fill",
}
KIND_BY_NAME = {name: kind for kind, name in KIND_NAMES.items()}

BUY = 1
SELL = -1


class Event(NamedTuple):
    """One normalised feed event (integers only)."""

    kind: int
    exch_ts: int
    local_ts: int
    side: int
    price: int
    qty: int
    order_id: int = 0


def depth_event(
    exch_ts: int, local_ts: int, side: int, price: int, qty: int, *, snapshot: bool = False
) -> Event:
    """A market-by-price level update."""
    return Event(SNAPSHOT if snapshot else DEPTH, exch_ts, local_ts, side, price, qty, 0)


def trade_event(exch_ts: int, local_ts: int, aggressor: int, price: int, qty: int) -> Event:
    """A trade print; ``aggressor`` is ``BUY`` (lifts asks) or ``SELL`` (hits bids)."""
    return Event(TRADE, exch_ts, local_ts, aggressor, price, qty, 0)


@dataclass(frozen=True, slots=True)
class OrderReport:
    """Outcome of :func:`validate_event_order`.

    ``exch_out_of_order`` / ``local_out_of_order`` count events whose timestamp is lower than
    the one before it in file order (the engine sorts stably, so these are *warnings*);
    ``negative_latency`` counts events with ``local_ts < exch_ts`` (feed latency below zero:
    clock skew or unsynchronised clocks).  ``first_*`` are the first offending indices.
    """

    events: int
    exch_out_of_order: int
    local_out_of_order: int
    negative_latency: int
    min_latency_ns: int | None
    mean_latency_ns: float | None
    max_latency_ns: int | None
    first_exch_index: int | None
    first_local_index: int | None
    first_negative_index: int | None

    @property
    def ok(self) -> bool:
        return not (self.exch_out_of_order or self.local_out_of_order or self.negative_latency)


def validate_event_order(events: Iterable[Event]) -> OrderReport:
    """Check both clocks of an event sequence without changing it."""
    n = 0
    last_x = last_l = None
    bad_x = bad_l = bad_n = 0
    first_x = first_l = first_n = None
    lo = hi = None
    total = 0
    count = 0
    for i, ev in enumerate(events):
        n += 1
        x, loc = ev.exch_ts, ev.local_ts
        if x >= 0:
            if last_x is not None and x < last_x:
                bad_x += 1
                first_x = i if first_x is None else first_x
            last_x = x
        if loc >= 0:
            if last_l is not None and loc < last_l:
                bad_l += 1
                first_l = i if first_l is None else first_l
            last_l = loc
        if x >= 0 and loc >= 0:
            lat = loc - x
            if lat < 0:
                bad_n += 1
                first_n = i if first_n is None else first_n
            lo = lat if lo is None or lat < lo else lo
            hi = lat if hi is None or lat > hi else hi
            total += lat
            count += 1
    return OrderReport(
        n,
        bad_x,
        bad_l,
        bad_n,
        lo,
        total / count if count else None,
        hi,
        first_x,
        first_l,
        first_n,
    )


def correct_event_order(
    events: Iterable[Event], *, fix_negative_latency: bool = True, monotone_local: bool = True
) -> list[Event]:
    """Return the events sorted stably by exchange time, with a repaired local clock.

    Events without an exchange stamp are placed by their local stamp.  With
    ``fix_negative_latency`` a ``local_ts`` below ``exch_ts`` is raised to ``exch_ts`` (a
    packet cannot arrive before it was produced; a constant clock offset is better removed
    at the source, e.g. with PTP/NTP).  With ``monotone_local`` the local stamps become
    non-decreasing along the exchange order, so the strategy never sees a feed inversion.
    Both repairs *change* data: inspect :func:`validate_event_order` first.
    """
    ordered = sorted(events, key=lambda e: e.exch_ts if e.exch_ts >= 0 else e.local_ts)
    out: list[Event] = []
    last_local = -1
    for ev in ordered:
        loc = ev.local_ts
        if loc >= 0:
            if fix_negative_latency and ev.exch_ts >= 0 and loc < ev.exch_ts:
                loc = ev.exch_ts
            if monotone_local and loc < last_local:
                loc = last_local
            last_local = loc
        out.append(ev if loc == ev.local_ts else ev._replace(local_ts=loc))
    return out


def with_feed_latency(events: Iterable[Event], latency_ns: int) -> list[Event]:
    """Replace the recorded local clock with ``exch_ts + latency_ns``.

    A recording made far from the venue carries that machine's feed delay (and its clock offset)
    in ``local_ts``.  This re-stamps every event that has an exchange stamp as if it had been
    received ``latency_ns`` after the exchange produced it, e.g. to ask how a strategy would do
    next to the venue.  Events without an exchange stamp keep their local stamp.  The result is
    in exchange-time order (stable), so the new local clock is non-decreasing.
    """
    if latency_ns < 0:
        raise ValueError("latency_ns must not be negative")
    out = [e._replace(local_ts=e.exch_ts + latency_ns) if e.exch_ts >= 0 else e for e in events]
    out.sort(key=lambda e: e.exch_ts if e.exch_ts >= 0 else e.local_ts)
    return out


def local_disorder(events: Sequence[Event]) -> int:
    """Events (of those with a local stamp) whose local stamp is below the one before them.

    A step back between two events with one exchange stamp is not counted: the exchange
    processes such a batch in the order of the tape, not of arrival (see
    :func:`vietquant.hft.data.events_from_runtime`), and the local clock is sorted anyway."""
    lc = [e for e in events if e.local_ts >= 0]
    return sum(
        1
        for a, b in zip(lc, lc[1:], strict=False)
        if a.local_ts > b.local_ts and not (a.exch_ts == b.exch_ts >= 0)
    )


def split_timelines(
    events: Sequence[Event],
) -> tuple[list[Event], list[int], list[Event], list[int], int, int]:
    """Exchange and local timelines (events, timestamps) in stable time order.

    Also returns how many events had to be moved on each clock (:func:`local_disorder` for the
    local one).
    """
    ex = [e for e in events if e.exch_ts >= 0]
    lc = [e for e in events if e.local_ts >= 0]
    moved_x = moved_l = 0
    if any(a.exch_ts > b.exch_ts for a, b in zip(ex, ex[1:], strict=False)):
        moved_x = sum(1 for a, b in zip(ex, ex[1:], strict=False) if a.exch_ts > b.exch_ts)
        ex.sort(key=lambda e: e.exch_ts)
    if any(a.local_ts > b.local_ts for a, b in zip(lc, lc[1:], strict=False)):
        moved_l = local_disorder(lc)
        lc.sort(key=lambda e: e.local_ts)
    return ex, [e.exch_ts for e in ex], lc, [e.local_ts for e in lc], moved_x, moved_l


def clamp_negative_latency(events: Sequence[Event]) -> tuple[list[Event], int]:
    """``events`` with every ``local_ts`` below ``exch_ts`` raised to it, in the same order, and
    how many were raised: the ``fix_negative_latency`` repair of :func:`correct_event_order`
    without the sort and the monotone local clock (a packet cannot arrive before it was
    produced)."""
    out = list(events)
    n = 0
    for i, e in enumerate(out):
        if e.exch_ts > e.local_ts >= 0:
            out[i] = e._replace(local_ts=e.exch_ts)
            n += 1
    return out, n
