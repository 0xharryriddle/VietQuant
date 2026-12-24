"""Order-entry / order-response latency models.

A model answers two questions for one order, both in nanoseconds:

* ``entry(ts, order)``: the delay from the strategy sending a request at *local* time ``ts``
  until the matching engine processes it.  **A negative value means the exchange rejects the
  request; the strategy learns of the rejection ``-entry`` ns after sending** and the request
  never touches the book (hftbacktest ``ConstantLatency`` / ``IntpOrderLatency`` semantics,
  ``hftbacktest/src/backtest/models/latency.rs``).
* ``response(ts_exch, order)``: the delay from the exchange producing a response (ack, fill,
  cancel, reject) at exchange time ``ts_exch`` until the strategy receives it.  Never negative.

Timeline of one order: sent at ``t`` -> processed at ``t + entry(t)`` -> received at
``t + entry(t) + response(t + entry(t))``.

Provided: :class:`ConstantLatency`, :class:`IntpOrderLatency` (interpolated recorded latency
table), :class:`FeedLatency` (such a table derived from the feed latency, the artificial order
latency of hftbacktest's "Order Latency Data" tutorial) and :class:`CubicLatency` (ABIDES'
heavy-tailed, seeded model, ``abides_core/latency_model.py``).
"""

from __future__ import annotations

import random
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from vietquant.hft.events import Event
from vietquant.hft.orders import Order


@runtime_checkable
class LatencyModel(Protocol):
    def entry(self, ts: int, order: Order) -> int: ...

    def response(self, ts: int, order: Order) -> int: ...


class ConstantLatency:
    """Fixed latencies; a negative ``entry_ns`` rejects every request after ``-entry_ns``."""

    def __init__(self, entry_ns: int = 0, response_ns: int = 0) -> None:
        if response_ns < 0:
            raise ValueError("response_ns must not be negative")
        self.entry_ns = int(entry_ns)
        self.response_ns = int(response_ns)

    def entry(self, ts: int, order: Order) -> int:
        return self.entry_ns

    def response(self, ts: int, order: Order) -> int:
        return self.response_ns


def _lerp(y0: int, y1: int, x0: int, x1: int, x: int) -> int:
    """Integer linear interpolation, rounded half up; ``x0 < x1``."""
    den = x1 - x0
    return y0 + (2 * (y1 - y0) * (x - x0) + den) // (2 * den)


class IntpOrderLatency:
    """Latency interpolated from a recorded table of ``(req_ts, exch_ts, resp_ts)`` rows.

    ``req_ts`` is when the request left the strategy, ``exch_ts`` when the exchange processed it
    and ``resp_ts`` when the response came back.  Rows must be sorted by ``req_ts``.

    * ``entry(t)`` for ``req_i <= t < req_{i+1}`` linearly interpolates ``exch - req`` between the
      two rows; before the first / after the last row it uses that row's value.
    * ``response(t)`` interpolates ``resp - exch`` over the ``exch`` keys the same way.
    * A row with ``exch_ts <= 0`` records a **rejected** request.  When either bracketing row is
      one, ``entry`` returns ``-interp(resp - req)``: the order is rejected and reported back after
      that latency.  Rejected rows are ignored by ``response``.
    * ``latency_offset_ns`` ``o`` shifts ``exch_ts`` by ``+o`` and ``resp_ts`` by ``+2o`` (adds
      ``o`` to both the entry and the response latency), e.g. to model a different data centre.
    """

    def __init__(self, rows: Iterable[Sequence[int]], *, latency_offset_ns: int = 0) -> None:
        table = [(int(r[0]), int(r[1]), int(r[2])) for r in rows]
        if not table:
            raise ValueError("latency table is empty")
        for i, (req, exch, resp) in enumerate(table):
            if i and req < table[i - 1][0]:
                raise ValueError("latency table must be sorted by req_ts")
            if resp < req:
                raise ValueError(f"row {i}: resp_ts precedes req_ts")
            if exch > 0 and not req <= exch <= resp:
                raise ValueError(f"row {i}: need req_ts <= exch_ts <= resp_ts")
        o = int(latency_offset_ns)
        self.offset = o
        self._req = [r[0] for r in table]
        # entry value per row: exch - req + o, or the negative rejection latency
        self._entry = [
            (exch + o - req) if exch > 0 else -(resp + 2 * o - req) for req, exch, resp in table
        ]
        self._reject = [exch <= 0 for _, exch, _ in table]
        self._rej_val = [resp + 2 * o - req for req, _, resp in table]
        valid = [r for r in table if r[1] > 0]
        self._exch = [r[1] + o for r in valid]
        if any(b < a for a, b in zip(self._exch, self._exch[1:], strict=False)):
            raise ValueError("exch_ts must be non-decreasing among accepted rows")
        self._resp = [r[2] + 2 * o - (r[1] + o) for r in valid]

    @classmethod
    def from_csv(cls, path: str | Path, *, latency_offset_ns: int = 0) -> IntpOrderLatency:
        """Read a headerless or headed ``req_ts,exch_ts,resp_ts`` CSV."""
        rows = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3 or not parts[0].lstrip("-").isdigit():
                continue
            rows.append((int(parts[0]), int(parts[1]), int(parts[2])))
        return cls(rows, latency_offset_ns=latency_offset_ns)

    def entry(self, ts: int, order: Order | None = None) -> int:
        req = self._req
        if ts <= req[0] or len(req) == 1:
            return self._entry[0]
        if ts >= req[-1]:
            return self._entry[-1]
        i = bisect_right(req, ts) - 1  # req[i] <= ts < req[i + 1]
        j = i + 1
        if self._reject[i] or self._reject[j]:
            return -_lerp(self._rej_val[i], self._rej_val[j], req[i], req[j], ts)
        return _lerp(self._entry[i], self._entry[j], req[i], req[j], ts)

    def response(self, ts: int, order: Order | None = None) -> int:
        keys = self._exch
        if not keys:
            raise ValueError("latency table has no accepted rows")
        i = bisect_right(keys, ts) - 1
        n = len(keys)
        if i < 0:
            return self._resp[0]
        if i >= n - 1:
            return self._resp[n - 1]
        if keys[i + 1] == keys[i]:
            return self._resp[i + 1]
        return _lerp(self._resp[i], self._resp[i + 1], keys[i], keys[i + 1], ts)


def order_latency_table_from_feed(
    events: Iterable[Event],
    *,
    mul_entry: float = 1.0,
    offset_entry_ns: int = 0,
    mul_resp: float = 1.0,
    offset_resp_ns: int = 0,
    window_ns: int = 1_000_000_000,
) -> list[tuple[int, int, int]]:
    """Artificial order-latency rows derived from the feed latency ``local_ts - exch_ts``.

    One event per ``window_ns`` (default 1 s) is sampled; with feed latency ``L`` the row is
    ``req = local_ts``, ``exch = req + mul_entry*L + offset_entry``, ``resp = exch + mul_resp*L +
    offset_resp``.  This follows hftbacktest's "Order Latency Data" tutorial (which multiplies
    the feed latency by a constant).  A local clock behind the exchange makes ``local_ts -
    exch_ts`` negative; ``L`` is then 0, as the engine replays such an event at its exchange
    time, so on such a tape the rows are a lower bound.  A negative entry latency (a negative
    ``offset_entry_ns``) becomes a rejected row.
    """
    if window_ns < 1:
        raise ValueError("window_ns must be positive")
    rows: list[tuple[int, int, int]] = []
    next_ts: int | None = None
    for ev in events:
        if ev.exch_ts < 0 or ev.local_ts < 0:
            continue
        if next_ts is not None and ev.local_ts < next_ts:
            continue
        next_ts = ev.local_ts + window_ns
        lat = max(0, ev.local_ts - ev.exch_ts)
        entry = int(mul_entry * lat + offset_entry_ns)
        resp_lat = max(0, int(mul_resp * lat + offset_resp_ns))
        req = ev.local_ts
        if entry < 0:
            rows.append((req, 0, req - entry + resp_lat))
        else:
            rows.append((req, req + entry, req + entry + resp_lat))
    if not rows:
        raise ValueError("no event with both clocks to derive latency from")
    return rows


class FeedLatency(IntpOrderLatency):
    """:class:`IntpOrderLatency` over :func:`order_latency_table_from_feed` rows."""

    @classmethod
    def from_events(
        cls,
        events: Iterable[Event],
        *,
        mul_entry: float = 1.0,
        offset_entry_ns: int = 0,
        mul_resp: float = 1.0,
        offset_resp_ns: int = 0,
        window_ns: int = 1_000_000_000,
        latency_offset_ns: int = 0,
    ) -> FeedLatency:
        rows = order_latency_table_from_feed(
            events,
            mul_entry=mul_entry,
            offset_entry_ns=offset_entry_ns,
            mul_resp=mul_resp,
            offset_resp_ns=offset_resp_ns,
            window_ns=window_ns,
        )
        return cls(rows, latency_offset_ns=latency_offset_ns)


class CubicLatency:
    """ABIDES heavy-tailed latency (``abides_core/latency_model.py``), seeded.

    For one-way ``minimum`` ns: ``x ~ U(jitter_clip, 1)`` and
    ``latency = minimum + (jitter / x**3) * (minimum / jitter_unit)``.  Entry and response
    are independent draws from one ``random.Random(seed)``, so a run is deterministic given the
    same call sequence.  ``min_response_ns`` defaults to ``min_entry_ns``.  The latency is never
    below the minimum, which is also what makes "no message arrives before send + minimum" hold.
    """

    def __init__(
        self,
        min_entry_ns: int,
        *,
        min_response_ns: int | None = None,
        jitter: float = 0.5,
        jitter_clip: float = 0.1,
        jitter_unit: float = 10.0,
        seed: int = 0,
    ) -> None:
        if min_entry_ns < 0 or (min_response_ns is not None and min_response_ns < 0):
            raise ValueError("minimum latencies must not be negative")
        if not 0.0 < jitter_clip < 1.0:
            raise ValueError("jitter_clip must be in (0, 1)")
        if jitter < 0 or jitter_unit <= 0:
            raise ValueError("jitter must be >= 0 and jitter_unit > 0")
        self.min_entry_ns = int(min_entry_ns)
        self.min_response_ns = (
            self.min_entry_ns if min_response_ns is None else int(min_response_ns)
        )
        self.jitter = jitter
        self.jitter_clip = jitter_clip
        self.jitter_unit = jitter_unit
        self._rng = random.Random(seed)

    def _latency(self, minimum: int) -> int:
        x = self._rng.uniform(self.jitter_clip, 1.0)
        return int(minimum + (self.jitter / x**3) * (minimum / self.jitter_unit))

    def entry(self, ts: int, order: Order | None = None) -> int:
        return self._latency(self.min_entry_ns)

    def response(self, ts: int, order: Order | None = None) -> int:
        return self._latency(self.min_response_ns)

    def quantile(self, q: float, minimum: int | None = None) -> float:
        """Closed-form ``q``-quantile of one draw: latency falls in ``x``, so
        ``x_q = 1 - q (1 - clip)`` and ``latency = min + (jitter / x_q**3) * min / unit``."""
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must be in [0, 1]")
        m = self.min_entry_ns if minimum is None else minimum
        x = 1.0 - q * (1.0 - self.jitter_clip)
        return m + (self.jitter / x**3) * (m / self.jitter_unit)
