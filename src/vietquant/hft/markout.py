"""Markouts: what the mid price did after a trade or a fill, and what that says about adverse
selection.

For an execution at time ``t`` and price ``p`` on side ``s`` (``+1`` buy, ``-1`` sell), and a
horizon ``h``, with ``m(x)`` the mid price at time ``x``::

    markout = s (m(t + h) - p) / p          what the execution was worth ``h`` later
    capture = s (m(t-)    - p) / p          spread captured against the quote seen on arrival
    drift   = s (m(t + h) - m(t-)) / p      what the market did after the quote we traded at

so ``markout = capture + drift`` exactly, all in basis points of the execution price.  A market
maker earns ``capture`` and pays ``-drift`` when the market moves against the fill: a negative
mean ``drift`` on maker fills is **adverse selection**.  ``m(t-)`` is the mid of the last book
change strictly before ``t`` (the quote that was there when the order arrived); ``m(t + h)`` is
the mid of the last book change at or before ``t + h``.  Executions whose horizon runs past the
end of the tape (its last event), or that precede the first two-sided book, are counted as
unmatched and left out.

An execution is an :class:`Execution`; build them from public trades
(:func:`executions_from_trades`, the taker's view), from engine fills
(:func:`executions_from_fills`) or from recorded ``FillEvent`` s
(:func:`executions_from_runtime`).  Everything here works in the integer ticks and lots of the
hft tape; nothing reads a clock or the network.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant import diagnostics as diag
from vietquant.hft import events as ev
from vietquant.hft.depth import Depth
from vietquant.hft.events import Event

if TYPE_CHECKING:
    from vietquant.hft.asset import HftAsset
    from vietquant.hft.orders import Fill

__all__ = [
    "AdverseSelection",
    "Execution",
    "MarkoutGroup",
    "MarkoutReport",
    "MidPath",
    "adverse_selection",
    "executions_from_fills",
    "executions_from_runtime",
    "executions_from_trades",
    "markouts",
]

_PROBE = diag.probe(__name__, "markouts")
_GROUPS = ("side", "liquidity", "size")


@dataclass(frozen=True, slots=True)
class Execution:
    """One trade or fill: ``ts_ns`` on the clock of the :class:`MidPath` it is judged against,
    ``side`` ``+1`` buy / ``-1`` sell, ``price`` in ticks, ``qty`` in lots, ``liquidity``
    ``"maker"``, ``"taker"`` or ``""``, and ``fee_bps`` the fee paid in basis points of notional
    (negative for a rebate; ``None`` when unknown)."""

    ts_ns: int
    side: int
    price: float
    qty: float
    liquidity: str = ""
    fee_bps: float | None = None


class MidPath:
    """Mid price (in ticks) after every book change of a tape, queryable at any time.

    ``clock`` is ``"exch"`` (events in exchange order, the economic time of a fill) or
    ``"local"`` (what a strategy saw).  The book is replayed with the same crossing rule as the
    backtester's :class:`~vietquant.hft.depth.Depth`.
    """

    __slots__ = ("_end", "clock", "mids", "times")

    def __init__(self, events: Iterable[Event], clock: str = "exch") -> None:
        if clock not in ("exch", "local"):
            raise ValueError("clock must be 'exch' or 'local'")
        self.clock = clock
        key = (lambda e: e.exch_ts) if clock == "exch" else (lambda e: e.local_ts)
        items = [e for e in events if key(e) >= 0]
        if any(key(a) > key(b) for a, b in zip(items, items[1:], strict=False)):
            items.sort(key=key)
        book = Depth(Decimal(1), Decimal(1))
        self.times: list[int] = []
        self.mids: list[float] = []
        self._end: int | None = max((key(e) for e in items), default=None)
        last: tuple[int, int] | None = None
        for e in items:
            if e.kind == ev.DEPTH or e.kind == ev.SNAPSHOT:
                if e.side == 0:
                    continue
                book.set_level(e.side, e.price, e.qty)
            elif e.kind == ev.CLEAR:
                book.clear(e.side)
            else:
                continue
            if not (book.bids and book.asks):
                continue
            now = (book.best_bid, book.best_ask)
            if now != last:
                last = now
                ts = key(e)
                mid = (now[0] + now[1]) / 2.0
                if self.times and self.times[-1] == ts:
                    self.mids[-1] = mid  # several changes at one instant: keep the last
                else:
                    self.times.append(ts)
                    self.mids.append(mid)

    def __len__(self) -> int:
        return len(self.times)

    def at(self, ts: int) -> float | None:
        """Mid after the last book change at or before ``ts`` (``None`` before the first)."""
        i = bisect_right(self.times, ts)
        return self.mids[i - 1] if i else None

    def before(self, ts: int) -> float | None:
        """Mid after the last book change strictly before ``ts``."""
        i = bisect_left(self.times, ts)
        return self.mids[i - 1] if i else None

    @property
    def end_ns(self) -> int | None:
        """Time of the last event of the tape (a horizon beyond it is unmatched)."""
        return self._end


# --------------------------------------------------------------------------- execution sources
def executions_from_trades(events: Iterable[Event], clock: str = "exch") -> list[Execution]:
    """Public trades of a tape as taker executions (``side`` is the aggressor)."""
    out = []
    for e in events:
        if e.kind != ev.TRADE or e.side == 0 or e.qty <= 0:
            continue
        ts = e.exch_ts if clock == "exch" else e.local_ts
        if ts >= 0:
            out.append(
                Execution(ts, 1 if e.side > 0 else -1, float(e.price), float(e.qty), "taker")
            )
    return out


def executions_from_fills(
    fills: Iterable[Fill], asset: HftAsset, *, tape_ts: bool = True
) -> list[Execution]:
    """Engine fills (:class:`vietquant.hft.orders.Fill`) as executions on the exchange clock.

    The fee, a cash amount, becomes basis points of the fill's notional.  ``tape_ts`` is kept
    for symmetry with :func:`executions_from_runtime`: engine fills only carry ``exch_ts``.
    """
    del tape_ts
    out = []
    unit = asset.tick_size * asset.lot_size * asset.multiplier
    for f in fills:
        notional = Decimal(f.price) * Decimal(f.qty) * unit
        bps = float(Decimal(f.fee) / notional * 10_000) if notional else None
        out.append(
            Execution(
                int(f.exch_ts),
                1 if f.side > 0 else -1,
                float(f.price),
                float(f.qty),
                "maker" if f.maker else "taker",
                bps,
            )
        )
    return out


def executions_from_runtime(
    fills: Iterable[Any], asset: HftAsset, *, instrument: str | None = None, clock: str = "exch"
) -> list[Execution]:
    """Recorded ``FillEvent`` s (other events are skipped) as executions.

    ``clock`` picks ``ts_event`` (``"exch"``) or ``ts_init`` (``"local"``).  Prices and sizes
    are converted to ticks and lots without requiring them to sit on the grid (an average fill
    price need not).  The fee is taken as quote-currency cash and becomes basis points of the
    notional ``price * quantity * asset.multiplier``.
    """
    from vietquant.core.domain import Side

    out = []
    for f in fills:
        if getattr(f, "kind", "") != "fill":
            continue
        if instrument is not None and f.instrument != instrument:
            continue
        notional = Decimal(f.price) * Decimal(f.quantity) * asset.multiplier
        bps = float(Decimal(f.fee) / notional * 10_000) if notional else None
        out.append(
            Execution(
                int(f.ts_event if clock == "exch" else f.ts_init),
                1 if f.side is Side.BUY else -1,
                float(Decimal(f.price) / asset.tick_size),
                float(Decimal(f.quantity) / asset.lot_size),
                f.liquidity if f.liquidity in ("maker", "taker") else "",
                bps,
            )
        )
    return out


# ------------------------------------------------------------------------------------ report
@dataclass(frozen=True, slots=True)
class MarkoutGroup:
    """Mean markout, capture and drift (bps) of one group of executions at each horizon.

    ``markout[h]``, ``capture[h]``, ``drift[h]`` are means over the executions that have a mid
    at ``t + h``; ``n[h]`` counts them; ``t_stat[h]`` and ``drift_t_stat[h]`` test that the
    mean markout and the mean drift are zero (``None`` for fewer than 3 executions or no
    variation); ``adverse_share[h]`` is the share of those executions with a
    negative markout; ``weighted_markout[h]`` weights by quantity.  ``fee_bps`` is the mean fee
    of the executions that report one.
    """

    label: str
    n_total: int
    qty: float
    n: dict[int, int]
    markout: dict[int, float | None]
    weighted_markout: dict[int, float | None]
    capture: dict[int, float | None]
    drift: dict[int, float | None]
    t_stat: dict[int, float | None]
    drift_t_stat: dict[int, float | None]
    adverse_share: dict[int, float | None]
    fee_bps: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "n_total": self.n_total,
            "qty": self.qty,
            "fee_bps": self.fee_bps,
            **{
                name: {str(h): v for h, v in getattr(self, name).items()}
                for name in (
                    "n",
                    "markout",
                    "weighted_markout",
                    "capture",
                    "drift",
                    "t_stat",
                    "drift_t_stat",
                    "adverse_share",
                )
            },
        }


@dataclass(frozen=True, slots=True)
class MarkoutReport:
    """Markouts of a set of executions: ``overall`` and the marginals by ``side``,
    ``liquidity`` and ``size`` bucket (``size_edges`` in lots)."""

    horizons_ms: tuple[int, ...]
    n_executions: int
    n_unmatched: int
    overall: MarkoutGroup
    by_side: tuple[MarkoutGroup, ...]
    by_liquidity: tuple[MarkoutGroup, ...]
    by_size: tuple[MarkoutGroup, ...]
    size_edges: tuple[float, ...]

    def groups(self, by: str) -> tuple[MarkoutGroup, ...]:
        """``by`` is ``"side"``, ``"liquidity"`` or ``"size"``."""
        if by not in _GROUPS:
            raise ValueError(f"by must be one of {', '.join(_GROUPS)}")
        return getattr(self, f"by_{by}")  # type: ignore[no-any-return]

    def to_dict(self) -> dict[str, object]:
        return {
            "horizons_ms": list(self.horizons_ms),
            "n_executions": self.n_executions,
            "n_unmatched": self.n_unmatched,
            "size_edges": list(self.size_edges),
            "overall": self.overall.to_dict(),
            **{f"by_{k}": [g.to_dict() for g in self.groups(k)] for k in _GROUPS},
        }


def _t_stat(values: Sequence[float]) -> float | None:
    """``mean / standard error``; ``None`` for fewer than 3 values or no variation."""
    n = len(values)
    if n < 3:
        return None
    mean = math.fsum(values) / n
    var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    return mean / math.sqrt(var / n) if var > 0.0 else None


def _edges(qtys: Sequence[float], buckets: int) -> list[float]:
    ordered = sorted(qtys)
    if buckets < 2 or not ordered:
        return []
    edges = []
    for k in range(1, buckets):
        value = ordered[min(len(ordered) - 1, len(ordered) * k // buckets)]
        if not edges or value > edges[-1]:
            edges.append(value)
    return edges


def _size_label(index: int, edges: Sequence[float]) -> str:
    if not edges:
        return "all"
    if len(edges) == 2:
        return ("small", "medium", "large")[index]
    return f"size{index + 1}of{len(edges) + 1}"


def markouts(
    executions: Iterable[Execution],
    path: MidPath,
    horizons_ms: Sequence[int],
    *,
    size_buckets: int = 3,
    size_edges: Sequence[float] | None = None,
) -> MarkoutReport:
    """Markouts of ``executions`` against the mid ``path`` at each horizon.

    Executions are bucketed by size at ``size_edges`` (lots, ascending; bucket ``k`` is
    ``edges[k-1] <= qty < edges[k]``) or at the ``size_buckets``-quantiles of their own sizes.
    ``ts_ns`` must be on the clock of ``path``.  Raises ``ValueError`` for no horizons, a
    non-positive horizon or unsorted ``size_edges``.
    """
    if not horizons_ms or any(h <= 0 for h in horizons_ms):
        raise ValueError("horizons_ms must be positive and non-empty")
    items = list(executions)
    edges = (
        list(size_edges) if size_edges is not None else _edges([x.qty for x in items], size_buckets)
    )
    if any(a >= b for a, b in zip(edges, edges[1:], strict=False)):
        raise ValueError("size_edges must be strictly ascending")
    horizons = tuple(int(h) for h in horizons_ms)
    end = path.end_ns
    # per execution: (side, liquidity, size index, qty, fee, {h: (markout, capture, drift)})
    rows: list[
        tuple[int, str, int, float, float | None, dict[int, tuple[float, float, float]]]
    ] = []
    unmatched = 0
    with _PROBE:
        for x in items:
            arrival = path.before(x.ts_ns)
            if arrival is None or x.price <= 0.0 or end is None:
                unmatched += 1
                continue
            capture = x.side * (arrival - x.price) / x.price * 1e4
            cells: dict[int, tuple[float, float, float]] = {}
            for h in horizons:
                ts = x.ts_ns + h * 1_000_000
                if ts > end:
                    continue
                later = path.at(ts)
                if later is None:
                    continue
                cells[h] = (
                    x.side * (later - x.price) / x.price * 1e4,
                    capture,
                    x.side * (later - arrival) / x.price * 1e4,
                )
            if not cells:
                unmatched += 1
                continue
            size = bisect_right(edges, x.qty)
            rows.append((x.side, x.liquidity or "unknown", size, x.qty, x.fee_bps, cells))
    diag.count(__name__, "executions", len(items))
    if unmatched:
        diag.count(__name__, "unmatched", unmatched)

    def group(label: str, members: list[tuple]) -> MarkoutGroup:
        n: dict[int, int] = {}
        stats: dict[str, dict[int, float | None]] = {
            k: {} for k in ("mo", "wmo", "cap", "dr", "t", "dt", "adv")
        }
        for h in horizons:
            cells = [(r[3], r[5][h]) for r in members if h in r[5]]
            n[h] = len(cells)
            if not cells:
                for series in stats.values():
                    series[h] = None
                continue
            vals = [c[1][0] for c in cells]
            drifts = [c[1][2] for c in cells]
            weight = math.fsum(c[0] for c in cells)
            stats["mo"][h] = math.fsum(vals) / len(vals)
            stats["wmo"][h] = (
                math.fsum(c[0] * c[1][0] for c in cells) / weight if weight > 0 else None
            )
            stats["cap"][h] = math.fsum(c[1][1] for c in cells) / len(cells)
            stats["dr"][h] = math.fsum(drifts) / len(drifts)
            stats["adv"][h] = sum(v < 0.0 for v in vals) / len(vals)
            stats["t"][h] = _t_stat(vals)
            stats["dt"][h] = _t_stat(drifts)
        fees = [r[4] for r in members if r[4] is not None]
        return MarkoutGroup(
            label,
            len(members),
            math.fsum(r[3] for r in members),
            n,
            stats["mo"],
            stats["wmo"],
            stats["cap"],
            stats["dr"],
            stats["t"],
            stats["dt"],
            stats["adv"],
            math.fsum(fees) / len(fees) if fees else None,
        )

    def split(index: int, labels: Sequence[str], key: Any = None) -> tuple[MarkoutGroup, ...]:
        found = []
        for label in labels:
            members = [r for r in rows if (key(r) if key else r[index]) == label]
            if members:
                found.append(group(label, members))
        return tuple(found)

    liquidity = sorted({r[1] for r in rows}, key=("maker", "taker", "unknown").index)
    sizes = [_size_label(k, edges) for k in range(len(edges) + 1)]
    return MarkoutReport(
        horizons,
        len(items),
        unmatched,
        group("all", rows),
        split(0, ["buy", "sell"], key=lambda r: "buy" if r[0] > 0 else "sell"),
        split(1, liquidity),
        split(2, sizes, key=lambda r: _size_label(r[2], edges)),
        tuple(edges),
    )


@dataclass(frozen=True, slots=True)
class AdverseSelection:
    """Adverse selection of a group of executions at one horizon.

    ``capture_bps`` is the spread captured on arrival, ``drift_bps`` the move of the mid
    afterwards in the execution's favour (negative: against it), ``markout_bps`` their sum,
    ``net_edge_bps`` the markout after the group's mean fee, ``lost_share`` the share of the
    capture given back to drift (``None`` unless the capture is positive).  ``drift_t`` is the
    drift's *t* statistic.  ``reading`` is ``"adverse"`` when the drift is negative with
    ``t <= -2``, ``"favourable"`` when it is positive with ``t >= 2``, ``"neutral"`` when it is
    within noise and ``"inconclusive"`` without enough executions.
    """

    label: str
    horizon_ms: int
    n: int
    capture_bps: float | None
    drift_bps: float | None
    markout_bps: float | None
    net_edge_bps: float | None
    lost_share: float | None
    drift_t: float | None
    reading: str


def adverse_selection(
    report: MarkoutReport, horizon_ms: int, *, liquidity: str | None = "maker"
) -> AdverseSelection:
    """Summarise adverse selection at ``horizon_ms`` for one liquidity (``None``: everything)."""
    if horizon_ms not in report.horizons_ms:
        raise ValueError(f"horizon {horizon_ms} ms was not computed: {report.horizons_ms}")
    if liquidity is None:
        g = report.overall
    else:
        found = [x for x in report.by_liquidity if x.label == liquidity]
        if not found:
            return AdverseSelection(
                liquidity, horizon_ms, 0, None, None, None, None, None, None, "inconclusive"
            )
        g = found[0]
    n = g.n[horizon_ms]
    capture, drift, markout = g.capture[horizon_ms], g.drift[horizon_ms], g.markout[horizon_ms]
    t = g.drift_t_stat[horizon_ms]
    if n < 3 or drift is None or markout is None or t is None:
        reading = "inconclusive"
    elif drift < 0.0 and t <= -2.0:
        reading = "adverse"
    elif drift > 0.0 and t >= 2.0:
        reading = "favourable"
    else:
        reading = "neutral"
    net = None if markout is None else markout - (g.fee_bps or 0.0)
    lost = -drift / capture if capture is not None and capture > 0.0 and drift is not None else None
    return AdverseSelection(g.label, horizon_ms, n, capture, drift, markout, net, lost, t, reading)
