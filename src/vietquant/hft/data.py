"""Loaders and generators for :class:`~vietquant.hft.events.Event` tapes.

* :func:`events_from_runtime` converts VietQuant runtime events (``BookSnapshot``, ``BookDelta``,
  ``QuoteTick``, ``TradeTick``) -- the ones the recorder writes and the lake stores -- with
  ``ts_event`` as the exchange clock and ``ts_init`` as the local clock.  :func:`load_jsonl` reads
  recorder files and :func:`load_lake` reads a :class:`~vietquant.lake.Lake`.
* :func:`events_from_snapshots` converts :mod:`vietquant.market.book` snapshots plus trades (the
  output of :func:`vietquant.market.flow.simulate_market`).
* :func:`load_csv` / :func:`save_csv` read and write the flat CSV format described there.
* :func:`synthetic_events` builds a seeded L2 tape from the Hawkes order-flow simulator;
  :func:`synthetic_l3_ops` / :func:`l3_events_from_ops` build a seeded market-by-order tape by
  driving :class:`vietquant.market.book.OrderBook`.
* :func:`funding_from_runtime` / :func:`load_jsonl_with_funding` / :func:`load_lake_with_funding`
  read the ``FundingEvent`` s of a recording or lake into a
  :class:`~vietquant.hft.fees.FundingSchedule` next to the tape (``HftBacktest(funding=...)``).
* :func:`runtime_from_events` is the inverse of :func:`events_from_runtime` for market-by-price
  tapes (a synthetic tape as a runtime recording).

Snapshots are converted to *differences* against the previous snapshot, not to clear-and-reload
sequences, so a periodic snapshot never looks like a mass cancellation to a queue model.
"""

from __future__ import annotations

import csv
import random
from collections.abc import Iterable, Iterator, Sequence
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vietquant.hft import events as ev
from vietquant.hft.asset import HftAsset
from vietquant.hft.events import Event
from vietquant.hft.fees import FundingConvention, FundingSchedule

if TYPE_CHECKING:
    from vietquant.lake import Lake
    from vietquant.market.flow import FlowParams

#: recorder kinds :func:`events_from_runtime` turns into tape events.
_TAPE_KINDS = ("book", "book_delta", "quote", "trade")
_CSV_FIELDS = ("kind", "exch_ts", "local_ts", "side", "price", "qty", "order_id")
_SIDE_WORDS = {
    "buy": 1,
    "bid": 1,
    "b": 1,
    "1": 1,
    "sell": -1,
    "ask": -1,
    "s": -1,
    "a": -1,
    "-1": -1,
    "0": 0,
}


class _Shadow:
    """Per-side level maps that turn snapshots, deltas and quotes into depth differences.

    The best price of each side is cached so that a quote only looks at the levels it moves the
    touch through."""

    def __init__(self) -> None:
        self.levels: dict[int, dict[int, int]] = {1: {}, -1: {}}
        self._best: dict[int, int | None] = {1: None, -1: None}

    def diff(self, side: int, new: dict[int, int], exch_ts: int, local_ts: int) -> Iterator[Event]:
        """Events that turn the side into ``new`` (which the shadow keeps; do not reuse it)."""
        old = self.levels[side]
        if old != new:
            for price in sorted(old.keys() - new.keys()):
                yield Event(ev.DEPTH, exch_ts, local_ts, side, price, 0)
            for price in sorted(new, reverse=side > 0):
                if old.get(price) != new[price]:
                    yield Event(ev.DEPTH, exch_ts, local_ts, side, price, new[price])
        self.levels[side] = new
        self._best[side] = (max(new) if side > 0 else min(new)) if new else None

    def set(self, side: int, price: int, qty: int) -> None:
        """Apply one level update (``qty`` 0 removes the level)."""
        book = self.levels[side]
        best = self._best[side]
        if qty:
            book[price] = qty
            if best is None or (price > best if side > 0 else price < best):
                self._best[side] = price
        else:
            book.pop(price, None)
            if price == best:
                self._best[side] = (max(book) if side > 0 else min(book)) if book else None

    def quote(
        self, side: int, price: int, qty: int, exch_ts: int, local_ts: int
    ) -> Iterator[Event]:
        """A best-price update: levels through ``price`` go, the touch takes ``qty``."""
        book = self.levels[side]
        best = self._best[side]
        if best is not None and (best > price if side > 0 else best < price):
            for p in sorted(k for k in book if (k > price if side > 0 else k < price)):
                del book[p]
                yield Event(ev.DEPTH, exch_ts, local_ts, side, p, 0)
        if qty:
            if book.get(price) != qty:
                book[price] = qty
                yield Event(ev.DEPTH, exch_ts, local_ts, side, price, qty)
            self._best[side] = price
        else:
            if price in book:
                del book[price]
                yield Event(ev.DEPTH, exch_ts, local_ts, side, price, 0)
            self._best[side] = (max(book) if side > 0 else min(book)) if book else None

    def clear(self, side: int, exch_ts: int, local_ts: int) -> Iterator[Event]:
        """Drop one side (a quote with no price on it)."""
        if self.levels[side]:
            self.levels[side] = {}
            self._best[side] = None
            yield Event(ev.CLEAR, exch_ts, local_ts, side, 0, 0)

    def best(self) -> tuple[int | None, int | None]:
        return self._best[1], self._best[-1]


def events_from_snapshots(
    snapshots: Iterable[Any],
    trades: Iterable[Any],
    asset: HftAsset,
    *,
    feed_latency_ns: int = 0,
    feed_jitter_ns: int = 0,
    seed: int = 0,
) -> list[Event]:
    """Depth differences from ``market.book.BookSnapshot`` s plus ``market.book.Trade`` s.

    Exchange time is the snapshot/trade ``ts_ns``; local time adds ``feed_latency_ns`` plus a
    seeded uniform ``[0, feed_jitter_ns]``.  Trades sort before the depth change stamped at the
    same nanosecond (a print then the book change it caused).
    """
    if feed_latency_ns < 0 or feed_jitter_ns < 0:
        raise ValueError("feed latency and jitter must not be negative")
    rng = random.Random(seed)

    def local(ts: int) -> int:
        return ts + feed_latency_ns + (rng.randint(0, feed_jitter_ns) if feed_jitter_ns else 0)

    shadow = _Shadow()
    out: list[tuple[int, int, int, Event]] = []
    n = 0
    for trade in trades:
        ts = trade.ts_ns
        side = trade.aggressor.sign
        out.append(
            (
                ts,
                0,
                n,
                ev.trade_event(
                    ts, local(ts), side, asset.to_ticks(trade.price), asset.to_lots(trade.quantity)
                ),
            )
        )
        n += 1
    for snap in snapshots:
        ts = snap.ts_ns
        for side, levels in ((1, snap.bids), (-1, snap.asks)):
            new = {asset.to_ticks(lv.price): asset.to_lots(lv.quantity) for lv in levels}
            for e in shadow.diff(side, new, ts, local(ts)):
                out.append((ts, 1, n, e))
                n += 1
    out.sort(key=lambda r: (r[0], r[1], r[2]))
    return [r[3] for r in out]


class _Grid:
    """Memoised ``Decimal`` -> ticks / lots conversion of one asset (a recording repeats a few
    thousand distinct prices and sizes millions of times).  Off-grid values still raise."""

    __slots__ = ("asset", "_lots", "_ticks")
    _CAP = 1 << 18

    def __init__(self, asset: HftAsset) -> None:
        self.asset = asset
        self._ticks: dict[Any, int] = {}
        self._lots: dict[Any, int] = {}

    def ticks(self, price: Any) -> int:
        found = self._ticks.get(price)
        if found is None:
            found = self.asset.to_ticks(price)
            if len(self._ticks) >= self._CAP:
                self._ticks.clear()
            self._ticks[price] = found
        return found

    def lots(self, qty: Any) -> int:
        found = self._lots.get(qty)
        if found is None:
            found = self.asset.to_lots(qty)
            if len(self._lots) >= self._CAP:
                self._lots.clear()
            self._lots[qty] = found
        return found


def events_from_runtime(
    events: Iterable[Any], asset: HftAsset, *, instrument: str | None = None
) -> list[Event]:
    """Convert runtime events.  ``instrument`` (``"VENUE:SYMBOL"``) filters; ``None`` keeps all.

    ``BookSnapshot`` becomes differences, ``BookDelta`` one level, ``QuoteTick`` a top-of-book
    update (levels better than the quote are dropped; a side the quote leaves empty is cleared),
    ``TradeTick`` a trade whose aggressor is the event's, or -- when absent -- inferred from the
    shadow book (above mid buy, below mid sell, at mid the previous direction).  Everything else
    is ignored.

    A snapshot or delta stamped before the last quote (``ts_event``) is clipped to the touch the
    runtime venue holds (``quote_onto_depth``: the last quote, or the best prices of a newer book
    update): it cannot put a level through that touch, and the touch keeps its size.  Without
    that, a late delta would leave a better-than-touch level on the book until the next quote.

    The prints of an exchange stamp are placed among its book changes (:func:`_trades_first`);
    every event keeps both its stamps.
    """
    from vietquant.core.domain import Side
    from vietquant.runtime import events as rt

    shadow = _Shadow()
    grid = _Grid(asset)
    ticks, lots = grid.ticks, grid.lots
    out: list[Event] = []
    last_dir = 1
    quote_ts = -1  # ts_event of the last quote
    touch: dict[int, tuple[int, int] | None] = {1: None, -1: None}  # side -> (ticks, lots)
    shadow_levels = shadow.levels
    best = shadow._best
    for e in events:
        if instrument is not None and getattr(e, "instrument", instrument) != instrument:
            continue
        x, loc = e.ts_event, e.ts_init
        try:
            if isinstance(e, rt.BookSnapshot):
                stale = quote_ts > x
                for side, levels in ((1, e.bids), (-1, e.asks)):
                    new = {ticks(lv.price): lots(lv.size) for lv in levels if lv.size > 0}
                    held = touch[side] if stale else None
                    if held is not None:
                        tp, tq = held
                        new = {k: v for k, v in new.items() if (k < tp if side > 0 else k > tp)}
                        if tq:
                            new[tp] = tq
                    out.extend(shadow.diff(side, new, x, loc))
                if not stale:
                    for side in (1, -1):
                        top = best[side]
                        touch[side] = None if top is None else (top, shadow_levels[side][top])
            elif isinstance(e, rt.BookDelta):
                side = 1 if e.side is Side.BUY else -1
                price, qty = ticks(e.price), lots(e.size)
                if quote_ts > x:
                    held = touch[side]
                    if held is not None and (price >= held[0] if side > 0 else price <= held[0]):
                        continue  # the newer quote holds the touch
                    shadow.set(side, price, qty)
                else:
                    shadow.set(side, price, qty)
                    top = best[side]
                    touch[side] = None if top is None else (top, shadow_levels[side][top])
                out.append(Event(ev.DEPTH, x, loc, side, price, qty))
            elif isinstance(e, rt.QuoteTick):
                quote_ts = x
                for side, price, size in ((1, e.bid, e.bid_size), (-1, e.ask, e.ask_size)):
                    if price is None:
                        touch[side] = None
                        out.extend(shadow.clear(side, x, loc))
                        continue
                    p, q = ticks(price), lots(size)
                    touch[side] = (p, q)
                    out.extend(shadow.quote(side, p, q, x, loc))
            elif isinstance(e, rt.TradeTick):
                if e.off_book:  # not volume of the book's queue
                    continue
                price = ticks(e.price)
                if e.aggressor is not None:
                    side = 1 if e.aggressor is Side.BUY else -1
                else:
                    bid, ask = shadow.best()
                    if bid is not None and ask is not None and 2 * price != bid + ask:
                        side = 1 if 2 * price > bid + ask else -1
                    else:
                        side = last_dir
                last_dir = side
                out.append(ev.trade_event(x, loc, side, price, lots(e.size)))
        except ValueError as exc:
            raise ValueError(
                f"cannot convert {getattr(e, 'kind', type(e).__name__)} event: {exc}"
            ) from None
    return _trades_first(out)


def _trades_first(events: list[Event]) -> list[Event]:
    """Put each print before the first book change of its exchange stamp that its volume can
    explain.

    Recordings keep trades and book updates in separate files that are merged by time only, and
    an exchange stamps a print and the book change it caused with the same time (a block time)
    but delivers them as separate messages, so their local stamps differ and which came first
    depends on the network.  A change of the level a print traded at (on the resting side)
    shows the level after some of the prints of its stamp: after each of them when the feed
    sends a change per match (a book built from orders), after all of them when it sends the
    state at the end of the block (snapshots, best bid and offer).  So within one exchange stamp
    a print goes before the first change at its price that its volume can explain: the level
    the tape showed before, less this print and the prints placed before it, is still at least
    the size the change reports.  The end state takes every print still waiting: the last change
    of the stamp at a price and the changes of the same size right before it (the state at the
    end of the block sent twice, by a snapshot and by the best bid and offer).  A closing size
    that raised the level was no print's change: the last change that lowered it takes them (a
    match reported together with the new part an iceberg shows).  Without a known level (not
    seen yet, or dropped by a ``CLEAR``) all prints of the stamp at that price go first.  A print
    at a price without a change in its stamp goes first, once.  Book changes of one stamp keep
    their order.

    A print that arrives after an event of a later stamp is first moved back to its own stamp
    (:func:`_late_prints_back`).  Moved events keep their local stamps, so the local clock of
    the tape may step back; the engine sorts the local timeline anyway and ``HftBacktest`` does
    not count such a step within one exchange stamp as disorder."""
    depth, trade = ev.DEPTH, ev.TRADE
    events = _late_prints_back(events)
    levels: dict[int, dict[int, int]] = {1: {}, -1: {}}  # side -> price -> lots the tape shows
    out: list[Event] | None = None
    i, n = 0, len(events)
    while i < n:
        stamp = events[i][1]
        j = i + 1
        while j < n and events[j][1] == stamp:
            j += 1
        run = events[i:j]
        if j - i > 1 and any(e[0] == trade for e in run):
            ordered = _place_prints(run, levels)
            if ordered is not run and out is None:
                out = events[:i]
        else:
            ordered = run
            for e in run:
                if e[0] == depth:  # the common case, inline
                    if e[5]:
                        levels[e[3]][e[4]] = e[5]
                    else:
                        levels[e[3]].pop(e[4], None)
                elif e[0] != trade:
                    _track(levels, e)
        if out is not None:
            out.extend(ordered)
        i = j
    return events if out is None else out


def _late_prints_back(events: list[Event]) -> list[Event]:
    """``events`` with each print that arrived after an event of a later exchange stamp moved
    back behind the events of its own stamp (``events`` itself when none did).  Book changes stay
    in arrival order: each is a difference against the one before."""
    trade = ev.TRADE
    newest = -1
    late: list[int] = []
    for i, e in enumerate(events):
        if e[1] >= newest:
            newest = e[1]
        elif e[0] == trade:
            late.append(i)
    if not late:
        return events
    waiting = sorted((events[i] for i in late), key=lambda e: e[1])
    moved = set(late)
    out: list[Event] = []
    k, newest = 0, -1
    for i, e in enumerate(events):
        if i not in moved:
            newest = max(newest, e[1])
            while k < len(waiting) and waiting[k][1] < newest:
                out.append(waiting[k])
                k += 1
            out.append(e)
    out.extend(waiting[k:])
    return out


def _track(levels: dict[int, dict[int, int]], e: Event) -> None:
    """Follow the level of each price as the tape shows it (see :func:`_trades_first`)."""
    if e.kind == ev.DEPTH:
        if e.qty:
            levels[e.side][e.price] = e.qty
        else:
            levels[e.side].pop(e.price, None)
    elif e.kind == ev.CLEAR:
        for side in (1, -1) if e.side == 0 else (e.side,):
            levels[side].clear()


def _takes_all(level: int | None, sizes: list[int]) -> int:
    """Of the ``sizes`` that the changes at one price report in one exchange stamp (``level``
    before them), the position from which a change takes every print still waiting (see
    :func:`_trades_first`)."""
    start = len(sizes) - 1
    while start and sizes[start - 1] == sizes[-1]:
        start -= 1
    if start and sizes[-1] > sizes[start - 1]:
        for k in range(start - 1, -1, -1):
            before = sizes[k - 1] if k else level
            if before is not None and sizes[k] < before:
                return k
    return start


def _place_prints(run: list[Event], levels: dict[int, dict[int, int]]) -> list[Event]:
    """One exchange stamp in the order of :func:`_trades_first` (``run`` itself when nothing
    moves); follows the levels through it."""
    pending: dict[tuple[int, int], list[Event]] = {}
    for e in run:
        if e.kind == ev.TRADE:
            pending.setdefault((-e.side, e.price), []).append(e)
    sizes: dict[tuple[int, int], list[int]] = {}  # what the changes at a price with prints show
    for e in run:
        if e.kind == ev.DEPTH and (e.side, e.price) in pending:
            sizes.setdefault((e.side, e.price), []).append(e.qty)
    takes_all = {k: _takes_all(levels[k[0]].get(k[1]), shown) for k, shown in sizes.items()}
    seen = dict.fromkeys(sizes, 0)  # changes passed at each such price
    ordered = [t for key, prints in pending.items() if key not in sizes for t in prints]
    for e in run:
        if e.kind == ev.TRADE:
            continue
        key = (e.side, e.price)
        if e.kind == ev.DEPTH and key in sizes:
            prints = pending[key]
            level = levels[e.side].get(e.price)
            take = len(prints)
            if level is not None and seen[key] < takes_all[key]:
                take = 0
                while take < len(prints) and level - prints[take].qty >= e.qty:
                    level -= prints[take].qty
                    take += 1
            ordered.extend(prints[:take])
            del prints[:take]
            seen[key] += 1
        ordered.append(e)
        _track(levels, e)
    return run if ordered == run else ordered


def load_jsonl(path: str | Path, asset: HftAsset, *, instrument: str | None = None) -> list[Event]:
    """Events from recorder JSONL(.gz) file(s) (see :mod:`vietquant.runtime.recorder`); only the
    market-data files (of ``instrument``, when given) of a recorder directory are read."""
    from vietquant.runtime.replay import read_jsonl

    stream = read_jsonl(
        path, kinds=_TAPE_KINDS, instruments=None if instrument is None else [instrument]
    )
    return events_from_runtime(stream, asset, instrument=instrument)


def load_lake(
    lake: Lake,
    instrument: str,
    asset: HftAsset,
    *,
    start: Any = None,
    end: Any = None,
) -> list[Event]:
    """Book, quote and trade events of one instrument from a VietQuant lake."""
    stream = lake.events(
        instruments=[instrument],
        kinds=["book", "book_delta", "quote", "trade"],
        start=start,
        end=end,
    )
    return events_from_runtime(stream, asset, instrument=instrument)


def funding_from_runtime(
    events: Iterable[Any],
    convention: str | FundingConvention,
    *,
    instrument: str | None = None,
) -> FundingSchedule:
    """Funding settlements from the ``FundingEvent`` s of a runtime stream (others are ignored);
    see :meth:`~vietquant.hft.fees.FundingSchedule.from_events` for settled versus predicted
    rates and ``convention`` (``"hyperliquid"``, ``"binance-usdm"``) for the pricing basis."""
    return FundingSchedule.from_events(events, convention, instrument=instrument)


def load_jsonl_with_funding(
    path: str | Path,
    asset: HftAsset,
    convention: str | FundingConvention,
    *,
    instrument: str | None = None,
) -> tuple[list[Event], FundingSchedule]:
    """The tape and the funding schedule of one recorder JSONL(.gz) file or directory."""
    from vietquant.runtime.replay import read_jsonl

    stream = list(
        read_jsonl(
            path,
            kinds=(*_TAPE_KINDS, "funding"),
            instruments=None if instrument is None else [instrument],
        )
    )
    return (
        events_from_runtime(stream, asset, instrument=instrument),
        funding_from_runtime(stream, convention, instrument=instrument),
    )


def load_lake_with_funding(
    lake: Lake,
    instrument: str,
    asset: HftAsset,
    convention: str | FundingConvention,
    *,
    start: Any = None,
    end: Any = None,
) -> tuple[list[Event], FundingSchedule]:
    """The tape (book, quote, trade) and the funding schedule of one instrument from a lake."""
    stream = list(
        lake.events(
            instruments=[instrument],
            kinds=["book", "book_delta", "quote", "trade", "funding"],
            start=start,
            end=end,
        )
    )
    return (
        events_from_runtime(stream, asset, instrument=instrument),
        funding_from_runtime(stream, convention, instrument=instrument),
    )


def runtime_from_events(
    events: Iterable[Event], asset: HftAsset, instrument: str, *, sequence: bool = False
) -> list[Any]:
    """Runtime events (``BookDelta`` for depth, ``TradeTick`` for trades) of a market-by-price
    tape, ordered by ``ts_init`` (the local clock).  Events seen by one clock only are skipped.
    The result converts back with :func:`events_from_runtime` to the same depth and trades."""
    from vietquant.core.domain import Side
    from vietquant.runtime import events as rt

    out: list[Any] = []
    for n, e in enumerate(events):
        if e.exch_ts < 0 or e.local_ts < 0:
            continue
        if e.kind in (ev.DEPTH, ev.SNAPSHOT):
            out.append(
                rt.BookDelta(
                    ts_event=e.exch_ts,
                    ts_init=e.local_ts,
                    instrument=instrument,
                    side=Side.BUY if e.side > 0 else Side.SELL,
                    price=asset.price(e.price),
                    size=asset.quantity(e.qty),
                    sequence=n if sequence else 0,
                )
            )
        elif e.kind == ev.TRADE:
            out.append(
                rt.TradeTick(
                    ts_event=e.exch_ts,
                    ts_init=e.local_ts,
                    instrument=instrument,
                    price=asset.price(e.price),
                    size=asset.quantity(e.qty),
                    aggressor=Side.BUY if e.side > 0 else Side.SELL,
                    trade_id=str(n),
                )
            )
    out.sort(key=lambda r: r.ts_init)
    return out


def _side(text: str) -> int:
    try:
        return _SIDE_WORDS[text.strip().lower()]
    except KeyError:
        raise ValueError(f"unknown side {text!r}") from None


def load_csv(path: str | Path, asset: HftAsset) -> list[Event]:
    """Read ``kind,exch_ts,local_ts,side,price,qty,order_id`` rows.

    ``kind`` is one of depth, snapshot, clear, trade, add, cancel, modify, fill; ``side`` is
    buy/bid/1 or sell/ask/-1 (for ``trade`` the aggressor, for ``fill`` the resting side);
    ``price`` and ``qty`` are decimals converted to ticks/lots (off-grid values raise); a
    timestamp of ``-1`` or blank marks an event seen by only one clock.  ``order_id`` may be blank.
    """
    out: list[Event] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {"kind", "exch_ts", "local_ts"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"CSV is missing columns {sorted(missing)}")
        for number, row in enumerate(reader, 2):
            try:
                kind = ev.KIND_BY_NAME[row["kind"].strip().lower()]
                x = int(row["exch_ts"] or -1)
                loc = int(row["local_ts"] or -1)
                side = _side(row.get("side") or "0")
                price = asset.to_ticks(row["price"]) if row.get("price") else 0
                qty = asset.to_lots(row["qty"]) if row.get("qty") else 0
                oid = int(row.get("order_id") or 0)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from None
            out.append(Event(kind, x, loc, side, price, qty, oid))
    return out


def save_csv(events: Iterable[Event], path: str | Path, asset: HftAsset) -> None:
    """Write events in the :func:`load_csv` format."""
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(_CSV_FIELDS)
        for e in events:
            writer.writerow(
                [
                    ev.KIND_NAMES[e.kind],
                    e.exch_ts,
                    e.local_ts,
                    e.side,
                    asset.price(e.price),
                    asset.quantity(e.qty),
                    e.order_id,
                ]
            )


# ---- synthetic data ---------------------------------------------------------------------


def synthetic_events(
    *,
    asset: HftAsset | None = None,
    seed: int = 0,
    duration_s: float = 60.0,
    initial_price: Decimal | str = "100.00",
    depth: int = 10,
    snapshot_interval_ms: int = 10,
    feed_latency_ns: int = 1_000_000,
    feed_jitter_ns: int = 0,
    params: FlowParams | None = None,
) -> tuple[HftAsset, list[Event]]:
    """Seeded L2 tape from the Hawkes order-flow simulator :mod:`vietquant.market.flow`.

    Returns ``(asset, events)``.  The book is sampled every ``snapshot_interval_ms`` ms and
    converted to depth differences, trades keep their own timestamps.  Same arguments, same tape.
    """
    from vietquant.core.domain import Instrument
    from vietquant.market.flow import FlowParams, simulate_market

    asset = asset or HftAsset()
    flow = params or FlowParams(initial_price=Decimal(str(initial_price)))
    inst = Instrument(asset.symbol, tick_size=asset.tick_size, lot_size=asset.lot_size)
    sim = simulate_market(
        inst,
        flow,
        duration_s=duration_s,
        seed=seed,
        snapshot_interval_ms=snapshot_interval_ms,
        depth=depth,
    )
    events = events_from_snapshots(
        sim.snapshots,
        sim.trades,
        asset,
        feed_latency_ns=feed_latency_ns,
        feed_jitter_ns=feed_jitter_ns,
        seed=seed + 1,
    )
    return asset, events


L3Op = tuple[str, int, int, int, int]  # (op, order_id, side, price_ticks, lots)


def synthetic_l3_ops(
    seed: int,
    n_ops: int,
    *,
    center: int = 1000,
    spread_levels: int = 6,
    max_qty: int = 8,
    cancel_prob: float = 0.25,
    market_prob: float = 0.12,
    first_id: int = 1,
) -> list[L3Op]:
    """A seeded order-flow script for a market-by-order book.

    Operations are ``("limit", id, side, price, lots)``, ``("market", id, side, 0, lots)`` and
    ``("cancel", id, 0, 0, 0)``.  Limit prices are drawn around a *fixed* ``center`` (bids at
    ``center - 1 - k``, asks at ``center + 1 + k``, ``0 <= k < spread_levels``), so the flow never
    depends on the state of the book and two replays of one script differ only by what you inject.
    """
    rng = random.Random(seed)
    ops: list[L3Op] = []
    live: list[int] = []
    next_id = first_id
    for _ in range(n_ops):
        r = rng.random()
        if r < cancel_prob and live:
            victim = live.pop(rng.randrange(len(live)))
            ops.append(("cancel", victim, 0, 0, 0))
        elif r < cancel_prob + market_prob:
            ops.append(("market", next_id, rng.choice((1, -1)), 0, rng.randint(1, max_qty)))
            next_id += 1
        else:
            side = rng.choice((1, -1))
            k = rng.randrange(spread_levels)
            price = center - 1 - k if side > 0 else center + 1 + k
            ops.append(("limit", next_id, side, price, rng.randint(1, max_qty)))
            live.append(next_id)
            next_id += 1
    return ops


def l3_events_from_ops(
    ops: Sequence[L3Op],
    asset: HftAsset,
    *,
    step_ns: int = 1_000_000,
    start_ns: int = 1_000_000_000,
    feed_latency_ns: int = 0,
) -> list[Event]:
    """Replay an op script through :class:`vietquant.market.book.OrderBook` and emit the
    market-by-order feed it would publish: ``ADD`` for what rests, ``FILL`` (resting side) per
    maker execution, ``CANCEL`` for successful cancels.  Operation ``i`` happens at
    ``start_ns + (i + 1) * step_ns``."""
    from vietquant.core.domain import Instrument
    from vietquant.market.book import OrderBook

    book = OrderBook(Instrument(asset.symbol, tick_size=asset.tick_size, lot_size=asset.lot_size))
    sides: dict[int, int] = {}
    out: list[Event] = []
    for i, (op, oid, side, price, lots) in enumerate(ops):
        ts = start_ns + (i + 1) * step_ns
        loc = ts + feed_latency_ns
        if op == "cancel":
            if book.cancel_ticks(oid):
                out.append(Event(ev.CANCEL, ts, loc, sides.get(oid, 0), 0, 0, oid))
            continue
        outcome = book.submit_ticks(oid, side > 0, None if op == "market" else price, lots)
        for fill in outcome.fills:
            out.append(Event(ev.FILL, ts, loc, -side, fill.price, fill.lots, fill.maker_id))
        resting = outcome.status.name in ("ACCEPTED", "PARTIALLY_FILLED")
        if resting:
            sides[oid] = side
            out.append(Event(ev.ADD, ts, loc, side, price, lots - outcome.filled, oid))
    return out
