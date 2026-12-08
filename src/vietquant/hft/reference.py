"""Reference feeds: books of other instruments or venues the strategy watches but does not trade.

A cross-venue strategy quotes on one venue and reads another (for example it makes markets on
Hyperliquid and takes its fair value from Binance, which moves first).  ``HftBacktest(refs=...)``
replays such feeds on the *local* clock next to the traded tape: the strategy sees
``bt.ref(name)`` (a :class:`~vietquant.hft.depth.Depth`) change at each event's ``local_ts``, and
nothing about a reference feed reaches the matching engine.

* :class:`RefFeed` is one reference: its grid (:class:`~vietquant.hft.asset.HftAsset`) and its
  :class:`~vietquant.hft.events.Event` tape.
* :func:`ref_from_runtime` / :func:`load_ref_jsonl` build the tape from runtime events or recorder
  files.  By default only best bid/offer quotes are kept, and only those that change a price
  (``prices_only``): a fair value needs the prices, and a busy venue sends far more size-only
  updates (on a 40-minute Binance BTCUSDT recording, 2 056 544 quotes and 39 015 price changes).
* :func:`clip` trims a tape to a time window, e.g. to the span of the traded tape.
* :func:`synthetic_lead_lag` builds a seeded pair of tapes in which the reference leads the traded
  venue by a known lag and informed takers sweep stale quotes on the traded venue: a test bed with
  a planted answer, not a market model.

The clocks of two venues are compared as they are stamped.  ``with_feed_latency`` in
:mod:`vietquant.hft.events` re-stamps a tape's local clock from its exchange clock; that assumes the
two venues' exchange clocks agree, which the recording cannot check.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple

from vietquant.hft import events as ev
from vietquant.hft.asset import HftAsset
from vietquant.hft.events import Event

_KINDS = {"quote", "trade", "book", "book_delta"}


class RefFeed(NamedTuple):
    """One reference feed: the instrument's grid and its event tape (local clock is used)."""

    asset: HftAsset
    events: list[Event]


def ref_from_runtime(
    events: Iterable[Any],
    asset: HftAsset,
    *,
    instrument: str | None = None,
    kinds: Sequence[str] = ("quote",),
    prices_only: bool = True,
) -> list[Event]:
    """A reference tape from runtime events (``QuoteTick``, ``TradeTick``, ``BookSnapshot``,
    ``BookDelta``).

    ``kinds`` keeps those runtime kinds (``quote``, ``trade``, ``book``, ``book_delta``);
    ``prices_only`` drops a quote whose bid and ask prices equal the previous quote's.  The rest
    is :func:`vietquant.hft.data.events_from_runtime`.
    """
    from vietquant.hft.data import events_from_runtime

    wanted = set(kinds)
    unknown = wanted - _KINDS
    if unknown:
        raise ValueError(f"unknown kinds {sorted(unknown)}; choose from {sorted(_KINDS)}")

    def keep() -> Iterable[Any]:
        last: tuple[Any, Any] | None = None
        for e in events:
            if instrument is not None and getattr(e, "instrument", instrument) != instrument:
                continue
            kind = getattr(e, "kind", "")
            if kind not in wanted:
                continue
            if kind == "quote" and prices_only:
                key = (e.bid, e.ask)
                if key == last:
                    continue
                last = key
            yield e

    return events_from_runtime(keep(), asset, instrument=instrument)


def load_ref_jsonl(
    path: str | Path,
    asset: HftAsset,
    *,
    instrument: str,
    kinds: Sequence[str] = ("quote",),
    prices_only: bool = True,
) -> list[Event]:
    """A reference tape from recorder JSONL(.gz).

    ``path`` is one file or a recorder directory; in a directory only the files of ``kinds`` for
    ``instrument`` are read (the recorder names them ``<kind>__<VENUE>_<SYMBOL>.jsonl[.gz]``), so
    a large ``book_delta`` file is not parsed when only quotes are wanted.
    """
    from vietquant.runtime.replay import merge_events, read_jsonl

    target = Path(path)
    if target.is_dir():
        tag = instrument.replace(":", "_")
        files = sorted(
            f
            for kind in kinds
            for pattern in (f"{kind}__{tag}.jsonl", f"{kind}__{tag}.jsonl.gz")
            for f in target.rglob(pattern)
        )
        if not files:
            raise ValueError(f"no {'/'.join(kinds)} files for {instrument} under {target}")
        stream: Iterable[Any] = merge_events(*files)
    else:
        stream = read_jsonl(target)
    return ref_from_runtime(
        stream, asset, instrument=instrument, kinds=kinds, prices_only=prices_only
    )


def clip(
    events: Iterable[Event], start_ns: int, end_ns: int, *, clock: str = "local"
) -> list[Event]:
    """The events stamped in ``[start_ns, end_ns]`` on ``clock`` (``local`` or ``exch``)."""
    if clock not in ("local", "exch"):
        raise ValueError("clock must be 'local' or 'exch'")
    idx = 2 if clock == "local" else 1
    return [e for e in events if start_ns <= e[idx] <= end_ns]


def synthetic_lead_lag(
    *,
    seed: int = 1,
    duration_s: float = 600.0,
    lag_ms: float = 200.0,
    price: float = 50_000.0,
    vol_bps_per_s: float = 1.0,
    step_ms: float = 10.0,
    ref_tick: str = "0.1",
    tick: str = "1",
    lot: str = "0.001",
    levels: int = 5,
    level_lots: int = 2_000,
    noise_rate: float = 2.0,
    noise_lots: int = 200,
    informed_bps: float = 0.5,
    informed_lots: int = 1_000,
    ref_feed_ms: float = 2.0,
    feed_ms: float = 2.0,
) -> tuple[HftAsset, list[Event], RefFeed]:
    """A seeded traded tape plus a reference feed that leads it by ``lag_ms``.

    A latent price follows a geometric random walk (``vol_bps_per_s`` per square-root second,
    sampled every ``step_ms``).  The reference quotes it with a one-tick spread at once; the
    traded venue's book is a ladder of ``levels`` x ``level_lots`` around the latent price of
    ``lag_ms`` earlier.  Noise takers hit the traded touch at ``noise_rate`` per second; whenever
    the latent price is more than ``informed_bps`` beyond the traded touch, an informed taker
    sweeps up to that price, so a quote left at the stale price is filled just before the book
    catches up.  ``lag_ms = 0`` gives the same book with no lead.  Feeds arrive ``ref_feed_ms`` /
    ``feed_ms`` after the exchange stamp.  Returns ``(asset, events, RefFeed)``.
    """
    from vietquant.hft.data import _Shadow

    if duration_s <= 0 or step_ms <= 0 or lag_ms < 0:
        raise ValueError("duration_s and step_ms must be positive and lag_ms not negative")
    rng = random.Random(seed)
    asset = HftAsset(symbol="SYN-TRADED", tick_size=Decimal(tick), lot_size=Decimal(lot))
    ref_asset = HftAsset(symbol="SYN-REF", tick_size=Decimal(ref_tick), lot_size=Decimal(lot))
    step = int(step_ms * 1_000_000)
    lag_steps = round(lag_ms / step_ms)
    n = int(duration_s * 1000 / step_ms)
    t0 = 1_700_000_000_000_000_000
    sigma = vol_bps_per_s * 1e-4 * math.sqrt(step_ms / 1000)
    path = [math.log(price)]
    for _ in range(n + lag_steps):
        path.append(path[-1] + sigma * rng.gauss(0.0, 1.0))
    rt, tt = float(ref_asset.tick_size), float(asset.tick_size)
    rfeed, feed = int(ref_feed_ms * 1_000_000), int(feed_ms * 1_000_000)
    ref_shadow, shadow = _Shadow(), _Shadow()
    ref_out: list[Event] = []
    out: list[Event] = []
    p_noise = noise_rate * step_ms / 1000
    last_ref: tuple[int, int] | None = None
    last_book: int | None = None
    for k in range(n):
        x = t0 + k * step
        now = math.exp(path[k + lag_steps])  # latent price at x (the path starts lag earlier)
        stale = math.exp(path[k])  # what the traded venue still shows
        rb = math.floor(now / rt)
        if last_ref != (rb, rb + 1):
            last_ref = (rb, rb + 1)
            ref_out.extend(ref_shadow.diff(1, {rb: level_lots}, x, x + rfeed))
            ref_out.extend(ref_shadow.diff(-1, {rb + 1: level_lots}, x, x + rfeed))
        bid = math.floor(stale / tt)
        ask = bid + 1
        if rng.random() < p_noise:
            side = 1 if rng.random() < 0.5 else -1
            out.append(ev.trade_event(x, x + feed, side, ask if side > 0 else bid, noise_lots))
        edge = now * informed_bps * 1e-4
        if now - edge > ask * tt:
            out.append(ev.trade_event(x, x + feed, 1, math.floor((now - edge) / tt), informed_lots))
        elif now + edge < bid * tt:
            out.append(ev.trade_event(x, x + feed, -1, math.ceil((now + edge) / tt), informed_lots))
        if last_book != bid:
            last_book = bid
            out.extend(shadow.diff(1, {bid - i: level_lots for i in range(levels)}, x, x + feed))
            out.extend(shadow.diff(-1, {ask + i: level_lots for i in range(levels)}, x, x + feed))
    return asset, out, RefFeed(ref_asset, ref_out)


__all__ = [
    "RefFeed",
    "clip",
    "load_ref_jsonl",
    "ref_from_runtime",
    "synthetic_lead_lag",
]
