"""Poll series on a schedule and ingest each fetch: near-real-time history by capture.

Latest-only sources (``vn_sbv`` pages, the ``vcb`` quote feed) keep no history; polling them
into the point-in-time store records every first-seen value with its instant.  :func:`watch`
runs that loop.  It persists nothing except through the store, so a stopped or killed run loses
nothing and a restart simply resumes.

Schedule.  Each series is fetched no more often than ``max(every, provider.min_interval_s)``
(``every`` defaults to 300 s when neither is given).  After a success the next fetch is due one
interval later plus seeded jitter in ``[0, jitter * interval]``, never earlier than the
interval.  After a provider error the delay grows ``interval * 2**failures``, capped at
``max_backoff`` (but never below the interval), and resets on the next success.

Everything time-related is injected: ``clock`` (monotonic seconds), ``sleep``, ``now`` (the
wall instant handed to the store as ``fetched_at``) and ``rng`` (seeded ``random.Random``), so
tests run the loop deterministically with a fake clock.  ``stop`` (a ``threading.Event``) ends
the loop; ``KeyboardInterrupt`` does too, gracefully, with a summary.  ``once=True`` fetches
every series exactly once with no sleeping and no retry, for cron.
"""

from __future__ import annotations

import random
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from vietquant.adapters.base import AdapterError
from vietquant.macro.model import MacroError, split_series_id
from vietquant.macro.providers._common import utcnow
from vietquant.macro.store import IngestReport, MacroStore

__all__ = [
    "DEFAULT_EVERY",
    "SeriesStats",
    "WatchEvent",
    "WatchSummary",
    "parse_duration",
    "watch",
]

#: Seconds between fetches when neither ``every`` nor the provider names an interval.
DEFAULT_EVERY = 300.0
DEFAULT_MAX_BACKOFF = 3600.0

_DURATION = re.compile(r"^(\d+(?:\.\d+)?)([smh])$")


def parse_duration(text: str) -> float:
    """Seconds in ``"30s"``, ``"5m"`` or ``"1h"`` (a positive number and one unit)."""
    match = _DURATION.match(text.strip())
    if match is None or float(match.group(1)) <= 0:
        raise ValueError(f"cannot parse duration {text!r}; use e.g. 30s, 5m, 1h")
    return float(match.group(1)) * {"s": 1, "m": 60, "h": 3600}[match.group(2)]


@dataclass(slots=True)
class SeriesStats:
    """Running totals of one series."""

    fetches: int = 0
    errors: int = 0
    new_periods: int = 0
    revisions: int = 0
    unchanged: int = 0
    captured: int = 0
    last_error: str = ""


@dataclass(frozen=True, slots=True)
class WatchEvent:
    """One thing that happened: ``kind`` is ``"fetch"`` or ``"error"``.

    ``report`` is set for a fetch; ``error`` and ``failures`` (consecutive) for an error.
    ``next_in`` is the planned delay in seconds before this series is polled again (``None``
    when it will not be polled again).  ``at`` is the wall instant.
    """

    kind: str
    series_id: str
    at: datetime
    report: IngestReport | None = None
    error: str = ""
    failures: int = 0
    next_in: float | None = None


@dataclass(frozen=True, slots=True)
class WatchSummary:
    stats: dict[str, SeriesStats] = field(default_factory=dict)
    #: ``"done"`` (iterations or once), ``"stopped"`` (stop event) or ``"interrupted"``.
    ended: str = "done"

    @property
    def fetches(self) -> int:
        return sum(s.fetches for s in self.stats.values())

    @property
    def errors(self) -> int:
        return sum(s.errors for s in self.stats.values())


def _default_provider(name: str) -> Any:
    from vietquant.macro.provider import get_macro_provider

    return get_macro_provider(name)


def watch(
    store: MacroStore,
    series_ids: Sequence[str],
    *,
    every: float | None = None,
    iterations: int | None = None,
    once: bool = False,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], object] | None = None,
    now: Callable[[], datetime] = utcnow,
    on_event: Callable[[WatchEvent], object] | None = None,
    stop: threading.Event | None = None,
    jitter: float = 0.1,
    seed: int | None = None,
    rng: random.Random | None = None,
    max_backoff: float = DEFAULT_MAX_BACKOFF,
    make_provider: Callable[[str], Any] = _default_provider,
) -> WatchSummary:
    """Poll ``series_ids`` (``"provider:code"``) into ``store``; see the module docstring.

    ``iterations`` bounds the fetch attempts *per series* (``None``: until stopped);
    ``once`` means one attempt each, no sleep, no retry.  Unknown providers or malformed ids
    raise before anything is fetched.  Returns per-series totals.
    """
    if not series_ids:
        raise ValueError("watch needs at least one series id")
    if every is not None and not every > 0:
        raise ValueError("every must be positive")
    if iterations is not None and iterations < 1:
        raise ValueError("iterations must be at least 1")
    if jitter < 0 or max_backoff <= 0:
        raise ValueError("jitter must be >= 0 and max_backoff positive")
    limit = 1 if once else iterations
    random_source = rng if rng is not None else random.Random(seed)
    wait = sleep if sleep is not None else (stop.wait if stop is not None else time.sleep)

    providers: dict[str, Any] = {}
    plan: dict[str, tuple[str, str, float]] = {}  # series -> provider, code, interval
    for sid in dict.fromkeys(series_ids):
        name, code = split_series_id(sid)
        if name not in providers:
            providers[name] = make_provider(name)
        floor = float(getattr(providers[name], "min_interval_s", 0.0) or 0.0)
        plan[sid] = (name, code, max(every if every is not None else 0.0, floor) or DEFAULT_EVERY)

    stats = {sid: SeriesStats() for sid in plan}
    attempts = dict.fromkeys(plan, 0)
    failures = dict.fromkeys(plan, 0)
    start = clock()
    due = dict.fromkeys(plan, start)
    ended = "done"

    def emit(event: WatchEvent) -> None:
        if on_event is not None:
            on_event(event)

    def delay(sid: str) -> float:
        interval = plan[sid][2]
        if failures[sid]:
            base = min(max_backoff, interval * 2 ** min(failures[sid], 32))
            base = max(base, interval)
        else:
            base = interval
        return base + random_source.uniform(0.0, jitter * base)

    try:
        while True:
            if stop is not None and stop.is_set():
                ended = "stopped"
                break
            pending = [s for s in plan if limit is None or attempts[s] < limit]
            if not pending:
                break
            ready = [s for s in pending if due[s] <= clock()]
            if not ready:
                pause = max(min(due[s] for s in pending) - clock(), 0.0)
                wait(pause)
                continue
            for sid in ready:
                if stop is not None and stop.is_set():
                    break
                name, code, _ = plan[sid]
                provider = providers[name]
                attempts[sid] += 1
                final = limit is not None and attempts[sid] >= limit
                try:
                    result = provider.fetch(code)
                    report = store.ingest(
                        result,
                        lag=getattr(type(provider), "publication_lag", None),
                        fetched_at=now(),
                    )
                except (AdapterError, MacroError) as exc:
                    failures[sid] += 1
                    stats[sid].errors += 1
                    stats[sid].last_error = str(exc)
                    pause = delay(sid)
                    due[sid] = clock() + pause
                    emit(
                        WatchEvent(
                            "error",
                            sid,
                            now(),
                            error=str(exc),
                            failures=failures[sid],
                            next_in=None if final else pause,
                        )
                    )
                    continue
                failures[sid] = 0
                s = stats[sid]
                s.fetches += 1
                s.new_periods += report.new_periods
                s.revisions += report.revisions
                s.unchanged += report.unchanged
                s.captured += report.by_pit.get("captured", 0)
                pause = delay(sid)
                due[sid] = clock() + pause
                emit(
                    WatchEvent("fetch", sid, now(), report=report, next_in=None if final else pause)
                )
            if stop is not None and stop.is_set():
                ended = "stopped"
                break
    except KeyboardInterrupt:
        ended = "interrupted"
    return WatchSummary(stats, ended)
