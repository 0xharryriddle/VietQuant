"""Provenance of fetched tables: where they came from, when, and whether they are complete.

:class:`~vietquant.tables.Table` is immutable and has no attribute bag, so provenance travels on a
subclass, :class:`SourcedTable`.  Adapters return it for bars and for the Vietnam reference and
flow tables; ``cite(table)`` reads it back::

    table = SsiData().bars("HOSE:SSI", "5m", start, end)
    cite(table).to_dict()   # source, endpoint, params, fetched_at, content_hash, flags

``Table.head`` / ``select`` build plain tables; use :func:`derived` to keep the citation across
a transformation you did yourself.

Two flags matter to engines:

* ``last_bar_partial`` - the last bar of intraday (or daily) bars fetched while its session was
  still open.  Its OHLCV will still change, so a backtest or signal that treats it as final looks
  ahead.  :func:`require_complete` raises :class:`PartialBarError` (or warns) for such a table.
* ``resampled_from`` - the interval the bars were aggregated from (:func:`mark_resampled`).

The session end used for daily bars is 15:00 Vietnam time: the DNSE documentation lists the
post-close put-through board T3 as 14:45-15:00, so nothing trades after 15:00.  Derivatives close
at 14:45 [unverified for the flag]; the later bound only makes the flag more conservative.
Pass ``session_close`` for another venue.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta, timezone
from typing import Any

from vietquant.tables import Table

__all__ = [
    "PIT_KINDS",
    "Citation",
    "PartialBarError",
    "SourcedTable",
    "cite",
    "content_hash",
    "derived",
    "last_bar_partial",
    "mark_resampled",
    "require_complete",
    "sourced",
    "sourced_bars",
]

#: How the instant a value became known was established (:mod:`vietquant.macro.model` defines
#: each label; fundamental records use the same ones).
PIT_KINDS = ("vintage", "release", "captured", "estimated")

ICT = timezone(timedelta(hours=7))  # Vietnam has no DST
SESSION_CLOSE = time(15, 0)  # DNSE docs: board T3 (post-close put-through) runs 14:45-15:00


class PartialBarError(ValueError):
    """The last bar was fetched before its session closed and the caller refused it."""


@dataclass(frozen=True, slots=True)
class Citation:
    """Where a table came from.  ``content_hash`` is SHA-256 over the table's values."""

    source: str
    endpoint: str
    params: Mapping[str, Any]
    fetched_at: datetime
    content_hash: str
    last_bar_partial: bool | None = None
    resampled_from: str | None = None
    notes: tuple[str, ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "endpoint": self.endpoint,
            "params": dict(self.params),
            "fetched_at": self.fetched_at.isoformat(),
            "content_hash": self.content_hash,
            "last_bar_partial": self.last_bar_partial,
            "resampled_from": self.resampled_from,
            "notes": list(self.notes),
        }


def _cell(value: object) -> object:
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float):
        return repr(value)  # exact, and distinguishes 1.0 from 1
    return value


def content_hash(table: Table) -> str:
    """SHA-256 (hex) over the column names, order and every value of ``table``.

    Independent of ``name`` and of provenance; equal tables hash equal.
    """
    digest = hashlib.sha256()
    for column in table.columns:
        digest.update(json.dumps([column, [_cell(v) for v in table[column]]]).encode())
        digest.update(b"\n")
    return digest.hexdigest()


class SourcedTable(Table):
    """A :class:`Table` that carries its :class:`Citation`.  Equal to a plain table with the
    same values."""

    __slots__ = ("citation",)

    def __init__(
        self, columns: Mapping[str, Any], *, name: str = "", citation: Citation | None = None
    ) -> None:
        super().__init__(columns, name=name)
        if citation is None:
            raise ValueError("a SourcedTable needs a citation; use sourced() or derived()")
        if citation.content_hash != content_hash(self):
            raise ValueError("citation content_hash does not match the table values")
        self.citation = citation


def sourced(
    table: Table,
    *,
    source: str,
    endpoint: str,
    params: Mapping[str, Any] | None = None,
    fetched_at: datetime | None = None,
    last_bar_partial: bool | None = None,
    resampled_from: str | None = None,
    notes: tuple[str, ...] = (),
) -> SourcedTable:
    """Attach provenance to ``table``; ``fetched_at`` defaults to now (UTC)."""
    when = datetime.now(UTC) if fetched_at is None else fetched_at
    if when.tzinfo is None:
        raise ValueError("fetched_at must be timezone-aware")
    citation = Citation(
        source=source,
        endpoint=endpoint,
        params=dict(params or {}),
        fetched_at=when.astimezone(UTC),
        content_hash=content_hash(table),
        last_bar_partial=last_bar_partial,
        resampled_from=resampled_from,
        notes=tuple(notes),
    )
    return SourcedTable(table.to_dict(), name=table.name, citation=citation)


def cite(table: Table) -> Citation:
    """The citation of a table built with :func:`sourced` (adapters do this for you)."""
    citation = getattr(table, "citation", None)
    if not isinstance(citation, Citation):
        raise ValueError("table has no provenance; it was not fetched through a VietQuant adapter")
    return citation


def derived(table: Table, parent: Table, *, step: str, **flags: Any) -> SourcedTable:
    """``table`` (computed from ``parent``) with the parent's citation, a new content hash and
    ``step`` appended to the notes.  ``flags`` override ``last_bar_partial`` / ``resampled_from``.
    """
    unknown = set(flags) - {"last_bar_partial", "resampled_from"}
    if unknown:
        raise ValueError(f"unknown provenance flags {sorted(unknown)}")
    base = cite(parent)
    citation = replace(base, content_hash=content_hash(table), notes=(*base.notes, step), **flags)
    return SourcedTable(table.to_dict(), name=table.name, citation=citation)


def mark_resampled(table: Table, parent: Table, from_interval: str) -> SourcedTable:
    """``table`` is ``parent`` aggregated from ``from_interval`` bars; keeps the parent's
    source, endpoint, fetch time and partial flag."""
    return derived(
        table,
        parent,
        step=f"resampled from {from_interval}",
        resampled_from=from_interval,
    )


def last_bar_partial(
    last_ts: datetime,
    interval_seconds: int,
    fetched_at: datetime,
    *,
    session_close: time = SESSION_CLOSE,
    tz: timezone = ICT,
) -> bool:
    """Whether a bar stamped ``last_ts`` (its close time) can still change at ``fetched_at``.

    Intraday bars (shorter than a day) are partial when ``last_ts`` is after ``fetched_at``.
    Daily and longer bars are partial until ``session_close`` of the last trading day they
    cover (a week bar covers five days).  A daily bar covers the local date of the instant just
    before its stamp, so a bar stamped at its session close (15:00) and one stamped at the next
    local midnight name the same day.
    """
    if last_ts.tzinfo is None or fetched_at.tzinfo is None:
        raise ValueError("last_ts and fetched_at must be timezone-aware")
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    if interval_seconds < 86400:
        return last_ts > fetched_at
    if interval_seconds == 86400:
        last_day = (last_ts - timedelta(microseconds=1)).astimezone(tz).date()
        return fetched_at < datetime.combine(last_day, session_close, tzinfo=tz)
    opened = (last_ts - timedelta(seconds=interval_seconds)).astimezone(tz).date()
    days = interval_seconds // 86400
    last_day = opened + timedelta(days=min(days - 1, 4) if days >= 7 else days - 1)
    ends = datetime.combine(last_day, session_close, tzinfo=tz)
    return fetched_at < ends


def require_complete(table: Table, *, policy: str = "raise") -> None:
    """Refuse (``"raise"``), warn about (``"warn"``) or ignore (``"allow"``) a table whose last
    bar was partial when fetched.  Tables without provenance, or with an unknown flag, pass."""
    if policy not in ("raise", "warn", "allow"):
        raise ValueError(f"policy must be 'raise', 'warn' or 'allow', got {policy!r}")
    citation = getattr(table, "citation", None)
    if policy == "allow" or not isinstance(citation, Citation) or not citation.last_bar_partial:
        return
    message = (
        f"the last bar from {citation.source} ({citation.endpoint}) was fetched at "
        f"{citation.fetched_at.isoformat()} before its session closed; it will still change"
    )
    if policy == "raise":
        raise PartialBarError(message)
    warnings.warn(message, stacklevel=2)


def sourced_bars(
    table: Table,
    interval_seconds: int,
    *,
    source: str,
    endpoint: str,
    params: Mapping[str, Any] | None = None,
    fetched_at: datetime | None = None,
    session_close: time = SESSION_CLOSE,
) -> SourcedTable:
    """:func:`sourced` for bars (``ts`` = bar close, oldest first) with ``last_bar_partial``
    computed from the last bar and ``fetched_at`` (an empty table is not partial)."""
    when = datetime.now(UTC) if fetched_at is None else fetched_at
    partial = len(table) > 0 and last_bar_partial(
        table["ts"][-1],  # type: ignore[arg-type]
        interval_seconds,
        when,
        session_close=session_close,
    )
    return sourced(
        table,
        source=source,
        endpoint=endpoint,
        params=params,
        fetched_at=when,
        last_bar_partial=partial,
    )
