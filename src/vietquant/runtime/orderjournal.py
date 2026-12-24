"""Durable order journal of a broker venue: what left the process and what came back.

A :class:`~vietquant.runtime.venues.BrokerVenue` with a journal writes a ``submit`` record,
flushed and ``fsync``-ed, *before* it hands an order to the broker (write-ahead), then the
outcome of the send: ``sent``, or ``unresolved`` when the broker's answer was lost.  The runtime
appends every order report and fill the OMS applied to such an order
(:meth:`~vietquant.runtime.recovery.RuntimeRecovery.attach_journal`).  A ``SUBMITTED`` report
carrying the venue's order id (DNSE and SSI emit one from the placement reply, before the venue
streams anything about the order) changes no OMS state, so the venue writes that id itself when
it takes the report from the broker's event stream, before the runtime sees it, in a ``sent``
record with a ``venue_order_id`` field; a reader that does not know the field still reads the
record.  A broker that matches reports only by venue order id (DNSE) needs it to recognise the
order after a restart (:class:`~vietquant.adapters.base.RestoredOrder`).  If the process dies
after the order was posted and before its reply was handled, the journal holds the order as
unresolved without a venue order id: the next run queries it read-only and reconciles
positions, but such a broker cannot name its reports; check the broker's orders and trades.
After a crash or a restart the journal tells which orders a previous run may have left at the
venue:

* an order whose send never finished, or whose outcome stayed unknown, is *unresolved*.  The next
  run restores it as ``SUBMITTED``, never sends it again, asks the broker about it (read-only),
  requests a reconciliation snapshot and refuses new orders that could add exposure on its
  instrument until the broker confirms or refuses it;
* an order the venue acknowledged that did not finish is *open*.  The next run tracks it again,
  so its late fills are booked, and reconciliation closes it if the venue no longer lists it;
* a finished order (a tombstone) keeps its state, filled quantity and trade ids, so a late fill
  is booked once and a replayed execution is recognised.

The file holds JSON lines, each with a strictly increasing ``seq``.  :meth:`OrderJournal.load`
reads the records back without writing (a node does this when it is built, to restore its OMS).
:meth:`OrderJournal.start` (the venue calls it when it starts, before it connects) takes an
exclusive lock on ``<journal>.lock`` (POSIX ``flock``; a second process, or a second node with the
same journal, is refused), checks that the file did not change since it was read and rewrites it
as a checkpoint: a header and one ``state`` record per order still worth keeping (every
unresolved and open order and the newest ``keep_finished`` finished ones).  The same checkpoint
is written every ``checkpoint_every`` records and when the journal is closed, so the file stays
bounded.  A torn last line (the process died while writing it) is dropped: the write-ahead
record of an order is complete before the order is sent.  Any other record that cannot be read,
or that lacks a client order id the journal can trust, stops the load with
:class:`JournalError`.  Then, with the node stopped, :func:`repair_journal` moves those records to
``<journal>.quarantine.jsonl`` and keeps the rest; check the broker's orders and trades for what
the quarantined records were.

An unresolved order that the broker never confirms stays unresolved across restarts.  After
checking the broker's order and trade records, the operator closes it with
:func:`resolve_journal_order` while the node is stopped.

*Holds.*  An execution report the runtime could not book (no trade id), or a venue report that
contradicts a definite refusal, puts the instrument on hold: the venue sends only reduce-only
orders on it.  The hold is journaled, so it survives a restart; it ends when two consecutive
broker position snapshots list the instrument and agree with the ledger (see
:meth:`~vietquant.runtime.recovery.RuntimeRecovery.reconcile`), or when the operator releases
it with :func:`resolve_journal_hold` while the node is stopped.  A snapshot that does not list
the instrument proves nothing.

*Client order ids are never reused.*  When a finished order is trimmed from the journal its id
is retired: ids of the OMS form ``<prefix>-<counter>`` as ranges of counters per prefix (a long
session keeps a few ranges, not every id), any other id as itself.  :meth:`OrderJournal.submit`
refuses a retired id, and the runtime moves its OMS counter past the highest counter of its own
prefix that the journal knows (:attr:`OrderJournal.id_marks`).
"""

from __future__ import annotations

import bisect
import json
import os
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import IO, Any

from vietquant.adapters.base import OrderRequest, is_reduce_only
from vietquant.core.domain import Side
from vietquant.runtime.events import Event, FillEvent, OrderEvent, OrderState

try:
    import fcntl
except ImportError:  # pragma: no cover - not POSIX: no lock
    fcntl = None  # type: ignore[assignment]

VERSION = 1
_ZERO = Decimal(0)
_S = OrderState
# An id the OMS makes: ``<prefix>-<counter>`` with at least eight digits.
_COUNTED = re.compile(r"^(.+)-(\d{8,})$")

#: Statuses of a journaled order.
SENDING = "sending"  # write-ahead record only: the send may or may not have left
UNRESOLVED = "unresolved"  # the broker's answer was lost
OPEN = "open"  # the broker took it or reported it
DONE = "done"  # finished: kept as a tombstone
STATUSES = (SENDING, UNRESOLVED, OPEN, DONE)
#: States an operator may close an unresolved or open order with.
RESOLVE_STATES = (_S.REJECTED, _S.CANCELED, _S.EXPIRED)


class JournalError(Exception):
    """The order journal cannot be used: another process holds it, a write failed, or a record
    cannot be trusted (see :func:`repair_journal`)."""


class _Bad(ValueError):
    """A record the journal cannot trust."""


@dataclass(frozen=True, slots=True)
class JournalHold:
    """An instrument on which only reduce-only orders may go: an execution the runtime could not
    book, or a venue report that contradicts a refusal."""

    instrument: str
    reason: str
    client_order_id: str = ""
    ts: int = 0


@dataclass(slots=True)
class JournalOrder:
    """One order as the journal knows it."""

    client_order_id: str
    instrument: str
    side: Side
    quantity: Decimal
    order_type: str
    price: Decimal | None
    time_in_force: str
    reduce_only: bool
    ts: int  # clock time of the write-ahead record
    status: str = SENDING
    state: OrderState = OrderState.SUBMITTED
    accepted: bool = False  # left SUBMITTED before its current state (as the OMS counts it)
    filled: Decimal = _ZERO
    notional: Decimal = _ZERO
    trade_ids: set[str] = field(default_factory=set)
    venue_order_id: str = ""
    reason: str = ""

    @property
    def unresolved(self) -> bool:
        """Whether the venue may or may not have the order (no evidence either way)."""
        return self.status == SENDING or self.status == UNRESOLVED

    def request(self) -> OrderRequest:
        """The request as it was sent (for read-only status queries; never resent)."""
        return OrderRequest(
            client_order_id=self.client_order_id,
            instrument=self.instrument,
            side=self.side,
            quantity=self.quantity,
            order_type=self.order_type,
            price=self.price,
            time_in_force=self.time_in_force,
            tags={"reduce_only": "1"} if self.reduce_only else {},
        )

    def _fields(self) -> dict[str, Any]:
        return {
            "cid": self.client_order_id,
            "instrument": self.instrument,
            "side": self.side.value,
            "quantity": str(self.quantity),
            "order_type": self.order_type,
            "price": None if self.price is None else str(self.price),
            "tif": self.time_in_force,
            "reduce_only": self.reduce_only,
            "ts": self.ts,
        }

    def _state(self) -> dict[str, Any]:
        return {
            **self._fields(),
            "status": self.status,
            "state": self.state.value,
            "accepted": self.accepted,
            "filled": str(self.filled),
            "notional": str(self.notional),
            "trade_ids": sorted(self.trade_ids),
            "venue_order_id": self.venue_order_id,
            "reason": self.reason,
        }


def journal_path(
    state_file: str | Path, provider: str, venues: Collection[str] | None = None
) -> Path:
    """The order journal of ``provider``'s broker venue: next to the node's kill-switch state
    file, so it has the same per-node scope.  ``venues`` (the venue codes the broker serves)
    tells apart two brokers of the same provider in one node."""
    state = Path(state_file)
    name = provider if not venues else f"{provider}.{'+'.join(sorted(venues))}"
    name = re.sub(r"[^A-Za-z0-9.+_-]", "_", name) or "broker"
    return state.with_name(f"{state.stem}.orders.{name}.jsonl")


class OrderJournal:
    """Append-only, ``fsync``-ed order journal with checkpoints; see the module docstring.
    Use :meth:`load` and later :meth:`start`, or :meth:`open`; the constructor alone neither
    locks nor reads the file."""

    def __init__(
        self,
        path: str | Path,
        *,
        keep_finished: int = 1000,
        checkpoint_every: int = 10_000,
    ) -> None:
        for name, value in (
            ("keep_finished", keep_finished),
            ("checkpoint_every", checkpoint_every),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.path = Path(path)
        self.keep_finished = keep_finished
        self.checkpoint_every = checkpoint_every
        self._orders: dict[str, JournalOrder] = {}
        self._finished: dict[str, None] = {}  # finished client ids, oldest first
        self._holds: dict[str, JournalHold] = {}  # by instrument
        # retired OMS ids: prefix -> sorted, disjoint, inclusive ranges of counters
        self._ranges: dict[str, list[tuple[int, int]]] = {}
        self._retired: set[str] = set()  # retired ids of any other form
        self._seq = 0
        self._since = 0  # records since the last checkpoint
        self._file: IO[str] | None = None
        self._lock: IO[str] | None = None
        self._loading = False
        self._text: str | None = None  # the file as :meth:`load` read it
        #: The first write that failed; from then on :meth:`submit` refuses.
        self.failed = ""
        #: Torn last lines dropped when the journal was opened.
        self.dropped = 0
        #: Told about a failed write (the runtime logs it).
        self.on_error: Callable[[str], None] | None = None

    # -- open / close -----------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path, **options: Any) -> OrderJournal:
        """Read the journal at ``path`` back without locking or writing it (a missing file is
        an empty journal).  Raises :class:`JournalError` if a record cannot be trusted.  Call
        :meth:`start` before the first write."""
        journal = cls(path, **options)
        journal._text = journal._read()
        journal._load(journal._text)
        return journal

    @classmethod
    def open(cls, path: str | Path, **options: Any) -> OrderJournal:
        """:meth:`load` and :meth:`start` the journal at ``path``."""
        journal = cls.load(path, **options)
        journal.start()
        return journal

    def start(self) -> None:
        """Lock the journal for this process, check that the file is still what :meth:`load`
        read and write a checkpoint; from now on records are appended.  Raises
        :class:`JournalError` if another process holds it or the file changed meanwhile."""
        if self._file is not None:
            return
        self._acquire()
        try:
            if self._read() != self._text:
                raise JournalError(
                    f"order journal {self.path} changed after it was read: another process "
                    "may use it; stop it and start again"
                )
            self._checkpoint()
        except BaseException:
            self._release()
            raise

    def close(self) -> None:
        """Write a final checkpoint and release the lock (idempotent)."""
        if self._file is not None:
            try:
                self._checkpoint()
            except OSError as exc:
                self._fail(exc)
            finally:
                if self._file is not None:
                    self._file.close()
                    self._file = None
        self._release()

    @property
    def closed(self) -> bool:
        return self._file is None

    def _acquire(self) -> None:
        if self._lock is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path.with_name(self.path.name + ".lock"), "a", encoding="utf-8")
        if fcntl is not None:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                handle.close()
                raise JournalError(
                    f"order journal {self.path} is in use by another process: one node per "
                    "journal (give each node its own name or kill-switch state file)"
                ) from None
        self._lock = handle

    def _release(self) -> None:
        if self._lock is not None:
            self._lock.close()  # closing the descriptor releases the flock
            self._lock = None

    def _read(self) -> str:
        try:
            return self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    # -- queries ----------------------------------------------------------------------

    def orders(self) -> list[JournalOrder]:
        """Every order the journal keeps: unresolved, open and the newest finished ones."""
        return list(self._orders.values())

    def unresolved(self) -> list[JournalOrder]:
        """Orders the venue may or may not have."""
        return [o for o in self._orders.values() if o.unresolved]

    def get(self, client_order_id: str) -> JournalOrder | None:
        return self._orders.get(client_order_id)

    def holds(self) -> dict[str, JournalHold]:
        """The instruments on hold, with why."""
        return dict(self._holds)

    @property
    def id_marks(self) -> dict[str, int]:
        """Per prefix of OMS-form ids (``<prefix>-<counter>``), the highest counter this journal
        knows, kept or retired."""
        marks = {prefix: ranges[-1][1] for prefix, ranges in self._ranges.items()}
        for cid in self._orders:
            counted = _COUNTED.match(cid)
            if counted is not None:
                prefix, counter = counted.group(1), int(counted.group(2))
                marks[prefix] = max(marks.get(prefix, counter), counter)
        return marks

    def is_retired(self, client_order_id: str) -> bool:
        """Whether ``client_order_id`` was sent and then trimmed from the journal."""
        counted = _COUNTED.match(client_order_id)
        if counted is None:
            return client_order_id in self._retired
        ranges = self._ranges.get(counted.group(1))
        return ranges is not None and _covers(ranges, int(counted.group(2)))

    def __contains__(self, client_order_id: object) -> bool:
        return client_order_id in self._orders

    def __len__(self) -> int:
        return len(self._orders)

    # -- writes -----------------------------------------------------------------------

    def submit(self, request: OrderRequest, ts: int) -> None:
        """Write-ahead: make ``request`` durable before it is sent.  Raises
        :class:`JournalError` when that is not possible; the caller must then not send it."""
        cid = request.client_order_id
        if self.failed:
            raise JournalError(f"order journal {self.path} failed earlier ({self.failed})")
        if self._file is None:
            raise JournalError(f"order journal {self.path} is closed")
        if not cid:
            raise JournalError("an order without a client order id cannot be journaled")
        if cid in self._orders or self.is_retired(cid):
            raise JournalError(
                f"client order id {cid!r} was sent before (order journal): it is never sent twice"
            )
        record = {
            "kind": "submit",
            "cid": cid,
            "instrument": request.instrument,
            "side": request.side.value,
            "quantity": str(request.quantity),
            "order_type": request.order_type,
            "price": None if request.price is None else str(request.price),
            "tif": request.time_in_force,
            "reduce_only": is_reduce_only(request),
            "ts": ts,
        }
        try:
            entry = _entry(cid, record)
        except (_Bad, ValueError, InvalidOperation) as exc:
            raise JournalError(f"order {cid} cannot be journaled: {exc}") from None
        try:
            self._append(record)
        except OSError as exc:
            self._fail(exc)
            raise JournalError(f"order journal {self.path} write failed: {self.failed}") from None
        self._orders[cid] = entry
        try:
            self._maybe_checkpoint()
        except OSError as exc:  # the submit record is durable: the send may go ahead
            self._fail(exc)

    def sent(self, client_order_id: str, venue_order_id: str = "") -> None:
        """The broker took the send, or confirmed an unresolved one.  ``venue_order_id`` is the
        venue's id of the order when a report names it before the OMS records it (a placement
        reply); it is written for an order that is not finished and does not have it yet."""
        entry = self._orders.get(client_order_id)
        if entry is None:
            return
        named = (
            bool(venue_order_id) and venue_order_id != entry.venue_order_id and entry.status != DONE
        )
        if not (entry.unresolved or named):
            return
        record: dict[str, Any] = {"kind": "sent", "cid": client_order_id}
        if named:
            record["venue_order_id"] = venue_order_id
        self._record(record)

    def lost(self, client_order_id: str, reason: str) -> None:
        """The send may or may not have reached the venue (its answer was lost)."""
        entry = self._orders.get(client_order_id)
        if entry is not None and entry.status == SENDING:
            self._record({"kind": "unresolved", "cid": client_order_id, "reason": reason})

    def record(self, event: Event) -> None:
        """Bus handler: journal an order report or fill the OMS applied to a journaled order."""
        cid = getattr(event, "client_order_id", "")
        entry = self._orders.get(cid)
        if entry is None:
            return
        if type(event) is FillEvent:
            if not event.trade_id or event.trade_id in entry.trade_ids:
                return
            self._record(
                {
                    "kind": "fill",
                    "cid": cid,
                    "trade_id": event.trade_id,
                    "quantity": str(event.quantity),
                    "price": str(event.price),
                }
            )
        elif type(event) is OrderEvent:
            state = event.state
            if state is _S.SUBMITTED or (
                state is entry.state
                and (not event.venue_order_id or event.venue_order_id == entry.venue_order_id)
            ):
                return
            self._record(
                {
                    "kind": "order",
                    "cid": cid,
                    "state": state.value,
                    "venue_order_id": event.venue_order_id,
                    "reason": event.reason,
                }
            )

    def quarantine(self, fill: FillEvent, reason: str) -> None:
        """Keep an execution report the runtime did not book (no trade id) for the audit."""
        if self._file is None:
            return
        self._record(
            {
                "kind": "quarantine",
                "cid": fill.client_order_id,
                "instrument": fill.instrument,
                "side": fill.side.value,
                "quantity": str(fill.quantity),
                "price": str(fill.price),
                "ts": fill.ts_event,
                "reason": reason,
            }
        )

    def hold(self, instrument: str, reason: str, client_order_id: str, ts: int) -> None:
        """Put ``instrument`` on hold (see the module docstring)."""
        self._record(
            {
                "kind": "hold",
                "instrument": instrument,
                "reason": reason,
                "cid": client_order_id,
                "ts": ts,
            }
        )

    def release(self, instrument: str, reason: str) -> None:
        """End the hold of ``instrument`` (a broker snapshot confirmed the ledger)."""
        if instrument in self._holds:
            self._record({"kind": "release", "instrument": instrument, "reason": reason})

    def resolve_hold(self, instrument: str, note: str) -> JournalHold:
        """Operator decision after checking the broker's positions and trades: release the hold
        of ``instrument``.  Use :func:`resolve_journal_hold` while the node is stopped."""
        held = self._holds.get(instrument)
        if held is None:
            raise JournalError(f"{instrument!r} is not on hold here")
        if not note.strip():
            raise JournalError("say what the broker's records show (note)")
        self._write_now(
            {"kind": "release", "instrument": instrument, "reason": f"operator: {note.strip()}"}
        )
        return held

    def resolve(self, client_order_id: str, state: OrderState, note: str) -> JournalOrder:
        """Operator decision for an unresolved or open order after checking the broker's
        records: close it as ``rejected`` (it never reached the venue), ``canceled`` or
        ``expired``.  Use :func:`resolve_journal_order` while the node is stopped."""
        entry = self._orders.get(client_order_id)
        if entry is None or entry.status == DONE:
            raise JournalError(f"{client_order_id!r} is not an unresolved or open order here")
        if state not in RESOLVE_STATES:
            raise JournalError(
                f"resolve as one of {[s.value for s in RESOLVE_STATES]}, not {state.value!r}"
            )
        if not note.strip():
            raise JournalError("say what the broker's records show (note)")
        self._write_now(
            {
                "kind": "resolve",
                "cid": client_order_id,
                "state": state.value,
                "reason": f"operator: {note.strip()}",
            }
        )
        return entry

    def _write_now(self, record: dict[str, Any]) -> None:
        """Append and apply an operator record; a failed write raises."""
        try:
            self._append(record)
        except OSError as exc:
            raise JournalError(f"order journal {self.path} write failed: {exc}") from None
        self._apply(record)

    def _record(self, record: dict[str, Any]) -> None:
        """Apply and append a record about an order already sent: a failed write is reported,
        never raised (memory stays right for this run; :meth:`submit` refuses from now on).
        Before :meth:`start` only memory changes; the first checkpoint writes it."""
        self._apply(record)
        if self._file is None:
            return
        try:
            self._append(record)
            self._maybe_checkpoint()
        except (OSError, JournalError) as exc:
            self._fail(exc)

    def _append(self, record: Mapping[str, Any]) -> None:
        """Write one record durably (flush and ``fsync``); no state change."""
        handle = self._file
        if handle is None:
            raise JournalError(f"order journal {self.path} is closed")
        handle.write(self._line(record))
        handle.flush()
        os.fsync(handle.fileno())
        self._since += 1

    def _maybe_checkpoint(self) -> None:
        if self._since >= self.checkpoint_every:
            self._checkpoint()

    def _fail(self, exc: BaseException) -> None:
        if self.failed:
            return
        self.failed = f"{type(exc).__name__}: {exc}"
        if self.on_error is not None:
            self.on_error(
                f"order journal {self.path} write failed ({self.failed}); new orders are refused"
            )

    def _checkpoint(self) -> None:
        """Atomically persist the header, retired ids, retained orders and active holds."""
        lines = [self._line({"kind": "header", "version": VERSION})]
        if self._ranges or self._retired:
            retired = {"kind": "retired", "ranges": self._ranges, "ids": sorted(self._retired)}
            lines.append(self._line(retired))
        lines += [self._line({"kind": "state", **o._state()}) for o in self._orders.values()]
        lines += [
            self._line(
                {
                    "kind": "hold",
                    "instrument": h.instrument,
                    "reason": h.reason,
                    "cid": h.client_order_id,
                    "ts": h.ts,
                }
            )
            for h in self._holds.values()
        ]
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as out:
            out.writelines(lines)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, self.path)
        _fsync_dir(self.path.parent)
        if self._file is not None:
            self._file.close()
            self._file = None
        self._file = open(self.path, "a", encoding="utf-8")
        self._since = 0

    def _line(self, record: Mapping[str, Any]) -> str:
        self._seq += 1
        return json.dumps({"seq": self._seq, **record}, separators=(",", ":")) + "\n"

    # -- reading back -----------------------------------------------------------------

    def _load(self, text: str) -> None:
        lines = text.split("\n")
        if lines.pop():  # no final newline: the last write was torn
            self.dropped = 1
        last = 0
        self._loading = True
        try:
            for number, line in enumerate(lines, 1):
                try:
                    last = self._replay(line, last)
                except (_Bad, ValueError, KeyError, TypeError, InvalidOperation) as exc:
                    raise JournalError(
                        f"{self.path}:{number}: order journal record cannot be trusted ({exc}); "
                        "stop the node and run vietquant.runtime.orderjournal.repair_journal on "
                        "it, then check the broker's orders and trades"
                    ) from None
        finally:
            self._loading = False
        self._seq = last
        self._trim()

    def _replay(self, line: str, last: int) -> int:
        record = json.loads(line)
        if not isinstance(record, dict):
            raise _Bad("not an object")
        seq = record.get("seq")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq <= last:
            raise _Bad("seq is missing or not increasing")
        self._apply(record)
        return seq

    def _apply(self, record: Mapping[str, Any]) -> None:
        """Change the in-memory state by one record; validates before it changes anything."""
        kind = record.get("kind")
        if kind == "header":
            version = record.get("version")
            if version != VERSION:
                raise _Bad(f"journal version {version!r}, this reader knows {VERSION}")
            return
        if kind == "quarantine":
            return  # audit only
        if kind == "hold":
            instrument = _text(record.get("instrument"), "instrument")
            held = JournalHold(
                instrument,
                _text(record.get("reason", ""), "reason", empty=True),
                _text(record.get("cid", ""), "cid", empty=True),
                _int(record.get("ts", 0), "ts"),
            )
            self._holds[instrument] = held
            return
        if kind == "release":
            instrument = _text(record.get("instrument"), "instrument")
            _text(record.get("reason", ""), "reason", empty=True)
            if instrument not in self._holds:
                raise _Bad(f"release of {instrument!r}, which is not on hold")
            del self._holds[instrument]
            return
        if kind == "retired":
            given, ids = record.get("ranges", {}), record.get("ids", [])
            if not isinstance(given, dict):
                raise _Bad("ranges must map prefixes to counter ranges")
            ranges = {_text(p, "prefix"): _ranges(r) for p, r in given.items()}
            if not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids):
                raise _Bad("ids must be a list of non-empty strings")
            for prefix, spans in ranges.items():
                target = self._ranges.setdefault(prefix, [])
                for low, high in spans:
                    _retire_span(target, low, high)
            self._retired.update(ids)
            return
        cid = record.get("cid")
        if not isinstance(cid, str) or not cid:
            raise _Bad("record without a client order id")
        if kind in ("submit", "state"):
            if cid in self._orders or self.is_retired(cid):
                raise _Bad(f"client order id {cid!r} appears twice")
            entry = _entry(cid, record)
            if kind == "state":
                _restore_state(entry, record)
            self._orders[cid] = entry
            if entry.status == DONE:
                self._finish(cid)
            return
        entry = self._orders.get(cid)
        if entry is None:
            raise _Bad(f"{kind!r} record for {cid!r} without its submit record")
        if kind == "sent":
            venue_id = _text(record.get("venue_order_id", ""), "venue_order_id", empty=True)
            if entry.unresolved:
                entry.status = OPEN
            entry.venue_order_id = venue_id or entry.venue_order_id
        elif kind == "unresolved":
            reason = _text(record.get("reason", ""), "reason", empty=True)
            if entry.status == SENDING:
                entry.status = UNRESOLVED
                entry.reason = reason
        elif kind == "order":
            state = _S(record["state"])
            venue_id = _text(record.get("venue_order_id", ""), "venue_order_id", empty=True)
            reason = _text(record.get("reason", ""), "reason", empty=True)
            if state is _S.SUBMITTED:
                raise _Bad("an order report cannot return to submitted")
            if entry.state is not _S.SUBMITTED and state is not entry.state:
                entry.accepted = True
            entry.state = state
            entry.venue_order_id = venue_id or entry.venue_order_id
            entry.reason = reason or entry.reason
            if state.is_terminal:
                self._finish(cid)
            elif entry.status != DONE:
                entry.status = OPEN
        elif kind == "fill":
            trade_id = _text(record.get("trade_id"), "trade_id")
            quantity = _decimal(record["quantity"], "quantity", positive=True)
            price = _decimal(record["price"], "price")
            if trade_id in entry.trade_ids:
                return
            entry.trade_ids.add(trade_id)
            entry.filled += quantity
            entry.notional += quantity * price
            if entry.unresolved:
                entry.status = OPEN  # an execution proves the venue has the order
        elif kind == "resolve":
            state = _S(record["state"])
            reason = _text(record.get("reason", ""), "reason", empty=True)
            if state not in RESOLVE_STATES:
                raise _Bad(f"cannot resolve as {state.value}")
            if entry.state is not _S.SUBMITTED:
                entry.accepted = True
            entry.state = state
            entry.reason = reason
            self._finish(cid)
        else:
            raise _Bad(f"unknown record kind {kind!r}")

    def _finish(self, cid: str) -> None:
        self._orders[cid].status = DONE
        self._finished.pop(cid, None)
        self._finished[cid] = None
        if not self._loading:
            self._trim()

    def _trim(self) -> None:
        finished = self._finished
        while len(finished) > self.keep_finished:
            old = next(iter(finished))
            del finished[old]
            self._orders.pop(old, None)
            self._retire(old)

    def _retire(self, cid: str) -> None:
        counted = _COUNTED.match(cid)
        if counted is None:
            self._retired.add(cid)
            return
        counter = int(counted.group(2))
        _retire_span(self._ranges.setdefault(counted.group(1), []), counter, counter)


def _retire_span(ranges: list[tuple[int, int]], low: int, high: int) -> None:
    """Merge the counters ``low..high`` into sorted, disjoint, inclusive ``ranges``; touching
    ranges join, so consecutive ids stay one range."""
    start = bisect.bisect_left(ranges, low, key=lambda span: span[0])
    if start and ranges[start - 1][1] >= low - 1:
        start -= 1
    end = start
    while end < len(ranges) and ranges[end][0] <= high + 1:
        end += 1
    if start < end:
        low, high = min(low, ranges[start][0]), max(high, ranges[end - 1][1])
    ranges[start:end] = [(low, high)]


def _covers(ranges: list[tuple[int, int]], counter: int) -> bool:
    index = bisect.bisect_right(ranges, counter, key=lambda span: span[0])
    return index > 0 and ranges[index - 1][1] >= counter


def _ranges(value: Any) -> list[tuple[int, int]]:
    """Counter ranges of a ``retired`` record: sorted, disjoint ``[low, high]`` pairs."""
    if not isinstance(value, list):
        raise _Bad("ranges must be a list of [low, high] pairs")
    out: list[tuple[int, int]] = []
    for pair in value:
        if not isinstance(pair, list) or len(pair) != 2:
            raise _Bad("a range is a [low, high] pair")
        low, high = _int(pair[0], "range"), _int(pair[1], "range")
        if low < 0 or high < low or (out and low <= out[-1][1]):
            raise _Bad("ranges must be nonnegative, ordered and disjoint")
        out.append((low, high))
    return out


def _entry(cid: str, record: Mapping[str, Any]) -> JournalOrder:
    price = record.get("price")
    ts = record.get("ts", 0)
    if isinstance(ts, bool) or not isinstance(ts, int):
        raise _Bad("ts must be an integer")
    reduce_only = record.get("reduce_only", False)
    if not isinstance(reduce_only, bool):
        raise _Bad("reduce_only must be true or false")
    return JournalOrder(
        client_order_id=cid,
        instrument=_text(record["instrument"], "instrument"),
        side=Side(record["side"]),
        quantity=_decimal(record["quantity"], "quantity", positive=True),
        order_type=_text(record["order_type"], "order_type"),
        price=None if price is None else _decimal(price, "price"),
        time_in_force=_text(record["tif"], "tif"),
        reduce_only=reduce_only,
        ts=ts,
    )


def _restore_state(entry: JournalOrder, record: Mapping[str, Any]) -> None:
    status = record["status"]
    if status not in STATUSES:
        raise _Bad(f"unknown status {status!r}")
    state = _S(record["state"])
    if (status == DONE) != state.is_terminal:
        raise _Bad(f"status {status} does not fit state {state.value}")
    trade_ids = record.get("trade_ids", [])
    if not isinstance(trade_ids, list) or not all(isinstance(t, str) and t for t in trade_ids):
        raise _Bad("trade_ids must be a list of non-empty strings")
    accepted = record.get("accepted", False)
    if not isinstance(accepted, bool):
        raise _Bad("accepted must be true or false")
    entry.status = status
    entry.state = state
    entry.accepted = accepted
    entry.filled = _decimal(record.get("filled", "0"), "filled")
    entry.notional = _decimal(record.get("notional", "0"), "notional")
    entry.trade_ids = set(trade_ids)
    entry.venue_order_id = _text(record.get("venue_order_id", ""), "venue_order_id", empty=True)
    entry.reason = _text(record.get("reason", ""), "reason", empty=True)


def _int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _Bad(f"{name} must be an integer")
    return value


def _text(value: Any, name: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value):
        raise _Bad(f"{name} must be a{'' if empty else ' non-empty'} string")
    return value


def _decimal(value: Any, name: str, *, positive: bool = False) -> Decimal:
    if not isinstance(value, str):
        raise _Bad(f"{name} must be a decimal string")
    out = Decimal(value)
    if not out.is_finite() or out < 0 or (positive and out == 0):
        raise _Bad(f"{name} must be {'positive' if positive else 'nonnegative'} and finite")
    return out


def _fsync_dir(folder: Path) -> None:
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:  # pragma: no cover - a platform that cannot open directories
        return
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - some file systems refuse fsync on a directory
        pass
    finally:
        os.close(fd)


# -- offline operations (the node is stopped) -------------------------------------------------


def repair_journal(path: str | Path) -> Path | None:
    """Offline repair of a journal that :meth:`OrderJournal.open` refuses: every record that
    cannot be trusted (unreadable, no client order id, no submit record before it, out of
    sequence), and a torn last line, is appended to ``<journal>.quarantine.jsonl``; the rest
    is checkpointed.  Returns the quarantine file, or ``None`` when every record was readable.
    Refuses while a node holds the journal.  Check the broker's orders and trades for what the
    quarantined records were: an order among them may still be at the venue."""
    journal = OrderJournal(path)
    journal._acquire()
    try:
        lines = journal._read().split("\n")
        tail = lines.pop()
        bad = [tail] if tail else []
        last = 0
        journal._loading = True
        for line in lines:
            try:
                last = journal._replay(line, last)
            except (_Bad, ValueError, KeyError, TypeError, InvalidOperation):
                bad.append(line)
        journal._loading = False
        journal._seq = last
        journal._trim()
        quarantine = None
        if bad:
            quarantine = journal.path.with_name(journal.path.name + ".quarantine.jsonl")
            with open(quarantine, "a", encoding="utf-8") as out:
                out.writelines(line + "\n" for line in bad)
                out.flush()
                os.fsync(out.fileno())
        journal._checkpoint()
        return quarantine
    finally:
        journal.close()


def resolve_journal_hold(path: str | Path, instrument: str, note: str) -> JournalHold:
    """Offline: release the hold of ``instrument`` in the journal at ``path`` after checking the
    broker's positions and trades (``note`` says what they show), so new exposure on it may go
    out again.  Refuses while a node holds the journal.  A hold that broker position snapshots
    can end (reconciliation on, the broker lists the instrument) needs no operator."""
    journal = OrderJournal.open(path)
    try:
        return journal.resolve_hold(instrument, note)
    finally:
        journal.close()


def resolve_journal_order(
    path: str | Path, client_order_id: str, state: str, note: str
) -> JournalOrder:
    """Offline: close an unresolved or open order of the journal at ``path`` as ``state``
    (``rejected``: it never reached the venue; ``canceled`` or ``expired``) after checking the
    broker's records; ``note`` says what they show.  Refuses while a node holds the journal.
    The next start seeds positions from the broker; a late execution of the order is still
    booked once."""
    journal = OrderJournal.open(path)
    try:
        return journal.resolve(client_order_id, OrderState(state), note)
    finally:
        journal.close()


__all__ = [
    "DONE",
    "OPEN",
    "RESOLVE_STATES",
    "SENDING",
    "STATUSES",
    "UNRESOLVED",
    "VERSION",
    "JournalError",
    "JournalHold",
    "JournalOrder",
    "OrderJournal",
    "journal_path",
    "repair_journal",
    "resolve_journal_hold",
    "resolve_journal_order",
]
