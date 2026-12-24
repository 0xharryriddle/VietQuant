"""Reconciliation: compare what a venue says with what the OMS and the ledger believe.

A broker's open orders and positions are the truth; the runtime's order book and ledger are a
reconstruction from the events it heard.  They drift apart when a report is lost (a websocket
gap, a restart), when somebody trades by hand, or when a bug books the wrong quantity.  This
module is the sans-IO core of the check: it takes the local view and the venue's snapshot and
returns the mismatches.  It does no network, no asyncio and reads no clock (the caller passes
the time); :class:`~vietquant.runtime.node.TradingNode` fetches the snapshots from the brokers
every ``interval_s`` and after a reconnect, and :class:`~vietquant.runtime.kernel.Runtime` applies
the policy.

Mismatch kinds (:class:`Kind`) and the default policy (``log``, ``adopt`` the venue's state, or
arm the ``kill`` switch):

=================  ===========================================================  =========
kind               meaning                                                      default
=================  ===========================================================  =========
``unknown_order``  an order is open at the venue that the OMS never created     ``adopt``
``missing_order``  the OMS has an open order the venue does not report          ``adopt``
``order_state``    the venue shows open an order the OMS considers finished     ``kill``
``position_drift`` venue and ledger quantity differ by more than the tolerance  ``kill``
``position_limit`` a venue position is larger than the risk limit               ``kill``
=================  ===========================================================  =========

A snapshot is taken while orders and fills are in flight, so one disagreement is not yet a
fault: a mismatch must be seen on ``confirmations`` consecutive checks (default 2, the node
re-checks after ``recheck_s``) before it is reported.  A ``position_limit`` breach is never
delayed.  An order the OMS sent less than ``missing_grace_s`` ago may simply not have reached
the venue's list yet and is not "missing".
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from typing import Any

from vietquant import diagnostics as diag
from vietquant.runtime.events import OrderEvent, PositionEvent

_ZERO = Decimal(0)
_NS = 1_000_000_000
_CHECK = diag.probe(__name__, "check")


class Kind(StrEnum):
    UNKNOWN_ORDER = "unknown_order"
    MISSING_ORDER = "missing_order"
    ORDER_STATE = "order_state"
    POSITION_DRIFT = "position_drift"
    POSITION_LIMIT = "position_limit"


ACTIONS = ("log", "adopt", "kill")
ALLOWED_ACTIONS: dict[Kind, tuple[str, ...]] = {
    Kind.UNKNOWN_ORDER: ("log", "adopt", "kill"),
    Kind.MISSING_ORDER: ("log", "adopt", "kill"),
    Kind.ORDER_STATE: ("log", "kill"),
    Kind.POSITION_DRIFT: ("log", "adopt", "kill"),
    Kind.POSITION_LIMIT: ("log", "kill"),
}
DEFAULT_POLICY: dict[Kind, str] = {
    Kind.UNKNOWN_ORDER: "adopt",
    Kind.MISSING_ORDER: "adopt",
    Kind.ORDER_STATE: "kill",
    Kind.POSITION_DRIFT: "kill",
    Kind.POSITION_LIMIT: "kill",
}


def _number(value: Any, path: str, *, minimum: float = 0.0, strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{path} must be a number")
    if value < minimum or (strict and value == minimum):
        raise ValueError(f"{path} must be {'>' if strict else '>='} {minimum:g}")
    return float(value)


def _tolerance(value: Any, path: str) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(f"{path} must be a decimal string or integer, not {value!r}")
    try:
        out = Decimal(value)
    except Exception:
        raise ValueError(f"{path} must be numeric, got {value!r}") from None
    if not out.is_finite() or out < 0:
        raise ValueError(f"{path} must be nonnegative and finite")
    return out


@dataclass(frozen=True, slots=True)
class ReconcileConfig:
    """``reconcile`` section of a node config.

    ``interval_s``: seconds between periodic checks (``0`` turns the periodic check off);
    ``on_reconnect``: also check when a feed reconnects; ``position_tolerance`` and
    ``tolerance_by_instrument``: the quantity difference that is still agreement (default
    exact); ``missing_grace_s``: age before an unreported local order counts as missing;
    ``confirmations`` consecutive sightings before a mismatch is reported and ``recheck_s``
    between them when the first sighting is not yet a mismatch; ``timeout_s``: how long the
    node waits for one broker's snapshot; ``policy``: ``{kind: "log" | "adopt" | "kill"}``.
    """

    enabled: bool = True
    interval_s: float = 30.0
    on_reconnect: bool = True
    position_tolerance: Decimal = _ZERO
    tolerance_by_instrument: Mapping[str, Decimal] = field(default_factory=dict)
    missing_grace_s: float = 5.0
    confirmations: int = 2
    recheck_s: float = 1.0
    timeout_s: float = 10.0
    policy: Mapping[Kind, str] = field(default_factory=lambda: dict(DEFAULT_POLICY))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ReconcileConfig:
        data = dict(data or {})
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"reconcile: unknown keys {unknown}; allowed: {sorted(known)}")
        for key in ("enabled", "on_reconnect"):
            if key in data and not isinstance(data[key], bool):
                raise ValueError(f"reconcile.{key} must be true or false")
        if "interval_s" in data:
            data["interval_s"] = _number(data["interval_s"], "reconcile.interval_s")
        for key in ("missing_grace_s", "recheck_s"):
            if key in data:
                data[key] = _number(data[key], f"reconcile.{key}")
        if "timeout_s" in data:
            data["timeout_s"] = _number(data["timeout_s"], "reconcile.timeout_s", strict=True)
        if "confirmations" in data:
            value = data["confirmations"]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("reconcile.confirmations must be a positive integer")
        if "position_tolerance" in data:
            data["position_tolerance"] = _tolerance(
                data["position_tolerance"], "reconcile.position_tolerance"
            )
        per = data.get("tolerance_by_instrument")
        if per is not None:
            if not isinstance(per, Mapping):
                raise ValueError("reconcile.tolerance_by_instrument must be an object")
            data["tolerance_by_instrument"] = {
                str(k): _tolerance(v, f"reconcile.tolerance_by_instrument.{k}")
                for k, v in per.items()
            }
        policy = dict(DEFAULT_POLICY)
        given = data.get("policy")
        if given is not None:
            if not isinstance(given, Mapping):
                raise ValueError("reconcile.policy must be an object of kind -> action")
            for name, action in given.items():
                try:
                    kind = Kind(name)
                except ValueError:
                    raise ValueError(
                        f"reconcile.policy: unknown kind {name!r}; choose from "
                        f"{[k.value for k in Kind]}"
                    ) from None
                if action not in ALLOWED_ACTIONS[kind]:
                    raise ValueError(
                        f"reconcile.policy.{name}: {action!r} is not allowed; choose from "
                        f"{list(ALLOWED_ACTIONS[kind])}"
                    )
                policy[kind] = action
        data["policy"] = policy
        return cls(**data)


@dataclass(frozen=True, slots=True)
class LocalOrder:
    """One order as the OMS knows it."""

    client_order_id: str
    instrument: str
    venue_order_id: str
    open: bool
    state: str
    ts_ns: int  # last update (creation until the first report)


@dataclass(frozen=True, slots=True)
class LocalView:
    """The OMS and ledger side of a comparison: the open orders, a lookup for any order by
    client order id (finished ones included) and the ledger quantities."""

    open_orders: Sequence[LocalOrder]
    find: Callable[[str], LocalOrder | None]
    positions: Mapping[str, Decimal]


@dataclass(frozen=True, slots=True)
class Mismatch:
    kind: Kind
    venue: str
    instrument: str
    detail: str
    action: str
    client_order_id: str = ""
    venue_order_id: str = ""
    local: Decimal | None = None
    remote: Decimal | None = None
    price_hint: Decimal | None = None  # the venue's average price of a drifted position

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.venue, self.kind.value, self.client_order_id or self.instrument)


@dataclass(frozen=True, slots=True)
class Outcome:
    """Result of one check: ``mismatches`` are confirmed, ``pending`` were seen for the first
    (or not yet enough) times, ``checked_*`` tell what the snapshot covered. ``unresolved``
    lists sends for which a missing open order is not evidence of cancellation; ``held`` lists
    instruments on hold (an execution the runtime could not book, or a refusal the venue
    contradicted) that this snapshot did not release.  ``failed`` says why the broker's
    snapshot could not be read (empty when it was): nothing was compared, so such an outcome is
    never clean."""

    mismatches: tuple[Mismatch, ...] = ()
    pending: tuple[Mismatch, ...] = ()
    checked_orders: bool = False
    checked_positions: bool = False
    unresolved: tuple[str, ...] = ()
    held: tuple[str, ...] = ()
    failed: str = ""

    @property
    def clean(self) -> bool:
        return not (self.failed or self.mismatches or self.pending or self.unresolved or self.held)


class Reconciler:
    """Stateful comparison: confirmation counts and the periodic schedule."""

    def __init__(
        self,
        config: ReconcileConfig,
        *,
        limit_of: Callable[[str], Decimal | None] = lambda _instrument: None,
    ) -> None:
        self.config = config
        self._limit_of = limit_of
        self._seen: dict[tuple[str, str, str], int] = {}
        self._next_ns: int | None = None
        self._requested = False
        self._pass_pending = False
        self.checks = 0

    # -- schedule ---------------------------------------------------------------------

    def _after(self, now_ns: int, seconds: float) -> int | None:
        return now_ns + int(seconds * _NS) if seconds > 0 else None

    def start(self, now_ns: int) -> None:
        """Begin the periodic schedule at ``now_ns``."""
        self._next_ns = self._after(now_ns, self.config.interval_s)

    def request(self) -> None:
        """Ask for a check at the next :meth:`due` (after a reconnect)."""
        self._requested = True

    def due(self, now_ns: int) -> bool:
        """Whether a pass is wanted: one was requested, or the interval or a recheck is up."""
        return self._requested or (self._next_ns is not None and now_ns >= self._next_ns)

    def begin(self) -> None:
        """A pass over every venue starts."""
        self._requested = False
        self._pass_pending = False

    def finish(self, now_ns: int) -> None:
        """The pass is over: schedule the next one, soon when a mismatch awaits confirmation."""
        cfg = self.config
        if self._pass_pending:
            self._next_ns = self._after(now_ns, cfg.recheck_s) or now_ns
        else:
            self._next_ns = self._after(now_ns, cfg.interval_s)

    # -- comparison -------------------------------------------------------------------

    def check(
        self,
        venue: str,
        now_ns: int,
        local: LocalView,
        orders: Sequence[OrderEvent] | None,
        positions: Sequence[PositionEvent] | None,
    ) -> Outcome:
        """Compare one venue's snapshot with ``local`` (already limited to that venue's
        instruments).  ``orders`` / ``positions`` are ``None`` when the broker cannot report
        them: that half is not checked."""
        with _CHECK:
            found: list[Mismatch] = []
            if orders is not None:
                found += self._orders(venue, now_ns, local, orders)
            if positions is not None:
                found += self._positions(venue, local, positions)
            self.checks += 1
            outcome = self._confirm(venue, found, orders is not None, positions is not None)
            self._pass_pending = self._pass_pending or bool(outcome.pending)
            return outcome

    def _confirm(
        self, venue: str, found: list[Mismatch], checked_orders: bool, checked_positions: bool
    ) -> Outcome:
        need = self.config.confirmations
        previous = self._seen
        current: dict[tuple[str, str, str], int] = {
            key: n for key, n in previous.items() if key[0] != venue
        }
        confirmed: list[Mismatch] = []
        pending: list[Mismatch] = []
        for mismatch in found:
            key = mismatch.key
            seen = previous.get(key, 0) + 1
            current[key] = seen
            if seen >= need or mismatch.kind is Kind.POSITION_LIMIT:
                confirmed.append(mismatch)
                diag.count(__name__, f"mismatch:{mismatch.kind.value}")
            else:
                pending.append(mismatch)
        self._seen = current
        return Outcome(tuple(confirmed), tuple(pending), checked_orders, checked_positions)

    def _orders(
        self, venue: str, now_ns: int, local: LocalView, reports: Sequence[OrderEvent]
    ) -> list[Mismatch]:
        out: list[Mismatch] = []
        policy = self.config.policy
        by_venue_id = {o.venue_order_id: o for o in local.open_orders if o.venue_order_id}
        matched: set[str] = set()
        for report in reports:
            if report.state.is_terminal:
                continue
            mine = local.find(report.client_order_id) if report.client_order_id else None
            if mine is None and report.venue_order_id:
                mine = by_venue_id.get(report.venue_order_id)
            where = report.client_order_id or report.venue_order_id
            if mine is None:
                out.append(
                    Mismatch(
                        Kind.UNKNOWN_ORDER,
                        venue,
                        report.instrument,
                        f"{venue} reports open order {where} on {report.instrument} "
                        f"({report.side.value} {report.quantity} @ {report.price}) that the OMS "
                        "never created",
                        policy[Kind.UNKNOWN_ORDER],
                        report.client_order_id,
                        report.venue_order_id,
                    )
                )
            elif not mine.open:
                out.append(
                    Mismatch(
                        Kind.ORDER_STATE,
                        venue,
                        report.instrument,
                        f"{venue} shows order {mine.client_order_id} open, the OMS has it "
                        f"{mine.state}",
                        policy[Kind.ORDER_STATE],
                        mine.client_order_id,
                        report.venue_order_id,
                    )
                )
            else:
                matched.add(mine.client_order_id)
        grace = int(self.config.missing_grace_s * _NS)
        for mine in local.open_orders:
            if mine.client_order_id in matched or now_ns - mine.ts_ns < grace:
                continue
            out.append(
                Mismatch(
                    Kind.MISSING_ORDER,
                    venue,
                    mine.instrument,
                    f"the OMS has order {mine.client_order_id} on {mine.instrument} "
                    f"{mine.state} but {venue} does not list it",
                    policy[Kind.MISSING_ORDER],
                    mine.client_order_id,
                    mine.venue_order_id,
                )
            )
        return out

    def _positions(
        self, venue: str, local: LocalView, reports: Sequence[PositionEvent]
    ) -> list[Mismatch]:
        out: list[Mismatch] = []
        cfg = self.config
        remote: dict[str, PositionEvent] = {p.instrument: p for p in reports}
        for instrument in sorted(remote.keys() | local.positions.keys()):
            report = remote.get(instrument)
            there = _ZERO if report is None else report.quantity
            here = local.positions.get(instrument, _ZERO)
            tolerance = cfg.tolerance_by_instrument.get(instrument, cfg.position_tolerance)
            if abs(there - here) > tolerance:
                out.append(
                    Mismatch(
                        Kind.POSITION_DRIFT,
                        venue,
                        instrument,
                        f"{instrument}: {venue} position {there}, ledger position {here} "
                        f"(tolerance {tolerance})",
                        cfg.policy[Kind.POSITION_DRIFT],
                        local=here,
                        remote=there,
                        price_hint=None if report is None else report.average_price,
                    )
                )
            limit = self._limit_of(instrument)
            if limit is not None and abs(there) > limit:
                out.append(
                    Mismatch(
                        Kind.POSITION_LIMIT,
                        venue,
                        instrument,
                        f"{instrument}: {venue} position {there} exceeds the limit {limit}",
                        cfg.policy[Kind.POSITION_LIMIT],
                        local=here,
                        remote=there,
                    )
                )
        return out


def selftest() -> list[str]:
    """Offline check of the core against known cases; returns the problems (empty: healthy)."""
    problems: list[str] = []
    reconciler = Reconciler(
        ReconcileConfig.from_dict({"confirmations": 1}), limit_of=lambda _instrument: Decimal(5)
    )
    mine = LocalOrder("VQ-1", "X:A", "V1", True, "accepted", 0)
    view = LocalView((mine,), {"VQ-1": mine}.get, {"X:A": Decimal(1)})
    position = PositionEvent(
        ts_event=0,
        ts_init=0,
        instrument="X:A",
        quantity=Decimal(7),
        average_price=Decimal(10),
        settled=Decimal(7),
    )
    outcome = reconciler.check("V", 60 * _NS, view, [], [position])
    kinds = sorted(m.kind.value for m in outcome.mismatches)
    if kinds != ["missing_order", "position_drift", "position_limit"]:
        problems.append(f"expected missing_order, position_drift, position_limit; got {kinds}")
    agreeing = LocalView((), {}.get, {"X:A": Decimal(7)})
    flagged = reconciler.check("V", 61 * _NS, agreeing, [], [position]).mismatches
    if [m.kind.value for m in flagged] != ["position_limit"]:
        problems.append("a position over the limit that the ledger agrees with was not flagged")
    return problems


__all__ = [
    "ACTIONS",
    "ALLOWED_ACTIONS",
    "DEFAULT_POLICY",
    "Kind",
    "LocalOrder",
    "LocalView",
    "Mismatch",
    "Outcome",
    "ReconcileConfig",
    "Reconciler",
    "selftest",
]
