"""What a node run returns: :class:`NodeResult` and the :class:`_Tally` behind its summary."""

from __future__ import annotations

from collections import deque
from collections.abc import (
    MutableSequence,
)
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from vietquant.backtest.margin import MarginEvent
from vietquant.runtime.events import (
    AccountEvent,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
)

_ZERO = Decimal(0)


class _Tally:
    """Running counts behind :meth:`NodeResult.summary`, exact however few events are kept.

    An order's terminal event is its last one (the OMS accepts nothing after it), so only the
    orders still open need their state remembered."""

    __slots__ = ("errors", "fees", "fills", "finished", "open", "orders", "warnings")

    def __init__(self) -> None:
        self.orders = 0
        self.open: dict[str, OrderState] = {}
        self.finished: dict[str, int] = {}
        self.fills = 0
        self.fees = _ZERO
        self.warnings = 0
        self.errors = 0

    def order(self, event: OrderEvent) -> None:
        cid = event.client_order_id
        if self.open.pop(cid, None) is None:
            self.orders += 1
        if event.state.is_terminal:
            key = event.state.value
            self.finished[key] = self.finished.get(key, 0) + 1
        else:
            self.open[cid] = event.state

    def fill(self, event: FillEvent) -> None:
        self.fills += 1
        self.fees += event.fee

    def log(self, event: LogEvent) -> None:
        if event.level == "warning":
            self.warnings += 1
        elif event.level == "error":
            self.errors += 1

    def states(self) -> dict[str, int]:
        out = dict(self.finished)
        for state in self.open.values():
            out[state.value] = out.get(state.value, 0) + 1
        return dict(sorted(out.items()))


@dataclass(slots=True)
class NodeResult:
    """What a run leaves behind; ``summary()`` is JSON-ready.

    ``orders``, ``fills`` and ``logs`` hold every event of the run, or with ``retain`` only the
    last ``retain`` of each (a long paper or live session); ``summary()`` counts every event
    either way.  Record events with :meth:`record_order`, :meth:`record_fill` and
    :meth:`record_log`, which keep the counts."""

    mode: str
    events: int
    orders: MutableSequence[OrderEvent] = field(default_factory=list)
    fills: MutableSequence[FillEvent] = field(default_factory=list)
    logs: MutableSequence[LogEvent] = field(default_factory=list)
    equity_curve: list[tuple[int, Decimal]] = field(default_factory=list)
    account: AccountEvent | None = None
    positions: list[PositionEvent] = field(default_factory=list)
    killed: bool = False
    kill_reason: str = ""
    kill_code: str = ""
    financing_net: Decimal | None = None
    ledger: list[Any] = field(default_factory=list)
    margin_events: list[MarginEvent] = field(default_factory=list)
    retain: int | None = None
    feed_lag: dict[str, dict[str, Any]] = field(default_factory=dict)
    zero_volume: dict[str, Any] = field(default_factory=dict)
    conflated: dict[str, int] = field(default_factory=dict)
    _tally: _Tally = field(default_factory=_Tally, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        tally = self._tally
        for event in self.orders:
            tally.order(event)
        for fill in self.fills:
            tally.fill(fill)
        for log in self.logs:
            tally.log(log)
        if self.retain is not None:
            if isinstance(self.retain, bool) or not isinstance(self.retain, int) or self.retain < 1:
                raise ValueError("retain must be a positive integer or None")
            self.orders = deque(self.orders, maxlen=self.retain)
            self.fills = deque(self.fills, maxlen=self.retain)
            self.logs = deque(self.logs, maxlen=self.retain)

    def record_order(self, event: OrderEvent) -> None:
        self._tally.order(event)
        self.orders.append(event)

    def record_fill(self, event: FillEvent) -> None:
        self._tally.fill(event)
        self.fills.append(event)

    def record_log(self, event: LogEvent) -> None:
        self._tally.log(event)
        self.logs.append(event)

    def summary(self) -> dict[str, Any]:
        tally = self._tally
        out: dict[str, Any] = {
            "mode": self.mode,
            "events": self.events,
            "orders": tally.orders,
            "order_states": tally.states(),
            "fills": tally.fills,
            "fees": str(tally.fees),
            "cash": None if self.account is None else str(self.account.cash),
            "equity": None if self.account is None else str(self.account.equity),
            "positions": {p.instrument: str(p.quantity) for p in self.positions},
            "warnings": tally.warnings,
            "errors": tally.errors,
            "killed": self.killed,
            "kill_reason": self.kill_reason,
        }
        if self.financing_net is not None:
            out["financing_net"] = str(self.financing_net)
            out["margin_events"] = len(self.margin_events)
        if self.feed_lag:
            out["feed_lag"] = self.feed_lag
        if self.zero_volume:
            out["zero_volume"] = self.zero_volume
        if self.conflated:
            out["conflated"] = dict(sorted(self.conflated.items()))
        return out


__all__ = ["NodeResult"]
