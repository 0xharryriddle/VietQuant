"""Provider adapters: market-data feeds and broker connections behind one interface.

* :class:`DataProvider` fetches history (``bars``) and, when the provider streams, yields live
  :mod:`vietquant.runtime.events` from ``stream``.
* :class:`Broker` sends orders to a venue and reports their life cycle as ``OrderEvent`` and
  ``FillEvent`` plus account and position snapshots.

Adapters translate a provider's wire format into VietQuant events and nothing else: no
strategy logic, no hidden retries that change semantics, no silent data repair.  Credentials
come from the caller (usually environment variables named in :attr:`ProviderInfo.env`); an
adapter never reads files, writes secrets to logs or stores them in events.

Each adapter module registers a :class:`ProviderInfo` so ``vietquant providers`` can list what
exists, what it covers, whether it needs a key, and what has actually been verified.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from vietquant.core.domain import Side
from vietquant.runtime.events import AccountEvent, Event, PositionEvent

if TYPE_CHECKING:
    from vietquant.tables import Table


class AdapterError(RuntimeError):
    """A provider request failed (network, HTTP status, protocol or payload error)."""


class UnknownOutcome(AdapterError):
    """A write whose result is not known: the request may have reached the venue and the answer
    was lost (timeout, connection reset, HTTP 5xx).  The order may be live: the runtime keeps it
    and asks the broker's ``order_status`` instead of treating it as refused."""


class MissingCredentials(AdapterError):
    """A required credential is absent; the message names the environment variable."""


@dataclass(frozen=True, slots=True)
class ProviderInfo:
    """Static facts about a provider, shown by ``vietquant providers``.

    ``verified`` states honestly what was exercised against the real service and when, for
    example ``"public REST and WebSocket, 2026-11-20"``; empty means fixture-tested only.
    """

    name: str  # registry key, e.g. "binance"
    title: str
    markets: tuple[str, ...]  # market ids from vietquant.markets, e.g. ("crypto.spot",)
    data: bool
    streaming: bool
    trading: bool
    paper_trading: bool
    requires_key: bool
    free_tier: str  # one line: what the free tier gives and its limits
    terms_url: str
    docs_url: str
    env: tuple[str, ...] = ()  # environment variables holding credentials
    extras: tuple[str, ...] = ()  # pip extras needed, e.g. ("live",)
    verified: str = ""
    notes: tuple[str, ...] = ()
    # The venue itself refuses to let an order tagged reduce-only (``is_reduce_only``) grow or
    # flip a position.  A node flattens or liquidates through a broker only when this is true.
    reduce_only: bool = False
    # Conditional order types (``"STOP"``, ``"STOP_LIMIT"``, ``"MIT"``, ``"LIT"``,
    # ``"TRAILING_STOP"``, ``"TRAILING_STOP_LIMIT"``) and contingency links (``"OCO"``,
    # ``"OUO"``, ``"OTO"``) the broker keeps at the venue until they act.  The runtime refuses any
    # other conditional or linked order before it reaches the broker, and executors watch such
    # exit levels themselves.
    conditional_orders: tuple[str, ...] = ()
    # The times in force the broker takes for an order that can rest: any type but a market
    # order (empty: every one the runtime knows).  The runtime refuses any other before it
    # reaches the broker.  A market order's is not checked: Binance and Hyperliquid ignore it,
    # SSI and DNSE refuse one that is not ``"day"``.  Executors send ``"day"`` instead of
    # ``"gtc"`` where only ``"day"`` is taken, and send again what expires.
    time_in_force: tuple[str, ...] = ()
    # Venues (the ``VENUE`` of ``VENUE:SYMBOL``) on which the broker sends no market order, only
    # limits.  The runtime refuses a market order there; executors send theirs as a day limit at
    # the far end of the day's price band.
    limit_only: tuple[str, ...] = ()
    # The broker sends an order tagged post-only (``is_post_only``) as one that is cancelled
    # instead of taking liquidity.  The runtime refuses a post-only order to any other broker.
    post_only: bool = False


@runtime_checkable
class DataProvider(Protocol):
    info: ProviderInfo

    def bars(
        self, symbol: str, interval: str, start: datetime, end: datetime
    ) -> Table:  # columns symbol, ts, open, high, low, close, volume (ts = bar close, UTC)
        """Historical bars, oldest first, bar-close timestamps in ``[start, end]``."""
        ...

    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        """Live events for ``symbols``; ``channels`` among ``"trades"``, ``"quotes"``,
        ``"book"``, ``"bars"``, ``"status"``.  Raises ``AdapterError`` if unsupported."""
        ...

    async def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class OrderRequest:
    """What a strategy asks a broker to do; the OMS assigns ``client_order_id``."""

    client_order_id: str
    instrument: str  # "VENUE:SYMBOL"
    side: Side
    quantity: Decimal
    order_type: str = "market"  # "market", "limit" or a venue type ("ATO", "ATC", "MOC", ...)
    price: Decimal | None = None
    time_in_force: str = "day"  # "day", "gtc", "ioc", "fok"
    tags: dict[str, str] = field(default_factory=dict)


_TRUE_TAGS = frozenset({"1", "true", "yes", "on"})


def is_reduce_only(order: OrderRequest) -> bool:
    """Whether ``order`` may only reduce a position: ``tags["reduce_only"]`` is one of ``1``,
    ``true``, ``yes``, ``on`` (any case).  The runtime sets the tag for every reduce-only order;
    every broker reads it through this function, so all venues agree on the spelling."""
    return str(order.tags.get("reduce_only", "")).strip().lower() in _TRUE_TAGS


def is_post_only(order: OrderRequest) -> bool:
    """Whether ``order`` must only add liquidity (cancelled rather than filled on arrival):
    ``tags["post_only"]`` is one of ``1``, ``true``, ``yes``, ``on`` (any case), as the runtime
    sets it for every post-only order."""
    return str(order.tags.get("post_only", "")).strip().lower() in _TRUE_TAGS


@dataclass(frozen=True, slots=True)
class RestoredOrder:
    """An order a previous run sent that its order journal still holds as working or as
    unresolved: the venue may still work it.

    A broker may offer the optional ``restore_orders(orders: Sequence[RestoredOrder]) -> None``.
    :class:`~vietquant.runtime.venues.BrokerVenue` calls it once when it starts, before
    ``connect``, with every such order of its journal, so the broker reports the order's later
    fills under ``client_order_id`` and can cancel it.  ``filled`` and ``filled_notional`` (the
    sum of price x quantity) are what the runtime booked for the order so far;
    ``venue_order_id`` is empty when the venue never reported the order.
    """

    client_order_id: str
    instrument: str  # "VENUE:SYMBOL"
    side: Side
    quantity: Decimal
    order_type: str
    price: Decimal | None
    venue_order_id: str = ""
    filled: Decimal = Decimal(0)
    filled_notional: Decimal = Decimal(0)


@runtime_checkable
class Broker(Protocol):
    info: ProviderInfo

    async def connect(self) -> None: ...

    async def submit(self, order: OrderRequest) -> None:
        """Send an order; acceptance, fills and rejection arrive through ``events``."""
        ...

    async def cancel(self, client_order_id: str) -> None: ...

    async def account(self) -> AccountEvent: ...

    async def positions(self) -> list[PositionEvent]: ...

    def events(self) -> AsyncIterator[Event]:
        """``OrderEvent``, ``FillEvent``, ``AccountEvent`` and ``PositionEvent`` updates."""
        ...

    async def close(self) -> None: ...


def credential(name: str, *, required: bool = True) -> str | None:
    """Read one credential from the environment; never logs or echoes the value."""
    value = os.environ.get(name)
    if value:
        return value
    if required:
        raise MissingCredentials(f"set the environment variable {name}")
    return None
