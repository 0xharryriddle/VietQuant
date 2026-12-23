"""One runtime, several brokers: route each order to the broker that serves its venue.

Instrument ids are ``VENUE:SYMBOL``, so ``HYPERLIQUID:BTC`` and ``BINANCE_USDM:BTCUSDT`` name
their venue.  :class:`MultiBrokerVenue` holds one :class:`~vietquant.runtime.venues.BrokerVenue`
per venue code and sends a submit or cancel to the right one; every broker's events reach the
same sink, so the OMS, the ledger and the risk engine see one account.  Amendments and
contingent orders are not routed (``supports_modify`` / ``supports_link`` are false).
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence

from vietquant.adapters.base import OrderRequest
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.clock import Clock
from vietquant.runtime.events import Event, split_instrument
from vietquant.runtime.venues import BrokerVenue, Sink


class NoRoute(KeyError):
    """An order for a venue that no broker of this node serves."""

    def __str__(self) -> str:
        return str(self.args[0])


class MultiBrokerVenue:
    """Routes by the venue code of the instrument id."""

    name = "multi"
    supports_modify = False
    supports_link = False

    def __init__(self, routes: Mapping[str, BrokerVenue]) -> None:
        if not routes:
            raise ValueError("at least one route is needed")
        self._routes = dict(routes)
        self._owner: dict[str, BrokerVenue] = {}

    @property
    def broker_venues(self) -> tuple[BrokerVenue, ...]:
        """Every distinct broker venue, in route order."""
        out: list[BrokerVenue] = []
        for venue in self._routes.values():
            if venue not in out:
                out.append(venue)
        return tuple(out)

    def codes_of(self, venue: BrokerVenue) -> frozenset[str]:
        """The venue codes ``venue`` serves."""
        return frozenset(code for code, v in self._routes.items() if v is venue)

    def route(self, instrument: str) -> BrokerVenue:
        code = split_instrument(instrument)[0]
        try:
            return self._routes[code]
        except KeyError:
            raise NoRoute(
                f"no broker serves venue {code!r} (instrument {instrument}); "
                f"configured: {sorted(self._routes)}"
            ) from None

    # -- Venue protocol -----------------------------------------------------------------

    def connect(self, sink: Sink, clock: Clock, accounting: Accounting) -> None:
        for venue in self.broker_venues:
            venue.connect(sink, clock, accounting)

    async def start(self) -> None:
        await asyncio.gather(*(v.start() for v in self.broker_venues))

    def adopt(self, client_order_id: str, instrument: str) -> None:
        """Remember that an order found at a venue (reconciliation) belongs to its broker."""
        self._owner[client_order_id] = self.route(instrument)

    async def stop(self) -> None:
        await asyncio.gather(*(v.stop() for v in self.broker_venues), return_exceptions=True)

    def on_market_events(self, events: Sequence[Event]) -> None:
        return None

    def submit(self, request: OrderRequest) -> None:
        venue = self.route(request.instrument)
        self._owner[request.client_order_id] = venue
        venue.submit(request)

    def held_back(self, client_order_id: str) -> int | None:
        """:meth:`BrokerVenue.held_back` of the broker venue the order was routed to."""
        venue = self._owner.get(client_order_id)
        return None if venue is None else venue.held_back(client_order_id)

    def cancel(self, client_order_id: str) -> None:
        venue = self._owner.get(client_order_id)
        if venue is None:
            raise NoRoute(f"order {client_order_id} was not sent through this venue")
        venue.cancel(client_order_id)
