"""Market rules of live instruments, read from the venues' public APIs.

A node config names a market profile (``crypto.perp``), whose tick, lot and fees are
placeholders.  :func:`provider_rules` asks each venue for the real ones: Hyperliquid's tick
ladder and size decimals, Binance's ``PRICE_FILTER`` and ``LOT_SIZE``, Coinbase's and Kraken's
increments, each with the venue's fee schedule as its ``rules()`` method documents it.  Every
call is a keyless REST request; one adapter is built per venue and reused for its instruments.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from vietquant.markets.base import MarketRules
from vietquant.runtime.events import split_instrument

__all__ = ["RULE_SOURCES", "provider_rules"]

#: venue code of an instrument id -> the data adapter whose ``rules(symbol)`` describes it.
RULE_SOURCES: dict[str, str] = {
    "HYPERLIQUID": "vietquant.adapters.hyperliquid:HyperliquidData",
    "BINANCE_USDM": "vietquant.adapters.binance_usdm:BinanceUsdmData",
    "BINANCE": "vietquant.adapters.binance:BinanceData",
    "COINBASE": "vietquant.adapters.coinbase:CoinbaseData",
    "KRAKEN": "vietquant.adapters.kraken:KrakenData",
}


def provider_rules(
    instruments: Iterable[str], *, adapters: dict[str, Any] | None = None
) -> dict[str, MarketRules]:
    """``{instrument: rules}`` for every instrument id in ``instruments``.

    ``adapters`` maps a venue code to an adapter instance to use instead of building one (a
    testnet adapter, or a fake in tests).  A venue without a source raises ``ValueError``
    naming the venues that have one."""
    import importlib

    built: dict[str, Any] = dict(adapters or {})
    out: dict[str, MarketRules] = {}
    for instrument in dict.fromkeys(instruments):
        venue, symbol = split_instrument(instrument)
        source = built.get(venue)
        if source is None:
            target = RULE_SOURCES.get(venue)
            if target is None:
                raise ValueError(
                    f"no rule source for venue {venue!r} ({instrument}); "
                    f"known: {', '.join(sorted(RULE_SOURCES))}"
                )
            module, _, name = target.partition(":")
            source = built[venue] = getattr(importlib.import_module(module), name)()
        out[instrument] = source.rules(symbol)
    return out
