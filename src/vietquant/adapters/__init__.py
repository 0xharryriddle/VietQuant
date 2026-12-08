"""Market-data and broker adapters for real providers.  See ``docs/providers.md``.

Every adapter module defines a class with a ``info: ProviderInfo`` attribute and imports its
optional dependencies (``websockets``, ``msgpack``, ``ccxt``, ...) only inside methods, so
``list_providers()`` works on a bare install.
"""

from __future__ import annotations

from typing import Any

from vietquant.adapters.base import (
    AdapterError,
    Broker,
    DataProvider,
    MissingCredentials,
    OrderRequest,
    ProviderInfo,
    credential,
)
from vietquant.plugins import Registry, lazy

#: name -> "module:Class".  Data and trading of one provider may be separate classes.
_BUILTIN: dict[str, str] = {
    # crypto, keyless market data
    "binance": "vietquant.adapters.binance:BinanceData",
    "binance-testnet": "vietquant.adapters.binance:BinanceTestnetBroker",
    "binance-usdm": "vietquant.adapters.binance_usdm:BinanceUsdmData",
    "binance-usdm-testnet": "vietquant.adapters.binance_usdm:BinanceUsdmBroker",
    "hyperliquid": "vietquant.adapters.hyperliquid:HyperliquidData",
    "hyperliquid-testnet": "vietquant.adapters.hyperliquid:HyperliquidBroker",
    "coinbase": "vietquant.adapters.coinbase:CoinbaseData",
    "kraken": "vietquant.adapters.kraken:KrakenData",
    "ccxt": "vietquant.adapters.ccxt_bridge:CcxtData",
    # global equities, FX and macro
    "stooq": "vietquant.adapters.stooq:StooqData",
    "alpaca": "vietquant.adapters.alpaca:AlpacaData",
    "alpaca-paper": "vietquant.adapters.alpaca:AlpacaPaperBroker",
    "finnhub": "vietquant.adapters.finnhub:FinnhubData",
    "oanda": "vietquant.adapters.oanda:OandaData",
    "oanda-practice": "vietquant.adapters.oanda:OandaPracticeBroker",
    "yfinance": "vietquant.adapters.yfinance_bridge:YFinanceData",
    "fred": "vietquant.adapters.fred:FredData",
    # Vietnam
    "ssi": "vietquant.adapters.ssi:SsiData",
    "ssi-trading": "vietquant.adapters.ssi:SsiBroker",
    "dnse": "vietquant.adapters.dnse:DnseData",
    "dnse-trading": "vietquant.adapters.dnse:DnseBroker",
    "ssi-vn": "vietquant.adapters.ssi:SsiVnData",
    "dnse-vn": "vietquant.adapters.dnse:DnseVnData",
    "vnstock": "vietquant.adapters.vnstock_bridge:VnstockData",
}


def _is_provider(value: object) -> bool:
    return isinstance(value, type) and isinstance(getattr(value, "info", None), ProviderInfo)


_LAZY: dict[str, Any] = {name: lazy(target) for name, target in _BUILTIN.items()}

#: The ``providers`` slot: every adapter name, built in, registered or installed.
providers: Registry[type] = Registry(
    "provider",
    "vietquant.providers",
    _is_provider,
    "a class with an 'info' attribute of type vietquant.adapters.ProviderInfo that implements "
    "the DataProvider and/or Broker protocol of vietquant.adapters.base; it is built as "
    "cls(**options)",
    lambda: _LAZY,
    usage="get_provider(N, **options); vietquant live/lake/vn-data --provider N",
    name_pattern=r"[a-z][a-z0-9_-]{0,47}",
)
#: The in-process registrations of :data:`providers` (the same dict, kept for old callers).
_CUSTOM: dict[str, type] = providers._registered


def _resolve(name: str) -> type:
    cls = providers.get(name)
    if not _is_provider(cls):
        raise RuntimeError(f"provider {name!r} has no ProviderInfo")
    return cls


def provider_info(name: str) -> ProviderInfo:
    return _resolve(name).info


def list_providers() -> dict[str, ProviderInfo]:
    """``{name: info}`` for every registered provider, sorted by name."""
    return {name: provider_info(name) for name in providers.names()}


def get_provider(name: str, **options: Any) -> Any:
    """Build an adapter.  Options are the adapter's constructor arguments."""
    return _resolve(name)(**options)


def register_provider(name: str, cls: type) -> None:
    """Add a provider class (with a ``ProviderInfo`` ``info`` attribute) for this process."""
    if name in providers.known():
        raise ValueError(f"provider {name!r} is already registered")
    if not isinstance(getattr(cls, "info", None), ProviderInfo):
        raise ValueError("cls needs an 'info' attribute of type ProviderInfo")
    providers.register(name, cls)


__all__ = [
    "AdapterError",
    "Broker",
    "DataProvider",
    "MissingCredentials",
    "OrderRequest",
    "ProviderInfo",
    "credential",
    "get_provider",
    "list_providers",
    "provider_info",
    "register_provider",
]
