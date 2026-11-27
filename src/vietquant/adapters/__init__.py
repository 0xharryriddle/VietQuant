"""Market-data and broker adapters for real providers.  See ``docs/providers.md``.

Every adapter module defines a class with a ``info: ProviderInfo`` attribute and imports its
optional dependencies (``websockets``, ``msgpack``, ``ccxt``, ...) only inside methods, so
``list_providers()`` works on a bare install.
"""

from __future__ import annotations

import importlib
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

#: name -> "module:Class".  Data and trading of one provider may be separate classes.
_BUILTIN: dict[str, str] = {
    # crypto, keyless market data
    "binance": "vietquant.adapters.binance:BinanceData",
    "binance-testnet": "vietquant.adapters.binance:BinanceTestnetBroker",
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
_CUSTOM: dict[str, type] = {}


def _resolve(name: str) -> type:
    if name in _CUSTOM:
        return _CUSTOM[name]
    if name not in _BUILTIN:
        raise ValueError(f"unknown provider {name!r}; choose from {sorted({*_BUILTIN, *_CUSTOM})}")
    module, _, attr = _BUILTIN[name].partition(":")
    cls = getattr(importlib.import_module(module), attr)
    if not isinstance(getattr(cls, "info", None), ProviderInfo):
        raise RuntimeError(f"provider {name!r} has no ProviderInfo")
    return cls


def provider_info(name: str) -> ProviderInfo:
    return _resolve(name).info


def list_providers() -> dict[str, ProviderInfo]:
    """``{name: info}`` for every registered provider, sorted by name."""
    return {name: provider_info(name) for name in sorted({*_BUILTIN, *_CUSTOM})}


def get_provider(name: str, **options: Any) -> Any:
    """Build an adapter.  Options are the adapter's constructor arguments."""
    return _resolve(name)(**options)


def register_provider(name: str, cls: type) -> None:
    """Add a provider class (with a ``ProviderInfo`` ``info`` attribute) for this process."""
    if name in _BUILTIN or name in _CUSTOM:
        raise ValueError(f"provider {name!r} is already registered")
    if not isinstance(getattr(cls, "info", None), ProviderInfo):
        raise ValueError("cls needs an 'info' attribute of type ProviderInfo")
    _CUSTOM[name] = cls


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
