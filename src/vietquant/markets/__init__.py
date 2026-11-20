"""Venue rules for every market VietQuant models: Vietnam, US equities, crypto, FX, futures.

``get_market("vn.hose")`` returns a :class:`~vietquant.markets.base.MarketRules`.  Profiles
are imported lazily, so listing them loads nothing.  See ``docs/markets.md``.
"""

from __future__ import annotations

import importlib

from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    Phase,
    PriceBand,
    Session,
    TickLadder,
    TradingCalendar,
)

#: id -> "module:attribute" of a zero-argument factory returning MarketRules.
_BUILTIN: dict[str, str] = {
    "vn.hose": "vietquant.markets.vn:hose",
    "vn.hnx": "vietquant.markets.vn:hnx",
    "vn.upcom": "vietquant.markets.vn:upcom",
    "vn.vn30f": "vietquant.markets.vn:vn30f",
    "us.equity": "vietquant.markets.us:equity",
    "crypto.spot": "vietquant.markets.crypto:spot",
    "crypto.perp": "vietquant.markets.crypto:perpetual",
    "fx.spot": "vietquant.markets.fx:spot",
    "futures.cme": "vietquant.markets.futures:cme",
}
_CUSTOM: dict[str, MarketRules] = {}
_CACHE: dict[str, MarketRules] = {}


def list_markets() -> list[str]:
    return sorted({*_BUILTIN, *_CUSTOM})


def get_market(market_id: str) -> MarketRules:
    if market_id in _CUSTOM:
        return _CUSTOM[market_id]
    if market_id not in _BUILTIN:
        raise ValueError(f"unknown market {market_id!r}; choose from {list_markets()}")
    if market_id not in _CACHE:
        module, _, attr = _BUILTIN[market_id].partition(":")
        rules = getattr(importlib.import_module(module), attr)()
        if not isinstance(rules, MarketRules) or rules.id != market_id:
            raise RuntimeError(f"profile {market_id!r} returned the wrong rules")
        _CACHE[market_id] = rules
    return _CACHE[market_id]


def register_market(rules: MarketRules) -> None:
    """Add a custom venue profile for the life of the process."""
    if not isinstance(rules, MarketRules):
        raise ValueError("rules must be a MarketRules")
    if rules.id in _BUILTIN or rules.id in _CUSTOM:
        raise ValueError(f"market {rules.id!r} is already registered")
    _CUSTOM[rules.id] = rules


def unregister_market(market_id: str) -> None:
    if market_id not in _CUSTOM:
        raise ValueError(f"market {market_id!r} is not a registered custom market")
    del _CUSTOM[market_id]


__all__ = [
    "FeeSchedule",
    "MarketRules",
    "Phase",
    "PriceBand",
    "Session",
    "TickLadder",
    "TradingCalendar",
    "get_market",
    "list_markets",
    "register_market",
    "unregister_market",
]
