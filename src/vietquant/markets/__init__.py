"""Venue rules for every market VietQuant models: Vietnam, US equities, crypto, FX, futures.

``get_market("vn.hose")`` returns the current :class:`~vietquant.markets.base.MarketRules`;
``get_rulebook("vn.hose")`` the effective-dated :class:`~vietquant.markets.rulebook.Rulebook`
whose latest version is those same rules.  Profiles are imported lazily, so listing them loads
nothing.  See ``docs/markets.md``.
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
from vietquant.markets.rulebook import Rulebook, RuleVersion, venue_transfer

#: id -> "module:attribute" of a zero-argument factory returning MarketRules.
_BUILTIN: dict[str, str] = {
    "vn.hose": "vietquant.markets.vn:hose",
    "vn.hose.etf": "vietquant.markets.vn:hose_etf",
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
#: id -> "module:attribute" of a ``(latest_rules) -> Rulebook`` factory for profiles with history.
_HISTORY: dict[str, str] = {
    "vn.hose": "vietquant.markets.vn_history:hose_rulebook",
    "vn.hnx": "vietquant.markets.vn_history:hnx_rulebook",
    "vn.upcom": "vietquant.markets.vn_history:upcom_rulebook",
}
_BOOKS: dict[str, Rulebook] = {}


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


def get_rulebook(market_id: str) -> Rulebook:
    """Effective-dated rules of ``market_id``; its ``latest`` version is ``get_market(id)``.

    A profile without recorded history (and every custom registered market) is a single version
    effective for all time."""
    if market_id in _CUSTOM or market_id not in _HISTORY:
        return Rulebook.single(get_market(market_id))
    if market_id not in _BOOKS:
        module, _, attr = _HISTORY[market_id].partition(":")
        book = getattr(importlib.import_module(module), attr)(get_market(market_id))
        if book.latest.rules is not get_market(market_id):
            raise RuntimeError(f"rulebook {market_id!r} does not end at the current rules")
        _BOOKS[market_id] = book
    return _BOOKS[market_id]


def list_rulebooks() -> list[str]:
    """Ids with a rulebook: every market (those without history have one version)."""
    return list_markets()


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
    "RuleVersion",
    "Rulebook",
    "Session",
    "TickLadder",
    "TradingCalendar",
    "get_market",
    "get_rulebook",
    "list_markets",
    "list_rulebooks",
    "register_market",
    "unregister_market",
    "venue_transfer",
]
