"""Venue rules for every market VietQuant models: Vietnam, US equities, crypto, FX, futures.

``get_market("vn.hose")`` returns the current :class:`~vietquant.markets.base.MarketRules`;
``get_rulebook("vn.hose")`` the effective-dated :class:`~vietquant.markets.rulebook.Rulebook`
whose latest version is those same rules.  Profiles are imported lazily, so listing them loads
nothing.  See ``docs/markets.md``.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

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
from vietquant.plugins import PluginError, Registry, lazy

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
_CACHE: dict[str, MarketRules] = {}
_BUILT: dict[str, tuple[object, MarketRules]] = {}
#: id -> "module:attribute" of a ``(latest_rules) -> Rulebook`` factory for profiles with history.
_HISTORY: dict[str, str] = {
    "vn.hose": "vietquant.markets.vn_history:hose_rulebook",
    "vn.hnx": "vietquant.markets.vn_history:hnx_rulebook",
    "vn.upcom": "vietquant.markets.vn_history:upcom_rulebook",
}
_BOOKS: dict[str, Rulebook] = {}


def _is_market(value: object) -> bool:
    return isinstance(value, MarketRules) or callable(value)


_LAZY: dict[str, MarketRules | Callable[[], MarketRules]] = {
    name: lazy(target) for name, target in _BUILTIN.items()
}

#: The ``markets`` slot: every venue id, built in, registered or installed.
markets: Registry[MarketRules | Callable[[], MarketRules]] = Registry(
    "market",
    "vietquant.markets",
    _is_market,
    "a vietquant.markets.MarketRules, or a zero-argument callable returning one, whose 'id' "
    "equals the registered name",
    lambda: _LAZY,
    usage='get_market(N); lab config "market": N; vietquant markets N',
    name_pattern=r"[a-z][a-z0-9_.-]{0,63}",
)


def list_markets() -> list[str]:
    return markets.names()


def _checked(market_id: str, rules: object) -> MarketRules:
    if not isinstance(rules, MarketRules) or rules.id != market_id:
        raise RuntimeError(f"profile {market_id!r} returned the wrong rules")
    return rules


def get_market(market_id: str) -> MarketRules:
    source = markets.get(market_id)
    if isinstance(source, MarketRules):
        return _checked(market_id, source)
    if market_id in _BUILTIN:
        if market_id not in _CACHE:
            _CACHE[market_id] = _checked(market_id, source())
        return _CACHE[market_id]
    built = _BUILT.get(market_id)
    if built is None or built[0] is not source:
        built = _BUILT[market_id] = (source, _checked(market_id, source()))
    return built[1]


def get_rulebook(market_id: str) -> Rulebook:
    """Effective-dated rules of ``market_id``; its ``latest`` version is ``get_market(id)``.

    A profile without recorded history (and every custom registered market) is a single version
    effective for all time."""
    if market_id not in _HISTORY:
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
    if rules.id in markets.known():
        raise ValueError(f"market {rules.id!r} is already registered")
    markets.register(rules.id, rules)


def unregister_market(market_id: str) -> None:
    try:
        markets.unregister(market_id)
    except PluginError:
        raise ValueError(f"market {market_id!r} is not a registered custom market") from None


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
