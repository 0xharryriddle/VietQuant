"""Venue rules for every market VietQuant models: Vietnam, US equities, crypto, FX, futures.

``get_market("vn.hose")`` returns the current :class:`~vietquant.markets.base.MarketRules`;
``get_rulebook("vn.hose")`` the effective-dated :class:`~vietquant.markets.rulebook.Rulebook`
whose latest version is those same rules (``policy="strict"`` refuses versions that are not
documented in full, ``policy="current"`` applies the current profile to every date, labelled as
such).  Profiles are imported lazily, so listing them loads nothing.  See ``docs/markets.md``.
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
from vietquant.markets.rulebook import (
    Rulebook,
    RulebookCoverageError,
    RulebookDateError,
    RuleVersion,
    venue_transfer,
)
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
    "vn.vn30f": "vietquant.markets.vn30f:vn30f_rulebook",
    "us.equity": "vietquant.markets.us:equity_rulebook",
}
#: id -> "module:attribute" of a zero-argument factory of the rulebook of a stock that changes
#: venue.  Such an id is not a market (``get_market`` does not know it), so configs that take
#: market ids reach the book through :func:`get_rulebook`.
_TRANSFERS: dict[str, str] = {"vn.hnx->vn.hose": "vietquant.markets.vn_history:hnx_to_hose"}
_BOOKS: dict[str, Rulebook] = {}
_STRICT: dict[str, Rulebook] = {}
#: How :func:`get_rulebook` dates a profile: the recorded history (refusing dates before it and
#: versions marked not simulable), only versions documented in full, or the current profile for
#: every date.
RULE_POLICIES = ("dated", "strict", "current")
_CURRENT_HINT = (
    "To simulate the current profile on every date anyway, ask for it explicitly: "
    'get_rulebook({id!r}, policy=\'current\') (lab: "market": {{"id": {id!r}, "rules": '
    '"current"}}); the run then uses today\'s rules, not the history.'
)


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


def get_rulebook(market_id: str, *, policy: str = "dated") -> Rulebook:
    """Effective-dated rules of ``market_id``; its ``latest`` version is ``get_market(id)``.

    ``policy`` (:data:`RULE_POLICIES`):

    * ``"dated"`` (default): the recorded history.  Dates before its first version raise
      :class:`RulebookDateError`, so do versions marked not simulable; fields a version carries
      undocumented and restrictions it cannot enforce are labelled on the version
      (``carried``, ``unsupported``) and accepted.
    * ``"strict"``: the same history, refusing every version that is not certified
      (:class:`RulebookCoverageError`).
    * ``"current"``: the current profile applied to every date (one unsourced version): an
      explicit choice to simulate today's rules, never certified.

    A profile without recorded history (and every custom registered market) is a single
    unsourced version effective for all time under ``"dated"`` too; ``"strict"`` refuses it.

    ``"vn.hnx->vn.hose"`` is the book of a stock that moved from HNX to HOSE
    (:func:`~vietquant.markets.vn_history.hnx_to_hose`), so a lab, MCP or node config can name
    it like a market id.  It ends at HOSE's rules, is not a market of its own, and has no
    current profile: ``policy="current"`` is refused."""
    if policy not in RULE_POLICIES:
        raise ValueError(f"policy must be one of {list(RULE_POLICIES)}, not {policy!r}")
    if market_id in _TRANSFERS:
        if policy == "current":
            raise ValueError(
                f"{market_id!r} follows a stock across a change of venue and has no current "
                "profile; use policy 'dated' or 'strict'"
            )
        if market_id not in _BOOKS:
            module, _, attr = _TRANSFERS[market_id].partition(":")
            _BOOKS[market_id] = getattr(importlib.import_module(module), attr)()
        book = _BOOKS[market_id]
        return book.strictly() if policy == "strict" else book
    if policy == "current" or market_id not in _HISTORY:
        book = Rulebook.single(get_market(market_id))
        return book.strictly() if policy == "strict" else book
    if market_id not in _BOOKS:
        module, _, attr = _HISTORY[market_id].partition(":")
        book = getattr(importlib.import_module(module), attr)(get_market(market_id))
        if book.latest.rules is not get_market(market_id):
            raise RuntimeError(f"rulebook {market_id!r} does not end at the current rules")
        hint = _CURRENT_HINT.format(id=market_id)
        note = f"{book.before} {hint}" if book.before else hint
        _BOOKS[market_id] = Rulebook(book.id, book.versions, strict=book.strict, before=note)
    if policy == "strict":
        if market_id not in _STRICT:
            _STRICT[market_id] = _BOOKS[market_id].strictly()
        return _STRICT[market_id]
    return _BOOKS[market_id]


def list_rulebooks() -> list[str]:
    """Ids with a rulebook: every market (those without history have one version), then the
    rulebook-only ids such as ``"vn.hnx->vn.hose"`` (:func:`resolve_market` gives their current
    rules)."""
    return [*list_markets(), *_TRANSFERS]


def register_market(rules: MarketRules) -> None:
    """Add a custom venue profile for the life of the process."""
    if not isinstance(rules, MarketRules):
        raise ValueError("rules must be a MarketRules")
    if rules.id in markets.known():
        raise ValueError(f"market {rules.id!r} is already registered")
    markets.register(rules.id, rules)


def resolve_market(market_id: str) -> MarketRules:
    """The rules now in force for an id a user gives: the profile of a market
    (:func:`get_market`), or for a rulebook-only id such as ``"vn.hnx->vn.hose"`` the rules its
    book ends at (HOSE's).  Every place that takes a market id from a config, a command or a
    tool resolves it here (current rules) or with :func:`get_rulebook` (dated rules)."""
    if market_id in _TRANSFERS:
        return get_rulebook(market_id).latest.rules
    return get_market(market_id)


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
    "RULE_POLICIES",
    "RuleVersion",
    "Rulebook",
    "RulebookCoverageError",
    "RulebookDateError",
    "Session",
    "TickLadder",
    "TradingCalendar",
    "get_market",
    "get_rulebook",
    "list_markets",
    "list_rulebooks",
    "register_market",
    "resolve_market",
    "unregister_market",
    "venue_transfer",
]
