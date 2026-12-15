"""Market-rule resolution of a node: :class:`RulesRegistry`, :class:`UnknownMarket` and
:func:`rules_from_instrument`.
"""

from __future__ import annotations

from collections.abc import (
    Mapping,
)
from datetime import UTC
from decimal import Decimal

from vietquant.core.domain import (
    Instrument,
)
from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    TickLadder,
    TradingCalendar,
)
from vietquant.markets.rulebook import Rulebook
from vietquant.runtime.nodeconfig import NodeConfigError

_ZERO = Decimal(0)


class UnknownMarket(NodeConfigError, KeyError):
    """No market rules configured for an instrument."""

    def __str__(self) -> str:
        return str(self.args[0])


# -- rules registry ---------------------------------------------------------------------


class RulesRegistry:
    """Resolve an instrument id to its :class:`MarketRules` or effective-dated
    :class:`~vietquant.markets.rulebook.Rulebook`: exact id, then venue prefix, then the ``"*"``
    default.  Consumers resolve a rulebook by the date of the event they handle."""

    def __init__(self, rules: Mapping[str, MarketRules | Rulebook] | None = None) -> None:
        self._rules = dict(rules or {})

    def add(self, key: str, rules: MarketRules | Rulebook) -> None:
        self._rules[key] = rules

    def __call__(self, instrument: str) -> MarketRules | Rulebook:
        rules = self._rules.get(instrument)
        if rules is None:
            venue = instrument.partition(":")[0]
            rules = self._rules.get(venue) or self._rules.get("*")
        if rules is None:
            raise UnknownMarket(
                f"no market rules for {instrument!r}: configure 'market' or 'markets' "
                f"(known keys: {sorted(self._rules)})"
            )
        return rules


def rules_from_instrument(
    venue: str,
    instrument: Instrument,
    *,
    currency: str,
    commission_bps: Decimal = _ZERO,
    sell_tax_bps: Decimal = _ZERO,
    allow_short: bool = True,
) -> MarketRules:
    """Continuous, always-open rules mirroring a bar-engine ``Instrument`` (flat tick, lot,
    multiplier, flat fees): what the parity tests and synthetic configs trade under."""
    return MarketRules(
        id=f"sim.{venue.lower()}-{instrument.symbol.lower()}",
        name=f"{venue}:{instrument.symbol} (derived from Instrument)",
        currency=currency,
        calendar=TradingCalendar("always-open", UTC, ()),
        ticks=TickLadder.flat(instrument.tick_size),
        lot_size=instrument.lot_size,
        odd_lot_allowed=False,
        band=None,
        fees=FeeSchedule(commission_bps=commission_bps, sell_tax_bps=sell_tax_bps),
        multiplier=instrument.multiplier,
        allow_short=allow_short,
        order_types=("ATO", "ATC"),
    )


__all__ = ["RulesRegistry", "UnknownMarket", "rules_from_instrument"]
