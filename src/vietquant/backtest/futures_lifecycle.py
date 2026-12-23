"""Futures lifecycle for the bar engine: daily variation settlement, expiry, limits and rolls.

Opt-in through ``BacktestConfig.futures`` (a :class:`FuturesConfig`).  A symbol is a *futures
symbol* when its market rules carry ``margin`` (or it is listed in ``FuturesConfig.symbols``).
For those symbols the ledger changes from "pay the notional" to the exchange's way:

* a fill moves no notional cash; closing quantity realizes ``(price - average) * quantity *
  multiplier`` into cash; equity is ``cash + unrealized`` (see :class:`Portfolio`);
* at the last bar of every date the position is **marked to the settlement price** (the close,
  or ``settle_prices[symbol][date]``): the variation is credited to cash and the average price
  resets to the settlement price, so the daily variations of a position held to expiry sum to
  ``(final settlement - entry) * quantity * multiplier``;
* on a contract's expiry date, after that day's variation, the position closes at the final
  settlement price (FSP): ``final_prices[symbol]``, else the VSDC computation on ``index_ticks``
  (:func:`vietquant.markets.vn30f.final_settlement_price`), else the contract's last close.  The
  closing fill is synthetic, carries the tag ``expiry`` and pays no commission or per-contract
  fee; when the venue fee schedule is in use (no ``BacktestConfig.cost``) it pays the tax the
  venue levies on it (:func:`expiry_tax`);
* a contract still held at the end of the run although its bars ended earlier (no expiry known,
  or an expiry after the data) was never settled: the run warns;
* ``investor_type`` applies :func:`vietquant.markets.vn30f.check_position_limit` to each futures
  symbol's net position;
* ``roll`` lists :class:`RollSpec` (see :func:`roll_specs`): on the last bar before a roll date
  the engine sends a market order closing the old contract and one opening the same signed
  quantity in the new contract, both tagged ``roll`` and filled at the next bar like any order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal

from vietquant.data.continuous import ContinuousSeries
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook, all_rules


@dataclass(frozen=True, slots=True)
class RollSpec:
    """Move the position of ``from_symbol`` to ``to_symbol`` at the first session ``day`` of the
    new contract."""

    day: date
    from_symbol: str
    to_symbol: str


def roll_specs(series: ContinuousSeries) -> tuple[RollSpec, ...]:
    """The roll log of a stitched :class:`ContinuousSeries` as engine roll instructions (contract
    names are the engine's symbols)."""
    return tuple(RollSpec(e.day, e.from_contract, e.to_contract) for e in series.rolls)


@dataclass(frozen=True, slots=True)
class FuturesConfig:
    """Futures lifecycle switches (see the module docstring)."""

    symbols: frozenset[str] | None = None
    settle_prices: Mapping[str, Mapping[date, Decimal]] = field(default_factory=dict)
    expiries: Mapping[str, date] = field(default_factory=dict)
    final_prices: Mapping[str, Decimal] = field(default_factory=dict)
    index_ticks: Sequence[tuple[datetime, Decimal]] = ()
    investor_type: str | None = None
    roll: tuple[RollSpec, ...] = ()
    auto_expiry: bool = True

    def __post_init__(self) -> None:
        if self.investor_type is not None:
            from vietquant.markets.vn30f import position_limit

            position_limit(self.investor_type)  # validates the name
        for spec in self.roll:
            if not isinstance(spec, RollSpec):
                raise ValueError("roll must hold RollSpec records")
        for symbol, price in self.final_prices.items():
            if not isinstance(price, Decimal) or not price.is_finite() or price <= 0:
                raise ValueError(f"final_prices[{symbol!r}] must be a positive Decimal")

    def expiry_of(self, symbol: str) -> date | None:
        """Last trading day: ``expiries[symbol]``, else (``auto_expiry``) the VN30F third Thursday
        parsed from a ``VN30F`` / KRX contract code, else ``None`` (never expires)."""
        if symbol in self.expiries:
            return self.expiries[symbol]
        if not self.auto_expiry:
            return None
        from vietquant.markets.vn import parse_vn30f_symbol, vn30f_expiry

        try:
            year, month = parse_vn30f_symbol(symbol)
        except ValueError:
            return None
        return vn30f_expiry(year, month)

    def settle_price(self, symbol: str, day: date, close: Decimal) -> Decimal:
        series = self.settle_prices.get(symbol)
        if series is not None and day in series:
            return series[day]
        return close

    def final_price(self, symbol: str, expiry: date, last_close: Decimal) -> tuple[Decimal, str]:
        """``(price, basis)`` of the final settlement."""
        if symbol in self.final_prices:
            return self.final_prices[symbol], "given final price"
        if self.index_ticks:
            from vietquant.markets.vn30f import final_settlement_price

            try:
                return (
                    final_settlement_price(self.index_ticks, day=expiry),
                    "VSDC final settlement price from the index ticks",
                )
            except ValueError:
                pass
        return last_close, "last close"

    def position_issue(self, position: Decimal) -> str | None:
        """Position-limit violation for a net ``position``, or ``None``."""
        if self.investor_type is None:
            return None
        from vietquant.markets.vn30f import check_position_limit

        return check_position_limit(self.investor_type, int(abs(position)))


def expiry_tax(
    rules: MarketRules | None, quantity: Decimal, price: Decimal, multiplier: Decimal
) -> Decimal:
    """Tax on closing ``quantity`` contracts at expiry at the final settlement ``price``.

    On ``vn.vn30f`` this is the derivative personal income tax, 0.1% of the notional times the
    initial-margin rate / 2 (0.85 bps of the notional at a 17% margin), which the profile's fee
    schedule carries as ``commission_bps``.  Other venues levy none.
    """
    if rules is None or rules.id != "vn.vn30f":
        return Decimal(0)
    return abs(quantity) * price * multiplier * rules.fees.commission_bps / 10_000


def futures_symbols(
    markets: Mapping[str, MarketRules | Rulebook], config: FuturesConfig
) -> frozenset[str]:
    """Symbols following the futures ledger: ``config.symbols``, else every ruled symbol whose
    rules (in any version) carry ``margin``."""
    if config.symbols is not None:
        return config.symbols
    return frozenset(
        symbol
        for symbol, source in markets.items()
        if any(rules.margin is not None for rules in all_rules(source))
    )
