"""Instrument grid, fees and account state of the HFT backtester.

Prices live on one integer tick grid and sizes on one lot grid; ``Decimal`` appears only at the
edges (strategy calls, fees, cash).  A venue whose tick depends on the price level (a
:class:`~vietquant.markets.base.TickLadder`, e.g. HOSE) is supported through
``HftAsset(ladder=...)``:
the integer unit is the gcd of the ladder steps and validity is checked per price band.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from functools import reduce
from math import gcd
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vietquant.core.domain import Instrument
    from vietquant.markets.base import MarketRules, TickLadder

_D0 = Decimal(0)


def _dec(value: object, name: str) -> Decimal:
    if isinstance(value, float) or isinstance(value, bool):
        raise TypeError(f"{name} must be a Decimal, int or str, not {type(value).__name__}")
    try:
        return Decimal(value)  # type: ignore[arg-type]
    except Exception as exc:
        raise ValueError(f"{name} is not a number: {value!r}") from exc


@dataclass(frozen=True, slots=True)
class FeeModel:
    """Maker/taker fees in basis points of notional (negative = rebate), plus per-lot and
    sell-side tax.  ``fee = max(notional * bps / 1e4, min_fee) + notional * sell_tax_bps / 1e4
    [sells] + lots * per_lot``; a rebate (negative ``bps``) is not floored by ``min_fee``.
    """

    maker_bps: Decimal = _D0
    taker_bps: Decimal = _D0
    sell_tax_bps: Decimal = _D0
    per_lot: Decimal = _D0
    min_fee: Decimal = _D0

    def __post_init__(self) -> None:
        for name in ("maker_bps", "taker_bps", "sell_tax_bps", "per_lot", "min_fee"):
            object.__setattr__(self, name, _dec(getattr(self, name), name))
        if self.min_fee < 0 or self.sell_tax_bps < 0:
            raise ValueError("min_fee and sell_tax_bps must not be negative")

    @classmethod
    def from_rules(cls, rules: MarketRules, *, maker_bps: Decimal | None = None) -> FeeModel:
        """Commission, sell tax and per-contract fee of a market profile (a ``maker_bps`` override
        models maker rebates; venue defaults charge the same for both sides)."""
        fees = rules.fees
        return cls(
            maker_bps=fees.commission_bps if maker_bps is None else maker_bps,
            taker_bps=fees.commission_bps,
            sell_tax_bps=fees.sell_tax_bps,
            per_lot=fees.per_contract * rules.lot_size,
            min_fee=fees.min_commission,
        )

    def fee(self, side: int, notional: Decimal, lots: int, maker: bool) -> Decimal:
        bps = self.maker_bps if maker else self.taker_bps
        commission = notional * bps / 10_000
        if bps >= 0 and self.min_fee:
            commission = max(commission, self.min_fee)
        tax = notional * self.sell_tax_bps / 10_000 if side < 0 else _D0
        return commission + tax + lots * self.per_lot


def _ladder_units(ladder: TickLadder) -> tuple[Decimal, list[int], list[int]]:
    """Base unit (the gcd of all steps) and the band bounds/steps expressed in base units."""
    fractions = [Fraction(t) for _, t in ladder.steps]
    num = reduce(gcd, (f.numerator for f in fractions))
    den = reduce(lambda a, b: a * b // gcd(a, b), (f.denominator for f in fractions))
    base = Fraction(num, den)
    bounds: list[int] = []
    steps: list[int] = []
    for bound, tick in ladder.steps:
        b = Fraction(bound) / base
        if b.denominator != 1:
            raise ValueError(f"ladder bound {bound} is not a multiple of the base tick {base}")
        step = int(Fraction(tick) / base)
        if int(b) % step:
            raise ValueError(f"ladder bound {bound} is not a multiple of its band step {tick}")
        bounds.append(int(b))
        steps.append(step)
    return Decimal(base.numerator) / Decimal(base.denominator), bounds, steps


@dataclass(frozen=True, slots=True)
class HftAsset:
    """Tick and lot grid of the traded instrument.

    ``tick_size`` and ``lot_size`` are in price and share units; ``multiplier`` converts price
    times shares into cash (futures).  ``to_ticks`` / ``to_lots`` raise on off-grid input.

    With a ``ladder`` (:class:`~vietquant.markets.base.TickLadder`, e.g. HOSE 10/50/100 VND by
    price band) the internal integer unit is the *base tick* -- the greatest common divisor of all
    ladder steps, which :attr:`tick_size` then holds -- and a price is valid only if it is a
    multiple of the ladder step of its own band.  :meth:`tick_at`, :meth:`step`, :meth:`snap` and
    :meth:`is_valid` give band-aware moves; plain integer arithmetic on ticks stays exact but may
    land on an invalid price, which order entry rejects.
    """

    symbol: str = "SIM"
    tick_size: Decimal = Decimal("0.01")
    lot_size: Decimal = Decimal(1)
    multiplier: Decimal = Decimal(1)
    ladder: TickLadder | None = None
    _bounds: tuple[int, ...] = field(default=(), init=False, repr=False, compare=False)
    _steps: tuple[int, ...] = field(default=(), init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("tick_size", "lot_size", "multiplier"):
            value = _dec(getattr(self, name), name)
            if not value > 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if self.ladder is not None:
            base, bounds, steps = _ladder_units(self.ladder)
            object.__setattr__(self, "tick_size", base)
            object.__setattr__(self, "_bounds", tuple(bounds))
            object.__setattr__(self, "_steps", tuple(steps))

    @classmethod
    def from_instrument(cls, instrument: Instrument) -> HftAsset:
        return cls(
            instrument.symbol, instrument.tick_size, instrument.lot_size, instrument.multiplier
        )

    @classmethod
    def from_rules(
        cls,
        rules: MarketRules,
        reference_price: Decimal | None = None,
        symbol: str = "SIM",
    ) -> HftAsset:
        """Grid of a market profile with its full tick ladder, board lot and multiplier.

        Passing ``reference_price`` freezes the run to the single tick of that price instead
        (the pre-ladder behaviour: prices of other bands then fail to convert)."""
        if reference_price is None:
            return cls(symbol, Decimal(1), rules.lot_size, rules.multiplier, rules.ticks)
        price = _dec(reference_price, "reference_price")
        return cls(symbol, rules.ticks.tick(price), rules.lot_size, rules.multiplier)

    # ---- ticks ---------------------------------------------------------------------------

    def tick_at(self, ticks: int) -> int:
        """Valid price increment, in base ticks, of the band containing price ``ticks``."""
        if not self._bounds:
            return 1
        return self._steps[bisect_right(self._bounds, ticks) - 1]

    def is_valid(self, ticks: int) -> bool:
        """Whether ``ticks`` is a price the venue accepts (positive, on its band's grid)."""
        return ticks > 0 and ticks % self.tick_at(ticks) == 0

    def step(self, ticks: int, n: int = 1) -> int:
        """The valid price ``n`` ladder steps above (``n > 0``) or below (``n < 0``) ``ticks``,
        crossing band boundaries.  ``ticks`` must itself be valid."""
        if not self.is_valid(ticks):
            raise ValueError(f"{ticks} ticks is not a valid price")
        for _ in range(abs(n)):
            ticks = ticks + self.tick_at(ticks) if n > 0 else ticks - self.tick_at(ticks - 1)
        return ticks

    def snap(self, ticks: int, buy: bool) -> int:
        """Round to a valid price passively: buys down, sells up."""
        if not self._bounds:
            return ticks
        s = self.tick_at(ticks)
        down = ticks - ticks % s
        if buy or down == ticks:
            return down
        up = down + s
        # rounding up may cross into a band with a coarser step
        return up if up % self.tick_at(up) == 0 else up + (-up) % self.tick_at(up)

    def to_ticks(self, price: Decimal | int | str) -> int:
        value = _dec(price, "price")
        steps = value / self.tick_size
        if steps != steps.to_integral_value():
            raise ValueError(f"price {price} is not on the {self.tick_size} tick grid")
        ticks = int(steps)
        if self._bounds and ticks % self.tick_at(ticks):
            raise ValueError(
                f"price {price} is off the tick ladder "
                f"(step {self.tick_at(ticks) * self.tick_size})"
            )
        return ticks

    def to_lots(self, qty: Decimal | int | str) -> int:
        lots = _dec(qty, "qty") / self.lot_size
        if lots != lots.to_integral_value():
            raise ValueError(f"quantity {qty} is not a multiple of lot {self.lot_size}")
        return int(lots)

    def price(self, ticks: int) -> Decimal:
        return ticks * self.tick_size

    def quantity(self, lots: int) -> Decimal:
        return lots * self.lot_size


class State:
    """Position (lots), cash and fee totals; one copy for the exchange truth and one for what the
    strategy has been told.  ``funding`` is the net cash received (negative: paid) as funding."""

    __slots__ = (
        "balance",
        "fee",
        "funding",
        "num_trades",
        "position",
        "trading_value",
        "trading_volume",
    )

    def __init__(self, balance: Decimal = _D0) -> None:
        self.position = 0
        self.balance = balance
        self.fee = _D0
        self.funding = _D0
        self.trading_volume = 0
        self.trading_value = _D0
        self.num_trades = 0

    def apply_funding(self, payment: Decimal) -> None:
        """Add a funding cash flow (negative when the account pays)."""
        self.balance += payment
        self.funding += payment

    def apply_fill(self, side: int, notional: Decimal, lots: int, fee: Decimal) -> None:
        self.position += side * lots
        self.balance -= side * notional + fee
        self.fee += fee
        self.trading_volume += lots
        self.trading_value += notional
        self.num_trades += 1

    def equity(self, mid_price: Decimal | None, asset: HftAsset) -> Decimal:
        if not self.position or mid_price is None:
            return self.balance
        return self.balance + self.position * asset.lot_size * mid_price * asset.multiplier
