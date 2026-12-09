"""Crypto spot and perpetual-swap profiles: UTC, always open, no price band.

Model and sources (checked 2026-11-20):

* **Calendar**: every day of the week, no holidays, an empty ``sessions`` tuple, which the
  calendar contract defines as continuously open (``Phase.CONTINUOUS``).  Exchanges do take
  scheduled maintenance and halt symbols; neither is modelled.
* **Ticks and lots** are per symbol and come from exchange metadata (for example Binance
  ``PRICE_FILTER.tickSize`` and ``LOT_SIZE.stepSize``, or ccxt ``market["precision"]``).  The
  generic ``spot()`` / ``perpetual()`` use placeholders (tick 0.01, step 0.00001); build real
  rules with :func:`spot_for` / :func:`perpetual_for`.  Exchange-side minimum-notional filters
  are not modelled.
* **Settlement** 0 (instant); spot cannot be shorted (``allow_short=False``), perpetuals can.
* **Fees** (defaults; exchange, tier and token discounts differ): Binance regular-user (VIP 0)
  spot 0.10% maker/taker and USD-M futures 0.02% maker / 0.05% taker
  (https://www.binance.com/en/fee/trading).  ``commission_bps`` holds the taker rate because
  a backtest that crosses the spread pays it; maker rates are in the notes.
* **Perpetual margin**: ``margin=0.1`` (10x) is a default; real initial margin depends on the
  exchange, symbol, leverage chosen and notional bracket.  Funding payments (typically every
  8 hours) and liquidation are portfolio-level and not part of these rules.  Contracts are
  linear (USD-margined, ``multiplier`` 1).
"""

from __future__ import annotations

from datetime import UTC
from decimal import Decimal

from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar

SPOT_TAKER_BPS = Decimal(10)
PERP_TAKER_BPS = Decimal(5)
PERP_DEFAULT_MARGIN = Decimal("0.1")

_ALL_DAYS = range(7)


def _decimal(name: str, value: Decimal | str | int) -> Decimal:
    """Exact positive Decimal; floats are rejected because their binary error is not exact."""
    if isinstance(value, float) or isinstance(value, bool):
        raise TypeError(f"{name} must be a Decimal, str or int, not {type(value).__name__}")
    out = Decimal(value)
    if not out.is_finite() or not out > 0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return out


def calendar(name: str = "crypto") -> TradingCalendar:
    return TradingCalendar(name, UTC, (), weekmask=_ALL_DAYS)


def _id(base: str, symbol: str | None) -> str:
    if symbol is None:
        return base
    cleaned = symbol.strip().lower().replace("/", "").replace(":", "").replace(" ", "")
    if not cleaned:
        raise ValueError("symbol must not be empty")
    return f"{base}.{cleaned}"


def spot_for(
    tick: Decimal | str | int,
    lot: Decimal | str | int,
    *,
    symbol: str | None = None,
    taker_bps: Decimal | str | int = SPOT_TAKER_BPS,
) -> MarketRules:
    """Spot rules for one symbol from exchange metadata: ``tick`` is the price increment and
    ``lot`` the quantity step (orders must be multiples of it).  ``symbol`` only names the
    profile (``crypto.spot.btcusdt``); it is not registered."""
    return MarketRules(
        id=_id("crypto.spot", symbol),
        name="Crypto spot" + (f" {symbol}" if symbol else ""),
        currency="USD",
        calendar=calendar("crypto-spot"),
        ticks=TickLadder.flat(_decimal("tick", tick)),
        lot_size=_decimal("lot", lot),
        odd_lot_allowed=False,
        settlement_days=0,
        allow_short=False,
        fees=FeeSchedule(commission_bps=Decimal(taker_bps)),
        order_types=("STOP", "STOP_LIMIT", "POST_ONLY"),
        notes=(
            "24/7 UTC, no price band; tick and lot come from the exchange symbol filters.",
            "Default fee 10 bps taker (Binance VIP 0 spot is 0.10% maker and taker); "
            "https://www.binance.com/en/fee/trading",
        ),
    )


def perpetual_for(
    tick: Decimal | str | int,
    lot: Decimal | str | int,
    *,
    symbol: str | None = None,
    margin: Decimal | str | int = PERP_DEFAULT_MARGIN,
    taker_bps: Decimal | str | int = PERP_TAKER_BPS,
    maker_bps: Decimal | str | int | None = None,
) -> MarketRules:
    """Linear perpetual-swap rules for one symbol; ``margin`` is the initial-margin fraction
    (0.1 = 10x leverage).  ``maker_bps`` charges fills that added liquidity at that rate
    (``None``: the taker rate for every fill)."""
    return MarketRules(
        id=_id("crypto.perp", symbol),
        name="Crypto perpetual" + (f" {symbol}" if symbol else ""),
        currency="USD",
        calendar=calendar("crypto-perp"),
        ticks=TickLadder.flat(_decimal("tick", tick)),
        lot_size=_decimal("lot", lot),
        odd_lot_allowed=False,
        settlement_days=0,
        allow_short=True,
        fees=FeeSchedule(
            commission_bps=Decimal(taker_bps),
            maker_bps=None if maker_bps is None else Decimal(maker_bps),
        ),
        order_types=("STOP", "STOP_LIMIT", "POST_ONLY", "REDUCE_ONLY"),
        multiplier=Decimal(1),
        margin=_decimal("margin", margin),
        notes=(
            "24/7 UTC, no price band; tick and lot come from the exchange symbol filters.",
            "Default fee 5 bps taker (Binance VIP 0 USD-M: 0.02% maker, 0.05% taker); "
            "https://www.binance.com/en/fee/trading",
            "Initial margin 0.1 (10x) is a default; real margin depends on exchange, symbol, "
            "leverage and notional bracket.  Funding (usually every 8h) is not in the rules.",
        ),
    )


def spot() -> MarketRules:
    """The ``crypto.spot`` profile with placeholder tick 0.01 and lot 0.00001."""
    return spot_for("0.01", "0.00001")


def perpetual() -> MarketRules:
    """The ``crypto.perp`` profile with placeholder tick 0.01 and lot 0.001."""
    return perpetual_for("0.01", "0.001")
