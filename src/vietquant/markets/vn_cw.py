"""Vietnamese covered warrants (CW, HOSE): daily price limits and pricing helpers.

**Limits.**  HOSE rulebook, Feb 2026, section 7 (:data:`SOURCES` ``hose_rules``) and Decision
22/QD-HDTV of the Vietnam Exchange of 2025-04-18, art. 30(2)(b) (``sgdcvn_qd22``; the same
wording is in Decision 17/QD-HDTV of 2022-03-31) give the daily limits of a *call* covered warrant
on a share, on the first trading day and on every other day alike (so there is no wide first-day
band), from the underlying stock's limits and the conversion ratio ``N`` (``N`` warrants convert
into one share; the rulebook writes the factor as ``1 / ratio``)::

    ceiling = reference_cw + (ceiling_underlying - reference_underlying) / N
    floor   = reference_cw - (reference_underlying - floor_underlying) / N

and a floor at or below zero becomes the smallest tick (art. 30(2)(b)).  :class:`WarrantBand`
implements those formulas for calls.  **Put warrants:** Circular 122/2025/TT-BTC art. 3(1)
(``tt122_2025``, effective 2026-02-06, replacing 107/2016/TT-BTC) allows only call warrants, and
no exchange text gives a put limit formula; the mirror below (a fall in the underlying raises the
warrant) is therefore an assumption for what-if work, **[unverified]** and configurable::

    ceiling = reference_cw + (reference_underlying - floor_underlying) / N
    floor   = reference_cw - (ceiling_underlying - reference_underlying) / N

The underlying's own limits use its band (default +-7%) and tick ladder.  The CW tick is 10 VND
at every price (annex III 1.2 of Decision 22, HOSE rulebook section 5).  Results are rounded
*inward* to that tick: art. 30(1) states the round-down of the ceiling and round-up of the floor
for stocks, closed-end funds and ETFs and does not name warrants, so applying it to warrants is
**[unverified]**.  The warrant limit moves by ``|underlying move| / N``, so it never exceeds the
underlying limit move scaled by the ratio.  CW lot sizes follow the stock rules (board lot 100,
max 500,000 per order, odd lot 1-99; annex III 1.1).

**Pricing.**  A European warrant on one share is worth the Black-Scholes price divided by ``N``
(:func:`cw_theoretical`, using :func:`vietquant.derivatives.pricing.bs_price`, floats):
``C_cw = BS(S, K, T, r, sigma, q) / N`` and by put-call parity
``C_cw - P_cw = (S e^{-qT} - K e^{-rT}) / N``.  Also here: intrinsic value, break-even, gearing
and effective gearing (``gearing x |delta|``), premium and the cash-settlement payoff.
**Settlement** is in cash at the arithmetic mean of the underlying's closes over the five trading
days before expiry, the expiry day excluded (Circular 122/2025/TT-BTC art. 12(1):
:func:`cw_settlement_price`).  The formulas above are textbook definitions, not issuer terms: an
issuer's market-making quotes are **[unverified]** and not modelled.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from vietquant.derivatives.pricing import Kind, bs_delta, bs_price
from vietquant.markets.base import MarketRules, PriceBand, TickLadder
from vietquant.markets.vn import (
    HOSE_ETF_TICKS,
    HOSE_STOCK_TICKS,
    VNPriceBand,
    hose,
)
from vietquant.markets.vn import (
    SOURCES as VN_SOURCES,
)

SOURCES: dict[str, str] = {
    "hose_rules": VN_SOURCES["hose_rules"],
    "sgdcvn_qd22": (
        "https://dulieuphapluat.vn/van-ban/van-ban-moi/quyet-dinh-22qd-hdtv-nam-2025-ve-quy-che-"
        "niem-yet-va-giao-dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-"
        "hanh-1222606.html"
    ),  # SGDCKVN Decision 22/QD-HDTV, 2025-04-18, art. 30(2)(b), annex III 1.1-1.2
    "tt122_2025": "https://lawplayer.com/vn/act/vn-vbpl-185863",
    # MoF Circular 122/2025/TT-BTC, 2025-12-22, effective 2026-02-06, replaces 107/2016/TT-BTC
}

#: Trading days before expiry whose closes the settlement price averages.
CW_SETTLEMENT_DAYS = 5

CW_ID = "vn.hose.cw"
_CALL, _PUT = "call", "put"


def _kind(kind: str) -> str:
    if kind not in (_CALL, _PUT):
        raise ValueError("kind must be 'call' or 'put'")
    return kind


@dataclass(frozen=True, slots=True)
class WarrantBand(PriceBand):
    """Daily band of a covered warrant derived from its underlying (see the module docstring).

    ``pct`` is the underlying's band (0.07 for HOSE stocks), ``underlying_ticks`` its tick
    ladder, ``conversion_ratio`` the number of warrants per share and ``underlying_reference``
    the underlying's reference price of the day (set it with :meth:`with_underlying`).
    """

    conversion_ratio: Decimal = Decimal(1)
    kind: str = _CALL
    underlying_ticks: TickLadder = HOSE_STOCK_TICKS
    underlying_reference: Decimal | None = None

    def __post_init__(self) -> None:
        PriceBand.__post_init__(self)
        _kind(self.kind)
        if not self.conversion_ratio > 0:
            raise ValueError("conversion_ratio must be positive")

    def with_underlying(self, underlying_reference: Decimal) -> WarrantBand:
        """This band for a day on which the underlying's reference price is given."""
        return replace(self, underlying_reference=Decimal(underlying_reference))

    def limits(self, reference: Decimal, ladder: TickLadder) -> tuple[Decimal, Decimal]:
        if self.underlying_reference is None:
            raise ValueError("underlying_reference is not set: use band.with_underlying(price)")
        if not reference > 0:
            raise ValueError("reference price must be positive")
        u_floor, u_ceiling = VNPriceBand(self.pct).limits(
            self.underlying_reference, self.underlying_ticks
        )
        up = (u_ceiling - self.underlying_reference) / self.conversion_ratio
        down = (self.underlying_reference - u_floor) / self.conversion_ratio
        if self.kind == _PUT:
            up, down = down, up
        raw_ceiling, raw_floor = reference + up, reference - down
        tick = ladder.tick(reference)
        ceiling = (raw_ceiling / tick).to_integral_value(rounding=ROUND_FLOOR) * tick
        floor = (raw_floor / tick).to_integral_value(rounding=ROUND_CEILING) * tick
        return max(floor, tick), max(ceiling, reference)


def warrant_limits(
    reference: Decimal | int | str,
    underlying_reference: Decimal | int | str,
    conversion_ratio: Decimal | int | str,
    *,
    kind: str = _CALL,
    underlying_band_pct: Decimal | str = Decimal("0.07"),
    underlying_ticks: TickLadder = HOSE_STOCK_TICKS,
) -> tuple[Decimal, Decimal]:
    """``(floor, ceiling)`` of a covered warrant for the day (module docstring formulas)."""
    band = WarrantBand(
        Decimal(underlying_band_pct),
        Decimal(conversion_ratio),
        kind,
        underlying_ticks,
        Decimal(underlying_reference),
    )
    return band.limits(Decimal(reference), HOSE_ETF_TICKS)


def hose_cw(
    conversion_ratio: Decimal | int | str,
    *,
    kind: str = _CALL,
    underlying_band_pct: Decimal | str = Decimal("0.07"),
    underlying_ticks: TickLadder = HOSE_STOCK_TICKS,
) -> MarketRules:
    """Rules of one covered warrant: HOSE trading rules, tick 10 VND, :class:`WarrantBand`.

    The band needs the underlying's daily reference price: call
    ``dataclasses.replace(rules, band=rules.band.with_underlying(price))`` (or use
    :func:`warrant_limits`) before :meth:`MarketRules.limits` / ``check_order``.  There is no
    wide first-day band for warrants in the sources read, so ``wide_band`` is ``None``.  The id
    is ``vn.hose.cw``; because the profile depends on the warrant's terms it is not in the
    ``get_market`` registry.
    """
    band = WarrantBand(
        Decimal(underlying_band_pct), Decimal(conversion_ratio), kind, underlying_ticks
    )
    return replace(
        hose(),
        id=CW_ID,
        name="HOSE (Ho Chi Minh Stock Exchange) covered warrants",
        ticks=HOSE_ETF_TICKS,
        band=band,
        wide_band=None,
        wide_band_after_days=None,
        notes=(
            f"HOSE rulebook summary (Feb 2026), covered-warrant rows: {SOURCES['hose_rules']}; "
            f"Decision 22/QD-HDTV art. 30(2)(b): {SOURCES['sgdcvn_qd22']}",
            "Limits derive from the underlying's move divided by the conversion ratio (call "
            "warrants: the only type the rules allow, Circular 122/2025/TT-BTC art. 3(1)); tick "
            "10 VND at all prices; put limits mirror the call formula [unverified].",
            "Issuer market making is not modelled; the settlement price is the mean of the five "
            "closes before expiry (cw_settlement_price).",
        ),
    )


# --- pricing -------------------------------------------------------------------------------------


def _check_ratio(ratio: float) -> None:
    if not (math.isfinite(ratio) and ratio > 0):
        raise ValueError("ratio must be positive and finite")


def cw_theoretical(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    ratio: float,
    *,
    q: float = 0.0,
    kind: Kind = "call",
) -> float:
    """Black-Scholes value of one warrant: ``BS(s, k, t, r, sigma, q) / ratio``."""
    _check_ratio(ratio)
    return bs_price(s, k, t, r, sigma, q, kind) / ratio


def cw_intrinsic(s: float, k: float, ratio: float, *, kind: Kind = "call") -> float:
    """``max(s - k, 0) / ratio`` for a call, ``max(k - s, 0) / ratio`` for a put."""
    _check_ratio(ratio)
    return (max(s - k, 0.0) if _kind(kind) == _CALL else max(k - s, 0.0)) / ratio


def cw_break_even(k: float, cw_price: float, ratio: float, *, kind: Kind = "call") -> float:
    """Underlying price at which exercising returns the premium paid:
    ``k + cw_price * ratio`` (call) or ``k - cw_price * ratio`` (put)."""
    _check_ratio(ratio)
    return k + cw_price * ratio if _kind(kind) == _CALL else k - cw_price * ratio


def cw_premium(s: float, k: float, cw_price: float, ratio: float, *, kind: Kind = "call") -> float:
    """Break-even premium: how far the underlying must move to break even, as a fraction of
    ``s`` (positive = needs a favourable move): ``(BE - s) / s`` for a call, ``(s - BE) / s`` for
    a put."""
    be = cw_break_even(k, cw_price, ratio, kind=kind)
    return (be - s) / s if kind == _CALL else (s - be) / s


def cw_gearing(s: float, cw_price: float, ratio: float) -> float:
    """Gearing ``s / (ratio * cw_price)``: underlying value controlled per unit of premium."""
    _check_ratio(ratio)
    if not cw_price > 0:
        raise ValueError("cw_price must be positive")
    return s / (ratio * cw_price)


def cw_effective_gearing(
    s: float,
    k: float,
    t: float,
    r: float,
    sigma: float,
    ratio: float,
    cw_price: float,
    *,
    q: float = 0.0,
    kind: Kind = "call",
) -> float:
    """Effective gearing ``gearing x |delta|`` with the Black-Scholes delta: the % move of the
    warrant per 1% move of the underlying."""
    return cw_gearing(s, cw_price, ratio) * abs(bs_delta(s, k, t, r, sigma, q, kind))


def cw_cash_settlement(
    settlement_price: float, k: float, ratio: float, *, kind: Kind = "call"
) -> float:
    """Cash paid per warrant at maturity: ``cw_intrinsic`` at the settlement price
    (:func:`cw_settlement_price`; Circular 122/2025/TT-BTC art. 12: cash settlement)."""
    return cw_intrinsic(settlement_price, k, ratio, kind=kind)


def cw_settlement_price(closes: Sequence[Decimal | int | float | str]) -> Decimal:
    """Settlement price of a covered warrant: the arithmetic mean of the underlying's closing
    prices over the :data:`CW_SETTLEMENT_DAYS` trading days before the expiry day (the expiry
    day itself excluded).

    Circular 122/2025/TT-BTC art. 12(1) (effective 2026-02-06), and the SSC's covered-warrant Q&A
    for the earlier Circular 107/2016/TT-BTC.  ``closes`` must be exactly that many prices; when
    the underlying went ex-rights inside the window the circular says the closes before the ex
    date are adjusted accordingly: do that adjustment before calling (the factor depends on
    the corporate action).  The result is not rounded: the circular states no rounding rule
    **[unverified]**.
    """
    if len(closes) != CW_SETTLEMENT_DAYS:
        raise ValueError(f"closes must hold the {CW_SETTLEMENT_DAYS} closes before expiry")
    values = [Decimal(str(c)) if isinstance(c, float) else Decimal(c) for c in closes]
    if any(not v.is_finite() or v <= 0 for v in values):
        raise ValueError("closes must be positive and finite")
    return sum(values, Decimal(0)) / CW_SETTLEMENT_DAYS


__all__ = [
    "CW_ID",
    "CW_SETTLEMENT_DAYS",
    "SOURCES",
    "WarrantBand",
    "cw_break_even",
    "cw_cash_settlement",
    "cw_effective_gearing",
    "cw_gearing",
    "cw_intrinsic",
    "cw_premium",
    "cw_settlement_price",
    "cw_theoretical",
    "hose_cw",
    "warrant_limits",
]
