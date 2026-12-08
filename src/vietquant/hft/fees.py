"""Fee schedules and funding conventions of Hyperliquid and Binance USDⓈ-M perpetuals.

Everything here is data plus small pure functions (no I/O, no clock): a fee schedule picks a tier
from trailing volume and returns a :class:`~vietquant.hft.asset.FeeModel` for the backtester, and a
:class:`FundingSchedule` is the list of settlements the engine charges positions
(``HftBacktest(..., funding=schedule)``).

Sources (read on **2026-12-08**; venues change fees, so re-read before trusting a number):

* Hyperliquid fees: https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees
  (perps table, staking discounts, maker rebates, fee formula for developers)
* Hyperliquid funding: https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding
* Binance USDⓈ-M fee table (rendered page, USDT and USDC/USD1 columns):
  https://www.binance.com/en/fee/futureFee
* Binance funding rules: https://www.binance.com/en/support/faq/detail/360033525031

Volume rules as each venue defines them:

* **Hyperliquid**: the tier comes from the rolling **14-day weighted volume**,
  ``perps + 2 * spot`` (spot counts double), assessed at the end of each UTC day; a tier needs a
  volume strictly **greater** than its threshold.  Staking HYPE gives a percentage discount on the
  positive rates; maker rebates depend on the *share* of platform maker volume, not on volume.
* **Binance USDⓈ-M**: the tier comes from the **30-day** trade volume of USDⓈ-M **and** COIN-M
  futures (USD equivalent) and a BNB balance (VIP 1 and up need both: "and"); a tier needs a
  volume of **at least** its threshold.  Paying fees in BNB gives a 10% discount.

Funding (both venues): a position pays ``position * price * rate`` per settlement, positive rate
means longs pay shorts, no fee is charged on funding.  Hyperliquid prices the position at the
**oracle** price ("not the mark price"), Binance at the **mark** price.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from vietquant.hft.asset import FeeModel

D = Decimal
_BPS_PER_PERCENT = D(100)
READ_ON = "2026-12-08"

HYPERLIQUID_FEES_URL = "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees"
HYPERLIQUID_FUNDING_URL = "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding"
BINANCE_USDM_FEES_URL = "https://www.binance.com/en/fee/futureFee"
BINANCE_FUNDING_URL = "https://www.binance.com/en/support/faq/detail/360033525031"

NS_PER_HOUR = 3_600 * 1_000_000_000


def _pct(text: str) -> Decimal:
    """``"0.045"`` (percent of notional) to basis points."""
    return D(text) * _BPS_PER_PERCENT


@dataclass(frozen=True, slots=True)
class FeeTier:
    """One row of a fee table.  Rates are basis points of notional; a rebate is negative."""

    name: str
    min_volume: Decimal
    maker_bps: Decimal
    taker_bps: Decimal
    min_bnb: Decimal | None = None

    def fee_model(self) -> FeeModel:
        return FeeModel(maker_bps=self.maker_bps, taker_bps=self.taker_bps)


@dataclass(frozen=True, slots=True)
class FeeSchedule:
    """A venue's tier table with the rule that selects a tier and where it was read."""

    venue: str
    product: str
    source_url: str
    read_on: str
    volume_window_days: int
    volume_rule: str
    strict: bool  # tier needs volume > threshold (True) or >= threshold (False)
    tiers: tuple[FeeTier, ...]
    notes: str = ""

    def pick(
        self, volume: Decimal | int | str, *, bnb_balance: Decimal | int | str | None = None
    ) -> FeeTier:
        """The best tier whose volume (and BNB balance, where the table has one) is met.

        ``bnb_balance=None`` skips the BNB condition (the tier is then the *volume* tier).
        """
        vol = D(volume)
        bnb = None if bnb_balance is None else D(bnb_balance)
        chosen = self.tiers[0]
        for tier in self.tiers:
            if (vol > tier.min_volume) if self.strict else (vol >= tier.min_volume):
                if bnb is not None and tier.min_bnb is not None and bnb < tier.min_bnb:
                    continue
                chosen = tier
        return chosen

    def rows(self) -> list[dict[str, Any]]:
        """The table as plain dicts (docs, JSON reports)."""
        return [
            {
                "tier": t.name,
                "min_volume_usd": str(t.min_volume),
                "maker_bps": str(t.maker_bps),
                "taker_bps": str(t.taker_bps),
                "min_bnb": None if t.min_bnb is None else str(t.min_bnb),
            }
            for t in self.tiers
        ]


# ---- Hyperliquid -----------------------------------------------------------------------------

# "Perps fee tiers", base rate columns.  Tier 0 has no volume condition.
_HL_ROWS = (
    ("0", "0", "0.045", "0.015"),
    ("1", "5000000", "0.040", "0.012"),
    ("2", "25000000", "0.035", "0.008"),
    ("3", "100000000", "0.030", "0.004"),
    ("4", "500000000", "0.028", "0.000"),
    ("5", "2000000000", "0.026", "0.000"),
    ("6", "7000000000", "0.024", "0.000"),
)

HYPERLIQUID_PERP = FeeSchedule(
    venue="HYPERLIQUID",
    product="perp",
    source_url=HYPERLIQUID_FEES_URL,
    read_on=READ_ON,
    volume_window_days=14,
    volume_rule=(
        "14d weighted volume = 14d perps volume + 2 * 14d spot volume; tier needs > threshold"
    ),
    strict=True,
    tiers=tuple(FeeTier(f"tier {n}", D(v), _pct(m), _pct(t)) for n, v, t, m in _HL_ROWS),
    notes=(
        "Base rates; HIP-3 deployer fee scale, growth mode and aligned quote assets change them "
        "(see the 'Fee formula for developers' on the fee page). Fees are assessed at the end of "
        "each UTC day; maker rebates are paid continuously."
    ),
)

# "Staking tiers": HYPE staked (strictly greater) -> discount on the positive rates.
HYPERLIQUID_STAKING: tuple[tuple[str, Decimal, Decimal], ...] = (
    ("wood", D(10), D("0.05")),
    ("bronze", D(100), D("0.10")),
    ("silver", D(1000), D("0.15")),
    ("gold", D(10000), D("0.20")),
    ("platinum", D(100000), D("0.30")),
    ("diamond", D(500000), D("0.40")),
)

# "Maker rebates": share of 14d weighted *maker* volume (fraction, strictly greater) -> maker bps.
HYPERLIQUID_MAKER_REBATES: tuple[tuple[Decimal, Decimal], ...] = (
    (D("0.005"), _pct("-0.001")),
    (D("0.015"), _pct("-0.002")),
    (D("0.030"), _pct("-0.003")),
)


def hyperliquid_fees(
    perp_volume_14d: Decimal | int | str,
    spot_volume_14d: Decimal | int | str = 0,
    *,
    staking: str | Decimal | int | str | None = None,
    hype_staked: Decimal | int | str | None = None,
    maker_volume_share: Decimal | int | str | None = None,
    referral_discount: Decimal | int | str = 0,
) -> FeeTier:
    """Hyperliquid perp fee tier for the trailing 14-day volume.

    ``staking`` is a tier name (``"gold"``) or ``hype_staked`` an amount of HYPE (strictly more than
    the threshold).  ``maker_volume_share`` is your share of platform 14d weighted maker volume as
    a fraction (``0.006`` = 0.6%); above 0.5% / 1.5% / 3.0% the maker rate becomes a rebate of
    0.1 / 0.2 / 0.3 bp.  ``referral_discount`` (a fraction, ``0.04`` = 4%) multiplies the *positive*
    maker rate and the taker rate as in the developer formula of the fee page; the discount amount
    is on the referral page, which was not read, so it is an input here.  Rates are computed
    exactly (the published table shows them rounded to four decimals of a percent).
    """
    weighted = D(perp_volume_14d) + 2 * D(spot_volume_14d)
    base = HYPERLIQUID_PERP.pick(weighted)
    discount = D(0)
    if staking is not None and hype_staked is not None:
        raise ValueError("pass staking or hype_staked, not both")
    if hype_staked is not None:
        for _, threshold, d in HYPERLIQUID_STAKING:
            if D(hype_staked) > threshold:
                discount = d
    elif staking is not None:
        name = str(staking).lower()
        matches = [d for n, _, d in HYPERLIQUID_STAKING if n == name]
        if not matches:
            raise ValueError(
                f"unknown staking tier {staking!r}; use {[n for n, _, _ in HYPERLIQUID_STAKING]}"
            )
        discount = matches[0]
    ref = D(referral_discount)
    if not 0 <= ref < 1:
        raise ValueError("referral_discount must be in [0, 1)")
    maker = base.maker_bps * (1 - discount) * (1 - ref)
    taker = base.taker_bps * (1 - discount) * (1 - ref)
    if maker_volume_share is not None:
        share = D(maker_volume_share)
        for threshold, bps in HYPERLIQUID_MAKER_REBATES:
            if share > threshold and bps < maker:
                maker = bps
    label = base.name + (f", staking -{discount * 100:.0f}%" if discount else "")
    return FeeTier(label, base.min_volume, maker, taker)


# ---- Binance USDⓈ-M --------------------------------------------------------------------------

# (level, 30d volume >=, BNB >=, USDT maker/taker, USDT with BNB 10% off, USDC/USD1 maker/taker,
# USDC/USD1 with BNB 10% off); percent of notional, as printed on the fee page.  The USDC/USD1
# columns are the *promotional* rates shown on the page ("0 maker fee and up to 50% discounts on
# taker fees ... during the Promotion Period"), the standard rates (struck through on the page)
# equal the USDT column.
_BN_ROWS = (
    ("Regular", "0", "0", "0.0200/0.0500", "0.0180/0.0450", "0.0000/0.0400", "0.0000/0.0360"),
    ("VIP 1", "5000000", "5", "0.0180/0.0500", "0.0162/0.0450", "0.0000/0.0400", "0.0000/0.0360"),
    ("VIP 2", "10000000", "25", "0.0160/0.0400", "0.0144/0.0360", "0.0000/0.0320", "0.0000/0.0288"),
    (
        "VIP 3",
        "50000000",
        "100",
        "0.0120/0.0320",
        "0.0108/0.0288",
        "0.0000/0.0256",
        "0.0000/0.0230",
    ),
    (
        "VIP 4",
        "600000000",
        "500",
        "0.0100/0.0300",
        "0.0090/0.0270",
        "0.0000/0.0165",
        "0.0000/0.0149",
    ),
    (
        "VIP 5",
        "1000000000",
        "1000",
        "0.0080/0.0270",
        "0.0072/0.0243",
        "0.0000/0.0149",
        "0.0000/0.0134",
    ),
    (
        "VIP 6",
        "2500000000",
        "1750",
        "0.0060/0.0250",
        "0.0054/0.0225",
        "0.0000/0.0138",
        "0.0000/0.0124",
    ),
    (
        "VIP 7",
        "5000000000",
        "3000",
        "0.0040/0.0220",
        "0.0036/0.0198",
        "0.0000/0.0121",
        "0.0000/0.0109",
    ),
    (
        "VIP 8",
        "12500000000",
        "4500",
        "0.0020/0.0200",
        "0.0018/0.0180",
        "0.0000/0.0110",
        "0.0000/0.0099",
    ),
    (
        "VIP 9",
        "25000000000",
        "5500",
        "0.0000/0.0170",
        "0.0000/0.0153",
        "0.0000/0.0094",
        "0.0000/0.0084",
    ),
)


def _mt(text: str) -> tuple[Decimal, Decimal]:
    maker, taker = text.split("/")
    return _pct(maker), _pct(taker)


def _binance(column: int, product: str, notes: str) -> FeeSchedule:
    tiers = []
    for row in _BN_ROWS:
        maker, taker = _mt(row[column])
        tiers.append(FeeTier(row[0], D(row[1]), maker, taker, D(row[2])))
    return FeeSchedule(
        venue="BINANCE_USDM",
        product=product,
        source_url=BINANCE_USDM_FEES_URL,
        read_on=READ_ON,
        volume_window_days=30,
        volume_rule=(
            "30d trade volume of USDⓈ-M and COIN-M futures in USD; VIP tiers need volume >= the "
            "threshold and a BNB balance >= the threshold, the regular tier needs neither"
        ),
        strict=False,
        tiers=tuple(tiers),
        notes=notes,
    )


BINANCE_USDM_USDT = _binance(3, "USDT-margined", "Standard rates of USDT-quoted perpetuals.")
BINANCE_USDM_USDT_BNB = _binance(
    4, "USDT-margined, fees paid in BNB (10% off)", "BNB 10% off column."
)
_PROMO = (
    "Promotional rates of USDC/USD1-quoted perpetuals as printed on the page (0 maker, discounted "
    "taker, 'during the Promotion Period', no end date given); the standard rates equal the USDT "
    "column."
)
BINANCE_USDM_USDC = _binance(5, "USDC/USD1-quoted (promotion)", _PROMO)
BINANCE_USDM_USDC_BNB = _binance(6, "USDC/USD1-quoted (promotion), fees paid in BNB", _PROMO)


def binance_usdm_fees(
    volume_30d: Decimal | int | str,
    *,
    bnb_balance: Decimal | int | str | None = None,
    quote: str = "USDT",
    pay_fees_in_bnb: bool = False,
) -> FeeTier:
    """Binance USDⓈ-M fee tier for the 30-day futures volume (USDⓈ-M plus COIN-M, USD).

    ``quote`` is ``"USDT"`` (standard) or ``"USDC"`` (also USD1; the promotional column).  Without
    ``bnb_balance`` only the volume condition is applied.
    """
    key = quote.upper()
    if key == "USD1":
        key = "USDC"
    if key not in ("USDT", "USDC"):
        raise ValueError("quote must be USDT, USDC or USD1")
    table = {
        ("USDT", False): BINANCE_USDM_USDT,
        ("USDT", True): BINANCE_USDM_USDT_BNB,
        ("USDC", False): BINANCE_USDM_USDC,
        ("USDC", True): BINANCE_USDM_USDC_BNB,
    }[(key, pay_fees_in_bnb)]
    return table.pick(volume_30d, bnb_balance=bnb_balance)


# ---- selection by venue name --------------------------------------------------------------------

SCHEDULES: dict[str, tuple[FeeSchedule, ...]] = {
    "HYPERLIQUID": (HYPERLIQUID_PERP,),
    "BINANCE_USDM": (
        BINANCE_USDM_USDT,
        BINANCE_USDM_USDT_BNB,
        BINANCE_USDM_USDC,
        BINANCE_USDM_USDC_BNB,
    ),
}


def _venue_key(venue: str) -> str:
    key = venue.upper().replace("-", "_")
    return {"BINANCE": "BINANCE_USDM", "HL": "HYPERLIQUID"}.get(key, key)


def fee_tier(venue: str, volume: Decimal | int | str = 0, **options: Any) -> FeeTier:
    """Tier of ``venue`` (``"hyperliquid"`` or ``"binance-usdm"``) for the trailing ``volume``.

    ``options`` go to :func:`hyperliquid_fees` (``spot_volume_14d``, ``staking``, ...) or
    :func:`binance_usdm_fees` (``bnb_balance``, ``quote``, ``pay_fees_in_bnb``).
    """
    key = _venue_key(venue)
    if key == "HYPERLIQUID":
        return hyperliquid_fees(volume, **options)
    if key == "BINANCE_USDM":
        return binance_usdm_fees(volume, **options)
    raise ValueError(f"unknown venue {venue!r}; use hyperliquid or binance-usdm")


def fee_model(venue: str, volume: Decimal | int | str = 0, **options: Any) -> FeeModel:
    """The :class:`FeeModel` for ``HftBacktest(fees=...)`` at the tier :func:`fee_tier` picks."""
    return fee_tier(venue, volume, **options).fee_model()


def tier_table(venue: str) -> list[dict[str, Any]]:
    """Every table of ``venue`` as rows with its source URL and the date it was read."""
    out: list[dict[str, Any]] = []
    for schedule in SCHEDULES[_venue_key(venue)]:
        out.append(
            {
                "product": schedule.product,
                "source_url": schedule.source_url,
                "read_on": schedule.read_on,
                "volume_rule": schedule.volume_rule,
                "rows": schedule.rows(),
            }
        )
    return out


# ---- funding ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FundingConvention:
    """How a venue settles funding.

    ``price_basis`` is the :class:`~vietquant.runtime.events.FundingEvent` field that prices the
    position (``"index"`` for Hyperliquid's oracle price, ``"mark"`` for Binance), the other one is
    the fallback.  ``interval_ns`` is the default interval used to infer the next settlement time
    of a predicted event that does not carry ``next_funding_ns`` (settlements fall on multiples
    of the interval since the epoch: hourly on Hyperliquid, 00:00/08:00/16:00 UTC on Binance).
    """

    venue: str
    price_basis: str
    interval_ns: int
    source_url: str
    read_on: str = READ_ON
    rule: str = ""


HYPERLIQUID_FUNDING = FundingConvention(
    "HYPERLIQUID",
    "index",
    NS_PER_HOUR,
    HYPERLIQUID_FUNDING_URL,
    rule=(
        "paid every hour at one eighth of the 8h rate; payment = position_size * oracle_price * "
        "funding_rate, 'the spot oracle price ... not the mark price'; positive rate: longs pay "
        "shorts; capped at 0.5%/hour; no fee on funding"
    ),
)
BINANCE_USDM_FUNDING = FundingConvention(
    "BINANCE_USDM",
    "mark",
    8 * NS_PER_HOUR,
    BINANCE_FUNDING_URL,
    rule=(
        "default every 8h at 00:00/08:00/16:00 UTC (a contract may use another interval, e.g. "
        "1h); funding amount = nominal value of positions (mark price * size) * funding rate; "
        "positive rate: longs pay shorts; only positions open at the funding time pay (the "
        "actual transfer may lag by up to 15 s); no fee on funding"
    ),
)
FUNDING_CONVENTIONS = {"HYPERLIQUID": HYPERLIQUID_FUNDING, "BINANCE_USDM": BINANCE_USDM_FUNDING}


def funding_convention(venue: str | FundingConvention) -> FundingConvention:
    if isinstance(venue, FundingConvention):
        return venue
    key = _venue_key(venue)
    if key not in FUNDING_CONVENTIONS:
        raise ValueError(f"unknown venue {venue!r}; use hyperliquid or binance-usdm")
    return FUNDING_CONVENTIONS[key]


@dataclass(frozen=True, slots=True)
class FundingPoint:
    """One settlement: at ``ts`` (ns) a position pays ``position * price * rate``.

    ``price`` ``None`` means "use the book mid at ``ts``".  ``settled`` is false for a point built
    from a predicted rate (the rate the venue showed before the settlement).
    """

    ts: int
    rate: Decimal
    price: Decimal | None = None
    settled: bool = True


@dataclass(frozen=True, slots=True)
class FundingSchedule:
    """Time-ordered settlements for one instrument."""

    points: tuple[FundingPoint, ...] = field(default_factory=tuple)
    convention: FundingConvention | None = None

    def __post_init__(self) -> None:
        pts = tuple(sorted(self.points, key=lambda p: p.ts))
        object.__setattr__(self, "points", pts)

    def __len__(self) -> int:
        return len(self.points)

    @classmethod
    def from_points(
        cls,
        points: Iterable[Sequence[Any]],
        convention: str | FundingConvention | None = None,
    ) -> FundingSchedule:
        """``(ts_ns, rate[, price])`` rows, all settled."""
        out = []
        for row in points:
            price = D(str(row[2])) if len(row) > 2 and row[2] is not None else None
            out.append(FundingPoint(int(row[0]), D(str(row[1])), price, True))
        return cls(tuple(out), None if convention is None else funding_convention(convention))

    @classmethod
    def from_events(
        cls,
        events: Iterable[Any],
        convention: str | FundingConvention,
        *,
        instrument: str | None = None,
    ) -> FundingSchedule:
        """Settlements from :class:`~vietquant.runtime.events.FundingEvent` s.

        A ``settled`` event is a rate that was paid: one point at its ``ts_event``.  An unsettled
        event is the venue's current (predicted) rate; the rate shown last before a settlement
        time is the one charged there, so the *last* predicted event of each ``next_funding_ns``
        (or of each inferred boundary when the event does not carry it) becomes a point.  A
        predicted point is dropped when a settled event lies within half an interval of it.
        Events of other instruments are skipped when ``instrument`` is given.
        """
        conv = funding_convention(convention)
        settled: list[FundingPoint] = []
        predicted: dict[int, FundingPoint] = {}
        interval_of: dict[int, int] = {}
        for e in sorted(events, key=lambda ev: (ev.ts_event, ev.ts_init)):
            if getattr(e, "kind", "") != "funding":
                continue
            if instrument is not None and e.instrument != instrument:
                continue
            price = _price(e, conv.price_basis)
            if e.settled:
                settled.append(FundingPoint(e.ts_event, e.rate, price, True))
                continue
            interval = e.interval_ns or conv.interval_ns
            due = e.next_funding_ns or (e.ts_event // interval + 1) * interval
            if e.ts_event > due:
                continue  # stale announcement of a settlement that already passed
            predicted[due] = FundingPoint(due, e.rate, price, False)
            interval_of[due] = interval
        points = list(settled)
        for due, point in predicted.items():
            half = interval_of[due] // 2
            if not any(abs(s.ts - due) <= half for s in settled):
                points.append(point)
        return cls(tuple(points), conv)


def _price(event: Any, basis: str) -> Decimal | None:
    first, second = (
        (event.index_price, event.mark_price)
        if basis == "index"
        else (event.mark_price, event.index_price)
    )
    return first if first is not None else second
