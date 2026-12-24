"""Transaction-cost, slippage and bar-level execution models.

``BarExecutionModel`` decides whether and at what price an order trades inside a
single OHLCV bar.  Fill timestamps are the bar close time (``bar.ts_ns``); prices
never leave the bar's ``[low, high]`` range.
"""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from typing import Protocol

from vietquant.core.domain import (
    NS_PER_DAY,
    Bar,
    Fill,
    Instrument,
    Liquidity,
    Order,
    OrderType,
    Side,
    TimeInForce,
)
from vietquant.markets.base import MarketRules, TickLadder

_ZERO = Decimal(0)
_ONE = Decimal(1)
_VOLUME_QUANTUM = Decimal("1e-9")
_BPS = Decimal(10_000)
# The same precision at import and during a bar run, independent of notebook settings.
BAR_CONTEXT = Context(
    prec=28,
    rounding=ROUND_HALF_EVEN,
    Emin=-999999,
    Emax=999999,
    traps=[InvalidOperation, DivisionByZero, Overflow],
)
with localcontext(BAR_CONTEXT):
    _PARKINSON = 2 * Decimal(2).ln().sqrt()


def _nonnegative(value: Decimal, name: str) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
        raise ValueError(f"{name} must be a nonnegative finite Decimal")
    return value


class CostModel(Protocol):
    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        """Nonnegative cash fee in the quote currency for a fill of ``quantity > 0``."""
        ...


@dataclass(frozen=True, slots=True)
class ZeroCost:
    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        return _ZERO


@dataclass(frozen=True, slots=True)
class BpsCommission:
    """``bps`` of traded notional, at least ``minimum`` per fill."""

    bps: Decimal
    minimum: Decimal = _ZERO

    def __post_init__(self) -> None:
        _nonnegative(self.bps, "bps")
        _nonnegative(self.minimum, "minimum")

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        return max(instrument.notional(price, quantity) * self.bps / _BPS, self.minimum)


@dataclass(frozen=True, slots=True)
class PerUnitCommission:
    """``per_unit`` per unit of quantity, at least ``minimum`` per fill."""

    per_unit: Decimal
    minimum: Decimal = _ZERO

    def __post_init__(self) -> None:
        _nonnegative(self.per_unit, "per_unit")
        _nonnegative(self.minimum, "minimum")

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        return max(quantity * self.per_unit, self.minimum)


@dataclass(frozen=True, slots=True)
class SellTax:
    """Transaction tax of ``bps`` on the notional of sales only."""

    bps: Decimal

    def __post_init__(self) -> None:
        _nonnegative(self.bps, "bps")

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        if side is Side.BUY:
            return _ZERO
        return instrument.notional(price, quantity) * self.bps / _BPS


class CompositeCost:
    """Sum of several cost models."""

    __slots__ = ("models",)

    def __init__(self, *models: CostModel) -> None:
        self.models = models

    def fee(self, instrument: Instrument, side: Side, quantity: Decimal, price: Decimal) -> Decimal:
        return sum((m.fee(instrument, side, quantity, price) for m in self.models), _ZERO)


class MarketFees:
    """Per-symbol venue fee schedules (``MarketRules.fees``); other symbols pay ``fallback``.

    ``rules`` is read on every fill, so a mapping that resolves the rules in force on the current
    date (the engine's dated rulebooks) makes fees follow the rule version."""

    __slots__ = ("fallback", "rules")

    def __init__(self, rules: Mapping[str, MarketRules], fallback: CostModel) -> None:
        self.rules = rules
        self.fallback = fallback

    liquidity_aware = True  # the bar model passes the fill's liquidity (maker_bps applies)

    def fee(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        price: Decimal,
        liquidity: Liquidity | None = None,
    ) -> Decimal:
        rules = self.rules.get(instrument.symbol)
        if rules is None:
            return self.fallback.fee(instrument, side, quantity, price)
        return rules.fees.fee(
            side, quantity, price, instrument.multiplier, maker=liquidity is Liquidity.MAKER
        )


@dataclass(frozen=True, slots=True)
class SyntheticFill(Fill):
    """A fill the venue imposes (a delisting liquidation).  Unlike an execution it may be priced
    at zero: a total loss."""

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("symbol must be a non-empty string")
        if not isinstance(self.quantity, Decimal) or not self.quantity > 0:
            raise ValueError("quantity must be a positive Decimal")
        if not isinstance(self.price, Decimal) or not self.price.is_finite() or self.price < 0:
            raise ValueError("price must be a nonnegative finite Decimal")
        if not isinstance(self.fee, Decimal) or not self.fee.is_finite() or self.fee < 0:
            raise ValueError("fee must be a nonnegative finite Decimal")


class SlippageModel(Protocol):
    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        """Adverse execution price on the tick grid and inside ``[bar.low, bar.high]``."""
        ...


@dataclass(frozen=True, slots=True)
class LadderInstrument(Instrument):
    """``instrument`` priced on a venue's tick ladder: ``round_price``, ``tick_at`` and
    ``shift_price`` use the step in force at the price (HOSE: 10 / 50 / 100 VND by price band),
    not the flat ``tick_size`` that sizes orders.  Both engines hand it to the fill models of
    symbols with market rules (strategies get it from ``Context.priced``), so slippage, trailing
    levels, volume profiles and ``TouchFill`` never produce an off-ladder price.  ``board_lot``
    is the venue's board lot: a partial fill of an order of at least one board lot is cut to a
    multiple of it (an odd-lot remainder below it trades in any size)."""

    ladder: TickLadder | None = None
    board_lot: Decimal | None = None

    def round_price(self, price: Decimal, side: Side | None = None) -> Decimal:
        assert self.ladder is not None
        return self.ladder.round(price, side)

    def tick_at(self, price: Decimal) -> Decimal:
        assert self.ladder is not None
        return self.ladder.tick(price)

    def shift_price(self, price: Decimal, ticks: Decimal | int) -> Decimal:
        assert self.ladder is not None
        return self.ladder.shift(price, ticks)


def on_ladder(
    instrument: Instrument, ladder: TickLadder, board_lot: Decimal | None = None
) -> LadderInstrument:
    """``instrument`` with prices snapped to ``ladder`` (see :class:`LadderInstrument`)."""
    return LadderInstrument(
        instrument.symbol,
        instrument.asset_class,
        instrument.currency,
        instrument.tick_size,
        instrument.lot_size,
        instrument.multiplier,
        instrument.venue,
        ladder,
        board_lot,
    )


def _partial(instrument: Instrument, room: Decimal, remaining: Decimal) -> Decimal:
    """Largest fillable quantity within ``room``: whole instrument lots and, while ``remaining``
    is at least one board lot, whole board lots."""
    quantity = instrument.round_quantity(room)
    lot = getattr(instrument, "board_lot", None)
    if lot is not None and remaining >= lot:
        quantity = (quantity / lot).to_integral_value(rounding=ROUND_FLOOR) * lot
    return quantity


def _adverse(instrument: Instrument, side: Side, raw: Decimal, bar: Bar) -> Decimal:
    # round_price rounds buys down / sells up (passive); the adverse direction is the opposite.
    snapped = instrument.round_price(raw, side.opposite)
    return min(max(snapped, bar.low), bar.high)


@dataclass(frozen=True, slots=True)
class NoSlippage:
    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        return _adverse(instrument, side, reference_price, bar)


@dataclass(frozen=True, slots=True)
class FixedBpsSlippage:
    bps: Decimal

    def __post_init__(self) -> None:
        _nonnegative(self.bps, "bps")

    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        raw = reference_price * (1 + side.sign * self.bps / _BPS)
        return _adverse(instrument, side, raw, bar)


@dataclass(frozen=True, slots=True)
class SquareRootImpact:
    """Impact ``coefficient * sigma * sqrt(quantity / bar volume)``.

    ``sigma`` is the bar's own Parkinson range volatility; participation is capped at 1
    (a zero-volume bar counts as full participation).
    """

    coefficient: Decimal = Decimal("0.1")

    def __post_init__(self) -> None:
        _nonnegative(self.coefficient, "coefficient")

    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        sigma = (bar.high / bar.low).ln() / _PARKINSON
        participation = min(Decimal(1), quantity / bar.volume) if bar.volume else Decimal(1)
        impact = self.coefficient * sigma * participation.sqrt()
        return _adverse(instrument, side, reference_price * (1 + side.sign * impact), bar)


def _share(quantity: Decimal, volume: Decimal) -> Decimal:
    """Participation ``quantity / volume`` capped at 1; a zero-volume bar counts as 1."""
    return min(_ONE, quantity / volume) if volume else _ONE


def _unit_uniform(seed: int, *key: object) -> float:
    """Deterministic uniform draw in ``(0, 1)`` from ``(seed, key)``: independent of call order."""
    digest = hashlib.blake2b(repr((seed, *key)).encode(), digest_size=8).digest()
    return (int.from_bytes(digest, "big") + 0.5) / 2.0**64


@dataclass(frozen=True, slots=True)
class FixedSpreadSlippage:
    """Fill at the reference price plus half the spread against the order (zipline
    ``FixedSlippage``): ``spread`` in price units plus ``spread_bps`` of the reference."""

    spread: Decimal = _ZERO
    spread_bps: Decimal = _ZERO

    def __post_init__(self) -> None:
        _nonnegative(self.spread, "spread")
        _nonnegative(self.spread_bps, "spread_bps")

    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        half = (self.spread + reference_price * self.spread_bps / _BPS) / 2
        return _adverse(instrument, side, reference_price + side.sign * half, bar)


@dataclass(frozen=True, slots=True)
class VolumeShareSlippage:
    """zipline ``VolumeShareSlippage``: ``price * (1 +/- price_impact * share**2)`` with
    ``share = min(quantity / bar volume, volume_limit)`` (a zero-volume bar counts as
    ``volume_limit``).  Use ``max_participation`` to also cap the filled size."""

    volume_limit: Decimal = Decimal("0.025")
    price_impact: Decimal = Decimal("0.1")

    def __post_init__(self) -> None:
        if not _ZERO < self.volume_limit <= 1:
            raise ValueError("volume_limit must lie in (0, 1]")
        _nonnegative(self.price_impact, "price_impact")

    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        share = min(quantity / bar.volume, self.volume_limit) if bar.volume else self.volume_limit
        raw = reference_price * (1 + side.sign * self.price_impact * share * share)
        return _adverse(instrument, side, raw, bar)


@dataclass(frozen=True, slots=True)
class AlmgrenChrissImpact:
    """Deterministic Almgren-Thum-Hauptmann-Li (2005) impact; LEAN's ``MarketImpactSlippageModel``
    is this model.

    With ``X`` the order size, ``V`` the bar volume, ``sigma`` the volatility per bar (the bar's
    Parkinson range volatility unless ``sigma`` is fixed) and ``T = impact_time``::

        temporary  = eta   * sigma * (X / (V T)) ** beta
        permanent  = gamma * sigma * (X / V) ** alpha * (shares_out / V) ** delta
        price      = reference * (1 + side * (temporary + permanent_fraction * permanent + noise))

    ``permanent_fraction`` is the share of the permanent impact an average fill pays (1/2 for a
    linear schedule).  The defaults are the paper's fitted values (gamma 0.314, eta 0.142,
    alpha 1, beta 0.6, delta 1/4), which describe US large caps, not Vietnamese stocks:
    calibrate before relying on them.  ``shares_out=None`` drops the turnover factor.  ``noise_bps``
    is the standard deviation of a seeded Gaussian error (a pure function of seed, symbol, bar and
    quantity, so independent of call order); 0 means no noise.  The permanent part is paid on this
    fill only: it is not carried to later bars (use :class:`TransientImpact` with ``resilience=0``
    for impact that persists).  Participation is capped at 1.
    """

    gamma: Decimal = Decimal("0.314")
    eta: Decimal = Decimal("0.142")
    alpha: Decimal = Decimal(1)
    beta: Decimal = Decimal("0.6")
    delta: Decimal = Decimal("0.25")
    shares_out: Decimal | None = None
    impact_time: Decimal = Decimal(1)
    sigma: Decimal | None = None
    permanent_fraction: Decimal = Decimal("0.5")
    noise_bps: Decimal = _ZERO
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("gamma", "eta", "alpha", "beta", "delta", "noise_bps"):
            _nonnegative(getattr(self, name), name)
        if not _ZERO < self.impact_time:
            raise ValueError("impact_time must be positive")
        if not _ZERO <= self.permanent_fraction <= 1:
            raise ValueError("permanent_fraction must lie in [0, 1]")
        if self.shares_out is not None and not self.shares_out > 0:
            raise ValueError("shares_out must be positive")
        if self.sigma is not None:
            _nonnegative(self.sigma, "sigma")

    def impact(self, quantity: Decimal, bar: Bar) -> Decimal:
        """Signless relative price impact of an order of ``quantity`` (without noise)."""
        sigma = self.sigma if self.sigma is not None else (bar.high / bar.low).ln() / _PARKINSON
        share = _share(quantity, bar.volume)
        temporary = self.eta * sigma * (share / self.impact_time) ** self.beta
        permanent = self.gamma * sigma * share**self.alpha
        if self.shares_out is not None and bar.volume:
            permanent *= (self.shares_out / bar.volume) ** self.delta
        return temporary + self.permanent_fraction * permanent

    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        impact = self.impact(quantity, bar)
        if self.noise_bps:
            u1 = _unit_uniform(self.seed, bar.symbol, bar.ts_ns, str(quantity), "a")
            u2 = _unit_uniform(self.seed, bar.symbol, bar.ts_ns, str(quantity), "b")
            gauss = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
            impact += self.noise_bps / _BPS * Decimal(gauss)
        return _adverse(instrument, side, reference_price * (1 + side.sign * impact), bar)


class TransientImpact:
    """Obizhaeva-Wang / propagator impact with exponential decay, carried across bars per symbol.

    A fill of ``x`` shares in a bar of volume ``V`` moves the price by ``kappa * x / V`` (a
    fraction of the price); that displacement ``D`` decays as ``exp(-resilience * dt)`` with ``dt``
    in units of ``unit_ns`` (default one day) between the bars on which the symbol is executed.
    The fill price is ``reference * (1 + D + side * kappa * share / 2)``: the displacement left
    by earlier trades (signed: a buy after a sell can fill better than the reference) plus the
    half-impact of a block trade of this size.  ``resilience = 0`` is permanent impact (the
    displacement only accumulates); ``resilience -> infinity`` is purely temporary impact
    ``kappa * share / 2``.  Trades in the same bar (equal timestamps) do not decay.

    Direct calls to ``adjust`` book displacement. The bar engines start each run with a fresh
    model, quote all-or-none baskets on a private copy and roll back refused fills. As with
    the other volume-share models, participation is capped at one.
    """

    __slots__ = ("_state", "kappa", "resilience", "unit_ns")

    def __init__(
        self,
        kappa: Decimal = Decimal("0.1"),
        resilience: Decimal = _ZERO,
        unit_ns: int = NS_PER_DAY,
    ) -> None:
        _nonnegative(kappa, "kappa")
        _nonnegative(resilience, "resilience")
        if not isinstance(unit_ns, int) or unit_ns <= 0:
            raise ValueError("unit_ns must be a positive integer")
        self.kappa = kappa
        self.resilience = resilience
        self.unit_ns = unit_ns
        self._state: dict[str, tuple[int, Decimal]] = {}

    def reset(self) -> None:
        self._state.clear()

    def fresh(self) -> TransientImpact:
        """Same parameters without displacements from another run."""
        return TransientImpact(self.kappa, self.resilience, self.unit_ns)

    def checkpoint(self, symbol: str) -> tuple[int, Decimal] | None:
        return self._state.get(symbol)

    def restore(self, symbol: str, state: tuple[int, Decimal] | None) -> None:
        if state is None:
            self._state.pop(symbol, None)
        else:
            self._state[symbol] = state

    def displacement(self, symbol: str, ts_ns: int) -> Decimal:
        """Signed price displacement (fraction of price) still in force at ``ts_ns``."""
        state = self._state.get(symbol)
        if state is None:
            return _ZERO
        last, value = state
        if ts_ns < last:
            self._state.pop(symbol)
            return _ZERO
        if ts_ns == last or not value:
            return value
        return value * (-self.resilience * Decimal(ts_ns - last) / self.unit_ns).exp()

    def adjust(
        self,
        instrument: Instrument,
        side: Side,
        quantity: Decimal,
        reference_price: Decimal,
        bar: Bar,
    ) -> Decimal:
        carried = self.displacement(bar.symbol, bar.ts_ns)
        share = _share(quantity, bar.volume)
        self._state[bar.symbol] = (bar.ts_ns, carried + side.sign * self.kappa * share)
        raw = reference_price * (1 + carried + side.sign * self.kappa * share / 2)
        return _adverse(instrument, side, raw, bar)


# -- limit-fill policies -----------------------------------------------------------------


def _levels(bar: Bar, instrument: Instrument, max_levels: int) -> tuple[list[Decimal], Decimal]:
    """The price levels inside ``[low, high]``, ascending, on the instrument's grid (its tick
    ladder where it has one) and the spacing at the top.  A bar with more than ``max_levels``
    keeps every n-th level and the highest."""
    ladder = getattr(instrument, "ladder", None)
    steps = ((_ZERO, instrument.tick_size),) if ladder is None else ladder.steps
    runs: list[tuple[range, Decimal]] = []
    for i, (bound, tick) in enumerate(steps):
        first = (max(bar.low, bound) / tick).to_integral_value(rounding=ROUND_CEILING)
        last = (bar.high / tick).to_integral_value(rounding=ROUND_FLOOR)
        if i + 1 < len(steps):  # the next bound itself is quoted in the next tick
            last = min(last, (steps[i + 1][0] / tick).to_integral_value(rounding=ROUND_CEILING) - 1)
        if first <= last:
            runs.append((range(int(first), int(last) + 1), tick))
    if not runs:  # off-grid bar narrower than a tick: one level at the low
        return [instrument.round_price(bar.low, Side.BUY)], instrument.tick_at(bar.low)
    every = max(1, -(-sum(len(run) for run, _ in runs) // max_levels))
    prices: list[Decimal] = []
    skip = 0
    for run, tick in runs:
        prices += [n * tick for n in run[skip::every]]
        skip = (skip - len(run)) % every
    run, tick = runs[-1]
    if prices[-1] != run[-1] * tick:
        prices.append(run[-1] * tick)
    return prices, every * tick


@dataclass(frozen=True, slots=True)
class VolumeProfile:
    """Distribute a bar's volume over the tick levels of ``[low, high]``.

    ``shape`` is ``"uniform"`` (equal volume per level), ``"triangular"`` (peaking at the typical
    price ``(high + low + close) / 3``) or ``"path"`` (the bar is walked open -> low -> high ->
    close for an up bar, open -> high -> low -> close for a down bar, each leg carrying a third
    of the volume spread evenly over the levels it crosses).  The distributed volumes always sum
    to the bar volume exactly.  Levels are the instrument's own tick grid (the venue's tick
    ladder for a symbol with market rules); a bar with more than ``max_levels`` levels is
    coarsened to a multiple of the tick.  This is a model of where volume traded, not an
    observation: no intrabar data is used.
    """

    shape: str = "uniform"
    max_levels: int = 4096

    def __post_init__(self) -> None:
        if self.shape not in ("uniform", "triangular", "path"):
            raise ValueError("shape must be 'uniform', 'triangular' or 'path'")
        if not isinstance(self.max_levels, int) or self.max_levels < 1:
            raise ValueError("max_levels must be a positive integer")

    def distribute(self, bar: Bar, instrument: Instrument) -> tuple[tuple[Decimal, Decimal], ...]:
        """``((price, volume), ...)`` in ascending price order."""
        prices, spacing = _levels(bar, instrument, self.max_levels)
        weights = self._weights(bar, prices, spacing)
        total_weight = sum(weights)
        out: list[tuple[Decimal, Decimal]] = []
        left = bar.volume
        for price, weight in zip(prices[:-1], weights[:-1], strict=True):
            part = (bar.volume * weight / total_weight).quantize(_VOLUME_QUANTUM)
            out.append((price, part))
            left -= part
        out.append((prices[-1], left))
        return tuple(out)

    def _weights(self, bar: Bar, prices: list[Decimal], spacing: Decimal) -> list[Decimal]:
        if self.shape == "uniform" or len(prices) == 1:
            return [_ONE] * len(prices)
        if self.shape == "triangular":
            mode = (bar.high + bar.low + bar.close) / 3
            span = max(mode - bar.low, bar.high - mode) + spacing
            return [span - abs(p - mode) for p in prices]
        legs = (
            (bar.open, bar.low, bar.high, bar.close)
            if bar.close >= bar.open
            else (bar.open, bar.high, bar.low, bar.close)
        )
        weights = [_ZERO] * len(prices)
        for a, b in zip(legs, legs[1:], strict=False):
            lo, hi = min(a, b), max(a, b)
            hit = range(max(bisect_right(prices, lo) - 1, 0), bisect_right(prices, hi))
            if not hit:
                hit = range(1)  # a leg below the lowest level: that level
            for i in hit:
                weights[i] += _ONE / len(hit)
        return [w if w else Decimal("1e-12") for w in weights]


def _at_through(
    levels: tuple[tuple[Decimal, Decimal], ...], limit: Decimal, side: Side
) -> tuple[Decimal, Decimal]:
    """Volume traded at the limit's level and strictly through it (below a buy limit, above a
    sell limit).  Zero for both when the bar never reached the limit."""
    if side is Side.BUY:
        reached = [(p, v) for p, v in levels if p <= limit]
        if not reached:
            return _ZERO, _ZERO
        return reached[-1][1], sum((v for _, v in reached[:-1]), _ZERO)
    reached = [(p, v) for p, v in levels if p >= limit]
    if not reached:
        return _ZERO, _ZERO
    return reached[0][1], sum((v for _, v in reached[1:]), _ZERO)


@dataclass(frozen=True, slots=True)
class TouchFill:
    """When and at what price a resting limit order fills inside a bar.

    * ``policy="touch"``: trading at the limit counts as a fill (buy: ``low <= limit``; the
      legacy default).  An open already at or through the limit fills at the open as a taker,
      otherwise at the limit as a maker.
    * ``"through"``: the market must trade through the limit by ``through_ticks`` ticks (buy:
      ``low <= limit - through_ticks * tick``).  ``tick`` optionally maps a price to the tick in
      force there; the default is the instrument's own (:meth:`Instrument.shift_price`: the
      venue's ladder for a symbol with market rules).
    * ``"prob"``: a touch fills with probability ``p``, drawn from ``(seed, order id, bar
      timestamp)`` so the outcome is reproducible and does not depend on other orders or on the
      order of processing.  An open that is already marketable still fills at the open.
    * ``"queue"``: a volume-at-price estimate.  The bar's volume is distributed over its
      levels by ``profile``; when the order's level is first reached, ``queue_ratio`` times the
      volume at that level (or the absolute ``queue_ahead``) is the queue ahead of the order.
      Volume at the level consumes the queue; volume strictly through the level plus whatever
      is left at the level after the queue fills the order, at most ``perc`` of it per bar.
      Queue progress is kept per order id, so a resting order accumulates it across bars.

    Instances keep per-order queue state: use a fresh one per run (``reset()`` clears it).
    ``quote`` returns ``(price, liquidity, quantity cap or None)`` or ``None`` for no fill.
    """

    policy: str = "touch"
    p: float = 1.0
    seed: int = 0
    through_ticks: int = 1
    tick: Callable[[Decimal], Decimal] | None = None
    queue_ratio: Decimal = _ONE
    queue_ahead: Decimal | None = None
    perc: Decimal = _ONE
    profile: VolumeProfile = field(default_factory=VolumeProfile)
    _queue: dict[int, tuple[int, Decimal, Decimal]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.policy not in ("touch", "through", "prob", "queue"):
            raise ValueError("policy must be 'touch', 'through', 'prob' or 'queue'")
        if not 0.0 <= self.p <= 1.0:
            raise ValueError("p must lie in [0, 1]")
        if not isinstance(self.through_ticks, int) or self.through_ticks < 1:
            raise ValueError("through_ticks must be a positive integer")
        _nonnegative(self.queue_ratio, "queue_ratio")
        if self.queue_ahead is not None:
            _nonnegative(self.queue_ahead, "queue_ahead")
        if not _ZERO < self.perc <= 1:
            raise ValueError("perc must lie in (0, 1]")

    def reset(self) -> None:
        self._queue.clear()

    def _through_level(self, limit: Decimal, buy: bool, instrument: Instrument) -> Decimal:
        """The price ``through_ticks`` ticks beyond ``limit``; every step uses the tick in force
        where it starts."""
        if self.tick is None:
            return instrument.shift_price(limit, -self.through_ticks if buy else self.through_ticks)
        level = limit
        for _ in range(self.through_ticks):
            tick = self.tick(level)
            level = level - tick if buy else level + tick
        return level

    def quote(
        self, order: Order, limit: Decimal, bar: Bar, instrument: Instrument
    ) -> tuple[Decimal, Liquidity, Decimal | None] | None:
        buy = order.side is Side.BUY
        marketable = bar.open <= limit if buy else bar.open >= limit
        reached = bar.low <= limit if buy else bar.high >= limit
        if self.policy == "touch":
            if not reached:
                return None
            return (
                (bar.open, Liquidity.TAKER, None) if marketable else (limit, Liquidity.MAKER, None)
            )
        if self.policy == "through":
            level = self._through_level(limit, buy, instrument)
            if (bar.low > level) if buy else (bar.high < level):
                return None
            through_open = bar.open <= level if buy else bar.open >= level
            return (
                (bar.open, Liquidity.TAKER, None)
                if through_open
                else (limit, Liquidity.MAKER, None)
            )
        if self.policy == "prob":
            if not reached:
                return None
            if marketable:
                return bar.open, Liquidity.TAKER, None
            if _unit_uniform(self.seed, order.id, bar.ts_ns) >= self.p:
                return None
            return limit, Liquidity.MAKER, None
        return self._queue_quote(order, limit, bar, instrument, buy)

    def _queue_quote(
        self, order: Order, limit: Decimal, bar: Bar, instrument: Instrument, buy: bool
    ) -> tuple[Decimal, Liquidity, Decimal | None] | None:
        if (bar.open < limit) if buy else (bar.open > limit):
            return bar.open, Liquidity.TAKER, None
        at, through = _at_through(self.profile.distribute(bar, instrument), limit, order.side)
        if not at and not through:
            return None
        known = self._queue.get(order.id)
        if known is not None and known[0] == bar.ts_ns:
            ahead = known[1]  # the same bar quoted again: do not consume twice
        elif known is not None:
            ahead = known[2]
        else:
            ahead = self.queue_ahead if self.queue_ahead is not None else self.queue_ratio * at
        left = _ZERO if through else max(ahead - at, _ZERO)
        self._queue[order.id] = (bar.ts_ns, ahead, left)
        cap = (through + max(at - ahead, _ZERO)) * self.perc
        return (limit, Liquidity.MAKER, cap) if cap > 0 else None


_SLIP_KINDS = frozenset({"market", "at_open", "at_close", "mtl"})


def _slip_kinds(slip_types: Iterable[str] | None) -> frozenset[str] | None:
    if slip_types is None:
        return None
    kinds = frozenset(slip_types)
    if not kinds <= _SLIP_KINDS:
        raise ValueError(f"slip_types must be a subset of {sorted(_SLIP_KINDS)}")
    return kinds


class ZeroVolumeGuard:
    """Per-run state of the zero-volume rule of :class:`BarExecutionModel`.

    A bar with volume 0 is refused only for an instrument that has shown positive volume before
    (a halted or suspended ticker carried forward by a vendor).  An instrument that never showed
    volume in the data seen so far carries no volume data at all (``Bar`` cannot tell "unknown"
    from "zero"): its bars keep filling and the symbol is listed in :attr:`unknown`.  The owner
    calls :meth:`observe` for every bar it sees; :attr:`refused` counts the refused attempts per
    symbol.

    It also counts the fills that deserve a warning: more than the bar's volume
    (:attr:`exceeded`), and buys at the day's ceiling or sells at its floor (:attr:`at_limit`);
    and it lists the symbols whose daily limits are approximate (:attr:`averaged`)."""

    __slots__ = ("at_limit", "averaged", "exceeded", "positive", "refused", "unknown")

    def __init__(self) -> None:
        self.positive: set[str] = set()
        self.refused: dict[str, int] = {}
        self.unknown: dict[str, int] = {}  # symbol -> fills attempted on a zero-volume bar
        self.exceeded: dict[str, int] = {}  # symbol -> bars over the reported main-board volume
        self.at_limit: dict[str, int] = {}  # symbol -> buys at the ceiling, sells at the floor
        self.averaged: set[str] = set()  # ordered symbols whose band is centred on an average

    def booked(self, symbol: str, used: Decimal, total: Decimal, volume: Decimal) -> None:
        """Only accepted fills count. Report the first crossing on each positive-volume bar."""
        if volume > 0 and used <= volume < total:
            self.exceeded[symbol] = self.exceeded.get(symbol, 0) + 1

    def exceeded_note(self) -> str:
        names = ", ".join(f"{s}: {n}" for s, n in sorted(self.exceeded.items()))
        return (
            f"Simulated fills exceeded reported bar volume ({names}). "
            "Check volume units and set max_participation before relying on these fills."
        )

    def limit_fill(self, fill: Fill, limits: tuple[Decimal, Decimal] | None) -> None:
        """Count an accepted ``fill`` that bought at the ceiling or sold at the floor of the day's
        ``(floor, ceiling)``."""
        if limits is None:
            return
        buy = fill.side is Side.BUY
        if fill.price >= limits[1] if buy else fill.price <= limits[0]:
            self.at_limit[fill.symbol] = self.at_limit.get(fill.symbol, 0) + 1

    def at_limit_note(self) -> str:
        names = ", ".join(f"{s}: {n}" for s, n in sorted(self.at_limit.items()))
        return (
            f"{sum(self.at_limit.values())} fill(s) at the day's price limit ({names}): a buy at "
            "the ceiling or a sell at the floor waits behind a queue that bars do not show, so "
            "these fills are optimistic; max_participation caps their size"
        )

    def ordered(self, symbol: str, rules: MarketRules) -> None:
        """Note an order checked against limits that bars can only approximate."""
        if rules.reference_price == "average" and rules.band is not None:
            self.averaged.add(symbol)

    def averaged_note(self) -> str:
        return (
            f"{', '.join(sorted(self.averaged))}: price limits were taken from the last close, "
            "but the exchange centres them on the previous session's average matched price; an "
            "order or a bar near a limit can be judged wrongly by the gap between the two prices"
        )

    def observe(self, symbol: str, volume: Decimal) -> None:
        if volume > 0:
            self.positive.add(symbol)

    def refuse(self, symbol: str) -> bool:
        """Record a fill attempt on a zero-volume bar; ``True`` = refuse it."""
        if symbol in self.positive:
            self.refused[symbol] = self.refused.get(symbol, 0) + 1
            return True
        self.unknown[symbol] = self.unknown.get(symbol, 0) + 1
        return False

    def refused_note(self) -> str:
        names = ", ".join(f"{s}: {n}" for s, n in sorted(self.refused.items()))
        return (
            f"{sum(self.refused.values())} fill attempt(s) refused on bars with volume 0 "
            f"({names}); a halted instrument does not trade, set fill_zero_volume to fill them"
        )

    def unknown_note(self) -> str:
        names = ", ".join(sorted(self.unknown))
        return (
            f"no bar of {names} has shown volume so far: its zero-volume bars were filled as "
            "if volume were unknown; give the bars a volume, or set fill_zero_volume to "
            "silence this"
        )

    def notes(self) -> tuple[str, ...]:
        """One message per observed issue, never an estimate of executable size."""
        return (
            *((self.refused_note(),) if self.refused else ()),
            *((self.unknown_note(),) if self.unknown else ()),
            *((self.exceeded_note(),) if self.exceeded else ()),
            *((self.at_limit_note(),) if self.at_limit else ()),
            *((self.averaged_note(),) if self.averaged else ()),
        )


@dataclass(frozen=True, slots=True)
class BarExecutionModel:
    """Fill rules for an order against one bar.

    * Market: bar open adjusted by ``slippage`` (taker).
    * Limit: ``fill`` (a :class:`TouchFill`) decides; the default ``touch`` policy fills a buy
      when ``low <= limit`` at ``min(open, limit)`` and a sell when ``high >= limit`` at
      ``max(open, limit)``.  Trading at the limit rather than the open is a maker fill.  No
      slippage applies to limit orders.
    * ``max_participation`` caps filled quantity at that fraction of bar volume, shared by all
      fills of the bar through ``volume_used``; ``type_participation`` overrides it per order
      type (keys are ``OrderType`` values such as ``"market"`` and ``"limit"``).
    * ``slip_types`` limits which order types the slippage model touches (a subset of
      ``market``, ``at_open``, ``at_close``, ``mtl``; ``None`` = all); the others fill at the
      reference price snapped to the tick grid.  ``auction_bps`` adds an adverse auction
      imbalance term to ``at_open`` / ``at_close`` fills.
    * A bar with volume 0 (a suspended or halted ticker carried forward by a vendor) is not
      fillable unless ``fill_zero_volume`` is set, but only for an instrument that has shown
      positive volume before; one that never did has no volume data and keeps filling
      (:class:`ZeroVolumeGuard`).
    * FOK orders fill completely or not at all.
    * Market-to-limit orders quote like market orders (their remainder is the engine's concern).
    * Conditional orders (stop, MIT, trailing, ...) are resolved first by
      :mod:`vietquant.backtest.orders`, which hands this model a plain market or limit order plus
      the ``reference`` price to slip from (market-type) or the ``fixed`` price and liquidity
      (a marketable stop-limit at its trigger point).
    """

    cost: CostModel = field(default_factory=ZeroCost)
    slippage: SlippageModel = field(default_factory=NoSlippage)
    max_participation: Decimal | None = None
    fill: TouchFill = field(default_factory=TouchFill)
    type_participation: Mapping[str, Decimal] = field(default_factory=dict)
    slip_types: Iterable[str] | None = None
    auction_bps: Decimal = _ZERO
    fill_zero_volume: bool = False
    guard: ZeroVolumeGuard = field(default_factory=ZeroVolumeGuard, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.max_participation is not None and not _ZERO < self.max_participation <= 1:
            raise ValueError("max_participation must lie in (0, 1]")
        valid = {kind.value for kind in OrderType}
        for kind, cap in self.type_participation.items():
            if kind not in valid:
                raise ValueError(f"unknown order type {kind!r} in type_participation")
            if not _ZERO < cap <= 1:
                raise ValueError("type_participation values must lie in (0, 1]")
        object.__setattr__(self, "slip_types", _slip_kinds(self.slip_types))
        _nonnegative(self.auction_bps, "auction_bps")

    def for_run(self) -> BarExecutionModel:
        """A fresh queue, guard and built-in price impact for an independent bar venue."""
        model = self.slippage
        return replace(
            self,
            fill=replace(self.fill),
            slippage=model.fresh() if isinstance(model, TransientImpact) else model,
            guard=ZeroVolumeGuard(),
        )

    def basket_trial(self) -> BarExecutionModel:
        """Advance displacement across preview legs, never on the real execution path."""
        model = self.slippage
        if not isinstance(model, TransientImpact):
            return self
        trial = model.fresh()
        trial._state.update(model._state)
        return replace(self, slippage=trial)

    def execute(
        self,
        order: Order,
        remaining: Decimal,
        bar: Bar,
        instrument: Instrument,
        volume_used: Decimal = _ZERO,
        *,
        reference: Decimal | None = None,
        fixed: tuple[Decimal, Liquidity] | None = None,
    ) -> Fill | None:
        if remaining <= 0:
            raise ValueError("remaining must be positive")
        if bar.volume == 0 and not self.fill_zero_volume and self.guard.refuse(bar.symbol):
            return None
        quantity = self._tradable(order, remaining, bar, instrument, volume_used)
        if quantity == 0 or (order.tif is TimeInForce.FOK and quantity < remaining):
            return None
        cap = None
        if fixed:
            price, liquidity = fixed
        else:
            quote = self._quote(order, quantity, bar, instrument, reference)
            if quote is None:
                return None
            price, liquidity, cap = quote
        if cap is not None:
            quantity = min(quantity, _partial(instrument, cap, remaining))
            if quantity == 0 or (order.tif is TimeInForce.FOK and quantity < remaining):
                return None
        if getattr(self.cost, "liquidity_aware", False):
            fee = self.cost.fee(instrument, order.side, quantity, price, liquidity)  # type: ignore[call-arg]
        else:
            fee = self.cost.fee(instrument, order.side, quantity, price)
        return Fill(order.id, order.symbol, order.side, quantity, price, bar.ts_ns, fee, liquidity)

    def _tradable(
        self,
        order: Order,
        remaining: Decimal,
        bar: Bar,
        instrument: Instrument,
        volume_used: Decimal,
    ) -> Decimal:
        share = self.type_participation.get(order.type.value, self.max_participation)
        if share is None:
            return remaining
        room = max(bar.volume * share - volume_used, _ZERO)
        return min(remaining, _partial(instrument, room, remaining))

    def _slipped(
        self, order: Order, quantity: Decimal, ref: Decimal, bar: Bar, instrument: Instrument
    ) -> Decimal:
        kind = order.type.value
        slip = self.slip_types
        model = self.slippage if slip is None or kind in slip else _NO_SLIPPAGE
        price = model.adjust(instrument, order.side, quantity, ref, bar)
        if self.auction_bps and (kind == "at_open" or kind == "at_close"):
            raw = price * (1 + order.side.sign * self.auction_bps / _BPS)
            price = _adverse(instrument, order.side, raw, bar)
        return price

    def _quote(
        self,
        order: Order,
        quantity: Decimal,
        bar: Bar,
        instrument: Instrument,
        reference: Decimal | None = None,
    ) -> tuple[Decimal, Liquidity, Decimal | None] | None:
        kind = order.type
        if kind is OrderType.MARKET or kind is OrderType.AT_OPEN or kind is OrderType.MTL:
            ref = bar.open if reference is None else reference
            return self._slipped(order, quantity, ref, bar, instrument), Liquidity.TAKER, None
        if kind is OrderType.AT_CLOSE:
            return self._slipped(order, quantity, bar.close, bar, instrument), Liquidity.TAKER, None
        if kind is not OrderType.LIMIT:
            raise ValueError(f"{kind.value} orders must be resolved by vietquant.backtest.orders")
        return self.fill.quote(order, order.limit_price, bar, instrument)


_NO_SLIPPAGE = NoSlippage()


# -- config construction (used by the lab config parser) ---------------------------------


def _dec(params: Mapping[str, object], key: str, default: object) -> Decimal:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | str | Decimal):
        raise ValueError(f"{key} must be a number or numeric string")
    try:
        return Decimal(value)
    except ArithmeticError:
        raise ValueError(f"{key} must be a number or numeric string") from None


def _integer(params: Mapping[str, object], key: str, default: int) -> int:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    return value


def _only(params: Mapping[str, object], allowed: set[str], what: str) -> None:
    extra = set(params) - allowed
    if extra:
        raise ValueError(f"{what}: unknown keys {sorted(extra)}")


SLIPPAGE_MODELS = (
    "none",
    "fixed_bps",
    "sqrt_impact",
    "fixed_spread",
    "volume_share",
    "almgren_chriss",
    "transient",
)


def build_slippage(name: str, params: Mapping[str, object]) -> SlippageModel:
    """Slippage model from its config name and parameters (numbers as strings or ints).

    ``fixed_spread``: ``spread``, ``spread_bps``.  ``volume_share``: ``volume_limit``,
    ``price_impact``.  ``almgren_chriss``: ``gamma``, ``eta``, ``alpha``, ``beta``, ``delta``,
    ``shares_out``, ``impact_time``, ``sigma``, ``permanent_fraction``, ``noise_bps``, ``seed``.
    ``transient``: ``kappa``, ``resilience``, ``unit_ns``.  Also ``none``, ``fixed_bps`` (``bps``)
    and ``sqrt_impact`` (``coefficient``)."""
    p = params
    if name == "none":
        _only(p, set(), name)
        return NoSlippage()
    if name == "fixed_bps":
        _only(p, {"bps"}, name)
        return FixedBpsSlippage(_dec(p, "bps", 0))
    if name == "sqrt_impact":
        _only(p, {"coefficient"}, name)
        return SquareRootImpact(_dec(p, "coefficient", "0.1"))
    if name == "fixed_spread":
        _only(p, {"spread", "spread_bps"}, name)
        return FixedSpreadSlippage(_dec(p, "spread", 0), _dec(p, "spread_bps", 0))
    if name == "volume_share":
        _only(p, {"volume_limit", "price_impact"}, name)
        return VolumeShareSlippage(_dec(p, "volume_limit", "0.025"), _dec(p, "price_impact", "0.1"))
    if name == "almgren_chriss":
        _only(
            p,
            {*AlmgrenChrissImpact.__dataclass_fields__},
            name,
        )
        defaults = AlmgrenChrissImpact()
        out = {
            key: _dec(p, key, getattr(defaults, key))
            for key in ("gamma", "eta", "alpha", "beta", "delta", "impact_time")
            + ("permanent_fraction", "noise_bps")
        }
        for key in ("shares_out", "sigma"):
            if p.get(key) is not None:
                out[key] = _dec(p, key, 0)
        return AlmgrenChrissImpact(**out, seed=_integer(p, "seed", 0))
    if name == "transient":
        _only(p, {"kappa", "resilience", "unit_ns"}, name)
        return TransientImpact(
            _dec(p, "kappa", "0.1"),
            _dec(p, "resilience", 0),
            _integer(p, "unit_ns", NS_PER_DAY),
        )
    raise ValueError(f"unknown slippage model {name!r}; choose from {list(SLIPPAGE_MODELS)}")


def build_fill(params: Mapping[str, object]) -> TouchFill:
    """:class:`TouchFill` from config: ``policy``, ``p``, ``seed``, ``through_ticks``,
    ``queue_ratio``, ``queue_ahead``, ``perc`` and ``profile`` (``uniform`` / ``triangular`` /
    ``path``, or ``{"shape": ..., "max_levels": ...}``)."""
    _only(
        params,
        {"policy", "p", "seed", "through_ticks", "queue_ratio", "queue_ahead", "perc", "profile"},
        "fill",
    )
    profile = params.get("profile", "uniform")
    if isinstance(profile, str):
        profile = {"shape": profile}
    if not isinstance(profile, Mapping):
        raise ValueError("profile must be a shape name or an object")
    _only(profile, {"shape", "max_levels"}, "profile")
    p = params.get("p", 1.0)
    if isinstance(p, bool) or not isinstance(p, int | float | str):
        raise ValueError("p must be a number")
    return TouchFill(
        policy=str(params.get("policy", "touch")),
        p=float(p),
        seed=_integer(params, "seed", 0),
        through_ticks=_integer(params, "through_ticks", 1),
        queue_ratio=_dec(params, "queue_ratio", 1),
        queue_ahead=None if params.get("queue_ahead") is None else _dec(params, "queue_ahead", 0),
        perc=_dec(params, "perc", 1),
        profile=VolumeProfile(
            str(profile.get("shape", "uniform")), _integer(profile, "max_levels", 4096)
        ),
    )
