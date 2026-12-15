"""Quote models: from the maker's state to the depth of each side, in basis points.

A *quote model* answers one question each time the maker re-prices: how far from my fair
value do I post my bid and my ask?  The input is a :class:`QuoteState`; the output is a
``(bid_depth, ask_depth)`` pair in **bps of the fair value** (``None`` switches that side
off).  The maker then posts ``fair * (1 - bid_depth * 1e-4)`` and ``fair * (1 + ask_depth * 1e-4)``
(a depth can be negative: a quote on the other side of the fair value, which a steep inventory
skew asks for).  Models are a slot, ``quote_models``: a name resolves to a class (or factory)
called as ``cls(**params)`` whose instances have ``depths(state)``.

Built-ins:

``fixed``
    Today's maker: half spread ``max(half_spread_bps, vol_k * vol)`` around a fair value that is
    shifted by ``skew_bps * inventory / max_inventory`` (linear skew).  With the fee floor not
    binding it gives exactly the old quotes.
``avellaneda_stoikov``
    Avellaneda and Stoikov (2008): reservation price ``fair - q gamma sigma^2 tau`` and half
    spread ``gamma sigma^2 tau / 2 + ln(1 + gamma / k) / gamma``.
``glft``
    Guéant, Lehalle and Fernandez-Tapia (2013) / Guéant (2017), stationary closed form, by
    :func:`vietquant.optimal.glft_asymptotic` on the prices of the maker's own units (see below).

Every model adds the maker's measured adverse-selection premium to the half spread of each side
and applies a **fee floor**: the half spread around the reservation price is never below
``maker_fee_bps + min_margin_bps`` (a rebate is a negative fee; the floor is at least 0), so a
fill is expected to earn the fee back before anything else.  Two switches take a side off:
``alpha_gate_bps`` (the alpha term is that far against the side) and ``max_premium_bps`` (its
premium is that large).

Units, in one place.  The models live in the units the maker sees:

=================== ========================================================================
depth, spread, fee  basis points of the fair value
``sigma_bps``       bps per square root of a second
``q``               inventory in order sizes, ``inventory / size`` (so ``Delta = 1``)
``k``               per bp (an e-fold of the fill rate per bp of depth)
``a``               fills per second at zero depth, for one quote of one order size
``gamma``           per bp (and per order size of inventory)
``horizon_s``       seconds (A and S)
=================== ========================================================================

:func:`glft_asymptotic` is written in price units.  ``glft`` converts with ``u = fair * 1e-4``
(one bp in price): ``k_price = k / u``, ``gamma_price = gamma / u``, ``sigma_price = sigma * u``,
calls it with ``delta = 1`` and converts the depths back by ``/ u``.  GLFT is scale-free in this
sense, so the result does not depend on the price level.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from vietquant.optimal.market_making import glft_asymptotic
from vietquant.plugins import Registry

__all__ = [
    "AvellanedaStoikovQuotes",
    "Depths",
    "FixedQuotes",
    "GLFTQuotes",
    "QuoteModel",
    "QuoteState",
    "make_quote_model",
    "quote_models",
]


class Depths(NamedTuple):
    """Depth of each side in bps of the fair value; ``None`` is a side switched off."""

    bid: float | None
    ask: float | None


class QuoteState:
    """What a quote model sees at one re-pricing.

    ``fair`` is the fair value in price units (with the alpha term already in it);
    ``sigma_bps`` the volatility of the fair value in bps per square root of a second;
    ``inventory`` the signed position and ``max_inventory`` its limit (> 0) in units of the
    asset; ``maker_fee_bps`` the fee of a maker fill (negative for a rebate); ``alpha_bps`` the
    alpha term, informational for a model that gates on it; ``premium_bid_bps`` and
    ``premium_ask_bps`` the adverse-selection premium measured for each side (>= 0); ``tick``
    the price tick; ``size`` the order size in units of the asset; ``vol_bps`` the realised
    volatility of the fair value over the engine's window (the quantity the old ``vol_k``
    multiplies); ``intensity`` the online ``(a, k)`` fit of the maker's own fills or ``None``.
    """

    __slots__ = (
        "alpha_bps",
        "fair",
        "intensity",
        "inventory",
        "maker_fee_bps",
        "max_inventory",
        "premium_ask_bps",
        "premium_bid_bps",
        "sigma_bps",
        "size",
        "tick",
        "vol_bps",
    )

    def __init__(
        self,
        fair: float,
        sigma_bps: float,
        inventory: float,
        max_inventory: float,
        maker_fee_bps: float = 0.0,
        alpha_bps: float = 0.0,
        premium_bid_bps: float = 0.0,
        premium_ask_bps: float = 0.0,
        tick: float = 0.0,
        size: float = 1.0,
        vol_bps: float = 0.0,
        intensity: tuple[float, float] | None = None,
    ) -> None:
        self.fair = fair
        self.sigma_bps = sigma_bps
        self.inventory = inventory
        self.max_inventory = _positive("max_inventory", max_inventory)
        self.maker_fee_bps = maker_fee_bps
        self.alpha_bps = alpha_bps
        self.premium_bid_bps = premium_bid_bps
        self.premium_ask_bps = premium_ask_bps
        self.tick = tick
        self.size = size
        self.vol_bps = vol_bps
        self.intensity = intensity

    @property
    def tick_bps(self) -> float:
        """The price tick in bps of the fair value."""
        return self.tick / self.fair * 1e4 if self.fair > 0 else 0.0

    @property
    def q(self) -> float:
        """Inventory in order sizes."""
        return self.inventory / self.size if self.size > 0 else 0.0


class QuoteModel:
    """The protocol of a quote model (a base class for the built-ins; a plugin need only have
    ``depths``).

    ``depths(state)`` returns :class:`Depths`.  ``engine_params`` names the engine parameters
    (``half_spread_bps``, ``skew_bps``, ``vol_k``) the model takes as constructor defaults and
    follows when they are tuned.  ``min_margin_bps``, ``premium_weight``, ``alpha_gate_bps``,
    ``max_premium_bps`` and ``maker_fee_bps`` (``None``: the engine's fee) are the shared
    options described in the module docstring.
    """

    name = ""
    engine_params: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        min_margin_bps: float = 0.0,
        premium_weight: float = 1.0,
        alpha_gate_bps: float | None = None,
        max_premium_bps: float | None = None,
        maker_fee_bps: float | None = None,
    ) -> None:
        self.min_margin_bps = _non_negative("min_margin_bps", min_margin_bps)
        self.premium_weight = _non_negative("premium_weight", premium_weight)
        self.alpha_gate_bps = (
            None if alpha_gate_bps is None else _non_negative("alpha_gate_bps", alpha_gate_bps)
        )
        self.max_premium_bps = (
            None if max_premium_bps is None else _non_negative("max_premium_bps", max_premium_bps)
        )
        self.maker_fee_bps = (
            None if maker_fee_bps is None else _finite("maker_fee_bps", maker_fee_bps)
        )

    def depths(self, state: QuoteState) -> Depths:  # pragma: no cover - protocol
        raise NotImplementedError

    # -- shared pieces ----------------------------------------------------------------------

    def floor_bps(self, state: QuoteState) -> float:
        """The least half spread: the maker fee plus the minimum margin (never below 0)."""
        fee = state.maker_fee_bps if self.maker_fee_bps is None else self.maker_fee_bps
        return max(0.0, fee + self.min_margin_bps)

    def widths(self, state: QuoteState, half_bid: float, half_ask: float) -> tuple[float, float]:
        """Half spreads with the premium added and the fee floor applied."""
        floor = self.floor_bps(state)
        w = self.premium_weight
        return (
            max(half_bid + w * state.premium_bid_bps, floor),
            max(half_ask + w * state.premium_ask_bps, floor),
        )

    def off_sides(self, state: QuoteState) -> tuple[bool, bool]:
        """``(bid_off, ask_off)`` from the alpha gate and the premium cap."""
        bid_off = ask_off = False
        gate = self.alpha_gate_bps
        if gate is not None:
            bid_off = state.alpha_bps < -gate
            ask_off = state.alpha_bps > gate
        cap = self.max_premium_bps
        if cap is not None:
            bid_off = bid_off or state.premium_bid_bps > cap
            ask_off = ask_off or state.premium_ask_bps > cap
        return bid_off, ask_off

    def _around_reservation(
        self, state: QuoteState, shift: float, half_bid: float, half_ask: float
    ) -> Depths:
        """Depths for a reservation price ``shift`` bps below the fair value and the half
        spreads around it, with the premium, the floor and the switches applied."""
        hb, ha = self.widths(state, half_bid, half_ask)
        bid_off, ask_off = self.off_sides(state)
        return Depths(None if bid_off else shift + hb, None if ask_off else ha - shift)

    def set_param(self, name: str, value: float) -> None:
        """Change a numeric option while the maker runs (same checks as the constructor)."""
        if name not in self.tunable():
            raise ValueError(f"{name!r} is not a parameter of quote model {self.name!r}")
        setattr(self, name, _non_negative(name, value))

    def tunable(self) -> tuple[str, ...]:
        return ("min_margin_bps", "premium_weight")

    def params(self) -> dict[str, float | None]:
        return {name: getattr(self, name) for name in self.tunable()}


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _non_negative(name: str, value: object) -> float:
    number = _finite(name, value)
    if number < 0:
        raise ValueError(f"{name} must be >= 0")
    return number


def _positive(name: str, value: object) -> float:
    number = _finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


class FixedQuotes(QuoteModel):
    """The cross-venue maker's own rule, as a model.

    Half spread ``max(half_spread_bps, vol_k * state.vol_bps)`` (``vol_k = 0`` turns the
    volatility term off) around ``fair * (1 - skew_bps * 1e-4 * inventory / max_inventory)``;
    the depths are those of ``fair * skew * (1 -+ half spread)`` seen from the fair value.
    ``skew_bps`` defaults to the half spread.
    """

    name = "fixed"
    engine_params = ("half_spread_bps", "skew_bps", "vol_k")

    def __init__(
        self,
        *,
        half_spread_bps: float = 2.0,
        skew_bps: float | None = None,
        vol_k: float = 0.0,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.half_spread_bps = _positive("half_spread_bps", half_spread_bps)
        self.skew_bps = None if skew_bps is None else _non_negative("skew_bps", skew_bps)
        self.vol_k = _non_negative("vol_k", vol_k)

    def depths(self, state: QuoteState) -> Depths:
        half = self.half_spread_bps
        if self.vol_k > 0:
            vol = self.vol_k * state.vol_bps
            if vol > half:
                half = vol
        hb, ha = self.widths(state, half, half)
        skew_bps = self.half_spread_bps if self.skew_bps is None else self.skew_bps
        skew = 1.0 - skew_bps * 1e-4 * state.inventory / state.max_inventory
        bid_off, ask_off = self.off_sides(state)
        return Depths(
            None if bid_off else (1.0 - skew * (1.0 - hb * 1e-4)) * 1e4,
            None if ask_off else (skew * (1.0 + ha * 1e-4) - 1.0) * 1e4,
        )

    def tunable(self) -> tuple[str, ...]:
        return ("half_spread_bps", "skew_bps", "vol_k", *super().tunable())

    def set_param(self, name: str, value: float) -> None:
        if name == "half_spread_bps":
            self.half_spread_bps = _positive(name, value)
        else:
            super().set_param(name, value)


class AvellanedaStoikovQuotes(QuoteModel):
    """Avellaneda-Stoikov (2008) with a finite horizon ``horizon_s`` held constant.

    Reservation price ``fair - q * gamma * sigma^2 * horizon_s`` and half spread
    ``gamma * sigma^2 * horizon_s / 2 + ln(1 + gamma / k) / gamma`` (units in the module
    docstring).  ``k`` comes from the online intensity fit when there is one, else ``k_bps``.
    """

    name = "avellaneda_stoikov"

    def __init__(
        self,
        *,
        gamma: float = 0.05,
        k_bps: float = 0.7,
        horizon_s: float = 10.0,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.gamma = _positive("gamma", gamma)
        self.k_bps = _positive("k_bps", k_bps)
        self.horizon_s = _positive("horizon_s", horizon_s)

    def depths(self, state: QuoteState) -> Depths:
        k = state.intensity[1] if state.intensity is not None else self.k_bps
        risk = self.gamma * state.sigma_bps * state.sigma_bps * self.horizon_s
        half = 0.5 * risk + math.log1p(self.gamma / k) / self.gamma
        return self._around_reservation(state, risk * state.q, half, half)

    def tunable(self) -> tuple[str, ...]:
        return ("gamma", "k_bps", "horizon_s", *super().tunable())

    def set_param(self, name: str, value: float) -> None:
        if name in ("gamma", "k_bps", "horizon_s"):
            setattr(self, name, _positive(name, value))
        else:
            super().set_param(name, value)


class GLFTQuotes(QuoteModel):
    """Stationary GLFT quotes (:func:`vietquant.optimal.glft_asymptotic`).

    ``a`` (fills per second at zero depth) and ``k_bps`` are priors, replaced by the online
    ``(a, k)`` fit when the maker has one; ``gamma`` is the risk aversion per bp and per order
    size, ``xi`` the intensity-exponent risk aversion (default ``gamma``).  The half spread is
    ``c1 + sigma c2 / 2`` and the inventory shift ``sigma c2`` per order size of inventory.
    """

    name = "glft"

    def __init__(
        self,
        *,
        gamma: float = 0.05,
        a: float = 0.05,
        k_bps: float = 0.7,
        xi: float | None = None,
        **options: Any,
    ) -> None:
        super().__init__(**options)
        self.gamma = _positive("gamma", gamma)
        self.a = _positive("a", a)
        self.k_bps = _positive("k_bps", k_bps)
        self.xi = None if xi is None else _positive("xi", xi)

    def depths(self, state: QuoteState) -> Depths:
        a, k = state.intensity if state.intensity is not None else (self.a, self.k_bps)
        unit = state.fair * 1e-4  # one bp, in price
        g = glft_asymptotic(
            a=a,
            k=k / unit,
            gamma=self.gamma / unit,
            sigma=state.sigma_bps * unit,
            delta=1.0,
            xi=None if self.xi is None else self.xi / unit,
        )
        return self._around_reservation(
            state, g.skew * state.q / unit, g.half_spread / unit, g.half_spread / unit
        )

    def tunable(self) -> tuple[str, ...]:
        return ("gamma", "a", "k_bps", *super().tunable())

    def set_param(self, name: str, value: float) -> None:
        if name in ("gamma", "a", "k_bps"):
            setattr(self, name, _positive(name, value))
        else:
            super().set_param(name, value)


_BUILTINS: dict[str, Callable[..., QuoteModel]] = {
    "fixed": FixedQuotes,
    "avellaneda_stoikov": AvellanedaStoikovQuotes,
    "glft": GLFTQuotes,
}

quote_models: Registry[Callable[..., QuoteModel]] = Registry(
    "quote model",
    "vietquant.quote_models",
    callable,
    "a callable (usually a class) built as cls(**params) whose instances have "
    "depths(state: QuoteState) -> (bid_depth_bps | None, ask_depth_bps | None): depths in bps "
    "of the fair value, None switches a side off",
    lambda: _BUILTINS,
    usage='cross_venue_maker / hft CrossVenueMaker param "quote_model": N or {"name": N, '
    '"params": {...}}; make_quote_model(N, **params)',
)


def make_quote_model(spec: str | Mapping[str, Any], **engine_defaults: Any) -> QuoteModel:
    """Build the model of a spec: a registered name, or ``{"name": N, "params": {...}}``.

    ``engine_defaults`` (``half_spread_bps``, ``skew_bps``, ``vol_k`` of the maker) are given
    to the model when its class lists them in ``engine_params``; the spec's own params win.
    """
    if isinstance(spec, str):
        name, params = spec, {}
    elif isinstance(spec, Mapping):
        unknown = set(spec) - {"name", "params"}
        if unknown or not isinstance(spec.get("name"), str):
            raise ValueError('a quote model is a name or {"name": N, "params": {...}}')
        name, params = spec["name"], dict(spec.get("params") or {})
    else:
        raise ValueError('a quote model is a name or {"name": N, "params": {...}}')
    factory = quote_models.get(name)
    wanted = getattr(factory, "engine_params", ())
    merged = {k: v for k, v in engine_defaults.items() if k in wanted and v is not None}
    merged.update(params)
    model = factory(**merged)
    if not callable(getattr(model, "depths", None)):
        raise ValueError(f"quote model {name!r} has no depths(state) method")
    return model
