"""The market-making kit: one object that holds the models of a maker and does the arithmetic
both engines share.

Jeff Yan's order for a first maker is a fair price, then a quote model, then measurement.
:class:`MakerKit` is that stack as sans-IO state, built from the same config dictionaries by
:class:`vietquant.runtime.cross_venue.CrossVenueMaker` (event runtime) and
:class:`vietquant.hft.strategies.CrossVenueMaker` (tick simulator), which only feed it prices,
fills and features and read back the alpha term, the depths and the sides to pull.  Because
the maths is here and not in the engines, the two cannot drift apart.

====================== ============================================================================
``alpha``              :class:`~vietquant.optimal.alpha_model.AlphaModel` on causal signals; the
                       engine multiplies its fair value by ``1 + alpha_bps * 1e-4``
``quote_model``        a :class:`~vietquant.optimal.quote_models.QuoteModel` of the
                       ``quote_models``
                       slot: ``(bid_depth_bps, ask_depth_bps)`` from the fair value
``as_premium``         :class:`~vietquant.optimal.adverse.AdverseSelectionBook`: measured per-side
                       adverse selection, added to the half spread
``intensity``          :class:`~vietquant.optimal.online_intensity.OnlineIntensity`: ``A`` and ``k``
                       from the maker's own exposure, for GLFT and Avellaneda-Stoikov
``cancel_on_lead_bps`` :class:`~vietquant.optimal.mm_guards.LeadGuard`
``pending_fence``      :class:`~vietquant.optimal.mm_guards.PendingFence`
====================== ============================================================================

Config shapes (every key optional; unknown keys are refused):

* ``quote_model``: a name or ``{"name": N, "params": {...}}``;
* ``alpha``: ``{"signals": [...], "horizon_s", "forgetting", "ridge", "cap_bps", "warmup_s",
  "target": "residual" | "mid", "guard": bool | {...}, "sample_ms", "window_ms", "min_obs"}``;
* ``as_premium``: ``{"horizon_s", "prior_bps", "half_life_fills", "buckets", "prior_fills"}``;
* ``intensity``: ``{"window_s", "block_s", "bin_bps", "min_fills", "max_depth_bps"}``.

``alpha`` signals are those a feed of the traded touch, its trades and the reference's touch can
compute: ``ofi``, ``queue_imbalance``, ``trade_imbalance`` and ``ref_lead``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from vietquant.optimal.adverse import AdverseSelectionBook
from vietquant.optimal.alpha_model import AlphaModel
from vietquant.optimal.mm_guards import FlickerGuard, LeadGuard, PendingFence
from vietquant.optimal.online_intensity import OnlineIntensity
from vietquant.optimal.quote_models import Depths, QuoteModel, QuoteState, make_quote_model

__all__ = ["ALPHA_SIGNALS", "MakerKit"]

ALPHA_SIGNALS = ("ofi", "queue_imbalance", "trade_imbalance", "ref_lead")
_NS = 1_000_000_000
_ALPHA_KEYS = {
    "signals", "horizon_s", "forgetting", "ridge", "cap_bps", "warmup_s", "target", "guard",
    "sample_ms", "window_ms", "min_obs",
}  # fmt: skip
_AS_KEYS = {"horizon_s", "prior_bps", "half_life_fills", "buckets", "prior_fills"}
_INTENSITY_KEYS = {"window_s", "block_s", "bin_bps", "min_fills", "max_depth_bps"}
_GUARD_KEYS = {"window_s", "flips", "imbalance", "trade", "hold_s"}


def _section(name: str, spec: object, allowed: set[str]) -> dict[str, Any]:
    if spec is True:
        return {}
    if not isinstance(spec, Mapping):
        raise ValueError(f"{name} must be a JSON object of parameters")
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise ValueError(f"{name}: unknown keys {unknown}; allowed {sorted(allowed)}")
    return dict(spec)


class MakerKit:
    """Alpha, quote model, adverse-selection book, online intensity and guards of one maker.

    ``engine_defaults`` are the engine's own ``half_spread_bps``, ``skew_bps`` and ``vol_k``,
    handed to a quote model that lists them in its ``engine_params``.  Everything off is a
    valid, inert kit (what the engine builds when a kit parameter is tuned on a plain maker).
    """

    def __init__(
        self,
        *,
        quote_model: str | Mapping[str, Any] | None = None,
        alpha: Mapping[str, Any] | bool | None = None,
        as_premium: Mapping[str, Any] | bool | None = None,
        intensity: Mapping[str, Any] | bool | None = None,
        cancel_on_lead_bps: float = 0.0,
        lead_window_ms: float = 50.0,
        pending_fence: bool = False,
        engine_defaults: Mapping[str, Any] | None = None,
    ) -> None:
        self.model: QuoteModel | None = (
            None
            if quote_model is None
            else make_quote_model(quote_model, **(engine_defaults or {}))
        )
        self.alpha: AlphaModel | None = None
        self.alpha_signals: tuple[str, ...] = ()
        self.alpha_residual = True
        self.guard: FlickerGuard | None = None
        self.sample_ms = 100
        self.window_ms = 1000
        if alpha:
            self._build_alpha(_section("alpha", alpha, _ALPHA_KEYS))
        self.book: AdverseSelectionBook | None = None
        if as_premium:
            self.book = self._build_book(_section("as_premium", as_premium, _AS_KEYS))
        self.intensity: OnlineIntensity | None = None
        if intensity:
            self.intensity = OnlineIntensity(**_section("intensity", intensity, _INTENSITY_KEYS))
        if not (isinstance(cancel_on_lead_bps, int | float) and math.isfinite(cancel_on_lead_bps)):
            raise ValueError("cancel_on_lead_bps must be a finite number >= 0")
        if cancel_on_lead_bps < 0:
            raise ValueError("cancel_on_lead_bps must be a finite number >= 0")
        if not (
            isinstance(lead_window_ms, int | float)
            and math.isfinite(lead_window_ms)
            and lead_window_ms > 0
        ):
            raise ValueError("lead_window_ms must be a positive number")
        self.lead_window_ms = float(lead_window_ms)
        self.lead: LeadGuard | None = (
            LeadGuard(float(cancel_on_lead_bps), self._lead_ns())
            if cancel_on_lead_bps > 0
            else None
        )
        if not isinstance(pending_fence, bool):
            raise ValueError("pending_fence must be true or false")
        self.fence = PendingFence(pending_fence)
        self.pull_bid = self.pull_ask = False
        self.alpha_bps = 0.0
        self.alpha_zeroed = 0
        self.lead_pulls = 0
        self._prev: tuple[float, float] | None = None

    # ------------------------------------------------------------------ construction
    def _build_alpha(self, cfg: dict[str, Any]) -> None:
        signals = tuple(cfg.get("signals") or ("ref_lead", "queue_imbalance", "ofi"))
        bad = [s for s in signals if s not in ALPHA_SIGNALS]
        if bad or not signals or len(set(signals)) != len(signals):
            raise ValueError(
                f"alpha.signals must be distinct names from {', '.join(ALPHA_SIGNALS)}; "
                f"got {list(signals)}"
            )
        target = cfg.get("target", "residual")
        if target not in ("residual", "mid"):
            raise ValueError('alpha.target must be "residual" or "mid"')
        self.alpha_residual = target == "residual"
        self.alpha_signals = signals
        self.sample_ms = int(cfg.get("sample_ms", 100))
        self.window_ms = int(cfg.get("window_ms", 1000))
        if self.sample_ms < 1 or self.window_ms < self.sample_ms or self.window_ms % self.sample_ms:
            raise ValueError("alpha.window_ms must be a positive multiple of alpha.sample_ms")
        self.alpha = AlphaModel(
            len(signals),
            **{
                k: cfg[k]
                for k in ("horizon_s", "forgetting", "ridge", "cap_bps", "warmup_s", "min_obs")
                if k in cfg
            },
        )
        guard = cfg.get("guard", False)
        if guard:
            self.guard = FlickerGuard(**_section("alpha.guard", guard, _GUARD_KEYS))

    def _build_book(self, cfg: dict[str, Any]) -> AdverseSelectionBook:
        horizon = cfg.pop("horizon_s", 1.0)
        if not (isinstance(horizon, int | float) and math.isfinite(horizon) and horizon > 0):
            raise ValueError("as_premium.horizon_s must be a positive number")
        return AdverseSelectionBook(horizon_ns=max(1, int(horizon * _NS)), **cfg)

    def _lead_ns(self) -> int:
        return max(1, int(self.lead_window_ms * 1_000_000))

    # ------------------------------------------------------------------ what the engine needs
    @property
    def active(self) -> bool:
        return (
            self.model is not None
            or self.alpha is not None
            or self.book is not None
            or self.intensity is not None
            or self.lead is not None
            or self.fence.enabled
        )

    @property
    def feed_signals(self) -> tuple[str, ...]:
        """The signals the engine's feed must compute (the alpha's, plus what the guard reads)."""
        if self.alpha is None:
            return ()
        extra = ("queue_imbalance", "trade_imbalance") if self.guard is not None else ()
        return tuple(dict.fromkeys((*self.alpha_signals, *extra)))

    @property
    def needs_sigma(self) -> bool:
        return self.model is not None

    # ------------------------------------------------------------------ the loop
    def observe(
        self,
        now: int,
        mid: float,
        ref_mid: float,
        base: float,
        sample: tuple[int, Mapping[str, float]] | None,
    ) -> None:
        """One wake-up: the traded mid, the reference mid, the fair value before the alpha term
        (``base``) and the new signal sample ``(grid time, values)``, if the grid produced one.

        The sample describes the market at its grid time, which is before this wake-up's events,
        so the model learns it against the mid and the fair value of the *previous* wake-up (the
        state in force at the grid time), not against the ones that this wake-up's event moved.
        """
        if self.lead is not None:
            self.pull_bid, self.pull_ask = self.lead.update(now, ref_mid, mid)
            if self.pull_bid or self.pull_ask:
                self.lead_pulls += 1
        else:
            self.pull_bid = self.pull_ask = False
        if self.book is not None:
            self.book.mature(now, mid)
        if self.alpha is not None and sample is not None and self._prev is not None:
            ts, values = sample
            mid0, base0 = self._prev
            x = [values[s] for s in self.alpha_signals]
            a = self.alpha.update(ts, x, mid0, base0 if self.alpha_residual else mid0)
            if self.guard is not None and self.guard.update(
                ts, values["queue_imbalance"], values["trade_imbalance"]
            ):
                if a != 0.0:
                    self.alpha_zeroed += 1
                a = 0.0
            self.alpha_bps = a
        self._prev = (mid, base)

    def depths(
        self,
        *,
        fair: float,
        sigma_bps: float,
        vol_bps: float,
        inventory: float,
        max_inventory: float,
        size: float,
        tick: float,
        fee_bps: float,
        imbalance: float,
    ) -> Depths:
        """The quote model's depths for this state (``imbalance``: the traded touch's queue
        imbalance in ``[-1, 1]``, the state variable of the adverse-selection book)."""
        assert self.model is not None
        book = self.book
        state = QuoteState(
            fair=fair,
            sigma_bps=sigma_bps,
            inventory=inventory,
            max_inventory=max_inventory,
            maker_fee_bps=fee_bps,
            alpha_bps=self.alpha_bps,
            premium_bid_bps=0.0 if book is None else book.premium(1, imbalance),
            premium_ask_bps=0.0 if book is None else book.premium(-1, imbalance),
            tick=tick,
            size=size,
            vol_bps=vol_bps,
            intensity=None if self.intensity is None else self.intensity.current,
        )
        return self.model.depths(state)

    def on_fill(self, now: int, side: int, mid: float, imbalance: float) -> None:
        """An own fill (``side`` +1 buy) learned at ``now``."""
        if self.book is not None:
            self.book.on_fill(now, side, mid, imbalance)
        if self.intensity is not None:
            self.intensity.fill(side)

    def exposure(self, now: int, bid_depth: float | None, ask_depth: float | None) -> None:
        """The depths (bps from the traded mid) of the live quotes now."""
        if self.intensity is not None:
            self.intensity.expose(now, bid_depth, ask_depth)

    # ------------------------------------------------------------------ tuning
    #: Tunable names and what they reach.
    TUNABLE = (
        "cancel_on_lead_bps",
        "lead_window_ms",
        "pending_fence",
        "alpha_cap_bps",
        "as_prior_bps",
        "as_half_life_fills",
        "quote_min_margin_bps",
        "quote_premium_weight",
        "quote_gamma",
    )

    def params(self) -> dict[str, float]:
        """Every name of :attr:`TUNABLE`; ``0`` for a component that is off."""
        out: dict[str, float] = dict.fromkeys(self.TUNABLE, 0.0)
        out |= {
            "cancel_on_lead_bps": 0.0 if self.lead is None else self.lead.threshold_bps,
            "lead_window_ms": self.lead_window_ms,
            "pending_fence": float(self.fence.enabled),
        }
        if self.alpha is not None:
            out["alpha_cap_bps"] = self.alpha.cap_bps
        if self.book is not None:
            out["as_prior_bps"] = self.book.prior_bps
            out["as_half_life_fills"] = self.book.half_life_fills
        if self.model is not None:
            for name in ("min_margin_bps", "premium_weight", "gamma"):
                if name in self.model.tunable():
                    out[f"quote_{name}"] = float(getattr(self.model, name))
        return out

    def set_param(self, name: str, value: Sequence[float] | float) -> float:
        """Change one of :attr:`TUNABLE`; returns the value now in force."""
        level = float(value)  # type: ignore[arg-type]
        if not math.isfinite(level):
            raise ValueError(f"{name} must be a finite number")
        if name == "cancel_on_lead_bps":
            if level < 0:
                raise ValueError("cancel_on_lead_bps must be >= 0")
            if level == 0:
                self.lead = None
                self.pull_bid = self.pull_ask = False
            elif self.lead is None:
                self.lead = LeadGuard(level, self._lead_ns())
            else:
                self.lead.threshold_bps = level
            return level
        if name == "lead_window_ms":
            if level <= 0:
                raise ValueError("lead_window_ms must be positive")
            self.lead_window_ms = level
            if self.lead is not None:
                self.lead.window_ns = self._lead_ns()
            return level
        if name == "pending_fence":
            if level not in (0.0, 1.0):
                raise ValueError("pending_fence must be 0 or 1")
            self.fence.enabled = bool(level)
            return level
        if name == "alpha_cap_bps":
            if self.alpha is None:
                raise ValueError("alpha is not enabled on this maker")
            self.alpha.set_cap(level)
            return level
        if name in ("as_prior_bps", "as_half_life_fills"):
            if self.book is None:
                raise ValueError("as_premium is not enabled on this maker")
            if name == "as_prior_bps":
                if level < 0:
                    raise ValueError("as_prior_bps must be >= 0")
                self.book.prior_bps = level
            else:
                self.book.set_half_life(level)
            return level
        if name in ("quote_min_margin_bps", "quote_premium_weight", "quote_gamma"):
            if self.model is None:
                raise ValueError("quote_model is not set on this maker")
            self.model.set_param(name.removeprefix("quote_"), level)
            return level
        raise ValueError(f"{name!r} is not a kit parameter; choose from {', '.join(self.TUNABLE)}")

    def set_engine_param(self, name: str, value: float) -> None:
        """Tell the quote model an engine parameter changed (``half_spread_bps``, ``skew_bps``,
        ``vol_k``) when the model follows it."""
        model = self.model
        if model is not None and name in getattr(model, "engine_params", ()):
            model.set_param(name, value)  # type: ignore[attr-defined]
