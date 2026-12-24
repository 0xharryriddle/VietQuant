"""Execution algorithms for the bar engine as a strategy wrapper.

:class:`AlgoStrategy` wraps any bar-engine strategy.  An order the inner strategy submits through
``ctx.order`` (a plain market or limit order; conditional and auction orders pass through) can be
taken over by an execution algorithm: the wrapper records it as a *parent*, returns a negative
parent id, and works it as *child* orders over the following bars.  Children are ordinary engine
orders (day-limited), so every venue rule, cost, slippage and participation cap still applies.
Fills of the children are reported to the inner strategy's ``on_fill`` under the parent id.

Timing follows the engine's causality rule: children submitted while bar ``t`` is processed
execute in bar ``t + 1`` or later.  An algorithm therefore sizes a slice from what is known at
``t`` (for POV the volume of the bar that just closed).  A hard participation cap needs the
engine's ``max_participation`` set to the same rate; the algorithm alone only targets it.

Algorithms: :class:`Twap`, :class:`Vwap` (explicit or historical profile), :class:`Pov`,
:class:`Iceberg`, :class:`SpreadGated` (gates another algorithm on an estimated spread) and
:class:`ScheduleAlgo` (works the parent along an Almgren-Chriss, Obizhaeva-Wang or
Gatheral-Schied-Slynko schedule of :mod:`vietquant.optimal.execution`).  Each implements
``children(parent, view) -> list[ChildSpec]``, called once per bar with a causal view.

Reports: :meth:`AlgoStrategy.reports` gives one :class:`ParentReport` per parent with the average
fill price and the implementation shortfall against the decision price (the last close when the
parent was submitted): ``side * (avg_fill - decision) * filled`` plus fees, and the opportunity
cost of the unfilled remainder marked at the last close seen.

Vietnam: child quantities are multiples of the instrument lot (100 on HOSE); ``max_child_qty``
caps one child order; ``rules`` (a ``MarketRules``, a ``Rulebook`` or a symbol mapping of them)
stops slicing while the bar is locked at the ceiling (buys) or the floor (sells), using the
engine's definition (``rules.limits(previous close)`` of the rule version in force on the bar's
venue date, tick-rounded; all four prices equal at the limit); ``band`` is an explicit numeric
override.  ``child_type="at_open"`` / ``"at_close"`` sends children to the ATO / ATC auction,
which is never done unless asked.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol

from vietquant.backtest.strategy import Context, OrderSink, OrderSpec, Strategy
from vietquant.core.domain import (
    Bar,
    Fill,
    Instrument,
    OrderType,
    Side,
    TimeInForce,
    from_ns,
)
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook
from vietquant.optimal.execution import (
    almgren_chriss,
    exponential_kernel,
    gss_optimal_strategy,
    linear_kernel,
    ow_discrete_schedule,
    power_law_kernel,
    round_schedule_to_lots,
)

_ZERO = Decimal(0)
_CHILD_TYPES = {
    "market": OrderType.MARKET,
    "limit": OrderType.LIMIT,
    "at_open": OrderType.AT_OPEN,
    "at_close": OrderType.AT_CLOSE,
}


@dataclass(frozen=True, slots=True)
class ChildSpec:
    """A child order an algorithm asks for: positive ``quantity`` (rounded down to lots by the
    wrapper), ``kind`` ``market`` / ``limit`` / ``at_open`` / ``at_close``, a ``limit`` price for
    limit children and the time in force (``day`` by default: on daily bars the child lapses after
    its bar; on intraday bars it works until its trading day ends, counted as open quantity)."""

    quantity: Decimal
    kind: str = "market"
    limit: Decimal | None = None
    tif: TimeInForce = TimeInForce.DAY

    def __post_init__(self) -> None:
        if self.kind not in _CHILD_TYPES:
            raise ValueError(f"kind must be one of {sorted(_CHILD_TYPES)}")
        if (self.kind == "limit") != (self.limit is not None):
            raise ValueError("limit children need a limit price and only they carry one")


@dataclass(slots=True)
class ParentOrder:
    """A parent order being worked.  ``state`` is scratch space for its algorithm."""

    id: int
    symbol: str
    side: Side
    quantity: Decimal
    limit: Decimal | None
    tag: str
    algo: Any
    decision_ts: int
    decision_price: Decimal
    filled: Decimal = _ZERO
    notional: Decimal = _ZERO
    fees: Decimal = _ZERO
    bars: int = 0  # bars of the symbol seen since the parent was submitted
    status: str = "working"  # working | done | cancelled | unfilled
    children: list[int] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    last_close: Decimal | None = None

    @property
    def remaining(self) -> Decimal:
        return self.quantity - self.filled


@dataclass(frozen=True, slots=True)
class ParentReport:
    """Outcome of one parent order.  ``shortfall`` is the cash implementation shortfall of the
    executed part against the decision price (positive = cost, fees excluded); ``opportunity``
    marks the unfilled part at the last close; ``fees`` are the children's fees."""

    id: int
    symbol: str
    side: str
    quantity: Decimal
    filled: Decimal
    status: str
    decision_price: Decimal
    avg_price: Decimal | None
    shortfall: Decimal
    shortfall_bps: Decimal | None
    opportunity: Decimal
    fees: Decimal
    children: tuple[int, ...]
    bars: int


class BarView:
    """What an algorithm may look at: only data up to the current bar."""

    __slots__ = ("_ctx", "_wrapper", "bar", "instrument", "open_quantity", "parent")

    def __init__(
        self,
        ctx: Context,
        wrapper: AlgoStrategy,
        parent: ParentOrder,
        bar: Bar,
        open_quantity: Decimal,
    ) -> None:
        self._ctx = ctx
        self._wrapper = wrapper
        self.parent = parent
        self.bar = bar
        self.instrument = ctx.priced(parent.symbol)  # prices on the venue's tick ladder
        self.open_quantity = open_quantity  # unfilled quantity of the parent's open children

    @property
    def ts_ns(self) -> int:
        return self._ctx.ts_ns

    @property
    def k(self) -> int:
        """Bars of the symbol since submission: 0 on the bar the parent was submitted."""
        return self.parent.bars

    def history(self, field_name: str = "close", n: int = 1) -> list[Decimal]:
        """Up to ``n`` latest values of the symbol, the current bar included."""
        return self._ctx.history(self.parent.symbol, n, field_name)

    def cancel_children(self) -> None:
        """Cancel the parent's open children (an iceberg re-quote)."""
        self._wrapper._cancel_children(self._ctx, self.parent)
        self.open_quantity = _ZERO

    def band(self) -> tuple[Decimal, Decimal] | None:
        """``(floor, ceiling)`` of the daily price band around the current close (the band the
        next bar trades in), from the wrapper's ``rules`` or ``band``; ``None`` without either.
        Tick-rounded inward, as the engine defines it."""
        return self._wrapper._limits(self.bar, self.bar.close, self.instrument)


class ExecAlgo(Protocol):
    def children(self, parent: ParentOrder, view: BarView) -> list[ChildSpec]:
        """Children to send now (before the wrapper's lot rounding and caps)."""
        ...


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _check_child_type(kind: str) -> str:
    if kind not in ("market", "at_open", "at_close"):
        raise ValueError("child_type must be 'market', 'at_open' or 'at_close'")
    return kind


def _lots(parent: ParentOrder, instrument: Instrument) -> int:
    return int(parent.quantity / instrument.lot_size)


def _target_size(
    parent: ParentOrder, view: BarView, target_lots: int, kind: str
) -> list[ChildSpec]:
    """Child that brings the filled + open quantity up to ``target_lots`` lots."""
    size = target_lots * view.instrument.lot_size - parent.filled - view.open_quantity
    return [ChildSpec(size, kind)] if size > 0 else []


@dataclass(frozen=True, slots=True)
class Twap:
    """Equal slices: ``slices`` slices, one every ``every`` bars starting with the bar the parent
    arrives on.  Slice sizes are lot multiples that sum to the parent (the first ``L mod n``
    slices carry one extra lot).  A slice that did not fill is carried into the next one, and
    after the last slice whatever remains keeps being sent each bar."""

    slices: int = 10
    every: int = 1
    child_type: str = "market"

    def __post_init__(self) -> None:
        _positive_int(self.slices, "slices")
        _positive_int(self.every, "every")
        _check_child_type(self.child_type)

    def schedule(self, lots: int) -> list[int]:
        """Lots per slice."""
        base, extra = divmod(lots, self.slices)
        return [base + (1 if i < extra else 0) for i in range(self.slices)]

    def children(self, parent: ParentOrder, view: BarView) -> list[ChildSpec]:
        lots = _lots(parent, view.instrument)
        j = view.k // self.every
        if view.k % self.every and j < self.slices:
            return []
        target = lots if j >= self.slices else sum(self.schedule(lots)[: j + 1])
        return _target_size(parent, view, target, self.child_type)


@dataclass(frozen=True, slots=True)
class Vwap:
    """Follow a volume profile: the cumulative target is ``Q * cumulative profile``.

    ``profile`` is a sequence of nonnegative weights over ``len(profile)`` bars (normalised), or
    ``"historical"``: the weight of bar ``i`` after arrival is the mean volume of the bars that
    sat ``period``, ``2 * period``, ... (up to ``lookback``) bars before the bar the slice trades in
    (slice ``i`` is sent on the arrival bar plus ``i`` and trades one bar later), at the same phase
    (``period`` = bars per session, default ``horizon``), known when the parent arrives.  With no
    usable history the profile is uniform; phases without history get the average phase.
    Cumulative lots are rounded down, the last bar of the horizon targets the whole parent, and
    the remainder keeps being sent after it.
    """

    profile: Sequence[float] | str = "historical"
    horizon: int | None = None
    period: int | None = None
    lookback: int = 5
    child_type: str = "market"

    def __post_init__(self) -> None:
        _check_child_type(self.child_type)
        _positive_int(self.lookback, "lookback")
        if isinstance(self.profile, str):
            if self.profile != "historical":
                raise ValueError("profile must be 'historical' or a sequence of weights")
            if self.horizon is None:
                raise ValueError("the historical profile needs horizon")
        else:
            weights = list(self.profile)
            if (
                not weights
                or any(not math.isfinite(w) or w < 0 for w in weights)
                or not sum(weights) > 0
            ):
                raise ValueError("profile weights must be nonnegative with a positive sum")
            if self.horizon not in (None, len(weights)):
                raise ValueError("horizon must equal len(profile)")
        if self.horizon is not None:
            _positive_int(self.horizon, "horizon")
        if self.period is not None:
            _positive_int(self.period, "period")

    def weights(self, view: BarView) -> list[float]:
        if not isinstance(self.profile, str):
            total = float(sum(self.profile))
            return [w / total for w in self.profile]
        horizon = self.horizon
        assert horizon is not None
        period = self.period or horizon
        if period < horizon:
            raise ValueError("period must be at least horizon")
        volumes = view.history("volume", self.lookback * period + 1)
        last = len(volumes) - 1
        known: list[float | None] = []
        for i in range(horizon):
            seen = [
                float(volumes[last + 1 + i - j * period])
                for j in range(1, self.lookback + 1)
                if last + 1 + i - j * period >= 0
            ]
            known.append(sum(seen) / len(seen) if seen else None)
        present = [w for w in known if w is not None]
        if not present or sum(present) <= 0:
            return [1.0 / horizon] * horizon
        fill = sum(present) / len(present)  # phases without history get the average phase
        raw = [fill if w is None else w for w in known]
        total = sum(raw)
        return [w / total for w in raw]

    def children(self, parent: ParentOrder, view: BarView) -> list[ChildSpec]:
        if "weights" not in parent.state:
            parent.state["weights"] = self.weights(view)
            parent.state["cum"] = [
                sum(parent.state["weights"][: i + 1]) for i in range(len(parent.state["weights"]))
            ]
        cum = parent.state["cum"]
        lots = _lots(parent, view.instrument)
        if view.k >= len(cum) - 1:
            target = lots
        else:
            target = min(lots, math.floor(lots * cum[view.k] + 1e-9))
        return _target_size(parent, view, target, self.child_type)


@dataclass(frozen=True, slots=True)
class Pov:
    """Percentage of volume: each bar sends ``rate`` times the volume of the bar that just
    closed (the causal forecast of the next bar's volume), capped by ``max_slice`` and by what is
    left.  The wrapper rounds the slice down to lots.  On constant volume ``V`` a parent of ``Q``
    shares finishes in ``ceil(Q / (rate * V))`` bars.  Set the engine's ``max_participation`` to
    ``rate`` for a hard per-bar cap when volume varies."""

    rate: Decimal = Decimal("0.1")
    max_slice: Decimal | None = None
    child_type: str = "market"

    def __post_init__(self) -> None:
        if not Decimal(0) < self.rate <= 1:
            raise ValueError("rate must lie in (0, 1]")
        if self.max_slice is not None and not self.max_slice > 0:
            raise ValueError("max_slice must be positive")
        _check_child_type(self.child_type)

    def children(self, parent: ParentOrder, view: BarView) -> list[ChildSpec]:
        size = self.rate * view.bar.volume - view.open_quantity
        if self.max_slice is not None:
            size = min(size, self.max_slice)
        return [ChildSpec(size, self.child_type)] if size > 0 else []


@dataclass(frozen=True, slots=True)
class Iceberg:
    """Show ``display`` shares at a time as a resting limit order; when it has filled, wait
    ``refresh`` bars and show the next.  The limit is the parent's limit price, else the last
    close moved passively by ``offset_ticks`` ticks (buys below, sells above).  With
    ``reprice=True`` (parent without limit) an unfilled display is cancelled and re-quoted
    whenever the passive price moved."""

    display: Decimal
    refresh: int = 0
    offset_ticks: int = 0
    reprice: bool = False

    def __post_init__(self) -> None:
        if not self.display > 0:
            raise ValueError("display must be positive")
        if isinstance(self.refresh, bool) or not isinstance(self.refresh, int) or self.refresh < 0:
            raise ValueError("refresh must be a nonnegative integer")
        if isinstance(self.offset_ticks, bool) or self.offset_ticks < 0:
            raise ValueError("offset_ticks must be a nonnegative integer")

    def children(self, parent: ParentOrder, view: BarView) -> list[ChildSpec]:
        inst = view.instrument
        if parent.limit is not None:
            price = parent.limit
        else:
            passive = inst.shift_price(view.bar.close, -parent.side.sign * self.offset_ticks)
            price = inst.round_price(passive, parent.side)
        state = parent.state
        if view.open_quantity > 0:
            if not (self.reprice and parent.limit is None and state.get("price") != price):
                return []
            view.cancel_children()
        elif state.get("idle", 0) < self.refresh and state.get("shown"):
            state["idle"] = state.get("idle", 0) + 1
            return []
        state["idle"] = 0
        state["shown"] = True
        state["price"] = price
        size = min(self.display, parent.remaining)
        return [ChildSpec(size, "limit", price, TimeInForce.GTC)]


def corwin_schultz_spread(high1: float, low1: float, high2: float, low2: float) -> float:
    """Corwin-Schultz (2012) high-low spread estimate (fraction of price) from two consecutive
    bars, floored at 0."""
    beta = math.log(high1 / low1) ** 2 + math.log(high2 / low2) ** 2
    gamma = math.log(max(high1, high2) / min(low1, low2)) ** 2
    k = 3.0 - 2.0 * math.sqrt(2.0)
    alpha = (math.sqrt(2.0 * beta) - math.sqrt(beta)) / k - math.sqrt(gamma / k)
    return max(0.0, 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha)))


def _high_low_spread(view: BarView) -> float | None:
    highs, lows = view.history("high", 2), view.history("low", 2)
    if len(highs) < 2:
        return None
    return corwin_schultz_spread(*(float(x) for x in (highs[0], lows[0], highs[1], lows[1])))


@dataclass(frozen=True, slots=True)
class SpreadGated:
    """Run ``inner`` only while the estimated spread is at most ``max_spread_bps``.

    Bars carry no quote, so the default ``estimator`` is the Corwin-Schultz high-low estimate
    from the last two bars (``None`` with less history: the gate stays open).  An estimate is a
    statistical proxy; pass your own ``estimator(view) -> fraction | None`` (for example from
    quote data) to gate on a real spread.  After ``max_wait`` consecutive closed bars the gate is
    forced open once.  Time-based algorithms catch up after the gate reopens because they target
    a cumulative quantity."""

    inner: ExecAlgo
    max_spread_bps: float
    max_wait: int | None = None
    estimator: Callable[[BarView], float | None] | None = None

    def __post_init__(self) -> None:
        if not self.max_spread_bps >= 0:
            raise ValueError("max_spread_bps must be nonnegative")
        if self.max_wait is not None:
            _positive_int(self.max_wait, "max_wait")

    def children(self, parent: ParentOrder, view: BarView) -> list[ChildSpec]:
        spread = (self.estimator or _high_low_spread)(view)
        waited = parent.state.get("waited", 0)
        if spread is not None and spread * 10_000.0 > self.max_spread_bps:
            if self.max_wait is None or waited + 1 < self.max_wait:
                parent.state["waited"] = waited + 1
                return []
        parent.state["waited"] = 0
        return self.inner.children(parent, view)


_SCHEDULE_MODELS = ("ac", "ow", "gss")
_SCHEDULE_PARAMS = ("sigma", "eta", "gamma", "risk_aversion", "rho", "beta", "t0", "t_max")
_SCHEDULE_KERNELS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    # kernel -> (required, optional) parameters
    "exponential": (frozenset({"rho"}), frozenset()),
    "power_law": (frozenset({"beta"}), frozenset({"t0"})),
    "linear": (frozenset({"t_max"}), frozenset()),
}
_SCHEDULE_CHILD_TYPES = ("market", "limit", "at_open", "at_close")


@functools.lru_cache(maxsize=256)
def _schedule_weights(algo: ScheduleAlgo) -> tuple[float, ...]:
    """Analytic fractions of the parent per slice (sum 1) for ``algo``'s model."""
    n = algo.slices
    if algo.model == "ac":
        assert algo.sigma is not None and algo.eta is not None
        raw = almgren_chriss(
            1.0, n, algo.horizon, algo.sigma, algo.eta, algo.gamma or 0.0, algo.risk_aversion or 0.0
        ).trades
    else:
        if n < 2:
            raise ValueError(
                f"{algo.model} trades at both ends of the horizon: slices must be >= 2"
            )
        if algo.model == "ow":
            assert algo.rho is not None
            raw = ow_discrete_schedule(1.0, n - 1, algo.horizon, algo.rho)
        else:
            if algo.kernel == "exponential":
                assert algo.rho is not None
                kernel = exponential_kernel(1.0, algo.rho)
            elif algo.kernel == "power_law":
                assert algo.beta is not None
                kernel = power_law_kernel(1.0, algo.beta, 1.0 if algo.t0 is None else algo.t0)
            else:
                assert algo.t_max is not None
                kernel = linear_kernel(1.0, algo.t_max)
            times = [algo.horizon * i / (n - 1) for i in range(n)]
            raw = gss_optimal_strategy(times, kernel, 1.0).trades
    if min(raw) < -1e-9:
        raise ValueError(
            f"the {algo.model} schedule buys back part of the order (a negative slice); "
            "a one-way parent cannot follow it: use a convex decaying kernel"
        )
    clean = [max(x, 0.0) for x in raw]
    total = math.fsum(clean)
    return tuple(x / total for x in clean)


@dataclass(frozen=True, slots=True)
class ScheduleAlgo:
    """Work the parent along an analytic optimal-execution schedule of
    :mod:`vietquant.optimal.execution`; a slice every ``every`` bars from the arrival bar.

    ``model`` picks the schedule (every parameter below is in the model's own units; ``horizon``
    is the model time ``T`` the ``slices`` slices span):

    * ``"ac"``: Almgren-Chriss (2000).  ``slices`` equal periods of ``horizon / slices`` with one
      slice at the start of each; ``sigma`` (price per sqrt(time)) and ``eta`` (temporary impact,
      price per share per share/time) are required, ``gamma`` (permanent impact, default 0) and
      ``risk_aversion`` (default 0 = TWAP) optional.  A trader that is more risk averse front-loads
      (the ``sinh`` schedule).
    * ``"ow"``: Obizhaeva-Wang (2013), resilience ``rho`` (1/time) required.  ``slices`` (>= 2)
      equally spaced trade times ``0, T/(slices-1), ..., T``: a block at each end and equal slices
      in between.
    * ``"gss"``: Gatheral-Schied-Slynko (2012) for a transient-impact decay ``kernel``
      (``"exponential"`` with ``rho``, ``"power_law"`` with ``beta`` and optional ``t0``,
      ``"linear"`` with ``t_max``) at the same ``slices`` (>= 2) trade times; the minimiser must
      not buy back, which convex decaying kernels guarantee.

    A parameter that does not belong to the model is rejected.  The schedule is a fixed function
    of the parameters (:meth:`weights`: fractions of the parent, sum 1); it is rounded to whole
    lots once, when the parent arrives, with the largest-remainder rule of
    :func:`~vietquant.optimal.execution.round_schedule_to_lots` (:meth:`plan`), so the lot
    slices sum to the parent.  Like :class:`Twap`, each bar targets the cumulative quantity: a
    slice that did not fill is carried forward, and after the last slice whatever remains keeps
    being sent every bar.

    ``child_type`` is ``market`` (default), ``at_open`` / ``at_close`` or ``limit``.  A limit
    child is priced at the parent's limit, else at the last close moved ``limit_ticks`` ticks
    through the market (buys up, sells down; ``0`` = the last close), clipped into the daily price
    band of the wrapper's ``rules`` / ``band`` (:meth:`BarView.band`) and snapped to the tick grid
    passively (buys down, sells up).  An unfilled day limit child lapses after its bar on daily
    bars and is carried into the next slice; on intraday bars it keeps working at its price until
    its trading day ends, and the slices only send what it does not already cover.
    """

    model: str
    horizon: float
    slices: int = 10
    every: int = 1
    sigma: float | None = None
    eta: float | None = None
    gamma: float | None = None
    risk_aversion: float | None = None
    rho: float | None = None
    kernel: str | None = None
    beta: float | None = None
    t0: float | None = None
    t_max: float | None = None
    child_type: str = "market"
    limit_ticks: int = 0

    def __post_init__(self) -> None:
        if self.model not in _SCHEDULE_MODELS:
            raise ValueError(f"model must be one of {list(_SCHEDULE_MODELS)}")
        _positive_int(self.slices, "slices")
        _positive_int(self.every, "every")
        if (
            isinstance(self.horizon, bool)
            or not isinstance(self.horizon, int | float)
            or not math.isfinite(self.horizon)
            or self.horizon <= 0
        ):
            raise ValueError("horizon must be a positive finite number")
        if self.child_type not in _SCHEDULE_CHILD_TYPES:
            raise ValueError(f"child_type must be one of {list(_SCHEDULE_CHILD_TYPES)}")
        if isinstance(self.limit_ticks, bool) or not isinstance(self.limit_ticks, int):
            raise ValueError("limit_ticks must be an integer")
        if self.limit_ticks < 0 or (self.limit_ticks and self.child_type != "limit"):
            raise ValueError("limit_ticks is a nonnegative offset of limit children")
        required: frozenset[str]
        optional: frozenset[str]
        if self.model == "ac":
            required, optional = frozenset({"sigma", "eta"}), frozenset({"gamma", "risk_aversion"})
        elif self.model == "ow":
            required, optional = frozenset({"rho"}), frozenset()
        else:
            if self.kernel not in _SCHEDULE_KERNELS:
                raise ValueError(f"kernel must be one of {list(_SCHEDULE_KERNELS)} for model gss")
            required, optional = _SCHEDULE_KERNELS[self.kernel]
        if self.model != "gss" and self.kernel is not None:
            raise ValueError("kernel belongs to model 'gss'")
        given = {name for name in _SCHEDULE_PARAMS if getattr(self, name) is not None}
        missing = sorted(required - given)
        if missing:
            raise ValueError(f"model {self.model!r} needs {', '.join(missing)}")
        extra = sorted(given - required - optional)
        if extra:
            raise ValueError(f"{', '.join(extra)} do not belong to model {self.model!r}")
        _schedule_weights(self)  # validate the numbers once, at construction

    def weights(self) -> tuple[float, ...]:
        """The analytic schedule: the fraction of the parent in each of the ``slices`` slices."""
        return _schedule_weights(self)

    def plan(self, lots: int) -> list[int]:
        """Lots per slice for a parent of ``lots`` lots: the analytic weights rounded with the
        largest-remainder rule (sums to ``lots``, each slice within one lot of its target)."""
        if isinstance(lots, bool) or not isinstance(lots, int) or lots < 0:
            raise ValueError("lots must be a nonnegative integer")
        if lots == 0:
            return [0] * self.slices
        rounded, odd = round_schedule_to_lots([w * lots for w in self.weights()], 1)
        assert odd == 0
        return rounded

    def _limit_price(self, parent: ParentOrder, view: BarView) -> Decimal:
        instrument = view.instrument
        if parent.limit is not None:
            price = parent.limit
        else:
            price = instrument.shift_price(view.bar.close, parent.side.sign * self.limit_ticks)
        band = view.band()
        if band is not None:
            price = min(max(price, band[0]), band[1])
        return instrument.round_price(price, parent.side)

    def children(self, parent: ParentOrder, view: BarView) -> list[ChildSpec]:
        state = parent.state
        if "cum" not in state:
            state["lots"] = _lots(parent, view.instrument)
            state["cum"] = list(itertools.accumulate(self.plan(state["lots"])))
        j = view.k // self.every
        if view.k % self.every and j < self.slices:
            return []
        target = state["lots"] if j >= self.slices else state["cum"][j]
        size = target * view.instrument.lot_size - parent.filled - view.open_quantity
        if size <= 0:
            return []
        if self.child_type == "limit":
            return [ChildSpec(size, "limit", self._limit_price(parent, view))]
        return [ChildSpec(size, self.child_type)]


class _AlgoSink:
    """Order channel for the inner strategy: forwards everything but takes over selected
    orders."""

    def __init__(self, owner: AlgoStrategy, sink: OrderSink, ctx: Context) -> None:
        self._owner = owner
        self._sink = sink
        self._ctx = ctx

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sink, name)

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        limit_price: Decimal | None,
        tif: TimeInForce,
        tag: str,
        order_type: OrderType = OrderType.MARKET,
        spec: OrderSpec | None = None,
    ) -> int:
        owner = self._owner
        if spec is None and order_type in (OrderType.MARKET, OrderType.LIMIT):
            algo = owner._select(tag, quantity)
            if algo is not None:
                return owner._adopt(self._ctx, algo, symbol, side, quantity, limit_price, tag)
        return self._sink.submit(symbol, side, quantity, limit_price, tif, tag, order_type, spec)

    def cancel(self, order_id: int) -> bool:
        if order_id in self._owner.parents:
            return self._owner._cancel_parent(self._ctx, order_id)
        return self._sink.cancel(order_id)


class AlgoStrategy(Strategy):
    """Run ``inner`` with execution algorithms.

    ``algo`` handles every market or limit order of at least ``min_quantity`` shares; ``by_tag``
    maps an order tag to the algorithm for that tag (it wins over ``algo``).  Other orders go to
    the engine untouched.  ``max_child_qty`` caps one child order; ``rules`` (or the numeric
    override ``band``) pauses slicing while the bar is locked against the parent's side.  State
    is reset in ``on_start``.
    """

    name = "algo"

    def __init__(
        self,
        inner: Strategy,
        algo: ExecAlgo | None = None,
        *,
        by_tag: Mapping[str, ExecAlgo] | None = None,
        min_quantity: Decimal = _ZERO,
        max_child_qty: Decimal | None = None,
        rules: MarketRules | Rulebook | Mapping[str, MarketRules | Rulebook] | None = None,
        band: Decimal | None = None,
    ) -> None:
        if not isinstance(inner, Strategy):
            raise ValueError("inner must be a Strategy")
        if algo is None and not by_tag:
            raise ValueError("give algo and/or by_tag")
        if max_child_qty is not None and not max_child_qty > 0:
            raise ValueError("max_child_qty must be positive")
        if band is not None and not Decimal(0) < band < 1:
            raise ValueError("band must lie in (0, 1)")
        if min_quantity < 0:
            raise ValueError("min_quantity must be nonnegative")
        super().__init__(inner=inner.name, inner_params=inner.params)
        self.name = f"algo_{inner.name}"
        self.inner = inner
        self.algo = algo
        self.by_tag = dict(by_tag or {})
        self.min_quantity = min_quantity
        self.max_child_qty = max_child_qty
        self.rules = rules
        self.band = band
        self.parents: dict[int, ParentOrder] = {}
        # by child order id: the bar engine's int ids, the runtime's client order ids
        self._child_parent: dict[int | str, int] = {}
        self._child_filled: dict[int | str, Decimal] = {}
        self._child_qty: dict[int | str, Decimal] = {}
        self._next = 0

    # -- strategy hooks ---------------------------------------------------------------

    def _wrap(self, ctx: Context) -> Context:
        return ctx.with_sink(_AlgoSink(self, ctx.sink, ctx), owner=self.inner)  # type: ignore[arg-type]

    def _vq_wrap_inner(self, ctx: Context) -> Context:
        return self._wrap(ctx)

    def on_start(self, ctx: Context) -> None:
        self.parents.clear()
        self._child_parent.clear()
        self._child_filled.clear()
        self._child_qty.clear()
        self._next = 0
        self.inner.on_start(self._wrap(ctx))

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        parent_id = self._child_parent.get(fill.order_id)
        if parent_id is None:
            self.inner.on_fill(self._wrap(ctx), fill)
            return
        parent = self.parents[parent_id]
        parent.filled += fill.quantity
        parent.notional += fill.quantity * fill.price
        parent.fees += fill.fee
        self._child_filled[fill.order_id] += fill.quantity
        if parent.status == "working" and parent.remaining <= 0:
            parent.status = "done"
        self.inner.on_fill(self._wrap(ctx), dataclasses.replace(fill, order_id=parent_id))

    def on_bar(self, ctx: Context) -> None:
        self.inner.on_bar(self._wrap(ctx))
        for parent in list(self.parents.values()):
            if parent.status == "working":
                self._advance(ctx, parent)

    def on_end(self, ctx: Context) -> None:
        for parent in self.parents.values():
            if parent.status == "working":
                parent.status = "unfilled"
        self.inner.on_end(self._wrap(ctx))

    # -- parents ----------------------------------------------------------------------

    def _select(self, tag: str, quantity: Decimal) -> ExecAlgo | None:
        if tag in self.by_tag:
            return self.by_tag[tag]
        if self.algo is not None and quantity >= self.min_quantity:
            return self.algo
        return None

    def _adopt(
        self,
        ctx: Context,
        algo: ExecAlgo,
        symbol: str,
        side: Side,
        quantity: Decimal,
        limit: Decimal | None,
        tag: str,
    ) -> int:
        price = ctx.price(symbol)
        if price is None:
            raise ValueError(f"no price yet for {symbol}: cannot start an algo order")
        self._next -= 1
        self.parents[self._next] = ParentOrder(
            self._next, symbol, side, quantity, limit, tag, algo, ctx.ts_ns, price
        )
        return self._next

    def _cancel_children(self, ctx: Context, parent: ParentOrder) -> None:
        open_ids = {o.id for o in ctx.open_orders(parent.symbol)}
        for child in parent.children:
            if child in open_ids:
                ctx.cancel(child)

    def _cancel_parent(self, ctx: Context, parent_id: int) -> bool:
        parent = self.parents[parent_id]
        if parent.status != "working":
            return False
        self._cancel_children(ctx, parent)
        parent.status = "cancelled"
        return True

    def _open_quantity(self, ctx: Context, parent: ParentOrder) -> Decimal:
        open_ids = {o.id for o in ctx.open_orders(parent.symbol)}
        return sum(
            (self._child_qty[c] - self._child_filled[c] for c in parent.children if c in open_ids),
            _ZERO,
        )

    def _limits(
        self, bar: Bar, previous: Decimal, instrument: Instrument
    ) -> tuple[Decimal, Decimal] | None:
        """``(floor, ceiling)`` for ``bar`` given the previous close, or ``None``.

        ``band`` (explicit override) gives ``previous * (1 -/+ band)`` rounded to the instrument's
        price grid (floor up, ceiling down).  Otherwise the symbol's rules decide:
        ``rules.limits(previous)`` of the rule version in force on the bar's venue date (the
        engine's definition; the wide first-day band is not applied)."""
        if self.band is not None:
            return (
                instrument.round_price(previous * (1 - self.band), Side.SELL),
                instrument.round_price(previous * (1 + self.band), Side.BUY),
            )
        rules = self.rules
        source = rules.get(bar.symbol) if isinstance(rules, Mapping) else rules
        if source is None:
            return None
        from vietquant.markets.rulebook import Rulebook, rules_on

        tz = (source.latest.rules if isinstance(source, Rulebook) else source).calendar.tz
        return rules_on(source, from_ns(bar.ts_ns).astimezone(tz).date()).limits(previous)

    def _locked(
        self, side: Side, bar: Bar, previous: Decimal | None, instrument: Instrument
    ) -> bool:
        """Whether the bar is locked against ``side``: all four prices equal at the ceiling (a
        buy) or floor (a sell) of the day's price band."""
        if previous is None or not bar.open == bar.high == bar.low == bar.close:
            return False
        limits = self._limits(bar, previous, instrument)
        if limits is None:
            return False
        floor, ceiling = limits
        return bar.close >= ceiling if side is Side.BUY else bar.close <= floor

    def _advance(self, ctx: Context, parent: ParentOrder) -> None:
        bar = ctx.data.bar(parent.symbol)
        if bar is None:
            return
        instrument = ctx.priced(parent.symbol)
        closes = ctx.history(parent.symbol, 2)
        previous = closes[0] if len(closes) == 2 else None
        parent.last_close = bar.close
        try:
            if parent.remaining <= 0:
                parent.status = "done"
                return
            if self._locked(parent.side, bar, previous, instrument):
                return
            view = BarView(ctx, self, parent, bar, self._open_quantity(ctx, parent))
            for spec in parent.algo.children(parent, view):
                self._send(ctx, parent, spec, instrument, view.open_quantity)
        finally:
            parent.bars += 1

    def _send(
        self,
        ctx: Context,
        parent: ParentOrder,
        spec: ChildSpec,
        instrument: Instrument,
        open_quantity: Decimal,
    ) -> None:
        room = parent.remaining - open_quantity
        quantity = min(spec.quantity, room)
        if self.max_child_qty is not None:
            quantity = min(quantity, self.max_child_qty)
        quantity = instrument.round_quantity(quantity)
        if quantity <= 0:
            return
        child = ctx.order(
            parent.symbol,
            parent.side.sign * quantity,
            limit=spec.limit,
            tif=spec.tif,
            tag=f"algo:{parent.id}:{parent.tag}" if parent.tag else f"algo:{parent.id}",
            type=spec.kind,
        )
        if child:
            parent.children.append(child)
            self._child_parent[child] = parent.id
            self._child_filled[child] = _ZERO
            self._child_qty[child] = quantity

    # -- reporting --------------------------------------------------------------------

    def reports(self, ctx: Context | None = None) -> list[ParentReport]:
        """One report per parent.  Pass the last context (or none: the last close each parent
        saw is used) to mark the unfilled remainder."""
        out: list[ParentReport] = []
        for parent in self.parents.values():
            avg = parent.notional / parent.filled if parent.filled else None
            sign = parent.side.sign
            shortfall = sign * (avg - parent.decision_price) * parent.filled if avg else _ZERO
            mark = parent.last_close if parent.last_close is not None else parent.decision_price
            if ctx is not None and (px := ctx.price(parent.symbol)) is not None:
                mark = px
            bps = (
                sign * (avg - parent.decision_price) / parent.decision_price * 10_000
                if avg is not None
                else None
            )
            out.append(
                ParentReport(
                    parent.id,
                    parent.symbol,
                    parent.side.value,
                    parent.quantity,
                    parent.filled,
                    parent.status,
                    parent.decision_price,
                    avg,
                    shortfall,
                    bps,
                    sign * (mark - parent.decision_price) * parent.remaining,
                    parent.fees,
                    tuple(parent.children),
                    parent.bars,
                )
            )
        return out
