"""Extension registries: strategies, data sources, cost/slippage models and market makers.

Builders extend VietQuant in two ways, both resolved by name from lab configs, the CLI,
the local tools and ``vietquant app``:

* **Installed plugins** declare Python entry points in their package metadata::

      [project.entry-points."vietquant.strategies"]
      pairs_spread = "my_pkg.strategies:PairsSpread"

* **In-process registration** (notebooks, scripts, tests) calls ``register_*``.

Entry-point groups and the object each name must resolve to:

====================================  ============================================================
``vietquant.strategies``              a :class:`~vietquant.backtest.strategy.Strategy` subclass,
                                      instantiated with the config's ``strategy.params``
``vietquant.data_sources``            ``factory(params) -> MarketData`` for ``data.source``
``vietquant.cost_models``             ``factory(params) -> CostModel`` for ``costs.model``
``vietquant.slippage_models``         ``factory(params) -> SlippageModel`` for ``slippage.model``
``vietquant.market_makers``           ``factory(params, *, instrument, flow) -> MarketMaker``
                                      for an order-book ``agent.type``
====================================  ============================================================

Built-in names cannot be shadowed, and a name defined twice is an error rather than a
silent winner.  Entry points load lazily on first use.  Plugins run in this process with
the caller's privileges: installing one is trusting its code; nothing here is a sandbox.

The five registries above are the ones a lab config reads.  Other packages own more of them
(covariance estimators, benchmarks, providers, ...); :mod:`vietquant.layers` lists every one as a
*slot* of a layer.  Any name, built-in or installed, can be switched off there, and a registry
then refuses it like an unknown name.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib import import_module
from importlib.metadata import EntryPoint, entry_points
from threading import Lock
from typing import Any, Generic, TypeVar

from vietquant import layers

T = TypeVar("T")

_NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")


class PluginError(ValueError):
    """A plugin name is invalid, unknown, duplicated or failed to load."""


@dataclass(frozen=True, slots=True)
class PluginInfo:
    """Where a registered name comes from; ``error`` is set when loading failed and ``enabled``
    is false when the name is switched off (see :mod:`vietquant.layers`)."""

    kind: str
    name: str
    source: str
    target: str
    error: str | None = None
    enabled: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "source": self.source,
            "target": self.target,
            "status": "ok" if self.error is None else "error",
            "enabled": self.enabled,
            **({"error": self.error} if self.error else {}),
        }


@dataclass(frozen=True, slots=True)
class Lazy:
    """A built-in given as ``"module:attribute"``; it is imported when the name is first used,
    so listing a registry stays cheap and optional dependencies stay optional."""

    target: str

    def load(self) -> Any:
        module, _, attribute = self.target.partition(":")
        value: Any = import_module(module)
        for part in attribute.split(".") if attribute else ():
            value = getattr(value, part)
        return value


def lazy(target: str) -> Any:
    """Mark a built-in of a :class:`Registry` as loaded on first use (``"module:attribute"``)."""
    if not isinstance(target, str) or ":" not in target:
        raise PluginError("a lazy built-in is written 'module:attribute'")
    return Lazy(target)


class Registry(Generic[T]):
    """Name -> object lookup merging built-ins, in-process registrations and entry points.

    ``kind`` is the singular label used in messages (``"covariance estimator"``), ``group`` the
    entry-point group, ``check`` and ``expected`` say what a name must resolve to, and
    ``builtins`` returns the built-in names (values may be :func:`lazy`).  ``slot`` is the id
    under which :mod:`vietquant.layers` lists the registry (default: the group without
    ``vietquant.``) and ``usage`` one line on how a config or call refers to a name.
    ``name_pattern`` replaces the default rule for names (``[a-z][a-z0-9_]{0,47}``) where a slot
    already has names of another shape.
    """

    def __init__(
        self,
        kind: str,
        group: str,
        check: Callable[[object], bool],
        expected: str,
        builtins: Callable[[], dict[str, T]] = dict,
        *,
        reserved: tuple[str, ...] = (),
        reserved_in: str = "vietquant",
        slot: str | None = None,
        usage: str = "",
        name_pattern: str | None = None,
    ) -> None:
        self.kind = kind
        self.group = group
        self.slot = slot or group.removeprefix("vietquant.")
        self.expected = expected
        self.usage = usage
        self.reserved = frozenset(reserved)
        self.reserved_in = reserved_in  # the module that builds the reserved names
        self._builtins = builtins
        self._check = check
        self._expected = expected
        self._name = _NAME if name_pattern is None else re.compile(name_pattern)
        self._registered: dict[str, T] = {}
        self._loaded: dict[str, T] = {}
        self._lock = Lock()

    # ---------------------------------------------------------------- discovery
    def _entry_points(self) -> dict[str, EntryPoint]:
        found: dict[str, EntryPoint] = {}
        duplicates: set[str] = set()
        for point in entry_points(group=self.group):
            if point.name in found and found[point.name].value != point.value:
                duplicates.add(point.name)
            found[point.name] = point
        if duplicates:
            raise PluginError(
                f"{self.group} defines {sorted(duplicates)} in more than one distribution"
            )
        return found

    def _builtin_names(self) -> set[str]:
        return {*self._builtins(), *self.reserved}

    def known(self) -> set[str]:
        """Every name the registry has, switched off or not, without importing plugin code."""
        return {*self._builtin_names(), *self._registered, *self._entry_points()}

    def names(self) -> list[str]:
        """Every resolvable name, without importing plugin code.  Names that are switched off
        are left out."""
        return sorted(n for n in self.known() if not layers.is_disabled(self.slot, n))

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self.names()

    def is_disabled(self, name: str) -> bool:
        """Whether ``name`` is switched off (see :func:`vietquant.layers.disable`)."""
        return layers.is_disabled(self.slot, name)

    def require_enabled(self, name: str) -> None:
        """Raise :class:`PluginError` when ``name`` is switched off.  For code that implements a
        built-in itself (a reserved name) instead of calling :meth:`get`."""
        if layers.is_disabled(self.slot, name):
            raise PluginError(
                f"{self.kind} {name!r} is switched off (slot {self.slot!r}; see vietquant layers)"
            )

    # ---------------------------------------------------------------- lookup
    def get(self, name: str) -> T:
        """Resolve a built-in, registered or installed ``name``.

        Reserved names are implemented by the code that owns the slot and are not returned
        here.  Unknown names, names that are switched off and failed loads raise
        :class:`PluginError`.
        """
        self.require_enabled(name)
        builtins = self._builtins()
        if name in builtins:
            value = builtins[name]
            return self._lazy(name, value) if isinstance(value, Lazy) else value
        if name in self.reserved:
            raise PluginError(f"{self.kind} {name!r} is built into vietquant")
        with self._lock:
            if name in self._registered:
                return self._registered[name]
            if name in self._loaded:
                return self._loaded[name]
            point = self._entry_points().get(name)
            if point is None:
                raise PluginError(f"unknown {self.kind} {name!r}; choose from {self.names()}")
            value = self._load(point)
            self._loaded[name] = value
            return value

    def _lazy(self, name: str, value: Lazy) -> T:
        with self._lock:
            if name not in self._loaded:
                self._loaded[name] = value.load()
            return self._loaded[name]

    def _load(self, point: EntryPoint) -> T:
        self._validate(point.name)
        try:
            value = point.load()
        except Exception as exc:
            raise PluginError(
                f"{self.kind} plugin {point.name!r} failed to load ({type(exc).__name__})"
            ) from exc
        if not self._check(value):
            raise PluginError(f"{self.kind} plugin {point.name!r} is not {self._expected}")
        return value

    # ---------------------------------------------------------------- registration
    def register(self, name: str, value: T) -> T:
        """Register ``value`` under ``name`` for this process; returns ``value``."""
        self._validate(name)
        if not self._check(value):
            raise PluginError(f"{self.kind} {name!r} is not {self._expected}")
        with self._lock:
            if name in self._builtin_names() or name in self._registered:
                raise PluginError(f"{self.kind} {name!r} is already defined")
            if name in self._entry_points():
                raise PluginError(f"{self.kind} {name!r} is already provided by a plugin")
            self._registered[name] = value
        return value

    def unregister(self, name: str) -> None:
        """Remove an in-process registration (built-ins and entry points stay)."""
        with self._lock:
            if self._registered.pop(name, None) is None:
                raise PluginError(f"{self.kind} {name!r} is not registered in-process")

    def _validate(self, name: object) -> None:
        if not isinstance(name, str) or self._name.fullmatch(name) is None:
            raise PluginError(f"{self.kind} names must match {self._name.pattern}")

    # ---------------------------------------------------------------- introspection
    def describe(self) -> Iterator[PluginInfo]:
        """Yield one record per name, loading entry points to report failures.  Built-ins are
        not imported, and a name that is switched off is reported as such, not loaded."""
        builtins = self._builtins()
        for name in sorted(self._builtin_names()):
            target = _target(builtins[name]) if name in builtins else self.reserved_in
            yield PluginInfo(self.kind, name, "builtin", target, None, self._on(name))
        for name, value in sorted(self._registered.items()):
            yield PluginInfo(self.kind, name, "registered", _target(value), None, self._on(name))
        for name, point in sorted(self._entry_points().items()):
            source = point.dist.name if point.dist is not None else "unknown"
            error = None
            if name in self._builtin_names():
                error = f"{self.kind} plugin {name!r} shadows a built-in and is ignored"
            elif self._on(name):
                try:
                    self.get(name)
                except PluginError as exc:
                    error = str(exc)
            yield PluginInfo(self.kind, name, source, point.value, error, self._on(name))

    def _on(self, name: str) -> bool:
        return not layers.is_disabled(self.slot, name)


def _target(value: object) -> str:
    if isinstance(value, Lazy):
        return value.target
    module = getattr(value, "__module__", type(value).__module__)
    return f"{module}:{getattr(value, '__qualname__', type(value).__qualname__)}"


def _builtin_strategies() -> dict[str, Any]:
    from vietquant.backtest.executors import ExecutorControllerStrategy
    from vietquant.backtest.framework import FrameworkStrategy
    from vietquant.backtest.nested import NestedStrategy
    from vietquant.backtest.pipeline import PipelineStrategy
    from vietquant.backtest.statarb import PairsTrading, StatArbPCA
    from vietquant.backtest.strategy import STRATEGIES
    from vietquant.fund.strategies import (
        CarryStrategy,
        CrossSectionalMomentumLS,
        MultiFactorBlend,
        ResidualMomentumLS,
        RiskParityVolTarget,
        TimeSeriesMomentum,
        TrendFollowing,
        ValueMomentumLS,
    )
    from vietquant.macro.backtest import MacroFilterStrategy
    from vietquant.ml.strategy import MLSignalStrategy
    from vietquant.portfolio.strategy import OptimizedPortfolio

    builtins = dict(STRATEGIES)
    builtins["ml_signal"] = MLSignalStrategy
    builtins["optimized_portfolio"] = OptimizedPortfolio
    builtins["pipeline"] = PipelineStrategy
    builtins["executor_controller"] = ExecutorControllerStrategy
    builtins["framework"] = FrameworkStrategy
    builtins["nested"] = NestedStrategy
    builtins["macro_filter"] = MacroFilterStrategy
    builtins["tsmom"] = TimeSeriesMomentum
    builtins["trend_following"] = TrendFollowing
    builtins["xs_momentum_ls"] = CrossSectionalMomentumLS
    builtins["carry"] = CarryStrategy
    builtins["risk_parity_vol_target"] = RiskParityVolTarget
    builtins["residual_momentum_ls"] = ResidualMomentumLS
    builtins["value_momentum_ls"] = ValueMomentumLS
    builtins["stat_arb_pca"] = StatArbPCA
    builtins["pairs_trading"] = PairsTrading
    builtins["multi_factor_blend"] = MultiFactorBlend
    return builtins


def _is_strategy(value: object) -> bool:
    from vietquant.backtest.strategy import Strategy

    return isinstance(value, type) and issubclass(value, Strategy)


strategies: Registry[Any] = Registry(
    "strategy",
    "vietquant.strategies",
    _is_strategy,
    "a Strategy subclass",
    _builtin_strategies,
    usage='lab config: "strategy": {"name": N, "params": {...}}',
)
data_sources: Registry[Callable[..., Any]] = Registry(
    "data source",
    "vietquant.data_sources",
    callable,
    "a callable factory(params) -> MarketData",
    usage='lab config: "data": {"source": {"name": N, "params": {...}}}',
)
cost_models: Registry[Callable[..., Any]] = Registry(
    "cost model",
    "vietquant.cost_models",
    callable,
    "a callable factory(params) -> CostModel",
    usage='lab config: "costs": {"model": N, "params": {...}}',
)
slippage_models: Registry[Callable[..., Any]] = Registry(
    "slippage model",
    "vietquant.slippage_models",
    callable,
    "a callable factory(params) -> SlippageModel",
    usage='lab config: "slippage": {"model": N, "params": {...}}',
    reserved=(
        "none",
        "fixed_bps",
        "sqrt_impact",
        "fixed_spread",
        "volume_share",
        "almgren_chriss",
        "transient",
    ),
    reserved_in="vietquant.backtest.spec",
)
market_makers: Registry[Callable[..., Any]] = Registry(
    "market maker",
    "vietquant.market_makers",
    callable,
    "a callable factory(params, *, instrument, flow) -> MarketMaker",
    usage='order-book config: "agent": {"type": N, "params": {...}}',
    reserved=("avellaneda_stoikov",),
    reserved_in="vietquant.market.spec",
)

REGISTRIES: tuple[Registry[Any], ...] = (
    strategies,
    data_sources,
    cost_models,
    slippage_models,
    market_makers,
)


def register_strategy(name: str, cls: type) -> type:
    """Make a :class:`Strategy` subclass available as ``strategy.name``."""
    return strategies.register(name, cls)


def register_data_source(name: str, factory: Callable[..., Any]) -> Callable[..., Any]:
    """``factory(params) -> MarketData`` becomes ``data.source = {"name": name, ...}``."""
    return data_sources.register(name, factory)


def register_cost_model(name: str, factory: Callable[..., Any]) -> Callable[..., Any]:
    """``factory(params) -> CostModel`` becomes ``costs = {"model": name, ...}``."""
    return cost_models.register(name, factory)


def register_slippage_model(name: str, factory: Callable[..., Any]) -> Callable[..., Any]:
    """``factory(params) -> SlippageModel`` becomes ``slippage = {"model": name, ...}``."""
    return slippage_models.register(name, factory)


def register_market_maker(name: str, factory: Callable[..., Any]) -> Callable[..., Any]:
    """``factory(params, *, instrument, flow) -> MarketMaker`` becomes ``agent.type``."""
    return market_makers.register(name, factory)


def describe_plugins() -> list[dict[str, Any]]:
    """Every name in every registry with its source and load status."""
    return [info.as_dict() for registry in REGISTRIES for info in registry.describe()]
