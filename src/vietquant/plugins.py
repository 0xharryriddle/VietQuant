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
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from threading import Lock
from typing import Any, Generic, TypeVar

T = TypeVar("T")

_NAME = re.compile(r"[a-z][a-z0-9_]{0,47}")


class PluginError(ValueError):
    """A plugin name is invalid, unknown, duplicated or failed to load."""


@dataclass(frozen=True, slots=True)
class PluginInfo:
    """Where a registered name comes from; ``error`` is set when loading failed."""

    kind: str
    name: str
    source: str
    target: str
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "source": self.source,
            "target": self.target,
            "status": "ok" if self.error is None else "error",
            **({"error": self.error} if self.error else {}),
        }


class Registry(Generic[T]):
    """Name -> object lookup merging built-ins, in-process registrations and entry points."""

    def __init__(
        self,
        kind: str,
        group: str,
        check: Callable[[object], bool],
        expected: str,
        builtins: Callable[[], dict[str, T]] = dict,
        *,
        reserved: tuple[str, ...] = (),
    ) -> None:
        self.kind = kind
        self.group = group
        self.reserved = frozenset(reserved)
        self._builtins = builtins
        self._check = check
        self._expected = expected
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

    def names(self) -> list[str]:
        """Every resolvable name, without importing plugin code."""
        return sorted({*self._builtin_names(), *self._registered, *self._entry_points()})

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self.names()

    # ---------------------------------------------------------------- lookup
    def get(self, name: str) -> T:
        """Resolve a built-in, registered or installed ``name``.

        Reserved names are implemented by the lab config parser and are not returned
        here.  Unknown names and failed loads raise :class:`PluginError`.
        """
        builtins = self._builtins()
        if name in builtins:
            return builtins[name]
        if name in self.reserved:
            raise PluginError(f"{self.kind} {name!r} is built into vietquant.lab")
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

    def _load(self, point: EntryPoint) -> T:
        _validate_name(point.name, self.kind)
        try:
            value = point.load()
        except Exception as exc:  # noqa: BLE001 - any import failure is a plugin failure
            raise PluginError(
                f"{self.kind} plugin {point.name!r} failed to load ({type(exc).__name__})"
            ) from exc
        if not self._check(value):
            raise PluginError(f"{self.kind} plugin {point.name!r} is not {self._expected}")
        return value

    # ---------------------------------------------------------------- registration
    def register(self, name: str, value: T) -> T:
        """Register ``value`` under ``name`` for this process; returns ``value``."""
        _validate_name(name, self.kind)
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

    # ---------------------------------------------------------------- introspection
    def describe(self) -> Iterator[PluginInfo]:
        """Yield one record per name, loading entry points to report failures."""
        builtins = self._builtins()
        for name in sorted(self._builtin_names()):
            target = _target(builtins[name]) if name in builtins else "vietquant.lab"
            yield PluginInfo(self.kind, name, "builtin", target)
        for name, value in sorted(self._registered.items()):
            yield PluginInfo(self.kind, name, "registered", _target(value))
        for name, point in sorted(self._entry_points().items()):
            source = point.dist.name if point.dist is not None else "unknown"
            error = None
            if name in self._builtin_names():
                error = f"{self.kind} plugin {name!r} shadows a built-in and is ignored"
            else:
                try:
                    self.get(name)
                except PluginError as exc:
                    error = str(exc)
            yield PluginInfo(self.kind, name, source, point.value, error)


def _validate_name(name: object, kind: str) -> None:
    if not isinstance(name, str) or _NAME.fullmatch(name) is None:
        raise PluginError(f"{kind} names must match [a-z][a-z0-9_]{{0,47}}")


def _target(value: object) -> str:
    module = getattr(value, "__module__", type(value).__module__)
    return f"{module}:{getattr(value, '__qualname__', type(value).__qualname__)}"


def _builtin_strategies() -> dict[str, Any]:
    from vietquant.backtest.executors import ExecutorControllerStrategy
    from vietquant.backtest.framework import FrameworkStrategy
    from vietquant.backtest.nested import NestedStrategy
    from vietquant.backtest.pipeline import PipelineStrategy
    from vietquant.backtest.strategy import STRATEGIES
    from vietquant.fund.strategies import (
        CarryStrategy,
        CrossSectionalMomentumLS,
        RiskParityVolTarget,
        TimeSeriesMomentum,
        TrendFollowing,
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
    return builtins


def _is_strategy(value: object) -> bool:
    from vietquant.backtest.strategy import Strategy

    return isinstance(value, type) and issubclass(value, Strategy)


strategies: Registry[Any] = Registry(
    "strategy", "vietquant.strategies", _is_strategy, "a Strategy subclass", _builtin_strategies
)
data_sources: Registry[Callable[..., Any]] = Registry(
    "data source", "vietquant.data_sources", callable, "a callable"
)
cost_models: Registry[Callable[..., Any]] = Registry(
    "cost model", "vietquant.cost_models", callable, "a callable"
)
slippage_models: Registry[Callable[..., Any]] = Registry(
    "slippage model",
    "vietquant.slippage_models",
    callable,
    "a callable",
    reserved=(
        "none",
        "fixed_bps",
        "sqrt_impact",
        "fixed_spread",
        "volume_share",
        "almgren_chriss",
        "transient",
    ),
)
market_makers: Registry[Callable[..., Any]] = Registry(
    "market maker",
    "vietquant.market_makers",
    callable,
    "a callable",
    reserved=("avellaneda_stoikov",),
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
