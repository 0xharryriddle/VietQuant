"""The layer stack: which package sits where, what plugs into each layer, and what is switched off.

VietQuant is built in seven layers.  A module may import its own layer and the layers below it;
:func:`check_imports` reads the source and reports every import that points upward.  Each layer
owns *slots*: named extension points (strategies, covariance estimators, benchmarks, ...) backed
by one :class:`vietquant.plugins.Registry`, so every component is listed, added and removed the
same way.

* **Read the stack**: :data:`STACK`, :func:`layer`, :func:`layer_of`, :func:`slot_ids`,
  :func:`slot`, :func:`describe`.
* **Plug in**: :func:`plug` registers an object for this process; an installed package does the
  same with an entry point in the slot's group (see :mod:`vietquant.plugins`).
* **Pull out**: :func:`disable` switches one component off (built-in or plugin) and
  :func:`unplug` removes an in-process registration.  A :class:`Profile` holds the same choices
  as data: ``VIETQUANT_DISABLE="strategies:tsmom,benchmarks:finqa"``, ``VIETQUANT_TOP_LAYER``
  and ``VIETQUANT_PROFILE=<file.json>``.  No file is discovered implicitly.
* **Switch layers off**: ``top_layer`` keeps the stack up to one layer; importing a package above
  it raises :class:`LayerOffError`.  Because imports only point downward, the layers that remain
  keep working.

Two kinds of upward import are tolerated and recorded.  A *bridge module* lives in a lower
package but belongs to a higher layer (``ml.strategy`` is an engine strategy); it is listed in its
layer's ``modules``.  A *deferred* import sits inside a function, so it runs only when that
feature is used; every one is listed in :data:`DEFERRED`.  The tests fail when an import appears
that is in neither list, or when a listed one is gone.

This module imports nothing from VietQuant at import time.  The check reads ``import``
statements and literal ``import_module("vietquant....")`` calls; names built at run time are not
visible to it, and the import guard of ``top_layer`` covers those when they execute.
"""

from __future__ import annotations

import ast
import json
import os
import sys
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from importlib.abc import MetaPathFinder
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vietquant.plugins import Registry

__all__ = [
    "DEFERRED",
    "PROFILE_SCHEMA",
    "SLOTS",
    "STACK",
    "ImportEdge",
    "Layer",
    "LayerError",
    "LayerOffError",
    "Profile",
    "check_imports",
    "deferred_table",
    "describe",
    "disable",
    "enable",
    "install_guard",
    "is_disabled",
    "is_off",
    "layer",
    "layer_of",
    "load_profile",
    "parse_components",
    "plug",
    "profile",
    "reload_profile",
    "save_profile",
    "scan_imports",
    "slot",
    "slot_groups",
    "slot_ids",
    "slot_installed",
    "slot_layer",
    "slots_markdown",
    "stack_markdown",
    "unplug",
    "upward",
]

PROFILE_SCHEMA = "vietquant.layers.profile/1"
_ROOT = "vietquant"


class LayerError(ValueError):
    """An unknown layer, slot or component, or an invalid profile."""


class LayerOffError(ImportError):
    """The module belongs to a layer above ``top_layer``."""


@dataclass(frozen=True, slots=True)
class Layer:
    """One layer of the stack.

    ``packages`` are top-level names under ``vietquant``.  ``modules`` are bridge modules:
    dotted names (without the ``vietquant.`` prefix) that belong to this layer although their
    package is assigned to another one.
    """

    id: str
    order: int
    title: str
    role: str
    packages: tuple[str, ...]
    modules: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "order": self.order,
            "title": self.title,
            "role": self.role,
            "packages": list(self.packages),
            "modules": list(self.modules),
        }


STACK: tuple[Layer, ...] = (
    Layer(
        "foundation",
        1,
        "Foundation",
        "Domain types, table interchange, numerics, statistics, metrics, and the plug board itself",
        (
            "core",
            "tables",
            "numerics",
            "stats",
            "analytics",
            "_native",
            "plugins",
            "layers",
            "diagnostics",
            "distribution",
        ),
    ),
    Layer(
        "data",
        2,
        "Data, markets and stores",
        "Bars, universes, fundamentals, venue rules and calendars, the experiment registry",
        ("data", "markets", "experiments"),
    ),
    Layer(
        "models",
        3,
        "Models and research methods",
        "Features and factors, regimes, validated models, optimisers, pricing, optimal control, "
        "rates, credit and market-risk models",
        (
            "features",
            "regimes",
            "ml",
            "portfolio",
            "research",
            "derivatives",
            "pointprocess",
            "optimal",
            "synth",
            "rates",
            "credit",
            "risk",
        ),
        ("data.screen", "markets.vn_cw"),
    ),
    Layer(
        "engines",
        4,
        "Engines and connectivity",
        "Event and vectorised backtests, order books, reinforcement learning, the live runtime "
        "and its adapters, macro data, fund simulation",
        (
            "adapters",
            "backtest",
            "fast",
            "market",
            "rl",
            "runtime",
            "macro",
            "fund",
            "hft",
            "sim",
        ),
        (
            "data.stream_journal",
            "ml.strategy",
            "ml.topn",
            "portfolio.strategy",
            "regimes.gating",
            "research.diagnostics",
            "research.lookahead",
        ),
    ),
    Layer(
        "runs",
        5,
        "Runs, stores and reports",
        "Research runs from a config, the Trap Bench, the Parquet lake, reports, dashboards, "
        "the app and the API server",
        (
            "lab",
            "trapbench",
            "lake",
            "studio",
            "viz",
            "app",
            "server",
            "localtool",
            "devtools",
        ),
        (
            "experiments.reproduction",
            "regimes.study",
            "research.optimize",
            "rl.experiment",
            "rl.offline_study",
        ),
    ),
    Layer(
        "cards",
        6,
        "Cards, products and the agent server",
        "Research Cards, questions and recipes, products made from a card, the signal feed, "
        "the registry, the marketplace, the MCP server and the chat bot",
        (
            "card",
            "ask",
            "recipes",
            "news",
            "products",
            "feed",
            "registry",
            "marketplace",
            "video",
            "mcp",
            "sshsig",
            "bot",
        ),
    ),
    Layer(
        "agents",
        7,
        "Agents, training and the command line",
        "Agent skills, training data and rewards, Evalbench, public benchmarks, the course, "
        "publishing and the CLI",
        ("agents", "training", "evalbench", "evals", "learn", "publish", "cli", "__main__"),
    ),
)

_BY_ID = {item.id: item for item in STACK}
_PACKAGE_LAYER = {name: item for item in STACK for name in item.packages}
_MODULE_LAYER = {name: item for item in STACK for name in item.modules}

# Slot id -> (layer id, "module:attribute" of its Registry).  The registry carries the rest
# (entry-point group, what a name must resolve to, how a config refers to it).
SLOTS: dict[str, tuple[str, str]] = {
    # data, markets and stores
    "data_sources": ("data", "vietquant.plugins:data_sources"),
    "markets": ("data", "vietquant.markets:markets"),
    "universe_filters": ("data", "vietquant.data.universe_filters:filters"),
    # models and research methods
    "covariance_estimators": ("models", "vietquant.portfolio.estimators:covariance_estimators"),
    "optimizers": ("models", "vietquant.portfolio.optimize:optimizers"),
    "risk_measures": ("models", "vietquant.portfolio.riskmeasures:risk_measures"),
    "day_counts": ("models", "vietquant.rates.bonds:day_counts"),
    "features": ("models", "vietquant.features.panel:features"),
    "feature_processors": ("models", "vietquant.features.processors:processors"),
    "expr_operators": ("models", "vietquant.features.expr:operators"),
    "ml_models": ("models", "vietquant.ml.models:models"),
    "quote_models": ("models", "vietquant.optimal.quote_models:quote_models"),
    "samplers": ("models", "vietquant.research.search:samplers"),
    # engines and connectivity
    "strategies": ("engines", "vietquant.plugins:strategies"),
    "cost_models": ("engines", "vietquant.plugins:cost_models"),
    "slippage_models": ("engines", "vietquant.plugins:slippage_models"),
    "market_makers": ("engines", "vietquant.plugins:market_makers"),
    "sizers": ("engines", "vietquant.backtest.sizers:sizers"),
    "runtime_strategies": ("engines", "vietquant.runtime.strategy:strategies"),
    "protections": ("engines", "vietquant.runtime.protections:protections"),
    "providers": ("engines", "vietquant.adapters:providers"),
    "macro_providers": ("engines", "vietquant.macro.provider:providers"),
    "universe_sources": ("engines", "vietquant.fund.runner:sources"),
    "rl_environments": ("engines", "vietquant.rl.registry:environments"),
    "rl_agents": ("engines", "vietquant.rl.agents:agents"),
    "reward_shapers": ("engines", "vietquant.rl.rewards:shapers"),
    # cards, products and the agent server
    "recipes": ("cards", "vietquant.recipes:recipes"),
    "products": ("cards", "vietquant.products.adapters:products"),
    "mcp_toolsets": ("cards", "vietquant.mcp.tools:toolsets"),
    # agents, training and the command line
    "benchmarks": ("agents", "vietquant.evals.registry:benchmarks"),
    "scorers": ("agents", "vietquant.evals.core:scorers"),
    "task_generators": ("agents", "vietquant.training.tasks:generators"),
}

# Imports inside functions that point to a higher layer: importer module -> the packages (or
# bridge modules) reached.  Each one is a feature that stops working when the higher layer is
# switched off.  ``plugins`` is the plug board: it names the built-in strategies of the engines.
DEFERRED: dict[str, tuple[str, ...]] = {
    "_native": ("market", "markets"),
    "app.endpoints": ("ask", "card", "recipes"),
    "core.schedule": ("markets",),
    "data.catalog": ("adapters", "macro"),
    "data.pack": ("lake",),
    "experiments": ("experiments.reproduction",),
    "fund.report": ("viz",),
    "mcp.evals_tools": ("evals", "training"),
    "mcp.macro_tools": ("cli",),
    "ml": ("ml.strategy",),
    "plugins": ("backtest", "fund", "macro", "ml.strategy", "portfolio.strategy"),
    "regimes": ("regimes.gating",),
    "registry.store": ("cli",),
    "rl.runtime_env": ("lake",),
    "rl.validation": ("rl.experiment",),
    "runtime.nodebuild": ("lake",),
    "server.routes": ("cli",),
    "trapbench.runs": ("mcp",),
}


# ----------------------------------------------------------------------------- the stack


def layer(layer_id: str) -> Layer:
    """The layer called ``layer_id``."""
    try:
        return _BY_ID[layer_id]
    except KeyError:
        raise LayerError(f"unknown layer {layer_id!r}; choose from {', '.join(_BY_ID)}") from None


def layer_of(module: str) -> Layer:
    """The layer of a module or package (``"vietquant.ml.strategy"`` or ``"ml.strategy"``)."""
    name = module.removeprefix(_ROOT).lstrip(".")
    if not name:
        return STACK[0]
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        found = _MODULE_LAYER.get(".".join(parts[:end]))
        if found is not None:
            return found
    try:
        return _PACKAGE_LAYER[parts[0]]
    except KeyError:
        raise LayerError(
            f"{module!r} is not assigned to a layer in vietquant.layers.STACK"
        ) from None


def slot_ids(layer_id: str | None = None) -> tuple[str, ...]:
    """Every slot id, or those of one layer, sorted."""
    if layer_id is not None:
        layer(layer_id)
    return tuple(sorted(s for s, (home, _) in SLOTS.items() if layer_id in (None, home)))


def slot_layer(slot_id: str) -> Layer:
    """The layer that owns ``slot_id``."""
    return layer(_slot_home(slot_id)[0])


def _slot_home(slot_id: str) -> tuple[str, str]:
    try:
        return SLOTS[slot_id]
    except KeyError:
        choices = ", ".join(sorted(SLOTS))
        raise LayerError(f"unknown slot {slot_id!r}; choose from {choices}") from None


def slot_installed(slot_id: str) -> bool:
    """Whether the module that owns ``slot_id`` is installed: the slots of the cards and agents
    packages are not in a core-only install (``vietquant-agents`` adds them)."""
    from vietquant.distribution import is_installed

    return is_installed(_slot_home(slot_id)[1].partition(":")[0])


def slot(slot_id: str) -> Registry[Any]:
    """The registry behind ``slot_id`` (imports the module that owns it).

    Raises :class:`vietquant.distribution.AgentsNotInstalled` when the slot belongs to a package
    of the ``vietquant-agents`` distribution that is not installed.
    """
    from vietquant.distribution import needs_agents

    module, _, attribute = _slot_home(slot_id)[1].partition(":")
    with needs_agents(f"slot {slot_id!r}"):
        registry: Any = getattr(import_module(module), attribute, None)
    if getattr(registry, "slot", None) != slot_id or registry.group != f"{_ROOT}.{slot_id}":
        raise LayerError(f"{module}:{attribute} is not the registry of slot {slot_id!r}")
    return registry


def plug(slot_id: str, name: str, value: Any) -> Any:
    """Register ``value`` as ``name`` in ``slot_id`` for this process; returns ``value``."""
    return slot(slot_id).register(name, value)


def unplug(slot_id: str, name: str) -> None:
    """Remove an in-process registration.  Use :func:`disable` for built-ins and plugins."""
    slot(slot_id).unregister(name)


# ----------------------------------------------------------------------------- profiles


@dataclass(frozen=True, slots=True)
class Profile:
    """What is switched off: components per slot, and every layer above ``top_layer``."""

    top_layer: str | None = None
    disabled: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.top_layer is not None:
            layer(self.top_layer)
        clean: dict[str, frozenset[str]] = {}
        for slot_id, names in self.disabled.items():
            if not isinstance(slot_id, str) or not slot_id:
                raise LayerError("profile: slot ids must be non-empty strings")
            if isinstance(names, str) or not all(isinstance(n, str) and n for n in names):
                raise LayerError(f"profile: disabled[{slot_id!r}] must be a list of names")
            if names:
                clean[slot_id] = frozenset(names)
        object.__setattr__(self, "disabled", dict(sorted(clean.items())))

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": PROFILE_SCHEMA,
            "top_layer": self.top_layer,
            "disabled": {slot_id: sorted(names) for slot_id, names in self.disabled.items()},
        }

    def merged(self, other: Profile) -> Profile:
        """Both profiles applied: the union of the disabled names and the lower top layer."""
        tops = [layer(p.top_layer) for p in (self, other) if p.top_layer is not None]
        top = min(tops, key=lambda item: item.order).id if tops else None
        names: dict[str, frozenset[str]] = dict(self.disabled)
        for slot_id, extra in other.disabled.items():
            names[slot_id] = names.get(slot_id, frozenset()) | extra
        return Profile(top, names)

    def with_component(self, slot_id: str, name: str, *, enabled: bool) -> Profile:
        names = dict(self.disabled)
        current = set(names.get(slot_id, frozenset()))
        (current.discard if enabled else current.add)(name)
        names[slot_id] = frozenset(current)
        return Profile(self.top_layer, names)

    def unknown(self) -> list[str]:
        """``slot:name`` entries that match no slot or no component (typos stay visible)."""
        problems = []
        for slot_id, names in self.disabled.items():
            if slot_id not in SLOTS:
                problems.extend(f"{slot_id}:{name}" for name in sorted(names))
                continue
            known = slot(slot_id).known()
            problems.extend(f"{slot_id}:{name}" for name in sorted(names) if name not in known)
        return problems


def parse_components(text: str) -> dict[str, frozenset[str]]:
    """``"strategies:tsmom, benchmarks:finqa"`` as ``{slot: names}``."""
    out: dict[str, set[str]] = {}
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        slot_id, sep, name = part.partition(":")
        if not sep or not slot_id.strip() or not name.strip():
            raise LayerError(f"expected slot:name, got {part!r}")
        out.setdefault(slot_id.strip(), set()).add(name.strip())
    return {slot_id: frozenset(names) for slot_id, names in out.items()}


def load_profile(path: Path | str) -> Profile:
    """Read a profile file (``vietquant.layers.profile/1``)."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise LayerError(f"cannot read profile {path}: {exc.strerror or exc}") from None
    except ValueError as exc:
        raise LayerError(f"profile {path} is not valid JSON: {exc}") from None
    if not isinstance(document, dict) or document.get("schema") != PROFILE_SCHEMA:
        raise LayerError(f"profile {path}: schema must be {PROFILE_SCHEMA!r}")
    extra = set(document) - {"schema", "top_layer", "disabled"}
    if extra:
        raise LayerError(f"profile {path}: unknown fields {sorted(extra)}")
    disabled = document.get("disabled", {})
    if not isinstance(disabled, dict):
        raise LayerError(f"profile {path}: disabled must be an object of slot -> names")
    top = document.get("top_layer")
    if top is not None and not isinstance(top, str):
        raise LayerError(f"profile {path}: top_layer must be a layer id or null")
    names = {k: frozenset(v) if isinstance(v, list) else v for k, v in disabled.items()}
    return Profile(top, names)


def save_profile(path: Path | str, value: Profile) -> Path:
    """Write ``value`` as a profile file; returns the path."""
    target = Path(path)
    target.write_text(json.dumps(value.as_dict(), indent=2, sort_keys=True) + "\n", "utf-8")
    return target


_profile: Profile | None = None
_session: dict[tuple[str, str], bool] = {}  # (slot, name) -> enabled, set by disable()/enable()


def profile() -> Profile:
    """The active profile: ``VIETQUANT_PROFILE`` merged with ``VIETQUANT_DISABLE`` and
    ``VIETQUANT_TOP_LAYER``.  Read once; :func:`reload_profile` reads it again."""
    global _profile
    if _profile is None:
        _profile = _from_environment()
    return _profile


def reload_profile() -> Profile:
    """Forget the cached profile and the in-process switches, then read the environment."""
    global _profile
    _profile = None
    _session.clear()
    return profile()


def _from_environment() -> Profile:
    base = Profile()
    path = os.environ.get("VIETQUANT_PROFILE", "").strip()
    if path:
        base = load_profile(path)
    top = os.environ.get("VIETQUANT_TOP_LAYER", "").strip() or None
    names = parse_components(os.environ.get("VIETQUANT_DISABLE", ""))
    return base.merged(Profile(top, names))


def is_disabled(slot_id: str, name: str) -> bool:
    """Whether ``name`` is switched off in ``slot_id`` (by the profile or in this process)."""
    switched = _session.get((slot_id, name))
    if switched is not None:
        return not switched
    return name in profile().disabled.get(slot_id, ())


def disable(slot_id: str, name: str) -> None:
    """Switch one component off for this process.  The name must exist in the slot."""
    _switch(slot_id, name, enabled=False)


def enable(slot_id: str, name: str) -> None:
    """Switch one component back on for this process (also over the profile)."""
    _switch(slot_id, name, enabled=True)


def _switch(slot_id: str, name: str, *, enabled: bool) -> None:
    known = slot(slot_id).known()
    if name not in known:
        raise LayerError(f"slot {slot_id!r} has no component {name!r}")
    _session[(slot_id, name)] = enabled


def is_off(layer_id: str) -> bool:
    """Whether the layer sits above the active ``top_layer``."""
    top = profile().top_layer
    return top is not None and layer(layer_id).order > layer(top).order


_SHELL = (f"{_ROOT}.cli", f"{_ROOT}.__main__")


class _Guard(MetaPathFinder):
    """Refuses to import VietQuant modules of layers above ``top``.  The command line itself
    stays importable; a command that needs a layer above ``top`` fails when it imports it."""

    def __init__(self, top: Layer) -> None:
        self.top = top

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        if fullname != _ROOT and not fullname.startswith(_ROOT + "."):
            return None
        if fullname in _SHELL or fullname.startswith(_SHELL[0] + "."):
            return None
        try:
            found = layer_of(fullname)
        except LayerError:
            return None
        if found.order > self.top.order:
            raise LayerOffError(
                f"cannot import {fullname}: layer {found.id!r} is switched off "
                f"(top layer is {self.top.id!r})",
                name=fullname,
            )
        return None


def install_guard() -> Layer | None:
    """Enforce the active ``top_layer`` on imports; returns it, or ``None`` when there is none.
    ``import vietquant`` calls this when ``VIETQUANT_TOP_LAYER`` or ``VIETQUANT_PROFILE`` is
    set."""
    sys.meta_path[:] = [finder for finder in sys.meta_path if not isinstance(finder, _Guard)]
    top = profile().top_layer
    if top is None:
        return None
    sys.meta_path.insert(0, _Guard(layer(top)))
    return layer(top)


# ----------------------------------------------------------------------------- import rules


@dataclass(frozen=True, slots=True)
class ImportEdge:
    """One import statement: ``importer`` (a module) reaches ``imported``."""

    importer: str
    imported: str
    path: str
    line: int
    deferred: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "importer": self.importer,
            "imported": self.imported,
            "from_layer": layer_of(self.importer).id,
            "to_layer": layer_of(self.imported).id,
            "path": self.path,
            "line": self.line,
            "deferred": self.deferred,
        }


def _module_name(path: Path, root: Path) -> str:
    parts = list(path.relative_to(root).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _targets(node: ast.Import | ast.ImportFrom | ast.Call, package: list[str]) -> list[str]:
    """Modules (dotted, below the root) that ``node`` imports; ``package`` is the importer's
    package below the root, against which a relative import is resolved."""
    if isinstance(node, ast.ImportFrom):
        if node.level:
            up = node.level - 1
            if up > len(package):
                return []
            rest, named = package[: len(package) - up], node.module
        elif node.module and node.module.split(".")[0] == _ROOT:
            rest, named = [], node.module.partition(".")[2]
        else:
            return []
        if named:
            return [".".join([*rest, *named.split(".")])]
        return [".".join([*rest, alias.name]) for alias in node.names]
    if isinstance(node, ast.Import):
        return [
            alias.name.partition(".")[2]
            for alias in node.names
            if alias.name.startswith(_ROOT + ".")
        ]
    if node.args:
        func = node.func
        called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        first = node.args[0]
        if called in ("import_module", "__import__") and isinstance(first, ast.Constant):
            value = first.value
            if isinstance(value, str) and value.startswith(_ROOT + "."):
                return [value.partition(".")[2]]
    return []


def scan_imports(root: Path | str | None = None) -> list[ImportEdge]:
    """Every import of a VietQuant module by another, read from the source under ``root``
    (default: the installed package): absolute and relative ``import`` statements and literal
    ``import_module`` / ``__import__`` calls.  Imports under ``if TYPE_CHECKING`` are left
    out."""
    base = Path(root) if root is not None else Path(__file__).resolve().parent
    edges: list[ImportEdge] = []
    for path in sorted(base.rglob("*.py")):
        importer = _module_name(path, base)
        relative = path.relative_to(base).as_posix()
        parts = importer.split(".") if importer else []
        package = parts if path.name == "__init__.py" else parts[:-1]

        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node, deferred in _walk(tree, False):
            if not isinstance(node, ast.Import | ast.ImportFrom | ast.Call):
                continue
            for name in _targets(node, package):
                target = _resolve(name, base)
                if target and target != importer:
                    edges.append(ImportEdge(importer, target, relative, node.lineno, deferred))
    return edges


def _resolve(name: str, base: Path) -> str:
    """``name`` as a module below ``base``.  ``from vietquant import X`` may name a public
    export instead of a module: that resolves to the module which defines it, and to nothing
    when it is neither (``__version__``)."""
    head = name.split(".")[0]
    if head in _PACKAGE_LAYER or (base / head).is_dir() or (base / f"{head}.py").is_file():
        return name
    exports: Mapping[str, str] = getattr(sys.modules.get(_ROOT), "_EXPORTS", {})
    return exports.get(name, "").removeprefix(_ROOT).lstrip(".")


def _is_type_checking(test: ast.expr) -> bool:
    """``TYPE_CHECKING`` or ``typing.TYPE_CHECKING`` itself."""
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _is_function(node: ast.AST) -> bool:
    return isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda)


def _walk(node: ast.AST, deferred: bool) -> Iterator[tuple[ast.AST, bool]]:
    """Every node below ``node`` with whether it sits inside a function; the typing-only branch
    of ``if TYPE_CHECKING`` (its body) or ``if not TYPE_CHECKING`` (its ``else``) is skipped."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.If):
            test, negated = child.test, False
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                test, negated = test.operand, True
            if _is_type_checking(test):
                for other in child.body if negated else child.orelse:
                    yield other, deferred
                    yield from _walk(other, deferred or _is_function(other))
                continue
        yield child, deferred
        yield from _walk(child, deferred or _is_function(child))


def upward(edges: Iterable[ImportEdge]) -> list[ImportEdge]:
    """The edges whose target sits in a higher layer than the importer."""
    return [e for e in edges if layer_of(e.imported).order > layer_of(e.importer).order]


def _unit(module: str) -> str:
    """The bridge module that contains ``module``, else its top-level package."""
    parts = module.split(".")
    for end in range(len(parts), 0, -1):
        name = ".".join(parts[:end])
        if name in _MODULE_LAYER:
            return name
    return parts[0]


def deferred_table(edges: Iterable[ImportEdge]) -> dict[str, tuple[str, ...]]:
    """The deferred upward imports of ``edges`` in the shape of :data:`DEFERRED`."""
    found: dict[str, set[str]] = {}
    for edge in upward(edges):
        if edge.deferred:
            found.setdefault(edge.importer, set()).add(_unit(edge.imported))
    return {module: tuple(sorted(found[module])) for module in sorted(found)}


def check_imports(root: Path | str | None = None) -> list[str]:
    """Problems with the import rules, as sentences; an empty list means the stack holds.

    Reported: a module-level import of a higher layer, a deferred import of a higher layer that
    :data:`DEFERRED` does not list, an entry of :data:`DEFERRED` that no longer exists, and a
    package that no layer claims.
    """
    problems: list[str] = []
    base = Path(root) if root is not None else Path(__file__).resolve().parent
    for child in sorted(base.iterdir()):
        name = child.stem if child.suffix == ".py" else child.name
        is_code = child.suffix == ".py" or (child.is_dir() and (child / "__init__.py").exists())
        if is_code and name not in {"__init__", "__pycache__"} and name not in _PACKAGE_LAYER:
            problems.append(f"{name} is not assigned to a layer")
    if problems:
        return problems
    edges = scan_imports(base)
    for edge in upward(edges):
        if not edge.deferred:
            problems.append(
                f"{edge.path}:{edge.line}: {edge.importer} ({layer_of(edge.importer).id}) imports "
                f"{edge.imported} ({layer_of(edge.imported).id}) at module level"
            )
    found = deferred_table(edges)
    from vietquant.distribution import is_agents_module

    present = {_module_name(path, base) for path in base.rglob("*.py")}
    for module in sorted({*found, *DEFERRED}):
        if module not in present and is_agents_module(f"{_ROOT}.{module}"):
            continue  # a module of vietquant-agents, which is not installed: nothing to check
        have, want = set(found.get(module, ())), set(DEFERRED.get(module, ()))
        for package in sorted(have - want):
            problems.append(
                f"{module} ({layer_of(module).id}) reaches {package} "
                f"({layer_of(package).id}) inside a function; list it in layers.DEFERRED"
            )
        for package in sorted(want - have):
            problems.append(f"layers.DEFERRED lists {module} -> {package}, which no longer exists")
    return problems


# ----------------------------------------------------------------------------- inventory


def _components(slot_id: str) -> Iterator[dict[str, Any]]:
    for info in slot(slot_id).describe():
        yield {**info.as_dict(), "slot": slot_id}


def describe(*, components: bool = True) -> dict[str, Any]:
    """The whole stack as plain data: layers, their slots and (optionally) every component.

    Listing components imports the modules that own the slots and loads entry points; a slot
    whose layer is switched off, or whose package is not installed (``"installed": false``; the
    ``vietquant-agents`` distribution adds it), is listed without components.
    """
    active = profile()
    layers: list[dict[str, Any]] = []
    for item in STACK:
        off = is_off(item.id)
        slots: list[dict[str, Any]] = []
        for slot_id in slot_ids(item.id):
            entry: dict[str, Any] = {"id": slot_id, "home": SLOTS[slot_id][1]}
            if not slot_installed(slot_id):
                entry["installed"] = False
            elif components and not off:
                registry = slot(slot_id)
                entry.update(group=registry.group, expects=registry.expected, usage=registry.usage)
                entry["components"] = list(_components(slot_id))
            slots.append(entry)
        layers.append({**item.as_dict(), "enabled": not off, "slots": slots})
    return {"profile": active.as_dict(), "layers": layers}


def slot_groups() -> tuple[str, ...]:
    """The entry-point group of every slot: ``vietquant.`` followed by the slot id."""
    return tuple(f"{_ROOT}.{slot_id}" for slot_id in sorted(SLOTS))


def stack_markdown() -> str:
    """The stack as a Markdown table (the one in ``docs/architecture.md`` and
    ``docs/layers.md``).  The first column is the layer's order and id."""
    lines = ["| Layer | Packages | Role |", "|---|---|---|"]
    for item in STACK:
        packages = ", ".join(f"`{name}`" for name in item.packages if name != "__main__")
        if item.modules:
            packages += "; bridge modules " + ", ".join(f"`{name}`" for name in item.modules)
        lines.append(f"| {item.order}. {item.id} | {packages} | **{item.title}.** {item.role} |")
    return "\n".join(lines) + "\n"


_MARKDOWN_SPECIAL = str.maketrans(
    {**{char: "\\" + char for char in "\\*_[]"}, "<": "&lt;", ">": "&gt;", "&": "&amp;"}
)


def _markdown_text(text: str) -> str:
    """Escape Markdown markup in ``text``, leaving its backtick code spans as they are."""
    parts = text.split("`")
    return "`".join(
        part if index % 2 else part.translate(_MARKDOWN_SPECIAL) for index, part in enumerate(parts)
    )


def slots_markdown() -> str:
    """Every slot as Markdown, one list per layer (the one in ``docs/layers.md``); imports the
    modules that own the slots."""
    blocks = []
    for item in STACK:
        lines = []
        for slot_id in slot_ids(item.id):
            registry = slot(slot_id)
            built_in = sum(info.source == "builtin" for info in registry.describe())
            text = f"A name resolves to {registry.expected}."
            if registry.usage:
                text += f" Used as: {registry.usage}."
            lines.append(f"- `{slot_id}` ({built_in} built in). {_markdown_text(text)}")
        if lines:
            blocks.append("\n".join([f"**Layer {item.order}, {item.id}**", "", *lines]))
    return "\n\n".join(blocks) + "\n"
