"""The benchmark registry: every module's specs and adapters, and the named suites.

The modules ``numeric``, ``knowledge``, ``nlp``, ``agentic`` and ``builtin`` of
:mod:`vietquant.evals.benchmarks` are imported on first access of :data:`BENCHMARKS`,
:data:`SUITES`, :func:`get`, :func:`adapter` or :func:`select`; a module that does not exist is
skipped, so a suite lists only the ids that are present (:func:`declared` returns the full
list, :func:`absent` the ids a suite names that are not available).

:data:`benchmarks` is the ``benchmarks`` slot (see :mod:`vietquant.layers`): a
:class:`Benchmark` registered there, in process or by an installed entry point of the group
``vietquant.benchmarks``, is listed, selected and loaded like a built-in one and joins the
suite ``all`` (and ``all-core`` when its tier is ``core``); a benchmark that is switched off
leaves every lookup and every suite.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vietquant.evals.core import DOMAINS, FAMILIES, TIERS, BenchmarkSpec, EvalError, EvalItem
from vietquant.plugins import PluginError, Registry

__all__ = [
    "BENCHMARKS",  # noqa: F822  (module __getattr__)
    "MODULES",
    "SUITES",  # noqa: F822  (module __getattr__)
    "Benchmark",
    "absent",
    "adapter",
    "benchmarks",
    "catalog_markdown",
    "declared",
    "get",
    "select",
]

MODULES = ("numeric", "knowledge", "nlp", "agentic", "builtin")

#: Suites as written down; ``all-core`` and ``all`` are computed from the usable specs.
_DECLARED: dict[str, tuple[str, ...]] = {
    "quant-core": (
        "vietquant-evalbench-v2",
        "vietquant-bank-heldout-v2",
        "financemath",
        "financereasoning",
    ),
    "finance-core": (
        "finqa",
        "convfinqa",
        "tatqa",
        "financemath",
        "financereasoning",
        "financebench",
        "financeqa",
        "cflue",
        "fineval",
        "financeiq",
        "finben-fpb",
        "finben-fiqasa",
        "finben-headlines",
        "finben-fomc",
        "finben-ner",
        "finben-german",
        "finben-australian",
    ),
    "business-core": (
        "bizbench",
        "mmlu-pro-business",
        "mmlu-pro-economics",
        "mmlu-business",
        "bizfinbench-v2",
        "worfbench",
    ),
    "vn": ("vmlu", "vietquant-evalbench-v2", "vietquant-bank-heldout-v2"),
    "long-context": ("docfinqa", "multihiertt", "secque"),
    "frontier": (
        "financereasoning",
        "financeqa",
        "xfinbench",
        "secque",
        "bizfinbench-v2",
        "vals-finance-agent",
        "finsearchcomp",
        "gdpval-finance",
        "finch",
        "tau2-bench",
        "crmarena-pro",
        "vending-bench-2",
        "stockbench",
    ),
}
_COMPUTED = ("all-core", "all")

Adapter = Callable[[Path, str], Iterable[EvalItem]]


@dataclass(frozen=True)
class Benchmark:
    """What the ``benchmarks`` slot holds: a spec and the adapter that reads its items.

    ``adapter(raw_dir, split)`` yields the :class:`EvalItem` rows of one split from the files
    under ``raw_dir`` (the fetched ``spec.sources``; a spec without sources brings its own
    data).  Only an adapter-tier spec, which runs in an outside environment, may leave it out.
    """

    spec: BenchmarkSpec
    adapter: Adapter | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.spec, BenchmarkSpec):
            raise EvalError("Benchmark.spec must be a BenchmarkSpec")
        if self.adapter is None:
            if self.spec.tier != "adapter":
                raise EvalError(f"benchmark {self.spec.id!r} has no adapter")
        elif not callable(self.adapter):
            raise EvalError(f"benchmark {self.spec.id!r}: adapter must be callable")


_state: dict[str, Any] = {}


def _load() -> dict[str, Any]:
    if _state:
        return _state
    found: dict[str, Benchmark] = {}
    for name in MODULES:
        full = f"vietquant.evals.benchmarks.{name}"
        try:
            module = importlib.import_module(full)
        except ModuleNotFoundError as exc:
            if exc.name != full:
                raise
            continue
        for spec in module.SPECS:
            if spec.id in found:
                raise EvalError(f"benchmark id {spec.id!r} is defined twice (in {name})")
            if spec.id not in module.ADAPTERS and spec.tier != "adapter":
                raise EvalError(f"{name}: benchmark {spec.id!r} has no adapter")
            found[spec.id] = Benchmark(spec, module.ADAPTERS.get(spec.id))
        stray = set(module.ADAPTERS) - {s.id for s in module.SPECS}
        if stray:
            raise EvalError(f"{name}: adapters without a spec: {', '.join(sorted(stray))}")
    adapters = {i: b.adapter for i, b in found.items() if b.adapter is not None}
    _state.update(benchmarks=found, adapters=adapters)
    return _state


def _builtins() -> dict[str, Benchmark]:
    return _load()["benchmarks"]


def _is_benchmark(value: object) -> bool:
    return isinstance(value, Benchmark)


class _Benchmarks(Registry[Benchmark]):
    def register(self, name: str, value: Benchmark) -> Benchmark:
        if isinstance(value, Benchmark) and value.spec.id != name:
            raise PluginError(f"benchmark {name!r} must be registered as {value.spec.id!r}")
        return super().register(name, value)


#: The ``benchmarks`` slot: built-in, registered and installed benchmarks by id.
benchmarks: Registry[Benchmark] = _Benchmarks(
    "benchmark",
    "vietquant.benchmarks",
    _is_benchmark,
    "a vietquant.evals.registry.Benchmark(spec, adapter) named by spec.id: a BenchmarkSpec and "
    "adapter(raw_dir: Path, split: str) -> Iterable[EvalItem] (None for an adapter-tier spec)",
    _builtins,
    usage="vietquant evals list|info|export|run N; registry.get(N); fetch.load_items(N)",
    name_pattern=r"[a-z0-9][a-z0-9_.-]{0,63}",
)


def _benchmark(benchmark_id: str) -> Benchmark:
    try:
        found = benchmarks.get(benchmark_id)
    except PluginError as exc:
        if benchmark_id in benchmarks.known():
            raise EvalError(str(exc)) from exc
        raise EvalError(
            f"unknown benchmark {benchmark_id!r}; "
            f"available: {', '.join(benchmarks.names()) or '(none)'}"
        ) from None
    if found.spec.id != benchmark_id:
        raise EvalError(
            f"benchmark plugin {benchmark_id!r} must be named {found.spec.id!r}, its spec id"
        )
    return found


def _specs() -> dict[str, BenchmarkSpec]:
    """The usable specs: built-ins in module order, then plugged-in ones by id."""
    builtin = _builtins()
    names = benchmarks.names()
    usable = set(names)
    specs = {i: b.spec for i, b in builtin.items() if i in usable}
    for name in names:
        if name not in builtin:
            specs[name] = _benchmark(name).spec
    return specs


def _suites(specs: dict[str, BenchmarkSpec]) -> dict[str, tuple[str, ...]]:
    suites = {name: tuple(i for i in ids if i in specs) for name, ids in _DECLARED.items()}
    suites["all-core"] = tuple(i for i, s in specs.items() if s.tier == "core")
    suites["all"] = tuple(specs)
    return suites


def __getattr__(name: str) -> Any:
    if name == "BENCHMARKS":
        return _specs()
    if name == "SUITES":
        return _suites(_specs())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get(benchmark_id: str) -> BenchmarkSpec:
    """The spec of ``benchmark_id``."""
    return _benchmark(benchmark_id).spec


def adapter(benchmark_id: str) -> Adapter:
    """The adapter ``(raw_dir, split) -> items`` of ``benchmark_id``."""
    found = _benchmark(benchmark_id)
    if found.adapter is None:
        raise EvalError(
            f"{found.spec.id} is an adapter-tier benchmark: it runs in an outside environment "
            "and has no in-process item adapter"
        )
    return found.adapter


def declared(suite: str) -> tuple[str, ...]:
    """The ids ``suite`` names, present or not."""
    if suite in _DECLARED:
        return _DECLARED[suite]
    if suite in _COMPUTED:
        return _suites(_specs())[suite]
    raise EvalError(f"unknown suite {suite!r}; available: {', '.join((*_DECLARED, *_COMPUTED))}")


def absent(suite: str) -> tuple[str, ...]:
    """Ids ``suite`` names that are not available (a module is missing or the benchmark is
    switched off)."""
    specs = _specs()
    return tuple(i for i in declared(suite) if i not in specs)


def select(
    *,
    ids: Iterable[str] | None = None,
    suite: str | None = None,
    domain: str | None = None,
    tier: str | None = None,
    family: str | None = None,
) -> list[BenchmarkSpec]:
    """Specs matching every given filter, in suite or registration order.

    ``ids`` must all exist.  ``suite`` lists the benchmarks of a suite that are present.
    Benchmarks that are switched off are never selected.
    """
    for value, allowed, what in (
        (domain, DOMAINS, "domain"),
        (tier, TIERS, "tier"),
        (family, FAMILIES, "family"),
    ):
        if value is not None and value not in allowed:
            raise EvalError(f"{what} must be one of {', '.join(allowed)}, got {value!r}")
    pool: list[BenchmarkSpec]
    if ids is not None:
        pool = [get(i) for i in ids]
    else:
        specs = _specs()
        if suite is not None:
            declared(suite)
            pool = [specs[i] for i in _suites(specs)[suite]]
        else:
            pool = list(specs.values())
    if ids is not None and suite is not None:
        wanted = set(declared(suite))
        pool = [s for s in pool if s.id in wanted]
    return [
        s
        for s in pool
        if (domain is None or s.domain == domain)
        and (tier is None or s.tier == tier)
        and (family is None or s.family == family)
    ]


def catalog_markdown(specs: Sequence[BenchmarkSpec] | None = None) -> str:
    """The catalog table of ``specs``, by default every benchmark."""
    from vietquant.evals.core import catalog_markdown as table

    return table(specs if specs is not None else select())


def __dir__() -> list[str]:
    return sorted([*globals(), "BENCHMARKS", "SUITES"])
