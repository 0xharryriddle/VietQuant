"""The benchmark registry: every module's specs and adapters, and the named suites.

The modules ``numeric``, ``knowledge``, ``nlp``, ``agentic`` and ``builtin`` of
:mod:`vietquant.evals.benchmarks` are imported on first access of :data:`BENCHMARKS`,
:data:`SUITES`, :func:`get`, :func:`adapter` or :func:`select`; a module that does not exist is
skipped, so a suite lists only the ids that are present (:func:`declared` returns the full
list, :func:`absent` the ids a suite names that no module provides).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from vietquant.evals.core import DOMAINS, FAMILIES, TIERS, BenchmarkSpec, EvalError, EvalItem

__all__ = [
    "BENCHMARKS",  # noqa: F822  (module __getattr__)
    "MODULES",
    "SUITES",  # noqa: F822  (module __getattr__)
    "absent",
    "adapter",
    "catalog_markdown",
    "declared",
    "get",
    "select",
]

MODULES = ("numeric", "knowledge", "nlp", "agentic", "builtin")

#: Suites as written down; ``all-core`` and ``all`` are computed from the loaded specs.
_DECLARED: dict[str, tuple[str, ...]] = {
    "quant-core": (
        "vietquant-evalbench-v1",
        "vietquant-bank-heldout",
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
    "vn": ("vmlu", "vietquant-evalbench-v1", "vietquant-bank-heldout"),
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

_state: dict[str, Any] = {}


def _load() -> dict[str, Any]:
    if _state:
        return _state
    specs: dict[str, BenchmarkSpec] = {}
    adapters: dict[str, Callable[[Path, str], Iterable[EvalItem]]] = {}
    for name in MODULES:
        full = f"vietquant.evals.benchmarks.{name}"
        try:
            module = importlib.import_module(full)
        except ModuleNotFoundError as exc:
            if exc.name != full:
                raise
            continue
        for spec in module.SPECS:
            if spec.id in specs:
                raise EvalError(f"benchmark id {spec.id!r} is defined twice (in {name})")
            if spec.id not in module.ADAPTERS and spec.tier != "adapter":
                raise EvalError(f"{name}: benchmark {spec.id!r} has no adapter")
            specs[spec.id] = spec
            if spec.id in module.ADAPTERS:
                adapters[spec.id] = module.ADAPTERS[spec.id]
        stray = set(module.ADAPTERS) - {s.id for s in module.SPECS}
        if stray:
            raise EvalError(f"{name}: adapters without a spec: {', '.join(sorted(stray))}")
    suites = {name: tuple(i for i in ids if i in specs) for name, ids in _DECLARED.items()}
    suites["all-core"] = tuple(i for i, s in specs.items() if s.tier == "core")
    suites["all"] = tuple(specs)
    _state.update(benchmarks=specs, adapters=adapters, suites=suites)
    return _state


def __getattr__(name: str) -> Any:
    if name == "BENCHMARKS":
        return _load()["benchmarks"]
    if name == "SUITES":
        return _load()["suites"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get(benchmark_id: str) -> BenchmarkSpec:
    """The spec of ``benchmark_id``."""
    specs = _load()["benchmarks"]
    if benchmark_id not in specs:
        raise EvalError(
            f"unknown benchmark {benchmark_id!r}; available: {', '.join(sorted(specs)) or '(none)'}"
        )
    return specs[benchmark_id]


def adapter(benchmark_id: str) -> Callable[[Path, str], Iterable[EvalItem]]:
    """The adapter ``(raw_dir, split) -> items`` of ``benchmark_id``."""
    spec = get(benchmark_id)
    try:
        return _load()["adapters"][benchmark_id]
    except KeyError:
        raise EvalError(
            f"{spec.id} is an adapter-tier benchmark: it runs in an outside environment and has "
            "no in-process item adapter"
        ) from None


def declared(suite: str) -> tuple[str, ...]:
    """The ids ``suite`` names, present or not."""
    if suite in _DECLARED:
        return _DECLARED[suite]
    if suite in _COMPUTED:
        return _load()["suites"][suite]
    raise EvalError(f"unknown suite {suite!r}; available: {', '.join((*_DECLARED, *_COMPUTED))}")


def absent(suite: str) -> tuple[str, ...]:
    """Ids ``suite`` names that no loaded module provides (a module is missing)."""
    specs = _load()["benchmarks"]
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
    """
    for value, allowed, what in (
        (domain, DOMAINS, "domain"),
        (tier, TIERS, "tier"),
        (family, FAMILIES, "family"),
    ):
        if value is not None and value not in allowed:
            raise EvalError(f"{what} must be one of {', '.join(allowed)}, got {value!r}")
    specs = _load()["benchmarks"]
    pool: list[BenchmarkSpec]
    if ids is not None:
        pool = [get(i) for i in ids]
    elif suite is not None:
        declared(suite)
        pool = [specs[i] for i in _load()["suites"][suite]]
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
