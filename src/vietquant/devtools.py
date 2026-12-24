"""Check the layers and pull a component out of them (standard library only).

* :func:`doctor` imports every module of every layer, loads every component of every slot and
  calls ``selftest()`` on the components that define it, so one run says which layer, module or
  component is broken.  Layers and components that a profile switches off are reported as off.
* :func:`deps` lists what a module needs: the VietQuant modules it imports (at module level,
  and inside functions), the third-party packages with the extra that provides them, the layers
  it touches, its files and lines.
* :func:`extract` copies a module with its import closure to ``DIR/vietquant/...`` so another
  project can use it, writes ``MANIFEST.json`` and imports the result in a clean interpreter.

Closure rules.  Importing ``vietquant.a.b`` runs the ``__init__.py`` of ``vietquant`` and
``vietquant.a`` first, and those usually import their whole package.  The extracted copy
therefore gets an *empty* ``__init__.py`` for every package, except those whose own names are
imported (``from vietquant.numerics import inv``), which keep the real file.  Imports inside
functions are listed but not copied unless asked for: they run only when that feature is used.
A name imported from the root package (``from vietquant import Bar``) keeps the real, lazy
root ``__init__.py`` and pulls in the module that defines the name.

The command line is ``vietquant layers doctor | deps | extract``.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vietquant import layers
from vietquant.distribution import AGENTS_DISTRIBUTION, agents_message

__all__ = [
    "MANIFEST_SCHEMA",
    "Closure",
    "closure",
    "deps",
    "doctor",
    "extract",
    "module_names",
]

MANIFEST_SCHEMA = "vietquant.extract/1"
_ROOT = "vietquant"
_AGENTS_PYPROJECT = "packages/vietquant-agents/pyproject.toml"
_IMPORT_TO_DIST = {
    "PIL": "pillow",
    "bs4": "beautifulsoup4",
    "cv2": "opencv-python",
    "dateutil": "python-dateutil",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
}
_RANK = {"required": 0, "guarded": 1, "deferred": 2}


def _package_root() -> Path:
    return Path(layers.__file__).resolve().parent


def _first_line(exc: BaseException) -> str:
    text = next(iter(str(exc).splitlines()), "")
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _layer_id(module: str) -> str:
    try:
        return layers.layer_of(module).id
    except layers.LayerError:
        return "unassigned"


# ----------------------------------------------------------------------------- extras


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_name(spec: str) -> str:
    return _norm(re.split(r"[\s<>=!~;\[(]", spec.strip(), maxsplit=1)[0])


def _optional_dependencies(root: Path) -> dict[str, list[str]]:
    """``{extra: [requirement, ...]}`` of the quant core and of the agents distribution: from the
    ``pyproject.toml`` files next to the source tree, or from the installed metadata."""
    found: dict[str, list[str]] = {}
    for project, relative in ((_ROOT, "pyproject.toml"), (AGENTS_DISTRIBUTION, _AGENTS_PYPROJECT)):
        pyproject = root.parent.parent / relative
        for extra, specs in _declared_extras(pyproject, project).items():
            found.setdefault(extra, []).extend(specs)
    return found


def _declared_extras(pyproject: Path, project: str) -> dict[str, list[str]]:
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text("utf-8"))
        except (OSError, ValueError):
            data = {}
        declared = data.get("project", {}).get("optional-dependencies")
        if declared:
            return {extra: list(specs) for extra, specs in declared.items()}
        return {}
    extras: dict[str, list[str]] = {}
    try:
        requires = importlib.metadata.requires(project) or []
    except importlib.metadata.PackageNotFoundError:
        return extras
    for line in requires:
        spec, _, marker = line.partition(";")
        match = re.search(r"extra\s*==\s*['\"]([^'\"]+)['\"]", marker)
        if match:
            extras.setdefault(match.group(1), []).append(spec.strip())
    return extras


def _distribution(import_name: str) -> str:
    if import_name in _IMPORT_TO_DIST:
        return _IMPORT_TO_DIST[import_name]
    try:
        owners = importlib.metadata.packages_distributions().get(import_name)
    except Exception:
        owners = None
    return _norm(owners[0]) if owners else _norm(import_name)


@dataclass(frozen=True, slots=True)
class _Extras:
    """Which extra and which requirement string provides a third-party import."""

    by_dist: dict[str, tuple[list[str], str]]

    @classmethod
    def read(cls, root: Path) -> _Extras:
        found: dict[str, tuple[list[str], str]] = {}
        for extra, specs in _optional_dependencies(root).items():
            for spec in specs:
                names, requirement = found.setdefault(_requirement_name(spec), ([], spec))
                if extra not in names:
                    names.append(extra)
        return cls(found)

    def lookup(self, import_name: str) -> tuple[list[str], str | None]:
        names, requirement = self.by_dist.get(_distribution(import_name), ([], None))
        specific = [n for n in names if n != "all"]
        return sorted(specific or names), requirement


# ----------------------------------------------------------------------------- modules


def module_names(root: Path | str | None = None) -> list[str]:
    """The dotted name of every module under ``root`` (default: the installed package), the
    root package first.  ``__main__`` modules are left out: importing one runs the program."""
    base = Path(root) if root is not None else _package_root()
    names = [_ROOT]
    for path in sorted(base.rglob("*.py")):
        parts = list(path.relative_to(base).with_suffix("").parts)
        if parts[-1] == "__main__":
            continue
        if parts[-1] == "__init__":
            parts.pop()
        if parts:
            names.append(".".join([_ROOT, *parts]))
    return names


# ----------------------------------------------------------------------------- doctor


def _failure(layer_id: str, kind: str, name: str, exc: BaseException | str, **extra: Any) -> dict:
    message = exc if isinstance(exc, str) else _first_line(exc)
    return {"layer": layer_id, "kind": kind, "name": name, "message": message, **extra}


def _import_modules(names: Iterable[str], extras: _Extras) -> tuple[int, list[dict], list[dict]]:
    """Import every name; returns the number imported, the failures and the modules skipped
    because an optional third-party package that an extra provides is not installed."""
    ok = 0
    failures: list[dict] = []
    skipped: list[dict] = []
    for name in names:
        try:
            importlib.import_module(name)
            ok += 1
        except (Exception, SystemExit) as exc:
            missing = (
                (exc.name or "").partition(".")[0] if isinstance(exc, ModuleNotFoundError) else ""
            )
            if missing and missing != _ROOT and (found := extras.lookup(missing)[0]):
                skipped.append(
                    {"module": name, "missing": missing, "extras": found, "message": str(exc)}
                )
            else:
                failures.append(_failure(_layer_id(name), "import", name, exc, module=name))
    return ok, failures, skipped


def _check_slot(slot_id: str, layer_id: str, *, selftest: bool) -> tuple[dict, list[dict]]:
    counts = {"total": 0, "ok": 0, "failed": 0, "off": 0, "selftests": 0, "selftest_failed": 0}
    failures: list[dict] = []
    try:
        registry = layers.slot(slot_id)
        infos = {info.name: info for info in registry.describe()}
    except Exception as exc:
        return counts, [_failure(layer_id, "slot", slot_id, exc, slot=slot_id)]
    for name, info in infos.items():
        counts["total"] += 1
        where = {"slot": slot_id, "component": name, "target": info.target}
        if not info.enabled:
            counts["off"] += 1
            continue
        if info.error:
            counts["failed"] += 1
            failures.append(
                _failure(layer_id, "component", f"{slot_id}:{name}", info.error, **where)
            )
            continue
        try:
            value = registry.get(name)
        except Exception as exc:
            if name in registry.reserved and "built into" in str(exc):
                counts["ok"] += 1  # implemented by the code that owns the slot
            else:
                counts["failed"] += 1
                failures.append(_failure(layer_id, "component", f"{slot_id}:{name}", exc, **where))
            continue
        counts["ok"] += 1
        check = getattr(value, "selftest", None) if selftest else None
        if not callable(check):
            continue
        counts["selftests"] += 1
        try:
            problems = check()
            if not isinstance(problems, list | tuple) or not all(
                isinstance(p, str) for p in problems
            ):
                problems = [f"selftest() returned {type(problems).__name__}, not a list of str"]
        except Exception as exc:
            problems = [_first_line(exc)]
        if problems:
            counts["selftest_failed"] += 1
            message = "; ".join(problems[:3]) + (
                f" (+{len(problems) - 3} more)" if len(problems) > 3 else ""
            )
            failures.append(_failure(layer_id, "selftest", f"{slot_id}:{name}", message, **where))
    return counts, failures


def doctor(
    layer_id: str | None = None,
    *,
    selftest: bool = True,
    strict: bool = False,
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Import, load and self-test every layer (or just ``layer_id``), in stack order.

    Per layer: the modules imported, the components of its slots loaded (a failed entry point,
    a missing target), and ``selftest()`` called on those components that define it.  A layer
    above the profile's ``top_layer`` and a component switched off are reported as ``off``.  A
    module whose optional third-party package (one that an extra provides) is not installed is
    ``skipped``; with ``strict`` it counts as a failure.  ``ok`` is false when anything failed.
    """
    selected = [layers.layer(layer_id)] if layer_id else list(layers.STACK)
    base = Path(root) if root is not None else _package_root()
    extras = _Extras.read(base)
    names = module_names(base)
    report: list[dict[str, Any]] = []
    for item in selected:
        entry: dict[str, Any] = {
            "id": item.id,
            "order": item.order,
            "title": item.title,
            "status": "off",
            "modules": {"total": 0, "ok": 0, "failed": 0, "skipped": 0},
            "components": {},
            "failures": [],
            "skipped": [],
        }
        report.append(entry)
        if layers.is_off(item.id):
            continue
        mine = [n for n in names if _layer_id(n) == item.id]
        ok, failures, skipped = _import_modules(mine, extras)
        entry["modules"] = {
            "total": len(mine),
            "ok": ok,
            "failed": len(failures),
            "skipped": len(skipped),
        }
        entry["skipped"] = skipped
        totals = {"total": 0, "ok": 0, "failed": 0, "off": 0, "selftests": 0, "selftest_failed": 0}
        for slot_id in layers.slot_ids(item.id):
            if not layers.slot_installed(slot_id):
                owner = layers.SLOTS[slot_id][1].partition(":")[0]
                skipped.append(
                    {
                        "module": owner,
                        "missing": owner,
                        "extras": [AGENTS_DISTRIBUTION],
                        "message": agents_message(f"slot {slot_id!r}"),
                    }
                )
                continue
            counts, bad = _check_slot(slot_id, item.id, selftest=selftest)
            failures.extend(bad)
            for key, value in counts.items():
                totals[key] += value
        entry["components"] = totals
        entry["failures"] = failures
        entry["status"] = "failed" if failures or (strict and skipped) else "ok"
    failed = sum(len(e["failures"]) + (len(e["skipped"]) if strict else 0) for e in report)
    return {"ok": failed == 0, "failed": failed, "strict": strict, "layers": report}


# ----------------------------------------------------------------------------- closure


@dataclass(frozen=True, slots=True)
class _Import:
    """One import statement.  ``module`` is relative to the root package (``""`` is the root);
    ``names`` are the names of a ``from`` import; ``external`` is the top-level third-party
    or standard-library name instead."""

    module: str
    names: tuple[str, ...]
    deferred: bool
    guarded: bool
    line: int
    external: str = ""
    star: bool = False


_CATCHES = frozenset({"ImportError", "ModuleNotFoundError", "Exception", "BaseException"})


def _catches_import_error(node: ast.Try) -> bool:
    for handler in node.handlers:
        kinds = [] if handler.type is None else [handler.type]
        if isinstance(handler.type, ast.Tuple):
            kinds = list(handler.type.elts)
        if handler.type is None or any(getattr(k, "id", "") in _CATCHES for k in kinds):
            return True
    return False


def _absolute(importer: str, is_package: bool, level: int, module: str | None) -> str | None:
    """A relative import as a name below the root package, or ``None`` when it leaves it."""
    parts = importer.split(".") if importer else []
    package = parts if is_package else parts[:-1]
    if level - 1 > len(package):
        return None
    package = package[: len(package) - (level - 1)]
    return ".".join([*package, *(module.split(".") if module else [])])


def _imports(tree: ast.AST, importer: str, is_package: bool) -> list[_Import]:
    """Every import in ``tree``, with whether it sits in a function (``deferred``) or in a
    ``try`` that catches the import error (``guarded``).  ``if TYPE_CHECKING`` bodies are
    skipped, and a literal ``import_module("vietquant....")`` counts as an import."""
    found: list[_Import] = []

    def external(name: str, node: ast.stmt | ast.expr, deferred: bool, guarded: bool) -> None:
        top = name.partition(".")[0]
        if top and top != _ROOT and top not in sys.stdlib_module_names:
            found.append(_Import("", (), deferred, guarded, node.lineno, external=top))

    def internal(
        name: str, names: tuple[str, ...], node: ast.stmt | ast.expr, d: bool, g: bool
    ) -> None:
        star = "*" in names
        found.append(
            _Import(name, tuple(n for n in names if n != "*"), d, g, node.lineno, "", star)
        )

    def handle(node: ast.AST, deferred: bool, guarded: bool) -> None:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == _ROOT or alias.name.startswith(_ROOT + "."):
                    internal(alias.name[len(_ROOT) :].lstrip("."), (), node, deferred, guarded)
                else:
                    external(alias.name, node, deferred, guarded)
        elif isinstance(node, ast.ImportFrom):
            names = tuple(alias.name for alias in node.names)
            if node.level:
                target = _absolute(importer, is_package, node.level, node.module)
                if target is not None:
                    internal(target, names, node, deferred, guarded)
            elif node.module == _ROOT or (node.module or "").startswith(_ROOT + "."):
                internal(
                    (node.module or "")[len(_ROOT) :].lstrip("."), names, node, deferred, guarded
                )
            elif node.module:
                external(node.module, node, deferred, guarded)
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            first = node.args[0]
            if called == "import_module" and isinstance(first, ast.Constant):
                value = first.value
                if isinstance(value, str) and value.startswith(_ROOT + "."):
                    internal(value[len(_ROOT) :].lstrip("."), (), node, deferred, guarded)
        children(node, deferred, guarded)

    def children(node: ast.AST, deferred: bool, guarded: bool) -> None:
        if isinstance(node, ast.Try):
            inner = guarded or _catches_import_error(node)
            visit(node.body, deferred, inner)
            visit(node.handlers, deferred, guarded)
            visit(node.orelse, deferred, guarded)
            visit(node.finalbody, deferred, guarded)
            return
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            visit(node.orelse, deferred, guarded)
            return
        inner = deferred or isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda)
        visit(ast.iter_child_nodes(node), inner, guarded)

    def visit(nodes: Iterable[ast.AST], deferred: bool, guarded: bool) -> None:
        for node in nodes:
            handle(node, deferred, guarded)

    children(tree, False, False)
    return found


@dataclass(frozen=True, slots=True)
class _Parsed:
    path: Path
    lines: int
    imports: list[_Import]


@dataclass(slots=True)
class _Tree:
    """The source tree under ``root``: what exists, and what each file imports."""

    root: Path
    extras: _Extras
    _kinds: dict[str, str] = field(default_factory=dict)
    _parsed: dict[str, _Parsed] = field(default_factory=dict)
    _exports: dict[str, str] | None = None

    def kind(self, rel: str) -> str:
        """``"package"``, ``"module"`` or ``""`` (nothing there) for ``rel`` (``""`` = root)."""
        found = self._kinds.get(rel)
        if found is None:
            base = self.root.joinpath(*rel.split(".")) if rel else self.root
            if (base / "__init__.py").is_file():
                found = "package"
            elif rel and base.with_suffix(".py").is_file():
                found = "module"
            else:
                found = ""
            self._kinds[rel] = found
        return found

    def file(self, rel: str) -> Path:
        base = self.root.joinpath(*rel.split(".")) if rel else self.root
        return base / "__init__.py" if self.kind(rel) == "package" else base.with_suffix(".py")

    def parse(self, rel: str) -> _Parsed:
        found = self._parsed.get(rel)
        if found is None:
            path = self.file(rel)
            text = path.read_text("utf-8")
            try:
                tree = ast.parse(text, filename=str(path))
            except SyntaxError as exc:
                raise layers.LayerError(f"{path}: {exc.msg} (line {exc.lineno})") from None
            imports = _imports(tree, rel, self.kind(rel) == "package")
            found = self._parsed[rel] = _Parsed(path, len(text.splitlines()), imports)
        return found

    def exports(self) -> dict[str, str]:
        """The lazy public names of the root package (``_EXPORTS``), read from its source."""
        if self._exports is None:
            self._exports = {}
            if self.kind(""):
                for node in ast.parse(self.file("").read_text("utf-8")).body:
                    if isinstance(node, ast.AnnAssign):
                        target, source = node.target, node.value
                    elif isinstance(node, ast.Assign) and len(node.targets) == 1:
                        target, source = node.targets[0], node.value
                    else:
                        continue
                    if isinstance(target, ast.Name) and target.id == "_EXPORTS" and source:
                        value = ast.literal_eval(source)
                        self._exports = {
                            k: v.removeprefix(_ROOT).lstrip(".") for k, v in value.items()
                        }
        return self._exports

    def targets(self, imp: _Import) -> list[str]:
        """The files an import statement needs, as names below the root.  A package that is
        only a parent of the target (``from vietquant.a.b import x`` runs ``a/__init__``) is
        not needed; its names are, when the statement takes a name from it."""
        base = imp.module
        out: list[str] = []
        need_base = imp.star or not imp.names
        for name in imp.names:
            sub = f"{base}.{name}" if base else name
            if self.kind(sub):
                out.append(sub)
            else:
                need_base = True
                if not base and name in self.exports():
                    out.append(self.exports()[name])
        if base_kind := self.kind(base):
            if need_base or base_kind == "module":
                out.append(base)
        return [name for name in dict.fromkeys(out) if self.kind(name)]


@dataclass(slots=True)
class Closure:
    """The files a module needs.  ``files`` maps a name below the root (``"stats.arima"``) to
    ``"module"`` or ``"package"`` (its real ``__init__.py``); ``empty`` are the packages that
    only need an empty ``__init__.py``; ``deferred`` are the modules reached from inside
    functions that are not in ``files``; ``third_party`` maps an import name to when it is
    needed (``required``, ``guarded`` or ``deferred``)."""

    requested: list[str]
    files: dict[str, str]
    empty: list[str]
    deferred: list[str]
    third_party: dict[str, str]
    lines: int


def _full(rel: str) -> str:
    return f"{_ROOT}.{rel}" if rel else _ROOT


def _relative(module: str, tree: _Tree) -> str:
    rel = module[len(_ROOT) :].lstrip(".") if module.split(".")[0] == _ROOT else module
    if not tree.kind(rel) and module != _ROOT:
        raise layers.LayerError(f"no module {_ROOT}.{rel} in {tree.root}")
    return rel


def _closure(tree: _Tree, modules: Sequence[str], *, deferred: bool) -> Closure:
    requested = [_relative(m, tree) for m in modules]
    files: dict[str, str] = {}
    later: set[str] = set()
    third: dict[str, str] = {}
    queue = list(requested)
    while queue:
        rel = queue.pop()
        if rel in files:
            continue
        files[rel] = tree.kind(rel)
        for imp in tree.parse(rel).imports:
            if imp.external:
                when = "deferred" if imp.deferred else "guarded" if imp.guarded else "required"
                if _RANK[when] < _RANK.get(third.get(imp.external, ""), 9):
                    third[imp.external] = when
                continue
            wanted = tree.targets(imp)
            if imp.deferred and not deferred:
                later.update(wanted)
            else:
                queue.extend(w for w in wanted if w not in files)
    empty = {""} if "" not in files else set()
    for rel in files:
        parts = rel.split(".") if rel else []
        for end in range(1, len(parts)):
            parent = ".".join(parts[:end])
            if parent not in files:
                empty.add(parent)
    return Closure(
        requested=requested,
        files=dict(sorted(files.items())),
        empty=sorted(empty),
        deferred=sorted(later - files.keys()),
        third_party=dict(sorted(third.items())),
        lines=sum(tree.parse(rel).lines for rel in files),
    )


def closure(
    modules: str | Sequence[str],
    *,
    deferred: bool = False,
    root: Path | str | None = None,
) -> Closure:
    """The import closure of one or several modules (``"vietquant.stats.arima"`` or
    ``"stats.arima"``).  With ``deferred`` the imports inside functions count too."""
    base = Path(root) if root is not None else _package_root()
    tree = _Tree(base, _Extras.read(base))
    return _closure(
        tree, [modules] if isinstance(modules, str) else list(modules), deferred=deferred
    )


# ----------------------------------------------------------------------------- deps


def _third_party(found: dict[str, str], extras: _Extras) -> list[dict[str, Any]]:
    rows = []
    for name, when in found.items():
        extra, requirement = extras.lookup(name)
        rows.append(
            {
                "import": name,
                "needed": when,
                "extra": extra,
                "requirement": requirement,
                "provided_by_extra": bool(extra),
            }
        )
    return rows


def _file_rows(tree: _Tree, result: Closure) -> list[dict[str, Any]]:
    rows = [
        {
            "module": _full(rel),
            "path": tree.parse(rel).path.relative_to(tree.root).as_posix(),
            "layer": _layer_id(_full(rel)),
            "lines": tree.parse(rel).lines,
            "kind": kind,
        }
        for rel, kind in result.files.items()
    ]
    rows += [
        {
            "module": _full(rel),
            "path": None,
            "layer": _layer_id(_full(rel)),
            "lines": 0,
            "kind": "empty-init",
        }
        for rel in result.empty
    ]
    return rows


def deps(module: str, *, root: Path | str | None = None) -> dict[str, Any]:
    """What ``module`` needs, as plain data.

    ``imports`` is the closure of module-level imports (what an import of the module runs),
    ``with_deferred`` also follows imports inside functions, ``deferred`` lists the modules only
    those reach.  ``third_party`` says for each package whether an import needs it, whether the
    import is guarded by ``try``/``except ImportError`` or deferred into a function, and which
    extra of ``pyproject.toml`` provides it.
    """
    base = Path(root) if root is not None else _package_root()
    tree = _Tree(base, _Extras.read(base))
    now = _closure(tree, [module], deferred=False)
    full = _closure(tree, [module], deferred=True)
    names = [_full(rel) for rel in now.files]
    per_layer: dict[str, int] = {}
    for name in names:
        per_layer[_layer_id(name)] = per_layer.get(_layer_id(name), 0) + 1
    return {
        "module": _full(now.requested[0]),
        "layer": _layer_id(_full(now.requested[0])),
        "imports": names,
        "with_deferred": [_full(rel) for rel in full.files if rel not in now.files],
        "deferred_direct": [_full(rel) for rel in now.deferred],
        "layers": dict(sorted(per_layer.items(), key=lambda kv: _order(kv[0]))),
        "third_party": _third_party({**full.third_party, **now.third_party}, tree.extras),
        "extras": sorted(
            {e for row in _third_party(now.third_party, tree.extras) for e in row["extra"]}
        ),
        "files": _file_rows(tree, now),
        "lines": now.lines,
        "lines_with_deferred": full.lines,
    }


def _order(layer_id: str) -> int:
    """The order of a layer id in the stack (``unassigned`` sorts last)."""
    try:
        return layers.layer(layer_id).order
    except layers.LayerError:
        return len(layers.STACK) + 1


# ----------------------------------------------------------------------------- extract


_VERIFY = """
import importlib, json, os, sys, sysconfig
out, mode = os.path.realpath(sys.argv[1]), sys.argv[2]
if mode == "isolated":
    keep = {os.path.realpath(sysconfig.get_path(k)) for k in ("stdlib", "platstdlib")}
    sys.path[:] = [
        p for p in sys.path
        if "site-packages" not in p and "dist-packages" not in p
        and (p.endswith(".zip") or any(os.path.realpath(p).startswith(k) for k in keep))
    ]
sys.path.insert(0, out)
results = {}
for name in sys.argv[3:]:
    try:
        module = importlib.import_module(name)
        where = os.path.realpath(getattr(module, "__file__", "") or "")
        results[name] = None if where.startswith(out) else {"error": "loaded from " + where}
    except BaseException as exc:
        text = next(iter(str(exc).splitlines()), "")
        results[name] = {
            "error": type(exc).__name__ + (": " + text if text else ""),
            "missing": getattr(exc, "name", None) if isinstance(exc, ModuleNotFoundError) else None,
        }
stray = sorted(
    n for n, m in list(sys.modules.items())
    if (n == "vietquant" or n.startswith("vietquant.")) and getattr(m, "__file__", None)
    and not os.path.realpath(m.__file__).startswith(out)
)
print(json.dumps({"results": results, "stray": stray}))
"""


def _run_verify(out: Path, mode: str, names: Sequence[str]) -> dict[str, Any]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("VIETQUANT_")}
    done = subprocess.run(
        [sys.executable, "-I", "-B", "-c", _VERIFY, str(out), mode, *names],
        capture_output=True,
        text=True,
        env=env,
        cwd=out,
        timeout=120,
        check=False,
    )
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        tail = next(iter(reversed((done.stderr or "no output").strip().splitlines())), "no output")
        return {
            "results": {n: {"error": f"verification crashed: {tail}"} for n in names},
            "stray": [],
        }


def _verify(out: Path, names: Sequence[str], third_party: dict[str, str]) -> list[dict[str, Any]]:
    """Import each name in ``python -I`` with only the standard library and ``out`` on
    ``sys.path``.  A module that needs an installed third-party package is retried with the
    environment's packages visible; that is reported as ``ok`` with the package named."""
    first = _run_verify(out, "isolated", names)
    rows: dict[str, dict[str, Any]] = {}
    retry: list[str] = []
    for name in names:
        result = first["results"].get(name)
        if result is None:
            rows[name] = {"module": name, "ok": True, "error": None}
        elif result.get("missing") and result["missing"].partition(".")[0] in third_party:
            retry.append(name)
        else:
            rows[name] = {"module": name, "ok": False, "error": result["error"]}
    stray = list(first["stray"])
    if retry:
        second = _run_verify(out, "site", retry)
        stray += second["stray"]
        for name in retry:
            result = second["results"].get(name)
            rows[name] = {
                "module": name,
                "ok": result is None,
                "error": None if result is None else result["error"],
                "needs": sorted(third_party),
            }
    ordered = [rows[name] for name in names]
    if stray:
        ordered.append(
            {"module": "(stray)", "ok": False, "error": f"loaded from outside the copy: {stray}"}
        )
    return ordered


def _git(root: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _source_info(root: Path, paths: Sequence[Path]) -> dict[str, Any]:
    head = _git(root, "rev-parse", "HEAD")
    dirty = None
    if head is not None:
        changed = _git(root, "status", "--porcelain", "--", *[str(p) for p in paths])
        dirty = None if changed is None else bool(changed.strip())
    try:
        release = importlib.metadata.version(_ROOT)
    except importlib.metadata.PackageNotFoundError:
        release = None
    return {"version": release, "commit": head.strip() if head else None, "dirty": dirty}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clear_previous(out: Path, *, force: bool) -> None:
    target = out / _ROOT
    manifest = out / "MANIFEST.json"
    if not target.exists() and not manifest.exists():
        return
    ours = False
    if manifest.is_file():
        try:
            ours = json.loads(manifest.read_text("utf-8")).get("schema") == MANIFEST_SCHEMA
        except ValueError:
            ours = False
    if not force:
        raise layers.LayerError(f"{out} already has an extraction; use --force to replace it")
    if not ours:
        raise layers.LayerError(f"{out} has no {MANIFEST_SCHEMA} MANIFEST.json; will not delete")
    shutil.rmtree(target, ignore_errors=True)
    manifest.unlink(missing_ok=True)


def extract(
    modules: str | Sequence[str],
    out: Path | str,
    *,
    deferred: bool = False,
    force: bool = False,
    verify: bool = True,
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Copy ``modules`` and their import closure to ``out/vietquant/...`` for use in another
    project, write ``out/MANIFEST.json`` and import each requested module in a clean
    interpreter (``python -I``, standard library and ``out`` only; a module that needs a
    third-party package is retried with the environment's packages and reported with the
    package it needs).

    Packages get an empty ``__init__.py`` unless the closure takes names from the real one;
    imports inside functions are copied only with ``deferred``.  Returns the manifest plus
    ``verified`` (one row per module) and ``ok``.
    """
    base = Path(root) if root is not None else _package_root()
    names = [modules] if isinstance(modules, str) else list(modules)
    if not names:
        raise layers.LayerError("name at least one module to extract")
    destination = Path(out).resolve()
    tree = _Tree(base, _Extras.read(base))
    result = _closure(tree, names, deferred=deferred)
    _clear_previous(destination, force=force)

    entries: list[dict[str, Any]] = []
    real: list[Path] = []
    for rel, _kind in result.files.items():
        source = tree.parse(rel).path
        data = source.read_bytes()
        target = destination / _ROOT / source.relative_to(base)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        real.append(source)
        entries.append(
            {
                "path": target.relative_to(destination).as_posix(),
                "sha256": _sha256(data),
                "lines": tree.parse(rel).lines,
                "origin": source.relative_to(base).as_posix(),
            }
        )
    for rel in result.empty:
        target = destination / _ROOT / Path(*rel.split(".")) / "__init__.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
        entries.append(
            {
                "path": target.relative_to(destination).as_posix(),
                "sha256": _sha256(b""),
                "lines": 0,
                "origin": None,
            }
        )
    entries.sort(key=lambda e: e["path"])
    third = _third_party(result.third_party, tree.extras)
    requirements = sorted(
        {r["requirement"] or r["import"] for r in third if r["needed"] != "deferred"}
    )
    optional = sorted({r["requirement"] or r["import"] for r in third if r["needed"] == "deferred"})
    modules_out = [_full(rel) for rel in result.requested]
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "modules": modules_out,
        "source": _source_info(base, real),
        "files": entries,
        "lines": result.lines,
        "layers": sorted({_layer_id(_full(rel)) for rel in result.files}, key=_order),
        "requirements": requirements,
        "optional_requirements": optional,
        "third_party": third,
        "deferred_not_copied": [_full(rel) for rel in result.deferred],
        "with_deferred": deferred,
    }
    (destination / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8"
    )
    verified: list[dict[str, Any]] = []
    if verify:
        required = {r["import"]: r["needed"] for r in third if r["needed"] != "deferred"}
        verified = _verify(destination, modules_out, required)
    return {
        **manifest,
        "out": str(destination),
        "verified": verified,
        "ok": all(row["ok"] for row in verified),
    }
