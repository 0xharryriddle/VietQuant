"""``vietquant layers doctor | deps | extract``: failures are found, closures are right, and an
extracted copy runs on its own in a clean interpreter."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import textwrap
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any

import pytest

from vietquant import layers, layers_tools, plugins
from vietquant.cli.main import main


@pytest.fixture(autouse=True)
def clean_switches(monkeypatch: pytest.MonkeyPatch):
    """No profile from the environment and no switch left over from another test."""
    for name in ("VIETQUANT_PROFILE", "VIETQUANT_DISABLE", "VIETQUANT_TOP_LAYER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(layers, "_profile", None)
    monkeypatch.setattr(layers, "_session", {})


# ----------------------------------------------------------------------------- a small tree

ROOT_INIT = """
from importlib import import_module

_EXPORTS = {"Thing": "vietquant.a.core"}


def __getattr__(name):
    return getattr(import_module(_EXPORTS[name]), name)
"""

TREE = {
    "__init__.py": ROOT_INIT,
    "a/__init__.py": "from vietquant.a.core import Thing\nfrom vietquant.a.other import value\n",
    "a/core.py": "Thing = 1\n",
    "a/other.py": "value = 2\n",
    "b/__init__.py": "",
    "b/m.py": "from vietquant.a.core import Thing\n",
    "c.py": "from vietquant.a import Thing\n",
    "d.py": "from vietquant import Thing\n",
    "e.py": "from vietquant.a import core\n",
    "f.py": "def late():\n    from vietquant.b import m\n    import yaml\n",
    "g.py": textwrap.dedent(
        """
        from typing import TYPE_CHECKING
        import json
        import numpy
        try:
            import sklearn
        except ImportError:
            sklearn = None
        if TYPE_CHECKING:
            import pandas
        """
    ),
    "h.py": "from . import c\nfrom .a import core\n",
    "i.py": (
        "import importlib\nimport vietquant.a.other as o\n"
        "m = importlib.import_module('vietquant.b.m')\n"
    ),
    "pt.py": "import pytest\nREADY = True\n",
}
PYPROJECT = """
[project]
name = "vietquant"
[project.optional-dependencies]
fast = ["numpy>=1.26,<3"]
ml = ["numpy>=1.26,<3", "scikit-learn>=1.5,<2"]
all = ["numpy>=1.26,<3", "scikit-learn>=1.5,<2"]
"""


@pytest.fixture
def small(tmp_path: Path) -> Path:
    root = tmp_path / "src" / "vietquant"
    for name, text in TREE.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
    (tmp_path / "pyproject.toml").write_text(PYPROJECT, "utf-8")
    return root


def files(result: layers_tools.Closure) -> set[str]:
    return set(result.files)


# ----------------------------------------------------------------------------- closure rules


def test_a_module_needs_its_parents_only_as_empty_packages(small: Path) -> None:
    result = layers_tools.closure("vietquant.b.m", root=small)
    assert files(result) == {"a.core", "b.m"}
    assert result.empty == ["", "a", "b"]  # importing a.core must not run a/__init__.py


def test_a_name_taken_from_a_package_needs_its_real_init(small: Path) -> None:
    result = layers_tools.closure("c", root=small)  # from vietquant.a import Thing
    assert files(result) == {"c", "a", "a.core", "a.other"}
    assert result.empty == [""]


def test_a_submodule_imported_by_name_does_not_need_the_package_init(small: Path) -> None:
    result = layers_tools.closure("e", root=small)  # from vietquant.a import core
    assert files(result) == {"e", "a.core"}
    assert result.empty == ["", "a"]


def test_a_lazy_root_export_keeps_the_real_root_init_and_pulls_its_module(small: Path) -> None:
    result = layers_tools.closure("d", root=small)  # from vietquant import Thing
    assert files(result) == {"d", "", "a.core"}
    assert result.empty == ["a"]


def test_relative_and_literal_import_module_imports_count(small: Path) -> None:
    assert files(layers_tools.closure("h", root=small)) == {"h", "c", "a", "a.core", "a.other"}
    assert files(layers_tools.closure("i", root=small)) == {"i", "a.other", "b.m", "a.core"}


def test_imports_inside_functions_are_listed_and_followed_only_on_request(small: Path) -> None:
    now = layers_tools.closure("f", root=small)
    assert files(now) == {"f"} and now.deferred == ["b.m"]
    assert now.third_party == {"yaml": "deferred"}
    assert files(layers_tools.closure("f", deferred=True, root=small)) == {"f", "b.m", "a.core"}


def test_third_party_imports_are_classified_and_type_checking_is_skipped(small: Path) -> None:
    result = layers_tools.closure("g", root=small)
    assert result.third_party == {"numpy": "required", "sklearn": "guarded"}  # no pandas, no json


def test_deps_names_the_extra_and_requirement_that_provides_each_package(small: Path) -> None:
    result = layers_tools.deps("g", root=small)
    rows = {row["import"]: row for row in result["third_party"]}
    assert rows["numpy"]["extra"] == ["fast", "ml"]  # "all" is left out when others exist
    assert rows["numpy"]["requirement"] == "numpy>=1.26,<3"
    assert rows["sklearn"]["extra"] == ["ml"]
    assert rows["sklearn"]["requirement"] == "scikit-learn>=1.5,<2"
    assert rows["sklearn"]["needed"] == "guarded"
    assert result["extras"] == ["fast", "ml"]
    assert result["lines"] == len(TREE["g.py"].splitlines())
    assert layers_tools.deps("f", root=small)["third_party"][0]["extra"] == []  # yaml: no extra


def test_an_unknown_module_is_refused(small: Path) -> None:
    with pytest.raises(layers.LayerError, match="no module vietquant.nope"):
        layers_tools.closure("vietquant.nope", root=small)


def test_the_closure_covers_every_import_the_layer_scanner_sees() -> None:
    """``layers.scan_imports`` is the reference for module-level imports; ``closure`` adds
    what it misses (``from pkg import submodule``) but must never lose an edge."""
    edges = [e for e in layers.scan_imports() if not e.deferred]
    for module in ("vietquant.rates.bonds", "vietquant.stats.arima", "vietquant.diagnostics"):
        result = layers_tools.closure(module)
        wanted = result.files.keys() | set(result.empty)
        for edge in edges:
            if edge.importer in result.files:
                assert edge.imported in wanted, (module, edge)


def test_layers_tools_itself_only_needs_the_layers_module() -> None:
    result = layers_tools.closure("vietquant.layers_tools")
    assert files(result) == {"layers_tools", "layers"}
    assert result.third_party == {}


# ----------------------------------------------------------------------------- extraction


def run_isolated(out: Path, code: str) -> str:
    """Run ``code`` in ``python -I`` with only the standard library and ``out`` on the path."""
    prelude = "import sys\nsys.path[:] = [p for p in sys.path if 'site-packages' not in p]\n"
    prelude += f"sys.path.insert(0, {str(out)!r})\n"
    done = subprocess.run(
        [sys.executable, "-I", "-c", prelude + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_extracted_modules_run_in_a_clean_interpreter(tmp_path: Path) -> None:
    out = tmp_path / "copy"
    result = layers_tools.extract(
        ["vietquant.diagnostics", "vietquant.stats.arima", "vietquant.rates.bonds"], out
    )
    assert result["ok"], result["verified"]
    assert [row["module"] for row in result["verified"]] == result["modules"]
    assert result["requirements"] == []

    # the copy is small: no engine, no lab, no root exports
    paths = {entry["path"] for entry in result["files"]}
    assert "vietquant/stats/arima.py" in paths and "vietquant/layers.py" in paths
    assert not any(p.startswith(("vietquant/backtest", "vietquant/lab")) for p in paths)
    assert (out / "vietquant" / "__init__.py").read_text("utf-8") == ""
    assert (out / "vietquant" / "stats" / "__init__.py").read_text(
        "utf-8"
    ) == ""  # not the real one

    # the manifest describes exactly what is on disk
    manifest = json.loads((out / "MANIFEST.json").read_text("utf-8"))
    assert manifest["schema"] == layers_tools.MANIFEST_SCHEMA
    assert manifest["modules"] == result["modules"]
    assert set(manifest["source"]) == {"version", "commit", "dirty"}
    for entry in manifest["files"]:
        data = (out / entry["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], entry["path"]
        if entry["origin"]:
            source = Path(layers.__file__).parent / entry["origin"]
            assert source.read_bytes() == data
    assert {p.relative_to(out).as_posix() for p in out.rglob("*.py")} == paths

    # a function from each extracted module gives the answer of the installed one
    from vietquant.rates.bonds import FixedCouponBond, dirty_price, macaulay_duration
    from vietquant.stats.arima import fit_arima, simulate_arima

    series = simulate_arima(300, ar=[0.6], seed=3)
    bond = FixedCouponBond(0.06, 7.0)
    expected = {
        "ar1": fit_arima(series, (1, 0, 0)).params[0],
        "price": dirty_price(bond, 0.05),
        "duration": macaulay_duration(bond, 0.05),
    }
    printed = run_isolated(
        out,
        """
        import json, sys, vietquant
        from vietquant import diagnostics as diag
        from vietquant.rates.bonds import FixedCouponBond, dirty_price, macaulay_duration
        from vietquant.stats.arima import fit_arima, simulate_arima
        assert vietquant.__file__.startswith(sys.path[0]), vietquant.__file__
        diag.enable()
        with diag.probe("vietquant.stats.arima", "fit"):
            series = simulate_arima(300, ar=[0.6], seed=3)
            ar1 = fit_arima(series, (1, 0, 0)).params[0]
        bond = FixedCouponBond(0.06, 7.0)
        layer = diag.snapshot()["timings"][0]["layer"]
        print(json.dumps({"ar1": ar1, "price": dirty_price(bond, 0.05),
                          "duration": macaulay_duration(bond, 0.05), "layer": layer}))
        """,
    )
    got = json.loads(printed)
    assert got.pop("layer") == "foundation"  # the copy carries layers.py, so layers resolve
    assert got == expected


def test_diagnostics_alone_extracts_without_the_layer_module(tmp_path: Path) -> None:
    out = tmp_path / "copy"
    result = layers_tools.extract("vietquant.diagnostics", out)
    assert result["ok"]
    assert {e["path"] for e in result["files"]} == {
        "vietquant/__init__.py",
        "vietquant/diagnostics.py",
    }
    printed = run_isolated(
        out,
        """
        import json
        from vietquant import diagnostics as diag
        diag.enable()
        diag.observe("vietquant.anything", "op", 5)
        with diag.probe("other.lib", "op"):
            pass
        print(json.dumps(sorted(r["layer"] for r in diag.snapshot()["timings"])))
        """,
    )
    assert json.loads(printed) == ["external", "external"]  # no layers.py there: unknown layer


def test_a_third_party_import_is_retried_with_the_environment_and_named(
    small: Path, tmp_path: Path
) -> None:
    out = tmp_path / "copy"
    result = layers_tools.extract("pt", out, root=small)
    assert result["ok"], result["verified"]
    (row,) = result["verified"]
    assert row["needs"] == ["pytest"]  # the clean pass failed on it, the retry found it
    assert result["requirements"] == ["pytest"]


def test_an_extraction_that_does_not_import_is_reported(small: Path, tmp_path: Path) -> None:
    (small / "broken.py").write_text("import vietquant.gone\n", "utf-8")
    result = layers_tools.extract(["e", "broken"], tmp_path / "copy", root=small)
    assert result["ok"] is False
    rows = {row["module"]: row for row in result["verified"]}
    assert rows["vietquant.e"]["ok"] is True
    assert "ModuleNotFoundError" in rows["vietquant.broken"]["error"]
    assert "vietquant.gone" in rows["vietquant.broken"]["error"]


def test_an_existing_extraction_is_replaced_only_with_force(small: Path, tmp_path: Path) -> None:
    out = tmp_path / "copy"
    layers_tools.extract("e", out, root=small)
    with pytest.raises(layers.LayerError, match="--force"):
        layers_tools.extract("c", out, root=small)
    layers_tools.extract("c", out, root=small, force=True)
    assert (out / "vietquant" / "a" / "other.py").exists()
    assert not (out / "vietquant" / "e.py").exists()
    other = tmp_path / "mine"
    (other / "vietquant").mkdir(parents=True)
    with pytest.raises(layers.LayerError, match="will not delete|--force"):
        layers_tools.extract("e", other, root=small, force=True)
    assert (other / "vietquant").is_dir()  # somebody else's directory is left alone


def test_deferred_imports_are_copied_only_on_request(small: Path, tmp_path: Path) -> None:
    plain = layers_tools.extract("f", tmp_path / "a", root=small, verify=False)
    assert plain["deferred_not_copied"] == ["vietquant.b.m"]
    assert plain["optional_requirements"] == ["yaml"]
    full = layers_tools.extract("f", tmp_path / "b", root=small, deferred=True, verify=False)
    assert (tmp_path / "b" / "vietquant" / "b" / "m.py").exists()
    assert full["deferred_not_copied"] == []
    assert full["verified"] == []


# ----------------------------------------------------------------------------- doctor


@pytest.fixture
def fake_modules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Modules that live in ``vietquant.stats`` (foundation): one fine, one that raises, one that
    needs an optional package, and one that does not exist."""
    import vietquant.stats as stats

    (tmp_path / "zz_fine.py").write_text("X = 1\n", "utf-8")
    (tmp_path / "zz_boom.py").write_text("raise RuntimeError('exploded\\nsecond line')\n", "utf-8")
    (tmp_path / "zz_extra.py").write_text("import sklearn\n", "utf-8")
    monkeypatch.setattr(stats, "__path__", [*stats.__path__, str(tmp_path)])
    names = [f"vietquant.stats.zz_{n}" for n in ("fine", "boom", "extra", "absent")]
    monkeypatch.setattr(layers_tools, "module_names", lambda root=None: names)
    yield names
    for name in names:
        sys.modules.pop(name, None)
        stats.__dict__.pop(name.rpartition(".")[2], None)


@pytest.mark.skipif(importlib.util.find_spec("sklearn") is not None, reason="sklearn is installed")
def test_doctor_reports_each_failing_module_with_its_layer_and_first_line(fake_modules) -> None:
    report = layers_tools.doctor("foundation")
    (entry,) = report["layers"]
    assert report["ok"] is False and entry["status"] == "failed"
    assert entry["modules"] == {"total": 4, "ok": 1, "failed": 2, "skipped": 1}
    failures = {row["name"]: row for row in entry["failures"]}
    boom = failures["vietquant.stats.zz_boom"]
    assert (boom["layer"], boom["kind"]) == ("foundation", "import")
    assert boom["message"] == "RuntimeError: exploded"  # first line only
    assert "ModuleNotFoundError" in failures["vietquant.stats.zz_absent"]["message"]
    (skipped,) = entry["skipped"]
    assert (skipped["module"], skipped["missing"]) == ("vietquant.stats.zz_extra", "sklearn")
    assert skipped["extras"][0] in {"ml"}  # an optional extra provides it: skipped, not failed
    strict = layers_tools.doctor("foundation", strict=True)
    assert strict["failed"] == report["failed"] + 1


class Healthy:
    @staticmethod
    def selftest() -> list[str]:
        return []


class Sick:
    @staticmethod
    def selftest() -> list[str]:
        return ["checksum mismatch", "book out of sync"]


class Crashing:
    @staticmethod
    def selftest() -> list[str]:
        raise ZeroDivisionError("division by zero")


class WrongType:
    @staticmethod
    def selftest() -> Any:
        return "all good"


class Unchecked:
    pass


@pytest.fixture
def plugged():
    names = {
        "zz_healthy": Healthy,
        "zz_sick": Sick,
        "zz_crashing": Crashing,
        "zz_wrong": WrongType,
        "zz_unchecked": Unchecked,
    }
    for name, value in names.items():
        layers.plug("cost_models", name, value)
    yield names
    for name in names:
        layers.unplug("cost_models", name)


def engines_components(report: dict[str, Any]) -> dict[str, Any]:
    (entry,) = [e for e in report["layers"] if e["id"] == "engines"]
    return entry


def test_doctor_calls_selftest_and_reports_what_it_finds(plugged) -> None:
    report = layers_tools.doctor("engines")
    entry = engines_components(report)
    failures = {row["name"]: row for row in entry["failures"] if row["kind"] == "selftest"}
    assert set(failures) == {
        "cost_models:zz_sick",
        "cost_models:zz_crashing",
        "cost_models:zz_wrong",
    }
    assert failures["cost_models:zz_sick"]["message"] == "checksum mismatch; book out of sync"
    assert failures["cost_models:zz_crashing"]["message"] == "ZeroDivisionError: division by zero"
    assert "returned str" in failures["cost_models:zz_wrong"]["message"]
    assert failures["cost_models:zz_sick"]["layer"] == "engines"
    # the four plugged-in cost models plus every built-in component with a selftest
    built_in = 0
    for slot_id in layers.slot_ids("engines"):
        registry = layers.slot(slot_id)
        for name in registry.names():
            try:
                value = registry.get(name)
            except plugins.PluginError:  # reserved names resolve elsewhere
                continue
            built_in += not name.startswith("zz_") and callable(getattr(value, "selftest", None))
    assert entry["components"]["selftests"] == 4 + built_in
    assert entry["components"]["selftest_failed"] == 3
    assert report["ok"] is False
    quiet = engines_components(layers_tools.doctor("engines", selftest=False))
    assert quiet["components"]["selftests"] == 0
    assert not [row for row in quiet["failures"] if row["kind"] == "selftest"]


def test_doctor_reports_an_entry_point_that_does_not_load(monkeypatch) -> None:
    point = EntryPoint("broken_cost", "no_such_module:factory", "vietquant.cost_models")
    monkeypatch.setattr(
        plugins, "entry_points", lambda group: {point.group: [point]}.get(group, [])
    )
    monkeypatch.setattr(plugins.cost_models, "_loaded", {})
    row = next(
        r
        for r in engines_components(layers_tools.doctor("engines"))["failures"]
        if r["name"] == "cost_models:broken_cost"
    )
    assert row["kind"] == "component" and row["target"] == "no_such_module:factory"
    assert "failed to load" in row["message"]


def test_a_switched_off_component_is_off_not_failed(plugged) -> None:
    layers.disable("cost_models", "zz_sick")
    layers.disable("cost_models", "zz_crashing")
    layers.disable("cost_models", "zz_wrong")
    entry = engines_components(layers_tools.doctor("engines"))
    assert entry["components"]["off"] == 3
    assert not [row for row in entry["failures"] if row["kind"] == "selftest"]
    assert entry["status"] == "ok"


def test_layers_above_the_top_layer_are_off_and_not_imported(monkeypatch) -> None:
    monkeypatch.setenv("VIETQUANT_TOP_LAYER", "data")
    monkeypatch.setattr(layers, "_profile", None)
    report = layers_tools.doctor()
    status = {e["id"]: e["status"] for e in report["layers"]}
    assert status["foundation"] == "ok" and status["data"] == "ok"
    assert {status[k] for k in ("models", "engines", "runs", "cards", "agents")} == {"off"}
    off = report["layers"][-1]
    assert off["modules"]["total"] == 0 and off["failures"] == []
    assert report["ok"] is True


def test_an_unknown_layer_is_refused() -> None:
    with pytest.raises(layers.LayerError, match="unknown layer"):
        layers_tools.doctor("basement")


def test_doctor_passes_on_this_tree() -> None:
    report = layers_tools.doctor()
    assert [e["id"] for e in report["layers"]] == [item.id for item in layers.STACK]
    bad = [row for e in report["layers"] for row in e["failures"]]
    assert bad == [] and report["ok"] is True
    for entry in report["layers"]:
        assert entry["modules"]["ok"] + entry["modules"]["skipped"] == entry["modules"]["total"]
        assert entry["modules"]["total"] > 0


# ----------------------------------------------------------------------------- the command


def run_command(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["layers", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_doctor_command_prints_a_line_per_layer(capsys) -> None:
    code, out, _ = run_command(capsys, "doctor", "--layer", "foundation")
    assert code == 0
    assert out.splitlines()[0].startswith("1  foundation  ok")
    assert out.strip().endswith("every selftest passes")


def test_doctor_command_exits_1_and_lists_the_failing_selftest(capsys, plugged) -> None:
    code, out, _ = run_command(capsys, "doctor", "--layer", "engines")
    assert code == 1
    assert "FAIL selftest  cost_models:zz_sick: checksum mismatch; book out of sync" in out
    code, out, _ = run_command(capsys, "doctor", "--layer", "engines", "--json")
    document = json.loads(out)
    assert code == 1 and document["ok"] is False and document["failed"] == 3


def test_doctor_command_rejects_an_unknown_layer(capsys) -> None:
    code, _, err = run_command(capsys, "doctor", "--layer", "basement")
    assert code == 2 and "unknown layer" in err


def test_deps_command(capsys) -> None:
    code, out, _ = run_command(capsys, "deps", "vietquant.stats.arima", "--json")
    document = json.loads(out)
    assert code == 0 and document["module"] == "vietquant.stats.arima"
    assert "vietquant.numerics.linalg" in document["imports"]
    assert document["layers"] == {"foundation": len(document["imports"])}
    # numerics.linalg's opt-in numpy backend is the only third-party import: deferred and
    # provided by an extra, so the module still runs on the standard library alone
    assert [
        (d["import"], d["needed"], d["provided_by_extra"]) for d in document["third_party"]
    ] == [("numpy", "deferred", True)]
    assert "vietquant.tables" in document["deferred_direct"]
    code, out, _ = run_command(capsys, "deps", "stats.arima")
    assert code == 0 and "numpy            deferred" in out and "layers touched: foundation" in out
    code, _, err = run_command(capsys, "deps", "vietquant.nope")
    assert code == 2 and "no module" in err


def test_extract_command(capsys, tmp_path: Path) -> None:
    out_dir = tmp_path / "copy"
    code, out, _ = run_command(
        capsys, "extract", "vietquant.rates.bonds", "--out", str(out_dir), "--json"
    )
    document = json.loads(out)
    assert code == 0 and document["ok"] is True
    assert document["verified"] == [{"module": "vietquant.rates.bonds", "ok": True, "error": None}]
    code, out, err = run_command(capsys, "extract", "vietquant.rates.bonds", "--out", str(out_dir))
    assert code == 2 and "--force" in err
    code, out, _ = run_command(
        capsys, "extract", "vietquant.rates.bonds", "--out", str(out_dir), "--force"
    )
    assert code == 0
    assert "ok   import vietquant.rates.bonds in python -I" in out
