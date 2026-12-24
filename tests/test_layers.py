"""The layer stack: import rules, slots, switching components and layers off, the CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any

import pytest

from vietquant import layers, plugins
from vietquant.cli.main import main
from vietquant.lab import LabConfigError, run_backtest_config

ROOT = Path(__file__).resolve().parents[1]
BACKTEST: dict[str, Any] = {
    "data": {"synthetic": {"symbols": ["AAA"], "periods": 40, "seed": 1}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 10}},
}


@pytest.fixture(autouse=True)
def clean_switches(monkeypatch: pytest.MonkeyPatch):
    """No profile from the environment and no switch left over from another test."""
    for name in ("VIETQUANT_PROFILE", "VIETQUANT_DISABLE", "VIETQUANT_TOP_LAYER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(layers, "_profile", None)
    monkeypatch.setattr(layers, "_session", {})


def run_python(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        check=False,
    )


# ----------------------------------------------------------------------------- the stack


def test_every_package_has_a_layer_and_no_import_points_upward() -> None:
    assert layers.check_imports() == []


def test_stack_is_ordered_and_each_package_has_one_layer() -> None:
    assert [item.order for item in layers.STACK] == list(range(1, len(layers.STACK) + 1))
    packages = [name for item in layers.STACK for name in item.packages]
    assert len(packages) == len(set(packages))
    for item in layers.STACK:
        for module in item.modules:  # a bridge module sits above its package
            assert layers.layer_of(module.split(".")[0]).order < item.order


def test_every_public_package_of_the_stack_is_a_lazy_attribute() -> None:
    import vietquant

    public = {name for item in layers.STACK for name in item.packages if not name.startswith("_")}
    assert vietquant._SUBPACKAGES == public
    assert vietquant.macro.__name__ == "vietquant.macro"


def test_layer_of_resolves_packages_bridges_and_the_root() -> None:
    assert layers.layer_of("vietquant.stats.evt").id == "foundation"
    assert layers.layer_of("ml.models").id == "models"
    assert layers.layer_of("vietquant.ml.strategy").id == "engines"  # a bridge module
    assert layers.layer_of("vietquant").id == "foundation"
    with pytest.raises(layers.LayerError, match="not assigned"):
        layers.layer_of("vietquant.nonexistent")
    with pytest.raises(layers.LayerError, match="unknown layer"):
        layers.layer("basement")


def test_check_reports_upward_and_unlisted_deferred_imports(tmp_path: Path) -> None:
    (tmp_path / "stats").mkdir()
    (tmp_path / "stats" / "__init__.py").write_text("")
    (tmp_path / "stats" / "bad.py").write_text(
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "from vietquant.backtest.engine import run\n"  # module level, upward
        "if TYPE_CHECKING:\n"
        "    from vietquant.lab import x\n"  # typing only: ignored
        "def later():\n"
        "    from vietquant.viz import y\n"  # deferred, not listed
        "    from importlib import import_module\n"
        "    return import_module('vietquant.mcp.tools')\n"  # literal dynamic import
    )
    (tmp_path / "backtest").mkdir()
    (tmp_path / "backtest" / "__init__.py").write_text("from vietquant.stats import acf\n")
    (tmp_path / "mystery.py").write_text("")
    assert layers.check_imports(tmp_path) == ["mystery is not assigned to a layer"]
    (tmp_path / "mystery.py").unlink()
    problems = [p for p in layers.check_imports(tmp_path) if "no longer exists" not in p]
    assert len(problems) == 3
    assert "stats/bad.py:3: stats.bad (foundation) imports backtest.engine (engines)" in problems[0]
    assert problems[1:] == [
        "stats.bad (foundation) reaches mcp (cards) inside a function; list it in layers.DEFERRED",
        "stats.bad (foundation) reaches viz (runs) inside a function; list it in layers.DEFERRED",
    ]


def test_check_sees_relative_imports_dunder_import_and_negated_type_checking(
    tmp_path: Path,
) -> None:
    (tmp_path / "stats").mkdir()
    (tmp_path / "stats" / "__init__.py").write_text("")
    (tmp_path / "stats" / "sneaky.py").write_text(
        "import typing\n"
        "from ..backtest.engine import run\n"  # relative, module level, upward
        "if not typing.TYPE_CHECKING:\n"
        "    from vietquant.lab import runner\n"  # runs on import: upward
        "else:\n"
        "    from vietquant.viz import charts\n"  # typing only: ignored
        "if typing.TYPE_CHECKING:\n"
        "    from vietquant.lake import store\n"  # typing only: ignored
        "def later():\n"
        "    return __import__('vietquant.mcp.tools')\n"  # deferred, not listed
    )
    (tmp_path / "backtest").mkdir()
    (tmp_path / "backtest" / "__init__.py").write_text("from . import engine\n")  # same layer
    (tmp_path / "backtest" / "engine.py").write_text("from .. import stats\n")  # downward
    problems = [p for p in layers.check_imports(tmp_path) if "no longer exists" not in p]
    assert problems == [
        "stats/sneaky.py:2: stats.sneaky (foundation) imports backtest.engine (engines) at "
        "module level",
        "stats/sneaky.py:4: stats.sneaky (foundation) imports lab (runs) at module level",
        "stats.sneaky (foundation) reaches mcp (cards) inside a function; list it in "
        "layers.DEFERRED",
    ]


@pytest.mark.parametrize("top", [item.id for item in layers.STACK])
def test_each_layer_imports_with_every_higher_layer_switched_off(top: str) -> None:
    result = run_python(
        """
        import importlib, pkgutil, sys
        import vietquant
        from vietquant import layers

        top = layers.layer(sys.argv[1] if len(sys.argv) > 1 else layers.profile().top_layer)
        broken = []
        for info in pkgutil.walk_packages(vietquant.__path__, "vietquant."):
            name = info.name
            if name.endswith("__main__") or layers.layer_of(name).order > top.order:
                continue
            try:
                importlib.import_module(name)
            except layers.LayerOffError as exc:
                broken.append(f"{name}: {exc}")
            except ImportError:
                pass  # an optional dependency that is not installed
        print("\\n".join(broken))
        """,
        VIETQUANT_TOP_LAYER=top,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip() == ""


def test_top_layer_blocks_higher_layers_and_lazy_public_names() -> None:
    result = run_python(
        """
        import vietquant
        from vietquant import layers
        import vietquant.portfolio, vietquant.stats
        assert layers.is_off("engines") and not layers.is_off("models")
        for attempt in ("import vietquant.backtest", "vietquant.run_backtest_config"):
            try:
                exec(attempt)
            except layers.LayerOffError as exc:
                print(exc)
        """,
        VIETQUANT_TOP_LAYER="models",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    lines = result.stdout.splitlines()
    assert lines[0].startswith("cannot import vietquant.backtest: layer 'engines' is switched off")
    assert "layer 'runs' is switched off (top layer is 'models')" in lines[1]


# ----------------------------------------------------------------------------- slots


def test_every_slot_loads_its_registry_with_metadata() -> None:
    assert set(layers.slot_groups()) == {f"vietquant.{slot_id}" for slot_id in layers.SLOTS}
    for slot_id, (layer_id, _) in layers.SLOTS.items():
        registry = layers.slot(slot_id)
        assert isinstance(registry, plugins.Registry) and registry.slot == slot_id
        assert registry.group == f"vietquant.{slot_id}"
        assert registry.expected and registry.usage, slot_id
        assert layers.slot_layer(slot_id).id == layer_id
        rows = [info.as_dict() for info in registry.describe()]
        assert all(row["status"] == "ok" and row["enabled"] for row in rows), slot_id
        assert {row["name"] for row in rows} == registry.known() == set(registry.names())
    assert set(plugins.REGISTRIES) <= {layers.slot(s) for s in layers.SLOTS}
    with pytest.raises(layers.LayerError, match="unknown slot"):
        layers.slot("nope")


def test_listing_every_component_imports_no_optional_dependency() -> None:
    result = run_python(
        """
        import sys
        from vietquant import layers
        document = layers.describe()
        heavy = ("numpy", "pandas", "sklearn", "torch", "lightgbm", "gymnasium")
        print([name for name in heavy if name in sys.modules])
        print(sum(len(s["components"]) for item in document["layers"] for s in item["slots"]))
        """
    )
    assert result.returncode == 0, result.stderr[-2000:]
    loaded, count = result.stdout.splitlines()
    assert loaded == "[]" and int(count) > 300


def test_a_switched_off_builtin_is_refused_everywhere_and_comes_back() -> None:
    assert run_backtest_config(BACKTEST).summary
    layers.disable("strategies", "sma_crossover")
    assert "sma_crossover" not in plugins.strategies
    assert "sma_crossover" not in plugins.strategies.names()
    assert "sma_crossover" in plugins.strategies.known()
    with pytest.raises(plugins.PluginError, match="strategy 'sma_crossover' is switched off"):
        plugins.strategies.get("sma_crossover")
    with pytest.raises(LabConfigError, match="strategy.name must be one of") as refused:
        run_backtest_config(BACKTEST)
    assert "sma_crossover" not in str(refused.value)
    row = next(r for r in plugins.strategies.describe() if r.name == "sma_crossover")
    assert row.enabled is False and row.error is None
    layers.enable("strategies", "sma_crossover")
    assert run_backtest_config(BACKTEST).summary
    with pytest.raises(layers.LayerError, match="no component 'nope'"):
        layers.disable("strategies", "nope")


def test_a_reserved_builtin_implemented_by_the_lab_can_be_switched_off() -> None:
    config = {**BACKTEST, "slippage": {"model": "fixed_bps", "bps": 5}}
    assert run_backtest_config(config).summary
    layers.disable("slippage_models", "fixed_bps")
    with pytest.raises(LabConfigError, match="slippage.model: slippage model 'fixed_bps' is"):
        run_backtest_config(config)


def test_plug_and_unplug_go_through_the_slot() -> None:
    from vietquant.backtest.strategy import STRATEGIES

    cls = type("Extra", (STRATEGIES["buy_and_hold"],), {})
    try:
        assert layers.plug("strategies", "extra_hold", cls) is cls
        assert plugins.strategies.get("extra_hold") is cls
        layers.disable("strategies", "extra_hold")  # an in-process plug-in can be switched off
        assert "extra_hold" not in plugins.strategies
    finally:
        layers.unplug("strategies", "extra_hold")
    assert "extra_hold" not in plugins.strategies.known()


def test_a_switched_off_entry_point_is_listed_but_never_loaded(monkeypatch) -> None:
    point = EntryPoint("broken_feed", "no_such_module:load", "vietquant.data_sources")
    found = {point.group: [point]}
    monkeypatch.setattr(plugins, "entry_points", lambda group: found.get(group, []))
    monkeypatch.setattr(plugins.data_sources, "_loaded", {})
    row = next(r for r in plugins.data_sources.describe() if r.name == "broken_feed")
    assert row.error is not None and "failed to load" in row.error
    layers.disable("data_sources", "broken_feed")
    row = next(r for r in plugins.data_sources.describe() if r.name == "broken_feed")
    assert row.error is None and row.enabled is False


def test_lazy_builtins_load_on_first_use_only() -> None:
    registry: plugins.Registry[Any] = plugins.Registry(
        "probe",
        "vietquant.test_probe",
        callable,
        "a callable",
        lambda: {"dumps": plugins.lazy("json:dumps"), "missing": plugins.lazy("no_such_mod:x")},
    )
    rows = {info.name: info for info in registry.describe()}  # nothing is imported here
    assert rows["missing"].target == "no_such_mod:x" and rows["missing"].error is None
    assert registry.get("dumps") is json.dumps
    with pytest.raises(ModuleNotFoundError):
        registry.get("missing")
    with pytest.raises(plugins.PluginError, match="module:attribute"):
        plugins.lazy("json.dumps")


# ----------------------------------------------------------------------------- profiles


def test_profile_from_the_environment_and_a_file(tmp_path: Path, monkeypatch) -> None:
    path = layers.save_profile(
        tmp_path / "p.json", layers.Profile("runs", {"strategies": frozenset({"tsmom"})})
    )
    monkeypatch.setenv("VIETQUANT_PROFILE", str(path))
    monkeypatch.setenv("VIETQUANT_DISABLE", "strategies:carry, slippage_models:transient")
    monkeypatch.setenv("VIETQUANT_TOP_LAYER", "engines")
    active = layers.reload_profile()
    assert active.top_layer == "engines"  # the lower of the two
    assert active.disabled == {
        "slippage_models": frozenset({"transient"}),
        "strategies": frozenset({"carry", "tsmom"}),
    }
    assert layers.is_disabled("strategies", "tsmom") and "tsmom" not in plugins.strategies
    layers.enable("strategies", "tsmom")  # a switch in the process wins over the profile
    assert "tsmom" in plugins.strategies
    assert layers.load_profile(path).as_dict() == json.loads(path.read_text())


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ('{"schema": "other/1"}', "schema must be"),
        ('{"schema": "vietquant.layers.profile/1", "top_layer": "basement"}', "unknown layer"),
        ('{"schema": "vietquant.layers.profile/1", "disabled": ["x"]}', "disabled must be"),
        ('{"schema": "vietquant.layers.profile/1", "disabled": {"s": "x"}}', "list of names"),
        ('{"schema": "vietquant.layers.profile/1", "extra": 1}', "unknown fields"),
        ("{", "not valid JSON"),
    ],
)
def test_invalid_profiles_are_refused(tmp_path: Path, document: str, message: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(document)
    with pytest.raises(layers.LayerError, match=message):
        layers.load_profile(path)


def test_profile_names_that_match_nothing_are_reported() -> None:
    names = layers.parse_components("strategies:nope;ghost:x,strategies:carry")
    value = layers.Profile(None, names)
    assert value.unknown() == ["ghost:x", "strategies:nope"]
    with pytest.raises(layers.LayerError, match="expected slot:name"):
        layers.parse_components("strategies")


# ----------------------------------------------------------------------------- the CLI


def test_cli_lists_shows_and_checks(capsys) -> None:
    assert main(["layers", "list", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert [item["id"] for item in document["layers"]] == [item.id for item in layers.STACK]
    listed = {s["id"] for item in document["layers"] for s in item["slots"]}
    assert listed == set(layers.SLOTS)

    assert main(["layers"]) == 0
    assert "slot strategies" in capsys.readouterr().out
    assert main(["layers", "show", "engines"]) == 0
    assert "bridge modules: data.stream_journal" in capsys.readouterr().out
    assert main(["layers", "show", "strategies", "--json"]) == 0
    slot = json.loads(capsys.readouterr().out)
    assert slot["group"] == "vietquant.strategies" and slot["layer"] == "engines"
    assert any(row["name"] == "sma_crossover" for row in slot["components"])
    assert main(["layers", "check"]) == 0
    assert capsys.readouterr().out.startswith("ok: no module imports a higher layer")
    assert main(["layers", "show", "basement"]) == 2
    assert "unknown layer 'basement'" in capsys.readouterr().err


def test_cli_edits_a_profile_file(tmp_path: Path, capsys, monkeypatch) -> None:
    path = tmp_path / "desk.json"
    args = ["--profile", str(path)]
    assert main(["layers", "disable", "strategies:tsmom", "strategies:carry", *args]) == 0
    assert main(["layers", "enable", "strategies:carry", *args]) == 0
    assert main(["layers", "top", "engines", *args]) == 0
    assert json.loads(path.read_text()) == {
        "schema": "vietquant.layers.profile/1",
        "top_layer": "engines",
        "disabled": {"strategies": ["tsmom"]},
    }
    assert main(["layers", "top", "all", *args]) == 0
    assert json.loads(path.read_text())["top_layer"] is None
    assert main(["layers", "disable", "strategies:nope", *args]) == 2
    assert "no component 'nope'" in capsys.readouterr().err

    monkeypatch.setenv("VIETQUANT_PROFILE", str(path))
    layers.reload_profile()
    assert main(["layers", "profile"]) == 0
    assert "switched off in strategies: tsmom" in capsys.readouterr().out
    assert main(["layers", "show", "strategies"]) == 0
    assert any(
        line.split()[:2] == ["tsmom", "off"] for line in capsys.readouterr().out.splitlines()
    )


@pytest.mark.parametrize("top", ["foundation", "cards"])
def test_command_line_is_reduced_to_layers_when_its_layer_is_off(top: str) -> None:
    code = "import sys; from vietquant.cli import main; raise SystemExit(main({!r}))"
    shown = run_python(code.format(["layers", "profile"]), VIETQUANT_TOP_LAYER=top)
    assert shown.returncode == 0, shown.stderr[-2000:]
    assert f"top layer: {top}" in shown.stdout
    refused = run_python(code.format(["plugins"]), VIETQUANT_TOP_LAYER=top)
    assert refused.returncode == 2
    assert "only 'vietquant layers' runs" in refused.stderr
    assert "Traceback" not in refused.stderr


# ----------------------------------------------------------------------------- the docs


def _between(text: str, name: str) -> str:
    start = text.index(f"<!-- {name}:start -->\n") + len(f"<!-- {name}:start -->\n")
    return text[start : text.index(f"<!-- {name}:end -->")]


def test_docs_tables_match_the_manifest() -> None:
    page = (ROOT / "docs" / "layers.md").read_text(encoding="utf-8")
    assert _between(page, "stack") == layers.stack_markdown()
    assert _between(page, "slots") == layers.slots_markdown()
    architecture = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    assert _between(architecture, "stack") == layers.stack_markdown()
