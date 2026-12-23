"""The split into ``vietquant`` (the quant core) and ``vietquant-agents``.

A core-only install is simulated by setting every agents module to ``None`` in ``sys.modules``
(the import system then raises ``ModuleNotFoundError`` for it, as it does for a package that is
not installed) and by dropping the lazy attributes ``vietquant`` cached.
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import sys
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import vietquant
from vietquant import distribution
from vietquant.cli import parser as cli_parser
from vietquant.cli.main import main
from vietquant.distribution import (
    AGENTS_CLI_MODULES,
    AGENTS_EXTRAS,
    AGENTS_PACKAGES,
    AgentsNotInstalled,
    extra_install_command,
    install_command,
    is_agents_module,
    needs_agents,
)

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src" / "vietquant"
AGENTS_COMMANDS = sorted(
    name for name, entry in cli_parser._COMMANDS.items() if entry.module in AGENTS_CLI_MODULES
)


@pytest.fixture
def core_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hide the agents distribution: its modules cannot be imported and ``find_spec`` misses."""
    names = {f"vietquant.{n}" for n in AGENTS_PACKAGES}
    names |= {f"vietquant.cli.{n}" for n in AGENTS_CLI_MODULES}
    names |= {m for m in sys.modules if is_agents_module(m)}
    for name in names:
        monkeypatch.setitem(sys.modules, name, None)
    for package in AGENTS_PACKAGES:
        if package in vars(vietquant):
            monkeypatch.delitem(vars(vietquant), package)


def _one_hint_line(capsys: pytest.CaptureFixture[str]) -> str:
    captured = capsys.readouterr()
    lines = captured.err.strip().splitlines()
    assert captured.out == "" and len(lines) == 1, captured
    assert lines[0].startswith("vietquant: error: ")
    assert "vietquant-agents" in lines[0] and "pip install" in lines[0]
    return lines[0]


# --- the lists that name the split -------------------------------------------------------------


def _hook() -> dict:
    project = tomllib.loads(
        (REPO / "packages/vietquant-agents/pyproject.toml").read_text(encoding="utf-8")
    )
    return project["tool"]["hatch"]["build"]["hooks"]["custom"]


def _excluded(target: str) -> tuple[set[str], set[str]]:
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    rules = config["tool"]["hatch"]["build"]["targets"][target]["exclude"]
    moved = {r.removeprefix("/src/vietquant/") for r in rules if r.startswith("/src/vietquant/")}
    cli = {m.removeprefix("cli/").removesuffix(".py") for m in moved if m.startswith("cli/")}
    return {m.removesuffix(".py") for m in moved if not m.startswith("cli/")}, cli


def test_the_split_is_written_the_same_way_in_code_and_in_both_pyproject_files() -> None:
    assert list(AGENTS_PACKAGES) == sorted(AGENTS_PACKAGES)
    assert list(AGENTS_CLI_MODULES) == sorted(AGENTS_CLI_MODULES)
    hook = _hook()
    assert sorted(hook["packages"]) == list(AGENTS_PACKAGES)
    assert sorted(hook["cli-modules"]) == list(AGENTS_CLI_MODULES)
    for target in ("wheel", "sdist"):
        packages, cli = _excluded(target)
        assert sorted(packages) == list(AGENTS_PACKAGES), target
        assert sorted(cli) == list(AGENTS_CLI_MODULES), target
    for name in AGENTS_PACKAGES:
        assert (SRC / name).is_dir() or (SRC / f"{name}.py").is_file(), name
    for name in AGENTS_CLI_MODULES:
        assert (SRC / "cli" / f"{name}.py").is_file(), name


def test_every_package_and_cli_module_belongs_to_exactly_one_distribution() -> None:
    core = {
        p.name.removesuffix(".py")
        for p in SRC.iterdir()
        if p.name != "__pycache__" and (p.suffix == ".py" or (p / "__init__.py").exists())
    } - set(AGENTS_PACKAGES)
    assert {"core", "lab", "bot", "app", "server", "cli", "layers", "distribution"} <= core
    assert not core & set(AGENTS_PACKAGES)
    commands = {e.module for e in cli_parser._COMMANDS.values()} | {
        e.module for e in cli_parser._EXTENSIONS.values()
    }
    assert set(AGENTS_CLI_MODULES) <= commands
    assert "live" not in AGENTS_CLI_MODULES  # `feed record|tail` stay in the core


def _guarded_agents_imports() -> Iterator[tuple[str, int, bool]]:
    """Every import of an agents module outside the agents distribution, with whether it sits in
    a function, inside ``with needs_agents(...)`` (or ``if TYPE_CHECKING``)."""
    for path in sorted(SRC.rglob("*.py")):
        module = "vietquant." + ".".join(path.relative_to(SRC).with_suffix("").parts)
        if is_agents_module(module):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))

        def walk(node: ast.AST, in_function: bool, guarded: bool, path: Path = path):
            for child in ast.iter_child_nodes(node):
                inner_function = in_function or isinstance(
                    child, ast.FunctionDef | ast.AsyncFunctionDef
                )
                inner_guard = guarded
                if isinstance(child, ast.With) and any(
                    isinstance(item.context_expr, ast.Call)
                    and getattr(item.context_expr.func, "id", "")
                    in {"needs_agents", "_agents_feature"}
                    for item in child.items
                ):
                    inner_guard = True
                if isinstance(child, ast.If) and "TYPE_CHECKING" in ast.unparse(child.test):
                    continue
                for name in _imported(child):
                    if is_agents_module(name):
                        yield (
                            path.relative_to(REPO).as_posix(),
                            child.lineno,
                            in_function and guarded,
                        )
                yield from walk(child, inner_function, inner_guard)

        yield from walk(tree, False, False)


def _imported(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if isinstance(node, ast.ImportFrom) and node.module and not node.level:
        names = [node.module]
        if node.module == "vietquant":
            names += [f"vietquant.{a.name}" for a in node.names]
        return names
    return []


def test_core_code_reaches_an_agents_module_only_inside_a_guarded_function() -> None:
    """A new import of the agents stack from the core must say what it needs (``needs_agents``);
    ``cli/main.py`` dispatches to command modules that the parser has already checked."""
    sites = [
        (path, line, ok)
        for path, line, ok in _guarded_agents_imports()
        if path != "src/vietquant/cli/main.py"
    ]
    assert sites, "the scan found none of the known sites"
    unguarded = [f"{path}:{line}" for path, line, ok in sites if not ok]
    assert not unguarded, f"imports of vietquant-agents modules without needs_agents: {unguarded}"
    assert {Path(p).name for p, _, _ in sites} >= {
        "endpoints.py",
        "fund.py",
        "lab.py",
        "hft_study.py",
        "runs.py",
    }


# --- the helper --------------------------------------------------------------------------------


def test_needs_agents_names_the_feature_the_distribution_and_the_command() -> None:
    with pytest.raises(AgentsNotInstalled) as raised, needs_agents("the card endpoint"):
        raise ModuleNotFoundError("No module named 'vietquant.card'", name="vietquant.card")
    message = str(raised.value)
    assert message.startswith("the card endpoint needs vietquant-agents, which is not installed")
    assert 'install it with: pip install "vietquant @ git+' in message
    assert message.endswith('#subdirectory=packages/vietquant-agents"')
    assert isinstance(raised.value, ModuleNotFoundError) and raised.value.name == "vietquant.card"


def test_needs_agents_leaves_other_import_errors_alone() -> None:
    with pytest.raises(ModuleNotFoundError) as raised, needs_agents("x"):
        raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
    assert not isinstance(raised.value, AgentsNotInstalled)
    with pytest.raises(ModuleNotFoundError) as other, needs_agents("x"):
        raise ModuleNotFoundError("No module named 'vietquant.lab.x'", name="vietquant.lab.x")
    assert not isinstance(other.value, AgentsNotInstalled)
    with pytest.raises(ValueError), needs_agents("x"):
        raise ValueError("unrelated")


def test_is_installed_follows_what_the_interpreter_can_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert distribution.is_installed("vietquant.card") and distribution.is_installed("vietquant")
    assert not distribution.is_installed("vietquant.no_such_package")
    monkeypatch.setitem(sys.modules, "vietquant.card", None)
    assert not distribution.is_installed("vietquant.card")


# --- the command line ----------------------------------------------------------------------------


def test_help_lists_every_command_and_marks_the_ones_that_need_the_agents_distribution(
    core_only: None,
) -> None:
    text = cli_parser.build_parser([]).format_help()
    rows: dict[str, str] = {}
    current = ""
    for line in text.splitlines():
        if line.startswith("    ") and not line.startswith("     "):
            current = line.split()[0]
            rows[current] = line
        elif current and line.strip():
            rows[current] += " " + line.strip()
        else:
            current = ""
    assert set(cli_parser._COMMANDS) <= set(rows)
    for name in AGENTS_COMMANDS:
        assert rows[name].endswith("[needs vietquant-agents]"), name
    for name in set(cli_parser._COMMANDS) - set(AGENTS_COMMANDS):
        assert "vietquant-agents" not in rows[name], name


def test_the_help_of_a_full_install_marks_nothing() -> None:
    assert "needs vietquant-agents" not in cli_parser.build_parser([]).format_help()


@pytest.mark.parametrize("command", AGENTS_COMMANDS)
def test_a_command_of_the_agents_distribution_prints_one_line_and_exits_2(
    command: str, core_only: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([command, "--help"]) == 2
    line = _one_hint_line(capsys)
    assert f"'{command}' command" in line


# --- the install command of the hint -----------------------------------------------------------

_MAIN = "git+https://github.com/0xharryriddle/VietQuant.git@main"


@pytest.fixture
def installed_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[dict | None], None]:
    """Put a ``vietquant`` install record first on ``sys.path``, with this ``direct_url.json``
    (PEP 610) or, for ``None``, without one."""

    def install(direct_url: dict | None) -> None:
        record = tmp_path / f"vietquant-{vietquant.__version__}.dist-info"
        record.mkdir()
        (record / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: vietquant\nVersion: {vietquant.__version__}\n",
            encoding="utf-8",
        )
        if direct_url is not None:
            (record / "direct_url.json").write_text(json.dumps(direct_url), encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))

    return install


def test_the_hint_installs_both_distributions_at_the_commit_the_core_came_from(
    core_only: None,
    installed_core: Callable[[dict | None], None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    commit = "0123456789abcdef0123456789abcdef01234567"
    installed_core(
        {
            "url": "https://github.com/0xharryriddle/VietQuant.git",
            "vcs_info": {"vcs": "git", "requested_revision": "main", "commit_id": commit},
        }
    )
    assert main(["studio", "--help"]) == 2
    source = f"git+https://github.com/0xharryriddle/VietQuant.git@{commit}"
    assert _one_hint_line(capsys).endswith(
        f'install it with: pip install "vietquant @ {source}" '
        f'"vietquant-agents @ {source}#subdirectory=packages/vietquant-agents"'
    )


@pytest.mark.parametrize(
    "direct_url",
    [
        None,
        {"url": "file:///tmp/dist/vietquant-0.4.0-py3-none-any.whl", "archive_info": {}},
        {"url": "file:///srv/VietQuant", "dir_info": {"editable": True}},
        {"url": "file:///private/repo", "vcs_info": {"vcs": "git", "commit_id": "a" * 40}},
        {
            "url": "https://github.com/0xharryriddle/VietQuant.git",
            "vcs_info": {"vcs": "git", "commit_id": "not-a-commit"},
        },
    ],
    ids=["no-record", "wheel-file", "editable-checkout", "private-url", "invalid-ref"],
)
def test_without_a_git_commit_the_hint_installs_both_from_main_not_from_the_release_tag(
    direct_url: dict | None,
    core_only: None,
    installed_core: Callable[[dict | None], None],
    capsys: pytest.CaptureFixture[str],
) -> None:
    installed_core(direct_url)
    assert main(["studio", "--help"]) == 2
    line = _one_hint_line(capsys)
    assert line.endswith(
        f'install it with: pip install "vietquant @ {_MAIN}" '
        f'"vietquant-agents @ {_MAIN}#subdirectory=packages/vietquant-agents"'
    )
    assert f"@v{vietquant.__version__}" not in line


def test_the_extras_of_the_agents_distribution_are_the_ones_its_pyproject_declares() -> None:
    agents = tomllib.loads(
        (REPO / "packages/vietquant-agents/pyproject.toml").read_text(encoding="utf-8")
    )["project"]["optional-dependencies"]
    core = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    assert set(AGENTS_EXTRAS) == set(agents) - {"all"}
    assert not set(AGENTS_EXTRAS) & set(core)


def test_an_extra_hint_installs_from_the_same_ref_as_the_agents_hint(
    installed_core: Callable[[dict | None], None],
) -> None:
    commit = "0123456789abcdef0123456789abcdef01234567"
    url = "https://github.com/0xharryriddle/VietQuant.git"
    installed_core({"url": url, "vcs_info": {"vcs": "git", "commit_id": commit}})
    source = f"git+{url}@{commit}"
    assert extra_install_command("data") == f'pip install "vietquant[data] @ {source}"'
    assert extra_install_command("studio") == (
        f'pip install "vietquant @ {source}" '
        f'"vietquant-agents[studio] @ {source}#subdirectory=packages/vietquant-agents"'
    )
    assert install_command() == (
        f'pip install "vietquant @ {source}" '
        f'"vietquant-agents @ {source}#subdirectory=packages/vietquant-agents"'
    )


def test_the_signal_feed_commands_need_the_agents_distribution_but_the_recorder_does_not(
    core_only: None, capsys: pytest.CaptureFixture[str]
) -> None:
    for sub in cli_parser.FEED_SIGNAL_COMMANDS:
        assert main(["feed", sub, "feed.jsonl"]) == 2, sub
        assert f"'vietquant feed {sub}'" in _one_hint_line(capsys)
    feed = next(
        a
        for a in cli_parser.build_parser(["feed"])._actions
        if isinstance(a, argparse._SubParsersAction)
    ).choices["feed"]
    sub = next(a for a in feed._actions if isinstance(a, argparse._SubParsersAction))
    assert {"record", "tail", *cli_parser.FEED_SIGNAL_COMMANDS} <= set(sub.choices)
    args = cli_parser.build_parser(["feed", "tail", "x"]).parse_args(
        ["feed", "tail", "binance", "--symbols", "BTCUSDT"]
    )
    assert args.feed_command == "tail"


def test_a_core_command_runs_without_the_agents_distribution(
    core_only: None, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["doctor", "--json"]) == 0
    assert '"package"' in capsys.readouterr().out


# --- core features that reach an agents module ------------------------------------------------


def test_lab_card_option_without_the_agents_distribution_exits_2_with_the_hint(
    core_only: None, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config = REPO / "examples" / "lab" / "backtest_trend.json"
    card = tmp_path / "card.html"
    assert main(["lab", "backtest", str(config), "--card", str(card)]) == 2
    assert _one_hint_line(capsys).startswith("vietquant: error: --card needs vietquant-agents")
    assert not card.exists()


def test_fund_runs_without_a_card_and_asks_for_the_distribution_when_a_card_is_wanted(
    core_only: None, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert main(["fund", "demo", "--card", str(tmp_path / "card.json")]) == 2
    assert "--card needs vietquant-agents" in _one_hint_line(capsys)
    assert not (tmp_path / "card.json").exists()


def test_hft_study_needs_the_distribution_only_for_its_card(
    core_only: None, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    study = ["hft", "study", "--synthetic", "null", "--seed", "1", "--duration-s", "300"]
    study += ["--horizons", "100ms,1s", "--signal", "queue_imbalance,ofi"]
    assert main([*study, "--card", str(tmp_path / "card.json")]) == 2
    assert "--card and --json" in _one_hint_line(capsys)
    assert main(study) == 0
    assert "verdict:" in capsys.readouterr().out


def test_the_app_answers_501_with_the_hint_for_the_ask_card_and_recipe_endpoints(
    core_only: None,
) -> None:
    from vietquant.app import endpoints
    from vietquant.app.errors import ApiError

    for call in (
        lambda: endpoints.ask_plan({"question": "is there a January effect?"}),
        lambda: endpoints.ask_run(None, {"question": "is there a January effect?"}),
        lambda: endpoints.recipe_list({}),
    ):
        with pytest.raises(ApiError) as raised:
            call()
        assert raised.value.status == 501 and raised.value.code == "unavailable"
        assert "needs vietquant-agents" in raised.value.message


def test_the_card_endpoint_names_the_card_when_only_it_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import vietquant.ask  # noqa: F401  (loaded, so only the card is missing)
    from vietquant.app import endpoints
    from vietquant.app.errors import ApiError

    monkeypatch.setitem(sys.modules, "vietquant.card", None)
    monkeypatch.setitem(sys.modules, "vietquant.card.render", None)
    with pytest.raises(ApiError) as raised:
        endpoints.ask_run(None, {"question": "is there a January effect?"})
    assert raised.value.status == 501 and "the card endpoint needs" in raised.value.message


def test_the_trapbench_mcp_trap_names_the_distribution(core_only: None) -> None:
    from vietquant.trapbench import runs, worlds

    with pytest.raises(AgentsNotInstalled, match="MCP server.*vietquant-agents"):
        runs.agent_search(worlds.agent_world())


# --- the package itself --------------------------------------------------------------------------


def test_a_missing_subpackage_through_the_package_gives_the_same_message(
    core_only: None,
) -> None:
    for name in ("card", "studio", "mcp", "evals"):
        with pytest.raises(AgentsNotInstalled, match=f"vietquant.{name} needs vietquant-agents"):
            getattr(vietquant, name)
        with pytest.raises(AgentsNotInstalled, match="pip install"):
            exec(f"from vietquant import {name}")
    assert vietquant.core is not None  # the core is untouched
    listed = dir(vietquant)
    assert not {"card", "studio", "mcp"} & set(listed) and "core" in listed
    with pytest.raises(AttributeError):
        vietquant.no_such_name  # noqa: B018


def test_slots_of_the_agents_packages_are_listed_as_not_installed(core_only: None) -> None:
    from vietquant import layers

    with pytest.raises(AgentsNotInstalled, match="slot 'recipes' needs vietquant-agents"):
        layers.slot("recipes")
    assert not layers.slot_installed("benchmarks") and layers.slot_installed("strategies")
    described = layers.describe(components=True)
    slots = {s["id"]: s for item in described["layers"] for s in item["slots"]}
    for slot in ("recipes", "products", "mcp_toolsets", "benchmarks", "scorers", "task_generators"):
        assert slots[slot]["installed"] is False and "components" not in slots[slot], slot
    assert slots["strategies"]["components"] and "installed" not in slots["strategies"]


def test_the_import_rules_still_hold_in_a_tree_without_the_agents_modules(tmp_path: Path) -> None:
    """A deferred import listed for a module of the other distribution is not reported stale."""
    from vietquant import layers

    def skip(directory: str, names: list[str]) -> list[str]:
        here = Path(directory)
        moved = {"cli": AGENTS_CLI_MODULES}.get(here.name, ()) if here.parent == SRC else ()
        if here == SRC:
            moved = AGENTS_PACKAGES
        return [n for n in names if n == "__pycache__" or n.removesuffix(".py") in moved]

    base = tmp_path / "vietquant"
    shutil.copytree(SRC, base, ignore=skip)
    assert not (base / "card").exists() and not (base / "cli" / "studio.py").exists()
    assert (base / "cli" / "lab.py").exists() and (base / "lab" / "run.py").exists()
    assert layers.check_imports(base) == []


def test_the_agents_project_carries_the_licence_files_of_the_repository() -> None:
    for name in ("LICENSE", "NOTICE"):
        assert (REPO / "packages/vietquant-agents" / name).read_bytes() == (
            REPO / name
        ).read_bytes()
