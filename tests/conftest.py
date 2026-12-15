"""Session hooks for the test suite."""

from __future__ import annotations

import ast
import os
import random
import re
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from vietquant.distribution import (
    AGENTS_CLI_MODULES,
    AGENTS_DISTRIBUTION,
    AGENTS_PACKAGES,
    install_command,
    is_agents_module,
    is_installed,
)

# Files whose tests take a minute (a nested verification run).  They start first, so that under
# pytest-xdist they overlap with the rest instead of ending the run alone.
_SLOW_FIRST = ("test_verify_execution_guard.py",)
# Files whose tests are independent of each other and take a while each: under
# ``--dist loadfile`` each of their tests may go to a different worker.
_SPLIT = ("test_verify_execution_guard.py",)

# Tests that take more than about 5 s on a developer machine, selected with ``-m slow`` and
# deselected with ``-m "not slow"``.  Kept here, not on the tests, so one list shows the tier.
# Entries are ``file::test`` (parametrisations included) or a ``file::prefix*`` pattern.
_SLOW_FILES = frozenset({"test_verify_execution_guard.py"})
_SLOW_TESTS = frozenset(
    {
        "test_audit_attack_network.py::test_l2_connection_cap_refuses_excess_connections",
        "test_diag_cli.py::test_diag_is_a_top_level_command",
        "test_diag_cli.py::test_run_returns_the_exit_code_of_the_command",
        "test_expr_mining.py::test_dsr_rejects_best_of_noise",
        "test_expr_mining.py::test_mutator_proposes_valid_new_variants_of_the_best",
        "test_expr_mining.py::test_planted_factor_recovered_in_top3",
        "test_fast_numba.py::test_signals_with_stops",
        "test_layers.py::test_cli_lists_shows_and_checks",
        "test_layers.py::test_every_package_has_a_layer_and_no_import_points_upward",
        "test_devtools.py::test_the_closure_covers_every_import_the_layer_scanner_sees",
        "test_macro_us_keyless.py::test_fed_errors",
        "test_mcp_research.py::test_portfolio_optimize_records_one_trial_each",
        "test_ml_topn.py::test_topn_study_end_to_end_with_a_light_model",
        "test_portfolio1_meanrisk.py::"
        "test_cutting_plane_measures_reach_the_grid_optimum_and_are_labelled_approximate",
        "test_portfolio_opt.py::test_solver_accuracy_at_scale",
        "test_recipes.py::test_recipes_run_part_a",
        "test_regimes_cli.py::test_example_config_runs_within_budget",
        "test_research_simulation_manifests.py::test_grouped_snapshot_backtest_selection_and_walk_forward",
        "test_research_simulation_manifests.py::"
        "test_grouped_snapshot_strategy_refuses_conflicts_without_store_changes",
        "test_research_simulation_manifests.py::test_snapshot_group_rejects_conflicts_and_preserves_store",
        "test_rl_catalog.py::test_rl_example_configs_run_from_the_cli",
        "test_rl_cli.py::test_portfolio_example_runs_in_full_within_budget",
        "test_rl_offline_study.py::test_example_config_runs",
        "test_rl_offline_study.py::test_study_is_deterministic_for_a_seed",
        "test_rl_offline_study.py::test_tables_and_summary_follow_the_contract",
        "test_rl_pairs.py::test_baselines_beat_flat_net_of_costs_and_costs_matter",
        "test_rl_pairs.py::test_tabular_q_learns_a_band_policy_that_beats_flat_net_of_costs",
        "test_rl_torch_agents.py::"
        "test_qr_quantiles_approximate_the_return_distribution_of_a_stochastic_reward",
        "test_rl_wealth.py::test_goal_mode_browne_policy_reaches_analytic_probability",
        "test_search_samplers.py::test_model_based_samplers_beat_random_on_a_quadratic",
        "test_statarb_strategies.py::test_multiple_testing_guard_rejects_random_walks",
        "test_studio_market.py::test_build_report_with_charts",
        "test_synth.py::test_fit_merton_recovers_jump_parameters",
        "test_trapbench_realism.py::"
        "test_every_seed_1_to_20_vietquant_matches_the_oracle_and_naive_misses",
        "test_tutorial_hedge_fund.py::test_every_block_prints_what_the_page_shows",
        "test_viz_research.py::test_portfolio_opt_frontiers_are_efficient",
    }
)


# --- tests of the agents distribution -------------------------------------------------------
# The core sdist ships ``tests/``.  Without vietquant-agents installed, a test module that
# reaches one of its packages (an import, or a module named in a string such as a monkeypatch
# target; support modules of ``tests/`` count through the modules that import them) is reported
# as one skipped test with one reason instead of failing at import.  An install of both costs one
# ``find_spec`` per agents module, once.

_HERE = Path(__file__).parent
_MODULE_NAME = re.compile(r"vietquant(?:\.\w+)+")
_SKIP_REASON = f"needs {AGENTS_DISTRIBUTION} (not installed): {install_command()}"


@cache
def _missing(name: str) -> bool:
    """Whether ``name`` (``vietquant.<package>`` or ``vietquant.cli.<module>``) is an agents
    module that is not installed."""
    return is_agents_module(name) and not is_installed(name)


@cache
def _agents_incomplete() -> bool:
    return any(_missing(f"vietquant.{n}") for n in AGENTS_PACKAGES) or any(
        _missing(f"vietquant.cli.{n}") for n in AGENTS_CLI_MODULES
    )


def _short(name: str) -> str:
    parts = name.split(".")
    return ".".join(parts[: 3 if parts[1:2] == ["cli"] else 2])


def _references(tree: ast.AST) -> tuple[set[str], set[str]]:
    """The VietQuant module names a module mentions, and the top-level names it imports."""
    names: set[str] = set()
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
                imported.add(alias.name.partition(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module)
            imported.add(node.module.partition(".")[0])
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.update(_MODULE_NAME.findall(node.value))
    return names, imported


@cache
def _reaches_missing_agents(path: Path) -> bool:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return False
    names, imported = _references(tree)
    if any(_missing(_short(n)) for n in names if n.startswith("vietquant.")):
        return True
    return any(
        _reaches_missing_agents(_HERE / f"{module}.py")
        for module in imported
        if module != path.stem and (_HERE / f"{module}.py").is_file()
    )


class _AgentsModule(pytest.Module):
    """A test module that needs vietquant-agents: one skipped test."""

    def collect(self) -> Any:
        yield _AgentsItem.from_parent(self, name=self.path.name)


class _AgentsItem(pytest.Item):
    def runtest(self) -> None:
        pytest.skip(_SKIP_REASON)

    def reportinfo(self) -> tuple[Path, None, str]:
        return self.path, None, self.name


def pytest_pycollect_makemodule(
    module_path: Path, parent: pytest.Collector
) -> pytest.Module | None:
    if (
        module_path.parent == _HERE
        and _agents_incomplete()
        and module_path.name.startswith("test_")
        and _reaches_missing_agents(module_path)
    ):
        return _AgentsModule.from_parent(parent, path=module_path)  # type: ignore[return-value]
    return None


def _is_slow(item: pytest.Item) -> bool:
    name = item.path.name
    if name in _SLOW_FILES:
        return True
    test = getattr(item, "originalname", None) or item.name
    return f"{name}::{test}" in _SLOW_TESTS or (
        name == "test_recipes.py" and test.startswith("test_recipes_run_part_")
    )


# --- sharding ---------------------------------------------------------------------------------
# ``VIETQUANT_TEST_SHARD=i/n`` keeps the i-th of n parts of the selected tests, so CI can run
# one suite on n jobs.  A file is never split (``--dist loadfile`` keeps its tests on one worker
# and in order); the files go greedily, heaviest first, to the lightest part.  A file weighs its
# size plus a flat amount per slow test, since a few slow tests dominate the time of their file.
# Every pytest process (and every xdist worker) computes the same parts from the same files.

_SHARD_FORMAT = re.compile(r"(\d+)/(\d+)")
_SLOW_WEIGHT = 20_000


def _shard_from_env() -> tuple[int, int] | None:
    """``(index, count)`` with a zero-based index from ``VIETQUANT_TEST_SHARD``, or None."""
    value = os.environ.get("VIETQUANT_TEST_SHARD", "").strip()
    if not value:
        return None
    match = _SHARD_FORMAT.fullmatch(value)
    if match is None or not 1 <= int(match[1]) <= int(match[2]):
        raise pytest.UsageError(
            f"VIETQUANT_TEST_SHARD must be i/n with 1 <= i <= n (for example 1/2), got {value!r}"
        )
    return int(match[1]) - 1, int(match[2])


def _shard_of_files(items: list[pytest.Item], count: int) -> dict[Path, int]:
    """The part (0..count-1) of each test file among ``items``."""
    weights: dict[Path, int] = {}
    for item in items:
        path = item.path
        if path not in weights:
            try:
                weights[path] = path.stat().st_size
            except OSError:
                weights[path] = 0
        if _is_slow(item):
            weights[path] += _SLOW_WEIGHT
    load = [0] * count
    part: dict[Path, int] = {}
    for path in sorted(weights, key=lambda p: (-weights[p], str(p))):
        lightest = min(range(count), key=lambda k: (load[k], k))
        part[path] = lightest
        load[lightest] += weights[path]
    return part


def _select_shard(config: pytest.Config, items: list[pytest.Item]) -> None:
    shard = _shard_from_env()
    if shard is None:
        return
    index, count = shard
    part = _shard_of_files(items, count)
    mine = [item for item in items if part[item.path] == index]
    if len(mine) != len(items):
        config.hook.pytest_deselected(items=[item for item in items if part[item.path] != index])
        items[:] = mine


def _shuffle_within_files(items: list[pytest.Item], seed: str) -> None:
    """Shuffle the tests of each file among themselves, keeping the order of the files.

    The order of one file depends only on the seed and the file name, so every xdist worker
    computes the same one, and a file still runs on one worker under ``--dist loadfile``.
    """
    by_file: dict[Any, list[pytest.Item]] = {}
    for item in items:
        by_file.setdefault(item.path, []).append(item)
    items.clear()
    for path, group in by_file.items():
        random.Random(f"{seed}|{path.name}").shuffle(group)
        items.extend(group)


def pytest_report_header(config: pytest.Config) -> list[str]:
    lines = []
    seed = os.environ.get("VIETQUANT_TEST_SHUFFLE")
    if seed:
        lines.append(f"test order: shuffled within each file, seed {seed}")
    shard = _shard_from_env()
    if shard:
        lines.append(f"test shard: {shard[0] + 1} of {shard[1]} (whole files)")
    return lines


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if _is_slow(item):
            item.add_marker(pytest.mark.slow)
    _select_shard(config, items)
    seed = os.environ.get("VIETQUANT_TEST_SHUFFLE")
    if seed:
        _shuffle_within_files(items, seed)
    items.sort(key=lambda item: item.path.name not in _SLOW_FIRST)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config: pytest.Config, log: Any) -> Any:
    """``--dist loadfile`` with the files of ``_SPLIT`` scheduled test by test."""
    if config.getvalue("dist") != "loadfile":
        return None
    from xdist.scheduler.loadfile import LoadFileScheduling

    class Scheduler(LoadFileScheduling):
        def _split_scope(self, nodeid: str) -> str:
            path = nodeid.split("::", 1)[0]
            return nodeid if path.rsplit("/", 1)[-1] in _SPLIT else path

    return Scheduler(config, log)
