"""Fail closed if the development distributions contain unexpected file paths."""

from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

PACKAGE = "vietquant"
# Every file the ``vietquant`` package ships, relative to the package directory.  The wheel
# carries them under ``vietquant/``, the sdist under ``src/vietquant/``.  Keep in sync with
# ``[tool.hatch.build]`` in pyproject.toml; a new module or data file must be listed here.
PACKAGE_FILES = (
    "__init__.py",
    "__main__.py",
    "analytics.py",
    "app/__init__.py",
    "app/server.py",
    "app/static/app.css",
    "app/static/app.js",
    "app/static/index.html",
    "backtest/__init__.py",
    "backtest/engine.py",
    "backtest/execution.py",
    "backtest/portfolio.py",
    "backtest/strategy.py",
    "backtest/tables.py",
    "cli/__init__.py",
    "cli/common.py",
    "cli/data.py",
    "cli/kit.py",
    "cli/lab.py",
    "cli/main.py",
    "cli/parser.py",
    "cli/regime.py",
    "cli/research.py",
    "cli/rl.py",
    "cli/store.py",
    "cli/strategy.py",
    "core/__init__.py",
    "core/domain.py",
    "core/identity.py",
    "core/jsonio.py",
    "data/__init__.py",
    "data/bars.py",
    "data/frames.py",
    "data/inspect.py",
    "data/io.py",
    "data/quality.py",
    "data/snapshot.py",
    "data/store.py",
    "data/stream_journal.py",
    "data/temporal.py",
    "data/temporal_store.py",
    "features/__init__.py",
    "features/factors.py",
    "features/indicators.py",
    "features/panel.py",
    "lab.py",
    "live.py",
    "market/__init__.py",
    "market/book.py",
    "market/flow.py",
    "market/micro.py",
    "market/profile.py",
    "plugins.py",
    "py.typed",
    "regimes/__init__.py",
    "regimes/classify.py",
    "regimes/gating.py",
    "regimes/hmm.py",
    "regimes/performance.py",
    "regimes/persistence.py",
    "regimes/study.py",
    "research/__init__.py",
    "research/decision.py",
    "research/manifest.py",
    "research/trades.py",
    "research/validation.py",
    "rl/__init__.py",
    "rl/agents.py",
    "rl/book_policies.py",
    "rl/core.py",
    "rl/evaluate.py",
    "rl/execution.py",
    "rl/experiment.py",
    "rl/gym.py",
    "rl/market_making.py",
    "rl/policies.py",
    "rl/portfolio.py",
    "rl/registry.py",
    "rl/spaces.py",
    "rl/tabular_q.py",
    "rl/trading.py",
    "rl/wrappers.py",
    "sim/__init__.py",
    "sim/episode.py",
    "sim/ledger.py",
    "sim/quote_backtest.py",
    "sim/stream.py",
    "sim/temporal_backtest.py",
    "stats/__init__.py",
    "stats/_validate.py",
    "stats/acf.py",
    "stats/bootstrap.py",
    "stats/directional.py",
    "stats/distributions.py",
    "stats/hmm.py",
    "stats/rolling.py",
    "stats/volatility.py",
    "tables.py",
    "tools/__init__.py",
    "tools/dispatch.py",
    "tools/session.py",
    "viz/__init__.py",
    "viz/assets/dashboard.css",
    "viz/assets/dashboard.js",
    "viz/dashboard.py",
    "viz/insights.py",
    "viz/notebook.py",
    "viz/svg.py",
)

DIST_INFO_FILES = (
    "METADATA",
    "WHEEL",
    "entry_points.txt",
    "RECORD",
    "licenses/LICENSE",
    "licenses/NOTICE",
)
SDIST_ROOT_FILES = (
    ".gitignore",
    "LICENSE",
    "NOTICE",
    "PKG-INFO",
    "README.md",
    "pyproject.toml",
)
EXAMPLES_FILES = (
    "examples/README.md",
    "examples/custom_temporal_adapter.py",
    "examples/data/bars_clean.csv",
    "examples/data/bars_dirty.csv",
    "examples/declared_temporal_adapter/pyproject.toml",
    "examples/declared_temporal_adapter/src/vietquant_example_adapters.py",
    "examples/lab/backtest_csv.json",
    "examples/lab/backtest_momentum.json",
    "examples/lab/backtest_regime.json",
    "examples/lab/backtest_trend.json",
    "examples/lab/orderbook.json",
    "examples/lab/regime_study.json",
    "examples/lab/rl_execution.json",
    "examples/lab/rl_market_making.json",
    "examples/lab/rl_portfolio.json",
    "examples/lab/rl_trading.json",
    "examples/lab/synthetic_bars.csv",
    "examples/notebooks/01_data_to_backtest.ipynb",
    "examples/notebooks/02_feature_research.ipynb",
    "examples/notebooks/03_market_regimes.ipynb",
    "examples/notebooks/04_reinforcement_learning.ipynb",
    "examples/plugin_package/pyproject.toml",
    "examples/plugin_package/src/vietquant_example_plugins/__init__.py",
    "examples/plugin_package/src/vietquant_example_plugins/data.py",
    "examples/plugin_package/src/vietquant_example_plugins/makers.py",
    "examples/plugin_package/src/vietquant_example_plugins/models.py",
    "examples/plugin_package/src/vietquant_example_plugins/strategies.py",
    "examples/synthetic_backfill_manifest.json",
    "examples/synthetic_backtest.json",
    "examples/synthetic_causal_manifest.json",
    "examples/synthetic_episode.json",
    "examples/synthetic_expiry.json",
    "examples/synthetic_folds.json",
    "examples/synthetic_group_research_manifest.json",
    "examples/synthetic_observations.csv",
    "examples/synthetic_profile.json",
    "examples/synthetic_quality_policy.json",
    "examples/synthetic_research_manifest.json",
    "examples/synthetic_scenario.json",
    "examples/synthetic_selection.json",
    "examples/synthetic_selection_prices.csv",
    "examples/synthetic_snapshot_group_request.py",
    "examples/synthetic_stream.json",
    "examples/synthetic_stream_episode.json",
    "examples/synthetic_temporal.csv",
    "examples/synthetic_temporal_backfill.csv",
    "examples/synthetic_temporal_prices.csv",
    "examples/synthetic_training.json",
    "examples/synthetic_walk_forward.json",
)
TESTS_FILES = (
    "tests/test_app.py",
    "tests/test_artifacts.py",
    "tests/test_backtest_tables.py",
    "tests/test_capabilities.py",
    "tests/test_cli.py",
    "tests/test_cli_data.py",
    "tests/test_csv_workflow.py",
    "tests/test_data_frames.py",
    "tests/test_data_inspect.py",
    "tests/test_data_io.py",
    "tests/test_external_adapter.py",
    "tests/test_features_factors.py",
    "tests/test_features_indicators.py",
    "tests/test_features_panel.py",
    "tests/test_group_strategy_tool.py",
    "tests/test_gymnasium_optional.py",
    "tests/test_identity.py",
    "tests/test_lab_analytics.py",
    "tests/test_lab_bars.py",
    "tests/test_lab_book.py",
    "tests/test_lab_engine.py",
    "tests/test_lab_flow.py",
    "tests/test_lab_integration.py",
    "tests/test_lab_micro.py",
    "tests/test_lab_mm_env.py",
    "tests/test_lab_portfolio.py",
    "tests/test_lab_viz.py",
    "tests/test_plugins.py",
    "tests/test_point_in_time.py",
    "tests/test_regimes_classify.py",
    "tests/test_regimes_cli.py",
    "tests/test_regimes_gating.py",
    "tests/test_regimes_hmm.py",
    "tests/test_regimes_persistence.py",
    "tests/test_regimes_study.py",
    "tests/test_research_simulation.py",
    "tests/test_research_trades.py",
    "tests/test_research_validation.py",
    "tests/test_rl_agents.py",
    "tests/test_rl_cli.py",
    "tests/test_rl_core.py",
    "tests/test_rl_evaluate.py",
    "tests/test_rl_execution.py",
    "tests/test_rl_experiment.py",
    "tests/test_rl_gym.py",
    "tests/test_rl_portfolio.py",
    "tests/test_rl_trading.py",
    "tests/test_rl_wrappers.py",
    "tests/test_source_layout.py",
    "tests/test_stats_acf.py",
    "tests/test_stats_bootstrap.py",
    "tests/test_stats_directional.py",
    "tests/test_stats_hmm.py",
    "tests/test_stats_volatility.py",
    "tests/test_stream_checkpoint.py",
    "tests/test_stream_journal.py",
    "tests/test_tables.py",
    "tests/test_tool_session.py",
    "tests/test_viz_insights.py",
    "tests/test_viz_notebook.py",
    "tests/test_viz_svg.py",
)
TOOLS_FILES = (
    "tools/check_artifacts.py",
    "tools/pytest_execution_guard.py",
    "tools/smoke/asof.py",
    "tools/smoke/causal_research.py",
    "tools/smoke/data.py",
    "tools/smoke/examples_cli.py",
    "tools/smoke/external_adapter.py",
    "tools/smoke/install_metadata.py",
    "tools/smoke/kit_stdlib.py",
    "tools/smoke/lab.py",
    "tools/smoke/local_tool.py",
    "tools/smoke/notebooks.py",
    "tools/smoke/package_data.py",
    "tools/smoke/plugins.py",
    "tools/smoke/r_package.sh",
    "tools/smoke/quality_policy.py",
    "tools/smoke/research_manifest.py",
    "tools/smoke/rl.py",
    "tools/smoke/simulate.py",
    "tools/smoke/snapshot_group_strategy.py",
    "tools/smoke/snapshot_store.py",
    "tools/smoke/stream.py",
    "tools/smoke/temporal_backtest.py",
    "tools/smoke/tool_session.py",
    "tools/smoke/wheel_api.py",
)


def _safe_parts(name: str) -> tuple[str, ...]:
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or path.as_posix() != name
    ):
        raise ValueError(f"Unsafe archive path: {name!r}")
    return path.parts


def validate_wheel(path: Path) -> int:
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        for member in members:
            if member.orig_filename != member.filename:
                raise ValueError("Unsafe wheel path: original name differs from normalized name")
        names = [member.filename for member in members]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate wheel paths")
        # ZipFile.open compares the local header's raw decoded name to the central name.
        # Opening checks that consistency without extracting or reading member contents.
        for member in members:
            with archive.open(member):
                pass
    info_roots = {parts[0] for n in names if (parts := _safe_parts(n))[0].endswith(".dist-info")}
    if len(info_roots) != 1 or not next(iter(info_roots)).startswith("vietquant-"):
        raise ValueError("Expected one VietQuant dist-info directory")
    info = next(iter(info_roots))
    expected = {
        *(f"{PACKAGE}/{name}" for name in PACKAGE_FILES),
        *(f"{info}/{name}" for name in DIST_INFO_FILES),
    }
    if set(names) != expected:
        missing = expected - set(names)
        extra = set(names) - expected
        raise ValueError(f"Unexpected wheel files: missing={missing}, extra={extra}")
    return len(names)


def validate_sdist(path: Path) -> int:
    with tarfile.open(path, "r:gz") as archive:
        files = archive.getmembers()
    names = [m.name for m in files]
    if len(names) != len(set(names)) or any(not m.isfile() for m in files):
        raise ValueError("Duplicate paths or non-regular sdist members")
    parts = [_safe_parts(name) for name in names]
    roots = {p[0] for p in parts}
    if len(roots) != 1 or not next(iter(roots)).startswith("vietquant-"):
        raise ValueError("Expected one VietQuant sdist root")
    relative = {"/".join(p[1:]) for p in parts}
    expected = {
        *SDIST_ROOT_FILES,
        *EXAMPLES_FILES,
        *TESTS_FILES,
        *TOOLS_FILES,
        *(f"src/{PACKAGE}/{name}" for name in PACKAGE_FILES),
    }
    if relative != expected:
        raise ValueError(
            f"Unexpected sdist files: missing={expected - relative}, extra={relative - expected}"
        )
    return len(names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    wheels = list(directory.glob("*.whl"))
    sdists = list(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise ValueError(f"Expected one wheel and one sdist; got {len(wheels)} and {len(sdists)}")
    wheel_count = validate_wheel(wheels[0])
    sdist_count = validate_sdist(sdists[0])
    print(f"Archive path allowlist: wheel={wheel_count}, sdist={sdist_count}")


if __name__ == "__main__":
    main()
