"""Fail closed if the development distributions contain unexpected file paths."""

from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

# Single source for the distributed modules; the wheel ships them at its root and
# the sdist under ``src/``.  Keep in sync with ``[tool.hatch.build]`` in pyproject.toml.
PRODUCT_FILES = (
    "vietquant.py",
    "vq_backtest.py",
    "vq_cli_common.py",
    "vq_cli_parser.py",
    "vq_cli_research.py",
    "vq_cli_store.py",
    "vq_cli_strategy.py",
    "vq_core.py",
    "vq_data.py",
    "vq_episode.py",
    "vq_gymnasium.py",
    "vq_json.py",
    "vq_ledger.py",
    "vq_manifest.py",
    "vq_market.py",
    "vq_quality.py",
    "vq_research.py",
    "vq_simulation.py",
    "vq_snapshot.py",
    "vq_store.py",
    "vq_stream_journal.py",
    "vq_temporal_backtest.py",
    "vq_temporal_store.py",
    "vq_tool.py",
    "vq_tool_session.py",
    "vq_training.py",
    "vq_analytics.py",
    "vq_bars.py",
    "vq_book.py",
    "vq_cli_lab.py",
    "vq_domain.py",
    "vq_engine.py",
    "vq_execution.py",
    "vq_flow.py",
    "vq_lab.py",
    "vq_live.py",
    "vq_micro.py",
    "vq_mm_env.py",
    "vq_portfolio.py",
    "vq_strategy.py",
    "vq_viz.py",
    "vq_dashboard.js",
    "vq_dashboard.css",
)
LAB_TEST_SUITES = (
    "analytics",
    "bars",
    "book",
    "engine",
    "flow",
    "integration",
    "micro",
    "mm_env",
    "portfolio",
    "viz",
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
        *PRODUCT_FILES,
        *(f"{info}/{name}" for name in ("METADATA", "WHEEL", "entry_points.txt", "RECORD")),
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
        ".gitignore",
        "README.md",
        "PKG-INFO",
        "pyproject.toml",
        "examples/synthetic_observations.csv",
        "examples/synthetic_temporal.csv",
        "examples/synthetic_temporal_backfill.csv",
        "examples/synthetic_research_manifest.json",
        "examples/synthetic_group_research_manifest.json",
        "examples/synthetic_snapshot_group_request.py",
        "examples/synthetic_backfill_manifest.json",
        "examples/synthetic_causal_manifest.json",
        "examples/synthetic_temporal_prices.csv",
        "examples/synthetic_quality_policy.json",
        "examples/synthetic_profile.json",
        "examples/synthetic_scenario.json",
        "examples/synthetic_expiry.json",
        "examples/synthetic_stream.json",
        "examples/synthetic_stream_episode.json",
        "examples/synthetic_episode.json",
        "examples/synthetic_folds.json",
        "examples/synthetic_backtest.json",
        "examples/synthetic_selection.json",
        "examples/synthetic_selection_prices.csv",
        "examples/synthetic_walk_forward.json",
        "examples/synthetic_training.json",
        "examples/custom_temporal_adapter.py",
        "examples/declared_temporal_adapter/pyproject.toml",
        "examples/declared_temporal_adapter/src/vq_example_adapters.py",
        "examples/lab/backtest_momentum.json",
        "examples/lab/backtest_trend.json",
        "examples/lab/backtest_csv.json",
        "examples/lab/synthetic_bars.csv",
        "examples/lab/orderbook.json",
        *(f"src/{name}" for name in PRODUCT_FILES),
        "tests/test_cli.py",
        "tests/test_csv_workflow.py",
        "tests/test_group_strategy_tool.py",
        "tests/test_artifacts.py",
        "tests/test_capabilities.py",
        "tests/test_external_adapter.py",
        "tests/test_identity.py",
        "tests/test_point_in_time.py",
        "tests/test_source_layout.py",
        "tests/test_stream_checkpoint.py",
        "tests/test_stream_journal.py",
        "tests/test_tool_session.py",
        "tests/test_research_simulation.py",
        "tests/test_gymnasium_optional.py",
        *(f"tests/test_lab_{name}.py" for name in LAB_TEST_SUITES),
        "tools/check_artifacts.py",
        "tools/lab_wheel_smoke.py",
        "tools/pytest_execution_guard.py",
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
