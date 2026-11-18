"""Check the real archive admission path with deliberately malformed archives."""

from __future__ import annotations

import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def checker() -> ModuleType:
    script = Path(__file__).resolve().parents[1] / "tools" / "check_artifacts.py"
    spec = importlib.util.spec_from_file_location("vietquant_artifact_checker", script)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load artifact checker")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wheel_rejects_unexpected_file(tmp_path: Path, checker: ModuleType) -> None:
    wheel = tmp_path / "bad.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in (
            "vietquant.py",
            "vietquant-0.0.0.dist-info/METADATA",
            "vietquant-0.0.0.dist-info/WHEEL",
            "vietquant-0.0.0.dist-info/entry_points.txt",
            "vietquant-0.0.0.dist-info/RECORD",
            "private/credentials.txt",
        ):
            archive.writestr(name, "fixture")
    with pytest.raises(ValueError, match="Unexpected wheel files"):
        checker.validate_wheel(wheel)


def test_sdist_rejects_symlink(tmp_path: Path, checker: ModuleType) -> None:
    sdist = tmp_path / "bad.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        item = tarfile.TarInfo("vietquant-0.0.0/README.md")
        item.type = tarfile.SYMTYPE
        item.linkname = "/sensitive"
        archive.addfile(item)
    with pytest.raises(ValueError, match="non-regular"):
        checker.validate_sdist(sdist)


def test_sdist_rejects_path_traversal(tmp_path: Path, checker: ModuleType) -> None:
    sdist = tmp_path / "bad.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        item = tarfile.TarInfo("vietquant-0.0.0/../../outside")
        data = b"fixture"
        item.size = len(data)
        archive.addfile(item, io.BytesIO(data))
    with pytest.raises(ValueError, match="Unsafe archive path"):
        checker.validate_sdist(sdist)


SDIST_FILES = (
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
    "src/vietquant.py",
    "src/vq_backtest.py",
    "src/vq_cli_common.py",
    "src/vq_cli_parser.py",
    "src/vq_cli_research.py",
    "src/vq_cli_store.py",
    "src/vq_cli_strategy.py",
    "src/vq_core.py",
    "src/vq_data.py",
    "src/vq_episode.py",
    "src/vq_gymnasium.py",
    "src/vq_json.py",
    "src/vq_ledger.py",
    "src/vq_manifest.py",
    "src/vq_market.py",
    "src/vq_quality.py",
    "src/vq_research.py",
    "src/vq_simulation.py",
    "src/vq_snapshot.py",
    "src/vq_store.py",
    "src/vq_stream_journal.py",
    "src/vq_temporal_backtest.py",
    "src/vq_temporal_store.py",
    "src/vq_tool.py",
    "src/vq_tool_session.py",
    "src/vq_training.py",
    "src/vq_analytics.py",
    "src/vq_bars.py",
    "src/vq_book.py",
    "src/vq_cli_lab.py",
    "src/vq_domain.py",
    "src/vq_engine.py",
    "src/vq_execution.py",
    "src/vq_flow.py",
    "src/vq_lab.py",
    "src/vq_live.py",
    "src/vq_micro.py",
    "src/vq_mm_env.py",
    "src/vq_portfolio.py",
    "src/vq_strategy.py",
    "src/vq_viz.py",
    "src/vq_dashboard.js",
    "src/vq_dashboard.css",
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
    "tools/check_artifacts.py",
    "tools/lab_wheel_smoke.py",
    "tools/pytest_execution_guard.py",
)
WHEEL_FILES = (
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
    "vietquant-0.0.0.dist-info/METADATA",
    "vietquant-0.0.0.dist-info/WHEEL",
    "vietquant-0.0.0.dist-info/entry_points.txt",
    "vietquant-0.0.0.dist-info/RECORD",
)


def write_synthetic_archive(path: Path, names: list[str]) -> None:
    """Write synthetic entries without extraction; archive is not installable."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path, "w") as archive:
            for name in names:
                archive.writestr(name, b"synthetic")
    else:
        with tarfile.open(path, "w:gz") as archive:
            for name in names:
                data = b"synthetic"
                item = tarfile.TarInfo(name)
                item.size = len(data)
                archive.addfile(item, io.BytesIO(data))


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_canonical_complete_archive_is_accepted(
    tmp_path: Path, checker: ModuleType, kind: str
) -> None:
    if kind == "wheel":
        path = tmp_path / "valid.whl"
        names = list(WHEEL_FILES)
        validate = checker.validate_wheel
    else:
        path = tmp_path / "valid.tar.gz"
        names = [f"vietquant-0.0.0/{name}" for name in SDIST_FILES]
        validate = checker.validate_sdist
    write_synthetic_archive(path, names)
    assert validate(path) == len(names)


@pytest.mark.parametrize(
    "missing",
    [
        "examples/declared_temporal_adapter/pyproject.toml",
        "examples/declared_temporal_adapter/src/vq_example_adapters.py",
        "tests/test_external_adapter.py",
    ],
)
def test_sdist_refuses_missing_external_adapter_example_file(
    tmp_path: Path, checker: ModuleType, missing: str
) -> None:
    path = tmp_path / "missing-example.tar.gz"
    names = [f"vietquant-0.0.0/{name}" for name in SDIST_FILES if name != missing]
    write_synthetic_archive(path, names)
    with pytest.raises(ValueError, match="Unexpected sdist files"):
        checker.validate_sdist(path)


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize(
    "module",
    [
        "vq_cli_common.py",
        "vq_cli_parser.py",
        "vq_cli_research.py",
        "vq_cli_store.py",
        "vq_cli_strategy.py",
        "vq_core.py",
        "vq_data.py",
        "vq_episode.py",
        "vq_json.py",
        "vq_ledger.py",
        "vq_manifest.py",
        "vq_market.py",
        "vq_quality.py",
        "vq_research.py",
        "vq_snapshot.py",
        "vq_stream_journal.py",
        "vq_temporal_backtest.py",
        "vq_temporal_store.py",
        "vq_tool.py",
        "vq_tool_session.py",
    ],
)
def test_archive_rejects_missing_extracted_module(
    tmp_path: Path, checker: ModuleType, kind: str, module: str
) -> None:
    if kind == "wheel":
        path = tmp_path / "incomplete.whl"
        names = list(WHEEL_FILES)
        names.remove(module)
        validate = checker.validate_wheel
    else:
        path = tmp_path / "incomplete.tar.gz"
        names = [f"vietquant-0.0.0/{name}" for name in SDIST_FILES]
        names.remove(f"vietquant-0.0.0/src/{module}")
        validate = checker.validate_sdist
    write_synthetic_archive(path, names)
    with pytest.raises(ValueError, match="Unexpected"):
        validate(path)


@pytest.mark.parametrize("variant", ["nul_both", "nul_central", "nul_local", "local_mismatch"])
def test_wheel_rejects_raw_name_truncation_and_header_mismatch(
    tmp_path: Path, checker: ModuleType, variant: str
) -> None:
    """Mutate actual ZIP header bytes; ZipInfo creation alone truncates NUL names."""
    path = tmp_path / "raw-name.whl"
    target = b"vietquant.py"
    if variant in {"nul_both", "nul_central"}:
        original = target + b"_BAD"
        replacement = target + b"\x00BAD"
        names = [name.replace(target.decode(), original.decode()) for name in WHEEL_FILES]
    else:
        original = target
        replacement = b"vietquan\x00.py" if variant == "nul_local" else b"vietquanX.py"
        names = list(WHEEL_FILES)
    write_synthetic_archive(path, names)
    data = path.read_bytes()
    assert len(original) == len(replacement)
    assert data.count(original) == 2
    if variant == "nul_both":
        mutated = data.replace(original, replacement)
    elif variant == "nul_central":
        position = data.rindex(original)
        mutated = data[:position] + replacement + data[position + len(original) :]
    else:
        mutated = data.replace(original, replacement, 1)
    path.write_bytes(mutated)

    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("vietquant.py")
        if variant in {"nul_both", "nul_central"}:
            assert "\x00" in info.orig_filename and "\x00" not in info.filename
        else:
            assert info.orig_filename == "vietquant.py"
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        checker.validate_wheel(path)


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
@pytest.mark.parametrize("mode", ["add", "replace"])
@pytest.mark.parametrize("alias", ["double-slash", "middle-dot", "leading-dot", "root-slash"])
def test_archive_rejects_noncanonical_path_aliases(
    tmp_path: Path, checker: ModuleType, kind: str, mode: str, alias: str
) -> None:
    if kind == "wheel":
        path = tmp_path / "alias.whl"
        names = list(WHEEL_FILES)
        target = "vietquant.py"
        validate = checker.validate_wheel
    else:
        path = tmp_path / "alias.tar.gz"
        names = [f"vietquant-0.0.0/{name}" for name in SDIST_FILES]
        target = "vietquant-0.0.0/src/vietquant.py"
        validate = checker.validate_sdist
    if alias == "double-slash":
        mutated = (
            target.replace("/vietquant.py", "//vietquant.py") if "/" in target else f"//{target}"
        )
    elif alias == "middle-dot":
        mutated = (
            target.replace("/vietquant.py", "/./vietquant.py") if "/" in target else f"./{target}"
        )
    elif alias == "leading-dot":
        mutated = f"./{target}"
    else:
        mutated = target.replace("/", "//", 1) if "/" in target else f"/{target}"
    assert mutated != target
    if mode == "replace":
        names.remove(target)
    names.append(mutated)
    write_synthetic_archive(path, names)
    with pytest.raises(ValueError):
        validate(path)


def test_sdist_rejects_literal_duplicate_path(tmp_path: Path, checker: ModuleType) -> None:
    path = tmp_path / "duplicate.tar.gz"
    names = [f"vietquant-0.0.0/{name}" for name in SDIST_FILES]
    names.append(names[0])
    write_synthetic_archive(path, names)
    with pytest.raises(ValueError, match="Duplicate"):
        checker.validate_sdist(path)


def test_wheel_rejects_literal_duplicate_path(tmp_path: Path, checker: ModuleType) -> None:
    path = tmp_path / "duplicate.whl"
    names = [*WHEEL_FILES, WHEEL_FILES[0]]
    with pytest.warns(UserWarning, match="Duplicate name"):
        write_synthetic_archive(path, names)
    with pytest.raises(ValueError, match="Duplicate"):
        checker.validate_wheel(path)
