"""Exercise the real runner against isolated suites with no successful test body."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    ".python-version",
    ".gitignore",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "verify.sh",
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
    "tools/check_artifacts.py",
    "tools/lab_wheel_smoke.py",
)
GUARD = "tools/pytest_execution_guard.py"
LAB_SUITES = (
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
TEARDOWN_SUBTEST_FIXTURE = """import pytest


@pytest.fixture(autouse=True)
def with_teardown_subtest(subtests):
    yield
    with subtests.test("teardown witness"):
        assert True


def test_actual_call():
    CALL_BODY
"""


@pytest.mark.parametrize(
    ("suite", "test_content", "expected_exit", "expected_summary"),
    [
        ("pass", "def test_ok():\n    assert 1 == 1\n", 0, "1 passed"),
        (
            "skip",
            'import pytest\n\n\n@pytest.mark.skip(reason="control")\n'
            'def test_skip():\n    raise AssertionError("not executed")\n',
            1,
            "1 skipped",
        ),
        (
            "xfail",
            'import pytest\n\n\n@pytest.mark.xfail(reason="control")\n'
            'def test_xfail():\n    raise AssertionError("expected")\n',
            1,
            "1 xfailed",
        ),
        (
            "xpass",
            'import pytest\n\n\n@pytest.mark.xfail(reason="control")\n'
            "def test_xpass():\n    assert 1 == 1\n",
            1,
            "1 xpassed",
        ),
        (
            "mixed",
            "import pytest\n\n\ndef test_ok():\n    assert 1 == 1\n\n\n"
            '@pytest.mark.skip(reason="control")\ndef test_skip():\n    pass\n',
            0,
            "1 skipped",
        ),
        (
            "failure",
            'def test_failure():\n    raise AssertionError("intentional control")\n',
            1,
            "1 failed",
        ),
        ("empty", '"""Deliberately no tests."""\n', 5, "no tests ran"),
        ("collect_only", "def test_ok():\n    assert 1 == 1\n", 1, "1 test collected"),
        (
            "teardown_subtest_skip",
            TEARDOWN_SUBTEST_FIXTURE.replace("CALL_BODY", 'pytest.skip("control")'),
            1,
            "1 skipped",
        ),
        (
            "teardown_subtest_xfail",
            TEARDOWN_SUBTEST_FIXTURE.replace("CALL_BODY", 'pytest.xfail("control")'),
            1,
            "1 xfailed",
        ),
        (
            "teardown_subtest_pass",
            TEARDOWN_SUBTEST_FIXTURE.replace("CALL_BODY", "assert True"),
            0,
            "1 passed",
        ),
        (
            "teardown_subtest_fail",
            TEARDOWN_SUBTEST_FIXTURE.replace(
                "assert True", 'raise AssertionError("subtest control")'
            ).replace("CALL_BODY", "assert True"),
            1,
            "1 failed",
        ),
        (
            "call_subtest_pass",
            'def test_actual_call(subtests):\n    with subtests.test("control"):\n'
            "        assert True\n",
            0,
            "1 passed",
        ),
        (
            "runxfail_env",
            'import pytest\n\n\ndef test_xfail():\n    pytest.xfail("control")\n',
            1,
            "--runxfail is not allowed",
        ),
        (
            "runxfail_config",
            'import pytest\n\n\ndef test_xfail():\n    pytest.xfail("control")\n',
            1,
            "--runxfail is not allowed",
        ),
        (
            "runxfail_marked",
            'import pytest\n\n\n@pytest.mark.xfail(strict=True, reason="control")\n'
            "def test_xfail():\n    assert True\n",
            1,
            "--runxfail is not allowed",
        ),
    ],
)
def test_runner_requires_at_least_one_successful_test(
    tmp_path: Path, suite: str, test_content: str, expected_exit: int, expected_summary: str
) -> None:
    """The runner, not a separately invoked checker, must enforce the execution gate."""
    target = tmp_path / "project"
    scratch = tmp_path / "scratch"
    target.mkdir()
    scratch.mkdir()
    for name in (*SOURCE_FILES, GUARD):
        source = PROJECT / name
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    tests = target / "tests"
    tests.mkdir()
    (tests / "test_cli.py").write_text(test_content, encoding="utf-8")
    (tests / "test_csv_workflow.py").write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_group_strategy_tool.py").write_text(
        '"""Synthetic control."""\n', encoding="utf-8"
    )
    (tests / "test_artifacts.py").write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_capabilities.py").write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_external_adapter.py").write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_identity.py").write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_point_in_time.py").write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_source_layout.py").write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_stream_checkpoint.py").write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_stream_journal.py").write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_tool_session.py").write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_research_simulation.py").write_text(
        '"""Synthetic control."""\n', encoding="utf-8"
    )
    (tests / "test_gymnasium_optional.py").write_text(
        '"""Synthetic control."""\n', encoding="utf-8"
    )
    for suite_name in LAB_SUITES:
        (tests / f"test_lab_{suite_name}.py").write_text(
            '"""Synthetic control."""\n', encoding="utf-8"
        )
    if suite == "runxfail_config":
        config = target / "pyproject.toml"
        config_text = config.read_text(encoding="utf-8")
        assert 'addopts = "-ra --strict-markers"' in config_text
        config.write_text(
            config_text.replace(
                'addopts = "-ra --strict-markers"',
                'addopts = "-ra --strict-markers --runxfail"',
            ),
            encoding="utf-8",
        )
    env = {
        key: os.environ[key]
        for key in ("PATH", "HOME", "TMPDIR", "UV_CACHE_DIR", "SSL_CERT_FILE")
        if key in os.environ
    }
    env.update(
        RUNNER_TEMP=str(scratch),
        UV_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    if suite == "collect_only":
        env["PYTEST_ADDOPTS"] = "--collect-only"
    elif suite in {"runxfail_env", "runxfail_marked"}:
        env["PYTEST_ADDOPTS"] = "--runxfail"
    result = subprocess.run(
        [str(target / "verify.sh")],
        cwd=target,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    combined = result.stdout + result.stderr
    assert result.returncode == expected_exit, (
        f"{suite}: expected {expected_exit}, got {result.returncode}\n{combined}"
    )
    assert expected_summary in combined
    assert ("Local verification passed." in combined) is (expected_exit == 0)
    if suite in {
        "skip",
        "xfail",
        "xpass",
        "collect_only",
        "teardown_subtest_skip",
        "teardown_subtest_xfail",
    }:
        assert "Verification requires at least one passing test" in combined


def test_guard_rejects_runxfail_from_cli(tmp_path: Path) -> None:
    """Exercise the guard entrypoint directly when the option comes from argv."""
    test_file = tmp_path / "test_control.py"
    test_file.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    result = subprocess.run(
        [sys.executable, str(PROJECT / GUARD), "--runxfail", str(test_file)],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert result.returncode != 0
    assert "--runxfail is not allowed" in result.stdout + result.stderr
