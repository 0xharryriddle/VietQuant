"""Exercise the real runner against isolated suites with no successful test body."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1]
ROOT_FILES = (
    ".python-version",
    ".gitignore",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "LICENSE",
    "NOTICE",
    "verify.sh",
)
# Whole trees the real verify.sh builds, installs and smoke-tests; bytecode is not copied.
TREES = ("src/vietquant", "examples", "tools")
GUARD = "tools/pytest_execution_guard.py"
# The sdist allowlist names every test file, so each gets an empty stand-in module.
CONTROL_TESTS = (
    "test_app.py",
    "test_artifacts.py",
    "test_capabilities.py",
    "test_backtest_tables.py",
    "test_csv_workflow.py",
    "test_cli_data.py",
    "test_data_frames.py",
    "test_data_inspect.py",
    "test_data_io.py",
    "test_external_adapter.py",
    "test_group_strategy_tool.py",
    "test_gymnasium_optional.py",
    "test_features_factors.py",
    "test_features_indicators.py",
    "test_features_panel.py",
    "test_identity.py",
    "test_lab_analytics.py",
    "test_lab_bars.py",
    "test_lab_book.py",
    "test_lab_engine.py",
    "test_lab_flow.py",
    "test_lab_integration.py",
    "test_lab_micro.py",
    "test_lab_mm_env.py",
    "test_lab_portfolio.py",
    "test_lab_viz.py",
    "test_plugins.py",
    "test_point_in_time.py",
    "test_regimes_classify.py",
    "test_regimes_cli.py",
    "test_regimes_gating.py",
    "test_regimes_hmm.py",
    "test_regimes_persistence.py",
    "test_regimes_study.py",
    "test_research_simulation.py",
    "test_research_trades.py",
    "test_research_validation.py",
    "test_rl_agents.py",
    "test_rl_cli.py",
    "test_rl_core.py",
    "test_rl_evaluate.py",
    "test_rl_execution.py",
    "test_rl_experiment.py",
    "test_rl_gym.py",
    "test_rl_portfolio.py",
    "test_rl_trading.py",
    "test_rl_wrappers.py",
    "test_source_layout.py",
    "test_stats_acf.py",
    "test_stats_bootstrap.py",
    "test_stats_directional.py",
    "test_stats_hmm.py",
    "test_stats_volatility.py",
    "test_stream_checkpoint.py",
    "test_stream_journal.py",
    "test_tables.py",
    "test_tool_session.py",
    "test_viz_insights.py",
    "test_viz_notebook.py",
    "test_viz_svg.py",
    "test_adapters_crypto.py",
    "test_adapters_global.py",
    "test_adapters_vn.py",
    "test_backtest_market_rules.py",
    "test_corporate_actions.py",
    "test_experiments.py",
    "test_fast.py",
    "test_lake.py",
    "test_market_auction.py",
    "test_market_multiagent.py",
    "test_markets_base.py",
    "test_markets_global.py",
    "test_markets_vn.py",
    "test_ml.py",
    "test_native.py",
    "test_portfolio_opt.py",
    "test_portfolio_risk.py",
    "test_rl_multiagent.py",
    "test_rl_sb3.py",
    "test_runtime_accounting.py",
    "test_runtime_core.py",
    "test_runtime_node.py",
    "test_runtime_oms.py",
    "test_runtime_parity.py",
    "test_runtime_replay.py",
    "test_runtime_risk.py",
    "test_runtime_sim.py",
    "test_runtime_strategies.py",
    "test_server.py",
    "test_server_nodes.py",
    "test_viz_new_kinds.py",
    "test_derivatives.py",
    "test_rl_bandits.py",
    "test_rl_catalog.py",
    "test_rl_hedging.py",
    "test_rl_imitation.py",
    "test_rl_liquidation.py",
    "test_rl_marl.py",
    "test_rl_model_based.py",
    "test_rl_offline.py",
    "test_rl_offline_study.py",
    "test_rl_offline_torch.py",
    "test_rl_ope.py",
    "test_rl_pairs.py",
    "test_rl_policy_gradient.py",
    "test_rl_rewards.py",
    "test_rl_risk_agents.py",
    "test_rl_robustness.py",
    "test_rl_routing.py",
    "test_rl_runtime_env.py",
    "test_rl_sb3_extra.py",
    "test_rl_stopping.py",
    "test_rl_torch_agents.py",
    "test_rl_tune.py",
    "test_rl_validation.py",
    "test_rl_vector.py",
    "test_rl_vn_trading.py",
    "test_rl_wealth.py",
    "test_synth.py",
    "test_viz_rl.py",
    "test_factor_zoo.py",
    "test_portfolio_learned.py",
    "test_regimes_jump.py",
    "test_rl_statarb.py",
    "test_stats_conformal_forecast.py",
    "test_synth_rough.py",
    "test_methods_cli.py",
    "test_rl_deep_statarb.py",
    "test_studio_audit.py",
    "test_studio_bundle.py",
    "test_studio_charts.py",
    "test_studio_cli.py",
    "test_studio_facts.py",
    "test_studio_market.py",
    "test_studio_myth.py",
    "test_studio_panel.py",
    "test_studio_sources.py",
    "test_studio_textcheck.py",
    "test_studio_carousel.py",
    "test_studio_formats.py",
    "test_studio_history.py",
    "test_backtest_dated_rules.py",
    "test_features_alpha158.py",
    "test_markets_rulebook.py",
    "test_mcp_server.py",
    "test_pit_universe_fundamentals.py",
    "test_study.py",
    "test_trapbench.py",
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
    for name in ROOT_FILES:
        shutil.copy2(PROJECT / name, target / name)
    for tree in TREES:
        shutil.copytree(
            PROJECT / tree,
            target / tree,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    tests = target / "tests"
    tests.mkdir()
    shutil.copytree(PROJECT / "tests/fixtures", tests / "fixtures")
    for name in CONTROL_TESTS:
        (tests / name).write_text('"""Synthetic control."""\n', encoding="utf-8")
    (tests / "test_cli.py").write_text(test_content, encoding="utf-8")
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
