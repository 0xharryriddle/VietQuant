"""Check the real archive admission path with deliberately malformed archives.

The expected file lists below are written out in full (an oracle independent of
``tools/check_artifacts.py``), so adding a module or data file to the package means
updating both lists on purpose.
"""

from __future__ import annotations

import importlib.util
import io
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

SDIST_ROOT = "vietquant-0.0.0.dev0"
INFO = "vietquant-0.0.0.dev0.dist-info"

WHEEL_FILES = (
    "vietquant-0.0.0.dev0.dist-info/METADATA",
    "vietquant-0.0.0.dev0.dist-info/RECORD",
    "vietquant-0.0.0.dev0.dist-info/WHEEL",
    "vietquant-0.0.0.dev0.dist-info/entry_points.txt",
    "vietquant-0.0.0.dev0.dist-info/licenses/LICENSE",
    "vietquant-0.0.0.dev0.dist-info/licenses/NOTICE",
    "vietquant/__init__.py",
    "vietquant/__main__.py",
    "vietquant/_native.py",
    "vietquant/adapters/__init__.py",
    "vietquant/adapters/_crypto.py",
    "vietquant/adapters/_global.py",
    "vietquant/adapters/_http.py",
    "vietquant/adapters/_ws.py",
    "vietquant/adapters/alpaca.py",
    "vietquant/adapters/base.py",
    "vietquant/adapters/binance.py",
    "vietquant/adapters/ccxt_bridge.py",
    "vietquant/adapters/coinbase.py",
    "vietquant/adapters/dnse.py",
    "vietquant/adapters/finnhub.py",
    "vietquant/adapters/fred.py",
    "vietquant/adapters/kraken.py",
    "vietquant/adapters/oanda.py",
    "vietquant/adapters/ssi.py",
    "vietquant/adapters/stooq.py",
    "vietquant/adapters/vnstock_bridge.py",
    "vietquant/adapters/yfinance_bridge.py",
    "vietquant/analytics.py",
    "vietquant/app/__init__.py",
    "vietquant/app/server.py",
    "vietquant/app/static/app.css",
    "vietquant/app/static/app.js",
    "vietquant/app/static/index.html",
    "vietquant/backtest/__init__.py",
    "vietquant/backtest/engine.py",
    "vietquant/backtest/execution.py",
    "vietquant/backtest/portfolio.py",
    "vietquant/backtest/strategy.py",
    "vietquant/backtest/tables.py",
    "vietquant/backtest/venue.py",
    "vietquant/cli/__init__.py",
    "vietquant/cli/bench.py",
    "vietquant/cli/catalog.py",
    "vietquant/cli/common.py",
    "vietquant/cli/data.py",
    "vietquant/cli/exp.py",
    "vietquant/cli/kit.py",
    "vietquant/cli/lab.py",
    "vietquant/cli/lake.py",
    "vietquant/cli/live.py",
    "vietquant/cli/main.py",
    "vietquant/cli/mcp.py",
    "vietquant/cli/methods.py",
    "vietquant/cli/parser.py",
    "vietquant/cli/regime.py",
    "vietquant/cli/research.py",
    "vietquant/cli/rl.py",
    "vietquant/cli/serve.py",
    "vietquant/cli/store.py",
    "vietquant/cli/strategy.py",
    "vietquant/cli/studio.py",
    "vietquant/cli/study.py",
    "vietquant/cli/trapbench.py",
    "vietquant/core/__init__.py",
    "vietquant/core/domain.py",
    "vietquant/core/identity.py",
    "vietquant/core/jsonio.py",
    "vietquant/data/__init__.py",
    "vietquant/data/bars.py",
    "vietquant/data/corporate.py",
    "vietquant/data/frames.py",
    "vietquant/data/fundamentals.py",
    "vietquant/data/inspect.py",
    "vietquant/data/io.py",
    "vietquant/data/quality.py",
    "vietquant/data/snapshot.py",
    "vietquant/data/store.py",
    "vietquant/data/stream_journal.py",
    "vietquant/data/temporal.py",
    "vietquant/data/temporal_store.py",
    "vietquant/data/universe.py",
    "vietquant/derivatives/__init__.py",
    "vietquant/derivatives/pricing.py",
    "vietquant/experiments/__init__.py",
    "vietquant/experiments/registry.py",
    "vietquant/fast/__init__.py",
    "vietquant/fast/_np.py",
    "vietquant/fast/bench.py",
    "vietquant/fast/engine.py",
    "vietquant/fast/grid.py",
    "vietquant/fast/panel.py",
    "vietquant/fast/signals.py",
    "vietquant/features/__init__.py",
    "vietquant/features/alpha158.py",
    "vietquant/features/factors.py",
    "vietquant/features/indicators.py",
    "vietquant/features/panel.py",
    "vietquant/lab.py",
    "vietquant/lake/__init__.py",
    "vietquant/lake/catalog.py",
    "vietquant/lake/ingest.py",
    "vietquant/lake/sink.py",
    "vietquant/lake/store.py",
    "vietquant/live.py",
    "vietquant/market/__init__.py",
    "vietquant/market/auction.py",
    "vietquant/market/book.py",
    "vietquant/market/flow.py",
    "vietquant/market/micro.py",
    "vietquant/market/multiagent.py",
    "vietquant/market/profile.py",
    "vietquant/markets/__init__.py",
    "vietquant/markets/base.py",
    "vietquant/markets/crypto.py",
    "vietquant/markets/futures.py",
    "vietquant/markets/fx.py",
    "vietquant/markets/holidays.py",
    "vietquant/markets/rulebook.py",
    "vietquant/markets/us.py",
    "vietquant/markets/vn.py",
    "vietquant/markets/vn_calendar.py",
    "vietquant/markets/vn_history.py",
    "vietquant/mcp/__init__.py",
    "vietquant/mcp/__main__.py",
    "vietquant/mcp/schema.py",
    "vietquant/mcp/server.py",
    "vietquant/mcp/tools.py",
    "vietquant/ml/__init__.py",
    "vietquant/ml/cv.py",
    "vietquant/ml/forecast.py",
    "vietquant/ml/models.py",
    "vietquant/ml/strategy.py",
    "vietquant/plugins.py",
    "vietquant/portfolio/__init__.py",
    "vietquant/portfolio/_linalg.py",
    "vietquant/portfolio/_qp.py",
    "vietquant/portfolio/covariance.py",
    "vietquant/portfolio/factor_zoo.py",
    "vietquant/portfolio/learned.py",
    "vietquant/portfolio/optimize.py",
    "vietquant/portfolio/risk.py",
    "vietquant/portfolio/statarb.py",
    "vietquant/portfolio/strategy.py",
    "vietquant/py.typed",
    "vietquant/regimes/__init__.py",
    "vietquant/regimes/classify.py",
    "vietquant/regimes/gating.py",
    "vietquant/regimes/hmm.py",
    "vietquant/regimes/jump.py",
    "vietquant/regimes/performance.py",
    "vietquant/regimes/persistence.py",
    "vietquant/regimes/study.py",
    "vietquant/research/__init__.py",
    "vietquant/research/decision.py",
    "vietquant/research/manifest.py",
    "vietquant/research/study.py",
    "vietquant/research/trades.py",
    "vietquant/research/validation.py",
    "vietquant/rl/__init__.py",
    "vietquant/rl/agents.py",
    "vietquant/rl/bandits.py",
    "vietquant/rl/book_policies.py",
    "vietquant/rl/core.py",
    "vietquant/rl/deep_statarb.py",
    "vietquant/rl/evaluate.py",
    "vietquant/rl/execution.py",
    "vietquant/rl/experiment.py",
    "vietquant/rl/gym.py",
    "vietquant/rl/hedging.py",
    "vietquant/rl/imitation.py",
    "vietquant/rl/liquidation.py",
    "vietquant/rl/market_making.py",
    "vietquant/rl/marl.py",
    "vietquant/rl/model_based.py",
    "vietquant/rl/multiagent.py",
    "vietquant/rl/offline.py",
    "vietquant/rl/offline_study.py",
    "vietquant/rl/offline_torch.py",
    "vietquant/rl/ope.py",
    "vietquant/rl/optimal_stopping.py",
    "vietquant/rl/pairs.py",
    "vietquant/rl/policies.py",
    "vietquant/rl/policy_gradient.py",
    "vietquant/rl/portfolio.py",
    "vietquant/rl/registry.py",
    "vietquant/rl/rewards.py",
    "vietquant/rl/risk_agents.py",
    "vietquant/rl/robustness.py",
    "vietquant/rl/routing.py",
    "vietquant/rl/runtime_env.py",
    "vietquant/rl/sb3.py",
    "vietquant/rl/sb3_extra.py",
    "vietquant/rl/spaces.py",
    "vietquant/rl/statarb.py",
    "vietquant/rl/tabular_q.py",
    "vietquant/rl/torch_agents.py",
    "vietquant/rl/trading.py",
    "vietquant/rl/tune.py",
    "vietquant/rl/validation.py",
    "vietquant/rl/vector.py",
    "vietquant/rl/vn_trading.py",
    "vietquant/rl/wealth.py",
    "vietquant/rl/wrappers.py",
    "vietquant/runtime/__init__.py",
    "vietquant/runtime/accounting.py",
    "vietquant/runtime/bus.py",
    "vietquant/runtime/cache.py",
    "vietquant/runtime/clock.py",
    "vietquant/runtime/events.py",
    "vietquant/runtime/node.py",
    "vietquant/runtime/oms.py",
    "vietquant/runtime/recorder.py",
    "vietquant/runtime/replay.py",
    "vietquant/runtime/risk.py",
    "vietquant/runtime/strategy.py",
    "vietquant/runtime/venues/__init__.py",
    "vietquant/runtime/venues/paper.py",
    "vietquant/runtime/venues/sim.py",
    "vietquant/server/__init__.py",
    "vietquant/server/app.py",
    "vietquant/server/auth.py",
    "vietquant/server/nodes.py",
    "vietquant/server/routes.py",
    "vietquant/sim/__init__.py",
    "vietquant/sim/episode.py",
    "vietquant/sim/ledger.py",
    "vietquant/sim/quote_backtest.py",
    "vietquant/sim/stream.py",
    "vietquant/sim/temporal_backtest.py",
    "vietquant/stats/__init__.py",
    "vietquant/stats/_validate.py",
    "vietquant/stats/acf.py",
    "vietquant/stats/bootstrap.py",
    "vietquant/stats/conformal.py",
    "vietquant/stats/directional.py",
    "vietquant/stats/distributions.py",
    "vietquant/stats/forecast.py",
    "vietquant/stats/hmm.py",
    "vietquant/stats/jump_model.py",
    "vietquant/stats/lasso.py",
    "vietquant/stats/overfitting.py",
    "vietquant/stats/rolling.py",
    "vietquant/stats/volatility.py",
    "vietquant/studio/__init__.py",
    "vietquant/studio/audit.py",
    "vietquant/studio/bundle.py",
    "vietquant/studio/carousel.py",
    "vietquant/studio/charts.py",
    "vietquant/studio/facts.py",
    "vietquant/studio/formats.py",
    "vietquant/studio/history.py",
    "vietquant/studio/llm.py",
    "vietquant/studio/market.py",
    "vietquant/studio/myth.py",
    "vietquant/studio/panel.py",
    "vietquant/studio/sources.py",
    "vietquant/studio/textcheck.py",
    "vietquant/studio/writer.py",
    "vietquant/synth/__init__.py",
    "vietquant/synth/bootstrap.py",
    "vietquant/synth/calibrate.py",
    "vietquant/synth/models.py",
    "vietquant/synth/rough.py",
    "vietquant/synth/scenarios.py",
    "vietquant/tables.py",
    "vietquant/tools/__init__.py",
    "vietquant/tools/dispatch.py",
    "vietquant/tools/session.py",
    "vietquant/trapbench/__init__.py",
    "vietquant/trapbench/oracle.py",
    "vietquant/trapbench/report.py",
    "vietquant/trapbench/runner.py",
    "vietquant/trapbench/runs.py",
    "vietquant/trapbench/strategies.py",
    "vietquant/trapbench/traps.py",
    "vietquant/trapbench/worlds.py",
    "vietquant/viz/__init__.py",
    "vietquant/viz/assets/dashboard.css",
    "vietquant/viz/assets/dashboard.js",
    "vietquant/viz/builders.py",
    "vietquant/viz/dashboard.py",
    "vietquant/viz/insights.py",
    "vietquant/viz/notebook.py",
    "vietquant/viz/svg.py",
)
SDIST_FILES = (
    ".gitignore",
    "LICENSE",
    "NOTICE",
    "PKG-INFO",
    "README.md",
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
    "pyproject.toml",
    "src/vietquant/__init__.py",
    "src/vietquant/__main__.py",
    "src/vietquant/analytics.py",
    "src/vietquant/app/__init__.py",
    "src/vietquant/app/server.py",
    "src/vietquant/app/static/app.css",
    "src/vietquant/app/static/app.js",
    "src/vietquant/app/static/index.html",
    "src/vietquant/backtest/__init__.py",
    "src/vietquant/backtest/engine.py",
    "src/vietquant/backtest/execution.py",
    "src/vietquant/backtest/portfolio.py",
    "src/vietquant/backtest/strategy.py",
    "src/vietquant/backtest/tables.py",
    "src/vietquant/cli/__init__.py",
    "src/vietquant/cli/common.py",
    "src/vietquant/cli/data.py",
    "src/vietquant/cli/kit.py",
    "src/vietquant/cli/lab.py",
    "src/vietquant/cli/main.py",
    "src/vietquant/cli/parser.py",
    "src/vietquant/cli/regime.py",
    "src/vietquant/cli/research.py",
    "src/vietquant/cli/rl.py",
    "src/vietquant/cli/store.py",
    "src/vietquant/cli/strategy.py",
    "src/vietquant/core/__init__.py",
    "src/vietquant/core/domain.py",
    "src/vietquant/core/identity.py",
    "src/vietquant/core/jsonio.py",
    "src/vietquant/data/__init__.py",
    "src/vietquant/data/bars.py",
    "src/vietquant/data/frames.py",
    "src/vietquant/data/inspect.py",
    "src/vietquant/data/io.py",
    "src/vietquant/data/quality.py",
    "src/vietquant/data/snapshot.py",
    "src/vietquant/data/store.py",
    "src/vietquant/data/stream_journal.py",
    "src/vietquant/data/temporal.py",
    "src/vietquant/data/temporal_store.py",
    "src/vietquant/features/__init__.py",
    "src/vietquant/features/factors.py",
    "src/vietquant/features/indicators.py",
    "src/vietquant/features/panel.py",
    "src/vietquant/lab.py",
    "src/vietquant/live.py",
    "src/vietquant/market/__init__.py",
    "src/vietquant/market/book.py",
    "src/vietquant/market/flow.py",
    "src/vietquant/market/micro.py",
    "src/vietquant/market/profile.py",
    "src/vietquant/plugins.py",
    "src/vietquant/py.typed",
    "src/vietquant/regimes/__init__.py",
    "src/vietquant/regimes/classify.py",
    "src/vietquant/regimes/gating.py",
    "src/vietquant/regimes/hmm.py",
    "src/vietquant/regimes/performance.py",
    "src/vietquant/regimes/persistence.py",
    "src/vietquant/regimes/study.py",
    "src/vietquant/research/__init__.py",
    "src/vietquant/research/decision.py",
    "src/vietquant/research/manifest.py",
    "src/vietquant/research/trades.py",
    "src/vietquant/research/validation.py",
    "src/vietquant/rl/__init__.py",
    "src/vietquant/rl/agents.py",
    "src/vietquant/rl/book_policies.py",
    "src/vietquant/rl/core.py",
    "src/vietquant/rl/evaluate.py",
    "src/vietquant/rl/execution.py",
    "src/vietquant/rl/experiment.py",
    "src/vietquant/rl/gym.py",
    "src/vietquant/rl/market_making.py",
    "src/vietquant/rl/policies.py",
    "src/vietquant/rl/portfolio.py",
    "src/vietquant/rl/registry.py",
    "src/vietquant/rl/spaces.py",
    "src/vietquant/rl/tabular_q.py",
    "src/vietquant/rl/trading.py",
    "src/vietquant/rl/wrappers.py",
    "src/vietquant/sim/__init__.py",
    "src/vietquant/sim/episode.py",
    "src/vietquant/sim/ledger.py",
    "src/vietquant/sim/quote_backtest.py",
    "src/vietquant/sim/stream.py",
    "src/vietquant/sim/temporal_backtest.py",
    "src/vietquant/stats/__init__.py",
    "src/vietquant/stats/_validate.py",
    "src/vietquant/stats/acf.py",
    "src/vietquant/stats/bootstrap.py",
    "src/vietquant/stats/directional.py",
    "src/vietquant/stats/distributions.py",
    "src/vietquant/stats/hmm.py",
    "src/vietquant/stats/rolling.py",
    "src/vietquant/stats/volatility.py",
    "src/vietquant/tables.py",
    "src/vietquant/tools/__init__.py",
    "src/vietquant/tools/dispatch.py",
    "src/vietquant/tools/session.py",
    "src/vietquant/viz/__init__.py",
    "src/vietquant/viz/assets/dashboard.css",
    "src/vietquant/viz/assets/dashboard.js",
    "src/vietquant/viz/dashboard.py",
    "src/vietquant/viz/insights.py",
    "src/vietquant/viz/notebook.py",
    "src/vietquant/viz/svg.py",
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
    "tools/check_artifacts.py",
    "tools/pytest_execution_guard.py",
    "tools/smoke/asof.py",
    "tools/smoke/causal_research.py",
    "tools/smoke/data.py",
    "tools/smoke/examples_cli.py",
    "tools/smoke/external_adapter.py",
    "tools/smoke/install_metadata.py",
    "tools/smoke/lab.py",
    "tools/smoke/local_tool.py",
    "tools/smoke/kit_stdlib.py",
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
    "tools/smoke/notebooks.py",
    "examples/lab/backtest_inverse_vol.json",
    "examples/lab/backtest_ml_signal.json",
    "examples/lab/backtest_optimized.json",
    "examples/lab/backtest_portfolio.json",
    "examples/lab/backtest_vn_hose.json",
    "examples/lab/ml_predictions.csv",
    "examples/lab/vn_hose_bars.csv",
    "examples/live/backtest_momentum_risk.json",
    "examples/live/backtest_sma.json",
    "examples/live/paper_binance_market_maker.json",
    "examples/live/paper_oanda_twap.json",
    "examples/tutorials/make_vn_bars.py",
    "examples/tutorials/ml_data.py",
    "examples/tutorials/vn_atc_dip.py",
    "src/vietquant/_native.py",
    "src/vietquant/adapters/__init__.py",
    "src/vietquant/adapters/_crypto.py",
    "src/vietquant/adapters/_global.py",
    "src/vietquant/adapters/_http.py",
    "src/vietquant/adapters/_ws.py",
    "src/vietquant/adapters/alpaca.py",
    "src/vietquant/adapters/base.py",
    "src/vietquant/adapters/binance.py",
    "src/vietquant/adapters/ccxt_bridge.py",
    "src/vietquant/adapters/coinbase.py",
    "src/vietquant/adapters/dnse.py",
    "src/vietquant/adapters/finnhub.py",
    "src/vietquant/adapters/fred.py",
    "src/vietquant/adapters/kraken.py",
    "src/vietquant/adapters/oanda.py",
    "src/vietquant/adapters/ssi.py",
    "src/vietquant/adapters/stooq.py",
    "src/vietquant/adapters/vnstock_bridge.py",
    "src/vietquant/adapters/yfinance_bridge.py",
    "src/vietquant/backtest/venue.py",
    "src/vietquant/cli/bench.py",
    "src/vietquant/cli/catalog.py",
    "src/vietquant/cli/exp.py",
    "src/vietquant/cli/lake.py",
    "src/vietquant/cli/live.py",
    "src/vietquant/cli/serve.py",
    "src/vietquant/data/corporate.py",
    "src/vietquant/experiments/__init__.py",
    "src/vietquant/experiments/registry.py",
    "src/vietquant/fast/__init__.py",
    "src/vietquant/fast/_np.py",
    "src/vietquant/fast/bench.py",
    "src/vietquant/fast/engine.py",
    "src/vietquant/fast/grid.py",
    "src/vietquant/fast/panel.py",
    "src/vietquant/fast/signals.py",
    "src/vietquant/lake/__init__.py",
    "src/vietquant/lake/catalog.py",
    "src/vietquant/lake/ingest.py",
    "src/vietquant/lake/sink.py",
    "src/vietquant/lake/store.py",
    "src/vietquant/market/auction.py",
    "src/vietquant/market/multiagent.py",
    "src/vietquant/markets/__init__.py",
    "src/vietquant/markets/base.py",
    "src/vietquant/markets/crypto.py",
    "src/vietquant/markets/futures.py",
    "src/vietquant/markets/fx.py",
    "src/vietquant/markets/holidays.py",
    "src/vietquant/markets/us.py",
    "src/vietquant/markets/vn.py",
    "src/vietquant/markets/vn_calendar.py",
    "src/vietquant/ml/__init__.py",
    "src/vietquant/ml/cv.py",
    "src/vietquant/ml/models.py",
    "src/vietquant/ml/strategy.py",
    "src/vietquant/portfolio/__init__.py",
    "src/vietquant/portfolio/_linalg.py",
    "src/vietquant/portfolio/_qp.py",
    "src/vietquant/portfolio/covariance.py",
    "src/vietquant/portfolio/optimize.py",
    "src/vietquant/portfolio/risk.py",
    "src/vietquant/portfolio/strategy.py",
    "src/vietquant/rl/multiagent.py",
    "src/vietquant/rl/sb3.py",
    "src/vietquant/runtime/__init__.py",
    "src/vietquant/runtime/accounting.py",
    "src/vietquant/runtime/bus.py",
    "src/vietquant/runtime/cache.py",
    "src/vietquant/runtime/clock.py",
    "src/vietquant/runtime/events.py",
    "src/vietquant/runtime/node.py",
    "src/vietquant/runtime/oms.py",
    "src/vietquant/runtime/recorder.py",
    "src/vietquant/runtime/replay.py",
    "src/vietquant/runtime/risk.py",
    "src/vietquant/runtime/strategy.py",
    "src/vietquant/runtime/venues/__init__.py",
    "src/vietquant/runtime/venues/paper.py",
    "src/vietquant/runtime/venues/sim.py",
    "src/vietquant/server/__init__.py",
    "src/vietquant/server/app.py",
    "src/vietquant/server/auth.py",
    "src/vietquant/server/nodes.py",
    "src/vietquant/server/routes.py",
    "src/vietquant/viz/builders.py",
    "tests/fixtures/adapters/crypto/binance_exchange_info.json",
    "tests/fixtures/adapters/crypto/binance_execution_reports.json",
    "tests/fixtures/adapters/crypto/binance_klines.json",
    "tests/fixtures/adapters/crypto/binance_stream.json",
    "tests/fixtures/adapters/crypto/coinbase_product.json",
    "tests/fixtures/adapters/crypto/coinbase_ws.json",
    "tests/fixtures/adapters/crypto/kraken_asset_pairs.json",
    "tests/fixtures/adapters/crypto/kraken_ws.json",
    "tests/fixtures/adapters/global/alpaca_bars_page1.json",
    "tests/fixtures/adapters/global/alpaca_bars_page2.json",
    "tests/fixtures/adapters/global/alpaca_data_stream.json",
    "tests/fixtures/adapters/global/alpaca_trade_updates.json",
    "tests/fixtures/adapters/global/finnhub_candles.json",
    "tests/fixtures/adapters/global/finnhub_trades.json",
    "tests/fixtures/adapters/global/fred_observations.json",
    "tests/fixtures/adapters/global/oanda_candles.json",
    "tests/fixtures/adapters/global/oanda_pricing_stream.jsonl",
    "tests/fixtures/adapters/global/oanda_transactions.jsonl",
    "tests/fixtures/adapters/global/stooq_aapl_us.csv",
    "tests/fixtures/adapters/global/stooq_browser_check.html",
    "tests/fixtures/adapters/global/stooq_eurusd.csv",
    "tests/fixtures/adapters/vn/dnse_rest.json",
    "tests/fixtures/adapters/vn/dnse_trading_ws.json",
    "tests/fixtures/adapters/vn/dnse_ws.json",
    "tests/fixtures/adapters/vn/ssi_rest.json",
    "tests/fixtures/adapters/vn/ssi_stream.json",
    "tests/test_adapters_crypto.py",
    "tests/test_adapters_global.py",
    "tests/test_adapters_vn.py",
    "tests/test_backtest_market_rules.py",
    "tests/test_corporate_actions.py",
    "tests/test_experiments.py",
    "tests/test_fast.py",
    "tests/test_lake.py",
    "tests/test_market_auction.py",
    "tests/test_market_multiagent.py",
    "tests/test_markets_base.py",
    "tests/test_markets_global.py",
    "tests/test_markets_vn.py",
    "tests/test_ml.py",
    "tests/test_native.py",
    "tests/test_portfolio_opt.py",
    "tests/test_portfolio_risk.py",
    "tests/test_rl_multiagent.py",
    "tests/test_rl_sb3.py",
    "tests/test_runtime_accounting.py",
    "tests/test_runtime_core.py",
    "tests/test_runtime_node.py",
    "tests/test_runtime_oms.py",
    "tests/test_runtime_parity.py",
    "tests/test_runtime_replay.py",
    "tests/test_runtime_risk.py",
    "tests/test_runtime_sim.py",
    "tests/test_runtime_strategies.py",
    "tests/test_server.py",
    "tests/test_server_nodes.py",
    "tests/test_viz_new_kinds.py",
    "tools/bench/native_bench.py",
    "tools/bench/run.py",
    "examples/rl/american_option.json",
    "examples/rl/hedging.json",
    "examples/rl/liquidation.json",
    "examples/rl/marl.json",
    "examples/rl/offline.json",
    "examples/rl/pairs.json",
    "examples/rl/routing.json",
    "examples/rl/runtime_trading.json",
    "examples/rl/strategy_selection.json",
    "examples/rl/tune.json",
    "examples/rl/vn_trading.json",
    "examples/rl/walk_forward.json",
    "examples/rl/wealth.json",
    "src/vietquant/derivatives/__init__.py",
    "src/vietquant/derivatives/pricing.py",
    "src/vietquant/rl/bandits.py",
    "src/vietquant/rl/hedging.py",
    "src/vietquant/rl/imitation.py",
    "src/vietquant/rl/liquidation.py",
    "src/vietquant/rl/marl.py",
    "src/vietquant/rl/model_based.py",
    "src/vietquant/rl/offline.py",
    "src/vietquant/rl/offline_study.py",
    "src/vietquant/rl/offline_torch.py",
    "src/vietquant/rl/ope.py",
    "src/vietquant/rl/optimal_stopping.py",
    "src/vietquant/rl/pairs.py",
    "src/vietquant/rl/policy_gradient.py",
    "src/vietquant/rl/rewards.py",
    "src/vietquant/rl/risk_agents.py",
    "src/vietquant/rl/robustness.py",
    "src/vietquant/rl/routing.py",
    "src/vietquant/rl/runtime_env.py",
    "src/vietquant/rl/sb3_extra.py",
    "src/vietquant/rl/torch_agents.py",
    "src/vietquant/rl/tune.py",
    "src/vietquant/rl/validation.py",
    "src/vietquant/rl/vector.py",
    "src/vietquant/rl/vn_trading.py",
    "src/vietquant/rl/wealth.py",
    "src/vietquant/synth/__init__.py",
    "src/vietquant/synth/bootstrap.py",
    "src/vietquant/synth/calibrate.py",
    "src/vietquant/synth/models.py",
    "src/vietquant/synth/scenarios.py",
    "tests/test_derivatives.py",
    "tests/test_rl_bandits.py",
    "tests/test_rl_catalog.py",
    "tests/test_rl_hedging.py",
    "tests/test_rl_imitation.py",
    "tests/test_rl_liquidation.py",
    "tests/test_rl_marl.py",
    "tests/test_rl_model_based.py",
    "tests/test_rl_offline.py",
    "tests/test_rl_offline_study.py",
    "tests/test_rl_offline_torch.py",
    "tests/test_rl_ope.py",
    "tests/test_rl_pairs.py",
    "tests/test_rl_policy_gradient.py",
    "tests/test_rl_rewards.py",
    "tests/test_rl_risk_agents.py",
    "tests/test_rl_robustness.py",
    "tests/test_rl_routing.py",
    "tests/test_rl_runtime_env.py",
    "tests/test_rl_sb3_extra.py",
    "tests/test_rl_stopping.py",
    "tests/test_rl_torch_agents.py",
    "tests/test_rl_tune.py",
    "tests/test_rl_validation.py",
    "tests/test_rl_vector.py",
    "tests/test_rl_vn_trading.py",
    "tests/test_rl_wealth.py",
    "tests/test_synth.py",
    "tests/test_viz_rl.py",
    "examples/rl/statarb.json",
    "src/vietquant/ml/forecast.py",
    "src/vietquant/portfolio/factor_zoo.py",
    "src/vietquant/portfolio/learned.py",
    "src/vietquant/portfolio/statarb.py",
    "src/vietquant/regimes/jump.py",
    "src/vietquant/rl/statarb.py",
    "src/vietquant/stats/conformal.py",
    "src/vietquant/stats/forecast.py",
    "src/vietquant/stats/jump_model.py",
    "src/vietquant/stats/lasso.py",
    "src/vietquant/synth/rough.py",
    "tests/test_factor_zoo.py",
    "tests/test_portfolio_learned.py",
    "tests/test_regimes_jump.py",
    "tests/test_rl_statarb.py",
    "tests/test_stats_conformal_forecast.py",
    "tests/test_synth_rough.py",
    "src/vietquant/cli/methods.py",
    "src/vietquant/rl/deep_statarb.py",
    "tests/test_methods_cli.py",
    "tests/test_rl_deep_statarb.py",
    "src/vietquant/cli/studio.py",
    "src/vietquant/studio/__init__.py",
    "src/vietquant/studio/audit.py",
    "src/vietquant/studio/bundle.py",
    "src/vietquant/studio/charts.py",
    "src/vietquant/studio/facts.py",
    "src/vietquant/studio/llm.py",
    "src/vietquant/studio/market.py",
    "src/vietquant/studio/myth.py",
    "src/vietquant/studio/panel.py",
    "src/vietquant/studio/sources.py",
    "src/vietquant/studio/textcheck.py",
    "src/vietquant/studio/writer.py",
    "tests/test_studio_audit.py",
    "tests/test_studio_bundle.py",
    "tests/test_studio_charts.py",
    "tests/test_studio_cli.py",
    "tests/test_studio_facts.py",
    "tests/test_studio_market.py",
    "tests/test_studio_myth.py",
    "tests/test_studio_panel.py",
    "tests/test_studio_sources.py",
    "tests/test_studio_textcheck.py",
    "src/vietquant/studio/carousel.py",
    "src/vietquant/studio/formats.py",
    "src/vietquant/studio/history.py",
    "tests/test_studio_carousel.py",
    "tests/test_studio_formats.py",
    "tests/test_studio_history.py",
    "src/vietquant/cli/mcp.py",
    "src/vietquant/cli/study.py",
    "src/vietquant/cli/trapbench.py",
    "src/vietquant/data/fundamentals.py",
    "src/vietquant/data/universe.py",
    "src/vietquant/features/alpha158.py",
    "src/vietquant/markets/rulebook.py",
    "src/vietquant/markets/vn_history.py",
    "src/vietquant/mcp/__init__.py",
    "src/vietquant/mcp/__main__.py",
    "src/vietquant/mcp/schema.py",
    "src/vietquant/mcp/server.py",
    "src/vietquant/mcp/tools.py",
    "src/vietquant/research/study.py",
    "src/vietquant/stats/overfitting.py",
    "src/vietquant/trapbench/__init__.py",
    "src/vietquant/trapbench/oracle.py",
    "src/vietquant/trapbench/report.py",
    "src/vietquant/trapbench/runner.py",
    "src/vietquant/trapbench/runs.py",
    "src/vietquant/trapbench/strategies.py",
    "src/vietquant/trapbench/traps.py",
    "src/vietquant/trapbench/worlds.py",
    "tests/fixtures/alpha158/golden.json",
    "tests/fixtures/alpha158/ohlcv.csv",
    "tests/fixtures/alpha158/vwap.csv",
    "tests/test_backtest_dated_rules.py",
    "tests/test_features_alpha158.py",
    "tests/test_markets_rulebook.py",
    "tests/test_mcp_server.py",
    "tests/test_pit_universe_fundamentals.py",
    "tests/test_study.py",
    "tests/test_trapbench.py",
    "tools/gen_alpha158_golden.py",
)


PACKAGE_WHEEL_FILES = tuple(name for name in WHEEL_FILES if name.startswith("vietquant/"))
PACKAGE_SDIST_FILES = tuple(name for name in SDIST_FILES if name.startswith("src/vietquant/"))


@pytest.fixture
def checker() -> ModuleType:
    script = Path(__file__).resolve().parents[1] / "tools" / "check_artifacts.py"
    spec = importlib.util.spec_from_file_location("vietquant_artifact_checker", script)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load artifact checker")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def sdist_names(*, without: str | None = None) -> list[str]:
    return [f"{SDIST_ROOT}/{name}" for name in SDIST_FILES if name != without]


def test_wheel_rejects_unexpected_file(tmp_path: Path, checker: ModuleType) -> None:
    wheel = tmp_path / "bad.whl"
    write_synthetic_archive(wheel, [*WHEEL_FILES, "private/credentials.txt"])
    with pytest.raises(ValueError, match="Unexpected wheel files"):
        checker.validate_wheel(wheel)


@pytest.mark.parametrize(
    "stray", ["vietquant.py", "vq_core.py", "setup.py", "vietquant_x/__init__.py"]
)
def test_wheel_rejects_any_top_level_module_besides_the_package(
    tmp_path: Path, checker: ModuleType, stray: str
) -> None:
    wheel = tmp_path / "stray.whl"
    write_synthetic_archive(wheel, [*WHEEL_FILES, stray])
    with pytest.raises(ValueError, match="Unexpected wheel files"):
        checker.validate_wheel(wheel)


def test_sdist_rejects_symlink(tmp_path: Path, checker: ModuleType) -> None:
    sdist = tmp_path / "bad.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        item = tarfile.TarInfo(f"{SDIST_ROOT}/README.md")
        item.type = tarfile.SYMTYPE
        item.linkname = "/sensitive"
        archive.addfile(item)
    with pytest.raises(ValueError, match="non-regular"):
        checker.validate_sdist(sdist)


def test_sdist_rejects_path_traversal(tmp_path: Path, checker: ModuleType) -> None:
    sdist = tmp_path / "bad.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        item = tarfile.TarInfo(f"{SDIST_ROOT}/../../outside")
        data = b"fixture"
        item.size = len(data)
        archive.addfile(item, io.BytesIO(data))
    with pytest.raises(ValueError, match="Unsafe archive path"):
        checker.validate_sdist(sdist)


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
        names = sdist_names()
        validate = checker.validate_sdist
    write_synthetic_archive(path, names)
    assert validate(path) == len(names)


def test_package_data_is_part_of_the_wheel_allowlist() -> None:
    for name in (
        "vietquant/py.typed",
        "vietquant/viz/assets/dashboard.js",
        "vietquant/viz/assets/dashboard.css",
        "vietquant/app/static/index.html",
        "vietquant/app/static/app.js",
        "vietquant/app/static/app.css",
        f"{INFO}/licenses/LICENSE",
        f"{INFO}/licenses/NOTICE",
    ):
        assert name in WHEEL_FILES
    for name in ("vietquant/viz/svg.py", "vietquant/viz/notebook.py", "vietquant/tables.py"):
        assert name in WHEEL_FILES


@pytest.mark.parametrize("stray", ["r/vietquant/DESCRIPTION", "vietquant/r/vietquant/NAMESPACE"])
def test_wheel_rejects_r_package_files(tmp_path: Path, checker: ModuleType, stray: str) -> None:
    """The R package lives in the repository only; it must never ship in the wheel."""
    path = tmp_path / "r.whl"
    write_synthetic_archive(path, [*WHEEL_FILES, stray])
    with pytest.raises(ValueError, match="Unexpected wheel files"):
        checker.validate_wheel(path)


def test_oracle_ships_no_r_package_and_includes_example_data_and_notebooks() -> None:
    assert not any(name.startswith("r/") or "/r/" in name for name in SDIST_FILES + WHEEL_FILES)
    for name in (
        "examples/data/bars_clean.csv",
        "examples/data/bars_dirty.csv",
        "examples/notebooks/01_data_to_backtest.ipynb",
        "examples/notebooks/02_feature_research.ipynb",
    ):
        assert name in SDIST_FILES
        assert name not in WHEEL_FILES


@pytest.mark.parametrize(
    "missing",
    [
        "examples/declared_temporal_adapter/pyproject.toml",
        "examples/declared_temporal_adapter/src/vietquant_example_adapters.py",
        "examples/plugin_package/pyproject.toml",
        "examples/plugin_package/src/vietquant_example_plugins/strategies.py",
        "tests/test_external_adapter.py",
        "tests/test_plugins.py",
        "tools/smoke/plugins.py",
        "tools/smoke/lab.py",
        "examples/data/bars_dirty.csv",
        "examples/notebooks/01_data_to_backtest.ipynb",
        "examples/notebooks/02_feature_research.ipynb",
        "tests/test_cli_data.py",
        "tests/test_tables.py",
        "tools/smoke/data.py",
        "tools/smoke/notebooks.py",
        "tools/smoke/r_package.sh",
        "tools/smoke/kit_stdlib.py",
        "LICENSE",
        "NOTICE",
        "PKG-INFO",
    ],
)
def test_sdist_refuses_missing_shipped_file(
    tmp_path: Path, checker: ModuleType, missing: str
) -> None:
    path = tmp_path / "missing.tar.gz"
    write_synthetic_archive(path, sdist_names(without=missing))
    with pytest.raises(ValueError, match="Unexpected sdist files"):
        checker.validate_sdist(path)


@pytest.mark.parametrize(
    "extra",
    [
        "tests/test_verify_preflight.py",
        "tests/test_verify_execution_guard.py",
        "verify.sh",
        "src/vq_core.py",
        "src/vietquant/__pycache__/lab.cpython-311.pyc",
        "r/vietquant/DESCRIPTION",
        "r/vietquant/R/zzz.R",
        "examples/data/bars_dirty.parquet",
        "examples/notebooks/.ipynb_checkpoints/01_data_to_backtest-checkpoint.ipynb",
    ],
)
def test_sdist_refuses_unlisted_file(tmp_path: Path, checker: ModuleType, extra: str) -> None:
    path = tmp_path / "extra.tar.gz"
    write_synthetic_archive(path, [*sdist_names(), f"{SDIST_ROOT}/{extra}"])
    with pytest.raises(ValueError, match="Unexpected sdist files"):
        checker.validate_sdist(path)


@pytest.mark.parametrize("name", PACKAGE_WHEEL_FILES)
def test_wheel_rejects_any_missing_package_file(
    tmp_path: Path, checker: ModuleType, name: str
) -> None:
    path = tmp_path / "incomplete.whl"
    write_synthetic_archive(path, [item for item in WHEEL_FILES if item != name])
    with pytest.raises(ValueError, match="Unexpected wheel files"):
        checker.validate_wheel(path)


@pytest.mark.parametrize("name", PACKAGE_SDIST_FILES)
def test_sdist_rejects_any_missing_package_file(
    tmp_path: Path, checker: ModuleType, name: str
) -> None:
    path = tmp_path / "incomplete.tar.gz"
    write_synthetic_archive(path, sdist_names(without=name))
    with pytest.raises(ValueError, match="Unexpected sdist files"):
        checker.validate_sdist(path)


@pytest.mark.parametrize(
    "name",
    ["METADATA", "WHEEL", "entry_points.txt", "RECORD", "licenses/LICENSE", "licenses/NOTICE"],
)
def test_wheel_rejects_missing_dist_info_file(
    tmp_path: Path, checker: ModuleType, name: str
) -> None:
    path = tmp_path / "no-info.whl"
    write_synthetic_archive(path, [item for item in WHEEL_FILES if item != f"{INFO}/{name}"])
    with pytest.raises(ValueError, match="Unexpected wheel files"):
        checker.validate_wheel(path)


@pytest.mark.parametrize("variant", ["nul_both", "nul_central", "nul_local", "local_mismatch"])
def test_wheel_rejects_raw_name_truncation_and_header_mismatch(
    tmp_path: Path, checker: ModuleType, variant: str
) -> None:
    """Mutate actual ZIP header bytes; ZipInfo creation alone truncates NUL names."""
    path = tmp_path / "raw-name.whl"
    target = b"vietquant/live.py"
    if variant in {"nul_both", "nul_central"}:
        original = target + b"_BAD"
        replacement = target + b"\x00BAD"
        names = [name.replace(target.decode(), original.decode()) for name in WHEEL_FILES]
    else:
        original = target
        replacement = b"vietquant/liv\x00.py" if variant == "nul_local" else b"vietquant/livX.py"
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
        info = archive.getinfo("vietquant/live.py")
        if variant in {"nul_both", "nul_central"}:
            assert "\x00" in info.orig_filename and "\x00" not in info.filename
        else:
            assert info.orig_filename == "vietquant/live.py"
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
        target = "vietquant/live.py"
        validate = checker.validate_wheel
    else:
        path = tmp_path / "alias.tar.gz"
        names = sdist_names()
        target = f"{SDIST_ROOT}/src/vietquant/live.py"
        validate = checker.validate_sdist
    if alias == "double-slash":
        mutated = target.replace("/live.py", "//live.py")
    elif alias == "middle-dot":
        mutated = target.replace("/live.py", "/./live.py")
    elif alias == "leading-dot":
        mutated = f"./{target}"
    else:
        mutated = f"/{target}"
    assert mutated != target
    if mode == "replace":
        names.remove(target)
    names.append(mutated)
    write_synthetic_archive(path, names)
    with pytest.raises(ValueError):
        validate(path)


def test_sdist_rejects_literal_duplicate_path(tmp_path: Path, checker: ModuleType) -> None:
    path = tmp_path / "duplicate.tar.gz"
    names = sdist_names()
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
