"""VietQuant: a local research kit for market data, backtesting and market simulation.

The names listed in ``__all__`` are the curated public API.  They resolve lazily on
first access, so ``import vietquant`` stays cheap and never pulls in the simulators,
the dashboard renderer or optional extras (``numpy``/``gymnasium`` for ``[rl]``).

The agents packages (``card``, ``studio``, ``mcp``, ...) belong to the separate
``vietquant-agents`` distribution (:mod:`vietquant.distribution`); without it,
``vietquant.card`` raises a ``ModuleNotFoundError`` that names it and its install command.

Stability: the project is pre-1.0 (``0.4.0``).  Top-level names are the
*provisional* public API — changes are recorded in ``CHANGELOG.md``.  Subpackage
modules (``vietquant.backtest.engine`` …) are importable for extension work but may
move; anything prefixed with ``_`` is private.
"""

from __future__ import annotations

import os
from importlib import import_module
from typing import Any

_SUBPACKAGES = frozenset(
    {
        "adapters",
        "agents",
        "analytics",
        "app",
        "ask",
        "backtest",
        "bot",
        "card",
        "cli",
        "core",
        "credit",
        "diagnostics",
        "distribution",
        "data",
        "derivatives",
        "devtools",
        "evalbench",
        "evals",
        "experiments",
        "fast",
        "features",
        "feed",
        "fund",
        "hft",
        "lab",
        "lake",
        "layers",
        "learn",
        "localtool",
        "macro",
        "market",
        "marketplace",
        "markets",
        "mcp",
        "ml",
        "news",
        "numerics",
        "optimal",
        "plugins",
        "pointprocess",
        "portfolio",
        "products",
        "publish",
        "rates",
        "recipes",
        "regimes",
        "registry",
        "research",
        "risk",
        "rl",
        "runtime",
        "server",
        "sim",
        "sshsig",
        "stats",
        "studio",
        "synth",
        "tables",
        "training",
        "trapbench",
        "video",
        "viz",
    }
)

# public name -> defining module
_EXPORTS: dict[str, str] = {
    # identity, capabilities and observations
    "Capability": "vietquant.core.identity",
    "CapabilityAssessment": "vietquant.core.identity",
    "CapabilityFinding": "vietquant.core.identity",
    "CapabilityStatus": "vietquant.core.identity",
    "Observation": "vietquant.core.identity",
    "ResourceRef": "vietquant.core.identity",
    "TemporalObservation": "vietquant.core.identity",
    "assess_capabilities": "vietquant.core.identity",
    "latest_observations": "vietquant.core.identity",
    # domain model
    "AssetClass": "vietquant.core.domain",
    "Bar": "vietquant.core.domain",
    "Fill": "vietquant.core.domain",
    "Instrument": "vietquant.core.domain",
    "Order": "vietquant.core.domain",
    "OrderType": "vietquant.core.domain",
    "Side": "vietquant.core.domain",
    "TimeInForce": "vietquant.core.domain",
    # temporal data and adapters
    "TEMPORAL_ADAPTER_INTERFACE": "vietquant.data.temporal",
    "AdapterLoadCancelled": "vietquant.data.temporal",
    "AdapterNegotiationError": "vietquant.data.temporal",
    "CsvInputError": "vietquant.data.temporal",
    "NegotiatedTemporalAdapterRegistry": "vietquant.data.temporal",
    "TemporalAdapterDeclaration": "vietquant.data.temporal",
    "TemporalAdapterRegistry": "vietquant.data.temporal",
    "load_observations_csv": "vietquant.data.temporal",
    "load_temporal_csv": "vietquant.data.temporal",
    "QualityPolicyError": "vietquant.data.quality",
    "evaluate_temporal_quality_policy": "vietquant.data.quality",
    "temporal_quality": "vietquant.data.quality",
    "temporal_quality_checked": "vietquant.data.quality",
    "decode_temporal_snapshot": "vietquant.data.snapshot",
    "encode_temporal_snapshot": "vietquant.data.snapshot",
    "StoreError": "vietquant.data.store",
    "create_store": "vietquant.data.store",
    "get_snapshot": "vietquant.data.store",
    "get_snapshots": "vietquant.data.store",
    "put_snapshot": "vietquant.data.store",
    "put_snapshots": "vietquant.data.store",
    "snapshot_presence": "vietquant.data.store",
    "store_temporal_backfill": "vietquant.data.temporal_store",
    "store_temporal_batch": "vietquant.data.temporal_store",
    "StreamJournalError": "vietquant.data.stream_journal",
    "append_stream_journal": "vietquant.data.stream_journal",
    "create_stream_journal": "vietquant.data.stream_journal",
    "get_stream_journal_chunk": "vietquant.data.stream_journal",
    "inspect_stream_journal": "vietquant.data.stream_journal",
    "MarketData": "vietquant.data.bars",
    "load_bars_csv": "vietquant.data.bars",
    "synthetic_universe": "vietquant.data.bars",
    "write_bars_csv": "vietquant.data.bars",
    # point-in-time universe and fundamentals
    "Listing": "vietquant.data.universe",
    "Membership": "vietquant.data.universe",
    "Universe": "vietquant.data.universe",
    "load_listings_csv": "vietquant.data.universe",
    "load_memberships_csv": "vietquant.data.universe",
    "universe_from_csv": "vietquant.data.universe",
    "FundamentalRecord": "vietquant.data.fundamentals",
    "FundamentalStore": "vietquant.data.fundamentals",
    "LookaheadViolation": "vietquant.data.fundamentals",
    "audit_lookahead": "vietquant.data.fundamentals",
    "load_fundamentals_csv": "vietquant.data.fundamentals",
    # dataframes, files, SQL and data quality ([data] extra for Parquet/SQL/frames)
    "Table": "vietquant.tables",
    "DataError": "vietquant.data.frames",
    "bars_table": "vietquant.data.frames",
    "market_data_from_frame": "vietquant.data.frames",
    "read_bars": "vietquant.data.io",
    "read_bars_sql": "vietquant.data.io",
    "read_table": "vietquant.data.io",
    "query_table": "vietquant.data.io",
    "resample_bars": "vietquant.data.io",
    "write_bars": "vietquant.data.io",
    "QualityReport": "vietquant.data.inspect",
    "inspect_bars": "vietquant.data.inspect",
    "result_tables": "vietquant.backtest.tables",
    # features and factor research
    "FeatureSpec": "vietquant.features",
    "FactorReport": "vietquant.features",
    "compute_features": "vietquant.features",
    "factor_report": "vietquant.features",
    "alpha158": "vietquant.features.alpha158",
    "alpha158_names": "vietquant.features.alpha158",
    "train_test_split_time": "vietquant.features",
    # statistics used in regime research (more in vietquant.stats)
    "GaussianHMM": "vietquant.stats",
    "JumpModel": "vietquant.stats",
    "GarchModel": "vietquant.stats",
    "acf_table": "vietquant.stats",
    "bootstrap_ci": "vietquant.stats",
    "benjamini_hochberg": "vietquant.stats",
    "fit_garch": "vietquant.stats",
    "variance_ratio_test": "vietquant.stats",
    "hurst_exponent": "vietquant.stats",
    # market regimes
    "REGIME_LABELS": "vietquant.regimes",
    "RegimeSpec": "vietquant.regimes",
    "RegimeResult": "vietquant.regimes",
    "HmmRegimeResult": "vietquant.regimes",
    "JumpRegimeResult": "vietquant.regimes",
    "RegimePersistence": "vietquant.regimes",
    "RegimeGatedStrategy": "vietquant.regimes",
    "apply_hysteresis": "vietquant.regimes",
    "apply_regime": "vietquant.regimes",
    "classify_regimes": "vietquant.regimes",
    "hmm_regimes": "vietquant.regimes",
    "jump_regimes": "vietquant.regimes",
    "indicator_lag": "vietquant.regimes",
    "regime_performance": "vietquant.regimes",
    "regime_persistence": "vietquant.regimes",
    "RegimeStudy": "vietquant.regimes.study",
    "run_regime_study": "vietquant.regimes.study",
    # reinforcement learning (environments live in vietquant.rl)
    "RLExperiment": "vietquant.rl.experiment",
    "run_rl_experiment": "vietquant.rl.experiment",
    # trade-level analysis and filter validation
    "trade_analysis": "vietquant.research.trades",
    "binned_analysis": "vietquant.research.trades",
    "heatmap_analysis": "vietquant.research.trades",
    "correlation_report": "vietquant.research.trades",
    "snooping_experiment": "vietquant.research.trades",
    "FilterFamily": "vietquant.research.validation",
    "Holdout": "vietquant.research.validation",
    "HoldoutUsedError": "vietquant.research.validation",
    "WalkForwardResult": "vietquant.research.validation",
    "evaluate_filter": "vietquant.research.validation",
    "filter_mask": "vietquant.research.validation",
    "random_filter_benchmark": "vietquant.research.validation",
    "select_threshold": "vietquant.research.validation",
    "walk_forward_filter": "vietquant.research.validation",
    # search accounting: every trial counted, one-shot lockbox
    "Study": "vietquant.research.study",
    "StudyReport": "vietquant.research.study",
    "StudyError": "vietquant.research.study",
    "Trial": "vietquant.research.study",
    "LockboxResult": "vietquant.research.study",
    "LockboxSpent": "vietquant.research.study",
    "list_studies": "vietquant.research.study",
    "cscv": "vietquant.stats.overfitting",
    # research
    "decision_research": "vietquant.research.decision",
    "describe_observations": "vietquant.research.decision",
    "replay_observations": "vietquant.research.decision",
    "research_run": "vietquant.research.decision",
    "split_observations": "vietquant.research.decision",
    "walk_forward_folds": "vietquant.research.decision",
    "research_from_manifest": "vietquant.research.manifest",
    # quote/temporal simulators
    "SimulationError": "vietquant.market.profile",
    "simulate_scenario": "vietquant.sim.ledger",
    "replay_policy_tape": "vietquant.sim.episode",
    "replay_numeric_stream": "vietquant.sim.stream",
    "replay_numeric_stream_chunk": "vietquant.sim.stream",
    "replay_stream_episode": "vietquant.sim.stream",
    "cost_sensitivity": "vietquant.sim.quote_backtest",
    "moving_average_backtest": "vietquant.sim.quote_backtest",
    "select_backtest": "vietquant.sim.quote_backtest",
    "walk_forward_backtest": "vietquant.sim.quote_backtest",
    "backtest_temporal_observations": "vietquant.sim.temporal_backtest",
    "select_temporal_backtest": "vietquant.sim.temporal_backtest",
    "walk_forward_temporal_backtest": "vietquant.sim.temporal_backtest",
    # multi-asset backtesting
    "BacktestConfig": "vietquant.backtest.config",
    "BacktestResult": "vietquant.backtest.result",
    "run_backtest": "vietquant.backtest.engine",
    "Context": "vietquant.backtest.strategy",
    "Strategy": "vietquant.backtest.strategy",
    "build_strategy": "vietquant.backtest.strategy",
    "Portfolio": "vietquant.backtest.portfolio",
    "CostModel": "vietquant.backtest.execution",
    "SlippageModel": "vietquant.backtest.execution",
    # order books and flow
    "OrderBook": "vietquant.market.book",
    "BookSnapshot": "vietquant.market.book",
    "Trade": "vietquant.market.book",
    "FlowParams": "vietquant.market.flow",
    "MarketMaker": "vietquant.market.flow",
    "AvellanedaStoikovMaker": "vietquant.market.flow",
    "MarketSimulation": "vietquant.market.flow",
    "iter_market": "vietquant.market.flow",
    "simulate_market": "vietquant.market.flow",
    "uncross": "vietquant.market.auction",
    # venue rules
    "MarketRules": "vietquant.markets.base",
    "TradingCalendar": "vietquant.markets.base",
    "get_market": "vietquant.markets",
    "list_markets": "vietquant.markets",
    "register_market": "vietquant.markets",
    "Rulebook": "vietquant.markets.rulebook",
    "RuleVersion": "vietquant.markets.rulebook",
    "venue_transfer": "vietquant.markets.rulebook",
    "get_rulebook": "vietquant.markets",
    "list_rulebooks": "vietquant.markets",
    # event runtime and providers
    "TradingNode": "vietquant.runtime.node",
    "get_provider": "vietquant.adapters",
    "list_providers": "vietquant.adapters",
    "register_provider": "vietquant.adapters",
    # research infrastructure
    "Lake": "vietquant.lake",
    "optimize": "vietquant.portfolio",
    "track": "vietquant.experiments",
    # lab orchestration and dashboards
    "BacktestRun": "vietquant.lab",
    "BookRun": "vietquant.lab",
    "BookSpec": "vietquant.market.spec",
    "dataset_payload": "vietquant.lab",
    "simulate_book": "vietquant.lab",
    "LabConfigError": "vietquant.core.spec",
    "book_payload": "vietquant.lab",
    "book_spec": "vietquant.market.spec",
    "evaluate_market_making": "vietquant.lab",
    "run_backtest_config": "vietquant.lab",
    "run_book": "vietquant.lab",
    "run_demo": "vietquant.lab",
    "stream_frames": "vietquant.lab",
    "strategy_catalog": "vietquant.lab",
    "render_dashboard": "vietquant.viz.dashboard",
    "write_dashboard": "vietquant.viz.dashboard",
    "show": "vietquant.viz.notebook",
    "tearsheet": "vietquant.viz.svg",
    # extension points
    "PluginError": "vietquant.plugins",
    "describe_plugins": "vietquant.plugins",
    "register_cost_model": "vietquant.plugins",
    "register_data_source": "vietquant.plugins",
    "register_market_maker": "vietquant.plugins",
    "register_slippage_model": "vietquant.plugins",
    "register_strategy": "vietquant.plugins",
    # local tools and CLI
    "LocalToolSession": "vietquant.localtool.session",
    "invoke_local_tool": "vietquant.localtool.dispatch",
    "environment_info": "vietquant.cli.main",
    "main": "vietquant.cli.main",
    # orders and exits
    "Bracket": "vietquant.backtest.strategy",
    "Contingency": "vietquant.core.domain",
    "ExitRules": "vietquant.backtest.exits",
    "ExitStrategy": "vietquant.backtest.exits",
    "OrderSpec": "vietquant.backtest.orders",
    "Trail": "vietquant.core.domain",
    # protections and audits
    "ProtectedStrategy": "vietquant.backtest.protect",
    "ProtectionManager": "vietquant.runtime.protections",
    "UniverseFilterChain": "vietquant.data.universe_filters",
    "audit_recursive": "vietquant.research.lookahead",
    # search and walk-forward optimisation
    "Space": "vietquant.research.search",
    "Splitter": "vietquant.research.splitter",
    "walk_forward_optimize": "vietquant.research.optimize",
    # labels, bars and model validation
    "combinatorial_purged": "vietquant.ml.cv",
    "cusum_events": "vietquant.features.events",
    "frac_diff_ffd": "vietquant.features.fracdiff",
    "information_bars": "vietquant.data.consolidate",
    "triple_barrier": "vietquant.features.labels",
    # expressions and factor mining
    "alpha360": "vietquant.features.alpha360",
    "compile_expr": "vietquant.features.expr",
    "mine": "vietquant.research.mining",
    # analytics
    "event_study": "vietquant.research.event_study",
    "montecarlo": "vietquant.analytics",
    # portfolio construction
    "discrete_allocation": "vietquant.portfolio.discrete",
    "herc": "vietquant.portfolio.hierarchical",
    "mean_risk": "vietquant.portfolio.meanrisk",
    "nco": "vietquant.portfolio.hierarchical",
    # tick-level backtesting
    "HftBacktest": "vietquant.hft",
    "HftAsset": "vietquant.hft",
    # account realism
    "CashSettlement": "vietquant.backtest.financing",
    "Financing": "vietquant.backtest.financing",
    "FuturesConfig": "vietquant.backtest.futures_lifecycle",
    "MarginPolicy": "vietquant.backtest.margin",
    # execution algos and executors
    "AlgoStrategy": "vietquant.backtest.algos",
    "DcaExecutor": "vietquant.backtest.executors",
    "ExecutorStrategy": "vietquant.backtest.executors",
    "GridExecutor": "vietquant.backtest.executors",
    "PositionExecutor": "vietquant.backtest.executors",
    "executor_report": "vietquant.backtest.executors",
    # algorithm framework
    "FrameworkStrategy": "vietquant.backtest.framework",
    "Insight": "vietquant.backtest.framework",
    "NestedStrategy": "vietquant.backtest.nested",
}

__all__ = sorted([*_EXPORTS, "__version__"])  # noqa: PLE0605 - a sorted list of str


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name]), name)
    elif name in _SUBPACKAGES:
        from vietquant.distribution import needs_agents

        with needs_agents(f"{__name__}.{name}"):
            value = import_module(f"{__name__}.{name}")
    elif name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            value = version("vietquant")
        except PackageNotFoundError:  # a source tree on sys.path, never installed
            value = "0+source"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    from vietquant.distribution import AGENTS_PACKAGES, is_installed

    missing = {n for n in AGENTS_PACKAGES if not is_installed(f"{__name__}.{n}")}
    return sorted({*globals(), *_EXPORTS, *(_SUBPACKAGES - missing), "__version__"})


if os.environ.get("VIETQUANT_TOP_LAYER") or os.environ.get("VIETQUANT_PROFILE"):
    # Layers above the chosen top layer are switched off: importing them raises LayerOffError.
    import_module(f"{__name__}.layers").install_guard()
