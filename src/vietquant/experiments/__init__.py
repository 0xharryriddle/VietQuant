"""Experiment tracking: a local SQLite registry of runs with config, code and data identity."""

from vietquant.experiments.registry import (
    ENV_VAR,
    KINDS,
    ExperimentError,
    ExperimentStore,
    Run,
    Tracker,
    backtest_metrics,
    canonical_json,
    code_version,
    compare,
    config_hash,
    default_path,
    default_store,
    file_sha256,
    fingerprint,
    log_backtest,
    log_regime,
    log_rl,
    regime_metrics,
    rl_metrics,
    search,
    track,
)

__all__ = [
    "ENV_VAR",
    "KINDS",
    "ExperimentError",
    "ExperimentStore",
    "MetricDiff",
    "ReproduceReport",
    "Run",
    "Tracker",
    "backtest_metrics",
    "canonical_json",
    "code_version",
    "compare",
    "config_hash",
    "default_path",
    "default_store",
    "file_sha256",
    "fingerprint",
    "log_backtest",
    "log_regime",
    "log_rl",
    "regime_metrics",
    "reproduce",
    "rl_metrics",
    "search",
    "track",
]

_RERUN = ("MetricDiff", "ReproduceReport", "reproduce")


def __getattr__(name: str) -> object:
    # experiments.reproduction runs backtest, RL and regime configs, so it belongs to the runs
    # layer (see vietquant.layers); loaded on first use so that this package stays in the data
    # layer.
    if name in _RERUN:
        from importlib import import_module

        value = getattr(import_module("vietquant.experiments.reproduction"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_RERUN})
