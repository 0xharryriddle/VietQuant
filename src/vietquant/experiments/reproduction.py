"""Re-run a logged experiment and compare every stored metric.

:func:`reproduce` re-runs the config of a backtest, RL or regime run, so this module sits with
the runs that execute those configs; :mod:`vietquant.experiments` loads it on first use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vietquant.experiments.registry import (
    ExperimentError,
    ExperimentStore,
    Run,
    backtest_metrics,
    code_version,
    config_hash,
    default_store,
    fingerprint,
    regime_metrics,
    rl_metrics,
)

__all__ = ["MetricDiff", "ReproduceReport", "reproduce"]


@dataclass(frozen=True, slots=True)
class MetricDiff:
    """One metric that did not reproduce (``None`` = absent on that side)."""

    metric: str
    stored: float | None
    rerun: float | None


@dataclass(frozen=True, slots=True)
class ReproduceReport:
    """Outcome of :func:`reproduce`; ``ok`` means every stored metric matched within tolerance."""

    run_id: str
    ok: bool
    compared: int
    differences: tuple[MetricDiff, ...]
    config_hash_match: bool
    data_fingerprint_stored: str
    data_fingerprint_rerun: str
    code_version_stored: str
    code_version_now: str
    rerun_metrics: dict[str, float] = field(default_factory=dict)

    @property
    def data_match(self) -> bool | None:
        """``None`` when no fingerprint was stored."""
        if not self.data_fingerprint_stored:
            return None
        return self.data_fingerprint_stored == self.data_fingerprint_rerun

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "ok": self.ok,
            "compared": self.compared,
            "differences": [
                {"metric": d.metric, "stored": d.stored, "rerun": d.rerun} for d in self.differences
            ],
            "config_hash_match": self.config_hash_match,
            "data_match": self.data_match,
            "code_version_stored": self.code_version_stored,
            "code_version_now": self.code_version_now,
        }


def _rerun(run: Run) -> tuple[dict[str, float], str]:
    base = run.params.get("base_dir")
    base_dir = Path(base) if isinstance(base, str) else None
    if run.kind == "backtest":
        from vietquant.lab import run_backtest_config

        result = run_backtest_config(run.config, base_dir=base_dir)
        return backtest_metrics(result.summary), fingerprint(result.data)
    if run.kind == "rl":
        from vietquant.rl.experiment import run_rl_experiment

        experiment = run_rl_experiment(run.config, base_dir=base_dir)
        return rl_metrics(experiment.summary), fingerprint(run.config.get("env", {}))
    if run.kind == "regime":
        from vietquant.regimes.study import run_regime_study

        study = run_regime_study(run.config, base_dir=base_dir)
        return regime_metrics(study.summary), fingerprint(run.config.get("data", {}))
    raise ExperimentError(
        f"cannot reproduce a {run.kind!r} run: only backtest, rl and regime configs re-run"
    )


def reproduce(
    run_id: str,
    *,
    store: ExperimentStore | None = None,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> ReproduceReport:
    """Re-run the stored config and compare every stored metric within tolerance.

    Nothing is written to the store.  A metric missing from the re-run, or newly appearing, is
    reported as a difference.  Failed or still-running runs cannot be reproduced.
    """
    run = (store or default_store()).get(run_id)
    if run.status != "ok":
        raise ExperimentError(f"run {run.id} has status {run.status!r}; only 'ok' runs reproduce")
    rerun_metrics, rerun_fp = _rerun(run)
    diffs = []
    for key in sorted(set(run.metrics) | set(rerun_metrics)):
        a, b = run.metrics.get(key), rerun_metrics.get(key)
        if a is None or b is None or not math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol):
            diffs.append(MetricDiff(key, a, b))
    return ReproduceReport(
        run_id=run.id,
        ok=not diffs,
        compared=len(run.metrics),
        differences=tuple(diffs),
        config_hash_match=config_hash(run.config) == run.config_hash,
        data_fingerprint_stored=run.data_fingerprint,
        data_fingerprint_rerun=rerun_fp,
        code_version_stored=run.code_version,
        code_version_now=code_version(),
        rerun_metrics=rerun_metrics,
    )
