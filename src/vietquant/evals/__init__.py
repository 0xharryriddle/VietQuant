"""Evaluation suite for post-training: public quant, finance and business benchmarks.

See ``docs/evals.md``.  Submodules load lazily; ``import vietquant.evals`` imports only the
shared types in :mod:`vietquant.evals.core`.
"""

from __future__ import annotations

from vietquant.evals.core import (
    BenchmarkSpec,
    EvalError,
    EvalItem,
    ReportedScore,
    Score,
    Source,
    Target,
    final_text,
    score,
)

__all__ = [
    "BenchmarkSpec",
    "EvalError",
    "EvalItem",
    "ReportedScore",
    "Score",
    "Source",
    "Target",
    "final_text",
    "score",
]
