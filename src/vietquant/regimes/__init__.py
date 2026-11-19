"""Market-regime research: classify, persist, evaluate and gate (see ``docs/``).

Regime = directionality × volatility.  Everything is causal unless its name or flag says
otherwise (``full_sample=True``, ``probabilities="smoothed"``, ``apply_regime(shift=0)``).
The indicators and the HMM come from :mod:`vietquant.stats`.
"""

from vietquant.regimes.classify import (
    DIRECTION_INDICATORS,
    REGIME_LABELS,
    VOLATILITY_INDICATORS,
    RegimeResult,
    RegimeSpec,
    apply_hysteresis,
    classify_regimes,
)
from vietquant.regimes.gating import RegimeGatedStrategy
from vietquant.regimes.hmm import HmmRegimeResult, hmm_regimes
from vietquant.regimes.performance import apply_regime, regime_performance
from vietquant.regimes.persistence import RegimePersistence, indicator_lag, regime_persistence

__all__ = [
    "DIRECTION_INDICATORS",
    "REGIME_LABELS",
    "VOLATILITY_INDICATORS",
    "HmmRegimeResult",
    "RegimeGatedStrategy",
    "RegimePersistence",
    "RegimeResult",
    "RegimeSpec",
    "apply_hysteresis",
    "apply_regime",
    "classify_regimes",
    "hmm_regimes",
    "indicator_lag",
    "regime_performance",
    "regime_persistence",
]
