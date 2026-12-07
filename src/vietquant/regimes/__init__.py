"""Market-regime research: classify, persist, evaluate and gate (see ``docs/``).

Regime = directionality × volatility.  Everything is causal unless its name or flag says
otherwise (``full_sample=True``, ``probabilities="smoothed"``, ``online=False``,
``apply_regime(shift=0)``).  The indicators, the HMM and the jump model come from
:mod:`vietquant.stats`.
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
from vietquant.regimes.hmm import HmmRegimeResult, hmm_regimes
from vietquant.regimes.jump import JumpRegimeResult, ewm_features, jump_regimes
from vietquant.regimes.performance import apply_regime, regime_performance
from vietquant.regimes.persistence import RegimePersistence, indicator_lag, regime_persistence

_ENGINE = ("RegimeGatedStrategy",)

__all__ = [
    "DIRECTION_INDICATORS",
    "REGIME_LABELS",
    "VOLATILITY_INDICATORS",
    "HmmRegimeResult",
    "JumpRegimeResult",
    "RegimeGatedStrategy",
    "RegimePersistence",
    "RegimeResult",
    "RegimeSpec",
    "apply_hysteresis",
    "apply_regime",
    "classify_regimes",
    "ewm_features",
    "hmm_regimes",
    "indicator_lag",
    "jump_regimes",
    "regime_performance",
    "regime_persistence",
]


def __getattr__(name: str) -> object:
    # regimes.gating is an engine-layer bridge module (see vietquant.layers); loaded on first use
    # so that importing this package does not import the backtest engine.
    if name in _ENGINE:
        from importlib import import_module

        value = getattr(import_module("vietquant.regimes.gating"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_ENGINE})
