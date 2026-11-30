"""Synthetic market generators, calibration and stress scenarios (stdlib only).

* :mod:`~vietquant.synth.models` – GBM, Heston, Merton, OU, GARCH, regime switching,
  cointegrated pairs, factor models with mean-reverting residuals.
* :mod:`~vietquant.synth.rough` – rough Bergomi paths and a roughness (Hurst) estimator.
* :mod:`~vietquant.synth.fbm` – exact fractional Gaussian noise and Brownian motion
  (Davies–Harte, Cholesky, Hosking) and Whittle / aggregated-variance Hurst estimators.
* :mod:`~vietquant.synth.bootstrap` – circular / moving / stationary block bootstrap.
* :mod:`~vietquant.synth.calibrate` – fit GBM, OU, GARCH(1,1), Merton to a series.
* :mod:`~vietquant.synth.scenarios` – domain-randomisation specs, stress presets and
  OHLCV :class:`~vietquant.data.bars.MarketData` construction.
"""

from vietquant.synth.bootstrap import block_bootstrap, stationary_bootstrap
from vietquant.synth.calibrate import (
    GARCHParams,
    GBMParams,
    MertonParams,
    OUParams,
    fit_garch,
    fit_gbm,
    fit_merton,
    fit_ou,
)
from vietquant.synth.fbm import (
    CirculantEmbeddingError,
    WhittleFit,
    fbm_paths,
    fgn_autocovariance,
    fgn_paths,
    hurst_aggregated_variance,
    hurst_whittle,
)
from vietquant.synth.models import (
    cointegrated_pair,
    factor_residual_returns,
    garch_returns,
    gbm_paths,
    heston_paths,
    merton_paths,
    ou_paths,
    regime_switching_returns,
    stationary_distribution,
)
from vietquant.synth.rough import Roughness, rough_bergomi_paths, roughness_exponent
from vietquant.synth.scenarios import (
    PRESETS,
    Scenario,
    preset,
    returns_to_prices,
    sample_scenario,
    to_market_data,
    validate_spec,
)

__all__ = [
    "PRESETS",
    "CirculantEmbeddingError",
    "GARCHParams",
    "GBMParams",
    "MertonParams",
    "OUParams",
    "Roughness",
    "Scenario",
    "WhittleFit",
    "block_bootstrap",
    "cointegrated_pair",
    "fbm_paths",
    "fgn_autocovariance",
    "fgn_paths",
    "factor_residual_returns",
    "fit_garch",
    "fit_gbm",
    "fit_merton",
    "fit_ou",
    "garch_returns",
    "gbm_paths",
    "heston_paths",
    "hurst_aggregated_variance",
    "hurst_whittle",
    "merton_paths",
    "ou_paths",
    "preset",
    "rough_bergomi_paths",
    "roughness_exponent",
    "regime_switching_returns",
    "returns_to_prices",
    "sample_scenario",
    "stationary_bootstrap",
    "stationary_distribution",
    "to_market_data",
    "validate_spec",
]
