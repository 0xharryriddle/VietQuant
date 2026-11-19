"""Stdlib-only statistics for regime research.

Autocorrelation diagnostics, causal percentile ranks, directionality indicators (efficiency
ratio, ADX, variance ratio, Hurst, rolling regression), GARCH(1,1), a Gaussian HMM, bootstrap
inference and probability distributions.  Rolling/``filter`` functions are causal; whole-sample
estimators and ``smooth``/``viterbi`` are labelled as look-ahead in their docstrings.
"""

from vietquant.stats.acf import acf, acf_table, ljung_box, pacf
from vietquant.stats.bootstrap import benjamini_hochberg, bootstrap_ci, bootstrap_pvalue
from vietquant.stats.directional import (
    adx,
    efficiency_ratio,
    hurst_exponent,
    rolling_hurst,
    rolling_regression,
    variance_ratio,
    variance_ratio_test,
)
from vietquant.stats.distributions import chi2_sf, normal_cdf, normal_ppf, normal_sf, t_sf
from vietquant.stats.hmm import GaussianHMM
from vietquant.stats.rolling import expanding_percentile_rank, rolling_percentile_rank
from vietquant.stats.volatility import GarchModel, fit_garch

__all__ = [
    "GarchModel",
    "GaussianHMM",
    "acf",
    "acf_table",
    "adx",
    "benjamini_hochberg",
    "bootstrap_ci",
    "bootstrap_pvalue",
    "chi2_sf",
    "efficiency_ratio",
    "expanding_percentile_rank",
    "fit_garch",
    "hurst_exponent",
    "ljung_box",
    "normal_cdf",
    "normal_ppf",
    "normal_sf",
    "pacf",
    "rolling_hurst",
    "rolling_percentile_rank",
    "rolling_regression",
    "t_sf",
    "variance_ratio",
    "variance_ratio_test",
]
