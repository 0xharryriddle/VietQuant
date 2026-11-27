"""Stdlib-only statistics for regime and forecast research.

Autocorrelation diagnostics, causal percentile ranks, directionality indicators (efficiency
ratio, ADX, variance ratio, Hurst, rolling regression), GARCH(1,1), a Gaussian HMM, statistical
jump models, adaptive conformal inference, forecast comparison (``R²_oos``, Diebold–Mariano),
the LASSO, bootstrap inference and probability distributions.  Rolling/``filter``/online
functions are causal; whole-sample estimators and ``smooth``/``viterbi``/``online=False`` are
labelled as look-ahead in their docstrings.
"""

from vietquant.stats.acf import acf, acf_table, ljung_box, pacf
from vietquant.stats.adf import ADFResult, adf_test
from vietquant.stats.bootstrap import benjamini_hochberg, bootstrap_ci, bootstrap_pvalue
from vietquant.stats.breaks import (
    chow_dickey_fuller,
    chu_stinchcombe_white,
    cusum_ols,
    gsadf,
    sadf,
    simulate_critical_values,
)
from vietquant.stats.conformal import (
    ConformalResult,
    VaRBacktest,
    adaptive_conformal_intervals,
    adaptive_conformal_var,
    kupiec_test,
)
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
from vietquant.stats.forecast import (
    DieboldMariano,
    diebold_mariano,
    dm_test,
    loss_differential,
    oos_r2,
)
from vietquant.stats.hmm import GaussianHMM
from vietquant.stats.jump_model import JumpModel
from vietquant.stats.lasso import LassoFit, lambda_grid, lasso, lasso_cv, lasso_path
from vietquant.stats.rolling import expanding_percentile_rank, rolling_percentile_rank
from vietquant.stats.volatility import GarchModel, fit_garch

__all__ = [
    "ADFResult",
    "ConformalResult",
    "DieboldMariano",
    "GarchModel",
    "GaussianHMM",
    "JumpModel",
    "LassoFit",
    "VaRBacktest",
    "adf_test",
    "chow_dickey_fuller",
    "chu_stinchcombe_white",
    "cusum_ols",
    "gsadf",
    "sadf",
    "simulate_critical_values",
    "acf",
    "acf_table",
    "adaptive_conformal_intervals",
    "adaptive_conformal_var",
    "adx",
    "benjamini_hochberg",
    "bootstrap_ci",
    "bootstrap_pvalue",
    "chi2_sf",
    "diebold_mariano",
    "dm_test",
    "efficiency_ratio",
    "expanding_percentile_rank",
    "fit_garch",
    "hurst_exponent",
    "kupiec_test",
    "ljung_box",
    "loss_differential",
    "lambda_grid",
    "lasso",
    "lasso_cv",
    "lasso_path",
    "normal_cdf",
    "normal_ppf",
    "normal_sf",
    "oos_r2",
    "pacf",
    "rolling_hurst",
    "rolling_percentile_rank",
    "rolling_regression",
    "t_sf",
    "variance_ratio",
    "variance_ratio_test",
]
