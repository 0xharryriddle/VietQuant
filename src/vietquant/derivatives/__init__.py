"""Reference option pricing (Black-Scholes, Merton jumps, CRR trees, Longstaff-Schwartz).

Stdlib only; see :mod:`vietquant.derivatives.pricing`.
"""

from vietquant.derivatives.pricing import (
    CRRResult,
    LSMModel,
    LSMResult,
    bs_delta,
    bs_gamma,
    bs_price,
    bs_vega,
    crr_price,
    crr_tree,
    implied_vol,
    lsm_fit,
    lsm_price,
    merton_delta,
    merton_gamma,
    merton_price,
    norm_cdf,
    norm_pdf,
    payoff,
)

__all__ = [
    "CRRResult",
    "LSMModel",
    "LSMResult",
    "bs_delta",
    "bs_gamma",
    "bs_price",
    "bs_vega",
    "crr_price",
    "crr_tree",
    "implied_vol",
    "lsm_fit",
    "lsm_price",
    "merton_delta",
    "merton_gamma",
    "merton_price",
    "norm_cdf",
    "norm_pdf",
    "payoff",
]
