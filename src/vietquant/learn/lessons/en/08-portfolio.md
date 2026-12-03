---
id: portfolio
title: Portfolio construction
summary: Equal weight, inverse volatility, minimum variance and risk parity on one covariance matrix.
exercises: portfolio_volatility, risk_contribution, min_variance_weight, risk_parity_weight, vol_target_size
---
## What you will be able to do

- Compute a portfolio's volatility and each asset's share of its risk.
- Compare equal-weight, inverse-volatility, minimum-variance and risk-parity weights.
- Size a position to a volatility target, and know why full Kelly is dangerous.

## Portfolio risk

For weights `w` and covariance matrix `Σ`, portfolio variance is `wᵀΣw`. The **risk
contribution** of asset `i` is `w_i (Σw)_i / σ_p` (Euler decomposition): the contributions add
up to the portfolio volatility, so each share is a fraction of the total.

Three assets with volatilities 10%, 20% and 30% and moderate correlations:

```python
from vietquant.portfolio import (
    equal_weight,
    inverse_volatility,
    minimum_variance,
    portfolio_volatility,
    risk_contributions,
    risk_parity,
)

vol = [0.10, 0.20, 0.30]
rho = [[1, 0.3, 0.2], [0.3, 1, 0.4], [0.2, 0.4, 1]]
cov = [[vol[i] * vol[j] * rho[i][j] for j in range(3)] for i in range(3)]
names = ["A", "B", "C"]

for label, alloc in (
    ("equal weight", equal_weight(names)),
    ("inverse vol", inverse_volatility(cov, names=names)),
    ("min variance", minimum_variance(cov, names=names)),
    ("risk parity", risk_parity(cov, names=names)),
):
    w = list(alloc.weights)
    shares = risk_contributions(w, cov)
    print(
        f"{label:<13} weights {[round(x, 2) for x in w]}  vol {portfolio_volatility(w, cov):.1%}"
        f"  risk shares {[round(x, 2) for x in shares]}"
    )
```

```output
equal weight  weights [0.33, 0.33, 0.33]  vol 15.3%  risk shares [0.1, 0.33, 0.57]
inverse vol   weights [0.55, 0.27, 0.18]  vol 12.0%  risk shares [0.31, 0.35, 0.33]
min variance  weights [0.89, 0.09, 0.02]  vol 9.8%  risk shares [0.89, 0.09, 0.02]
risk parity   weights [0.56, 0.26, 0.18]  vol 11.8%  risk shares [0.33, 0.33, 0.33]
```

Equal weight puts most of the risk in the most volatile asset. Inverse volatility and risk parity
spread it nearly evenly; minimum variance minimises total risk and concentrates in the calm
asset. None of them uses expected returns, which are the noisy part of the inputs.

## Sizing

A **volatility target** sizes a position to `capital × target / σ_asset`. With 600 million VND,
an asset volatility of 40% and a target of 8%: `600m × 0.08 / 0.40 = 120m` VND.

**Kelly** growth-optimal leverage is `μ / σ²` for a single asset. Because `μ` and `σ` are
estimated with error, practitioners use a fraction (`c·μ/σ²` with `c ≤ 0.5`), and estimation
error alone can make full Kelly lose money.

## Pitfalls

- Covariance estimated from a short window is noisy; shrinkage estimators exist for that reason
  (`vietquant.portfolio.ledoit_wolf`).
- Correlations rise in a crisis, so diversification shrinks when it is needed.
- Constraints that matter in Vietnam: lot size 100, no short selling of stocks, T+2 before a
  purchase can be sold.

Do the exercises: `vietquant learn exercise portfolio`.
