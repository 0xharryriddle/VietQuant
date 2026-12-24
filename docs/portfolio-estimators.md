# Portfolio estimators, priors and hierarchical allocation

Pure-Python (stdlib) building blocks that sit under the optimisers in [portfolio.md](portfolio.md).
Return matrices are `T x N` lists of rows (newest row last). Everything here is float analytics; no
decision uses data after its timestamp because the callers pass trailing windows.

Modules: `vietquant.portfolio.estimators` (covariance and expected returns),
`vietquant.portfolio.priors` (entropy pooling, Black-Litterman confidences, opinion pooling),
`vietquant.portfolio.hierarchical` (clustering and the HERC / NCO / Schur allocators).
`vietquant.portfolio.covariance.estimate_covariance` is unchanged; `estimate_covariance_ext` is the
dispatcher over all estimators below.

```python
import random

from vietquant.portfolio.estimators import denoise_covariance, oas_covariance

rng = random.Random(1)
rows = [[rng.gauss(0, 1) for _ in range(10)] for _ in range(500)]
cov, shrinkage = oas_covariance(rows)
clean = denoise_covariance(rows)
print(round(shrinkage, 3), clean.n_signal)  # iid data: no signal eigenvalue survives
```

## Covariance estimators (`estimators.py`)

| Function | What it does |
|---|---|
| `semicovariance(rows, benchmark=0.0, *, ddof=0)` | Downside semicovariance `(1/T) Σ min(r-b,0)·min(r'-b',0)`; `benchmark` scalar or per asset (pass the mean for below-mean); `ddof=1` divides by `T-1`. |
| `oas_covariance(rows, *, ddof=0) -> (cov, delta)` | Oracle Approximating Shrinkage toward `μI`; scikit-learn's form (the paper's `2/N` terms dropped). `delta` falls to 0 as `T` grows when the true covariance is not spherical. |
| `ledoit_wolf_shrinkage(rows, target="single_factor", market=None, ddof=0) -> (cov, delta)` | Ledoit-Wolf 2003 single-index target with the optimal intensity (market = cross-sectional mean unless `market` is given); `constant_correlation` and `identity` forward to `portfolio.ledoit_wolf`. `ddof=1` multiplies the matrix by `T/(T-1)` (the intensity is unchanged). |
| `nearest_psd(cov, method="spectral", epsilon=0.0, backend="python")` | `spectral`: eigenvalue clipping (Frobenius-nearest PSD); `diag`: add `epsilon - λmin` to the diagonal; `higham`: nearest correlation matrix rescaled by the volatilities. |
| `nearest_correlation(corr, ..., backend="python")` | Higham alternating projections with Dykstra correction: unit diagonal, PSD. |
| `marchenko_pastur_edges(n_assets, n_obs, sigma2=1)`, `marchenko_pastur_pdf(x, ...)` | Edges `σ²(1∓√(N/T))²` and density of the sample-correlation eigenvalues of iid data. |
| `denoise_covariance(rows=None, *, cov=None, n_obs=None, method="constant", alpha=0.5, sigma2=None, backend="python") -> DenoisedCovariance` | Marchenko-Pastur denoising. The noise variance is fitted by Laloux's iteration unless `sigma2` is given. `constant` flattens noise eigenvalues to their mean; `target_shrink` rebuilds `C_s + α C_n + (1-α) diag(C_n)`. Result fields: `cov`, `corr`, `n_signal`, `sigma2`, `lambda_max`, `eigenvalues`. |
| `detone_covariance(cov, n_components=1, rescale=True, backend="python")` | Removes the market component(s) from the correlation matrix. The result is singular: use it for clustering, not inversion. |
| `gerber_covariance(rows, threshold=0.5, psd=True, backend="python")` | Gerber statistic (original variant): concordant vs discordant threshold exceedances; `psd=True` projects to the nearest correlation matrix. |
| `graphical_lasso(cov, alpha, max_iter=200, tol=1e-8) -> (W, Θ)` | Sparse inverse covariance by block coordinate descent; stdlib, `O(N⁴)` per sweep, intended for tens of assets. |
| `regime_adjusted_covariance(rows, halflife=30, regime_halflife=None, warmup=None) -> (cov, m²)` | EW covariance times the EW-averaged bias statistic of its own one-step forecasts (volatility-regime multiplier). |
| `estimate_covariance_ext(rows, method, **options)` | Dispatch over `COVARIANCE_METHODS_EXT`: `sample, ewma, ledoit_wolf, ledoit_wolf_identity, ledoit_wolf_single_factor, oas, semicovariance, denoised, detoned, gerber, graphical_lasso, regime_adjusted`.

**Names and scale.** `ledoit_wolf` shrinks towards the **constant-correlation** target, `ledoit_wolf_identity` towards a scaled identity (scikit-learn's `LedoitWolf` at `ddof=0`) and `ledoit_wolf_single_factor` towards the single-index target. Every built-in except `ewma` and `regime_adjusted` (normalised weighted averages) is on the unbiased `1/(T-1)` scale of `sample`: `ledoit_wolf*`, `oas` and `semicovariance` default their `ddof` option to 1 here, while the direct functions default to `ddof=0` (the `1/T` scale of the papers and of scikit-learn). Pass `ddof=0` through `options` to get the paper scale from the registry. |

**Eigen backend.** The eigen-cleaning functions (`nearest_psd`, `nearest_correlation`, `denoise_covariance`, `detone_covariance`, `gerber_covariance` with `psd=True`, and the spectral `seriation` / `schur_complementary`) take `backend="python"` (default) or `"numpy"`. The default is the standard-library Jacobi solver: deterministic and dependency-free, but `O(n^3)` per sweep and meant for up to about 100 assets. `backend="numpy"` runs the eigen-decomposition and the matrix recomposition through NumPy/LAPACK (imported lazily; `ImportError` names the `fast` extra if it is missing) and is the choice for hundreds of assets. Results agree with the Python path to about `1e-8`; an eigenvector's sign is arbitrary, so a spectral `seriation` order can come out reversed. `backend` is also accepted as an option by the `denoised` and `detoned` registry estimators.

Expected returns: `ew_mean(rows, span=None, halflife=None)` (pandas `ewm(adjust=True)` weights),
`capm_returns(rows, market, risk_free=0.0)` (per period, `rf + β(mean(m) - rf)`),
`james_stein_mean(rows, target="min_variance"|"grand_mean"|number)` (Jorion's Bayes-Stein weight).

```python
import random

from vietquant.portfolio.estimators import (
    estimate_covariance_ext, graphical_lasso, nearest_psd, regime_adjusted_covariance,
)
from vietquant.portfolio.covariance import sample_covariance

rng = random.Random(2)
rows = [[rng.gauss(0, 1) for _ in range(4)] for _ in range(300)]
cov = estimate_covariance_ext(rows, "denoised", denoise_method="constant")
fixed = nearest_psd([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
w, theta = graphical_lasso(sample_covariance(rows), alpha=0.1)
adjusted, multiplier = regime_adjusted_covariance(rows, halflife=20)
print(len(cov), round(multiplier, 2))
```

Limits / not modelled: the Gerber variant 2, MCD and the Scholes-Williams style lag adjustment for
thin trading are not implemented. Denoising fits `σ²` by a fixed-point iteration, not by López de
Prado's kernel fit. The graphical lasso is not meant for hundreds of assets.

## Priors (`priors.py`)

`entropy_pooling(scenarios, *, prior=None, names=None, mean_views=None, vol_views=None,
corr_views=None, custom=(), tol=1e-10, max_iter=200) -> EntropyPoolingResult`

Meucci's entropy pooling: the posterior scenario probabilities `q` minimise `KL(q‖p)` subject to the
views, solved on the dual by projected Newton. Views are linear in `q` and hold exactly:
`mean_views {asset: m}` gives `E[x]=m`; `vol_views {asset: σ}` gives `E[(x-c)²]=σ²` with the centre `c`
the mean view if present else the prior mean (so the posterior standard deviation is exactly `σ` when the
mean is pinned too); `corr_views {(i, j): ρ}` gives `E[(x_i-c_i)(x_j-c_j)]=ρσ_iσ_j`; `custom
[(vector, op, value)]` is any scenario statistic. A value may be a number or `("<=", v)` / `(">=", v)`.
No views returns the prior. Infeasible views raise `ValueError`. Result fields: `probabilities`, `kl`,
`effective_scenarios`, `mean`, `cov`, `residual`, `multipliers` (dual variables of the standardised
views), `iterations`.

`black_litterman_idzorek(cov, market_weights, views_p, views_q, confidences, *, risk_aversion=2.5,
tau=0.05)` sets the view variance to `Ω = (1-c)/c · τ pΣp'`. For one view the unconstrained
mean-variance weights `(risk_aversion·Σ)⁻¹ μ_post`, computed with the prior covariance `Σ`, are
exactly `w_mkt + c (w_100% - w_mkt)`; with the predictive `result.cov` they move slightly off that
line (`c = 0.7` in the two-asset example below, with `risk_aversion=2.5`: `[0.77377, 0.22623]`
instead of `[0.77628, 0.22372]`).
`c = 1` reproduces the view (`Pμ = Q`). This is the closed form
PyPortfolioOpt uses; Idzorek's iterative calibration is not implemented (not verified against the source) against the
original paper. Returns the `BlackLittermanResult` of `portfolio.black_litterman`.

`opinion_pooling(opinions, *, weights=None, prior=None, method="linear"|"log")` mixes probability
vectors over the same scenarios; leftover weight stays on the prior.

```python
import random

from vietquant.portfolio.priors import black_litterman_idzorek, entropy_pooling, opinion_pooling

rng = random.Random(3)
scen = [[rng.gauss(0, 0.01), rng.gauss(0, 0.02)] for _ in range(1000)]
post = entropy_pooling(scen, mean_views={0: 0.002}, vol_views={0: 0.012})
print(round(post.mean[0], 6), round(post.cov[0][0] ** 0.5, 6))   # 0.002 0.012

cov = [[0.04, 0.012], [0.012, 0.09]]
bl = black_litterman_idzorek(cov, [0.6, 0.4], [[1, -1]], [0.03], [0.7])
pooled = opinion_pooling([post.probabilities, [1 / 1000] * 1000], weights=[0.5, 0.5])
print(len(bl.mu), round(sum(pooled), 6))
```

Limits / not modelled: factor-stress priors (`stress_prior`) and Riskfolio's uncertainty sets are not
built; entropy pooling uses scenarios as given (no resampling) and the dual Newton solver is dense in
the number of views.

## Hierarchical allocation (`hierarchical.py`)

* `distance_matrix(rows, distance="pearson")`: `pearson | spearman | kendall` give `√((1-ρ)/2)`
  (rank based ones damp shared limit-up/limit-down days); `vi` is the normalised variation of
  information of binned returns; `dcorr` is `√(1-dCor)` (sign blind). Kendall and `dcorr` are `O(T²)`
  per pair.
* `linkage(dist, method)` (`single | complete | average | ward`) returns `Merge(left, right, height,
  size)` steps (ids `>= N` are earlier merges); Ward on Euclidean input matches scipy.
  `cut_tree(merges, n, k)`, `leaf_order(merges, n)`, `choose_n_clusters(dist, merges, "gap"|"silhouette",
  max_clusters)` (the gap rule is the largest jump between consecutive merge heights, our own
  definition), `cluster(rows, ...)` labels, `seriation(dist, "leaf"|"spectral", backend="python")`.
* `herc(rows, *, cov=None, measure="variance"|"cvar"|"mad", linkage_method="ward", distance="pearson",
  n_clusters="gap", max_clusters=None, clusters=None, alpha=0.05, names=None) -> Allocation`:
  naive risk parity `w ∝ 1/risk` inside clusters, then bottom-up over the dendrogram a node's children
  get `1 - R_L/(R_L+R_R)` and `1 - R_R/(R_L+R_R)` of the node's weight, `R` the risk of the child
  portfolio (`variance` uses the portfolio variance, `cvar` the historical expected shortfall at
  `1-alpha`, `mad` the mean absolute deviation). For two uncorrelated clusters this is exactly
  `w_A = V_B/(V_A+V_B)` on A's inverse-volatility portfolio.
* `nco(rows, *, cov=None, mu=None, inner="min_variance", outer="min_variance", ...) -> Allocation`:
  López de Prado's NCO with hierarchical clusters; `inner`/`outer` are any name of
  `portfolio.OPTIMIZERS`. On a block-diagonal covariance whose blocks are the clusters it equals the
  exact global minimum-variance portfolio.
* `schur_complementary(cov, gamma=0.5, *, order="leaf"|"spectral"|permutation, ..., backend="python") -> Allocation`:
  recursive bisection on blocks augmented by `A - γ B D⁻¹ B'`. `γ = 0` is inverse-variance (HRP-like)
  bisection; any `γ` gives inverse-variance weights for a diagonal covariance. This is our own
  recursion after Cottonet and Cardinal (not verified against the source); `γ = 1` is not exactly minimum variance.
* `clusters=` (all allocators) takes sector labels per asset, a `name -> label` mapping or a list of
  index lists, replacing the data-driven cut (banks, real estate, securities, VN30 groups).

```python
import random

from vietquant.portfolio.hierarchical import herc, nco, schur_complementary

rng = random.Random(4)
rows = []
for _ in range(400):
    a, b = rng.gauss(0, 1), rng.gauss(0, 1)
    rows.append([a + rng.gauss(0, .5), a + rng.gauss(0, .5), b + rng.gauss(0, .5), b + rng.gauss(0, .5)])
names = ["ACB", "VCB", "SSI", "VND"]
print(herc(rows, n_clusters=2, names=names).as_dict())
print(nco(rows, n_clusters=2, names=names).as_dict())
sectors = {"ACB": "bank", "VCB": "bank", "SSI": "broker", "VND": "broker"}
print(herc(rows, clusters=sectors, measure="cvar", names=names).as_dict())
```

Limits / not modelled: allocators are long-only, fully invested and take no bounds; `O(N³)`
agglomeration is meant for up to a few hundred assets; ONC (k-means) clustering and Riskfolio's
two-diff gap statistic are not implemented.
