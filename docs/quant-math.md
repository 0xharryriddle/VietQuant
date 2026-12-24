# Quantitative mathematics

This is the landing page for the quantitative-mathematics modules: option pricing and volatility models, exotic and FX options, fixed income and rates, credit risk, market-risk validation, time-series models, high-frequency econometrics, point processes, optimal quoting and execution, statistical arbitrage, dependence and extreme values, and the numerical core they share. Every module is pure Python (standard library only) and importable without an extra; none of them needs NumPy or SciPy at run time.

They are research kits with known answers, not a risk system. There is no market data in the package, calibration is demonstrated on synthetic quotes, and nothing here is live execution. Each guide says what it validates against and what it leaves out; this page collects the evidence and the limits in one place, and ends with the Vietnam market facts that decide which of these tools apply.

## Areas, modules and guides

| Area | Module | Guide | Headline models |
|---|---|---|---|
| Numerical core | `vietquant.numerics` | [Numerical core](numerics.md) | Brent and safeguarded Newton, LU/Cholesky/QR/Jacobi, radix-2 and Bluestein FFT, adaptive Gauss–Kronrod, Levenberg–Marquardt with bounds, Dawson/`erfi`, Sobol/Halton, Brownian bridge, reverse-mode AD |
| Fourier pricing | `vietquant.derivatives` (`fourier`, `heston`) | [Volatility models and option pricing](volatility-models.md) | COS, Carr–Madan and Lewis pricers for Black–Scholes, Merton, Kou, Heston, Bates, Variance Gamma, NIG and CGMY; Heston calibration and QE simulation |
| Smile and local volatility | `vietquant.derivatives` (`smile`, `sabr`, `localvol`), `vietquant.numerics.pde` | [Volatility models and option pricing](volatility-models.md) | Raw SVI and SSVI with butterfly and calendar checks, Hagan SABR, Dupire local volatility, Crank–Nicolson PDE for European, American and barrier options |
| Monte Carlo and Greeks | `vietquant.derivatives.montecarlo`, `vietquant.numerics` (`sobol`, `aad`) | [Volatility models and option pricing](volatility-models.md) | Quasi-Monte Carlo with Brownian bridge, Asian, barrier and basket pricers with control variates, pathwise, likelihood-ratio and adjoint Greeks, multilevel Monte Carlo |
| Rough volatility | `vietquant.derivatives.rough_heston`, `vietquant.synth.fbm` | [Volatility models](volatility-models.md) (rough Heston), [High-frequency econometrics](high-frequency-econometrics.md) (fractional Brownian motion, Hurst) | Rough Heston characteristic function (fractional Riccati), exact fractional Gaussian noise, Whittle Hurst estimator |
| High-frequency econometrics | `vietquant.stats` (`realized`, `jumps`) | [High-frequency econometrics and order flow](high-frequency-econometrics.md) | Realized variance, semivariance, bipower variation, two-scale and multi-scale variance, realized kernel, pre-averaging, Hayashi–Yoshida covariance, BNS, Lee–Mykland, AJ and ABD jump tests |
| Point processes | `vietquant.pointprocess` | [High-frequency econometrics and order flow](high-frequency-econometrics.md) | Exponential, multi-exponential and power-law Hawkes, multivariate Hawkes, MLE and EM, time-rescaling goodness of fit, branching-ratio report |
| Market making and execution | `vietquant.optimal` | [Market making and execution](market-making-and-execution.md) | Guéant–Lehalle–Fernandez-Tapia and Cartea–Jaimungal–Penalva quoting, micro-price, Cont–de Larrard queue model, Almgren–Chriss, Obizhaeva–Wang, Gatheral–Schied–Slynko, square-root impact, propagator fit, inventory HJB |
| Statistical arbitrage | `vietquant.stats` (`cointegration`, `kalman`, `meanreversion`) | [Statistical arbitrage, dependence and tail risk](statistical-arbitrage.md) | Engle–Granger, Johansen and VECM, Kalman filter/smoother/EM and dynamic hedge, OU maximum likelihood, Bertram and Leung–Li thresholds, Avellaneda–Lee s-scores |
| Dependence and extremes | `vietquant.stats` (`copulas`, `evt`) | [Statistical arbitrage, dependence and tail risk](statistical-arbitrage.md) | Gaussian, t, Clayton, Gumbel, Frank, Joe copulas with rotations, fitting and selection, copula pairs signals; GPD/POT VaR and ES, Hill, GEV, conditional EVT |
| Path signatures | `vietquant.features.signature` | [Statistical arbitrage, dependence and tail risk](statistical-arbitrage.md) | Signature, log-signature and expected signature as ML features, Lévy area, lead-lag and time augmentation |
| Fixed income and rates | `vietquant.rates` | [Fixed income and rates](fixed-income.md) | Bond price, yield, duration, convexity and day counts; zero curves with bootstrapping, Nelson–Siegel and Svensson fits and key-rate durations; swaps and FRAs; Black-76 and Bachelier caps, floors and swaptions; Vasicek, Cox–Ingersoll–Ross and Hull–White with exact simulation and maximum-likelihood calibration |
| Credit risk | `vietquant.credit` | [Credit risk](credit-risk.md) | Merton and Black–Cox structural models and distance to default; hazard curves bootstrapped from CDS spreads and CDS pricing; the Vasicek one-factor portfolio model, the Basel IRB capital formula and copula loss simulation; exposure profiles and unilateral CVA |
| Market risk validation and liquidity | `vietquant.risk` | [Market risk validation and liquidity](market-risk.md) | VaR backtests (Kupiec, Christoffersen, duration, dynamic quantile, Basel traffic light), expected-shortfall backtests (Acerbi–Székely, McNeil–Frey), pinball and Fissler–Ziegel scores with forecast comparison, spread-adjusted and horizon-adjusted liquidity VaR |
| Exotic options, FX and forwards | `vietquant.derivatives` (`exotics`, `fx`, `forwards`) | [Exotic options, FX and forwards](exotic-options.md) | Closed-form barrier, digital, touch, lookback, Asian, chooser, forward-start, exchange, spread and power options; Garman–Kohlhagen, FX delta conventions, a three-point smile and quantos; cost-of-carry forwards, implied repo rates and arbitrage bounds |
| Time-series models | `vietquant.stats` (`arima`, `varmodel`, `unitroot`) | [Time-series models](time-series.md) | Exact-likelihood ARMA and ARIMA with forecasts and order selection; VAR(p) with lag selection, Granger tests, impulse responses and variance decompositions; KPSS, Phillips–Perron and Zivot–Andrews tests |

Names are exported from the package roots (`vietquant.derivatives`, `vietquant.stats`, `vietquant.pointprocess`, `vietquant.optimal`, `vietquant.synth`, `vietquant.features`, `vietquant.numerics`, `vietquant.rates`, `vietquant.credit`, `vietquant.risk`). The existing [derivatives pricing](derivatives.md) guide (Black–Scholes, implied volatility, trees, Longstaff–Schwartz) and the [synthetic markets](synth.md) guide are the foundation these extend.

A quick check that the reference values below are reproducible (run on this repository):

```python
from vietquant.derivatives import HestonModel, cos_price, sabr_lognormal_vol
from vietquant.optimal import glft_asymptotic

m = HestonModel(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
print(f"{m.price(100.0, 100.0, 1.0, 0.0, 0.0, 'call'):.9f}", f"{cos_price(m, 100.0, [100.0], 1.0)[0]:.9f}")
g = glft_asymptotic(a=2.986162360812285, k=0.04235741115084049, gamma=0.05, sigma=10.69, delta=1.0, xi=0.05)
print(g.half_spread, g.skew)
print(sabr_lognormal_vol(100.0, 100.0, 1.0, 0.2, 1.0, -0.3, 0.4))
```

```text
5.785155434 5.785155434
20.47208533844371 9.76326865029227
0.20110666666666668
```

## How it is validated

Every module has a test file whose expected values come from a source named in the test: a published table, a closed form, a hand derivation, or a frozen output of a reference library. The reference libraries were installed in throwaway environments for the check; they are not dependencies of VietQuant, and the tests do not import them. This table gives one or two headline oracles per area. The guides list the rest.

| Area | Oracle | Expected | Result |
|---|---|---|---|
| Heston (COS, Lewis, Carr–Madan) | Fang–Oosterlee 2008 Table 3, S=K=100, T=1 | paper prints 5.785155450 | 5.785155434. QuantLib 1.44 `AnalyticHestonEngine` gives 5.785155434376, so the paper's last digits are 1.6e-8 high. Against QuantLib over 40 random cases: COS 2.3e-11, Lewis 1.3e-11, Carr–Madan 9.9e-10. |
| Bates | QuantLib 1.44 `BatesEngine`, 20 random cases | — | COS 9.4e-12, Lewis 6.3e-11, Carr–Madan 9.6e-10 |
| Variance Gamma, CGMY | Fang–Oosterlee Tables 7–10 | VG T=1 K=90: 19.099354724; CGMY Y=0.5: 19.812948843; Y=1.5: 49.790905469; Y=1.98: 99.999905510 | errors 2e-10, 1.2e-10, 4.8e-10, 6e-11. VG T=0.1 (10.993703187) is within about 3e-9 at n=2¹⁴. The CGMY rows are an independent check through Lewis only, since the paper's references come from COS itself. |
| SABR | QuantLib 1.44 `sabrVolatility`, 5 parameter sets × 10 strikes | — | 1.8e-14 |
| American put, PDE | QuantLib 1.44 finite differences (2000×2000), S=36, K=40, σ=0.2, T=1 | 4.486452 | 4.48650 (5e-5). Barrier options against QuantLib's analytic engine: 8e-6 to 2e-4. |
| SVI no-arbitrage | Gatheral–Jacquier 2014 §5.1 counterexample (Vogt) | satisfies parameter bounds yet violates the butterfly condition | `svi_arbitrage_report` flags it; minimum `g(k)` is −0.03286 near k = 0.88 |
| Sobol and Halton | `scipy.stats.qmc` 1.17.1 | exact | identical for dimensions 1–256 (64 points and point 1000 via `skip`); Halton identical |
| Asian and barrier closed forms | QuantLib 1.44 analytic engines, 96 cases each | — | discrete and continuous geometric Asian 2.8e-14 and 1.1e-13; barrier knock-outs 3.2e-14. Haug (1997) continuous geometric Asian put 4.69222 vs 4.692221. |
| Arithmetic Asian by QMC | QuantLib `MCDiscreteArithmeticAPEngine`, 400k paths | 6.10612 ± 0.00055 | 6.10627 ± 0.00058 with 8192 quasi-random paths and the Kemna–Vorst control variate |
| Rough Heston | arXiv:2508.15080 Table 1, ATM call, T=1/252, H=0.12 | 5.0111443104e-3 | relative error 3e-6 (put at K=0.975: 5e-4; far-OTM strikes tested with absolute tolerances) |
| Realized measures | R `highfrequency` 1.0.3: `rRVar`, `rSVar`, `rMinRVar`, `rMedRVar`, `rTPQuar`, `rMedRQuar`, `rMinRQuar` | — | relative difference ≤ 1e-10. `rBPCov` matches to 1e-10 with `small_sample=False` (R omits the n/(n−1) factor). |
| Lee–Mykland | Lee and Mykland (2008) window table and threshold | K = 16, 78, 110, 156, 270 for 1, 24, 48, 96, 288 observations per day; β\*(1%) = 4.6001 | same K; 4.600149 |
| Hawkes | `hawkeslib` 0.2.2 log-likelihood, 5 events, μ=0.4, n=0.5, β=1.5 | −6.641214650190718 | within 1e-10 (test tolerance). Bivariate: −10.233283428267303. At a fitted optimum on 2371 events the difference is 1.3e-10. |
| GLFT market making | hftbacktest tutorial, A=2.986162360812285, k=0.04235741115084049, γ=0.05, σ=10.69 | half-spread 20.47208533844371, skew 9.76326865029227 | exact to all printed digits |
| Almgren–Chriss | Almgren–Chriss (2000) §3.4 and independent solves | κ ≈ 0.6 per day at λ=1e-6 | 0.6071 (test tolerance 0.01); holdings against a tridiagonal stationarity solve to 1e-10 and against SciPy BFGS to 2.3e-8 |
| Johansen | statsmodels 0.15.0 `coint_johansen`, 3 variables, 250 observations | — | statistics 3.3e-13, eigenvalues 6e-16, critical values identical; VECM log-likelihoods 2e-12 |
| Engle–Granger | statsmodels `coint` | — | statistic, p-value and critical values to 7.7e-12 |
| Kalman | statsmodels `MLEModel.smooth`, pykalman `em` | — | log-likelihood and smoothed moments 1.1e-14; EM variances 6.3e-16 |
| Bertram thresholds | Paper's equations solved independently with SciPy | optimal entry −0.07265374181233257 (κ=2, σ=0.5, θ=0.1, cost 0.05) | −0.07265374181233253 |
| Copulas | pyvinecopulib 1.0.1, 18 family/rotation combinations at 6 points | — | pdf relative 1.1e-14, h-functions 4e-15, Kendall τ 7.8e-12 |
| EVT, GPD/POT | Seeded synthetic sample (109 GPD excesses, ξ=0.5, β=7, n=2000); R `optim` Nelder–Mead (reltol 1e-15), `evd` `fpot`, scipy `genpareto.fit` | ξ = 0.4280038460, β = 6.7006639729, log-likelihood −362.9929434; SEs 0.15729770, 1.20308197 | 0.4280038211, 6.7006642858, −362.9929434; SEs 0.1573012, 1.2030888. VaR/ES against `evir` `riskmeasures` agree to 1e-3 relative (99%) and 2e-3 (99.9%); `evir`'s optimiser stops short of the optimum. |
| EVT, GEV | Seeded synthetic sample (65 maxima, μ=3.87, σ=0.2, ξ=−0.05); `ismev` `gev.fit` and scipy `genextreme.fit` | μ=3.84749389, σ=0.19092650, ξ=0.08909083, log-likelihood 1.5609366; 100-year level 4.9330867 | 3.84749399, 0.19092593, 0.08909890, 1.5609366; 4.9331051; SEs ≤ 3e-6 |
| Path signatures | `iisignature` 0.24, `esig` 1.0.0 | — | signatures to 6e-15 (depths 3–4, d = 1–4), tensor log-signature 7e-15; `esig` 9e-16 |
| Bonds, curves, rate options and short-rate models | QuantLib 1.44 (`BondFunctions`, `ZeroCurve` with `DiscountingBondEngine`, `blackFormula`, `bachelierBlackFormula`, `Vasicek`, `CoxIngersollRoss`, `HullWhite`, `JamshidianSwaptionEngine`, day counters); scipy 1.18.1 `ncx2` | — | bond price, durations and convexity 1e-10; day counts 1e-15 on seven date pairs; Jamshidian swaptions 4e-9. Nelson–Siegel and Svensson fits, key-rate durations and the calibrations are checked by identities, recovery and Monte Carlo only. |
| Credit | QuantLib 1.44 CDS engine (with Richardson extrapolation of the time step); the BCBS explanatory note of July 2005 for the IRB formulas; Table 1 of Basel Framework CRE99 | — | hand calculation for PD 1%, LGD 45%, M = 2.5 matches to 1e-10; see the guide for each tolerance. The textbook examples in the guide are checked by arithmetic, not against the book. |
| VaR and ES backtests, scores | R `rugarch` 1.5.6 and `GAS` 0.4.3; the answer key of Jorion's *Value at Risk* (ch. 6 ex. 10); BCBS (1996) Tables 1 and 2; Acerbi and Székely (2014) Table 4 | LR_uc = 3.498, LR_ind = 25.837; Z2 5% threshold −0.70 | 3.498 and 25.837; simulated threshold −0.715 (2000 paths, seed 3). `LVaRTable.diversified_lvar` is this library's own approximation. |
| Exotic options, FX | QuantLib 1.44 analytic engines (barrier, digital, touch, lookback, Lévy Asian, chooser, forward start, Margrabe, Kirk, Garman–Kohlhagen, quanto) | — | 1e-11 or better, except one Asian case at 1e-8. The delayed-start Asian and the three-point FX smile have identities and Monte Carlo only. |
| ARIMA, VAR, unit-root tests | statsmodels 0.15.0 (`ARIMA`, `VAR`, `kpss`, `zivot_andrews`), arch 9.0.0 (`PhillipsPerron`), R 4.6.2 `arima(method="CSS")`, numpy 2.5.5 `eigvals` | — | ARMA parameters 1e-5 and log-likelihood 4e-11 relative; VAR 1e-13; KPSS 5e-16; Phillips–Perron 2e-13; Zivot–Andrews 8e-12. Integrated models are compared at 1e-4 because statsmodels uses an approximate diffuse prior. |
| Numerical core | Closed forms, the O(n²) DFT definition, the (−1, 2, −1) eigenvalues, Abramowitz–Stegun Dawson values | — | see [Numerical core](numerics.md#validation) |

Where an oracle did not hold as first stated, the reports said so and the tests pin the cause:

- **Heston, Fang–Oosterlee.** The paper's printed 5.785155450 differs from QuantLib by 1.6e-8; the tests pin both values.
- **EVT VaR and ES.** The `evir` figures differ from this implementation at the 1e-3 level (for example VaR99 26.6896518 against 26.6926 on the synthetic sample) because `evir`'s optimiser stops short of the optimum. The maximum-likelihood fit matches the tightly converged R fit; the tests pin `evir`'s numbers with a relative tolerance. The in-repo EVT tests use seeded synthetic samples, not the published datasets. Outside the repository, the code was also run on the Danish fire losses and the Port Pirie sea levels and reproduced the published results (Danish ξ = 0.4970, β = 6.975, VaR99 27.29, ES99 58.24; Port Pirie μ = 3.87475, σ = 0.19804, ξ = −0.0501, 100-year level 4.688); those runs are not tests and the data are not in the repository.
- **Leung–Li stop-loss.** The thresholds printed in Leung and Li's Figure 7 (b_L = 0.5570, d_L = 0.4978 for θ=0.5388, μ=16.6677, σ=0.1599, r=c=0.05) were **not reproduced**: this code gives b_L = 0.5673. The solver is validated instead against an independent finite-difference free-boundary solver, a Monte Carlo of the strategy and the value-matching and smooth-pasting conditions.
- **Optimal execution.** The paper gives numbers only for λ=1e-6 and approximate positions in its Figure 1, so the λ=2e-6 efficient-frontier point is checked within 5% of the figure and against SciPy, not against a published table.
- **Cont–de Larrard.** The paper publishes no tables for its Proposition 2, so the model is checked by identities, Monte Carlo and SciPy quadrature.
- **R `highfrequency` conventions.** Some functions differ from the published estimators and from this code by documented conventions (the n/(n−1) factor in bipower variation and the BNS test; a different kernel lag convention in `rKernelCov`; truncation in `AJjumpTest`). The reports reproduce R's numbers from R's own ingredients; the differences are by design, not errors.

Run an area's tests with `uv run --locked --no-sync pytest tests/test_<module>.py -q`; each group of test files in this area ran in 0.9 s to 5.4 s in the recorded runs.

## Independent review

Two independent reviewers read the code: one the numerics and derivatives (2 high, 5 medium and 5 low findings), the other the statistics, point-process, optimal-control and execution code (4 high, 13 medium and several low findings). That is 4 + 2 high and 13 + 5 medium issues in total. Every confirmed finding was fixed and has a regression test. The high-severity ones:

- **Heston COS range check** widened the range when the series simply had too few terms, so Heston at long maturity (T of 2 and more) or high vol-of-vol raised `ValueError` or `OverflowError`, and calibration aborted on such trial points. Now only `n` doubles until the series converges; calibration penalises a failing trial point instead of aborting.
- **Levenberg–Marquardt damping** grew with the square of the problem's scale and could report convergence at the starting point for residuals around 1e8. Damping is now dimensionless.
- **Hawkes `expected_count`** returned NaN for stiff sum-of-exponentials and power-law models over a trading day of seconds.
- **Micro-price symmetrisation** put mirrored transitions in the wrong bucket when the imbalance sat on a bucket edge (integer lot sizes do), giving non-monotone adjustments.
- **Lee–Mykland default window** used the total number of returns instead of observations per day. It now takes `obs_per_day`, and a window that no segment can hold raises a clear error.
- **Student-t copula CDF** returned about 0 for very large degrees of freedom; it now converges to the Gaussian value, and an infinite `nu` is rejected for the t copula.

The medium and low findings included the Heston and Bates cumulants beyond the moment-explosion radius, quasi-Monte Carlo confidence intervals (now Student-t with `n_rep − 1` degrees of freedom), AAD silently mixing variables from different tapes (now a `ValueError`), the American PDE boundary value, the Kalman smoothed z-score variance, tied timestamps in Hawkes likelihoods, session-crossing transitions in the micro-price fit and in previous-tick covariance, Clayton copula overflow at large θ, the GEV fit accepting ξ ≤ −1, `gpd_loglik` outside its support, and OU maximum likelihood on a large level shift.

The fixed-income, credit, market-risk, exotic-option and time-series modules had a second review by three reviewers, each with its own scripts and outside oracles (QuantLib 1.44, scipy, statsmodels, arch, mpmath): 1 high, 8 medium and 13 low findings. Every finding was fixed and has a regression test. The main ones:

- **Svensson fit (high).** The fit reordered its two decay parameters after the optimiser finished, which changes the curve, so the returned parameters did not match the reported error (2.9e-3 against 1.2e-6 on the reviewer's data). The reordering is removed and both orderings are seeded.
- **Duration backtest.** With one complete spell between violations the Weibull likelihood has no maximum, and the p-value came from the search bound: independent violations were rejected 21% of the time at the 5% level. The test now needs two complete spells and an interior fit; the remaining small-sample excess is stated in the [market risk guide](market-risk.md).
- **Basel IRB capital** exploded and then turned negative for a PD below about 2.9e-6, where the maturity adjustment has a pole. Such inputs are now refused.
- **Non-central chi-square CDF** lost accuracy as the non-centrality grew (2e-10 at 1e6). It is rewritten and measured at 1.9e-15 or better against 60-digit mpmath values.
- **ARMA maximum likelihood** could stay on the invertibility boundary where the starting estimate left it and report convergence; **VAR** estimates changed when a constant was added to the series, because the regressors were not centred or scaled.
- **FX smile** lookup failed at its own at-the-money strike for some symmetric smiles.

## Known limitations

Aggregated from the implementation reports after the review fixes. The guides repeat the ones relevant to each module.

**General**

- Pure Python, dense linear algebra, O(n³). Sized for calibration, not bulk data ([Numerical core](numerics.md#limits)).
- Simulation and model results are not live execution. Calibrations run on synthetic quotes only; there is no market data in the repository.
- Several estimators and smoothers look ahead by construction (Kalman smoother, EM variances and so the default `dynamic_hedge` outputs, whole-sample GARCH/GPD in `conditional_evt` paths). The guides label which outputs are causal.

**Pricing and volatility**

- COS accuracy is about 1e-10 relative to the strike. Heavy-tailed or long-maturity grids can be large (T=5 Heston needs n=32768) and a grid that would need `exp(b)` beyond 700 (for example T=30, σ=3) raises `ValueError`. Cusped densities (Variance Gamma at short maturity) converge only algebraically in the number of terms. `lewis_price` can exhaust its quadrature budget on short-maturity VG and raises `QuadratureError`.
- The Heston `(kappa, sigma)` pair is nearly degenerate on few quotes. The QE scheme raises `ValueError` if the step is too large for its martingale correction.
- The PDE solver is second order but with a large constant (about 800×400 points for 1e-4 on a 100/105 call). PDE barriers are continuously monitored; knock-in is by parity, European only, with no rebate.
- `svi_arbitrage_report` scans the butterfly condition on a grid (default log-moneyness −3 to 3); a fitted slice can still violate it between quotes. `jump_wings_to_raw` raises `ValueError` for a symmetric slice (ρ = 0, m = 0), where `a` and σ are not identified. SSVI and SVI surfaces interpolate linearly in maturity, so the Dupire time derivative is piecewise constant. Hagan's SABR expansion can give negative densities at low strikes and long maturities; the arbitrage-free 2014 form is not implemented.
- Rough Heston: Adams cost is O(steps²) per frequency, the default Fourier cut-off `u_max=200` is not converged for short maturities, small H or far-OTM strikes, and the Padé approximation is only accurate to about 5e-3 on prices of 5–20 at order 5, so use Adams for reference prices.
- Monte Carlo: Sobol needs at most 256 dimensions (assets × steps); `scramble="owen"` is Matoušek linear plus shift, not nested Owen scrambling; the control-variate coefficient is estimated in-sample (O(1/n) bias); pathwise Greeks need almost-everywhere differentiable payoffs; Greeks cover single-asset GBM European and arithmetic Asian only; the barrier closed form covers knock-outs only; multilevel Monte Carlo covers European and trapezoid-Asian payoffs with Euler, and its stopping rule targets the RMSE without guaranteeing it on a single run.

**High-frequency econometrics and point processes**

- Noise-variance estimators assume i.i.d. noise; for tick-bounce noise on a one-tick-spread contract use the autocovariance option or pass `omega2` and `iq`. Lee–Mykland is over-sized for short windows (17% and 7.7% rejections at nominal 5% for windows 50 and 100). The realized kernel carries a small positive bias (+2.8% in the 1000-tick test) and uses the weights k(h/(H+1)), so it differs from R's `rKernelCov` by convention; pre-averaging can go negative on very short segments. There is no pairwise or positive-semi-definite multivariate noise-robust covariance and no intraday-seasonality estimator.
- Hawkes: EM ignores right-censoring of the last events, so its fixed point differs slightly from the MLE and it is slow near branching ratio 1. KS p-values are exact only for n ≤ 140 and conservative when parameters are estimated from the same data (use the bootstrap). All estimators start from an empty history. Multivariate fits support the exponential kernel only. The power-law and multi-exponential fits are smoke-tested and weakly identified.
- Fractional Gaussian noise: the aggregated-variance Hurst estimator is noisy in short samples; the Davies–Harte fallback is only exercised by a monkeypatched test.

**Market making and execution**

- Exact GLFT is the CARA case only, with a symmetric inventory range (no long-only variant); Cartea–Jaimungal–Penalva uses constant drift and one κ per side. The micro-price fit is in-sample; pass `segments=` so no transition crosses a session or lunch gap, and fit within one price band because a single `tick` is wrong across tick-ladder boundaries. The Cont–de Larrard closed form covers balanced flow only, and the queue-reactive simulator is a constant one-tick-spread version with illustrative, uncalibrated intensities.
- Inventory HJB is first-order upwind with a large error constant (about 14% at dq=0.25 on the test problem); too-tight control bounds silently clip the optimum. The Cartea–Jaimungal order-flow terms use a deterministic expected flow; the Markov-chain flow terms are not implemented. Propagator fitting truncates at the measured correlation lag and g0 and l0 are weakly identified. Almgren–Chriss variance is a right-endpoint sum that converges at O(1/N) (about 2% off at N=200). `round_schedule_vn` splits children at the 500,000-share HOSE cap and drops zero-lot children, so its output length differs from its input.

**Statistical arbitrage, dependence and tails**

- Johansen critical values are asymptotic; finite-sample size is above nominal (9.5% for 3 variables at 250 observations, case "uc"). The "rc" and "rt" tables come from Osterwald-Lenum (1992), slightly low against MacKinnon–Haug–Michelis (1999). Phillips–Ouliaris is not implemented.
- `dynamic_hedge` needs a prior variance matching the data scale and loses precision above about 1e9. EM variances use the whole sample; pass `state_var` and `obs_var` for a strictly causal run. `bertram_optimal_sharpe` needs a positive risk-free rate. Leung–Li returns no stop-loss entry interval when no entry is profitable, and raises when the stop is at or above L\*. Avellaneda–Lee is one asset at a time.
- Copula standard errors ignore margin estimation. Multivariate normal and t CDFs for d ≥ 3 are Monte Carlo with a returned 3σ error. `bvt_cdf` returns the Gaussian value for ν ≥ 1e7. `tail_dependence` reports only the lower-left and upper-right corners, so the 90° and 270° rotations show zero. Marshall–Olkin sampling is Clayton and Gumbel only.
- `fit_gpd` scans a profile likelihood restricted to ξ > −1; standard errors are NaN for ξ ≤ −0.5 under expected information. `fit_gev` never returns ξ ≤ −1 and flags a boundary fit with `converged=False`. VaR/ES differ from `evir` at the 1e-3 level for the optimiser reason above. Log-signatures use Lyndon-word coordinates, not `iisignature`'s default Hall basis.

## Vietnam notes

These are facts about the market that decide which tools are useful. The VN30F figures come from the HOSE trading regulations (April 2025) and the VN30 futures contract specification; the repository's [market rules](markets.md) encode them and cite their sources.

Sources: [HOSE trading regulations, April 2025 (PDF)](https://static2.vietstock.vn/vietstock/2025/4/29/20250429_20250429___hose___trading_regulations_on_hose.pdf); [VN30F contract specification (PHS)](https://www.phs.vn/en/products/vn-30-index-future-contract/19).

- **VN30F.** Multiplier VND 100,000 per index point; tick 0.1 point. Daily price limit ±7% of the reference price (the previous daily settlement price or a theoretical price). Order size cap 500 contracts. Listed expiries are the current month, the next month and the next two quarterly months. The last trading day is the third Thursday of the contract month; settlement is in cash. The final settlement price is the mean of the index over the last 30 minutes (15 minutes of continuous trading and the 15-minute closing session) after discarding the 3 highest and 3 lowest continuous-session values; this trimmed mean makes the contract diverge from the index near expiry. Trading opens 15 minutes before the cash market and closes with it.
- **HOSE sessions.** Opening call auction 09:00–09:15, continuous trading 09:15–11:30 and 13:00–14:30, closing call auction 14:30–14:45. The lunch gap and the two auctions break any continuous-time estimator: split the data into sessions (`session_segments` in [High-frequency econometrics](high-frequency-econometrics.md)) and never let a return, lag or window cross a gap.
- **Tick ladder.** HOSE stocks: 10 VND below 10,000 VND, 50 VND from 10,000 to 49,950 VND, 100 VND from 50,000 VND. ETFs and covered warrants: 10 VND at every price.
- **Price bands.** HOSE ±7% (±20% on the first trading day), HNX ±10% (its shares traded until 2026-12-23, then moved to HOSE), UPCoM ±15%. The ceiling is rounded down and the floor rounded up to the tick; if either equals the reference price it is widened by one tick.
- **Covered warrants.** Only call warrants may be issued. The price limits follow the underlying: ceiling = reference_cw + (ceiling_u − reference_u)/N and floor = reference_cw − (reference_u − floor_u)/N, where N is the number of warrants per share, with a floor at or below zero replaced by one tick. A European cash-settled warrant is worth the Black–Scholes price divided by N. With a 10 VND tick on warrants priced at a few hundred to a few thousand VND, one tick is a visible fraction of the price, which limits how precisely an implied volatility can be read from a quote.
- **No listed options.** There are no exchange-listed index or equity options, only covered warrants. There is therefore no market smile feed: the SVI, SSVI and SABR tools in [Volatility models](volatility-models.md) calibrate to issuer or warrant-implied volatilities, which are few and noisy, so prefer a parsimonious SSVI over free per-maturity slices.
- **Short selling.** Short selling of cash equities is restricted: short selling, securities lending and T+0 are only under study by the Ministry of Finance and are not law, so the repository's rulebooks leave them out (`scenario_rulebook` provides clearly labelled what-if books). A statistical-arbitrage short leg therefore effectively means VN30F; see [Statistical arbitrage](statistical-arbitrage.md).
- **Large tick.** The VN30F spread is almost always one tick, 0.1 point or about 0.6 basis points at an index near 1,600. This favours imbalance, micro-price, queue and Hawkes models over diffusion-style quoting; see [Market making and execution](market-making-and-execution.md) and [High-frequency econometrics](high-frequency-econometrics.md).

Two statements were not read from the sources above: the HNX and UPCoM band percentages (the repository's profiles use ±10% and ±15%, and [market rules](markets.md) records the UPCoM change date as unverified) and the absence of listed options. Confirm both before relying on them.
