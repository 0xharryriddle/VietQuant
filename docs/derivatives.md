# Derivatives pricing

`vietquant.derivatives` holds the reference option pricers that the derivative environments in [`vietquant.rl`](rl.md) are judged against: Black–Scholes–Merton, Merton jump diffusion, Cox–Ross–Rubinstein binomial trees and Longstaff–Schwartz least-squares Monte Carlo. It is pure Python (standard library only), so `import vietquant.derivatives` needs no extra. It is a library of known answers for research and testing, not a market-data or risk system, and it builds no curves. This page covers the vanilla pricers of `vietquant.derivatives.pricing`; the same package also holds exotic, FX and forward pricers ([Exotic options, FX and forwards](exotic-options.md)) and Fourier, Heston, SVI/SSVI, SABR, local-volatility, Monte Carlo and rough Heston tools ([Volatility models and option pricing](volatility-models.md)).

Conventions: `kind` is `"call"` or `"put"`, rates `r` and dividend yields `q` are continuously compounded annual numbers, `t` is years to maturity, `sigma` is annualised volatility. Price paths are path-major lists, `paths[i][j]` with `j = 0` the initial value, exactly as `vietquant.synth` produces them.

All snippets below were run on this repository; the printed values are what they returned.

## Black–Scholes and implied volatility

```python
from vietquant.derivatives import bs_delta, bs_gamma, bs_price, bs_vega, implied_vol

S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.03, 0.2
print(round(bs_price(S, K, T, R, SIG, kind="call"), 4), round(bs_price(S, K, T, R, SIG, kind="put"), 4))
print(round(bs_delta(S, K, T, R, SIG), 4), round(bs_gamma(S, K, T, R, SIG), 5), round(bs_vega(S, K, T, R, SIG), 4))

c = bs_price(S, K, T, R, SIG)
print(round(implied_vol(c, S, K, T, R), 10))
print(round(implied_vol(bs_price(S, 110, 0.5, R, 0.35, kind="put"), S, 110, 0.5, R, kind="put"), 10))
```

```text
9.4134 6.458
0.5987 0.01933 38.6668
0.2
0.35
```

| Function | Returns |
|---|---|
| `bs_price(s, k, t, r, sigma, q=0, kind="call")` | European price. At `t = 0` or `sigma = 0` it is the discounted intrinsic value of the forward. |
| `bs_delta`, `bs_gamma`, `bs_vega` | `dV/dS`, `d²V/dS²` and `dV/dσ` (per unit of volatility, not per percentage point). |
| `implied_vol(price, s, k, t, r, q=0, kind="call", tol=1e-12, max_iter=200)` | Newton–Raphson inside a shrinking bracket with bisection as a fallback, so it converges for any price inside the no-arbitrage bounds. `tol` is relative to the time value (price minus lower bound), so the result does not depend on the units of the price. |
| `payoff(kind, s, k)` | Intrinsic value. |
| `norm_cdf`, `norm_pdf` | Standard normal helpers. |

`implied_vol` raises `ValueError` for a price at or above the upper bound, for a price more than `1e-14 × max(s e^(-qt), k e^(-rt))` below the discounted forward intrinsic value, and for `t = 0`. A price at the lower bound, or within that rounding margin below it, returns `0.0`.

## Merton jump diffusion

`merton_price`, `merton_delta` and `merton_gamma` evaluate the Merton (1976) formula as a Poisson-weighted series of Black–Scholes values. Calls, deltas and gammas use the jump-count weights with mean `jump_intensity (1 + kappa) t`, `kappa = exp(jump_mean + jump_std²/2) - 1`; put prices use the rearranged series with mean `jump_intensity t`, whose terms stay below the discounted strike even when jumps are large and downward. Each series runs until the Poisson weight past its mean is below `1e-16`, however many jumps are expected over `t`; a jump to almost zero (`jump_mean = -50`, where `kappa` rounds to `-1`) prices correctly. The dynamics match `vietquant.synth.merton_paths` with drift `r - q`: compensated jumps whose log size is `N(jump_mean, jump_std²)` at `jump_intensity` per year.

```python
from vietquant.derivatives import merton_delta, merton_price

print(round(merton_price(S, K, T, R, 0.15, 0.5, -0.1, 0.15), 4), round(merton_delta(S, K, T, R, 0.15, 0.5, -0.1, 0.15), 4))
```

```text
8.9862 0.6279
```

With jumps present, Black–Scholes delta hedging is no longer exact. `Hedging-v0` marks the option book and computes its reference delta with `bs_price`/`bs_delta` for GBM, with the Merton series for the `merton` model, and, for Heston, with the semi-analytic Heston price and Greeks at the date's variance (Lewis's single integral over the characteristic function of `derivatives.fourier.Heston`, with `HestonModel.greeks`, the COS method, where the integral does not converge; Black–Scholes at the average variance when `xi = 0`, where it is exact) ([tutorial 13](tutorials/13-deep-hedging-and-derivatives.md)).

## Binomial trees: European, American, Bermudan

`crr_tree` builds a CRR tree (`u = exp(σ√dt)`, `d = 1/u`) with `steps` steps and returns a `CRRResult`: `price`, `delta`, the early-exercise `boundary` (critical underlying price at each step, `None` where exercise is never optimal or not allowed), `steps` and `exercise_steps`. `style` is `"european"`, `"american"` or `"bermudan"`; Bermudan takes `exercise_steps`, a list of tree steps at which exercise is allowed. `crr_price` returns only the price.

```python
from vietquant.derivatives import crr_price, crr_tree

eu = crr_price(S, K, T, R, SIG, kind="put", steps=500, style="european")
am = crr_tree(S, K, T, R, SIG, kind="put", steps=500)
print(round(eu, 4), round(bs_price(S, K, T, R, SIG, kind="put"), 4), round(am.price, 4), round(am.delta, 4))
print([None if b is None else round(b, 2) for b in am.boundary[::100]])

be = crr_tree(S, K, T, R, SIG, kind="put", steps=500, style="bermudan", exercise_steps=[125, 250, 375, 500])
print(round(be.price, 4), be.exercise_steps)
```

```text
6.454 6.458 6.7411 -0.4264
[None, 78.41, 80.11, 82.46, 85.87, 100.0]
6.6559 (125, 250, 375, 500)
```

The 500-step European tree is within 0.004 of the closed form (6.454 vs 6.458); the American put is worth 6.741, an early-exercise premium of about 0.28, and a quarterly Bermudan sits between the two at 6.656. The boundary rises towards the strike as maturity approaches: the put is exercised when the underlying falls below about 78.4 near the start and below 85.9 at step 400 of 500.

## Longstaff–Schwartz Monte Carlo

`lsm_price` simulates GBM paths with `vietquant.synth`, fits the exercise rule by regression on training paths and prices it on **independent** test paths, so the estimate is a lower-biased, honest value of the fitted policy rather than an in-sample optimum. `lsm_fit` returns just the exercise rule (`LSMModel`) for any paths you give it, including Heston paths with `variances=`.

```python
from vietquant.derivatives import lsm_price

res = lsm_price(S, K, T, R, SIG, kind="put", n_steps=50, n_train=5000, n_test=20000, seed=1)
print(round(res.price, 3), round(res.stderr, 3), round(res.in_sample, 3))
print(res.model.should_exercise(25, 80.0), res.model.should_exercise(25, 105.0), round(res.model.continuation(25, 90.0), 3))
```

```text
6.742 0.058 6.629
True False 11.54
```

LSM gives 6.742 ± 0.058 against the 500-step tree's 6.741. With 50 exercise dates it is a Bermudan approximation of the American price, so differences of the order of the standard error, or a small positive discretisation gap, are expected. `model.continuation(step, s)` is the regression estimate of holding value at that step and `should_exercise` compares it with the intrinsic value. The model is also the baseline `lsm` in `AmericanOption-v0`.

## How the RL environments use these

| Environment | Reference from this module |
|---|---|
| `vietquant/Hedging-v0` | Option marks and Greeks for the `bs_delta`, `whalley_wilmott` and `leland` baselines, and the premium: `bs_price`, `bs_delta`, `bs_gamma`, `merton_price`, `merton_delta`, and for Heston the characteristic function of `vietquant.derivatives.fourier.Heston` with `HestonModel.greeks` (`vietquant.derivatives.heston`) as the fallback. |
| `vietquant/AmericanOption-v0` | `lsm` (fitted by `lsm_fit`) and `binomial_boundary` (from `crr_tree`) baselines, plus `exercise_immediately` and `never` (hold to maturity, the European option). |

Walkthrough: [tutorial 13](tutorials/13-deep-hedging-and-derivatives.md). Path generators: [Synthetic markets](synth.md).

## Limits

- Constant volatility, rate and yield for the closed forms and trees on this page; here stochastic volatility enters only through the Heston path generator and `lsm_fit(variances=...)` (the Heston, Bates and rough Heston pricers are in [Volatility models](volatility-models.md)).
- Trees have no dividend schedule (continuous yield only) and the boundary is a linear interpolation between nodes.
- LSM accuracy depends on the basis (`degree=3` monomials), path counts and number of exercise dates; report the standard error with every price.
- Pricing here is not calibrated to market quotes. The functions give the model answer for the parameters you pass in.
