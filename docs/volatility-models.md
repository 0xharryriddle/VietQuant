# Volatility models and option pricing

This page covers the volatility and option-pricing modules that go beyond the closed forms in [Derivatives pricing](derivatives.md): Fourier pricing from characteristic functions, the Heston toolbox, SVI/SSVI and SABR smiles, Dupire local volatility, a finite-difference PDE solver, Monte Carlo and quasi-Monte Carlo with adjoint Greeks, and the rough Heston model. Everything is pure Python (standard library only), seeded and deterministic, and sized for research, calibration experiments and testing, not for production risk. Every number is a **model** value or a **simulation** result for the parameters you pass in; none of it is a market quote, and nothing here is a statement about tradable prices. Black–Scholes basics, implied volatility and the CRR/LSM references live in [Derivatives pricing](derivatives.md); the numerical building blocks (FFT, quadrature, least squares, root finding, Sobol, AAD) are the `vietquant.numerics` package, see [Numerical core](numerics.md).

All snippets on this page were run on this repository (`uv run --locked --no-sync python`) and print what is shown. Conventions are those of [Derivatives pricing](derivatives.md): `kind` is `"call"` or `"put"`, rates `r` and yields `q` are continuously compounded, `t` is years, volatilities are annualised decimals. Smile modules work in forward log-moneyness `k = ln(K / F)` and total variance `w = sigma_BS^2 T`.

## Module map

| Module | What it does |
|---|---|
| `vietquant.derivatives.fourier` | Characteristic functions of Black–Scholes, Merton, Kou, Heston, Bates, variance gamma, NIG and CGMY; pricers `cos_price`, `carr_madan_price`, `lewis_price`; COS delta and gamma. |
| `vietquant.derivatives.heston` | `HestonModel` price and Greeks, implied-vol grid, calibration to quotes, Feller diagnostics, QE Monte Carlo paths. |
| `vietquant.derivatives.smile` | Raw, natural and jump-wings SVI, SSVI, butterfly and calendar arbitrage checks, SVI and SSVI fits. |
| `vietquant.derivatives.sabr` | Hagan lognormal and normal SABR volatilities, Obłój correction, shifted SABR, calibration. |
| `vietquant.derivatives.localvol` | Dupire local volatility from a total-variance surface. |
| `vietquant.numerics.pde` | Crank–Nicolson finite differences: European, American and barrier options, delta and gamma, constant or local volatility. |
| `vietquant.derivatives.montecarlo` | Multi-asset GBM Monte Carlo and QMC, control variates, barrier corrections, pathwise / likelihood-ratio / AAD Greeks, multilevel Monte Carlo. |
| `vietquant.derivatives.rough_heston` | Rough Heston characteristic function (fractional Riccati) and Fourier prices and implied vols. |

Every public name is exported from `vietquant.derivatives` (the PDE solver from `vietquant.numerics`), so the snippets import from those two packages.

## Fourier pricing

**When to use it.** The model has a known characteristic function (CF) of `x = ln(S_T / S_0)` but no closed-form option price, or you want many strikes from one CF pass. Each model is a frozen dataclass with `.cf(u, t=1.0, r=0.0, q=0.0)` (the drift `(r - q) t` and the martingale correction are included, so `cf(-1j) = exp((r - q) t)`) and `.cumulants(t, r, q) -> (c1, c2, c4)`.

| Model | Parameters |
|---|---|
| `BlackScholes(sigma)` | volatility |
| `Merton(sigma, lam, mu_j, sigma_j)` | diffusion vol, jump intensity, log-jump mean and sd |
| `Kou(sigma, lam, p, eta1, eta2)` | double-exponential jumps |
| `Heston(v0, kappa, theta, sigma, rho)` | stochastic variance |
| `Bates(v0, kappa, theta, sigma, rho, lam, mu_j, sigma_j)` | Heston plus Merton jumps |
| `VarianceGamma(sigma, theta, nu)` | time-changed Brownian motion |
| `NIG(alpha, beta, delta)` | normal inverse Gaussian |
| `CGMY(c, g, m, y)` | tempered stable |

Three independent pricers share the same models:

| Function | Method |
|---|---|
| `cos_price(model, s, strikes, t, r=0, q=0, kind="call", *, n=256, L=12.0, tol=1e-10)` | Fang–Oosterlee cosine expansion; one CF pass for all strikes. `n` and `L` are starting values: `cos_grid(..., max_widen=8)` enlarges them until the series is self-consistent. |
| `carr_madan_price(..., alpha=1.5, n=65536, eta=0.1)` | Damped FFT with Simpson weights and cubic interpolation onto the strikes. |
| `lewis_price(..., abs_tol=1e-9, rel_tol=1e-10, max_intervals=20000)` | Single Lewis integral with adaptive Gauss–Kronrod. |
| `cos_greeks(model, s, strike, t, r, q, kind)` | `(price, delta, gamma)` from the COS sum itself, not finite differences. |

**Equations** (plain notation). Heston: `dS = (r - q) S dt + sqrt(v) S dW1`, `dv = kappa (theta - v) dt + sigma sqrt(v) dW2`, `d<W1, W2> = rho dt`. The CF uses the Albrecher et al. "little trap" form:

```text
beta = kappa - i rho sigma u
d    = sqrt(beta^2 + sigma^2 (u^2 + i u))
g    = (beta - d) / (beta + d)
phi(u) = exp( i u (r - q) t
              + kappa theta / sigma^2 [ (beta - d) t - 2 ln((1 - g e^{-dt}) / (1 - g)) ]
              + v0 / sigma^2 (beta - d)(1 - e^{-dt}) / (1 - g e^{-dt}) )
```

`beta - d` is evaluated as `-sigma^2 (u^2 + i u) / (beta + d)` and the logarithms use a complex `log1p`, so a tiny `sigma` stays accurate. Lévy models: `cf = exp(t [ i u (r - q - omega) + psi(u) ])` with `omega = psi(-i)`. COS: `put = e^{-rt} sum'_k Re(phi(u_k) e^{-i u_k a}) V_k` with `u_k = k pi / (b - a)` and the truncation range `[a, b] = c1 ± L sqrt(c2 + sqrt(c4))`; calls come from put–call parity. `cos_grid` accepts the range only if the cosine series reproduces `E[e^x] = e^{(r - q) t}` and `E[x^2] = c2 + c1^2` and the last CF terms are small; otherwise it enlarges the grid. While the cosine series itself has not converged only `n` doubles; `L` grows by 1.5 only once the series has converged and the range check still fails. It stops after `max_widen` (default 8) enlargements, and raises `ValueError` before `exp(b)` can overflow (`b > 700`) instead of returning a number. Long maturities and high vol-of-vol therefore price correctly (a converged 5-year Heston grid can reach `n = 32768`, so such calls are slower).

```python
from vietquant.derivatives import (
    BlackScholes, Heston, HestonModel, Merton, bs_price, carr_madan_price, cos_greeks, cos_price,
    lewis_price, merton_price,
)

# Heston parameters of Fang & Oosterlee (2008), S = K = 100, T = 1, r = q = 0
fo = HestonModel(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
print(cos_price(fo, 100.0, [100.0], 1.0)[0])
print(lewis_price(fo, 100.0, [100.0], 1.0)[0])
print(carr_madan_price(fo, 100.0, [100.0], 1.0)[0])

# five put strikes from one CF pass, with a rate and a dividend yield
strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
print([round(x, 4) for x in cos_price(fo, 100.0, strikes, 1.0, 0.03, 0.01, "put")])

# the same routine reproduces the closed forms
print(cos_price(BlackScholes(0.2), 100.0, [100.0], 1.0, 0.03)[0], bs_price(100.0, 100.0, 1.0, 0.03, 0.2))
m = Merton(0.15, 0.5, -0.1, 0.15)
print(abs(cos_price(m, 100.0, [100.0], 1.0, 0.03)[0] - merton_price(100.0, 100.0, 1.0, 0.03, 0.15, 0.5, -0.1, 0.15)) < 1e-9)
print(cos_greeks(BlackScholes(0.2), 100.0, 100.0, 1.0, 0.03, 0.0, "call"))

# long maturity, high vol-of-vol: the grid widens automatically (QuantLib 19.5702231)
long_t = Heston(0.04, 0.5, 0.04, 1.0, -0.9)
print(round(cos_price(long_t, 100.0, [100.0], 5.0, 0.03)[0], 7), round(lewis_price(long_t, 100.0, [100.0], 5.0, 0.03)[0], 7))
```

```text
5.785155434376193
5.785155434376193
5.785155434376223
[1.0767, 2.3386, 4.9361, 10.0911, 18.0958]
9.413403383853023 9.413403383853016
True
(9.413403383853023, 0.5987063256829237, 0.01933340584014246)
19.5702231 19.5702231
```

**Pitfalls.**

- Calls are priced from puts by parity; the direct COS call sum loses digits to the growth of `e^b`.
- Densities with a cusp (variance gamma with `t / nu` small, for example `T = 0.1`, `nu = 0.2`) converge only algebraically in `n`. Use `n = 2**14` or more; `cos_grid` doubles `n` up to `max_widen` times and then issues a `RuntimeWarning` if the series has not converged.
- `lewis_price` uses the line `Im u = -1/2` only; its oscillatory tail can exhaust the quadrature budget for very short variance-gamma maturities and raises `QuadratureError`. Use COS there.
- `carr_madan_price` needs `E[(S_T / S_0)^(alpha + 1)] < inf`. It checks the moment through the CF and raises instead of returning a wrong number; the check is not a proof for every model.
- Cumulants for Heston and Bates: `c1` is the exact closed form `(r - q) t - E[integral of v] / 2` (plus the jump drift for Bates), and `c2`, `c4` come from a Cauchy/DFT on the cumulant generating function whose radius is halved until `c1` equals the closed form and `c2` agrees between two radii (`ValueError` if it cannot stabilise in 24 halvings). Closed forms are used for the Lévy models. Earlier versions returned wrong cumulants beyond the moment-explosion radius, for example long-maturity high vol-of-vol Heston. The closed-form Heston `c2` printed in Fang–Oosterlee's Table 11 is wrong (it can be negative) and is not used.
- `NIG` requires `alpha > |beta|` and `delta > 0` and raises `ValueError` at construction; `heston_implied_vols` validates every strike and maturity and raises a `ValueError` naming the offending one.
- In QuantLib's `BatesProcess` the `nu` argument is the mean of the log jump, which is `mu_j` here, not `exp(mu_j + sigma_j^2 / 2) - 1`.

**Validation.**

| Check | Reference | Result |
|---|---|---|
| Heston, S = K = 100, T = 1 | Fang–Oosterlee (2008) Table 3: 5.785155450 | 5.785155434 (difference 1.6e-8; the library value is the accurate one, see below) |
| Same case | QuantLib 1.44 `AnalyticHestonEngine`: 5.785155434376 | agrees to about 2e-13 |
| 40 random Heston cases (T 30 days to 3 years, with `r`, `q`, calls and puts) | QuantLib `AnalyticHestonEngine` | max difference COS 2.3e-11, Lewis 1.3e-11, Carr–Madan 9.9e-10 |
| 20 random Bates cases | QuantLib `BatesEngine` | COS 9.4e-12, Lewis 6.3e-11, Carr–Madan 9.6e-10 |
| Variance gamma T = 0.1, K = 90 (`n = 2**14`, `L = 12`) | Fang–Oosterlee Table 7: 10.993703187; scipy gamma-mixture integral 10.993703186655 | about 3e-9 |
| Variance gamma T = 1, K = 90 | Table 7: 19.099354724 | 2e-10 |
| CGMY Y = 0.5, 1.5, 1.98 | Tables 8–10: 19.812948843, 49.790905469, 99.999905510 | 1.2e-10, 4.8e-10, 6e-11 (the paper's references come from COS itself, so this is an independent check only through Lewis) |
| 40 variance-gamma cases | scipy gamma-mixture integral | at most 1e-7, except 30-day cusps (up to 5.7e-4 at `n = 8192`) |
| Same 40 cases | QuantLib `VarianceGammaEngine` | at most 2e-6 for T >= 91 days; up to 0.99 at 30 days, where scipy agrees with COS and QuantLib is the inaccurate side |
| Black–Scholes CF through COS | `bs_price` | at most 1e-10 |
| Merton CF through COS | `merton_price` | 5e-14 |
| NIG, 3 cases | scipy density integration | at most 4e-12 |
| Kou, 3 cases | numpy/scipy FFT convolution (an independent reference written for the check, grid error about 3e-7; no published European Kou table was found) | at most 4e-7 |
| 10 random cases each of Kou, NIG, CGMY (`Y` in 0.3–1.9) and Bates, 4 strikes, T 0.1–3 years, `r` -2% to 8%, `q` -1% to 5% | mpmath (25 digits) Gil-Pelaez integral of each characteristic function written from the paper (Kou 2002, Barndorff-Nielsen 1997, Carr–Geman–Madan–Yor 2002, Bates 1996) | COS at most 6.6e-10; Carr–Madan 1.4e-8 (3 cases raise a clear error at the default `alpha = 1.5`, because their moment of order 2.5 is infinite); Lewis 3.3e-10 for Kou, NIG and Bates and 1.3e-7 for CGMY (at T = 0.1 on a 0.018 price: `abs_tol` bounds the integral, which the price multiplies by about `sqrt(F K) / pi`) |
| Bates case, Monte Carlo 28.206 ± 0.062 | COS 28.327; QuantLib with the wrong `nu` mapping 27.48, with `nu = mu_j` matches COS to 2e-12 | consistent |
| Heston delta, gamma, `vega_v0` | central differences | 1e-6, 1e-6 and 1e-7 relative |
| Heston (v0 0.04, kappa 0.5, theta 0.04, sigma 1.0, rho -0.9), T = 2, 3, 5 | `lewis_price`; T = 5, K = 100, r = 0.03: QuantLib 19.5702231 | COS agrees with Lewis to 1e-8 and with QuantLib in the test suite |
| Heston(0.04, 0.05, 0.04, 3.0, ±0.9) cumulants at T = 30 | mpmath, 40 digits (`diff` of `ln cf(-iz)`) | `c1 = -0.6` exactly; `c2` = 335.8233089 (rho = -0.9) and 273.3448631 (rho = +0.9) |

The Fang–Oosterlee value 5.785155450 printed in their Table 3 is 1.6e-8 above the value returned by all three routes and by QuantLib 1.44 (5.785155434376193).

## Heston toolbox

**When to use it.** A single stochastic-variance model gives a smile with skew (`rho < 0`) and a term structure of skew, and its price is semi-closed form. `HestonModel` extends `Heston` with price and Greeks; `heston_implied_vols` builds an implied-vol grid; `calibrate_heston` fits the five parameters to `OptionQuote`s; `feller_diagnostics` reports `2 kappa theta / sigma^2`; `heston_qe_paths` simulates with Andersen's (2008) quadratic-exponential (QE) scheme.

| Function | Returns |
|---|---|
| `HestonModel.price(s, k, t, r, q, kind)` | COS price. |
| `HestonModel.greeks(s, k, t, r, q, kind)` | `HestonGreeks(price, delta, gamma, vega_v0)`. `vega_v0 = dV/dv0` is computed inside the COS sum by multiplying each term by `D(u) = (beta - d)(1 - e^{-dt}) / (sigma^2 (1 - g e^{-dt}))`; delta and gamma are exact derivatives in `S`. |
| `heston_implied_vols(model, s, strikes, maturities, r, q)` | `list[list[float]]`, one row per maturity. |
| `OptionQuote(strike, maturity, value, kind="call", weight=1.0)` | A market or synthetic quote (implied vol by default). |
| `calibrate_heston(quotes, s, r, q, *, target="vol"/"price", x0, lower, upper, n, max_iter)` | `HestonCalibration(model, rmse, cost, residuals, iterations, evaluations, converged, message, feller, target)`. |
| `feller_diagnostics(model)` | `FellerDiagnostics(ratio, satisfied, half_life)`. |
| `heston_qe_paths(model, s0, t, n_steps, n_paths, r, q, *, seed, martingale_correction=True, psi_c=1.5)` | `HestonPaths(spot, variance, times)`, path-major lists with column 0 the initial value. |

**QE scheme.** With `m = theta + (v - theta) e^{-kappa dt}` and `psi = s^2 / m^2`: for `psi <= 1.5` the next variance is `a (b + Z)^2`; otherwise it is a mixture of an atom at zero and an exponential. The log-spot step uses `gamma1 = gamma2 = 1/2` with a martingale-corrected constant, so the discounted spot stays a martingale on average.

```python
import math

from vietquant.derivatives import (
    HestonModel, OptionQuote, calibrate_heston, cos_price, heston_implied_vols, heston_qe_paths,
)

m = HestonModel(0.04, 2.0, 0.04, 0.5, -0.7)
strikes, mats = [80, 90, 100, 110, 120], [0.25, 0.5, 1.0]
print(m.greeks(100.0, 100.0, 1.0))
surf = heston_implied_vols(m, 100.0, strikes, mats)
print([round(v, 5) for v in surf[1]])           # the 0.5-year smile

# calibrate to the synthetic surface (3 maturities x 5 strikes), from the default start
quotes = [OptionQuote(k, t, surf[i][j], "put" if k < 100 else "call")
          for i, t in enumerate(mats) for j, k in enumerate(strikes)]
fit = calibrate_heston(quotes, 100.0)
print([round(x, 6) for x in (fit.model.v0, fit.model.kappa, fit.model.theta, fit.model.sigma, fit.model.rho)])
print(f"{fit.rmse:.1e}", fit.converged, round(fit.feller.ratio, 2), fit.feller.satisfied)

# QE paths: the call price and the terminal mean against the COS value
paths = heston_qe_paths(m, 100.0, 1.0, 32, 2000, seed=1)
st = [p[-1] for p in paths.spot]
print(len(paths.spot), len(paths.spot[0]), round(sum(st) / len(st), 3))
pay = [max(s - 100.0, 0.0) for s in st]
mean = sum(pay) / len(pay)
se = (sum((x - mean) ** 2 for x in pay) / (len(pay) - 1) / len(pay)) ** 0.5
print(f"QE call {mean:.3f} +- {se:.3f}, COS {cos_price(m, 100.0, [100.0], 1.0)[0]:.3f}")
```

```text
HestonGreeks(price=7.192552080356464, delta=0.6276348025355807, gamma=0.022308445566468275, vega_v0=41.4716836437767)
[0.24891, 0.21673, 0.18378, 0.15553, 0.14344]
[0.04, 2.0, 0.04, 0.5, -0.7]
2.0e-10 True 0.64 False
2000 33 100.033
QE call 7.321 +- 0.214, COS 7.193
```

The QE call estimate is a Monte Carlo number: compare it with the COS value within its standard error as a sanity check, not as a precision test.

**Pitfalls.**

- Calibration to a few quotes is ill-posed in `(kappa, sigma)`. Check `rmse` and `feller`, and try several starts on market data. The example above recovers the parameters only because the quotes are noise-free and come from the same model.
- With `target="vol"`, a trial point whose price breaks the Black–Scholes bounds gets a residual of 10 for that quote. A trial point at which `cos_grid` raises `ValueError` gets the same penalty for that maturity's quotes (`s` for price targets), so the fit continues instead of aborting.
- A violated Feller condition (`2 kappa theta < sigma^2`, ratio 0.64 above) is common for equity-index fits. COS and QE handle it (QE through its exponential branch); the Euler schemes in [Synthetic markets](synth.md) use full truncation instead. Its bias is first order in the step and large when the condition is badly violated: with `v0 = theta = 0.04`, `kappa = 1.5`, `sigma = 1`, `rho = -0.7` (ratio 0.12) the 1-year ATM put from `synth.heston_paths` is 10.7% above the QuantLib price at 16 steps a year, 2.2% at 64 and 0.44% at 256 (0.12% at 16 steps when the condition holds, with `kappa = 2`, `sigma = 0.3`).
- QE needs `A < 1/(2a)` on the quadratic branch or `A < beta` on the exponential one for the martingale correction; a very large time step raises `ValueError` rather than silently biasing the paths.
- There is no market data in this repository: calibration here has only been run against synthetic quotes.

**Validation.** Calibration to noise-free vol quotes recovers all five parameters to about 1e-10 (the test asserts 1e-4 relative and an RMSE below 1e-8). With tiny `sigma` the Heston Greeks reduce to Black–Scholes. The QE Monte Carlo price lies within three standard errors of the COS price when a control variate on the discounted spot is used.

## SVI and SSVI smiles

**When to use it.** To parameterise a smile slice or a whole surface smoothly, and to test it for static arbitrage. The raw SVI total variance of one slice is

```text
w(k) = a + b ( rho (k - m) + sqrt((k - m)^2 + sigma^2) )
```

| Tool | Use |
|---|---|
| `SVIParams(a, b, rho, m, sigma)`, `NaturalParams`, `JumpWingsParams`; `raw_to_natural`, `natural_to_raw`, `raw_to_jump_wings(p, t)`, `jump_wings_to_raw` | The three standard parameterisations of one slice. |
| `svi_total_variance(p, k)`, `svi_density(p, k)` | `w(k)` and the risk-neutral density of `ln(S_T / F)`. |
| `svi_arbitrage_report(p, k_min, k_max, points, tol)` | Butterfly (density) check on a grid. |
| `svi_calendar_check(slices, ...)` | `w(k, T2) >= w(k, T1)` for `T2 > T1` over a grid. |
| `svi_fit(ks, ws, weights, wing_bound, polish)` | Quasi-explicit slice fit (Zeliade 2009). |
| `SVISurface(maturities, slices)` | Surface from calibrated slices, linear in `T` at fixed `k`. |
| `SSVISurface(rho, phi, maturities, thetas)`, `PowerLawPhi(eta, gamma)`, `HestonLikePhi(lam)` | Surface SSVI. |
| `ssvi_conditions(rho, phi, thetas)`, `ssvi_fit(slices, family, enforce_no_arbitrage)` | Closed-form no-arbitrage conditions and a surface fit. |

**Equations.** Butterfly: with `g(k) = (1 - k w' / (2 w))^2 - (w'^2 / 4)(1/w + 1/4) + w'' / 2`, a slice has no butterfly arbitrage iff `g(k) >= 0` for all `k` (and `w > 0`); the density of `ln(S_T / F)` is `g / sqrt(2 pi w) * exp(-d_-^2 / 2)` with `d_- = -k / sqrt(w) - sqrt(w) / 2`. In the far wings Lee's moment formula requires `b (1 + |rho|) <= 2`. SSVI (Gatheral and Jacquier 2014):

```text
w(k, theta) = theta / 2 * ( 1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2) )
```

where `theta` is the at-the-money total variance and `phi` is either a power law `eta theta^-gamma` or the Heston-like `(1 - (1 - e^-x) / x) / x` with `x = lam theta`. There is no butterfly arbitrage if `theta phi (1 + |rho|) < 4` and `theta phi^2 (1 + |rho|) <= 4`, and no calendar arbitrage if `theta` is non-decreasing and `0 <= d(theta phi) / d theta <= (1 + sqrt(1 - rho^2)) phi / rho^2`.

```python
from vietquant.derivatives import (
    PowerLawPhi, SSVISurface, SVIParams, raw_to_jump_wings, ssvi_conditions, ssvi_fit,
    svi_arbitrage_report, svi_calendar_check, svi_fit, svi_total_variance,
)

# 1. recover a slice from noise-free total variances
truth = SVIParams(a=0.02, b=0.10, rho=-0.4, m=0.05, sigma=0.20)
ks = [-0.6 + 0.1 * i for i in range(13)]
fit = svi_fit(ks, [svi_total_variance(truth, k) for k in ks])
print([round(x, 8) for x in (fit.params.a, fit.params.b, fit.params.rho, fit.params.m, fit.params.sigma)])
print(f"{fit.rmse:.1e}", fit.converged)
print(raw_to_jump_wings(truth, 1.0))

# 2. a slice that passes every parameter check but has butterfly arbitrage (Gatheral & Jacquier 2014, section 5.1)
vogt = SVIParams(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
rep = svi_arbitrage_report(vogt)
print(rep.butterfly_free, round(rep.min_g, 5), round(rep.k_at_min_g, 2), svi_arbitrage_report(truth).butterfly_free)

# 3. calendar-spread check: the long slice sits below the short one at some k
short = SVIParams(0.01, 0.1, -0.4, 0.0, 0.2)
long_ = SVIParams(0.005, 0.1, -0.4, 0.0, 0.2)
cal = svi_calendar_check([(0.25, short), (1.0, long_)])
print(cal.calendar_free, round(cal.worst_gap, 5), cal.worst_pair)

# 4. SSVI: conditions and a fit to two slices of five quotes each
phi = PowerLawPhi(1.0, 0.5)
surf = SSVISurface(-0.4, phi, (0.25, 1.0), (0.01, 0.04))
print(ssvi_conditions(-0.4, phi, (0.01, 0.04)))
kk = [-0.3, -0.15, 0.0, 0.15, 0.3]
sf = ssvi_fit([(T, kk, [surf.w(k, T) for k in kk]) for T in (0.25, 1.0)])
print(round(sf.surface.rho, 6), f"{sf.rmse:.1e}", sf.conditions.arbitrage_free)
```

```text
[0.02, 0.1, -0.4, 0.05, 0.2]
7.5e-18 True
JumpWingsParams(v=0.04261552812808831, psi=-0.15562640265823413, p=0.6781786261554217, c=0.29064798263803787, v_tilde=0.03833030277982336, t=1.0)
False -0.03286 0.88 True
False -0.005 (0.25, 1.0)
SSVIConditions(butterfly_ok=True, calendar_ok=True, max_butterfly_1=0.27999999999999997, max_butterfly_2=1.4000000000000001, min_calendar_margin=2.5)
-0.4 3.7e-18 True
```

**Pitfalls.**

- Passing the parameter checks (`b >= 0`, `|rho| < 1`, `sigma > 0`, `min w >= 0`) does not mean no arbitrage: the slice from Gatheral and Jacquier passes all of them and has `g < 0` near `k = 0.88`. Always run `svi_arbitrage_report`, and check slices against each other with `svi_calendar_check`. The report scans a grid (default `k` in [-3, 3]); the wings beyond are covered only by the slope bound.
- `svi_fit` uses the wing bound `b (1 + |rho|) <= 2` (Lee) rather than Zeliade's 4, and the linear condition `a + c - |d| >= 0` rather than `a >= 0`, so negative `a` is allowed; pass `wing_bound=4.0` to reproduce Zeliade's polytope. A fit can still have `g < 0` between quotes.
- With few quotes per maturity fit SSVI (`ssvi_fit`) rather than raw slices. The fit penalises violations of the Theorem 4.2 conditions; those are checked only on the fitted `theta` and a geometric grid between them, and calendar checks across maturities only at the fitted slices.
- `jump_wings_to_raw` raises `ValueError` for a symmetric slice (`rho = 0`, `m = 0`), where `a` and `sigma` are not separately identified by the jump-wings parameters; use raw SVI there.
- `SVISurface` and `SSVISurface` interpolate linearly in `T`, so the Dupire time derivative is piecewise constant with kinks at the slice maturities.

**Validation.** The Gatheral–Jacquier slice has `min g = -0.03286` near `k = 0.88`, confirmed independently as a negative second difference of the Black call price in `K` at the flagged `k`. `svi_fit` against scipy `least_squares` on a noisy fit gives the same residual sum of squares to 4e-16. The noise-free recovery above has an RMSE of 7.5e-18.

## SABR

**When to use it.** A parametric smile for one expiry, especially for forwards where a backbone parameter `beta` is wanted. The model is `dF = alpha F^beta dW`, `d alpha = nu alpha dZ`, `d<W, Z> = rho dt`; the module implements the Hagan et al. (2002) expansions and the Hagan et al. (2014) arbitrage-free form is **not** implemented.

| Function | Returns |
|---|---|
| `sabr_lognormal_vol(F, K, T, alpha, beta, rho, nu, shift=0)` | Black (lognormal) implied vol, Hagan 2002. |
| `sabr_lognormal_vol_obloj(...)` | Same with Obłój's correction. |
| `sabr_normal_vol(...)` | Bachelier (normal) implied vol. |
| `sabr_alpha_from_atm_vol(F, T, atm_vol, beta, rho, nu, shift)` | `alpha` implied by an at-the-money vol. |
| `sabr_calibrate(F, T, strikes, vols, *, beta, shift, weights, atm_vol, formula)` | `SABRFit(alpha, beta, rho, nu, shift, rmse, converged)`: Levenberg–Marquardt on `(alpha, rho, nu)` at fixed `beta` from several deterministic starts. Needs at least 3 strikes (2 with `atm_vol`). |

```python
from vietquant.derivatives import sabr_calibrate, sabr_lognormal_vol, sabr_normal_vol

print(sabr_lognormal_vol(100, 90, 1, 0.2, 1.0, -0.3, 0.4))
print(sabr_normal_vol(100, 90, 1, 20.0, 0.0, -0.3, 0.4))

ks = [80, 90, 100, 110, 120]
vols = [sabr_lognormal_vol(100, k, 1, 0.2, 0.7, -0.3, 0.4) for k in ks]
fit = sabr_calibrate(100, 1, ks, vols, beta=0.7)
print([round(x, 8) for x in (fit.alpha, fit.rho, fit.nu)], f"{fit.rmse:.1e}", fit.converged)
```

```text
0.20864045515500607
20.944409655003806
[0.2, -0.3, 0.4] 9.8e-18 True
```

**Pitfalls.** The Hagan expansion gives negative densities at low strikes and long maturities; use shifted SABR (`shift > 0`) when the forward or strikes can be non-positive. Its `1 + T (...)` factor can even make the volatility non-positive (for example `F = K = 100`, `T = 10`, `alpha = 0.2`, `beta = 1`, `rho = -0.9`, `nu = 2` gives -0.123); the three formulas raise `ValueError` there instead of returning it. `sabr_calibrate` treats such a trial point, and with `atm_vol` a trial point where no `alpha` reproduces the ATM volatility, as a rejected Levenberg–Marquardt step (its residuals are non-finite), skips a starting guess that lies there and raises only if all three do. `beta` is not identified well from a single smile; fix it (or fit it from historical backbone behaviour) and calibrate the other three parameters. With `beta = 1` the expansion depends on `alpha` and `nu` through `nu / alpha` and a cubic in `alpha`, so two parameter pairs can fit a smile exactly; `sabr_alpha_from_atm_vol` returns the smallest root.

**Validation.** `sabr_lognormal_vol` matches QuantLib 1.44 `sabrVolatility` to 1.8e-14 over 5 parameter sets by 10 strikes, and `shiftedSabrVolatility` to 2e-16. The at-the-money value for `F = 100`, `alpha = 0.2`, `beta = 1`, `rho = -0.3`, `nu = 0.4`, `T = 1` is 0.2011066667 (hand-derived; the code returns 0.20110666666666668), and the normal ATM vol for `beta = 0`, `alpha = 20` is 20.230667. The Bachelier cross-check of `sabr_normal_vol` (relative 2e-5 at `T = 0.25`) is not independent, since the two Hagan formulas agree only to leading order. `z / x(z)` keeps its digits for large negative `z` (a 50-digit mpmath evaluation at `z = -6.9e7` agrees to 1e-9), and long-dated noise-free smiles at `T = 5` (with `atm_vol`) and `T = 20`, whose fits pass through such rejected trial points, return their generating parameters to 1e-6.

## Local volatility

**When to use it.** To turn an arbitrage-free implied-variance surface `w(k, T)` into the unique diffusion `dS = (r - q) S dt + sigma_loc(t, S) S dW` that reproduces it, for example to price path-dependent claims consistently with the vanilla smile on the PDE solver below. Dupire's formula in `(k, w)` coordinates (Gatheral 2006) is

```text
sigma_loc^2 = w_T / ( 1 - k w_k / w + (1/4)(-1/4 - 1/w + k^2 / w^2) w_k^2 + w_kk / 2 )
```

The denominator is exactly the butterfly function `g(k)`; the numerator is non-negative iff there is no calendar arbitrage. The derivatives are central finite differences of the surface callable.

| Function | Returns |
|---|---|
| `dupire_local_variance(w, k, t)`, `dupire_local_vol(w, k, t)` | Local variance / volatility at forward log-moneyness `k` and time `t`. |
| `local_vol_grid(w, ks, ts)` | A grid of local vols. |
| `local_vol_function(w, spot, rate, dividend)` | The callable `sigma(t, x)` with `x = ln S`, ready for `pde_price`. |

`w` is any callable `w(k, t)`, for example `SSVISurface.w` or `SVISurface.w`.

**Pitfalls.** The denominator is `g(k)`, so a surface with butterfly arbitrage raises `ValueError` instead of returning a number. Near `T = 0` the surface is singular: `local_vol_function` clamps `t` at `t_min = 1e-3` and clips the result to `[1e-4, 10]`. The repricing error of the PDE converges slowly in time because the Dupire surface is steep near `t = 0` (see the PDE section for numbers).

**Validation.** A flat surface returns local vol 0.2 to 3e-14; if `w = integral of v(s) ds` the local variance equals `v(T)` to a relative 1e-8. The round trip "SSVI calls repriced by the local-vol PDE" is shown in the next section.

## PDE pricing (`vietquant.numerics.pde`)

**When to use it.** European, American and continuously monitored barrier options under constant or local volatility, with delta and gamma read from the grid. In `x = ln S` and `tau = T - t` the solver integrates

```text
V_tau = (1/2) sigma^2 V_xx + (r - q - sigma^2 / 2) V_x - r V
```

with a theta scheme (Crank–Nicolson by default) and Rannacher start-up (`rannacher_steps=2` full steps replaced by two implicit-Euler half steps) to damp the kink, a sinh-clustered space grid with spot, strike and barrier on nodes, and American exercise by Brennan–Schwartz projection or penalty iteration.

`pde_price(spot, strike, maturity, rate, sigma, dividend=0, kind="call", *, style="european"/"american", barrier=None, barrier_type="down-out"/"up-out"/"down-in"/"up-in", rebate=0, space_steps=200, time_steps=100, n_std=5, concentration=0.05, theta=0.5, rannacher_steps=2, boundary="dirichlet"/"linear", american_method="brennan_schwartz"/"penalty")` returns `PDEResult(price, delta, gamma, space_steps, time_steps, spots, values)`. `sigma` is a number or a callable `sigma(t, x)`.

```python
import math

from vietquant.derivatives import PowerLawPhi, SSVISurface, bs_price, local_vol_function
from vietquant.numerics import pde_price

# European call: second-order convergence against the closed form
for n in (50, 100, 200, 400):
    p = pde_price(100, 105, 1.0, 0.03, 0.25, 0.0, "call", space_steps=n, time_steps=n)
    print(n, round(p.price, 5), f"{p.price - bs_price(100, 105, 1.0, 0.03, 0.25):+.2e}")

# American put (Longstaff-Schwartz test case) and a continuously monitored up-and-out call
print(round(pde_price(36, 40, 1, 0.06, 0.2, 0, "put", style="american", space_steps=300, time_steps=300).price, 6))
print(round(pde_price(100, 100, 1, 0.05, 0.25, 0.02, "call", barrier=120, barrier_type="up-out",
                      space_steps=400, time_steps=400).price, 6))

# local volatility from an SSVI surface; reprice three calls against Black-Scholes at the surface vol
surf = SSVISurface(-0.4, PowerLawPhi(1.0, 0.5), (1.0,), (0.04,))
S, R, Q, T = 100.0, 0.03, 0.01, 1.0
sigma = local_vol_function(surf.w, spot=S, rate=R, dividend=Q)
fwd = S * math.exp((R - Q) * T)
for K in (90.0, 100.0, 110.0):
    iv = math.sqrt(surf.w(math.log(K / fwd), T) / T)
    ref = bs_price(S, K, T, R, iv, Q, "call")
    lv = pde_price(S, K, T, R, sigma, Q, "call", space_steps=200, time_steps=400)
    print(f"K={K:5.1f} vol {iv:.4f}  surface {ref:.4f}  local-vol PDE {lv.price:.4f}  delta {lv.delta:.4f}")
```

```text
50 9.10801 -1.38e-02
100 9.11835 -3.45e-03
200 9.12093 -8.68e-04
400 9.12158 -2.16e-04
4.486505
0.672631
K= 90.0 vol 0.2292  surface 15.5672  local-vol PDE 15.5652  delta 0.5891
K=100.0 vol 0.2042  surface 8.9883  local-vol PDE 8.9863  delta 0.4310
K=110.0 vol 0.1879  surface 4.4384  local-vol PDE 4.4363  delta 0.2768
```

**Pitfalls.**

- Second order in space and time on smooth data, but the constant is large in price units: a European call 100/105 with `sigma = 25%` and 800 by 400 points (space by time) has an error of about 6e-5, and 400 by 400 about 2e-4 (the first loop above shows the error shrinking by about 4 per doubling). Increase both `space_steps` and `time_steps`, and check a halving.
- Local-vol repricing converges more slowly in time (error about 2e-3 on a 9-unit call at 400 time steps; the run above shows 2e-3 on three strikes) because the Dupire surface of the example is steep near `t = 0`.
- Barriers are continuously monitored. A discretely monitored contract needs a shifted barrier. Knock-in is priced by in/out parity and is European only, without rebate; knock-out with `rebate` pays the rebate at the hit.
- `boundary="dirichlet"` uses discounted intrinsic asymptotics at the truncated edges (for American options the edge value is the larger of intrinsic and the discounted-forward value, so an American call without dividends is never priced below the European one even with a narrow `n_std`); widen `n_std` for long maturities or high volatility.

**Validation.**

| Case | Reference | Result |
|---|---|---|
| European call 100/105, T = 1, 800 by 400 | `bs_price` | price within 6e-5, delta 1e-6, gamma 6e-8 |
| Convergence nx = nt = 50 to 400 | second order | error ratios 3.99, 3.98, 4.01 |
| American put 36/40, `sigma = 0.2`, T = 1 | QuantLib `FdBlackScholesVanillaEngine(2000, 2000)`: 4.486452 (the 4.478 in Longstaff and Schwartz 2001 is from a coarse grid) | 4.48650 (5e-5) |
| American put 36/40, T = 2 | QuantLib 4.847898 | 4.848078 (2e-4) |
| American put 40/40, `sigma = 0.4`, T = 2 | QuantLib 6.923138 | 6.922919 (2e-4) |
| Down-out call (H = 85) / down-out put (H = 90) | QuantLib `AnalyticBarrierEngine`: 9.923414 / 0.086816 | 9.923345 (7e-5) / 0.086809 (8e-6) |
| Up-out call (H = 120) / up-out put (H = 115) | QuantLib: 0.672678 / 6.802826 | 0.672631 (5e-5) / 6.802767 (6e-5) |
| Down-in put (H = 90) / up-in call (H = 120) | QuantLib: 8.140021 / 10.451084 | 8.139832 (2e-4) / 10.450943 (1.4e-4) |
| Down-out put with rebate 3 | QuantLib 2.083437 | 2.083421 (2e-5) |
| Time-dependent `sigma(t)`, 400 by 400 | Black–Scholes at integrated variance 11.412787 | 11.412548 (2.4e-4) |
| SSVI calls repriced by the local-vol PDE, T = 1 | `bs_price` at surface vols | error at most 4e-3 on a 9-unit call: 1.4e-2 at 100 time steps, about 2e-3 at 400, about 1.6e-3 at 800 by 800; an SVI surface with calendar-ordered slices reprices to about 1e-3 |
| Six barrier cases plus rebate; American puts and a call with dividends | QuantLib 1.44 `AnalyticBarrierEngine`; `FdBlackScholesVanillaEngine(2000, 2000)` | at most 2e-4; at most 2.4e-4 |
| `bs_price` itself | py_vollib | 1.4e-14 |

## Monte Carlo, quasi-Monte Carlo and Greeks

**When to use it.** Path-dependent claims (Asian, barrier, basket) under multi-asset GBM with a standard error, and Greeks by three methods. It is a research kit rather than a production pricer: a 10,000-path run takes a few hundredths of a second for one step and about 0.05 s for 12 steps. For vanilla options use the closed forms; for American exercise see Longstaff–Schwartz in [Derivatives pricing](derivatives.md).

| Object | Role |
|---|---|
| `GBMModel(spots, rate, vols, dividends=(), corr=None)`, `GBMModel.single(spot, rate, vol, dividend=0)` | Multi-asset GBM `dS_i = (r - q_i) S_i dt + vol_i S_i dW_i`; correlated assets use the Cholesky factor of `corr`. |
| `MCConfig(n_paths=10000, seed=0, antithetic=False, qmc=False, n_rep=16, bridge=None, level=0.95)` | Sampling: antithetic pairs, scrambled Sobol with `n_rep` independent randomisations, Brownian bridge (default on for QMC), confidence level. |
| `MCResult(price, stderr, ci_low, ci_high, n_paths, betas, raw_stderr)` | Estimate, its standard error, control-variate coefficients and the standard error without them. |
| `mc_european`, `mc_asian`, `mc_barrier`, `mc_basket`; generic `mc_price(model, maturity, n_steps, payoff, controls, config)`; `simulate_gbm_paths` | Pricers and the engine (paths are `paths[path][asset][time]`, time 0 the spot). |
| `geometric_asian_price`, `barrier_knock_out_price` | Closed forms: discrete or continuous geometric Asian (Kemna–Vorst) and continuously monitored knock-out with optional rebate. |
| `mc_greeks(..., method="pathwise"/"lr"/"aad", product="european"/"asian")` | Greeks as a `GreeksResult(price, greeks)` with `MCResult`s per Greek. |
| `mlmc_gbm(..., epsilon, refinement=2, n_initial=1000, max_level=10)` | Multilevel Monte Carlo (Euler), `MLMCResult`. |

**Equations.**

- GBM exact step: `S(t + dt) = S(t) exp((r - q - v^2 / 2) dt + v sqrt(dt) Z)`.
- Control variate: `Y_adj = Y - b (C - E[C])`, `b = Cov(Y, C) / Var(C)` from the same sample. `mc_asian` uses the geometric Asian with the Kemna–Vorst mean: `G = exp(mean ln S(t_i))` is lognormal with `m = ln S0 + (r - q - v^2/2) T (n + 1) / (2n)` and `s2 = v^2 T (n + 1)(2n + 1) / (6 n^2)`. `mc_basket` uses the geometric basket and needs positive weights; `mc_european(control_variate=True)` uses `S_T` with mean `F`.
- Discretely monitored barriers overprice knock-outs. `correction="bridge"` multiplies each step by the Brownian-bridge survival probability `1 - exp(-2 ln(B/S_i) ln(B/S_{i+1}) / (v^2 dt))` (up barrier `B`; exact for continuous monitoring); `"bgk"` shifts the barrier by `exp(∓0.5826 v sqrt(dt))` (Broadie–Glasserman–Kou, approximate); `"none"` is plain discrete monitoring.
- Pathwise Greeks differentiate the path: `dS_i / dS0 = S_i / S0`, `dS_i / dv = S_i (W_i - v t_i)`. Likelihood ratio on the first step: delta weight `z / (S0 v sqrt(dt))`, gamma weight `(z^2 - 1) / (S0^2 v^2 dt) - z / (S0^2 v sqrt(dt))`. AAD (reverse-mode algorithmic differentiation, `vietquant.numerics.aad`) records the discounted payoff on a tape and returns delta, vega and rho in one backward sweep.
- MLMC (Giles 2008): `E[P_L] = E[P_0] + sum_l E[P_l - P_{l-1}]`, with level `l` using `M^l` Euler steps, shared Brownian increments between fine and coarse paths, and `N_l = 2 eps^-2 sqrt(V_l / C_l) sum_k sqrt(V_k C_k)` samples per level.

```python
from vietquant.derivatives import (
    GBMModel, MCConfig, barrier_knock_out_price, bs_delta, bs_price, bs_vega, geometric_asian_price,
    mc_asian, mc_barrier, mc_basket, mc_european, mc_greeks, mlmc_gbm,
)

model = GBMModel.single(100.0, 0.05, 0.2)

# arithmetic Asian, 12 fixings: plain MC against QMC with the Kemna-Vorst control variate
plain = mc_asian(model, 100.0, 1.0, 12, control_variate=False, config=MCConfig(8192, seed=1))
fast = mc_asian(model, 100.0, 1.0, 12, config=MCConfig(8192, seed=1, qmc=True))
print(f"plain MC {plain.price:.4f} +- {plain.stderr:.4f}")
print(f"QMC + KV {fast.price:.4f} +- {fast.stderr:.5f}  beta {fast.betas[0]:.3f}")
print("control variate mean (geometric Asian, closed form):", round(geometric_asian_price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, 12, "call"), 4))

# variance reduction on a European call
print("BS", round(bs_price(100.0, 100.0, 1.0, 0.05, 0.2), 4))
for name, kw, cv in (("plain", {}, False), ("QMC", {"qmc": True}, False), ("antithetic + CV", {"antithetic": True}, True)):
    r = mc_european(model, 100.0, 1.0, "call", control_variate=cv, config=MCConfig(4096, seed=1, **kw))
    print(f"{name:16s} {r.price:.4f} +- {r.stderr:.5f}")

# discretely monitored up-and-out call, 20 monitoring dates
print("continuous closed form", round(barrier_knock_out_price(100.0, 100.0, 120.0, 1.0, 0.05, 0.2, 0.0, "call", "up"), 4))
for c in ("none", "bgk", "bridge"):
    r = mc_barrier(model, 100.0, 120.0, 1.0, 20, "call", direction="up", correction=c, config=MCConfig(8192, seed=1))
    print(f"correction {c:6s} {r.price:.4f} +- {r.stderr:.4f}")

# two-asset arithmetic basket with a geometric-basket control variate
bm = GBMModel((100.0, 90.0), 0.03, (0.2, 0.3), corr=((1.0, 0.5), (0.5, 1.0)))
b = mc_basket(bm, (0.5, 0.5), 95.0, 1.0, "call", config=MCConfig(8192, seed=1, qmc=True))
print(f"basket {b.price:.4f} +- {b.stderr:.5f} (without control variate {b.raw_stderr:.5f})")

# Greeks by three methods, 20,000 paths
print("BS delta", round(bs_delta(100.0, 100.0, 1.0, 0.05, 0.2), 4), "vega", round(bs_vega(100.0, 100.0, 1.0, 0.05, 0.2), 3))
for method in ("pathwise", "lr", "aad"):
    g = mc_greeks(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "call", method=method, config=MCConfig(20000, seed=3))
    print(method, {k: f"{v.price:.4f} +- {v.stderr:.4f}" for k, v in g.greeks.items()})

# multilevel Monte Carlo, target RMSE 0.05
ml = mlmc_gbm(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "call", epsilon=0.05, seed=1)
print(f"MLMC {ml.price:.4f} +- {ml.stderr:.4f}, levels {ml.levels}, cost {ml.cost:.0f} Euler steps vs plain MC {ml.mc_cost:.0f}")
print("samples per level", ml.n_samples)
```

```text
plain MC 6.2566 +- 0.0948
QMC + KV 6.1559 +- 0.00053  beta 1.031
control variate mean (geometric Asian, closed form): 5.9402
BS 10.4506
plain            10.5024 +- 0.22918
QMC              10.4393 +- 0.00682
antithetic + CV  10.5243 +- 0.04075
continuous closed form 1.1761
correction none   1.6768 +- 0.0430
correction bgk    1.1336 +- 0.0335
correction bridge 1.1806 +- 0.0321
basket 9.4901 +- 0.00268 (without control variate 0.00739)
BS delta 0.6368 vega 37.524
pathwise {'delta': '0.6358 +- 0.0041', 'vega': '37.1876 +- 0.5309'}
lr {'delta': '0.6308 +- 0.0102', 'gamma': '0.0181 +- 0.0009'}
aad {'delta': '0.6358 +- 0.0041', 'vega': '37.1876 +- 0.5309', 'rho': '53.1927 +- 0.3340'}
MLMC 10.5154 +- 0.0336, levels 4, cost 507053 Euler steps vs plain MC 2678368
samples per level (269624, 18677, 10003, 5109, 2503)
```

Adjoint differentiation is also available directly. `vietquant.numerics.aad` has its own `exp`, `log`, `sqrt`, `normal_cdf` and friends (use it as a module, because they shadow `math`), and `value_and_grad(f, x)` calls `f(*x)`:

```python
from vietquant.numerics import aad, sobol_points


def bs_call(s, k, t, r, v):
    sd = v * aad.sqrt(t)
    d1 = (aad.log(s / k) + (r + 0.5 * v * v) * t) / sd
    return s * aad.normal_cdf(d1) - k * aad.exp(-r * t) * aad.normal_cdf(d1 - sd)


value, grad = aad.value_and_grad(lambda s, v: bs_call(s, 100.0, 1.0, 0.05, v), [100.0, 0.2])
print(value, grad)
print(sobol_points(4, 3))
```

```text
10.450583572185565 [0.6368306511756191, 37.52403469169379]
[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.75, 0.25, 0.25], [0.25, 0.75, 0.75]]
```

The two gradients are delta (0.6368) and vega (37.524), the closed-form Black–Scholes values, exact to machine precision; `sobol_points` is the unscrambled Sobol sequence.

**Pitfalls.**

- The QMC standard error comes from `n_rep` independent scramblings, so use `n_paths / n_rep` a power of two. With `qmc=True` the confidence interval `ci_low`, `ci_high` uses the Student-t quantile with `n_rep - 1` degrees of freedom (2.131 for the default `n_rep = 16`, 12.71 for `n_rep = 2`); plain Monte Carlo uses the normal quantile. `stderr` is unaffected. QMC needs `assets x steps <= 256` dimensions.
- The Brownian bridge reorders the normals so that the first coordinates carry the variance. It is on by default for QMC and off for plain Monte Carlo; the distribution is the same.
- The optimal control-variate coefficient is estimated in-sample, which biases the estimate by O(1/n). Pass `controls=()` (or `control_variate=False`) to switch it off.
- Pathwise Greeks need a.s. differentiable payoffs (no digitals). Likelihood-ratio gamma has variance of order `1/dt^2`. The AAD tape is rebuilt per path and memory is O(operations); mixing variables from different tapes in `vietquant.numerics.aad` raises `ValueError` instead of silently dropping a derivative. `mc_greeks` covers European and arithmetic Asian options under single-asset GBM only.
- The closed-form barrier covers knock-outs only; compare knock-ins by parity on your own. `scramble="owen"` in `vietquant.numerics.sobol` is a Matoušek linear scramble plus digital shift, not fully nested Owen scrambling.
- MLMC supports European and trapezoid-Asian payoffs with Euler. The stopping rule is Giles' weak-error heuristic on the finest three levels (`max(1, L - 2)` to `L`, level 0 excluded): it targets the RMSE but does not guarantee it on a single run. Over seeds 0–19 the realised RMSE was 0.084 for `epsilon = 0.1` and 0.037 for `epsilon = 0.05`.

**Validation.**

| Check | Reference | Result |
|---|---|---|
| Continuous geometric Asian put, S = 80, X = 85, T = 0.25, r = 0.05, b = 0.08, sigma = 0.2 | Haug (1997) ch. 2.12: 4.69222 | 4.692221 (1.3e-6) |
| Down-and-out call with rebate 3, S = 100, X = 90, H = 95, T = 0.5, r = 0.08, b = 0.04, sigma = 0.25 | Haug (1997) ch. 2.10: 9.0246 | 9.024568 (3e-5) |
| 96 discrete / continuous geometric Asian cases (n = 4, 12; strikes, rates, dividends, vols) | QuantLib 1.44 `AnalyticDiscreteGeometricAveragePriceAsianEngine`, `AnalyticContinuousGeometricAveragePriceAsianEngine` | 2.8e-14 and 1.1e-13 |
| Up-out and down-out, call and put, same grid | QuantLib `AnalyticBarrierEngine` | 3.2e-14 |
| Arithmetic Asian, 12 fixings | QuantLib `MCDiscreteArithmeticAPEngine`, 400k paths: 6.10612 ± 0.00055 | QMC + Kemna–Vorst, 8,192 paths: 6.10627 ± 0.00058 |
| Sobol points, dimensions 1–256, first 64 points and a skipped start; Halton, 3 dimensions | scipy 1.17.1 `qmc.Sobol(scramble=False)`, `qmc.Halton` | identical (difference 0.0) |
| Brownian-bridge covariance `min(t_i, t_j)`; AAD gradients | exact identities / closed form | 1e-12; 2e-16 (Black–Scholes delta 1e-12) |
| European Monte Carlo, pathwise / LR / AAD delta, pathwise and AAD vega, LR gamma | Black–Scholes | within 3 standard errors in the test suite |
| Up-and-out call, bridge correction, 50 steps, 8,000 paths | closed form 3.3329 | within 3 standard errors; down-out call and up-out put also pass |

RMSE of a European call over 8 seeds (randomised Sobol with Brownian bridge against plain Monte Carlo):

| Paths | Plain MC | QMC |
|---|---|---|
| 1,024 | 0.41 | 0.054 |
| 4,096 | 0.145 | 0.0072 |
| 16,384 | 0.074 | 0.0020 |

MLMC against plain Euler Monte Carlo at the same variance budget, European call, averaged over seeds 0–19 (rerun after the stopping-rule change):

| Target epsilon | Realised RMSE | MLMC cost | Plain MC cost | Ratio |
|---|---|---|---|---|
| 0.1 | 0.084 | 90k | 286k | 3.2x |
| 0.05 | 0.037 | 494k | 2.66M | 5.4x |

Costs are Euler steps. A single run at `epsilon = 0.02` gave 8.6x before the stopping-rule change; it was not rerun.

## Rough Heston

**When to use it.** Realised volatility behaves like a rough process (Hurst exponent `H` near 0.1) and short-dated implied-vol skews are steeper than classical Heston can produce. Rough Heston (El Euch and Rosenbaum 2019) keeps a semi-closed characteristic function. With `alpha = H + 1/2`:

```text
dS = S sqrt(V) dW
V_t = V0 + 1/Gamma(alpha) integral_0^t (t - s)^(alpha - 1) [ lam (theta - V_s) ds + nu sqrt(V_s) dB_s ]
```

`H = 1/2` is classical Heston with `kappa = lam`, `sigma = nu`. The CF of `ln(S_T / S_0)` is `exp(theta lam I^1 h(u, T) + V0 I^(1 - alpha) h(u, T))`, where `h` solves the fractional Riccati equation

```text
D^alpha h = (-u^2 - i u) / 2 + (i u rho nu - lam) h + nu^2 h^2 / 2
```

| Function | Returns |
|---|---|
| `RoughHestonParams(hurst, lam, theta, nu, rho, v0)` | Parameters. |
| `fractional_riccati(u, t, params, *, steps, scheme="adams"/"implicit")` | The Riccati solution. |
| `rough_heston_cf(u, t, params, *, steps, method="adams"/"pade", pade_order, scheme)` | The CF. `method="adams"` is the Adams predictor-corrector scheme (Diethelm, Ford and Freed 2002); `method="pade"` is the Gatheral–Radoičić rational approximation. |
| `rough_heston_prices(s, strikes, t, r, q, params, kind, *, steps=100, u_max=200, panels=10, nodes=16, method, pade_order, scheme="implicit")`, `rough_heston_price` | Lewis (2001) integral on quadratically spaced Gauss–Legendre panels; one CF evaluation per node is shared by all strikes. |
| `rough_heston_implied_vols(s, strikes, t, r, q, params, ...)` | Implied vols through `derivatives.pricing.implied_vol`. |

```python
from vietquant.derivatives import (
    HestonModel, RoughHestonParams, cos_price, rough_heston_cf, rough_heston_implied_vols, rough_heston_prices,
)

p = RoughHestonParams(hurst=0.1, lam=0.3, theta=0.02, nu=0.3, rho=-0.7, v0=0.02)
ks = [80, 90, 100, 110, 120]
vols = rough_heston_implied_vols(100.0, ks, 0.25, 0.0, 0.0, p, steps=150)
print([f"{k}: {v:.4f}" for k, v in zip(ks, vols)])
print(rough_heston_cf(-1j, 1.0, p))                  # martingale check: phi(-i) = 1

# H = 1/2 is classical Heston: the error falls by 4 with every doubling of the steps
h = HestonModel(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
p5 = RoughHestonParams(hurst=0.5, lam=1.5768, theta=0.0398, nu=0.5751, rho=-0.5711, v0=0.0175)
ref = cos_price(h, 100.0, [100.0], 1.0)[0]
for steps in (40, 80, 160):
    rh = rough_heston_prices(100.0, [100.0], 1.0, 0.0, 0.0, p5, "call", steps=steps)[0]
    print(steps, round(rh, 6), f"{rh - ref:+.2e}")
```

```text
['80: 0.2418', '90: 0.1838', '100: 0.1165', '110: 0.0957', '120: 0.1147']
(1+0j)
40 5.784874 -2.82e-04
80 5.785085 -7.04e-05
160 5.785138 -1.76e-05
```

**Accuracy and cost.**

- The Adams scheme converges like `steps^-(1 + alpha)`, measured against the Mittag-Leffler solution of the linear case (exponent about -1.62 at `H = 0.1`); at `H = 1/2` that is `steps^-2`. Cost is `O(steps^2)` per frequency, with the convolution weights shared across frequencies.
- The explicit predictor is unstable when `nu |u| T / steps` is large. The pricer's default `scheme="implicit"` solves the corrector quadratic exactly and stays stable at the large `u` the slowly decaying integrand needs; `rough_heston_cf` defaults to `scheme="adams"`, and a non-finite result raises `ValueError`.
- The CF decays slowly in `u`. Check convergence by doubling `u_max` and `steps`, especially for short maturities, small `H` and far out-of-the-money strikes. For the example above the vols agree to four digits at `steps = 300` and at `u_max = 400`, except `K = 120`, which moves to 0.1146. The benchmark case at T = 1 day needs `u_max` of about 300 and 200 or more steps for 1e-3 relative accuracy at 2.5% out of the money.
- `rough_heston_cf(..., method="pade")` returns exactly 1 at `u = 0` and `u = -i`; `rough_heston_implied_vols` validates `t` first and raises `ValueError("t must be a positive finite number")` for `t <= 0` or non-finite.
- `method="pade"` is fast but only approximate for large `|u|`: at `H = 0.1`, `T = 1` the price error falls from about 1e-1 (order 2) to 5e-3 (order 5) on prices of 5–20. Use `method="adams"` for reference prices.

**Validation.**

| Check | Reference | Result |
|---|---|---|
| Rough Heston at `H = 1/2`, 160 steps | Fang–Oosterlee Table 3: 5.785155450 (accurate value 5.785155434, see the Fourier section) | within 3e-5; error ratio per doubling between 3 and 5 |
| ATM call, T = 1/252, `H = 0.12` | Boyarchenko, de Innocentis and Levendorskii, arXiv:2508.15080, Table 1: 5.0111443104e-3 | relative error 3e-6 (8e-7 at `steps = 800`, `u_max = 800`); parameters map to `lam = 0.1`, `nu = 0.1 x 0.331` |
| Put K = 0.975 / call K = 1.025 | 1.29117047e-4 / 9.16277402e-5 | relative 5e-4 / 6e-4 |
| Put K = 0.95 / call K = 1.05 | 2.4557955e-7 / 3.3118e-8 | absolute about 7e-10 / 6e-9 |
| Adams scheme, linear case (`nu -> 0`) | closed-form Mittag-Leffler solution | convergence rate `N^-1.62` |
| Adams scheme, `H = 0.1`, 800 and 1,600 steps | independent numpy Adams with exact piecewise-linear fractional integrals | CF difference 1e-13 and 1e-12 |
| Martingale condition | `phi(-i) = 1` | exact |
| Mean-variance Black–Scholes limit (`nu -> 0`) | Mittag-Leffler | only to 1.2e-3 on a price of 7.57: the Adams error grows like `u^2` at the large `u` the price integral needs |

Rough-volatility simulation (fractional Brownian motion, Hurst estimators) and signature features are documented in [Synthetic markets](synth.md) and [Research methods](research-methods.md#rough-volatility).

## Vietnam notes

- **No listed options.** There are no listed options on VN30 or on single stocks in Vietnam, so there is no live smile feed. The usable option-like quotes are **covered warrants (CWs)** issued by securities companies; these are typically European and cash-settled, but check each term sheet. All models above are therefore calibration and research tools applied to CW or issuer-quoted vols, or to simulated surfaces.
- **CW price.** Per warrant, `price = model price / conversion ratio` (`BS(S, K, T, sigma) / CR`, or the same with a CRR tree from [Derivatives pricing](derivatives.md)); to recover an implied vol, multiply the quote by `CR` and call `implied_vol`. The CW tick is 10 VND, which is about 0.3–2% of a 500–3,000 VND price, so implied vols have a grain of `tick / vega`. SVI/SSVI/SABR fits to a handful of CW strikes should be judged against that grain.
- **Underlying and hedge.** The VN30F future (tick 0.1 point, multiplier 100,000 VND per point, ±7% daily price band) is linear, so it is the hedge instrument for CW deltas, not an option underlying. Cash short selling is restricted, which is why a short-delta hedge of long CWs is done on VN30F. For a futures option use the futures price as `s` with `q = r`. The ±7% band is a practical cap on the `k` range of quotes, and it makes real return distributions non-lognormal: treat GBM and Heston prices as model values.
- **Clock.** HOSE trades 09:15–11:30 and 13:00–14:30 with ATO/ATC auctions. Take the forward from the last continuous price and measure `T` in trading time (for example 250 sessions per year) consistently with the vol quote; for Monte Carlo set `maturity` the same way.

A runnable example: a five-strike CW chain on a 80,000 VND stock, generated from a known SABR smile (`alpha = 0.25`, `beta = 1`, `rho = -0.4`, `nu = 0.8`), rounded to the 10 VND tick, then inverted to implied vols and refitted. The numbers are illustrative inputs, not market data.

```python
import math

from vietquant.derivatives import bs_price, bs_vega, implied_vol, sabr_calibrate, sabr_lognormal_vol

S, T, R, CR, TICK = 80_000.0, 0.5, 0.04, 5.0, 10.0      # CR: five warrants per share
strikes = [70_000.0, 75_000.0, 80_000.0, 85_000.0, 90_000.0]
fwd = S * math.exp(R * T)
true_vol = [sabr_lognormal_vol(fwd, k, T, 0.25, 1.0, -0.4, 0.8) for k in strikes]
quotes = [round(bs_price(S, k, T, R, v) / CR / TICK) * TICK for k, v in zip(strikes, true_vol)]
print("CW quotes (VND):", quotes)

iv = [implied_vol(p * CR, S, k, T, R) for p, k in zip(quotes, strikes)]
print("implied vols:", [round(v, 4) for v in iv])
print("one tick in vol points at K = 80,000:", round(TICK * CR / bs_vega(S, 80_000.0, T, R, 0.25) * 100, 3))

fit = sabr_calibrate(fwd, T, strikes, iv, beta=1.0)
print(round(fit.alpha, 4), round(fit.rho, 3), round(fit.nu, 3), f"{fit.rmse:.2e}")
```

```text
CW quotes (VND): [2650.0, 1920.0, 1310.0, 830.0, 500.0]
implied vols: [0.2818, 0.2679, 0.2565, 0.2458, 0.2403]
one tick in vol points at K = 80,000: 0.226
0.2509 -0.428 0.743 4.66e-04
```

The refit returns `rho` and `nu` that differ from the generating values by the tick rounding of five quotes (RMSE 4.7e-4 in vol): this is the resolution limit of CW-based calibration, not a model error.

## Limits

- Pure Python: the Fourier pricers, the PDE solver and the Monte Carlo engine are sized for calibration experiments and tests, not bulk pricing.
- No market data ships with the library; calibration has been run on synthetic quotes only.
- Constant interest rate and dividend yield throughout; no discrete dividends, no stochastic rates.
- `mc_greeks` and MLMC cover single-asset GBM European and Asian payoffs; the Heston and rough Heston models are priced by Fourier methods (and Heston by QE paths), not by the Monte Carlo engine.
- COS grids that would need `b > 700` (for example Heston with `T = 30`, `sigma = 3`) raise `ValueError` rather than return a number; use `lewis_price` or shorten the maturity.
- Results are model values and simulations. They do not suggest tradable performance or venue accuracy.

## References

- Fang, F. and Oosterlee, C. W. (2008), "A novel pricing method for European options based on Fourier-cosine series expansions", *SIAM J. Sci. Comput.* 31(2):826–848, doi:10.1137/080718061.
- Carr, P. and Madan, D. (1999), "Option valuation using the fast Fourier transform", *J. Comput. Finance* 2(4):61–73, doi:10.21314/JCF.1999.043. Lewis, A. (2001), "A simple option formula for general jump-diffusion and other exponential Lévy processes", SSRN 282110.
- Heston, S. (1993), *Rev. Financial Studies* 6(2):327–343, doi:10.1093/rfs/6.2.327. Albrecher, H., Mayer, P., Schoutens, W. and Tistaert, J. (2007), "The little Heston trap", *Wilmott* 2007(1):83–92.
- Andersen, L. (2008), "Simple and efficient simulation of the Heston stochastic volatility model", *J. Comput. Finance* 11(3):1–42, doi:10.21314/JCF.2008.189.
- Bates, D. (1996), *Rev. Financial Studies* 9(1):69–107, doi:10.1093/rfs/9.1.69. Merton, R. (1976), *J. Financial Economics* 3(1–2):125–144, doi:10.1016/0304-405X(76)90022-2. Kou, S. (2002), "A jump-diffusion model for option pricing", *Management Science* 48(8):1086–1101, doi:10.1287/mnsc.48.8.1086.166. Madan, D., Carr, P. and Chang, E. (1998), "The variance gamma process and option pricing", *European Finance Review* 2(1):79–105 (now *Review of Finance*). Barndorff-Nielsen, O. (1997), "Processes of normal inverse Gaussian type", *Finance and Stochastics* 2(1):41–68, doi:10.1007/s007800050032. Carr, P., Geman, H., Madan, D. and Yor, M. (2002), "The fine structure of asset returns: an empirical investigation", *J. Business* 75(2):305–333, doi:10.1086/338705.
- Gatheral, J. and Jacquier, A. (2014), "Arbitrage-free SVI volatility surfaces", *Quantitative Finance* 14(1):59–71, arXiv:1204.0646.
- Zeliade Systems (2009), "Quasi-explicit calibration of Gatheral's SVI model", white paper. Lee, R. (2004), "The moment formula for implied volatility at extreme strikes", *Math. Finance* 14(3):469–480, doi:10.1111/j.0960-1627.2004.00200.x.
- Hagan, P., Kumar, D., Lesniewski, A. and Woodward, D. (2002), "Managing smile risk", *Wilmott* (2002). Hagan, P. et al. (2014), "Arbitrage free SABR", *Wilmott* 2014(69):60–75, doi:10.1002/wilm.10290. Obłój, J. (2008), "Fine-tune your smile: correction to Hagan et al.", arXiv:0708.0998.
- Dupire, B. (1994), "Pricing with a smile", *Risk* 7(1) (January 1994). Gatheral, J. (2006), *The Volatility Surface: A Practitioner's Guide*, Wiley.
- Rannacher, R. (1984), "Finite element solution of diffusion problems with irregular data", *Numer. Math.* 43:309–327, doi:10.1007/BF01390130. Brennan, M. and Schwartz, E. (1977), "The valuation of American put options", *J. Finance* 32(2):449–462. Jaillet, P., Lamberton, D. and Lapeyre, B. (1990), "Variational inequalities and the pricing of American options", *Acta Appl. Math.* 21(3):263–289, doi:10.1007/BF00047211. Forsyth, P. and Vetzal, K. (2002), "Quadratic convergence for valuing American options using a penalty method", *SIAM J. Sci. Comput.* 23(6):2095–2122, doi:10.1137/S1064827500382324. Longstaff, F. and Schwartz, E. (2001), "Valuing American options by simulation: a simple least-squares approach", *Rev. Financial Studies* 14(1):113–147, doi:10.1093/rfs/14.1.113.
- Kemna, A. and Vorst, A. (1990), "A pricing method for options based on average asset values", *J. Banking & Finance* 14(1):113–129, doi:10.1016/0378-4266(90)90039-5. Reiner, E. and Rubinstein, M. (1991), "Breaking down the barriers", *Risk* (1991). Haug, E. (1997), *The Complete Guide to Option Pricing Formulas*, ch. 2. Broadie, M., Glasserman, P. and Kou, S. (1997), "A continuity correction for discrete barrier options", *Math. Finance* 7(4):325–349, doi:10.1111/1467-9965.00035. Beaglehole, D., Dybvig, P. and Zhou, G. (1997), "Going to extremes: correcting simulation bias in exotic option valuation", *Financial Analysts Journal* 53(1):62–68.
- Joe, S. and Kuo, F. (2008), "Constructing Sobol sequences with better two-dimensional projections", *SIAM J. Sci. Comput.* 30(5):2635–2654, doi:10.1137/070709359. Matoušek, J. (1998), "On the L2-discrepancy for anchored boxes", *J. Complexity* 14(4):527–556, doi:10.1006/jcom.1998.0489. Caflisch, R., Morokoff, W. and Owen, A. (1997), "Valuation of mortgage-backed securities using Brownian bridges to reduce effective dimension", *J. Comput. Finance* 1(1).
- Glasserman, P. (2004), *Monte Carlo Methods in Financial Engineering*, Springer. Giles, M. (2008), "Multilevel Monte Carlo path simulation", *Oper. Res.* 56(3):607–617, doi:10.1287/opre.1070.0496. Giles, M. and Glasserman, P. (2006), "Smoking adjoints: fast Monte Carlo Greeks", *Risk* (2006).
- El Euch, O. and Rosenbaum, M. (2019), "The characteristic function of rough Heston models", *Math. Finance* 29(1):3–38, doi:10.1111/mafi.12173. Gatheral, J. and Radoičić, R. (2019), "Rational approximation of the rough Heston solution", *Int. J. Theor. Appl. Finance* 22(3), doi:10.1142/S0219024919500109. Diethelm, K., Ford, N. and Freed, A. (2002), "A predictor-corrector approach for the numerical solution of fractional differential equations", *Nonlinear Dynamics* 29(1–4):3–22, doi:10.1023/A:1016592219341. Boyarchenko, S., de Innocentis, M. and Levendorskiĭ, S., "Fast reliable pricing and calibration of the rough Heston model", arXiv:2508.15080 (benchmark prices, Table 1).
