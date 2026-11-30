# High-frequency econometrics and order flow

This page covers four pure-Python modules for intraday data: realized volatility and covariance estimators that survive microstructure noise (`vietquant.stats.realized`), jump tests (`vietquant.stats.jumps`), Hawkes point-process models of order flow (`vietquant.pointprocess`) and exact fractional Brownian motion with Hurst estimators (`vietquant.synth.fbm`). They are research tools: every estimator is a model-based statistic computed on a sample, every number below comes from a simulation with a known answer, and none of it is a trading signal or a statement about live execution. Tick-level replay of strategies lives in [HFT backtesting](hft.md); how to test whether a result generalises lives in [model validation](model-validation.md).

All code is standard-library only and seeded. Snippets were run on this repository (`uv run --locked --no-sync python`) and the printed output is what they returned. The simulated days use the Vietnamese session layout (see [Vietnam notes](#vietnam-notes)) but contain no market data.

`vietquant.stats` re-exports the main realized-measure and jump-test names (for example `session_segments`, `tsrv`, `realized_kernel`, `hayashi_yoshida`, `bns_ratio_test`, `lee_mykland_test`), as do `vietquant.pointprocess` and `vietquant.synth` for their own. The snippets import from the defining modules (`vietquant.stats.realized`, `vietquant.stats.jumps`); the package-level names are the same objects.

## Modules

| Module | What it does |
|---|---|
| `stats.realized` | Session segmentation (`session_segments`, `segment_returns`); realized variance and semivariance; jump-robust variance (bipower, MinRV, MedRV) and quarticity; noise-robust variance (TSRV, MSRV, realized kernel, pre-averaging); noise estimates and the signature plot; asynchronous covariance (Hayashi–Yoshida, previous-tick). |
| `stats.jumps` | Four jump tests: BNS/Huang–Tauchen ratio test, Lee–Mykland (locates jumps), Aït-Sahalia–Jacod power-variation ratio, Andersen–Bollerslev–Dobrev intraday test (locates jumps). |
| `pointprocess.hawkes` | Univariate Hawkes models (`ExpHawkes`, `SumExpHawkes`, `powerlaw_hawkes`), exact likelihood and gradient, MLE and EM fits, exact and thinning simulation. |
| `pointprocess.multivariate` | `MultiHawkes`, spectral radius and stationary intensity, EM/MLE fits, and `fit_trade_sign_hawkes` for a buy/sell tape. |
| `pointprocess.diagnostics` | Time-rescaling residuals, exact Kolmogorov–Smirnov test, Q-Q data, Ljung–Box on residuals, bootstrap KS, `goodness_of_fit`, `branching_report`. |
| `synth.fbm` | Exact fractional Gaussian noise and Brownian motion (Davies–Harte, Cholesky, Hosking); Whittle and aggregated-variance Hurst estimators. |

Related estimators that already existed: `vietquant.synth.roughness_exponent` (Gatheral–Jaisson–Rosenbaum variogram estimator on a log-volatility series) and `vietquant.stats.hurst_exponent` (R/S or DFA on increments). See [synthetic markets](synth.md) and [research methods](research-methods.md#rough-volatility).

## Sessions, clocks and the large tick

Every estimator in `stats.realized` and `stats.jumps` accepts a flat sequence (one continuous segment) or a list of segments. Contributions are computed inside each segment and summed: no return, lag, kernel window or pre-averaging window ever crosses a gap. Price-based estimators need **log prices**.

`session_segments(times, prices, gap_seconds, log=True)` cuts tick data wherever consecutive timestamps differ by more than `gap_seconds` and returns `Segment(times, prices)` objects; `segment_returns(segments)` gives the per-segment log returns. For HOSE:

1. Drop the ATO (09:00–09:15) and ATC (14:30–14:45) prints. They are batch call-auction prices, not continuous trading, and one auction return would be read as a jump.
2. Choose `gap_seconds` well below the 5 400 s lunch break and above the longest quiet stretch you accept inside a session (300–900 s is typical).
3. The morning and afternoon sessions then become two segments. Pass one trading day at a time (or split days yourself) so the overnight gap never enters.

VN30F is a **large-tick** asset: at about 1 600 index points a tick of 0.1 point is roughly 6 bp, so the traded price is dominated by bid–ask bounce and trade-sign persistence. Two consequences:

- Calendar-time sampling (say every 5 s) produces many zero returns and returns that are mostly bounce. Prefer **tick time** (every trade, or every k-th trade) and read `signature_plot` before choosing the sampling step.
- Microstructure noise is **autocorrelated** (consecutive trades tend to hit the same side), while the default noise estimators assume i.i.d. noise. Pass explicit `omega2=`/`iq=` to the noise-robust estimators when you have a better estimate, and treat the automatic one as a starting point.

## Realized measures

**When to use.** Daily or intraday variance of a price series observed at high frequency, with or without jumps and microstructure noise. No listed options exist in Vietnam, so realized measures are the main volatility benchmark.

Notation (plain text; math rendering is not enabled in these docs). `r_i` are log returns inside one segment, `n` their count.

```text
RV   = sum r_i^2                      RS+ / RS- = sum r_i^2 * 1{r_i > 0 / < 0}
BV   = mu1^-2 * sum |r_i||r_{i-1}|    mu1 = sqrt(2/pi)            (jump-robust)
TP   = n * mu_{4/3}^-3 * sum |r_i|^{4/3}|r_{i-1}|^{4/3}|r_{i-2}|^{4/3},  mu_{4/3} = 0.8309
TSRV : S_K = (1/K) * sum_{j>=K} (Y_j - Y_{j-K})^2   (Y = log price)
       exact finite-sample form (K*Shat_K - RV)/(K-1), Shat_K = S_K * n/(n-K+1)
       adjust="zma" gives the paper's (S_K - (nbar/n)*RV)/(1 - nbar/n);  K* = (12 omega^4/IQ)^{1/3} n^{2/3}
MSRV : sum_i a_i * Shat_i,  a_i = 6 i (2i-M-1) / (M (M^2-1))        (sum a = 1, sum a/i = 0)
RK   : g0 + sum_{h=1..H} k(h/(H+1)) (g_h + g_-h), Parzen k, jittering m = 2,
       H* = 3.5134 * xi^{4/5} * n^{3/5},  xi^2 = omega^2 / sqrt(IQ)
PreAvg: rbar_i = sum_j g(j/k) r_{i+j}, g(x) = min(x, 1-x), k = ceil(0.5 sqrt(n)); the bias term
        psi1 * n * omega^2 / (k^2 * psi2) is subtracted
```

| Need | Function |
|---|---|
| Realized variance, semivariances (Barndorff-Nielsen–Kinnebrock–Shephard) | `realized_variance`, `realized_semivariances` |
| Jump-robust integrated variance | `bipower_variation`, `min_rv`, `med_rv` (Andersen–Dobrev–Schaumburg) |
| Integrated quarticity | `realized_quarticity`, `tripower_quarticity`, `quad_power_quarticity`, `min_rq`, `med_rq` |
| Noise-robust integrated variance | `tsrv`, `msrv`, `realized_kernel` (Parzen), `preaveraging_variance` |
| Noise level and sampling choice | `noise_variance(returns, method)`, `method` is `"rv"` or `"autocov"`, `signature_plot(prices, max_step)` |
| Covariance and correlation | `realized_covariance`, `realized_correlation`, `hayashi_yoshida`, `hayashi_yoshida_correlation`, `previous_tick_covariance` |

### Example: a VN-style day with a jump and 2 bp of noise

One simulated day: 1-minute log prices over 09:15–11:30 and 13:00–14:30 (225 observations), 1.2% daily volatility, 2 bp i.i.d. noise and one injected 0.8% jump in the afternoon. The true diffusive integrated variance is `0.012^2 = 1.44e-4`; the jump adds `0.008^2 = 6.4e-5`.

```python
import math
import random

from vietquant.stats.realized import (
    bipower_variation, med_rv, msrv, noise_variance, preaveraging_variance, realized_kernel, realized_variance,
    segment_returns, session_segments, tsrv,
)
from vietquant.stats.jumps import bns_ratio_test, lee_mykland_test

rng = random.Random(7)
times, logp, x = [], [], math.log(1600.0)
sd = 0.012 / math.sqrt(225)
for minute in list(range(0, 135)) + list(range(225, 315)):
    sec = (9 * 3600 + 15 * 60) + minute * 60 if minute < 135 else 13 * 3600 + (minute - 225) * 60
    x += rng.gauss(0, sd)
    if minute == 260:
        x += 0.008
    times.append(sec)
    logp.append(x + rng.gauss(0, 0.0002))
segs = session_segments(times, [math.exp(v) for v in logp], gap_seconds=300, log=True)
print("segments", [len(s.prices) for s in segs])
r = segment_returns(segs)
print("returns per segment", [len(z) for z in r])
print(f"RV      {realized_variance(r):.6g}")
print(f"BV      {bipower_variation(r):.6g}")
print(f"MedRV   {med_rv(r):.6g}")
print(f"TSRV    {tsrv(segs):.6g}")
print(f"MSRV    {msrv(segs):.6g}")
print(f"RK      {realized_kernel(segs):.6g}")
print(f"PreAvg  {preaveraging_variance(segs):.6g}")
print(f"omega2 rv/autocov {noise_variance(r,'rv'):.3g} / {noise_variance(r,'autocov'):.3g}")
b = bns_ratio_test(r)
print(f"BNS z={b.statistic:.2f} p={b.p_value:.4f} reject={b.reject}")
lm = lee_mykland_test(r, window=30)
print("LM flagged", lm.flagged, f"stat={lm.statistic:.2f}")
```

```text
segments [135, 90]
returns per segment [134, 89]
RV      0.000274254
BV      0.000204025
MedRV   0.000174719
TSRV    0.00020174
MSRV    0.000220237
RK      0.000227937
PreAvg  0.000204707
omega2 rv/autocov 6.15e-07 / 1.64e-07
BNS z=4.90 p=0.0000 reject=True
LM flagged (168,) stat=19.59
```

Reading the output (one seeded draw, so sampling error is large):

- RV is the largest: it contains the jump **and** the noise (2 bp noise at 1-minute spacing).
- BV and MedRV remove most of the jump but not the noise.
- TSRV, MSRV, the realized kernel and pre-averaging remove the noise and estimate the quadratic variation, i.e. diffusion plus jump (about `2.08e-4`), so they sit above BV. Single-day differences among them are within sampling error.
- The BNS ratio test rejects the no-jump null; Lee–Mykland flags return 168, the injected jump (the afternoon segment's returns start at index 134, so it is that segment's 35th return). BNS tells you *that* there is a jump, Lee–Mykland tells you *where*.
- Lee–Mykland's window `K` counts returns and never crosses a segment gap. Its default is `ceil(sqrt(252 * obs_per_day))` with `obs_per_day` the mean segment length (here 111.5, so `K = 168`). That is longer than either session, so the default call raises a `ValueError` saying every segment has at most 167 returns; we passed `window=30` for this single day. See the jump-test pitfalls on window length.

### Tick time and bounce noise

The next day simulates a large-tick tape: 20 000 trades, 1.2% daily volatility, and every trade prints half a tick (0.05 point at 1 600) above or below the efficient price, with the side persisting (it flips with probability 0.3). The true integrated variance is `1.44e-4`; the bounce variance is `omega^2 = (0.05/1600)^2 = 9.8e-10`.

```python
import math
import random

from vietquant.stats.realized import (
    noise_variance, preaveraging_variance, realized_kernel, realized_variance, segment_returns, signature_plot, tsrv,
)

rng = random.Random(11)
n = 20000
base = math.log(1600.0)
sd = 0.012 / math.sqrt(n)               # 1.2% daily vol over 20000 trades
eff, s, lp = base, 1, []
for _ in range(n + 1):
    eff += rng.gauss(0, sd)
    if rng.random() > 0.7:               # trade sign flips w.p. 0.3: persistent signs
        s = -s
    lp.append(eff + s * 0.05 / 1600.0)   # half a tick (0.05 pt) of bounce
iv = 0.012 ** 2
r = segment_returns([lp])
print(f"true IV        {iv:.3e}")
print(f"RV (all ticks) {realized_variance(r):.3e}")
sp = signature_plot([lp], 60)
for k in (1, 2, 5, 10, 20, 50):
    print(f"step {k:>2}: RV = {sp.rv[k-1]:.3e}  ({sp.n_returns[k-1]:.0f} returns)")
print(f"omega2 rv/autocov {noise_variance(r, 'rv'):.2e} / {noise_variance(r, 'autocov'):.2e}")
print(f"TSRV   {tsrv([lp]):.3e}")
print(f"RK     {realized_kernel([lp]):.3e}")
print(f"PreAvg {preaveraging_variance([lp]):.3e}")
```

```text
true IV        1.440e-04
RV (all ticks) 1.671e-04
step  1: RV = 1.671e-04  (20000 returns)
step  2: RV = 1.584e-04  (10000 returns)
step  5: RV = 1.499e-04  (3999 returns)
step 10: RV = 1.473e-04  (1999 returns)
step 20: RV = 1.452e-04  (999 returns)
step 50: RV = 1.340e-04  (399 returns)
omega2 rv/autocov 4.18e-09 / 4.34e-10
TSRV   1.497e-04
RK     1.439e-04
PreAvg 1.324e-04
```

- **Signature plot.** RV at every trade is 16% above the truth (`1.67e-4` against `1.44e-4`). It falls as the step grows and is closest to the truth around steps 10–20 (`1.47e-4`, `1.45e-4`). At step 50 it is `1.34e-4`, below the truth: only about 400 returns remain and one draw carries a sampling error of order `sqrt(2/399)`, about 7%. Use the plot to choose a tick-time step, not to read a single value.
- **Noise estimates are poor with persistent signs.** `"rv"` gives `4.2e-9` (4x the true `9.8e-10`) and `"autocov"` gives `4.3e-10` (0.44x). Both assume i.i.d. noise. If you know the tick size, `omega2 = (tick/2/price)^2` is a better input.
- TSRV (`1.50e-4`), the realized kernel (`1.44e-4`) and pre-averaging (`1.32e-4`) with default tuning bracket the truth within about 8%; they are not interchangeable on a single draw.

### Asynchronous covariance

When two instruments trade at different times (VN30F and a constituent stock; a thin stock and the index), sampling both on a calendar grid and taking the covariance biases it toward zero (the Epps effect). `hayashi_yoshida(x, y)` sums products of returns over *overlapping* observation intervals and needs no synchronisation; `previous_tick_covariance(x, y, step)` is the grid benchmark.

```python
import math
import random

from vietquant.stats.realized import Segment, hayashi_yoshida, hayashi_yoshida_correlation, previous_tick_covariance

rng = random.Random(4)
# two correlated log-price paths (rho 0.8), observed at independent Poisson times (about every 25 s) over 5 h
T, rho, sd = 18000.0, 0.8, 0.0002   # per-second vol 2e-4
wx, wy = [0.0], [0.0]
for i in range(int(T)):
    z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
    wx.append(wx[-1] + sd * z1)
    wy.append(wy[-1] + sd * (rho * z1 + math.sqrt(1 - rho**2) * z2))
def sample(w, rate):
    t, ts, ps = 0.0, [], []
    while True:
        t += rng.expovariate(rate)
        if t >= T:
            break
        ts.append(t)
        ps.append(w[int(t)])
    return Segment(tuple(ts), tuple(ps))
x, y = sample(wx, 1 / 25), sample(wy, 1 / 25)
true_cov = rho * sd**2 * T
print(f"true covariance       {true_cov:.3e}")
print(f"Hayashi-Yoshida       {hayashi_yoshida(x, y):.3e}")
print(f"previous-tick, 5 s    {previous_tick_covariance(x, y, 5.0):.3e}")
print(f"previous-tick, 300 s  {previous_tick_covariance(x, y, 300.0):.3e}")
print(f"HY correlation        {hayashi_yoshida_correlation(x, y):.3f}")
```

```text
true covariance       5.760e-04
Hayashi-Yoshida       5.265e-04
previous-tick, 5 s    5.861e-05
previous-tick, 300 s  4.947e-04
HY correlation        0.738
```

Both series are observed about every 25 s, with a true correlation of 0.8. At a 5 s grid previous-tick sampling recovers about 10% of the true covariance; at 300 s it recovers 86%; Hayashi–Yoshida recovers 91% from the raw ticks (a single draw with the sampling error of 18 000 s of data). `previous_tick_covariance` skips grid points at the start of a window until both assets have a tick inside the window, so it never borrows the previous segment's last tick (it raises `ValueError` only when a window has fewer than two usable grid points). Hayashi–Yoshida is not noise-robust: check each leg's signature plot before feeding it large-tick prices.

### Pitfalls

- `noise_variance(..., "rv")` is `RV/(2n)`: biased upward by `IV/(2n)`. In a 1 000-tick test with `omega^2 = 4e-8` it gave `5e-8`. `"autocov"` is unbiased for i.i.d. noise but can be negative in a short sample (returned as is). Both are wrong for autocorrelated noise.
- `tsrv`'s automatic `K` falls to 2 when noise is small relative to `IV/n`. That is correct but noisy.
- The MSRV scale count `M` is a plug-in calibrated to published oracle-tuned values (8, 18, 38 in the paper's simulations). Override with `m=`.
- The realized kernel has a small positive bias, of order `n*omega^2/H^2`: +2.8% of IV in a 1 000-tick, 2 bp test. Pre-averaging can be negative on very short segments.
- `previous_tick_covariance` needs explicit `windows=[(start, end), ...]` when either input has several segments. Grid points are skipped until both assets have a tick inside the window, so a window may start in a gap (for instance inside the lunch break) without reusing a stale price; it raises `ValueError` only if fewer than two usable grid points remain.
- `bipower_variation` and the other power-variation functions apply an `n/(n-1)`-type small-sample factor by default; pass `small_sample=False` to match references that do not (for instance R `highfrequency`).
- Not provided: a pairwise or positive-semidefinite multivariate noise-robust covariance, and an intraday seasonality estimator.

## Jump tests

| Test | Function | Locates jumps? | Notes |
|---|---|---|---|
| Ratio test of BV against RV | `bns_ratio_test(r, alpha=0.05, quarticity="tripower")` (or `"quadpower"`) | No | `Z = sqrt(n) (RV-BV)/RV / sqrt(theta * max(1, TP/BV^2))`, `theta = pi^2/4 + pi - 5 = 0.6090` (Huang–Tauchen form). |
| Lee–Mykland | `lee_mykland_test(r, alpha=0.01, window=None)` | Yes | `L_i = r_i / sigma_i`, `sigma_i^2 = (1/(K-2)) sum abs(r_j) abs(r_{j-1})` over the `K-1` returns *before* `i` (causal); jump if `(abs(L_i) - C_n)/S_n > beta*`, `beta* = -ln(-ln(1-alpha))` (4.6001 at 1%). |
| Aït-Sahalia–Jacod | `aj_power_variation_test(r, p=4.0, k=2, alpha=0.05)` | No | `S = B(p,k)/B(p,1) -> k^{p/2-1}` without jumps, `1` with jumps. |
| Andersen–Bollerslev–Dobrev | `abd_intraday_test(r, alpha=0.05, periodicity=None)` | Yes | Sidak threshold on `abs(r_i) / (f_i sqrt(BV/n))`; `periodicity` is the intraday seasonal factor `f_i`. |

Results are frozen dataclasses (`JumpTestResult` and subclasses) with `statistic`, `p_value`, `alpha`, `reject`, `flagged` (indices into the concatenated returns) and `n`.

Pitfalls:

- All four need returns on **one scale**: remove the open and close auctions, split at lunch, and use noise-robust returns (about 5-minute bars, or a tick-time step from the signature plot). Noise-dominated returns look like jumps.
- Lee–Mykland with a short window is over-sized: at nominal 5% with `n = 1000`, `K = 50` rejected 17% of null samples. Use the paper's `K` (`lee_mykland_window(obs_per_day)`, `ceil(sqrt(252 * obs_per_day))`) or larger. The first `K - 1` returns of each segment are untestable, and `K` never crosses a gap: with 225 returns a day split at lunch, `K = 239` exceeds both sessions and the call raises a `ValueError`. Pass a smaller `window`, pass `obs_per_day` (it is the mean segment length by default, so a flat multi-day series needs it explicitly; give either `window` or `obs_per_day`, not both), or do not split at lunch.
- Remove intraday seasonality before testing (`abd_intraday_test(periodicity=...)`, which divides the returns by the factor *before* computing the bipower scale); the U-shaped volume profile otherwise looks like jumps at the open and close.
- Aït-Sahalia–Jacod has little power against **one** large jump on top of a diffusion (the jump inflates the variance estimate); it is good against jump-dominated paths.
- `bns_ratio_test` cannot locate jumps; use Lee–Mykland or ABD for that.

## Hawkes processes for order flow

**When to use.** Trades, quote updates and cancellations arrive in clusters: an event raises the chance of more events for a while. A Hawkes process models this with the conditional intensity

```text
lambda(t) = mu + sum_{t_i < t} phi(t - t_i),        phi(s) = sum_k alpha_k * exp(-beta_k * s)
```

`mu` is the background rate (events per time unit, e.g. per second), `alpha` the jump in intensity per event and `beta` its decay rate. The **branching ratio** `n = alpha / beta` is the mean number of direct children of one event. The process is stationary iff `n < 1`, with mean rate `mu / (1 - n)`; in that regime `n` is also the share of events triggered by earlier events. With several exponentials, `n = sum_k alpha_k / beta_k`. `powerlaw_hawkes` builds a power-law kernel as a geometric grid of exponentials.

Estimation (all on `[0, T]` with an empty history before 0):

```text
log L = sum_i log lambda(t_i) - integral_0^T lambda(t) dt
B_k(t_i) = 1 + exp(-beta_k (t_i - t_{i-1})) * B_k(t_{i-1})           (Ozaki recursion, O(n K))
```

- `fit_exp_mle` maximises `log L` by BFGS in `(log mu, logit n, log beta)`, so `mu, beta > 0` and `0 < n < 1` hold throughout; standard errors are the inverse observed information.
- `fit_exp_em` is the Veen–Schoenberg EM: event `i` is an immigrant with probability `mu / lambda(t_i)` and a child of `j` with probability `alpha exp(-beta (t_i - t_j)) / lambda(t_i)`.
- `simulate_exact` is Dassios–Zhao for the exponential kernel; `simulate_thinning` is Ogata thinning for any model.
- Time rescaling: under the true model, `tau_i = Lambda(t_i) - Lambda(t_{i-1})` are i.i.d. Exp(1), where `Lambda` is the compensator. `goodness_of_fit` tests this with an exact Kolmogorov–Smirnov p-value (Marsaglia–Tsang–Wang) for `n <= 140` and a Stephens-corrected asymptotic one above, plus Ljung–Box on the residuals.

### Example: fit, diagnose, read the branching ratio

```python
from vietquant.pointprocess import (
    ExpHawkes, branching_report, fit_exp_mle, goodness_of_fit, ks_exp1, poisson_residuals, simulate_exact,
)

true = ExpHawkes.from_branching(mu=0.5, branching=0.6, beta=2.0)
t = simulate_exact(true, 1500.0, seed=1, burn_in=50.0)       # stationary draw on [0, 1500]
fit = fit_exp_mle(t, 1500.0)
print(f"{len(t)} events: mu={fit.mu:.3f}±{fit.se_mu:.3f} n={fit.branching:.3f}±{fit.se_branching:.3f} "
      f"beta={fit.beta:.3f}±{fit.se_beta:.3f} ll={fit.loglik:.2f}")
g = goodness_of_fit(fit, t, lags=10)
print(f"Hawkes  KS D={g.ks.statistic:.3f} p={g.ks.p_value:.3f} ({g.ks.method}); "
      f"residual mean {g.residual_mean:.3f}, variance {g.residual_variance:.3f}")
print(f"Poisson KS p={ks_exp1(poisson_residuals(t, 1500.0)).p_value:.1e}")
r = branching_report(fit)
print(f"{r.status}: n={r.branching:.3f}, 95% CI ({r.ci[0]:.3f}, {r.ci[1]:.3f}), half-life {r.half_life[0]:.3f}")
```

```text
1762 events: mu=0.522±0.028 n=0.555±0.025 beta=2.217±0.172 ll=-1042.69
Hawkes  KS D=0.015 p=0.819 (asymptotic); residual mean 0.999, variance 1.007
Poisson KS p=6.7e-63
subcritical: n=0.555, 95% CI (0.506, 0.605), half-life 0.313
```

The true values are `mu = 0.5`, `n = 0.6`, `beta = 2`. This path lands 1.8 standard errors below the true `n` and 1.3 above `beta`; that is normal for a single path. The Hawkes fit passes the time-rescaling test while the best Poisson fit is rejected at p of about `1e-62`, which is what "clustered flow" looks like. `branching_report` gives the status (`subcritical`, ...), the 95% confidence interval for `n`, the half-life `ln 2 / beta` of the kernel and the stationary rate.

### Example: VN sessions and the lunch break

An event stream observed over 09:15–11:30 and 13:00–14:30 has a 5 400 s hole that is not a quiet period but simply absent from the trading clock. Fit it on a clock without the hole: either fit each continuous session separately or cut the lunch break out of the time axis. Here a process with `mu = 0.04`/s, `n = 0.6`, `beta = 0.5`/s is simulated on the trading-time clock (13 500 s), shown on the wall clock, and fitted three ways. The last two rows round the timestamps to whole seconds, as a 1-second feed would, when `1/beta` is 2 s.

```python
import random

from vietquant.pointprocess import ExpHawkes, fit_exp_mle, simulate_exact

OPEN, LUNCH0, LUNCH1 = 9 * 3600 + 15 * 60, 11 * 3600 + 30 * 60, 13 * 3600
S1 = LUNCH0 - OPEN                      # 8100 s of morning session
T = S1 + (14 * 3600 + 30 * 60 - LUNCH1)  # 13 500 s of continuous trading
true = ExpHawkes.from_branching(mu=0.04, branching=0.6, beta=0.5)
trading = simulate_exact(true, T, seed=3, burn_in=200.0)    # events on the trading-time clock
wall = [OPEN + t if t < S1 else LUNCH1 + (t - S1) for t in trading]   # what the tape shows
print(len(wall), "events; first/last wall clock:", round(wall[0]), round(wall[-1]))

clock = [w - OPEN for w in wall]                   # naive: wall-clock seconds since 09:15
naive = fit_exp_mle(clock, clock[-1] + 1.0)
print("naive      ", f"mu={naive.mu:.4f} n={naive.branching:.3f} beta={naive.beta:.3f} ll={naive.loglik:.1f}")
cut = [w - OPEN if w < LUNCH0 else w - OPEN - (LUNCH1 - LUNCH0) for w in wall]   # lunch removed
fixed = fit_exp_mle(cut, T)
print("lunch cut  ", f"mu={fixed.mu:.4f} n={fixed.branching:.3f} beta={fixed.beta:.3f} ll={fixed.loglik:.1f}")
print("truth      ", "mu=0.0400 n=0.600 beta=0.500")

# 1-second feed: timestamps rounded down to whole seconds, ties jittered inside the second
rnd = sorted(float(int(t)) for t in cut)
ties = len(rnd) - len(set(rnd))
f_round = fit_exp_mle(rnd, T)
rng = random.Random(5)
jit = sorted(int(t) + rng.random() for t in cut)
f_jit = fit_exp_mle(jit, T)
print("ties", ties)
print("rounded    ", f"mu={f_round.mu:.4f} n={f_round.branching:.3f} beta={f_round.beta:.3f}")
print("jittered   ", f"mu={f_jit.mu:.4f} n={f_jit.branching:.3f} beta={f_jit.beta:.3f}")
```

```text
1307 events; first/last wall clock: 33323 52199
naive       mu=0.0234 n=0.661 beta=0.394 ll=-3759.8
lunch cut   mu=0.0387 n=0.601 beta=0.473 ll=-3597.8
truth       mu=0.0400 n=0.600 beta=0.500
ties 270
rounded     mu=0.0424 n=0.563 beta=0.270
jittered    mu=0.0385 n=0.602 beta=0.455
```

Fitting the wall-clock axis, with the lunch break inside the observation window, understates `mu` (`0.023` against `0.040`) and `beta` and overstates `n` (`0.661` against `0.600`): the fit has to explain 5 400 s of silence. With the lunch removed the fit recovers the parameters and the log-likelihood is higher by about 160. Tied timestamps are treated as simultaneous: they do not excite each other, only strictly earlier events do. At 1-second resolution the 270 ties among 1 307 events still bias the rounded fit (`beta = 0.270` against 0.5, `n = 0.563` against 0.6) while the jittered fit is close to the truth. The effect is much larger when `1/beta` is comparable to the resolution:

```python
import random
from vietquant.pointprocess import ExpHawkes, fit_exp_mle, simulate_exact
true = ExpHawkes.from_branching(mu=0.4, branching=0.6, beta=5.0)
T = 600.0
t = simulate_exact(true, T, seed=3, burn_in=50.0)
print(len(t), "events; truth mu=0.400 n=0.600 beta=5.000")
def show(name, x):
    f = fit_exp_mle(x, T)
    print(f"{name:<10} mu={f.mu:.3f} n={f.branching:.3f} beta={f.beta:.3g} converged={f.converged}")
    if f.message:
        print("           ", f.message)
show("exact", t)
show("rounded", sorted(float(int(v)) for v in t))
rng = random.Random(5)
show("jittered", sorted(int(v) + rng.random() for v in t))
```

```text
573 events; truth mu=0.400 n=0.600 beta=5.000
exact      mu=0.368 n=0.617 beta=4.74 converged=True
rounded    mu=0.858 n=0.104 beta=0.344 converged=True
jittered   mu=0.367 n=0.618 beta=2.65 converged=True
```

With `beta = 5`/s (`1/beta = 0.2` s) and timestamps rounded to whole seconds, the fit does not run away (earlier versions let tied events excite each other, which sent `beta` to astronomically large values), but it is badly biased: `n = 0.104` against 0.6, `mu = 0.858` against 0.4, `beta = 0.344`, and it still reports `converged=True`. The fit result has `converged` and `message` fields that flag optimiser failures and a decay rate implausibly fast for the smallest positive gap, but a smooth, wrong optimum like this one is not caught. Jittering the ties uniformly inside the second restores `n` and `mu` to the unrounded fit's values, but `beta` stays biased low (2.65 against 4.74 unrounded): the information about sub-second decay is gone. **Only trust decay rates that are slower than the timestamp resolution**, and jitter ties.

### Buy and sell flow

`MultiHawkes(mu, alpha, beta)` has `lambda_i(t) = mu_i + sum_j sum_{t_k^j < t} alpha_ij exp(-beta_ij (t - t_k^j))`. With `Phi_ij = alpha_ij / beta_ij` the process is stationary iff the spectral radius `rho(Phi) < 1`, and the mean intensity is `(I - Phi)^{-1} mu`. `fit_multivariate_em` and `fit_multivariate_mle` accept `beta_mode="shared" | "source" | "pair"`. `fit_trade_sign_hawkes(times, signs, horizon)` fits the buy (`+1`) and sell (`-1`) streams of one tape and returns a fit and a `TradeSignSummary`: same-side `self_branching`, opposite-side `cross_branching`, spectral radius, stationary rates and imbalance.

```python
from vietquant.pointprocess import MultiHawkes, fit_multivariate_em, fit_trade_sign_hawkes, spectral_radius
from vietquant.pointprocess.multivariate import simulate

mv = MultiHawkes([0.25, 0.25], [[0.8, 0.2], [0.2, 0.8]], 2.0)      # buys, sells
s = simulate(mv, 800.0, seed=21, burn_in=50.0)
print([len(x) for x in s])
f = fit_multivariate_em(s, 800.0)
print("stationary intensity", [round(v, 3) for v in f.stationary_intensity], "rho", round(f.spectral_radius, 3))
print("Phi", [[round(v, 3) for v in row] for row in f.branching_matrix])
print("truth Phi", [[0.4, 0.1], [0.1, 0.4]], "rho", round(spectral_radius([[0.4, 0.1], [0.1, 0.4]]), 3))

tape = sorted([(t, 1) for t in s[0]] + [(t, -1) for t in s[1]])   # one signed trade tape
times, signs = [t for t, _ in tape], [d for _, d in tape]
fit, summ = fit_trade_sign_hawkes(times, signs, 800.0, method="em")
print(f"self {summ.self_branching:.3f}  cross {summ.cross_branching:.3f}  rho {summ.spectral_radius:.3f}  "
      f"rates {summ.stationary_rate[0]:.3f}/{summ.stationary_rate[1]:.3f}  imbalance {summ.imbalance:+.3f}")
```

```text
[383, 409]
stationary intensity [0.479, 0.511] rho 0.502
Phi [[0.379, 0.108], [0.087, 0.426]]
truth Phi [[0.4, 0.1], [0.1, 0.4]] rho 0.5
self 0.403  cross 0.097  rho 0.502  rates 0.479/0.511  imbalance -0.033
```

The true `Phi` is `[[0.4, 0.1], [0.1, 0.4]]` (`rho = 0.5`). Same-side branching (order splitting, herding) is about four times the opposite-side response. As with the univariate fit, one path moves the entries by a few hundredths.

### Pitfalls

- **Empty start and edge effects.** Fits assume no events before time 0. Use `burn_in` when simulating stationary data and `T >> 1/beta`. The EM `beta` update ignores the right-censoring of the last events (an `O(1/(beta T))` effect: on one test path EM gave `beta = 2.102` against the MLE `2.096`).
- **Near criticality (`n > 0.8`)** makes estimates fragile and EM very slow; `n` and `mu` are strongly negatively correlated (see `fit.cov`). Read `branching_report(...).status`.
- **Intraday seasonality** (U-shaped volume) looks like excitation. Fit per session piece, or rescale time by a deterministic intraday curve before fitting, and never fit across the lunch break without cutting it out.
- **KS with estimated parameters is conservative.** Use `goodness_of_fit(..., bootstrap=N)` or `bootstrap_ks_pvalue`, which refits every replicate. `goodness_of_fit` needs at least 2 events and clamps `lags` to `n - 1`; `poisson_residuals` raises `ValueError` for unsorted times or a horizon before the last event.
- **Check `fit.converged` and `fit.message`.** `converged=False` flags an optimiser failure or a resolution problem; do not read the parameters of such a fit.
- **Weak identification.** Several exponentials and the power-law fit are only weakly identified from a few thousand events; read the standard errors and compare AIC with the single-exponential fit. `fit_sumexp_mle` and `fit_powerlaw_mle` are only smoke-tested.
- **Multivariate fits.** The MLE keeps `alpha` strictly positive, so an absent edge converges to a tiny value with a large or `nan` standard error; EM leaves unexcited pairs at exactly 0. Only the exponential kernel is supported. Standard errors are `nan` when the observed information is singular. `fit_multivariate_mle` always returns a stationary fit (`rho(Phi) < 1`) and rejects a non-stationary `start`; `fit_multivariate_em(..., require_stationary=False)` returns a non-stationary fixed point with `converged=False` and a message instead of raising, and `fit_trade_sign_hawkes` reports such a fit as `stationary_rate=(inf, inf)` and `imbalance=nan`.
- **No look-ahead inside `intensity` and `compensator`** (left limits), but every fit uses the whole sample: these are research diagnostics, not forecasts.
- There is no fixed-`beta` univariate fit; `fit_exp_mle` always estimates `beta`. `expected_count(model, T)` is the exact expected number of events from an empty start (a matrix exponential), also for stiff and power-law models.

## Fractional Brownian motion and the Hurst exponent

**When to use.** To simulate paths with persistent (`H > 1/2`) or rough (`H < 1/2`) increments with the exact covariance, and to estimate `H` from a series. Fractional Gaussian noise (fGn) with Hurst exponent `H` in `(0, 1)` is the stationary Gaussian sequence with autocovariance

```text
gamma(k) = ( |k+1|^(2H) - 2 |k|^(2H) + |k-1|^(2H) ) / 2
```

and fBm is its cumulative sum, `Var(B_t) = t^(2H)`. `H = 1/2` is white noise (Brownian motion), `H < 1/2` is anti-persistent ("rough"), `H > 1/2` persistent.

Samplers, selected with `method=` in `fgn_paths(n_steps, n_paths, rng, hurst=...)` and `fbm_paths(n_steps, n_paths, rng, hurst=..., horizon=1.0)` (`fbm_paths` returns `n_steps + 1` points starting at 0):

| `method` | Cost | Notes |
|---|---|---|
| `"davies-harte"` (default) | `O(n log n)` | Circulant embedding, two paths per FFT. A negative eigenvalue raises `CirculantEmbeddingError`; `fallback=True` switches to Cholesky and emits a `RuntimeWarning`. It cannot happen for fGn with `0 < H < 1`, but it is checked. |
| `"cholesky"` | `O(n^3)` | Exact, for small `n`. |
| `"hosking"` | `O(n^2)` per path | Durbin–Levinson recursion. |

Estimators:

| Function | Estimates | Input |
|---|---|---|
| `hurst_whittle(x)` | Gaussian Whittle MLE with the exact fGn spectral density; `WhittleFit(hurst, stderr, sigma2)` | increments |
| `hurst_aggregated_variance(x)` | slope of `log Var(block mean)` against `log m`, equal to `2H - 2` | increments |
| `synth.roughness_exponent(log_vol)` | Gatheral–Jaisson–Rosenbaum variogram estimator, `q` in `{0.5, 1, 1.5, 2, 3}` | **levels** (e.g. log realized volatility) |
| `stats.hurst_exponent(x, method="rs")` (or `"dfa"`) | R/S (default, Anis–Lloyd corrected) or detrended fluctuation analysis | increments |

```python
import random
from vietquant.synth import fbm_paths, fgn_paths, hurst_whittle, hurst_aggregated_variance, roughness_exponent
from vietquant.stats import hurst_exponent

rng = random.Random(7)
x = fgn_paths(1024, 1, rng, hurst=0.3)[0]
fit = hurst_whittle(x)
print(f"Whittle H = {fit.hurst:.3f} +- {fit.stderr:.3f}; aggregated variance H = {hurst_aggregated_variance(x):.3f}")
path = fbm_paths(1000, 1, rng, hurst=0.1)[0]
print(f"GJR roughness on fBm(H=0.1) levels: {roughness_exponent(path).hurst:.3f}")
print(f"DFA on fGn(H=0.3): {hurst_exponent(x, method='dfa'):.3f}")
```

```text
Whittle H = 0.313 +- 0.018; aggregated variance H = 0.157
GJR roughness on fBm(H=0.1) levels: 0.120
DFA on fGn(H=0.3): 0.302
```

The aggregated-variance estimate (0.157 on 1 024 points, true 0.3) is a typical bad draw: its standard deviation is about 0.05 at `n = 2048` and 0.024 at `n = 8192` in the test calibration. Prefer Whittle when a Gaussian fGn model is plausible. A closer look at the Whittle estimator and at the level/increment distinction:

```python
import random
from vietquant.synth import fbm_paths, fgn_autocovariance, fgn_paths, hurst_whittle

rng = random.Random(3)
print([round(v, 4) for v in fgn_autocovariance(0.3, 4)])        # gamma(0..3) for H = 0.3
for H in (0.1, 0.3, 0.5, 0.7):
    ests = [hurst_whittle(fgn_paths(1024, 1, rng, hurst=H)[0]).hurst for _ in range(10)]
    print(H, round(sum(ests) / len(ests), 3))
p = fbm_paths(1024, 1, rng, hurst=0.3)[0]
print(len(p), p[0])
print("Whittle on levels:", round(hurst_whittle(p).hurst, 3))
print("Whittle on differences:", round(hurst_whittle([b - a for a, b in zip(p, p[1:])]).hurst, 3))
```

```text
[1.0, -0.2421, -0.0491, -0.0266]
0.1 0.102
0.3 0.299
0.5 0.503
0.7 0.699
1025 0.0
Whittle on levels: 0.99
Whittle on differences: 0.325
```

The mean of ten Whittle estimates on 1 024-point fGn is within 0.002 of the true `H` for every `H` tried. Feed Whittle levels and it returns about 1 (`0.99`); the variogram estimator, in turn, needs levels, not increments.

### Pitfalls and notes

- **Increments or levels?** Whittle, aggregated variance and DFA take increments (returns); `roughness_exponent` takes the level of log volatility.
- **Noisy proxies bias `H` down.** Estimating `H` from a noisy realized-variance proxy makes volatility look rougher than it is (Fukasawa, Takabatake and Westphal, "Is volatility rough?", 2019). Build the proxy with a noise-robust estimator (TSRV or the realized kernel above), not plain RV on bounce-contaminated ticks.
- **Per-session proxies.** Compute the volatility proxy per session (drop the auctions, cut the lunch gap with `session_segments`) before estimating `H`. Otherwise the gap and auction returns look like volatility jumps.
- fBm is not a semimartingale for `H != 1/2`: use it for simulation and roughness research, and do not price with it directly. See [derivatives](derivatives.md) for the pricing references.

## Vietnam notes

- **Sessions.** HOSE: ATO 09:00–09:15, continuous 09:15–11:30 and 13:00–14:30, ATC 14:30–14:45 ([markets](markets.md#vietnam)). The two auctions are batch events: drop them before `session_segments`, and fit Hawkes models on continuous trading only. VN30F has its own ATO (08:45–09:00); treat its auction prints the same way.
- **Lunch break.** 5 400 s. Use `gap_seconds` of 300–900 for `session_segments` and a trading-time clock (lunch cut out) for Hawkes fits.
- **VN30F tick and multiplier.** Tick 0.1 point, about 6 bp at 1 600 points: a large-tick asset where bounce noise is autocorrelated. Use tick-time sampling and the signature plot; set `omega2` from the tick size rather than trusting `"rv"`. Multiplier 100 000 VND per point.
- **±7% daily band.** A limit-hit day has no price change for hours, so the BV-type scales used by Lee–Mykland vanish: the statistic becomes infinite on a flat tape followed by a tick (the library returns `inf`, covered by `test_lee_mykland_zero_volatility_window`). Order flow near the band is truncated, so exclude the minutes around a limit hit from Hawkes fits.
- **1-second feeds.** Many trades share a timestamp; jitter the ties, and do not interpret `beta` faster than the resolution.
- **Thin stocks and VN30F lead–lag.** Use `hayashi_yoshida` rather than previous-tick covariance.
- **Options and short selling.** There are no listed options (only covered warrants, whose event streams are usually too sparse for a Hawkes fit), so realized measures are the volatility benchmark. Cash short selling is restricted, so a buy/sell asymmetry (`TradeSignSummary.imbalance`) mixes information with a structural constraint; VN30F flow is the cleaner place for a symmetric two-type model.
- **Backtests.** These estimators describe a sample. Use [HFT backtesting](hft.md#event-format-and-the-two-clocks) for tick-level replay with latency and queue models, and [model validation](model-validation.md#microstructure-featuresmicrostructure) for the microstructure features and for checking that a fitted result survives out-of-sample.

## Validation

The implementers checked each module against published values, closed forms and independent implementations. The numbers below are their reports; the tests that pin them live in `tests/test_stats_realized.py`, `tests/test_stats_jumps.py`, `tests/test_pointprocess_hawkes.py`, `tests/test_pointprocess_diagnostics.py` and `tests/test_synth_fbm.py`. I ran only the snippets on this page.

### Realized measures and jump tests

| Quantity | Reference | Expected | Got |
|---|---|---|---|
| `mu_{4/3}` | scipy 1.17.1 | 0.8308609250296 | agrees to < 1e-14 |
| `theta = pi^2/4 + pi - 5` | closed form | 0.6089937538 | exact |
| `beta*` at 1% | Lee–Mykland | 4.6001 | 4.600149 |
| Lee–Mykland `K` at 1, 24, 48, 96, 288 obs/day | paper table | 16, 78, 110, 156, 270 | identical |
| Lee–Mykland `K` for 78 five-minute bars | research note | 141 | 141 |
| `C_300`, `S_300` | research note | 3.698, 0.371 | 3.6976, 0.3711 |
| AJ `N(4,2)`, `N(4,3)` | hand moments | 53.333, 224 | 53.3333, 224.0 |
| AJ `N(3,2)`, `N(2.5,4)` | scipy `dblquad` | 10.5792396959, 19.4012678226 | identical to 1e-11 |
| Parzen weights at `H+1 = 65` | research note | lag 1 0.9986, lag 32 0.262 | 0.99860, 0.2617 |
| `H*` at `xi^2 = 4e-4`, `n = 23 400` | research note | 64.3 | 64.3 (ceil 65) |
| TSRV `K*` (`omega = 2` bp, `IQ = 1e-8`, `n = 23 400`) | ZMA formula | about 10 | 10 |
| MSRV weights, `M = 2, 3, 10` | published table | (−1, 2); (−0.5, 0, 1.5); −0.055 … 0.545 | identical (< 6e-4 for `M = 10`) |
| ABD Sidak threshold (`n = 390`, 5%) | scipy `norm.isf` | 3.8236086130 | 3.8236086130 |
| RV noise bias | `2 n omega^2` | 1.8 IV | 1.80 IV (200 paths) |
| Lee–Mykland size (1%, `n = 1000`, `K = 100`, 300 sims) | nominal 1% | at most 4% | 1.0% |
| BNS size (5%, 300 sims) | nominal 5% | 1–9% | 3.8% |
| ABD size (5%) | nominal 5% | at most 10% | 5.4% (500 sims) |
| 8-sigma jump at index 500 | injected | flagged (500,) | (500,) |
| Hayashi–Yoshida on Poisson-asynchronous paths (100 paths) | unbiased | 1.0 | within 4 standard errors; previous-tick ratio about 0.08 at 5 s |

Cross-checks against other packages: R `highfrequency` 1.0.3 (R 4.6.2) for `rRVar`, `rSVar`, `rMinRVar`, `rMedRVar`, `rTPQuar`, `rMedRQuar`, `rMinRQuar` (relative difference ≤ 1e-10); `rBPCov` and `BNSjumpTest` agree once the `n/(n-1)` factor is switched off (`small_sample=False`; with it on, our BNS statistic is 1.88605 against R's 1.98970); `rTSCov(K=3)` agrees to 5.7e-6, and exactly with R's definition of `n` (R counts prices, we count returns); `rKernelCov` (Parzen, `H = 20`) agrees exactly when the kernel argument is aligned (R uses `k((h-1)/H)`, we use `k(h/(H+1))` by design); `AJjumpTest` `z` is −0.28494 (R) against −0.29098 (ours) on 40 returns and −0.44773 against −0.44766 on 1 500, because R truncates returns when estimating the variance. Against numpy and scipy re-implementations, TSRV, MSRV, RK, pre-averaging, Hayashi–Yoshida (brute-force overlap matrix) and the Lee–Mykland statistics and flags agree to 9e-16. R's `rHYCov` and `intradayJumpTest` are not equivalent to Hayashi–Yoshida and Lee–Mykland (the latter is the Christensen–Oomen–Podolskij variant), so they were not used as references.

### Hawkes processes

| Quantity | Reference | Expected | Got |
|---|---|---|---|
| Univariate log-likelihood (5 events, `mu = 0.4`, `n = 0.5`, `beta = 1.5`) | hawkeslib 0.2.2 | −6.641214650190718 | ≤ 1e-10 |
| Bivariate log-likelihood (6 events) | hawkeslib 0.2.2 | −10.233283428267303 | ≤ 1e-10 |
| KS exact p-value, `n = 10, 20, 50, 140` | `scipy.stats.kstwo.sf` | e.g. 0.3715203845434957 | ≤ 2e-14 observed |
| KS tail p (`n = 100`, `D = 0.2`) | `kstwo.sf` | 5.5519273e-4 | ≤ 1e-9 |
| KS asymptotic p, `n = 300`, `1000` | `kstwo.sf` | 0.2213, 0.03378 | error 1.9e-3, 2.5e-5 |
| Recursive against `O(n^2)` brute-force log-likelihood | identity | equal | ≤ 1e-10 (about 1e-13 on a 2 371-event path) |
| Analytic gradient against finite differences | identity | equal | relative 1e-6 |
| `E[N(T)]` against `mu T / (1 - n)` and the empty-start closed form | closed form | 125.0 | within 4 standard errors |
| Spectral radius, stationary intensity | closed forms (2×2, 3×3, nilpotent, triangular) | exact | ≤ 1e-10 / ≤ 1e-12 |

Cross-checks (hawkeslib 0.2.2, scipy 1.17, Python 3.11): the univariate log-likelihood at our MLE on 2 371 events differs by 1.3e-10; the bivariate log-likelihood on a 1 500-time-unit path by 2e-12 (hawkeslib's `A` is the transpose of our `Phi`); the brute-force `O(n^2)` log-likelihood at our MLE by 1.8e-13; a Nelder–Mead fit of the brute-force likelihood reproduces `mu`, `alpha`, `beta` to 1e-9, 4e-8, 1e-9. hawkeslib's EM fixed point differs slightly from the MLE (`beta` 2.083 against 2.096, log-likelihood lower by 5e-3), as expected for a different estimator. The `tick` package (0.8.0.2) could not be used: it failed on its own `__setattr__` check under Python 3.11.

### Fractional Brownian motion and Hurst estimators

| Check | Reference | Result |
|---|---|---|
| Sample autocovariance, `H = 0.3` and `0.7`, lags 0–3 | exact `gamma(k)` | Davies–Harte, Cholesky and Hosking each within 4 standard errors; `H = 1/2` gives i.i.d. standard normals |
| Davies–Harte eigenvalues, `H = 0.1, 0.5, 0.9` | numpy | 3e-14 |
| `fgn_spectral_density` | scipy `zeta` (Hurwitz series) | relative 5.6e-6 |
| Whittle `H`, `n = 1024`, `H = 0.1…0.9` | scipy `minimize_scalar` on the exact density | 6.5e-7 |
| Var(`B_1`) and lag-1 correlation | `fbm` PyPI package (Davies–Harte), 300 paths | consistent within Monte Carlo error |

The Gatheral–Jaisson–Rosenbaum estimator and DFA were already in the library and are not re-validated here.

## Limits

- Estimators use the whole sample; none is a forecast. Only the Lee–Mykland scale and the `intensity`/`compensator` functions are strictly causal.
- Noise estimators assume i.i.d. noise; large-tick VN30F noise is not.
- The Hawkes module supports exponential and sum-of-exponential kernels (and a power-law approximation); no non-parametric kernel, no marked or state-dependent intensity.
- Sum-of-exponential and power-law fits are weakly identified from short samples.
- Simulated results say how an estimator behaves on a known process. They do not show that real VN30F flow follows it.

## References

- Aït-Sahalia, Y. and Jacod, J. (2009). Testing for jumps in a discretely observed process. *Annals of Statistics* 37(1), 184–222. doi:10.1214/07-AOS568
- Andersen, T. G., Bollerslev, T. and Dobrev, D. (2007). No-arbitrage semi-martingale restrictions for continuous-time volatility models subject to leverage effects, jumps and i.i.d. noise. *Journal of Econometrics* 138(1), 125–180. doi:10.1016/j.jeconom.2006.05.018
- Andersen, T. G., Dobrev, D. and Schaumburg, E. (2012). Jump-robust volatility estimation using nearest neighbor truncation. *Journal of Econometrics* 169(1), 75–93. doi:10.1016/j.jeconom.2012.01.011
- Bacry, E., Mastromatteo, I. and Muzy, J.-F. (2015). Hawkes processes in finance. *Market Microstructure and Liquidity* 1(1), 1550005. doi:10.1142/S2382626615500057
- Bandi, F. M. and Russell, J. R. (2008). Microstructure noise, realized variance, and optimal sampling. *Review of Economic Studies* 75(2), 339–369. doi:10.1111/j.1467-937X.2008.00474.x
- Barndorff-Nielsen, O. E. and Shephard, N. (2004). Power and bipower variation with stochastic volatility and jumps. *Journal of Financial Econometrics* 2(1), 1–37. doi:10.1093/jjfinec/nbh001
- Barndorff-Nielsen, O. E. and Shephard, N. (2006). Econometrics of testing for jumps in financial economics using bipower variation. *Journal of Financial Econometrics* 4(1), 1–30. doi:10.1093/jjfinec/nbi022
- Barndorff-Nielsen, O. E., Kinnebrock, S. and Shephard, N. (2010). Measuring downside risk: realised semivariance. In *Volatility and Time Series Econometrics*, Oxford University Press.
- Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A. and Shephard, N. (2008). Designing realized kernels to measure the ex post variation of equity prices in the presence of noise. *Econometrica* 76(6), 1481–1536. doi:10.3982/ECTA6495
- Barndorff-Nielsen, O. E., Hansen, P. R., Lunde, A. and Shephard, N. (2009). Realized kernels in practice: trades and quotes. *Econometrics Journal* 12(3), C1–C32. doi:10.1111/j.1368-423X.2008.00275.x
- Bochud, T. and Challet, D. (2007). Optimal approximations of power laws with exponentials: application to volatility models with long memory. *Quantitative Finance* 7(6), 585–589. doi:10.1080/14697680701278291
- Brown, E. N., Barbieri, R., Ventura, V., Kass, R. E. and Frank, L. M. (2002). The time-rescaling theorem and its application to neural spike train data analysis. *Neural Computation* 14(2), 325–346. doi:10.1162/08997660252741149
- Craigmile, P. F. (2003). Simulating a class of stationary Gaussian processes using the Davies–Harte algorithm, with application to long memory processes. *Journal of Time Series Analysis* 24(5), 505–511. doi:10.1111/1467-9892.00318
- Dassios, A. and Zhao, H. (2013). Exact simulation of Hawkes process with exponentially decaying intensity. *Electronic Communications in Probability* 18, no. 62. doi:10.1214/ECP.v18-2717
- Davies, R. B. and Harte, D. S. (1987). Tests for Hurst effect. *Biometrika* 74(1), 95–101. doi:10.1093/biomet/74.1.95
- Epps, T. W. (1979). Comovements in stock prices in the very short run. *Journal of the American Statistical Association* 74(366), 291–298. doi:10.1080/01621459.1979.10482508
- Fox, R. and Taqqu, M. S. (1986). Large-sample properties of parameter estimates for strongly dependent stationary Gaussian time series. *Annals of Statistics* 14(2), 517–532. doi:10.1214/aos/1176349936
- Fukasawa, M., Takabatake, T. and Westphal, R. (2019). Is volatility rough? arXiv:1905.04852
- Gatheral, J., Jaisson, T. and Rosenbaum, M. (2018). Volatility is rough. *Quantitative Finance* 18(6), 933–949. doi:10.1080/14697688.2017.1393551, arXiv:1410.3394
- Hardiman, S. J., Bercot, N. and Bouchaud, J.-P. (2013). Critical reflexivity in financial markets: a Hawkes process analysis. *European Physical Journal B* 86, 442. doi:10.1140/epjb/e2013-40107-3
- Hawkes, A. G. (1971). Spectra of some self-exciting and mutually exciting point processes. *Biometrika* 58(1), 83–90. doi:10.1093/biomet/58.1.83
- Hayashi, T. and Yoshida, N. (2005). On covariance estimation of non-synchronously observed diffusion processes. *Bernoulli* 11(2), 359–379. doi:10.3150/bj/1116340299
- Hosking, J. R. M. (1984). Modeling persistence in hydrological time series using fractional differencing. *Water Resources Research* 20(12), 1898–1908. doi:10.1029/WR020i012p01898
- Huang, X. and Tauchen, G. (2005). The relative contribution of jumps to total price variance. *Journal of Financial Econometrics* 3(4), 456–499. doi:10.1093/jjfinec/nbi025
- Jacod, J., Li, Y., Mykland, P. A., Podolskij, M. and Vetter, M. (2009). Microstructure noise in the continuous case: the pre-averaging approach. *Stochastic Processes and their Applications* 119(7), 2249–2276. doi:10.1016/j.spa.2008.11.004
- Lee, S. S. and Mykland, P. A. (2008). Jumps in financial markets: a new nonparametric test and jump dynamics. *Review of Financial Studies* 21(6), 2535–2563. doi:10.1093/rfs/hhm056
- Mandelbrot, B. B. and Van Ness, J. W. (1968). Fractional Brownian motions, fractional noises and applications. *SIAM Review* 10(4), 422–437. doi:10.1137/1010093
- Marsaglia, G., Tsang, W. W. and Wang, J. (2003). Evaluating Kolmogorov's distribution. *Journal of Statistical Software* 8(18). doi:10.18637/jss.v008.i18
- Ogata, Y. (1981). On Lewis' simulation method for point processes. *IEEE Transactions on Information Theory* 27(1), 23–31. doi:10.1109/TIT.1981.1056305
- Ozaki, T. (1979). Maximum likelihood estimation of Hawkes' self-exciting point processes. *Annals of the Institute of Statistical Mathematics* 31, 145–155. doi:10.1007/BF02480272
- Veen, A. and Schoenberg, F. P. (2008). Estimation of space–time branching process models in seismology using an EM-type algorithm. *Journal of the American Statistical Association* 103(482), 614–624. doi:10.1198/016214508000000148
- Wood, A. T. A. and Chan, G. (1994). Simulation of stationary Gaussian processes in [0,1]^d. *Journal of Computational and Graphical Statistics* 3(4), 409–432. doi:10.1080/10618600.1994.10474655
- Zhang, L. (2006). Efficient estimation of stochastic volatility using noisy observations: a multi-scale approach. *Bernoulli* 12(6), 1019–1043. doi:10.3150/bj/1165269149
- Zhang, L., Mykland, P. A. and Aït-Sahalia, Y. (2005). A tale of two time scales: determining integrated volatility with noisy high-frequency data. *Journal of the American Statistical Association* 100(472), 1394–1411. doi:10.1198/016214505000000169
