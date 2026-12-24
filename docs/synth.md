# Synthetic markets

`vietquant.synth` generates artificial price paths, fits the same models back to a series, resamples returns with block bootstraps and describes stress scenarios. It is pure Python (standard library only) and every draw comes from a `random.Random` you pass in, so results are reproducible and safe to interleave with other seeded code. The RL environments for hedging, optimal stopping, wealth management and pairs trading, and the robustness tools in [`vietquant.rl.robustness`](rl.md#robustness), build on it. [Derivatives pricing](derivatives.md) provides closed-form references for the same models.

Synthetic data tests code and algorithms against a **known** data-generating process. It says nothing about whether a real market behaves like that process; calibrated models are descriptions of a sample, not forecasts.

Conventions: paths are path-major lists, `paths[i][t]`, with `t = 0` the initial value (length `n_steps + 1`); return generators return `n_steps` observations. `dt` is in years (`1 / 252` for daily bars) except where noted. All snippets were run on this repository and print what is shown.

## Generators

| Function | Process |
|---|---|
| `gbm_paths(s0, mu, sigma, dt, n_steps, n_paths, rng)` | Geometric Brownian motion, exact log-Euler step. |
| `heston_paths(s0, v0, kappa, theta, xi, rho, r, dt, n_steps, n_paths, rng)` | Heston stochastic volatility, full-truncation Euler (Lord et al. 2010). Returns `(prices, variances)`; `exp(-r t) S_t` is an exact discrete martingale. Option values from these paths have a bias of first order in the step, large when `2 kappa theta` is far below `xi^2`: see [volatility models](volatility-models.md). |
| `merton_paths(s0, mu, sigma, jump_intensity, jump_mean, jump_std, dt, n_steps, n_paths, rng)` | Merton (1976) jump diffusion with compensated drift; `log J ~ N(jump_mean, jump_std²)`. |
| `ou_paths(x0, kappa, theta, sigma, dt, n_steps, n_paths, rng)` | Ornstein–Uhlenbeck through the exact transition (no discretisation bias). |
| `garch_returns(omega, alpha, beta, n_steps, n_paths, rng, dist="normal", nu=5.0)` | GARCH(1,1) returns and conditional variances; `dist="t"` gives unit-variance Student-t innovations. |
| `regime_switching_returns(mus, sigmas, transition, n_steps, n_paths, rng)` | Markov regime-switching Gaussian returns started from the stationary distribution. Returns `(returns, states)`. |
| `cointegrated_pair(n_steps, rng, beta=1, kappa=0.05, sigma_spread=0.01, sigma_common=0.01, p0=100)` | Two I(1) price series whose log spread is a stationary OU process (Engle–Granger). |
| `factor_residual_returns(n_assets, n_steps, rng, n_factors=2, factor_vol=0.01, beta_mean=1, beta_sd=0.5, kappa=0.1, sigma_resid=0.01)` | Factor-model returns whose residuals are increments of per-asset OU processes: the synthetic universe of `StatArb-v0`. |
| `rough_bergomi_paths(n_steps, n_paths, rng, dt=1/252, hurst=0.1, eta=1.9, rho=-0.9, xi0=0.04, s0=100)` | Rough Bergomi (Bayer, Friz and Gatheral 2016) by the hybrid scheme with `κ = 1`. Returns `(prices, variances)`; `O(n²)` per path. `roughness_exponent(log_vol)` estimates `H` as in Gatheral, Jaisson and Rosenbaum (2018). See [research methods](research-methods.md#rough-volatility). |

```python
import random

import vietquant.synth as sy

rng = random.Random(7)
paths = sy.gbm_paths(100.0, 0.05, 0.2, 1 / 252, 252, 3, rng)
print(len(paths), len(paths[0]), [round(p[-1], 2) for p in paths])

prices, variances = sy.heston_paths(100.0, 0.04, 2.0, 0.04, 0.5, -0.7, 0.02, 1 / 252, 252, 2, rng)
print(round(prices[0][-1], 2), round(variances[0][-1], 4))

returns, states = sy.regime_switching_returns(
    [0.0005, -0.001], [0.008, 0.03], [[0.98, 0.02], [0.05, 0.95]], 500, 1, rng
)
print([round(p, 3) for p in sy.stationary_distribution([[0.98, 0.02], [0.05, 0.95]])], len(returns[0]), len(states[0]))

a, b = sy.cointegrated_pair(500, rng, beta=1.0, kappa=0.05)
print(len(a), round(a[-1], 2), round(b[-1], 2))
```

```text
3 253 [117.62, 94.54, 128.87]
123.34 0.0098
[0.714, 0.286] 500 500
501 119.36 118.59
```

The regime chain spends 71% of its time in the calm state and has expected regime durations `1 / (1 - p_kk)` of 50 and 20 steps.

## Calibration

`fit_gbm`, `fit_ou`, `fit_garch` and `fit_merton` take a series (a list of floats, a `Table`-like or `MarketData` with `symbol=` and `field=`) and return frozen parameter dataclasses. Each has `.simulate(...)` and `.to_dict()`, so a fit can be turned straight back into scenarios. The fits are small implementations (MLE, AR(1) regression, quasi-MLE with Nelder–Mead, EM; `fit_garch` is `vietquant.stats.fit_garch` and its result carries `converged`), not production calibrators.

```python
import math
import random

import vietquant.synth as sy

true = sy.GBMParams(mu=0.08, sigma=0.25, dt=1 / 252)
series = true.simulate(100.0, 2000, 1, random.Random(1))[0]
print(sy.fit_gbm(series, dt=1 / 252))

ou = sy.OUParams(kappa=8.0, theta=0.0, sigma=0.3, dt=1 / 252)
x = ou.simulate(0.0, 3000, 1, random.Random(2))[0]
fit = sy.fit_ou(x, dt=1 / 252)
print(round(fit.kappa, 2), round(fit.theta, 3), round(fit.sigma, 3), round(fit.half_life, 4))

g = sy.GARCHParams(1e-6, 0.08, 0.9).simulate(3000, 1, random.Random(3))[0]
fg = sy.fit_garch(g)
print(round(fg.omega * 1e6, 2), round(fg.alpha, 3), round(fg.beta, 3))

m = sy.MertonParams(0.08, 0.15, 2.0, -0.05, 0.08, 1 / 252)
mp = m.simulate(100.0, 2520, 1, random.Random(4))[0]
fm = sy.fit_merton(mp, dt=1 / 252)
print({k: round(v, 3) for k, v in fm.to_dict().items()})
```

```text
GBMParams(mu=0.15324124350239776, sigma=0.25086785424594643, dt=0.003968253968253968)
7.36 -0.004 0.297 0.0942
0.92 0.086 0.896
{'mu': 0.118, 'sigma': 0.146, 'jump_intensity': 2.315, 'jump_mean': -0.02, 'jump_std': 0.067, 'dt': 0.004, 'loglik': 8109.982}
```

Read the round trips against the truth (GBM `mu` 0.08, `sigma` 0.25; OU `kappa` 8, `theta` 0, `sigma` 0.3; GARCH `omega` 1.0e-6, `alpha` 0.08, `beta` 0.90; Merton `mu` 0.08, `sigma` 0.15, `jump_intensity` 2, `jump_mean` -0.05, `jump_std` 0.08):

- **Volatility is recovered well, drift is not.** `sigma` 0.251 against 0.25, but `mu` 0.153 against 0.08: the standard error of a drift estimated from about 8 years of data is roughly `sigma / sqrt(8) ≈ 0.09`, so one fit cannot pin it down. Never read an estimated drift as a signal.
- OU mean reversion is within 8% of the truth (`kappa` 7.36 against 8), GARCH persistence `alpha + beta` is 0.983 against 0.98.
- The Merton EM fit, on one 10-year path, finds the diffusion volatility too small and the jumps smaller and more frequent than the truth (`jump_intensity` 2.3, `jump_mean` -0.02): jumps and diffusion are only weakly identified from daily returns. Treat jump parameters as rough.

`fit_ou` raises `ValueError` when the series shows no mean reversion (AR(1) coefficient outside (0, 1)); `fit_garch` needs at least 50 returns.

## Bootstrap

`block_bootstrap(returns, block, n_steps, n_paths, rng, circular=True)` resamples fixed-length blocks (circular, Politis–Romano, or moving-block, Künsch), and `stationary_bootstrap(returns, mean_block, n_steps, n_paths, rng)` uses geometric block lengths. Blocks keep short-range dependence such as volatility clustering that an i.i.d. resample destroys. Both return `n_paths` lists of `n_steps` returns.

```python
r = [math.log(mp[i + 1] / mp[i]) for i in range(len(mp) - 1)]
bs = sy.block_bootstrap(r, 20, 252, 5, random.Random(5))
sb = sy.stationary_bootstrap(r, 20.0, 252, 5, random.Random(5))
print(len(bs), len(bs[0]), len(sb[0]))
```

```text
5 252 252
```

Turn returns into price paths with `sy.returns_to_prices(returns, s0=100.0, drift=0.0)`.

## Scenarios and stress presets

A scenario *spec* is a JSON-ready dict: `name`, `model` (`gbm`, `heston`, `merton`, `ou`, `garch`, `regime`, `cointegrated`), `n_steps`, `dt`, `params`, optional `randomize` and the hints `cost_multiplier` and `volume_multiplier`. Each `randomize` entry overrides a parameter and is `[lo, hi]` (uniform), `{"uniform": [lo, hi]}`, `{"loguniform": [lo, hi]}` or `{"choice": [...]}`. `sample_scenario(spec, rng)` draws one concrete `Scenario` (the draws are recorded in `.sampled`, so log `to_dict()` with the experiment), and `Scenario.simulate(rng, n_paths, s0)` produces paths. `validate_spec` raises `ValueError` naming the offending field. The multipliers are hints for the consumer, such as a cost model; they do not change prices.

| Preset | Model |
|---|---|
| `crash` | Merton with about 8 jumps a year of mean log size -8%. |
| `vol_spike` | Two-regime returns: calm against a sticky stress state with 4× the volatility. |
| `liquidity_drought` | GBM with `cost_multiplier=5` and `volume_multiplier=0.25`. |
| `trend` | GBM with strong drift (`mu` 0.6, `sigma` 0.15). |
| `mean_reverting` | Log-price OU with a half-life of about 10 bars. |

```python
print(sorted(sy.PRESETS))
print(sy.preset("crash")["params"])

spec = {"name": "wide", "model": "gbm", "n_steps": 252, "dt": 1 / 252,
        "params": {"mu": 0.05, "sigma": 0.2}, "randomize": {"sigma": [0.1, 0.4]}}
sc = sy.sample_scenario(spec, random.Random(11))
print(sc.to_dict()["sampled"])

crash = sy.sample_scenario(sy.preset("crash"), random.Random(1))
path = crash.simulate(random.Random(2), n_paths=1)[0]
print(len(path), round(min(path), 2), round(path[-1], 2))
```

```text
['crash', 'liquidity_drought', 'mean_reverting', 'trend', 'vol_spike']
{'mu': 0.05, 'sigma': 0.2, 'jump_intensity': 8.0, 'jump_mean': -0.08, 'jump_std': 0.04}
{'sigma': 0.23571386605294561}
253 54.61 56.49
```

`sy.preset(name, **overrides)` returns a copy whose top-level keys (and `params`, merged) you can change.

## OHLCV bars from paths

`to_market_data(series, symbols, start, interval=NS_PER_DAY, *, kind="prices", ...)` builds a `MarketData` of daily (or any interval) bars from a price path or return series, one path per symbol. Each open is the previous close with a small gap, high and low extend the open/close envelope, and volume grows with the size of the move, so `low <= min(open, close) <= max(open, close) <= high` always holds. The result feeds any backtest or bar environment.

```python
from datetime import UTC, datetime

md = sy.to_market_data(path, ["SYN"], datetime(2024, 1, 2, tzinfo=UTC), rng=random.Random(3))
print(md.symbols, len(md.timeline))
```

```text
('SYN',) 253
```

## Where it is used

- `Hedging-v0`, `AmericanOption-v0`, `Wealth-v0`, `PairsTrading-v0`, `VNTrading-v0`, `RuntimeTrading-v0` and `StrategySelection-v0` draw their paths from these generators, and `Hedging-v0` and `AmericanOption-v0` have analytic references ([derivatives](derivatives.md)).
- `vietquant.rl.robustness.evaluate_robustness` plays policies on markets simulated from preset names or scenario specs, and `random_scenarios` draws domain-randomised specs for it ([tutorial 15](tutorials/15-validating-rl-strategies.md)).
- `fit_*` makes the generators data-driven: calibrate on a training period, simulate many paths, test on held-out real data.

## Limits

Generated markets have no microstructure, no gaps beyond the bar construction noise, no corporate actions and no cross-asset dependence beyond the cointegrated pair. The generators are textbook models: realised markets show heavier tails, changing correlations and structural breaks that none of them reproduces together. See [methodology](methodology.md).
