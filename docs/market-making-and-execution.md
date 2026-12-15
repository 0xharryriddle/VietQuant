# Optimal market making and execution

`vietquant.optimal` holds the standard stochastic-control and microstructure models for quoting and for trading a large order: Guéant–Lehalle–Fernandez-Tapia and Cartea–Jaimungal–Penalva market making, Stoikov's micro-price, Cont–de Larrard and queue-reactive order-book models, Almgren–Chriss, Obizhaeva–Wang, Gatheral–Schied–Slynko and Cartea–Jaimungal liquidation, square-root and propagator impact calibration, and a finite-difference HJB solver. It is pure Python (standard library only), so `import vietquant.optimal` needs no extra. Every function is deterministic (Monte Carlo ones take a `seed`) and uses no look-ahead; the calibration functions are in-sample. The output is a model's answer under its own assumptions (Brownian mid, Poisson order flow, linear or power-law impact), computed or simulated here, not a forecast and not live execution. Calibrate every parameter on your own data before using a result for a decision.

The package complements, and does not replace, three older pieces: the closed-form baselines in [`vietquant.rl.analytic`](rl.md#analytic-baselines-and-exchange-latency), the impact models inside the bar backtester ([orders](orders.md#slippage-and-impact)) and the tick-level overlay ([hft](hft.md#market-impact-overlay)), and the book features in `vietquant.market.micro`. [Relation to the rest of the library](#relation-to-the-rest-of-the-library) says how they fit together.

All snippets below were run on this repository with `uv run --locked --no-sync python`; the printed values are what they returned. Each block imports what it needs. Every name below is exported from `vietquant.optimal`.

## Modules

| Module | What it does |
|---|---|
| `optimal.market_making` | GLFT quotes (exact finite-horizon and closed-form stationary), Cartea–Jaimungal–Penalva quotes, calibration of the fill intensity `A exp(-k δ)`, tick/band rounding for VN30F (`quote_around`, `vn30f_price_limits`). |
| `optimal.microprice` | Stoikov (2018) micro-price: Markov-chain solver, fit from level-1 events, size-weighted mid. |
| `optimal.queue` | Cont–de Larrard next-move probabilities, a queue-reactive simulator, fill probability of a queue position. |
| `optimal.execution` | Almgren–Chriss schedule and frontier, Obizhaeva–Wang schedule and cost, Gatheral–Schied–Slynko optimum for any decay kernel, Cartea–Jaimungal feedback liquidation, lot and band rounding for Vietnamese venues. |
| `optimal.impact` | Square-root impact fit, propagator (power-law transient impact) fit, transient-impact path of a schedule. |
| `optimal.tca` | Pre-trade cost from the square-root law (`pre_trade_cost`, `cost_curve`, `max_size_for_cost`) and post-trade TCA: Perold implementation shortfall split into delay, timing, impact, opportunity cost and fees, arrival / VWAP / TWAP benchmarks, cost per algorithm or venue. Import from `vietquant.optimal.tca`. |
| `optimal.hjb` | A finite-difference solver for `h_t + source + max_u{reward + u h_q} = 0`, used to check the closed forms. |

## Conventions

- Prices, depths, `σ`, `A` and `k` must be in the same units (ticks or price) and the same time step. `σ` is price per square-root time.
- Inventory is in shares or contracts; trade sizes are positive in one direction (`shares > 0` liquidates or acquires, depending on how you read the sign).
- Math is written in plain text (the docs site does not render LaTeX).

## Market making: GLFT

**When to use it.** You quote both sides, fills arrive at a rate that decays with the quote's depth `δ` from the mid, and you want inventory-aware depths with a hard inventory bound.

The mid is `dS = σ dW`. A market order of size `Δ` hits a quote at depth `δ` at rate `λ(δ) = A e^{-kδ}`. The maker has CARA risk aversion `γ`, inventory `q = nΔ` and `|n| ≤ N`.

```text
alpha = k γ σ² Δ / 2          eta = A (1 + γΔ/k)^-(k/(γΔ) + 1)
dv_n/dt = alpha n² v_n - eta (v_{n+1} + v_{n-1}) - k μ n v_n,     v_n(T) = 1,  v_{±(N+1)} = 0
v(t) = exp(-M (T - t)) · 1,    M tridiagonal (alpha n² - kμ n ; -eta)
bid depth(t, n) = ln(1 + γΔ/k)/(γΔ) + ln(v_n / v_{n+1}) / k       (inf at n = N)
ask depth(t, n) = ln(1 + γΔ/k)/(γΔ) + ln(v_n / v_{n-1}) / k       (inf at n = -N)
```

`glft_exact_depths(tau, ...)` solves this system for the time to maturity `tau` (matrix exponential of the tridiagonal `M`, `method="expm"` or `"eigh"`). `glft_asymptotic(...)` is the stationary closed form of Guéant (2017), valid away from `T` and from the inventory bounds, with general `ξ` (default `ξ = γ`):

```text
c1 = ln(1 + ξΔ/k)/(ξΔ)          c2 = sqrt( γ/(2 A Δ k) · (1 + ξΔ/k)^(k/(ξΔ)+1) )
half_spread = c1 + (Δ/2) σ c2        skew = σ c2
bid = fair - (half_spread + skew q)       ask = fair + (half_spread - skew q)
```

```python
from vietquant.optimal import glft_asymptotic, glft_exact_depths

# parameters of the hftbacktest GLFT tutorial; units are ticks per time step
kw = dict(a=2.986162360812285, k=0.04235741115084049, gamma=0.05, sigma=10.69)
g = glft_asymptotic(**kw)
print(g.half_spread, g.skew)
print(g.quotes(1000.0, 2))

d = glft_exact_depths(10.0, **kw, max_inventory=3)
print(d.inventory)
print([round(x, 3) for x in d.bid])
print([round(x, 3) for x in d.ask])
```

```text
20.47208533844371 9.76326865029227
(960.0013773609718, 1000.9455480378592)
(-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
[-11.372, -0.285, 10.235, 20.946, 31.466, 42.553, inf]
[inf, 42.553, 31.466, 20.946, 10.235, -0.285, -11.372]
```

`MMDepths.bid[i]` and `.ask[i]` are the depths at `inventory[i]`, and `.at(q)` returns the pair at one inventory. `inf` means "no quote": the inventory bound is reached. A negative depth is a quote through the mid, which is the model telling you to dump inventory near the bound, not a bug.

**Pitfalls.**

- The closed form is stationary; the exact solution depends on `tau` and converges to it away from `T` and the bounds. Near `T` the reservation price collapses toward the mid.
- At `q = 0` the exact depth with the parameters above is 20.946 against 20.472 from the closed form, a gap of about 2 %. It comes from the continuous-inventory approximation at large risk aversion; with small risk aversion the two agree to within 0.1 % (see [Validation](#validation)).
- The exact solver supports CARA (`ξ = γ`) only, a symmetric inventory range `-N..N` and a constant drift `μ`. A long-only range `0..N` is not implemented, and truncating the symmetric solution is not equivalent to solving it.
- The cost is `O(N³ log τ)` in pure Python. Keep `max_inventory` modest (about 20 runs in under 50 ms); a very long `tau` is fine because the common scale of `v` is dropped.
- A single regression over all depths overstates the intensity near the touch: fit `A` and `k` on the shallow depth range ([calibration](#calibrating-the-fill-intensity)).

## Market making: Cartea–Jaimungal–Penalva

**When to use it.** You are risk-neutral but penalise inventory (a running penalty `φ q²`, a terminal penalty `a q_T²`) and may believe in a constant mid drift `α`. Order arrivals can differ by side.

```text
omega_q = exp(κ h(t, q)),   d omega_q/dt = κ(φ q² - α q) omega_q - (λ+/e) omega_{q-1} - (λ-/e) omega_{q+1}
omega_q(T) = exp(-κ a q²)
ask depth = 1/κ + ln(omega_q / omega_{q-1})/κ        bid depth = 1/κ + ln(omega_q / omega_{q+1})/κ
```

`lam_plus` and `lam_minus` are the arrival rates of market buys and sells; market buys hit the ask, market sells hit the bid. `lam_minus` defaults to `lam_plus`.

```python
from vietquant.optimal import cjp_depths

d = cjp_depths(1.0, kappa=1.5, lam_plus=2.0, phi=0.05, terminal_penalty=0.1, max_inventory=3)
print([round(x, 3) for x in d.bid])
print([round(x, 3) for x in d.ask])

up = cjp_depths(1.0, kappa=1.5, lam_plus=2.0, phi=0.05, terminal_penalty=0.1, alpha=0.2, max_inventory=3)
print([round(x, 3) for x in up.bid])
print([round(x, 3) for x in up.ask])
```

```text
[0.064, 0.336, 0.558, 0.776, 0.997, 1.27, inf]
[inf, 1.27, 0.997, 0.776, 0.558, 0.336, 0.064]
[-0.076, 0.178, 0.395, 0.612, 0.838, 1.13, inf]
[inf, 1.409, 1.155, 0.939, 0.721, 0.495, 0.204]
```

Indices run over `q = -3 … +3` as in `MMDepths.inventory`. A positive `alpha` (expected rise) shortens the bid and lengthens the ask, as the second pair shows.

**Pitfalls.** One common `κ` per side, a constant drift (not an Ornstein–Uhlenbeck alpha), and unit order size. Depths are exact solutions of the stated ODE; they are only as good as the exponential-fill assumption.

## Calibrating the fill intensity

`fit_intensity(depths, counts, durations, method="mle" | "ols", weighted=False)` fits `λ(δ) = A e^{-kδ}`. `counts[i]` is the number of market orders that reached depth `depths[i]` during `durations[i]` of exposure. `"mle"` maximises the Poisson likelihood with `A` profiled out (one Brent solve for `k`); `"ols"` regresses `ln(N/T)` on depth over non-empty bins (`weighted=True` weights by `N`). Both raise `ValueError` unless the fitted `k` is positive.

The example draws noisy counts from a known `A = 3.0`, `k = 0.8` (a normal approximation to the Poisson, seeded) and recovers them:

```python
import math
import random

from vietquant.optimal import fit_intensity

rng = random.Random(11)
A, K = 3.0, 0.8
depths = [0.5 * i for i in range(1, 9)]
durations = [600.0] * 8
counts = []
for d, t in zip(depths, durations):
    lam = A * math.exp(-K * d) * t
    counts.append(max(0, round(rng.gauss(lam, math.sqrt(lam)))))
print(counts)
for method in ("mle", "ols"):
    f = fit_intensity(depths, counts, durations, method=method)
    print(method, round(f.a, 4), round(f.k, 4), f.n_bins)
```

```text
[1164, 820, 565, 354, 223, 162, 114, 83]
mle 2.9249 0.7867 8
ols 2.8591 0.7753 8
```

Calibrate per session segment (morning, afternoon, around the auctions) and per product, and keep the units of `depths` and `durations` equal to those you later give to the solvers.

## Quoting VN30F

- Tick 0.1 index point, contract multiplier 100,000 VND per point, daily band ±7 % around the reference price. Continuous sessions are 09:15–11:30 and 13:00–14:30; the closing auction is a separate phase, so do not quote with these models into it (see [markets](markets.md)). There are no listed options (only covered warrants), and cash short selling is restricted.
- VN30F is a large-tick asset: the spread is usually one tick, so the model depth is often smaller than one tick and `quote_around` snaps to the touch. Queue position ([below](#queue-models)) and the micro-price ([below](#micro-price)) usually matter more than a diffusion-style spread optimisation.

`vn30f_price_limits(reference, *, tick=0.1, band=0.07)` returns the `(floor, ceiling)` band. `quote_around(fair, bid_depth, ask_depth, *, tick, floor, ceiling, best_bid, best_ask, post_only)` turns model depths into tick prices: the bid is rounded down and the ask up (never more aggressive than the model), an infinite depth gives `None`, with `best_bid`/`best_ask` and `post_only=True` the quotes cannot cross the book, and prices are clipped to the band.

```python
from vietquant.optimal import quote_around, round_to_tick, vn30f_price_limits

lo, hi = vn30f_price_limits(1500.0)
print(lo, hi)
print(quote_around(1500.03, 0.27, 0.27, floor=lo, ceiling=hi))
print(quote_around(1500.03, 0.0, 0.0, floor=lo, ceiling=hi, best_bid=1499.9, best_ask=1500.1))
print(quote_around(1604.9, 0.0, 0.5, floor=lo, ceiling=hi))
print(round_to_tick(1500.04, 0.1), round_to_tick(1500.06, 0.1))
```

```text
1395.0 1605.0
TickQuote(bid=1499.7, ask=1500.3)
TickQuote(bid=1500.0, ask=1500.1)
TickQuote(bid=1604.9, ask=1605.0)
1500.0 1500.1
```

Cash-equity quoting is also constrained by restricted short selling, but the solvers use a symmetric inventory range; see the pitfall above.

## Micro-price

**When to use it.** You want a fair-price estimate from the top of the book that is better than the mid, and you have level-1 events.

The state is `x = (I, S)`: the imbalance bucket `I = Q_b/(Q_b+Q_a)` and the spread `S` in ticks. Split the one-step transitions into those that leave the mid unchanged (matrix `Q`) and those that move it (`R`, with mean move `R_Δ`):

```text
G1 = (I - Q)^-1 R_Δ          B = (I - Q)^-1 R          G* = Σ_{i≥0} B^i G1
micro-price = mid + G*(x),       symmetrised so that G*(1 - I, S) = -G*(I, S)
```

`B` is stochastic, so `G*` is obtained from the linear solve `(I - B + 1 πᵀ) G* = G1` (`π` is the stationary law of `B`), which equals the series when `π·G1 = 0`; the symmetrisation guarantees that.

`solve_microprice_chain(q, r, r_delta)` solves a given chain. `fit_microprice(bid, ask, bid_size, ask_size, *, tick, n_imbalance=11, max_spread_ticks=3, symmetrize=True)` estimates `Q`, `R` and `R_Δ` from a sequence of level-1 states and returns a `MicroPriceModel`; calling it with a snapshot gives the micro-price, `.adjustment(...)` the micro-price minus mid, `.adjustments` the table by `(imbalance bucket, spread ticks)`. `weighted_mid` is the one-step size-weighted mid `I·ask + (1 − I)·bid`.

```python
import random

from vietquant.optimal import fit_microprice, solve_microprice_chain, weighted_mid

sol = solve_microprice_chain([[0.2, 0.1], [0.1, 0.2]], [[0.4, 0.3], [0.3, 0.4]], [0.1, -0.1])
print(sol.g_star, sol.g1)

# a synthetic one-tick-spread book whose next move follows the imbalance
rng = random.Random(5)
tick = 0.1
bid, ask, bs, as_ = 100.0, 100.1, 50, 50
B, A, BS, AS = [], [], [], []
for _ in range(60000):
    if rng.random() < 0.1:
        step = tick if rng.random() < bs / (bs + as_) else -tick
        bid += step
        ask += step
        bs, as_ = rng.randint(20, 80), rng.randint(20, 80)
    else:
        bs = max(1, bs + rng.randint(-15, 15))
        as_ = max(1, as_ + rng.randint(-15, 15))
    B.append(round(bid, 1))
    A.append(round(ask, 1))
    BS.append(bs)
    AS.append(as_)

model = fit_microprice(B, A, BS, AS, tick=tick, n_imbalance=5, max_spread_ticks=1)
for qb, qa in [(80, 20), (50, 50), (20, 80)]:
    micro = model(100.0, 100.1, qb, qa) - 100.05
    print(qb, qa, round(micro, 4), round(weighted_mid(100.0, 100.1, qb, qa) - 100.05, 4))
print({k: round(v, 4) for k, v in model.adjustments.items()})
```

```text
(0.125, -0.125) (0.1111111111111111, -0.1111111111111111)
80 20 0.0202 0.03
50 50 0.0 0.0
20 80 -0.0202 -0.03
{(0, 1): -0.0374, (1, 1): -0.0202, (2, 1): -0.0, (3, 1): 0.0202, (4, 1): 0.0374}
```

The two columns are the fitted micro-price and the weighted mid, each minus the mid, in price units. The 80:20 snapshot has imbalance exactly 0.8, an edge between buckets 3 and 4 of five; buckets are mirror-symmetric on edges (the smaller side defines the bucket and the other side takes `n_imbalance − 1 − bucket`), so it falls in bucket 3 and its adjustment is 0.0202, while 20:80 gives −0.0202. (`-0.0` in the table is a rounded tiny negative number.) The two columns differ because the fitted version prices in the later moves of the imbalance, not just the next one; on real data check which of them tracks the next mid change better out of sample. The first line is a two-state chain with the exact answer `G* = ±1/8`.

`fit_microprice` skips unusable rows instead of raising: non-finite values, zero total size, locked or crossed books, and pairs touching a spread above `max_spread_ticks`. `model.n_skipped` counts the consecutive-row pairs not used, and `model.n_transitions` is the number of observed transitions used (it is not doubled by `symmetrize`). `ValueError("no usable transitions")` is raised only if nothing usable remains. `segments=` takes one label per row (date, session id) and no transition crosses a change of label, so do not let the overnight or lunch gap count as a transition; a wrong-length `segments` raises `ValueError`.

**Pitfalls.** Rows must be level-1 change events (not resampled snapshots). The fit is in-sample: fit on the past and apply forward. Sparse states need fewer buckets. A single `tick` is wrong for a stock whose tick changes with the price level: fit within one price band. A state never seen in the fit raises `ValueError` unless `unseen="nearest"` is passed to the call. Even `n_imbalance` has no centre bucket, so `G*(½)` is exactly zero only for odd values. With `symmetrize=False` the drift of `G1` is subtracted. On VN30F with a one-tick spread the adjustment is a fraction of a tick.

## Queue models

**Cont–de Larrard.** The bid and ask queues are independent birth–death processes (arrival `λ`, departure `ν = μ + θ`); the mid moves when one queue empties. For balanced flow (`λ = ν`) the probability that the next move is up, given `n` orders in the bid queue and `p` in the ask queue, does not depend on the rates:

```text
φ(n, p) = (1/π) ∫_0^π (2 - cos t - sqrt((2 - cos t)² - 1))^p · sin(nt) · cos(t/2)/sin(t/2) dt
```

`cont_larrard_prob_up(n, p)` evaluates it; `cont_larrard_prob_up_diffusion(n, p)` is the diffusion limit `(2/π) arctan(n/p)`. For other rates `prob_up_numeric` and `expected_time_numeric` solve the capped grid (`CLLParams(lam_bid, nu_bid, lam_ask, nu_ask)`, or `CLLParams.symmetric(lam, nu)`), and `simulate_next_price_move` is a seeded Monte Carlo check.

```python
from vietquant.optimal import (
    CLLParams,
    cont_larrard_prob_up,
    cont_larrard_prob_up_diffusion,
    expected_time_numeric,
    prob_up_numeric,
    simulate_next_price_move,
)

print(cont_larrard_prob_up(5, 3), cont_larrard_prob_up_diffusion(5, 3))
p = CLLParams.symmetric(2.0, 3.0)  # arrivals 2, departures 3 on both sides
print(prob_up_numeric(4, 3, p, cap=30), expected_time_numeric(4, 3, p, cap=30))
e = simulate_next_price_move(4, 3, p, n_paths=100000, seed=1)
print(round(e.prob_up, 4), round(e.prob_up_se, 4), round(e.mean_time, 4), round(e.mean_time_se, 4), e.censored)
try:
    expected_time_numeric(5, 3, CLLParams.symmetric(2.0, 2.0), cap=30)
except ValueError as exc:
    print(exc)
```

```text
0.6547578008618218 0.6559582607547387
0.609800889029545 1.6498879157261417
0.6101 0.0015 1.6598 0.0051 0
expected time is infinite unless nu > lam on at least one side
```

The expected time to the next move is infinite for balanced flow and finite only when one queue drifts to zero. The exact formula covers balanced flow only; other rates use a capped-grid solve with reflecting truncation whose error grows when the queues drift upward, so check by raising `cap`. The paper's duration distribution (Proposition 1) is not implemented.

**Queue-reactive model** (Huang–Lehalle–Rosenbaum). `make_queue_reactive(...)` builds a `QueueReactiveModel` with size-dependent limit arrivals `limit_base · exp(-size/limit_scale)`, cancellations `cancel_per_order · size` and a constant market-order rate; `simulate_queue_reactive(model, n_events, *, seed, initial_bid, initial_ask)` is a seeded Gillespie simulator. It is a large-tick simplification: one-tick spread, no spread dynamics, unlike the paper, and the defaults are illustrative, not calibrated to any market.

**Fill probability** of a queue position: `fill_probability_markov(ahead, market_rate, cancel_rate, horizon)` is exact for constant rates, `queue_fill_probability(model, ahead, horizon=..., behind=...)` simulates size-dependent rates (level-1 queues only).

```python
from vietquant.optimal import (
    fill_probability_markov,
    make_queue_reactive,
    queue_fill_probability,
    simulate_queue_reactive,
)

m = make_queue_reactive(limit_base=1.0, cancel_per_order=0.5, market_rate=1.0)
print(fill_probability_markov(3, 1.0, 0.5, 2.0))
f = queue_fill_probability(m, 3, horizon=2.0, n_paths=4000, seed=2)
print(f.prob, f.se)
path = simulate_queue_reactive(m, 2000, seed=3, initial_bid=[5, 5], initial_ask=[5, 5])
print(path.n_events, round(path.duration, 2), len(path.move_times), [round(x, 2) for x in path.mean_bid])
```

```text
0.39460573965648105
0.3925 0.00772081197154807
2000 211.1 227 [2.3, 2.2]
```

`initial_bid` and `initial_ask` are sequences with one size per level, best first; `mean_bid` is the time-averaged size per level.

**Vietnam notes.** Large-tick dynamics suit these models: with a one-tick spread VN30F's best queues decide the next move, and your priority in the queue decides whether you trade at all. Compare with the queue models of the replay backtester in [hft](hft.md#queue-models), which handle real feed data instead of a stylised intensity model.

## Optimal execution: Almgren–Chriss

**When to use it.** You must trade `X` shares over `T` and want the best static schedule for a mean–variance objective with linear permanent (`gamma`) and temporary (`eta`) impact.

For `N` periods of length `tau = T/N` and `eta~ = eta − gamma·tau/2`:

```text
E = gamma X²/2 + eps Σ|n_k| + (eta~/tau) Σ n_k²
V = sigma² tau Σ_{k=1..N} x_k²
x_j = X sinh(kappa (T − t_j)) / sinh(kappa T),     cosh(kappa tau) = 1 + lambda sigma² tau² / (2 eta~)
```

`lambda = 0` is TWAP; a larger risk aversion `lambda` front-loads the sale. `almgren_chriss(shares, steps, horizon, sigma, eta, gamma, risk_aversion, epsilon=0)` returns an `ACSolution` (`holdings`, `trades`, `expected_cost`, `variance`, `kappa`, …); `ac_efficient_frontier(...)` does it for a list of risk aversions.

```python
from vietquant.optimal import ac_efficient_frontier, almgren_chriss

# Almgren–Chriss (2000) Table 1: S0 = 50, X = 1e6, T = 5 days, N = 5, sigma = 0.95 $/share/day^0.5
args = (1e6, 5, 5.0, 0.95, 2.5e-6, 2.5e-7)
s = almgren_chriss(*args, 2e-6, epsilon=0.0625)
print([round(h) for h in s.holdings], round(s.expected_cost), f"{s.variance:.4e}")
t = almgren_chriss(*args, 0.0, epsilon=0.0625)
print([round(h) for h in t.holdings], round(t.expected_cost), f"{t.variance:.4e}")
for x in ac_efficient_frontier(*args, [0.0, 1e-6, 2e-6, 1e-5], epsilon=0.0625):
    print(f"{x.risk_aversion:.0e} {round(x.expected_cost)} {x.variance:.3e}")
```

```text
[1000000, 428599, 182933, 76296, 27643, 0] 1140715 2.0193e+11
[1000000, 800000, 600000, 400000, 200000, 0] 662500 1.0830e+12
0e+00 662500 1.083e+12
1e-06 911227 3.641e+11
2e-06 1140715 2.019e+11
1e-05 1845211 2.949e+10
```

**Pitfalls.**

- Units: `sigma` is price per square-root time (the paper's 0.95 $/share/day^½ is `50 · 0.3/√250`), `eta` is price per share per (share/time), `gamma` is price per share. For stocks in VND use VND throughout and size `eta` and `gamma` per share.
- `eta` must exceed `gamma·tau/2`; very many periods with a large `gamma` break this.
- The discrete variance is a right-endpoint sum, so it differs from the continuous variance by about `tau/2` relative; continuous-limit comparisons converge at `O(1/N)`.
- The schedule computation reuses `vietquant.rl.liquidation` (`ac_trajectory`, `ac_cost_variance`), so the paper check of this function is partly independent code (see [Validation](#validation)).

## Optimal execution: Obizhaeva–Wang

**When to use it.** Impact decays exponentially (book resilience `rho`) and you may trade in blocks. A trade `x` costs `x (s/2 + D + x/(2q))` and then `D += x/q`; `D` decays like `exp(−rho dt)`. The optimum is blocks of `X/(rho T + 2)` at `0` and at `T` and a constant rate `rho X/(rho T + 2)` in between, with cost `X²/(q (rho T + 2)) + (s/2) X`. The schedule does not depend on the depth `q`.

```python
from vietquant.optimal import ow_cost, ow_discrete_cost, ow_discrete_schedule, ow_optimal_cost, ow_optimal_schedule

ow = ow_optimal_schedule(100_000, 1.0, 4.0)  # shares, horizon, rho = 4 per unit time
print(ow.initial_block, ow.rate, ow_cost(ow, 5000.0), ow_optimal_cost(100_000, 1.0, 4.0, 5000.0))

trades = ow_discrete_schedule(100_000, 4, 1.0, 4.0)  # 4 intervals -> 5 trade dates
times = [i / 4 for i in range(5)]
print([round(x, 1) for x in trades], round(ow_discrete_cost(trades, times, 4.0, 5000.0), 2))
```

```text
16666.666666666668 66666.66666666667 333333.3333333334 333333.3333333333
[25665.0, 16223.4, 16223.4, 16223.4, 25665.0] 351065.83
```

The continuous optimum costs 333,333; a four-interval discretisation of it costs 351,066. The OW blocks are instantaneous: on HOSE they must be cut into lot-sized child orders inside the ±7 % band ([Vietnam notes](#vietnam-notes-for-execution)).

## Optimal execution: Gatheral–Schied–Slynko

**When to use it.** You have a transient-impact kernel `G` other than the exponential, for example a power law fitted below. The cost of trades `x_i` at times `t_i` is `(1/2) Σ_ij x_i x_j G(|t_i − t_j|)` under `Σ x = X`; the minimiser comes from the KKT linear system. It exists and is unique if and only if the matrix is positive definite on `{Σ x = 0}`; `gss_optimal_strategy` checks this and raises `ValueError` otherwise. Kernels: `exponential_kernel(g0, rho)`, `power_law_kernel(g0, beta, t0)`, `linear_kernel(g0, t_max)`; `kernel_is_positive_definite(times, kernel)` tests a kernel on its own.

```python
import math

from vietquant.optimal import (
    exponential_kernel,
    gss_optimal_strategy,
    kernel_is_positive_definite,
    ow_discrete_cost,
    ow_discrete_schedule,
    power_law_kernel,
)

times = [0.0, 0.25, 0.5, 0.75, 1.0]
sol = gss_optimal_strategy(times, power_law_kernel(2e-5, 0.4, 0.5), 10_000)
print([round(x, 1) for x in sol.trades], round(sol.cost, 2))

# the exponential kernel g0 = 1/q, rho reproduces the discrete Obizhaeva-Wang optimum
g = gss_optimal_strategy(times, exponential_kernel(1 / 5000.0, 4.0), 100_000)
print([round(x, 1) for x in g.trades], round(g.cost, 2))
ow = ow_discrete_schedule(100_000, 4, 1.0, 4.0)
print([round(x, 1) for x in ow], round(ow_discrete_cost(ow, times, 4.0, 5000.0), 2))

def wavy(t):  # not a valid decay kernel
    return 1e-5 * (1.0 + 4.0 * math.sin(6.0 * t)) if t < 0.6 else 0.0

print(kernel_is_positive_definite(times, wavy))
try:
    gss_optimal_strategy(times, wavy, 10_000)
except ValueError as exc:
    print("ValueError:", exc)
```

```text
[3350.1, 1124.7, 1050.5, 1124.7, 3350.1] 804.08
[25665.0, 16223.4, 16223.4, 16223.4, 25665.0] 351065.83
[25665.0, 16223.4, 16223.4, 16223.4, 25665.0] 351065.83
False
ValueError: kernel matrix is not positive definite on {sum x = 0}: no unique optimal strategy (non-convex decay kernel?)
```

A non-convex kernel can admit round-trip arbitrage, so no optimum exists. Even for valid kernels the unrestricted solution can contain negative trades.

## Optimal execution: Cartea–Jaimungal

**When to use it.** You want a feedback rule (trade speed as a function of time and remaining inventory) with a running inventory penalty `phi q²`, a terminal penalty `alpha q_T²`, linear temporary impact `k` (cost `k nu²` per unit time), optional permanent impact `b`, and an expected order flow.

With `gamma = sqrt(phi/k)`, `a = alpha − b/2`, `rho = (a − sqrt(k phi))/(a + sqrt(k phi))`:

```text
q(t)  = Q exp(−gamma t) (1 − rho e^{−2 gamma (T−t)}) / (1 − rho e^{−2 gamma T})
nu*(t, q, mu) = −(chi(t) q + h1(t)/2)/k,       h1(t) = b ∫_t^T [w(u)/w(t)] E_t[mu_u] du
```

`alpha = inf` gives the sinh path. `mu` is net buy order flow (shares per time): buy pressure slows the sale. `alpha ≥ b/2` is required (otherwise the problem is not convex and `ValueError` is raised); with `b > 0` the permanent impact acts on the schedule only through `alpha − b/2`. `value()` is the value `h` above cash plus marked inventory, for constant flow only.

```python
from vietquant.optimal import CarteaJaimungalLiquidation

p = CarteaJaimungalLiquidation(k=1.0, phi=2.0, alpha=5.0, horizon=1.0, b=0.5)
print([round(p.inventory(i / 4, 1000), 1) for i in range(5)])
print(round(p.speed(0.0, 1000.0), 2), round(p.value(0.0, 1000.0), 1))
```

```text
[1000.0, 678.3, 442.3, 262.2, 115.2]
1507.67 -1757670.9
```

At `t = T` with `alpha = inf`, both `speed` and `order_flow_speed` return `0` for `q = 0` and `±inf` (the sign of `q`) otherwise. Methods: `chi`, `inventory`, `speed_path`, `speed`, `h1`, `order_flow_speed`, `value`, `path`; `ou_expected_flow(mu_t, t, theta, kappa)` gives an Ornstein–Uhlenbeck forecast of the flow. The two pieces of the paper's closed form that need a Markov-chain flow (the `mu±` flow and its stochastic `h0` term) are not implemented: flow enters as a deterministic expectation supplied by you.

## Trading a schedule: `ScheduleAlgo`

**When to use it.** The schedules above are arrays of numbers. `backtest.algos.ScheduleAlgo` turns one into an execution algorithm of the bar engine, so a parent order is worked as child orders against the engine's costs, slippage, price bands and participation caps and scored with the same `ParentReport.shortfall_bps` as `Twap`, `Vwap` and `Pov`. It is selected by name like them: `{"name": "schedule", "model": "ow", ...}` in `algo_from_spec` (`NestedStrategy`), `{"type": "schedule", ...}` in the runtime `AlgoExecutor` (`algo_from_config`), or built directly.

| `model` | Schedule | Parameters (units of the model) |
|---|---|---|
| `"ac"` | Almgren–Chriss: `slices` equal periods of `horizon / slices`, one slice at the start of each | `sigma`, `eta` (required); `gamma` (default 0), `risk_aversion` (default 0 = TWAP) |
| `"ow"` | Obizhaeva–Wang: `slices` (≥ 2) equally spaced times `0 … horizon`, blocks at both ends | `rho` |
| `"gss"` | Gatheral–Schied–Slynko at the same times | `kernel` `"exponential"` (`rho`), `"power_law"` (`beta`, `t0` default 1) or `"linear"` (`t_max`) |

`horizon`, `slices` and `every` (bars between slices, default 1) are common. A parameter that does not belong to the model is an error, as is a missing one. `weights()` returns the analytic fractions of the parent (they sum to 1); `plan(lots)` rounds them to whole lots with `round_schedule_to_lots` (largest remainder: the slices sum to the parent and each is within one lot of its analytic size). Each bar then targets the cumulative lots, as `Twap` does, so a slice the market did not fill is carried into the next one and the remainder keeps being sent after the last slice. `child_type` is `market` (default), `at_open`, `at_close` or `limit`; a limit child is priced at the parent's limit, else the last close moved `limit_ticks` ticks through the market, clipped into the daily band of the wrapper's `rules` / `band` and snapped to the tick grid passively. The rounding to lots and to the band is the engine's (`Instrument.lot_size`, `rules.limits`); `round_schedule_vn` above is for planning a schedule outside the engine.

```python
from vietquant.backtest.algos import ScheduleAlgo

ac = ScheduleAlgo("ac", horizon=5, slices=5, sigma=0.95, eta=2.5e-6, gamma=2.5e-7, risk_aversion=2e-6)
ow = ScheduleAlgo("ow", horizon=4, slices=5, rho=0.5)
gss = ScheduleAlgo("gss", horizon=4, slices=5, kernel="exponential", rho=0.5)
for name, algo in (("ac", ac), ("ow", ow), ("gss", gss)):
    print(name, [round(w, 4) for w in algo.weights()], algo.plan(500))
```

```text
ac [0.5714, 0.2457, 0.1066, 0.0487, 0.0276] [286, 123, 53, 24, 14]
ow [0.3144, 0.1237, 0.1237, 0.1237, 0.3144] [157, 62, 62, 62, 157]
gss [0.3144, 0.1237, 0.1237, 0.1237, 0.3144] [157, 62, 62, 62, 157]
```

The `ac` line is the paper's parameters at `lambda = 2e-6` (compare the holdings in the Almgren–Chriss section), and the exponential-kernel GSS schedule equals the Obizhaeva–Wang one, as the GSS section says. `tests/test_exec_sizing_kit.py` runs each model through the bar engine on a flat market with no costs and checks that the executed child orders equal `plan` and lie within one lot of the analytic schedule slice by slice and cumulatively, and that the runtime `AlgoExecutor` produces the same fills as the bar engine.

**What a backtest of a schedule shows.** The market and its impact model, not the schedule, decide what a schedule costs. The run below buys 50,000 shares (10 % of the volume of five 100,000-share bars when spread evenly) through the engine with `SquareRootImpact(0.5)` slippage per child order, on synthetic bars (a ±0.2 % range, a constant drift per bar), and reports the implementation shortfall against the decision price:

```python
from decimal import Decimal as D

from vietquant.backtest.algos import AlgoStrategy, ScheduleAlgo, Twap
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import SquareRootImpact
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument
from vietquant.data.bars import MarketData


def bars(drift):  # 20 bars of 100,000 shares, a +-0.2 % range, a constant drift per bar
    out, p = [], D(100)
    for i in range(20):
        c = p * (1 + D(str(drift)))
        out.append(Bar("A", (i + 1) * NS_PER_DAY, p, max(p, c) * D("1.002"), min(p, c) * D("0.998"), c, D(100_000)))
        p = c
    return out


class Buy(Strategy):  # one parent of 50,000 shares on the second bar
    name = "buy"

    def __init__(self):
        super().__init__()
        self.sent = False

    def on_bar(self, ctx):
        if ctx.ts_ns // NS_PER_DAY == 1 and not self.sent:
            self.sent = True
            ctx.order("A", D(50_000))


algos = {
    "twap, 5 slices": Twap(slices=5),
    "ac, risk aversion 0": ScheduleAlgo("ac", horizon=5, slices=5, sigma=0.95, eta=2.5e-6, gamma=2.5e-7, risk_aversion=0.0),
    "ac, risk aversion 2e-6": ScheduleAlgo("ac", horizon=5, slices=5, sigma=0.95, eta=2.5e-6, gamma=2.5e-7, risk_aversion=2e-6),
    "ow, rho 0.5": ScheduleAlgo("ow", horizon=4, slices=5, rho=0.5),
}
for drift in (0.0, 0.004):
    print("drift per bar", drift)
    for name, algo in algos.items():
        wrapper = AlgoStrategy(Buy(), algo)
        result = run_backtest(
            MarketData.from_bars(bars(drift)),
            {"A": Instrument("A", lot_size=D(100))},
            wrapper,
            BacktestConfig(initial_cash=D(10**9), slippage=SquareRootImpact(D("0.5"))),
        )
        report = wrapper.reports()[0]
        print(f"  {name:22s} {[int(f.quantity) for f in result.fills]} {float(report.shortfall_bps):6.2f} bps")
```

```text
drift per bar 0.0
  twap, 5 slices         [10000, 10000, 10000, 10000, 10000]   4.00 bps
  ac, risk aversion 0    [10000, 10000, 10000, 10000, 10000]   4.00 bps
  ac, risk aversion 2e-6 [28600, 12300, 5300, 2400, 1400]   5.70 bps
  ow, rho 0.5            [15700, 6200, 6200, 6200, 15700]   4.26 bps
drift per bar 0.004
  twap, 5 slices         [10000, 10000, 10000, 10000, 10000]  88.45 bps
  ac, risk aversion 0    [10000, 10000, 10000, 10000, 10000]  88.45 bps
  ac, risk aversion 2e-6 [28600, 12300, 5300, 2400, 1400]  39.18 bps
  ow, rho 0.5            [15700, 6200, 6200, 6200, 15700]  89.28 bps
```

(Run on 2026-12-11 with `uv run --no-sync python`.) With no drift the even schedule is the cheapest, because the engine's impact is concave in the size of each child and a front-loaded schedule pays for its big first child; `ac` with zero risk aversion is `Twap`, fill for fill. When the price drifts against the buyer, waiting costs far more than the impact and the front-loaded schedule wins by about 49 bps. The Obizhaeva–Wang schedule pays for its two large blocks here because the engine's slippage charges each child on its own and keeps no memory of earlier ones, so the resilience the model optimises against does not exist in this run. The point of `ScheduleAlgo` is to put such a schedule in front of the model you trust or the data you have; two synthetic paths prove nothing about a market.


## Impact calibration

**Square-root law.** `I = Y · sigma · (Q/V)^delta`, with `Q` the metaorder size, `V` the daily volume and `sigma` the daily volatility. `fit_square_root_impact(sizes, daily_volumes, daily_vols, impacts, fixed_delta=None)` fits `ln(I/sigma) = ln Y + delta ln(Q/V)` by OLS (`fixed_delta=0.5` fits only `Y`); `sqrt_impact(...)` evaluates it. One entry per metaorder; `impacts` must be positive and in the units of `daily_vols`.

**Propagator.** `G(l) = g0 (1 + l/l0)^(−beta)` fitted to the response `R(l)` given the sign autocorrelation `C(j)`; for diffusive prices the exponent must satisfy `beta = (1 − gamma)/2` when `C(j) ~ j^(−gamma)`. `fit_propagator(signs, returns, max_lag, corr_lags=None)` estimates both moments from trade signs and price changes; `fit_propagator_from_moments(response, corr)` fits given moments; `propagator_response` is the forward map; `propagator_exponent`, `sign_acf_exponent_from_propagator` and `diffusivity_residual` check the diffusivity link.

**Transient impact of a schedule.** `transient_impact_path(trades, times, kernel, shape=None)` returns the displacement before and after each trade and the expected cost; for linear impact the cost equals the Gatheral–Schied–Slynko form.

```python
import math
import random

from vietquant.optimal import (
    diffusivity_residual,
    exponential_kernel,
    fit_propagator_from_moments,
    fit_square_root_impact,
    power_law_propagator,
    propagator_exponent,
    propagator_response,
    sign_acf_exponent_from_propagator,
    sqrt_impact,
    transient_impact_path,
)

# 200 synthetic metaorders with true Y = 0.8, delta = 0.5 and log-normal noise (seeded)
rng = random.Random(4)
Q, V, S, I = [], [], [], []
for _ in range(200):
    v = rng.uniform(5e6, 2e7)
    q = v * 10 ** rng.uniform(-3, -0.7)
    Q.append(q); V.append(v); S.append(0.02)
    I.append(0.8 * 0.02 * (q / v) ** 0.5 * math.exp(rng.gauss(0, 0.3)))
fit = fit_square_root_impact(Q, V, S, I)
print(round(fit.y, 3), round(fit.delta, 3), round(fit.stderr_delta, 3), round(fit.r_squared, 3), fit.n)
fixed = fit_square_root_impact(Q, V, S, I, fixed_delta=0.5)
print(round(fixed.y, 3), fixed.delta, round(sqrt_impact(100_000, 10_000_000, 0.02, y=fixed.y), 5))

# noise-free round trip of the propagator fit: kernel -> response -> fit
kernel = power_law_propagator(1.0, 2.0, 0.3)
corr = [1.0] + [0.5 * j**-0.4 for j in range(1, 201)]
response = propagator_response(kernel, corr, 30)
pf = fit_propagator_from_moments(response, corr)
print(round(pf.g0, 4), round(pf.l0, 4), round(pf.beta, 4), pf.converged, f"{pf.rss:.1e}")
print(propagator_exponent(0.4), sign_acf_exponent_from_propagator(0.3), diffusivity_residual(0.3, 0.4))

# three buys of 100 shares, one time unit apart, with exponential decay
path = transient_impact_path([100, 100, 100], [0.0, 1.0, 2.0], exponential_kernel(1e-3, 1.0))
print([round(x, 4) for x in path.impact_before], [round(x, 4) for x in path.impact_after], round(path.cost, 4))
```

```text
0.856 0.509 0.014 0.875 200
0.826 0.5 0.00165
1.0 2.0 0.3 True 3.1e-26
0.3 0.4 0.0
[0.0, 0.0368, 0.0503] [0.1, 0.1368, 0.1503] 23.7109
```

**Pitfalls.** The propagator fit truncates the `j` sum at the measured correlation lag: slowly decaying `C` biases `beta`, and `g0` and `l0` are weakly identified (on the seeded noisy simulation in the tests it gave `beta = 0.285` against a true `0.3`). Estimate on metaorder-free tick data with trade signs from a reliable classification. The round trip above only shows that the fit inverts the forward map; it is not evidence about any market.

## Transaction cost analysis: `optimal.tca`

Pure functions over fills and prices (floats, no look-ahead): `vietquant.optimal.tca`. A fill is a `TcaFill(quantity, price, mid=None, fee=0.0)`; `tca_fills(fills, mids=None)` converts engine or runtime `Fill` objects, `mids` being the market price at each fill from your market data.

**Post-trade: implementation shortfall.** Perold (1988) measures an order against the paper portfolio that trades the whole quantity `X` at the decision price `P_d`. With `s = +1` for a buy and `−1` for a sell, `q` shares filled at `p_i`, the arrival price `P_a` (the market when the order reached it), the end price `P_T` and fees `f`:

```text
IS = s Σ q_i (p_i − P_d) + s (X − q) (P_T − P_d) + f
```

`implementation_shortfall(side, quantity, decision_price, fills, arrival_price=None, end_price=None)` splits it exactly into

- **delay** `s q (P_a − P_d)`: the market moved between the decision and the order reaching the market (on the shares filled);
- **timing** `s Σ q_i (M_i − P_a)`: the market's drift from arrival to each fill (`M_i` is the market price at fill `i`);
- **impact** `s Σ q_i (p_i − M_i)`: the fill against the market price at that moment, that is half-spread plus temporary impact;
- **opportunity** `s (X − q)(P_T − P_d)`: what the unfilled part cost or saved;
- **fees**.

`delay + timing + impact + opportunity + fees = total`, and `trading = timing + impact = s Σ q_i (p_i − P_a)`. Without `mid` on every fill only `trading` is known and `timing` / `impact` are `None`. This is a bookkeeping identity of the prices you pass in, not a causal estimate of impact: the market price at a fill already contains whatever the order did to the market before it (permanent impact), and that part is booked as timing. `arrival_price` omitted means no delay; `end_price` is required when the order is not completely filled.

`benchmark_costs(side, avg_price, arrival_price=, interval_prices=, interval_volumes=, close_price=None)` compares the average fill with the arrival price, the interval VWAP (`interval_vwap`) and TWAP (`interval_twap`) and the close, in basis points of the benchmark (positive = worse). A VWAP is a moving target, and the interval volume contains the order's own, so a good VWAP slippage does not show a cheap execution; the shortfall and the arrival price measure cost. `summarize_costs(results, labels)` groups results by algorithm or venue and gives the notional-weighted cost of each in basis points.

```python
from vietquant.optimal.tca import TcaFill, benchmark_costs, implementation_shortfall

# buy 1,000 decided at 100, reaching the market at 100.5; two fills with the market price at each
fills = [TcaFill(600, 101.0, mid=100.8, fee=3.0), TcaFill(300, 101.4, mid=101.2, fee=2.0)]
r = implementation_shortfall("buy", 1000, 100.0, fills, arrival_price=100.5, end_price=102.0)
for name in ("delay", "timing", "impact", "opportunity", "fees", "total"):
    print(f"{name:12s} {getattr(r, name):8.2f} {r.bps(name):7.2f} bps")
b = benchmark_costs("buy", r.avg_price, arrival_price=100.5, interval_prices=[100.8, 101.0, 101.2], interval_volumes=[600, 0, 300])
print(f"avg fill {b.avg_price:.4f}  vs arrival {b.arrival_bps:.2f} bps, VWAP {b.vwap_bps:.2f} bps, TWAP {b.twap_bps:.2f} bps")
```

```text
delay          450.00   45.00 bps
timing         390.00   39.00 bps
impact         180.00   18.00 bps
opportunity    200.00   20.00 bps
fees             5.00    0.50 bps
total         1225.00  122.50 bps
avg fill 101.1333  vs arrival 63.02 bps, VWAP 19.82 bps, TWAP 13.20 bps
```

The total is Perold's formula by hand: `600 · 1.0 + 300 · 1.4 + 100 · 2.0 + 5 = 1225` (tested). Basis points are of the paper notional `1000 · 100`. The same decomposition on the drift run above (fills against each bar's open as the market price, arrival = decision) gave, for the buy of 50,000 shares: `twap` 88.45 bps (timing 80.32, impact 8.13), `ac` with `risk_aversion = 2e-6` 39.18 bps (timing 28.63, impact 10.55): the front-loaded schedule pays 2.4 bps more impact and saves 51.7 bps of timing.

**Pre-trade: the square-root law.** `pre_trade_cost(shares, price, daily_volume, daily_vol, y=None, delta=None, fit=None, half_spread_bps=0, fee_bps=0, cost_factor=2/3, horizon_days=None)` uses `sqrt_impact` (`I = Y σ (Q/V)^δ`, the price move by the end of the metaorder). An order that trades at a constant rate along the concave path `I √u` pays on average `∫₀¹ I √u du = 2I/3` per share, so the expected execution cost is `cost_factor · I` (`2/3`; use `1` if `Y` was fitted on average slippage instead of end-of-order moves), plus the half-spread and fees. The coefficients default to `Y = 1`, `δ = 1/2`, an order-of-magnitude prior and not a calibration; pass `fit=` a `SqrtImpactFit` of your own orders (`fit_square_root_impact`) and the estimate also reports a one-standard-deviation band for a single order (`impact_cost_low_bps`, `impact_cost_high_bps`: the estimate times `exp(∓ residual_std)`), because the law is an average and individual orders scatter widely around it. `horizon_days` adds the one-standard-deviation timing risk of a uniform execution, `σ √(D/3)`. `cost_curve(sizes, ...)` evaluates a ladder of sizes and `max_size_for_cost(budget_bps, daily_volume, daily_vol, ...)` inverts the estimate: the largest order whose expected cost fits a budget.

```python
from vietquant.optimal.tca import max_size_for_cost, pre_trade_cost

# a stock at 25,000 VND with 5 million shares a day, 2 % daily volatility, 5 bps half-spread, 3 bps fees
for q in (50_000, 200_000, 800_000):
    e = pre_trade_cost(q, 25_000, 5_000_000, 0.02, half_spread_bps=5, fee_bps=3, horizon_days=1)
    print(f"{q:>8,} shares  {e.participation:5.1%} of volume  impact {e.impact_cost_bps:5.1f}  total {e.expected_cost_bps:5.1f} bps  = {e.expected_cost:>12,.0f} VND  1-sd timing risk {e.timing_risk_bps:.1f} bps")
print(f"largest order within a 50 bps budget: {max_size_for_cost(50, 5_000_000, 0.02, half_spread_bps=5, fee_bps=3):,.0f} shares")
```

```text
  50,000 shares   1.0% of volume  impact  13.3  total  21.3 bps  =    2,666,667 VND  1-sd timing risk 115.5 bps
 200,000 shares   4.0% of volume  impact  26.7  total  34.7 bps  =   17,333,333 VND  1-sd timing risk 115.5 bps
 800,000 shares  16.0% of volume  impact  53.3  total  61.3 bps  =  122,666,667 VND  1-sd timing risk 115.5 bps
largest order within a 50 bps budget: 496,125 shares
```

(Run on 2026-12-11 with `uv run --no-sync python`.) Quadrupling the size doubles the impact; the timing risk, set by the horizon and the volatility, does not move. These figures are the model's answer for assumed `Y` and `δ`: none of this data is a measurement of any stock. The law fails for tiny orders and for very high participation, `Y` fitted on the fills it is later compared with is an in-sample fit, and no result here is a tradable-performance claim.

## The HJB solver

`solve_inventory_hjb(*, grid, horizon, steps, reward, terminal, control_bounds, source=None, scheme="implicit")` solves `h_t + source(t, q) + max_u{reward(t, q, u) + u h_q} = 0`, `h(T, ·) = terminal`, backwards on an `InventoryGrid(q_min, q_max, step)`, with `u = dq/dt` bounded by `control_bounds = (u_min, u_max)`. It returns an `HJBSolution` with `times`, `nodes`, `values`, `controls`, and `.value(n, q)` / `.control(n, q)` interpolators. Its purpose is to check closed forms and to solve problems that have none: below, it reproduces the Cartea–Jaimungal value, whose reward in terms of `u = −nu` is `−k u² + b q u`.

The scheme is upwind and first order in `dq` and `dt`, so use two grids and Richardson extrapolation `2 h(dq/2) − h(dq)`:

```python
from vietquant.optimal import CarteaJaimungalLiquidation, InventoryGrid, solve_inventory_hjb

p = CarteaJaimungalLiquidation(k=1.0, phi=2.0, alpha=5.0, horizon=1.0, b=0.5)

def solve(dq, steps):
    return solve_inventory_hjb(
        grid=InventoryGrid(0, 10, dq),
        horizon=1.0,
        steps=steps,
        reward=lambda t, q, u: -p.k * u * u + p.b * q * u,
        source=lambda t, q: -p.phi * q * q,
        terminal=lambda q: -p.alpha * q * q,
        control_bounds=(-60.0, 60.0),
    )

coarse, fine = solve(0.5, 40), solve(0.25, 80)
c, f = coarse.value(0, 5.0), fine.value(0, 5.0)
print(round(c, 4), round(f, 4), round(2 * f - c, 4), round(p.value(0, 5.0), 4))
print(round(fine.control(0, 5.0), 4), round(-p.speed(0, 5.0), 4))
print(fine.scheme, len(fine.times), len(fine.controls))
```

```text
-49.163 -46.5704 -43.9779 -43.9418
-7.6012 -7.5384
implicit 81 80
```

The four values are the coarse solution, the fine solution, the Richardson estimate and the closed form; the extrapolated value is within 0.1 % of the closed form while the fine grid alone is off by about 6 %. `controls` has `steps` rows (there is no control at the terminal time).

**Pitfalls.**

- A `control_bounds` range that is too tight silently clips the optimum; for example a large `alpha` needs `|u| ≥ alpha q / k`.
- The golden-section maximisation assumes a reward that is concave in the control.
- The explicit scheme (`scheme="explicit"`) needs `dt · max|u| ≤ dq` and raises otherwise; the default implicit scheme uses policy iteration, which stops when the control change is below tolerance or the value stalls.
- The raw error constant is large (about 14 % at `dq = 0.25` on the test problem, about 6 % in the example above): look at convergence, not at one grid.

## Relation to the rest of the library

| Existing code | Relation |
|---|---|
| `rl/analytic.py` (`AvellanedaStoikov`, `as_quotes`, `CarteaJaimungalExecution`, `ac_continuous`; [rl](rl.md#analytic-baselines-and-exchange-latency)) | Closed-form baselines for the reinforcement-learning environments. They stay the dependency-light reference; `optimal` adds the inventory-bounded exact GLFT solution, the order-flow terms and the numerical checks. |
| `backtest/execution.py` (`SquareRootImpact`, `AlmgrenChrissImpact`, `TransientImpact`; [orders](orders.md#slippage-and-impact)) | Slippage models applied to a fill inside the bar backtester. The functions here pick or calibrate the parameters (a schedule, `Y` and `delta`, a kernel); they do not feed back into the backtester. |
| `hft/impact.py` (`ImpactModel`; [hft](hft.md#market-impact-overlay)) | The tick-level overlay is an Obizhaeva–Wang exponential kernel: `shift_ticks_per_lot` corresponds to `1/q` in ticks per lot and `decay_ns` to `1/rho`. `exponential_kernel` and `ow_*` give the model whose cost you can compare. |
| `optimal/quote_models.py` and `optimal/mm_kit.py` ([the HFT kit](hft-kit.md)) | `fixed`, `avellaneda_stoikov` and `glft` as a `quote_models` slot called by the cross-venue makers of both engines, with a measured adverse-selection premium, a fee floor and an alpha term; `glft` calls `glft_asymptotic` in price units of one basis point. |
| `market/micro.py` (`microprices`, `order_flow_imbalance`, `kyle_lambda`) | `microprices` is the size-weighted mid at the touch, identical to `weighted_mid`. The Stoikov micro-price here is the fitted version that also prices later moves. |

Two checks that tie the code together, run on this repository:

```python
from vietquant.optimal import CarteaJaimungalLiquidation, glft_exact_depths
from vietquant.rl.analytic import CarteaJaimungalExecution, as_quotes

# GLFT with a short horizon is the Avellaneda–Stoikov depth (A does not enter the bid depth)
q = as_quotes(100.0, 0, gamma=0.1, sigma=2.0, k=1.5, tau=0.001)
e = glft_exact_depths(0.001, a=1.0, k=1.5, gamma=0.1, sigma=2.0, max_inventory=3)
print(q.bid_depth, e.at(0)[0])

# the Cartea–Jaimungal schedule without permanent impact is the one in rl.analytic
ref = CarteaJaimungalExecution(initial=1000.0, horizon=1.0, k=1.0, phi=2.0, alpha=5.0).schedule(4)
mine = CarteaJaimungalLiquidation(k=1.0, phi=2.0, alpha=5.0, horizon=1.0)
print(max(abs(mine.inventory(i / 4, 1000) - ref[i]) for i in range(5)))
```

```text
0.6455852113757174 0.6455852113522348
0.0
```

## Vietnam notes for execution

- **HOSE.** 100-share lots, a ±7 % band around the reference price rounded inward to the tick (10 VND below 10,000, 50 VND up to 49,950, 100 VND from 50,000), odd lots on a separate board. Sessions are 09:15–11:30 and 13:00–14:30 with ATO and ATC auctions (09:00–09:15, 14:30–14:45), so measure an Almgren–Chriss horizon `T` in continuous-session time and exclude the lunch gap.
- `round_schedule_vn(trades, *, reference_price, prices, side, market="vn.hose", wide=False)` cuts a schedule into whole lots (largest-remainder allocation, so each child order moves by less than one lot and the total is kept), returns the odd-lot remainder, clips limit prices into the band and snaps them to the tick ladder (buys down, sells up). It reads the lot size, band, tick ladder and maximum order size from `get_market(market)` ([markets](markets.md)). Children above the HOSE cap of 500,000 shares are split into lot-multiple pieces of at most the cap, each inheriting its parent's price; children that round to zero lots are dropped. So `trades` can be longer or shorter than the input: `parents[i]` is the index of the input trade that child `i` came from, and `prices` and `clipped` are aligned with the output `trades`. `wide=True` uses the ±20 % first-day band. `round_schedule_to_lots(trades, lot=100)` is the lot step alone; it keeps positions and zeros (`[30, 40]` gives `([0, 0], 70)`).
- **VN30F.** Tick 0.1 index point, multiplier 100,000 VND per point, ±7 % band. With a one-tick spread a diffusive-impact model matters less than queue position, but the Almgren–Chriss and Obizhaeva–Wang cost formulas still size the market-order cost of a large order.
- **Short selling.** Cash short selling is restricted, so liquidation (selling inventory you hold) is the natural direction; for acquisition use the same models with positive `shares`.
- **Covered warrants.** Use the warrant's own `eta` and `gamma` (price per warrant); ticks are 10 VND at all prices. There are no listed options.

```python
from vietquant.optimal import round_schedule_to_lots, round_schedule_vn

for side in ("buy", "sell"):
    r = round_schedule_vn([30_000.0, 20_050.0], reference_price=25_000.0, prices=[27_000.0, 25_030.0], side=side)
    print(side, r.trades, r.odd_lot, r.lot, r.prices, r.band, r.clipped)
print(round_schedule_to_lots([333.3, 333.3, 333.4]))

# a child above 500,000 shares is split; tiny children vanish
r = round_schedule_vn([1_200_000.0, 5_030.0, 40.0], reference_price=25_000.0, prices=[26_000.0, 24_000.0, 25_000.0], side="buy")
print(r.trades, r.odd_lot, r.parents, r.prices)
w = round_schedule_vn([1000.0], reference_price=25_000.0, prices=[29_000.0], side="buy", wide=True)
print(w.band, w.prices, w.clipped)
print(round_schedule_to_lots([30.0, 40.0]), round_schedule_vn([30.0, 40.0]).trades)
```

```text
buy [30000, 20000] 50 100 [26750.0, 25000.0] (23250.0, 26750.0) [True, False]
sell [30000, 20000] 50 100 [26750.0, 25050.0] (23250.0, 26750.0) [True, False]
([300, 300, 400], 0)
[500000, 500000, 199900, 5000, 100] 70 [0, 0, 0, 1, 2] [26000.0, 26000.0, 26000.0, 24000.0, 25000.0]
(20000.0, 30000.0) [29000.0] [False]
([0, 0], 70) []
```

The reference price 25,000 gives the band 23,250–26,750. The first price (27,000) is above the ceiling and is clipped; the second, 25,030, is not on the 50 VND grid and snaps to 25,000 for a buy and 25,050 for a sell. The 50 shares of the second order are returned as `odd_lot`, not traded in the lot schedule. In the second example the 1,200,000-share parent becomes three children (`parents` 0), and the largest-remainder rule moves one lot to the 40-share parent, which would otherwise vanish (the 70 odd shares remain in `odd_lot`); with `wide=True` the band is 20,000–30,000, so 29,000 is no longer clipped.

## Validation

These are the cross-checks; "tests" means the committed tests in `tests/test_optimal_*.py`. The library cross-checks were ad hoc runs (scipy 1.17.1, numpy 2.4.6); neither is a runtime dependency.

**Market making, micro-price and queues**

| Quantity | Reference | Result |
|---|---|---|
| GLFT `half_spread`, `skew` | hftbacktest GLFT tutorial | 20.47208533844371 and 9.76326865029227, exact (error 0) |
| GLFT depths, `tau = 1e-3`, `Δ = 1` | `rl.analytic.as_quotes` | match to under `2e-11` |
| GLFT exact vs asymptotic | `A = 5, k = 2, γ = 0.02, σ = 0.3`, `tau = 300` | within 0.1 % for `|q| ≤ 3`; at the tutorial parameters about 2 % at `q = 0` |
| GLFT generator `exp(M tau)`, `N = 10` | `scipy.linalg.expm` | abs `2e-16 … 7e-15` for `tau ≤ 1`; relative `2.6e-13` where scipy's entries exceed `1e-250` (scipy's Padé loses relative accuracy on tiny far-off-diagonal entries) |
| GLFT depths, `tau = 0.01 … 40` | `scipy.linalg.expm` | `2e-14 … 5e-13`; eigen route vs Taylor route `1.5e-13 … 1.3e-12` |
| CJP solution (`tau = 0.5, 3`) | `scipy.integrate.solve_ivp` (DOP853) on the nonlinear ODE for `h(t, q)` | `5e-14` and `5e-13` |
| Poisson MLE for `A`, `k` | `scipy.optimize` Nelder–Mead | `k` differs by `1.6e-9` (set by Nelder–Mead's tolerance); OLS vs `numpy.polyfit`: `1e-15` |
| Two-state micro-price chain | hand derivation | `G* = ±1/8` to `1e-14`; `G1 = ±1/9` |
| Three-state chain | exact `G* = 3/16`, 400-term series | fit on 60,000 simulated steps gave 0.1826 (seed 1), tested within 0.02; antisymmetry and the one-step martingale identity hold |
| Cont–de Larrard `φ(1, 1)`; `φ(n, p) + φ(p, n)` | symmetry; discrete Laplace equation | 0.5 to `1e-12`; 1 and the equation to `1e-11` |
| Proposition 2, five cases up to `(20, 15)` | `scipy.integrate.quad` | `7e-14` |
| Diffusion limit `(2/π) arctan(n/p)` | exact formula at `(30, 20)` | `3e-5` |
| Grid solves (P(up), mean exit time) | `scipy.sparse` solve | about `1e-12` |
| Monte Carlo vs exact, `(4, 3)` and `(5, 3)` | grid value; Proposition 2 | within one standard error (30 of 6,000 paths censored in the balanced case) |
| Fill probability generator | `scipy.linalg.expm` | `2e-17` |

The Cont–de Larrard paper publishes no tables for Proposition 2 (only a figure), so the checks above are identities and independent library values, not published numbers.

**Execution, impact and HJB**

| Quantity | Reference | Result |
|---|---|---|
| Almgren–Chriss `kappa` at `lambda = 1e-6` | Almgren–Chriss (2000) §3.4, about 0.6 per day | 0.6071 (test tolerance 0.01) |
| `sigma √T` | paper, 2.12 | 2.1243 |
| TWAP cost and variance | hand arithmetic | 662,500 and `1.083e12`, exact |
| Optimal `E` and `V` at `lambda = 2e-6` | read off the paper's Fig. 1 point A (approximate; no published numbers) | 1,140,715 and `2.019e11`, within 5 % |
| AC discrete holdings | independent tridiagonal stationarity solve; `scipy` BFGS for `lambda ∈ {0, 1e-7, 1e-6, 2e-6, 1e-5}` | relative `1e-10`; BFGS: holdings `2.3e-8` of `X`, `E` relative `4.3e-8`, `V` relative `1.2e-7` |
| OW optimal cost | derived `X²/(q(rho T + 2))` | 4000, exact |
| OW discrete cost, `n = 4 … 256` | continuous limit | falls monotonically toward 4000 (4000.18 at `n = 100`, 4000.011 at `n = 400`) |
| OW discrete schedule (`n = 8`) | `scipy` SLSQP | trades within 0.003 shares of 1000, cost `4.6e-8` |
| GSS, power-law / linear / exponential kernels | `scipy` SLSQP | trades within 0.015 / 0.006 / 0.004 shares; cost relative `1.1e-10 / 5.4e-11 / 3.7e-11` |
| Cartea–Jaimungal `alpha = inf` | sinh path `sinh(γ(T−t))/sinh(γT)` | match to `1e-12` |
| Cartea–Jaimungal `b = 0` | `rl.analytic.CarteaJaimungalExecution` | relative `1e-12` |
| Cartea–Jaimungal Riccati, boundary `χ(T) = −(α − b/2)`, OW cost | finite differences, closed form | relative `1e-6`, exact, `1e-12` |
| Cartea–Jaimungal discretised cost (400 steps, `b = 0.5`) | `scipy` L-BFGS | `J*` 15.846 vs closed form 15.819, `nu_0` 4.514 vs 4.523 (0.17 %, Euler error) |
| HJB value `h(0, q)` | closed form with order flow | first order (error ratio 1.6–2.6); Richardson within 0.5 % |

The AC schedule delegates to `vietquant.rl.liquidation`, so the paper and stationarity checks are not fully independent code. The AC discrete variance converges to the continuous one at `O(1/N)` (about 2 % off at `N = 200`, 1 % at `N = 400`).

## Limits

- Everything here is a model under its own assumptions: Brownian or diffusive mids, Poisson or Markov order flow, linear or power-law impact, deterministic expected flow. None includes fees, taxes, latency or the exchange's matching rules; use the backtesters ([hft](hft.md), [orders](orders.md)) to see what a schedule or a quote policy does against recorded data.
- Calibration functions are in-sample; fit on the past, validate forward. The `queue-reactive` defaults are illustrative.
- Cash-equity long-only market making is not solved: the market-making solvers are symmetric in inventory.
- Synthetic data for the snippets above is generated inline and seeded; it checks the code, not any market. For path generators see [synthetic markets](synth.md).
- `ScheduleAlgo` works a parent along a one-direction schedule with the engine's rounding and caps: it does not re-plan when the price moves (the schedule is open-loop; the feedback form is `CarteaJaimungalLiquidation`), a `gss` kernel whose optimum buys back part of the order is refused, and the Obizhaeva–Wang and Gatheral–Schied–Slynko models assume a resilience the bar engine's slippage does not have.
- `optimal.tca` splits a shortfall by bookkeeping on the prices you supply; "impact" is the fill against the concurrent market price (spread and temporary impact), and permanent impact shows up as timing. The pre-trade estimate is the square-root law's average, not a bound.

## References

- Guéant, O., Lehalle, C.-A., Fernandez-Tapia, J. (2013). Dealing with the inventory risk: a solution to the market making problem. *Mathematics and Financial Economics* 7(4), 477–507. DOI 10.1007/s11579-012-0087-0.
- Guéant, O. (2017). Optimal market making. *Applied Mathematical Finance* 24(2). arXiv:1605.01862.
- Avellaneda, M., Stoikov, S. (2008). High-frequency trading in a limit order book. *Quantitative Finance* 8(3), 217–224.
- Cartea, Á., Jaimungal, S., Penalva, J. (2015). *Algorithmic and High-Frequency Trading*. Cambridge University Press (ch. 6 execution, ch. 10 market making).
- Stoikov, S. (2018). The micro-price: a high-frequency estimator of future prices. *Quantitative Finance* 18(12), 1959–1966.
- Cont, R., de Larrard, A. (2013). Price dynamics in a Markovian limit order market. *SIAM Journal on Financial Mathematics* 4(1), 1–25. arXiv:1104.4596.
- Huang, W., Lehalle, C.-A., Rosenbaum, M. (2015). Simulating and analyzing order book data: the queue-reactive model. *Journal of the American Statistical Association* 110(509), 107–122. arXiv:1312.0563.
- Almgren, R., Chriss, N. (2000). Optimal execution of portfolio transactions. *Journal of Risk* 3(2), 5–39. DOI 10.21314/JOR.2001.041.
- Obizhaeva, A., Wang, J. (2013). Optimal trading strategy and supply/demand dynamics. *Journal of Financial Markets* 16(1), 1–32. DOI 10.1016/j.finmar.2012.09.001.
- Gatheral, J., Schied, A., Slynko, A. (2012). Transient linear price impact and Fredholm integral equations. *Mathematical Finance* 22(3), 445–474. DOI 10.1111/j.1467-9965.2011.00478.x.
- Gatheral, J. (2010). No-dynamic-arbitrage and market impact. *Quantitative Finance* 10(7), 749–759.
- Cartea, Á., Jaimungal, S. (2016). Incorporating order-flow into optimal execution. *Mathematics and Financial Economics* 10, 339–364. DOI 10.1007/s11579-016-0162-z.
- Bouchaud, J.-P., Gefen, Y., Potters, M., Wyart, M. (2004). Fluctuations and response in financial markets: the subtle nature of "random" price changes. *Quantitative Finance* 4(2), 176–190.
- Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J., Bouchaud, J.-P. (2011). Anomalous price impact and the critical nature of liquidity in financial markets. *Physical Review X* 1, 021006.
- Almgren, R., Thum, C., Hauptmann, E., Li, H. (2005). Direct estimation of equity market impact. *Risk* 18, 2005.
- Barles, G., Souganidis, P. E. (1991). Convergence of approximation schemes for fully nonlinear second order equations. *Asymptotic Analysis* 4, 271–283.
- Perold, A. F. (1988). The implementation shortfall: paper versus reality. *Journal of Portfolio Management* 14(3), 4–9.
