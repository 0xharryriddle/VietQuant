---
description: "Work through one simulated VN30F day: realized variance and jump tests, Hawkes order flow, optimal quotes, a Heston-priced warrant and a cointegrated pair."
---

# Tutorial 29: Quant mathematics on a VN30F day

You walk through one simulated trading day of the VN30F index future and apply the quantitative-mathematics modules of VietQuant to it, one per section: realized volatility and a jump test, a Hawkes model of trade arrivals, market-making quotes on the 0.1-point tick, a liquidation schedule, a covered-warrant-style option under Heston with an SVI smile, and a cointegrated pair with a Kalman hedge ratio and optimal trading bands.

**Everything below is a simulation.** The data come from a seeded generator, so the numbers say whether the code recovers a process whose parameters we chose; they say nothing about the real VN30F or about any trading result. Nothing here is a recommendation or a backtest.

**Prerequisites:** [Tutorial 6](06-order-books-and-market-making.md) for market-making vocabulary and [Tutorial 9](09-vietnamese-market.md) for the exchange rules. Run from the repository root. About 20 minutes; the code blocks together run in a few seconds. The runtime is standard library only.

The code blocks form one session: each block uses names defined by the blocks before it, and each block is followed by the output it printed. The reusable generators are in `examples/quant_math/vn30f_day.py`; the test `tests/test_tutorial_quant_math.py` runs every block below and compares each printed number with the one shown here, so this page cannot drift from the code. Each section links to the guide that documents the module in full: [quant maths overview](../quant-math.md), [high-frequency econometrics](../high-frequency-econometrics.md), [market making and execution](../market-making-and-execution.md), [volatility models](../volatility-models.md), [statistical arbitrage](../statistical-arbitrage.md), [numerics](../numerics.md).

## 1. A simulated day

The generator reproduces the structure of a VN30F day without claiming to match its statistics:

- two continuous sessions, 09:15 to 11:30 and 13:00 to 14:30 (the auctions and the lunch break are outside the tape);
- trade times from an exponential Hawkes process (clustered arrivals), generated separately for each session;
- an efficient price that is a Brownian motion with 1 % daily volatility, starting at 1,500 points, plus one jump of +6 points at 13:45;
- every trade is printed on the 0.1-point tick grid after a random bounce of plus or minus half a tick around the efficient price, so the tape carries microstructure noise.

```python
import sys

sys.path.insert(0, "examples/quant_math")
import vn30f_day as vd

day = vd.simulate_day()
times, prices = day["times"], day["prices"]
print(len(times), "trades; first prices", prices[:4], "last", prices[-2:])
print("range", min(prices), "to", max(prices))
```

```text
10340 trades; first prices [1500.0, 1499.9, 1500.0, 1499.9] last [1514.7, 1514.6]
range 1497.4 to 1520.6
```

## 2. Realized volatility and a jump test

Times are seconds after midnight. `session_segments` cuts the tape wherever two trades are more than `gap_seconds` apart, so no return, lag or window of any estimator straddles the lunch break; with `log=True` it stores log prices, the unit the estimators expect. The estimators then work inside each segment.

The truth is known here: the diffusive integrated variance is 0.01² and the jump adds (6 / 1500)². Plain realized variance (RV) on every trade is inflated by the bounce noise. The two-scales estimator (TSRV) and the realized kernel (RK) correct for it, and both target the quadratic variation, which includes the jump.

```python
from vietquant.stats import (
    bipower_variation,
    lee_mykland_test,
    realized_kernel,
    realized_variance,
    session_segments,
    tsrv,
)
from vietquant.stats.realized import segment_returns

segs = session_segments(times, prices, gap_seconds=600.0, log=True)
print("segment sizes", [len(s.times) for s in segs])
rets = segment_returns(segs)
iv = vd.DAILY_VOL**2
jump = (vd.JUMP_SIZE / vd.REFERENCE) ** 2
print(f"truth: diffusive {iv:.2e}, with the jump {iv + jump:.2e}")
print(f"RV on trades  {realized_variance(rets):.2e}")
print(f"TSRV          {tsrv(segs):.2e}")
print(f"realized kernel {realized_kernel(segs):.2e}")
```

```text
segment sizes [6209, 4131]
truth: diffusive 1.00e-04, with the jump 1.16e-04
RV on trades  1.45e-04
TSRV          1.16e-04
realized kernel 1.16e-04
```

Single-day estimates carry sampling error, so "close to the truth" is all this shows; it is one seeded draw, not a study of the estimators. The [high-frequency guide](../high-frequency-econometrics.md) lists the estimators and their limits.

For jump detection, sample the tape once a minute (previous-tick sampling), which reduces the noise, and split again at the lunch break. Bipower variation (BV) is robust to jumps, so BV below RV points at a jump. The Lee–Mykland test scales each return by a local bipower volatility from the returns before it and says *which* return jumped. A window of 30 returns is short for a day of 225 returns (the guide warns that short windows make the test over-reject), so the level is set to 1 %.

```python
bar_t, bar_p = vd.minute_bars(times, prices)
bars = session_segments(bar_t, bar_p, gap_seconds=600.0, log=True)
bar_rets = segment_returns(bars)
print("minute bars per session", [len(s.times) for s in bars])
print(f"RV(1 min) {realized_variance(bar_rets):.2e}   BV(1 min) {bipower_variation(bar_rets):.2e}")

lm = lee_mykland_test(bar_rets, alpha=0.01, window=30)
end_times = [t for seg in bars for t in seg.times[1:]]
for i in lm.flagged:
    h, rem = divmod(int(end_times[i]), 3600)
    print(f"flagged return ending {h:02d}:{rem // 60:02d}  (return index {i})")
print(f"max statistic {lm.statistic:.2f}, threshold {lm.threshold:.2f}, p = {lm.p_value:.4f}")
```

```text
minute bars per session [135, 90]
RV(1 min) 1.05e-04   BV(1 min) 9.27e-05
flagged return ending 13:45  (return index 178)
max statistic 7.02, threshold 4.60, p = 0.0009
```

The flagged return is the one that contains the injected jump: it ends in the 13:45 minute, and the test flags no other return. With real data, look at the flagged bar before calling it a jump.

## 3. Hawkes model of trade arrivals

Trades arrive in clusters. An exponential Hawkes process has intensity `lambda(t) = mu + sum over past trades of alpha * exp(-beta * (t - t_i))`. The **branching ratio** `n = alpha / beta` is the average number of trades a trade triggers directly; the process is stationary when `n < 1`. `fit_exp_mle` returns `mu`, `n` and `beta` with standard errors. Fit each session on its own clock; the morning has the longer tape.

Goodness of fit uses time rescaling: under a correct model the compensator increments between trades are i.i.d. Exp(1). A Kolmogorov–Smirnov (KS) test checks that, and a Ljung–Box test checks that they are uncorrelated. A homogeneous Poisson model is the natural foil.

```python
from vietquant.pointprocess import (
    branching_report,
    fit_exp_mle,
    goodness_of_fit,
    ks_exp1,
    poisson_residuals,
)

morning = [t - vd.OPEN_AM for t in day["morning"]]
hawkes = fit_exp_mle(morning, vd.LEN_AM)
true_n = vd.HAWKES.alpha / vd.HAWKES.beta
print(f"{hawkes.n_events} trades in {vd.LEN_AM:.0f} s")
print(f"mu     {hawkes.mu:.3f} +- {hawkes.se_mu:.3f}   (true {vd.HAWKES.mu})")
print(f"n      {hawkes.branching:.3f} +- {hawkes.se_branching:.3f}   (true {true_n})")
print(f"beta   {hawkes.beta:.3f} +- {hawkes.se_beta:.3f}   (true {vd.HAWKES.beta})")

gof = goodness_of_fit(hawkes, morning, lags=10)
print(f"Hawkes  KS {gof.ks.statistic:.4f}, p = {gof.ks.p_value:.3f}; Ljung-Box(10) p = {gof.ljung_box['p_value'][-1]:.3f}")
pois = ks_exp1(poisson_residuals(morning, vd.LEN_AM))
print(f"Poisson KS {pois.statistic:.4f}, p = {pois.p_value:.3f}")

branching = branching_report(hawkes)
print(f"95% interval for n: {branching.ci[0]:.3f} to {branching.ci[1]:.3f}; half-life {branching.half_life[0]:.3f} s; {branching.status}")
```

```text
6209 trades in 8100 s
mu     0.283 +- 0.008   (true 0.3)
n      0.631 +- 0.012   (true 0.6)
beta   1.865 +- 0.063   (true 2.0)
Hawkes  KS 0.0070, p = 0.918; Ljung-Box(10) p = 0.431
Poisson KS 0.2816, p = 0.000
95% interval for n: 0.607 to 0.656; half-life 0.372 s; subcritical
```

The fitted parameters are within about 2.5 standard errors of the values that generated the data (one seeded draw), the Hawkes residuals pass and the Poisson residuals fail decisively. That is the expected outcome for data that were generated by a Hawkes process; on real tapes the interesting results are the failures (intraday seasonality, timestamp ties, limit-hit minutes), which the [guide](../high-frequency-econometrics.md) discusses. The KS p-value is conservative because the parameters were estimated from the same data.

## 4. Market-making quotes on the tick grid

The closed-form Guéant–Lehalle–Fernandez-Tapia (GLFT) quotes put a half-spread and an inventory skew around a fair value. The model's inputs, in ticks and seconds:

- `sigma`: volatility of the mid, in ticks per square-root second, from the simulated day's 1 % daily volatility;
- `a`, `k`: market orders reach a quote at depth `delta` at rate `a * exp(-k * delta)` (here 0.5 per second at the touch, decaying with `k = 0.8` per tick; these two are chosen, not calibrated);
- `gamma`: risk aversion.

Quotes are `fair - (half_spread + skew * q)` and `fair + (half_spread - skew * q)` for inventory `q` contracts. `quote_around` then rounds the bid down and the ask up to the tick and clips both into the daily limits from `vn30f_price_limits` (reference price +-7 %).

```python
import math

from vietquant.optimal import glft_asymptotic, quote_around, vn30f_price_limits

sigma = vd.REFERENCE * vd.DAILY_VOL / math.sqrt(vd.LEN_AM + vd.LEN_PM) / vd.TICK
glft = glft_asymptotic(a=0.5, k=0.8, gamma=0.05, sigma=sigma)
lo, hi = vn30f_price_limits(vd.REFERENCE)
print(f"sigma {sigma:.3f} ticks/sqrt(s); half-spread {glft.half_spread:.3f} ticks, skew {glft.skew:.3f} ticks per contract")
print("daily limits", lo, hi)
fair = 1500.03
quotes = {}
for q in (-3, 0, 5):
    bid_depth = (glft.half_spread + glft.skew * q) * vd.TICK
    ask_depth = (glft.half_spread - glft.skew * q) * vd.TICK
    quotes[q] = quote_around(fair, bid_depth, ask_depth, floor=lo, ceiling=hi)
    print(f"inventory {q:+d}: bid {quotes[q].bid:.1f}  ask {quotes[q].ask:.1f}")
print("near the upper limit:", quote_around(1604.9, 0.5, 0.5, floor=lo, ceiling=hi))
```

```text
sigma 1.291 ticks/sqrt(s); half-spread 1.483 ticks, skew 0.540 ticks per contract
daily limits 1395.0 1605.0
inventory -3: bid 1500.0  ask 1500.4
inventory +0: bid 1499.8  ask 1500.2
inventory +5: bid 1499.6  ask 1500.0
near the upper limit: TickQuote(bid=1604.4, ask=1605.0)
```

Long inventory lowers both quotes (the maker wants to sell); at `q = 5` the ask is at 1,500.0, below the fair value of 1,500.03, which is the model asking the maker to dump inventory. Near the ceiling the ask is clipped to 1,605.0, the highest price the exchange accepts. The closed form is a long-horizon, stationary approximation; the guide covers the exact finite-horizon solution and the limits of both on a one-tick-spread contract.

**Micro-price.** Stoikov's micro-price adds to the mid an adjustment that depends on the queue imbalance `I = bid size / (bid size + ask size)`. `fit_microprice` estimates the adjustment from a level-1 chain. The chain below is simulated, and the simulator makes the mid move in the direction of the imbalance with a probability that rises with it, so the fit recovers an effect that we built in.

```python
from vietquant.optimal import fit_microprice

book = vd.simulate_l1()
model = fit_microprice(
    book["bid"], book["ask"], book["bid_size"], book["ask_size"],
    tick=vd.TICK, n_imbalance=5, max_spread_ticks=1,
)
print("adjustment per imbalance bucket (points):", [round(model.adjustments[(i, 1)], 3) for i in range(5)])
for bid_size, ask_size in ((45, 5), (25, 25), (5, 45)):
    print(f"sizes {bid_size}/{ask_size}: micro-price {model(1500.0, 1500.1, bid_size, ask_size):.3f} (mid 1500.050)")
```

```text
adjustment per imbalance bucket (points): [-0.047, -0.027, -0.0, 0.027, 0.047]
sizes 45/5: micro-price 1500.097 (mid 1500.050)
sizes 25/25: micro-price 1500.050 (mid 1500.050)
sizes 5/45: micro-price 1500.003 (mid 1500.050)
```

The adjustments are below half a tick, as expected on a one-tick-spread contract, and antisymmetric around a balanced book by construction (the sizes above fall in mirror-image buckets).

## 5. Liquidating a position

Sell 500 contracts in 30 minutes, in six five-minute slices. Two models give two schedules:

- **Almgren–Chriss (AC)**: linear temporary impact `eta` (points per contract per minute of trading rate), permanent impact `gamma` (points per contract) and a risk-aversion `lambda` on the variance of the cost. With `lambda = 0` the schedule is a flat TWAP; a positive `lambda` sells earlier.
- **Obizhaeva–Wang (OW)**: price impact that decays at rate `rho` as the book refills. The optimal schedule is a block at the start, a steady rate in between and a block at the end.

Units: time in minutes, prices in index points; `sigma` is points per square-root minute. AC's `eta` and `gamma` and OW's depth are assumed values, not estimates. The two cost figures are in points times contracts under different impact models, so they are not comparable with each other; multiply by the multiplier of 100,000 VND per point for VND.

```python
from vietquant.optimal import (
    almgren_chriss,
    ow_cost,
    ow_discrete_schedule,
    ow_optimal_schedule,
    round_schedule_vn,
)

sigma_min = vd.REFERENCE * vd.DAILY_VOL / math.sqrt((vd.LEN_AM + vd.LEN_PM) / 60.0)
twap = almgren_chriss(500, 6, 30.0, sigma_min, 0.002, 0.0002, 0.0)
ac = almgren_chriss(500, 6, 30.0, sigma_min, 0.002, 0.0002, 1e-5)
print(f"sigma {sigma_min:.2f} points/sqrt(min)")
print("TWAP trades", [round(x, 1) for x in twap.trades], f"cost {twap.expected_cost:.1f}, variance {twap.variance:.3e}")
print("AC   trades", [round(x, 1) for x in ac.trades], f"cost {ac.expected_cost:.1f}, variance {ac.variance:.3e}")

ow = ow_optimal_schedule(500, 30.0, 0.1)
blocks = ow_discrete_schedule(500, 6, 30.0, 0.1)
print(f"OW continuous: blocks of {ow.initial_block:.1f} at start and end, rate {ow.rate:.1f} per minute")
print(f"OW cost {ow_cost(ow, 5000.0, 0.05):.1f} (depth 5000 contracts per point, half-spread 0.05)")
print("OW discrete (7 trading times)", [round(x, 1) for x in blocks])
```

```text
sigma 1.00 points/sqrt(min)
TWAP trades [83.3, 83.3, 83.3, 83.3, 83.3, 83.3] cost 37.5, variance 1.910e+06
AC   trades [169.9, 114.9, 79.0, 56.3, 43.0, 36.9] cost 41.4, variance 9.078e+05
OW continuous: blocks of 100.0 at start and end, rate 10.0 per minute
OW cost 35.0 (depth 5000 contracts per point, half-spread 0.05)
OW discrete (7 trading times) [126.0, 49.6, 49.6, 49.6, 49.6, 49.6, 126.0]
```

The risk-averse AC schedule trades 170 contracts in the first slice and 37 in the last, against 83 per slice for TWAP, and accepts a higher expected cost for a variance about half as large. Now round both to whole contracts and snap sell limit prices to the tick inside the daily band. VN30F trades in lots of one contract, so rounding only removes fractions; the rounded slices still add up to 500.

```python
limits = [1499.93] * 7
ac_r = round_schedule_vn(ac.trades, reference_price=vd.REFERENCE, prices=limits[:6], side="sell", market="vn.vn30f")
ow_r = round_schedule_vn(blocks, reference_price=vd.REFERENCE, prices=limits, side="sell", market="vn.vn30f")
print("AC rounded", ac_r.trades, "sum", sum(ac_r.trades), "limit", ac_r.prices[0], "band", ac_r.band)
print("OW rounded", ow_r.trades, "sum", sum(ow_r.trades))
```

```text
AC rounded [170, 115, 79, 56, 43, 37] sum 500 limit 1500.0 band (1395.0, 1605.0)
OW rounded [126, 50, 50, 50, 49, 49, 126] sum 500
```

The sell limit of 1,499.93 is rounded up to 1,500.0: a sell limit is never rounded to a worse price. Orders rest in the book and may not fill; the guide on [market making and execution](../market-making-and-execution.md) covers queue position and impact calibration.

## 6. A covered-warrant-style call under Heston

Vietnam has no listed index or equity options, so a smile can only come from a model or from covered-warrant (CW) quotes. This section prices a CW-like call on a 25,000 VND stock: strike 26,000, six months, a continuously compounded rate of 4 %, and a conversion ratio of 4 (four warrants per share, so the warrant price is the option price divided by 4). The parameters are made up. The Heston model is priced by the COS method (a cosine-series expansion of the density from its characteristic function); the market's quoting convention is Black–Scholes implied volatility.

```python
from vietquant.derivatives import (
    HestonModel,
    bs_price,
    cos_price,
    heston_implied_vols,
    implied_vol,
    svi_arbitrage_report,
    svi_fit,
)

spot, strike, expiry, rate, ratio = 25_000.0, 26_000.0, 0.5, 0.04, 4.0
heston = HestonModel(v0=0.06, kappa=2.0, theta=0.06, sigma=0.8, rho=-0.5)
price = cos_price(heston, spot, [strike], expiry, rate)[0]
print(f"Heston call {price:.2f} per share -> {price / ratio:.2f} VND per warrant (tick 10 VND: {round(price / ratio, -1):.0f})")
flat = bs_price(spot, strike, expiry, rate, math.sqrt(heston.theta))
print(f"Black-Scholes at sqrt(theta) = {math.sqrt(heston.theta):.4f}: {flat / ratio:.2f} VND per warrant")
print(f"implied volatility of the Heston price {implied_vol(price, spot, strike, expiry, rate):.4f}")
print(f"Feller ratio 2*kappa*theta/sigma^2 = {heston.feller.ratio:.3f}")
```

```text
Heston call 1276.23 per share -> 319.06 VND per warrant (tick 10 VND: 320)
Black-Scholes at sqrt(theta) = 0.2449: 377.54 VND per warrant
implied volatility of the Heston price 0.2118
Feller ratio 2*kappa*theta/sigma^2 = 0.375
```

With a negative correlation between the stock and its variance the smile slopes down with the strike, and this out-of-the-money call is worth less than a flat-volatility price at `sqrt(theta)`: its implied volatility is lower. The Feller ratio is below 1, so the variance can touch zero; COS prices it without trouble, but a simulation scheme needs care (see the [volatility guide](../volatility-models.md)).

Now take the model's smile across eleven strikes and fit a raw SVI slice, `w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2))`, to the total variance `w = vol^2 * T` against the log-moneyness `k = ln(K / F)` (`F` is the forward). `svi_arbitrage_report` checks the fitted slice for butterfly arbitrage (a negative implied density). A slice that passes the parameter bounds can still fail it, so the check is separate.

```python
strikes = [21_000.0 + 1_000.0 * i for i in range(11)]
vols = heston_implied_vols(heston, spot, strikes, [expiry], rate)[0]
fwd = spot * math.exp(rate * expiry)
ks = [math.log(k / fwd) for k in strikes]
svi = svi_fit(ks, [v * v * expiry for v in vols])
print("implied vols", [round(v, 4) for v in vols])
par = svi.params
print(f"SVI a={par.a:.4f} b={par.b:.4f} rho={par.rho:.3f} m={par.m:.4f} sigma={par.sigma:.4f}; rmse {svi.rmse:.1e}, converged {svi.converged}")
arb = svi_arbitrage_report(par)
print(f"butterfly-free {arb.butterfly_free}; minimum g {arb.min_g:.3f}; wing slope bound ok {arb.wing_ok}")
```

```text
implied vols [0.2785, 0.2639, 0.2495, 0.2357, 0.2228, 0.2118, 0.2033, 0.1981, 0.1961, 0.1965, 0.1986]
SVI a=0.0120 b=0.0642 rho=-0.444 m=0.0754 sigma=0.1251; rmse 7.0e-06, converged True
butterfly-free True; minimum g 0.276; wing slope bound ok True
```

The fit reproduces the model's total variances to an rmse of about 1e-5 and the slice is free of butterfly arbitrage on the default log-moneyness grid of -3 to 3. A real CW chain has a handful of quotes and a 10 VND tick, which is 2 % of a 500 VND warrant price and 0.3 % of a 3,000 VND one; that quantisation limits how precisely a smile can be read from it (see the [volatility guide](../volatility-models.md)).

## 7. A cointegrated pair: Johansen, Kalman hedge, Bertram bands

Last, a pair of log prices that share one random-walk trend, built by `vietquant.synth.cointegrated_pair`: the true hedge ratio is 0.8 and the spread mean-reverts. The Johansen test finds the cointegration rank; its eigenvector gives the hedge ratio. The pair is a stand-in for, say, a stock and the future; a real pair has to deal with the short-selling restriction on cash stocks and the VN30F multiplier (see the [statistical-arbitrage guide](../statistical-arbitrage.md)).

```python
import random

from vietquant.stats import bertram_optimal_return, dynamic_hedge, fit_ou_mle, johansen
from vietquant.synth import cointegrated_pair

a, b = cointegrated_pair(500, random.Random(11), beta=0.8, kappa=0.08, sigma_spread=0.02, sigma_common=0.01)
la, lb = [math.log(x) for x in a], [math.log(x) for x in b]
joh = johansen([[x, y] for x, y in zip(la, lb)], case="uc", k_ar_diff=1)
print("rank", joh.rank, "trace statistics", [round(t, 2) for t in joh.trace_stats], "5% critical values", [c[1] for c in joh.trace_crit])
hedge = -joh.vecm.beta[1][0]
print(f"Johansen hedge ratio {hedge:.3f} (true 0.8)")
```

```text
rank 1 trace statistics [33.08, 2.18] 5% critical values [15.4943, 3.8415]
Johansen hedge ratio 0.884 (true 0.8)
```

The trace statistic of the first row, 33.08, exceeds its 5 % critical value 15.49 and the second, 2.18, does not exceed 3.84: rank one. The point estimate is 0.884 against a true 0.8: with 500 observations and a slow spread the cointegrating vector is not sharply identified, which is why the next step lets the hedge ratio move.

The Kalman filter treats the hedge ratio as a slowly drifting state (`dynamic_hedge` with a random-walk intercept and slope). The z-score of its one-step prediction error is causal: it uses only information up to the date. Here the state variance and observation variance are set by hand, and the prior puts the slope near 0.8.

```python
kal = dynamic_hedge(la, lb, state_var=[1e-8, 1e-8], obs_var=0.0004, prior_state=[0.0, 0.8], prior_var=1.0)
print(f"filtered hedge ratio at the end {kal.filtered_beta[-1]:.3f}; last z-score {kal.zscore[-1]:.2f}")
```

```text
filtered hedge ratio at the end 0.809; last z-score -2.16
```

Finally fit an Ornstein–Uhlenbeck (OU) process to the Johansen spread (daily data, `dt = 1/252`) and ask Bertram's formula for the entry and exit levels that maximise the return per unit time, with a round-trip cost of 0.002 in log-price units (20 basis points).

```python
spread = [x - hedge * y for x, y in zip(la, lb)]
ou = fit_ou_mle(spread, dt=1 / 252)
band = bertram_optimal_return(ou.kappa, ou.sigma, ou.theta, cost=0.002)
print(f"kappa {ou.kappa:.1f} +- {ou.se_kappa:.1f}, theta {ou.theta:.4f}, sigma {ou.sigma:.3f}; half-life {ou.half_life * 252:.1f} days")
print(f"buy below {band.entry:.4f}, sell above {band.exit:.4f}; mean cycle {band.cycle_time * 252:.1f} days; return rate {band.return_rate:.2f} per year")
```

```text
kappa 33.5 +- 6.1, theta 0.5561, sigma 0.319; half-life 5.2 days
buy below 0.5393, sell above 0.5729; mean cycle 16.7 days; return rate 0.48 per year
```

The thresholds sit close to the mean because the cost is small compared with the spread's volatility and the process reverts quickly. They are as uncertain as `kappa` and `sigma`: `kappa` has a large standard error above, and the whole analysis calibrates on the full sample, which looks ahead. Re-fit on a rolling window before using such bands in a backtest; Tutorial 22 shows how to do that for parameters in general.

## Where next

- The guides above list every function in these modules with its assumptions and pitfalls.
- [Tutorial 25](25-tick-level-backtesting.md) replays a level-2 tape against a market maker with a queue model, which is the honest test of quotes like those in section 4.
- [`docs/synth.md`](../synth.md) and [`docs/derivatives.md`](../derivatives.md) describe the generators and pricers used here.
