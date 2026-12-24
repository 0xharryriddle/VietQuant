# Credit risk

This page covers `vietquant.credit`: structural models of default (Merton, KMV-style asset volatility, Black-Cox first passage), reduced-form models (a piecewise-constant hazard curve, CDS legs, bootstrapping, risky bonds), portfolio models (Vasicek one-factor loss distribution, Basel IRB capital, a copula Monte Carlo) and counterparty risk (CVA, DVA, exposure measures). Everything is pure Python (standard library only), deterministic and seeded. Every number is a **model** value for the inputs you pass in. These are models, not credit ratings, not default forecasts for any company, and not lending or investment advice. The page does not cover rating-migration matrices, CDO tranche pricing beyond the large-pool loss distribution, the ISDA standard model date logic, or wrong-way risk.

Conventions: times and maturities are year fractions from today, with no calendar and no day count. Rates, drifts, hazard rates, spreads and coupons are annual decimals (`0.01` is 100 basis points); rates and drifts are continuously compounded. Volatilities are annualised decimals. A `discount` argument is either a flat continuously compounded rate (a number) or a callable `discount(t) -> float` that returns the discount factor for a time in years. Probabilities of default (`pd`) and loss given default (`lgd`) are decimals; losses, CVA and DVA are positive numbers. CDS values are per unit notional and seen from the protection buyer unless a `side` is given.

All snippets below were run on this repository; the printed values are what they returned.

## Module map

| Module | What it does |
|---|---|
| `vietquant.credit.structural` | Merton equity, debt, spread and default probability; the two-equation solver; iterative asset volatility from an equity series; naive distance to default; Black-Cox first passage. |
| `vietquant.credit.hazard` | `HazardCurve`; CDS premium and protection legs, par spread, upfront, mark-to-market; bootstrap from par spreads; risky bonds, implied hazard rate and Z-spread. |
| `vietquant.credit.portfolio` | Vasicek conditional PD and large-pool loss distribution; Basel IRB capital; joint default probability and default correlation; Monte Carlo portfolio loss under a Gaussian or Student-t copula. |
| `vietquant.credit.cva` | Unilateral CVA and DVA from an exposure profile; EPE and effective EPE; analytic exposure of a forward and of a swap-like position; closed-form CVA of a bought option. |

Every public name is exported from `vietquant.credit`.

## Structural models

**When to use it.** You have a firm's equity value, equity volatility and debt, and want a default probability that is consistent with treating equity as a call option on the firm's assets. The Merton model has one zero-coupon debt of face value `F` due at `T`:

```text
E  = V N(d1) - F exp(-r T) N(d2)        D = V - E
d1 = (ln(V / F) + (r + sigma^2 / 2) T) / (sigma sqrt(T))        d2 = d1 - sigma sqrt(T)
DD = (ln(V / F) + (m - sigma^2 / 2) T) / (sigma sqrt(T))        PD = N(-DD)
sigma_E E = N(d1) sigma V
```

`m` is the asset drift: the risk-free rate gives the risk-neutral probability, the expected asset return gives the physical one. `merton_solve` finds `V` and `sigma` from `E` and `sigma_E`. The Black-Cox probability counts a default as soon as the assets touch a flat barrier `B` before `T`, with `b = ln(B / V)` and `m' = m - sigma^2 / 2`:

```text
PD = N((b - m' T) / (sigma sqrt(T))) + exp(2 m' b / sigma^2) N((b + m' T) / (sigma sqrt(T)))
```

```python
from vietquant.credit import (
    black_cox_default_probability, merton_credit_spread, merton_debt,
    merton_default_probability, merton_equity, merton_solve, naive_distance_to_default,
)

# worked example: equity 3, equity volatility 80%, debt 10 due in 1 year, r = 5%
sol = merton_solve(3.0, 0.80, 10.0, 1.0, 0.05)
print(f"asset value {sol.asset_value:.4f}  asset vol {sol.asset_vol:.4%}")
print(f"risk-neutral PD {sol.default_probability:.4%}  DD {sol.distance_to_default:.4f}")
print(f"debt value {sol.debt_value:.4f}  spread {sol.credit_spread * 1e4:.1f} bp")

v, sig = sol.asset_value, sol.asset_vol
e, d = merton_equity(v, 10.0, 1.0, 0.05, sig), merton_debt(v, 10.0, 1.0, 0.05, sig)
print(f"E + D - V = {e + d - v:.1e}")
print(f"physical PD at 10% asset drift {merton_default_probability(v, 10.0, 1.0, 0.10, sig):.4%}")
print(f"first-passage PD, barrier 10 {black_cox_default_probability(v, 10.0, 1.0, 0.05, sig):.4%}")
print(f"first-passage PD, barrier 8 and debt 10 "
      f"{black_cox_default_probability(v, 8.0, 1.0, 0.05, sig, debt_face=10.0):.4%}")
naive = naive_distance_to_default(3.0, 0.80, 10.0, 0.05)
print(f"naive DD {naive.distance_to_default:.4f}  naive PD {naive.default_probability:.4%}")
```

```text
asset value 12.3954  asset vol 21.2305%
risk-neutral PD 12.6971%  DD 1.1408
debt value 9.3954  spread 123.7 bp
E + D - V = 0.0e+00
physical PD at 10% asset drift 8.4359%
first-passage PD, barrier 10 27.2346%
first-passage PD, barrier 8 and debt 10 12.7805%
naive DD 0.6403  naive PD 26.1002%
```

The iterative estimate works from an equity value series when the equity volatility itself is not trusted. It starts from the equity volatility, inverts the equity formula at every date to get asset values, sets the asset volatility to the volatility of those asset values, and repeats until the number stops moving.

```python
import math, random
from vietquant.credit import kmv_asset_volatility, merton_equity

# simulate one year of daily asset values (vol 25%), then observe only the equity
rng = random.Random(1)
assets = [150.0]
for _ in range(250):
    assets.append(assets[-1] * math.exp(0.06 / 252 + 0.25 / math.sqrt(252) * rng.gauss(0, 1)))
equity = [merton_equity(a, 100.0, 1.0, 0.03, 0.25) for a in assets]

res = kmv_asset_volatility(equity, 100.0, 1.0, 0.03)
rets = [math.log(b / a) for a, b in zip(assets, assets[1:])]
mean = sum(rets) / len(rets)
true_vol = math.sqrt(sum((x - mean) ** 2 for x in rets) / (len(rets) - 1) * 252)
print(f"estimated asset vol {res.asset_vol:.6f}  sample vol of the hidden path {true_vol:.6f}")
print(f"last asset value {res.asset_values[-1]:.4f}  hidden {assets[-1]:.4f}")
print(f"drift {res.asset_drift:.4f}  DD {res.distance_to_default:.4f}  "
      f"PD {res.default_probability:.3e}  passes {res.iterations}")
```

```text
estimated asset vol 0.243293  sample vol of the hidden path 0.243811
last asset value 206.4645  hidden 206.4610
drift 0.3512  DD 4.3016  PD 8.480e-06  passes 9
```

| Function | Returns |
|---|---|
| `merton_equity(asset_value, debt_face, maturity, rate, asset_vol)` | Equity value: a Black-Scholes call on the assets. |
| `merton_debt(...)` | Debt value `V - E`. |
| `merton_credit_spread(...)` | `-ln(D / F) / T - r`. |
| `distance_to_default(asset_value, debt_face, maturity, drift, asset_vol)` | `DD` for the given drift. |
| `merton_default_probability(asset_value, debt_face, maturity, drift, asset_vol)` | `N(-DD)`: risk-neutral with `drift=rate`, physical with the expected asset return. |
| `merton_solve(equity_value, equity_vol, debt_face, maturity, rate)` | `MertonSolution(asset_value, asset_vol, debt_value, distance_to_default, default_probability, credit_spread)`. |
| `kmv_asset_volatility(equity_values, debt_face, maturity, rate, *, periods_per_year=252, tol=1e-8, max_iter=200)` | `KMVResult(asset_values, asset_vol, asset_drift, distance_to_default, default_probability, iterations)`. |
| `naive_distance_to_default(equity_value, equity_vol, debt_face, expected_return, *, maturity=1.0)` | `NaiveDD(asset_vol, debt_vol, distance_to_default, default_probability)` (Bharath-Shumway). |
| `black_cox_default_probability(asset_value, barrier, maturity, drift, asset_vol, *, debt_face=None)` | First-passage probability; with `debt_face` it also counts `V_T < debt_face`. |

**Pitfalls.**

- The default probabilities from `merton_solve` are risk-neutral. They are not a forecast of default frequency. The physical probability needs an asset drift, which is hard to estimate: in the example above the one-year sample drift is 0.35 although the path was generated with a mean log return of 0.06.
- `asset_drift` in `KMVResult` is the GBM drift `mu = m + sigma^2 / 2`, where `m` is the annualised mean log return. Some descriptions of the procedure call the mean log return itself the drift. The distance to default is the same either way because the formula uses `mu - sigma^2 / 2 = m`.
- One debt number has to stand for the whole liability structure. A common choice is short-term debt plus half of long-term debt with a one-year horizon. That is a convention, not a result.
- `merton_solve` raises `ValueError` when floating point cannot resolve the system, for example an equity value more than about `1e15` times smaller than the debt. A root always exists in exact arithmetic.
- With a very large `asset_vol * sqrt(maturity)` the debt is worth almost nothing. `merton_debt` adds its two positive terms directly and returns `0.0` only when the value is below the smallest positive double; `merton_credit_spread` works in logarithms and stays finite.
- `black_cox_default_probability` assumes continuous monitoring and a barrier that does not move. It returns `1.0` when the assets are already at or below the barrier.
- The naive distance to default uses `E + F` as the asset value and a fixed rule for debt volatility. It is a quick ranking device, not a solution of the Merton equations: here it gives 26.1% against 12.7%.

**Validation.** `E + D = V` to 1e-11 and equity equal to `bs_price` to 1e-13. A worked example with equity 3, volatility 80%, debt 10 and `r = 5%` gives asset value 12.3954, asset volatility 21.2305% and default probability 12.697%. These are the figures of the Merton-model example in Hull's *Options, Futures, and Other Derivatives* (12.40, 21.23%, 12.7%); the edition and section were not checked against the text. The solver recovers `(V, sigma)` from generated `(E, sigma_E)` to 1e-9 relative on five cases, including assets below the debt and a negative rate. The risk-neutral default probability equals the finite-difference digital put `exp(rT) dPut/dK` to 1e-8. The iterative estimate returns a constructed asset path (whose sample volatility is exactly 0.25) to 1e-8. The naive distance to default is checked against a hand calculation of its formula; the constants 0.05 and 0.25 are the ones usually attributed to Bharath and Shumway (2008), and the paper was not opened to confirm them. The Black-Cox formula agrees with a Monte Carlo that samples the path minimum exactly (40,000 paths, within 3 standard errors, three parameter sets), equals `2 N(b / (sigma sqrt(T)))` at zero log-drift to 1e-15, and tends to the Merton probability as the barrier goes to zero.

## Hazard curves, CDS and risky bonds

**When to use it.** You want default probabilities implied by credit spreads, or the value of a CDS or a bond given a default curve. Default arrives with a deterministic hazard rate `h(t)` that is constant between nodes and independent of interest rates:

```text
S(t) = exp(-integral_0^t h(u) du)            default density = h(t) S(t)
risky annuity  A = sum_i a_i D(t_i) S(t_i) + sum_i integral (t - t_(i-1)) D(t) h(t) S(t) dt
protection leg   = (1 - R) integral_0^T D(t) h(t) S(t) dt
par spread       = protection leg / A          upfront = protection leg - coupon * A
bond price       = face * (coupon / frequency * sum_i D(t_i) S(t_i) + D(T) S(T)
                           + R * integral_0^T D(t) h(t) S(t) dt)
```

The second term of `A` is the premium accrued up to the default time. Payment times are counted back from maturity at `frequency` per year; `frequency=None` is a continuously paid premium. A CDS premium accrues over a short first period. A bond pays its full coupon `coupon / frequency` on every payment date, as `vietquant.rates.FixedCouponBond` does, so between coupon dates the bond price is the dirty price, and the clean price is the dirty price minus the accrued interest `face * coupon * (1 / frequency - t_1)`. Between two grid points the integrals are exact when the hazard rate and the forward rate are constant, which always holds for a flat `discount` rate. For a callable `discount` the grid has `steps_per_year` points per year and the discount factor is interpolated log-linearly inside a step.

```python
import math
from vietquant.credit import (
    HazardCurve, bond_implied_hazard, bond_z_spread, bootstrap_hazard_curve, cds_mtm,
    cds_par_spread, cds_protection_leg, cds_risky_annuity, cds_upfront,
    credit_triangle_spread, risky_bond_price,
)

flat = HazardCurve.flat(0.02)
print(f"5y survival {flat.survival(5.0):.6f}  PD in year 5 given survival to 4 "
      f"{flat.conditional_default_probability(4.0, 5.0):.6f}")
# worked CDS: hazard 2%, 5 years, annual premium, r = 5%, recovery 40%
print(f"annuity {cds_risky_annuity(flat, 5.0, 0.05, frequency=1):.6f}  "
      f"protection {cds_protection_leg(flat, 5.0, 0.05):.6f}  "
      f"par spread {cds_par_spread(flat, 5.0, 0.05, frequency=1) * 1e4:.2f} bp")
print(f"continuous premium {cds_par_spread(flat, 5.0, 0.05, frequency=None) * 1e4:.2f} bp  "
      f"credit triangle {credit_triangle_spread(0.02, 0.4) * 1e4:.2f} bp")

# bootstrap from example par spreads (quarterly premium, recovery 40%) on a curved discount curve
def discount(t):
    return math.exp(-(0.02 + 0.002 * t) * t)

maturities = [1.0, 3.0, 5.0, 7.0, 10.0]
spreads = [0.0050, 0.0080, 0.0110, 0.0130, 0.0150]
curve = bootstrap_hazard_curve(maturities, spreads, discount)
print("hazards", [round(h, 6) for h in curve.hazards])
print("max repricing error", max(abs(cds_par_spread(curve, m, discount) - s)
                                 for m, s in zip(maturities, spreads)))
print(f"5y upfront at 100 bp coupon {cds_upfront(curve, 5.0, 0.01, discount):.6f}")
print(f"MTM of 10m protection bought at 60 bp, 4y left "
      f"{cds_mtm(curve, 4.0, 0.006, discount, notional=1e7):,.0f}")

price = risky_bond_price(curve, 5.0, 0.06, discount, recovery=0.4, face=100.0)
print(f"5y 6% bond {price:.4f}  implied flat hazard "
      f"{bond_implied_hazard(price, 5.0, 0.06, discount, face=100.0):.6f}  "
      f"z-spread {bond_z_spread(price, 5.0, 0.06, discount, face=100.0) * 1e4:.2f} bp")
```

```text
5y survival 0.904837  PD in year 5 given survival to 4 0.019801
annuity 4.114503  protection 0.050625  par spread 123.04 bp
continuous premium 120.00 bp  credit triangle 120.00 bp
hazards [0.00831, 0.015928, 0.02673, 0.031849, 0.035999]
max repricing error 3.469446951953614e-18
5y upfront at 100 bp coupon 0.004501
MTM of 10m protection bought at 60 bp, 4y left 143,508
5y 6% bond 108.4595  implied flat hazard 0.018015  z-spread 111.62 bp
```

| Function | Returns |
|---|---|
| `HazardCurve(times, hazards)`, `HazardCurve.flat(hazard)` | Immutable curve; `hazards[i]` applies on `(times[i-1], times[i]]`. |
| `.survival(t)`, `.default_probability(t)`, `.cumulative_hazard(t)`, `.hazard(t)` | `S(t)`, `1 - S(t)`, the integrated hazard, the hazard rate at `t`. |
| `.default_density(t)` | `h(t) S(t)`. |
| `.conditional_default_probability(t1, t2)` | `1 - S(t2) / S(t1)`. |
| `cds_risky_annuity(curve, maturity, discount, *, frequency=4, accrual_on_default=True, steps_per_year=24)` | RPV01: value of a premium of 1 a year paid until default. |
| `cds_premium_leg(curve, maturity, spread, discount, ...)` | `spread * risky annuity`. |
| `cds_protection_leg(curve, maturity, discount, *, recovery=0.4, steps_per_year=24)` | Value of `1 - recovery` paid at default. |
| `cds_par_spread(curve, maturity, discount, *, recovery=0.4, ...)` | Spread that makes the two legs equal. |
| `cds_upfront(curve, maturity, coupon, discount, ...)` | `protection leg - coupon * annuity`; positive means the buyer pays. |
| `cds_mtm(curve, maturity, contract_spread, discount, *, notional=1.0, side="buyer", ...)` | `notional * (par - contract) * annuity` for the buyer; negative of that for the seller. |
| `bootstrap_hazard_curve(maturities, spreads, discount, *, recovery=0.4, ...)` | `HazardCurve` that reprices each par spread, built in maturity order. |
| `credit_triangle_spread(hazard, recovery=0.4)`, `credit_triangle_hazard(spread, recovery=0.4)` | `hazard * (1 - recovery)` and its inverse. |
| `risky_bond_price(curve, maturity, coupon, discount, *, recovery=0.4, frequency=2, face=1.0, ...)` | Dirty price with recovery of face value at default; the next coupon is paid in full. |
| `risky_zero_price(curve, maturity, discount, *, recovery=0.0, face=1.0, ...)` | Zero-coupon case. |
| `bond_implied_hazard(price, maturity, coupon, discount, *, recovery=0.4, ...)` | Flat hazard rate that reproduces the dirty `price`. |
| `bond_z_spread(price, maturity, coupon, discount, *, frequency=2, face=1.0)` | Constant continuously compounded spread over the discount curve that reproduces the dirty `price`. |

**Pitfalls.**

- A bootstrapped hazard curve is only as good as the recovery assumption. The same spreads with recovery 25% instead of 40% give hazard rates about 20% lower. Spreads identify `hazard * (1 - recovery)`, not each factor.
- Use the same `recovery`, `frequency`, `accrual_on_default` and `discount` to reprice as you used to bootstrap. The repricing error is zero only then.
- `bootstrap_hazard_curve` raises `ValueError` when a spread would need a negative hazard rate. That happens when a longer spread is far below a shorter one.
- The last hazard rate of a `HazardCurve` continues after the last node. That is a documented flat extrapolation; pricing beyond the last bootstrapped maturity relies on it.
- There is no day count. A market CDS accrues on Actual/360 and pays on IMM dates, so a quoted spread and the spread computed here differ by about 1.4% of the spread (the ratio 365/360) plus date effects. Do not use these functions to settle a trade.
- The credit triangle is exact only for a flat hazard rate and a continuous premium. With quarterly premiums it is about 0.6% too low in the example above; with annual premiums 2.5%.
- The Z-spread ignores recovery, so it is below the hazard rate when recovery is positive (111.6 bp against a hazard of 180 bp above).
- The bond price is not monotone in the hazard rate. It falls from the default-free value to a minimum and then rises back towards `recovery * face`. For an ordinary bond the minimum is just below `recovery * face`; when the coupon is small compared with `recovery` times the interest rate (a 30-year 1% bond at a 5% rate with 40% recovery) the minimum is well below it and the recovery value can exceed the default-free value. `bond_implied_hazard` searches only the falling branch from a hazard rate of zero and returns the smallest solution. It raises when the price is above the default-free value (the message says so if only the rising branch could match it) or below the lowest price the model reaches.

**Validation.** With a flat hazard and a continuous premium the par spread equals `hazard * (1 - recovery)` to 1e-15 for flat, negative and curved discount curves. A worked CDS (hazard 2%, 5 years, annual premiums, `r = 5%`, recovery 40%) is checked against a mid-year discretisation computed inside the test: scheduled payments 4.0728 (same sum, 1e-14), protection leg 0.050625 against 0.0506, par spread 123.04 bp against 123 bp. Placing defaults at mid-year gives an accrual term of 0.0422 against 0.0417 from the integral here. These are the figures of the CDS valuation example in Hull's *Options, Futures, and Other Derivatives*; the edition and section were not checked against the text. QuantLib 1.44 `IntegralCdsEngine` with Thirty360 year fractions, Richardson-extrapolated in the step (`2 * value(1 day) - value(2 days)`): premium and protection legs agree to 5e-7 on three contracts, and the premium leg without accrual agrees to 1e-13. Direct Gauss-Kronrod quadrature of the leg integrals on a curved discount curve and a three-segment hazard curve: 1e-6 relative at the default 24 steps a year, 1e-7 at 96. The bootstrap reprices seven spreads to 1e-13 under six combinations of options and recovers a known hazard curve to 1e-12. Bond prices match closed forms to 1e-15, including a bond 4.75 years from maturity whose next coupon is paid in full (the dirty price of the promised flows; its Z-spread at zero hazard is 0 to 1e-12); price to hazard to price and price to Z-spread round trips hold to 1e-12; with zero recovery the Z-spread equals the hazard rate to 1e-13.

## Portfolio credit risk

**When to use it.** You want the loss distribution of a loan portfolio whose defaults are linked through one systematic factor. Obligor `i` defaults when `sqrt(rho) Z + sqrt(1 - rho) e_i <= N^-1(PD)`. For a large pool of equal loans the defaulted fraction `L` has a closed-form distribution:

```text
p(z)        = N((N^-1(PD) - sqrt(rho) z) / sqrt(1 - rho))
P(L <= x)   = N((sqrt(1 - rho) N^-1(x) - N^-1(PD)) / sqrt(rho))
q_alpha     = N((N^-1(PD) + sqrt(rho) N^-1(alpha)) / sqrt(1 - rho))

Basel IRB (corporate, sovereign, bank):
R  = 0.12 w + 0.24 (1 - w),   w = (1 - exp(-50 PD)) / (1 - exp(-50))
b  = (0.11852 - 0.05478 ln(PD))^2
K  = LGD (q_0.999(PD, R) - PD) (1 + (M - 2.5) b) / (1 - 1.5 b),   RW = 12.5 K
```

`simulate_portfolio_loss` handles names of different size, PD, LGD and factor loading, under a Gaussian copula or a Student-t copula (one chi-square mixing variable shared by all names in a scenario).

```python
import math
from vietquant.credit import (
    asrf_unexpected_loss, basel_irb_capital, default_correlation, joint_default_probability,
    simulate_portfolio_loss, vasicek_conditional_pd, vasicek_loss_cdf, vasicek_loss_quantile,
    vasicek_loss_std,
)

pd_, rho = 0.02, 0.20
print(f"PD in a 1-in-1000 bad year {vasicek_conditional_pd(pd_, rho, -3.0902):.4%}")
print(f"99.9% loss quantile {vasicek_loss_quantile(0.999, pd_, rho):.4%}  "
      f"P(loss <= 5%) {vasicek_loss_cdf(0.05, pd_, rho):.4%}  std {vasicek_loss_std(pd_, rho):.4%}")
print(f"unexpected loss at LGD 45% {asrf_unexpected_loss(pd_, rho, 0.45):.4%}")

irb = basel_irb_capital(0.01, 0.40)
print(f"Basel: R {irb.correlation:.4f}  b {irb.maturity_adjustment:.4f}  "
      f"K {irb.capital_requirement:.4%}  RW {irb.risk_weight:.2%}")
print(f"SME, sales EUR 5m: RW {basel_irb_capital(0.01, 0.40, sme_sales=5.0).risk_weight:.2%}")

print(f"joint PD {joint_default_probability(0.01, 0.02, 0.2):.6f}  "
      f"default correlation {default_correlation(0.01, 0.02, 0.2):.4f}")

# 200 loans: mixed sizes, PDs and loadings
n = 200
exposures = [1.0 + (i % 5) for i in range(n)]
pds = [0.005 + 0.005 * (i % 6) for i in range(n)]
lgds = [0.45] * n
loadings = [math.sqrt(0.12 + 0.02 * (i % 4)) for i in range(n)]
for copula, dof in (("gaussian", None), ("t", 5.0)):
    r = simulate_portfolio_loss(exposures, pds, lgds, loadings, n_sims=20_000,
                                levels=(0.99, 0.999), copula=copula, dof=dof, seed=0)
    print(f"{copula:8s} EL {r.expected_loss:.3f} +- {r.expected_loss_stderr:.3f}  "
          f"VaR99 {r.var[0]:.2f} +- {r.var_stderr[0]:.2f}  "
          f"ES99 {r.expected_shortfall[0]:.2f} +- {r.expected_shortfall_stderr[0]:.2f}  "
          f"VaR99.9 {r.var[1]:.2f} +- {r.var_stderr[1]:.2f}")
print("exact EL", round(sum(e * p * g for e, p, g in zip(exposures, pds, lgds)), 3))
```

```text
PD in a 1-in-1000 bad year 22.6308%
99.9% loss quantile 22.6313%  P(loss <= 5%) 90.3647%  std 2.6461%
unexpected loss at LGD 45% 9.2841%
Basel: R 0.1928  b 0.1375  K 6.5648%  RW 82.06%
SME, sales EUR 5m: RW 64.35%
joint PD 0.000607  default correlation 0.0292
gaussian EL 4.710 +- 0.041  VaR99 27.45 +- 0.90  ES99 35.02 +- 0.72  VaR99.9 45.00 +- 1.57
t        EL 4.828 +- 0.082  VaR99 58.95 +- 1.35  ES99 80.80 +- 2.08  VaR99.9 111.60 +- 7.42
exact EL 4.68
```

| Function | Returns |
|---|---|
| `vasicek_conditional_pd(pd, rho, factor)` | Default probability given the systematic factor (negative factor is a bad state). |
| `vasicek_loss_cdf(x, pd, rho)`, `vasicek_loss_pdf(x, pd, rho)` | Distribution and density of the large-pool default fraction. |
| `vasicek_loss_quantile(alpha, pd, rho)` | `alpha`-quantile of the default fraction. |
| `vasicek_loss_std(pd, rho)` | Standard deviation of the default fraction. |
| `asrf_expected_loss(pd, lgd, exposure=1.0)` | `exposure * pd * lgd`. |
| `asrf_unexpected_loss(pd, rho, lgd, *, confidence=0.999, exposure=1.0)` | `exposure * lgd * (quantile - pd)`. |
| `basel_corporate_correlation(pd, *, sme_sales=None)` | Supervisory correlation `R`, with the firm-size adjustment if sales (EUR million) are given. |
| `basel_maturity_adjustment(pd)` | The slope `b`. |
| `basel_irb_capital(pd, lgd, maturity=2.5, *, sme_sales=None, confidence=0.999, scaling_factor=1.0)` | `IRBCapital(correlation, maturity_adjustment, capital_requirement, risk_weight, expected_loss)`. |
| `joint_default_probability(pd1, pd2, rho)` | Bivariate normal probability that both default. |
| `default_correlation(pd1, pd2, rho)` | Correlation of the two default indicators. |
| `simulate_portfolio_loss(exposures, pds, lgds, loadings, *, n_sims=10000, levels=(0.95, 0.99), copula="gaussian", dof=None, seed=0)` | `PortfolioLossResult(expected_loss, expected_loss_stderr, loss_std, levels, var, var_stderr, expected_shortfall, expected_shortfall_stderr, n_sims)`. |

**Pitfalls.**

- `rho` is the asset correlation. The correlation of defaults is far smaller: 0.029 for PDs of 1% and 2% at an asset correlation of 0.2.
- `loadings` are factor loadings `a_i`, not correlations. The asset correlation between two names is `a_i * a_j`, so a loading of `sqrt(0.2)` corresponds to `rho = 0.2`.
- The closed-form distribution assumes infinitely many equal small loans. A concentrated portfolio has a fatter tail. Use the simulation for that; no granularity adjustment is provided.
- The copula choice dominates the tail. With the same PDs and loadings the t copula with 5 degrees of freedom more than doubles the 99% VaR above. Neither copula is calibrated to anything here.
- A 99.9% quantile from 20,000 scenarios rests on 20 observations. The reported standard errors of VaR and expected shortfall are rough in that region; raise `n_sims` rather than trust them.
- `basel_irb_capital` applies the formula only. It applies no regulatory floor on PD or LGD, and `scaling_factor` is 1 unless you pass another value. It is not a bank's regulatory capital calculation.
- `basel_irb_capital` raises `ValueError` for a PD below `1e-5`. The maturity adjustment divides by `1 - 1.5 b`, which is zero at PD `2.927e-6`; below about `1e-5` the risk weight already rises as PD falls. The bound is a numerical limit of this implementation, not a regulatory floor.

**Validation.** The conditional PD averages to the PD over the factor to 1e-10 (quadrature). The quantile matches the closed form evaluated with `statistics.NormalDist` to 1e-12 and inverts the CDF to 1e-12; the density integrates to the CDF to 1e-10. Basel: the formulas for `K`, `b` and `R` are those printed in the BCBS explanatory note of July 2005 (see References). A hand calculation for PD 1%, LGD 45%, `M = 2.5` is written out in the test (`K = 7.3853%`, `RW = 92.317%`) and matches to 1e-10. The illustrative IRB risk weights in Table 1 of the Basel Framework chapter CRE99 (read at <https://www.bis.org/basel_framework/chapter/CRE/99.htm>: corporate exposures, LGD 40%, maturity 2.5 years, turnover EUR 50 million and EUR 5 million) are reproduced for seven PDs to the two decimals printed, for example 82.06% and 64.35% at PD 1%. Joint default probability: `rho = 0` gives `pd1 * pd2`, `rho = 1` gives `min(pd1, pd2)`, `rho = -1` gives `max(pd1 + pd2 - 1, 0)`, all to 1e-14. Monte Carlo: a 1,000-name homogeneous pool (4,000 scenarios) gives VaR within 3 standard errors of both the closed-form quantile and the exact quantile of the finite pool (a binomial mixture); a 40-name mixed portfolio matches the exact mean within 3 standard errors and the exact standard deviation within 5%; two-name joint default frequencies match the bivariate normal and bivariate t probabilities within 3 standard errors.

## CVA, DVA and exposure

**When to use it.** You have an expected-exposure profile of a position or netting set and want the adjustment for the counterparty's default risk. The exposure and the default time are assumed independent.

```text
CVA = (1 - R) sum_i (D(t_(i-1)) EE(t_(i-1)) + D(t_i) EE(t_i)) / 2 * (S(t_(i-1)) - S(t_i))
EPE           = time average of EE (trapezoid)
effective EE  = running maximum of EE
effective EPE = sum_k effective EE(t_k) (t_k - t_(k-1)) / H,   H = min(1 year, last time)
swap-like EE(t) = notional (T - t) rate_vol sqrt(t / (2 pi))        (zero moneyness)
option CVA      = (1 - R) * option value * (1 - S(T))
```

`EE(t) = E[max(V_t, 0)]` is undiscounted; the function applies the discount factors. DVA is the same formula with `E[max(-V_t, 0)]` and your own hazard curve. Both are returned as positive numbers.

```python
from vietquant.credit import (
    HazardCurve, effective_epe, expected_positive_exposure, forward_exposure_profile,
    option_cva, swap_exposure_profile, unilateral_cva, unilateral_dva,
)
from vietquant.derivatives.pricing import bs_price

# 5-year swap-like position, notional 100m, normal rate volatility 1% a year
times = [i / 12 for i in range(61)]
swap = swap_exposure_profile(times, 5.0, 0.01, notional=100e6)
peak = max(swap.expected_exposure)
print(f"peak EE {peak:,.0f} at t = {times[swap.expected_exposure.index(peak)]:.2f}")
print(f"EPE {expected_positive_exposure(times, swap.expected_exposure):,.0f}  "
      f"effective EPE (1y) {effective_epe(times, swap.expected_exposure):,.0f}")

counterparty = HazardCurve((1.0, 3.0, 5.0), (0.010, 0.020, 0.030))
own = HazardCurve.flat(0.008)
cva = unilateral_cva(times, swap.expected_exposure, 0.03, counterparty, recovery=0.4)
dva = unilateral_dva(times, swap.expected_negative_exposure, 0.03, own, recovery=0.4)
print(f"CVA {cva:,.0f}  DVA {dva:,.0f}")

fwd = forward_exposure_profile([0.0, 0.5, 1.0], 0.15, notional=10e6)
print("forward EE", [round(x) for x in fwd.expected_exposure])

v0 = 1e4 * bs_price(100.0, 105.0, 2.0, 0.03, 0.25)   # 10,000 bought calls
print(f"option value {v0:,.0f}  CVA {option_cva(v0, 2.0, counterparty):,.2f}")
```

```text
peak EE 1,716,774 at t = 1.67
EPE 1,187,322  effective EPE (1y) 1,226,997
CVA 65,410  DVA 26,290
forward EE [0, 423142, 598413]
option value 145,177  CVA 2,574.38
```

| Function | Returns |
|---|---|
| `unilateral_cva(times, expected_exposure, discount, curve, *, recovery=0.4)` | CVA as a positive number; `times` must start at 0. |
| `unilateral_dva(times, expected_negative_exposure, discount, own_curve, *, recovery=0.4)` | DVA as a positive number. |
| `expected_positive_exposure(times, expected_exposure)` | Trapezoid time average of EE. |
| `effective_expected_exposure(expected_exposure)` | Running maximum of EE, as a list. |
| `effective_epe(times, expected_exposure, *, horizon=1.0)` | Basel effective EPE up to `min(horizon, times[-1])`. |
| `normal_expected_exposure(mean, std)` | `E[max(X, 0)]` for a normal `X`. |
| `forward_exposure_profile(times, volatility, *, drift=0.0, initial_value=0.0, notional=1.0)` | `ExposureProfile(times, expected_exposure, expected_negative_exposure)` for a value that is a Brownian motion with drift. |
| `swap_exposure_profile(times, maturity, rate_vol, *, moneyness=0.0, notional=1.0)` | `ExposureProfile` for remaining life times a normal rate move. |
| `option_cva(option_value, maturity, curve, *, recovery=0.4)` | `(1 - recovery) * option_value * PD(maturity)`. |

**Pitfalls.**

- CVA and DVA here are unilateral: neither is weighted by the other party's survival. Do not net them and call the result a bilateral CVA without that caveat.
- Independence of exposure and default is an assumption. If the counterparty is more likely to default when it owes you more (wrong-way risk), this CVA is too low.
- The trapezoid needs a grid fine enough to follow the exposure profile. A profile that starts like `sqrt(t)` converges slowly near zero: put more points in the first months.
- Nothing is added after `times[-1]`. The grid must cover the life of the position.
- The swap profile is a teaching approximation. It uses the undiscounted remaining life as the annuity and one normal factor for the par rate. It is not an interest-rate model.
- `option_cva` applies to an option that was paid for in full and is held to expiry. A sold option has no positive exposure and no CVA.

**Validation.** A constant exposure gives `LGD * EE * sum(DF * dPD)` to 1e-15, with `DF` the average of the two end-point discount factors; a zero hazard curve, full recovery or zero exposure gives exactly zero. For the swap profile the grid CVA converges to the Gauss-Kronrod integral of `D EE h S` as the grid is refined (relative error below 2e-4 at 320 steps). `normal_expected_exposure` matches quadrature to 1e-10 and the forward profile matches a 40,000-draw Monte Carlo within 3 standard errors. The swap profile peaks at exactly `T / 3`. The option check: `E[C(S_u, T - u)] = C_0 exp(r u)` is confirmed by quadrature to 1e-9, and the grid CVA with that exposure equals the closed form to 1e-14 on flat and curved discount curves. EPE and effective EPE are checked against hand calculations.

## Vietnam notes

- Capital rules. `basel_irb_capital` implements the Basel Committee's published corporate risk-weight function. It is a model, not an implementation of any national rule: check the capital rules in force for the institution.
- Equity-based models on HOSE. The ±7% daily price band on HOSE (the band recorded in `vietquant.markets.vn`) censors large daily returns. An equity volatility estimated from daily closes during limit-up or limit-down runs is biased down, which biases the Merton asset volatility down and the distance to default up. Check for limit days before using `merton_solve` or `kmv_asset_volatility` on a HOSE stock.
- Spread inputs. The CDS and bond examples on this page use made-up spreads. They are not quotes for any Vietnamese issuer.

## Limits

- Merton: one zero-coupon debt, constant volatility and rate, no dividends or coupons, no jumps.
- Black-Cox: flat barrier, continuous monitoring, no payout.
- No mapping from distance to default to an empirical default frequency.
- Hazard rates are deterministic and independent of interest rates; recovery is a fixed fraction of face value paid at default.
- No calendar, no day count, no IMM dates, no settlement lag, no accrued premium at the trade date.
- One systematic factor; LGD is fixed and independent of the factor; no rating migration; no granularity adjustment.
- Basel: the corporate, sovereign and bank function only; no retail or specialised-lending functions; no PD or LGD floors.
- CVA: unilateral, no wrong-way risk, no collateral, no netting logic, no funding adjustments, no regulatory CVA capital.
- Pure Python: the Monte Carlo is sized for thousands of names times tens of thousands of scenarios, not for a full bank portfolio.

## References

- Merton, R. C. (1974). On the pricing of corporate debt: the risk structure of interest rates. *Journal of Finance* 29(2), 449-470. doi:10.1111/j.1540-6261.1974.tb03058.x
- Black, F. and Cox, J. C. (1976). Valuing corporate securities: some effects of bond indenture provisions. *Journal of Finance* 31(2), 351-367. doi:10.1111/j.1540-6261.1976.tb01891.x
- Vassalou, M. and Xing, Y. (2004). Default risk in equity returns. *Journal of Finance* 59(2), 831-868. doi:10.1111/j.1540-6261.2004.00650.x
- Bharath, S. T. and Shumway, T. (2008). Forecasting default with the Merton distance to default model. *Review of Financial Studies* 21(3), 1339-1369. doi:10.1093/rfs/hhn044
- Hull, J. C. *Options, Futures, and Other Derivatives*. Pearson. Source of the two worked examples named above; edition and section not checked against the text.
- O'Kane, D. and Turnbull, S. (2003). Valuation of credit default swaps. Lehman Brothers Fixed Income Quantitative Credit Research.
- O'Kane, D. (2008). *Modelling Single-name and Multi-name Credit Derivatives*. Wiley.
- Jarrow, R. A. and Turnbull, S. M. (1995). Pricing derivatives on financial securities subject to credit risk. *Journal of Finance* 50(1), 53-85. doi:10.1111/j.1540-6261.1995.tb05167.x
- Duffie, D. and Singleton, K. J. (1999). Modeling term structures of defaultable bonds. *Review of Financial Studies* 12(4), 687-720. doi:10.1093/rfs/12.4.687
- Vasicek, O. A. (2002). The distribution of loan portfolio value. *Risk* magazine.
- Gordy, M. B. (2003). A risk-factor model foundation for ratings-based bank capital rules. *Journal of Financial Intermediation* 12(3), 199-232. doi:10.1016/S1042-9573(03)00040-8
- Basel Committee on Banking Supervision (2005). An Explanatory Note on the Basel II IRB Risk Weight Functions. July 2005. <https://www.bis.org/publications/explanatory-note-basel-ii-irb-risk-weight-functions.pdf> (capital requirement `K`, maturity adjustment `b(PD)`, correlation `R` with the firm-size term, `RWA = 12.5 K EAD`).
- Basel Committee on Banking Supervision. Basel Framework. CRE31, IRB approach: risk weight functions, <https://www.bis.org/basel_framework/chapter/CRE/31.htm> (CRE31.4-31.5, CRE31.8). CRE99, Application guidance, <https://www.bis.org/basel_framework/chapter/CRE/99.htm> (CRE99.2-99.3 and Table 1). CRE53, Internal models method for counterparty credit risk, <https://www.bis.org/basel_framework/chapter/CRE/53.htm> (CRE53.12-53.13, effective EE and effective EPE).
- Li, D. X. (2000). On default correlation: a copula function approach. *Journal of Fixed Income* 9(4), 43-54. doi:10.3905/jfi.2000.319253
- Frey, R. and McNeil, A. J. (2003). Dependent defaults in models of portfolio credit risk. *Journal of Risk*.
- Gregory, J. (2020). *The xVA Challenge*. Wiley. doi:10.1002/9781119508991
- Pykhtin, M. and Zhu, S. (2007). A guide to modelling counterparty credit risk. *GARP Risk Review*.
