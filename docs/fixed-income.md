# Fixed income and interest-rate models

This page covers `vietquant.rates`: bond arithmetic, zero curves, short-rate models, swaps, and options on rates. It is a single-curve toolkit: one curve projects forward rates and discounts cash flows. Everything is pure Python (standard library only), deterministic for a given seed, and sized for research, teaching and tests, not for production risk. Every number is a **model** value for the inputs you pass in. None of it is a market quote. Out of scope: multi-curve (OIS and IBOR) frameworks, holiday calendars and business-day adjustment, callable bonds, market models (LMM, SABR-LMM) and credit risk.

Conventions: rates, yields, strikes and volatilities are decimals per year (`0.05` is 5%). Times are years from the valuation date. Zero rates on a curve and all short-rate model rates are continuously compounded. `compounding` is `"continuous"`, `"simple"`, `"annual"`, `"semiannual"`, `"quarterly"`, `"monthly"` or an integer number of periods per year. Bond prices are in units of `face` (default 100); model bond prices are per unit face. A payer swap or swaption pays the fixed rate. Black volatility is relative (lognormal); Bachelier volatility is absolute (normal). Random functions take `seed` and use `random.Random(seed)`.

All snippets below were run on this repository; the printed values are what they returned.

## Module map

| Module | What it does |
|---|---|
| `vietquant.rates.bonds` | Day counts, bond price from a yield or a curve, yield to maturity, duration, convexity, DV01, bill quotations. |
| `vietquant.rates.curves` | `ZeroCurve` with explicit interpolation and extrapolation, bootstrapping, Nelson-Siegel and Svensson, key-rate durations. |
| `vietquant.rates.swaps` | Swap legs, annuity, par and forward swap rates, swap DV01, forward rate agreements. |
| `vietquant.rates.options` | Black-76 and Bachelier prices, delta, vega, implied volatility, caps, floors, swaptions. |
| `vietquant.rates.shortrate` | Vasicek, Cox-Ingersoll-Ross and Hull-White: bond prices, bond options, exact simulation, calibration. |

Every public name is exported from `vietquant.rates`.

## Bonds

**When to use it.** To price a fixed-coupon bond from a yield or from a zero curve, to back out a yield from a price, and to measure first- and second-order rate sensitivity.

A bond is a list of cash flows `(time, amount)`. `FixedCouponBond(coupon_rate, maturity, frequency=2, face=100.0)` builds that list backwards from maturity. Every function also accepts a bare cash-flow list; then `compounding` must be given.

```text
dirty price         P = sum_i c_i D(y, t_i)
D (continuous)      exp(-y t)
D (m per year)      (1 + y / m)^(-m t)
D (simple)          1 / (1 + y t)
Macaulay duration   sum_i t_i c_i D_i / P
modified duration   -(dP/dy) / P       = Macaulay / (1 + y / m)
convexity           (d2P/dy2) / P
DV01                -(dP/dy) * 1e-4
price change        P (-D_mod dy + 0.5 C dy^2)
```

```python
from datetime import date

from vietquant.rates import (
    FixedCouponBond, ZeroCurve, accrued_interest, bill_price, bond_equivalent_yield, clean_price,
    convexity, dirty_price, dv01, macaulay_duration, modified_duration, money_market_yield,
    price_change_approximation, price_from_curve, year_fraction, yield_to_maturity,
)

# 3-year 10% semi-annual bond at a 12% continuously compounded yield
bond = FixedCouponBond(coupon_rate=0.10, maturity=3.0, frequency=2, face=100.0)
price = dirty_price(bond, 0.12, compounding="continuous")
dur = modified_duration(bond, 0.12, compounding="continuous")
conv = convexity(bond, 0.12, compounding="continuous")
print(round(price, 3), round(dur, 3), round(conv, 3))
print(round(dv01(bond, 0.12, compounding="continuous"), 5))

# yield up 100 bp: duration only, duration + convexity, exact repricing
exact = dirty_price(bond, 0.13, compounding="continuous") - price
print(round(price_change_approximation(price, dur, 0.0, 0.01), 4),
      round(price_change_approximation(price, dur, conv, 0.01), 4), round(exact, 4))

# street convention: yield compounded at the coupon frequency (the default)
par = FixedCouponBond(0.09, 5.0)
print(round(dirty_price(par, 0.09), 10), round(macaulay_duration(par, 0.09), 4),
      round(modified_duration(par, 0.09), 4), round(convexity(par, 0.09), 4))
print(round(yield_to_maturity(FixedCouponBond(0.10, 20.0, 2, 1000.0), 919.77), 6))

# 2.75 years left: half a coupon period has elapsed
seasoned = FixedCouponBond(0.10, 2.75)
print(seasoned.cash_flows()[:2], accrued_interest(seasoned))
print(round(dirty_price(seasoned, 0.08), 4), round(clean_price(seasoned, 0.08), 4))

# price from zero rates, and from a bare cash-flow list
zeros = ZeroCurve((0.5, 1.0, 1.5, 2.0), (0.05, 0.058, 0.064, 0.068))
print(round(price_from_curve(FixedCouponBond(0.06, 2.0), zeros), 4))
print(round(dirty_price([(1.0, 5.0), (2.0, 105.0)], 0.04, compounding="annual"), 4))

# day counts and a 91-day bill quoted at an 8% discount yield
d1, d2 = date(2024, 1, 31), date(2024, 8, 31)
print([round(year_fraction(d1, d2, c), 6) for c in ("ACT/365F", "ACT/360", "30/360", "ACT/ACT")])
bill = bill_price(0.08, 91)
print(round(bill, 4), round(money_market_yield(bill, 91), 6), round(bond_equivalent_yield(bill, 91), 6))
```

```text
94.213 2.653 7.57
0.02499
-2.4995 -2.4638 -2.4642
100.0 4.1344 3.9564 19.4526
0.11
[(0.25, 5.0), (0.75, 5.0)] 2.5
107.3263 104.8263
98.3851
101.8861
[0.583562, 0.591667, 0.583333, 0.581967]
97.9778 0.081651 0.082785
```

| Function | Returns |
|---|---|
| `year_fraction(start, end, convention="ACT/365F")` | Day-count fraction; conventions `"ACT/365F"`, `"ACT/360"`, `"30/360"` (US), `"ACT/ACT"` (ISDA), or any name plugged into the `day_counts` [slot](layers.md). A `datetime` (or pandas `Timestamp`) counts as its calendar date. |
| `discount_factor(rate, t, compounding)`, `rate_from_discount(discount, t, compounding)` | A discount factor from a rate and back. |
| `FixedCouponBond(...).cash_flows()` | Remaining `(time, amount)` payments. |
| `dirty_price(bond, yield_, *, compounding=None)` | Present value of the cash flows (full price). |
| `clean_price(bond, yield_, *, compounding=None)` | Dirty price minus accrued interest. |
| `accrued_interest(bond)` | Coupon times the elapsed fraction of the current period. |
| `accrued_interest_dates(coupon_rate, last_coupon, settlement, *, face, convention)` | `face * coupon_rate * year_fraction`. |
| `price_from_curve(bond, curve)` | Dirty price from any object with `discount(t)`. |
| `yield_to_maturity(bond, price, *, compounding=None, clean=False)` | The yield that reproduces the price. |
| `macaulay_duration`, `modified_duration`, `convexity`, `dv01` | Sensitivities with respect to the yield in the stated compounding. |
| `price_change_approximation(price, modified_duration, convexity, yield_change)` | Second-order price change. |
| `zero_coupon_price`, `zero_coupon_yield` | Single cash flow. |
| `bill_price`, `discount_yield`, `money_market_yield`, `bond_equivalent_yield` | Bill quotations. |

**Pitfalls.**

- Duration and convexity depend on the compounding of the yield. The default for a `FixedCouponBond` is its coupon frequency. Use the same compounding for the yield change you apply.
- `convexity` is `(d2P/dy2) / P`. Some texts report half of it, or a per-period figure.
- `dv01` is the analytic derivative per basis point. The exact price change for one basis point differs by the convexity term.
- When `maturity * frequency` is not a whole number the bond is inside a coupon period: the next coupon is a full coupon and the dirty price includes accrued interest. Other odd first or last coupons are not supported.
- `accrued_interest_dates` is simple accrual with the chosen day count. It is not the ACT/ACT ICMA rule.
- `bond_equivalent_yield` switches formula at half a year (`days > basis / 2`), as the convention does; the two formulas agree at that point.

**Validation.** Price, Macaulay and modified duration and convexity match QuantLib 1.44 (`BondFunctions` on a `FixedRateBond`, semi-annual compounding) to 1e-10 on four bonds. The continuous-yield example above is checked against a hand calculation written out in the test (94.213, 2.653, 7.570). The price from zero rates matches a QuantLib 1.44 `ZeroCurve` with `DiscountingBondEngine` to 1e-12. Day counts match QuantLib 1.44 (`Thirty360(USA)`, `ActualActual(ISDA)`) to 1e-15 on seven date pairs, including month ends and leap days. Sensitivities match central finite differences in all seven compoundings. Yield round trips hold to 1e-12.

## Zero curves and bootstrapping

**When to use it.** To hold a set of zero rates, read discount factors and forward rates between the pillars, build the curve from par quotes, and measure sensitivity pillar by pillar.

`ZeroCurve(times, rates, interpolation="linear_zero", extrapolation="raise")` is immutable. `rates` are continuously compounded.

```text
P(t) = exp(-z(t) t)
linear_zero            z(t) linear between pillars
log_linear_discount    ln P(t) linear between pillars (piecewise-constant forwards)
extrapolation          "raise"         ValueError outside [t_1, t_n]
                       "flat_zero"     nearest pillar's zero rate
                       "flat_forward"  first zero rate below t_1, last forward above t_n
```

`bootstrap_curve` takes `ParInstrument(kind, maturity, rate, frequency=1)` quotes, with `kind` one of `"deposit"` (simple rate), `"bond"` (par coupon bond) or `"swap"` (par swap rate). It sorts them by maturity and solves one pillar per instrument.

```python
from vietquant.rates import (
    FixedCouponBond, ParInstrument, ZeroCurve, bootstrap_curve, key_rate_durations,
    par_instrument_price, price_from_curve,
)

quotes = [
    ParInstrument("deposit", 0.25, 0.030),
    ParInstrument("deposit", 0.5, 0.032),
    ParInstrument("deposit", 1.0, 0.034),
    ParInstrument("bond", 2.0, 0.036, frequency=2),
    ParInstrument("bond", 3.0, 0.038, frequency=2),
    ParInstrument("swap", 5.0, 0.040, frequency=1),
    ParInstrument("swap", 7.0, 0.0415, frequency=1),
    ParInstrument("swap", 10.0, 0.043, frequency=2),
]
curve = bootstrap_curve(quotes, interpolation="linear_zero")
print(curve.times)
print([round(r, 6) for r in curve.rates])
print(max(abs(par_instrument_price(curve, q) - 1.0) for q in quotes))

print(round(curve.discount(4.0), 6), round(curve.zero(4.0), 6),
      round(curve.zero(4.0, compounding="annual"), 6))
print(round(curve.forward(4.0, 6.0), 6), round(curve.forward(4.0, 6.0, compounding="simple"), 6),
      round(curve.instantaneous_forward(4.0), 6))

# the same quotes with piecewise-constant forwards
flat_fwd = bootstrap_curve(quotes, interpolation="log_linear_discount")
print([round(flat_fwd.instantaneous_forward(t), 6) for t in (5.5, 6.0, 6.9)])

# extrapolation is a choice, not a default
try:
    curve.discount(12.0)
except ValueError as exc:
    print(exc)
longer = ZeroCurve(curve.times, curve.rates, extrapolation="flat_forward")
print(round(longer.discount(12.0), 6), round(longer.instantaneous_forward(12.0), 6))

# key-rate durations of an 8-year 5% bond, one number per pillar
bond = FixedCouponBond(0.05, 8.0, 2)
krd = key_rate_durations(bond, longer)
print([round(k, 3) for k in krd], round(sum(krd), 4))
print(round(price_from_curve(bond, longer), 4))
```

```text
(0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0)
[0.029888, 0.031747, 0.033435, 0.035734, 0.037761, 0.039391, 0.040953, 0.043102]
2.220446049250313e-16
0.857012 0.038576 0.03933
0.043364 0.0453 0.041835
[0.044843, 0.044843, 0.044843]
t = 12.0 is outside the pillar range [0.25, 10.0] and extrapolation is 'raise'
0.587695 0.050264
[0.0, 0.012, 0.04, 0.088, 0.208, 0.387, 4.112, 1.876] 6.7217
105.6206
```

| Function | Returns |
|---|---|
| `ZeroCurve.discount(t)` | Discount factor; `discount(0) = 1`. |
| `ZeroCurve.zero(t, *, compounding="continuous")` | Zero rate in the stated compounding. |
| `ZeroCurve.forward(t1, t2, *, compounding="continuous")` | Forward rate implied by `P(t1) / P(t2)`. |
| `ZeroCurve.instantaneous_forward(t)` | `-d ln P / dt`. |
| `ZeroCurve.bumped(shift, pillar=None)` | A new curve with all pillars, or one pillar, shifted. |
| `bootstrap_curve(instruments, *, interpolation, extrapolation)` | The `ZeroCurve` that reprices every instrument. |
| `par_instrument_price(curve, instrument)` | Present value per unit notional; 1 at par. |
| `key_rate_durations(bond, curve, *, bump=1e-4)` | One duration per pillar. |

**Pitfalls.**

- The default extrapolation raises. A cash flow before the first pillar or after the last one needs a pillar there or an explicit `"flat_zero"` or `"flat_forward"`.
- A pillar at `t = 0` sets the short rate under `linear_zero`. `log_linear_discount` refuses it with a `ValueError`, because `ln P(0) = 0` whatever that rate is; there the short rate is the first pillar's zero rate, under a flat extrapolation rule.
- The instantaneous forward jumps at pillars under both interpolations. `linear_zero` can give uneven forwards when neighbouring zero rates change slope.
- The bootstrap needs every cash flow on or after the first pillar, so the shortest instrument must have a single payment. `maturity * frequency` must be a whole number.
- A par bond and a par swap give the same equation on a single curve. Real swap curves need a separate discount curve, which this module does not model.
- Key-rate durations sum to the parallel-shift duration only when no cash flow lies outside the pillars. The split between pillars depends on the interpolation.

**Validation.** The bootstrap reprices all eight instruments above to 2.2e-16 (the test asserts 1e-10) under both interpolations. With annual par rates it matches the closed recursion `P_n = (1 - s_n sum_(i<n) P_i) / (1 + s_n)` to 1e-12. The forward formula matches a finite difference of `ln P` to 1e-9. Key-rate durations of a payment halfway between two pillars split in half, and their sum matches the parallel duration to 1e-8.

## Nelson-Siegel and Svensson

**When to use it.** To describe a whole curve with four or six parameters, to smooth observed zero yields, or to extract a curve from coupon bond prices.

```text
x = t / tau
Nelson-Siegel zero(t)    = b0 + b1 (1 - e^-x) / x + b2 ((1 - e^-x) / x - e^-x)
Nelson-Siegel forward(t) = b0 + b1 e^-x + b2 x e^-x
Svensson adds, with y = t / tau2:
                zero(t) += b3 ((1 - e^-y) / y - e^-y)
             forward(t) += b3 y e^-y
```

`b0` is the long rate, `b0 + b1` the short rate, `b2` and `b3` set humps, and the decays `tau` set where they sit. The fits are multi-start: for each starting decay the betas are solved first, then Levenberg-Marquardt refines all parameters from the best starts.

```python
from vietquant.rates import (
    FixedCouponBond, fit_nelson_siegel, fit_nelson_siegel_bonds, fit_svensson,
    nelson_siegel_forward, nelson_siegel_zero, price_from_curve, svensson_zero,
)

tenors = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]
true = (0.045, -0.02, 0.015, 1.8)  # beta0, beta1, beta2, tau
yields = [nelson_siegel_zero(t, *true) for t in tenors]
print([round(y, 5) for y in yields[:5]])
print(round(nelson_siegel_zero(0.0, *true), 4), round(nelson_siegel_forward(5.0, *true), 6))

fit = fit_nelson_siegel(tenors, yields)
print([round(p, 8) for p in fit.params], fit.rmse < 1e-12, fit.converged)

# 3 bp of deterministic noise
noisy = [y + 3e-4 * (-1) ** i for i, y in enumerate(yields)]
fit_n = fit_nelson_siegel(tenors, noisy)
print([round(p, 4) for p in fit_n.params], round(fit_n.rmse * 1e4, 2), fit_n.converged)

sv_true = (0.05, -0.02, 0.02, -0.01, 1.2, 6.0)
fit_sv = fit_svensson(tenors, [svensson_zero(t, *sv_true) for t in tenors])
print([round(p, 6) for p in fit_sv.params], fit_sv.converged)

# fit to bond prices: the fitted object is a curve with discount(t)
bonds = [FixedCouponBond(c, m) for c, m in
         [(0.03, 1), (0.035, 2), (0.04, 3), (0.04, 5), (0.045, 7), (0.05, 10), (0.05, 15), (0.055, 20)]]
prices = [price_from_curve(b, fit) for b in bonds]
print([round(p, 3) for p in prices[:4]])
fit_b = fit_nelson_siegel_bonds(bonds, prices)
print([round(p, 8) for p in fit_b.params], fit_b.rmse < 1e-9, round(fit_b.discount(10.0), 6))
```

```text
[0.02728, 0.02927, 0.03256, 0.03704, 0.03973]
0.025 0.046347
[0.045, -0.02, 0.015, 1.8] True True
[0.0451, -0.02, 0.0142, 1.7721] 2.95 True
[0.05, -0.02, 0.02, -0.01, 1.2, 6.0] True
[99.727, 99.563, 100.016, 98.862]
[0.045, -0.02, 0.015, 1.8] True 0.643744
```

| Function | Returns |
|---|---|
| `nelson_siegel_zero(t, beta0, beta1, beta2, tau)`, `nelson_siegel_forward(...)` | Zero rate and instantaneous forward. |
| `svensson_zero(t, beta0, beta1, beta2, beta3, tau1, tau2)`, `svensson_forward(...)` | The same with a second hump. |
| `fit_nelson_siegel(times, yields, *, tau_starts=None)` | `CurveFit` from continuously compounded zero yields. |
| `fit_svensson(times, yields, *, tau_starts=None)` | The same with six parameters. |
| `fit_nelson_siegel_bonds(bonds, prices, *, weights=None, tau_starts=None)` | `CurveFit` from dirty bond prices. |
| `fit_svensson_bonds(bonds, prices, *, weights=None, tau_starts=None)` | The same with six parameters. |
| `CurveFit` | `model`, `params`, `rmse`, `converged`, and `zero(t)`, `forward(t)`, `discount(t)`. |

**Pitfalls.**

- The yields passed to the yield fits must be continuously compounded zero yields. Par yields or annually compounded yields give a different curve.
- The decay parameters are weakly identified. With noisy data different starts can reach different minima with almost the same RMSE. Check `rmse` and `converged`, and pass your own `tau_starts` when you know the range.
- Svensson with two close decays is nearly collinear. `tau1` also drives the `beta1` term, so the two decays are not interchangeable: the fit starts from both orderings and `tau1` may come out larger or smaller than `tau2`.
- Bond fits minimise price errors by default, which favours long bonds. Pass `weights = 1 / (duration * price)` to approximate yield errors.
- A `CurveFit` evaluates for any maturity. Beyond the fitted range that is extrapolation by the formula.

**Validation.** From noise-free yields the fit recovers the four Nelson-Siegel parameters to 1e-8 and the six Svensson parameters to 1e-6 (looser because of the conditioning). From noise-free bond prices it recovers them to 1e-8 and 1e-6. With noise the fitted RMSE is no larger than the RMSE at the true parameters. The forward formulas match the derivative of `t * zero(t)` by finite differences to 1e-10.

## Swaps and forward rate agreements

**When to use it.** To value plain fixed-for-floating swaps and FRAs from one curve, and to get par and forward swap rates.

```text
simple forward     F(t1, t2) = (P(t1) / P(t2) - 1) / (t2 - t1)
annuity            A = sum_i tau_i P(t_i)
floating leg       sum_i tau_i F_i P(t_i) = P(t_0) - P(t_n)
par rate           S = (P(t_0) - P(t_n)) / A
payer swap value   N (S - K) A
payer FRA value    N tau (F - K) P(t2)
```

```python
from datetime import date

from vietquant.rates import (
    ZeroCurve, annuity, fixed_leg_pv, floating_leg_pv, forward_rate_dates, forward_swap_rate,
    fra_value, par_swap_rate, payment_times, simple_forward_rate, swap_dv01, swap_value,
)

curve = ZeroCurve((0.0, 0.5, 1.0, 2.0, 5.0, 10.0), (0.028, 0.030, 0.032, 0.035, 0.040, 0.043))

print(payment_times(2.0, 2), payment_times(5.0, 1, start=2.0))
print(round(simple_forward_rate(curve, 1.0, 1.5), 6))
print(round(forward_rate_dates(curve, date(2025, 1, 15), date(2025, 7, 15), date(2025, 10, 15)), 6))
print(round(fra_value(curve, 1.0, 1.5, 0.03, notional=1_000_000), 2))

s5 = par_swap_rate(curve, 5.0, frequency=2)
print(round(s5, 6), round(annuity(curve, 5.0, frequency=2), 6))
print(round(floating_leg_pv(curve, 5.0, frequency=4), 6), round(1 - curve.discount(5.0), 6),
      round(fixed_leg_pv(curve, s5, 5.0, frequency=2), 6))
print(round(forward_swap_rate(curve, 2.0, 5.0, frequency=2), 6))

# a payer swap struck 50 bp below par on 10 million, and its DV01
print(round(swap_value(curve, s5 - 0.005, 5.0, frequency=2, notional=10_000_000), 2))
print(round(swap_dv01(curve, s5 - 0.005, 5.0, frequency=2, notional=10_000_000), 2))
print(round(swap_value(curve, s5, 5.0, frequency=2, position="receiver"), 12))
```

```text
[0.5, 1.0, 1.5, 2.0] [3.0, 4.0, 5.0]
0.036835
0.032659
3250.06
0.040108 4.519566
0.181269 0.181269 0.181269
0.044063
225978.29
4516.58
0.0
```

| Function | Returns |
|---|---|
| `payment_times(maturity, frequency=1, *, start=0.0)` | Payment times, generated back from maturity. |
| `simple_forward_rate(curve, t1, t2)` | Simply compounded forward rate. |
| `forward_rate_dates(curve, valuation, start, end, *, convention="ACT/360", curve_convention="ACT/365F")` | The same between dates. |
| `fra_value(curve, t1, t2, strike, *, notional=1.0, position="payer")` | FRA value. |
| `annuity(curve, maturity, *, frequency=1, start=0.0)` | Present value of one unit of fixed rate. |
| `fixed_leg_pv`, `floating_leg_pv` | Leg values, without notional exchange. |
| `par_swap_rate(curve, maturity, *, frequency=1, start=0.0)` | The fixed rate with zero swap value. |
| `forward_swap_rate(curve, start, tenor, *, frequency=1)` | Par rate of a forward-starting swap. |
| `swap_value(curve, fixed_rate, maturity, *, frequency, float_frequency, start, notional, position)` | Payer or receiver value. |
| `swap_dv01(...)` | Value change per basis point of a parallel zero-curve shift. |

**Pitfalls.**

- Accruals are differences of payment times. There is no calendar, no business-day roll and no day-count adjustment, except the accrual in `forward_rate_dates`.
- The floating leg is projected from the same curve that discounts it. A swap whose current coupon has already fixed is not covered.
- When `(maturity - start) * frequency` is not a whole number the first period is a short stub.
- `swap_dv01` shifts the continuously compounded zero rates, not the par rates, and needs a `ZeroCurve`.

**Validation.** The floating leg equals `P(start) - P(maturity)` to 1e-14 for four frequencies. The par rate gives a swap value of 0 to 1e-15 and reproduces the quotes of a bootstrapped curve to 1e-10. A two-year semi-annual par rate is checked against a hand calculation in the test. `swap_dv01` matches the analytic derivative on a flat curve to a relative 2e-6 with the default bump and 1e-9 with `bump=1e-6`.

## Black-76, Bachelier, caps, floors and swaptions

**When to use it.** To price European options on a forward rate or swap rate with a quoted volatility, to convert a price to an implied volatility, and to price caps, floors and swaptions from one curve.

```text
Black-76    call = D (F N(d1) - K N(d2)),  d1 = (ln(F/K) + s^2 T / 2) / (s sqrt(T)),  d2 = d1 - s sqrt(T)
Bachelier   call = D ((F - K) N(d) + s sqrt(T) n(d)),  d = (F - K) / (s sqrt(T))
parity      call - put = D (F - K)
caplet      N tau P(t2) call(F(t1, t2), K, t1)
swaption    N A call(S, K, T)        (payer; a receiver uses the put)
ATM vols    s_normal sqrt(T / (2 pi)) = F (2 N(s_black sqrt(T) / 2) - 1)
```

```python
import math

from vietquant.rates import (
    ZeroCurve, bachelier_implied_vol, bachelier_price, black76_delta, black76_implied_vol,
    black76_price, black76_vega, cap_price, caplet_price, floor_price, lognormal_vol_from_normal,
    normal_vol_from_lognormal, swap_value, swaption_price,
)

# put on a futures price, F = K = 20, r = 9%, T = 4 months, vol 25%
disc = math.exp(-0.09 * 4 / 12)
put = black76_price(20.0, 20.0, 4 / 12, 0.25, discount=disc, kind="put")
print(round(put, 4), round(black76_delta(20.0, 20.0, 4 / 12, 0.25, discount=disc, kind="put"), 4),
      round(black76_vega(20.0, 20.0, 4 / 12, 0.25, discount=disc), 4))
print(round(black76_implied_vol(put, 20.0, 20.0, 4 / 12, discount=disc, kind="put"), 10))

# normal model: works for negative forwards and strikes
p = bachelier_price(-0.001, 0.002, 1.5, 0.006, discount=0.97, kind="put")
print(round(p, 8), round(bachelier_implied_vol(p, -0.001, 0.002, 1.5, discount=0.97, kind="put"), 10))

# at-the-money conversion between the two volatilities
nv = normal_vol_from_lognormal(0.04, 0.25, 5.0)
print(round(nv, 8), round(normal_vol_from_lognormal(0.04, 0.25, 5.0, method="expansion"), 8),
      round(lognormal_vol_from_normal(0.04, nv, 5.0), 10))
print(black76_price(0.04, 0.04, 5.0, 0.25) - bachelier_price(0.04, 0.04, 5.0, nv))

# a caplet: flat 7% quarterly curve, cap rate 8%, period 1.0-1.25, vol 20%, notional 10,000
z = 4 * math.log(1 + 0.07 / 4)
flat7 = ZeroCurve((0.0, 5.0), (z, z))
print(round(caplet_price(flat7, 1.0, 1.25, 0.08, 0.20, notional=10_000), 3))

# a swaption: flat 6% continuous, pay 6.2% on a 3-year semi-annual swap in 5 years
flat6 = ZeroCurve((0.0, 10.0), (0.06, 0.06))
print(round(swaption_price(flat6, 5.0, 3.0, 0.062, 0.20, frequency=2, notional=100), 4))

curve = ZeroCurve((0.0, 0.5, 1.0, 2.0, 5.0, 10.0), (0.028, 0.030, 0.032, 0.035, 0.040, 0.043))
cap = cap_price(curve, 0.04, 0.25, 5.0, frequency=4, notional=1_000_000)
floor = floor_price(curve, 0.04, 0.25, 5.0, frequency=4, notional=1_000_000)
print(round(cap, 2), round(floor, 2))
# parity needs the first (already fixed) period on both sides
cap1 = cap_price(curve, 0.04, 0.25, 5.0, frequency=4, notional=1_000_000, include_first=True)
floor1 = floor_price(curve, 0.04, 0.25, 5.0, frequency=4, notional=1_000_000, include_first=True)
print(round(cap1 - floor1, 6), round(swap_value(curve, 0.04, 5.0, frequency=4, notional=1_000_000), 6))

payer = swaption_price(curve, 2.0, 5.0, 0.045, 0.009, frequency=2, model="bachelier", notional=1_000_000)
receiver = swaption_price(curve, 2.0, 5.0, 0.045, 0.009, frequency=2, model="bachelier",
                          kind="receiver", notional=1_000_000)
print(round(payer, 2), round(receiver, 2), round(payer - receiver, 6),
      round(swap_value(curve, 0.045, 7.0, frequency=2, start=2.0, notional=1_000_000), 6))
```

```text
1.1166 -0.4573 4.4588
0.25
0.0045324 0.006
0.0098713 0.00986979 0.25
0.0
5.162
2.071
28628.32 26353.46
-429.122241 -429.122241
19193.22 23081.8 -3888.582431 -3888.582431
```

| Function | Returns |
|---|---|
| `black76_price(forward, strike, expiry, vol, *, discount=1.0, kind="call")` | Lognormal-model price. |
| `black76_delta`, `black76_vega` | Derivatives with respect to the forward and the volatility. |
| `black76_implied_vol(price, forward, strike, expiry, *, discount, kind)` | Volatility from a price. |
| `bachelier_price`, `bachelier_delta`, `bachelier_vega`, `bachelier_implied_vol` | The same for the normal model. |
| `normal_vol_from_lognormal(forward, lognormal_vol, expiry, *, method="exact")` | At-the-money conversion. |
| `lognormal_vol_from_normal(forward, normal_vol, expiry, *, method="exact")` | The inverse. |
| `caplet_price(curve, start, end, strike, vol, *, model="black", notional=1.0)`, `floorlet_price` | One period. |
| `cap_price(curve, strike, vol, maturity, *, frequency=4, start=0.0, model, notional, include_first=False)`, `floor_price` | A strip with one flat volatility. |
| `swaption_price(curve, expiry, tenor, strike, vol, *, frequency=1, model="black", kind="payer", notional=1.0)` | European swaption. |

**Pitfalls.**

- Black-76 needs a positive forward and strike. Use `model="bachelier"` when rates can be zero or negative.
- Vega is per unit of volatility, not per percentage point. A Bachelier volatility of `0.01` is 100 basis points.
- The volatility conversion is for at-the-money options only. `method="exact"` matches the two prices. `method="expansion"` is the approximation `s_normal = F s (1 - s^2 T / 24)`, with a relative error of about `(s^2 T)^2 / 640`.
- A cap starting today leaves out the first period, whose rate is already fixed. Cap-floor parity against a spot-starting swap needs `include_first=True` on both sides.
- Implied volatility raises `ValueError` for a price below intrinsic value or, for Black-76, at or above the upper bound. A price equal to the intrinsic value returns 0; every price above it is solved, however small. Far from the money the price is flat in the volatility and the result loses precision.
- A cap is priced with one flat volatility for all caplets. There is no smile and no caplet volatility stripping.

**Validation.** Black-76 and Bachelier match QuantLib 1.44 (`blackFormula`, `bachelierBlackFormula`) to 1e-16, including a negative forward. Black-76 matches the repository's `bs_price` with the dividend yield set to the rate to 1e-12. Put-call parity holds to 1e-12 in both models. Deltas and vegas match central finite differences to 1e-8. Implied volatilities round trip to 1e-8 (Black-76) and 1e-10 (Bachelier) when the time value is above rounding. The exact volatility conversion reprices the at-the-money option to a relative 1e-13, and `lognormal_vol_from_normal` matches 60-digit mpmath 1.4.1 values to a relative 1e-14, including a volatility of 1e-13. A Bachelier price with a subnormal volatility returns the intrinsic value. The caplet and swaption examples above are checked against hand calculations written out in the tests. Cap minus floor equals the swap, and payer minus receiver equals the forward swap, to 1e-8 on a notional of one million.

## Vasicek and Cox-Ingersoll-Ross

**When to use it.** For a closed-form term structure driven by one mean-reverting factor, for exact simulation of that factor, and to estimate its parameters from a rate series.

```text
Vasicek   dr = kappa (theta - r) dt + sigma dW
CIR       dr = kappa (theta - r) dt + sigma sqrt(r) dW
bond      P(tau) = A(tau) exp(-B(tau) r)
Feller    2 kappa theta >= sigma^2   (the CIR rate stays above zero)
```

Parameters are always passed in the order `r, kappa, theta, sigma`. The Vasicek transition is Gaussian. The CIR transition is a scaled noncentral chi-square, drawn exactly as a Poisson mixture of gammas.

```python
import math
import statistics

from vietquant.rates import (
    cir_bond_option, cir_bond_price, cir_calibrate, cir_simulate, cir_transition,
    cir_yield_curve, feller_condition, vasicek_bond_option, vasicek_bond_price,
    vasicek_calibrate, vasicek_simulate, vasicek_transition, vasicek_yield_curve,
)

vas = (0.6, 0.05, 0.02)   # kappa, theta, sigma
cir = (0.5, 0.05, 0.15)

print(round(vasicek_bond_price(0.03, *vas, 3.0), 8), round(cir_bond_price(0.04, *cir, 3.0), 8))
print([round(y, 5) for y in vasicek_yield_curve(0.03, *vas, [0.25, 1, 5, 30])])
print([round(y, 5) for y in cir_yield_curve(0.04, *cir, [0.25, 1, 5, 30])])
print(round(vasicek_bond_option(0.03, *vas, 2.0, 5.0, 0.85), 8),
      round(cir_bond_option(0.04, *cir, 2.0, 5.0, 0.85), 8))
print(feller_condition(*cir), feller_condition(0.3, 0.02, 0.30))

# exact transition moments against 20,000 exact draws
m = cir_transition(0.03, *cir, 0.5)
ends = [p[-1] for p in cir_simulate(0.03, *cir, dt=0.5, steps=1, paths=20_000, seed=1)]
print(round(m.mean, 6), round(statistics.fmean(ends), 6))
print(round(m.variance, 8), round(statistics.pvariance(ends), 8))
mv = vasicek_transition(0.03, *vas, 0.5)
print(round(mv.mean, 6), round(mv.variance, 8))

# Monte Carlo bond price: exact rates on the grid, trapezoid rule for the integral
paths = cir_simulate(0.04, *cir, dt=0.05, steps=60, paths=4000, seed=7)
vals = [math.exp(-0.05 * (sum(p) - 0.5 * (p[0] + p[-1]))) for p in paths]
print(round(statistics.fmean(vals), 5), round(statistics.stdev(vals) / math.sqrt(len(vals)), 5))

# maximum likelihood on simulated monthly series with known parameters
vfit = vasicek_calibrate(vasicek_simulate(0.03, 0.9, 0.05, 0.02, dt=1 / 12, steps=3000, seed=5)[0], 1 / 12)
print(round(vfit.kappa, 4), round(vfit.theta, 5), round(vfit.sigma, 5))
series = cir_simulate(0.04, 0.8, 0.05, 0.12, dt=1 / 12, steps=1500, seed=3)[0]
for method in ("exact", "quasi"):
    f = cir_calibrate(series, 1 / 12, method=method)
    print(method, round(f.kappa, 4), round(f.theta, 5), round(f.sigma, 5), f.converged)
```

```text
0.88549772 0.87559573
[0.03142, 0.03492, 0.04337, 0.04838]
[0.04059, 0.04202, 0.04542, 0.04749]
0.01951567 0.02504701
True False
0.034424 0.034428
0.00028761 0.00028747
0.035184 0.0001504
0.87511 0.00078
0.7681 0.04895 0.01949
exact 0.823 0.04728 0.11745 True
quasi 0.8049 0.04728 0.11764 True
```

| Function | Returns |
|---|---|
| `vasicek_bond_price(r, kappa, theta, sigma, maturity)`, `cir_bond_price(...)` | Zero-coupon bond price per unit face. |
| `vasicek_yield_curve(r, kappa, theta, sigma, maturities)`, `cir_yield_curve(...)` | Continuously compounded zero yields. |
| `vasicek_transition(r, kappa, theta, sigma, dt)`, `cir_transition(...)` | `TransitionMoments(mean, variance)`. |
| `vasicek_simulate(r0, kappa, theta, sigma, *, dt, steps, paths=1, seed=0)`, `cir_simulate(...)` | `paths` lists of `steps + 1` exact draws. |
| `vasicek_calibrate(rates, dt)` | `ShortRateFit` by closed-form maximum likelihood. |
| `cir_calibrate(rates, dt, *, method="exact")` | `ShortRateFit` by exact or Gaussian quasi-likelihood. |
| `vasicek_bond_option(r, kappa, theta, sigma, expiry, bond_maturity, strike, *, kind="call")`, `cir_bond_option(...)` | European option on a zero-coupon bond. |
| `feller_condition(kappa, theta, sigma)` | `True` when `2 kappa theta >= sigma^2`. |
| `noncentral_chi2_cdf(x, df, nc)` | The CDF used by the CIR option formula. |

**Pitfalls.**

- Bond and option formulas use risk-neutral parameters. Calibration to a historical series estimates real-world dynamics. Using those estimates for pricing assumes a zero market price of risk.
- Mean reversion is hard to estimate. The standard error of `kappa` is about `sqrt(2 kappa / T)` with `T` the sample length in years, and the estimate is biased upwards in short samples. The fits above use 250 and 125 years of simulated monthly data, and `kappa` is still 3% to 15% away from the true value.
- `vasicek_calibrate` raises `ValueError` when the series shows no mean reversion at the sampling step (AR(1) slope outside `(0, 1)`).
- Vasicek rates can be negative. CIR rates cannot, and `cir_calibrate` requires positive data.
- The simulated rates are exact on the grid. An integral of the rate built from them, as in the Monte Carlo bond price above, has a discretisation error of order `dt^2`.
- `cir_calibrate(method="quasi")` is faster but not efficient, and its `loglik` is not comparable with the exact one.
- `cir_bond_option` raises `ValueError` for a very short expiry: the noncentrality of the formula grows like `4 r / (sigma^2 expiry)` and the function stops at 1e8 (seconds to hours of expiry, depending on `sigma`). `expiry = 0` returns the intrinsic value. Both option prices are floored at 0.
- Yield curves are computed from the logarithm of the bond price, so very short and very long maturities are safe; the bond price itself underflows to 0 at extreme maturities.

**Validation.** Bond prices and bond options match QuantLib 1.44 (`Vasicek`, `CoxIngersollRoss`: `discountBond`, `discountBondOption`) to 1e-15 for Vasicek and 1e-11 for CIR options. The limits `sigma -> 0`, `maturity -> 0` and the long-end yields match their closed forms. Monte Carlo bond prices and bond option prices lie within three standard errors. Simulated means lie within three standard errors of the exact transition mean and variances within 3% (Vasicek) and 6% (CIR), in three CIR regimes including one that violates the Feller condition. `noncentral_chi2_cdf` matches 60-digit mpmath 1.4.1 values to 2e-15 (the test asserts 5e-15) on a grid with `nc` from 300 to 1e8, and scipy 1.18.1 `ncx2.cdf` at small `nc`; the exact CIR log-likelihood matches scipy `ncx2.logpdf` to 1e-11. The calibrated likelihood is at least the likelihood at the true parameters.

## Hull-White

**When to use it.** When the model must reprice a given initial curve exactly and you need closed-form prices for bond options, caplets and European swaptions, or exact short-rate paths consistent with that curve.

```text
dr = (theta(t) - a r) dt + sigma dW,   theta(t) fitted to the initial curve
B(t, T) = (1 - e^(-a (T - t))) / a
P(t, T) = P(0, T) / P(0, t) exp(B f(0, t) - sigma^2 (1 - e^(-2 a t)) B^2 / (4 a) - B r(t))
bond option     P(0, S) N(d) - K P(0, T) N(d - s_p),  s_p = sigma B(T, S) sqrt((1 - e^(-2 a T)) / (2 a))
swaption        sum of bond options struck at the short rate where the coupon bond is at par
```

`HullWhite(curve, a, sigma)` is a frozen dataclass around a `ZeroCurve`. `a` and `sigma` are inputs; this module does not calibrate them to market volatilities.

```python
import math
import statistics

from vietquant.rates import HullWhite, ZeroCurve, nelson_siegel_zero, swap_value, swaption_price

grid = tuple(0.05 * i for i in range(201))  # a smooth curve sampled to 10 years
curve = ZeroCurve(grid, tuple(nelson_siegel_zero(t, 0.045, -0.02, 0.015, 1.8) for t in grid))
hw = HullWhite(curve, a=0.1, sigma=0.01)

r0 = curve.instantaneous_forward(0.0)
print(round(r0, 6), hw.bond_price(0.0, 7.0, r0) - curve.discount(7.0))
print(round(hw.bond_price(2.0, 7.0, 0.03), 6), round(hw.bond_price(2.0, 7.0, 0.05), 6))
print(round(hw.bond_option(2.0, 7.0, 0.80), 6), round(hw.caplet(1.0, 1.5, 0.04, notional=1_000_000), 2),
      round(hw.floorlet(1.0, 1.5, 0.04, notional=1_000_000), 2))

payer = hw.swaption(2.0, 5.0, 0.045, frequency=2, notional=1_000_000)
receiver = hw.swaption(2.0, 5.0, 0.045, frequency=2, kind="receiver", notional=1_000_000)
print(round(payer, 2), round(receiver, 2))
print(round(payer - receiver, 6), round(swap_value(curve, 0.045, 7.0, frequency=2, start=2.0, notional=1_000_000), 6))
# the normal volatility that gives the same payer price
lo, hi = 0.001, 0.03
for _ in range(60):
    mid = 0.5 * (lo + hi)
    px = swaption_price(curve, 2.0, 5.0, 0.045, mid, frequency=2, model="bachelier", notional=1_000_000)
    lo, hi = (mid, hi) if px < payer else (lo, mid)
print(round(mid, 6))

m = hw.transition(0.0, 2.0, r0)
paths = hw.simulate(dt=0.05, steps=40, paths=4000, seed=9)
ends = [p[-1] for p in paths]
print(round(m.mean, 6), round(statistics.fmean(ends), 6), round(m.variance, 8), round(statistics.pvariance(ends), 8))
vals = [math.exp(-0.05 * (sum(p) - 0.5 * (p[0] + p[-1]))) for p in paths]
print(round(statistics.fmean(vals), 5), round(statistics.stdev(vals) / math.sqrt(len(vals)), 5),
      round(curve.discount(2.0), 5))
```

```text
0.025 0.0
0.837894 0.774485
0.012535 1927.85 1663.81
20323.91 14147.32
6176.59633 6176.59633
0.007371
0.04398 0.044321 0.00016484 0.00016035
0.92842 0.00022 0.92859
```

The last number before the simulation block is the Bachelier volatility that gives the same payer price: a short-rate volatility of 1% with `a = 0.1` corresponds to a normal swaption volatility of about 0.74% for this 2-year into 5-year swaption.

| Method | Returns |
|---|---|
| `bond_price(t, maturity, r)` | `P(t, maturity)` given the short rate at `t`. |
| `transition(s, t, r)` | Mean and variance of `r(t)` given `r(s) = r`. |
| `bond_option(expiry, bond_maturity, strike, *, kind="call")` | Time-0 option on a zero-coupon bond. |
| `caplet(start, end, strike, *, notional=1.0)`, `floorlet(...)` | Caplet and floorlet as bond options. |
| `swaption(expiry, tenor, strike, *, frequency=1, kind="payer", notional=1.0)` | European swaption by Jamshidian decomposition. |
| `simulate(*, dt, steps, paths=1, seed=0)` | Exact risk-neutral short-rate paths from `r(0) = f(0, 0)`. |

**Pitfalls.**

- The model reads the instantaneous forward of the curve. A piecewise-linear zero curve has forward jumps at its pillars, and the simulated mean rate jumps with them. Time-0 prices are not affected. Use a dense or smooth curve for simulation.
- The curve's extrapolation rule applies. `simulate` needs the curve to cover time 0 (a pillar at 0 under `linear_zero`, or a flat extrapolation rule).
- `swaption` needs a positive strike, so that the coupon bond price is monotone in the short rate.
- Rates are Gaussian and can be negative.
- `maturity` in `bond_price` and `bond_maturity` in `bond_option` are calendar times, not times to maturity.

**Validation.** `bond_price(0, T, f(0, 0))` equals the input discount factor to 1e-15 on flat, smooth and kinked curves. Bond options and a caplet match QuantLib 1.44 `HullWhite.discountBondOption` to 1e-15. Swaptions match QuantLib 1.44 `JamshidianSwaptionEngine` to 4e-9 on three cases (the test asserts 1e-8, the accuracy of QuantLib's root search). Payer minus receiver equals the forward swap to 1e-8 on a notional of one million, and a one-period swaption equals the caplet to 1e-15. On a Vasicek curve the bond option equals the Vasicek formula to 1e-15. Simulated rates match the exact transition mean within three standard errors, and Monte Carlo reprices `P(0, 2)` and, through `bond_price(2, 5, r)`, `P(0, 5)` within three standard errors.

## Vietnam notes

This section is an example of wiring, not market data. The provider module `vietquant.macro.providers.vn_bonds` reads the yield curve table published by the Hanoi Stock Exchange. Its `parse_curve(body)` returns one day as a dictionary of `Decimal` percentages, or `None` when there is no curve for the date. According to that module's docstring the keys are `yield_spot_<tenor>` (continuously compounded spot rate), `yield_par_<tenor>` (par yield, empty for 3, 6 and 9 months) and `yield_spot_annual_<tenor>` (annually compounded spot rate), with tenors `3m`, `6m`, `9m`, `1y`, `2y`, `3y`, `5y`, `7y`, `10y`, `15y`, `20y`.

The `yield_spot_` series is the input that `fit_nelson_siegel` expects: continuously compounded zero yields. The snippet builds a dictionary of that shape by hand, so it runs without the network. The numbers in it are made up.

```python
from decimal import Decimal

from vietquant.rates import fit_nelson_siegel

# Shape of the dictionary returned by vietquant.macro.providers.vn_bonds.parse_curve for one
# day.  The numbers below are made up for this example; they are not HNX data.
curve_day = {
    "yield_spot_3m": Decimal("1.652"), "yield_spot_annual_3m": Decimal("1.666"),
    "yield_spot_6m": Decimal("1.731"), "yield_spot_annual_6m": Decimal("1.746"),
    "yield_spot_9m": Decimal("1.806"), "yield_spot_annual_9m": Decimal("1.822"),
    "yield_spot_1y": Decimal("1.877"), "yield_par_1y": Decimal("1.894"), "yield_spot_annual_1y": Decimal("1.895"),
    "yield_spot_2y": Decimal("2.118"), "yield_par_2y": Decimal("2.138"), "yield_spot_annual_2y": Decimal("2.141"),
    "yield_spot_3y": Decimal("2.304"), "yield_par_3y": Decimal("2.326"), "yield_spot_annual_3y": Decimal("2.331"),
    "yield_spot_5y": Decimal("2.562"), "yield_par_5y": Decimal("2.580"), "yield_spot_annual_5y": Decimal("2.595"),
    "yield_spot_7y": Decimal("2.722"), "yield_par_7y": Decimal("2.732"), "yield_spot_annual_7y": Decimal("2.759"),
    "yield_spot_10y": Decimal("2.861"), "yield_par_10y": Decimal("2.859"), "yield_spot_annual_10y": Decimal("2.902"),
    "yield_spot_15y": Decimal("2.975"), "yield_par_15y": Decimal("2.957"), "yield_spot_annual_15y": Decimal("3.020"),
    "yield_spot_20y": Decimal("3.033"), "yield_par_20y": Decimal("3.003"), "yield_spot_annual_20y": Decimal("3.079"),
}


def tenor_years(label: str) -> float:
    """'3m' -> 0.25, '10y' -> 10.0 (the labels used by the provider)."""
    return int(label[:-1]) / 12 if label.endswith("m") else float(label[:-1])


prefix = "yield_spot_"  # continuously compounded spot rate, in percent
pillars = sorted(
    (tenor_years(key[len(prefix):]), float(value) / 100.0)
    for key, value in curve_day.items()
    if key.startswith(prefix) and not key.startswith("yield_spot_annual_")
)
times = [t for t, _ in pillars]
yields = [y for _, y in pillars]
print(times)

fit = fit_nelson_siegel(times, yields)
print([round(p, 5) for p in fit.params], round(fit.rmse * 1e4, 3), fit.converged)
print(round(fit.zero(4.0) * 100, 3), round(fit.forward(4.0) * 100, 3))
```

```text
[0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0]
[0.03209, -0.01641, -0.00527, 1.62108] 0.072 True
2.45 2.96
```

Points to keep in mind: divide the percentages by 100; do not mix the `yield_spot_annual_` or `yield_par_` series into a fit that expects continuously compounded zero yields (the prefix test above excludes them); and `parse_curve` returns `None` on days without a curve. The provider's docstring says the method behind the published curve is not stated by the source, so a fit to it smooths an already processed curve.

## Limits

- Single curve only: no OIS discounting with a separate projection curve, no basis spreads.
- No holiday calendars, business-day rolls, payment lags or ex-coupon periods. Schedules are regular grids in year fractions.
- Day counts: ACT/365F, ACT/360, 30/360 US and ACT/ACT ISDA are built in. ACT/ACT ICMA is not implemented; another convention can be plugged in as `layers.plug("day_counts", name, function)`, where `function(start, end)` returns the year fraction for `start <= end`.
- Interpolation is linear in the zero rate or in the log discount factor. No splines and no monotone-convex method.
- No callable, puttable, floating-rate or inflation-linked bonds. No credit risk.
- Caps use one flat volatility. No smile, no caplet stripping, no shifted lognormal model, no cash-settled swaptions, no Bermudan exercise.
- Short-rate models have constant parameters and one factor. Hull-White `a` and `sigma` are not calibrated to market volatilities. No trees and no two-factor models.
- Calibration functions estimate real-world dynamics from a series; they do not estimate a market price of risk.
- Pure Python: sized for research and tests, not bulk pricing.
- Results are model values. They do not describe tradable prices or performance.

## References

- Black, F. (1976), "The pricing of commodity contracts", *Journal of Financial Economics* 3(1-2), 167-179, doi:10.1016/0304-405X(76)90024-6.
- Bachelier, L. (1900), "Théorie de la spéculation", *Annales scientifiques de l'École normale supérieure* 17, 21-86, doi:10.24033/asens.476.
- Schachermayer, W. and Teichmann, J. (2007), "How close are the option pricing formulas of Bachelier and Black-Merton-Scholes?", *Mathematical Finance* 18(1), 155-170, doi:10.1111/j.1467-9965.2007.00326.x.
- Vasicek, O. (1977), "An equilibrium characterization of the term structure", *Journal of Financial Economics* 5(2), 177-188, doi:10.1016/0304-405X(77)90016-2.
- Cox, J. C., Ingersoll, J. E. and Ross, S. A. (1985), "A theory of the term structure of interest rates", *Econometrica* 53(2), 385, doi:10.2307/1911242.
- Hull, J. and White, A. (1990), "Pricing interest-rate-derivative securities", *Review of Financial Studies* 3(4), 573-592, doi:10.1093/rfs/3.4.573.
- Jamshidian, F. (1989), "An exact bond option formula", *Journal of Finance* 44(1), 205-209, doi:10.1111/j.1540-6261.1989.tb02413.x.
- Nelson, C. R. and Siegel, A. F. (1987), "Parsimonious modeling of yield curves", *Journal of Business* 60(4), 473, doi:10.1086/296409.
- Svensson, L. E. O. (1994), "Estimating and interpreting forward interest rates: Sweden 1992-1994", NBER Working Paper, doi:10.3386/w4871.
- Hagan, P. S. and West, G. (2006), "Interpolation methods for curve construction", *Applied Mathematical Finance* 13(2), 89-129, doi:10.1080/13504860500396032.
- Ho, T. S. Y. (1992), "Key rate durations", *Journal of Fixed Income* 2(2), 29-44, doi:10.3905/jfi.1992.408049.
- Hörmann, W. (1993), "The transformed rejection method for generating Poisson random variables", *Insurance: Mathematics and Economics* 12(1), 39-45, doi:10.1016/0167-6687(93)90997-4.
- Brigo, D. and Mercurio, F. (2006), *Interest Rate Models: Theory and Practice*, Springer, doi:10.1007/978-3-540-34604-3.
- Glasserman, P. (2003), *Monte Carlo Methods in Financial Engineering*, Springer, doi:10.1007/978-0-387-21617-1.
- Hull, J. C., *Options, Futures, and Other Derivatives*, Pearson.
- Fabozzi, F. J. and Fabozzi, F. A. (2021), *Bond Markets, Analysis, and Strategies*, MIT Press.
