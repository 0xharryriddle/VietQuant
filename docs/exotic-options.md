# Exotic options, FX options and forward pricing

This page covers three modules of closed-form derivatives pricing: `vietquant.derivatives.exotics` (barrier, digital, touch, lookback, Asian, chooser, forward-start, exchange, spread and power options in the Black-Scholes model), `vietquant.derivatives.fx` (Garman-Kohlhagen prices, the four FX delta conventions, the three-point smile and quantos) and `vietquant.derivatives.forwards` (cost-of-carry forward and futures prices, implied rates and arbitrage bounds). Every number is a **model** value for the parameters you pass in. None of it is a market quote. All models assume constant volatility and constant rates, so they ignore the smile; barrier, touch and digital prices are sensitive to that assumption. The Asian and spread formulas are approximations. The functions are pure Python (standard library only) and take scalars; there is no market data, no calendar and no day-count logic here. Vanilla Black-Scholes, implied volatility and trees are in [Derivatives pricing](derivatives.md); Monte Carlo, the PDE solver and smile models are in [Volatility models and option pricing](volatility-models.md).

Conventions: `s`, `k`, barriers, rebates and prices are in the currency of the underlying. `t` is the time to expiry in years. `r`, `q`, `rd` and `rf` are continuously compounded annual rates as decimals, and `sigma` is an annualised volatility as a decimal. `kind` is `"call"` or `"put"`. In the FX module the spot is the price of one unit of foreign currency in domestic currency (for USD/VND: VND per USD, VND is domestic), option prices are in domestic currency per unit of foreign notional, and deltas are in units of foreign notional. The basis is `futures - spot`, positive in contango. The exotic pricers need `t > 0` and `sigma > 0` and raise `ValueError` otherwise. The functions are imported by module path, as in the snippets.

All snippets below were run on this repository; the printed values are what they returned. Reference values marked QuantLib come from the QuantLib 1.44 Python wheel (flat curves, Actual/360, expiries in whole days); they are frozen in the tests, and QuantLib is not a dependency.

## Barrier and touch options

**When to use it.** A European option that starts to exist (knock-in) or stops existing (knock-out) when the spot reaches a level, or a fixed cash amount paid when a level is touched or never touched. `barrier_price` covers the 16 Reiner-Rubinstein cases: up or down, in or out, call or put, with a rebate. Monitoring is continuous unless you pass `monitoring_dt`.

```text
phi = +1 call, -1 put      eta = +1 down, -1 up      st = sigma sqrt(t)
mu  = (r - q - sigma^2/2) / sigma^2                   lam = sqrt(mu^2 + 2 r / sigma^2)
x1 = ln(S/K)/st + (1+mu) st        y1 = ln(H^2/(S K))/st + (1+mu) st
x2 = ln(S/H)/st + (1+mu) st        y2 = ln(H/S)/st + (1+mu) st
A = phi S e^(-qt) N(phi x1) - phi K e^(-rt) N(phi x1 - phi st)          B: x1 -> x2
C = phi S e^(-qt) (H/S)^(2mu+2) N(eta y1) - phi K e^(-rt) (H/S)^(2mu) N(eta y1 - eta st)
D: y1 -> y2
E = R e^(-rt) [N(eta x2 - eta st) - (H/S)^(2mu) N(eta y2 - eta st)]     rebate at expiry, no hit
F = R [(H/S)^(mu+lam) N(eta z) + (H/S)^(mu-lam) N(eta z - 2 eta lam st)] rebate at the hit
z = ln(H/S)/st + lam st

knock-in        K > H        K < H
down call       C + E        A - B + D + E
up call         A + E        B - C + D + E
down put        B - C + D + E    A + E
up put          A - B + D + E    C + E
knock-out = A - knock-in (without E) + F
```

```python
from vietquant.derivatives.exotics import barrier_price, no_touch, one_touch
from vietquant.derivatives.pricing import bs_price

# S=100, K=100, H=95, T=0.5, r=8%, q=4%, sigma=25%, rebate 3
args = (100.0, 100.0, 95.0, 0.5, 0.08, 0.25, 0.04, "call")
out = barrier_price(*args, direction="down", knock="out", rebate=3.0)
inn = barrier_price(*args, direction="down", knock="in", rebate=3.0)
print(f"down-and-out call {out:.4f}   down-and-in call {inn:.4f}")

# in-out parity without rebate
out0 = barrier_price(*args, direction="down", knock="out")
in0 = barrier_price(*args, direction="down", knock="in")
print(f"in + out {in0 + out0:.10f}   vanilla {bs_price(100.0, 100.0, 0.5, 0.08, 0.25, 0.04):.10f}")

# daily monitoring (250 dates a year) instead of continuous: Broadie-Glasserman-Kou shift
daily = barrier_price(*args, direction="down", knock="out", monitoring_dt=1 / 250)
print(f"down-and-out call, continuous {out0:.4f}   daily {daily:.4f}")

# cash paid if 95 is touched (at the hit, at expiry) or never touched
hit = one_touch(100.0, 95.0, 0.5, 0.08, 0.25, 0.04)
late = one_touch(100.0, 95.0, 0.5, 0.08, 0.25, 0.04, payment="expiry")
never = no_touch(100.0, 95.0, 0.5, 0.08, 0.25, 0.04)
print(f"one-touch at hit {hit:.6f}   at expiry {late:.6f}   no-touch {never:.6f}")
```

```text
down-and-out call 6.7924   down-and-in call 4.0109
in + out 7.8494276224   vanilla 7.8494276224
down-and-out call, continuous 4.5126   daily 5.0505
one-touch at hit 0.759946   at expiry 0.736085   no-touch 0.224704
```

| Function | Returns |
|---|---|
| `barrier_price(s, k, h, t, r, sigma, q=0, kind="call", *, direction, knock, rebate=0, monitoring_dt=None)` | Price of the single-barrier option. `direction` is `"up"` or `"down"`, `knock` is `"in"` or `"out"`. |
| `one_touch(s, h, t, r, sigma, q=0, *, payout=1, payment="hit")` | Value of `payout` paid if `h` is touched before `t`, at the touch (`"hit"`) or at `t` (`"expiry"`). |
| `no_touch(s, h, t, r, sigma, q=0, *, payout=1)` | Value of `payout` paid at `t` if `h` is never touched. |

**Pitfalls.**

- The rebate of a knock-out is paid when the barrier is hit. The rebate of a knock-in is paid at expiry if the barrier was never hit. With a rebate `R`, `in + out = vanilla + R (one_touch at hit + no_touch)`; the plain parity `in + out = vanilla` holds for `rebate = 0`.
- If the spot is already at or beyond the barrier, a knock-out returns `rebate` and a knock-in returns the Black-Scholes price. `one_touch` and `no_touch` take the side of the barrier from `h` against `s`.
- `monitoring_dt` moves the barrier away from the spot to `H exp(0.5826 sigma sqrt(dt))` (up) or `H exp(-0.5826 sigma sqrt(dt))` (down) and then uses the continuous formula. The correction is first order. It is accurate when the payoff is zero at the barrier (down-and-out call, up-and-out put). When the payoff is positive at the barrier (up-and-out call, down-and-out put) the error is a few percent of the price at 12 to 50 monitoring dates.
- The price of a knock-out with the payoff positive at the barrier is discontinuous at the barrier, and its Greeks are large there. A flat volatility is a rough input for such options.
- The closed form of a payment at the hit (`F`, `one_touch(payment="hit")`) needs `lam` real, that is `mu^2 + 2 r / sigma^2 >= 0`. Small negative rates already fail it: with `r = q` every `r < -sigma^2 / 8` (`-0.5%` at 20% volatility), and an EURCHF-like `rd = -0.75%`, `rf = -0.5%` at 6%. There the value `E[e^(-r tau) 1{tau <= t}]` is integrated over the first-passage density instead (16-node Gauss-Legendre panels in the variable `|ln(H/S)| / (sigma sqrt(u))`), for the one-touch and the knock-out rebate alike.

**Validation.** 48 prices from QuantLib 1.44 `AnalyticBarrierEngine` (all eight types, strikes 90, 100 and 110, two volatilities, rebate 3) agree to `1e-11`. In-out parity holds to `1e-10` on a grid of 144 parameter sets, with and without rebate. Knock-outs equal the existing `barrier_knock_out_price` to `1e-11`. Knock-ins agree with the Crank-Nicolson solver `pde_price` to `1.4e-4` on a 400 x 200 grid, which is the solver's own error (it is `5.6e-4` on 200 x 100). The one-touch paid at the hit agrees with QuantLib 1.44 `AnalyticDigitalAmericanEngine` and the no-touch with `AnalyticDigitalAmericanKOEngine` to `1e-12` (two cases each), and the one-touch equals the PDE rebate value to `5e-6`. The discrete-monitoring shift is within 3 standard errors of a discretely monitored Monte Carlo (40,000 antithetic paths, 12 dates) for a down-and-out call and an up-and-out put; for an up-and-out call at 50 dates it leaves an error of 0.05 on a price of 1.49, where no correction leaves 0.32. At volatilities of 0.5%, 0.1% and 0.02% all eight types keep in-out parity to `1e-10`, equal `bs_price` to `1e-12` when the barrier is out of reach, and the knock-in equals `bs_price` to `1e-10` when the barrier is certain to be hit. Where `mu^2 + 2 r / sigma^2 < 0` the quadrature agrees with the same expectation integrated over hitting time with mpmath (30 digits) to `4.4e-16` on 86 random cases (barrier 1e-6 to 0.6 in log distance, 1 day to 10 years, volatility 3% to 40%); on 109 cases where `lam` is real and the integrand still decreases from its lower end it equals the closed form to `4.4e-16`. The tests pin the EURCHF-like one-touch at 0.23631727595696309.

## Digital and gap options

**When to use it.** A payoff that is all or nothing at expiry: a fixed cash amount, or one unit of the asset, if the spot ends above (call) or below (put) the strike. The gap option pays `S - k` only if the spot ends beyond a separate trigger level.

```text
d1 = (ln(S/K) + (r - q + sigma^2/2) t) / (sigma sqrt(t)),   d2 = d1 - sigma sqrt(t)
cash-or-nothing  = cash e^(-rt) N(phi d2)
asset-or-nothing = S e^(-qt) N(phi d1)
gap              = phi [S e^(-qt) N(phi d1) - k e^(-rt) N(phi d2)],  d1, d2 from the trigger
```

```python
from vietquant.derivatives.exotics import asset_or_nothing, cash_or_nothing, gap_option
from vietquant.derivatives.pricing import bs_price

s, k, t, r, sigma, q = 100.0, 105.0, 0.5, 0.05, 0.2, 0.02
cash = cash_or_nothing(s, k, t, r, sigma, q, "call")
asset = asset_or_nothing(s, k, t, r, sigma, q, "call")
print(f"cash-or-nothing {cash:.6f}   asset-or-nothing {asset:.6f}")
print(f"asset - K cash {asset - k * cash:.10f}   bs_price {bs_price(s, k, t, r, sigma, q):.10f}")
# pays S - 100 if S ends above 105
print(f"gap call {gap_option(s, 105.0, 100.0, t, r, sigma, q):.6f}")
```

```text
cash-or-nothing 0.369073   asset-or-nothing 42.889391
asset - K cash 4.1367249387   bs_price 4.1367249387
gap call 5.982090
```

| Function | Returns |
|---|---|
| `cash_or_nothing(s, k, t, r, sigma, q=0, kind="call", *, cash=1)` | Value of `cash` paid at `t` if the option ends in the money. |
| `asset_or_nothing(s, k, t, r, sigma, q=0, kind="call")` | Value of one unit of the asset delivered at `t` if the option ends in the money. |
| `gap_option(s, trigger, k, t, r, sigma, q=0, kind="call")` | Value of `S - k` (call) or `k - S` (put) paid if the spot ends beyond `trigger`. |

**Pitfalls.**

- A digital's value depends on the slope of the smile, which a flat volatility does not have. Desks price digitals as tight call spreads on the smile; this module does not.
- Delta and gamma of a digital grow without bound near the strike as expiry approaches.
- A gap call with `k` above `trigger` pays a negative amount when the spot ends between the two levels, so its price can be negative. The same holds for a gap put with `k` below `trigger`.

**Validation.** `call = asset_or_nothing - k * cash_or_nothing` and the put mirror hold to `1e-12` against `bs_price`; the two cash digitals add to `e^(-rt)`. A cash-or-nothing put, an asset-or-nothing put and a gap call with a negative price agree with QuantLib 1.44 `AnalyticEuropeanEngine` (`CashOrNothingPayoff`, `AssetOrNothingPayoff`, `GapPayoff`) to `1e-12`.

## Lookback options

**When to use it.** The payoff depends on the highest or lowest spot over the life of the option, monitored continuously. Floating strike: the call pays `S_t - min S`, the put pays `max S - S_t`. Fixed strike: the call pays `max(max S - k, 0)`, the put pays `max(k - min S, 0)`.

```text
b = r - q,  m = running minimum,  a1 = (ln(S/m) + (b + sigma^2/2) t) / (sigma sqrt(t))
floating call = S e^(-qt) N(a1) - m e^(-rt) N(a1 - sigma sqrt(t))
                + S e^(-rt) sigma^2/(2b) [(S/m)^(-2b/sigma^2) N(-a1 + 2b sqrt(t)/sigma)
                                          - e^(bt) N(-a1)]
fixed call(k, M) = floating put(running max = max(k, M)) + S e^(-qt) - k e^(-rt)
```

```python
from vietquant.derivatives.exotics import lookback_fixed, lookback_floating

# S=120, minimum so far 100, T=0.5, r=10%, q=6%, sigma=30%
print(f"floating call {lookback_floating(120.0, 0.5, 0.10, 0.30, 0.06, 'call', extreme=100.0):.4f}")
# new options: the running extreme defaults to the spot
print(f"floating put  {lookback_floating(100.0, 0.5, 0.10, 0.30, 0.06, 'put'):.4f}")
print(f"fixed call    {lookback_fixed(100.0, 105.0, 0.5, 0.10, 0.30, 0.0, 'call'):.4f}")
print(f"fixed put     {lookback_fixed(100.0, 95.0, 0.5, 0.10, 0.30, 0.0, 'put'):.4f}")
```

```text
floating call 25.3534
floating put  16.4371
fixed call    15.8512
fixed put     8.9213
```

| Function | Returns |
|---|---|
| `lookback_floating(s, t, r, sigma, q=0, kind="call", *, extreme=None)` | Goldman-Sosin-Gatto price. `extreme` is the running minimum (call) or maximum (put). |
| `lookback_fixed(s, k, t, r, sigma, q=0, kind="call", *, extreme=None)` | Conze-Viswanathan price. `extreme` is the running maximum (call) or minimum (put). |

**Pitfalls.**

- `extreme` is the extreme already observed. It must be at or below `s` for a minimum and at or above `s` for a maximum; `None` means the option starts now.
- Monitoring is continuous. A contract that looks at daily closes sees a smaller range and is worth less. The gap is of order `0.5826 sigma sqrt(dt)` times the spot: with 64 dates in six months at 30% volatility, a Monte Carlo on the grid dates gives 14.37 where the continuous formula gives 16.07.
- The textbook form divides by `b = r - q`. For `|2 b sqrt(t) / sigma| < 1e-3` the module evaluates a rearranged form (a short series and `expm1`) whose `b = 0` value is the analytic limit, so `r = q` is an ordinary input. The measured error against 60-digit arithmetic is `1.5e-12` for expiries from 0.25 to 30 years.

**Validation.** Three floating-strike prices agree with QuantLib 1.44 `AnalyticContinuousFloatingLookbackEngine` and 36 fixed-strike prices (calls and puts, two expiries, three strikes, three volatilities) with `AnalyticContinuousFixedLookbackEngine`, all to `1e-11`. Four lookback payoffs with a running extreme agree within 3 standard errors with an exact Monte Carlo of 100,000 paths that samples the maximum and minimum of the Brownian bridge, which has no discretisation bias (standard errors 0.03 to 0.05 on prices of 9.6 to 18.7). A 64-step `mc_price` run with the grid maximum scaled by `exp(0.5826 sigma sqrt(dt))` agrees within 3 standard errors plus 0.05 for the remaining bias. At `b = 0` QuantLib 1.44 returns NaN, so small and zero carries are checked against mpmath 1.4.1 at 60 digits: 32 floating- and fixed-strike prices with `b` equal to 0, `1e-9`, `-1e-4` and `3e-4` and expiries of 0.25, 5 and 30 years agree to `1e-10` (measured `1.5e-12`).

## Asian options

**When to use it.** The payoff is `max(A - k, 0)` (call) or `max(k - A, 0)` (put) with `A` the arithmetic average of the spot over a window that ends at expiry. There is no closed form; both functions replace the average by a lognormal variable with the same first two moments.

```text
window [t0, t], b = r - q
M1 = (e^(b t) - e^(b t0)) / (b (t - t0))
M2 = 2 e^((2b+sigma^2) t) / ((b+sigma^2)(2b+sigma^2)(t-t0)^2)
     + 2 e^((2b+sigma^2) t0) / (b (t-t0)^2) [1/(2b+sigma^2) - e^(b(t-t0))/(b+sigma^2)]
price = e^(-rt) Black(forward = S M1, strike = K, total variance = ln(M2 / M1^2))
with an accrued average:  K' = ((elapsed + t) K - elapsed average) / t,  price scaled by t/(elapsed + t)
```

```python
from vietquant.derivatives.exotics import asian_levy, asian_turnbull_wakeman
from vietquant.derivatives.pricing import bs_price

s, k, t, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.2, 0.02
print(f"Turnbull-Wakeman {asian_turnbull_wakeman(s, k, t, r, sigma, q):.6f}")
print(f"Levy             {asian_levy(s, k, t, r, sigma, q):.6f}")
print(f"European         {bs_price(s, k, t, r, sigma, q):.6f}")
# three months into a nine-month window, average so far 98
print(f"accrued          {asian_levy(s, k, 0.5, r, sigma, q, elapsed=0.25, average=98.0):.6f}")
# averaging over the last six months only
print(f"late window      {asian_turnbull_wakeman(s, k, t, r, sigma, q, start=0.5):.6f}")
```

```text
Turnbull-Wakeman 5.194298
Levy             5.194298
European         9.227006
accrued          2.062613
late window      7.406715
```

| Function | Returns |
|---|---|
| `asian_turnbull_wakeman(s, k, t, r, sigma, q=0, kind="call", *, elapsed=0, average=None, start=0)` | Approximate price by a two-moment lognormal match. `start` delays the beginning of the window. |
| `asian_levy(s, k, t, r, sigma, q=0, kind="call", *, elapsed=0, average=None)` | Approximate price in Levy's variables. |

**Pitfalls.**

- The two functions are the same two-moment match written in different variables. They return the same number when averaging has started; `asian_turnbull_wakeman` also handles a window that starts later. They are not two independent estimates.
- `t` is the time left. `elapsed` is the length of the window already behind you and `average` the average over it. If the accrued average already guarantees exercise (`K' <= 0`) the call is a forward on the remaining average and the put is 0.
- Averaging is continuous. With `n` equally spaced fixings the price is slightly higher; at 250 fixings a year the difference is about 0.016 on the at-the-money example above.
- The lognormal match has no error bound. It overprices low strikes and underprices high strikes, and the error grows with `sigma sqrt(t)`: up to 0.04 at `sigma sqrt(t) = 0.2` and up to 0.17 at 0.4 for strikes 90 to 110 on a spot of 100.

**Validation.** Three prices (averaging starting today, and with an accrued average) agree with QuantLib 1.44 `ContinuousArithmeticAsianLevyEngine`: two to `1e-10` and one to `1e-8`. In that third case `b + sigma^2` is near zero and Levy's expression for the second moment loses digits; the module's form of the same moment was checked with 50-digit decimals. `asian_levy` also equals the docstring formula coded term by term in the test. The two functions agree to `1e-12`. Put-call parity on the average holds to `1e-12`. Against `mc_asian` with 250 fixings and the geometric control variate (standard error 0.004), after adding the exact discrete-minus-continuous difference of the geometric Asian, the approximation is within 3 standard errors plus 0.04 for strikes 90, 100 and 110. A window over the second half of the year agrees with `mc_price` within 3 standard errors plus 0.06. The delayed window was not checked against QuantLib; the Monte Carlo is its only independent check.

## Chooser, forward-start and power options

**When to use it.** A simple chooser lets the holder decide at `t_choose` whether the option is a call or a put (same strike, same expiry). A forward-start option has its strike set at `t_start` as a multiple `alpha` of the spot on that date. A power option pays on `S_t ** power`.

```text
chooser       = call(K, t) + e^(-q (t - tc)) put(K e^(-(r-q)(t - tc)), tc)
forward start = e^(-q ts) BS(spot = S, strike = alpha S, time = t - ts)
power         = e^(-rt) Black(forward = S^p e^((p (r-q) + p (p-1) sigma^2/2) t), K, p^2 sigma^2 t)
```

```python
from vietquant.derivatives.exotics import chooser_simple, forward_start, power_option

# S=50, K=50, choose after 3 months, expiry 6 months, r=8%, sigma=25%
print(f"chooser        {chooser_simple(50.0, 50.0, 0.25, 0.5, 0.08, 0.25):.4f}")
# S=60, strike set in 3 months at 110% of spot, expiry 1 year, r=8%, q=4%, sigma=30%
print(f"forward start  {forward_start(60.0, 1.1, 0.25, 1.0, 0.08, 0.30, 0.04):.4f}")
# pays max(S^2 - 100, 0)
print(f"power call     {power_option(10.0, 100.0, 0.5, 0.08, 0.10, 0.03, power=2.0):.6f}")
```

```text
chooser        6.1071
forward start  4.4065
power call     8.700582
```

| Function | Returns |
|---|---|
| `chooser_simple(s, k, t_choose, t, r, sigma, q=0)` | Rubinstein's simple chooser price. |
| `forward_start(s, alpha, t_start, t, r, sigma, q=0, kind="call")` | Price today of the option whose strike will be `alpha * S(t_start)`. |
| `power_option(s, k, t, r, sigma, q=0, kind="call", *, power=2)` | Price of the option on `S_t ** power`; `k` is in units of `price ** power`. |

**Pitfalls.**

- `chooser_simple` needs the call and the put to share strike and expiry. A chooser with different strikes or dates (a complex chooser) is not covered.
- A forward-start option depends on the volatility that will hold between `t_start` and `t`. One flat `sigma` cannot express that forward volatility; treat the result as a rough number for long-dated structures.
- A power option's volatility is `|power| * sigma`. Small errors in `sigma` are multiplied.

**Validation.** The chooser agrees with QuantLib 1.44 `AnalyticSimpleChooserEngine` and the forward-start call with `ForwardEuropeanEngine` to `1e-12` (one case each). The chooser equals its call-plus-put decomposition to `1e-12` and a straddle when `t_choose = t`. `forward_start` with `t_start = 0` equals `bs_price`. `power_option` equals `bs_price` for `power = 1` and an adaptive Gauss-Kronrod integral of the payoff against the normal density to `1e-9`. No outside value was used for the power option.

## Exchange and spread options

**When to use it.** Margrabe: the right to receive one asset and give up another, with no cash strike. Kirk: a call or put on the difference of two prices with a cash strike `k`, used for calendar, crack and spark spreads.

```text
Margrabe: sigma^2 = sigma1^2 + sigma2^2 - 2 rho sigma1 sigma2
          price = Q1 S1 e^(-q1 t) N(d1) - Q2 S2 e^(-q2 t) N(d1 - sigma sqrt(t))
          d1 = (ln(Q1 S1 / (Q2 S2)) + (q2 - q1 + sigma^2/2) t) / (sigma sqrt(t))
Kirk:     F_i = S_i e^((r - q_i) t),  w = F2 / (F2 + k)
          sigma^2 = sigma1^2 + (w sigma2)^2 - 2 rho sigma1 sigma2 w
          call = e^(-rt) [F1 N(d1) - (F2 + k) N(d2)],  d1 = (ln(F1/(F2+k)) + sigma^2 t/2) / (sigma sqrt(t))
```

```python
from vietquant.derivatives.exotics import kirk_spread, margrabe_exchange

# S1=22, S2=20, T=0.1, q1=6%, q2=4%, vols 20% and 15%, rho=-0.5
print(f"exchange    {margrabe_exchange(22.0, 20.0, 0.1, 0.20, 0.15, -0.5, 0.06, 0.04):.4f}")
# futures 28 and 20, strike 7, T=0.25, r=5%, vols 29% and 36%, rho=0.42
call = kirk_spread(28.0, 20.0, 7.0, 0.25, 0.05, 0.29, 0.36, 0.42, 0.05, 0.05)
put = kirk_spread(28.0, 20.0, 7.0, 0.25, 0.05, 0.29, 0.36, 0.42, 0.05, 0.05, "put")
print(f"spread call {call:.4f}   spread put {put:.4f}")
```

```text
exchange    2.1251
spread call 2.1670   spread put 1.1795
```

| Function | Returns |
|---|---|
| `margrabe_exchange(s1, s2, t, sigma1, sigma2, rho, q1=0, q2=0, *, quantity1=1, quantity2=1)` | Value of `max(Q1 S1 - Q2 S2, 0)` paid at `t`. The risk-free rate does not enter. |
| `kirk_spread(s1, s2, k, t, r, sigma1, sigma2, rho, q1=0, q2=0, kind="call")` | Approximate value of `max(S1 - S2 - k, 0)` (call) or `max(k - S1 + S2, 0)` (put). |

**Pitfalls.**

- Both prices depend strongly on `rho`, which is not observable and not stable.
- For options on futures pass the futures prices with `q1 = q2 = r`, as in the example.
- Kirk's formula is exact for `k = 0` and an approximation otherwise. Its error grows with `k / F2` and with `sigma2`. `k` must be non-negative; for a negative strike swap the two assets and use the put.

**Validation.** Three exchange-option prices (correlation -0.5, 0 and 0.5) agree with QuantLib 1.44 `AnalyticEuropeanMargrabeEngine`, and a spread call and put on futures with QuantLib 1.44 `KirkEngine`, to `1e-12`. `margrabe_exchange` with a cash second asset (`sigma2 = 0`, `q2 = r`, `s2 = K`) equals `bs_price` to `1e-12`. `kirk_spread` at `k = 0` equals `margrabe_exchange` to `1e-12` and satisfies put-call parity. Against a two-asset `mc_price` (40,000 antithetic paths, the zero-strike payoff as control variate, standard error 0.004) Kirk is off by 0.008 at `k = 5` and 0.005 at `k = 10` on prices of 13.03 and 10.71.

## Bump-and-revalue Greeks

**When to use it.** You want delta, gamma, vega, theta and rho of any pricer on this page (or of `bs_price`) without deriving them. `greeks` calls the pricer nine times with one argument moved at a time.

| Greek | Bump | Reported as |
|---|---|---|
| delta, gamma | `s -> s (1 +- spot_bump)`, default `1e-4` (0.01% of spot), central | `dV/ds`, `d2V/ds2` |
| vega | `sigma -> sigma +- vol_bump`, default `1e-4`, central | `dV/dsigma` per unit of volatility |
| theta | `t -> t +- time_bump` years, default `1e-4`, central | `-dV/dt` per year |
| rho | `r -> r +- rate_bump`, default `1e-4`, central, `q` held fixed | `dV/dr` per unit of rate |

```python
from vietquant.derivatives.exotics import barrier_price, greeks

g = greeks(
    barrier_price, s=100.0, k=100.0, h=120.0, t=1.0, r=0.05, sigma=0.2,
    direction="up", knock="out",
)
print(f"price {g.price:.6f}  delta {g.delta:.6f}  gamma {g.gamma:.6f}")
print(f"vega {g.vega:.4f}  theta {g.theta:.4f}  rho {g.rho:.4f}")
```

```text
price 1.176065  delta -0.023699  gamma -0.005545
vega -13.2447  theta 1.2864  rho 0.7619
```

| Function | Returns |
|---|---|
| `greeks(pricer, *, spot_bump=1e-4, vol_bump=1e-4, time_bump=1e-4, rate_bump=1e-4, **params)` | `BumpGreeks(price, delta, gamma, vega, theta, rho)` of `pricer(**params)`. |

**Pitfalls.**

- `params` must be keywords and must contain `s`, `sigma`, `t` and `r`. `margrabe_exchange` (no `r`, two spots) and the FX functions (other names) need a small wrapper.
- Only the named argument moves. A running extreme, an accrued average, `t_choose` and `t_start` stay fixed. For a new lookback, pass `extreme` explicitly, or the default `extreme = s` moves with the spot bump.
- Divide vega by 100 for one volatility point, theta by 365 for one day, rho by 10,000 for one basis point.
- Finite differences are not reliable within a bump of a barrier or of the strike at expiry. The example shows the negative vega and positive theta of an up-and-out call near its barrier; they are correct, and they change fast.

**Validation.** For `bs_price` the bumped delta, gamma and vega agree with `bs_delta`, `bs_gamma` and `bs_vega` to `3e-9`, `3e-10` and `7e-8`, and theta and rho agree with the closed forms to `1e-6`. In-out parity holds Greek by Greek to `1e-6`. Delta and gamma of an up-and-out call agree with the PDE solver's grid values to `2e-4`.

## FX options and delta conventions

**When to use it.** Pricing a European option on an exchange rate, converting between strikes and the deltas in which FX options are quoted, and finding the at-the-money strike of a given convention.

```text
F = S e^((rd - rf) t),  d1 = (ln(F/K) + sigma^2 t/2) / (sigma sqrt(t)),  d2 = d1 - sigma sqrt(t)
price                           = phi e^(-rd t) [F N(phi d1) - K N(phi d2)]
spot delta                      = phi e^(-rf t) N(phi d1)
forward delta                   = phi N(phi d1)
spot delta, premium-adjusted    = phi e^(-rf t) (K/F) N(phi d2)
forward delta, premium-adjusted = phi (K/F) N(phi d2)
ATM: forward K = F;  delta-neutral straddle K = F e^(sigma^2 t/2);  premium-adjusted K = F e^(-sigma^2 t/2)
```

```python
from vietquant.derivatives.fx import (
    foreign_domestic_symmetry, fx_atm_strike, fx_delta, fx_forward, fx_forward_points,
    fx_strike_from_delta, garman_kohlhagen,
)

spot, t, rd, rf, vol = 1.2000, 0.75, 0.03, 0.01, 0.12
print(f"forward {fx_forward(spot, t, rd, rf):.6f}   points {fx_forward_points(spot, t, rd, rf):.2f}")
print(f"call 1.25 {garman_kohlhagen(spot, 1.25, t, rd, rf, vol):.6f}")
for convention in ("spot", "forward", "spot_pa", "forward_pa"):
    delta = fx_delta(spot, 1.25, t, rd, rf, vol, "call", convention=convention)
    k25 = fx_strike_from_delta(0.25, spot, t, rd, rf, vol, "call", convention=convention)
    print(f"{convention:<10} delta of 1.25 call {delta:.6f}   25-delta call strike {k25:.6f}")
for convention in ("forward", "dns", "dns_pa"):
    print(f"ATM {convention:<7} {fx_atm_strike(spot, t, rd, rf, vol, convention=convention):.6f}")
sym = foreign_domestic_symmetry(spot, 1.25, t, rd, rf, vol)
print(f"symmetry residual {sym.residual:.1e}")
```

```text
forward 1.218136   points 181.36
call 1.25 0.035959
spot       delta of 1.25 call 0.418951   25-delta call strike 1.312853
forward    delta of 1.25 call 0.422105   25-delta call strike 1.313659
spot_pa    delta of 1.25 call 0.388985   25-delta call strike 1.306080
forward_pa delta of 1.25 call 0.391914   25-delta call strike 1.306924
ATM forward 1.218136
ATM dns     1.224731
ATM dns_pa  1.211575
symmetry residual 0.0e+00
```

| Function | Returns |
|---|---|
| `garman_kohlhagen(spot, strike, t, rd, rf, sigma, kind="call")` | Option price in domestic currency per unit of foreign notional. |
| `fx_delta(spot, strike, t, rd, rf, sigma, kind="call", *, convention="spot")` | Delta in the convention `"spot"`, `"forward"`, `"spot_pa"` or `"forward_pa"`. |
| `fx_strike_from_delta(delta, spot, t, rd, rf, sigma, kind="call", *, convention="spot")` | Strike with that delta. `delta` is negative for a put. |
| `fx_atm_strike(spot, t, rd, rf, sigma, *, convention="dns")` | ATM strike: `"forward"`, `"spot"`, `"dns"` or `"dns_pa"`. |
| `fx_forward(spot, t, rd, rf, *, compounding="continuous")` | Covered-interest-parity forward; `compounding="simple"` uses `S (1 + rd t) / (1 + rf t)`. |
| `fx_forward_points(spot, t, rd, rf, *, compounding="continuous", pip=1e-4)` | `(F - S) / pip`. |
| `foreign_domestic_symmetry(spot, strike, t, rd, rf, sigma, kind="call")` | `FDSymmetry(domestic_view, foreign_view, residual)`: the same option priced from both currencies. |

**Pitfalls.**

- State the quotation first. `spot` is domestic per foreign. `rd` belongs to the currency in which the price is expressed, `rf` to the currency being bought or sold. Swapping them changes the sign of the forward points.
- Markets differ in which of the four deltas they quote. The module does not choose for you; pass the convention of your quote.
- A premium-adjusted call delta is not monotone in the strike. It rises to a maximum and falls. `fx_strike_from_delta` returns the strike above the maximum (the higher of the two strikes with that delta) and raises `ValueError` for a delta above the maximum. A premium-adjusted put delta can be below -1.
- `fx_forward` with `compounding="simple"` uses one year fraction for both rates. Convert a rate quoted on another day-count basis first.
- `foreign_domestic_symmetry` is a consistency check of inputs, not a market check: `residual` is rounding error for any valid input. Use `foreign_view` to compare with a number computed in the other currency.

**Validation.** `garman_kohlhagen` equals `bs_price` with `q = rf` exactly and agrees with QuantLib 1.44 `AnalyticEuropeanEngine` (foreign rate as the dividend curve) to `1e-14` for a call and a put. Put-call parity holds to `1e-14`. The spot delta agrees with a central finite difference to `1e-8`; the premium-adjusted deltas equal the delta minus the premium in foreign currency to `1e-14`. Delta to strike to delta returns the input to `1e-10` for all four conventions, calls and puts, at three volatility and tenor pairs. The delta-neutral strikes give a zero straddle delta to `1e-14`. The forward equals a hand calculation (`0.62 e^(0.04) = 0.6453027`) and `forward_price` with the foreign rate as the yield.

## FX smile from ATM, risk reversal and butterfly

**When to use it.** You have the three standard broker quotes for one expiry and want the three strikes with their volatilities, and a volatility for a strike in between.

```text
simple broker convention (smile strangle):
vol_call = ATM + BF + RR/2        vol_put = ATM + BF - RR/2
interpolation: D = forward call delta N(d1(K, vol)); Q = parabola through the three (D_i, vol_i);
               vol(K) solves vol = Q(N(d1(K, vol)))
forward deltas with the delta-neutral ATM, 25 delta: the pillars are (0.25, ATM + BF + RR/2), (0.5, ATM),
(0.75, ATM + BF - RR/2), and the parabola through them is Q(D) = ATM - 2 RR (D - 0.5) + 16 BF (D - 0.5)^2
```

```python
from vietquant.derivatives.fx import fx_smile, fx_smile_vol

# ATM 10%, 25-delta risk reversal -1.5%, 25-delta butterfly 0.4%
smile = fx_smile(1.2000, 0.75, 0.03, 0.01, 0.10, -0.015, 0.004)
print(f"put  {smile.k_put:.6f}  vol {smile.vol_put:.4f}")
print(f"ATM  {smile.k_atm:.6f}  vol {smile.vol_atm:.4f}")
print(f"call {smile.k_call:.6f}  vol {smile.vol_call:.4f}")
for strike in (1.16, 1.20, 1.25, 1.28):
    print(f"vol at {strike:.2f}  {fx_smile_vol(smile, strike):.6f}")
```

```text
put  1.147315  vol 0.1115
ATM  1.222712  vol 0.1000
call 1.292641  vol 0.0965
vol at 1.16  0.109412
vol at 1.20  0.103007
vol at 1.25  0.097561
vol at 1.28  0.096520
```

| Function | Returns |
|---|---|
| `fx_smile(spot, t, rd, rf, atm_vol, risk_reversal, butterfly, *, delta=0.25, delta_convention="spot", atm_convention="dns")` | `FXSmile(forward, t, delta, k_put, k_atm, k_call, vol_put, vol_atm, vol_call)`. |
| `fx_smile_vol(smile, strike, *, extrapolate=False)` | Volatility at `strike`, quadratic in forward call delta through the three pillars. |

**Pitfalls.**

- This is the **simple broker convention**: the butterfly is read as a smile strangle, `BF = (vol_call + vol_put)/2 - ATM`. The interbank butterfly is a market strangle: one volatility `ATM + BF` prices both wings, and the smile wing vols must be calibrated so that the strangle value matches. The two agree when the risk reversal is zero and differ by more as it grows. This module does not do that calibration.
- The risk reversal is `vol_call - vol_put`. Check the sign convention of your source.
- `fx_smile_vol` refuses a strike outside the wing pillars unless `extrapolate=True`. Outside them the same parabola is used. The delta stays between 0 and 1, so the volatility stays bounded, but nothing was quoted there.
- Three points and a parabola in delta do not guarantee a smile free of butterfly arbitrage. Check with `vietquant.derivatives.smile` if you price digitals or densities from it.

**Validation.** The wing vols return the quoted risk reversal and butterfly to `1e-15`. Each wing strike has a delta of 0.25 in size at its own volatility, to `1e-10`, in all four conventions. The interpolation reproduces the three pillars to `1e-12`, also on 1,500 seeded random smiles (half with zero risk reversal) across the four delta and three ATM conventions. For forward deltas and the delta-neutral ATM it equals the parabola `ATM - 2 RR (D - 0.5) + 16 BF (D - 0.5)^2`, worked out by hand from the three pillars, to `1e-12` at five strikes. No outside library was used for the smile, and the market-strangle convention was not checked.

## Quanto options

**When to use it.** A foreign asset whose payoff is converted to domestic currency at a rate fixed in advance, so the holder has no exchange-rate exposure on the payoff. The price still depends on the correlation between the asset and the exchange rate.

```text
quanto forward F_q = S e^((r_foreign - q - rho sigma sigma_fx) t)
price = fixed_rate e^(-r_domestic t) phi [F_q N(phi d1) - K N(phi d2)],  d1 = (ln(F_q/K) + sigma^2 t/2) / (sigma sqrt(t))
```

```python
from vietquant.derivatives.fx import quanto_forward, quanto_option

# foreign stock 100, strike 105, T=0.5, domestic rate 8%, foreign rate 5%, yield 4%,
# stock vol 20%, FX vol 10%, correlation 0.3, payoff converted at 1.5
print(f"quanto forward {quanto_forward(100.0, 0.5, 0.05, 0.2, 0.1, 0.3, 0.04):.6f}")
print(f"plain forward  {quanto_forward(100.0, 0.5, 0.05, 0.2, 0.1, 0.0, 0.04):.6f}")
price = quanto_option(100.0, 105.0, 0.5, 0.08, 0.05, 0.2, 0.1, 0.3, 0.04, fixed_rate=1.5)
print(f"quanto call    {price:.4f}")
```

```text
quanto forward 100.200200
plain forward  100.501252
quanto call    5.3280
```

| Function | Returns |
|---|---|
| `quanto_forward(s, t, r_foreign, sigma, sigma_fx, rho, q=0)` | Expected asset price under the domestic pricing measure. |
| `quanto_option(s, k, t, r_domestic, r_foreign, sigma, sigma_fx, rho, q=0, kind="call", *, fixed_rate=1)` | Price in domestic currency of `fixed_rate * max(S_t - k, 0)` (call). |

**Pitfalls.**

- `rho` is the correlation between the asset's return and the return of the exchange rate quoted as **domestic per foreign**. With the rate quoted the other way the sign flips. A wrong sign moves the forward in the wrong direction.
- `s` and `k` are in foreign currency; the result is in domestic currency.
- The correlation and the FX volatility are assumed constant. Neither is observable for the option's life.

**Validation.** Four prices (call and put, correlation 0.3 and -0.3) agree with QuantLib 1.44 `QuantoEuropeanEngine` to `1e-12`, which also fixes the sign convention of `rho`. With `rho = 0` or `sigma_fx = 0` the price equals `bs_price` at the foreign carry to `1e-12`. A Monte Carlo that prices the same cash flow from the foreign investor's side, with no quanto drift put in by hand, gives 5.320 against 5.328 with a standard error of 0.028 (100,000 antithetic paths).

## Forward and futures prices

**When to use it.** The price at which a forward or futures contract is fair given the spot, the financing rate and what the asset pays or costs to hold; the rate or yield implied by an observed futures price; the value of a forward agreed earlier.

```text
continuous: F = S e^((r - q + u - y) t)     q income yield, u storage rate, y convenience yield
discrete:   F = (S - I + U) e^(r t)         I = PV of income, U = PV of storage costs
implied repo rate      r = ln(F/S)/t + q
implied dividend yield q = r - ln(F/S)/t
value of a long forward struck at K:  f = (F - K) e^(-r t)
basis = F - S;  carry = (F/S - 1)/t (simple), (F/S)^(1/t) - 1 (compound), ln(F/S)/t (continuous)
```

```python
from vietquant.derivatives.forwards import (
    annualised_carry, basis, forward_price, forward_price_discrete, forward_value,
    implied_dividend_yield, implied_repo_rate, index_futures_fair_value,
)

# bond at 900, coupon 40 in 4 months (rate 3%), 9-month forward (rate 4%)
bond = forward_price_discrete(900.0, 0.75, 0.04, [(4 / 12, 40.0)], dividend_rates=[0.03])
print(f"bond forward {bond:.2f}")
# index 1300, r = 5%, dividend yield 1%, 3 months
fut = forward_price(1300.0, 0.25, 0.05, 0.01)
print(f"index future {fut:.2f}   basis {basis(1300.0, fut):.2f}")
print(f"carry {annualised_carry(1300.0, fut, 0.25):.6f}")
print(f"implied repo {implied_repo_rate(1300.0, fut, 0.25, 0.01):.6f}")
print(f"implied yield {implied_dividend_yield(1300.0, fut, 0.25, 0.05):.6f}")
# commodity at 450, storage 2 paid in one year, r = 7%
print(f"commodity future {forward_price_discrete(450.0, 1.0, 0.07, storage_costs=[(1.0, 2.0)]):.2f}")
# long forward struck at 24, spot 25, 6 months, r = 10%
print(f"forward value {forward_value(forward_price(25.0, 0.5, 0.10), 24.0, 0.5, 0.10):.2f}")
# dividends in index points
res = index_futures_fair_value(1300.0, 0.25, 0.05, [(0.05, 2.0), (0.12, 1.5), (0.20, 3.1)])
print(f"fair {res.fair_value:.4f}  dividend PV {res.dividend_pv:.4f}  yield {res.implied_yield:.6f}")
```

```text
bond forward 886.60
index future 1313.07   basis 13.07
carry 0.040201
implied repo 0.050000
implied yield 0.010000
commodity future 484.63
forward value 2.17
fair 1309.7143  dividend PV 6.5552  yield 0.020221
```

| Function | Returns |
|---|---|
| `forward_price(spot, t, r, q=0, *, storage=0, convenience=0)` | Fair price with continuous carry. |
| `forward_price_discrete(spot, t, r, dividends=(), *, storage_costs=(), dividend_rates=None)` | Fair price with `(time, amount)` cash flows. |
| `index_futures_fair_value(index, t, r, dividends=())` | `IndexFairValue(fair_value, dividend_pv, implied_yield, basis, carry)` from dividends in index points. |
| `implied_repo_rate(spot, futures, t, q=0, *, dividends=())` | Financing rate at which `futures` is fair. |
| `implied_dividend_yield(spot, futures, t, r)` | Continuous yield at which `futures` is fair. |
| `basis(spot, futures)` | `futures - spot`. |
| `annualised_carry(spot, futures, t, *, compounding="simple")` | The basis as an annual rate. |
| `forward_value(forward, delivery, t, r, *, position="long")` | Value today of a forward with delivery price `delivery`. |

**Pitfalls.**

- Forward and futures prices are equal when interest rates are deterministic, and every function here treats them as equal. With random rates that are correlated with the underlying, daily settlement makes the futures price differ from the forward price. There is no convexity adjustment in this module.
- The basis here is `futures - spot`, the sign of `fund.relative_value.annualised_basis`. Some texts use `spot - futures`.
- `annualised_carry` takes `t` in years. `fund.relative_value.annualised_basis` takes days and a day count; the two agree when `t = days / day_count`.
- Dividends are dated by when the holder receives the cash and discounted at `r` unless `dividend_rates` gives a rate per date. For an index, pass index points (cash dividend times weight, summed), not a yield. Using ex-dates as cash dates is a small approximation.
- `forward_value` is for forwards. A futures position is settled daily and has no accumulated value.
- An implied repo rate or dividend yield carries every error of its inputs: a stale spot, a wrong expiry or a missing dividend shows up in it.

**Validation.** Seven textbook-style cases are checked against hand calculations written out in the test comments: `40 e^(0.0125) = 40.50314`, `930 e^(0.02) = 948.7872`, `(900 - 40 e^(-0.01)) e^(0.03) = 886.6010`, `25 e^((0.10 - 2 ln 1.02) / 2) = 25.76645`, `1300 e^(0.01) = 1313.065`, `(450 + 2 e^(-0.07)) e^(0.07) = 484.6287` and the forward value `(26.28178 - 24) e^(-0.05) = 2.170494`. The implied repo rate returns the input rate to `1e-12` with cash dividends and `1e-13` without; the implied yield to `1e-13`. `annualised_carry` equals `annualised_basis` to `1e-13` for simple and compound, with 365 and 360 day counts. The index fair value equals `(index - PV) e^(rt)` computed by hand to `1e-10`. No outside library was used for this module.

## Arbitrage bounds

**When to use it.** With transaction costs and a gap between borrowing and lending rates there is no single fair price, only a band. Inside the band neither a cash-and-carry nor a reverse cash-and-carry locks in a profit.

```text
upper = S (1 + c_s) e^((borrow_rate - q) t) / (1 - c_f)                 cash and carry
lower = S (1 - c_s) e^((lend_rate - q - short_fee) t) / (1 + c_f)       reverse cash and carry
```

```python
from vietquant.derivatives.forwards import arbitrage_bounds, forward_price

# borrow at 6%, lend at 4%, yield 2%, 20 bp to trade the asset, 5 bp on the future,
# 1% a year to borrow the asset for the short side
band = arbitrage_bounds(
    100.0, 0.5, 0.06, 0.04, 0.02, spot_cost=0.002, futures_cost=0.0005, short_fee=0.01
)
print(f"lower {band.lower:.4f}   upper {band.upper:.4f}   mid {band.mid_fair:.4f}")
flat = arbitrage_bounds(100.0, 0.5, 0.05, 0.05, 0.02)
print(f"no frictions {flat.lower:.4f} {flat.upper:.4f}   fair {forward_price(100.0, 0.5, 0.05, 0.02):.4f}")
```

```text
lower 100.2501   upper 102.2753   mid 101.5113
no frictions 101.5113 101.5113   fair 101.5113
```

| Function | Returns |
|---|---|
| `arbitrage_bounds(spot, t, borrow_rate, lend_rate, q=0, *, spot_cost=0, futures_cost=0, short_fee=0)` | `ArbitrageBounds(lower, upper, mid_fair)`. Costs are one-way fractions of price. |

**Pitfalls.**

- Costs are counted once: when the asset is traded today and when the future is delivered. A position closed early by trading both legs again pays them twice, so the real band is wider.
- The lower bound needs a short sale of the asset. Where the asset cannot be shorted, only investors who already hold it can enforce the lower bound (by selling it and buying the future), and the future can stay below it.
- Margin on the future, taxes, dividend uncertainty and the price impact of a basket trade are not in the formula.
- A futures price outside the band is a statement about these inputs, not evidence of a tradable profit.

**Validation.** The test builds both trades cash flow by cash flow and checks that the profit is zero at each bound to `1e-12`. With equal rates and no costs both bounds equal `forward_price` to `1e-12`. Larger costs widen the band on both sides.

## Vietnam notes

The inputs below are made up for illustration. They are not market data and not a view on any contract.

For VN30 index futures, `vietquant.markets.vn` records the contract terms this repository uses, with their sources: a multiplier of 100,000 VND per index point and a tick of 0.1 point. The same module records that short selling of stocks is not allowed. In the model above that matters for one side of the band: the reverse cash-and-carry needs a short position in the basket, so under a no-short-selling rule the formula's `lower` is not a bound that an arbitrageur without the basket can enforce. Nothing else about the VN30 contract or its market is asserted here.

The currency example takes a rate expressed as VND per one USD, so in the module's terms VND is the domestic currency: `rd` is the VND rate and `rf` the USD rate. It uses `compounding="simple"`; pass rates that are simple rates on the same year fraction.

```python
from vietquant.derivatives.forwards import annualised_carry, index_futures_fair_value
from vietquant.derivatives.fx import fx_forward, fx_forward_points

# Made-up inputs, for illustration only: index 1,300.0, 45 days to expiry, financing 4.5%,
# 3.2 index points of dividends going ex in 20 days
t = 45 / 365
res = index_futures_fair_value(1300.0, t, 0.045, [(20 / 365, 3.2)])
print(f"fair value {res.fair_value:.2f}   fair basis {res.basis:.2f} points")
print(f"dividend PV {res.dividend_pv:.2f} points   implied yield {res.implied_yield:.4%}")
# an observed futures price of 1,298.0 (also made up) against that fair value
print(f"observed carry {annualised_carry(1300.0, 1298.0, t):.4%}   fair carry {res.carry:.4%}")
print(f"gap in VND per contract {(1298.0 - res.fair_value) * 100_000:,.0f}")

# Made-up inputs: USD/VND spot 25,000, 6-month simple rates 4.5% (VND) and 4.0% (USD)
fwd = fx_forward(25_000.0, 0.5, 0.045, 0.040, compounding="simple")
pts = fx_forward_points(25_000.0, 0.5, 0.045, 0.040, compounding="simple", pip=1.0)
print(f"USD/VND 6-month forward {fwd:,.2f}   forward points {pts:.2f} VND")
```

```text
fair value 1304.02   fair basis 4.02 points
dividend PV 3.19 points   implied yield 1.9941%
observed carry -1.2479%   fair carry 2.5098%
gap in VND per contract -602,249
USD/VND 6-month forward 25,061.27   forward points 61.27 VND
```

The interest-parity forward is a model value computed from the spot and the two rates you pass in; it is not a quoted forward. Covered warrants listed in Vietnam have their own module, `vietquant.markets.vn_cw`; nothing on this page is a covered-warrant formula.

## Limits

- Constant volatility, constant rates, lognormal spot. No smile, no term structure of volatility, no jumps, no stochastic rates.
- European exercise only. No American, Bermudan or callable features.
- Single barriers only, monitored continuously or through the first-order discrete correction. No double barriers, partial-time barriers, Parisian features or barrier windows.
- Lookbacks are continuously monitored. Asians are continuously averaged and priced by a two-moment approximation with no error bound; the four-moment Turnbull-Wakeman expansion and the Curran, Vecer and PDE methods are not implemented.
- `kirk_spread` is an approximation and needs `k >= 0`. No baskets of more than two assets.
- `greeks` is finite differences. It is not reliable at kinks and it does not return cross-Greeks (vanna, volga).
- The FX smile is three points in the simple broker convention. The market-strangle butterfly, vanna-volga, 10-delta quotes and arbitrage checks are not implemented.
- Forward pricing has no day counts, calendars, settlement lags, margin financing, taxes or futures convexity adjustment, and one zero rate per cash flow at most.
- No function reads market data, and no output is a tradable price.

## References

- Reiner, E. and Rubinstein, M. (1991). Breaking down the barriers. *Risk*.
- Reiner, E. and Rubinstein, M. (1991). Unscrambling the binary code. *Risk*.
- Broadie, M., Glasserman, P. and Kou, S. (1997). A continuity correction for discrete barrier options. *Mathematical Finance* 7(4), 325-349. doi:10.1111/1467-9965.00035
- Broadie, M., Glasserman, P. and Kou, S. (1999). Connecting discrete and continuous path-dependent options. *Finance and Stochastics* 3(1), 55-82. doi:10.1007/s007800050052
- Goldman, M. B., Sosin, H. B. and Gatto, M. A. (1979). Path dependent options: buy at the low, sell at the high. *Journal of Finance* 34(5), 1111-1127. doi:10.1111/j.1540-6261.1979.tb00059.x
- Conze, A. and Viswanathan (1991). Path dependent options: the case of lookback options. *Journal of Finance* 46(5), 1893-1907. doi:10.1111/j.1540-6261.1991.tb04648.x
- Turnbull, S. M. and Wakeman, L. M. (1991). A quick algorithm for pricing European average options. *Journal of Financial and Quantitative Analysis* 26(3). doi:10.2307/2331213
- Levy, E. (1992). Pricing European average rate currency options. *Journal of International Money and Finance* 11(5), 474-491. doi:10.1016/0261-5606(92)90013-N
- Rubinstein, M. (1991). Options for the undecided. *Risk*.
- Rubinstein, M. (1991). Pay now, choose later. *Risk*.
- Margrabe, W. (1978). The value of an option to exchange one asset for another. *Journal of Finance* 33(1), 177-186. doi:10.1111/j.1540-6261.1978.tb03397.x
- Kirk, E. (1995). Correlation in the energy markets. In *Managing Energy Price Risk*, Risk Publications.
- Garman, M. B. and Kohlhagen, S. W. (1983). Foreign currency option values. *Journal of International Money and Finance* 2(3), 231-237. doi:10.1016/S0261-5606(83)80001-1
- Reiswich, D. and Wystup, U. (2010). A guide to FX options quoting conventions. *Journal of Derivatives* 18(2), 58-68. doi:10.3905/jod.2010.18.2.058
- Malz, A. M. (1997). Estimating the probability distribution of the future exchange rate from option prices. *Journal of Derivatives* 5(2), 18-36. doi:10.3905/jod.1997.407988
- Clark, I. J. (2011). *Foreign Exchange Option Pricing: A Practitioner's Guide*. Wiley.
- Reiner, E. (1992). Quanto mechanics. *Risk*.
- Cox, J. C., Ingersoll, J. E. and Ross, S. A. (1981). The relation between forward prices and futures prices. *Journal of Financial Economics* 9(4), 321-346. doi:10.1016/0304-405X(81)90002-7
- Cornell, B. and French, K. R. (1983). The pricing of stock index futures. *Journal of Futures Markets* 3(1), 1-14. doi:10.1002/fut.3990030102
- MacKinlay, A. C. and Ramaswamy, K. (1988). Index-futures arbitrage and the behavior of stock index futures prices. *Review of Financial Studies* 1(2), 137-158. doi:10.1093/rfs/1.2.137
- Haug, E. G. (2007). *The Complete Guide to Option Pricing Formulas*. McGraw-Hill.
- Hull, J. C. *Options, Futures, and Other Derivatives*. Pearson.

The journal entries with a DOI were checked against Crossref (title, journal, volume, issue, year). The *Risk* magazine entries, the Kirk chapter and the two textbooks are listed by author, year and title only; their volume, page, edition and chapter numbers were not checked. The books and papers are the sources of the formulas; no number on this page is quoted from them.
