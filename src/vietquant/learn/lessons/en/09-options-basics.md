---
id: options_basics
title: Options basics
summary: Calls, puts, Black-Scholes, put-call parity, delta and implied volatility, plus VN30 futures.
exercises: bs_call_price, bs_put_price, bs_delta, put_call_parity, implied_volatility, vn30f_net_pnl
---
## What you will be able to do

- Price a European option with Black-Scholes and check put-call parity.
- Read delta, and recover implied volatility from a price.
- Compute the net result of a VN30 futures trade.

## Payoffs and the model

A **call** pays `max(S - K, 0)` at expiry and a **put** pays `max(K - S, 0)`. Black-Scholes
prices a European option from spot `S`, strike `K`, time to expiry `T` in years, rate `r`,
dividend yield `q` and volatility `σ`, assuming a lognormal price with constant volatility. The
real world has jumps and a volatility smile, so treat the price as a model value.

```python
import math

from vietquant.derivatives.pricing import bs_delta, bs_price, implied_vol

s, k, t, r, sigma = 100.0, 100.0, 0.5, 0.03, 0.20
call = bs_price(s, k, t, r, sigma)
put = bs_price(s, k, t, r, sigma, kind="put")
print(f"call {call:.4f}, put {put:.4f}")
print(f"call - put = {call - put:.4f}, S - K·e^(-rT) = {s - k * math.exp(-r * t):.4f}")
print(f"call delta {bs_delta(s, k, t, r, sigma):.4f}")
print(f"implied volatility from the call price: {implied_vol(call, s, k, t, r):.4f}")
```

```output
call 6.3710, put 4.8822
call - put = 1.4888, S - K·e^(-rT) = 1.4888
call delta 0.5702
implied volatility from the call price: 0.2000
```

- **Put-call parity:** `C - P = S e^{-qT} - K e^{-rT}` holds for European options with no
  arbitrage, whatever the volatility. If a quoted pair breaks it by more than costs, check the
  inputs first.
- **Delta** is the price change per unit change in spot (about 0.57 here); a call's delta is
  between 0 and 1, a put's between -1 and 0.
- **Implied volatility** is the `σ` that makes the model price equal the market price. Comparing it
  with realised volatility is the usual sanity check.

## Vietnam

VietQuant's Vietnamese market profiles cover **covered warrants** (`vietquant.markets.vn_cw`) and
**VN30 futures** (VN30F), not exchange-listed stock options. VN30F pays 100,000 VND per index
point, marks to market daily, and the net result of a trade is points times the multiplier minus
costs:

```bash
vietquant training sample vn30f_net_pnl --seed 1 --lang en
```

Leverage works in both directions: a margin of about 17% of the contract value means a 6%
move in the index is a 35% move in the margin. The price limit of ±7% from the reference price
caps a one-day move, not a multi-day loss.

Do the exercises: `vietquant learn exercise options_basics`.
