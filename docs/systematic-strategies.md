# Systematic strategies: signals, strategies, factors and relative value

Four modules supply the research side of a fund:

- `vietquant.fund.signals`: pure, causal functions from a **return panel** to per-date weights (time-series momentum, trend, cross-sectional momentum, carry, value, risk parity, volatility management) and a weight backtest.
- `vietquant.fund.strategies`: the same maths wrapped as engine strategies, registered by name so a fund spec can use them.
- `vietquant.fund.factors`: Fama–French 2x3 factors, Carhart momentum, quality-minus-junk, betting-against-beta and generic sorts from a characteristics panel.
- `vietquant.fund.relative_value`: variance swaps and the volatility risk premium, merger arbitrage, and crypto perpetual funding and basis trades.

All are standard-library Python. These are textbook rules from the literature (cited below), applied to synthetic data in the examples: a worked example shows the code runs and what it returns, not that a rule earns money.

## Conventions

A **panel** is `dict[str, list[float | None]]` of simple periodic returns on one shared timeline, `None` = no observation. Weights are `dict[str, float]` per date. Weights decided at the close of `t` earn the return of `t + 1`, in both the pure backtest and the engine. Every function documents what it needs from the past and is covered by a perturbation test (changing data after `t` must not change the output at `t`); whole-sample choices are labelled as look-ahead in the docstring.

Use **excess** returns for futures, FX and swaps; the functions do not add financing. A window that contains a `None` gives `None`, so forward-fill or drop days where a member is closed before building a panel (crypto trades seven days, futures five).

## Signals

```python
import math
from datetime import date

from vietquant.fund.data import synthetic_global_universe
from vietquant.fund.signals import backtest_weights, fx_carry, futures_carry, tsmom_weights

u = synthetic_global_universe(5, date(2022, 1, 3), 420, ("ES", "ZN", "GC", "6E"))
rows = [i for i, r in enumerate(u.returns["ES"]) if r is not None]        # weekdays only
panel = {s: [u.returns[s][i] for i in rows] for s in ("ES", "ZN", "GC", "6E")}
weights = tsmom_weights(panel, lookback=60, vol_target=0.15)               # one dict per date
print(len(rows), "weekday returns; last weights", {k: round(v, 3) for k, v in weights[-1].items()})
bt = backtest_weights(panel, weights, cost_bps=1.0)
print("net cumulative return", round(math.prod(1 + r for r in bt.returns), 4), "| turnover sum", round(sum(bt.turnover), 2))
print("futures carry (S=100, F=98, 365 days):", round(futures_carry(100, 98, 365), 6))
print("FX carry (S=1.10, USD 5%, EUR 4%):    ", round(fx_carry(1.10, 0.05, 0.04), 6))
```

```text
299 weekday returns; last weights {'ES': 0.267, 'ZN': -0.672, 'GC': -0.331, '6E': 0.547}
net cumulative return 1.0068 | turnover sum 59.25
futures carry (S=100, F=98, 365 days): 0.020408
FX carry (S=1.10, USD 5%, EUR 4%):     -0.009524
```

```
EWMA vol (MOP 2012)  sigma_t = sqrt(261 * sum_i w_i (r_{t-i} - rbar)^2),  w_i ~ delta^i,
                     delta = com / (1 + com), com = 60 (delta = 60/61); index t uses returns through t
TSMOM                w_i = sign(R_{t-L..t}) * vol_target / sigma_i / N      (N = active instruments)
Trend (HOP 2017)     signal = mean over 1, 3, 12 months of sign(R_k);  raw_i = signal_i / sigma_i / N;
                     scaled so the BOOK's ex-ante vol (EWMA covariance) is the target
                     (target="portfolio"; target="instrument" sizes each market alone, MOP style)
Rank weights         w = k (z - mean z),  k = gross / sum |z - mean z|           (Frazzini-Pedersen 2014)
Carry (KMPV 2018)    futures C = (S - F) / F;  FX long-foreign C = (S - F) / F = (r_for - r_dom)/(1 + r_dom)
Value (AMP 2013)     ln(mean price 4.5-5.5y ago / price now), ranked (non-equity)
Risk parity          inverse vol w ~ 1/sigma, or ERC (w_i (Sigma w)_i equal); leverage min(cap, target / sigma_p)
Vol management       f_{t+1}^s = (c / var_t) f_{t+1}   (Moreira-Muir 2017); calibration="insample" is LOOK-AHEAD
```

Ten independent 20 %-volatility markets give about 10 % realised book volatility with the default portfolio-level target, but only about 2 to 3 % if each is sized to 10 % / N on its own.

## Registered strategies

| Name | Class | Idea |
|---|---|---|
| `tsmom` | `TimeSeriesMomentum` | sign of the trailing return per instrument at a volatility target (default 252 days, 40 %) |
| `trend_following` | `TrendFollowing` | multi-lookback trend at a portfolio volatility target (default lookbacks 21, 63, 252; 10 %) |
| `xs_momentum_ls` | `CrossSectionalMomentumLS` | dollar-neutral 12-1 rank-centred momentum (`skip=21`) |
| `carry` | `CarryStrategy` | long high carry, short low carry from a supplied mapping, a dated mapping or a macro series |
| `risk_parity_vol_target` | `RiskParityVolTarget` | inverse-vol or ERC long book at a volatility target with a leverage cap |

They derive from one base that gathers a return panel from the bars, calls the pure signal function, and rebalances through `Context.rebalance` every `rebalance_every` bars. Use them from a fund spec (`"strategy": {"name": "tsmom", "params": {...}}`), a lab backtest config, or in Python:

```python
from vietquant.backtest.strategy import build_strategy

print(sorted(n for n in ("tsmom", "trend_following", "xs_momentum_ls", "carry", "risk_parity_vol_target")
             if build_strategy(n, {"carry": {"ES": 0.01}} if n == "carry" else {}) is not None))
```

```text
['carry', 'risk_parity_vol_target', 'trend_following', 'tsmom', 'xs_momentum_ls']
```

Pitfalls of the engine versions:

- Engine strategies need synchronous bars and recompute over the whole history at every rebalance (O(T) each); keep monthly rebalancing for long runs.
- Orders fill at the next bar's open. The engine equals `backtest_weights` only when each open equals the previous close (the parity tests use `gap_noise=0`); on real bars the overnight gap between the decision close and the next open is missed.
- `rebalance_every > 1` lets positions drift between rebalances; `backtest_weights` models this with `None` entries (hold units).
- Financing in `backtest_weights` is an annual rate on net exposure above 100 % of equity; leave 0 for margined futures, FX and perps, whose financing sits in the excess return.
- The engine is single-currency: every instrument must be USD quoted. `USD/JPY` is refused in a USD account; use `6J`.

## Cross-sectional factors

`vietquant.fund.factors` builds Fama–French 2x3 factors (SMB, HML, RMW, CMA), Carhart momentum (UMD), a quality-minus-junk composite (QMJ), Frazzini–Pedersen betting-against-beta (BAB) and generic quantile sorts from a `CharacteristicsPanel(dates, returns, market_cap, book_to_market, operating_profitability, investment, exchange)`.

Timing: `returns[a][i]` is the return over the period ending at `dates[i]`; characteristics at `j` are known at `dates[j]`; the portfolio held over the period ending at `i` is formed at `f < i` (`f = i - 1` monthly, or the last June date before `i` with `rebalance="june"`). The factor series is causal and `None` until a portfolio exists. Point-in-time discipline is the caller's job: June market equity, book equity of the fiscal year ending the previous calendar year, delisted names kept until delisting with their delisting return (a `None` return drops a member, which is not a zero return).

```python
import datetime as dt
import random
import statistics

from vietquant.fund.factors import CharacteristicsPanel, bab_portfolio, fama_french_factors

rng = random.Random(1)
n, names = 120, [f"S{k:03d}" for k in range(300)]
dates = [dt.date(2000 + m // 12, m % 12 + 1, 28) for m in range(n)]
bm = {a: rng.uniform(0.2, 2.0) for a in names}
cap = {a: math.exp(rng.gauss(5, 1)) for a in names}
ret = {a: [0.004 + 0.003 * (bm[a] - 1.1) + rng.gauss(0, 0.04) for _ in range(n)] for a in names}
panel_ff = CharacteristicsPanel(
    dates, ret,
    {a: [cap[a]] * n for a in names},
    book_to_market={a: [bm[a]] * n for a in names},
    exchange={a: ["NYSE" if k % 2 == 0 else "NASDAQ"] * n for k, a in enumerate(names)},
)
ff = fama_french_factors(panel_ff, factors=("HML",), rebalance="june")
hml = [x for x in ff.factors["HML"] if x is not None]
print(len(hml), f"HML observations, mean {statistics.fmean(hml):.4%} per month (a premium planted in the data)")
p = bab_portfolio({"L": 0.7, "M": 1.05, "H": 1.4})
print("BAB weights: long", p.long, "short", p.short, "ex-ante beta", p.ex_ante_beta)
```

```text
114 HML observations, mean 0.4256% per month (a premium planted in the data)
BAB weights: long {'L': 1.4285714285714286} short {'H': 0.7142857142857143} ex-ante beta 0.0
```

```
2x3 sort (independent): size = median of NYSE market cap; characteristic Low if x <= 30th NYSE percentile,
                        High if x > 70th, else Mid (type-7 percentiles); value weights drift with realised returns
SMB = mean(S/Low,S/Mid,S/High) - mean(B/Low,B/Mid,B/High)
HML = 1/2(S/High + B/High) - 1/2(S/Low + B/Low)       RMW on operating profitability, CMA on investment (low = conservative)
UMD = 1/2(S/Up + B/Up) - 1/2(S/Down + B/Down)          on compounded r[j-11 .. j-1]  (12-2)
BAB: beta_ts = rho * sigma_i / sigma_m  (sigma: 1y daily; rho: 5y, overlapping 3-day);  beta = 0.6 beta_ts + 0.4
     z = rank(beta); k = 2 / sum|z - zbar|; w_H = k (z - zbar)+; w_L = k (z - zbar)-
     BAB = (r_L - rf)/beta_L - (r_H - rf)/beta_H        self-financing, ex-ante beta 0
QMJ: z(x) = (rank - mean rank) / std rank per date; quality = z of the sum of group z's  (components signed higher-is-better)
```

Pitfalls: characteristics must be finite or `None` (NaN raises a `ValueError` naming the offending cell); French-library numbers are not reproducible exactly (CRSP vintage, universe filters and the January 2025 methodology change), so compare by correlation; BAB's window and minimum-observation rules are parameters (`vol_window`, `corr_window`, `min_vol_obs`, `min_corr_obs`, `corr_horizon`), and its legs hold about 1.4x and 0.7x gross leverage so financing and borrow costs matter; ex-ante beta neutrality holds at formation only; French and AQR files are in percent, so convert first; NYSE breakpoints need an exchange flag (with `breakpoints="all"` microcaps dominate the bottom buckets).

Markets: for US equities use NYSE breakpoints, a June rebalance and prior-year book equity. For Vietnam, use HOSE as the breakpoint exchange (`nyse_label="HOSE"`), free-float-adjusted caps and a lower `min_corr_obs` because of thin trading. Futures, FX and crypto have no book values; use `characteristic_sort` or the `momentum_*` helpers on carry, momentum or value characteristics with `weighting="equal"` and `breakpoints="all"`.

## Relative value and event strategies

```python
from vietquant.derivatives.pricing import bs_price
from vietquant.fund.relative_value import (
    annualised_basis, funding_rate, implied_completion_probability,
    variance_swap_fair_strike, variance_swap_payoff,
)

S, T, r, sig = 100.0, 0.5, 0.03, 0.2
strikes = [10 + 0.5 * i for i in range(1181)]
calls = [bs_price(S, k, T, r, sig, 0.0, "call") for k in strikes]
puts = [bs_price(S, k, T, r, sig, 0.0, "put") for k in strikes]
strike = variance_swap_fair_strike(strikes, calls, puts, S * math.exp(r * T), T, r)
print("fair variance strike from flat 20% Black-Scholes options:", round(strike.vol_points, 4), "vol points")
print("variance swap payoff (K=20, RV=25, vega 100,000):", variance_swap_payoff(0.0625, 20.0, vega_notional=100_000))
print("merger arb implied completion probability (U=50, P=47.5, D=35):", round(implied_completion_probability(47.5, 50.0, 35.0), 4))
print("perp funding at a 0.03% premium, annualised:", round(funding_rate(0.0003) * 3 * 365, 4))
print("cash-and-carry basis, 60,000 spot vs 61,500 future over 90 days:", round(annualised_basis(60_000, 61_500, 90), 4))
```

```text
fair variance strike from flat 20% Black-Scholes options: 20.002 vol points
variance swap payoff (K=20, RV=25, vega 100,000): 562500.0
merger arb implied completion probability (U=50, P=47.5, D=35): 0.8333
perp funding at a 0.03% premium, annualised: 0.1095
cash-and-carry basis, 60,000 spot vs 61,500 future over 90 days: 0.1014
```

```
Variance swap (variances annualised decimals, strikes in vol points)
RV      = ppy / N * sum ln(S_i / S_{i-1})^2         (no mean; market convention)
N_var   = vega_notional / (2 K);   payoff = N_var * (10000 * RV - K^2)
K_var   = (2/T) sum_i dK_i / K_i^2 e^{rT} Q(K_i) - (1/T)(F/K0 - 1)^2     Q = OTM option, K0 = first strike <= F
VRP_t   = IV_t^2 - RV[t-h, t]                 (Bollerslev-Tauchen-Zhou 2009; default mode="trailing", known at t)
Merger arbitrage (per target share, long target / short `ratio` acquirer shares)
U = cash + ratio * A0;  gross spread = U / P - 1;  p = (P - D) / (U - D)
completion P&L = U - P;  break P&L = (D - P) + ratio * (A0 - A_break)
Crypto perpetual (Binance USD-M formula of the 2025-09-18 update; positive rate = longs pay shorts)
F = (P + clamp(I - P, -c, +c)) / (8 / N);  I = 0.01% per 8h, c = 0.05%
funding cash flow to a position = -quantity * mark * rate;   basis = (F/S - 1) * 365 / days
```

Pitfalls: realised variance uses log returns and no mean (`demean=True` exists but is not what a confirmation settles on); truncating the strike wings understates the fair strike and coarse spacing overstates it (the error shrinks with spacing squared); the fair strike is exact for continuous diffusions only, and jumps bias it; `variance_risk_premium(mode="realised")` is the ex-post premium and using it as a signal at the earlier date is look-ahead; merger-arbitrage returns resemble a short put, so use `deal_break_pnl` and the all-break figures as stresses, and note the implied probability is risk-neutral and sensitive to `D`; funding is charged on notional at the settlement instant and venue caps, intervals and interest terms change, so check the venue page and annualise with `8760 / interval_hours`, not `3 * 365`, for non-8h contracts.

Markets: variance swaps are OTC (VIX-style replication applies to SPX options; for FX use the forward as `F` and the domestic rate). US stock-consideration deals need the acquirer short, and borrow cost is not modelled. In Vietnam short selling is not practically available, so use cash deals only; there are no listed index options. Binance Vision market data is licensed CC BY-NC-SA with a hedge-fund-tool exclusion and is **not used** here; supply your own data or use the synthetic series.

## Validation

- `tests/test_fund_signals.py`, `test_fund_strategies.py`: hand-computed oracles (leverage 2.0 and 1.0, the sign of a negative return, `delta = 60/61`, rank weights, FX carry -0.95238 %, futures carry +2.0408 %, inverse-vol weights 2/3 and 1/3 at 9.428 % volatility, the volatility-managed identity); EWMA volatility against `pandas 2.3.3` `ewm(com=60).var(bias=True)`, rank weights against `scipy 1.17.1 rankdata`, covariance against `numpy 2.4.6 np.cov`, ERC against a SLSQP solve; `backtest_weights` against an independent dollar-position loop; engine strategies against `backtest_weights` (per-bar difference below 1e-6); perturbation tests for every signal. Those reference libraries are not dependencies; the literal values sit in the tests with a comment naming the call.
- `tests/test_fund_factors.py`: the shrunk beta (1.6 to 1.36), BAB weights (beta 0.7 and 1.4 give long 1.4286, short 0.7143), rank weights, an SMB/HML hand table, the 2x3 sort against a naive loop, and recovery of planted premia.
- `tests/test_fund_relative_value.py`: the payoff 562,500, the flat-volatility strike (error about 8e-6), a Heston check against the closed-form expected variance, the implied probability 0.83333, the funding and basis arithmetic, and the Binance worked example.

## References

- Moskowitz, Ooi, Pedersen (2012), "Time series momentum", *JFE* 104(2):228-250. Hurst, Ooi, Pedersen (2017), *JPM* 44(1):15-29.
- Jegadeesh, Titman (1993), *JF* 48(1):65-91. Frazzini, Pedersen (2014), "Betting against beta", *JFE* 111(1):1-25.
- Koijen, Moskowitz, Pedersen, Vrugt (2018), "Carry", *JFE* 127(2):197-225. Asness, Moskowitz, Pedersen (2013), *JF* 68(3):929-985.
- Maillard, Roncalli, Teiletche (2010), *JPM* 36(4):60-70. Moreira, Muir (2017), *JF* 72(4):1611-1644.
- Fama, French (1993) *JFE* 33(1):3-56; (2015) *JFE* 116(1):1-22. Carhart (1997), *JF* 52(1):57-82. Asness, Frazzini, Pedersen (2019), *Review of Accounting Studies* 24(1):34-112. Novy-Marx, Velikov (2022), *JFE* 143(1):80-106.
- Demeterfi, Derman, Kamal, Zou (1999), *More than you ever wanted to know about volatility swaps*. Bollerslev, Tauchen, Zhou (2009), *RFS* 22(11):4463-4492. Mitchell, Pulvino (2001), *JF* 56(6):2135-2175. Schmeling, Schrimpf, Todorov (2023), *Crypto carry*, BIS Working Paper 1087.

See also: [hedge fund overview](hedge-fund.md), [tutorial 30](tutorials/30-global-hedge-fund.md), [portfolio construction](portfolio.md), [rebalancing](rebalancing.md).
