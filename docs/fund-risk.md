# Fund risk, performance and attribution

Four modules turn a fund's holdings and return series into the numbers an investor or a risk committee reads.

- `vietquant.fund.performance`: smoothing-adjusted and autocorrelation-adjusted Sharpe ratios, drawdown ratios, rolling statistics, a linear clone.
- `vietquant.fund.attribution`: alpha and beta with HAC errors, market-timing regressions, returns-based style analysis, Fung–Hsieh factor regressions, Brinson–Fachler attribution.
- `vietquant.fund.risk`: a position book, exposures, VaR and ES by four methods, factor stress tests, liquidity, limits.
- `vietquant.fund.sizing`: Kelly, drawdown-probability formulas, Grossman–Zhou, the fundamental law and capacity.

All are standard-library Python on `float`; the `Decimal` layer is [fund accounting](fund-accounting.md). Series are `list[float]` of simple periodic returns, oldest first. Examples use seeded synthetic data.

## Return quality

Hedge-fund track records are short, smoothed and fat-tailed, so a plain Sharpe ratio flatters them.

| Need | Function |
|---|---|
| Estimate illiquidity smoothing (Getmansky–Lo–Makarov MA(k) MLE) | `fit_glo` giving `GLOFit.thetas`, `.smoothing_index` |
| Remove smoothing | `glo_unsmooth`, `geltner_unsmooth`, `okunev_white_unsmooth` |
| Sharpe adjusted for serial correlation (Lo 2002) | `lo_sharpe`, `lo_eta`, `lo_sharpe_bootstrap_se` |
| Drawdown ratios | `calmar_36m`, `sterling_ratio`, `burke_ratio`, `pain_ratio`, `cdar`, `drawdown_report` (Ulcer, Martin and Omega come from `vietquant.analytics`) |
| Trailing statistics, HFRI-style monthly table | `rolling_performance`, `monthly_return_table` |
| Alpha and beta with HAC errors, timing | `ols_hac`, `alpha_beta_hac`, `treynor_mazuy`, `henriksson_merton`, `newey_west_lag` |
| Style analysis | `style_analysis`, `rolling_style`, `style_confidence_intervals` |
| Fung–Hsieh seven factors | `fung_hsieh_regression`, `yield_changes`, `credit_spread_changes`, `lookback_straddle_payoff(s)` |
| Brinson–Fachler, multi-period linking | `brinson_fachler`, `link_attribution` (Carino or Menchero) |
| Hasanhodzic–Lo clone | `rolling_clone`, `clone_diagnostics` |

```python
import random

from vietquant.fund.attribution import brinson_fachler, newey_west_lag, ols_hac
from vietquant.fund.performance import drawdown_report, fit_glo, glo_unsmooth, lo_sharpe

rng = random.Random(5)
true = [0.007 + 0.03 * rng.gauss(0, 1) for _ in range(240)]
theta = (0.6, 0.3, 0.1)                       # a smoothing profile we choose
obs = [sum(theta[j] * true[t - j] for j in range(3) if t - j >= 0) for t in range(240)]
fit = fit_glo(obs)
print("true smoothing weights", theta, "| fitted", [round(t, 3) for t in fit.thetas], "| smoothing index", round(fit.smoothing_index, 3))
lo = lo_sharpe(obs, 12)
print("naive Sharpe", round(lo.naive, 3), "| Lo-adjusted", round(lo.annualised, 3), "| se", round(lo.se, 3))
print("Lo Sharpe after unsmoothing", round(lo_sharpe(glo_unsmooth(obs, fit), 12).annualised, 3))
rep = drawdown_report(obs, 12)
print("Calmar", round(rep.calmar, 3), "| Ulcer", round(rep.ulcer_index, 4), "| CDaR95", round(rep.cdar, 4))
mkt = [0.04 * rng.gauss(0, 1) for _ in range(240)]
fund = [0.002 + 0.5 * m + 0.01 * rng.gauss(0, 1) for m in mkt]
res = ols_hac(fund, {"mkt": mkt}, lags=newey_west_lag(240))
print("alpha", round(res.coef("alpha"), 4), "(t", round(res.t("alpha"), 2), ") beta", round(res.coef("mkt"), 3))
b = brinson_fachler({"EQ": 0.6, "FX": 0.4}, {"EQ": 0.5, "FX": 0.5}, {"EQ": 0.10, "FX": 0.02}, {"EQ": 0.08, "FX": 0.03})
print("Brinson allocation/selection/interaction", round(b.allocation, 4), round(b.selection, 4), round(b.interaction, 4), "| active", round(b.active, 4))
```

```text
true smoothing weights (0.6, 0.3, 0.1) | fitted [0.583, 0.332, 0.085] | smoothing index 0.458
naive Sharpe 0.958 | Lo-adjusted 0.703 | se 0.167
Lo Sharpe after unsmoothing 0.675
Calmar 0.407 | Ulcer 0.0596 | CDaR95 0.1551
alpha 0.001 (t 1.43 ) beta 0.478
Brinson allocation/selection/interaction 0.005 0.005 0.003 | active 0.013
```

The generating weights were (0.6, 0.3, 0.1); the maximum-likelihood fit recovers them approximately, and the naive square-root-of-time Sharpe overstates the Lo-adjusted one.

```
Smoothing   R_o[t] = th0 R[t] + th1 R[t-1] + th2 R[t-2], th_j >= 0, sum = 1.  Observed vol = sqrt(xi) * true vol,
            xi = sum th_j^2 (the smoothing index); mean unchanged; SR_true = SR_obs * sqrt(xi)
MLE         demeaned y[t] = e[t] + a1 e[t-1] + a2 e[t-2], a_j >= 0, invertible; th_j = a_j / (1 + a1 + a2); exact
            Gaussian likelihood by a banded LDL' factorisation, O(n) per evaluation
Lo          SR(q) = eta(q) SR,  eta(q) = q / sqrt(q + 2 sum_{k=1}^{q-1} (q-k) rho_k);  i.i.d. gives sqrt(q)
Drawdowns   on compounded wealth.  Calmar = CAGR / maxDD (calmar_36m and drawdown_report: the last 3 years);
            Sterling = (CAGR - rf) / (D + 10%), D = maxDD, or for average_annual the mean maxDD of the last
            3 yearly blocks with the CAGR of those same 3 years;
            Burke = (CAGR - rf) / sqrt(sum D_j^2) over drawdown episodes; Ulcer = sqrt(mean DD^2); Pain = mean DD;
            CDaR_a = mean of the worst (1 - a) share of period drawdowns
HAC         cov = (X'X)^-1 [G0 + sum_l (1 - l/(L+1)) (Gl + Gl')] (X'X)^-1; L explicit; newey_west_lag(T) = floor(4 (T/100)^(2/9)) (preliminary lag of Newey-West 1994)
Timing      Treynor-Mazuy r = a + b m + c m^2;  Henriksson-Merton r = a + b m + c max(0, -m)   (c > 0 is timing)
Style       min_w sum_t (R_t - sum_j w_j F_jt)^2,  sum w = 1,  0 <= w <= 1   (QP via portfolio._qp.solve_qp)
Brinson-F.  allocation (wp - wb)(Rb_i - Rb); selection wb (Rp_i - Rb_i); interaction (wp - wb)(Rp_i - Rb_i)
```

Pitfalls:

- MA(2) identification: many parameter sets share autocovariances. The fit imposes invertibility and `a_j >= 0`. Series with negative autocorrelation have no non-negative smoothing solution, so the fit puts all weight on lag 0 (smoothing index 1). This is what a fund marked daily to liquid futures usually shows.
- Unsmoothing changes volatility, not the mean; both series are returned and nothing is rescaled silently. Geltner on simple returns can go below -100 % when `rho` is large: use log returns.
- Lo's standard error treats the autocorrelations as known; use `lo_sharpe_bootstrap_se` for small samples. With two or three years of monthly data none of these estimates is precise.
- Sterling and Burke have several published definitions; the variant is an argument. The HAC t-statistic depends on the lag, and there is no automatic choice.
- Fung–Hsieh bond and credit factors are *changes* in yield levels, not returns. The factor data are licensed for academic research and are **not bundled**; supply your own series.
- `fit_glo`, `ols_hac` and `style_analysis` are whole-sample (look-ahead if used to trade in-sample); `rolling_style`, `rolling_clone` and `rolling_performance` are causal.
- Brinson weights must sum to 1: model cash and leverage as segments, and use local-currency returns plus a currency segment (the engine has one account currency).

Markets: US equity and crypto funds with daily NAV rarely smooth; monthly funds with illiquid or hard-to-value positions do. Check `smoothing_index` before quoting a Sharpe ratio. Crypto trades 24/7, so use `periods_per_year = 365` (or 12 for monthly NAV) consistently, and match Lo's `q` to the aggregation. A Vietnam fund's monthly series is often under 60 points, too few for the GLO fit; prefer the Geltner estimate or Lo's adjustment with a bootstrap standard error.

## Exposures, VaR and stress

A `PositionBook` is a tuple of `Position(symbol, price, quantity | weight, multiplier, asset_class, currency, fx_rate, sector, country, beta, adv, daily_vol)` and a NAV. A CME contract uses `multiplier` (ES 50 dollars per point) and `quantity` in contracts; FX notional goes in as `quantity * price * fx_rate`.

```python
from vietquant.fund.risk import (
    Limit, Position, PositionBook, evaluate_limits, exposure_report, liquidity_profile,
    risk_contributions, stress_test, value_at_risk,
)
from vietquant.portfolio.risk import FactorModel

rng = random.Random(7)
n = 500
eq = [0.009 * rng.gauss(0, 1) for _ in range(n)]
rates = [0.004 * rng.gauss(0, 1) for _ in range(n)]
panel = {
    "SPY": [x + 0.002 * rng.gauss(0, 1) for x in eq],
    "TLT": [0.6 * x - 0.3 * e + 0.004 * rng.gauss(0, 1) for x, e in zip(rates, eq)],
    "ES": [x + 0.001 * rng.gauss(0, 1) for x in eq],
}
book = PositionBook(
    (
        Position("SPY", 500.0, quantity=600.0, sector="index", adv=8e7, daily_vol=0.009),
        Position("TLT", 90.0, quantity=-1500.0, asset_class="bond_etf", sector="rates", beta=-0.3, adv=3e7, daily_vol=0.007),
        Position("ES", 5000.0, quantity=2.0, multiplier=50.0, asset_class="future", sector="index", adv=1.5e6, daily_vol=0.009),
    ),
    1_000_000.0,
)
e = exposure_report(book)
print(f"leverage {e.leverage:.3f}x, net {e.net_leverage:.3f}x, beta-adjusted net {e.beta_adjusted_net:.3f}x")
for method in ("historical", "parametric", "ewma", "fhs"):
    r = value_at_risk(book, panel, method=method, level=0.99)
    print(f"{method:10} 99% 1-day VaR {r.var:.3%}  ES {r.es:.3%}")
print("component share of volatility:", {k: round(v, 3) for k, v in risk_contributions(book, panel).pct.items()})
model = FactorModel(("SPY", "TLT", "ES"), ("equity", "rates_10y"), (0, 0, 0),
                    ((1, 0), (-0.2, 6.0), (0.9, 0)), ((1e-4, 0), (0, 1e-6)), (1e-5,) * 3, (0.9,) * 3, 500)
for scenario in ("gfc", "covid_2020", "volmageddon_2018", "rates_2022"):
    print(f"stress {scenario:17} {stress_test(book, model, scenario).pnl:+.2%} of NAV")
liq = liquidity_profile(book, participation=0.2)
print(f"slowest position {liq.max_days:.5f} days at 20% of ADV; square-root impact costs {liq.cost_fraction_of_nav:.4%} of NAV")
```

```text
leverage 0.935x, net 0.665x, beta-adjusted net 0.841x
historical 99% 1-day VaR 1.915%  ES 2.020%
parametric 99% 1-day VaR 1.808%  ES 2.072%
ewma       99% 1-day VaR 1.627%  ES 1.864%
fhs        99% 1-day VaR 1.817%  ES 2.107%
component share of volatility: {'SPY': 0.36, 'TLT': 0.052, 'ES': 0.589}
stress gfc               -42.67% of NAV
stress covid_2020        -25.71% of NAV
stress volmageddon_2018  -3.13% of NAV
stress rates_2022        -17.02% of NAV
slowest position 0.00025 days at 20% of ADV; square-root impact costs 0.0019% of NAV
```

The factor model in the example is hand-set (two factors, made-up loadings), so the stress P&L tests the plumbing. `stress_test` applies named historical factor shocks to the book through the model; a market-neutral book has about zero equity beta, so use a model whose factor names match the scenario (or pass `factor_map`). Scenario factors the model lacks are returned in `StressReport.unmapped`, never silently dropped. The `quant_quake_2007` preset has no equity shock and needs a stat-arb factor.

Limits are `Limit(name, kind, bound, scope, direction, basis, horizon_days, warn_fraction)` with kinds `gross`, `net`, `single_name`, `sector`, `factor_beta`, `var`, `liquidity` (use `direction="min"`) and `drawdown`; `evaluate_limits(limits, book, var=..., liquidity=..., nav_history=...)` returns a `BreachReport` with `results` (value, bound, utilisation, status `ok`, `warning` or `breach`), `breaches` and `warnings`.

```
VaR / ES      historical, parametric (normal), EWMA (RiskMetrics: Sigma_t = sum lambda^k r r' / sum lambda^k, zero mean),
              filtered historical simulation (sigma_{T+1} * quantile of r_t / sigma_t); horizon scales by sqrt(h)
component     parametric: w_i dVaR/dw_i; historical ES: -sum_t c_t w_i r_ti / ((1-level) T), c_t Rockafellar-Uryasev
              weights; the components sum exactly to historical_cvar for any T and level
liquidity     DTL = |q| / (participation * ADV);  impact = Y sigma_D sqrt(|q| / ADV)
```

## Stress-preset verification

Every preset stores its source URLs and a grade. They were checked on 2026-11-30:

| Preset | Equity | 10y yield | VIX | Source |
|---|---|---|---|---|
| `gfc` 2007-10-09 to 2009-03-09 | 1565.15 to 676.53 (-56.8 %) | 4.67 to 2.89 | 16.12 to 49.68 | Reuters timeline (press), FRED DGS10 and VIXCLS |
| `volmageddon_2018` 2018-02-02 to 02-05 | 2762.13 to 2648.94 (-4.10 %) | 2.84 to 2.77 | 17.31 to 37.32 | FRED SP500, DGS10, VIXCLS; Cboe "After the Volpocalypse" |
| `covid_2020` 2020-02-19 to 03-23 | 3386.15 to 2237.40 (-33.9 %) | 1.56 to 0.76 | 14.38 to 61.59 | FRED SP500, DGS10, VIXCLS |
| `rates_2022` 2021-12-31 to 2022-12-30 | 4766.18 to 3839.50 (-19.4 %) | 1.52 to 3.88 | 17.22 to 21.67 | FRED SP500, DGS10, VIXCLS |
| `quant_quake_2007` 2007-08-06 to 08-09 | none pinned | n/a | 22.94 to 26.48 | Khandani–Lo (unleveraged contrarian -6.85 % over the window; journal version not checked) |

Not verified and therefore not stored: the Bloomberg Aggregate return, credit spreads and the Fed funds path for 2022, and any equity level for August 2007. Units: `equity` is a return, `rates_10y` a decimal yield change (+0.01 is +100 bp), `vix` is in points; equity P&L is a price return without dividends.

## Sizing

```python
from vietquant.fund.sizing import (
    capacity_estimate, kelly_drawdown_probability, kelly_fraction, kelly_growth_ratio,
)

print("Kelly fraction, mean 8%, volatility 16%:", kelly_fraction(0.08, 0.16))
print("half-Kelly share of full growth:", kelly_growth_ratio(0.5))
print("probability a half-Kelly bettor ever halves wealth:", kelly_drawdown_probability(0.5, 0.5))
print("capacity (alpha 0.5%, sigma 2%, ADV 100m):", round(capacity_estimate(0.005, 0.02, 1e8).q_star))
```

```text
Kelly fraction, mean 8%, volatility 16%: 3.125
half-Kelly share of full growth: 0.75
probability a half-Kelly bettor ever halves wealth: 0.125
capacity (alpha 0.5%, sigma 2%, ADV 100m): 2777778
```

```
Kelly           f* = mu / sigma^2          multi-asset f* = Sigma^-1 mu
growth          g(f) = r + f mu - f^2 sigma^2 / 2     (fraction c of Kelly keeps share c(2-c) of full growth)
drawdown prob   P(wealth ever <= x W0) = x^(2/c - 1)   (r = 0, Kelly multiple c)
Grossman-Zhou   risky $ = (mu / sigma^2) * max(0, W - alpha M),  M = running maximum of W
fund. law       IR = TC * IC * sqrt(BR)
capacity        k = Y sigma / sqrt(V); profit Q (a - k sqrt(Q)); Q* = (2a / (3k))^2; impact at Q* = 2a/3
```

Kelly is hypersensitive to the estimated mean: shrink `mu` and size at a fraction; at a Kelly multiple of 2 or more growth is zero or negative. Grossman–Zhou holds its floor only with continuous rebalancing and no gaps: with multiplier `k = mu / sigma^2` a single risky return below `-1/k` breaches `alpha M` (a -35 % gap from `W = M = 100` gives 78.125, below the floor of 80).

## Global markets and Vietnam

- US equities: `adv` in shares; borrow cost is not modelled. CME futures: `multiplier` and `quantity` in contracts, `adv` in contracts. G10 FX: notional in the base currency through `quantity * price * fx_rate`, `currency` groups exposure. Crypto perps: 24/7 data, so use calendar-day annualisation consistently; funding is not part of risk here.
- Vietnam (HOSE, HNX, UPCoM): daily price limits (about ±7 % on HOSE) make the gap breach of the Grossman–Zhou floor and the normal VaR optimistic; ADV is thin, so days to liquidate dominates; cash equities are effectively long only for most investors, while VN30F is shortable.

## Validation

Hand-verified oracles in `tests/test_fund_risk.py`, `test_fund_sizing.py`, `test_fund_performance.py`, `test_fund_attribution.py`: 25 days to liquidate; the capacity coefficients `k = 2e-6`, `Q* = 2.7778e6`; `f* = 3.125` with half-Kelly growth 0.09375, 75 % of 0.125; the drawdown probabilities 0.5, 0.125 and `0.5^7`; the multi-asset Kelly solution `(1.19792, 0.173611)`; a three-asset stress hand check. Performance and attribution were cross-checked once against R 4.6.2 with PerformanceAnalytics 2.1.0 (`SmoothingIndex`, `arima(method="ML")`, `Return.Geltner`, `UlcerIndex`, `PainIndex`, `CalmarRatio`, `SterlingRatio`, `Omega`, `BurkeRatio`), `sandwich` 3.1.3 (`NeweyWest`, `vcovHC`) and `quadprog` 1.5.8 (`solve.QP`); the reference values sit in the tests with a comment naming the call, and R is not needed to run them. VaR and ES are asserted consistent with `portfolio.historical_var` and `historical_cvar`.

## References

- Getmansky, Lo, Makarov (2004), *J. Financial Economics* 74(3):529-609. Lo (2002), *Financial Analysts Journal* 58(4):36-52. Fung, Hsieh (2004), *FAJ* 60(5):65-80.
- Newey, West (1987), *Econometrica* 55(3):703-708; Newey, West (1994), *Review of Economic Studies* 61(4):631-653. Treynor, Mazuy (1966), *Harvard Business Review* 44(4):131-136; Henriksson, Merton (1981), *J. Business* 54(4):513-533. Sharpe (1992), *JPM* 18(2):7-19. Brinson, Fachler (1985), *Journal of Portfolio Management* 11(3):73-76; Carino (1999), *J. Performance Measurement* 3(4):5-14; Menchero (2000), *J. Performance Measurement* 5(1):36-42.
- Chekhlov, Uryasev, Zabarankin (2005), *Int. J. Theoretical and Applied Finance* 8(1):13-58; Hasanhodzic, Lo (2007), *J. Investment Management* 5(2):5-45.
- Kelly (1956), *Bell System Technical Journal* 35(4):917-926; MacLean, Thorp, Ziemba (2011), World Scientific; Grossman, Zhou (1993), *Mathematical Finance* 3(3):241-276; Grinold (1989), *JPM* 15(3):30-37; Clarke, de Silva, Thorley (2002), *FAJ* 58(5):48-66; Toth et al. (2011), *Phys. Rev. X* 1, 021006; J.P. Morgan/Reuters (1996), RiskMetrics Technical Document; Khandani, Lo (2011), *J. Financial Markets* 14(1):1-46.

See also: [hedge fund overview](hedge-fund.md), [portfolio construction](portfolio.md), [analytics and robustness](analytics.md), [tutorial 30](tutorials/30-global-hedge-fund.md).
