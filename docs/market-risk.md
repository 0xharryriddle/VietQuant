# Market risk: backtesting, scoring and liquidity adjustment

This page covers `vietquant.risk`: tests that check value-at-risk (VaR) and expected-shortfall (ES) forecasts against realised returns, scoring rules that rank competing forecasts, and liquidity adjustments of a VaR number. It does not compute VaR or ES; the table below says where that is done. The package is pure Python (standard library only), seeded and deterministic. The tests are statistical statements about a forecast series under stated assumptions. They are not a regulatory approval, and the liquidity adjustments are conventions, not forecasts of what a sale will cost.

| Topic | Where it lives | Guide |
|---|---|---|
| Historical and parametric VaR and CVaR of a return series | `vietquant.portfolio.risk` (`historical_var`, `historical_cvar`, `parametric_var`, `parametric_cvar`), `vietquant.analytics` (`value_at_risk`, `conditional_value_at_risk`: the one historical definition, `ceil(level T)`-th smallest loss and Rockafellar-Uryasev expected shortfall; the others delegate) | [Portfolio construction](portfolio.md) |
| CVaR, EVaR, CDaR and other risk measures for optimisation | `vietquant.portfolio.riskmeasures` | [Portfolio construction](portfolio.md) |
| Book VaR and ES (historical, parametric, EWMA, filtered historical simulation), rolling `var_series` | `vietquant.fund.risk` (`value_at_risk`, `var_series`) | [Risk, performance and attribution](fund-risk.md) |
| Extreme value theory: GPD/POT VaR and ES, Hill, GEV, conditional EVT | `vietquant.stats.evt` | [Statistical arbitrage, dependence and tail risk](statistical-arbitrage.md) |
| Stress testing in factor space, named scenarios | `vietquant.fund.risk.stress_test` | [Risk, performance and attribution](fund-risk.md) |
| Days to liquidate and impact cost of a position book | `vietquant.fund.risk.liquidity_profile` | [Risk, performance and attribution](fund-risk.md) |
| Backtests, scores, liquidity-adjusted VaR | `vietquant.risk` | this page |

Conventions: `returns` are profit-and-loss numbers or returns, with losses negative. `var` and `es` are forecasts of positive loss numbers at coverage level `level` (0.99 means a loss beyond `var` is expected on 1% of the periods), in the units of `returns`. `level` must lie strictly between 0.5 and 1. A violation is `-return > var`; a loss equal to `var` is not a violation. `var[t]` is the forecast made before period `t` for `returns[t]`. `fund.risk.var_series` puts the forecast made with data through `t` at index `t`, so pair `var_series(...)[:-1]` with `returns[1:]`. Scoring `var_series(...)` against `returns` directly lets the forecast see the return it judges and flatters every test: use `align_forecasts`, or pass `forecasts_through_t=True` to `violation_series`, `count_violations` or `backtest_report`. `None` entries of `var`, `es` or `returns` (the warm-up convention of `var_series`) are skipped and the remaining periods are treated as consecutive. A negative or zero forecast, series of different lengths, or a level outside (0.5, 1) raise `ValueError`.

All snippets below were run on this repository; the printed values are what they returned.

Every public name is exported from `vietquant.risk`.

## VaR backtests

**When to use it.** You have a series of one-period VaR forecasts and the realised returns, and you want to know whether violations occur at the stated rate (coverage) and whether they arrive independently (no clustering).

With `p = 1 - level`, `x` violations in `n` scored periods and `0 log 0 = 0`:

```text
Kupiec POF      LR = -2 ln[(1-p)^(n-x) p^x / ((1-x/n)^(n-x) (x/n)^x)]            chi2(1)
Kupiec TUFF     LR = -2 ln[p (1-p)^(v-1) / ((1/v) (1-1/v)^(v-1))]               chi2(1)
                v = period of the first violation
Christoffersen  n_ij = transitions from state i to j (1 = violation)
                pi01 = n01/(n00+n01), pi11 = n11/(n10+n11), pi = (n01+n11)/(n-1)
                L_M  = (1-pi01)^n00 pi01^n01 (1-pi11)^n10 pi11^n11
                LR_ind = -2 ln[(1-pi)^(n00+n10) pi^(n01+n11) / L_M]              chi2(1)
                LR_cc  = -2 ln[(1-p)^(n00+n10) p^(n01+n11) / L_M]               chi2(2)
Duration        D = periods between violations, survival exp(-(a D)^b),
                first and last spell censored; LR of b = 1 against free b      chi2(1)
Dynamic         Hit_t = 1{violation_t} - p regressed on X_t = (1, Hit_(t-1..t-k), var_t, ...)
quantile        DQ = Hit'X (X'X)^-1 X'Hit / (p (1-p))                           chi2(columns of X)
```

`LR_cc = LR_uc + LR_ind` holds exactly when `LR_uc` is the Kupiec statistic of the `n - 1` transitions, that is the likelihood conditional on the first observation. This is `pof="transitions"`, the default. With `pof="full"`, `lr_uc` is the Kupiec statistic of all `n` observations and `lr_cc` is defined as the sum, which is the convention of R `rugarch::VaRTest`; it is not an exact likelihood ratio. The two differ by the contribution of the first observation.

```python
import math, random
from vietquant.numerics import normal_ppf
from vietquant.risk import (
    christoffersen_conditional_coverage, christoffersen_pelletier_duration, count_violations,
    dynamic_quantile_test, kupiec_pof, kupiec_tuff, violation_series,
)

# GARCH(1,1) returns; the "slow" model reacts to only half of the volatility moves
rng, s2, rets, sigma = random.Random(7), 1.0, [], []
for _ in range(1000):
    s = math.sqrt(s2); r = s * rng.gauss(0.0, 1.0)
    sigma.append(s); rets.append(r); s2 = 0.05 + 0.15 * r * r + 0.8 * s2
level = 0.95
z = normal_ppf(level)
var_slow = [z * (0.5 + 0.5 * s) for s in sigma]

hits = violation_series(rets, var_slow)
c = count_violations(rets, var_slow, level)
print(c.n, c.violations, round(c.rate, 4), round(c.expected, 2))
pof = kupiec_pof(c.violations, c.n, level)
print("POF ", round(pof.statistic, 6), round(pof.pvalue, 6))
tuff = kupiec_tuff(hits.index(1) + 1, level)
print("TUFF", hits.index(1) + 1, round(tuff.statistic, 6), round(tuff.pvalue, 6))
cc = christoffersen_conditional_coverage(hits, level)
i = cc.independence
print("counts", (i.n00, i.n01, i.n10, i.n11), round(i.pi01, 4), round(i.pi11, 4))
print("uc ", round(cc.lr_uc, 6), "ind", round(cc.lr_ind, 6), "cc ", round(cc.lr_cc, 6), round(cc.pvalue_cc, 6))
print("cc - (uc + ind):", abs(cc.lr_cc - cc.lr_uc - cc.lr_ind) < 1e-12)
full = christoffersen_conditional_coverage(hits, level, pof="full")
print("full", round(full.lr_uc, 6), round(full.lr_cc, 6))
dur = christoffersen_pelletier_duration(hits)
print("duration b", round(dur.b, 6), round(dur.statistic, 6), round(dur.pvalue, 6))
dq = dynamic_quantile_test(rets, var_slow, level, lags=4)
print("DQ  ", round(dq.statistic, 4), dq.df, round(dq.pvalue, 4))

# a constant VaR at the unconditional volatility (1.0) on the same returns
flat = [z] * 1000
h2 = violation_series(rets, flat)
cc2 = christoffersen_conditional_coverage(h2, level)
print("flat VaR:", sum(h2), "pof p", round(kupiec_pof(sum(h2), 1000, level).pvalue, 4),
      "ind p", round(cc2.pvalue_ind, 4),
      "duration p", round(christoffersen_pelletier_duration(h2).pvalue, 4),
      "DQ p", round(dynamic_quantile_test(rets, flat, level, include_var=False).pvalue, 4))
```

```text
1000 47 0.047 50.0
POF  0.193176 0.660286
TUFF 47 1.031582 0.309787
counts (907, 45, 45, 2) 0.0473 0.0426
uc  0.186919 ind 0.022888 cc  0.209807 0.900411
cc - (uc + ind): True
full 0.193176 0.216063
duration b 0.944822 0.250693 0.616587
DQ   7.5545 6 0.2726
flat VaR: 49 pof p 0.8843 ind p 0.6958 duration p 0.0381 DQ p 0.0165
```

The constant VaR has the right number of violations (49 against 50 expected), so the coverage test passes. The lag-one independence test also passes because only 3 violations follow a violation directly. The duration and DQ tests, which look further back, flag the clustering at the 5% level.

| Function | Returns |
|---|---|
| `align_forecasts(returns, forecasts)` | `(returns[1:], forecasts[:-1])`: pairs a forecast made with data through `t` (as `var_series` stamps it) with the return of `t + 1`. Call it once per forecast series. |
| `violation_series(returns, var, *, forecasts_through_t=False)` | The 0/1 hit series of the scored periods. With `forecasts_through_t=True` the shift of `align_forecasts` is applied first. |
| `count_violations(returns, var, level, *, forecasts_through_t=False)` | `ViolationCount`: `n`, `violations`, `rate`, `expected_rate`, `expected`. |
| `kupiec_pof(violations, n, level)` | `CoverageTest` (`name`, `statistic`, `pvalue`, `df`). Same numbers as `stats.conformal.kupiec_test(violations, n, 1 - level)`. |
| `kupiec_tuff(first_violation, level)` | `CoverageTest` for the 1-based period of the first violation. |
| `transition_counts(hits)` | `(n00, n01, n10, n11)`. |
| `christoffersen_independence(hits)` | `IndependenceTest`: the counts, `pi01`, `pi11`, `pi`, `statistic`, `pvalue`. |
| `christoffersen_conditional_coverage(hits, level, *, pof="transitions")` | `ConditionalCoverageTest`: `lr_uc`, `lr_ind`, `lr_cc` with p-values, and the `independence` result. |
| `christoffersen_pelletier_duration(hits)` | `DurationTest`: Weibull shape `b`, rate `a`, `statistic`, `pvalue`, number of spells and of complete spells. |
| `dynamic_quantile_test(returns, var, level, *, lags=4, include_var=True, regressors=None)` | `CoverageTest` with `df` equal to the number of regression columns. |

**Pitfalls.**

- Power is low. At 99% a year of data has 2.5 expected violations; a model with true coverage 98% is rejected by the POF test in roughly one sample in four (it needs 7 or more violations; BCBS 1996, Table 1, gives 76.4% for fewer). The TUFF test uses one number and is weaker still.
- The chi-square laws are asymptotic. In the size experiment below (500 days at 95%) the lag-one independence test rejected 3% of correct models at a nominal 5%, and the duration test 9%. For one year at 99% the duration test is also liberal: see Limits for the measured rate.
- Degenerate cases. With no violation the independence statistic is 0 and its p-value 1: the sample has no information about dependence. With violations but no consecutive pair, `pi11 = 0` and the statistic is finite. The TUFF test raises `ValueError` without a violation. `dynamic_quantile_test` raises when its regressors are collinear: a constant VaR with `include_var=True`, or no violation with `lags >= 1`. With `lags=0` a sample without violations returns a statistic.
- The duration test needs at least two complete durations between violations (three violations, or two when the sample starts or ends with one) and raises `ValueError` otherwise: with one complete duration the likelihood has no maximum in the Weibull shape. It also raises when the fitted shape lies on a bound of its search range `[0.001, 10]`, for example with equally spaced violations, instead of returning a p-value produced by the bound.
- `dynamic_quantile_test` regresses on the current `var_t`. Extra `regressors` must be known before period `t`; lag them yourself.
- Skipped `None` periods are treated as if the remaining periods were consecutive. Gaps in the middle of a sample distort the independence tests.

**Validation.** Hand calculations from the likelihood formulas are written out in `tests/test_risk_backtest.py`. Published example: the answer key to Jorion, *Value at Risk*, 3rd ed., chapter 6, exercise 10 (exception table 244, 2, 2, 4, total 252, target 1%; [PDF read](https://bpb-us-e2.wpmucdn.com/faculty.sites.uci.edu/dist/2/51/files/2018/03/VAR2006-AnswerKey.pdf)) prints `LRuc = 3.498` and `LRind = 25.837`; this module returns 3.49878 and 25.83743. Frozen library output on a 1000-day series: R 4.6.2 with `rugarch` 1.5.6 (`VaRTest`: POF and `pof="full"` conditional coverage agree to 1e-14; `VaRDurTest`: likelihood ratio to 6e-12, shape `b` to 3e-7, the stopping precision of its optimiser) and `GAS` 0.4.3 (`BacktestVaR` DQ statistic with the lagged squared return as extra regressor: 5e-14). Size under a correct model, 400 series of 500 days at 95%, nominal 5%: POF 4.75%, TUFF 5.75%, independence 3.0%, conditional coverage 2.5%, duration 9.0%, DQ 3.5% (binomial standard error 1.1%). Power under Markov-clustered violations with the right unconditional rate, 100 series: independence 99%, conditional coverage 100%, duration 95%, DQ 99%.

## Basel traffic light

**When to use it.** You want the three-zone classification of the 1996 Basel backtesting framework for a count of violations, for 250 days at 99% or for another sample size.

The zone depends on the binomial cumulative probability `F(x) = P(X <= x)`, `X ~ Binomial(n, 1 - level)`: the yellow zone starts at the smallest count with `F >= 95%`, the red zone at the smallest count with `F >= 99.99%`. The Committee states this rule for sample sizes other than 250 in the notes to its Table 2.

```python
from vietquant.risk import basel_traffic_light, basel_traffic_light_table

for row in basel_traffic_light_table():   # 250 observations at 99%
    print(row.violations, f"{100 * row.cumulative_probability:.2f}%", row.zone, row.plus_factor)
light = basel_traffic_light(12, 500, 0.99)
print(light.zone, round(light.cumulative_probability, 6), light.yellow_start, light.red_start, light.plus_factor)
```

```text
0 8.11% green 0.0
1 28.58% green 0.0
2 54.32% green 0.0
3 75.81% green 0.0
4 89.22% green 0.0
5 95.88% yellow 0.4
6 98.63% yellow 0.5
7 99.60% yellow 0.65
8 99.89% yellow 0.75
9 99.97% yellow 0.85
10 99.99% red 1.0
yellow 0.9981 9 15 None
```

| Function | Returns |
|---|---|
| `basel_traffic_light(violations, n=250, level=0.99)` | `TrafficLight`: `zone`, `cumulative_probability`, `yellow_start`, `red_start`, `plus_factor`. |
| `basel_traffic_light_table(n=250, level=0.99)` | `TrafficLightRow` for 0 violations up to the first red count: `probability`, `cumulative_probability`, `zone`, `plus_factor`. |
| `BASEL_PLUS_FACTORS` | The yellow-zone increases of the multiplication factor for 250 days at 99%: `{5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}`. |

**Pitfalls.**

- `plus_factor` is 0.0 in green and 1.0 in red. In yellow it is the tabulated value only for 250 observations at 99%; for any other sample it is `None`, because the Committee published the yellow steps for that case only.
- The framework was defined for one-day 99% VaR. Other levels apply the same binomial rule and are not a regulatory statement.
- Zero violations are always green. Without this, samples shorter than 6 days at 99% would start in yellow, since `0.99^n >= 0.95`.
- The zones assume independent violations. They say nothing about clustering.
- The boundaries are "equals or exceeds" 95% and 99.99%. They are compared with a tolerance of 1e-9 so that a cumulative probability that equals a boundary in exact arithmetic (4 observations at 90%: `F(3) = 9999/10000`) falls on the right side.
- The last row of the table stands for "that many or more".

**Validation.** The 11 cumulative probabilities and the zone boundaries (green 0 to 4, yellow 5 to 9, red from 10) equal Table 2 of BCBS (1996) to the two printed decimals, the exact probabilities equal the 99% column of Table 1 to the one printed decimal, and the type 1 error for a cut-off of five is 10.8% as printed. The tables were read from the [BIS PDF](https://www.bis.org/publications/199601-standards-supervisory-framework-use-backtesting-conjunction-internal-models-approach-market-risk-capital.pdf). For other sample sizes the boundaries are checked against an independent binomial sum with exact integer coefficients (difference below 1e-12).

## Expected-shortfall backtests

**When to use it.** You forecast ES together with VaR and want to test the size of the losses beyond VaR, not only their number.

```text
Acerbi-Szekely  Z1 = mean over violations of (X_t / ES_t) + 1
                Z2 = sum over violations of X_t / (n p ES_t) + 1
McNeil-Frey     r_t = (-X_t - ES_t) / sigma_t on violation periods,
                t = mean(r) / (sd(r) / sqrt(k)), H0: mean 0, H1: mean > 0
```

`Z1` and `Z2` have expectation 0 under a correct model and are negative when ES is understated. `Z1` looks only at the size of the tail losses given the VaR; `Z2` also reacts to the number of violations. Their distribution depends on the model, so the p-value is simulated: `M` return paths are drawn from the model, the statistic is recomputed with the forecasts held fixed, and the p-value is `(1 + #{Z_sim <= Z}) / (M + 1)`. The model is either a callable `sampler(rng)` that returns one path of returns for the scored periods, or the forecast volatilities `sigma` with `innovations="normal"` or `innovations="t"` (Student-t with `df > 2`, scaled to unit variance) and an optional `mean`. The McNeil-Frey p-value is a one-sided bootstrap-t p-value, `(1 + count) / (n_boot + 1)`.

```python
import math, random
from vietquant.numerics import normal_ppf
from vietquant.risk import (
    acerbi_szekely_test, acerbi_szekely_z1, acerbi_szekely_z2, backtest_report, mcneil_frey_test,
)

level, n = 0.975, 500
z = normal_ppf(level)
es_mult = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) / (1.0 - level)
rng = random.Random(8)
sigma = [0.012 * (1.0 + 0.5 * math.sin(i / 7.0)) for i in range(n)]
rets = [s * rng.gauss(0.0, 1.0) for s in sigma]
var = [z * s for s in sigma]
es = [es_mult * s for s in sigma]

print(round(acerbi_szekely_z1(rets, var, es), 4), round(acerbi_szekely_z2(rets, var, es, level), 4))
ok = acerbi_szekely_test(rets, var, es, level, sigma=sigma, n_sims=1000, seed=1)
print(ok.statistic, round(ok.value, 4), round(ok.pvalue, 4), ok.violations)

# a desk that reports 75% of the true volatility: VaR and ES both too small
low_var, low_es, low_sigma = [0.75 * v for v in var], [0.75 * e for e in es], [0.75 * s for s in sigma]
bad = acerbi_szekely_test(rets, low_var, low_es, level, sigma=low_sigma, n_sims=1000, seed=1)
print(bad.statistic, round(bad.value, 4), round(bad.pvalue, 4), bad.violations)
bad1 = acerbi_szekely_test(rets, low_var, low_es, level, statistic="z1", sigma=low_sigma, n_sims=1000, seed=1)
print(bad1.statistic, round(bad1.value, 4), round(bad1.pvalue, 4), bad1.n_sims)
mf = mcneil_frey_test(rets, low_var, low_es, sigma=low_sigma, n_boot=2000, seed=1)
print(round(mf.mean_residual, 4), round(mf.statistic, 4), round(mf.pvalue, 4), mf.n_exceedances)
```

```text
-0.0452 -0.0034
z2 -0.0034 0.4825 12
z2 -1.965 0.001 33
z1 -0.1231 0.016 1000
0.2878 2.835 0.0015 33
```

| Function | Returns |
|---|---|
| `acerbi_szekely_z1(returns, var, es)` | `Z1`. Raises `ValueError` when there is no violation. |
| `acerbi_szekely_z2(returns, var, es, level)` | `Z2`. Equals 1 when there is no violation. |
| `acerbi_szekely_test(returns, var, es, level, *, statistic="z2", sampler=None, sigma=None, mean=0.0, innovations="normal", df=None, n_sims=1000, seed=0)` | `ESBacktest`: `statistic`, `value`, `pvalue`, `n`, `violations`, `n_sims` (paths used). |
| `mcneil_frey_test(returns, var, es, *, sigma=None, n_boot=2000, seed=0)` | `McNeilFreyTest`: `mean_residual`, `statistic` (t-ratio), `pvalue`, `n_exceedances`, `n_boot`. |

**Pitfalls.**

- The simulated p-value is only as good as the model you supply. The `var` and `es` forecasts must be the quantile and tail mean of that same model, or the test does not have the stated size.
- For `Z1`, simulated paths without a violation are dropped; `n_sims` in the result is the number of paths kept.
- With `sigma=None`, `mcneil_frey_test` uses unscaled residuals. That is right only when volatility is constant.
- `mcneil_frey_test` needs at least two violations, and its bootstrap is unreliable with fewer than about ten.
- ES forecasts must be positive. They are not required to exceed `var` here (the scoring rule `fz0_loss` does require it).
- `stats.bootstrap.bootstrap_pvalue` is a two-sided percentile test of a mean. The McNeil-Frey test is one-sided and studentised, so it has its own resampling loop.

**Validation.** On 20,000 simulated periods from the forecasting model, `Z1 = 0.0022` and `Z2 = 0.0062` (standard errors 0.008 and 0.045). With the ES forecast multiplied by 0.8 the expected value of both is `1 - 1/0.8 = -0.25`; the sample gives -0.2472 and -0.2422. The simulated 5% quantile of `Z2` for 250 normal days at 97.5% (2000 paths, seed 3) is -0.715; Table 4 of Acerbi and Szekely (2014) gives -0.70 for Gaussian returns centred at zero. Size of the `Z2` test at 10% over 200 samples from the model: 9.0% (standard error 2.1%). A callable sampler that draws the same normal model returns the identical result. The McNeil-Frey bootstrap p-value on 104 exceedances is 0.704 against 0.722 from the one-sided Student-t test of the same t-ratio. No outside library was used for the ES tests; see Limits.

## One report

**When to use it.** You want every applicable test on one sample, as a table.

```python
from vietquant.risk import backtest_report

# continues the previous snippet: the desk that understates volatility
report = backtest_report(rets, low_var, level, es=low_es, sigma=low_sigma, n_sims=1000, seed=1)
for name, stat, pvalue, detail in report.rows():
    print(f"{name:36s} {stat:10.4f} {'' if pvalue is None else format(pvalue, '.4f'):>7s}  {detail}")
print(report.skipped)
```

```text
violations                              33.0000          n=500, expected=12.50, rate=0.0660
basel_traffic_light                      1.0000          zone=red, yellow from 18, red from 27
kupiec_pof                              23.9458  0.0000  chi2(1)
kupiec_tuff                              0.4539  0.5005  chi2(1)
christoffersen_independence              0.8967  0.3437  chi2(1), n00=434, n01=32, n10=32, n11=1
christoffersen_conditional_coverage     24.9286  0.0000  chi2(2), pof=transitions
christoffersen_pelletier_duration        1.7109  0.1909  chi2(1), b=1.2085
dynamic_quantile                        43.2021  0.0000  chi2(6)
acerbi_szekely_z1                       -0.1231  0.0160  simulated, 1000 paths
acerbi_szekely_z2                       -1.9650  0.0010  simulated, 1000 paths
mcneil_frey                              2.8350  0.0015  bootstrap-t, 33 exceedances, mean=0.2878
()
```

| Function | Returns |
|---|---|
| `backtest_report(returns, var, level, *, es=None, sampler=None, sigma=None, mean=0.0, innovations="normal", df=None, dq_lags=4, n_sims=1000, n_boot=2000, seed=0)` | Frozen `BacktestReport` with `counts`, `traffic_light`, `pof`, `tuff`, `conditional_coverage`, `duration`, `dynamic_quantile`, `z1`, `z2`, `mcneil_frey` and `skipped`. |
| `BacktestReport.rows()` | Rows `(test, statistic, p-value, detail)` for the tests that ran. |

**Pitfalls.**

- A test that does not apply is `None` in the report and listed in `skipped` with the reason: TUFF without a violation, the duration test with fewer than two complete durations or a shape on its bound, the McNeil-Frey test with fewer than two violations, the DQ test with collinear regressors, the ES tests without `es`, the Acerbi-Szekely tests without a model, and `Z1` when there is no violation or when no simulated path has one.
- The traffic-light row holds the cumulative binomial probability in the statistic column and has no p-value. Here the level is 97.5%, so the row is the binomial rule at that level, not the Basel classification, which is defined at 99%.
- Several tests are run on one sample and the p-values are not adjusted for that.
- The pure under-statement of volatility in this example breaks coverage, not independence: the independence and duration rows are not significant.

**Validation.** Each field of the report equals the stand-alone function called with the same arguments and seed (asserted in the tests).

## Scoring forecasts

**When to use it.** You have two or more VaR (or VaR and ES) forecast series for the same returns and want to rank them, or test whether one is better.

With `alpha = 1 - level`, `v = -var` and `e = -es`:

```text
pinball  L = (1{y < v} - alpha) (v - y)
FZ0      L = -1{y <= v} (v - y) / (alpha e) + v / e + ln(-e) - 1,   e <= v < 0
```

The expected pinball loss is smallest at the true quantile. The expected `FZ0` loss (Patton, Ziegel and Chen 2019) is smallest at the true quantile and tail mean together. A lower average score is better. `compare_forecasts` applies the Diebold-Mariano test of `stats.forecast.dm_test` to the loss differential `a - b`; a negative statistic means forecast `a` scored better.

```python
import math, random
from vietquant.numerics import normal_ppf
from vietquant.risk import compare_forecasts, fz0_loss, mean_fz0_loss, mean_pinball_loss, pinball_loss

level = 0.95
z = normal_ppf(level)
es_mult = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) / (1.0 - level)
print(pinball_loss([-0.03, 0.01], [0.02, 0.02], 0.9))
print([round(x, 6) for x in fz0_loss([-0.03, 0.01], [0.02, 0.02], [0.025, 0.025], 0.9)])

rng = random.Random(23)
n = 1500
sigma = [1.0 + 0.6 * math.sin(i / 20.0) for i in range(n)]
y = [s * rng.gauss(0.0, 1.0) for s in sigma]
var_a, es_a = [z * s for s in sigma], [es_mult * s for s in sigma]   # follows the volatility
var_b, es_b = [z * 1.1] * n, [es_mult * 1.1] * n                     # constant
print(round(mean_pinball_loss(y, var_a, level), 5), round(mean_pinball_loss(y, var_b, level), 5))
print(round(mean_fz0_loss(y, var_a, es_a, level), 5), round(mean_fz0_loss(y, var_b, es_b, level), 5))
q = compare_forecasts(y, var_a, var_b, level)
print(q.loss, round(q.dm.mean_diff, 5), round(q.dm.statistic, 3), f"{q.dm.pvalue:.2e}")
j = compare_forecasts(y, var_a, var_b, level, es_a=es_a, es_b=es_b)
print(j.loss, round(j.dm.mean_diff, 5), round(j.dm.statistic, 3), f"{j.dm.pvalue:.2e}")
```

```text
[0.009, 0.002999999999999999]
[0.111121, -3.888879]
0.09985 0.12193
0.61028 0.9018
pinball -0.02208 -7.659 3.33e-14
fz0 -0.29152 -8.63 1.54e-17
```

| Function | Returns |
|---|---|
| `pinball_loss(returns, var, level)` | Per-period quantile loss, in the units of the returns. |
| `fz0_loss(returns, var, es, level)` | Per-period `FZ0` loss. Requires `es >= var > 0`. |
| `mean_pinball_loss(...)`, `mean_fz0_loss(...)` | The average scores. |
| `compare_forecasts(returns, var_a, var_b, level, *, es_a=None, es_b=None, horizon=1)` | `ScoreComparison`: `loss`, `mean_a`, `mean_b`, `n`, and `dm` (the `DieboldMariano` result). |

**Pitfalls.**

- A score ranks forecasts. It does not say that the better one is acceptable; use the backtests for that.
- `FZ0` can be negative and its level depends on the unit of the returns through `ln(es)`. Only differences between forecasts of the same series are meaningful.
- `compare_forecasts` scores only the periods where the return and all forecasts are present, so both series are judged on the same periods.
- The Diebold-Mariano test compares forecast series. It does not correct for parameter estimation or for nested models, and it raises `ValueError` when the two loss series are identical.
- The model-confidence set is out of scope.

**Validation.** Hand values from the formulas. Population experiment on 60,000 standard normal returns: on a grid of multiples (0.7, 0.85, 1, 1.15, 1.3) of the true VaR and ES the pinball loss is smallest at the true VaR and `FZ0` at the true (VaR, ES) pair, and the average pinball loss at the true quantile equals the normal density at the quantile, 0.1031, within 0.005. On a sample, the empirical quantile minimises the average pinball loss exactly and the `FZ0` first-order condition `es = var + mean(shortfall) / alpha` holds. Scaling returns and forecasts by a constant leaves `FZ0` differences unchanged to 1e-10 (degree-zero homogeneity). `compare_forecasts` returns the same object as `dm_test` on the hand-built differential.

## Liquidity-adjusted VaR

**When to use it.** A one-day VaR assumes the position can be closed in a day at the mid price. You want to add the cost of crossing the spread, the extra market risk of a sale that takes several days, and a rough price-impact term.

```text
spread cost       0.5 * |value| * (mean_spread + a * vol_spread)        Bangia et al., eq. (4)
empirical variant 0.5 * |value| * percentile of the observed spreads
linear sale       VaR_1d * sqrt((1 + n)(1 + 2n) / (6n))                 n days, equal daily parts
held position     VaR_1d * sqrt(h)                                      h days, nothing sold
days to liquidate |position| / (participation * adv)
impact cost       |value| * Y * daily_vol * sqrt(|value| / adv_value)   square-root law, approximate
LVaR per position VaR_1d * factor(ceil(days)) + spread cost + impact cost
```

Derivation of the linear-sale factor: a position sold in `n` equal parts, one at the end of each day, has the fraction `(n - i + 1) / n` exposed on day `i`. With independent, identically distributed zero-mean daily returns of variance `sigma^2`, the loss variance is `sigma^2 (1^2 + 2^2 + ... + n^2) / n^2 = sigma^2 (n + 1)(2n + 1) / (6n)`. The factor is 1 for `n = 1` and approaches `sqrt(n / 3)` for large `n`.

```python
from vietquant.risk import (
    LiquidityPosition, bangia_spread_cost, bangia_spread_cost_from_spreads, days_to_liquidate,
    liquidation_adjusted_var, liquidation_horizon_factor, lvar_table, relative_spreads,
    sqrt_impact_cost, sqrt_time_var,
)

# spread cost: 1,000,000 position, mean spread 20 bp, spread volatility 10 bp, a = 3
print(bangia_spread_cost(1_000_000.0, 0.002, 0.001, scaling=3.0))
spreads = relative_spreads([99.5, 99.4, 99.0, 99.6, 98.0], [100.5, 100.4, 100.8, 100.2, 101.5])
emp = bangia_spread_cost_from_spreads(1_000_000.0, spreads, method="empirical", quantile=0.95)
print(round(emp.mean, 5), round(emp.vol, 5), round(emp.stressed_spread, 5), round(emp.scaling, 3), round(emp.cost, 2))

# horizon scaling of a one-day VaR of 100
print([round(liquidation_horizon_factor(n), 4) for n in (1, 2, 5, 10, 20)])
print(round(liquidation_adjusted_var(100.0, 10), 2), round(sqrt_time_var(100.0, 10), 2))

print(days_to_liquidate(500_000, 1_000_000, participation=0.2))
print(sqrt_impact_cost(1_000_000.0, 4_000_000.0, 0.02, impact_y=1.0))

# example book in billion VND (illustrative numbers, not market data)
book = [
    LiquidityPosition("LARGE", market_value=40.0, var=1.6, adv_value=400.0, daily_vol=0.018, spread_mean=0.0015, spread_vol=0.0005),
    LiquidityPosition("MID", market_value=25.0, var=1.3, adv_value=30.0, daily_vol=0.024, spread_mean=0.004, spread_vol=0.002),
    LiquidityPosition("SMALL", market_value=10.0, var=0.7, adv_value=4.0, daily_vol=0.030, spread_mean=0.010, spread_vol=0.006),
]
table = lvar_table(book, participation=0.2, scaling=3.0, impact_y=1.0, portfolio_var=2.4)
for sym, mv, var, dtl, days, scaled, spread, impact, lvar in table.rows():
    print(f"{sym:6s} {mv:6.1f} {var:5.2f} {dtl:6.2f} {days:3d} {scaled:6.3f} {spread:6.3f} {impact:6.3f} {lvar:6.3f}")
print(round(table.diversified_lvar, 3))
```

```text
2500.0
0.01582 0.01162 0.03167 1.364 15836.89
[1.0, 1.118, 1.4832, 1.9621, 2.6786]
196.21 316.23
2.5
10000.0
LARGE    40.0  1.60   0.50   1  1.600  0.060  0.228  1.888
MID      25.0  1.30   4.17   5  1.928  0.125  0.548  2.601
SMALL    10.0  0.70  12.50  13  1.541  0.140  0.474  2.155
TOTAL    75.0  3.60  12.50  13  5.069  0.325  1.250  6.644
4.954
```

The columns of the table are symbol, market value, one-day VaR, days to liquidate, horizon in whole days, scaled VaR, spread cost, impact cost and LVaR.

| Function | Returns |
|---|---|
| `relative_spreads(bids, asks)` | `(ask - bid) / mid` per quote. |
| `bangia_spread_cost(position_value, spread_mean, spread_vol, *, scaling=3.0)` | The spread add-on in currency. |
| `bangia_spread_cost_from_spreads(position_value, spreads, *, method="parametric", scaling=3.0, quantile=0.99)` | `SpreadCost`: `mean`, `vol`, `scaling`, `stressed_spread`, `cost`, `method`. `method="empirical"` uses the sample percentile and reports the scaling factor it implies. |
| `liquidation_horizon_factor(days)` | `sqrt((1 + n)(1 + 2n) / (6n))`. |
| `liquidation_adjusted_var(var, days)` | One-day VaR times that factor. |
| `sqrt_time_var(var, horizon)` | One-day VaR times `sqrt(horizon)`. |
| `days_to_liquidate(position, adv, *, participation=0.2)` | Days, not rounded. |
| `sqrt_impact_cost(position_value, adv_value, daily_vol, *, impact_y=1.0)` | The square-root-law impact cost in currency. |
| `lvar_table(positions, *, participation=0.2, scaling=3.0, impact_y=1.0, portfolio_var=None)` | `LVaRTable` with `lines`, the totals, `diversified_lvar` and `rows()`. |

**Pitfalls.**

- The defaults `scaling=3.0`, `participation=0.2` and `impact_y=1.0` are placeholders, not calibrated values. Bangia et al. write that in their data the scaling factor "ranges from 2.0 to 4.5 depending on the instrument and market in question" (p. 3 of the working paper). Estimate it from your own data; `method="empirical"` reports the factor implied by your spreads.
- Adding the three parts assumes that the worst price move, the worst spread and the full impact happen together. The result is a conservative convention.
- The square-root impact law is an approximation. It gives the price move of the whole order and applies it to the full position, which overstates the average execution cost. It is unreliable for orders that are a tiny or a very large share of daily volume.
- Both horizon factors assume independent, identically distributed zero-mean daily returns and a VaR proportional to volatility. Volatility clustering breaks them.
- The empirical percentile cannot exceed the largest spread in the sample.
- `LVaRTable.diversified_lvar` is this library's own approximation, not a standard measure and not taken from the literature. It scales the diversified one-day VaR you pass in by the VaR-weighted average horizon factor, which assumes that the one-day diversification ratio holds for the whole sale. `LVaRTable.lvar` sums stand-alone VaR and ignores diversification.
- `fund.risk.liquidity_profile` works on a `PositionBook` with ADV in shares. This module takes plain numbers with ADV in currency for the table; the ratio position over ADV is the same.

**Validation.** Hand calculations for the spread cost (2,500 for the first line above) and the percentile. The horizon factor equals 1 for one day, equals the direct sum of squared exposures to 1e-12, and its ratio to `sqrt(n / 3)` is `1 + 0.75 / n` within `1 / n^2` up to one million days. A Monte Carlo of the linear sale (40,000 paths, 5 days) gives a P&L standard deviation within three standard errors of the factor. Days to liquidate and the impact cost equal the lines of `fund.risk.liquidity_profile` on a two-position book to 1e-12 relative.

## Vietnam notes

Vietnamese exchanges set a daily price band around the reference price. When a stock is locked at the floor there may be no buyer at any permitted price, so a planned exit can stop entirely for the day. Days to liquidate computed from average volume do not include such days, and the horizon factors above assume that a part of the position can be sold every day.

The band values recorded in this repository are in `src/vietquant/markets/vn.py` (the `band` and `wide_band` of each profile, and `FIRST_DAY_BAND_PCT`). The sources are listed in that module and in [Markets](markets.md).

```python
from vietquant.markets import vn

for rules in (vn.hose(), vn.hnx(), vn.upcom(), vn.vn30f()):
    print(rules.id, rules.band.pct, rules.wide_band.pct)
```

```text
vn.hose 0.07 0.20
vn.hnx 0.10 0.30
vn.upcom 0.15 0.40
vn.vn30f 0.07 0.07
```

The first number is the normal daily band as a fraction of the reference price, the second the band on a first listing day or the first day back after a long suspension, as recorded in that module. This page states no other figure. A simple way to reflect lock risk is to add the number of locked days you want to plan for to the horizon before calling `liquidation_horizon_factor`, and to use `sqrt_time_var` for those days because nothing is sold; that is a scenario choice, not an estimate.

For a position book with quantities, ADV in shares and daily volatilities, `vietquant.fund.risk.liquidity_profile` returns days to liquidate, the share of the book liquidated by day and the square-root impact cost; see [Risk, performance and attribution](fund-risk.md). The numbers in the table example above are illustrative and are not market data.

## Limits

- No VaR or ES estimation here; the forecasts are inputs.
- One forecast per period, no overlapping horizons. Ten-day VaR on overlapping windows violates the independence assumption of every test on this page.
- Backtests of a single series only: no multivariate tests, no tests across several coverage levels, no model-confidence set.
- The Acerbi-Szekely and McNeil-Frey implementations were validated by simulation, by their expected values and against the 5% threshold in Table 4 of Acerbi and Szekely (2014). They were not compared with an outside library.
- The Acerbi-Szekely p-value needs a model. With an estimated model the p-value ignores estimation error.
- The traffic-light plus factors in the yellow zone exist only for 250 observations at 99%.
- The duration test is of little use for one year at 99%. On 20,000 simulated samples of 250 independent days with violation probability 1% (`random.Random(0)`), it could be run on 8,912 (44.6%); the others have fewer than two complete durations or a shape on the bound. On those it rejected 888 times at a nominal 5%, that is 9.96%: the asymptotic chi-square law is liberal with three to five violations (10.8% with exactly three, 10.4% with four, 7.9% with five). At 95% over 500 days the same experiment (5,000 samples) gives 7.5%.
- The liquidity adjustments are additive conventions. Spread, volatility and impact are not modelled jointly, the liquidation schedule is not optimised (see `vietquant.optimal.execution`), and days without trading are not modelled.
- FRTB capital aggregation and liquidity horizons by risk-factor class are out of scope.

## References

- Kupiec, P. (1995), "Techniques for verifying the accuracy of risk measurement models", *Journal of Derivatives* 3(2):73–84, doi:10.3905/jod.1995.407942.
- Christoffersen, P. (1998), "Evaluating interval forecasts", *International Economic Review* 39(4):841, doi:10.2307/2527341.
- Christoffersen, P. and Pelletier, D. (2004), "Backtesting value-at-risk: a duration-based approach", *Journal of Financial Econometrics* 2(1):84–108, doi:10.1093/jjfinec/nbh004.
- Engle, R. and Manganelli, S. (2004), "CAViaR: conditional autoregressive value at risk by regression quantiles", *Journal of Business and Economic Statistics* 22(4):367–381, doi:10.1198/073500104000000370.
- Basle Committee on Banking Supervision (1996), "Supervisory framework for the use of 'backtesting' in conjunction with the internal models approach to market risk capital requirements", January 1996, Tables 1 and 2, https://www.bis.org/publications/199601-standards-supervisory-framework-use-backtesting-conjunction-internal-models-approach-market-risk-capital.pdf.
- Jorion, P., *Value at Risk: The New Benchmark for Managing Financial Risk*, 3rd ed., McGraw-Hill, "Answer Key to End-of-Chapter Exercises", chapter 6, exercise 10, https://bpb-us-e2.wpmucdn.com/faculty.sites.uci.edu/dist/2/51/files/2018/03/VAR2006-AnswerKey.pdf.
- Acerbi, C. and Szekely, B. (2014), "Backtesting expected shortfall", MSCI research paper, December 2014, https://www.msci.com/documents/10199/22aa9922-f874-4060-b77a-0f0e267a489b.
- McNeil, A. and Frey, R. (2000), "Estimation of tail-related risk measures for heteroscedastic financial time series: an extreme value approach", *Journal of Empirical Finance* 7(3–4):271–300, doi:10.1016/S0927-5398(00)00012-8.
- Efron, B. and Tibshirani, R. (1993), *An Introduction to the Bootstrap*, Chapman and Hall.
- Koenker, R. and Bassett, G. (1978), "Regression quantiles", *Econometrica* 46(1):33, doi:10.2307/1913643.
- Gneiting, T. (2011), "Making and evaluating point forecasts", *Journal of the American Statistical Association* 106(494):746–762, doi:10.1198/jasa.2011.r10138.
- Fissler, T. and Ziegel, J. (2016), "Higher order elicitability and Osband's principle", *Annals of Statistics* 44(4):1680–1707, doi:10.1214/16-AOS1439.
- Patton, A., Ziegel, J. and Chen, R. (2019), "Dynamic semiparametric models for expected shortfall (and value-at-risk)", *Journal of Econometrics* 211(2):388–413, doi:10.1016/j.jeconom.2018.10.008.
- Diebold, F. and Mariano, R. (1995), "Comparing predictive accuracy", *Journal of Business and Economic Statistics* 13(3):253–263, doi:10.1080/07350015.1995.10524599.
- Bangia, A., Diebold, F., Schuermann, T. and Stroughair, J., "Modeling liquidity risk, with implications for traditional market risk measurement and management", working paper, draft of 21 December 1998, https://archive.nyu.edu/bitstream/2451/27135/2/wpa99062.pdf (also listed as Wharton Financial Institutions Center working paper 99-06, https://ideas.repec.org/p/wop/pennin/99-06.html).
- Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J. and Bouchaud, J.-P. (2011), "Anomalous price impact and the critical nature of liquidity in financial markets", *Physical Review X* 1, 021006, doi:10.1103/PhysRevX.1.021006.
