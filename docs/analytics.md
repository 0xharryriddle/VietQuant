# Analytics, factor tear sheets and robustness

This page covers the performance and risk statistics in `vietquant.analytics`, the Alphalens-style options of `vietquant.features.factor_report`, the event study in `vietquant.research.event_study`, the robustness tools in `vietquant.research.robustness`, and the trade breakdowns in `vietquant.research.trades`. Everything is pure Python (standard library only) and seeded where it is random.

Conventions: returns are simple period returns; undefined statistics are `None`, never NaN (a flat series has no Sharpe or Sortino: `None`, not `0.0`, and neither has a practically constant series the Sharpe ratio: one whose standard deviation is at most `NEAR_CONSTANT` = 1/1000 of its mean, such as cash earning interest with cent rounding; code that has to rank or average such values maps `None` to a number where it compares them); drawdowns are non-positive fractions; "higher is better" for any objective you pass to a robustness function.

## 1. Risk and performance metrics

Every function takes a sequence of period returns unless noted. Add `extended=True` to `performance_summary` to get all of these (and up/down capture when a benchmark is given) in one dictionary.

A function that receives only returns cannot see the bar spacing, so its `periods_per_year` defaults to 252 (daily bars of a 5-day market); pass 52 for weekly bars, 12 for monthly, or `resolve_periods_per_year(timestamps).periods_per_year`. `performance_summary(ts_ns, equity, ...)` receives the timestamps and infers it from them when `periods_per_year` is left out (stamps that cannot be nanoseconds since 1970, such as bar numbers, get 252 with a warning).

| Function | Result |
|---|---|
| `ulcer_index(returns)` | Root-mean-square drawdown of the compounded path. The path starts at 1.0, so a series that drops 10% and stays there scores exactly 0.10. |
| `ulcer_performance_index(returns, periods_per_year=252, risk_free=0.0)` | (CAGR − risk free) / ulcer index (Martin ratio). |
| `tail_ratio(returns, level=0.95)` | `abs(q(level)) / abs(q(1 - level))`; 1.0 for a symmetric sample. |
| `gain_to_pain(returns)` | Sum of returns over the absolute sum of the negative returns. |
| `payoff_ratio(returns)` / `win_loss_ratio(returns)` | Average win over average loss / count of wins over count of losses. |
| `consecutive_wins(returns)` / `consecutive_losses(returns)` | Longest streaks. |
| `kelly_criterion(returns, method="discrete")` | `p - (1 - p) / b` (discrete) or `mean / variance` (`"continuous"`). Not capped; negative means no edge. |
| `recovery_factor(returns)` | Total return over the absolute maximum drawdown. |
| `risk_of_ruin(returns, ruin=0.5)` | Chance of ever losing `ruin` of equity: `exp(-2 m L / s²)` on log returns (drift `m`, variance `s²`, `L = -ln(1 - ruin)`), 1.0 if the drift is not positive. |
| `adjusted_sortino(returns, periods_per_year, risk_free)` | Sortino divided by √2. |
| `omega_ratio(returns, threshold=0.0)` | Gains above the per-period threshold over losses below it. |
| `stability_of_timeseries(returns)` | R² of cumulative log wealth against time. |
| `sqn(trade_returns, max_trades=None)` | `sqrt(N) * mean / std` of per-trade results; `max_trades` caps N (Tharp suggests 100). |
| `edge_ratio(mae, mfe, norm=None)` | Mean favourable over mean adverse excursion; `norm` (for example entry ATR) scales each trade first. Feed it the `mae`/`mfe` columns of `trade_analysis`. |
| `equity_from_returns(returns, start=1.0)` | Compounded wealth path (one element longer than `returns`). |

### One implementation per metric

`sharpe_ratio`, `sortino_ratio`, `max_drawdown` and the historical `value_at_risk` / `conditional_value_at_risk` are the only implementations. `ask`, `research.validation`, `research.robustness`, `research.trades`, `hft.stats`, `rl.tune` and `portfolio` call them, so one series gives one number whichever entry point you use, with sample standard deviation (`n - 1`) and `None` for a flat series. Units differ on purpose in two places: `max_drawdown` is a non-positive *fraction* of the peak while `max_drawdown_amount(values)` is the same event in the *units of the curve* (a market maker's currency P&L, which can start at zero), and `portfolio.riskmeasures.max_drawdown` is a positive additive drawdown in return units (linear in the weights, so it can be optimised) unless `compounded=True`, which is `-max_drawdown`. Not a series Sharpe: `rl.rewards.DifferentialSharpe` is an exponentially weighted online estimate used as a reward.

### Historical VaR and CVaR

`value_at_risk(returns, level=0.95)` is the `ceil(level * T)`-th smallest loss (type-1, no interpolation) and `conditional_value_at_risk` is the Rockafellar-Uryasev expected shortfall, `VaR + E[(L - VaR)+] / (1 - level)`, which is coherent because the tail boundary is fractional. For losses `1..50` at 0.95 they give 48 and 49.2; the linearly interpolated quantile (`numpy.quantile` default, type 7) would give 47.55, and the mean of the worst three losses 49.0. The two agree with the tail mean only when `level * T` is an integer. `portfolio.risk.historical_var` / `historical_cvar`, `portfolio.riskmeasures.cvar` and `fund.risk` use this definition, so `risk.backtest` counts violations of the same number.

### Annualisation

`infer_periods_per_year(timestamps, default=252)` infers the periods per year of bars stamped in nanoseconds since 1970 by the rule in [methodology](methodology.md#annualization) (`default` replaces 252 for fewer than two stamps and for stamps that are not nanoseconds, which also raise the `UserWarning` `NOT_NANOSECONDS_WARNING`). `studio.audit` uses it on the dates of a returns file.

`resolve_periods_per_year(timestamps, periods_per_year=None, *, synthetic=None)` is the rule every report uses: the lab (`run_backtest_config` and its sweeps), the optimizer's lab and fast evaluators, the MCP `backtest`, `lockbox_open`, `optimize`, `walk_forward`, `factor_mine`, `factor_eval`, `portfolio_optimize` and `dataset_stats` tools, the app, the regime study and the Kelly growth of `ask`. It returns an `Annualization(periods_per_year, inferred, warning)`. An explicit `periods_per_year` always wins. Without one the value is inferred as above; only daily bars on every day of the week depend on `synthetic`, which says what the caller knows about the data. `synthetic=False` (real bars: a CSV, Parquet, SQL, lake or plugin source) gives 365, as for hourly bars of the same 24/7 market (24 × 365). `synthetic=True` (the built-in generator, whose calendar-day bars have a 252-bar year by construction, and data derived from it) gives 252. `synthetic=None`, for a caller that cannot tell, gives 252 with `warning` (`SEVEN_DAY_WARNING`), which says that a market trading every day needs `periods_per_year=365` and that `periods_per_year=252` silences it for calendar-day synthetic bars. `lab.summarize` called on its own puts it in the summary's warnings. The functions without a report emit it as a `UserWarning` that names the line of your call (`warn_annualization(clock)` does this for your own code): `performance_summary`, `fast.backtest`, `fast.sweep`, `fast.from_signals`, `fast.from_orders`, `Panel.periods_per_year`, `FastEvaluator`, `research.mining.mine`, `walk_forward_filter`, `Holdout.evaluate`, `backtest.compose.apply_weights`, `QuadrantRegimes.performance`, `research.diagnostics.diagnose` and `Study.record_backtest`. Passing `periods_per_year` never warns. The lab, the MCP tools, the app, the regime study and `ask` know the source and pass `True` or `False`, so their reports carry no such warning; `periods_per_year_inferred` still says that the value was inferred. A 1% monthly gain is a CAGR of `1.01**12 - 1 = 12.68%` on monthly bars; annualized with 252 it would read 1127%.

### Sharpe inference on raw returns

`psr(returns, sr_benchmark=0.0, rho=0.0)` and `dsr(returns, n_trials, sr_variance, rho=0.0)` compute the per-period Sharpe, skewness and *non-excess* kurtosis (`kurtosis(returns)`, 3 for a normal) internally, so the excess figure cannot be passed by mistake. `sr_variance` is the variance of the per-period Sharpe ratios across the trials actually run; the variance of annualized ratios is `periods_per_year` times larger and gives a DSR near 0 without any error. Both are `None` with fewer than four returns, a flat series or a practically constant one. `probabilistic_sharpe_ratio(sr, sr_benchmark, n_obs, skew, kurtosis, rho=0.0)` and `deflated_sharpe_ratio(sr, n_obs, skew, kurtosis, n_trials, sr_variance, rho=0.0)` stay for callers that already hold the moments.

`rho` is the first-order autocorrelation of the returns, `-1 < rho < 1`. The variance of the Sharpe estimate is then `(1+ρ)/(1−ρ) − (1+ρ+ρ²)/(1−ρ²)·skew·SR + (1+ρ²)/(1−ρ²)·(kurtosis−1)/4·SR²` (López de Prado, Lipton & Zoonekynd, 2025, "How to use the Sharpe ratio"); `rho=0` is the i.i.d. formula of Bailey & López de Prado and gives the same numbers to the last bit. Trending returns have fewer independent observations than periods: at ρ = 0.3 the i.i.d. PSR calls about 12% of zero-mean AR(1) series of 252 periods significant at 0.95, and the PSR with `rho=0.3` about 5%. A per-period Sharpe of 0.11 over 252 normal returns has a PSR of 0.959 at ρ = 0 and 0.899 at ρ = 0.3. The published deflated Sharpe example (annual Sharpe 2.5, 1250 daily returns, skewness −3, kurtosis 10, annual Sharpe variance 0.5 across trials) gives 0.9004 after 100 trials and 0.9505 after 46.

### Search-adjusted Sharpe

| Function | Result |
|---|---|
| `min_track_record_length(sr, sr_benchmark=0.0, skew=0.0, kurtosis=3.0, confidence=0.95, rho=0.0)` | Minimum number of observations for the PSR of `sr` against `sr_benchmark` to reach `confidence` (Bailey & López de Prado, 2012, eq. 13), rounded up. `sr` is per observation and `kurtosis` is non-excess; a nonzero `rho` uses the autocorrelated variance above (Sharpe 0.11, normal returns: 226 observations at ρ = 0, 418 at ρ = 0.3). `None` when `sr <= sr_benchmark`. |
| `min_backtest_length(n_trials, target_sharpe)` | Years after which the best of `n_trials` unskilled strategies is expected to stay below the annualised `target_sharpe`: `(E[max_N] / target)^2` (Bailey et al., 2014). The paper's bound `2 ln N / target^2` is a little larger. |
| `haircut_sharpe(sr, n_obs, n_tests, method="bhy", rank=1)` | Harvey & Liu (2015) haircut: the single-test p-value of `sr * sqrt(n_obs)` multiplied by the Bonferroni, Holm or BHY factor for `n_tests` tries, mapped back to an adjusted Sharpe and a `haircut` fraction. Normal returns; `adjusted_sharpe` is 0 when the adjusted p-value reaches 1. Checked against the paper's six-strategy example and its 20-year monthly example (annual Sharpe 0.75, 200 tests, adjusted about 0.32). |
| `haircut_t_stat(t_stat, n_tests, method="bhy", rank=1)` | The same adjustment for a t-statistic (Harvey & Liu, 2015; Harvey, Liu & Zhu, 2016): `adjusted_p_value`, `adjusted_t_stat` and `haircut`. `haircut_sharpe` is this function on `sr * sqrt(n_obs)`. |
| `t_stat_hurdle(n_tests, method="bhy", alpha=0.05, rank=1)` | The two-sided t-statistic a result must clear among `n_tests`: `alpha / factor` mapped through the normal quantile. Bonferroni with the 316 factors of Harvey, Liu & Zhu gives 3.78; one test gives 1.96. |
| `adjust_p_values(p_values, method="bhy")` | Adjusted p-values of a whole table, in input order: Bonferroni, Holm (running maximum, step-down) or BHY (running minimum, step-up). |
| `multiple_testing_discoveries(p_values, alpha=0.05, method="bhy")` | `True` where a hypothesis is rejected at `alpha` after the adjustment. |
| `post_publication_decay(estimate, stage="post_publication", decay=None)` | `estimate * (1 - decay)` with the McLean & Pontiff (2016) averages in `MCLEAN_PONTIFF_DECAY` (26 % lower out of sample, 58 % lower after publication, 97 US equity predictors). A prior to temper an expectation, never evidence; nothing applies it automatically. |

Harvey, Liu and Zhu (2016) work one example with ten t-statistics (their Table 4). At 5 % a single test accepts all ten; Bonferroni accepts three, Holm four and BHY six, and the functions reproduce those sets from the paper's printed p-values:

```python
from vietquant.analytics import multiple_testing_discoveries, post_publication_decay, t_stat_hurdle

p = [x / 100 for x in (4.66, 0.85, 2.71, 0.05, 3.00, 0.84, 0.00, 0.00, 0.60, 1.28)]  # tests 1..10, as printed
for method in ("bonferroni", "holm", "bhy"):
    flags = multiple_testing_discoveries(p, 0.05, method)
    print(f"{method:10s} {sum(flags)} discoveries: tests {[i + 1 for i, f in enumerate(flags) if f]}")
print("Bonferroni hurdle, 1 test and 316 factors:", round(t_stat_hurdle(1), 2), round(t_stat_hurdle(316, method="bonferroni"), 2))
print("a published Sharpe of 1.0 after the McLean-Pontiff prior:", round(post_publication_decay(1.0), 2))
```

```text
bonferroni 3 discoveries: tests [4, 7, 8]
holm       4 discoveries: tests [4, 7, 8, 9]
bhy        6 discoveries: tests [2, 4, 6, 7, 8, 9]
Bonferroni hurdle, 1 test and 316 factors: 1.96 3.78
a published Sharpe of 1.0 after the McLean-Pontiff prior: 0.42
```

The multiple-test hurdle of 2.78 that Hou, Xue and Zhang (2020) impose on their 452 anomalies is quoted from their abstract, not computed here. The BHY hurdles of Harvey, Liu and Zhu (3.39 at 1 % and 2.78 at 5 % in 2012) are implied by their sample of t-statistics, and `t_stat_hurdle(method="bhy")` is the closed form for one rank, which is stricter. `post_publication_decay` shrinks a number; it does not make a backtest out of sample.

`Study.report()` computes all three for the best trial, and `vietquant.stats.overfitting` adds White's Reality Check, Hansen's SPA and Romano-Wolf StepM (`reality_check`, `spa_test`, `stepm_test`, `snooping_tests`); see [Studies](studies.md).

Drawdown functions take an **equity curve**. `drawdown_records(equity)` returns a list of frozen `Drawdown(start, valley, end, depth, bars_down, bars_recovery)` records, one per episode: `start` is the peak, `end` the first index back at or above it (`None` while open), `length` is `end - start`. `average_drawdown(equity)` is the mean episode depth.

```python
import vietquant.analytics as va

returns = [0.01, -0.02, 0.015, 0.004, -0.008, 0.012, 0.0, -0.03, 0.02, 0.011] * 6
print("ulcer", round(va.ulcer_index(returns), 4))
print("upi", round(va.ulcer_performance_index(returns), 2))
print("tail", round(va.tail_ratio(returns), 3), "g2p", round(va.gain_to_pain(returns), 3))
print("payoff", round(va.payoff_ratio(returns), 3), "w/l", round(va.win_loss_ratio(returns), 3))
print("streaks", va.consecutive_wins(returns), va.consecutive_losses(returns))
print("kelly", round(va.kelly_criterion(returns), 3), round(va.kelly_criterion(returns, "continuous"), 2))
print("recovery", round(va.recovery_factor(returns), 2), "ruin50", round(va.risk_of_ruin(returns), 4))
print("omega", round(va.omega_ratio(returns), 3), "stability", round(va.stability_of_timeseries(returns), 3))
equity = va.equity_from_returns(returns, 100.0)
for d in va.drawdown_records(equity)[:2]:
    print(d.start, d.valley, d.end, round(d.depth, 4), d.bars_down, d.bars_recovery)
print("avg dd", round(va.average_drawdown(equity), 4))
print(round(va.sqn([0.02, -0.01, 0.03, 0.01, -0.02, 0.04]), 3), round(va.edge_ratio([0.01, 0.02], [0.03, 0.05]), 2))
```

```text
ulcer 0.0124
upi 30.81
tail 0.667 g2p 0.241
payoff 0.621 w/l 2.0
streaks 3 1
kelly 0.13 5.86
recovery 2.66 ruin50 0.0006
omega 1.241 stability 0.812
1 2 6 -0.02 1 4
7 8 10 -0.03 1 2
avg dd -0.025
1.234 2.67
```

Each line is one statistic; the two drawdown lines are `start valley end depth bars_down bars_recovery` of the first two episodes.

## 2. Benchmark-relative metrics, cash flows and calendars

* `up_capture(returns, benchmark)` and `down_capture(returns, benchmark)`: geometric mean return in benchmark-up (or -down) periods over the benchmark's own, as empyrical defines them. `up_down_capture` is their ratio.
* `beta_alpha(returns, benchmark, periods_per_year=252, risk_free=0.0)`: OLS beta and annualized alpha. With a `risk_free` rate (annual, or one simple rate per period) both series are taken in excess of it, so alpha is Jensen's alpha; with `0` it is the intercept on raw returns. `performance_summary` passes its `risk_free`, so its `alpha` is Jensen's alpha whenever a rate is set. A strategy earning 1 bp a day plus half the benchmark has a raw alpha of 2.52% a year, and a Jensen's alpha of 0.02% against a 5% rate.
* `rolling_beta(returns, benchmark, window)` and `rolling_alpha(returns, benchmark, window, periods_per_year=252)`: OLS over each trailing window; leading entries are `None`.
* `twr_returns(values, cash_flows)` and `time_weighted_return(values, cash_flows)`: `values[i]` is the portfolio value at the end of period `i` *including* the net external flow `cash_flows[i]` (deposit positive). A deposit is never counted as performance, so the result is the same however much cash you add or remove.
* `sessions_per_year(calendar, years)` and `annualization_factor(calendar, years, bars_per_session=1)`: count the trade dates (the days of daily bars) of a `TradingCalendar` (for example a Vietnamese venue's) instead of assuming 252, and pass the result as `periods_per_year`. Trade dates, not trading days: a CME Globex calendar trades on Sunday evenings and holidays but books them on the next business day, so it counts about 251 a year (2023-2025), as the NYSE does, and spot FX 261.

## 3. Monte Carlo risk

`montecarlo(returns, sims=1000, bust=-0.2, goal=0.5, method="iid", seed=0, *, block=None, horizon=None, compound=True, periods_per_year=252)` resamples the returns into `sims` paths of `horizon` periods (default: the sample length). `"iid"` draws periods with replacement; `"block"` concatenates circular blocks of `block` periods (default √n) to keep serial dependence. It returns `bust_probability` (cumulative return reaches `bust` at any time), `goal_probability`, `bust_first_probability`, `goal_first_probability` and `{mean, std, p05, p25, p50, p75, p95}` dictionaries for `final_return`, `cagr`, `sharpe` and `max_drawdown`. `compound=False` adds returns instead of compounding them, which gives an exact random walk (the gambler's-ruin closed form `P(bust first) = goal / (goal + |bust|)` holds for symmetric ±1 steps).

```python
import math
from datetime import UTC
import vietquant.analytics as va
from vietquant.markets.base import TradingCalendar

bench = [0.02, -0.01, 0.03, -0.02, 0.01, -0.005]
strat = [0.03, -0.005, 0.035, -0.01, 0.012, -0.002]
print("capture", round(va.up_capture(strat, bench), 3), round(va.down_capture(strat, bench), 3))
print("rolling beta", [None if b is None else round(b, 2) for b in va.rolling_beta(strat, bench, 4)])

values = [100.0, 110.0, 110.0 * 0.95 + 50.0]       # +10%, then -5% and a 50 deposit at the end
print("twr", round(va.time_weighted_return(values, [0.0, 0.0, 50.0]), 4))
cal = TradingCalendar("demo", UTC, [])             # Monday-Friday, no holidays
print("sessions", va.sessions_per_year(cal, [2023, 2024]), "periods_per_year", va.annualization_factor(cal, [2023]))

mc = va.montecarlo([0.01, -0.012, 0.02, -0.015, 0.008] * 12, sims=500, bust=-0.1, goal=0.2, seed=7)
print(mc["bust_probability"], mc["goal_probability"], round(mc["max_drawdown"]["p50"], 3))
print({k: round(v, 3) for k, v in mc["cagr"].items()})
```

```text
capture 1.283 0.485
rolling beta [None, None, None, 0.97, 0.91, 0.91]
twr 0.045
sessions 261.0 periods_per_year 260
0.054 0.35 -0.072
{'mean': 0.838, 'std': 0.861, 'p05': -0.191, 'p25': 0.266, 'p50': 0.66, 'p75': 1.197, 'p95': 2.523}
```

The first line is the capture ratios (up 1.28, down 0.49), then the rolling beta, the time-weighted return of the deposit example (+4.5%, whatever the 50 deposit), the average sessions per year of a Monday–Friday calendar, the bust and goal probabilities with the median max drawdown, and the CAGR distribution.

## 4. Factor reports (Alphalens parity)

`factor_report(table, factor, *, horizons, quantiles, universe, index, tz, groups, demean, group_neutral, ic_method, max_loss, extended, autocorr_periods, market_returns)` keeps its old output and adds, only when you ask:

| Option | Effect |
|---|---|
| `groups={symbol: group}` | Adds the `ic_by_group` table (`group, horizon, mean_ic, std_ic, t_stat, p_value, n_dates`). |
| `demean=True` | Subtracts the per-date mean from forward returns before the quantile means (ICs unchanged). |
| `group_neutral=True` | Demeans factor and returns inside each group per date and forms quantiles inside each group. Needs `groups`; ungrouped and single-name groups are dropped. |
| `ic_method="spearman"` or `"pearson"` | Rank IC (default) or linear IC. For a bivariate normal pair the Pearson IC of `return + noise` is `1 / sqrt(1 + s²)` and the Spearman IC is `(6 / π) asin(ρ / 2)`. |
| `max_loss=0.35` | Raises `ValueError` when more than this share of rows with a factor value cannot enter the IC of some horizon. The shares are always in `summary["data_loss"]`. Off by default. |
| `extended=True` | Adds `ic_monthly`, `rank_autocorr` (Spearman of cross-sectional ranks at `t` versus `t - p`), `factor_returns` (dollar-neutral portfolio weighted by the demeaned factor, gross exposure 1), `spread_ci` and `summary["mean_rank_autocorr"]`, `summary["mean_turnover_by_quantile"]`. |
| `market_returns={ts: r}` or `{horizon: {ts: r}}` | With `extended`, fills `factor_alpha_beta` (OLS of the factor portfolio on the market: `alpha, beta, alpha_t, beta_t, alpha_p, beta_p, r2, n`). |

`ic_summary` always has the extra columns `p_value` (two-sided t-test of mean IC = 0), `skew` and `kurtosis` of the per-date ICs. `spread_ci` is the top-minus-bottom spread per horizon with a Newey-West standard error using `horizon - 1` lags (forward returns of horizon `h` overlap, so the plain error is too small), the t-statistic, p-value and a normal 95% interval. `factor_alpha_beta(factor_returns, market_returns)` is also available on its own. `FactorReport.to_dict()` includes the optional tables only when they exist.

```python
import random
from datetime import UTC, datetime, timedelta
from vietquant.features import factor_report
from vietquant.tables import Table

rng = random.Random(1)
sectors = {f"S{s:02d}": f"G{s % 4}" for s in range(80)}
cols = {"ts": [], "symbol": [], "alpha": [], "fwd_ret_1": [], "fwd_ret_5": []}
for d in range(60):
    ts = datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=d)
    for sym in sectors:
        ret = rng.gauss(0, 0.01)
        cols["ts"].append(ts); cols["symbol"].append(sym)
        cols["alpha"].append(ret + rng.gauss(0, 0.01))           # signal-to-noise 1
        cols["fwd_ret_1"].append(ret); cols["fwd_ret_5"].append(ret + rng.gauss(0, 0.01))
panel = Table(cols)
market = {ts: 0.0005 for ts in dict.fromkeys(cols["ts"])}
report = factor_report(panel, "alpha", horizons=[1, 5], quantiles=4, groups=sectors,
                       extended=True, market_returns=market, ic_method="pearson")
print({k: round(v, 3) for k, v in list(report.ic_summary.rows())[0].items() if v is not None})
print("ic by group:", [(r["group"], round(r["mean_ic"], 2)) for r in report.ic_by_group.rows() if r["horizon"] == 1])
print("months:", [(r["month"], round(r["mean_ic"], 2)) for r in report.ic_monthly.rows() if r["horizon"] == 1])
print("rank autocorr:", {k: round(v, 3) for k, v in report.summary["mean_rank_autocorr"].items()})
sp = [r for r in report.spread_ci.rows()][0]
print("spread", round(sp["mean_spread"], 4), "+-", round(sp["se"], 4), "t", round(sp["t_stat"], 1))
print("data loss:", report.summary["data_loss"])
neutral = factor_report(panel, "alpha", horizons=[1], groups=sectors, group_neutral=True, max_loss=0.2)
print("group-neutral IC", round(next(neutral.ic_summary.rows())["mean_ic"], 3))
```

```text
{'horizon': 1, 'mean_ic': 0.712, 'std_ic': 0.059, 'ic_ir': 12.017, 't_stat': 93.081, 'hit_rate': 1.0, 'n_dates': 60, 'p_value': 0.0, 'skew': -0.549, 'kurtosis': 0.402}
ic by group: [('G0', 0.68), ('G1', 0.71), ('G2', 0.69), ('G3', 0.72)]
months: [('2024-01', 0.72), ('2024-02', 0.7)]
rank autocorr: {'1': 0.009}
spread 0.0179 +- 0.0003 t 57.4
data loss: {'1': 0.0, '5': 0.0}
group-neutral IC 0.682
```

The IC is about 0.71 (Pearson IC of `return + equally large noise`, in line with `1 / sqrt(2) = 0.707`); the rank autocorrelation of a random factor is about 0; the neutral IC stays high because the factor here carries no sector information.

## 5. Event studies

`event_study(events, prices, *, window=(-5, 20), benchmark=None, model="market_adjusted", estimation=(-130, -31), by_quantile=None, quantiles=3, n_boot=500, alpha=0.05, seed=0)` returns an `EventStudyResult` with `table`, `events` and `skipped`.

* `events` is a table with `symbol` and `ts` (aware datetime or integer nanoseconds). Offset 0 is the first bar at or after `ts`; stamp an after-close announcement with the next session.
* `prices` is `{symbol: (timestamps_ns, closes)}`; `benchmark` is one such pair, aligned by timestamp.
* `model`: `"market_adjusted"` (return minus benchmark), `"mean_adjusted"` (minus the stock's mean over the estimation window), `"market_model"` (alpha and beta fitted by OLS on the estimation window; needs `benchmark`).
* `table` columns: `group, offset, avg_ar, ar_t_stat, car, se, t_stat, p_value, ci_low, ci_high, n`. CAR accumulates from the first window offset. `se`, `t_stat` and `p_value` are cross-sectional across events; the interval is a seeded percentile bootstrap of whole events.
* `by_quantile="column"` splits events into `quantiles` buckets of that column (groups `q1`...), next to the `all` group.
* Events that cannot be measured (outside the price history, unknown symbol, incomplete estimation window) are listed in `skipped` with a reason; none are dropped silently.

```python
import random
from datetime import UTC, datetime, timedelta
from vietquant.core.domain import to_ns
from vietquant.research.event_study import event_study
from vietquant.tables import Table

rng = random.Random(3)
start = datetime(2024, 1, 1, tzinfo=UTC)
stamps = [to_ns(start + timedelta(days=i)) for i in range(400)]
market = [rng.gauss(0.0003, 0.008) for _ in range(400)]
bench = [100.0]
for r in market[1:]:
    bench.append(bench[-1] * (1 + r))
prices, symbols, when = {}, [], []
for s in range(30):
    day = 150 + 3 * s                                    # one announcement per stock
    close = [50.0]
    for t in range(1, 400):
        close.append(close[-1] * (1 + market[t] + rng.gauss(0, 0.01) + (0.02 if t == day else 0.0)))
    prices[f"S{s:02d}"] = (stamps, close)
    symbols.append(f"S{s:02d}"); when.append(start + timedelta(days=day))
events = Table({"symbol": symbols, "ts": when})
res = event_study(events, prices, benchmark=(stamps, bench), model="market_model", window=(-3, 10), n_boot=300, seed=1)
for r in res.table.rows():
    if r["offset"] in (-1, 0, 10):
        print(r["offset"], round(r["car"], 4), round(r["ci_low"], 4), round(r["ci_high"], 4), r["n"])
print(len(res.skipped), "skipped")
```

```text
-1 0.0013 -0.0046 0.0081 30
0 0.0217 0.0141 0.0299 30
10 0.02 0.0019 0.0334 30
0 skipped
```

The planted jump is +2% on day 0, so the CAR before the event is about 0 (its interval contains 0) and from offset 0 on it is about 0.02 with an interval that contains 0.02. HOSE/HNX price bands cut the day-0 reaction, so use windows that extend a few sessions after the event.

## 6. Robustness

`vietquant.research.robustness` never imports an engine. You write a small `run` callable around your backtest or `fast` sweep. Bars are `{"open": [...], "high": [...], "low": [...], "close": [...], "volume": [...]}` (only `close` is required). Resampling moves whole bars expressed relative to the previous close, so intrabar shape, volume and daily-band limits stay realistic.

| Function | What it does |
|---|---|
| `resample_bars(bars, scheme="shuffle", block=None, seed=0)` | One resampled copy: `"shuffle"` permutes bars, `"block"` concatenates circular blocks, `"mirror"` is `mirror_ohlc`. |
| `mirror_ohlc(bars)` | Negates every simple return exactly (`x -> 2 - x` relative to the previous close, high and low swapped). Buy-and-hold Sharpe flips sign exactly. |
| `perturb_ohlc(bars, noise=0.1, kind="range", seed=0)` | Gaussian noise on opens and closes, scaled by the bar range (`"range"`, clamped into the bar) or relative (`"pct"`, high/low widened). |
| `permutation_search_test(run, bars, *, n_perm=200, scheme="shuffle", block=None, seed=0)` | `run(bars)` returns `{candidate: objective}` for the whole search. The best objective on real bars is compared with the best of the same search on each resampled copy; `p_value = (1 + #(null >= observed)) / (n_perm + 1)`. The null contains the maximum over the grid, so the search itself is accounted for. Returns `PermutationResult(observed, observed_key, p_value, null, n_perm, scheme)`. |
| `execution_sensitivity(run, delays=(0, 1, 2), fee_scales=(1, 2, 5))` | Calls `run(delay=d, fee_scale=s)` over the grid; returns a table of metrics. |
| `random_signal_baseline(returns, n_trades, holding, *, n=1000, observed=None, statistic="total_return", cost=0.0, side=1, seed=0)` | Random non-overlapping trades with the same count and holding periods; returns `BaselineResult(null, observed, p_value, mean, std)`. `statistic` is `"total_return"`, `"mean"`, `"sharpe"` or a callable. |
| `ablate(run, filters, include_only=False)` | `run(active_filters)`; rows `all`, `without:<f>` (and `only:<f>`, `none`) with deltas against `all`. |
| `ohlc_robustness(run, bars, *, noises, n, kind, mirror, metric, seed)` | Score distribution on the original, mirrored and noisy bars. |

```python
import random
from vietquant.research.robustness import (ablate, execution_sensitivity, mirror_ohlc,
    ohlc_robustness, permutation_search_test, random_signal_baseline)

rng = random.Random(5)
close, prev = [100.0], 0.0
for _ in range(399):
    prev = 0.3 * prev + rng.gauss(0, 0.01)             # mildly trending returns
    close.append(close[-1] * (1 + prev))
bars = {"close": close}

def search(b):                                         # best-of-grid: momentum lookbacks
    r = [y / x - 1 for x, y in zip(b["close"], b["close"][1:])]
    out = {}
    for L in (2, 5, 10, 20):
        pnl = [(1 if sum(r[t - L:t]) > 0 else -1) * r[t] for t in range(L, len(r))]
        m = sum(pnl) / len(pnl)
        out[f"L{L}"] = m / (sum((x - m) ** 2 for x in pnl) / (len(pnl) - 1)) ** 0.5
    return out

res = permutation_search_test(search, bars, n_perm=99, scheme="shuffle", seed=1)
print(res.observed_key, round(res.observed, 3), "p =", res.p_value)
print(execution_sensitivity(lambda delay, fee_scale: round(1.0 - 0.3 * delay - 0.1 * fee_scale, 2),
                            delays=(0, 1), fee_scales=(1, 5)).to_csv())
rets = [y / x - 1 for x, y in zip(close, close[1:])]
base = random_signal_baseline(rets, n_trades=8, holding=5, n=200, observed=0.05, seed=2)
print("random baseline mean", round(base.mean, 4), "p(obs=5%) =", round(base.p_value, 3))
tbl = ablate(lambda active: {"sharpe": round(0.5 + 0.4 * ("trend" in active) - 0.1 * ("calm" in active), 2)},
             ["trend", "calm"])
print([(r["variant"], r["sharpe"], round(r["sharpe_delta"], 2)) for r in tbl.rows()])
m = mirror_ohlc(bars)
print("mirror return", round(m["close"][-1] / m["close"][0] - 1, 4), "original", round(close[-1] / close[0] - 1, 4))
```

```text
L2 0.234 p = 0.01
delay,fee_scale,value
0,1.0,0.9
0,5.0,0.5
1,1.0,0.6
1,5.0,0.2

random baseline mean 0.002 p(obs=5%) = 0.284
[('all', 0.8, 0.0), ('without:trend', 0.4, -0.4), ('without:calm', 0.9, 0.1)]
mirror return -0.0169 original -0.0311
```

The first line is the best candidate of the search and its permutation p-value (the returns here are mildly autocorrelated, so a momentum rule really does beat shuffled data). The delay/fee table, the random-timing mean, the ablation deltas and the mirror result follow. The mirror's compounded total differs from the original's negative because compounding is not linear; its mean return and Sharpe are exact negatives.

## 7. Trade tables

All functions here work on the round-trip table of a run (`run.tables()["trades"]`) or the output of `trade_analysis`.

* `trade_breakdown(trades, by="symbol", *, holding=None, holding_bins=4, tz=UTC)`: groups by one or several columns (`tag`, `exit_reason`, `symbol`, `side`...) or the derived keys `weekday`, `month` (`YYYY-MM`), `month_of_year`, `year`, `holding`. Columns: the keys, then `trades, wins, draws, losses, win_rate, total_pnl, avg_pnl, profit_factor, avg_return, avg_holding`. Counts and totals always sum to the table's totals. Engine trade tables do not carry exit tags yet; add a `tag` or `exit_reason` column to group by it.
* `expectancy(win_rate, risk_reward)`: `R * W - (1 - W)` (W = 0.28, R = 5 gives 0.68).
* `edge_scan(trades, stops, *, mae="mae", ret="return")`: re-scores the trades under each fixed stop (a trade whose adverse excursion reached the stop exits at exactly `-stop`; no gap, no stop fee). It is a screen over the trades you already took; it does not re-simulate entries.
* `shuffle_trades(trades, n=1000, seed=0)`: re-orders trades; the compounded total never changes, the drawdown does. `drawdown_percentile` is the share of shuffles milder than the observed drawdown.
* `rule_significance(signals, returns, n=1000, seed=0, *, block=1.0, detrend=True)`: `signals[i]` is the position decided at bar `i`, `returns[i]` the forward return it earns. The null keeps the signals and stationary-bootstraps the zero-centred returns. With `detrend=True` only timing skill is tested; with `False` drift counts too.

```python
import random
from datetime import UTC, datetime, timedelta
from vietquant.research.trades import edge_scan, rule_significance, shuffle_trades, trade_breakdown
from vietquant.tables import Table

rng = random.Random(2)
rows = []
for i in range(40):
    entry = datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=3 * i)
    ret = rng.gauss(0.004, 0.03)
    rows.append((entry, entry + timedelta(days=rng.randint(1, 8)), ret, rng.choice(["trend", "revert"]),
                 rng.choice(["stop", "target", "time"]), abs(rng.gauss(0.01, 0.01)) + max(-ret, 0)))
trades = Table({"symbol": ["AAA"] * 40, "direction": ["long"] * 40,
    "entry_ts": [r[0] for r in rows], "exit_ts": [r[1] for r in rows],
    "pnl": [1000 * r[2] for r in rows], "return": [r[2] for r in rows],
    "holding_seconds": [(r[1] - r[0]).total_seconds() for r in rows],
    "tag": [r[3] for r in rows], "exit_reason": [r[4] for r in rows], "mae": [r[5] for r in rows]})
for r in trade_breakdown(trades, "tag").rows():
    print(r["tag"], r["trades"], round(r["win_rate"], 2), round(r["total_pnl"], 1), round(r["profit_factor"], 2))
print(dict(zip(*[trade_breakdown(trades, "weekday")[c] for c in ("weekday", "trades")], strict=True)))
for r in edge_scan(trades, [0.01, 0.03, 0.05]).rows():
    print(r["stop"], r["stopped"], round(r["win_rate"], 2), round(r["risk_reward"], 2), round(r["expectancy"], 2))
sh = shuffle_trades(trades["return"], n=500, seed=1)
print(round(sh["final_return"], 4), round(sh["observed_max_drawdown"], 3), round(sh["max_drawdown"]["p05"], 3), round(sh["drawdown_percentile"], 3))
sig = [rng.choice([-1, 1]) for _ in range(300)]
fwd = [rng.gauss(0, 0.01) + 0.002 * s for s in sig]
print({k: round(v, 5) for k, v in rule_significance(sig, fwd, n=199, seed=1).items()})
```

```text
revert 23 0.65 296.8 3.01
trend 17 0.59 224.8 2.65
{'Mon': 6, 'Tue': 5, 'Wed': 6, 'Thu': 6, 'Fri': 5, 'Sat': 6, 'Sun': 6}
0.01 31 0.23 3.88 0.1
0.03 7 0.62 1.63 0.65
0.05 3 0.62 1.37 0.48
0.6461 -0.071 -0.12 0.428
{'observed_mean': 0.00195, 'null_mean': -2e-05, 'null_std': 0.00058, 'p_value': 0.005, 'n': 199, 'observations': 300}
```

The breakdown lines are `tag trades win_rate total_pnl profit_factor`; the scan lines are `stop stopped win_rate risk_reward expectancy`.

## Limits and not modelled

* `risk_of_ruin` is an infinite-horizon diffusion approximation; use `montecarlo` for finite horizons and fat tails.
* The event study assumes bars are trading sessions; it does not skip suspensions or limit-locked days for you, and `by_quantile` ignores events whose sort value is missing.
* Factor reports keep the symbol-to-group map fixed over time; pass a point-in-time map yourself for sector changes.
* Permutation and mirror tests need your `run` to be deterministic given the bars. Their p-values describe the *search you ran*; widening the grid afterwards invalidates them.
* `edge_scan` does not model gaps through the stop or re-entries; `rule_significance` assumes the returns are close to exchangeable inside a block.
