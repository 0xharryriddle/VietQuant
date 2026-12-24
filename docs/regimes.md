# Market regimes

Every strategy is implicitly a bet on a regime: trend followers bleed in choppy markets, and mean-reversion systems suffer in strong trends. This guide shows how to describe regimes, classify them without look-ahead, measure how strategies behave in each one, and check whether a regime filter adds a real edge or just reduces exposure.

Everything below is pure Python. Decision-time outputs are **causal**: they use only data available at the close of the bar. Look-ahead variants exist for teaching and are labelled as such. For a complete, runnable walk-through, see [`examples/notebooks/03_market_regimes.ipynb`](../examples/notebooks/03_market_regimes.ipynb).

## 1. Two dimensions: direction and volatility

| | Quiet | Volatile |
|---|---|---|
| **Trending** | `trend_quiet` | `trend_volatile` |
| **Ranging** | `range_quiet` | `range_volatile` |

Volatility clusters, so it is predictable. Direction is much less so. Check the difference before relying on either:

```python
import vietquant as vq

vq.acf_table(returns, 40)                     # lag, acf, lower, upper (Bartlett), q_stat, p_value (Ljung–Box)
vq.acf_table([abs(r) for r in returns], 40)   # significant at many lags = volatility clustering
vq.variance_ratio_test(returns, 5)            # Lo–MacKinlay: > 1 trending, < 1 mean-reverting (robust z)
vq.hurst_exponent(returns)                    # ≈ 0.5 random walk (Anis–Lloyd corrected R/S)
vq.fit_garch(returns)                         # GARCH(1,1): persistence, half-life, forecasts
```

## 2. Indicators

| Volatility | Directionality |
|---|---|
| `realized_vol`, `atr_pct`, `garch` (expanding-window refit, one-step-ahead forecast) | `efficiency_ratio` (Kaufman), `adx` (Wilder), `variance_ratio`, `hurst`, `regression_r2` (also `regression_slope`) |

All of these exist as plain functions in `vietquant.stats` and as [feature specs](features.md), for example `"efficiency_ratio:20"`, `"adx:14"`, `"variance_ratio:5:120"`, `"hurst:100"`, `"garch_vol"` and `"percentile_rank:efficiency_ratio:252"`.

Absolute thresholds break as markets change, so compare each indicator with its own past instead. `rolling_percentile_rank(x, 252)` gives the share of the last 252 values at or below the current one.

## 3. Classify

**Rule-based** classification compares rolling percentiles with quantile thresholds:

```python
spec = vq.RegimeSpec(volatility="realized_vol", direction="efficiency_ratio",
                     percentile_window=252, vol_quantile=0.7, dir_quantile=0.55,
                     hysteresis=0.05, min_duration=5)
result = vq.classify_regimes(data, "IDX", spec)
result.table          # ts, close, ret, vol, direction, vol_pct, dir_pct, high_vol, trending, regime
result.share()        # time share per regime
result.mask(["trend_quiet", "trend_volatile"])   # tradable flags, lagged by spec.shift (1 bar)
```

`dir_window` must be at least 32 for `hurst`, 4 for `variance_ratio` and 3 for `regression_r2` (2 otherwise); `RegimeSpec` rejects a smaller one, so `direction="hurst"` needs `dir_window=32` or more (the default is 20).

**Statistical** classification uses a Gaussian Hidden Markov Model:

```python
hmm = vq.hmm_regimes(data, "IDX", n_states=2, features=("ret", "vol"),
                     train_end=datetime(2015, 1, 1, tzinfo=UTC), probabilities="filtered")
```

Use `vol` (20-bar return volatility) as a feature rather than `abs_ret`. A single bar's absolute return is too noisy: a model built on it flips state almost every bar.

The model is fitted only on data up to `train_end`. States are ordered by variance, so state 0 is always the calm one. `vq.GaussianHMM` is the underlying model, with `fit`, `filter`, `smooth`, `viterbi` and `score`. After `fit`, `converged` says whether EM stopped on its tolerance (`False`: it used all `n_iter` iterations) and `loglik_trace` holds the log-likelihood per iteration, which never decreases. No state variance falls below `min_variance` (default `1e-4`) times the feature's variance in the training data, so the floor scales with the data: returns in percent give the same model as fractional returns (up to the EM tolerance), and the calm state of quiet one-minute bars is not held at a fixed variance.

A **statistical jump model** (Aydınhan, Kolm, Mulvey and Shu 2024) clusters return features and penalises every switch, so its regimes persist by construction:

```python
jm = vq.jump_regimes(data, "IDX", n_states=2, jump_penalty=50.0,
                     train_end=datetime(2015, 1, 1, tzinfo=UTC))
jm.table             # ts, ret, state, p_state_0, p_state_1
jm.states            # per state: share, mean return, volatility, mean spell length
```

`online=True` (the default) labels each bar from features up to that bar; `online=False` back-tracks the whole-sample path and is flagged `look_ahead`. `continuous=True` fits the continuous model with state probabilities. See [research methods](research-methods.md#statistical-jump-models).

## 4. Look-ahead traps

| Trap | Wrong | Right |
|---|---|---|
| Thresholds | Percentiles of the full sample (`RegimeSpec(full_sample=True)`, flagged `look_ahead`) | Rolling percentiles (the default) |
| HMM | `probabilities="smoothed"`, the forward–backward pass that uses the whole series | `"filtered"`, forward-only |
| Jump model | `online=False`, the back-tracked whole-sample path | `online=True`, the forward value at each bar |
| Unclosed bars | Acting on the bar that produced the signal | `shift=1`: the regime at close *t* applies to bar *t + 1* |

## 5. Persistence, lag and whipsaw

```python
p = vq.regime_persistence(result.labels)
p.transition, p.durations, p.spells, p.n_switches
vq.indicator_lag(20, kind="rolling_mean", min_duration=5)   # bars an indicator needs to notice a change
```

When regimes are shorter than the lag of the indicator, the classifier mostly arrives late. A single threshold flips back and forth around its boundary. `hysteresis` (enter above `q + h`, exit below `q − h`) and `min_duration` reduce those switches; compare `n_switches` with and without them.

## 6. Use a regime

| Use | How |
|---|---|
| Binary filter | `vq.apply_regime(returns, result.mask(allowed), shift=0)`: the mask is already lagged by `spec.shift`, so it must not be lagged again. In the engine, add `"regime": {"mode": "filter", "allow": [...]}` to a backtest config. |
| Position sizing | `"regime": {"mode": "size", "sizes": {"trend_quiet": 1, "trend_volatile": 0.5, "range_quiet": 0.25, "range_volatile": 0}}` |
| Parameter adaptation and allocation | Run each variant, then combine the return series with the lagged labels. The regime study does this for you. |

In the engine, `RegimeGatedStrategy` uses only closed-bar regimes. The summary gains `regime`: time shares, performance per regime of the unfiltered strategy, and exposure. See [`examples/lab/backtest_regime.json`](../examples/lab/backtest_regime.json).

```python
vq.regime_performance(strategy_returns, [None] + result.labels[:-1])   # regime_label, sharpe, hit rate, drawdown
```

## 7. Trade-level analysis

```python
trades = vq.trade_analysis(run, risk="atr:14", indicators={"er": "efficiency_ratio:20"})
vq.correlation_report(trades, "er_entry", "r_multiple")        # Pearson and Spearman with p-values
vq.binned_analysis(trades, "er_entry", "r_multiple", bins=5)   # bootstrap CIs, Benjamini–Hochberg flags
vq.heatmap_analysis(trades, "vol_entry", "er_entry", "r_multiple", bins=(4, 4))
```

- R-multiples express P&L in units of the risk at entry. The risk can be ATR (`atr:14`), volatility (`vol:20`) or a percentage (`pct:0.02`).
- `mae` and `mfe` are the worst and best excursions while the trade was open, as a fraction of the entry price. `mae_r` and `mfe_r` express them in R.
- Indicators are read at the closed bar before entry.
- A trade held across a split, bonus issue or ticker change is measured on the bars of each ticker it was held in, with the prices before each change divided by its share ratio, so the path, the entry price and the risk are all per share held at the exit, and cash paid for a fraction of a share counts from the change on; the indicators are those of the entry ticker. The path ends with the last bar before the exit, also when the exit (a delisting payoff) falls on a day without a bar. A position seeded before its ticker's first bar is measured from that bar, without risk or indicators.

Correlation can miss a non-linear relation, so bin the trades. Wide confidence intervals mean the sample is too small to conclude anything.

## 8. Data snooping and validation

`vq.snooping_experiment()` shows that 50 random bins on pure noise produce a "significant" bin most of the time, and how Benjamini–Hochberg control fixes that. Validate the **filter only**, keeping the strategy parameters fixed:

```python
sel = vq.select_threshold(is_returns, is_score, hysteresis=0.05, min_duration=5)        # plateau-smoothed curve
wf = vq.walk_forward_filter(returns, score, ts, first_is_end=..., step=252,
                            holdout_start=..., hysteresis=0.05, min_duration=5)        # anchored, expanding IS
wf.folds, wf.stitched_sharpe, wf.threshold_stability
vq.random_filter_benchmark(returns[oos], position[oos], n=1000, preserve="spells")     # unfiltered returns; same exposure and spell lengths
vq.Holdout(returns, score, ts, start=holdout_start).evaluate(sign=..., q=...)          # one evaluation, then HoldoutUsedError
```

- The metric is the Sharpe ratio of the filtered daily returns (`analytics.sharpe_ratio`, sample standard deviation), with time out of the market counted as zero return. A filter therefore cannot win just by trading less. A filter that never trades has no Sharpe: it is `None` in the results, and ranks as 0.0 when thresholds are smoothed or compared with random timing.
- `walk_forward_filter` and `Holdout.evaluate` annualise with the periods per year of `ts` when they are datetimes (52 for weekly bars, 252 for daily ones, also on every day of the week, with a `UserWarning`, since `ts` do not say whether the bars are real) and with 252 when `ts` are bar numbers. The regime study knows its data source: real daily bars on every day of the week get 365 there, its `"synthetic"` data 252. `select_threshold`, `evaluate_filter` and `random_filter_benchmark` see returns only and use 252 unless you pass `periods_per_year`.
- `Holdout` is single use per process by default. Pass `store=` (a file path, or a `Study`, whose sibling file `<db>.holdout.sqlite` is used) and the single use is also remembered by every later process: the file keys the realised return segment and timestamps, not the chosen score or warm-up (older entries are recognisable only for the original inputs), and keeps the one result, and a second `evaluate` raises `HoldoutUsedError` even after a restart. `Study.seal` / `open_lockbox` keep their own record in the study database.
- Select from a plateau, not a peak.
- If the filter does not sit in the right tail of the random-filter distribution, it adds no edge beyond reducing exposure. Give `random_filter_benchmark` the unfiltered returns and the filter's position: each random mask replaces the real one. Already filtered returns (`wf.oos_returns`) leave the random masks only the bars where the filter was in, and the percentile then says little.

## 9. Everything at once

`vietquant regime study CONFIG --html study.html` runs the full workflow from one JSON config and writes a dashboard. The **Regimes** page of `vietquant app` does the same interactively. R users call `vq_regime_study()` (see [R](r.md)).

The config takes optional model blocks next to the rule-based spec: `"hmm": {"n_states": 2, "features": ["ret", "vol"], "train_end": ISO}` and `"jump": {"n_states": 2, "jump_penalty": 50, "kinds": ["ret", "dd_log", "sortino"], "halflives": [5, 20, 60], "continuous": false, "train_end": ISO}` (every key optional; `examples/lab/regime_study.json` sets both). Each adds its tables (`hmm*`, `jump`, `jump_insample`, `jump_states`, `jump_transition`), a dashboard panel with a look-ahead toggle, and a causal and a look-ahead row per strategy in the look-ahead section. Without `train_end` the model is fitted on the whole sample and the study warns that even its causal labels are in-sample. `vietquant regime jump FILE --symbol S` labels one symbol from the shell.

References: Hamilton (1989), *A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle*; Lo and MacKinlay (1988), *Stock Market Prices Do Not Follow Random Walks*; Kaufman, *Trading Systems and Methods*; Bailey, Borwein, López de Prado and Zhu (2014), *The Probability of Backtest Overfitting*.
