# Studies: search accounting and the lockbox

A Sharpe ratio is the maximum over everything its author tried. Report the best of 300 variants
without saying "300" and the number means nothing. A `Study` is a persistent ledger that counts
recorded trials (backtests, sweep points, ML or RL runs and AI-agent iterations). It adjusts
significance for that observed search effort and guards the final data with a
**lockbox** that can be opened once.

## Why counting trials matters

- **Deflated Sharpe Ratio** (Bailey & López de Prado, 2014). The best of `N` unskilled trials has
  a positive expected Sharpe that grows with `N` and with the spread of the trials' Sharpe
  ratios. The DSR is the probability that the best trial's true Sharpe exceeds that expected
  maximum.
- **Probability of Backtest Overfitting** (Bailey, Borwein, López de Prado & Zhu, 2017). CSCV
  asks how often the in-sample winner of the trials ends in the lower half out of sample. About
  0.5 means selection only picked luck; near 0 means the edge persists.
- **Multiple testing** (Harvey, Liu & Zhu, 2016): after hundreds of tried factors the usual
  `t > 2` bar is far too low.

## Python

```python
from vietquant.research.study import Study

study = Study.open("momentum-ideas", hypothesis="short-horizon reversal earns a premium")
study.record(returns, config={"variant": 7}, source="user", label="variant=7",
             timestamps=ts_ns,                  # per-period simple returns
             data_fingerprint=fingerprint(data))  # vietquant.experiments.fingerprint, optional
study.record_backtest(result, config=cfg)       # from a BacktestResult's equity curve
fast.sweep(panel, "sma_crossover", grid, study=study)   # every parameter set is a trial
lab.run_backtest_config(spec, study=study)              # or {"study": "momentum-ideas"} in the config

report = study.report()
report.eligibility, report.eligibility_reasons  # read before the numeric DSR diagnostic
report.verdict, report.deflated_sharpe, report.pbo, report.to_dict()
study.report(benchmark={ts: r for ts, r in zip(index_ts, index_returns)})  # snooping vs a market
```

Trials live in the experiment database (`$VIETQUANT_EXPERIMENTS` or
`~/.vietquant/experiments.db`, or `Study.open(..., path=...)`), are safe across threads and
processes, and reopening a study sees all earlier trials.

What is stored per trial: `kind` (`backtest|sweep|ml|rl|agent|custom`), `source`, `label`,
`config_hash`, the return series (and optional timestamps), and derived per-period Sharpe,
`n_obs`, skew, kurtosis, `created_at`, the `code_version` of the recording process and
`data_fingerprint`. Trials recorded before these two were stored show `None`; such ledgers
still open.

`periods_per_year` annualises a trial's figures. Unless you pass it, `record`, `record_batch`
and `record_backtest` take it from the timestamps: weekday daily bars give 252, weekly bars 52.
Daily bars on all seven days give 252 with a `UserWarning`, because the bars cannot say if a
market really trades every day; pass 365 for one that does. Trials without timestamps get 252.

`data_fingerprint` is `vietquant.experiments.fingerprint` (SHA-256 over every bar's timestamp,
OHLC and volume, symbol by symbol) of the market data the trial's run was given, after the
study's research view. The same bars give the same value on every path below, and one changed
bar, symbol or date gives a different one. Narrower selections inside those bars (an optimizer
`window`, a walk-forward fold, a mining holdout, a fund pod's symbols) are in the trial's
config and timestamps, not in the fingerprint. `vietquant study show` prints its first 10 hex
digits in the `data` column.

| Recorded by | `data_fingerprint` |
|---|---|
| `lab.run_backtest_config(..., study=)` and the config's `sweep` | the loaded bars; hashed once per run |
| `fund` runs with a study | the fund's universe; hashed once per run |
| `research.optimize` / `walk_forward_optimize` on a lab config | the bars searched (the hash the result cache already uses) |
| `vietquant ask`; MCP `backtest`, `optimize`, `walk_forward`, `portfolio_optimize`, `factor_eval`, `factor_mine` | the session's research view of the dataset |
| `research.mining.mine(..., data_fingerprint=)` | what the caller passes; `None` by default |
| `fast.sweep(study=)`; optimizer `FastEvaluator` or callable | `None` |
| `Study.record` / `record_batch` / `record_backtest` | what the caller passes |

`fast.sweep` and `mine()` take data already in memory and do not hash it: at 1,000 symbols ×
2,520 bars the hash takes 1.1-1.5 s, 87% of building the panel and running a 9-set fast sweep,
and about half the scoring time of one mining candidate. On the lab path it adds about 3% to a
single 64-symbol × 2,520-bar run with a study and under 2% once the run sweeps four or more
points; a fund run spends under 1% on it. Opening a study's lockbox records no trial; its event
stores the same fingerprint of the lockbox bars (`data_hash`).

### The report

Read `eligibility` first. This is about the evidence supporting an interpretation, not whether
an effect is positive or likely to persist.

- `blocked`: known contamination, research touching the seal or added after opening, changed
  lockbox data, an incomplete open, a lockbox period already opened under another study in this
  database (`lockbox_reused`, see [the lockbox](#the-lockbox)), late sealing, a ledger sequence
  gap, or trials on different bar spacings, clocks or hurdles (`mixed_clocks_or_bases`).
- `limited`: unsealed, missing timestamps, unknown history, an older lockbox opening that does not
  name its symbols (`lockbox_reuse_unknown`), insufficient observations, repeated configs,
  incomplete alignment, unavailable or high PBO (> 0.5), a spread of trial
  Sharpe ratios below that of unskilled trials (`low_trial_dispersion`), or trials already
  recorded with the same config, timestamps and data in another study (`seen_in_other_study`).
  The PBO flag is a caution, not a significance threshold. Blockers take precedence; all
  reasons remain in JSON.
- `eligible_within_record`: no such issue detected **in this record**. It does not prove
  that every trial was recorded, that the holdout is untouched elsewhere, or that the
  result has been replicated. A pre-sealed but unopened holdout is not an out-of-sample test.

`verdict` remains the DSR diagnostic even when interpretation is blocked. Do not treat it as
publication clearance. `cohorts` groups the trials that can be compared. Trials with a zero
hurdle compare by per-period Sharpe, so the clock they were annualised with does not split
them. Stamped ones group when their average bar gaps (first to last stamp over the returns)
are within a factor of 2.5 and they share the stored clock or the median bar spacing. So a
trial stamped only on its trade days, one missing a few bars, or one starting after a warm-up
stays with its daily or intraday neighbours. Daily bars against two bars a day, hourly against
half-hourly and daily against weekly bars are split: there is no pooled winner across
timeframes. The best trial is annualised with the clock of its own bars when a trial of the
cohort was recorded with it, else with its stored clock; with several clocks a note names it.
A trial without timestamps joins the group holding a trial with its stored clock. `spacing`
describes a group's bars (`daily` for daily bars with or without weekends, the median gap such
as `300s` for 5-minute bars, and periods a year such as `52/year` for weekly bars). `clocks`
lists the stored clocks of a cohort and `periods_per_year` is the clock of its longest trial's
bars when a trial used it, else the most common one. Other trials, and those with a nonzero
hurdle, group by their stored clock and hurdle. Pass
**raw** simple returns to `record` or `record_batch`. `risk_free=0` means raw returns against
zero (cash interest can look impressive). A nonzero annual fraction is divided by
`periods_per_year`; a sequence supplies one simple hurdle per return. The ledger retains
unadjusted returns; Sharpe, DSR, PBO and snooping use the adjusted series. `record_backtest`
uses time-weighted returns when there are external flows. `open_lockbox` describes its own
raw return statistic; compare only like conventions.

Opening a pre-upgrade ledger preserves the original trial returns and hashes but marks its
rate basis unknown. If clocks, annual rates or rate strips differ, or the basis is unknown,
there is no pooled winner or pooled test. Keep that ledger; rerun the full search on a
common basis in a separate study rather than deleting inconvenient trials.

- `n_trials` counts all trials from all sources.
- For comparable trials `best` is the trial with the highest per-period Sharpe.
- `deflated_sharpe` is the DSR probability with `n_trials` = all trials and `sr_variance` = the
  variance of per-period Sharpe across them; `expected_max_sharpe` is the benchmark.
- `serial_correlation`: the best trial's lag-1 autocorrelation `lag1`. When it exceeds
  `2/sqrt(T)` it is used as `rho` in the AR(1) Sharpe variance of López de Prado, Lipton &
  Zoonekynd (2025), and `deflated_sharpe` is the lower of `deflated_sharpe_iid` (independent
  returns) and `deflated_sharpe_adjusted`; both are kept, and the verdict and minimum track
  record use the judged one. A trending return series has fewer independent observations than
  periods. `vietquant.research.study.serial_correlation(returns)` gives the same numbers.
- `trial_dispersion`: compares `sr_variance` with the spread that unskilled trials with the
  same return correlations would show (`noise_variance`, about `(1 - mean correlation)/(T-1)`).
  The cells of one grid share most of their returns, so their Sharpe ratios are close without
  any selection. The test uses the trials' own correlation matrix (Satterthwaite chi-square,
  `degrees_of_freedom`); trials on different timestamp grids count as uncorrelated, and constant
  trials are left out (`n_trials_tested`). Identical trials (one series recorded twice) leave no
  spread to expect, so the check gives `None`. When `p_value` < 0.05 the trials look like a
  selected subset of a larger search: the limit `low_trial_dispersion` is added and
  `deflated_sharpe_at_floor` shows the DSR with the variance raised to the expected spread.
  `deflated_sharpe` itself is unchanged. On 160 synthetic SMA sweeps of 4 to 30 cells, 2 were
  flagged; the top 5 of 200 noise trials were flagged 75 times in 100. One such top 5 gives DSR
  0.989, `significant`; at the expected spread it is 0.934.
- `seen_elsewhere`: how many of this study's trials were recorded earlier with the same
  `config_hash` and timestamp grid on the same data under other study names, and those studies'
  trial counts (limit `seen_in_other_study`). Same data means equal `data_fingerprint`s, or
  identical returns that are not constant. A cell that never trades returns zeros on any data,
  so the same sweep on another symbol is not a repeat. Promoting the top 5 of an exploration
  into a fresh study does not reset the search count.
- `pbo` runs CSCV over the largest group of trials sharing an identical timestamp grid (equal
  length when timestamps are absent). It is `None` with `pbo_reason` when fewer than two trials
  align or the series are too short (under 20 observations); the text report then says
  `PBO: unavailable`. `pbo_detail` adds `pbo_se`, the Monte Carlo standard error from sampling
  combinations (0 when all were enumerated; the text report shows 2 s.e.), and
  `prob_oos_loss`, the share of combinations whose in-sample winner lost out of sample.
- `verdict`: `insufficient` (fewer than 2 trials, or the best series under 20 observations),
  `not_significant` (DSR < 0.95), `significant`.

Added to the report, none of them changing the verdict:

- `track_record`: `min_trl_obs`, the minimum track record length (Bailey & López de Prado, 2012,
  eq. 13) in observations for the best trial's PSR against zero to reach 0.95, and
  `min_trl_obs_deflated`, the same against the expected maximum Sharpe of the search. `None` when
  the Sharpe does not exceed the benchmark.
- `min_backtest_length`: the years (Bailey, Borwein, López de Prado & Zhu, 2014) after which the
  best of `n_trials` unskilled strategies is no longer expected to reach the best annualised Sharpe,
  next to the years the study has.
- `haircut_sharpe`: the best trial's Sharpe adjusted for the number of trials by Bonferroni, Holm
  and Benjamini-Hochberg-Yekutieli (Harvey & Liu, 2015), with `adjusted_sharpe` and `haircut` per
  method. Normal returns are assumed. The best trial has rank 1, so BHY uses its own term
  `M c(M) p` and is an upper bound on the exact step-up value.
- `snooping`: White's Reality Check (2000), Hansen's SPA (2005; `lower`, `consistent`, `upper`
  p-values, report `consistent`) and Romano-Wolf StepM (2005) over the aligned trials, from one
  set of 500 stationary-bootstrap draws. By default they test the excess over the risk-free
  hurdle against zero (`snooping["benchmark"] == "zero"`); a long-only strategy passes that on
  market exposure alone. `study.report(benchmark=...)` (a mapping `ts_ns -> return` covering the
  aligned trials' timestamps, or a sequence for trials without timestamps) tests the unadjusted
  returns in excess of that series instead (`"series"`). In simulation (200 runs, 10 strategies
  of market beta 1 plus noise, no alpha, 500 days), SPA rejected at 5% in 55% of runs against
  zero and in 4% against the market. `snooping_reason`
  explains why it is `None` (fewer than 2 aligned trials, or more than 400 000 trial x
  observation cells; call `vietquant.stats.overfitting.snooping_tests` directly for big
  searches).
  `study.report(include_snooping=False)` skips only these bootstrap tests and reports
  `snooping_reason="not requested"`. This is how the search trap gets DSR and CSCV without
  computing unrelated tests. The default report still includes them.

`fast.sweep` keeps its in-sweep `dsr` column, which deflates only for the sets of that call. The
study-level DSR covers every sweep and every other recorded trial.

To compare two strategies directly, `vietquant.stats.overfitting.sharpe_difference_test(a, b)`
tests equal Sharpe ratios with the studentised paired block bootstrap of Ledoit & Wolf (2008):
both series are resampled with the same circular blocks (default 10 periods), the delta-method
error is recomputed in every draw, and it returns the difference, its standard error, a two-sided
`p_value` and a one-sided `p_greater`. It rejected 4% of equal-Sharpe pairs at the 5% level in
simulation (fat tails, correlation 0.5). A constant series, or one whose standard deviation is at
most 0.001 times its mean, has no Sharpe ratio and raises `ValueError`. Two series equal up to a
positive factor (identical ones included) return their difference with no bootstrap draws
(`n_boot` 0), `statistic` 0 and both p-values 1.

A real run: 300 seeded pure-noise variants, each 250 daily Gaussian returns with a 1% standard
deviation, recorded in a database of their own:

```python
import random

from vietquant.research.study import Study

study = Study.open("momentum-ideas", hypothesis="short-horizon reversal earns a premium", path="noise.db")
for variant in range(300):
    rng = random.Random(variant)
    study.record([rng.gauss(0, 0.01) for _ in range(250)], config={"variant": variant},
                 source="sweep", label=f"variant={variant}")
```

```console
$ vietquant study --db noise.db report momentum-ideas
study momentum-ideas: LIMITED
  reasons: unsealed, unstamped, high_pbo
  DSR diagnostic only: NOT_SIGNIFICANT
  hypothesis: short-horizon reversal earns a premium
  trials: 300 (sweep=300); distinct configs 300
  best: variant=159  sharpe 2.373 annualised over 250 obs (raw, 252/year)
  deflated Sharpe probability: 0.3101  (expected max per-period SR of 300 unskilled trials: 0.1815)
  PBO: 0.696 ± 0.038 (2 s.e., 496 of 12870 combinations); P(out-of-sample loss) 0.683
  SPA p 0.630, Reality Check p 0.824, StepM superior 0 of 300 (against zero)
  haircut Sharpe (BHY): 0.000 annualised (100% haircut)
  lockbox: not sealed
  - Only recorded trials count. Completeness and independence are not verified.
  - Raw returns use a zero hurdle; cash carry is not evidence of skill.
  - The best per-period Sharpe 0.1495 does not clear the expected maximum 0.1815 of 300 unskilled trials with confidence 0.95 (deflated probability 0.3101).
  - PBO 0.70 > 0.5: the in-sample winner usually ranks below the median out of sample.
  - MinBTL: 300 trials need 1.5 years of data before an annualised Sharpe of 2.37 stops being expected from noise; the best trial has 1.0.
  - Haircut Sharpe (Harvey-Liu, BHY, 300 tests): annualised 2.373 becomes 0.000 (100% haircut).
  - SPA (Hansen) p = 0.630: the best of 300 aligned trials is not significantly better than zero after the search (Reality Check p = 0.824).
  - No lockbox is sealed: nothing separates tuning data from the final test.
```

An annualised Sharpe of 2.37 looks like a find; judged alone it would pass. Counted against 300
tries it is what noise produces.

## The lockbox

```python
study.seal(date(2024, 1, 1))                 # date, aware datetime or ts_ns; idempotent
train = study.research_view(data)            # bars strictly before 2024-01-01
...                                          # develop, tune and record trials on `train` only
result = study.open_lockbox(data, evaluate, config=frozen_config)
```

`evaluate(full_data)` receives the **full** data (the earlier bars are warm-up) and returns
returns aligned to `data.timeline`, either a sequence of the same length or a mapping
`ts_ns -> return`. Only returns at or after the seal start are kept.

```
>>> study.research_view(data)   # 500 bars -> 365 before the seal
>>> study.open_lockbox(data, evaluate, config={"variant": 159}).n_obs
135
>>> study.open_lockbox(data, evaluate, config={"variant": 159})
LockboxSpent: the lockbox of study 'momentum-ideas' was already opened; a second look is not
out-of-sample (force=True records it and contaminates the study)
>>> study.open_lockbox(data, evaluate, config={"variant": 7}, force=True)   # recorded
>>> study.report().lockbox["contaminated"]
True
```

- The attempt is recorded *before* `evaluate` runs: a crash inside it still spends the lockbox.
- `force=True` runs again, records the event and marks the study `CONTAMINATED` in every later
  report.
- The lockbox bars' fingerprint, symbols, first and last timestamp and a sample of their returns
  are stored at the first `research_view` and at each open; `lockbox["data_changed"]` flags
  differing fingerprints. `lockbox["reused_with"]` names the other studies of this database
  whose opened lockbox counts as this one. `lockbox["reuse_reasons"]` gives up to three reasons
  per study, per symbol, and `lockbox["reuse_reason_counts"]` how many there are in all.
- The sample holds, per symbol, the bar spacing and the returns of every lockbox bar (at most
  256), each with the return before and after it. Above 256 bars, a bar is sampled when a hash
  of its timestamp is low, so overlapping lockboxes sample the same dates.
- Another study's lockbox is other data only when, for every symbol both hold on overlapping
  dates, the bar spacing is equal, at least 8 sampled bars are shared, and the best correlation
  of the returns at lag -1, 0 or +1 is below 0.7. One symbol that fails is enough. So the same
  bars under a shifted seal, one bar longer, stamped one bar later, re-adjusted for a split, from
  a vendor with small price differences, or as weekly instead of daily bars are reused. Bars
  stamped in another time zone or several bars later are reused when at least 5 sampled
  returns are exactly equal at one constant time offset (returns that repeat within a sample,
  such as one tick of a penny stock, do not count). From about 17,000 lockbox bars per symbol
  the 256 sampled bars of two copies stamped hours apart rarely line up, so such a copy can pass.
  A symbol under a new name (`VNM` and `VNM.VN`) is reused when its returns correlate at 0.95 or
  more, also for two tickers of one index (SPY and VOO); with up to 400 pairs of unshared
  symbols every pair is compared, beyond that only pairs with 3 exactly equal returns. A symbol
  both renamed and stamped in another time zone is not detected.
  Another synthetic seed is other data, also with a longer window, and from about 10 lockbox
  bars.
- When the test cannot decide, the lockbox counts as reused on overlapping dates and the reason
  says so: a different spacing, fewer than 8 shared bars, or an opening stored without a sample.
  When a vendor's price noise is as large as the returns (5-minute bars with 0.1% noise), the
  copies can look like other data.
- Openings recorded by versions that did not store symbols and dates cannot be compared at all.
  When one may overlap this lockbox (from its start to the time it was opened),
  `lockbox["reuse_unknown"]` names the study and the report is `limited`, not `blocked`
  (`lockbox_reuse_unknown`). Check yourself whether it used the same symbols.
- VietQuant 0.4.0 and earlier stored only a fingerprint in their own form. When such a study is
  researched or opened again, its bars are hashed in that form too: if they still match, the
  current fingerprint, symbols, dates and sample replace it, so a study sealed before the
  upgrade opens normally. Bars that changed still show `lockbox_data_changed`. Each new
  record also keeps the old-form fingerprint, so an opening of exactly these bars recorded by
  0.4.0 is reused with the reason "the same lockbox data" instead of an unknown overlap. Never
  reset a spent lockbox.
- Unless you pass `periods_per_year`, the lockbox Sharpe is annualised with the clock of the
  lockbox bars' own spacing. On daily bars the clock the trials share (252 or 365) decides
  between the two; a clock of trials on other bars is not used.
- The report also notes trials whose returns reach into the sealed period, and trials recorded
  after the lockbox was first opened.
- `seal` with a different value raises once trials or an open exist.
- Lab configs with a `study` key, and `lab.run_backtest_config(..., study=)`, run on the study's
  research view once it is sealed: the backtest and every sweep point end before the seal.
- What a research view hides (`vietquant.backtest.config.research_view_config`, used by the
  lab, its sweeps, `optimize`, `walk_forward_optimize` and the MCP `backtest`, `optimize`,
  `walk_forward` and `audit_lookahead` tools):
  - Every bar at or after the seal.
  - A symbol whose bars all lie at or after the seal. The config is checked against the whole
    data, then that symbol's market rules, corporate actions, statuses, foreign rooms,
    financing and futures terms and futures rolls are dropped. A symbol that is in no data
    still stops the run, and so does a benchmark or an initial position in a hidden symbol. A
    position whose ticker changes into a hidden symbol stays under its old ticker, with a
    warning ([listings](data.md)).
  - Any listing end dated after the view's last bar (the date of that bar in the symbol's
    venue, as the run dates it): its delisting, payoff or ticker change. A delisting on the
    seal date is hidden too, also where that date began before the seal (Vietnam's midnight
    is 17:00 UTC). The listing simply continues, so the view does not pay out,
    convert or warn about it, also not at the end of its bars. The windows of `optimize` and
    `walk_forward_optimize` (train and test windows) hide the listing ends after their own last
    bar the same way, sealed study or not. A run on data that merely ends earlier, without a
    sealed study, still settles a later delisting at its last bar ([listings](data.md)).
  - The rest of the config dated after the view is kept: ex-dates, status spells, rates,
    futures expiries and final prices, membership changes and listings that start later take
    effect only on a bar dated on or after them, which the view does not have.
- `optimize` and `walk_forward_optimize` with a sealed `study` search the bars before the seal
  only (lab configs and `FastEvaluator`s with market timestamps); a callable or custom evaluator,
  a panel with row-number timestamps, or a `window` reaching the seal is refused before it runs,
  and a cached result is reused only if it ends before the seal. `fast.sweep` with a sealed study
  refuses a panel without market timestamps or with bars at or after the seal. Supply actual UTC nanoseconds
  in `ts_ns`; the engine distinguishes generated indices from supplied timestamps but cannot
  verify the units or provenance of user-supplied times. This is not a sandbox for strategy code.

## Live A/B tests from the bot

The [Telegram bot](bot.md#ab-testing) records every finished `/ab` test with at least two complete block pairs as a trial of the study `bot-ab-<session>` in `<state_dir>/experiments.db` (not the default database): `source="bot-ab"`, `kind="custom"`, a config holding the session, parameter, the two values, outcome, statistic, block length and seed, and the **paired block differences** as the return series, so a trial's per-period Sharpe is the mean over the sd of the differences (`t/√n`). `periods_per_year` is the number of block pairs in a year. Because the study counts every test, the deflated Sharpe of the best parameter change is computed against the number of changes tried. A verdict needs at least 20 observations in the best trial (`MIN_OBS`), so a test of fewer than 20 pairs is recorded and counted but reports `insufficient`. Read the study with `vietquant study --db <state_dir>/experiments.db report bot-ab-<session>`.

## CLI

```
vietquant study [--db PATH] list
vietquant study [--db PATH] show NAME [--json]       # with each trial's code version and data
vietquant study [--db PATH] report NAME [--json]
vietquant study [--db PATH] seal NAME --start YYYY-MM-DD
```

```
$ vietquant study list
name            trials  sealed  opened  created (UTC)        hypothesis
momentum-ideas  300     no      0       2026-11-26 02:53:30  short-horizon reversal earns a premium
$ vietquant study seal momentum-ideas --start 2024-01-01
study momentum-ideas: lockbox sealed from 2024-01-01 (1704067200000000000 ns)
```

## Honest limits

- A local sequence gap can be detected; a rewritten database, a second database or a trial
  never submitted to this study cannot. The sequence high-water mark is not a signature.
- DSR treats trials as independent. Correlated attempts change both the count and the
  estimated spread of Sharpe ratios, so adding near-duplicates need not be conservative;
  `low_trial_dispersion` allows for the trials' correlations but cannot estimate an effective
  number of trials. When the correlations would take more than 8 million multiply-adds, it
  tests every k-th trial (`n_trials_tested`).
- The autocorrelation adjustment uses lag 1 only (an AR(1) model of the best trial's returns).
- PBO uses a seeded subset of at most 500 CSCV combinations and needs aligned trials. When the
  combinations are sampled they are drawn as complementary pairs (each in-sample set also appears
  as an out-of-sample set), so the count is at most 500 and even; exact enumeration is unchanged.
  `pbo_se` covers only this sampling error; with 500 of 12 870 combinations it is about 0.02.
- `seen_in_other_study` matches trials by config hash, timestamp grid and data (fingerprint or
  non-constant returns) in this database only; the same idea recorded under another config or
  in another database is not found, nor is a rerun whose returns changed without a data
  fingerprint on both trials.
- The snooping tests studentize each bootstrap draw with a block estimator that is O(T) and a
  little more conservative than the kernel estimator of `arch`: against `arch` 9.0 (20 000 draws)
  SPA p-values were higher by about 0.01-0.05 on 250-observation tests, and the StepM verdicts
  agreed. They assume stationary returns and treat the trials as the full model set.
- The haircut and MinBTL assume independent normal returns; correlated trials make the haircut
  too harsh.

References: White (2000), *Econometrica* 68(5); Hansen (2005), *JBES* 23(4); Romano & Wolf (2005),
*Econometrica* 73(4); Politis & Romano (1994), *JASA* 89(428); Harvey & Liu (2015), "Backtesting",
*J. Portfolio Management* 42(1); Bailey & López de Prado (2012), "The Sharpe ratio efficient
frontier", *J. Risk* 15(2); Bailey et al. (2014), "Pseudo-mathematics and financial charlatanism",
*Notices of the AMS* 61(5).
- The lockbox is bookkeeping, not a sandbox: it cannot stop code that reads the final bars by
  another route. It makes opening it twice, or changing its data, recorded and visible.
