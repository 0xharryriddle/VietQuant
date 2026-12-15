# Studies: search accounting and the lockbox

A Sharpe ratio is the maximum over everything its author tried. Report the best of 300 variants
without saying "300" and the number means nothing. A `Study` is a persistent ledger that counts
**every** trial (a backtest, a sweep point, an ML or RL run, an AI-agent iteration), so the
reported significance is deflated by the true search effort, and it guards the final data with a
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
             timestamps=ts_ns)                  # per-period simple returns
study.record_backtest(result, config=cfg)       # from a BacktestResult's equity curve (periods per year inferred from its timestamps)
fast.sweep(panel, "sma_crossover", grid, study=study)   # every parameter set is a trial
lab.run_backtest_config(spec, study=study)              # or {"study": "momentum-ideas"} in the config

report = study.report()
report.verdict, report.deflated_sharpe, report.pbo, report.to_dict()
```

Trials live in the experiment database (`$VIETQUANT_EXPERIMENTS` or
`~/.vietquant/experiments.db`, or `Study.open(..., path=...)`), are safe across threads and
processes, and reopening a study sees all earlier trials.

What is stored per trial: `kind` (`backtest|sweep|ml|rl|agent|custom`), `source`, `label`,
`config_hash`, the return series (and optional timestamps), and derived per-period Sharpe,
`n_obs`, skew, kurtosis, `created_at`.

### The report

- `n_trials` counts all trials from all sources.
- `best` is the trial with the highest per-period Sharpe.
- `deflated_sharpe` is the DSR probability with `n_trials` = all trials and `sr_variance` = the
  variance of per-period Sharpe across them; `expected_max_sharpe` is the benchmark.
- `pbo` runs CSCV over the largest group of trials sharing an identical timestamp grid (equal
  length when timestamps are absent). It is `None` with `pbo_reason` when fewer than two trials
  align or the series are too short (under 20 observations).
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
  p-values, report `consistent`) and Romano-Wolf StepM (2005) over the aligned trials against a
  zero benchmark, from one set of 500 stationary-bootstrap draws. `snooping_reason` explains why it
  is `None` (fewer than 2 aligned trials, or more than 400 000 trial x observation cells; call
  `vietquant.stats.overfitting.snooping_tests` directly for big searches).

`fast.sweep` keeps its in-sweep `dsr` column, which deflates only for the sets of that call. The
study-level DSR covers every sweep and every other recorded trial.

A real run: 300 seeded pure-noise variants (`random.Random(variant)`, 250 daily Gaussian returns
with a 1% standard deviation, recorded with `source="sweep"`).

```
$ vietquant study report momentum-ideas
study momentum-ideas: NOT_SIGNIFICANT
  hypothesis: short-horizon reversal earns a premium
  trials: 300 (sweep=300); distinct configs 300
  best: variant=159  sharpe 2.373 annualised over 250 obs
  deflated Sharpe probability: 0.3101  (expected max per-period SR of 300 unskilled trials: 0.1815)
  PBO: 0.696
  SPA p 0.630, Reality Check p 0.824, StepM superior 0 of 300
  haircut Sharpe (BHY): 0.000 annualised (100% haircut)
  lockbox: not sealed
  - Only trials recorded in this study are counted, so n_trials is a lower bound and the deflation a floor.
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
- The lockbox bars' fingerprint is stored at the first `research_view` and at each open;
  `lockbox["data_changed"]` flags a dataset that changed in between.
- The report also notes trials whose returns reach into the sealed period, and trials recorded
  after the lockbox was first opened.
- `seal` with a different value raises once trials or an open exist.
- Lab configs with a `study` key, and `lab.run_backtest_config(..., study=)`, run on the study's
  research view once it is sealed: the backtest and every sweep point end before the seal.

## Live A/B tests from the bot

The [Telegram bot](bot.md#ab-testing) records every finished `/ab` test with at least two complete block pairs as a trial of the study `bot-ab-<session>` in `<state_dir>/experiments.db` (not the default database): `source="bot-ab"`, `kind="custom"`, a config holding the session, parameter, the two values, outcome, statistic, block length and seed, and the **paired block differences** as the return series, so a trial's per-period Sharpe is the mean over the sd of the differences (`t/√n`). `periods_per_year` is the number of block pairs in a year. Because the study counts every test, the deflated Sharpe of the best parameter change is computed against the number of changes tried. A verdict needs at least 20 observations in the best trial (`MIN_OBS`), so a test of fewer than 20 pairs is recorded and counted but reports `insufficient`. Read the study with `vietquant study --db <state_dir>/experiments.db report bot-ab-<session>`.

## CLI

```
vietquant study [--db PATH] list
vietquant study [--db PATH] show NAME [--json]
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

- Only recorded trials count, so `n_trials` is a lower bound and the deflation a floor. An agent
  that explores outside the study is invisible.
- The DSR treats trials as independent. Neighbouring parameters are correlated, so the effective
  number of trials is smaller than the count and the DSR is conservative for dense grids.
- PBO uses a seeded subset of at most 500 CSCV combinations and needs aligned trials. When the
  combinations are sampled they are drawn as complementary pairs (each in-sample set also appears
  as an out-of-sample set), so the count is at most 500 and even; exact enumeration is unchanged.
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
