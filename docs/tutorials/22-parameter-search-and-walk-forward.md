---
description: "Compare random, TPE and grid search, run walk-forward optimisation and count every trial in a study with the deflated Sharpe ratio."
---

# Tutorial 22: Parameter search and walk-forward optimisation

Searching parameters is easy; searching them honestly is the hard part. This tutorial runs `vietquant optimize` with a random and a TPE sampler, compares them against an exhaustive grid, then re-runs the search as walk-forward optimisation to see how much of the in-sample Sharpe survives. Every trial goes into a `Study`, so the deflated Sharpe ratio (DSR) counts all of them.

**Prerequisites:** [Tutorial 1](01-first-backtest.md). About 15 minutes. All data is synthetic (the same 756-day, three-stock universe as Tutorial 1). Run every command from `examples/optimize/`; the search space and config live there.

```bash
cd examples/optimize
```

## 1. The config and the space

`config.json` is an ordinary lab config. Its strategy params are only the starting point; the search overrides them:

```json
{
  "title": "SMA crossover on synthetic equities (search target)",
  "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 756, "seed": 7}},
  "strategy": {"name": "sma_crossover", "params": {"fast": 20, "slow": 50}},
  "account": {"initial_cash": "1000000"}
}
```

`space.json` says which parameters vary and which combinations are legal:

```json
{
  "params": {
    "fast": {"type": "int", "low": 3, "high": 40},
    "slow": {"type": "int", "low": 20, "high": 200, "step": 5}
  },
  "pairs": [["fast", "<", "slow"]]
}
```

`pairs` rejects draws where `fast >= slow`. Other keys: `conditions` (expressions), `derived` (tied parameters), `Float(log=True)` and `Categorical`. See the [optimisation guide](../optimization.md#spaces). A dotted name such as `exits.stop_loss_pct` or `costs.bps` searches a config path.

## 2. Random versus TPE

```bash
vietquant optimize config.json --space space.json --sampler random --trials 40 --seed 3 \
  --study research.db --study-name search-random
vietquant optimize config.json --space space.json --sampler tpe --trials 40 --seed 3 \
  --study research.db --study-name search-tpe
```

```text
random: 40 trials (39 run, 1 cached, 0 invalid)
best sharpe = 1.19691
best params: {"fast": 12, "slow": 95}
study search-random: 40 trials recorded
tpe: 40 trials (34 run, 6 cached, 0 invalid)
best sharpe = 1.30303
best params: {"fast": 40, "slow": 115}
study search-tpe: 40 trials recorded
```

A cached trial is a repeated point: it costs nothing to run but still counts as a trial. One seed proves nothing, so repeat over five seeds (30 trials each) and print the best Sharpe:

```bash
for s in random tpe; do for seed in 1 2 3 4 5; do
  echo -n "$s seed $seed: "
  vietquant optimize config.json --space space.json --sampler $s --trials 30 --seed $seed | sed -n 2p
done; done
vietquant optimize config.json --space space.json --sampler grid --trials 1000 | head -4
```

| sampler | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | mean |
|---|---:|---:|---:|---:|---:|---:|
| random | 1.240 | 1.272 | 1.197 | 1.232 | 1.239 | 1.236 |
| TPE | 1.254 | 1.204 | 1.266 | 1.254 | 1.212 | 1.238 |

```text
grid: 1000 trials (1000 run, 0 cached, 0 invalid)
best sharpe = 1.4022
best params: {"fast": 26, "slow": 75}
```

Two lessons from real numbers:
- **TPE does not beat random here.** The space has only two dimensions, and the best-of-30 values overlap between the two samplers. Adaptive samplers are built for larger spaces; do not assume they win on a small one.
- **30 draws land within about 12% of the exhaustive best** (1.24 against 1.40), at 3% of the cost. The exhaustive best is also the most overfitted number in this tutorial.

## 3. What did the trials cost?

Each `optimize` run recorded its trials in the study you named. Ask the study for its verdict:

```bash
vietquant study --db research.db report search-tpe
```

```text
study search-tpe: LIMITED
  reasons: unsealed, repeated_configs, high_pbo, seen_in_other_study
  DSR diagnostic only: NOT_SIGNIFICANT
  hypothesis: vietquant optimize
  trials: 40 (optimize:tpe=40); distinct configs 34
  best: fast=40, slow=115  sharpe 1.303 annualised over 755 obs (raw, 252/year)
  deflated Sharpe probability: 0.9218  (expected max per-period SR of 40 unskilled trials: 0.0305)
  PBO: 0.806 ± 0.031 (2 s.e., 496 of 12870 combinations); P(out-of-sample loss) 0.141
  SPA p 0.082, Reality Check p 0.118, StepM superior 0 of 40 (against zero)
  haircut Sharpe (BHY): 0.000 annualised (100% haircut)
  lockbox: not sealed
  - Only recorded trials count. Completeness and independence are not verified.
  - Raw returns use a zero hurdle; cash carry is not evidence of skill.
  - The best per-period Sharpe 0.0821 does not clear the expected maximum 0.0305 of 40 unskilled trials with confidence 0.95 (deflated probability 0.9218).
  - Some configs were recorded more than once; every repeat still counts.
  - 4 of 40 trials were recorded earlier with the same config, timestamps and data in other studies: search-random (40 trials). That search is not counted here.
  - PBO 0.81 > 0.5: the in-sample winner usually ranks below the median out of sample.
  - Haircut Sharpe (Harvey-Liu, BHY, 40 tests): annualised 1.303 becomes 0.000 (100% haircut).
  - SPA (Hansen) p = 0.082: the best of 40 aligned trials is not significantly better than zero after the search (Reality Check p = 0.118).
  - No lockbox is sealed: nothing separates tuning data from the final test.
```

A Sharpe of 1.30 looks good. After deflating for 40 tries, the probability that it beats the best of 40 unskilled strategies is 0.92, just short of the 0.95 bar. PBO (probability of backtest overfitting) says the in-sample winner usually ranks below the median out of sample. So the verdict is `LIMITED`: the record cannot support a claim, and the deflated Sharpe test is only a diagnostic. The 6 cached repeats still count: the trial count is what you tried, not what ran. Four trials repeat trials of the `search-random` study in the same database; the report names that search but does not add its trials to this count.

## 4. Walk-forward optimisation

A search on all the data cannot tell you whether the choice generalises. Walk-forward optimisation searches only on each train window, then evaluates the winner on the following test window, and stitches the test windows:

```bash
vietquant optimize config.json --space space.json --sampler tpe --trials 30 --seed 3 \
  --wfo 252,126 --purge 5 --embargo 2 --study research.db --study-name wfo-sma
```

```text
walk-forward: 3 folds, 90 search trials
  fold 0: {'fast': 15, 'slow': 165}  train=2.3734  test=-2.7673  percentile=0.48
  fold 1: {'fast': 7, 'slow': 35}  train=1.2761  test=0.8473  percentile=0.57
  fold 2: {'fast': 31, 'slow': 100}  train=0.6706  test=-1.2239  percentile=0.10
out-of-sample: sharpe=-1.1312113005217168 total_return=-0.24247881024286355
mean selection percentile: 0.39
study wfo-sma: 90 trials recorded
```

`--wfo 252,126` is 252 bars to train and 126 to test, rolled forward by 126. `--purge 5` drops 5 bars from each train end and `--embargo 2` skips 2 bars between train and test, to keep overlapping information out of the test.

Read it:
- **Train 2.37, test -2.77 in fold 0.** The best of 30 trials on the train window had no edge outside it.
- **Selection percentile.** For each fold, every distinct candidate is also run on the test window. The winner's mid-rank among them is its percentile. About 0.5 means picking the in-sample winner was no better than picking at random; below 0.5 (here 0.39 on average, 0.10 in fold 2) means it did worse than the typical candidate. Each fold's number is noisy with 30 candidates, so look at the pattern across folds.
- **Out-of-sample Sharpe -1.13** versus the train Sharpes of 0.7 to 2.4. This synthetic data has no edge, so negative is what an honest procedure should report; the single-split search of §2 hid it.
- **Parameters did not settle.** `--json` adds a `stability` block: `fast` changed on every fold (stability score 0.09), `slow` as well (0.01).

Now the study counts all 90 search trials from three folds:

```bash
vietquant study --db research.db report wfo-sma
```

```text
study wfo-sma: LIMITED
  reasons: unsealed, incomplete_cohort, repeated_configs, high_pbo
  DSR diagnostic only: NOT_SIGNIFICANT
  hypothesis: vietquant optimize
  trials: 90 (optimize:tpe=90); distinct configs 86
  best: fast=15, slow=165  sharpe 2.373 annualised over 246 obs (raw, 252/year)
  deflated Sharpe probability: 0.3036  (expected max per-period SR of 90 unskilled trials: 0.1814)
  PBO: 0.583 ± 0.040 (2 s.e., 496 of 12870 combinations); P(out-of-sample loss) 0.169
  ...
```

The fold-0 train Sharpe of 2.37 is the best trial recorded. Deflated for 90 tries over 246 observations, its probability is 0.30. That agrees with the test.

## 5. The same in Python, one Study for everything

`examples/optimize/search_and_wfo.py` runs both samplers and a walk-forward optimisation into a single `Study`, so the DSR deflates by all of them:

```python
study = Study.open("py-search", path=str(Path(tempfile.mkdtemp()) / "research.db"),
                   hypothesis="sma crossover on synthetic data")
for sampler in ("random", "tpe"):
    optimize(config, space, sampler=sampler, n_trials=30, objective="sharpe", seed=1, study=study)
splitter = Splitter.rolling(252, 126, purge=5, embargo=2)
wf = walk_forward_optimize(config, space, splitter, sampler="random", n_trials=10, seed=1, study=study)
print(study.report().format())
```

```bash
python examples/optimize/search_and_wfo.py
```

```text
random {'fast': 29, 'slow': 35} 1.24 recorded: 30
tpe {'fast': 13, 'slow': 70} 1.254 recorded: 30
selection percentile 0.19 oos sharpe -1.32
study py-search: LIMITED
  reasons: unsealed, incomplete_cohort, repeated_configs, high_pbo
  DSR diagnostic only: NOT_SIGNIFICANT
  hypothesis: sma crossover on synthetic data
  trials: 90 (optimize:random=60, optimize:tpe=30); distinct configs 87
  best: fast=15, slow=155  sharpe 2.165 annualised over 246 obs (raw, 252/year)
  deflated Sharpe probability: 0.3876  (expected max per-period SR of 90 unskilled trials: 0.1542)
  PBO: 0.863 ± 0.030 (2 s.e., 496 of 12870 combinations); P(out-of-sample loss) 0.175
  SPA p 0.158, Reality Check p 0.130, StepM superior 0 of 60 (against zero)
  haircut Sharpe (BHY): 0.000 annualised (100% haircut)
  lockbox: not sealed
  - Only recorded trials count. Completeness and independence are not verified.
  - Raw returns use a zero hurdle; cash carry is not evidence of skill.
  - The best per-period Sharpe 0.1364 does not clear the expected maximum 0.1542 of 90 unskilled trials with confidence 0.95 (deflated probability 0.3876).
  - Some configs were recorded more than once; every repeat still counts.
  - PBO 0.86 > 0.5: the in-sample winner usually ranks below the median out of sample.
  - MinBTL: 90 trials need 1.3 years of data before an annualised Sharpe of 2.17 stops being expected from noise; the best trial has 1.0.
  - Haircut Sharpe (Harvey-Liu, BHY, 90 tests): annualised 2.165 becomes 0.000 (100% haircut).
  - SPA (Hansen) p = 0.158: the best of 60 aligned trials is not significantly better than zero after the search (Reality Check p = 0.130).
  - No lockbox is sealed: nothing separates tuning data from the final test.
```

The 60 `random` trials are the 30 of the first search plus 30 from the three walk-forward folds (10 per fold). The confirmation runs of the winners on the test windows are not recorded, as documented. `Splitter.expanding(...)` and `Splitter.calendar("quarter", 4, 1)` give the other window schemes.

## 6. What is and is not modelled

- Every `optimize` trial recorded in a study counts for DSR and PBO, including repeated points. Trials you ran outside a study are not counted: the report says so in its first bullet, and the deflation is then a floor.
- The DSR counts every trial; neighbouring parameters are correlated, but their Sharpe ratios also differ little, which lowers the luck benchmark, so on a dense grid its false-positive rate stays close to the nominal 5% rather than below it.
- Walk-forward test scores are stitched return slices, so they have no trade statistics.
- Seeds are explicit, so a rerun gives the same output. `--workers N` gives the same result as serial.
- No Sobol sampler or Optuna wrapper.

## Next

- [Optimisation guide](../optimization.md): every sampler and loss, `FastEvaluator` for fast-engine searches with stop parameters.
- [Studies](../studies.md) and [Tutorial 20](20-verifiable-research.md): seal a lockbox before you search and open it once.
- [Tutorial 21](21-stops-and-brackets.md): the `exits` percentages are search dimensions too.
