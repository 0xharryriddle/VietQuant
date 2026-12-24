---
description: "Write Qlib-style factor expressions, compute Alpha360, and compare a pre-registered factor with mining whose every try is counted."
---

# Tutorial 26: Factor research with expressions, and mining that counts its tries

Qlib-style expression strings (`Mean($close, 5) / $close`) make a factor a piece of text: easy to write, hash, cache and check for look-ahead. They also make it cheap to generate thousands of candidates, which is exactly how you find a factor that only works by luck. This tutorial writes and evaluates expressions, shows what the compiler refuses, then mines two synthetic markets, one with a planted effect and one with none, and reads the verdict.

**Prerequisites:** [Tutorial 4](04-feature-research.md). About 20 minutes. All data is synthetic. The runtime is standard library only. NumPy speeds up evaluation if it is installed. Run from the repository root.

## 1. Two datasets, one with a hidden effect

`examples/expressions/make_bars.py` writes two files of 30 HOSE-style stocks over 500 trading days (prices in VND on the tick ladder, within the ±7% band):

```bash
python examples/expressions/make_bars.py /tmp/vq26
```

```text
wrote /tmp/vq26/planted.csv and /tmp/vq26/noise.csv
```

`noise.csv` is pure random walks. `planted.csv` hides a short-term reversal: a stock that closed below its 5-day mean tends to rebound the next day, with a rank IC of about 0.06 (a modest, realistic size). You will see whether the tools find it, and whether they can tell it from luck.

## 2. Write, evaluate, refuse

```bash
vietquant factor eval 'CSRank(Mean($close, 5) / $close)' --data /tmp/vq26/planted.csv --tail 3
```

```text
symbol,ts,value
S29,2024-11-27T08:00:00Z,0.9333333333333333
S29,2024-11-28T08:00:00Z,0.9
S29,2024-11-29T08:00:00Z,0.8333333333333334
```

`$close` is the close, `Mean(x, 5)` a 5-bar mean and `CSRank` the cross-sectional percentile at each timestamp: here a high value means the stock closed far below its 5-day mean. The table has one row per symbol and bar. The Python API gives more:

```bash
python examples/expressions/expr_basics.py /tmp/vq26/planted.csv
```

```text
lookback 4 lookahead 0
CSRank(Div(Mean($close,5),$close))
same hash: True
refused: Ref: offset -1 reads 1 bar(s) of the future; negative offsets are only allowed in labels (use compile_label) (column 1 of 'Ref($close, -1) / $close - 1')
refused: unknown operator 'Meen'; did you mean Mean? (column 1 of 'Meen($close, 5)')
refused: unknown field '$clsoe'; did you mean $close? (available: $open, $high, $low, $close, $volume, $vwap) (column 1 of '$clsoe / 2')
label lookahead 2
360 CLOSE59 VOLUME0 15000
top-10 by traded value, as known on 2023-05-22: ['S07', 'S10', 'S12', 'S14', 'S16', 'S17', 'S19', 'S26', 'S28', 'S29']
```

- `lookback 4, lookahead 0`: the value at a bar uses at most four bars before it and nothing after. Every feature expression is checked this way, and any negative `Ref` (which reads the future) is **refused** with the column of the mistake. Only `compile_label` accepts it, because a label is a target, never an input.
- The canonical form and its hash are equal for any spelling (`same hash: True`), so a cache or a study sees one factor, not many.
- Typos get suggestions (`Meen`, `$clsoe`) instead of silent NaNs.
- `alpha360(data, window=60)` builds Qlib's raw price-and-volume window as 360 columns (`CLOSE59 ... VOLUME0`); 15,000 rows is 30 stocks × 500 days. `alpha158_expr` gives the 158 engineered features ([Alpha158 and Alpha360](../alpha158.md)).
- `screen(...)` builds a point-in-time universe from an expression. `lag=1` uses the screen computed one bar earlier, so a rank of today's traded value is not used to pick today's names. Pass `universe=` to also respect listing dates.

## 3. Mining, with every candidate counted

`mine` proposes expressions, scores each by rank IC on a training window, and **records each as one trial** of a `Study`. The best of a few hundred random factors looks like a discovery; the study knows it was the best of a few hundred.

```bash
vietquant factor mine --data /tmp/vq26/noise.csv --study noise-cli --store mining.db \
  --seed 1 --rounds 10 --batch 8 --depth 3 --holdout 0.25 --min-names 10 --top 3
```

```text
study noise-cli: 74 candidates recorded (0 invalid, 6 duplicate), 74 trials in total, limited, DSR diagnostic not_significant
  1  rank_ic=0.0144  dsr=0.267  Corr($low,$volume,3)
  2  rank_ic=0.0123  dsr=0.321  Sub(IdxMin(Div(Sub($open,Mean($open,20)),Std($open,20)),5),Cov(CSZScore($low),Div($volume,Ref($volume,10)),10))
  3  rank_ic=0.0100  dsr=0.177  Mean(Corr($high,Mul($volume,$high),3),2)
note: Research proxy: rank-weighted long-short at the close, no costs, no market rules.
note: 74 trial(s) in study 'noise-cli' deflate every dsr value.
note: holdout_ic was read once per leaderboard row after ranking; it is not a lockbox.
```

Ten rounds of eight proposals, six repeats dropped. The last 25% of the bars is held out of the search. The recorded return of each candidate is a dollar-neutral long-short portfolio. Now the study's verdict:

```bash
vietquant study --db mining.db report noise-cli
```

```text
study noise-cli: LIMITED
  reasons: unsealed, high_pbo
  DSR diagnostic only: NOT_SIGNIFICANT
  trials: 74 (mining=74); distinct configs 74
  best: Sub(IdxMin(Div(Sub($open,Mean($open,20)),Std($open,20)),5),Cov(CSZScore($low),Div($volume,Ref($volume,10)),10))  sharpe 1.131 annualised over 374 obs (raw, 252/year)
  deflated Sharpe probability: 0.3214  (expected max per-period SR of 74 unskilled trials: 0.0952)
  PBO: 0.812 ± 0.035 (2 s.e., 496 of 12870 combinations); P(out-of-sample loss) 0.835
  SPA p 0.954, Reality Check p 0.956, StepM superior 0 of 74 (against zero)
  haircut Sharpe (BHY): 0.000 annualised (100% haircut)
  lockbox: not sealed
  - Only recorded trials count. Completeness and independence are not verified.
  - Raw returns use a zero hurdle; cash carry is not evidence of skill.
  - The best per-period Sharpe 0.0712 does not clear the expected maximum 0.0952 of 74 unskilled trials with confidence 0.95 (deflated probability 0.3214).
  - PBO 0.81 > 0.5: the in-sample winner usually ranks below the median out of sample.
  - MinTRL: the best trial has 374 observations but needs 534 for 95% confidence that its Sharpe is above zero (before deflating).
  - MinBTL: 74 trials need 4.6 years of data before an annualised Sharpe of 1.13 stops being expected from noise; the best trial has 1.5.
  - Haircut Sharpe (Harvey-Liu, BHY, 74 tests): annualised 1.131 becomes 0.000 (100% haircut).
  - SPA (Hansen) p = 0.954: the best of 74 aligned trials is not significantly better than zero after the search (Reality Check p = 0.956).
  - No lockbox is sealed: nothing separates tuning data from the final test.
```

On data with no structure the best of 74 candidates has an annualised Sharpe of **1.13**. A backtest-only workflow would stop there and call it a result. The study's verdict is `LIMITED` (no lockbox and a high PBO), and its deflated Sharpe probability is 0.32: far below the 0.95 bar.

## 4. One hypothesis versus a search

`examples/expressions/mine_and_deflate.py` runs the same two datasets two ways. First a **pre-registered** hypothesis: one expression written down before looking (`CSRank(Mean($close, 5) / $close)`) through a proposer that proposes only it. Then a search: 10 random rounds and 10 mutation rounds in a second study.

```bash
python examples/expressions/mine_and_deflate.py /tmp/vq26
```

```text
planted  1 trial   verdict insufficient     {'ic_mean': 0.06717924896986315, 'holdout_ic': 0.061216711287017896, 'dsr': None, 'significant': None}
planted  154 trials verdict not_significant  {'ic_mean': 0.06098490134561473, 'holdout_ic': 0.05535773479242735, 'dsr': 0.0026342712438535143, 'significant': False}
         expected max per-period SR of 154 unskilled trials: 0.457 (SR variance across trials 0.0291)
         best: Mul(Rank(Neg(Abs($close)),5),Rank(Neg($high),5))
noise    1 trial   verdict insufficient     {'ic_mean': 0.01072124511440338, 'holdout_ic': 0.0019964553457928387, 'dsr': None, 'significant': None}
noise    154 trials verdict not_significant  {'ic_mean': 0.01934361405948807, 'holdout_ic': -0.003961890181813739, 'dsr': 0.24596937827763837, 'significant': False}
         expected max per-period SR of 154 unskilled trials: 0.147 (SR variance across trials 0.0030)
         best: Rank(Neg(Mul($high,Greater(Delta(Slope($low,40),5),Div($close,Rank(CSR
```

Reading it:
- **The pre-registered factor separates the two worlds.** On `planted` its IC is 0.067 in the search window and 0.061 in the holdout; on `noise` it is 0.011 and 0.002. One trial has no multiple-testing problem, but the verdict is `insufficient`: the deflated Sharpe needs more than one trial to estimate its spread.
- **The mined winner on noise fails the holdout.** Its search IC (0.019) is higher than the hand-written one, but its holdout IC is -0.004. A factor selected on the search window did not survive.
- **The mined winner on the planted data holds out** (0.061 and 0.055). The miner did find the reversal: `Rank(Neg($close),5)` is its core.
- **But the DSR says not significant in both, and lower on the planted data (0.003) than on noise (0.246).** This looks backwards and needs an explanation. The DSR compares the best Sharpe to the best expected from unskilled trials, using the *spread of Sharpe ratios across all trials* as the yardstick. In the planted world many candidates load on the real effect, with positive and negative signs, so the spread is ten times larger (0.0291 against 0.0030) and the bar rises to 0.457 against 0.147. The best per-period Sharpe (0.31) does not reach that. This is my reading of the numbers; the arithmetic is in the report. Practical conclusion: **the DSR is conservative when the trial set contains a genuine, repeated effect**, and it cannot be read alone. Use it with the holdout and the preregistered one-trial comparison. A real effect found early should be written down as a hypothesis and tested on data the search never saw.
- The holdout number is read once, after ranking, and is not a lockbox. For a real conclusion seal a lockbox with `vietquant study seal` ([Tutorial 20](20-verifiable-research.md)) and open it once.

## 5. What is and is not modelled

- The mining score is a research proxy: rank IC, and a rank-weighted dollar-neutral long-short return on next-bar returns, with no costs and no HOSE rules (no T+2, no short-selling ban, no price limits). A factor that works here still has to be turned into a long-only, tradable strategy, which [Tutorial 21](21-stops-and-brackets.md) and the bar engine cover.
- Only trials recorded in the study are counted; a candidate you tried in a notebook and did not record is invisible to the deflation.
- Expression values are floats, not `Decimal`. The semantics follow Qlib's operators with deliberate differences (negative `Ref` refused, `WMA` as a true weighted mean); the [guide](../expressions.md#differences-from-qlib-deliberate) lists them.
- The data is synthetic and the planted reversal is mine; the results say how the tools behave on a known world, not that this factor exists in Vietnam.

## Next

- [Expressions guide](../expressions.md): every operator, processors, the disk cache, custom operators, proposers (any object with `propose(history)` works, including an LLM wrapper whose every call is counted).
- [Tutorial 22](22-parameter-search-and-walk-forward.md): the same accounting for parameter search.
- [Tutorial 20](20-verifiable-research.md): sealing the last year for one look.
