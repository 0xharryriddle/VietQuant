---
description: "Does a model's top-N stock picks beat the index after costs? `vietquant factor topn` makes walk-forward Alpha158 predictions once and trades them four ways (daily rank, top-k dropout, a rank buffer, a turnover cap) through the event engine with the same costs, against buy-and-hold of the index."
---

# Top-N picks after costs

A model that ranks stocks and buys the top N every day is easy to build and easy to flatter. The costs of trading come out of the profit, and the more of the book the rule turns over each day, the more they take. This page covers one command and one function that put that to the test on **your** bars:

- `vietquant factor topn` (Python: `vietquant.ml.topn.topn_study`) makes walk-forward out-of-sample predictions **once**, then trades the same predictions four ways through the event engine with the same costs, and compares each with buy-and-hold of an index;
- `MLSignalStrategy` in `rank` mode takes two turnover controls, `buffer` and `max_turnover` ([Experiments and ML](experiments.md)).

Everything here is a simulation on the bars you give it. It is not a live result, and nothing on this page says a strategy is tradable.

## Why this exists

A widely shared post (as I read it; I have not checked its numbers) said that Microsoft's Qlib, with the Alpha158 features and LightGBM, buying the top 20 NASDAQ-100 names every day from 2017 to November 2020 on a $100M book, made +87.2% after costs against +148.6% for `^NDX`, beat the index in one year of four, turned over about 30% of the book a day, and paid about $36.7M in costs. Those are the post's claims. What this page can show is the mechanism, with numbers from runs I made: how much of the gross profit a daily rotation hands to costs, and how much a turnover rule gives back.

Qlib's own answer is `TopkDropoutStrategy` (its strategy documentation): hold K names and sell at most `Drop` of them per day, so about `2 × Drop / K` of the book is traded per day (`Drop` sells and `Drop` buys). VietQuant has it as `MLSignalStrategy(mode="topk_drop")`.

## The study

```bash
pip install "vietquant[ml] @ git+https://github.com/0xharryriddle/VietQuant.git@main"   # numpy, scikit-learn, LightGBM

vietquant factor topn --synthetic --model ridge          # offline, seeded, in seconds
vietquant factor topn --bars bars.csv --benchmark qqq.csv --top 20 \
    --commission-bps 5 --slippage-bps 5 --start 2017-01-01 --end 2020-11-30 --json topn.json
```

`topn` is a subcommand of `vietquant factor`, which already holds the Alpha158 and factor tools; there is no separate `ml` command.

What it does:

1. Computes [Alpha158](alpha158.md) features and the label for the traded symbols (the benchmark is never traded).
2. Trains the model on the label's cross-sectional rank among the symbols of the same bar (`--label-norm cs_rank`, Qlib's `CSRankNorm`; `none` uses the raw two-bar return) and predicts walk-forward: an expanding window, refit every `--test-size` bars (63), training rows purged of labels that reach into the test block (counting the bars of each label's own symbol, so a halted name's label is purged up to the bar it really ends on) and embargoed by `--embargo` bars (5). The first test block starts at `--start`; everything before it only trains. This is `fit_predict_walk_forward`, once.
3. Trades the same predictions in the bar engine, with orders at a bar's close that fill at the next open, and the same costs for every variant:

| Variant | Rule |
|---|---|
| `daily` | hold the `--top` highest predictions, re-ranked every bar (`rank` mode) |
| `topk_drop` | Qlib's top-k dropout, at most `--n-drop` swaps per bar (default 2) |
| `buffer` | `rank` mode; a held name is kept until its rank is beyond `top + --buffer` (default 10) |
| `max_turnover` | `rank` mode; each rebalance buys at most `--max-turnover` of the book (default 0.10) |
| `benchmark` | buy and hold of the index (always added; no cost is charged) |

Inputs. `--bars` is a long CSV, `symbol, ts` (or `timestamp`), `open, high, low, close, volume`, **adjusted for splits and dividends**, daily. The index is a second CSV (`--benchmark`) or a symbol of the bars (`--benchmark-symbol`); `--synthetic` brings seeded bars and an equal-weight index. `--model` is any name of `vietquant.ml.available_models()` (`lightgbm` by default, `ridge` for a light one), or `random`, a noise model with a `--seed`: a control that shows what the universe, the rule and the costs give with no skill. Without numpy or the model's package the command exits 2 and names `vietquant[ml]`. `--json OUT` writes every number below. There is no `--card` option: the study's rule and evidence do not yet fit a Research Card.

The same from Python:

```python
from vietquant.data.io import read_bars
from vietquant.ml.topn import TopNCosts, topn_study

study = topn_study(
    read_bars("bars.csv"), read_bars("qqq.csv"), top=20,
    costs=TopNCosts(commission_bps=5, slippage_bps=5),
    start="2017-01-01", end="2020-11-30",
)
print(study.render())
report = study.report("topk_drop")   # a VariantReport; study.to_dict() is the JSON
```

`backtest_variants(data, predictions, benchmark, ...)` runs only the trading half on predictions you already have, using the standard library alone.

### What each number means

- **net total, net/yr**: after fees and slippage. Annual figures compound to 252 bars a year, like the rest of `vietquant.analytics`.
- **gross/yr**: the same fills with the fees and the slippage added back. Slippage is measured against the bar's open, the reference of a market order, so `gross − fees − slippage = net` holds exactly.
- **fees, slippage**: in the account currency over the whole run.
- **cost/gross**: `(fees + slippage) / gross profit`. It can exceed 100%, which means the costs were larger than the profit before them; it is `n/a` when the gross profit is not positive.
- **turn/day**: one-way, half of the traded notional (buys plus sells) over the average equity and the number of bars. Replacing the whole book every bar is 100%. The total traded notional is in the JSON as `traded_notional`.
- **excess/yr**: net annual return minus the index's, in percentage points per year.
- **per-year table, yrs beat**: calendar-year returns of each variant and of the index, from the last bar of the previous year (the first year from the first bar, so the first and the last year can be partial), the excess, and the number of years the variant's return was above the index's.
- **sharpe, max dd**: from the bar returns of the equity curve, with no risk-free rate.
- `rank_ic` (JSON `setup`): the mean cross-sectional Spearman correlation of prediction and label, the first thing to read: if it is near zero the model has no skill, and every difference between variants is about costs and luck.

## The turnover controls

Both apply to `MLSignalStrategy(mode="rank", ...)`, are off by default (existing behaviour and recorded parameters are unchanged), and are rejected in other modes.

```python
MLSignalStrategy(predictions, mode="rank", top=20, buffer=10)         # hysteresis band
MLSignalStrategy(predictions, mode="rank", top=20, max_turnover=0.10)  # cap on one rebalance
```

**`buffer`.** A held name keeps its slot until its rank falls beyond `top + buffer` (for a short leg, `bottom + buffer`). The kept names (best rank first, at most `top`) take the slots first, and the free slots go to the best-ranked names that were not kept. A name ranked `top + 1` is kept; one ranked `top + buffer + 1` is sold. It is a rank band, not a score threshold, so it needs no scale for the predictions.

**`max_turnover`.** The largest one-way turnover of one rebalance: the larger of the fraction of the book bought and the fraction sold. Replacing a fully invested book at once is 1.0, and so is building one from cash. When the move to the new targets is bigger, every weight covers the same fraction of its way, so the book reaches the targets over several bars and the initial build-up takes `1 / max_turnover` bars. Sells are sent before buys, so the cash they free funds the buys.

With either control on, only names whose target weight changed are traded; unchanged names are not re-balanced to equal weight, so the cap holds for the orders actually sent. The plain `rank` mode (and so the `daily` variant) still re-balances every held name whenever the set changes. This is a difference in the rules, and it is part of what the comparison measures.

## A measurement: the post's setup, on bars I downloaded

This is the setup of the post as closely as I could reproduce it, run on 2026-12-10. It is not the post's run: I do not know the post's universe, costs or model settings, and the universe below is biased.

**Data.** Adjusted daily bars from Yahoo Finance through `yfinance` 1.8.0 (`auto_adjust=True`, prices rounded to 4 decimals), 2012-01-03 to 2020-11-30, for 91 tickers from a list of recent NASDAQ-100 members that I wrote down from memory and did not check against the index, plus QQQ as the benchmark (adjusted, so it includes dividends). Eight tickers of the list returned no data from `yfinance` for the range and were dropped (ABNB, CEG, DASH, EA, GEHC, GFS, WBA and WBD; several of them were not listed until after 2020). Fifteen of the 91 listed after 2012-02 (for example MRNA, CRWD, DDOG, PDD, ZS) and are used from their first bar. **Survivorship bias.** The list is today's members applied to the past, with no point-in-time membership: a name that was in the index in 2017 and later left is absent, and every name present went on to be a member. This favours the picks. The data is not committed (a vendor's terms); the CSVs I used have SHA-256 `e07634a7…` (91 names) and `15241f03…` (QQQ), and an adjusted history from the same source can differ when you download it.

**Run.**

```bash
vietquant factor topn --bars ndx_names.csv --benchmark QQQ.csv --top 20 --model lightgbm \
    --commission-bps 5 --slippage-bps 5 --initial-cash 100000000 \
    --start 2017-01-01 --end 2020-11-30 --json topn_real.json
```

LightGBM with the library's defaults (100 trees, 15 leaves, learning rate 0.05), 16 refits of 63 bars, trained from 2012, 86,597 out-of-sample predictions from 2017-01-03 to 2020-11-30. Costs: 5 bps commission plus 5 bps of slippage per side, **my assumption**, not a quote from a broker; no market impact, no tax, no borrow, no index-fund fee. Python 3.12.13, numpy 2.5.5, LightGBM 4.7.0, macOS on Apple silicon; the run took 2 min 36 s.

```text
top-20 lightgbm picks vs QQQ, 2017-01-03 to 2020-11-30, 91 symbols, costs per side: 5 bps commission + 5 bps slippage

variant       net total  net/yr  gross/yr        fees    slippage  cost/gross  turn/day  excess/yr  yrs beat  sharpe  max dd
daily             49.3%   10.8%     27.5%  55,454,914  53,424,640         69%     52.7%   -16.7 pp       0/4    0.53  -38.8%
topk_drop        203.0%   32.8%     35.8%  14,054,045  13,619,203         12%      8.4%    +5.3 pp       4/4    1.30  -31.7%
buffer           113.4%   21.4%     33.4%  48,378,931  46,791,941         46%     39.3%    -6.1 pp       1/4    0.89  -36.0%
max_turnover     212.8%   33.9%     37.3%  16,146,621  15,585,433         13%     10.0%    +6.4 pp       3/4    1.33  -34.2%
benchmark        158.2%   27.5%     27.5%           0           0         n/a      0.0%    +0.0 pp         -    1.15  -28.6%

calendar-year returns (excess in percentage points; first/last year may be partial)
year  benchmark   daily  topk_drop  buffer  max_turnover  daily excess  topk_drop excess  buffer excess  max_turnover excess
2017      31.5%    3.5%      33.2%    9.5%         23.9%         -28.0              +1.7          -22.0                 -7.6
2018      -0.1%  -12.8%       8.4%   -6.6%         10.7%         -12.7              +8.6           -6.5                +10.8
2019      39.0%   22.0%      40.3%   34.0%         42.2%         -16.9              +1.3           -4.9                 +3.2
2020      41.5%   35.6%      49.5%   55.6%         60.5%          -5.9              +8.1          +14.2                +19.0
```

For scale, the price index `^NDX` rose 149.8% over the same bars (4,911.33 on 2017-01-03 to 12,268.32 on 2020-11-30, from the same download), against QQQ's 158.2% with dividends. The engine rejected a handful of orders for lack of leverage room (4 for `daily`, 4 for `buffer`, 1 for `topk_drop`, none for `max_turnover`, out of 30,067, 15,572, 3,327 and 85,723 fills).

### What this does and does not show

- **The cost mechanism reproduces.** Buying the top 20 every day turned over 52.7% of the book a day one-way (the post's 30% a day may be defined differently; I cannot tell). The strategy earned 27.5% a year before costs, the same as the index, and paid $108.9M of fees and slippage on a $100M book over 3.9 years: 69% of its gross profit. After costs it lost 16.7 points a year to QQQ and beat it in none of the four calendar years. This agrees with the direction of the post's claim; it is not a check of its numbers.
- **Turnover controls cut the bill, not the model's quality.** Top-k dropout (2 swaps a day) and a 10% one-way cap held turnover to about 8–10% a day and the costs to 12–13% of gross profit.
- **The model has no measurable skill here.** The mean cross-sectional rank IC of the out-of-sample predictions is **0.0035**. A first run on the raw two-bar return as the label gave an IC of −0.003 with similar results (net/yr: daily 11.1%, top-k dropout 33.6%, buffer 22.8%, max turnover 35.7%); I switched the default to the rank label after seeing that, so this page has seen two trials of the model, not one. With an IC this small the differences between variants cannot be read as skill.
- **A control with no model gives the same picture.** The same study with `--model random` (noise predictions; seeds 0, 1 and 2, everything else identical) gave a net annual return of −9.4% to −0.4% for `daily`, 22.0% to 32.0% for `topk_drop` and 27.7% to 29.8% for `max_turnover`, against 32.8% and 33.9% for LightGBM, and a gross annual return of 16.7% to 35.2%, around the index's 27.5%. Noise predictions, rank IC 0.003 to 0.006, got within the spread of the model's result: the survivor-biased universe, the equal weights and the cost drag explain these numbers, and the model adds nothing I can detect. A beat of the index by `topk_drop` or `max_turnover` in this table is therefore **not** evidence of an edge.
- **What is solid:** the ordering of the cost drag across variants, and the arithmetic of the report (`gross − costs = net`, checked in the tests). **What is not:** any claim that the LightGBM picks beat the index. The list of names is survivor-biased, one four-year window is one path, the cost level is assumed, and the benchmark is a cap-weighted index with real membership while the picks are an equal-weighted basket of survivors.

### Limits of the simulation

- Orders go out at the close and fill at the next open, with the commission and slippage above, no market impact and no queue. A $100M book across 20 large caps would see impact that a flat 5 bps ignores.
- `max_turnover` sends many tiny orders while it converges (85,723 fills against 3,327 for top-k dropout). Commission here is a fraction of notional; a broker with a per-order minimum would charge much more.
- The benchmark is bought at the first bar's close and costs nothing; the strategies start a bar later, at the next open.
- Rejected orders are not retried. A few were rejected for leverage room; the counts are in the JSON (`rejected_orders`).
- One universe, one window, one model with default settings. The numbers are for this setup only.

## Reproduce the download

```python
import csv
import yfinance as yf

TICKERS = "AAPL MSFT NVDA ...".split()   # the 91 names listed above, or your own
START, END = "2012-01-01", "2020-12-01"  # END is exclusive


def fetch(symbol):
    frame = yf.download(symbol, start=START, end=END, auto_adjust=True, progress=False)
    if len(frame) == 0:
        return []
    frame.columns = [c[0] for c in frame.columns]
    return [
        (symbol, f"{ts.date().isoformat()}T00:00:00+00:00",
         *(round(float(r[c]), 4) for c in ("Open", "High", "Low", "Close")), int(r["Volume"]))
        for ts, r in frame.iterrows()
    ]


with open("bars.csv", "w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["symbol", "ts", "open", "high", "low", "close", "volume"])
    for symbol in TICKERS:
        writer.writerows(fetch(symbol))
```

Use your own list and a point-in-time membership source if you can get one; this study keeps the traded symbols fixed for the whole run.
