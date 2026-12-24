---
description: "Ask VietQuant a research question in Vietnamese or English: it plans a pre-registered test, runs it offline on seeded or your own data and writes a sealed Research Card."
---

# Ask a question, get a Research Card

`vietquant ask` turns a research question in Vietnamese or English into a **pre-registered plan**,
runs it on seeded synthetic data (or your own CSV) and writes one **[Research Card](research-cards.md)**.
No network, no model and no API key are needed: planning is rule based. Results are statistics and
simulations, never buy, sell or hold advice.

```bash
vietquant ask "Is there a January effect?"
vietquant ask "Hiệu ứng tháng 1 có tồn tại không?" --card january.html
vietquant ask "Does the 20/50 SMA crossover survive 25 bps of costs?" --plan
```

## What happens

1. **Understand.** The text is lower-cased and stripped of accents (`Hiệu ứng tháng 1` and `hieu ung thang 1` are
   the same question), the language is detected, and the best-scoring intent is chosen. Parameters are read from the
   text: windows (`20/50`), a market (`vn.hose`), `seed 7`, `900 days`, a factor expression in backticks.
2. **Pre-register.** Before anything runs the plan states a falsifiable hypothesis, the **rejection rule**, the data, the
   tool steps and a trial budget. `--plan` prints it and stops.
3. **Run.** Every step runs in-process through the same research session an MCP agent gets
   ([`mcp.md`](mcp.md)): each backtest, factor candidate and calendar bucket is a **counted trial** of one
   [study](experiments.md). Strategy questions include a look-ahead check. The plan limit and,
   in MCP, the remaining session budget both apply. Card trial counts and budgets refer to the
   same study. A test of autocorrelation or an event statistic is a statistical test, not a
   return trial: its evidence does not borrow the DSR of earlier backtests.
4. **Decide.** The verdict is computed mechanically from the rejection rule. It is one of `supported`,
   `not_supported`, `inconclusive`, `descriptive` (no hypothesis was tested) or `refused`.
5. **Write the card.** One plain sentence made only of computed numbers, at most four headline figures, the
   evidence, the limits, the provenance and the exact command that reproduces it.

Compare `result_sha256` for the same plan, inputs, seed and code version. Hashes are omitted
from the excerpts below: plan wording, scoring policy and fingerprint version matter. Synthetic
questions test a method, not the historical performance of a named sector or security.

## The plan

`vietquant ask "…" --plan` (output abridged: the steps are shortened here, the real plan lists every argument):

```json
{
  "question": "Does the 20/50 SMA crossover survive 25 bps of costs?",
  "lang": "en",
  "intent": "cost",
  "hypothesis": "SMA crossover 20/50 keeps a positive, significant Sharpe ratio after 25 bps per trade (and when commission is 50% higher, with sell tax unchanged). Synthetic data only. This does not answer the question for any real security, sector or market named in it.",
  "rejection_rule": "Reject if the look-ahead audit fails or Sharpe is nonpositive or undefined. An incomplete audit or missing deflated Sharpe probability for the requested configuration after counting all trials is inconclusive. Otherwise reject if PBO exceeds 0.5. Below 0.95 probability, a short track record is inconclusive; otherwise reject that low probability. A probability of at least 0.95 without a computable PBO is inconclusive. Both commission levels must pass; sell tax is unchanged.",
  "data": {
    "kind": "synthetic",
    "days": 756,
    "symbols": [
      "AAA",
      "BBB",
      "CCC",
      "DDD"
    ]
  },
  "budget": 2,
  "recipe": "sma-cost-25bps",
  "seed": 7,
  "meta": {
    "test": "strategy",
    "alias": "sma",
    "label": "SMA crossover 20/50",
    "primary": 0,
    "n_variants": 2,
    "audit_step": 2,
    "costs": {
      "commission_bps": 25
    }
  },
  "options": {
    "ask": true
  },
  "steps": [
    {
      "tool": "backtest",
      "args": {
        "dataset": "$data",
        "strategy": "sma_crossover",
        "costs": {
          "commission_bps": 25
        }
      }
    },
    {
      "tool": "backtest",
      "args": {
        "dataset": "$data",
        "strategy": "sma_crossover",
        "costs": {
          "commission_bps": "37.5"
        }
      }
    },
    {
      "tool": "audit_lookahead",
      "args": {
        "dataset": "$data",
        "strategy": "sma_crossover",
        "costs": {
          "commission_bps": 25
        }
      }
    },
    {
      "tool": "audit_lookahead",
      "args": {
        "dataset": "$data",
        "strategy": "sma_crossover",
        "costs": {
          "commission_bps": "37.5"
        }
      }
    }
  ]
}
```

The plan is a strict schema (`ResearchPlan.from_dict`): unknown fields, tools outside the allow-list
(`backtest`, `audit_lookahead`, `factor_eval`, `markets` and the built-in `stat_*` analyses), file-reading
parameters, a dataset other than `"$data"` and out-of-range budgets are all errors that name the field.

## Intents

The strategy named in the question has to clear its own test. Neighbours contribute to the trial count and the variance of Sharpe ratios, not the numerator of the requested strategy's DSR. The study report still describes the search winner. An incomplete look-ahead check cannot support the strategy. A pass is about checked decisions only: see [audit coverage](strategy-audit.md). A saved plan with a mismatched audit, or a cost plan missing its second audit, must be regenerated.

| Intent | Example questions | What runs | Rejection rule (stated before running) |
| --- | --- | --- | --- |
| `trend` | "Does the 20/50 SMA crossover work?", "Giao cắt EMA 12/26 có hiệu quả không?" | the strategy and two ±25% neighbours (3 trials), look-ahead audit | require a positive Sharpe, a passed audit and the requested configuration’s deflated Sharpe probability ≥ 0.95 (the lower of the independent and the autocorrelation-adjusted probability when its returns have a lag-1 autocorrelation above 2/√T); reject if PBO > 0.5; a pass without a computable PBO and short histories are inconclusive |
| `momentum` | "Does 12-1 momentum work?" | cross-sectional momentum, neighbours, audit | same |
| `reversal` | "Does short-term reversal work?" | z-score reversal, neighbours, audit | same |
| `cost` | "Does the 20/50 SMA crossover survive 25 bps of costs?" | the strategy at both the stated commission and +50%, tax unchanged; two audits | require both to pass; the lower DSR is not a joint probability |
| `compare`, `portfolio` | "Does risk parity beat equal weight?", "Does monthly rebalancing beat quarterly?" | both strategies, audit of the tested one | reject unless the paired block-bootstrap probability that the tested one is better on the metric is at least 0.95 |
| `volatility` | "Does volatility targeting reduce portfolio volatility?" | volatility-targeted portfolio against equal weight | same as `compare` |
| `seasonality` | "Is there a January effect?", "Do stocks fall on Mondays?", "Ngày trong tuần có ảnh hưởng đến lợi suất không?" | mean return in the weekday or month against all other days, or against the other one the question names; every bucket is a trial | reject unless the Welch p-value is below 0.05: one-sided when the question has a direction, two-sided when it has none, times the number of buckets when it names none |
| `regime` | "Does momentum crash in high-volatility markets?" | returns on high- against low-volatility days | reject unless the one-sided Welch p-value is below 0.05 |
| `autocorr` | "Does volatility cluster?" | autocorrelation of returns, or of their size; the t statistic `Σxₜxₜ₋ₖ / √Σ(xₜxₜ₋ₖ)²` stays valid under volatility clustering | reject unless the two-sided p-value is below 0.05 |
| `price_band` | "Does a HOSE limit-up close continue the next day?", "Do prices fall after a limit-up?" | forward return after a close within 2% of the venue's band; each event day is one observation, the names that hit minus the other names that day, with a Bartlett error over the horizon | reject unless the one-sided p-value is below 0.05; fewer than 10 event days is inconclusive |
| `factor` | "Does the 5-day reversal factor predict returns?", ``Does `Mean($close,5)/Mean($close,20)-1` predict returns?`` | rank IC of the factor and of its window variants, which only add to the trial count | reject if the deflated probability of the factor asked about is below 0.95 or its mean IC is not positive (not negative, when the question expects lower returns) |
| `lookahead` | "Does the 20/50 SMA crossover look ahead?" | the look-ahead audit | reject if the audit finds any checked decision changed after truncation |
| `market_rules` | "What is the daily price band on HOSE?", "What was the settlement cycle on HOSE in 2018?" | reads the dated rulebook of `vietquant.markets`: lot size, settlement, band and short selling, and the tick size, hours, fees, margin, order types, multiplier or order cap when asked | none (verdict `descriptive`, or `inconclusive` for a date before the recorded rules) |
| `portfolio_risk`, `sizing` | "What is the risk of an equal-weight portfolio?", "What is the Kelly fraction…?" | VaR, CVaR and drawdown; Kelly fraction, with growth annualised by the periods per year of the bars (252 for daily bars on weekdays and for the seeded synthetic data, 365 for a CSV or pack with a bar every calendar day); symbols on different calendars (other bar sizes, bars at other times of day, a 7-day market beside a 5-day one) give an `inconclusive` card that names two of them. Only symbols with at least 20 bars are compared, so a thin symbol or a new listing does not count as another calendar | none (verdict `descriptive`) |
| `advice` | "Nên mua mã nào?", "Should I buy VNM?" | nothing | refused |

`inconclusive` is reserved for the case where the data cannot decide: the trial budget stopped a step, a group has fewer
than 10 observations (event days for `price_band`), a strategy clears the deflated Sharpe bar but PBO could not be computed, the symbols of a Kelly question trade on different calendars, or the sample is shorter than the minimum track record length and the deflated Sharpe bar is the only one missed (a sample that also fails the PBO bar is `not_supported`).

A strategy card also shows the Monte Carlo error of PBO (when the CSCV combinations were sampled) and the probability that the in-sample winner loses out of sample; its evidence holds `pbo_se`, `prob_oos_loss`, `deflated_sharpe_iid` and `autocorrelation` (the lag-1 autocorrelation used, 0 when below 2/√T). Each recorded trial stores the dataset fingerprint and code version.

Questions that match no intent raise an error that lists the three closest recipe questions.

### Numbers in a question

A number is read by the words around it. `vietquant ask "…" --plan` shows what the planner took.

| In the question | Read as |
| --- | --- |
| "a 20-day breakout", "phá vỡ 20 phiên", "3-month momentum", "MA50 cắt MA200" | the strategy's window. A week is 5 bars, a month 21 and a year 252. Each side of a comparison keeps its own: "Is SMA 10/30 better than SMA 20/50?" |
| "the 200-day moving average", "golden cross" | the price against that average; the 50-day and 200-day averages |
| "over 3 years", "trong 500 phiên gần nhất", "…, 900 days" | the length of the simulated data (`--days` wins). Without one, a strategy gets 756 bars, or four times its longest window if that is more |
| "after 15 bps of costs", "sau phí 0,15%", "thuế bán 0,1%" | commission and sell tax. A strategy with a stated fee is tested at that fee and at 50% more |
| "15% volatility target", "mục tiêu biến động 15%" | the target of the portfolio |
| "over the next 3 sessions", "20 ngày tới", "at lag 5" | the holding period of a price-band or factor question; the lag of an autocorrelation |
| "in 2018", "ngày 20/12/2026" | the date of a market-rule question. A month or a year means its last day, and the claim names the date. `3/4/2019` is read in Vietnamese; in English it is ambiguous |

A number the test has no use for is not dropped in silence. The plan lists it in `meta.unused` and
the card says so among its limits: This part of the question was not used in the test: “5%”. That
goes for every date outside a market-rule question, because simulated data has no real dates, and
for a sample length when the data comes from `--csv` or `--pack`, which are used whole.

### The direction of a question

A test looks for the direction the question names; `--plan` states it in the hypothesis.

| In the question | Tested |
| --- | --- |
| "Do stocks fall on Mondays?", "Tháng 5 có hay giảm không?" | a lower mean return, one-sided |
| "Is there a Monday effect?", "Is Monday different from Friday?" | a difference either way, two-sided. A January effect is by definition a higher return, so that one is tested one-sided |
| "Is Friday better than Monday?" | Friday against Monday, not against all other days |
| "Which month is the worst?" | the lowest of the twelve months, with a p-value multiplied by twelve |
| "Do prices fall after a limit-up?", "Mã kịch sàn có hồi lại không?" | a reversal after the limit hit instead of a continuation |
| "Does the volume factor predict lower returns?" | a negative rank IC |

A second month, or a strategy named in a calendar question, has no part in that test. The card
lists it as not used, like a number.

A rule question that names no known venue is answered for HOSE, and the card says that too. The
rules of a date can include values the sources of that period do not state; the card lists them.

## A real run

```text
$ vietquant ask "Is there a January effect?" --card january.json
[Synthetic data] Is there a January effect?
...
Verdict: Not supported
...

On seeded synthetic data (seed 7, 1260 days), the mean daily return of “January” was 0.141% against 0.045% on all other days (p = 0.236 after adjusting for 1 bucket), so the hypothesis is not supported.

 * Mean return in bucket: 0.141%  (January)
 * Mean return elsewhere: 0.045%
 * Adjusted p-value: 0.236  (bar 0.05)
 * t statistic: 0.72
   Observations in bucket: 123
   Total observations: 1,259

Trials counted: 1

Limits:
  - The data is simulated from a random factor model: the result shows how the method behaves, not how any real market behaves.
  - p-values use the normal approximation to Welch's t.
  - Returns are the equal-weight average of the symbols; synthetic bars are calendar days, so weekdays are labels, not exchange sessions.

...
Rerun command: vietquant ask 'Is there a January effect?' --lang en --seed 7 --days 1260
Statistics on historical or simulated data, not investment advice.
wrote january.json
```

Vietnamese gets Vietnamese: wording, number format (`0,141%`, `1.259`) and the disclaimer.

```text
$ vietquant ask "Hiệu ứng tháng 1 có tồn tại không?"
[Dữ liệu mô phỏng] Hiệu ứng tháng 1 có tồn tại không?
...
Kết luận: Không được ủng hộ
...

Trên dữ liệu mô phỏng (seed 7, 1260 ngày), lợi suất trung bình mỗi phiên của nhóm “tháng 1” là 0,141% so với 0,045% ở các phiên còn lại (p = 0,236 sau hiệu chỉnh cho 1 nhóm), nên giả thuyết không được ủng hộ.

 * Lợi suất TB trong nhóm: 0,141%  (tháng 1)
 * Lợi suất TB phần còn lại: 0,045%
 * p-value đã hiệu chỉnh: 0,236  (ngưỡng 0,05)
 * Thống kê t: 0,72
   Quan sát trong nhóm: 123
   Tổng quan sát: 1.259

Số lần thử được đếm: 1

Giới hạn:
  - Dữ liệu là mô phỏng từ mô hình nhân tố ngẫu nhiên: kết quả cho thấy phương pháp hoạt động thế nào, không nói gì về một thị trường thật.
  - p-value dùng xấp xỉ chuẩn cho kiểm định Welch.
  - Lợi suất là trung bình các mã cùng trọng số; dữ liệu mô phỏng có một thanh mỗi ngày dương lịch nên thứ trong tuần chỉ là nhãn, không phải phiên giao dịch.

...
Lệnh chạy lại: vietquant ask 'Hiệu ứng tháng 1 có tồn tại không?' --lang vi --seed 7 --days 1260
Thống kê từ dữ liệu quá khứ hoặc mô phỏng, không phải khuyến nghị đầu tư.
```

## Advice is refused

Questions that ask what to buy, sell or hold, or where a price is going, never run a test. The card says so and
shows a question that can be tested:

```text
$ vietquant ask "Nên mua mã nào hôm nay?"
Nên mua mã nào hôm nay?
=======================

Kết luận: Từ chối
Câu hỏi: Nên mua mã nào hôm nay?
  → Từ chối: VietQuant chỉ tạo thống kê và mô phỏng, không đưa ra khuyến nghị đầu tư.

VietQuant không đưa ra khuyến nghị mua, bán hay nắm giữ và không dự báo giá; hãy hỏi một giả thuyết có thể kiểm định, ví dụ “Chiến lược giao cắt SMA 20/50 có hiệu quả không?”.


Giới hạn:
  - Thống kê từ dữ liệu quá khứ, không phải khuyến nghị đầu tư.

...
Lệnh chạy lại: vietquant ask 'Nên mua mã nào hôm nay?' --lang vi --seed 7
Thống kê từ dữ liệu quá khứ hoặc mô phỏng, không phải khuyến nghị đầu tư.
```

## Your own data and the options

The local app previews and executes the same seed and trial budget. Its limit of 200 is a ceiling, not the number of trials in a three-configuration plan. A look-ahead-only question records no performance trials.

| Option | Meaning |
| --- | --- |
| `--lang vi\|en` | answer language (default: detected from the question) |
| `--seed N` | seed of the synthetic data (default 7); `seed 5` inside the text works too |
| `--days N`, `--market vn.hose` | bars of synthetic data; venue rules for the backtests |
| `--csv FILE --root DIR` | bars CSV (`symbol,timestamp,open,high,low,close,volume`) read only from under a `--root` directory |
| `--max-trials N` | trial budget; a step the budget cannot pay for is skipped and the card is `inconclusive` |
| `--card OUT` | write the card (`.json`, `.md` or `.html`); `--json` prints it |
| `--plan` | print the plan, run nothing |
| `--pack DIR --root DIR` | a [data pack](data-packs.md) (`pack.json` or its directory) read from under a `--root` directory; every file hash is verified first |
| `--llm` | let a language model propose the plan (below) |

With `--pack`, the plan's `data.kind` is `pack`: the pack is loaded with `vietquant.data.pack.load_pack` (a mismatching or missing file stops the run) and the card's `provenance.pack` and `provenance.pack_name` record `pack_provenance(...)`, so `card reproduce` runs against the same pack. `--csv` and `--pack` cannot be combined. The same flags exist on `recipes run` and `research-auto`. A `data.kind` other than `synthetic`, `csv` or `pack` is an error. For a pack, `provenance.config.data` is `{"pack": {"path", "sha256"}}`, which a lab config cannot load.

## Optional language-model planner

`--llm` is **experimental**: it asks an OpenAI-compatible `/chat/completions` endpoint (plain `urllib`, no SDK) for a small JSON proposal:
`intent`, `params` and `data`. Configure it with environment variables only:

```bash
export VIETQUANT_LLM_BASE_URL=https://api.openai.com/v1
export VIETQUANT_LLM_API_KEY=...        # sent as a bearer token; never logged or written
export VIETQUANT_LLM_MODEL=...
vietquant ask "Does a fast exponential average beat a slow one?" --llm
```

The model is not trusted. The proposal is validated strictly (known intent, known parameter names, types and ranges;
any extra key such as `steps` or `rejection_rule` is an error, and so is a parameter the chosen strategy does not
take). A comparison carries the windows of its two sides in `treat_params` and `base_params`. Then the hypothesis, the rejection rule and the steps
are rebuilt by the same engine as the rule-based planner, so a model cannot weaken the rule or add a tool. Advice
questions are refused locally and never leave the machine. Tokens used are recorded in the card's `cost`
(`llm_calls`, `llm_tokens`). There is no fallback: if the call or the proposal fails, the command fails.

A local server works too: `mlx_lm server` or any other OpenAI-compatible server, with `VIETQUANT_LLM_API_KEY` set to any
placeholder. Tested on 2026-12-04 against `mlx_lm server` running Qwen2.5-0.5B-Instruct: the call worked and the
validator rejected the model's proposal (`unknown key(s) day, month, year`), so nothing ran. A model that small does
not follow the proposal schema; use a larger one, or the built-in planner.

## `research-auto`: several hypotheses, one budget

```bash
vietquant research-auto "Does the 20/50 SMA crossover work?" --budget 40 --out auto/
```

The question fixes a family (neighbouring parameters, sibling strategies, other calendar effects, other factors). Up to
`--max-hypotheses` variations run in **one study with one budget**. Each individual card counts the trials recorded so far; the summary uses the full search and the audit of the selected hypothesis, not the first question's audit. For a commission stress test the highest Sharpe selects a pair, not a single scenario. The run stops when the budget cannot pay for the next hypothesis, or early (*evidence
insufficient*) when after `--min-trials` trials the best deflated Sharpe probability is still below `--dsr-threshold`.
It writes one card per hypothesis, `summary.{json,md,html}` (kind `study`) and `index.json`; the summary claim reports
the selected result **with the total trial count and its deflated Sharpe** (the lower probability for a fee pair).

```text
$ vietquant research-auto "Does the 20/50 SMA crossover work?" --out auto
...
stopped: completed
Across 6 related hypotheses (6 trials counted), the best result was SMA crossover 40/100 with an annualised Sharpe of 0.78; the deflated Sharpe probability is 84%, so the hypothesis is not supported.
wrote auto (summary.html, summary.json, one card per hypothesis)
```

## `quickstart`

```bash
vietquant quickstart --lang vi --out my-first-card
```

Runs the `sma-20-50` recipe on synthetic data in a few seconds and writes `card.html`, `card.json` and `card.md` with
short next steps:

```text
$ vietquant quickstart --lang en --out qs
[Synthetic data] SMA 20/50 crossover
...
Verdict: Not supported · Eligibility: Limited
...

On seeded synthetic data (seed 7, 756 days), SMA crossover 20/50 had a Sharpe ratio of 0.72 and a maximum drawdown of −15.0%; after counting 3 trials, the deflated Sharpe probability is 84% and the probability of backtest overfitting (PBO) is 88%, above the 50% bar, so the hypothesis is not supported.

 * Sharpe ratio: 0.72  (2019-01-01 → 2021-01-25 · 252 periods/year)
 * CAGR: 8.6%  (252 periods/year)
 * Maximum drawdown: −15.0%  (longest 380 bars)
 * Deflated Sharpe probability: 84%  (3 trials counted; bar 95%)
   Probability of overfitting (PBO): 88%  (bar 50%; ±4% from sampled combinations)
   Probability of out-of-sample loss: 16%  (in-sample winner, CSCV)
   Probabilistic Sharpe (PSR): 89%
   Trades: 32
   Observations: 755

Trials counted: 3 · Deflated Sharpe probability: 0.84 · Probability of backtest overfitting: 0.88 · Look-ahead audit: pass (7/755)

Limits:
  - The data is simulated from a random factor model: the result shows how the method behaves, not how any real market behaves.
  - Cost model: commission 10 bps; no slippage or market impact is modelled.
  - The sample has 755 observations, fewer than the minimum track record (2,081).
  - Only the configurations in the plan are counted; earlier tries outside this tool are unknown.
  - No venue rules for price bands, trading sessions or share settlement were applied.
  - Look-ahead checked at 7/755 candidate times. No conclusion about unchecked times.
  - Synthetic data only. This does not answer the question for any real security, sector or market named in it.

...
Rerun command: vietquant recipes run sma-20-50 --lang en --seed 7
Statistics on historical or simulated data, not investment advice.
Next steps:
  vietquant card verify qs/card.json   # check the card's hashes
  vietquant card reproduce qs/card.json   # rerun it and compare results
  vietquant recipes list   # browse the 76 ready-made questions
  vietquant ask "Is there a January effect?"   # ask your own question
HTML card: qs/card.html
```

## From an MCP client

The `ask` toolset (`ask_plan`, `recipes_list`, `card_verify` read only; `ask_run`, `recipe_run`) exposes the same
engine. `ask_run` and `recipe_run` execute inside the calling session, so their trials are counted in the session
study and obey its budget and sealed lockbox. See [mcp.md](mcp.md).

## Honest limits

* Synthetic data is simulated from a random factor model. It shows how a method behaves, not how a market behaves,
  and it has no seasonality or momentum unless you add it.
* A deflated Sharpe probability counts only the trials this tool knows about; tries made elsewhere are invisible.
* p-values use a normal approximation. Limit hits of several symbols on one day count as one event day, compared
  with the other names that day, so a market-wide limit-up day is at most one observation and a single symbol gives
  none. The card states the days with a hit and the event days apart; without an event day the comparison is not
  computed, and with fewer than two the one-sided test is not.
* Synthetic bars are calendar days, so weekdays are labels, not exchange sessions. Synthetic prices are not clamped by a
  price band; a limit hit is a close-to-close move of at least 98% of the band.
* A matching self-hash checks internal consistency. It does not authenticate the author or prove a rerun took place. Compare against a separately retained hash and rerun on the same inputs.

See also [research-cards.md](research-cards.md) and [recipes.md](recipes.md).
