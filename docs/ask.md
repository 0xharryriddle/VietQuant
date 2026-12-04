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
   [study](experiments.md), the look-ahead audit always runs for strategy questions, and the trial budget is enforced.
4. **Decide.** The verdict is computed mechanically from the rejection rule. It is one of `supported`,
   `not_supported`, `inconclusive`, `descriptive` (no hypothesis was tested) or `refused`.
5. **Write the card.** One plain sentence made only of computed numbers, at most four headline figures, the
   evidence, the limits, the provenance and the exact command that reproduces it.

The same question and seed give the same `result_sha256`. Nothing hashed depends on the clock, the machine or a
temporary directory.

## The plan

`vietquant ask "…" --plan` (output abridged: the steps are shortened here, the real plan lists every argument):

```json
{
  "question": "Does the 20/50 SMA crossover survive 25 bps of costs?",
  "lang": "en",
  "intent": "cost",
  "hypothesis": "SMA crossover 20/50 keeps a positive, significant Sharpe ratio after 25 bps per trade (and when costs are 50% higher).",
  "rejection_rule": "Reject if the deflated Sharpe probability of the best of the 2 configurations tried is below 0.95, or PBO exceeds 0.5, or the look-ahead audit fails. Inconclusive if the sample is shorter than the minimum track record length.",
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
    }
  ]
}
```

The plan is a strict schema (`ResearchPlan.from_dict`): unknown fields, tools outside the allow-list
(`backtest`, `audit_lookahead`, `factor_eval`, `markets` and the built-in `stat_*` analyses), file-reading
parameters, a dataset other than `"$data"` and out-of-range budgets are all errors that name the field.

## Intents

| Intent | Example questions | What runs | Rejection rule (stated before running) |
| --- | --- | --- | --- |
| `trend` | "Does the 20/50 SMA crossover work?", "Giao cắt EMA 12/26 có hiệu quả không?" | the strategy and two ±25% neighbours (3 trials), look-ahead audit | reject if the deflated Sharpe probability of the best of the 3 is below 0.95, or PBO exceeds 0.5, or the audit fails |
| `momentum` | "Does 12-1 momentum work?" | cross-sectional momentum, neighbours, audit | same |
| `reversal` | "Does short-term reversal work?" | z-score reversal, neighbours, audit | same |
| `cost` | "Does the 20/50 SMA crossover survive 25 bps of costs?" | the strategy at the stated cost and at +50%, audit | same |
| `compare`, `portfolio` | "Does risk parity beat equal weight?", "Does monthly rebalancing beat quarterly?" | both strategies, audit of the tested one | reject unless the paired block-bootstrap probability that the tested one is better on the metric is at least 0.95 |
| `volatility` | "Does volatility targeting reduce portfolio volatility?" | volatility-targeted portfolio against equal weight | same as `compare` |
| `seasonality` | "Is there a January effect?", "Ngày trong tuần có ảnh hưởng đến lợi suất không?" | mean return in the bucket against all other days; every bucket is a trial | reject unless the one-sided Welch p-value is below 0.05 (omnibus questions: two-sided, times the number of buckets) |
| `regime` | "Does momentum crash in high-volatility markets?" | returns on high- against low-volatility days | reject unless the one-sided Welch p-value is below 0.05 |
| `autocorr` | "Does volatility cluster?" | autocorrelation of returns, or of their size | reject unless the two-sided p-value is below 0.05 |
| `price_band` | "Does a HOSE limit-up close continue the next day?" | forward return after a close within 2% of the venue's band | reject unless the one-sided Welch p-value is below 0.05; fewer than 10 events is inconclusive |
| `factor` | "Does the 5-day reversal factor predict returns?", ``Does `Mean($close,5)/Mean($close,20)-1` predict returns?`` | rank IC of the factor and of its window variants | reject if the deflated probability of the best candidate is below 0.95 or its mean IC is not positive |
| `lookahead` | "Does the 20/50 SMA crossover look ahead?" | the look-ahead audit | reject if the audit finds any decision that depends on later data |
| `market_rules` | "What is the daily price band on HOSE?" | reads the dated rulebook of `vietquant.markets` | none (verdict `descriptive`) |
| `portfolio_risk`, `sizing` | "What is the risk of an equal-weight portfolio?", "What is the Kelly fraction…?" | VaR, CVaR and drawdown; Kelly fraction | none (verdict `descriptive`) |
| `advice` | "Nên mua mã nào?", "Should I buy VNM?" | nothing | refused |

`inconclusive` is reserved for the case where the data cannot decide: the trial budget stopped a step, a group has fewer
than 10 observations, or the sample is shorter than the minimum track record length and the deflated Sharpe bar is the only one missed (a sample that also fails the PBO bar is `not_supported`).

Questions that match no intent raise an error that lists the three closest recipe questions.

## A real run

```text
$ vietquant ask "Is there a January effect?" --card january.json
Is there a January effect?
==========================

Verdict: Not supported
Question: Is there a January effect?
Hypothesis: Mean daily return in January is higher than on all other days.
  → Reject unless the one-sided Welch p-value (returns inside the bucket versus all other days) is below 0.05. Fewer than 10 observations in the bucket is inconclusive.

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

result_sha256 c194f78d78701c81  card_sha256 c6251283d3f00cf2
hashes OK
Rerun command: vietquant ask 'Is there a January effect?' --lang en --seed 7 --days 1260
Statistics on historical or simulated data, not investment advice.
wrote january.json
```

Vietnamese gets Vietnamese: wording, number format (`0,141%`, `1.259`) and the disclaimer.

```text
$ vietquant ask "Hiệu ứng tháng 1 có tồn tại không?"
Hiệu ứng tháng 1 có tồn tại không?
==================================

Kết luận: Không được ủng hộ
Câu hỏi: Hiệu ứng tháng 1 có tồn tại không?
Giả thuyết: Lợi suất trung bình mỗi phiên trong tháng 1 cao hơn các phiên còn lại.
  → Bác bỏ trừ khi p-value một phía của kiểm định Welch (lợi suất trong nhóm so với phần còn lại) nhỏ hơn 0,05. Dưới 10 quan sát trong nhóm là chưa đủ bằng chứng.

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

result_sha256 dd445a2ff921735c  card_sha256 0827ae265b82e4aa
hashes OK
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

result_sha256 93559b4d3e39cb66  card_sha256 d65968676b0b7b75
hashes OK
Lệnh chạy lại: vietquant ask 'Nên mua mã nào hôm nay?' --lang vi --seed 7
Thống kê từ dữ liệu quá khứ hoặc mô phỏng, không phải khuyến nghị đầu tư.
```

## Your own data and the options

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

`--llm` asks an OpenAI-compatible `/chat/completions` endpoint (plain `urllib`, no SDK) for a small JSON proposal:
`intent`, `params` and `data`. Configure it with environment variables only:

```bash
export VIETQUANT_LLM_BASE_URL=https://api.openai.com/v1
export VIETQUANT_LLM_API_KEY=...        # sent as a bearer token; never logged or written
export VIETQUANT_LLM_MODEL=...
vietquant ask "Does a fast exponential average beat a slow one?" --llm
```

The model is not trusted. The proposal is validated strictly (known intent, known parameter names, types and ranges;
any extra key such as `steps` or `rejection_rule` is an error), then the hypothesis, the rejection rule and the steps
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
`--max-hypotheses` variations run in **one study with one budget**, so every trial of every hypothesis is counted in
every deflated Sharpe. The run stops when the budget cannot pay for the next hypothesis, or early (*evidence
insufficient*) when after `--min-trials` trials the best deflated Sharpe probability is still below `--dsr-threshold`.
It writes one card per hypothesis, `summary.{json,md,html}` (kind `study`) and `index.json`; the summary claim reports
the best result **with the total trial count and its deflated Sharpe**.

```text
$ vietquant research-auto "Does the 20/50 SMA crossover work?" --out auto
inconclusive   1/6: SMA crossover 20/50
not_supported  2/6: SMA crossover 10/25
not_supported  3/6: SMA crossover 30/75
not_supported  4/6: SMA crossover 15/38
not_supported  5/6: SMA crossover 25/62
not_supported  6/6: SMA crossover 40/100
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
SMA 20/50 crossover
===================

Verdict: Not supported
Question: Does the 20/50 SMA crossover work?
Hypothesis: The SMA crossover 20/50 strategy earns a positive Sharpe ratio that remains statistically significant after costs and after counting every configuration tried.
  → Reject if the deflated Sharpe probability of the best of the 3 configurations tried is below 0.95, or PBO exceeds 0.5, or the look-ahead audit fails. Inconclusive if the sample is shorter than the minimum track record length.

On seeded synthetic data (seed 7, 756 days), SMA crossover 20/50 had a Sharpe ratio of 0.72 and a maximum drawdown of −15.0%; after counting 3 trials, the deflated Sharpe probability of the best configuration is 86% and the probability of backtest overfitting (PBO) is 88%, above the 50% bar, so the hypothesis is not supported.

 * Sharpe ratio: 0.72  (2019-01-01 → 2021-01-25)
 * CAGR: 8.6%  (compound annual growth)
 * Maximum drawdown: −15.0%  (longest 380 bars)
 * Deflated Sharpe probability: 86%  (best of 3 trials; bar 95%)
   Probability of overfitting (PBO): 88%  (bar 50%)
   Probabilistic Sharpe (PSR): 89%
   Trades: 32
   Observations: 755

Trials counted: 3 · Deflated Sharpe probability: 0.86 · Probability of backtest overfitting: 0.88 · Look-ahead audit: pass

Limits:
  - The data is simulated from a random factor model: the result shows how the method behaves, not how any real market behaves.
  - Cost model: commission 10 bps; no slippage or market impact is modelled.
  - The sample has 755 observations, fewer than the minimum track record (1721).
  - Only the configurations in the plan are counted; earlier tries outside this tool are unknown.

result_sha256 71ca31929d39f479  card_sha256 6f7a34bc58508707
hashes OK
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
* p-values use a normal approximation; events of several symbols on one day are pooled and not independent.
* Synthetic bars are calendar days, so weekdays are labels, not exchange sessions. Synthetic prices are not clamped by a
  price band; a limit hit is a close-to-close move of at least 98% of the band.
* A valid hash proves that a card was not edited and that a rerun gives the same numbers, not that the method is right.

See also [research-cards.md](research-cards.md) and [recipes.md](recipes.md).
