# Evalbench: an evaluation benchmark for AI assistants

`vietquant evalbench` measures how well an AI assistant (a language model, an agent, a coding tool) knows the conventions that keep quantitative research honest and the rules of the Vietnamese market. It is a versioned set of questions whose answers VietQuant computes, a grader, bootstrap confidence intervals, a leaderboard and a Research Card per run.

It is not the performance benchmark: `vietquant bench` times the engine; `vietquant evalbench` scores answers.

## The task sets

There are two versions. `v2` is the default of every command; `v1` is the set the published results were run on and stays available with `--set v1`, unchanged, so those results can be reproduced and are never compared with `v2` runs.

| | `v2` (default) | `v1` (published) |
|---|---|---|
| Quant problems | two per generator from the **held-out input partition**, which no training recipe draws | two seeds per generator from a held-out **seed** range; 4 of the 136 quant items (both `min_backtest_length` problems) repeat a problem of the published fine-tuning recipe |
| Scorer policy | `answer/2` | `answer/1` |
| Family metadata | every item states its training-bank families | none |
| Task-set hash | the same on every supported Python version | Python 3.12 and later compute another hash than the published one (the key of one trap problem differs in the 15th significant digit) |

`v1` has 316 items: 158 problems, each in Vietnamese and English. `v2` has the same shape and the same methods, traps and Vietnamese-rule items; only the quant problems are redrawn, and the right option of the `lookahead_audit_method` question is reworded (the audit reruns the strategy at selected decision times, so a sample cannot rule out leakage at other times), and the three HNX rule questions name the day they are asked, the last HNX share session (23 Dec 2026), after which HNX shares trade on HOSE. The quant prompts of `v2` state the conventions of their keys (CVaR as the mean of the worst losses, the Kelly and minimum-backtest-length formulas, the Sharpe, Sortino and Calmar conventions). `v1` keeps its published wording.

| Category | Items | What it asks | Where the key comes from |
|---|---:|---|---|
| `quant` | 136 | returns, risk, VaR, Kelly and sizing, portfolio weights, Black-Scholes, deflated Sharpe, fees, execution | 34 generators of [`vietquant.training.tasks`](training-data.md), two problems each (see above); the generator's own function is the oracle |
| `methods` | 54 | look-ahead, survivorship, multiple testing, costs, overfitting, Vietnamese settlement and bands | multiple choice written for the bench, each key tied to documented VietQuant behaviour (`source` names the function or document); three items rank four search results by [`deflated_sharpe_ratio`](research-methods.md) |
| `traps` | 60 | the 15 [Trap Bench](trapbench.md) worlds, two questions each | the world's reference calculation (not an independent certification) |
| `vn_rules` | 66 | tick sizes, bands, settlement dates under the rule in force that day, sessions, trading days, round-trip cost, VN30F margin, valid prices | computed from [`vietquant.markets`](markets.md) |

**Quant exercises** come from a fixed list of generators (no Vietnamese-rule or concept generators, which the other categories cover with their own items). In `v2` they are the first two problems of each generator's held-out input partition found from seed `4,000,000,000,000` on ([task identity](training-data.md#task-identity-and-held-out-problems)): training generation never draws those problems, whatever the recipe seed. In `v1` they are the problems of seeds `4,000,000,000,000` and `4,000,000,000,001`; a recipe never reaches those seeds, but a generator with a small input space poses the same problem on other seeds, so `v1` quant items can repeat training problems (`vietquant training overlap` counts them).

**Families.** A `v2` item records `meta.family` (its generator, or `category:topic` for a hand-written item), `meta.bank_families` (the training-bank generators that pose the same kind of problem; declared by hand for hand-written items, empty when none does) and, for bank problems, `meta.input_digest`. Every quant item is of a bank family, and so are 46 of 54 methods items, 24 of 60 trap items and 54 of 66 Vietnamese-rule items. The current training generator excludes these held-out bank inputs, not whole families. This says nothing about exposure through other datasets or pretraining.

**Trap items** use each trap's default seed plus 10,000, so they differ from the published trap directories. Each trap gives a *diagnosis* (the setup and the inflated figure a naive backtest reports, with four pitfalls to choose from; distractors come from other trap families, so none is also right) and an *oracle item*: the realistic number graded with the trap's own tolerance, the direction of the correction against the reported figure, or the categorical verdict (`lockbox` refuses the second open, the deflated verdict for 200 agent trials is `not_significant`, the causality test flags only the centred window).

**Vietnamese rules** are computed with the dated rulebook and the holiday calendar: a settlement question gives a trade date and expects the first day the shares can be sold under the rule in force that day (shares bought on HOSE on 20 Dec 2024 are sellable from 2024-12-24).

Every item holds an id, a category, a language, the prompt, the system text, an `Answer` of [`vietquant.training.records`](training-data.md) (`number`, `choice` or `date`), a `group` shared by its two languages, the `source` of the key and metadata. Ids are content hashes, so equal inputs give equal ids. `TaskSet.sha256` covers every prompt and key; `v2` hashes numbers at 12 significant digits, so a rounding difference between Python versions leaves its hash unchanged.

```bash
vietquant evalbench info
```

```text
evalbench v2  sha256 f9f25f95fbca9b76cbbc484601c9d157cb8e1e2599648a917534d92553265eb1  scorer answer/2
316 items: quant 136, methods 54, traps 60, vn_rules 66
languages: vi 158, en 158
quant: 34 generators, inputs from the held-out partition inputs-v1 (no training recipe draws them)
in a training-bank family: quant 136/136, methods 46/54, traps 24/60, vn_rules 54/66
```

`vietquant evalbench info --set v1` reports `sha256 baa9f018b8edd807e0f41fe821dfa9b8e998f3626c9135cfca2cbf1a252b5e00  scorer answer/1` on Python 3.11 (`--json` prints the same facts as JSON), the hash of the published results; Python 3.12 to 3.14 compute `95ec19399046086d2f729ef3966df34805c93187db9dac6bf543a3aa8ef7c7ac` for the same items, so rerun `v1` on 3.11 to compare with them.

The keys follow the installed VietQuant: market rules in particular are read from the registry. A release that changes a rule changes the hash and starts a new comparison group. **Compare results only when their task-set hash and scorer policy match.** The hashes above are the ones of the checkout the page was written on.

## Export

```bash
vietquant evalbench export --out evalbench-v2.jsonl                       # with keys
vietquant evalbench export --out prompts.jsonl --prompts-only             # what you give an assistant
vietquant evalbench export --out vi-traps.jsonl --lang vi --category traps --limit 20
```

One JSON object per line. `--prompts-only` leaves out `answer`, `source` and `meta`. Filters (`--lang`, `--category`, `--limit`) apply to every command below; a result records which items it answered, and the leaderboard refuses to rank runs of different subsets.

## Answers and grading

Each version grades with a fixed scorer policy of [`vietquant.training.verify`](training-data.md#grading), recorded in every result:

- **`answer/2`** (`v2`): reasoning is removed first (`<think>` blocks, and an unclosed `<think>` with everything after it); the answer is the last line starting `Final answer:` or `Đáp án:` (also as a Markdown heading, with the answer on the next line), else an `<answer>` tag, else `\boxed{}`, else a trailing JSON object, without Markdown, LaTeX markup or a final full stop around it. A bare line is not an answer. Numbers may carry an exponent (`1.2e-5`), and a number with one separator followed by exactly three digits counts when either reading matches the key (`1.834` for 1.834, `1,234` for 1234), except an amount in đồng (`10.000 đồng`), which keeps the thousands reading only. A count (days, lots, paths, periods) wants the whole number: `2.5` is wrong for 2. An answer that names two values that disagree (`0.1235 or maybe 0.2`, `A, B, C, D`, two dates) or negates its option (`not B`) scores 0, and a JSON answer scores the matching keys over the keys of the key and the answer together, so an extra key lowers the score.
- **`answer/1`** (`v1`, as published): the last final-answer line (or `<answer>` tag, or trailing JSON object) anywhere in the response, reasoning included; the first number or letter in it; a JSON answer is scored over the key's keys only.

Under both, numbers are read in either language's separators with `%`, `tỷ`/`bn` and `triệu`/`m`; a key that is a fraction takes `12.35%` for `0.1235` and refuses `12.35`; dates in ISO, day-first or `5 Jan 2027`; choices by letter. Scores are in [0, 1]. The grader does not read the working. The system text of every item asks for the final line, so a model that follows the prompt is graded on its answer. `answer/2` is also the policy of `vietquant training score`, the training rewards and the `vietquant-evalbench-v2` benchmark of `vietquant evals`, so one response gets one grade on all of them.

## Runners

```bash
# 1. Any assistant: score a JSONL of {"id", "response"} rows
vietquant evalbench score responses.jsonl --model my-assistant --out result.json

# 2. An OpenAI-compatible endpoint
export VIETQUANT_LLM_BASE_URL=http://localhost:8000/v1
export VIETQUANT_LLM_API_KEY=...            # may be empty for a local server
vietquant evalbench run openai --model my-model --concurrency 4 --cache cache.jsonl --out result.json --card card.html

# 3. Baselines
vietquant evalbench run oracle --out oracle.json
vietquant evalbench run blank --out blank.json
vietquant evalbench run first-option --out first-option.json
```

**`score`** (the `answers` runner) reads one `{"id", "response"}` per line. Ids must be in the selected items (otherwise the error lists them; `--ignore-unknown` skips them), the same id twice with different text is an error, and an item without a row scores 0 and is counted as `missing`. Mark a reply that stopped at the token limit with `"finish_reason": "length"`. Give the assistant the file from `export --prompts-only`.

**`run openai`** sends `/chat/completions` requests with the standard library (`urllib`), the item's system and user text, `--temperature` (default 0) and `--max-tokens` (default 1024). The endpoint comes from `--base-url` or `VIETQUANT_LLM_BASE_URL` (up to, not including, `/chat/completions`) and the key from `VIETQUANT_LLM_API_KEY`; the key goes into the `Authorization` header only and appears in no error, cache row, result or card. The endpoint is not recorded either.

- `--label NAME` is the name recorded in the result and on the leaderboard; the request still sends `--model`. Use it when the server's model name says nothing (a local `mlx_lm server` answers to `default_model`).
- `--concurrency N` (1 to 64) bounds parallel requests.
- `--cache FILE` appends one JSON row per answer as it arrives. Rows are keyed by a hash of the model, sampling settings and the item's prompt, so changing the model, temperature or max tokens never reuses an old answer. A row also marks the server it came from, without its address, and counts for that server only: two servers that answer to one model name can share a file, and after a change of address the run asks again. A rerun asks only for the items that are not cached; a row cut short by a crash is asked again.
- A request that fails (HTTP 429 or 5xx, timeout, network) is retried `--retries` times (default 2) with doubling back-off. An item that still fails is listed under `errors`, scores 0, is not cached and makes the command exit 1 after it writes the result; rerun with the same cache to retry only those items.
- A prompt that the server refuses (HTTP 400, 413 or 422), for example because it is longer than the model's context, is an item error without retries. The message quotes the server's reason.
- A refused key, address or model (HTTP 401, 403, 404, 405) stops the run at once with the cache kept. So does a server that refuses the five shortest prompts (all of them, when there are fewer), which a run without cached answers sends first.
- A reply that is not a chat completion is an item error without retries.
- A reply that stopped at `--max-tokens` (`finish_reason` is `length`) is graded without its last word, which may be half a number; one whose reasoning took every token is empty and scores 0. The command prints how many there were, and the result records them as `cut_off`: raise the limit before you read the score.

**Baselines.** `oracle` answers with the key and must score 1.0 (a test enforces it on every item of both versions); `blank` gives no answer and scores 0; `first-option` answers `A` on multiple-choice items and nothing elsewhere. `first-option` scores about 9.5% on `v1` and on `v2`: 22% to 26% of the choice items of each category, none on computed answers. A model below the baselines is worse than guessing a letter.

Every run records the task set it used, and the command written into its card names it (`--set v2`). Results published before `v2` existed ran `v1`, whose card commands carry no `--set`: add `--set v1` to rerun them.

## Scores and intervals

Every command prints the overall score, the score by category and by language, and writes (with `--out`) a result file `vietquant.evalbench.result/1`:

```text
baseline-first-option (first-option): 9.5% (95% CI 5.1% to 13.9%) on 316 items, evalbench v2, scorer answer/2
  quant     0.0%  n=136
  methods   25.9%  n=54
  traps     20.0%  n=60
  vn_rules  6.1%  n=66
  vi        9.5%  n=158
  en        9.5%  n=158
```

The result file holds the task-set hash and subset hash, the **scorer policy** (`scorer_policy`; a result without it predates the field and was graded by `answer/1`), for `v2` the **family overlap** of the answered items (`task_set.family_overlap`: items and items of a training-bank family, per category), the model, the runner and its settings, the **run date** (today in UTC unless you pass `--date YYYY-MM-DD`; it is recorded, never hashed), the **run config hash**, the scores with `mean`, `ci_low`, `ci_high` and `n` for overall, each category, each language and each category and language, `answered`, `missing`, the failed ids, token usage and the score of every item. `--details FILE` writes the grader's verdict (what it read and why) per item. `--training-relation bank` (or `none`) records whether the evaluated model was trained or tuned on VietQuant's training bank as `training_relation`; it is what you state, not something the run can check, and a result without it says nothing either way.

Intervals are 95% percentile bootstrap intervals with 2,000 resamples and a fixed seed. They resample **whole problems**: the Vietnamese and English versions of a problem share inputs, so they are one observation, not two. This makes the intervals wider than an item-level bootstrap, which would claim a precision the design does not have. The config hash covers the task set, the answered items, the model name, the runner and the sampling settings, not the date.

Overlapping intervals mean the order of two runs is not established. With 158 problems the interval on an overall score near 50% is about ±8 points.

## Leaderboard

```bash
vietquant evalbench leaderboard oracle.json first-option.json blank.json \
    --json board.json --markdown board.md --html board.html
vietquant evalbench leaderboard oracle.json first-option.json blank.json --lang vi --html bang-xep-hang.html
```

The board merges result files. Rows are runs, ranked by overall score (equal scores share a rank), with the model, overall score, 95% interval, the four categories, both languages, the number of items, the recorded run date and the first twelve characters of the config hash. Runs with missing or failed items are flagged. Results for different task-set hashes, subsets or scorer policies are refused (`--allow-mixed` merges them anyway), so a `v1` board and a `v2` board never mix; the provenance line names the policy. The output holds no wall-clock value, so equal inputs give byte-identical files.

With `--html`, `--base-url URL` (the directory that holds the English `index.html`; the Vietnamese page is `vi.html` beside it) adds canonical, `hreflang` and Open Graph links, `--docs-url URL` sets the docs link, and `--registry-url URL` links each page to a research registry.

```text
| Rank | Model | Overall | 95% CI | Quant exercises | Research methods | Backtest traps | VN market rules | Vietnamese | English | Items | Run date | Config |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | baseline-oracle | 100.0% | 100.0% – 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 316 | 2026-12-22 | `5e738ad2779a` |
| 2 | baseline-first-option | 9.5% | 5.1% – 13.9% | 0.0% | 25.9% | 20.0% | 6.1% | 9.5% | 9.5% | 316 | 2026-12-22 | `896653648e1f` |
| 3 | baseline-blank | 0.0% | 0.0% – 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 316 | 2026-12-22 | `b21e40dcef49` |
```

The HTML page is self-contained and follows [the design contract](design.md): the shared tokens in light and dark, a run statement, a mono provenance line, right-aligned tabular numbers, sortable headers with a visible direction (the only script), the interval drawn as a bar with the mean marked, and a horizontally scrolling table with a sticky model column on narrow screens. It was checked at 1440 and 390 px in both themes. Vietnamese (`--lang vi`) and English are supported.

## Published results

The project publishes its own runs in `public/evalbench/` and as the leaderboard page of the website (`tools/build_site.sh`). They are `v1` runs graded under `answer/1` and stay as published; their board is a `v1` board. On 2026-12-04 two
models were run through a local OpenAI-compatible server (`mlx_lm server` on Apple silicon; greedy decoding,
`--max-tokens 512`, the server's default model named with `--label`):

```bash
vietquant evalbench run openai --model default_model --label "Qwen2.5-0.5B-Instruct" \
    --base-url http://127.0.0.1:8801/v1 --concurrency 1 --max-tokens 512 --out base.json
```

| Rank | Model | Overall | 95% CI | Quant exercises | Research methods | Backtest traps | VN market rules |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Qwen2.5-0.5B-Instruct + VietQuant LoRA (trained on the bank) | 22.8% | 17.4% – 28.8% | 5.9% | 57.4% | 33.3% | 19.7% |
| 2 | baseline-first-option | 9.5% | 5.1% – 13.9% | 0.0% | 25.9% | 20.0% | 6.1% |
| 3 | Qwen2.5-0.5B-Instruct | 0.9% | 0.0% – 2.2% | 0.0% | 0.0% | 5.0% | 0.0% |

Read it with three facts in mind:

- **The tuned model is not independent of the benchmark.** The LoRA adapter ([fine-tuning](finetune.md)) was trained
  on VietQuant's training exercise bank. The quant category uses the same generators with other seeds, 4 of its 136
  items pose the very problem of a training row (all four scored 0 for both models, so the scores are not inflated by
  them), and the other categories share topics with the bank. The gain shows the tuning worked on VietQuant's own
  material; it does not show general skill. `v2` removes the repeated problems and states the shared families.
- **Most of the base model's zero is format.** Only 101 of its 316 answers end with the required final-answer line
  (all 316 of the tuned model's do); an answer without that line scores 0, as the task instructions say.
- **Quant exercises need arithmetic.** Both 0.5B models stay near zero there: the tuned model writes the right steps
  with wrong numbers.

The two run cards are in the public registry (`public/registry`).

## Research Card

`--card FILE` (`.json`, `.md` or `.html`; `--card-lang vi` for Vietnamese) writes a Research Card of kind `bench` for the run, sealed with both hashes. The claim states the score, its interval and the strongest and weakest categories; the verdict is `descriptive` (no hypothesis is tested); the evidence has `n_obs`, the task-set hash, `missing` and a finding for missing or failed items; the provenance has the task-set fingerprint, the config hash, the seed of the bootstrap and the command that reruns the evaluation; the cost counts the language-model calls and tokens. A `v2` card also has the scorer policy and the number of items of a training-bank family in its evidence, and a limit that states both. A result with a `training_relation` adds it to the card's evidence and limits, and the leaderboard writes it beside the model name ("trained on the bank" or "not trained on the bank"). The run date is not in the card, so equal results seal to equal hashes. See [Research Cards](research-cards.md).

## Python

```python
from vietquant.evalbench import leaderboard, runners, score, tasks

full = tasks.build("v2")
selection = full.select(lang="en", category="traps")
out = runners.run_baseline("oracle", selection.items)
graded = score.grade(selection.items, out.responses, policy=full.policy)
result = score.make_result(
    selection, graded, model="oracle", runner="oracle", run=out.run,
    run_date="2026-12-03", full=full,
)
board = leaderboard.build_board([result])
```

## Limits

- The items are synthetic and templated (two phrasings per generator per language; one wording per curated item). A high score shows command of these conventions, not trading skill or profitability, and nothing here is investment advice.
- `v1` has 158 problems. Per-category scores rest on 27 to 68 problems and their intervals are wide; do not rank models whose intervals overlap.
- Multiple-choice keys of the `methods` category are written by hand and follow VietQuant's documented behaviour; a different but defensible convention would score as wrong.
- The OpenAI runner follows the public request and response format. It is tested with a fake transport and was run against a local `mlx_lm` server, not against a hosted API. Sampling at temperature 0 is still not repeatable bit for bit on most hosted models, so the config hash identifies settings, not output.
- Items may leak into training data once published. The task set is versioned for that reason; compare only within a version and a scorer policy.
- `v2` keeps VietQuant's own training recipes off its problems, not other people's data: a model trained on a dump of `v2` items, or on paraphrases of them, is contaminated in a way no structural check here sees. Families of hand-written items are declared by hand.
- `vietquant card reproduce` reruns only an allow-list of commands (`ask`, `recipes run`, `lab backtest`, ...); an evalbench card records the command that reruns it, which you run yourself.
- The grader reads the final line, not the reasoning. Under `answer/1` a number with one separator and exactly three digits after it (`1,234`, `1.834`) is read as a thousands separator, so a right three-decimal answer scores 0 there; `answer/2` accepts either reading that matches the key.
