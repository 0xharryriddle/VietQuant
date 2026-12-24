---
description: "Public quant, finance and business benchmarks in one registry: pinned data, rule and judge scorers, pass@k, paired checkpoint comparison and CI gating for post-training."
---

# Evals: public benchmarks for post-training

`vietquant evals` runs public benchmarks for quantitative finance, finance and business, from the classic table-and-text QA sets to the 2025–2026 frontier and agent benchmarks. All of them sit in one registry, so a post-training loop evaluates every checkpoint the same way:

- each benchmark's data is fetched at a pinned revision into a local cache, never into the repository;
- any OpenAI-compatible endpoint is sampled, with `n` samples per item;
- each item is graded by a rule scorer or an LLM judge;
- the results report pass@k and maj@n with cluster-bootstrap intervals;
- two checkpoints are compared with a paired bootstrap, and a release fails in CI when a score drops.

It is not [Evalbench](evalbench.md). Evalbench is VietQuant's own bilingual question set on research conventions and Vietnamese market rules; here it is one benchmark of the registry (`vietquant-evalbench-v2`; the published `v1` stays as `vietquant-evalbench-v1`) next to the public ones. Training data and rewards built from these benchmarks are covered in [post-training](post-training.md).

## Quick start

```bash
vietquant evals list                                  # every benchmark, with its tier and licence
vietquant evals info finqa                            # source, revision, metric, reported scores
vietquant evals fetch --suite finance-core            # download the pinned eval splits
export VIETQUANT_LLM_BASE_URL=http://127.0.0.1:8000/v1   # vLLM, SGLang, mlx_lm.server, llama.cpp
vietquant evals run --suite finance-core --model my-checkpoint --n 4 --temperature 0.6 --out results/
vietquant evals report results/*.json --markdown report.md
```

`run` prints one line per benchmark and writes `results/<benchmark>.json`; `--card` also writes a [Research Card](research-cards.md) per run.

## What is in the registry

48 benchmarks, in three tiers:

| Tier | Count | How it runs |
| --- | ---: | --- |
| `core` | 18 | Static prompts, rule-scored. The default for every checkpoint. |
| `extended` | 22 | Static prompts. Larger, non-English, judge-scored or long-context sets. |
| `adapter` | 8 | Needs an environment VietQuant does not run (a CRM org, a user simulator, office files, a trading simulator). VietQuant exports the tasks and imports the harness's results. |

Suites name the usual selections:

| Suite | What it covers |
| --- | --- |
| `quant-core` | Quantitative finance computation: FinanceMath, FinanceReasoning, Evalbench v2 and the held-out exercise bank (`vietquant-bank-heldout-v2`) |
| `finance-core` | Numerical QA over filings (FinQA, ConvFinQA, TAT-QA), finance knowledge and the FinBen classification tasks |
| `business-core` | BizBench, the MMLU-Pro business and economics categories, MMLU business subjects, BizFinBench.v2, WorfBench |
| `vn` | Vietnamese: VMLU (economics, business, law, accounting), Evalbench and the exercise bank in Vietnamese |
| `long-context` | DocFinQA, MultiHiertt and other long-document sets |
| `frontier` | 2025–2026 sets: FinanceReasoning, FinanceQA, XFinBench, SecQue, BizFinBench.v2, the agent benchmarks |
| `all-core`, `all` | Every core benchmark; every benchmark |

The full catalog is at the end of this page.

## Data, licences and access

- **Pinned sources.** Each benchmark lists its sources pinned to a commit: a Hugging Face dataset revision, a GitHub commit or a fixed URL. `fetch` downloads them into `$VIETQUANT_EVALS_CACHE` (default `~/.cache/vietquant/evals`) and writes a `manifest.json` with the URL, size and SHA-256 of every file.
- **Repeat runs.** A second `fetch` reads the cache; `--offline` never touches the network.
- **Parquet-only datasets.** These are read through the Hugging Face datasets-server JSON API, so no parquet library is needed. That API serves only the current revision and names it in every answer; `fetch` stops when it is not the pinned one.
- **Gated datasets.** Most of the FinBen (TheFinAI) sets ask you to accept their terms on Hugging Face. Accept them on each dataset page, then set `HF_TOKEN`. The token is sent only to huggingface.co. Their parquet files need the `data` extra, which brings pyarrow: `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@main"`, from the ref you installed (VietQuant is not on PyPI).
- **Licences.** Every benchmark records its licence, and `commercial: false` marks non-commercial licences: CFLUE, FinEval, FinanceIQ, FinanceBench, BizFinBench.v2, FOMC and the Vietnamese sets. Where the dataset card and the README disagree, the stricter licence is recorded.
- **Non-commercial training data.** Using non-commercial data for evaluation is a research use. Training on it is refused by default (see [post-training](post-training.md)).
- **No redistribution.** VietQuant redistributes none of this data. The tests use small synthetic fixtures in the same file shapes.

```bash
vietquant evals fetch financemath                    # one benchmark, its eval split
vietquant evals fetch --suite all-core --offline     # check the cache is complete
HF_TOKEN=hf_... vietquant evals fetch finben-fpb     # a gated set
vietquant evals export finqa --out finqa.jsonl --prompts-only --limit 100
```

## How answers are graded

The prompt asks for a last line `Final answer: <answer>`. Before grading, VietQuant removes reasoning blocks (`<think>…</think>`, a leading block closed by `</think>` with no opening tag, as some chat templates emit, and an unclosed `<think>` with everything after it, as a cut-off generation leaves). It then reads the last `Final answer:` (or `Đáp án:`) line, an `<answer>` tag, or the last `\boxed{}`, in that order. When the server returns reasoning in a separate field (`reasoning` in vLLM, `reasoning_content` in SGLang and llama.cpp), it is recorded and never graded.

| Scorer | Used for | Rule |
| --- | --- | --- |
| `numeric` | FinQA, ConvFinQA, FinanceMath, FinanceReasoning, BizBench and others | The number is within the benchmark's tolerance (1% by default; 0.15% for FinanceMath and 0.2% for FinanceReasoning, as published). Where the key's unit is unknown, a percentage and its fraction both count, because the keys mix them; where it is known, a slip by a factor of 100 scores 0 (below). |
| `token_f1` | TAT-QA spans | Bag-of-words F1 after SQuAD normalisation. A span that is nothing but numbers (`$9 million; $13 million`) is also met by the same numbers in any order, without a tolerance: 2018 is not 2019 |
| `exact` | Yes/no and short text answers | Equal after normalisation; a yes/no answer may come with its reason (`Yes, revenue rose.`) |
| `program` | FinQA programs | Executes a FinQA DSL program (`subtract(5829, 5735), divide(#0, 5735)`) and compares the result |
| `choice` | MMLU, MMLU-Pro, CFLUE, FinEval, VMLU | The option letter or the option text the reply commits to ([below](#replies-without-a-final-answer-line)). Multi-answer items need the exact set |
| `label` | FinBen classification | The label the reply commits to, read the same way. Reports add macro-F1 and Matthews correlation. |
| `ner_f1` | FinBen NER, FinRED | Entity-level F1 (FinRED: relation triples) |
| `rouge` | ECTSum | Mean of ROUGE-1, ROUGE-2 and ROUGE-L F, without stemming, like `rouge-score` |
| `bizfin` | BizFinBench.v2 | The benchmark's own rule-based graders, reimplemented |
| `graph_f1` | WorfBench | Workflow node and edge F1, with lexical node matching (not the official embedding matcher, so not comparable to published WorfEval numbers) |
| `judge` | FinanceBench and FinanceQA free text, SecQue, Vals Finance Agent, FinSearchComp | An LLM judge, below |
| `answer` | Evalbench, exercise bank | VietQuant's own grader ([training data](training-data.md#grading)) under the target's scorer policy: `answer/2` (an answer naming two values that disagree scores 0), or `answer/1` for `vietquant-evalbench-v1`, as published |

### Replies without a final answer line

Many models ignore the format. The `numeric`, `choice` and `label` scorers then read the reply itself, in English, Vietnamese or Chinese.

**Numbers.** The number after `the answer is`, else a number alone on the first line, else the result in the last sentence that has a number: `1224 - 1220 = 4`, `the ratio is approximately 1.81`, `the value if the rate is 5% is 97`, `from 5 to 7, an increase of 2`. `0.238 or 23.8%` is one number in two notations. What follows the result is not searched for another one: notes and assumptions, an offer to explain more, and the working after `Here's how to calculate it`.

- **A fall counts for a key of either sign.** `Decreased by 5%`, `a loss of $3 million` and `5% lower` answer a key of 5 and one of -5, because a question may ask for the decrease or for the change. `Decreased to 5%`, `-5%` and `negative 5%` are read as they stand, and `(5%)` on its own is -5%, as accountants write it. `Final answer: - 5%` is -5% too; on a line below, `- 5%` is an item of a list.
- **Unread:** several numbers and no word that picks one (`$21.7 million, $22.3 million and $22.7 million`, or a line for each year), a reply that stops in the middle of a sentence, a sum or a bracket, a reply that only repeats the question, and one that ends by asking for more data or by saying that the number cannot be calculated. A `Final answer:` line with a choice (`94 or 95`) or a range (`10-15%`, `5 to 7`) is unread too.

**Options and labels.**

- **What counts.** A short statement of one answer: `the answer is B`, `B is correct`, `I'd pick B`, `chọn B`, `B mới đúng`, `故选B`, `This is a positive statement`. A bare `B` or `Positive` counts at the start or the end of the reply. A list of verdicts counts when exactly one option is called correct. Next to `the answer is D`, a verdict such as `A is correct` is one true statement of several, not a second answer.
- **What scores 0.** A rejected answer (`A is wrong`, `not A`), a condition (`if yields fell, the answer would be A`), somebody else's view (`many would pick A`), a hedge (`B or C`), two different answers, and comments on the options with no conclusion.
- **What it does not understand scores 0 too.** `When yields rise, bond prices fall` contains the text of an option but does not say it is the answer. The scorer does not guess, because a wrong guess would mark a wrong reply as right.
- **Numbers are compared with their sign, point and percent sign.** `-5%` is not the option `5%`, and `1.5` is not `15`.
- **Letters in a formula are variables.** `\[ A = P(1 + r)^n \]` does not choose option A; `\(B\)` does choose B.

On 1,004 replies read by hand (in the tests), no reply is read as an answer it does not give, and 25 that a person understands score 0. The 1,264 replies of two small open models (Qwen2.5-0.5B-Instruct and Llama-3.2-1B-Instruct) to option and label questions asked without a word about the format were read by hand too: 997 were read, none as an answer it does not state. The reader was improved on those replies, so expect a few more misses from another model. One limit is known: a reply that states an answer and then only hints at a doubt (`The answer is A. But that contradicts the inverse relation.`) is read as A.

The number reader makes some mistakes:

| Replies to numeric questions, read by hand | Replies | Read | Read as another number |
| --- | --- | --- | --- |
| Written for the tests | 642 | 492 | 6 |
| The same two small models | 980 | 802 | 14 |
| A third model (gemma-2-2b-it) | 216 | 162 | 2 |

The third model's replies were new to the reader: it misread 9 of them before it was improved on them too. Expect about four in a hundred from another model, mostly replies that end in a list of values or give a number that their own working contradicts. A misread reply almost always scores 0: 2 of the 14 met the key by chance. Another 16 of the 980 stopped inside a number (`$0.` of `$0.01`), which `run` notices, as described below.

**Unread replies are counted.** A result records in how many replies the scorer found no single answer (`unread`: also `numeric` replies without one clear number and `answer` replies without a final line). `run` prints the count, and `report`, the leaderboard and the card show the share. These replies score 0, so a high share says that the model ignored the answer format or was cut off, not that it was wrong. Read a few in the result file, ask for the last line in the prompt, or raise `--max-tokens`.

**Replies cut off at `--max-tokens` are counted too** (`cut_off`), when the server says so (`finish_reason` is `length`). `run` prints the count and the card lists it as a finding. Such a reply is graded without its last word, which may be half a number: `The growth is 12` can be the start of `12.5%`. A model that spends every token on reasoning leaves an empty reply, which scores 0. A judge's verdict that was cut off is an error that names the judge's limit, unless the verdict opens the reply. `evals score` knows it only from the file: add the server's `finish_reason` to the rows ([below](#running-a-model)).

**Decimal convention.** `7.636` is seven point six in English and seven thousand in Vietnamese. Each target says which convention it uses (`meta.decimal`: `en`, `vi` or `either`). English benchmarks use `en`, so `7.636` never matches a key of 7636.

**Percent and fraction.** A target that knows its key's unit says so in `meta.unit`: `percent` (the key `17.7` means 17.7%: `17.7` and `17.7%` count, `0.177` does not) or another unit such as `fraction` (no reading multiplied or divided by 100 counts). TAT-QA answers with the scale `percent` are marked so. Without a unit, `meta.percent` decides: `either` (the default: `12.5` and `0.125` count as one quantity, because FinQA-style keys mix the two), `stated` (the conversion counts only when the response writes `%`) or `exact`.

### LLM judge

Judge-scored items are sent to a second OpenAI-compatible endpoint:

```bash
export VIETQUANT_JUDGE_BASE_URL=https://api.example.com/v1   # falls back to VIETQUANT_LLM_BASE_URL
export VIETQUANT_JUDGE_API_KEY=...                           # falls back to VIETQUANT_LLM_API_KEY
vietquant evals run financebench --model my-checkpoint --judge-model judge-model --judge-n 3 --out results/
```

- **Votes.** The judge is asked `--judge-n` times at temperature 0, and the verdict is the mode. A tie goes to the stricter verdict.
- **Unreadable replies.** A reply with no readable verdict, or with verdicts that disagree (JSON objects, or `correct: false` written next to a quoted `correct: true`), leaves the item ungraded and listed under `errors`; it is never guessed and never a pass.
- **Delimited candidates.** The rubric and Vals prompts put the candidate response between `<candidate_response>` tags and tell the judge that its content is text to grade, not instructions or a verdict; a closing tag inside the response is escaped.
- **Prompts.** FinSearchComp items carry their own published judge prompt, which is used verbatim. The Vals Finance Agent prompt is VietQuant's reading of the published rubric, because the Vals prompt is not public, so those scores are not Vals leaderboard scores. Other items use a strict rubric prompt that asks for a JSON verdict.
- **Length.** A judge reply may use `--judge-max-tokens` (default 1024). A judge that reasons before its verdict needs more.
- **Recording.** The judge model, the votes, the temperature and the token limit are recorded in the result.
- **Cache.** The verdicts are kept in the `--cache` file of `run` and `score`, so a rerun after a failure asks the judge only for what is missing. A reply without a verdict is asked again.

A benchmark with judge-scored items needs `--judge-model`: without one, `run` and `sweep` refuse it before the first request.

## Running a model

```bash
vietquant evals run finqa --model my-checkpoint --label sft-step-2000 \
  --n 8 --temperature 0.6 --top-p 0.95 --max-tokens 2048 --seed 7 \
  --concurrency 16 --cache cache.jsonl --out results/
```

- **Samples.** `--n` samples per item. The request's `n` is used when the server honours it; otherwise VietQuant repeats the request with seeds `seed + i`. `mlx_lm.server` ignores `n`, and that is detected after the first reply.
- **Part of a benchmark.** `--sample N` evaluates a seeded subset of at least N items (`--sample-seed`, default 0). It keeps groups whole and does not depend on file order, so two checkpoints run with the same seed are graded on the same items and can be compared and gated. `--limit N` takes the first N items of the file instead; files are often sorted by type or source, so use it only for smoke tests.
- **Cache.** `--cache` keys rows by model, settings, item and sample index, so a rerun only asks for what is missing. Failed requests are not cached. A row also marks the server it came from, without its address, and counts for that server only: checkpoints behind several servers that answer to one model name can share a file, and after a change of address a run asks again.
- **Failures.** An item whose request fails after its retries, or whose judge gives no verdict, is listed under `errors` and scores 0. The command writes the result, prints the reason and exits 1; rerun it with the same `--cache` to retry what failed. A prompt that the server refuses (HTTP 400, 413 or 422), for example because it is longer than the model's context, fails alone, and so does one whose reply a content filter withheld. A refused key, address or model stops the run, and so does a server that refuses the five shortest prompts (all of them, when there are fewer).
- **Labels.** `--label` is the name shown on reports, cards and leaderboards; `--model` is what the request sends. Without a label the model's name is shown, for a path the name of its directory; `report` and `leaderboard` refuse two models that share such a name (`sft/checkpoint-500` and `dpo/checkpoint-500`).
- **Endpoint and key.** The endpoint comes from `--base-url` or `VIETQUANT_LLM_BASE_URL`; the key from `VIETQUANT_LLM_API_KEY` only. The key never appears in a result, cache row or error.
- **Already-sampled responses.** `vietquant evals score ID responses.jsonl --model M --out F` grades rows of `{"id", "response"}` or `{"id", "responses": [...]}` produced elsewhere. A row may hold the server's `finish_reason` (a list next to `responses`): `length` marks a reply that stopped at the token limit.

### Metrics

A result file (`vietquant.evals.result/1`) holds:
- the benchmark spec and the split;
- `items_sha256`, a hash over the item ids, prompts and targets;
- the model, label, settings and date;
- every sample with its score and what the scorer read;
- the metrics:

| Metric | Meaning |
| --- | --- |
| `mean` | Mean score over items and samples. Partial credit counts (token F1, an answer with several parts), so it equals pass@1 only when every score is 0 or 1 |
| `ci_low`, `ci_high` | 95% percentile interval from 2,000 bootstrap resamples of item **groups** (the turns of one conversation, the two languages of one problem), seed 0 |
| `pass@k` | Unbiased estimator of Chen et al. (2021) for k = 1 and k = n: 1 − C(n−c, k) / C(n, k), averaged over items; a sample counts as correct at score 1 |
| `maj@n` | Score of the most common answer among the `n` samples |
| `macro_f1`, `mcc` | Classification benchmarks |
| `by_lang` | Per language, where a benchmark has several |

Next to the metrics, `errors` lists the items that failed, `missing` counts those without any reply, `unread` the replies in which the scorer found no single answer and `cut_off` those that stopped at the token limit ([above](#replies-without-a-final-answer-line)). The first three score 0. `report`, the leaderboard and the card show how many items failed.

`report` combines one model's results into a suite aggregate (`vietquant.evals.suite/1`): every benchmark's mean, and the macro average overall and per domain, with each benchmark counted once. `leaderboard` ranks several models, as Markdown, JSON or one self-contained HTML page, in English or Vietnamese (`--lang vi`). It refuses to rank results whose `items_sha256` differ, because they were graded on different items.

## Comparing checkpoints

```bash
vietquant evals compare base/finqa.json tuned/finqa.json
```

`compare` pairs the two results on the items both graded. An item that failed in either is left out and counted (`n_failed_a`, `n_failed_b`): its 0 says nothing about the model. The command reports the difference B − A with a 95% interval from the same cluster bootstrap, the share of resamples where B is better and a two-sided p-value (`p_value`): Student's t with k − 1 degrees of freedom on the difference over its bootstrap standard error, for k paired items (or groups), and never below 2^(1−k), the exact sign-test p-value when all k moved the same way. Five items that all flipped give 0.0625, not 0; a collapse on 20 items gives about 2e-6, smaller than 2,000 resamples could show. For binary scores it adds McNemar's exact test. Two results whose intervals overlap can still differ significantly when paired. The paired test is the one to read.

### Gating a release in CI

```json
{
  "min": {"finqa": 0.55, "*": 0.20},
  "max_drop": {"*": 2.0},
  "baseline": "baseline/"
}
```

```bash
vietquant evals gate rules.json results/*.json     # exit 1 when a rule fails
```

- **`min`.** A floor on the mean, as a fraction.
- **`max_drop`.** The most a benchmark may fall below the baseline result of the same benchmark, in percentage points. The baseline must hold the same items.
- **`baseline`.** A result file, a directory of them, or a list.
- **`"*"`.** Applies to every benchmark without its own rule.
- **Missing results.** A benchmark named in the rules without a result fails.
- **Failed requests.** They never help a result to pass: its own failed items count as 0, and items that failed in the baseline are left out of `max_drop`.

### Sweeping checkpoints

```json
[
  {"label": "base",       "model": "Qwen/Qwen2.5-7B-Instruct", "base_url": "http://127.0.0.1:8000/v1"},
  {"label": "sft-2k",     "model": "ckpt-2000",                "base_url": "http://127.0.0.1:8001/v1"},
  {"label": "grpo-500",   "model": "ckpt-grpo-500",            "base_url": "http://127.0.0.1:8002/v1"}
]
```

```bash
vietquant evals sweep checkpoints.json --suite quant-core --n 4 --out sweep/
```

The sweep writes `sweep/<label>/<benchmark>.json`, `sweep.json` and `sweep.md`. Each cell shows the mean, the change against the first checkpoint and whether that change is significant at 5% after Holm's correction over every change in the table (`p_value` and the adjusted `p_holm` per cell): 25 checkpoints of one model (24 cells) marked a false change in 0, 2, 5, 7 and 3 of 100 simulated sweeps with 5, 10, 20, 50 and 200 items, and a collapse to zero is still starred in a table of 200 cells. The trend column is the least-squares slope in points per checkpoint. A cell also says how many items failed: they are left out of the change, the benchmark gets no trend, and the command prints the reasons and exits 1. Rows that version 0.4 or older wrote to a `--cache` file do not name their server, so `sweep` refuses such a file when several servers answer to one model name.

## Agent benchmarks and outside harnesses

| Benchmark | In VietQuant |
| --- | --- |
| Vals Finance Agent (public 50) | Runs **closed-book** with the judge. The official harness gives the model web and EDGAR search, so these scores are not comparable to the Vals leaderboard. |
| FinSearchComp | Runs closed-book with its published judge prompt. Time-sensitive items are excluded by default (`--split realtime` or `all` to include them). |
| WorfBench | Runs in process, scored by `graph_f1` |
| GDPval (Finance and Insurance, 25 tasks) | `export` writes the tasks; `import` reads win, tie or loss grades |
| tau2-bench | `import` reads `tau2 run` results and computes pass^k as tau2 does |
| CRMArena-Pro, Finch, TheAgentCompany, StockBench | `import` reads each harness's own output files |
| Vending-Bench 2, FinGAIA | `import` reads a small JSON format, documented in `vietquant.evals.external` |

```bash
vietquant evals export gdpval-finance --out gdpval-tasks.jsonl
vietquant evals import tau2-bench results.json --model my-checkpoint --out results/tau2-bench.json
```

Imported results use the same result format, with `runner: "external:<harness>"`. Money and returns (Vending-Bench balances, StockBench returns) stay under `metrics.native`. `mean` remains a share in [0, 1] (for example the share of profitable runs), so suite averages stay meaningful.

## Scores reported elsewhere

`vietquant evals info ID` lists scores published by others: model, score, source URL and date. They are context for your own numbers and never enter VietQuant's leaderboards. Prompts, splits and scoring differ between papers, so compare only results produced with the same `items_sha256`.

## A measured run

<!-- live-run:start -->
Measured on 2026-12-22 (the two `vietquant-bank-heldout` sets on 2026-12-24) on an Apple silicon Mac: Qwen2.5-0.5B-Instruct served by `mlx_lm.server` (mlx-lm 0.32.2), greedy decoding, 512 new tokens, one sample per item, a seeded sample of 100 items from each eval split.

```bash
vietquant evals run finqa --model Qwen/Qwen2.5-0.5B-Instruct --label qwen2.5-0.5b --sample 100 --max-tokens 512 --out base/
```

| Benchmark | Items | Score | 95% interval | Unread replies | First 40 items (`--limit 40`) |
| --- | ---: | ---: | --- | ---: | ---: |
| `finqa` | 103 | 2.9% | 0.0% to 6.2% | 8 | 2.5% |
| `tatqa` | 102 | 28.1% | 23.0% to 32.7% | 0 | 39.0% |
| `financemath` | 100 | 0.0% | 0.0% to 0.0% | 39 | 7.5% |
| `mmlu-pro-business` | 100 | 15.0% | 9.0% to 22.0% | 0 | 25.0% |
| `vmlu` | 92 | 41.3% | 31.5% to 51.1% | 0 | 42.5% |
| `vietquant-bank-heldout-v2` | 100 | 0.0% | 0.0% to 0.0% | 41 | 0.0% |
| `vietquant-bank-heldout` (v1) | 100 | 1.0% | 0.0% to 3.0% | 45 | 0.0% |

A sample keeps groups whole, so FinQA and TAT-QA come out slightly above 100 items; the VMLU split has 92 items in all.

These numbers check the pipeline, not the model: 100 items still give intervals up to 20 points wide. The pattern is informative. A half-billion-parameter model does arithmetic over filings badly (FinQA, FinanceMath, the bank), while span extraction (TAT-QA) is within reach. Read the multiple-choice scores against chance: MMLU-Pro has up to 10 options (chance about 10%), VMLU has 4 (25%). FinanceMath and the bank (v2) had no correct answer in 100, so their bootstrap intervals have no width; none right out of 100 still only bounds the true rate below about 3%.

Look at the unread replies before you explain a low score. In FinanceMath the model answered 38 of the 39 calculations it lost this way with `Yes` or `No`. In the bank (v2), 23 of the 41 unread replies were cut off at 512 tokens and 18 left out the `Final answer:` line that the prompt asks for, so part of that zero is format.

The last column is the same model on the first 40 items of each file, and it shows why the subset matters: MMLU-Pro comes out at 25.0% instead of 15.0%, and TAT-QA, whose first 40 items ask about only 7 reports, at 39.0% instead of 28.1%. Use `--sample` for any number you intend to compare; keep `--limit` for smoke tests.
<!-- live-run:end -->

## Limits

- **Closed-book only.** Retrieval and tool-using benchmarks run closed-book here: Vals Finance Agent, FinSearchComp, and FinanceBench in its oracle-evidence setting. That measures knowledge and reasoning, not search.
- **Judges.** A judge-scored number depends on the judge model; compare only runs graded by the same judge.
- **Contamination.** Public test sets may be in a model's pre-training data. Prefer the `frontier` sets and the held-out exercise bank (`vietquant-bank-heldout-v2`, problems no training recipe draws) for checkpoint decisions, and decontaminate your training data ([post-training](post-training.md#decontamination)). The bank and Evalbench share families with VietQuant's training bank: a model tuned on it is tested in-domain there. The legacy `vietquant-bank-heldout` and `vietquant-evalbench-v1` repeat some training problems; `vietquant training overlap` counts them for a recipe.
- **Small sets.** VMLU's economics, business, law and accounting subjects give only 92 answered questions, because the test answers are hidden. Read its interval, not its point estimate.
- **Moving upstream data.** A dataset re-uploaded upstream changes its revision; VietQuant keeps using the pinned one.

## Catalog

<!-- catalog:start -->

| Benchmark | id | Domain | Family | Tier | Languages | Metric | Licence | Access |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [FinQA](https://arxiv.org/abs/2109.00122) (2021) | `finqa` | finance | numeric_qa | core | en | execution accuracy against exe_ans (numeric, 1% tolerance; a percentage and its fraction both count; yes/no exact) | MIT | open |
| [ConvFinQA](https://arxiv.org/abs/2210.03849) (2022) | `convfinqa` | finance | numeric_qa | core | en | execution accuracy per turn (numeric, 1% tolerance); prior turns are given with their gold answers | MIT | open |
| [TAT-QA](https://arxiv.org/abs/2105.07624) (2021) | `tatqa` | finance | numeric_qa | core | en | span and multi-span answers: token F1; arithmetic and count answers: numeric match (scale-aware: 17.7 with scale percent, never 0.177; 273 or 273 million) | CC BY 4.0 | open |
| [MultiHiertt](https://arxiv.org/abs/2206.01347) (2022) | `multihiertt` | finance | numeric_qa | extended | en | numeric match on the answer (1% tolerance); yes/no exact | MIT | open |
| [DocFinQA](https://arxiv.org/abs/2401.06915) (2024) | `docfinqa` | finance | long_context | extended | en | numeric match on the answer (1% tolerance); yes/no exact | MIT | open |
| [FinanceMath (KnowledgeMath)](https://arxiv.org/abs/2311.09797) (2024) | `financemath` | quant | numeric_qa | core | en | numeric match within 0.15% relative error (the official tolerance) | MIT | open |
| [FinanceReasoning](https://arxiv.org/abs/2506.05828) (2025) | `financereasoning` | quant | numeric_qa | core | en | numeric match within 0.2% relative error (the official tolerance); booleans exact | CC BY 4.0 | open |
| [BizBench](https://arxiv.org/abs/2311.06602) (2023) | `bizbench` | business | numeric_qa | core | en | numeric match on the answer (1% tolerance); FinKnow by option letter | Apache-2.0 | open |
| [FinanceBench](https://arxiv.org/abs/2311.11944) (2023) | `financebench` | finance | numeric_qa | extended | en | answers that are a plain number: numeric match (1% tolerance, units accepted); all others: LLM judge against the reference answer and rubric | CC BY-NC 4.0 | open, non-commercial |
| [FinanceQA](https://arxiv.org/abs/2501.18062) (2025) | `financeqa` | finance | numeric_qa | extended | en | answers that are a plain number: numeric match (1% tolerance, units accepted); conceptual and descriptive answers: LLM judge against the reference | Apache-2.0 | open |
| [XFinBench](https://arxiv.org/abs/2508.15861) (2025) | `xfinbench` | finance | numeric_qa | extended | en | calculation: numeric match (1% tolerance); multiple choice: option letter; true/false: label (reports macro-F1 and MCC) | MIT | open |
| [SecQue](https://arxiv.org/abs/2504.04596) (2025) | `secque` | finance | numeric_qa | extended | en | LLM judge against the reference answer (the paper uses an ensemble of judges) | MIT | open |
| [MMLU-Pro, business](https://arxiv.org/abs/2406.01574) (2024) | `mmlu-pro-business` | business | knowledge | core | en | accuracy | MIT | open |
| [MMLU-Pro, economics](https://arxiv.org/abs/2406.01574) (2024) | `mmlu-pro-economics` | business | knowledge | core | en | accuracy | MIT | open |
| [MMLU, business and economics subjects](https://arxiv.org/abs/2009.03300) (2021) | `mmlu-business` | business | knowledge | core | en | accuracy | MIT | open |
| [CFLUE (Chinese financial qualification exams)](https://arxiv.org/abs/2405.10542) (2024) | `cflue` | finance | knowledge | extended | zh | accuracy (exact set of letters for multiple-answer questions) | CC-BY-NC-SA-4.0 (dataset, per the aliyun/cflue README; the HF card has no licence) | open, non-commercial |
| [FinEval (SUFE, academic knowledge, validation split)](https://arxiv.org/abs/2308.09975) (2023) | `fineval` | finance | knowledge | extended | zh | accuracy | CC-BY-NC-SA-4.0 | open, non-commercial |
| FinanceIQ (Duxiaoman, Chinese professional finance exams) (2023) | `financeiq` | finance | knowledge | extended | zh | accuracy | CC-BY-NC-SA-4.0 | open, non-commercial |
| [BizFinBench.v2 (offline tasks, rule-graded)](https://arxiv.org/abs/2601.06401) (2026) | `bizfinbench-v2` | finance | knowledge | extended | en, zh | task accuracy (rule-based graders of the benchmark, macro-averaged by the report) | CC-BY-NC-4.0 (data, per the GitHub README; the HF card says apache-2.0) | open, non-commercial |
| [VMLU, economics, business, law and accounting subjects](https://arxiv.org/abs/2404.01196) (2024) | `vmlu` | business | knowledge | core | vi | accuracy | unspecified (VMLU README: licence TBU; the mirror's card has none) | open, non-commercial |
| VNFinsQA (Vietnamese stock-market QA, closed-book) (2026) | `vi-vnfinsqa` | finance | knowledge | extended | vi | judge accuracy against the analyst's reference answer | CC-BY-NC-4.0 | open, non-commercial |
| [FinBen FPB (Financial PhraseBank sentiment)](https://arxiv.org/abs/2402.12659) (2024) | `finben-fpb` | finance | nlp | core | en | accuracy (the report adds macro-F1 and MCC) | CC-BY-SA-3.0 | gated |
| [FinBen FiQA-SA (financial microblog and headline sentiment)](https://arxiv.org/abs/2402.12659) (2024) | `finben-fiqasa` | finance | nlp | core | en | accuracy (the report adds macro-F1 and MCC) | other (public FiQA 2018 challenge data) | gated |
| [FinBen Headlines (gold-market news questions)](https://arxiv.org/abs/2402.12659) (2024) | `finben-headlines` | finance | nlp | extended | en | accuracy (the report adds macro-F1 and MCC) | CC-BY-SA-3.0 | gated |
| [FinBen FOMC (hawkish, dovish or neutral)](https://arxiv.org/abs/2305.07972) (2023) | `finben-fomc` | finance | nlp | core | en | accuracy (the report adds macro-F1 and MCC) | CC-BY-NC-4.0 | open, non-commercial |
| [FinBen German credit (good or bad risk)](https://arxiv.org/abs/2402.12659) (2024) | `finben-german` | finance | nlp | extended | en | accuracy (the report adds macro-F1 and MCC; MCC matters, the data is skewed) | CC-BY-4.0 | gated |
| [FinBen Australian credit (good or bad risk)](https://arxiv.org/abs/2402.12659) (2024) | `finben-australian` | finance | nlp | extended | en | accuracy (the report adds macro-F1 and MCC) | CC-BY-4.0 | gated |
| FinBen ACL18 stock movement (rise or fall) (2018), ACL 2018 (Xu and Cohen) | `finben-sm-acl` | finance | nlp | extended | en | accuracy (the report adds macro-F1 and MCC) | MIT | gated |
| FinBen CIKM18 stock movement (rise or fall) (2018), CIKM 2018 (Wu et al.) | `finben-sm-cikm` | finance | nlp | extended | en | accuracy (the report adds macro-F1 and MCC) | other (CIKM 2018 data) | gated |
| [FinBen NER (persons, organisations and locations in SEC filings)](https://arxiv.org/abs/2402.12659) (2024) | `finben-ner` | finance | nlp | core | en | entity-level F1 | CC-BY-SA-3.0 | gated |
| [FinBen FinRED (relation extraction)](https://arxiv.org/abs/2306.03736) (2022) | `finben-finred` | finance | nlp | extended | en | triple-level F1 | other (FinRED) | gated |
| [FinBen ECTSum (earnings-call extractive summary)](https://arxiv.org/abs/2210.12467) (2022) | `finben-ectsum` | finance | nlp | extended | en | ROUGE-1/2/L F (mean) | other (ECTSum) | gated |
| Vietnamese banking news sentiment (2025) | `vi-banking-sentiment` | finance | nlp | extended | vi | accuracy (the report adds macro-F1 and MCC) | unspecified (no licence on the dataset card) | open, non-commercial |
| [Finance Agent Benchmark (public 50, closed-book)](https://arxiv.org/abs/2508.00828) (2025) | `vals-finance-agent` | finance | agentic | extended | en | judge accuracy (all correctness criteria met, no contradiction) | CC-BY-4.0 | open |
| [FinSearchComp (closed-book, static items)](https://arxiv.org/abs/2509.13160) (2025) | `finsearchcomp` | finance | agentic | extended | en, zh | judge accuracy | CC-BY-4.0 | open |
| [WorFBench (workflow graph generation)](https://arxiv.org/abs/2410.07869) (2024) | `worfbench` | business | agentic | extended | en | graph F1 (lexical node matching) | Apache-2.0 | open |
| [GDPval (Finance and Insurance sector, 25 tasks)](https://cdn.openai.com/pdf/d5eb7428-c4e9-4a33-bd86-86dd4bcf12ce/GDPval.pdf) (2025) | `gdpval-finance` | finance | agentic | adapter | en | win-or-tie rate against the expert deliverable (human or judge) | not stated on the dataset card | open |
| [tau2-bench (airline, retail, telecom, banking)](https://arxiv.org/abs/2506.07982) (2025) | `tau2-bench` | business | agentic | adapter | en | pass^k over tau2 trials | MIT | built in |
| [CRMArena-Pro (b2b and b2c)](https://arxiv.org/abs/2505.18878) (2025) | `crmarena-pro` | business | agentic | adapter | en | task reward (exact match, fuzzy match or privacy rejection) | CC-BY-NC-4.0 | open, non-commercial |
| [Finch (FinWorkBench, 172 finance workflows)](https://arxiv.org/abs/2512.13168) (2025) | `finch` | finance | agentic | adapter | en | workflow pass rate (GPT judge) | CC-BY-3.0 | open |
| [Vending-Bench 2](https://arxiv.org/abs/2502.15840) (2025) | `vending-bench-2` | business | agentic | adapter | en | final bank balance (USD, start 500) | not stated | built in |
| [StockBench (20 DJIA stocks, 2025-03 to 2025-06)](https://arxiv.org/abs/2510.02209) (2025) | `stockbench` | finance | agentic | adapter | en | cumulative return, max drawdown, Sortino | Apache-2.0 | built in |
| [TheAgentCompany](https://arxiv.org/abs/2412.14161) (2024) | `theagentcompany` | business | agentic | adapter | en | task success (all checkpoints) and checkpoint score | MIT | built in |
| [FinGAIA (150 public questions, Chinese)](https://arxiv.org/abs/2507.17186) (2025) | `fingaia` | finance | agentic | adapter | zh | final-answer accuracy | not stated (no licence on the dataset card or the GitHub repository) | open |
| VietQuant Evalbench v2 (2026) | `vietquant-evalbench-v2` | quant | numeric_qa | core | vi, en | answer key check: numbers within the key's tolerance, text, set, JSON and date keys; a final-answer line is required (scorer policy answer/2) | Apache-2.0 | built in |
| VietQuant exercise bank, held-out problems (2026) | `vietquant-bank-heldout-v2` | quant | numeric_qa | core | vi, en | answer key check: numbers within the key's tolerance, text, set, JSON and date keys; a final-answer line is required | Apache-2.0 | built in |
| VietQuant Evalbench v1 (2026) | `vietquant-evalbench-v1` | quant | numeric_qa | core | vi, en | answer key check: numbers within the key's tolerance, text, set, JSON and date keys; a final-answer line is required (scorer policy answer/1, as published) | Apache-2.0 | built in |
| VietQuant exercise bank, held-out seeds (v1) (2026) | `vietquant-bank-heldout` | quant | numeric_qa | core | vi, en | answer key check: numbers within the key's tolerance, text, set, JSON and date keys; a final-answer line is required | Apache-2.0 | built in |

<!-- catalog:end -->
