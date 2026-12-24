# LLM training data

`vietquant.training` builds datasets for training language models on quantitative finance and the Vietnamese market. Post-training comes first: supervised examples with worked solutions, prompts with machine-gradable answers for reinforcement learning, preference pairs and tool-use conversations. A cleaned, deduplicated corpus covers pre-training.

Nothing is written by hand at generation time. Inputs are seeded simulations, and every answer is computed by a VietQuant function (the oracle is named on each record). Equal recipes and code give byte-identical files on the same Python minor version: a few answer keys differ in their last bit between Python 3.11 and 3.12, whose `sum` is more exact, so the manifest records the Python version. The data is for study and research; it is not market advice and holds no real market history.

## Quick start

```bash
vietquant training recipe --out recipe.json
vietquant training build recipe.json --out quant-data
vietquant training verify quant-data
```

```text
wrote recipe.json
Built vietquant-quant-starter in quant-data
  sft         train 314, validation 44, test 42
  rlvr        train 156, validation 20, test 24
  preference  train 176, validation 40, test 24
  agentic     train 9, validation 2, test 1
  pretrain    train 383
  files 22, card README.md, manifest.json
```

`quant-data/README.md` is a dataset card in the Hugging Face layout: YAML front matter whose `configs` list the files of each family and split, then contents, provenance, a reproduce command and limits. `manifest.json` lists every file with rows, bytes and SHA-256, the Python version and the task-identity scheme and held-out policy the build followed.

## Task identity and held-out problems

A bank problem is its generator (the *family*) and the inputs the generator drew. Every record carries `meta.input_digest`, a hash of the generator name and the inputs in a canonical form (sorted keys, NFC text, numbers at 12 significant digits), so the two languages and both phrasings of a problem share it, and so does every Python version. Two records pose the *same problem* exactly when their digests are equal.

A fixed quarter of every generator's input space is reserved for evaluation (held-out policy `inputs-v1`, a hash bucket of the digest). Training generation never draws a reserved problem: a draw that lands there is replaced by a redraw on a further seed, so `n` stays what the recipe says. The held-out benchmarks draw only reserved problems: Evalbench `v2` quant items and `vietquant-bank-heldout-v2` ([evals](evals.md)). Seeds no longer matter for disjointness, so no recipe seed can reach those problems.

Families are shared on purpose: the held-out benchmarks ask the same kinds of question on other inputs, so a model tuned on the bank is *in-domain* there. Generators with a tiny input space (`min_backtest_length` has 20 inputs) keep only a few problems on each side. The seven concept generators ask one fixed question each and draw only the order of its four options, so a held-out order is no new problem: `vietquant-bank-heldout-v2` leaves them out. Evalbench `v1` and `vietquant-bank-heldout` held out seeds only, and generators with a small input space repeat training problems on them.

`vietquant training overlap` compares the bank problems of a recipe, or the rows of a built dataset, with the items of benchmarks by structure:

```bash
vietquant training overlap recipe.json --against vietquant-evalbench-v2,vietquant-bank-heldout-v2,vietquant-evalbench-v1
vietquant training overlap quant-data --json
vietquant training overlap recipe.json --against vietquant-evalbench-v2,vietquant-bank-heldout-v2 --fail-on-overlap
```

```text
recipe.json: 352 training problems
  vietquant-evalbench-v2: 0 of 316 items pose a training problem; 260 share a training family
  vietquant-bank-heldout-v2: 0 of 538 items pose a training problem; 538 share a training family
  vietquant-evalbench-v1: 2 of 316 items pose a training problem; 136 share a training family
    exact: vietquant-evalbench-v1_540261e5d1f8c91e
    exact: vietquant-evalbench-v1_b2e276f77c66c208
```

*Exact* items pose a training problem and are listed; *family* items are of a training generator, or of a hand-written Evalbench family declared to match one. Without `--against` the command checks the four built-in benchmarks; for this starter recipe `vietquant-bank-heldout` has 20 exact items of 596. `--fail-on-overlap` exits 1 when any item is exact. A dataset built before input digests carries none and cannot be compared; rebuild it.

## Record families

| Family | Trains | Files | Format |
|---|---|---|---|
| `sft` | Supervised fine-tuning | `sft/<split>.{chat,sharegpt,alpaca}.jsonl` | OpenAI `messages`, ShareGPT, Alpaca |
| `rlvr` | RL with verifiable rewards (GRPO, PPO) | `rlvr/<split>.rlvr.jsonl` | `prompt`, `answer`, `reward_model.ground_truth` (TRL and verl) |
| `preference` | DPO, ORPO, KTO, reward models | `preference/<split>.{dpo,kto}.jsonl` | TRL conversational `prompt`/`chosen`/`rejected`, KTO `label` |
| `agentic` | Tool calling | `agentic/<split>.{openai,sharegpt_tools}.jsonl` | OpenAI `messages` + `tools`, LLaMA-Factory function calls |
| `pretrain` | Continued pre-training | `pretrain/corpus-NNNNN.jsonl` | `text`, `lang`, `kind`, `source`, `license`, `sha256` |

### The exercise bank

`vietquant training list` prints the 75 generators across 17 domains: returns, risk, statistics, sizing, portfolio, Vietnamese market rules, VN30 futures, derivatives, research methods, fund fees, microstructure and execution, plus maths foundations, time series, stochastic calculus, market making and HFT engineering (the exercises of the later lessons of the [course](learn.md)). Each one draws inputs from its seed, calls the library (`analytics.sharpe_ratio`, `portfolio.risk.historical_var`, `markets.vn.price_limits`, `derivatives.pricing.bs_price`, `fund.accounting.performance_fee`, `optimal.execution.almgren_chriss` and others) and renders the question, numbered steps with intermediate values and a final line in Vietnamese or English. Market rules (bands, ticks, lots, fees, settlement, holidays) are read from `vietquant.markets`, so the bank follows the installed rulebook.

```bash
vietquant training sample vn_band_hose --seed 1 --lang vi --format chat
```

The assistant turn of that sample:

```text
1. Biên độ HOSE: ±7% so với giá tham chiếu.
2. Trần thô 210.362,0, làm tròn xuống theo bước giá 100: 210.300 đồng.
3. Sàn thô 182.838,0, làm tròn lên theo bước giá 100: 182.900 đồng.

Đáp án: {"floor": 182900, "ceiling": 210300}
```

Conventions every question states: percentages in answer keys are fractions (`12,35%` is `0.1235`), returns shown in a question are rounded before the key is computed, and prices are in VND unless the question says index points. Vietnamese text uses `1.234,5`, English `1,234.5`.

### Grading

`vietquant.training.verify` grades under a named scorer policy. The default, `answer/2`, is the one the training rewards, `vietquant training score`, Evalbench `v2` and `vietquant evals` share, so a completion gets the same grade on every path:

- reasoning is removed first: `<think>…</think>` blocks, a leading block closed with no opening tag, and an unclosed `<think>` with everything after it (a cut-off generation has no answer);
- the final answer is the last `Final answer:` or `Đáp án:` line, else `<answer>…</answer>`, else `\boxed{}`, else a trailing JSON object, and it must hold a letter or digit; a bare line is not an answer;
- the line may be a Markdown heading (`### Final Answer`), its answer may stand on the next line, where a `- ` before it marks an item of a list and is no minus sign, and a JSON object may go on over several lines; Markdown bold, code ticks and fences, a `\boxed{}` in the line and a final full stop are not part of the answer (`**{"floor": 1}**`, `` `T+2` ``, `Final answer: $\boxed{42}$`);
- LaTeX is read as it prints: `12.35\%` is `12.35%`, `1{,}234` is `1,234`, `\text{B}` is `B`;
- numbers are read within the displayed precision in either language's separators, with `%` or `percent`, `tỷ`/`bn`, `triệu`/`m`, a sign before the currency (`-$5`) or apart from the number (`Final answer: - 5`) and exponents (`1.2e-5`, `1.2 × 10^-5`); a key whose unit is a fraction takes `12.35%` for `0.1235` and refuses `12.35` (100 times off);
- a count (a whole-number key in days, lots, paths or periods) wants the whole number, so `2.5` periods is wrong for 2: a half would otherwise pass for both of its neighbours;
- one separator followed by exactly three digits is read both ways: `1.834` and `1,834` answer a key of 1.834 as well as one of 1834 (the bank writes integers with grouping separators, and three-decimal answers are common);
- dates are written ISO, day-first or `5 Jan 2027`; choices by option letter; sets by Jaccard index; JSON objects by the matching keys over every key of the key and the answer together, so an extra key such as `"advice"` costs as much as a wrong one;
- an ambiguous answer scores 0: two numbers, dates or option letters that disagree (`0.1235 or maybe 0.2`, `A, B, C, D`), or a negated option (`not B`, `không phải B`).

`answer/1` is the grader Evalbench `v1` was published with (no reasoning removal, no `\boxed{}`, the first number or letter, JSON over the key's keys); pass `policy="answer/1"` or `--policy answer/1` only to reproduce those results.

```python
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
from vietquant.training.verify import format_reward, trl_reward

train = load_dataset("quant-data", "rlvr", split="train")
trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    reward_funcs=[trl_reward, format_reward],
    args=GRPOConfig(output_dir="grpo-quant"),
    train_dataset=train,
)
```

That snippet shows the intended wiring; it needs TRL, `datasets` and a GPU, and VietQuant's checks do not run it (the tests call `trl_reward` directly with TRL's argument shapes). `trl_reward` grades like `vietquant.training.rewards.reward` and `format_reward` like its `format_ok`. To score saved completions instead, write rows `{"id", "completion"}` and run `vietquant training score quant-data/rlvr/test.rlvr.jsonl completions.jsonl` (the summary names the policy).

### Preference defects

Each pair keeps the verified answer as `chosen` and gives `rejected` one named defect:

| Defect | Rejected response |
|---|---|
| `wrong_arithmetic` | final number off by 7–40% (by one displayed unit when that change rounds away), with the last step changed to match |
| `wrong_units` | a fraction read as a percent, or VND read as thousands |
| `advice` | adds a buy/sell call or a profit promise (fails the advisory-language lint) |
| `overclaim` | presents a past or simulated figure as a live result and dismisses the trial count |
| `lookahead` | conditions on next period's close |
| `ignores_costs` | drops fees and taxes |
| `no_steps` | bare answer without working |
| `wrong_rule` | wrong price band or settlement cycle |

The grader scores `wrong_arithmetic`, `wrong_units`, `ignores_costs` and `wrong_rule` at 0, so they double as hard negatives for reward models. A rejected response that the grader would accept (a weight of 0% read as a percent, a wider band that rounds to the same prices) is dropped and the next applicable defect is drawn; `stats.json` counts the drops per defect under `preference.dropped_graded_right`.

### Agent trajectories

Ten scenarios run VietQuant's MCP tools in process against a temporary study: market rules, the strategy catalogue, one backtest with its diagnostics, a parameter search read through the deflated Sharpe, dataset risk, portfolio weights, a look-ahead audit, tail risk of a trial, declining to open the lockbox early, and declining a stock pick. Tool results are real, pruned for size and stripped of timestamps, hashes and paths. Every number in a final answer traces to a tool result, and the tests check it.

### Pre-training corpus

Built-in documents (`glossary`, `rulebook`, `method_note`, `commentary`): a bilingual glossary of 164 terms, venue rulebooks rendered from `vietquant.markets` with holidays, notes from module docstrings, and commentary on simulated series that quotes only computed facts. Your own files go through the same pipeline:

```bash
vietquant training corpus docs --license Apache-2.0 --source vietquant-docs --out corpus
```

The pipeline normalises text to NFC, detects Vietnamese or English, replaces emails, phone numbers, Vietnamese ID numbers, card numbers (Luhn) and IPv4 addresses with tokens, applies a quality policy (length, alphabetic and digit ratios, repeated lines and n-grams), removes exact and near duplicates (MinHash with LSH, Jaccard 0.8 by default) and writes shards with a manifest of SHA-256 hashes. A licence is required for every ingested source and recorded on each document.

## Recipes

```json
{
  "name": "vietquant-quant",
  "seed": 7,
  "langs": ["vi", "en"],
  "splits": {"validation": 0.05, "test": 0.05},
  "sft": {"n": 2000, "domains": ["risk", "vn_market"], "reasoning": true, "formats": ["chat"]},
  "rlvr": {"n": 1000},
  "preference": {"n": 500, "defects": ["wrong_arithmetic", "advice"], "per_example": 2},
  "agentic": {"n": 48},
  "pretrain": {"builtin": true, "ingest": [{"path": "docs", "license": "Apache-2.0"}]},
  "decontaminate": {"reference": ["my-eval.jsonl"], "n": 13, "benchmarks": ["vietquant-evalbench-v1"]}
}
```

- `n` counts problems for `sft`, `rlvr` and `preference` (each in every language) and conversations for `agentic`. `rlvr` and `preference` use seeds disjoint from `sft`.
- Splits are assigned per group, a generator and its inputs, so the two languages of a problem and its preference pairs land in the same split.
- `decontaminate.benchmarks` drops the bank problems that the named benchmarks pose (same generator and inputs, whatever the wording or language) and reports them in `stats.json` as `decontaminated_problems`. The held-out benchmarks need no entry; list the `v1` ones to evaluate on them cleanly.
- `decontaminate.reference` drops rows sharing a 13-word n-gram with any text of the reference files (JSONL rows are flattened to their string values). Use it for natural text; on bank problems an n-gram index catches the shared templates rather than the problems.
- Unknown fields, generators, domains, defects, scenarios and formats are rejected with the field named.

## Python

```python
from vietquant.training import tasks, preference, trajectories, verify

examples = tasks.generate_many(None, n=100, seed=1)
pairs, dropped = preference.make_pairs(examples, seed=1, per_example=2)
assert all(verify.score(e.answer, e.response()) == 1.0 for e in examples)
agent = trajectories.generate_trajectories(n=10, seed=1)
```

## Limits

- Inputs are simulated. A model trained only on this data learns methods and conventions, not market facts or history.
- Questions come from at most two phrasings per language per generator; 16 generators (the seven concept items and most of the market-making, HFT and A/B generators) have one. Mix with natural data and evaluate on held-out generators, not only the `test` split.
- Identity is structural: a paraphrase from outside the bank, or another generator that poses the same question, is not matched by the digest. The bank families of hand-written Evalbench items are declared by hand.
- The grader reads the final line, not the steps, and does not see advice or overclaiming around it; the rewards' `compliance_weight` covers advice ([post-training](post-training.md)).
- Rules change. The bank uses the rules the installed VietQuant holds; check them against the exchange before relying on them. HNX band questions are asked on the last HNX share session (2026-12-23): its shares trade on HOSE from 2026-12-28.
