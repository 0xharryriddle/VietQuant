# LLM training data

`vietquant.training` builds datasets for training language models on quantitative finance and the Vietnamese market. Post-training comes first: supervised examples with worked solutions, prompts with machine-gradable answers for reinforcement learning, preference pairs and tool-use conversations. A cleaned, deduplicated corpus covers pre-training.

Nothing is written by hand at generation time. Inputs are seeded simulations, and every answer is computed by a VietQuant function (the oracle is named on each record). Equal recipes and code give byte-identical files. The data is for study and research; it is not market advice and holds no real market history.

## Quick start

```bash
vietquant training recipe --out recipe.json
vietquant training build recipe.json --out quant-data
vietquant training verify quant-data
```

```text
wrote recipe.json
Built vietquant-quant-starter in quant-data
  sft         train 302, validation 62, test 36
  rlvr        train 154, validation 16, test 30
  preference  train 188, validation 32, test 20
  agentic     train 9, validation 2, test 1
  pretrain    train 383
  files 22, card README.md, manifest.json
```

`quant-data/README.md` is a dataset card in the Hugging Face layout: YAML front matter whose `configs` list the files of each family and split, then contents, provenance, a reproduce command and limits. `manifest.json` lists every file with rows, bytes and SHA-256.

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

`vietquant.training.verify` reads the last `Final answer:` or `Đáp án:` line (or `<answer>…</answer>`, or a trailing JSON object) and grades it against the key: numbers within the displayed precision in either language's separators, with `%`, `tỷ`/`bn`, `triệu`/`m`; dates written ISO, day-first or `5 Jan 2027`; option letters; sets by Jaccard index; JSON objects by the share of matching keys.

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

That snippet shows the intended wiring; it needs TRL, `datasets` and a GPU, and VietQuant's checks do not run it (the tests call `trl_reward` directly with TRL's argument shapes). To score saved completions instead, write rows `{"id", "completion"}` and run `vietquant training score quant-data/rlvr/test.rlvr.jsonl completions.jsonl`.

### Preference defects

Each pair keeps the verified answer as `chosen` and gives `rejected` one named defect:

| Defect | Rejected response |
|---|---|
| `wrong_arithmetic` | final number off by 7–40%, with the last step changed to match |
| `wrong_units` | a fraction read as a percent, or VND read as thousands |
| `advice` | adds a buy/sell call or a profit promise (fails the advisory-language lint) |
| `overclaim` | presents a past or simulated figure as a live result and dismisses the trial count |
| `lookahead` | conditions on next period's close |
| `ignores_costs` | drops fees and taxes |
| `no_steps` | bare answer without working |
| `wrong_rule` | wrong price band or settlement cycle |

The grader scores `wrong_arithmetic`, `wrong_units`, `ignores_costs` and `wrong_rule` at 0, so they double as hard negatives for reward models.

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
  "decontaminate": {"reference": ["my-eval.jsonl"], "n": 13}
}
```

- `n` counts problems for `sft`, `rlvr` and `preference` (each in every language) and conversations for `agentic`. `rlvr` and `preference` use seeds disjoint from `sft`.
- Splits are assigned per group, a generator and its inputs, so the two languages of a problem and its preference pairs land in the same split.
- `decontaminate` drops rows sharing a 13-word n-gram with any text of the reference files (JSONL rows are flattened to their string values).
- Unknown fields, generators, domains, defects, scenarios and formats are rejected with the field named.

## Python

```python
from vietquant.training import tasks, preference, trajectories, verify

examples = tasks.generate_many(None, n=100, seed=1)
pairs = preference.make_pairs(examples, seed=1, per_example=2)
assert all(verify.score(e.answer, e.response()) == 1.0 for e in examples)
agent = trajectories.generate_trajectories(n=10, seed=1)
```

## Limits

- Inputs are simulated. A model trained only on this data learns methods and conventions, not market facts or history.
- Questions come from two phrasings per language per generator. Mix with natural data and evaluate on held-out generators, not only the `test` split.
- The grader reads the final line, not the steps.
- Rules change. The bank uses the rules the installed VietQuant holds; check them against the exchange before relying on them.
