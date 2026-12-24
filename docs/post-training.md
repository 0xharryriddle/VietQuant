---
description: "Post-training with VietQuant: verifiable training data, one reward for TRL, verl, OpenRLHF and verifiers, rejection sampling, decontamination, and checkpoint evaluation and gating."
---

# Post-training

VietQuant covers the data, reward and evaluation sides of post-training a model for quantitative finance, finance and business. It does not train weights itself; your trainer does: TRL, verl, OpenRLHF, LLaMA-Factory, Axolotl, `verifiers` or MLX. VietQuant provides:

| Stage | VietQuant |
| --- | --- |
| Data | The synthetic exercise bank ([training data](training-data.md)) and the train splits of public benchmarks (`training from-evals`), with licences recorded and decontaminated against the evaluation splits |
| Rewards | One reward core (`vietquant.training.rewards`) behind TRL reward functions, a verl `compute_score`, an OpenRLHF reward server and a `verifiers` taskset |
| Self-generated data | Rejection sampling (`training rft`): sample your model, keep what the reward accepts as SFT rows, pair accepted with rejected completions as DPO rows |
| Framework files | `training integrate` writes the files each framework reads |
| Evaluation | `vietquant evals` ([evals](evals.md)): 48 public benchmarks, pass@k, paired checkpoint comparison, sweeps and CI gates |

The reward and the evaluation share one grader under one scorer policy (`answer/2` of [`vietquant.training.verify`](training-data.md#grading)), so a reward of 1 during training means the same thing as a correct answer on the benchmark.

```mermaid
flowchart LR
  B["Bank and benchmark train splits"] --> D["Decontaminate<br/>against eval splits"]
  D --> S["SFT data"]
  D --> R["RLVR prompts<br/>+ ground truth"]
  R --> F["Rejection sampling<br/>(training rft)"]
  F --> S
  F --> P["On-policy DPO pairs"]
  R --> RL["GRPO / PPO<br/>TRL, verl, OpenRLHF, verifiers"]
  S --> T["Trainer"]
  P --> T
  RL --> C["Checkpoints"]
  T --> C
  C --> E["vietquant evals<br/>run, compare, sweep, gate"]
```

## 1. Data

**The exercise bank.** `vietquant training build` writes SFT, RLVR, preference, agentic and pre-training files from seeded simulations, with every answer computed by a VietQuant function ([training data](training-data.md)). It is bilingual (Vietnamese and English) and covers the conventions of quantitative research and the Vietnamese market.

**Public benchmark train splits.** `training from-evals` loads the train splits of the selected benchmarks (FinQA, ConvFinQA, TAT-QA, MultiHiertt, BizBench, and others with a train split). It turns each item into a prompt plus a ground truth:

```bash
vietquant training from-evals --suite finqa,tatqa,convfinqa --against finance-core \
  --format rlvr,verl,trl,sft_prompt --out fin-rl
```

| File | For |
| --- | --- |
| `rlvr/train.rlvr.jsonl` | Generic RLVR: `prompt`, `reward_model.ground_truth` (a Target JSON), `data_source`, `extra_info` |
| `verl/train.verl.jsonl` | verl's five-field schema; `--parquet` also writes `.parquet` (needs the `data` extra: `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@main"`, from the ref you installed) |
| `trl/train.trl.jsonl` | TRL prompt-only rows with a `ground_truth` column, for GRPO and RLOO |
| `sft_prompt/train.sft_prompt.jsonl` | Prompts without answers, for rejection sampling |

**Licences.** Every row records its benchmark, split and licence, and the dataset card lists each licence. A benchmark whose licence forbids commercial use is refused unless you pass `--allow-noncommercial`. Judge-scored and adapter-tier benchmarks have no rule reward, so they are skipped and listed.

### Decontamination

`from-evals` drops any training row whose question shares a word n-gram with an evaluation item of the `--against` benchmarks. `training decontam` checks any built dataset, the bank included:

```bash
vietquant training decontam fin-rl --against-suite all-core --fail-on-overlap
```

- **What is compared.** By default (`--scope question`) the question is compared, not the whole prompt. FinQA, ConvFinQA and TAT-QA share filing passages and tables across their splits, and matching the full prompt dropped about two thirds of FinQA's train split for shared boilerplate. `--scope full` compares whole prompts.
- **Exact pairs.** In both scopes, a row with the same (context, question) pair as an evaluation item is always dropped.
- **n.** The default n is 13, the upper end of what GPT-3 used. GPT-3 actually set n per benchmark to the 5th-percentile example length in words, clamped to 8–13; `--n auto` does the same. Questions shorter than n words have no n-gram and are handled only by the exact-pair check.
- **Threshold.** `--threshold` drops a row only when more than that share of its n-grams overlap. The dataset card and `stats.json` record a sensitivity table, so you can see what each threshold would drop.

On FinQA's train split (6,251 rows) against `finance-core`, the question scope dropped 81 rows: 73 overlapped FinQA's own test split, 49 FinanceReasoning and 21 ConvFinQA. The full-prompt scope dropped 4,043.

**Bank problems.** Text overlap misses a bank problem asked in other words or another language. Bank rows carry the digest of their inputs, so the bank is also compared by problem: `vietquant training overlap` counts the evaluation items that pose a training problem and those of a training family, and a recipe's `decontaminate.benchmarks` drops the rows that pose a benchmark's problem ([task identity](training-data.md#task-identity-and-held-out-problems)).

## 2. Rewards

`vietquant.training.rewards.reward(completion, ground_truth)` returns a float in [0, 1]:

- The **ground truth** is a Target JSON from `from-evals` (graded by that benchmark's scorer) or an Answer JSON from the bank (graded by the bank's grader under `answer/2`).
- **Reasoning blocks** are removed first, as in the evaluation. An answer that names two values that disagree, or that sits only inside the reasoning, earns nothing.
- **Shaping** is opt-in through `RewardConfig`: a bonus for a readable final answer (`format_weight`; readable as the grader reads it), a length penalty, and `compliance_weight`, a penalty when the completion gives investment advice or promises returns, which the answer grade alone never sees. `breakdown()` returns every part for logging.
- **Percentages.** A numeric target that states its unit is graded by it. For one that does not, the reward's default (`RewardConfig(percent="stated")`, `--percent stated` on the reward server) accepts `12.35` for a key of `0.1235` only when the completion writes `12.35%`, so the policy does not learn to drop the unit or answer 100 times off. `percent="either"` accepts both readings, as the benchmarks' `numeric` scorer does for FinQA-style keys.

### TRL (GRPO, RLOO)

```python
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
from vietquant.training.integrations.trl import vietquant_format_reward, vietquant_reward

train = load_dataset("json", data_files="fin-rl/trl/train.trl.jsonl", split="train")
trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-7B-Instruct",
    reward_funcs=[vietquant_reward, vietquant_format_reward],
    args=GRPOConfig(output_dir="grpo-fin", reward_weights=[1.0, 0.1]),
    train_dataset=train,
)
trainer.train()
```

- **Arguments.** The functions take TRL's keyword arguments: `completions` (strings, or message lists in conversational format), the `ground_truth` column (or `answer` for bank rows) and `**kwargs`.
- **Return value.** They return one float per completion, or `None` when a row has no ground truth.
- **Logging.** They call `log_metric` and `log_extra` when TRL passes them.

### verl

```bash
vietquant training integrate verl fin-rl --out verl-files
python -m verl.trainer.main_ppo \
  data.train_files=$PWD/fin-rl/verl/train.verl.parquet data.prompt_key=prompt \
  reward.custom_reward_function.path=$PWD/verl-files/vq_reward.py \
  reward.custom_reward_function.name=compute_score \
  algorithm.adv_estimator=grpo actor_rollout_ref.rollout.n=8 ...
```

- **The reward function.** `compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs)` returns a float. `compute_score_detailed` returns a dict with `score` plus the parts that verl logs.
- **Config keys.** Older verl versions use the top-level `custom_reward_function.path` and `.name`. Pin your verl version: its reward and agent-loop modules are still changing.

### OpenRLHF

```bash
vietquant training reward-server --port 5000 --compliance-weight 0.5 --percent stated
# in the OpenRLHF launch: --reward.remote_url http://127.0.0.1:5000/get_reward --data.label_key ground_truth
```

- **Protocol.** `POST /get_reward` takes OpenRLHF's body (`query`, `prompts`, `labels`) and returns `rewards`, `scores` and `extra_logs`. The label column holds the Target or Answer JSON.
- **Cutting the response.** The response is cut out of the decoded `query` by the chat template's assistant header. ChatML, Llama 3, Zephyr, Gemma and Llama 2 are recognised; pass `--marker` for another template.
- **Safety.** The server binds 127.0.0.1, caps the body size (`--max-bytes`, answered 413), and requires a bearer token when `--token` or `VIETQUANT_REWARD_TOKEN` is set. OpenRLHF's own client sends no token, so use one only behind a proxy that adds it.
- **Health.** `GET /health` answers without a token.
- **Without a server.** `training integrate openrlhf` writes a `reward_func` file, which `--reward.remote_url` also accepts.

### `verifiers` (Prime Intellect)

```bash
vietquant training integrate verifiers fin-rl --out envs --name vq-fin
uv pip install -e envs/vq-fin
prime eval vq-fin
```

The generated package uses the `verifiers` v1 API (0.4.x: a `Taskset` of `Task` objects with an `@vf.reward` method). Its reward calls `vietquant.training.rewards`. The older API (`SingleTurnEnv`, `Rubric`, `load_environment`) was removed in `verifiers` 0.4.0.

### LLaMA-Factory and Axolotl

```bash
vietquant training integrate llamafactory quant-data     # writes dataset_info.json (+ converted dpo/kto copies)
vietquant training integrate axolotl quant-data --out axolotl-files   # datasets YAML, converted files, vq_rewards.py
```

- **LLaMA-Factory.** It reads `dataset_info.json` from its `dataset_dir`; point that at the dataset directory.
- **Converted copies.** Both frameworks want single-message `chosen` and `rejected` fields and a KTO tag. VietQuant's files list messages, so converted copies are written next to the entries.
- **RLVR.** LLaMA-Factory trains on demonstrations and preferences only, so RLVR files get no entry there. Axolotl's GRPO snippet references `vq_rewards.py`.

## 3. Rejection sampling (STaR, RFT, on-policy DPO)

Without a GPU cluster, the cheapest on-policy method is to sample your own model and keep what the reward accepts:

```bash
export VIETQUANT_LLM_BASE_URL=http://127.0.0.1:8000/v1
vietquant training rft fin-rl/rlvr/train.rlvr.jsonl --model my-checkpoint \
  --n 8 --temperature 0.8 --keep 1 --pairs 1 --cache rft-cache.jsonl --out rft
```

- `rft/sft/train.chat.jsonl` holds prompts with an accepted completion: `--keep` per prompt, distinct texts, those that show working before the final answer first, then those nearest the median accepted length. Picking the shortest would teach the model to guess a bare number.
- `rft/dpo/train.dpo.jsonl` holds TRL conversational pairs: an accepted completion as `chosen`, a rejected one as `rejected`.
- `stats.json` records the selection rule and, per benchmark, the acceptance rate, pass@n (the share of prompts with at least one accepted sample; prompts whose request failed are counted apart), the samples that were cut off and the rows written.

Every kept text is a model sample, and every accept or reject is a scorer verdict. Prompts the model never solves yield no SFT row. A sample that was cut off at `--max-tokens` goes into neither file, even when it holds the right answer: it would teach the model to stop in the middle of a sentence.

## 4. Evaluate, compare, gate

```bash
vietquant evals run --suite quant-core --model base  --n 4 --out eval/base
vietquant evals run --suite quant-core --model tuned --n 4 --out eval/tuned
vietquant evals compare eval/base/financemath.json eval/tuned/financemath.json
vietquant evals gate rules.json eval/tuned/*.json        # exit 1 on a regression
vietquant evals sweep checkpoints.json --suite finance-core --out sweep/
```

See [evals](evals.md) for the metrics (pass@k, maj@n, cluster-bootstrap intervals), the gate rules and the sweep file. Training data comes from train splits and evaluation from the eval splits, decontaminated as above. The held-out exercise bank (`vietquant-bank-heldout-v2`) poses only problems of the held-out input partition, which no training recipe draws; it shares every family with the bank, so it measures in-domain skill. The legacy `vietquant-bank-heldout` used held-out seeds only and repeats training problems of small generators.

## A measured loop on one machine

<!-- loop-run:start -->
One round of the loop above, measured on 2026-12-04 on an Apple silicon Mac with Qwen2.5-0.5B-Instruct (mlx-lm 0.32.2):

1. `training from-evals --suite tatqa --against finance-core --limit 300`: 300 TAT-QA train prompts, none dropped by decontamination.
2. `training rft ... --n 4 --temperature 0.8`: 1,200 samples, 34.2% accepted, 43.0% of prompts solved at least once (pass@4), 129 SFT rows and 48 DPO pairs.
3. LoRA SFT on the 117 training rows (12 held for validation) with `mlx_lm lora`: 300 steps, batch 1, learning rate 2e-5, 16 layers, loss on the answer only.
4. `evals run tatqa --limit 200` on the base model and on the tuned adapter, then `evals compare`:

```text
## tatqa: qwen2.5-0.5b (A) vs qwen2.5-0.5b+rft-lora (B)

- shared items: 200
- A 42.0%, B 41.9%
- B - A = -0.0 pts (95% CI -4.2 to +3.8), not significant
- share of resamples where B > A: 49.5%
```

One round on 117 self-generated examples did not move TAT-QA. That is the expected size of effect, and the paired test says so instead of reading a 0.1-point change as a result. Gains need more rounds, more prompts, a larger model or RL against the same reward. The loop and the measurement are what this section shows; a GPU trainer (TRL, verl, OpenRLHF) slots in at step 3.

The first LoRA attempt, at batch size 4 and 2,048 tokens, ran out of GPU memory on TAT-QA's long table prompts; batch size 1 with `--grad-checkpoint` fit.
<!-- loop-run:end -->

## Limits

- **No trainer here.** VietQuant writes data, rewards and evaluations. The framework adapters follow each framework's documented interface at the versions named above. The reward functions, the reward server and the generated `verifiers` package were run; full TRL, verl, OpenRLHF, LLaMA-Factory and Axolotl training jobs were not run here.
- **Rule rewards check the final answer, not the reasoning.** RL against them can reward right answers reached by wrong steps. Inspect samples and track a judge-scored benchmark too. The compliance penalty matches advice phrases; it does not judge whether reasoning is sound.
- **Non-commercial data.** Training on it is your decision, and `--allow-noncommercial` records it in the card.
- **Public test sets** may already be in a base model's pre-training data. Decontamination protects only against your own training data.
