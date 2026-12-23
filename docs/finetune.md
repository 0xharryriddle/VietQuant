# Fine-tuning a small model on the exercise bank

VietQuant ships the data side of a small domain model: the exercise bank and its grader
([training data](training-data.md)), the benchmark ([evalbench](evalbench.md)) and the
publishing path ([publishing](publishing.md)). `examples/training/finetune_mlx.py` closes the
loop on one machine: it builds the SFT split, LoRA-tunes an open model with
[MLX](https://github.com/ml-explore/mlx-lm) and grades the base model and the tuned model on
held-out exercises with `vietquant.training.verify`.

MLX runs on Apple silicon only and is not a VietQuant dependency. Install it in its own
environment:

```bash
uv venv --python 3.11 ~/vq-ft/.venv
uv pip install --python ~/vq-ft/.venv/bin/python mlx-lm
~/vq-ft/.venv/bin/python examples/training/finetune_mlx.py --work ~/vq-ft --steps all
```

`--steps data,train,eval` runs any subset; `--iters` sets the LoRA steps (default 1,500).

## What the script does

| Step | Detail |
| --- | --- |
| data | `training build` with seed 7, 4,000 problems in Vietnamese and English, worked solutions, chat format: 7,790 train and 210 validation rows |
| train | `mlx_lm lora` on `Qwen/Qwen2.5-0.5B-Instruct`: 16 layers, batch 8, learning rate 1e-4, 1,500 steps, loss on the answer only (`--mask-prompt`), seed 0 |
| eval | two problems per generator from the held-out input partition, found from seed 900 on (`training.tasks.generate_heldout`: no training recipe draws them), both languages; a prompt-text check against the training split stays as a guard (`dropped_seen_in_training`); greedy decoding, 400 new tokens; every response graded by `training.verify.score` under scorer policy `answer/2`, which the summary records |

## Result of one run

Measured on 2026-12-03 on an Apple silicon Mac (MLX 0.32 via `mlx-lm` 0.32.2). Training took
47 minutes; validation loss fell from 2.143 to 0.204.

| Model | Held-out problems | Accuracy | 95% bootstrap interval | Ends with a gradable answer line |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | 170 | 0.0% | 0.0% to 0.0% | 63 of 170 |
| + VietQuant LoRA | 170 | 5.9% | 2.4% to 9.4% | 170 of 170 |

26 of the 196 generated problems were dropped because the same prompt text was in the training
split. This run predates the held-out input partition: its evaluation drew seed-900 problems
and dropped prompt-text repeats, and it was graded on the final answer line (policy `answer/1`).
The current script draws held-out problems instead, so its numbers are not comparable with
these.

How to read this:

- **The tuning taught the format and the conventions, not the arithmetic.** Every tuned answer
  shows its steps and ends with the required answer line, and it names the right rule (for
  example the ±7% HOSE band and the 100-dong tick). The numbers in those steps are often
  wrong: a 0.5-billion-parameter model does not multiply reliably.
- **The base model is not scoring zero for format alone.** 63 of its answers end with a
  gradable line, and all 63 are wrong.
- **The 10 correct answers** are 4 of 30 Vietnamese market-rule problems, 2 of 4 execution,
  2 of 8 fund and 2 of 44 risk problems; derivatives, returns, portfolio, sizing and
  statistics stay at zero.
- One run, one seed. The interval covers sampling of problems, not training noise.

The practical design that follows: a small model plans and explains, and the numbers come from
VietQuant tools (`vietquant ask`, the MCP server). Measure any model, tuned or not, with
`vietquant evalbench` before using it.

No tuned weights are published with VietQuant. To publish your own adapter or dataset, see
[publishing](publishing.md); describe it with the numbers you measured.
