"""Fine-tune a small open model on the VietQuant exercise bank with MLX, then measure it.

Runs on Apple silicon with ``mlx-lm`` installed in a separate environment (it is not a VietQuant
dependency).  Steps, each skippable:

1. ``data``: build the SFT split with ``vietquant training build`` and write MLX chat JSONL.
2. ``train``: LoRA fine-tune with ``python -m mlx_lm lora``.
3. ``eval``: answer held-out exercises (problems of the held-out input partition, which no
   training recipe draws) with the base model and the adapter, grade every response with
   ``vietquant.training.verify`` and write ``results.json`` plus the raw responses.

Usage (from the repository root)::

    ~/vq-ft/.venv/bin/python examples/training/finetune_mlx.py --work ~/vq-ft --steps all

The grader reads only the final answer line (scorer policy ``answer/2``, recorded in the
results); scores are exact-match accuracy within each answer's tolerance.  The numbers reported
in docs/finetune.md come from an earlier version of this script, which drew the evaluation
problems from a disjoint seed range and graded them under ``answer/1``; that seed range repeats
some training problems of small generators (``vietquant training overlap`` counts them).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vietquant.training import tasks, verify  # noqa: E402
from vietquant.training.build import build, parse_recipe  # noqa: E402
from vietquant.training.identity import HELDOUT_POLICY  # noqa: E402

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
TRAIN_RECIPE = {
    "name": "vietquant-exercises-sft",
    "seed": 7,
    "langs": ["vi", "en"],
    "splits": {"validation": 0.03, "test": 0.0},
    "sft": {"n": 4000, "reasoning": True, "formats": ["chat"]},
}
EVAL_BASE_SEED = 900  # held-out problems are searched from this seed on
EVAL_PER_GENERATOR = 2


def step_data(work: Path) -> None:
    out = work / "ds"
    build(parse_recipe(TRAIN_RECIPE), out, force=True)
    data = work / "data"
    data.mkdir(parents=True, exist_ok=True)
    for src, dst in (("train", "train"), ("validation", "valid")):
        rows = (out / "sft" / f"{src}.chat.jsonl").read_text(encoding="utf-8").splitlines()
        with (data / f"{dst}.jsonl").open("w", encoding="utf-8") as handle:
            for line in rows:
                handle.write(json.dumps({"messages": json.loads(line)["messages"]}) + "\n")
        print(f"{dst}: {len(rows)} rows")


def step_train(work: Path, iters: int) -> None:
    cmd = [
        sys.executable, "-m", "mlx_lm", "lora",
        "--model", BASE, "--train", "--data", str(work / "data"),
        "--adapter-path", str(work / "adapters"),
        "--iters", str(iters), "--batch-size", "8", "--num-layers", "16",
        "--learning-rate", "1e-4", "--max-seq-length", "1024",
        "--steps-per-report", "50", "--steps-per-eval", "200", "--save-every", "500",
        "--mask-prompt", "--seed", "0",
    ]  # fmt: skip
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def _user_text(messages: list[dict]) -> str:
    return next(m["content"] for m in messages if m["role"] == "user")


def eval_set(work: Path) -> tuple[list, int]:
    """Held-out exercises (the held-out input partition), minus any whose prompt text also
    occurs in the training split (none: the partition keeps them apart; the count is a check)."""
    with (work / "data" / "train.jsonl").open(encoding="utf-8") as handle:
        seen = {_user_text(json.loads(line)["messages"]) for line in handle}
    examples = [
        example
        for generator in tasks.list_generators()
        for example in tasks.generate_heldout(
            generator.name, count=EVAL_PER_GENERATOR, base_seed=EVAL_BASE_SEED
        )
    ]
    kept = [e for e in examples if _user_text(e.prompt_messages()) not in seen]
    return kept, len(examples) - len(kept)


def _answer(model, tokenizer, example, max_tokens: int) -> str:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    prompt = tokenizer.apply_chat_template(
        example.prompt_messages(), add_generation_prompt=True, tokenize=False
    )
    return generate(
        model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(temp=0.0)
    )


def _ci(scores: list[float], seed: int = 0, n_boot: int = 2000) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(scores)
    means = sorted(sum(rng.choice(scores) for _ in range(k)) / k for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def step_eval(work: Path, max_tokens: int, label: str, adapter: Path | None) -> dict:
    from mlx_lm import load

    model, tokenizer = load(BASE, adapter_path=str(adapter) if adapter else None)
    examples, dropped = eval_set(work)
    rows, scores = [], []
    by_domain: dict[str, list[float]] = {}
    by_lang: dict[str, list[float]] = {}
    started = time.perf_counter()
    for i, example in enumerate(examples, 1):
        response = _answer(model, tokenizer, example, max_tokens)
        score = verify.score(example.answer, response, policy=verify.DEFAULT_POLICY)
        scores.append(score)
        by_domain.setdefault(example.domain, []).append(score)
        by_lang.setdefault(example.lang, []).append(score)
        rows.append({"id": example.id, "task": example.task, "response": response, "score": score})
        if i % 50 == 0:
            print(f"{label}: {i}/{len(examples)} mean {sum(scores) / len(scores):.3f}")
    lo, hi = _ci(scores)
    result = {
        "label": label,
        "base_model": BASE,
        "adapter": str(adapter) if adapter else None,
        "n": len(scores),
        "dropped_seen_in_training": dropped,
        "accuracy": sum(scores) / len(scores),
        "ci95": [lo, hi],
        "by_domain": {k: sum(v) / len(v) for k, v in sorted(by_domain.items())},
        "by_lang": {k: sum(v) / len(v) for k, v in sorted(by_lang.items())},
        "eval_base_seed": EVAL_BASE_SEED,
        "heldout_policy": HELDOUT_POLICY,
        "scorer_policy": verify.DEFAULT_POLICY,
        "max_tokens": max_tokens,
        "seconds": round(time.perf_counter() - started, 1),
    }
    (work / f"responses-{label}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in result.items() if k != "by_domain"}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--steps", default="all", help="comma list of data,train,eval or all")
    parser.add_argument("--iters", type=int, default=1500)
    parser.add_argument("--max-tokens", type=int, default=400)
    args = parser.parse_args()
    steps = {"data", "train", "eval"} if args.steps == "all" else set(args.steps.split(","))
    work = args.work.expanduser()
    work.mkdir(parents=True, exist_ok=True)
    if "data" in steps:
        step_data(work)
    if "train" in steps:
        step_train(work, args.iters)
    if "eval" in steps:
        results = [
            step_eval(work, args.max_tokens, "base", None),
            step_eval(work, args.max_tokens, "lora", work / "adapters"),
        ]
        out = {"results": results, "delta": results[1]["accuracy"] - results[0]["accuracy"]}
        assert math.isfinite(out["delta"])
        (work / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"accuracy base {results[0]['accuracy']:.3f} -> lora {results[1]['accuracy']:.3f}")


if __name__ == "__main__":
    main()
