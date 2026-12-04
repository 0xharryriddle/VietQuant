"""TRL (Hugging Face): reward functions for ``GRPOTrainer`` and ``RLOOTrainer``, and dataset rows.

TRL calls each reward function with keyword arguments: ``prompts``, ``completions`` (strings,
or lists of messages in conversational format), ``completion_ids``, ``trainer_state``, the
``log_extra(column, values)`` and ``log_metric(name, value)`` callbacks, and every dataset
column except ``prompt`` by name.  A function returns one float per completion, or ``None``
for a sample it does not apply to.  Rewards of several functions are summed or weighted by
``reward_weights``.

::

    from vietquant.training.integrations.trl import vietquant_reward, vietquant_format_reward

    trainer = GRPOTrainer(
        model=...,
        reward_funcs=[vietquant_reward, vietquant_format_reward],
        args=GRPOConfig(reward_weights=[1.0, 0.1]),
        train_dataset=ds,   # rows from `vietquant training from-evals --format trl`
    )

The ground truth is read from the ``ground_truth`` column (a Target or Answer JSON), or from
``answer`` when the dataset is a bank ``rlvr`` file.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from vietquant.training.rewards import (
    RewardConfig,
    RewardError,
    breakdown,
    format_ok,
    length_penalty,
)

__all__ = [
    "make_format_reward",
    "make_length_penalty",
    "make_reward_func",
    "trl_row",
    "vietquant_format_reward",
    "vietquant_reward",
    "write_example",
]

RewardFunc = Callable[..., "list[float | None]"]


def _truth_column(ground_truth: Sequence[Any] | None, kwargs: Mapping[str, Any]) -> Sequence[Any]:
    if ground_truth is None:
        ground_truth = kwargs.get("answer")
    if ground_truth is None:
        raise RewardError("the dataset needs a ground_truth column (or answer for bank rows)")
    return ground_truth


def _log(kwargs: Mapping[str, Any], columns: Mapping[str, list[Any]]) -> None:
    log_extra = kwargs.get("log_extra")
    log_metric = kwargs.get("log_metric")
    for name, values in columns.items():
        if log_extra is not None:
            log_extra(name, values)
        if log_metric is not None:
            present = [v for v in values if v is not None]
            if present:
                log_metric(f"vietquant/{name}_mean", sum(present) / len(present))


def make_reward_func(
    config: RewardConfig | None = None, *, name: str = "vietquant_reward"
) -> RewardFunc:
    """A TRL reward function grading against the ``ground_truth`` column.

    A ``None`` or empty ground truth gives ``None`` (the trainer ignores the sample); a malformed
    one raises, so a broken dataset fails loudly instead of training on zeros.  With
    ``log_extra`` / ``log_metric`` the function logs the ``correct`` and ``format`` parts.
    """

    def reward_func(
        completions: Sequence[Any], ground_truth: Sequence[Any] | None = None, **kwargs: Any
    ) -> list[float | None]:
        truths = _truth_column(ground_truth, kwargs)
        if len(truths) != len(completions):
            raise RewardError("ground_truth and completions differ in length")
        out: list[float | None] = []
        correct: list[float | None] = []
        formats: list[float | None] = []
        for completion, truth in zip(completions, truths, strict=True):
            if truth is None or truth == "":
                out.append(None)
                correct.append(None)
                formats.append(None)
                continue
            parts = breakdown(completion, truth, config)
            out.append(parts.total)
            correct.append(parts.correct)
            formats.append(parts.format)
        _log(kwargs, {"correct": correct, "format": formats})
        return out

    reward_func.__name__ = name
    reward_func.__qualname__ = name
    return reward_func


def make_format_reward(*, name: str = "vietquant_format_reward") -> RewardFunc:
    """1.0 for a completion with a readable final answer, else 0.0; needs no ground truth."""

    def format_func(completions: Sequence[Any], **kwargs: Any) -> list[float | None]:
        return [float(format_ok(c)) for c in completions]

    format_func.__name__ = name
    format_func.__qualname__ = name
    return format_func


def make_length_penalty(
    *, target: int, limit: int, name: str = "vietquant_length_penalty"
) -> RewardFunc:
    """Reward in [-1, 0]: 0 up to ``target`` words, -1 at ``limit`` words (add it to the
    correctness reward with a positive ``reward_weights`` entry)."""

    def penalty_func(completions: Sequence[Any], **kwargs: Any) -> list[float | None]:
        return [-length_penalty(c, target=target, limit=limit) for c in completions]

    penalty_func.__name__ = name
    penalty_func.__qualname__ = name
    return penalty_func


vietquant_reward = make_reward_func()
vietquant_format_reward = make_format_reward()


def trl_row(
    prompt: Sequence[Mapping[str, str]],
    target: Mapping[str, Any],
    *,
    id: str,
    benchmark: str,
    split: str,
    license: str,
    lang: str = "en",
    question: str | None = None,
) -> dict[str, Any]:
    """A prompt-only GRPO/RLOO row: conversational ``prompt`` plus the columns the reward
    function receives (``ground_truth`` is the Target as JSON text).  ``question`` (the
    prompt without its context) is kept for decontamination."""
    row = {
        "id": id,
        "prompt": [dict(m) for m in prompt],
        "ground_truth": json.dumps(target, ensure_ascii=False, sort_keys=True),
        "benchmark": benchmark,
        "split": split,
        "license": license,
        "lang": lang,
    }
    if question is not None:
        row["question"] = question
    return row


_EXAMPLE = '''"""GRPO with VietQuant rewards (generated by `vietquant training integrate trl`).

Fill in the model; needs `pip install trl datasets`.
"""

from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

from vietquant.training.integrations.trl import vietquant_format_reward, vietquant_reward

dataset = load_dataset("json", data_files={train_file!r}, split="train")

trainer = GRPOTrainer(
    model="<model id or path>",
    reward_funcs=[vietquant_reward, vietquant_format_reward],
    args=GRPOConfig(output_dir="grpo-out", reward_weights=[1.0, 0.1], num_generations=8),
    train_dataset=dataset,
)
trainer.train()
'''


def write_example(path: Path, train_file: Path) -> Path:
    """Write a minimal ``GRPOTrainer`` script reading ``train_file`` (a ``trl``-format JSONL)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_EXAMPLE.format(train_file=str(train_file)), encoding="utf-8")
    return path
