"""One reward core for every post-training framework.

:func:`reward` grades a completion against a *ground truth* and returns a float in [0, 1]
(plus the optional shaping below).  The ground truth is whichever of two JSON shapes a dataset
carries, detected by its keys:

* a **Target** from :mod:`vietquant.evals` (``{"scorer": ..., "value": ..., ...}``): graded by
  the named scorer, so every benchmark scorer works as a reward;
* an **Answer** from the synthetic bank (``{"type": "number", "value": ...}``): graded by
  :func:`vietquant.training.verify.check`, the same grader ``vietquant training score`` uses.

It may be a JSON string (a dataset column), a dict, or a ``Target`` / ``Answer`` object.  The
completion is a string or a chat completion (a list of messages, as TRL passes it); reasoning
blocks are removed before grading, exactly as in the evaluation harness.

Shaping is opt-in through :class:`RewardConfig`: ``format_weight`` adds a bonus for a readable
final answer, ``length_weight`` subtracts a penalty that grows from 0 at ``length_target`` words
to 1 at ``length_limit`` words.  :func:`breakdown` returns every part for logging.

Nothing here imports :mod:`vietquant.evals` until a reward is computed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

__all__ = [
    "RewardBreakdown",
    "RewardConfig",
    "RewardError",
    "breakdown",
    "completion_text",
    "format_ok",
    "length_penalty",
    "parse_ground_truth",
    "reward",
]


class RewardError(ValueError):
    """The ground truth is missing or malformed, or its scorer cannot run as a reward."""


@dataclass(frozen=True)
class RewardConfig:
    """Opt-in shaping on top of correctness (the default adds nothing)."""

    format_weight: float = 0.0
    length_weight: float = 0.0
    length_target: int = 0
    length_limit: int = 0

    def __post_init__(self) -> None:
        if self.format_weight < 0 or self.length_weight < 0:
            raise RewardError("format_weight and length_weight must be >= 0")
        if self.length_weight and not 0 <= self.length_target < self.length_limit:
            raise RewardError("a length penalty needs 0 <= length_target < length_limit")

    @property
    def shaped(self) -> bool:
        return bool(self.format_weight or self.length_weight)


@dataclass(frozen=True)
class RewardBreakdown:
    """The parts of one reward: ``total = correct + format_weight * format - length_weight *
    length_penalty``.  ``read`` is what the scorer extracted from the completion."""

    total: float
    correct: float
    format: float
    length_penalty: float
    scorer: str
    read: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------- completion handling


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):  # OpenAI content parts
        return "".join(
            str(p.get("text", "")) for p in content if isinstance(p, Mapping) and "text" in p
        )
    return "" if content is None else str(content)


def completion_text(completion: Any) -> str:
    """The text of a completion: a string, one message, or the last assistant message of a
    conversational completion (TRL passes ``[{"role": "assistant", "content": ...}]``)."""
    if completion is None:
        return ""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Mapping):
        return _content_text(completion.get("content"))
    if isinstance(completion, Sequence):
        messages = [m for m in completion if isinstance(m, Mapping)]
        for message in reversed(messages):
            if message.get("role", "assistant") == "assistant":
                return _content_text(message.get("content"))
        return _content_text(messages[-1].get("content")) if messages else ""
    raise RewardError(f"unsupported completion type {type(completion).__name__}")


_MARKER = re.compile(
    r"(?:final answer|đáp án(?: cuối cùng)?)\s*[:：]|<answer>.*?</answer>|\\boxed\{", re.I | re.S
)


def format_ok(completion: Any) -> bool:
    """True when the completion states a final answer in a form the graders read: a
    ``Final answer:`` / ``Đáp án:`` line, an ``<answer>`` span or ``\\boxed{}``, outside any
    reasoning block (an unclosed ``<think>`` hides everything after it)."""
    from vietquant.evals.core import strip_reasoning

    text = strip_reasoning(completion_text(completion))
    if "<think>" in text:
        return False
    return _MARKER.search(text) is not None


def length_penalty(completion: Any, *, target: int, limit: int) -> float:
    """0 up to ``target`` words, rising linearly to 1 at ``limit`` words and beyond."""
    if not 0 <= target < limit:
        raise RewardError("length penalty needs 0 <= target < limit")
    words = len(completion_text(completion).split())
    if words <= target:
        return 0.0
    return min(1.0, (words - target) / (limit - target))


# ---------------------------------------------------------------------- ground truth


def _to_target(raw: Mapping[str, Any]) -> Any:
    from vietquant.evals.core import EvalError, Target

    if "scorer" in raw:
        try:
            return Target.from_dict(raw)
        except (EvalError, TypeError, ValueError) as exc:
            raise RewardError(f"invalid Target: {exc}") from None
    if "type" in raw and "value" in raw:
        return Target("answer", dict(raw))
    raise RewardError("ground truth is neither a Target (key 'scorer') nor an Answer (key 'type')")


@lru_cache(maxsize=8192)
def _from_json(text: str) -> Any:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        raise RewardError("ground truth is not valid JSON") from None
    if not isinstance(raw, Mapping):
        raise RewardError("ground truth JSON must be an object")
    return _to_target(raw)


def parse_ground_truth(ground_truth: Any) -> Any:
    """The :class:`vietquant.evals.core.Target` a ground truth stands for (see module doc)."""
    from vietquant.evals.core import Target
    from vietquant.training.records import Answer

    if isinstance(ground_truth, Target):
        return ground_truth
    if isinstance(ground_truth, Answer):
        return Target("answer", ground_truth.to_dict())
    if isinstance(ground_truth, str):
        return _from_json(ground_truth)
    if isinstance(ground_truth, Mapping):
        return _to_target(ground_truth)
    raise RewardError(f"unsupported ground truth type {type(ground_truth).__name__}")


def _grade(target: Any, text: str) -> Any:
    from vietquant.evals import core

    try:
        return core.score(target, text)  # imports a scorer's module on first use
    except (core.EvalError, TypeError, KeyError, ValueError) as exc:
        raise RewardError(f"scorer {target.scorer!r} failed: {exc}") from None


# ---------------------------------------------------------------------- the reward


def breakdown(
    completion: Any, ground_truth: Any, config: RewardConfig | None = None
) -> RewardBreakdown:
    """Grade ``completion`` and report every part of the reward."""
    config = config or RewardConfig()
    target = parse_ground_truth(ground_truth)
    graded = _grade(target, completion_text(completion))
    fmt = float(format_ok(completion))
    penalty = (
        length_penalty(completion, target=config.length_target, limit=config.length_limit)
        if config.length_weight
        else 0.0
    )
    total = graded.value + config.format_weight * fmt - config.length_weight * penalty
    return RewardBreakdown(total, graded.value, fmt, penalty, target.scorer, graded.read)


def reward(completion: Any, ground_truth: Any, config: RewardConfig | None = None) -> float:
    """The reward of one completion: correctness in [0, 1], plus ``config`` shaping if given."""
    if config is None or not config.shaped:
        target = parse_ground_truth(ground_truth)
        return float(_grade(target, completion_text(completion)).value)
    return breakdown(completion, ground_truth, config).total
