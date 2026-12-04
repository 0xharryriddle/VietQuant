"""OpenRLHF: the remote-reward JSON contract and the ``reward_func`` file.

OpenRLHF's rollout client posts to ``--reward.remote_url http://host:port/get_reward`` (one
query per call during rollouts)::

    {"query": ["<decoded prompt + response, special tokens kept>"],
     "prompts": ["<raw prompt>"], "labels": ["<value of --data.label_key>"]}

and reads::

    {"rewards": [1.0], "scores": [1.0], "extra_logs": {"acc": [1.0]}}

``rewards`` drive the advantage, ``scores`` (0-1) drive dynamic filtering, ``extra_logs`` go to
wandb.  :func:`score_request` implements that contract; :mod:`vietquant.training.reward_server`
serves it over HTTP, and :func:`write_reward_func_file` writes the alternative the CLI also
accepts: point ``--reward.remote_url`` at a ``.py`` file defining ``reward_func(queries,
prompts, labels, **kwargs)`` that returns tensors.

Label column: put a Target or Answer JSON (the ``ground_truth`` of a VietQuant row) in the
column named by ``--data.label_key``.  The ``query`` holds the whole decoded sequence, so
:func:`extract_response` cuts the response out of it (see its docstring for the limits).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vietquant.training.rewards import RewardConfig, RewardError, breakdown

__all__ = ["extract_response", "score_request", "write_reward_func_file"]

# Text after which the assistant turn starts, in common chat templates (last match wins).
_ASSISTANT_MARKERS = (
    "<|im_start|>assistant",
    "<|start_header_id|>assistant<|end_header_id|>",
    "<|assistant|>",
    "<start_of_turn>model",
    "[/INST]",
)
_SPECIAL_TAIL = re.compile(
    r"(?:<\|[^|<>]{1,40}\|>|</s>|<eos>|<pad>|<end_of_turn>|<｜[^<>]{1,40}｜>)\Z"
)


def extract_response(query: str, prompt: str | None = None, *, marker: str | None = None) -> str:
    """The model's response inside a decoded ``query``.

    Order: text after the last ``marker`` (your template's assistant header) if given; else after
    the raw ``prompt`` when it occurs in the query; then after the last known assistant header
    (ChatML, Llama 3, Zephyr, Gemma, Llama 2); finally trailing special tokens are removed.  A
    template that is none of those needs ``marker``.  Reasoning blocks are removed later by the
    grader.
    """
    text = query
    if marker and marker in text:
        text = text.rsplit(marker, 1)[1]
    else:
        if prompt:
            position = text.find(prompt)
            if position >= 0:
                text = text[position + len(prompt) :]
        best = max(((text.rfind(m), m) for m in _ASSISTANT_MARKERS), default=(-1, ""))
        if best[0] >= 0:
            text = text[best[0] + len(best[1]) :]
    text = text.rstrip()
    while match := _SPECIAL_TAIL.search(text):
        text = text[: match.start()].rstrip()
    return text.lstrip()


def _as_list(value: Any, name: str) -> list[Any]:
    if value is None:
        raise RewardError(f"{name!r} is required")
    if isinstance(value, (str, Mapping)):
        return [value]
    if isinstance(value, Sequence):
        return list(value)
    raise RewardError(f"{name!r} must be a list")


def score_request(
    payload: Mapping[str, Any],
    *,
    config: RewardConfig | None = None,
    marker: str | None = None,
) -> dict[str, Any]:
    """The OpenRLHF response for a request ``payload``: ``rewards``, ``scores`` (clamped to
    [0, 1]) and ``extra_logs`` (``acc`` and ``format``, one value per query).  Raises
    :class:`~vietquant.training.rewards.RewardError` for a malformed request or label."""
    queries = _as_list(payload.get("query"), "query")
    labels = _as_list(payload.get("labels"), "labels")
    prompts = payload.get("prompts")
    prompts = [None] * len(queries) if prompts is None else _as_list(prompts, "prompts")
    if not (len(queries) == len(labels) == len(prompts)):
        raise RewardError("query, prompts and labels must have the same length")
    rewards, scores, acc, fmt = [], [], [], []
    for index, (query, prompt, label) in enumerate(zip(queries, prompts, labels, strict=True)):
        if not isinstance(query, str):
            raise RewardError(f"query[{index}] must be a string")
        try:
            parts = breakdown(extract_response(query, prompt, marker=marker), label, config)
        except RewardError as exc:
            raise RewardError(f"labels[{index}]: {exc}") from None
        rewards.append(parts.total)
        scores.append(min(1.0, max(0.0, parts.total)))
        acc.append(parts.correct)
        fmt.append(parts.format)
    return {"rewards": rewards, "scores": scores, "extra_logs": {"acc": acc, "format": fmt}}


_FUNC_FILE = '''"""OpenRLHF reward function for VietQuant data (`vietquant training integrate`).

Use: --reward.remote_url /abs/path/to/this_file.py --data.label_key ground_truth
"""

import torch

from vietquant.training.integrations.openrlhf import score_request


def reward_func(queries, prompts, labels, **kwargs):
    request = {{"query": queries, "prompts": prompts, "labels": labels}}
    result = score_request(request, marker={marker!r})
    rewards = torch.tensor(result["rewards"], dtype=torch.float32)
    scores = torch.tensor(result["scores"], dtype=torch.float32)
    return {{
        "rewards": rewards,
        "scores": scores,
        "extra_logs": {{"acc": sum(result["extra_logs"]["acc"]) / len(queries)}},
    }}
'''


def write_reward_func_file(path: Path, *, marker: str | None = None) -> Path:
    """Write the ``reward_func`` file for ``--reward.remote_url <file>.py``; returns its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_FUNC_FILE.format(marker=marker), encoding="utf-8")
    return path.resolve()
