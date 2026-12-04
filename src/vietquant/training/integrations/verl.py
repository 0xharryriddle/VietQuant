"""verl: a ``compute_score`` custom reward, verl-schema rows, and the config keys to wire them.

verl reads a parquet (or JSONL through ``datasets``) with five fields per row: ``data_source``,
``prompt`` (a chat list), ``ability``, ``reward_model`` (``{"style": "rule", "ground_truth":
...}``) and ``extra_info``.  The reward function is called as ``compute_score(data_source,
solution_str, ground_truth, extra_info=None)``; newer verl versions also pass keyword extras
(``reward_router_address``, ``reward_model_tokenizer``), which :func:`compute_score` accepts and
ignores.  It returns a float, or a dict with a ``score`` key plus extra fields that verl logs.

Config (verl ``main_ppo``)::

    # current verl (verl-project/verl): reward settings live under ``reward``
    reward.custom_reward_function.path=/abs/vq_reward.py
    reward.custom_reward_function.name=compute_score
    # older verl: top-level keys
    custom_reward_function.path=/abs/vq_reward.py
    custom_reward_function.name=compute_score
    # data
    data.train_files=/abs/verl/train.verl.parquet   data.prompt_key=prompt
    algorithm.adv_estimator=grpo   actor_rollout_ref.rollout.n=8

:func:`write_reward_file` writes ``vq_reward.py`` (verl loads the function from a file path).
Pin your verl version: its reward and agent-loop modules are still moving.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vietquant.training.rewards import RewardConfig, breakdown, reward

__all__ = [
    "CONFIG_KEYS_CURRENT",
    "CONFIG_KEYS_LEGACY",
    "compute_score",
    "compute_score_detailed",
    "verl_row",
    "write_reward_file",
]

CONFIG_KEYS_CURRENT = (
    "reward.custom_reward_function.path={path}",
    "reward.custom_reward_function.name={name}",
)
CONFIG_KEYS_LEGACY = (
    "custom_reward_function.path={path}",
    "custom_reward_function.name={name}",
)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> float:
    """verl custom reward: correctness in [0, 1] of ``solution_str`` against ``ground_truth``
    (a Target or Answer JSON, i.e. ``reward_model.ground_truth``)."""
    return reward(solution_str, ground_truth)


def compute_score_detailed(
    data_source: str,
    solution_str: str,
    ground_truth: Any,
    extra_info: Mapping[str, Any] | None = None,
    config: RewardConfig | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Like :func:`compute_score` but returns ``{"score", "correct", "format", "length_penalty"}``
    so verl logs the parts.  Every call returns the same keys, as verl requires."""
    parts = breakdown(solution_str, ground_truth, config)
    return {
        "score": parts.total,
        "correct": parts.correct,
        "format": parts.format,
        "length_penalty": parts.length_penalty,
    }


_REWARD_FILE = '''"""verl custom reward for VietQuant data (`vietquant training integrate verl`)."""

from vietquant.training.integrations.verl import (  # noqa: F401
    compute_score,
    compute_score_detailed,
)
'''


def write_reward_file(path: Path) -> Path:
    """Write ``vq_reward.py`` re-exporting :func:`compute_score`; returns its absolute path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_REWARD_FILE, encoding="utf-8")
    return path.resolve()


def verl_row(
    prompt: Sequence[Mapping[str, str]],
    target: Mapping[str, Any],
    *,
    id: str,
    benchmark: str,
    split: str,
    license: str,
    index: int,
    ability: str,
    lang: str = "en",
    question: str | None = None,
) -> dict[str, Any]:
    """One verl-schema row.  ``extra_info`` has the same fields in every row (verl needs a
    consistent struct); pass ``question`` for every row or none."""
    row = {
        "data_source": f"vietquant/{benchmark}",
        "prompt": [dict(m) for m in prompt],
        "ability": ability,
        "reward_model": {
            "style": "rule",
            "ground_truth": json.dumps(target, ensure_ascii=False, sort_keys=True),
        },
        "extra_info": {
            "benchmark": benchmark,
            "split": split,
            "id": id,
            "index": index,
            "license": license,
            "lang": lang,
        },
    }
    if question is not None:
        row["extra_info"]["question"] = question
    return row
