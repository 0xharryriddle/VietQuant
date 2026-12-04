"""Adapters between VietQuant training data and post-training frameworks.

=============  ==========================================================================
``trl``        GRPO / RLOO reward functions (``completions``, ``ground_truth``, ``**kwargs``)
``verl``       ``compute_score`` custom reward, verl parquet/JSONL rows, config keys
``openrlhf``   remote reward server (see :mod:`vietquant.training.reward_server`) and the
               ``reward_func`` file for ``--reward.remote_url``
``llamafactory``  ``dataset_info.json`` for a built dataset directory
``axolotl``    ``datasets:`` YAML (SFT, DPO, KTO) and a GRPO reward module
``verifiers_env``  a Prime Intellect ``verifiers`` v1 taskset package
=============  ==========================================================================

Every adapter scores through :mod:`vietquant.training.rewards`.  This module holds what they
share: finding the data files of a built dataset directory and flattening preference rows.
It imports only the standard library.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vietquant.training.records import TrainingDataError

__all__ = [
    "FRAMEWORKS",
    "DataFile",
    "dpo_flat",
    "kto_flat",
    "kto_strings",
    "scan_dataset",
    "split_system",
]

FRAMEWORKS = ("trl", "verl", "openrlhf", "llamafactory", "axolotl", "verifiers")

_NAME = re.compile(r"^(?P<split>[a-z]+)\.(?P<fmt>[a-z_]+)\.jsonl$")


@dataclass(frozen=True)
class DataFile:
    """One data file of a built dataset: ``<family>/<split>.<fmt>.jsonl``."""

    path: str  # relative to the dataset directory, POSIX separators
    family: str
    split: str
    fmt: str


def scan_dataset(dataset_dir: Path) -> list[DataFile]:
    """The ``<family>/<split>.<fmt>.jsonl`` files of a dataset directory (as built by
    ``vietquant training build`` or ``from-evals``), listed in the manifest when there is one."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise TrainingDataError(f"{dataset_dir} is not a directory")
    manifest = dataset_dir / "manifest.json"
    if manifest.is_file():
        try:
            listed = [f["path"] for f in json.loads(manifest.read_text("utf-8"))["files"]]
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            raise TrainingDataError(f"{manifest} is not a valid manifest") from None
    else:
        listed = [p.relative_to(dataset_dir).as_posix() for p in sorted(dataset_dir.rglob("*"))]
    files = []
    for rel in listed:
        parts = rel.split("/")
        match = _NAME.match(parts[-1]) if len(parts) == 2 else None
        if match:
            files.append(DataFile(rel, parts[0], match["split"], match["fmt"]))
    if not files:
        raise TrainingDataError(f"no <family>/<split>.<format>.jsonl files under {dataset_dir}")
    return sorted(files, key=lambda f: f.path)


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                raise TrainingDataError(f"{path}:{number}: invalid JSON line") from None
    return rows


def split_system(messages: list[Mapping[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """``(system text, remaining messages)``: leading system messages joined by blank lines."""
    system, rest = [], []
    for message in messages:
        if message.get("role") == "system" and not rest:
            system.append(str(message.get("content", "")))
        else:
            rest.append(dict(message))
    return "\n\n".join(system), rest


def dpo_flat(row: Mapping[str, Any]) -> dict[str, Any]:
    """TRL conversational preference row -> ``{"messages": prompt, "chosen": msg, "rejected":
    msg}`` (one message each), the shape LLaMA-Factory (sharegpt with role/content tags) and
    Axolotl ``chat_template.default`` read."""
    return {
        "id": row["id"],
        "messages": [dict(m) for m in row["prompt"]],
        "chosen": dict(row["chosen"][-1]),
        "rejected": dict(row["rejected"][-1]),
    }


def kto_flat(row: Mapping[str, Any]) -> dict[str, Any]:
    """TRL unpaired row -> ``{"messages": prompt + completion, "kto_tag": bool}``
    (LLaMA-Factory)."""
    return {
        "id": row["id"],
        "messages": [dict(m) for m in row["prompt"]] + [dict(m) for m in row["completion"]],
        "kto_tag": bool(row["label"]),
    }


def kto_strings(row: Mapping[str, Any]) -> dict[str, Any]:
    """TRL unpaired row -> ``{"system", "prompt", "completion", "label"}`` strings (Axolotl
    ``user_defined.default``); a multi-turn prompt is joined into one string."""
    system, rest = split_system(list(row["prompt"]))
    prompt = "\n\n".join(str(m.get("content", "")) for m in rest)
    row_out: dict[str, Any] = {
        "id": row["id"],
        "prompt": prompt,
        "completion": str(row["completion"][-1]["content"]),
        "label": bool(row["label"]),
    }
    if system:
        row_out["system"] = system
    return row_out
