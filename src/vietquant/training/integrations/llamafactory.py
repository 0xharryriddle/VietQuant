"""LLaMA-Factory: ``dataset_info.json`` for a built dataset directory.

LLaMA-Factory reads ``dataset_info.json`` from its ``dataset_dir`` (default ``./data``); each
entry names a file and how its columns map.  Point ``dataset_dir`` at the built dataset
directory and :func:`write_dataset_info` adds the file there.  One entry per data file, named
``<prefix>_<family>_<format>_<split>``:

=================  =======================================================================
``chat``           sharegpt formatting with role/content tags (the OpenAI messages layout)
``sharegpt``       sharegpt formatting, ``conversations`` + ``system``
``alpaca``         ``instruction`` / ``input`` / ``output`` / ``system``
``openai``         tool-calling trajectories (``messages`` + ``tools``), ``formatting: openai``
``sharegpt_tools`` sharegpt with a ``tools`` column
``dpo``            ``ranking: true``; rows are converted (see below)
``kto``            ``kto_tag``; rows are converted
=================  =======================================================================

LLaMA-Factory needs ``chosen`` / ``rejected`` as single messages and KTO as one conversation
with a boolean tag, whereas the TRL-style files list messages.  :func:`write_dataset_info`
therefore writes converted copies of ``dpo`` and ``kto`` files under ``llamafactory/`` in the
dataset directory and points their entries there.  ``rlvr`` and prompt-only files have no
LLaMA-Factory entry: LLaMA-Factory trains on demonstrations and preferences, not on rewards.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vietquant.training.export import write_jsonl
from vietquant.training.integrations import DataFile, dpo_flat, kto_flat, read_rows, scan_dataset

__all__ = ["dataset_info", "write_dataset_info"]

_TAGS = {
    "role_tag": "role",
    "content_tag": "content",
    "user_tag": "user",
    "assistant_tag": "assistant",
    "system_tag": "system",
}


def _entry(file: DataFile, file_name: str) -> dict[str, Any] | None:
    fmt = file.fmt
    if fmt == "chat":
        return {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages"},
            "tags": dict(_TAGS),
        }
    if fmt == "sharegpt":
        return {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system"},
        }
    if fmt == "alpaca":
        return {
            "file_name": file_name,
            "columns": {
                "prompt": "instruction",
                "query": "input",
                "response": "output",
                "system": "system",
            },
        }
    if fmt == "openai":
        return {
            "file_name": file_name,
            "formatting": "openai",
            "columns": {"messages": "messages", "tools": "tools"},
            "tags": {**_TAGS, "observation_tag": "tool", "function_tag": "function_call"},
        }
    if fmt == "sharegpt_tools":
        return {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system", "tools": "tools"},
        }
    if fmt == "dpo":
        return {
            "file_name": file_name,
            "formatting": "sharegpt",
            "ranking": True,
            "columns": {"messages": "messages", "chosen": "chosen", "rejected": "rejected"},
            "tags": dict(_TAGS),
        }
    if fmt == "kto":
        return {
            "file_name": file_name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "kto_tag": "kto_tag"},
            "tags": dict(_TAGS),
        }
    return None


def dataset_info(
    dataset_dir: Path, *, prefix: str = "vq", convert: bool = True
) -> dict[str, dict[str, Any]]:
    """The ``dataset_info.json`` content for ``dataset_dir`` (``file_name`` relative to it).

    With ``convert`` (default) the converted ``dpo`` / ``kto`` copies are written first; without
    it those files are left out."""
    dataset_dir = Path(dataset_dir)
    info: dict[str, dict[str, Any]] = {}
    for file in scan_dataset(dataset_dir):
        file_name = file.path
        if file.fmt in ("dpo", "kto"):
            if not convert:
                continue
            flat = dpo_flat if file.fmt == "dpo" else kto_flat
            file_name = f"llamafactory/{file.path}"
            write_jsonl(
                dataset_dir / file_name, (flat(row) for row in read_rows(dataset_dir / file.path))
            )
        entry = _entry(file, file_name)
        if entry is not None:
            info[f"{prefix}_{file.family}_{file.fmt}_{file.split}"] = entry
    return info


def write_dataset_info(dataset_dir: Path, *, prefix: str = "vq") -> Path:
    """Write ``dataset_info.json`` (and converted preference files) into ``dataset_dir``."""
    dataset_dir = Path(dataset_dir)
    info = dataset_info(dataset_dir, prefix=prefix)
    path = dataset_dir / "dataset_info.json"
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
