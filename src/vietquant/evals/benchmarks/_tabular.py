"""Readers and prompt builders shared by the knowledge and NLP benchmark modules.

``read_rows`` yields dict rows from what ``fetch`` leaves under ``raw_dir``: ``.jsonl`` and
``.json`` files, ``rows/<config>/<split>.jsonl`` (``hf_rows``, bare row objects), ``.csv`` files
(UTF-8 with or without a BOM) and ``.parquet`` files.  Parquet needs ``pyarrow``, imported only
when a parquet file is read, with an error that names the ``data`` extra.
"""

from __future__ import annotations

import csv
import json
import string
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from vietquant.distribution import extra_install_command
from vietquant.evals.core import EvalError, item_id

__all__ = [
    "LETTERS",
    "UniqueIds",
    "choice_block",
    "field",
    "messages",
    "read_rows",
    "rows_file",
    "require_file",
]

LETTERS = string.ascii_uppercase


def messages(system: str, user: str) -> tuple[dict[str, str], ...]:
    return ({"role": "system", "content": system}, {"role": "user", "content": user})


def choice_block(options: Sequence[str]) -> str:
    """``A. first`` lines, one per option (more than 26 options is an error)."""
    if len(options) > len(LETTERS):
        raise EvalError(f"{len(options)} options do not fit the letters A-Z")
    return "\n".join(f"{LETTERS[i]}. {text}" for i, text in enumerate(options))


class UniqueIds:
    """``item_id`` with a repeat counter, so two rows with identical content stay distinct while
    ids of unique rows depend on content only."""

    def __init__(self, benchmark: str) -> None:
        self.benchmark = benchmark
        self._seen: Counter[str] = Counter()

    def __call__(self, *parts: Any) -> str:
        base = item_id(self.benchmark, *parts)
        count = self._seen[base]
        self._seen[base] += 1
        return item_id(self.benchmark, *parts, count) if count else base


def require_file(raw_dir: Path, relative: str) -> Path:
    path = Path(raw_dir) / relative
    if not path.is_file():
        raise EvalError(f"{relative} is missing under {raw_dir}; fetch the benchmark first")
    return path


def rows_file(raw_dir: Path, config: str, split: str) -> Path:
    """Where ``fetch`` lands an ``hf_rows`` source: ``rows/<config>/<split>.jsonl``."""
    return require_file(raw_dir, f"rows/{config}/{split}.jsonl")


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise EvalError(f"{path}: line {number} is not valid JSON") from None
            if not isinstance(row, dict):
                raise EvalError(f"{path}: line {number} is not a JSON object")
            yield row


def _json_array(path: Path) -> Iterator[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise EvalError(f"{path} is not valid JSON") from None
    if not isinstance(data, list) or not all(isinstance(row, dict) for row in data):
        raise EvalError(f"{path} must hold a JSON array of objects")
    yield from data


def _csv(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def _parquet(path: Path) -> Iterator[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise EvalError(
            f"reading {path.name} needs pyarrow: {extra_install_command('data')}"
        ) from None
    table = pq.ParquetFile(path)
    for batch in table.iter_batches(batch_size=1024):
        yield from batch.to_pylist()


def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Rows of one fetched file, chosen by its suffix."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return _jsonl(path)
    if suffix == ".json":
        return _json_array(path)
    if suffix == ".csv":
        return _csv(path)
    if suffix == ".parquet":
        return _parquet(path)
    raise EvalError(f"cannot read rows from {path.name}: unsupported file type")


def field(row: Mapping[str, Any], *names: str) -> Any:
    """The first present field among ``names`` (case-sensitive); an error naming them if none."""
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    raise EvalError(f"row has none of the fields {', '.join(names)} (has {sorted(row)})")
