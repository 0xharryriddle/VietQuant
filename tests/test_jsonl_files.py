"""JSONL and CSV inputs whose text holds a line separator other than a newline.

``json.dumps(..., ensure_ascii=False)`` writes U+2028, U+2029 and U+0085 as they are, and models
and web pages use them.  A reader that splits with ``str.splitlines`` breaks such a row in two.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from evalbench_support import small_set

from vietquant.cli.training import _dataset_rows
from vietquant.evalbench.tasks import load_items
from vietquant.evals.external import _read_rows
from vietquant.evals.to_training import decontaminate_dir
from vietquant.news.events import events_from_file
from vietquant.news.ingest import _parse_jsonl
from vietquant.registry.store import read_reproductions
from vietquant.training.build import _reference_texts
from vietquant.training.integrations import read_rows
from vietquant.training.rft import load_prompts
from vietquant.training.verify import _rows

TEXT = "one\u2028two\u2029three\x85four"


class _Seen:
    """A decontamination reference that keeps the texts it is asked about."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def check_row(self, text: str, question: str, threshold: float) -> tuple[float, list, bool]:
        self.texts.append(text)
        return 0.0, [], False

    def to_dict(self) -> dict[str, str]:
        return {}


def _decontaminated(path: Path) -> str:
    seen = _Seen()
    decontaminate_dir(path.parent, seen)
    return seen.texts[0]


READERS = {
    "integrations": ({"text": TEXT}, lambda path: read_rows(path)[0]["text"]),
    "dataset": ({"text": TEXT}, lambda path: _dataset_rows(path.parent)[0]["text"]),
    "verify": ({"id": "a", "completion": TEXT}, lambda path: _rows(path)[0]["completion"]),
    "outside results": ({"note": TEXT}, lambda path: _read_rows(path)[0]["note"]),
    "reproductions": (
        {"card_id": "c", "note": TEXT},
        lambda path: read_reproductions(path.parent)[0]["note"],
    ),
    "references": (
        {"text": TEXT},
        lambda path: _reference_texts(
            SimpleNamespace(decontaminate={"reference": [str(path)]}, base_dir=path.parent)
        )[0],
    ),
    "decontamination": (
        {"messages": [{"role": "user", "content": TEXT}]},
        _decontaminated,
    ),
    "evalbench items": (
        small_set(4).items[0].to_dict() | {"prompt": TEXT},
        lambda path: load_items(path)[0].prompt,
    ),
    "rft prompts": (
        {"prompt": TEXT, "answer": {"type": "choice", "value": "B", "options": ["A", "B"]}},
        lambda path: load_prompts([path])[0].messages[-1]["content"],
    ),
    "news": (
        {"headline": TEXT, "published_at": "2026-01-05T09:00:00+07:00"},
        lambda path: _parse_jsonl(path.read_text(encoding="utf-8"))[0][1]["headline"],
    ),
    "events": (
        {"symbol": "AAA", "published_at": "2026-01-05T09:00:00+07:00", "label": TEXT},
        lambda path: events_from_file(path)[0].label,
    ),
}


@pytest.mark.parametrize("name", READERS)
def test_a_row_ends_at_a_newline_only(name: str, tmp_path: Path) -> None:
    row, text_of = READERS[name]
    path = tmp_path / "reproductions.jsonl"
    path.write_text("\n" + json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert TEXT in text_of(path)


def test_a_csv_row_ends_at_a_newline_only(tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    path.write_text(f"symbol,published_at,label\nAAA,2026-01-05T09:00:00+07:00,{TEXT}\n", "utf-8")
    (event,) = events_from_file(path)
    assert event.label == TEXT
