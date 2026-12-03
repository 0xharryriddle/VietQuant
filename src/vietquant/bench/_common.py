"""Helpers shared by the evalbench item builders (private)."""

from __future__ import annotations

import random
import unicodedata
from collections.abc import Sequence

from vietquant.training.records import content_id

LETTERS = "ABCDEFGH"


def t(lang: str, en: str, vi: str) -> str:
    """The English or Vietnamese text."""
    return vi if lang == "vi" else en


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def item_id(category: str, group: str, lang: str) -> str:
    """Stable content id: version tag, category, problem group and language."""
    return content_id("eb1", category, group, lang)


def shuffled(key: str, n: int) -> list[int]:
    """A fixed permutation of ``range(n)`` for ``key`` (index 0 is the right option)."""
    order = list(range(n))
    random.Random(f"evalbench:v1:{key}").shuffle(order)
    return order


def choice_prompt(question: str, options: Sequence[str], lang: str) -> str:
    lines = [question, ""]
    lines += [f"{LETTERS[i]}. {text}" for i, text in enumerate(options)]
    lines.append(t(lang, "Answer with one letter.", "Trả lời bằng một chữ cái."))
    return nfc("\n".join(lines))
