"""Benchmark decontamination: drop training items that overlap evaluation or test items.

Texts are lower-cased, NFC-normalised and split into word tokens; an *n-gram* is ``n``
consecutive tokens (default 13, the GPT-3 / Llama decontamination convention).  A
:class:`NgramIndex` stores a 64-bit BLAKE2b hash of every n-gram of the reference texts; the
*overlap* of a candidate is the fraction of its own n-grams found in the index.
:func:`decontaminate` removes the candidates whose overlap exceeds a threshold (default: any
shared n-gram).

Honest limits: matching is exact on word tokens, so a paraphrase, a translation (Vietnamese
item versus English item) or a changed number is *not* detected, and any 13 shared words flag a
candidate, including shared boilerplate such as a long disclaimer, so strip templates from the
reference texts first.  A text with fewer than ``n`` tokens contributes one n-gram made of all
its tokens: it is caught only when the whole short text matches a whole short reference.
Hashes are 64-bit, so a false positive needs a collision (about 1 in 2^64 per pair of
n-grams).  Results are deterministic and independent of input order except for the order of the
kept records, which follows the input.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, TypeVar

from vietquant.training.records import TrainingDataError

__all__ = ["DEFAULT_N", "NgramIndex", "contaminated", "decontaminate", "ngrams", "tokens"]

DEFAULT_N = 13
T = TypeVar("T")
_WORD = re.compile(r"\w+", re.UNICODE)


def _check_n(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise TrainingDataError(f"n must be a positive integer, got {n!r}")
    return n


def tokens(text: str) -> list[str]:
    """Normalised word tokens of ``text`` (NFC, case-folded, ``\\w+`` runs)."""
    return _WORD.findall(unicodedata.normalize("NFC", text).casefold())


def ngrams(text: str, n: int = DEFAULT_N) -> list[str]:
    """Word n-grams of ``text`` as space-joined strings, in order (duplicates kept).

    A text with 1..n-1 tokens gives one n-gram of all its tokens; an empty text gives none."""
    _check_n(n)
    words = tokens(text)
    if not words:
        return []
    if len(words) < n:
        return [" ".join(words)]
    return [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]


def _hash(gram: str) -> int:
    return int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")


class NgramIndex:
    """Set of hashed n-grams of the reference texts."""

    def __init__(self, texts: Iterable[str], *, n: int = DEFAULT_N) -> None:
        self.n = _check_n(n)
        self._hashes: set[int] = set()
        for text in texts:
            if not isinstance(text, str):
                raise TrainingDataError(
                    f"reference texts must be strings, got {type(text).__name__}"
                )
            self._hashes.update(_hash(g) for g in ngrams(text, self.n))

    def __len__(self) -> int:
        return len(self._hashes)

    def overlap(self, text: str) -> float:
        """Fraction of the distinct n-grams of ``text`` present in the index (0 if none)."""
        grams = {_hash(g) for g in ngrams(text, self.n)}
        if not grams:
            return 0.0
        return len(grams & self._hashes) / len(grams)


def contaminated(
    text: str, index: NgramIndex, *, n: int = DEFAULT_N, threshold: float = 0.0
) -> tuple[bool, float]:
    """``(overlap > threshold, overlap)`` of ``text`` against ``index``.

    ``n`` must equal the index's ``n`` (it is a guard against mixing sizes)."""
    if not 0.0 <= threshold < 1.0:
        raise TrainingDataError(f"threshold must be in [0, 1), got {threshold!r}")
    if n != index.n:
        raise TrainingDataError(f"n={n} does not match the index n={index.n}")
    fraction = index.overlap(text)
    return fraction > threshold, fraction


def _record_id(record: Any) -> str:
    if isinstance(record, Mapping):
        return str(record["id"])
    return str(record.id)


def decontaminate(
    records: Sequence[T],
    reference: NgramIndex | Iterable[str],
    *,
    text_of: Callable[[T], str],
    n: int = DEFAULT_N,
    threshold: float = 0.0,
) -> tuple[list[T], list[str]]:
    """Split ``records`` into ``(kept, dropped_ids)`` by overlap with ``reference``.

    ``reference`` is a prebuilt :class:`NgramIndex` or an iterable of reference texts (an index
    is then built with ``n``).  ``text_of`` returns the text to compare (for example prompt plus
    final answer); ``records`` need an ``id`` attribute (or ``"id"`` key)."""
    index = reference if isinstance(reference, NgramIndex) else NgramIndex(reference, n=n)
    kept: list[T] = []
    dropped: list[str] = []
    for record in records:
        bad, _ = contaminated(text_of(record), index, n=n, threshold=threshold)
        if bad:
            dropped.append(_record_id(record))
        else:
            kept.append(record)
    return kept, dropped
