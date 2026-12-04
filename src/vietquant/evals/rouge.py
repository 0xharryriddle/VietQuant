"""ROUGE-1, ROUGE-2 and ROUGE-L F-scores in pure Python, and the ``rouge`` scorer.

The definitions follow Google's ``rouge-score`` package with ``use_stemmer=False`` (the default
of that package and of the Hugging Face ``evaluate`` wrapper that FinBen uses): text is lower-cased,
every character outside ``[a-z0-9]`` becomes a space, and the remaining tokens are compared.
ROUGE-N counts clipped n-gram overlap; ROUGE-L is the longest common subsequence of the token
lists (sentence level, the package's ``rougeL``, not ``rougeLsum``).  Precision is overlap
divided by the number of candidate units, recall by the number of reference units, F is their
harmonic mean.

Limits against the package: no Porter stemming, and ASCII ``[a-z0-9]`` tokens only, so text in
other scripts (Vietnamese, Chinese) has its non-ASCII letters dropped.  Use ``tokenizer="unicode"``
in the target ``meta`` for such text: tokens are then runs of Unicode letters and digits.

Target of the ``rouge`` scorer: ``value`` is a reference string or a list of references (the best
one counts); ``meta["metric"]`` is ``rouge1``, ``rouge2``, ``rougeL`` or ``mean`` (default, the
mean of the three F-scores).  ``Score.detail`` lists the three F-scores.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple

from vietquant.evals.core import EvalError, Score, Target, register_scorer, strip_reasoning

__all__ = ["RougeScore", "final_block", "rouge_scores", "tokenize"]

_ASCII_JUNK = re.compile(r"[^a-z0-9]+")
_UNICODE_TOKEN = re.compile(r"[^\W_]+")
METRICS = ("rouge1", "rouge2", "rougeL")
_MARK = re.compile(r"^[ \t]*(?:\*\*)?(?:final answer|đáp án)\s*(?:\*\*)?\s*:", re.I | re.M)
_TAG = re.compile(r"<answer>(.*?)</answer>", re.I | re.S)


def final_block(response: str) -> str:
    """The graded text of a free-form answer: everything after the last ``Final answer:`` line
    marker (it may span several lines), else the last ``<answer>`` span, else the whole reply
    without its reasoning block."""
    body = strip_reasoning(response)
    marks = list(_MARK.finditer(body))
    if marks:
        return body[marks[-1].end() :].strip()
    tags = _TAG.findall(body)
    return tags[-1].strip() if tags else body


class RougeScore(NamedTuple):
    precision: float
    recall: float
    fmeasure: float


def tokenize(text: str, tokenizer: str = "ascii") -> list[str]:
    """Tokens of ``text``: ``ascii`` is the ``rouge-score`` tokenizer, ``unicode`` keeps letters
    and digits of every script."""
    if tokenizer == "ascii":
        return _ASCII_JUNK.sub(" ", text.lower()).split()
    if tokenizer == "unicode":
        return _UNICODE_TOKEN.findall(text.casefold())
    raise EvalError(f"unknown rouge tokenizer {tokenizer!r}; use ascii or unicode")


def _score(overlap: int, candidate: int, reference: int) -> RougeScore:
    if candidate == 0 or reference == 0 or overlap == 0:
        return RougeScore(0.0, 0.0, 0.0)
    precision, recall = overlap / candidate, overlap / reference
    return RougeScore(precision, recall, 2 * precision * recall / (precision + recall))


def _ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _lcs(left: Sequence[str], right: Sequence[str]) -> int:
    """Length of the longest common subsequence (two-row dynamic programme)."""
    if len(right) > len(left):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for a in left:
        current = [0]
        for j, b in enumerate(right, 1):
            current.append(previous[j - 1] + 1 if a == b else max(previous[j], current[j - 1]))
        previous = current
    return previous[-1]


def rouge_scores(candidate: str, reference: str, tokenizer: str = "ascii") -> dict[str, RougeScore]:
    """``rouge1``, ``rouge2`` and ``rougeL`` of ``candidate`` against ``reference``."""
    cand, ref = tokenize(candidate, tokenizer), tokenize(reference, tokenizer)
    out: dict[str, RougeScore] = {}
    for n in (1, 2):
        left, right = _ngrams(cand, n), _ngrams(ref, n)
        out[f"rouge{n}"] = _score(
            sum((left & right).values()), sum(left.values()), sum(right.values())
        )
    out["rougeL"] = _score(_lcs(cand, ref), len(cand), len(ref))
    return out


@register_scorer("rouge")
def _score_rouge(target: Target, response: str) -> Score:
    references = target.value if isinstance(target.value, (list, tuple)) else [target.value]
    metric = str(target.meta.get("metric", "mean"))
    if metric not in (*METRICS, "mean"):
        raise EvalError(f"unknown rouge metric {metric!r}")
    tokenizer = str(target.meta.get("tokenizer", "ascii"))
    got = final_block(response)
    best, best_detail = 0.0, ""
    for reference in references:
        scores = rouge_scores(got, str(reference), tokenizer)
        value = (
            sum(s.fmeasure for s in scores.values()) / 3
            if metric == "mean"
            else scores[metric].fmeasure
        )
        if value >= best:
            best = value
            best_detail = " ".join(f"{name}={scores[name].fmeasure:.4f}" for name in METRICS)
    return Score(best, got, detail=best_detail)
