"""Entity-level F1 for named-entity recognition (seqeval style) and the ``ner_f1`` scorer.

Two views of the same metric:

* **Tag sequences** (:func:`bio_entities`, :func:`tag_f1`): a gold or predicted BIO sequence is cut
  into entities ``(type, start, end)`` with the CoNLL ``conlleval`` rules that ``seqeval`` uses by
  default (a chunk opens at ``B-X`` or at an ``I-X`` that follows ``O`` or another type, and closes
  when the next tag is not ``I-X``).  An entity counts only when type and both boundaries match.
  Precision, recall and F1 are micro-averaged over all sequences given.
* **Generated text** (:func:`entity_f1`, the ``ner_f1`` scorer): an LLM does not emit tags, it
  lists entities, as in FinBen: ``entity name, TYPE`` one per line.  Entities are ``(name, TYPE)``
  pairs compared exactly (whitespace collapsed, type upper-cased) as a multiset, so a repeated
  entity must be repeated.  This is the same all-or-nothing entity matching as seqeval, without
  the token alignment a text answer cannot carry.

Target of the ``ner_f1`` scorer: ``value`` is the gold list of ``[name, TYPE]`` pairs (empty for
a sentence with no entity).  The score is the F1 of that one answer (1.0 when both sides are
empty).  With ``meta["format"] == "triples"`` the gold items are ``["head ; tail", "relation"]``
pairs and the answer lists ``head ; tail ; relation`` per line.  ``Score.detail`` is
``tp=.. fp=.. fn=..`` so a report can micro-average over a benchmark.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence

from vietquant.evals.core import EvalError, Score, Target, register_scorer
from vietquant.evals.rouge import final_block

__all__ = ["bio_entities", "entity_f1", "parse_entities", "parse_triples", "tag_f1"]

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_NONE = {"", "none", "n/a", "no entities", "no entity", "null", "[]"}


def bio_entities(tags: Sequence[str]) -> set[tuple[str, int, int]]:
    """Entities ``(type, start, end_exclusive)`` of one BIO tag sequence, ``conlleval`` rules."""
    found: set[tuple[str, int, int]] = set()
    prev_tag, prev_type, begin = "O", "", 0
    for index, chunk in enumerate([*tags, "O"]):
        if chunk == "O":
            tag, kind = "O", ""
        else:
            tag, _, kind = chunk.partition("-")
            if tag not in {"B", "I"} or not kind:
                raise EvalError(f"unsupported tag {chunk!r}: use BIO tags such as B-ORG, I-ORG, O")
        ends = prev_tag != "O" and (tag in {"B", "O"} or prev_type != kind)
        if ends:
            found.add((prev_type, begin, index))
        starts = tag != "O" and (tag == "B" or prev_tag == "O" or prev_type != kind)
        if starts:
            begin = index
        prev_tag, prev_type = tag, kind
    return found


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def tag_f1(
    gold: Sequence[Sequence[str]], predicted: Sequence[Sequence[str]]
) -> tuple[float, float, float]:
    """Micro precision, recall and F1 over parallel lists of gold and predicted BIO sequences."""
    if len(gold) != len(predicted):
        raise EvalError("gold and predicted must hold the same number of sequences")
    tp = fp = fn = 0
    for gold_tags, pred_tags in zip(gold, predicted, strict=True):
        if len(gold_tags) != len(pred_tags):
            raise EvalError("a gold and a predicted sequence differ in length")
        want, got = bio_entities(gold_tags), bio_entities(pred_tags)
        tp += len(want & got)
        fp += len(got - want)
        fn += len(want - got)
    return _prf(tp, fp, fn)


def _clean(name: str) -> str:
    return " ".join(name.split())


def parse_entities(text: str) -> list[tuple[str, str]]:
    """``(name, TYPE)`` pairs of an answer with one ``name, TYPE`` per line (``;`` also separates
    entities on one line).  A line without a comma is skipped; the type follows the last comma."""
    pairs: list[tuple[str, str]] = []
    for line in re.split(r"[\n;]+", text):
        line = _BULLET.sub("", line).strip()
        if line.lower() in _NONE or "," not in line:
            continue
        name, _, kind = line.rpartition(",")
        name, kind = _clean(name), kind.strip().strip("'\"` ").upper()
        if name and kind:
            pairs.append((name, kind))
    return pairs


def parse_triples(text: str) -> list[tuple[str, str]]:
    """``(head ; tail, relation)`` pairs of an answer with one ``head ; tail ; relation`` triple
    per line, as FinRED asks; the triple is returned as ``("head ; tail", "RELATION")`` so that
    :func:`entity_f1` matches it as one unit."""
    out: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = _BULLET.sub("", line).strip()
        parts = [_clean(p) for p in line.split(";")]
        if len(parts) == 3 and all(parts):
            out.append((f"{parts[0]} ; {parts[1]}", parts[2].upper()))
    return out


def entity_f1(
    gold: Iterable[tuple[str, str]], predicted: Iterable[tuple[str, str]]
) -> tuple[float, float, float, int, int, int]:
    """Precision, recall, F1 and ``tp, fp, fn`` of two multisets of ``(name, TYPE)`` pairs."""
    want = Counter((_clean(n), t.upper()) for n, t in gold)
    got = Counter((_clean(n), t.upper()) for n, t in predicted)
    tp = sum((want & got).values())
    fp, fn = sum(got.values()) - tp, sum(want.values()) - tp
    precision, recall, f1 = _prf(tp, fp, fn)
    if not want and not got:
        precision = recall = f1 = 1.0
    return precision, recall, f1, tp, fp, fn


@register_scorer("ner_f1")
def _score_ner(target: Target, response: str) -> Score:
    raw = target.value or []
    try:
        gold = [(str(name), str(kind)) for name, kind in raw]
    except (TypeError, ValueError):
        raise EvalError("ner_f1 value must be a list of [name, TYPE] pairs") from None
    got = final_block(response)
    parse = parse_triples if target.meta.get("format") == "triples" else parse_entities
    predicted = parse(got)
    _, _, f1, tp, fp, fn = entity_f1(gold, predicted)
    return Score(f1, got, detail=f"tp={tp} fp={fp} fn={fn}")
