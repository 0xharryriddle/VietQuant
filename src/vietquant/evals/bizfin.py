r"""The ``bizfin`` scorer: the rule-based graders of BizFinBench.v2's offline tasks.

BizFinBench.v2 (HiThink Research) ships one Python grader per task
(``benchmark_code/BizFinBench.v2/eval_<task>.py``).  Their rules are re-implemented here from those
scripts, so that a response is graded the same way without the repository.  ``Target.meta["kind"]``
selects the rule:

``ids_partial``  (anomaly information tracing) the reply holds a JSON object whose list value is
    the set of content numbers; equal sets score 1, a non-empty proper subset of the gold set
    scores ``len(predicted) / len(gold)`` (two decimals), anything else 0.
``ids_exact``    (financial data description) the same JSON shape; the sets of ids must be equal
    (an empty list is a valid answer).
``order``        (event logic reasoning) ``{"answer": "2,1,4,3"}``: the order must be identical.
``dialog_map``   (financial multi-turn perception) a JSON list of
    ``{"description_id": n, "answer": [dialogue ids]}`` (``描述编号`` in the Chinese config); the
    score is the share of gold descriptions whose id list is right.
``number``       (quantitative computation, counterfactual) ``{"answer": x}``; the first number of
    the answer must equal the gold number within ``Target.abs_tol`` (the grader uses ``1e-4``).  A
    gold answer that is not a number must match as text.
``letters``      (financial report analysis) the last ``\boxed{...}`` holds the company letters in
    order; separators and spaces are ignored.
``interval``     (stock price prediction, user sentiment) two lines ``answer_boxed{x}`` and
    ``interval_boxed{[lo,hi]}``; the interval must be exactly ``[x(1-w), x(1+w)]`` with
    ``w = meta["width"]`` (0.01 for stock prices, 0.10 for sentiment scores) and must contain the
    gold value.

Deviations from the original graders: a thousands separator inside a ``number`` answer is removed
before the first number is read (the grader would read ``1,234.5`` as ``1``); reasoning blocks are
stripped before parsing.  ``Target.value`` is the gold answer in the shape its kind needs:
a list of ints, an int list, ``[{"id": n, "answer": [..]}]``, a number or text, a letter string, a
number.  :func:`oracle_response` writes a reply that scores 1 for a given target.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

from vietquant.core.jsonio import _json_at
from vietquant.evals.core import EvalError, Score, Target, register_scorer, strip_reasoning
from vietquant.evals.rouge import final_block

__all__ = ["KINDS", "oracle_response"]

KINDS = ("ids_partial", "ids_exact", "order", "dialog_map", "number", "letters", "interval")

_OPENING = re.compile(r"[{\[]")
_NUMBER = re.compile(r"-?\d+\.?\d*|\.\d+")
_NUM = r"[-+]?\d+(?:\.\d+)?"
_BRACE_OPEN, _BRACE_CLOSE = r"\{\{?", r"\}\}?"
_ANSWER_BOXED = re.compile(
    rf"answer_boxed\s*{_BRACE_OPEN}\s*({_NUM})\s*{_BRACE_CLOSE}", re.IGNORECASE
)
_INTERVAL_BOXED = re.compile(
    rf"interval_boxed\s*{_BRACE_OPEN}\s*\[\s*({_NUM})\s*,\s*({_NUM})\s*\]\s*{_BRACE_CLOSE}",
    re.IGNORECASE | re.DOTALL,
)
_BRACKET_PAIR = re.compile(rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*\]")
_BOXED = re.compile(r"boxed\{([^{}]*)\}")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_INTEGER = re.compile(r"(?<!\d)-?\d{1,18}(?!\d)")


def _json_values(text: str) -> Iterator[Any]:
    """Every top-level JSON object or array found in ``text``, left to right."""
    opened = _OPENING.search(text)
    while opened is not None:
        read = _json_at(text, opened.start())
        if read is not None:
            yield read[0]
        opened = _OPENING.search(text, opened.end() if read is None else read[1])


def _ints(items: Any) -> list[int] | None:
    """A list of ints from a JSON list or a comma-separated string; None when not readable."""
    if isinstance(items, str):
        items = [part for part in re.split(r"[,，;\s]+", items.strip("[] \t\n")) if part]
    if not isinstance(items, list):
        return None
    out = []
    for item in items:
        match = _INTEGER.search(str(item))
        if match is None:
            return None
        out.append(int(match.group()))
    return out


def _answer_ints(text: str, keys: tuple[str, ...] = ()) -> list[int] | None:
    """The int list the reply gives: the last JSON object's ``answer`` (or first list value)."""
    for value in reversed(list(_json_values(text))):
        if isinstance(value, dict):
            for key in (*keys, "answer"):
                if key in value:
                    return _ints(value[key])
            for item in value.values():
                if isinstance(item, list):
                    return _ints(item)
        elif isinstance(value, list) and all(not isinstance(v, (dict, list)) for v in value):
            return _ints(value)
    return _ints(final_block(text)) if re.search(r"\d", final_block(text)) else None


def _number_of(value: Any) -> float | None:
    match = _NUMBER.search(_THOUSANDS.sub("", str(value)))
    if match is None:
        return None
    try:
        return float(match.group())
    except ValueError:
        return None


def _answer_value(text: str) -> Any:
    """The ``answer`` of the reply's JSON object, else the text after ``Final answer:``."""
    for value in reversed(list(_json_values(text))):
        if isinstance(value, dict) and "answer" in value:
            return value["answer"]
    regex = re.search(r'"answer"\s*:\s*([^,}\s]+)', text)
    if regex:
        return regex.group(1).strip('"')
    marked = final_block(text)
    return marked if marked != text else None


def _gold_ints(value: Any) -> list[int]:
    ints = _ints(value)
    if ints is None:
        raise EvalError("bizfin gold answer must be a list of integers")
    return ints


def _ids(target: Target, body: str, partial: bool) -> Score:
    gold = set(_gold_ints(target.value))
    ids = _answer_ints(body)
    if ids is None:
        return Score(0.0, body[-200:], detail="unreadable", unread=True)
    got = set(ids)  # a reply that repeats an id names it once
    if got == gold:
        return Score(1.0, str(ids))
    if partial and got and got <= gold:
        return Score(round(len(got) / len(gold), 2), str(ids), detail="partial")
    return Score(0.0, str(ids))


def _order(target: Target, body: str) -> Score:
    gold = _gold_ints(target.value)
    got = _answer_ints(body)
    if got is None:
        return Score(0.0, body[-200:], detail="unreadable", unread=True)
    return Score(1.0 if got == gold else 0.0, str(got))


def _dialog_map(target: Target, body: str) -> Score:
    gold = {int(item["id"]): sorted(_gold_ints(item["answer"])) for item in target.value}
    predicted: dict[int, list[int]] = {}
    for value in reversed(list(_json_values(body))):
        if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            for item in value:
                key = _INTEGER.search(str(item.get("description_id", item.get("描述编号"))))
                ints = _ints(item.get("answer"))
                if key is not None and ints is not None:
                    predicted[int(key.group())] = sorted(ints)
            break
    if not predicted:
        return Score(0.0, body[-200:], detail="unreadable", unread=True)
    right = sum(1 for key, ids in gold.items() if predicted.get(key) == ids)
    return Score(right / len(gold), f"{right}/{len(gold)} descriptions")


def _number(target: Target, body: str) -> Score:
    raw = _answer_value(body)
    if raw is None:
        return Score(0.0, body[-200:], detail="unreadable", unread=True)
    got, want = _number_of(raw), _number_of(target.value)
    if got is not None and want is not None:
        ok = abs(got - want) < target.abs_tol
        return Score(1.0 if ok else 0.0, str(raw))
    return Score(1.0 if str(raw).strip() == str(target.value).strip() else 0.0, str(raw))


def _letters(target: Target, body: str) -> Score:
    found = _BOXED.findall(body)
    if not found:
        return Score(0.0, body[-200:], detail="no boxed answer", unread=True)
    strip = re.compile(r"[,，\s]")
    got = strip.sub("", found[-1]).upper()
    return Score(1.0 if got == strip.sub("", str(target.value)).upper() else 0.0, got)


def _interval(target: Target, body: str) -> Score:
    width = float(target.meta.get("width", 0.01))
    tail = body[-8000:]
    answers = _ANSWER_BOXED.findall(tail)
    if answers:
        centre = float(answers[-1])
    else:
        numbers = re.findall(_NUM, tail[-300:])
        if not numbers:
            return Score(0.0, body[-200:], detail="no answer_boxed", unread=True)
        centre = float(numbers[-1])
    spans = _INTERVAL_BOXED.findall(tail) or _BRACKET_PAIR.findall(tail[-600:])
    if not spans:
        return Score(0.0, str(centre), detail="no interval_boxed")
    low, high = sorted(float(v) for v in spans[-1])
    want_low, want_high = sorted((centre * (1 - width), centre * (1 + width)))

    def close(a: float, b: float) -> bool:
        return abs(a - b) <= max(1e-9, 1e-9 * max(1.0, abs(b)))

    if not (close(low, want_low) and close(high, want_high)):
        return Score(0.0, f"{centre} [{low}, {high}]", detail=f"interval is not +-{width:g}")
    truth = float(target.value)
    return Score(1.0 if low <= truth <= high else 0.0, f"{centre} [{low}, {high}]")


@register_scorer("bizfin")
def _score_bizfin(target: Target, response: str) -> Score:
    kind = target.meta.get("kind")
    body = strip_reasoning(response)
    if kind == "ids_partial":
        return _ids(target, body, True)
    if kind == "ids_exact":
        return _ids(target, body, False)
    if kind == "order":
        return _order(target, body)
    if kind == "dialog_map":
        return _dialog_map(target, body)
    if kind == "number":
        return _number(target, body)
    if kind == "letters":
        return _letters(target, body)
    if kind == "interval":
        return _interval(target, body)
    raise EvalError(f"bizfin target needs meta.kind in {', '.join(KINDS)}; got {kind!r}")


def oracle_response(target: Target) -> str:
    """A reply in the task's own format that :func:`_score_bizfin` grades 1 (for tests and
    sanity checks of an adapter)."""
    kind = target.meta.get("kind")
    if kind in {"ids_partial", "ids_exact"}:
        return json.dumps({"answer": _gold_ints(target.value)})
    if kind == "order":
        return json.dumps({"answer": ",".join(str(i) for i in _gold_ints(target.value))})
    if kind == "dialog_map":
        return json.dumps(
            [{"description_id": g["id"], "answer": g["answer"]} for g in target.value]
        )
    if kind == "number":
        return json.dumps({"answer": target.value})
    if kind == "letters":
        return f"\\boxed{{{target.value}}}"
    if kind == "interval":
        centre, width = float(target.value), float(target.meta.get("width", 0.01))
        low, high = sorted((centre * (1 - width), centre * (1 + width)))
        return f"answer_boxed{{{centre!r}}}\ninterval_boxed{{[{low!r},{high!r}]}}"
    raise EvalError(f"bizfin target needs meta.kind in {', '.join(KINDS)}; got {kind!r}")
