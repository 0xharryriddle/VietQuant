"""Grade model responses against :class:`~vietquant.training.records.Answer` keys.

The grader reads only the final answer: the last ``Final answer:`` / ``Đáp án:`` line, else an
``<answer>…</answer>`` span, else a trailing JSON object.  Numbers are parsed in either
language's convention (``1.234,5`` and ``1,234.5``), with ``%`` (a percentage becomes a
fraction: ``1,25%`` is ``0.0125``), a real or ASCII minus sign, currency words and scale words
(``tỷ``/``bn`` 1e9, ``triệu``/``m`` 1e6, ``nghìn``/``k`` 1e3).  Scores are in [0, 1]: numbers,
dates, text and choices score 0 or 1; ``set`` scores the Jaccard index and ``json`` the fraction
of keys that match.

:func:`trl_reward` has the signature TRL's ``GRPOTrainer`` expects of a reward function; use it
with the ``rlvr`` files of a built dataset (column ``answer``).

Honest limits: a number with a grouping separator and exactly three decimals (``1,234``) is
ambiguous; it is read as a thousands separator, which matches how the bank formats integers.
The grader does not read the worked steps.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from vietquant.training.records import Answer, TrainingDataError

__all__ = [
    "Verdict",
    "check",
    "extract_final",
    "format_reward",
    "parse_date",
    "parse_number",
    "score",
    "score_file",
    "trl_reward",
]

_FINAL = re.compile(
    r"^\s*(?:\*\*)?(?:final answer|đáp án)\s*(?:\*\*)?\s*:\s*(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_TAG = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_NUM = re.compile(r"[-−–+]?\s?\d[\d.,\u00a0\u202f ]*")
_SCALE = (
    (re.compile(r"\b(?:tỷ|tỉ|billion|bn)\b", re.IGNORECASE), 1e9),
    (re.compile(r"\b(?:triệu|million|mn)\b", re.IGNORECASE), 1e6),
    (re.compile(r"\b(?:nghìn|ngàn|thousand)\b", re.IGNORECASE), 1e3),
)
_SUFFIX = re.compile(r"\d\s*(bn|m|k)\b", re.IGNORECASE)
_MONTHS = {
    m: i
    for i, m in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1
    )
}


@dataclass(frozen=True)
class Verdict:
    score: float
    extracted: str | None
    reason: str


def extract_final(text: str, lang: str | None = None) -> str | None:
    """The final-answer text of ``text``, or None when there is none."""
    if not isinstance(text, str):
        return None
    lines = _FINAL.findall(text)
    if lines:
        return lines[-1].strip()
    tags = _TAG.findall(text)
    if tags:
        return tags[-1].strip()
    stripped = text.rstrip()
    if stripped.endswith("}"):
        start = stripped.rfind("{")
        while start != -1:
            try:
                json.loads(stripped[start:])
                return stripped[start:]
            except json.JSONDecodeError:
                start = stripped.rfind("{", 0, start)
    return None


def _to_float(token: str) -> float | None:
    token = token.replace("\u00a0", "").replace("\u202f", "").replace(" ", "")
    sign = -1.0 if token[:1] in "-−–" else 1.0
    token = token.lstrip("-−–+").rstrip(".,")
    if not token:
        return None
    dots, commas = token.count("."), token.count(",")
    if dots and commas:
        decimal = "." if token.rfind(".") > token.rfind(",") else ","
    elif commas == 1 and dots == 0:
        decimal = "" if re.fullmatch(r"[1-9]\d{0,2},\d{3}", token) else ","
    elif dots == 1 and commas == 0:
        decimal = "" if re.fullmatch(r"[1-9]\d{0,2}\.\d{3}", token) else "."
    else:
        decimal = ""
    group = {".": ",", ",": "."}.get(decimal, ".,")
    for ch in group:
        token = token.replace(ch, "")
    token = token.replace(",", ".")
    try:
        value = float(token)
    except ValueError:
        return None
    return sign * value if math.isfinite(value) else None


def parse_number(text: str) -> float | None:
    """The first number in ``text`` with its percent and scale applied, or None."""
    if not isinstance(text, str):
        return None
    text = unicodedata.normalize("NFC", text)
    match = _NUM.search(text)
    if match is None:
        return None
    value = _to_float(match.group(0).strip())
    if value is None:
        return None
    rest = text[match.end() : match.end() + 24]
    if rest.lstrip().startswith("%"):
        return value / 100.0
    for pattern, factor in _SCALE:
        if pattern.search(rest):
            return value * factor
    suffix = _SUFFIX.match(text[match.end() - 1 : match.end() + 4])
    if suffix:
        return value * {"bn": 1e9, "m": 1e6, "k": 1e3}[suffix.group(1).lower()]
    return value


def parse_date(text: str) -> date | None:
    """A date written ISO, day-first ``dd/mm/yyyy`` or ``5 Jan 2027`` / ``ngày 5 tháng 1 năm
    2027``."""
    if not isinstance(text, str):
        return None
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    try:
        if m:
            return date(int(m[1]), int(m[2]), int(m[3]))
        m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", text)
        if m:
            return date(int(m[3]), int(m[2]), int(m[1]))
        m = re.search(r"(\d{1,2})\s+([A-Za-z]{3})[a-z]*\.?\s+(\d{4})", text)
        if m and m[2].lower() in _MONTHS:
            return date(int(m[3]), _MONTHS[m[2].lower()], int(m[1]))
        m = re.search(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})", text, re.IGNORECASE)
        if m:
            return date(int(m[3]), int(m[2]), int(m[1]))
    except ValueError:
        return None
    return None


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold()).replace("đ", "d")
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", stripped).strip(" .")


def _close(answer: Answer, expected: float, got: float | None) -> bool:
    if got is None:
        return False
    tol = max(answer.abs_tol, answer.rel * abs(expected))
    return abs(got - expected) <= tol + 1e-12


def _value(answer: Answer, expected: Any, got: Any) -> float:
    if isinstance(expected, bool) or isinstance(expected, str):
        return float(isinstance(got, str | bool) and _fold(str(got)) == _fold(str(expected)))
    if isinstance(expected, int | float):
        if isinstance(got, str):
            got = parse_number(got)
        if isinstance(got, bool) or not isinstance(got, int | float):
            return 0.0
        return float(_close(answer, float(expected), float(got)))
    return float(got == expected)


def check(answer: Answer, response: str) -> Verdict:
    """Grade ``response`` against ``answer``; the verdict says what was read and why."""
    final = extract_final(response)
    if final is None:
        return Verdict(0.0, None, "no final answer line")
    kind = answer.type
    if kind == "number":
        got = parse_number(final)
        ok = _close(answer, float(answer.value), got)
        return Verdict(float(ok), final, "within tolerance" if ok else f"read {got}")
    if kind == "date":
        got = parse_date(final)
        ok = got is not None and got.isoformat() == answer.value
        return Verdict(float(ok), final, "same date" if ok else f"read {got}")
    if kind == "choice":
        m = re.search(r"\b([A-Z])\b", final.upper())
        got = m.group(1) if m else None
        ok = got == str(answer.value).upper()
        return Verdict(float(ok), final, "same option" if ok else f"read {got}")
    if kind == "text":
        ok = _fold(final) == _fold(str(answer.value))
        return Verdict(float(ok), final, "same text" if ok else "different text")
    if kind == "set":
        got = {_fold(p) for p in re.split(r"[;,]", final) if p.strip()}
        want = {_fold(str(v)) for v in answer.value}
        union = got | want
        value = len(got & want) / len(union) if union else 1.0
        return Verdict(value, final, f"jaccard {value:.3f}")
    if kind == "json":
        start = final.find("{")
        try:
            got = json.loads(final[start:]) if start != -1 else None
        except json.JSONDecodeError:
            got = None
        if not isinstance(got, Mapping):
            return Verdict(0.0, final, "final answer is not a JSON object")
        keys = list(answer.value)
        hits = sum(_value(answer, answer.value[k], got.get(k)) for k in keys)
        value = hits / len(keys) if keys else 1.0
        return Verdict(value, final, f"{hits:g} of {len(keys)} keys")
    raise TrainingDataError(f"unknown answer type {kind!r}")


def score(answer: Answer, response: str) -> float:
    return check(answer, response).score


def _text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence):
        parts = [m.get("content", "") for m in completion if isinstance(m, Mapping)]
        return parts[-1] if parts else ""
    return ""


def format_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """1.0 for each completion that has a final answer line, else 0.0."""
    return [float(extract_final(_text(c)) is not None) for c in completions]


def trl_reward(
    prompts: Sequence[Any], completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any
) -> list[float]:
    """TRL ``GRPOTrainer`` reward function: ``answer`` holds Answer dicts (or JSON text)."""
    out = []
    for completion, key in zip(completions, answer, strict=True):
        if isinstance(key, str):
            key = json.loads(key)
        out.append(score(Answer.from_dict(key), _text(completion)))
    return out


def _rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise TrainingDataError(f"{path}:{i}: invalid JSON line") from None
        if not isinstance(row, dict) or "id" not in row:
            raise TrainingDataError(f"{path}:{i}: each row needs an id")
        rows.append(row)
    return rows


def score_file(examples_jsonl: Path, completions_jsonl: Path) -> dict[str, Any]:
    """Mean score of ``{id, completion}`` rows against example rows with an ``answer``."""
    keys = {}
    for row in _rows(examples_jsonl):
        if "answer" not in row:
            raise TrainingDataError(f"{examples_jsonl}: row {row['id']} has no answer")
        meta = row.get("meta", {})
        keys[row["id"]] = (
            Answer.from_dict(row["answer"]),
            row.get("task") or meta.get("task", "?"),
            row.get("domain") or meta.get("domain", "?"),
        )
    by_task: dict[str, list[float]] = defaultdict(list)
    by_domain: dict[str, list[float]] = defaultdict(list)
    scores = []
    seen = set()
    for row in _rows(completions_jsonl):
        if row["id"] not in keys:
            continue
        seen.add(row["id"])
        answer, task, domain = keys[row["id"]]
        value = score(answer, _text(row.get("completion", "")))
        scores.append(value)
        by_task[task].append(value)
        by_domain[domain].append(value)

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    return {
        "n": len(scores),
        "mean": mean(scores),
        "by_task": {k: mean(v) for k, v in sorted(by_task.items())},
        "by_domain": {k: mean(v) for k, v in sorted(by_domain.items())},
        "missing": len(keys) - len(seen),
    }
