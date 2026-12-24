"""Grade model responses against :class:`~vietquant.training.records.Answer` keys.

Every grade follows a named, versioned scorer policy (:data:`POLICIES`); results record the
policy and are compared only under the same one.

``answer/2`` (:data:`DEFAULT_POLICY`; Evalbench ``v2``, ``vietquant training score``, the
training rewards and ``vietquant evals``):

* reasoning is removed first (:func:`strip_reasoning`): ``<think>…</think>`` blocks, a leading
  block closed with no opening tag, and an unclosed ``<think>`` with everything after it, so an
  answer written only inside the reasoning, or in a cut-off generation, is not read;
* the final answer is the last ``Final answer:`` / ``Đáp án:`` line, else the last
  ``<answer>…</answer>`` span, else the last ``\\boxed{}``, else a trailing JSON object, and it
  must hold a letter or digit; a bare line without any of these is not an answer.  The line may be
  a Markdown heading, its answer may stand on the next line, and a JSON object may go on over
  several lines.  Markdown emphasis, code ticks and fences around the answer (``**0.1235**``,
  ```` `{"a": 1}` ````), a ``\\boxed{}`` in it and a final full stop are not part of it;
* LaTeX is read as it prints (:func:`plain_text`): ``12.35\\%`` is ``12.35%``, ``1{,}234`` is
  ``1,234``, ``\\text{B}`` is ``B``; ``-$5`` is minus five dollars, ``1.2 × 10^6`` is ``1.2e6`` and
  ``12 percent`` is ``12%``;
* a number may carry an exponent (``1.2e-5``), and a token with one separator followed by exactly
  three digits (``1.834``, ``1,834``) is read both ways, as a decimal and as a thousands
  separator: it is right when either reading matches the key; an amount in đồng (``10.000
  đồng``, ``VND 10,000``, ``₫10.000``, ``10.000 (đồng)``) has no decimals and keeps the
  thousands reading only;
* a count (a whole-number key in days, lots, paths or periods) wants the whole number: ``2.5``
  is wrong for 2, although the key's tolerance of half a unit covers it;
* an ambiguous answer scores 0: two numbers (or dates, or option letters) that disagree, such as
  ``0.1235 or maybe 0.2``, and a negated option (``not B``); a ``json`` answer scores the matching
  keys over every key of the key and the answer together, so an extra key costs as much as a
  wrong one.

``answer/1`` is the grader Evalbench ``v1`` was published with, kept unchanged so those results
can be reproduced: no reasoning removal, no ``\\boxed{}``, the first number or letter of the final
line, and ``json`` scored over the key's keys only.

Under both policies numbers are parsed in either language's convention (``1.234,5`` and
``1,234.5``), with ``%`` (a percentage becomes a fraction: ``1,25%`` is ``0.0125``), a real or
ASCII minus sign, currency words and scale words (``tỷ``/``bn`` 1e9, ``triệu``/``m`` 1e6,
``nghìn``/``k`` 1e3).  An answer key is a fraction when its unit says so, so ``12.35`` for a key of
``0.1235`` is wrong (a slip by a factor of 100) while ``12.35%`` is right.  Scores are in [0, 1]:
numbers, dates, text and choices score 0 or 1; ``set`` scores the Jaccard index.

:func:`trl_reward` has the signature TRL's ``GRPOTrainer`` expects of a reward function; use it
with the ``rlvr`` files of a built dataset (column ``answer``).

Honest limits: a number with one separator and exactly three digits after it is ambiguous;
:func:`parse_number` and ``answer/1`` read it as a thousands separator (``45.300 đồng`` is 45300),
while ``answer/2`` also accepts the decimal reading when that one matches the key, so ``1,234``
answers a key of 1.234 as well as one of 1234.  The grader does not read the worked steps, and
it does not see advice or overclaiming in the text around the answer (the rewards'
``compliance_weight`` does, for advice).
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

from vietquant.core.jsonio import _json_at, _json_lines
from vietquant.training.records import Answer, TrainingDataError

__all__ = [
    "DEFAULT_POLICY",
    "POLICIES",
    "Verdict",
    "after_final_line",
    "check",
    "extract_boxed",
    "extract_final",
    "extract_tagged",
    "final_answer",
    "format_reward",
    "negated_options",
    "parse_date",
    "parse_number",
    "plain_text",
    "score",
    "score_file",
    "split_final",
    "strip_reasoning",
    "trl_reward",
]

#: Scorer policies, oldest first; see the module docstring.
POLICIES = ("answer/1", "answer/2")
DEFAULT_POLICY = "answer/2"
#: Units of a key that counts things.
_COUNTED = frozenset({"days", "lots", "paths", "periods"})

# A model that loops writes thousands of blank lines, tags or braces, so every pattern and
# function that reads a whole response takes time linear in its length.
_FINAL = re.compile(  # answer/1: with the rest of the line, trimmed
    r"^[^\S\n]*(?:\*\*)?(?:final answer|đáp án)\s*(?:\*\*\s*)?:\s*(\S(?:.*\S)?|[^\S\n])\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_FINAL_LINE = re.compile(  # answer/2: up to the answer, whatever Markdown stands around
    r"^(?:[^\S\n]|[#>*_-])*(?:final answer|đáp án(?: cuối cùng)?)(?:[^\S\n]|[*_])*(?:[:：]|$)",
    re.IGNORECASE | re.MULTILINE,
)
_LINE = re.compile(r"\S[^\n]*")
_ANSWER_OPEN = re.compile(r"<answer>", re.IGNORECASE)
_ANSWER_CLOSE = re.compile(r"</answer>", re.IGNORECASE)
_REASONING = "think|thinking|reasoning|thought"
_OPEN = re.compile(rf"<({_REASONING})>", re.IGNORECASE)
_CLOSE = re.compile(rf"</({_REASONING})>", re.IGNORECASE)
_BRACE = re.compile(r"\\boxed\{|[{}]")
_JSON_MARK = re.compile(r'\\[\\"]|["{}]')  # an escaped quote or backslash, a quote or a brace
_LEADING_LETTER = re.compile(r"^\(?([A-Z])(?:\)|[.:])(?:\s|$)")
_DATE_PATTERNS = (
    re.compile(r"\d{4}-\d{2}-\d{2}"),
    re.compile(r"\d{1,2}/\d{1,2}/\d{4}"),
    re.compile(r"\d{1,2}\s+[A-Za-z]{3}[a-z]*\.?\s+\d{4}"),
    re.compile(r"ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}", re.IGNORECASE),
)
_NUM = re.compile(r"[-−–+]?\s?\d[\d.,\u00a0\u202f ]*")
_NUM_2 = re.compile(r"[-−–+]?\s?\d[\d.,\u00a0\u202f ]*(?:[eE][-+−]?\d+)?")
_GROUP_OR_DECIMAL = re.compile(r"[1-9]\d{0,2}[.,]\d{3}")
_SCIENTIFIC = re.compile(r"([-−–+]?)(\d+(?:[.,]\d+)?)[eE]([-+−]?\d+)")
_LEADING_WRAPPERS = re.compile(r"^[\s*`_]+")
#: The marker of a list item, and a minus sign apart from its amount: ``- $5``.
_ITEM = re.compile(r"[-–•][^\S\n]+")
_MINUS_APART = re.compile(r"\A([-−–])\s+[*_`]*(US\$|[$€£¥₫]|)\s?[*_`]*(?=\d)")
# How LaTeX, Markdown and a few notations print; see plain_text.
_FENCE = re.compile(r"```+(?:(?:json|text|plaintext|latex|tex|math|python)\b)?", re.IGNORECASE)
_MATH_DELIMITER = re.compile(r"\\[][()]|\$\$")
_LATEX_ESCAPE = re.compile(r"\\([%$&#_])")
_LATEX_COMMA = re.compile(r"(?<=\d)(?:\{,\}(?=\d)|\\[,;: !](?=\d{3}(?!\d)))")
_LATEX_TEXT = re.compile(r"\\(?:text(?:bf|it|rm)?|math(?:rm|bf|it))\s*\{([^{}]*)\}")
_POWER_OF_TEN = re.compile(
    r"(?<=\d)\s*(?:\\times|\\cdot|[×x*])\s*10\s*\^\s*\{?\s*([-−+]?\d{1,3})(?!\d)\s*\}?"
)
_PERCENT = re.compile(r"(?<=\d)\s*(?:per\s?cent|pct|phần\s+trăm)\b", re.IGNORECASE)
_SIGNED_AMOUNT = re.compile(r"(?<![^\s(={:≈*_`$])([-−–+])(US\$|[$€£¥₫])\s?(?=\d)")
_VND_AFTER = re.compile(
    r"[\s*_`)\]]*[(\[]?\s*(?:việt\s+nam\s+đồng|đồng|vnđ|vnd|dong|đ|₫)(?!\w)", re.IGNORECASE
)
_VND_BEFORE = re.compile(r"(?<!\w)(?:vnđ|vnd|₫|đ)\s*[(\[*_`]*\s*$", re.IGNORECASE)
_NEGATED = re.compile(
    r"(?i:\b(?:not|no|never|except|excluding|neither|nor|isn't"
    r"|không(?:\s+phải)?|chẳng(?:\s+phải)?|trừ))"
    r"\s+(?:(?i:option|answer|đáp\s+án|phương\s+án)\s+)?\(?([A-Z])\b"
)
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


def _check_policy(policy: str) -> None:
    if policy not in POLICIES:
        raise TrainingDataError(f"scorer policy must be one of {', '.join(POLICIES)}")


def _trailing_json(text: str) -> str | None:
    """The JSON object that ends ``text``: it starts at the brace that the last one closes."""
    stripped = text.rstrip()
    if not stripped.endswith("}"):
        return None
    depth, quoted = 0, False
    for mark in reversed(list(_JSON_MARK.finditer(stripped))):
        if mark[0] == '"':
            quoted = not quoted
        elif not quoted and mark[0] in "{}":
            depth += 1 if mark[0] == "}" else -1
            if depth == 0:
                found = _json_at(stripped, mark.start())
                whole = found is not None and found[1] == len(stripped)
                return stripped[mark.start() :] if whole else None
    return None


def extract_tagged(text: str) -> str | None:
    """The content of the last ``<answer>`` span: from an opening tag to the next closing one."""
    found, at = None, 0
    while (opened := _ANSWER_OPEN.search(text, at)) is not None:
        closed = _ANSWER_CLOSE.search(text, opened.end())
        if closed is None:
            break
        found, at = text[opened.end() : closed.start()], closed.end()
    return found


def extract_final(text: str, lang: str | None = None) -> str | None:
    """The final-answer text of ``text`` as policy ``answer/1`` reads it, or None: the last
    final-answer line, else an ``<answer>`` span, else a trailing JSON object."""
    if not isinstance(text, str):
        return None
    lines = _FINAL.findall(text)
    if lines:
        return lines[-1].strip()
    tagged = extract_tagged(text)
    return _trailing_json(text) if tagged is None else tagged.strip()


def _without_blocks(text: str) -> str:
    """``text`` without its closed reasoning blocks: from an opening tag to the next closing tag
    of the same name."""
    kept, at, unclosed = [], 0, set()
    for opened in _OPEN.finditer(text):
        name = opened.group(1).lower()
        if opened.start() < at or name in unclosed:
            continue
        closed = re.compile(f"</{name}>", re.IGNORECASE).search(text, opened.end())
        if closed is None:
            unclosed.add(name)
            continue
        kept.append(text[at : opened.start()])
        at = closed.end()
    return "".join(kept) + text[at:]


def strip_reasoning(text: str) -> str:
    """``text`` without its reasoning: a leading block closed by ``</think>`` with no opening
    tag before it (as some servers emit when the chat template opens it), every
    ``<think>…</think>`` block (also ``thinking``, ``reasoning``, ``thought``), and an unclosed
    opening tag with everything after it (unfinished reasoning holds no answer)."""
    text = text or ""
    close = _CLOSE.search(text)
    if close is not None and _OPEN.search(text, 0, close.start()) is None:
        text = text[close.end() :]
    text = _without_blocks(text)
    opened = _OPEN.search(text)
    if opened is not None:
        text = text[: opened.start()]
    return text.strip()


def extract_boxed(text: str) -> str | None:
    """The content of the last balanced ``\\boxed{…}`` in ``text``, or None."""
    found, last = None, -1
    opened: list[tuple[int, bool]] = []  # where the content of each open brace starts
    for match in _BRACE.finditer(text):
        if match.group() != "}":
            opened.append((match.end(), len(match.group()) > 1))
        elif opened:
            start, boxed = opened.pop()
            if boxed and start > last:
                found, last = text[start : match.start()], start
    return found


def plain_text(text: str) -> str:
    """``text`` as it prints, for a grader that looks for one value: no code fences, math
    delimiters or LaTeX markup (``12.35\\%``, ``1{,}234``, ``\\text{B}``), the sign of an amount
    next to its digits (``-$5``), a power of ten as an exponent (``1.2 × 10^6``) and ``percent``
    as ``%``."""
    if "`" in text:
        text = _FENCE.sub("", text)
    if "\\" in text or "$$" in text or "{,}" in text:
        text = _LATEX_ESCAPE.sub(r"\1", _MATH_DELIMITER.sub(" ", text))
        text = _LATEX_TEXT.sub(r"\1", _LATEX_COMMA.sub(",", text))
    text = _POWER_OF_TEN.sub(r"e\1", text.replace("％", "%"))
    return _SIGNED_AMOUNT.sub(r"\2\1", _PERCENT.sub("%", text))


def after_final_line(text: str) -> tuple[int, str] | None:
    """Where the last ``Final answer:`` line starts in ``text`` and everything after its colon; a
    line of nothing but ``Final answer`` is a heading and counts too."""
    marks = list(_FINAL_LINE.finditer(text))
    return (marks[-1].start(), text[marks[-1].end() :]) if marks else None


def _first_answer(block: str) -> str:
    """The line of ``block`` that holds the answer: the first one that does not only lead to it
    (``The price is:``), with a JSON object that opens in it up to its end.  Below the line of
    ``Final answer:``, ``- 5%`` is an item of a list; on that line it is negative."""
    line = None
    for line in _LINE.finditer(block):
        if not line.group().rstrip(" \t\r*`_").endswith(":") and re.search(r"[\w{]", line.group()):
            break
    if line is None:
        return ""
    start, end = line.span()
    item = _ITEM.match(block, start) if "\n" in block[:start] else None
    if item is not None:
        start = item.end()
    brace = block.find("{", start, end)
    value = _json_at(block, brace) if brace != -1 else None
    if value is not None and value[1] > end:
        end = block.find("\n", value[1])
    return block[start : end if end != -1 else len(block)]


def _unwrapped(found: str) -> str | None:
    """``found`` without Markdown, a ``\\boxed{}`` and a final full stop around it and with a
    minus sign next to its digits, or None when it holds no letter or digit."""
    boxed = extract_boxed(found)
    found = found if boxed is None else boxed
    end = len(found)
    while end and (found[end - 1].isspace() or found[end - 1] in "*`_."):
        end -= 1
    found = _MINUS_APART.sub(r"\2\1", _LEADING_WRAPPERS.sub("", found[:end]))
    return found if re.search(r"\w", found) else None


def split_final(text: Any) -> tuple[str, str] | None:
    """What stands before the final answer of ``text`` and the answer, both as they print, under
    :data:`DEFAULT_POLICY`; None when there is no final answer."""
    if not isinstance(text, str):
        return None
    body = plain_text(strip_reasoning(text))
    marked = after_final_line(body)
    if marked is not None and (found := _unwrapped(_first_answer(marked[1]))) is not None:
        return body[: marked[0]], found
    for found in (extract_tagged(body), extract_boxed(body)):
        if found is not None and (answer := _unwrapped(found)) is not None:
            return body[: body.rfind(found)], answer
    found = _trailing_json(body.rstrip(" \t\r\n*`."))
    return None if found is None else (body[: body.rfind(found)], found)


def final_answer(text: Any, policy: str = DEFAULT_POLICY) -> str | None:
    """The final-answer text ``policy`` reads from ``text``, or None (see the module doc)."""
    _check_policy(policy)
    if policy == "answer/1":
        return extract_final(text)
    found = split_final(text)
    return None if found is None else found[1]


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
    return None if match is None else _read_number(text, match)


def _readings(token: str) -> tuple[float, ...]:
    """The values a number token can mean under ``answer/2``: its :func:`_to_float` reading,
    then, for one separator followed by exactly three digits (``1.834``, ``1,834``), the decimal
    reading that :func:`_to_float` gives up for the thousands one.  A token with an exponent
    (``1.2e-5``, ``1,2e-5``) has one reading, with its separator as the decimal point."""
    compact = token.replace("\u00a0", "").replace("\u202f", "").replace(" ", "").rstrip(".,")
    scientific = _SCIENTIFIC.fullmatch(compact)
    if scientific is not None:
        sign, mantissa, exponent = scientific.groups()
        value = float(f"{mantissa.replace(',', '.')}e{exponent.replace('−', '-')}")
        if not math.isfinite(value):
            return ()
        return (-value if sign in ("-", "−", "–") else value,)
    first = _to_float(token)
    if first is None:
        return ()
    digits = compact.lstrip("-−–+")
    if _GROUP_OR_DECIMAL.fullmatch(digits):
        return (first, math.copysign(float(digits.replace(",", ".")), first))
    return (first,)


def _number_readings(text: str) -> list[tuple[float, ...]]:
    """Every number in ``text`` under ``answer/2``, in order: the readings of each one (see
    :func:`_readings`; only the thousands reading for an amount in đồng), each with its percent
    and scale applied."""
    text = unicodedata.normalize("NFC", text)
    found = []
    for match in _NUM_2.finditer(text):
        values = _readings(match.group(0).strip())
        if len(values) > 1 and (
            _VND_AFTER.match(text, match.end()) or _VND_BEFORE.search(text, 0, match.start())
        ):
            values = values[:1]  # a đồng amount has no decimals: "10.000 đồng" is ten thousand
        if values:
            found.append(tuple(_scaled(text, match, value) for value in values))
    return found


def _keyed(answer: Answer, expected: float, values: tuple[float, ...], policy: str) -> float:
    """The reading in ``values`` that matches ``expected``, else the first one."""
    return next((v for v in values if _close(answer, expected, v, policy)), values[0])


def _read_number(text: str, match: re.Match[str]) -> float | None:
    value = _to_float(match.group(0).strip())
    return None if value is None else _scaled(text, match, value)


def _scaled(text: str, match: re.Match[str], value: float) -> float:
    """``value``, the number ``match`` read in ``text``, with the percent sign or scale word
    that follows it applied."""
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


def _dates(text: str) -> set[date]:
    """Every date :func:`parse_date` can read in ``text``."""
    found = set()
    for pattern in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            value = parse_date(match.group(0))
            if value is not None:
                found.add(value)
    return found


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.casefold()).replace("đ", "d")
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", stripped).strip(" .")


def _tolerance(answer: Answer, expected: float, policy: str) -> float:
    """How far a right number may be from ``expected``: the key's tolerance, and nothing for a
    count, whose half-unit tolerance would take ``2.5`` periods for 2 and for 3."""
    tol = max(answer.abs_tol, answer.rel * abs(expected))
    counted = answer.unit in _COUNTED and expected.is_integer() and 0.5 <= tol < 1.0
    return (0.0 if counted and policy != "answer/1" else tol) + 1e-12


def _close(answer: Answer, expected: float, got: float | None, policy: str) -> bool:
    return got is not None and abs(got - expected) <= _tolerance(answer, expected, policy)


def _value(answer: Answer, expected: Any, got: Any, policy: str) -> float:
    if isinstance(expected, bool) or isinstance(expected, str):
        return float(isinstance(got, str | bool) and _fold(str(got)) == _fold(str(expected)))
    if isinstance(expected, int | float):
        if isinstance(got, str) and policy == "answer/1":
            got = parse_number(got)
        elif isinstance(got, str):
            readings = _number_readings(got)
            got = _keyed(answer, float(expected), readings[0], policy) if readings else None
        if isinstance(got, bool) or not isinstance(got, int | float):
            return 0.0
        return float(_close(answer, float(expected), float(got), policy))
    return float(got == expected)


def check(answer: Answer, response: str, *, policy: str = DEFAULT_POLICY) -> Verdict:
    """Grade ``response`` against ``answer`` under scorer ``policy``; the verdict says what was
    read and why."""
    _check_policy(policy)
    if policy == "answer/1":
        return _check_v1(answer, response)
    final = final_answer(response, policy)
    if final is None:
        return Verdict(0.0, None, "no final answer")
    kind = answer.type
    if kind == "number":
        expected = float(answer.value)
        readings = _number_readings(final)
        if not readings:
            return Verdict(0.0, final, "read None")
        values = [_keyed(answer, expected, reading, policy) for reading in readings]
        tol = _tolerance(answer, expected, policy)
        if any(abs(v - values[0]) > tol for v in values[1:]):
            return Verdict(0.0, final, "more than one number (ambiguous answer)")
        ok = _close(answer, expected, values[0], policy)
        return Verdict(float(ok), final, "within tolerance" if ok else f"read {values[0]}")
    if kind == "date":
        dates = _dates(final)
        if len(dates) > 1:
            return Verdict(0.0, final, "more than one date (ambiguous answer)")
        got = next(iter(dates), None) or parse_date(final)
        ok = got is not None and got.isoformat() == answer.value
        return Verdict(float(ok), final, "same date" if ok else f"read {got}")
    if kind == "choice":
        got = _option(answer, final)
        ok = got is not None and got == str(answer.value).upper()
        return Verdict(float(ok), final, "same option" if ok else f"read {got}")
    if kind == "json":
        parsed = _json_object(final, around="*`.$")
        if parsed is None:
            return Verdict(0.0, final, "final answer is not a JSON object")
        keys = set(answer.value) | {str(k) for k in parsed}
        hits = sum(_value(answer, answer.value[k], parsed.get(k), policy) for k in answer.value)
        value = hits / len(keys) if keys else 1.0
        return Verdict(value, final, f"{hits:g} of {len(keys)} keys (key and answer together)")
    if kind == "text":
        return _text_verdict(answer, final)
    if kind == "set":
        return _set_verdict(answer, final)
    raise TrainingDataError(f"unknown answer type {kind!r}")


def _text_verdict(answer: Answer, final: str) -> Verdict:
    ok = _fold(final) == _fold(str(answer.value))
    return Verdict(float(ok), final, "same text" if ok else "different text")


def _set_verdict(answer: Answer, final: str) -> Verdict:
    got = {_fold(p) for p in re.split(r"[;,]", final) if p.strip()}
    want = {_fold(str(v)) for v in answer.value}
    union = got | want
    value = len(got & want) / len(union) if union else 1.0
    return Verdict(value, final, f"jaccard {value:.3f}")


def _option(answer: Answer, final: str) -> str | None:
    """The one option letter ``final`` names under ``answer/2``, or None (none or several)."""
    letters = {o.upper() for o in answer.options if len(o) == 1 and o.isalpha()}
    if str(answer.value).upper() not in letters:  # options hold texts: letters label them
        letters = {chr(ord("A") + i) for i in range(len(answer.options) or 26)}
    negated = negated_options(final) & letters
    named = {m for m in re.findall(r"\b([A-Z])\b", final) if m in letters} - negated
    if len(named) == 1:
        return named.pop()
    lead = _LEADING_LETTER.match(final)
    if named and lead is not None and lead.group(1) in named:
        return lead.group(1)  # "B. A holdout seen twice ...": the letter, then its explanation
    if not named and not negated:
        bare = re.fullmatch(r"\(?([a-z])\)?\.?", final.strip())
        if bare is not None and bare.group(1).upper() in letters:
            return bare.group(1).upper()
    return None


def negated_options(text: str) -> set[str]:
    """The capital option letters ``text`` rules out (``not B``, ``except option C``,
    ``không phải B``)."""
    return set(_NEGATED.findall(text))


def _json_object(final: str, around: str = "") -> Mapping[str, Any] | None:
    """The JSON object in ``final`` from its first ``{``, with nothing after it but whitespace
    and the characters of ``around``."""
    start = final.find("{")
    found = _json_at(final, start) if start != -1 else None
    if found is None or final[found[1] :].strip(" \t\r\n" + around):
        return None
    return found[0] if isinstance(found[0], Mapping) else None


def _check_v1(answer: Answer, response: str) -> Verdict:
    """Policy ``answer/1``: the published Evalbench v1 grader, unchanged."""
    final = extract_final(response)
    if final is None:
        return Verdict(0.0, None, "no final answer line")
    kind = answer.type
    if kind == "number":
        got = parse_number(final)
        ok = _close(answer, float(answer.value), got, "answer/1")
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
        return _text_verdict(answer, final)
    if kind == "set":
        return _set_verdict(answer, final)
    if kind == "json":
        got = _json_object(final)
        if got is None:
            return Verdict(0.0, final, "final answer is not a JSON object")
        keys = list(answer.value)
        hits = sum(_value(answer, answer.value[k], got.get(k), "answer/1") for k in keys)
        value = hits / len(keys) if keys else 1.0
        return Verdict(value, final, f"{hits:g} of {len(keys)} keys")
    raise TrainingDataError(f"unknown answer type {kind!r}")


def score(answer: Answer, response: str, *, policy: str = DEFAULT_POLICY) -> float:
    return check(answer, response, policy=policy).score


def _text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence):
        parts = [m.get("content", "") for m in completion if isinstance(m, Mapping)]
        return parts[-1] if parts else ""
    return ""


def format_reward(completions: Sequence[Any], **kwargs: Any) -> list[float]:
    """1.0 for each completion with a final answer that :data:`DEFAULT_POLICY` reads, else 0.0
    (the same test as :func:`vietquant.training.rewards.format_ok`)."""
    return [float(final_answer(_text(c)) is not None) for c in completions]


def trl_reward(
    prompts: Sequence[Any], completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any
) -> list[float]:
    """TRL ``GRPOTrainer`` reward function: ``answer`` holds Answer dicts (or JSON text), graded
    under :data:`DEFAULT_POLICY` like :func:`vietquant.training.rewards.reward`."""
    out = []
    for completion, key in zip(completions, answer, strict=True):
        if isinstance(key, str):
            key = json.loads(key)
        out.append(score(Answer.from_dict(key), _text(completion)))
    return out


def _rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for i, line in _json_lines(Path(path).read_text(encoding="utf-8")):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise TrainingDataError(f"{path}:{i}: invalid JSON line") from None
        if not isinstance(row, dict) or "id" not in row:
            raise TrainingDataError(f"{path}:{i}: each row needs an id")
        rows.append(row)
    return rows


def score_file(
    examples_jsonl: Path, completions_jsonl: Path, *, policy: str = DEFAULT_POLICY
) -> dict[str, Any]:
    """Mean score of ``{id, completion}`` rows against example rows with an ``answer``, graded
    under scorer ``policy`` (recorded in the summary)."""
    _check_policy(policy)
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
        value = score(answer, _text(row.get("completion", "")), policy=policy)
        scores.append(value)
        by_task[task].append(value)
        by_domain[domain].append(value)

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    return {
        "policy": policy,
        "n": len(scores),
        "mean": mean(scores),
        "by_task": {k: mean(v) for k, v in sorted(by_task.items())},
        "by_domain": {k: mean(v) for k, v in sorted(by_domain.items())},
        "missing": len(keys) - len(seen),
    }
