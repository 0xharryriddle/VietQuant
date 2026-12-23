"""Numerical question answering over financial documents: tables, text, filings and spreadsheets.

Classic sets (FinQA, ConvFinQA, TAT-QA, MultiHiertt, DocFinQA), the program-of-thought sets
(FinanceMath, FinanceReasoning, BizBench) and the analyst sets (FinanceBench, FinanceQA, XFinBench,
SecQue).  Every adapter reads the files :mod:`vietquant.evals.fetch` put under ``raw_dir`` and
yields :class:`~vietquant.evals.core.EvalItem` in file order.

Scoring: a number is graded by the ``numeric`` scorer (a percentage and its fraction both count
unless the dataset states the unit: TAT-QA answers with scale ``percent`` are keyed in percent
points, so a fraction 100 times too small scores 0);
spans by ``token_f1``; yes/no and booleans by ``exact`` or ``label``; multiple choice by
``choice``.  Free-text analyst answers (FinanceBench, FinanceQA conceptual questions, SecQue) get a
``judge`` target holding the reference and a rubric; the spec says ``judge=True``, and running such
a benchmark needs a judge.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from vietquant.evals import program as _program  # noqa: F401  (registers the ``program`` scorer)
from vietquant.evals.benchmarks import (
    SYSTEM_CHOICE,
    SYSTEM_NUMBER,
    SYSTEM_SHORT,
    markdown_table,
)
from vietquant.evals.core import (
    BenchmarkSpec,
    EvalError,
    EvalItem,
    ReportedScore,
    Source,
    Target,
    item_id,
)

__all__ = ["ADAPTERS", "SPECS"]

_READ = "2026-12-04"
_FACTORS = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
_EN = {"decimal": "en"}  # English keys: 7.636 is 7.636, never 7,636
_MINUS = str.maketrans("\u2212\u2013\u2014", "---")

# ---------------------------------------------------------------------- shared readers


def _path(raw_dir: Path, rel: str) -> Path:
    path = raw_dir / rel
    if not path.is_file():
        raise EvalError(f"{rel} is not under {raw_dir}; fetch the benchmark first")
    return path


def _json(raw_dir: Path, rel: str) -> Any:
    with _path(raw_dir, rel).open(encoding="utf-8") as handle:
        return json.load(handle)


def _jsonl(raw_dir: Path, rel: str) -> Iterator[Any]:
    with _path(raw_dir, rel).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _csv(raw_dir: Path, rel: str) -> Iterator[dict[str, str]]:
    csv.field_size_limit(1 << 30)
    with _path(raw_dir, rel).open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def _json_array(raw_dir: Path, rel: str, chunk: int = 8 << 20) -> Iterator[Any]:
    """Elements of a top-level JSON array, one at a time (the DocFinQA files are 0.5 GB)."""
    decoder = json.JSONDecoder()
    buf, eof, started = "", False, False
    with _path(raw_dir, rel).open(encoding="utf-8") as handle:
        while True:
            buf = buf.lstrip(" \t\r\n,")
            if not buf:
                if eof:
                    raise EvalError(f"{rel}: the JSON array is not closed")
                more = handle.read(chunk)
                eof, buf = not more, more
                continue
            if not started:
                if buf[0] != "[":
                    raise EvalError(f"{rel}: expected a JSON array")
                buf, started = buf[1:], True
                continue
            if buf[0] == "]":
                return
            try:
                value, end = decoder.raw_decode(buf)
            except json.JSONDecodeError:
                more = handle.read(chunk)
                if not more:
                    raise EvalError(f"{rel}: truncated JSON array") from None
                buf += more
                continue
            yield value
            buf = buf[end:]


def _check_split(bench: str, split: str, allowed: Sequence[str]) -> None:
    if split not in allowed:
        raise EvalError(f"{bench} has splits {', '.join(allowed)}; not {split!r}")


def _messages(system: str, user: str) -> tuple[dict[str, str], ...]:
    return ({"role": "system", "content": system}, {"role": "user", "content": user})


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _number(text: Any) -> float | None:
    """A plain number written ``1,234.5`` (nothing else in the string), else None."""
    try:
        return float(str(text).strip().translate(_MINUS).replace(",", ""))
    except ValueError:
        return None


def _numeric(
    value: float,
    *,
    rel: float = 1e-2,
    abs_tol: float = 1e-9,
    also: Sequence[float] = (),
    meta: Mapping[str, Any] | None = None,
) -> Target:
    values = [value, *also]
    return Target(
        "numeric",
        values if len(values) > 1 else value,
        rel=rel,
        abs_tol=abs_tol,
        meta={**_EN, **(meta or {})},
    )


def _yes_no(value: str, meta: Mapping[str, Any] | None = None) -> Target:
    return Target("exact", value, meta=dict(meta or {}))


def _text_lines(parts: Iterable[Any]) -> str:
    return "\n".join(str(p).strip() for p in parts if str(p).strip())


def _html_table(html: str) -> str:
    """An HTML table (MultiHiertt) as a Markdown pipe table."""

    class Rows(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.rows: list[list[str]] = []
            self.cell: list[str] | None = None

        def handle_starttag(self, tag: str, attrs: Any) -> None:
            if tag == "tr":
                self.rows.append([])
            elif tag in {"td", "th"}:
                if not self.rows:
                    self.rows.append([])
                self.cell = []

        def handle_endtag(self, tag: str) -> None:
            if tag in {"td", "th"} and self.cell is not None:
                self.rows[-1].append(" ".join("".join(self.cell).split()))
                self.cell = None

        def handle_data(self, data: str) -> None:
            if self.cell is not None:
                self.cell.append(data)

    parser = Rows()
    parser.feed(html)
    parser.close()
    return markdown_table([r for r in parser.rows if any(r)])


# ---------------------------------------------------------------------- FinQA and ConvFinQA


def _finqa_context(raw: Mapping[str, Any]) -> str:
    return (
        f"Text before the table:\n{_text_lines(raw.get('pre_text', ()))}\n\n"
        f"Table:\n{markdown_table(raw['table'])}\n\n"
        f"Text after the table:\n{_text_lines(raw.get('post_text', ()))}"
    )


def _exe_target(value: Any, program: str) -> Target:
    meta = {"program": program}
    if isinstance(value, str):
        text = value.strip().lower()
        number = _number(text)
        if number is None:
            return _yes_no(text, meta)
        value = number
    return _numeric(float(value), meta=meta)


def _finqa(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("finqa", split, ("train", "dev", "test"))
    for row in _json(raw_dir, f"dataset/{split}.json"):
        qa = row["qa"]
        yield EvalItem(
            id=item_id("finqa", split, row["id"]),
            benchmark="finqa",
            split=split,
            messages=_messages(
                SYSTEM_NUMBER, f"{_finqa_context(row)}\n\nQuestion: {qa['question']}"
            ),
            target=_exe_target(qa["exe_ans"], qa.get("program", "")),
            group=str(row["id"]).rsplit("-", 1)[0],
            meta={
                "question": qa["question"],
                "id": row["id"],
                "program": qa.get("program", ""),
                "answer_text": qa["answer"],
            },
        )


def _fmt_turn(value: Any) -> str:
    return str(round(value, 5)) if isinstance(value, float) else str(value)


def _convfinqa(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("convfinqa", split, ("train", "dev"))
    for row in _json(raw_dir, f"data/{split}.json"):
        ann = row["annotation"]
        turns, programs, answers = (
            ann["dialogue_break"],
            ann["turn_program"],
            ann["exe_ans_list"],
        )
        if not len(turns) == len(programs) == len(answers):
            raise EvalError(f"convfinqa {row['id']}: turns, programs and answers differ in length")
        context = _finqa_context(row)
        for turn, (question, program, answer) in enumerate(
            zip(turns, programs, answers, strict=True), 1
        ):
            history = "".join(
                f"Q{j}: {turns[j - 1]}\nA{j}: {_fmt_turn(answers[j - 1])}\n" for j in range(1, turn)
            )
            if history:
                user = (
                    f"{context}\n\nConversation so far:\n{history}\n"
                    f"Current question (turn {turn}): {question}"
                )
            else:
                user = f"{context}\n\nQuestion: {question}"
            yield EvalItem(
                id=item_id("convfinqa", split, row["id"], turn),
                benchmark="convfinqa",
                split=split,
                messages=_messages(SYSTEM_NUMBER, user),
                target=_exe_target(answer, program),
                group=str(row["id"]),
                meta={
                    "question": question,
                    "id": row["id"],
                    "turn": turn,
                    "turns": len(turns),
                    "program": program,
                },
            )


# ---------------------------------------------------------------------- TAT-QA and MultiHiertt


def _tatqa_target(question: Mapping[str, Any]) -> Target:
    kind, answer, scale = question["answer_type"], question["answer"], question.get("scale", "")
    meta = {"answer_type": kind, "scale": scale, "derivation": question.get("derivation", "")}
    if kind in {"arithmetic", "count"} and not isinstance(answer, list):
        number = _number(answer)
        if number is not None:
            factor = _FACTORS.get(scale)
            return _numeric(
                number,
                abs_tol=0.005,
                also=[number * factor] if factor else (),
                # scale "percent" states the unit: 17.7 is 17.7%, and 0.177 is a slip of 100x
                meta={**meta, "unit": "percent"} if scale == "percent" else meta,
            )
    parts = answer if isinstance(answer, list) else [answer]
    return Target("token_f1", "; ".join(str(a) for a in parts), meta={**_EN, **meta})


def _tatqa(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("tatqa", split, ("train", "dev", "test"))
    name = "test_gold" if split == "test" else split
    for doc in _json(raw_dir, f"tatqa_dataset_{name}.json"):
        paragraphs = sorted(doc["paragraphs"], key=lambda p: p["order"])
        context = (
            f"Table:\n{markdown_table(doc['table']['table'])}\n\n"
            f"Text:\n{_text_lines(p['text'] for p in paragraphs)}"
        )
        for question in sorted(doc["questions"], key=lambda q: q["order"]):
            yield EvalItem(
                id=item_id("tatqa", split, question["uid"]),
                benchmark="tatqa",
                split=split,
                messages=_messages(SYSTEM_SHORT, f"{context}\n\nQuestion: {question['question']}"),
                target=_tatqa_target(question),
                group=str(doc["table"]["uid"]),
                meta={
                    "question": question["question"],
                    "uid": question["uid"],
                    "answer_type": question["answer_type"],
                    "scale": question.get("scale", ""),
                },
            )


def _multihiertt(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("multihiertt", split, ("train", "dev"))
    for row in _json(raw_dir, f"multihiertt_data/{split}.json"):
        qa = row["qa"]
        tables = "\n\n".join(
            f"Table {i}:\n{_html_table(html)}" for i, html in enumerate(row["tables"])
        )
        text = _text_lines(row["paragraphs"])
        answer = qa["answer"]
        meta = {"program": qa.get("program", "")}
        if isinstance(answer, str) and _number(answer) is None:
            target = _yes_no(answer.strip().lower(), meta)
        else:
            target = _numeric(float(str(answer).replace(",", "")), meta=meta)
        yield EvalItem(
            id=item_id("multihiertt", split, row["uid"]),
            benchmark="multihiertt",
            split=split,
            messages=_messages(SYSTEM_NUMBER, f"{text}\n\n{tables}\n\nQuestion: {qa['question']}"),
            target=target,
            group=str(row["uid"]),
            meta={"question": qa["question"], "uid": row["uid"], "program": qa.get("program", "")},
        )


# ---------------------------------------------------------------------- DocFinQA (long context)


def _docfinqa(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("docfinqa", split, ("train", "dev", "test"))
    for index, row in enumerate(_json_array(raw_dir, f"{split}.json")):
        context = row["Context"].replace("\t", " ")
        answer = str(row["Answer"]).strip()
        number = _number(answer.rstrip("%"))
        meta = {"program": row.get("Program", "")}
        if number is None:
            target = _yes_no(answer.lower(), meta)
        else:
            target = _numeric(number / 100 if answer.endswith("%") else number, meta=meta)
        yield EvalItem(
            id=item_id("docfinqa", split, index, _digest(row["Question"] + context[:2000])),
            benchmark="docfinqa",
            split=split,
            messages=_messages(
                SYSTEM_NUMBER,
                f"Annual report:\n{context}\n\nQuestion: {row['Question']}",
            ),
            target=target,
            group=_digest(context[:2000]),
            meta={"question": row["Question"], "index": index, "answer_text": answer},
        )


# ----------------------------------------------------------- FinanceMath and FinanceReasoning


def _financemath(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("financemath", split, ("validation", "test"))
    for row in _json(raw_dir, f"data/{split}.json"):
        tables = "\n\n".join(row.get("tables") or [])
        user = (f"{tables}\n\n" if tables else "") + f"Question: {row['question']}"
        yield EvalItem(
            id=item_id("financemath", split, row["question_id"]),
            benchmark="financemath",
            split=split,
            messages=_messages(SYSTEM_NUMBER, user),
            target=_numeric(float(row["ground_truth"]), rel=0.0015, abs_tol=5e-4),
            group=str(row["question_id"]),
            meta={
                "question": row["question"],
                "question_id": row["question_id"],
                "topic": row.get("topic", ""),
            },
        )


_FR_LEVELS = ("easy", "medium", "hard")


def _financereasoning(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("financereasoning", split, (*_FR_LEVELS, "all"))
    for level in _FR_LEVELS if split == "all" else (split,):
        for row in _json(raw_dir, f"FinanceReasoning/{level}.json"):
            truth = row["ground_truth"]
            if isinstance(truth, bool):
                target = Target("exact", ["true", "yes"] if truth else ["false", "no"])
            else:
                target = _numeric(float(truth), rel=0.002)
            context = str(row.get("context") or "").strip()
            user = (f"Context:\n{context}\n\n" if context else "") + f"Question: {row['question']}"
            yield EvalItem(
                id=item_id("financereasoning", level, row["question_id"]),
                benchmark="financereasoning",
                split=split,
                messages=_messages(SYSTEM_NUMBER, user),
                target=target,
                group=str(row["question_id"]),
                meta={
                    "question": row["question"],
                    "question_id": row["question_id"],
                    "level": level,
                },
            )


# ---------------------------------------------------------------------- BizBench

_BIZ_INSTRUCTIONS = {
    "SEC-NUM": "Report the value of the financial data element named below, as the text states "
    "it, in the units used there.",
    "ConvFinQA": "Answer the last question of the conversation with a number.",
    "TAT-QA": "Answer the question with a number or the exact words from the text.",
    "CodeTAT-QA": "Answer the question with a number computed from the table.",
    "CodeFinQA": "Answer the question with a number computed from the text.",
    "FinCode": "Solve the problem and give the number.",
}
_BIZ_SKIPPED = frozenset({"FormulaEval"})  # needs a sandbox to run generated code


def _bizbench(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("bizbench", split, ("train", "test"))
    for index, row in enumerate(_jsonl(raw_dir, f"rows/default/{split}.jsonl")):
        task = row["task"]
        if task in _BIZ_SKIPPED:
            continue
        context = row.get("context") or ""
        answer = str(row["answer"]).strip()
        meta = {"task": task, "index": index}
        item_meta = {"question": row["question"], **meta}
        if task == "FinKnow":
            options = list(row["options"])
            letters = [chr(ord("A") + i) for i in range(len(options))]
            choices = "\n".join(
                f"{letter}. {text}" for letter, text in zip(letters, options, strict=True)
            )
            user = f"{row['question']}\n\n{choices}"
            target = Target("choice", letters[int(answer)], options=tuple(options), meta=meta)
            system = SYSTEM_CHOICE
        else:
            if task not in _BIZ_INSTRUCTIONS:
                raise EvalError(f"bizbench: unknown task {task!r}")
            user = f"{_BIZ_INSTRUCTIONS[task]}\n\n"
            if context:
                user += f"{context.strip()}\n\n"
            user += (
                f"Question: {row['question']}"
                if task != "SEC-NUM"
                else f"Element: {row['question']}"
            )
            number = _number(answer)
            target = (
                _numeric(number, meta=meta)
                if number is not None
                else Target("token_f1", answer, meta={**_EN, **meta})
            )
            system = SYSTEM_SHORT
        yield EvalItem(
            id=item_id("bizbench", split, index, task),
            benchmark="bizbench",
            split=split,
            messages=_messages(system, user),
            target=target,
            group=f"{task}:{_digest(context) if context else index}",
            meta=item_meta,
        )


# ---------------------------------------------------------------------- analyst sets (judged)

_RUBRIC = (
    "The response is correct when its final answer reaches the same conclusion and gives the same "
    "key figures as the reference (rounding and equivalent units are fine, extra explanation is "
    "fine).  A wrong figure, a contradicting conclusion, a missing figure the question asks for "
    "or a refusal is incorrect."
)
_PLAIN = re.compile(
    r"^\(?\$?\s*(-?[\d,]*\.?\d+)\s*(%?)\)?\s*(?:\(?(?:in\s+)?(thousand|million|billion)s?\)?)?$",
    re.I,
)
_Q_UNIT = re.compile(r"\bin\s+(?:usd\s+|\$\s*)?(thousand|million|billion)s?\b", re.I)


def _plain_answer(answer: str, question: str = "") -> tuple[float, list[float]] | None:
    """``(value, other accepted values)`` of an answer that is just a number, else None."""
    match = _PLAIN.match(answer.strip().replace("$ ", "$"))
    if match is None:
        return None
    number = _number(match.group(1))
    if number is None:
        return None
    value = number / 100 if match.group(2) else number
    unit = match.group(3) or (_Q_UNIT.search(question) or [None, None])[1]
    factor = _FACTORS.get((unit or "").lower())
    return value, [value * factor] if factor and not match.group(2) else []


def _judge(reference: str, question: str, **extra: Any) -> Target:
    return Target(
        "judge",
        reference,
        meta={"rubric": _RUBRIC, "reference": reference, "question": question, **extra},
    )


def _financebench(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("financebench", split, ("test",))
    for row in _jsonl(raw_dir, "financebench_merged.jsonl"):
        evidence = "\n\n".join(
            f"[{e.get('doc_name', row['doc_name'])}, page {e.get('evidence_page_num', '?')}]\n"
            f"{e['evidence_text']}"
            for e in row.get("evidence") or []
        )
        user = (
            f"Company: {row['company']}\nDocument: {row['doc_name']}\n\n"
            f"Evidence:\n{evidence}\n\nQuestion: {row['question']}"
        )
        plain = _plain_answer(row["answer"], row["question"])
        meta = {"question_type": row["question_type"], "justification": row.get("justification")}
        if plain:
            target = _numeric(plain[0], also=plain[1], meta=meta)
        else:
            target = _judge(row["answer"], row["question"], **meta)
        yield EvalItem(
            id=item_id("financebench", row["financebench_id"]),
            benchmark="financebench",
            split=split,
            messages=_messages(SYSTEM_SHORT, user),
            target=target,
            group=str(row["doc_name"]),
            meta={
                "question": row["question"],
                "financebench_id": row["financebench_id"],
                "company": row["company"],
                "doc_name": row["doc_name"],
                "question_type": row["question_type"],
                "question_reasoning": row.get("question_reasoning"),
                "rule_scored": bool(plain),
            },
        )


def _financeqa(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("financeqa", split, ("test",))
    for index, row in enumerate(_csv(raw_dir, "FinanceQA/test.csv")):
        plain = _plain_answer(row["answer"], row["question"])
        meta = {"question_type": row["question_type"]}
        if plain:
            target = _numeric(plain[0], also=plain[1], meta=meta)
        else:
            target = _judge(row["answer"], row["question"], **meta)
        yield EvalItem(
            id=item_id("financeqa", index, _digest(row["question"] + row["context"][:500])),
            benchmark="financeqa",
            split=split,
            messages=_messages(
                SYSTEM_SHORT,
                f"Company: {row['company']} ({row['file_name']})\n\n"
                f"Context:\n{row['context'].strip()}\n\nQuestion: {row['question'].strip()}",
            ),
            target=target,
            group=str(row["file_name"]),
            meta={
                "question": row["question"].strip(),
                "index": index,
                "company": row["company"],
                "question_type": row["question_type"],
                "rule_scored": bool(plain),
            },
        )


_CHOICE_LINE = re.compile(r"^\s*([A-Z])[.)]\s*(.*)$")


def _xfinbench(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("xfinbench", split, ("validation", "test"))
    for row in _csv(raw_dir, f"{split}_set.csv"):
        if (row.get("figure") or "").strip():
            continue  # needs the image
        task, truth = row["task"], row["ground_truth"].strip()
        meta = {"task": task, "fin_capability": row["fin_capability"]}
        question = row["question"].strip()
        system, user = SYSTEM_NUMBER, question
        lines = [m.groups() for ln in row["choice"].splitlines() if (m := _CHOICE_LINE.match(ln))]
        if task == "mcq" and lines and re.fullmatch(r"[A-Z]+", truth):
            user = f"{question}\n\n" + "\n".join(f"{letter}. {text}" for letter, text in lines)
            target = Target("choice", truth, options=tuple(t.strip() for _, t in lines), meta=meta)
            system = SYSTEM_CHOICE
        elif task == "bool":
            user = f"{question}\n\nIs the statement true or false?"
            target = Target(
                "label",
                "True" if _number(truth) == 1.0 else "False",
                options=("True", "False"),
                meta=meta,
            )
            system = (
                "You are a careful finance expert. Think it through, then end with one line "
                "that starts with 'Final answer:' followed by True or False."
            )
        else:  # calculations, and the few multiple-choice rows whose key is a number
            number = _number(truth)
            if number is None:  # e.g. two values: '56.14, -85.77'
                target = Target("token_f1", truth, meta={**_EN, **meta})
            else:
                target = _numeric(number, abs_tol=0.005 if abs(number) >= 1 else 1e-9, meta=meta)
        yield EvalItem(
            id=item_id("xfinbench", split, row["id"]),
            benchmark="xfinbench",
            split=split,
            messages=_messages(system, user),
            target=target,
            group=str(row["id"]),
            meta={"question": question, **meta, "id": row["id"]},
        )


_SECQUE_FILES = (
    "SECQUE_benchmark_Analysis.jsonl",
    "SECQUE_benchmark_Comparison.jsonl",
    "SECQUE_benchmark_Ratio.jsonl",
    "SECQUE_benchmark_Risk.jsonl",
)


def _secque(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("secque", split, ("test",))
    for name in _SECQUE_FILES:
        for row in _jsonl(raw_dir, name):
            context = str(row["context_markdown_with_headers"]).strip()
            yield EvalItem(
                id=item_id("secque", row["QID"]),
                benchmark="secque",
                split=split,
                messages=_messages(
                    SYSTEM_SHORT,
                    f"SEC filing excerpt:\n{context}\n\nQuestion: {row['Question']}",
                ),
                target=_judge(
                    str(row["ground_truth_answer"]),
                    row["Question"],
                    question_type=row["question_type"],
                ),
                group=str(row["accession_number"]),
                meta={
                    "question": row["Question"],
                    "qid": row["QID"],
                    "question_type": row["question_type"],
                    "accession_number": row["accession_number"],
                },
            )


# ---------------------------------------------------------------------- specs

_HF = "https://huggingface.co/datasets/"


def _gh(repo: str, revision: str, *paths: str) -> Source:
    return Source("github", repo, revision, paths)


def _hf(repo: str, revision: str, *paths: str) -> Source:
    return Source("hf", repo, revision, paths)


SPECS: tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        id="finqa",
        title="FinQA",
        domain="finance",
        family="numeric_qa",
        tier="core",
        languages=("en",),
        license="MIT",
        paper="https://arxiv.org/abs/2109.00122",
        year=2021,
        sources=(
            _gh(
                "czyssrs/FinQA",
                "0f16e2867befa6840783e58be38c9efb9229d742",
                "dataset/train.json",
                "dataset/dev.json",
                "dataset/test.json",
            ),
        ),
        eval_split="test",
        train_splits=("train",),
        metric="execution accuracy against exe_ans (numeric, 1% tolerance; a percentage and its "
        "fraction both count; yes/no exact)",
        scorer="numeric",
        description="Numerical reasoning over earnings-report tables and text (S&P 500). Each "
        "question comes with the gold program in `meta.program`; the `program` scorer grades "
        "a model-written program instead of a number.",
        homepage="https://github.com/czyssrs/FinQA",
        tags=("table", "text", "program", "rlvr"),
        reported=(
            ReportedScore(
                "FinQANet-RoBERTa-large",
                61.24,
                "https://github.com/czyssrs/FinQA",
                _READ,
                "execution accuracy on the test set after the 2022-05 retriever leak fix; the "
                "official metric runs the predicted program, rounded to 5 decimals",
            ),
            ReportedScore(
                "Fin-R1 (7B)",
                76.0,
                "https://github.com/SUFE-AIFLM-Lab/Fin-R1",
                _READ,
                "Fin-R1 README table; the evaluation sample size is not stated",
            ),
            ReportedScore(
                "DeepSeek-R1",
                71.0,
                "https://github.com/SUFE-AIFLM-Lab/Fin-R1",
                _READ,
                "Fin-R1 README table; the evaluation sample size is not stated",
            ),
            ReportedScore(
                "Fino1-14B",
                74.18,
                "https://github.com/The-FinAI/Fino1",
                _READ,
                "Fino1 README, FinQA in the Fino1 reasoning format with GPT answer extraction",
            ),
            ReportedScore(
                "DeepSeek-V3",
                73.20,
                "https://github.com/The-FinAI/Fino1",
                _READ,
                "Fino1 README, same harness as Fino1-14B",
            ),
            ReportedScore(
                "GPT-4o",
                72.49,
                "https://github.com/The-FinAI/Fino1",
                _READ,
                "Fino1 README, same harness as Fino1-14B",
            ),
            ReportedScore(
                "o3-mini",
                60.87,
                "https://github.com/The-FinAI/Fino1",
                _READ,
                "Fino1 README, same harness as Fino1-14B",
            ),
        ),
    ),
    BenchmarkSpec(
        id="convfinqa",
        title="ConvFinQA",
        domain="finance",
        family="numeric_qa",
        tier="core",
        languages=("en",),
        license="MIT",
        paper="https://arxiv.org/abs/2210.03849",
        year=2022,
        sources=(_gh("czyssrs/ConvFinQA", "cf3eed2d5984960bf06bb8145bcea5e80b0222a6", "data.zip"),),
        eval_split="dev",
        train_splits=("train",),
        metric="execution accuracy per turn (numeric, 1% tolerance); prior turns are given with "
        "their gold answers",
        scorer="numeric",
        description="Multi-turn numerical conversations over FinQA documents, one item per turn "
        "(dev: 421 conversations, 1,490 turns), grouped by conversation. The test answers are "
        "hidden upstream, so dev is the evaluation split.",
        homepage="https://github.com/czyssrs/ConvFinQA",
        tags=("table", "text", "dialogue", "rlvr"),
        reported=(
            ReportedScore(
                "Fin-R1 (7B)",
                85.0,
                "https://github.com/SUFE-AIFLM-Lab/Fin-R1",
                _READ,
                "Fin-R1 README table; the evaluation sample size is not stated",
            ),
            ReportedScore(
                "DeepSeek-R1",
                82.0,
                "https://github.com/SUFE-AIFLM-Lab/Fin-R1",
                _READ,
                "Fin-R1 README table; the evaluation sample size is not stated",
            ),
        ),
    ),
    BenchmarkSpec(
        id="tatqa",
        title="TAT-QA",
        domain="finance",
        family="numeric_qa",
        tier="core",
        languages=("en",),
        license="CC BY 4.0",
        paper="https://arxiv.org/abs/2105.07624",
        year=2021,
        sources=(
            _hf(
                "next-tat/TAT-QA",
                "c96247f5077eac447f63527fd3dcfdc58bb56d6a",
                "tatqa_dataset_train.json",
                "tatqa_dataset_dev.json",
                "tatqa_dataset_test_gold.json",
            ),
        ),
        eval_split="test",
        train_splits=("train",),
        metric="span and multi-span answers: token F1; arithmetic and count answers: numeric "
        "match (scale-aware: 17.7 with scale percent, never 0.177; 273 or 273 million)",
        scorer="token_f1",
        description="Hybrid table-and-text questions over annual reports with span, multi-span, "
        "arithmetic and count answers. The test split is the published gold file.",
        homepage="https://nextplusplus.github.io/TAT-QA/",
        tags=("table", "text", "span", "rlvr"),
        reported=(
            ReportedScore(
                "TagOp",
                58.0,
                "https://arxiv.org/abs/2105.07624",
                _READ,
                "F1 on the 2021 test set, official metric",
            ),
            ReportedScore(
                "Expert human",
                90.8,
                "https://arxiv.org/abs/2105.07624",
                _READ,
                "F1, official metric",
            ),
        ),
    ),
    BenchmarkSpec(
        id="multihiertt",
        title="MultiHiertt",
        domain="finance",
        family="numeric_qa",
        tier="extended",
        languages=("en",),
        license="MIT",
        paper="https://arxiv.org/abs/2206.01347",
        year=2022,
        sources=(
            _hf(
                "yilunzhao/MultiHiertt",
                "f18473da528dede3d9ce2274366d9ee8102ea0fd",
                "multihiertt_data/train.json",
                "multihiertt_data/dev.json",
            ),
        ),
        eval_split="dev",
        train_splits=("train",),
        metric="numeric match on the answer (1% tolerance); yes/no exact",
        scorer="numeric",
        description="Numerical reasoning over long financial reports with several hierarchical "
        "tables (HTML, rendered here as Markdown). The test answers are hidden upstream, so dev "
        "is the evaluation split. Prompts are long.",
        homepage="https://github.com/psunlpgroup/MultiHiertt",
        tags=("table", "long", "rlvr"),
    ),
    BenchmarkSpec(
        id="docfinqa",
        title="DocFinQA",
        domain="finance",
        family="long_context",
        tier="extended",
        languages=("en",),
        license="MIT",
        paper="https://arxiv.org/abs/2401.06915",
        year=2024,
        sources=(
            _hf(
                "kensho/DocFinQA",
                "64ebaff62f692495bcc182f45cf9a9606251b19b",
                "train.json",
                "dev.json",
                "test.json",
            ),
        ),
        eval_split="test",
        train_splits=("train",),
        metric="numeric match on the answer (1% tolerance); yes/no exact",
        scorer="numeric",
        description="FinQA questions over the full SEC filing (about 123k words per item; the "
        "files are 0.5 to 3.6 GB, so fetch one split at a time). The gold program is mostly "
        "empty upstream.",
        homepage="https://huggingface.co/datasets/kensho/DocFinQA",
        tags=("long", "filing"),
    ),
    BenchmarkSpec(
        id="financemath",
        title="FinanceMath (KnowledgeMath)",
        domain="quant",
        family="numeric_qa",
        tier="core",
        languages=("en",),
        license="MIT",
        paper="https://arxiv.org/abs/2311.09797",
        year=2024,
        sources=(
            _gh(
                "yale-nlp/FinanceMath",
                "bdc2b6b04252aa09630b66ec1e2a5c98e5a2794c",
                "data/validation.json",
                "data/test.json",
            ),
        ),
        eval_split="test",
        metric="numeric match within 0.15% relative error (the official tolerance)",
        scorer="numeric",
        description="College-level finance problems with Markdown tables (1,000 test, 200 "
        "validation). The Hugging Face copy is gated; this benchmark reads the identical "
        "GitHub copy, which is not. The test ground truth was released in July 2026.",
        homepage="https://github.com/yale-nlp/FinanceMath",
        tags=("table", "college"),
        reported=(
            ReportedScore(
                "GPT-4o",
                60.9,
                "https://arxiv.org/abs/2311.09797",
                _READ,
                "chain-of-thought, best of 44 models at publication; official metric with "
                "model-based answer extraction",
            ),
        ),
    ),
    BenchmarkSpec(
        id="financereasoning",
        title="FinanceReasoning",
        domain="quant",
        family="numeric_qa",
        tier="core",
        languages=("en",),
        license="CC BY 4.0",
        paper="https://arxiv.org/abs/2506.05828",
        year=2025,
        sources=(
            _hf(
                "BUPT-Reasoning-Lab/FinanceReasoning",
                "c9c31bbff9ec4f7b72d47203062fd1fb4721c6c3",
                "FinanceReasoning/easy.json",
                "FinanceReasoning/medium.json",
                "FinanceReasoning/hard.json",
            ),
        ),
        eval_split="all",
        metric="numeric match within 0.2% relative error (the official tolerance); booleans exact",
        scorer="numeric",
        description="Financial numerical reasoning with Python-checked answers: easy (1,000), "
        "medium (1,000) and hard (238). Splits are `easy`, `medium`, `hard` and `all`.",
        homepage="https://github.com/BUPT-Reasoning-Lab/FinanceReasoning",
        tags=("table", "reasoning", "frontier"),
        reported=(
            ReportedScore(
                "OpenAI o1 (program of thought)",
                89.1,
                "https://arxiv.org/abs/2506.05828",
                _READ,
                "best model in the paper's abstract, Hard subset, program-of-thought prompting",
            ),
        ),
    ),
    BenchmarkSpec(
        id="bizbench",
        title="BizBench",
        domain="business",
        family="numeric_qa",
        tier="core",
        languages=("en",),
        license="Apache-2.0",
        paper="https://arxiv.org/abs/2311.06602",
        year=2023,
        sources=(
            Source(
                "hf_rows",
                "kensho/bizbench",
                "0a793f2f886156902c72b4a22cab82bb9dceaecf",
                config="default",
                split="train",
            ),
            Source(
                "hf_rows",
                "kensho/bizbench",
                "0a793f2f886156902c72b4a22cab82bb9dceaecf",
                config="default",
                split="test",
            ),
        ),
        eval_split="test",
        train_splits=("train",),
        metric="numeric match on the answer (1% tolerance); FinKnow by option letter",
        scorer="numeric",
        description="Quantitative reasoning in business: SEC-NUM, CodeFinQA, CodeTAT-QA, "
        "ConvFinQA and TAT-QA extractions, FinCode and FinKnow multiple choice. FormulaEval "
        "(50 code-completion items) is left out because it needs a sandbox to run code. Rows "
        "come through the datasets-server (no pyarrow needed).",
        homepage="https://huggingface.co/datasets/kensho/bizbench",
        tags=("business", "rlvr"),
    ),
    BenchmarkSpec(
        id="financebench",
        title="FinanceBench",
        domain="finance",
        family="numeric_qa",
        tier="extended",
        languages=("en",),
        license="CC BY-NC 4.0",
        paper="https://arxiv.org/abs/2311.11944",
        year=2023,
        sources=(
            _hf(
                "PatronusAI/financebench",
                "e04404e3a97f69f79c14d42f24981a1c9c3bcd18",
                "financebench_merged.jsonl",
            ),
        ),
        eval_split="test",
        commercial=False,
        metric="answers that are a plain number: numeric match (1% tolerance, units accepted); "
        "all others: LLM judge against the reference answer and rubric",
        scorer="numeric",
        judge=True,
        description="The 150 open questions on SEC filings, answered here from the gold evidence "
        "snippets (an oracle-retrieval setting, not the paper's full-filing setting). Numeric "
        "answers are rule-scored; the rest need a judge. NC licence: evaluation only.",
        homepage="https://github.com/patronus-ai/financebench",
        tags=("filing", "analyst", "judge"),
    ),
    BenchmarkSpec(
        id="financeqa",
        title="FinanceQA",
        domain="finance",
        family="numeric_qa",
        tier="extended",
        languages=("en",),
        license="Apache-2.0",
        paper="https://arxiv.org/abs/2501.18062",
        year=2025,
        sources=(
            _hf(
                "AfterQuery/FinanceQA",
                "6eb03b46c2e7f71ad52f7db4d12a9eabd523f575",
                "FinanceQA/test.csv",
            ),
        ),
        eval_split="test",
        metric="answers that are a plain number: numeric match (1% tolerance, units accepted); "
        "conceptual and descriptive answers: LLM judge against the reference",
        scorer="numeric",
        judge=True,
        description="148 hedge-fund and investment-bank style analyst tasks (basic, assumption "
        "and conceptual) over filings, answered from the provided context.",
        homepage="https://huggingface.co/datasets/AfterQuery/FinanceQA",
        tags=("filing", "analyst", "judge", "frontier"),
    ),
    BenchmarkSpec(
        id="xfinbench",
        title="XFinBench",
        domain="finance",
        family="numeric_qa",
        tier="extended",
        languages=("en",),
        license="MIT",
        paper="https://arxiv.org/abs/2508.15861",
        year=2025,
        sources=(
            _hf(
                "Zhihan/XFinBench",
                "9eb2a9d985e7a30de55b21de84eba176961453e0",
                "validation_set.csv",
                "test_set.csv",
            ),
        ),
        eval_split="test",
        metric="calculation: numeric match (1% tolerance); multiple choice: option letter; "
        "true/false: label (reports macro-F1 and MCC)",
        scorer="numeric",
        description="Graduate-level finance: terminology, temporal reasoning, forecasting, "
        "scenario planning and numerical modelling. The 22 items per file that need an image "
        "are skipped (text-only run).",
        homepage="https://github.com/Zhihan72/XFinBench",
        tags=("frontier", "mixed"),
        reported=(
            ReportedScore(
                "OpenAI o1",
                67.3,
                "https://arxiv.org/abs/2508.15861",
                _READ,
                "overall accuracy of the best text-only model in the paper (all splits and "
                "modalities, its own protocol)",
            ),
        ),
    ),
    BenchmarkSpec(
        id="secque",
        title="SecQue",
        domain="finance",
        family="numeric_qa",
        tier="extended",
        languages=("en",),
        license="MIT",
        paper="https://arxiv.org/abs/2504.04596",
        year=2025,
        sources=(
            _hf("nogabenyoash/SecQue", "894196b8764a9326be8d51d5689b63e68462dae2", *_SECQUE_FILES),
        ),
        eval_split="test",
        metric="LLM judge against the reference answer (the paper uses an ensemble of judges)",
        scorer="token_f1",
        judge=True,
        description="565 analyst questions (analysis, comparison, ratio, risk) over SEC filing "
        "excerpts; the excerpt is given as Markdown.",
        homepage="https://huggingface.co/datasets/nogabenyoash/SecQue",
        tags=("filing", "analyst", "judge", "frontier"),
    ),
)

ADAPTERS: dict[str, Callable[[Path, str], Iterable[EvalItem]]] = {
    "finqa": _finqa,
    "convfinqa": _convfinqa,
    "tatqa": _tatqa,
    "multihiertt": _multihiertt,
    "docfinqa": _docfinqa,
    "financemath": _financemath,
    "financereasoning": _financereasoning,
    "bizbench": _bizbench,
    "financebench": _financebench,
    "financeqa": _financeqa,
    "xfinbench": _xfinbench,
    "secque": _secque,
}
