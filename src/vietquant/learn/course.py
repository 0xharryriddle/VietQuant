"""The ``vietquant learn`` course: eighteen lessons in Vietnamese and English with graded exercises.

Lessons are Markdown files shipped as package data (``lessons/<lang>/NN-<slug>.md``) with a small
front matter (``id``, ``title``, ``summary``, ``exercises``).  Their runnable code blocks are
executed by the test-suite, and a block fenced as ``output`` right after one states what it
prints.

Exercises are drawn from :mod:`vietquant.training.tasks`.  For one student the seed of every
exercise is a hash of ``(student id, lesson id, number, generator)``, so a student always gets
the same questions and different students get different numbers.  Answers are graded by
:mod:`vietquant.training.verify`; a text with no ``Final answer:`` / ``Đáp án:`` line is read as
the final answer itself.  The prompt is shown without the answer; the worked solution is shown
after a correct submission, or on request, in which case the exercise does not count as done.

Progress is one JSON file (``progress.json``) in a directory the caller gives, or
``~/.vietquant/learn`` when none is given.  It holds counts and flags, never timestamps, so equal
histories give equal files.  It is local: nothing leaves the machine.

Honest limits: the exercises check arithmetic and concepts, not judgement, and the lessons teach
method and Vietnamese market rules as of late 2026, not investment decisions.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

__all__ = [
    "LANGS",
    "SCHEMA",
    "Exercise",
    "Grade",
    "Lesson",
    "LearnError",
    "default_dir",
    "exercise",
    "exercises_for",
    "get_lesson",
    "grade",
    "list_lessons",
    "progress",
    "reveal",
]

SCHEMA = "vietquant.learn/1"
LANGS = ("vi", "en")
_STUDENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@-]{0,63}$")
_FRONT = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)
_FILE = re.compile(r"^(\d{2})-([a-z][a-z0-9-]*)\.md$")
_ID = re.compile(r"^[a-z][a-z0-9_]*$")


class LearnError(ValueError):
    """Unknown lesson, language or student, a bad exercise number, or a damaged progress file."""


@dataclass(frozen=True)
class Lesson:
    id: str
    number: int
    lang: str
    title: str
    summary: str
    body: str
    exercises: tuple[str, ...]  # generator names, one exercise each


@dataclass(frozen=True)
class Exercise:
    lesson: str
    number: int  # 1-based
    task: str  # generator name
    seed: int
    lang: str
    prompt: str
    system: str
    solution: (
        str  # worked steps and the final line; shown only after a correct answer or on request
    )


@dataclass(frozen=True)
class Grade:
    correct: bool
    score: float
    reason: str
    extracted: str | None
    solution: str | None  # set when correct


def default_dir() -> Path:
    """``~/.vietquant/learn``: used only when the caller gives no directory."""
    return Path.home() / ".vietquant" / "learn"


def _lang(lang: str) -> str:
    if lang not in LANGS:
        raise LearnError("lang: vi or en")
    return lang


def _student(student: str) -> str:
    if not isinstance(student, str) or not _STUDENT.match(student):
        raise LearnError(
            "student: 1 to 64 of letters, digits, '.', '_', '@', '-'; first is a letter or digit"
        )
    return student


# --------------------------------------------------------------------------------- lessons


def _parse(name: str, lang: str, text: str) -> Lesson:
    match = _FILE.match(name)
    parsed = _FRONT.match(text.replace("\r\n", "\n"))
    if match is None or parsed is None:
        raise LearnError(f"lessons/{lang}/{name}: expected NN-id.md with a front matter block")
    meta: dict[str, str] = {}
    for line in parsed.group(1).splitlines():
        key, sep, value = line.partition(":")
        if not sep or not key.strip():
            raise LearnError(f"lessons/{lang}/{name}: bad front matter line {line!r}")
        meta[key.strip()] = value.strip()
    for key in ("id", "title", "summary", "exercises"):
        if not meta.get(key):
            raise LearnError(f"lessons/{lang}/{name}: front matter needs {key}")
    if not _ID.match(meta["id"]):
        raise LearnError(f"lessons/{lang}/{name}: id must match [a-z][a-z0-9_]*")
    exercises = tuple(x.strip() for x in meta["exercises"].split(",") if x.strip())
    return Lesson(
        id=meta["id"],
        number=int(match.group(1)),
        lang=lang,
        title=unicodedata.normalize("NFC", meta["title"]),
        summary=unicodedata.normalize("NFC", meta["summary"]),
        body=unicodedata.normalize("NFC", parsed.group(2).strip("\n")) + "\n",
        exercises=exercises,
    )


def list_lessons(lang: str = "vi") -> tuple[Lesson, ...]:
    """The lessons in course order."""
    folder = resources.files("vietquant.learn").joinpath("lessons", _lang(lang))
    # by name: the resources of a zipped install are not orderable paths
    items = sorted((p for p in folder.iterdir() if p.name.endswith(".md")), key=lambda p: p.name)
    lessons = tuple(_parse(p.name, lang, p.read_text(encoding="utf-8")) for p in items)
    if [lesson.number for lesson in lessons] != list(range(1, len(lessons) + 1)):
        raise LearnError(f"lessons/{lang}: numbers must run 01, 02, … without gaps")
    if len({lesson.id for lesson in lessons}) != len(lessons):
        raise LearnError(f"lessons/{lang}: lesson ids must be unique")
    return lessons


def get_lesson(ref: str | int, lang: str = "vi") -> Lesson:
    """A lesson by id (``returns``) or by number (``1`` or ``"01"``)."""
    lessons = list_lessons(lang)
    text = str(ref).strip()
    for lesson in lessons:
        if text == lesson.id or (text.isdigit() and int(text) == lesson.number):
            return lesson
    ids = ", ".join(f"{x.number}={x.id}" for x in lessons)
    raise LearnError(f"lesson {ref!r}: not found; choose one of {ids}")


# ------------------------------------------------------------------------------- exercises


def _seed(student: str, lesson: str, number: int, task: str) -> int:
    digest = hashlib.sha256(f"{student}\x00{lesson}\x00{number}\x00{task}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31)


def _build(lesson: Lesson, number: int, student: str, lang: str) -> tuple[Exercise, Any]:
    from vietquant.training.tasks import generate

    student = _student(student)
    if (
        isinstance(number, bool)
        or not isinstance(number, int)
        or not 1 <= number <= len(lesson.exercises)
    ):
        raise LearnError(f"exercise: a number from 1 to {len(lesson.exercises)}")
    task = lesson.exercises[number - 1]
    seed = _seed(student, lesson.id, number, task)
    example = generate(task, seed=seed, lang=_lang(lang))
    shown = Exercise(
        lesson=lesson.id,
        number=number,
        task=task,
        seed=seed,
        lang=lang,
        prompt=example.prompt,
        system=example.system,
        solution=example.response(),
    )
    return shown, example


def exercises_for(lesson: Lesson | str, student: str, lang: str = "vi") -> list[Exercise]:
    """Every exercise of ``lesson`` for ``student``, in order."""
    lesson = lesson if isinstance(lesson, Lesson) else get_lesson(lesson, lang)
    return [_build(lesson, n, student, lang)[0] for n in range(1, len(lesson.exercises) + 1)]


def exercise(lesson: Lesson | str, number: int, student: str, lang: str = "vi") -> Exercise:
    """Exercise ``number`` (1-based) of ``lesson`` for ``student``."""
    lesson = lesson if isinstance(lesson, Lesson) else get_lesson(lesson, lang)
    return _build(lesson, number, student, lang)[0]


# ----------------------------------------------------------------------------- progress file


def _load(directory: Path) -> dict[str, Any]:
    path = directory / "progress.json"
    if not path.is_file():
        return {"schema": SCHEMA, "students": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise LearnError(f"{path}: unreadable progress file ({exc})") from None
    if (
        not isinstance(data, dict)
        or data.get("schema") != SCHEMA
        or not isinstance(data.get("students"), dict)
    ):
        raise LearnError(f"{path}: not a {SCHEMA} progress file")
    return data


def _save(directory: Path, data: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".progress-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, directory / "progress.json")
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _slot(data: dict[str, Any], student: str, lesson: str, number: int) -> dict[str, Any]:
    lessons = data["students"].setdefault(student, {"lessons": {}})["lessons"]
    return lessons.setdefault(lesson, {}).setdefault(
        str(number), {"attempts": 0, "best_score": 0.0, "correct": False, "revealed": False}
    )


def grade(
    lesson: Lesson | str,
    number: int,
    student: str,
    answer: str,
    *,
    lang: str = "vi",
    directory: Path | str | None = None,
) -> Grade:
    """Grade ``answer`` and record the attempt in the student's progress file."""
    from vietquant.training.verify import check, final_answer

    if not isinstance(answer, str) or not answer.strip():
        raise LearnError("answer: write the answer text")
    lesson = lesson if isinstance(lesson, Lesson) else get_lesson(lesson, lang)
    ex, example = _build(lesson, number, student, lang)
    text = answer if final_answer(answer) is not None else f"Final answer: {answer.strip()}"
    verdict = check(example.answer, text)
    correct = verdict.score >= 1.0
    folder = Path(directory) if directory is not None else default_dir()
    data = _load(folder)
    slot = _slot(data, student, lesson.id, number)
    slot["attempts"] += 1
    slot["best_score"] = max(float(slot["best_score"]), round(verdict.score, 6))
    slot["correct"] = bool(slot["correct"]) or correct
    _save(folder, data)
    return Grade(
        correct, verdict.score, verdict.reason, verdict.extracted, ex.solution if correct else None
    )


def reveal(
    lesson: Lesson | str,
    number: int,
    student: str,
    *,
    lang: str = "vi",
    directory: Path | str | None = None,
) -> str:
    """The worked solution.  The exercise is marked revealed and no longer counts as done."""
    lesson = lesson if isinstance(lesson, Lesson) else get_lesson(lesson, lang)
    ex = exercise(lesson, number, student, lang)
    folder = Path(directory) if directory is not None else default_dir()
    data = _load(folder)
    _slot(data, student, lesson.id, number)["revealed"] = True
    _save(folder, data)
    return ex.solution


def progress(
    student: str, *, lang: str = "vi", directory: Path | str | None = None
) -> list[dict[str, Any]]:
    """One row per lesson: exercises done (correct and never revealed), total, attempts."""
    student = _student(student)
    folder = Path(directory) if directory is not None else default_dir()
    recorded = _load(folder)["students"].get(student, {}).get("lessons", {})
    rows = []
    for lesson in list_lessons(lang):
        slots = recorded.get(lesson.id, {})
        done = sum(
            1
            for n in range(1, len(lesson.exercises) + 1)
            if slots.get(str(n), {}).get("correct") and not slots.get(str(n), {}).get("revealed")
        )
        rows.append(
            {
                "lesson": lesson.id,
                "number": lesson.number,
                "title": lesson.title,
                "done": done,
                "total": len(lesson.exercises),
                "attempts": sum(int(s.get("attempts", 0)) for s in slots.values()),
                "revealed": sum(1 for s in slots.values() if s.get("revealed")),
                "completed": done == len(lesson.exercises),
            }
        )
    return rows
