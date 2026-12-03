"""``vietquant learn …``: a ten-lesson course with graded exercises, in Vietnamese or English."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def add_learn_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``learn`` and its subcommands on the top-level parser."""
    learn = commands.add_parser(
        "learn",
        help="course: ten lessons on quant research and Vietnamese markets, with graded exercises",
        description=(
            "Read a lesson, get exercises with numbers seeded from your student id, submit "
            "answers and see your progress. Progress is a local JSON file; with no --dir it is "
            "kept in ~/.vietquant/learn."
        ),
    )
    actions = learn.add_subparsers(dest="learn_command", required=True)

    def common(p: argparse.ArgumentParser, *, student: bool = False) -> None:
        p.add_argument("--lang", choices=("vi", "en"), default="vi", help="default: vi")
        p.add_argument("--dir", type=Path, metavar="DIR", help="progress directory")
        if student:
            p.add_argument("--student", default="me", help="student id (default: me)")

    ls = actions.add_parser("list", help="list the lessons with your progress")
    common(ls, student=True)

    lesson = actions.add_parser("lesson", help="print a lesson as Markdown")
    lesson.add_argument("lesson", help="lesson id or number")
    common(lesson)

    ex = actions.add_parser("exercise", help="print one exercise, or all exercises of a lesson")
    ex.add_argument("lesson", help="lesson id or number")
    ex.add_argument("number", nargs="?", type=int, help="exercise number (default: all)")
    ex.add_argument(
        "--solution", action="store_true", help="show the worked solution (not counted)"
    )
    common(ex, student=True)

    sub = actions.add_parser("submit", help="submit an answer to one exercise")
    sub.add_argument("lesson", help="lesson id or number")
    sub.add_argument("number", type=int, help="exercise number")
    source = sub.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--answer",
        help="the answer text ('-' reads standard input); a negative number: --answer=-1.5%%",
    )
    source.add_argument(
        "--answer-file", type=Path, metavar="FILE", help="read the answer from FILE"
    )
    common(sub, student=True)

    prog = actions.add_parser("progress", help="show exercises done per lesson")
    prog.add_argument("--json", action="store_true", help="print as JSON")
    common(prog, student=True)


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_learn_command(args: argparse.Namespace) -> int:
    """Dispatch a learn subcommand; invalid input exits 2 with a short message."""
    from vietquant.learn import LearnError

    try:
        return _HANDLERS[args.learn_command](args)
    except LearnError as exc:
        return _fail(str(exc))
    except OSError as exc:
        return _fail(f"unable to read or write a local file ({exc.strerror or exc})")


def _list(args: argparse.Namespace) -> int:
    from vietquant.learn import list_lessons, progress

    done = {
        row["lesson"]: row for row in progress(args.student, lang=args.lang, directory=args.dir)
    }
    for lesson in list_lessons(args.lang):
        row = done[lesson.id]
        mark = "done" if row["completed"] else f"{row['done']}/{row['total']}"
        print(f"{lesson.number:>2}  {lesson.id:<22} {mark:>5}  {lesson.title}")
    return 0


def _lesson(args: argparse.Namespace) -> int:
    from vietquant.learn import get_lesson

    lesson = get_lesson(args.lesson, args.lang)
    print(f"# {lesson.number}. {lesson.title}\n")
    print(lesson.body, end="")
    return 0


_ANSWER_HINT = {
    "vi": "Trả lời bằng một dòng 'Đáp án: …' (hoặc chỉ viết đáp án).",
    "en": "Answer with one line 'Final answer: …' (or just write the answer).",
}


def _exercise(args: argparse.Namespace) -> int:
    from vietquant.learn import exercises_for, get_lesson, reveal

    lesson = get_lesson(args.lesson, args.lang)
    items = exercises_for(lesson, args.student, args.lang)
    if args.number is not None:
        if not 1 <= args.number <= len(items):
            from vietquant.learn import LearnError

            raise LearnError(f"exercise: a number from 1 to {len(items)}")
        items = [items[args.number - 1]]
    for item in items:
        print(f"[{lesson.id} #{item.number}] {item.prompt}")
        if args.solution:
            print(reveal(lesson, item.number, args.student, lang=args.lang, directory=args.dir))
    print(_ANSWER_HINT[args.lang])
    return 0


def _submit(args: argparse.Namespace) -> int:
    from vietquant.learn import grade

    if args.answer_file is not None:
        text = args.answer_file.read_text(encoding="utf-8")
    elif args.answer == "-":
        text = sys.stdin.read()
    else:
        text = args.answer
    result = grade(args.lesson, args.number, args.student, text, lang=args.lang, directory=args.dir)
    if result.correct:
        word = "Đúng." if args.lang == "vi" else "Correct."
        print(word)
        print(result.solution)
        return 0
    word = "Chưa đúng" if args.lang == "vi" else "Not correct"
    read = f" (read: {result.extracted})" if result.extracted else ""
    print(f"{word}: {result.reason}{read}; score {result.score:.2f}")
    return 1


def _progress(args: argparse.Namespace) -> int:
    from vietquant.learn import progress

    rows = progress(args.student, lang=args.lang, directory=args.dir)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    for row in rows:
        print(
            f"{row['number']:>2}  {row['lesson']:<22} {row['done']}/{row['total']}  "
            f"attempts {row['attempts']}"
            + (f"  revealed {row['revealed']}" if row["revealed"] else "")
        )
    total = sum(r["done"] for r in rows)
    print(f"{total}/{sum(r['total'] for r in rows)} exercises done by {args.student}")
    return 0


_HANDLERS = {
    "list": _list,
    "lesson": _lesson,
    "exercise": _exercise,
    "submit": _submit,
    "progress": _progress,
}
