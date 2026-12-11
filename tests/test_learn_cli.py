"""``vietquant learn …`` in-process: list, lesson, exercise, submit, progress."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

import pytest

from vietquant.cli.learn import add_learn_parser, run_learn_command


def run(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="vietquant")
    commands = parser.add_subparsers(dest="command", required=True)
    add_learn_parser(commands)
    return run_learn_command(parser.parse_args(["learn", *argv]))


def answer_of(lesson: str, number: int, student: str, lang: str) -> str:
    """The final answer of an exercise, read from the API so that nothing is revealed."""
    from vietquant.learn import exercise

    solution = exercise(lesson, number, student, lang).solution
    return re.findall(r"^(?:Final answer|Đáp án):\s*(.+)$", solution, re.M)[-1].strip()


def test_list_shows_every_lesson_in_vietnamese_by_default(tmp_path, capsys):
    assert run("list", "--dir", str(tmp_path)) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 18 and "Lợi suất và lãi kép" in lines[0] and "0/4" in lines[0]
    assert run("list", "--dir", str(tmp_path), "--lang", "en") == 0
    assert "Returns and compounding" in capsys.readouterr().out


def test_lesson_prints_markdown_by_id_or_number(capsys):
    assert run("lesson", "sharpe", "--lang", "en") == 0
    out = capsys.readouterr().out
    assert out.startswith("# 3. The Sharpe ratio and its pitfalls") and "```python" in out
    assert run("lesson", "10") == 0
    assert "Từ nghiên cứu đến sản phẩm" in capsys.readouterr().out
    assert run("lesson", "nope") == 2
    assert "lesson 'nope'" in capsys.readouterr().err


def test_exercise_prints_prompts_without_the_answer(tmp_path, capsys):
    assert (
        run("exercise", "returns", "--student", "ann", "--lang", "en", "--dir", str(tmp_path)) == 0
    )
    out = capsys.readouterr().out
    assert out.count("[returns #") == 4 and "Final answer" in out  # only the hint line
    assert "Final answer:" not in out.split("Answer with")[0]
    assert run("exercise", "returns", "2", "--student", "ann", "--lang", "en") == 0
    assert capsys.readouterr().out.count("[returns #") == 1
    assert run("exercise", "returns", "9") == 2


def test_submit_correct_wrong_and_progress(tmp_path, capsys):
    base = ("--student", "ann", "--lang", "en", "--dir", str(tmp_path))
    right = answer_of("returns", 1, "ann", "en")
    assert run("submit", "returns", "1", f"--answer={right}", *base) == 0
    assert capsys.readouterr().out.startswith("Correct.")
    assert run("submit", "returns", "2", "--answer", "Final answer: 1", *base) == 1
    out = capsys.readouterr().out
    assert out.startswith("Not correct") and "score 0.00" in out
    assert run("progress", *base) == 0
    out = capsys.readouterr().out
    assert " 1  returns" in out and "1/4" in out and "1/" in out.splitlines()[-1]
    assert run("progress", "--json", *base) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["done"] == 1 and rows[0]["attempts"] == 2


def test_submit_reads_the_answer_from_a_file_or_stdin(tmp_path, capsys, monkeypatch):
    base = ("--student", "ann", "--lang", "vi", "--dir", str(tmp_path))
    right = answer_of("returns", 1, "ann", "vi")
    file = tmp_path / "a.txt"
    file.write_text(f"Đáp án: {right}\n", encoding="utf-8")
    assert run("submit", "returns", "1", "--answer-file", str(file), *base) == 0
    assert capsys.readouterr().out.startswith("Đúng.")
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"{right}\n"))
    assert run("submit", "returns", "1", "--answer", "-", *base) == 0


def test_solution_flag_prints_the_worked_steps_and_marks_the_exercise_revealed(tmp_path, capsys):
    base = ("--student", "ann", "--lang", "en", "--dir", str(tmp_path))
    right = answer_of("returns", 1, "ann", "en")
    assert run("exercise", "returns", "1", "--solution", *base) == 0
    assert f"Final answer: {right}" in capsys.readouterr().out
    run("submit", "returns", "1", f"--answer={right}", *base)
    capsys.readouterr()
    run("progress", "--json", *base)
    row = json.loads(capsys.readouterr().out)[0]
    assert row["done"] == 0 and row["revealed"] == 1


def test_bad_input_exits_2_with_a_message(tmp_path, capsys):
    assert run("submit", "returns", "1", "--answer", "  ", "--dir", str(tmp_path)) == 2
    assert "answer" in capsys.readouterr().err
    assert run("progress", "--student", "a b", "--dir", str(tmp_path)) == 2
    assert "student" in capsys.readouterr().err
    assert (
        run(
            "submit",
            "returns",
            "1",
            "--answer-file",
            str(tmp_path / "no.txt"),
            "--dir",
            str(tmp_path),
        )
        == 2
    )
    (tmp_path / "progress.json").write_text("{", encoding="utf-8")
    assert run("progress", "--dir", str(tmp_path)) == 2
    assert "unreadable" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run("submit", "returns", "1", "--dir", str(Path(tmp_path)))  # needs an answer
