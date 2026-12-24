"""Exercises, grading and progress of the ``learn`` course."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pytest

from vietquant.learn import (
    LearnError,
    default_dir,
    exercise,
    exercises_for,
    get_lesson,
    grade,
    list_lessons,
    progress,
    reveal,
)

LESSON = "returns"


def final_of(ex) -> str:
    """The answer a student would write: the final line of the worked solution."""
    match = re.search(r"^(?:Final answer|Đáp án):\s*(.+)$", ex.solution, re.M)
    assert match, ex.solution
    return match.group(1).strip()


@pytest.mark.parametrize("ref", ["returns", "1", "01", 1])
def test_a_lesson_is_found_by_id_or_number(ref):
    assert get_lesson(ref, "en").id == "returns"


def test_unknown_lessons_languages_and_numbers_are_errors_naming_the_choices():
    with pytest.raises(LearnError, match="1=returns"):
        get_lesson("nope")
    with pytest.raises(LearnError, match="lang"):
        list_lessons("fr")
    with pytest.raises(LearnError, match="1 to 4"):
        exercise(LESSON, 5, "ann")
    with pytest.raises(LearnError, match="1 to 4"):
        exercise(LESSON, 0, "ann")
    with pytest.raises(LearnError, match="1 to 4"):
        exercise(LESSON, True, "ann")


@pytest.mark.parametrize("student", ["", " ", "a b", "-x", "x" * 65, "../x", "é"])
def test_invalid_student_ids_are_refused(student):
    with pytest.raises(LearnError, match="student"):
        exercises_for(LESSON, student)


def test_exercises_are_fixed_per_student_and_differ_between_students():
    a1 = exercises_for(LESSON, "ann", "en")
    a2 = exercises_for(LESSON, "ann", "en")
    b = exercises_for(LESSON, "bao", "en")
    assert a1 == a2
    assert [e.task for e in a1] == list(get_lesson(LESSON, "en").exercises)
    assert [e.number for e in a1] == [1, 2, 3, 4]
    assert [e.prompt for e in a1] != [e.prompt for e in b]
    assert all(x.seed != y.seed for x, y in zip(a1, b, strict=True))


def test_the_seed_is_a_documented_hash_of_student_lesson_number_and_generator():
    ex = exercise(LESSON, 2, "ann", "en")
    digest = hashlib.sha256(b"ann\x00returns\x002\x00log_return").digest()
    assert ex.seed == int.from_bytes(digest[:8], "big") % 2**31
    # the same numbers in both languages
    vi = exercise(LESSON, 2, "ann", "vi")
    assert vi.seed == ex.seed and vi.prompt != ex.prompt


def test_every_exercise_of_every_lesson_generates_in_both_languages():
    for lang in ("vi", "en"):
        for lesson in list_lessons(lang):
            items = exercises_for(lesson, "student-1", lang)
            assert len(items) == len(lesson.exercises)
            for item in items:
                assert item.prompt.strip() and item.solution.strip()
                assert unicodedata.normalize("NFC", item.prompt) == item.prompt


# -------------------------------------------------------------------------------- grading


def test_the_right_answer_is_graded_correct_and_reveals_the_solution(tmp_path):
    for n in range(1, 5):
        ex = exercise(LESSON, n, "ann", "en")
        result = grade(
            LESSON, n, "ann", f"Final answer: {final_of(ex)}", lang="en", directory=tmp_path
        )
        assert result.correct and result.score == 1.0 and result.solution == ex.solution


def test_a_bare_answer_without_the_final_line_is_read_as_the_answer(tmp_path):
    ex = exercise(LESSON, 1, "ann", "en")
    assert grade(LESSON, 1, "ann", final_of(ex), lang="en", directory=tmp_path).correct
    assert grade(LESSON, 1, "ann", f"  {final_of(ex)}  \n", lang="en", directory=tmp_path).correct


def test_a_wrong_answer_is_not_graded_correct_and_does_not_leak_the_solution(tmp_path):
    ex = exercise(LESSON, 1, "ann", "en")
    right = final_of(ex)
    result = grade(LESSON, 1, "ann", "Final answer: 999999%", lang="en", directory=tmp_path)
    assert not result.correct and result.score == 0.0 and result.solution is None
    assert result.extracted == "999999%" and result.reason
    assert right not in result.reason
    assert not grade(LESSON, 1, "ann", "no idea", lang="en", directory=tmp_path).correct


def test_vietnamese_number_conventions_are_accepted(tmp_path):
    ex = exercise(LESSON, 1, "ann", "vi")
    answer = final_of(ex)  # e.g. "12,15%"
    assert "," in answer
    assert grade(LESSON, 1, "ann", f"Đáp án: {answer}", lang="vi", directory=tmp_path).correct
    assert not grade(LESSON, 1, "ann", "Đáp án: 0%", lang="vi", directory=tmp_path).correct


def test_choice_and_json_exercises_are_graded_too(tmp_path):
    lookahead = get_lesson("lookahead_survivorship", "en")
    ex = exercise(lookahead, 1, "ann", "en")
    letter = final_of(ex)
    assert grade(lookahead, 1, "ann", letter, lang="en", directory=tmp_path).correct
    other = "A" if letter != "A" else "B"
    assert not grade(lookahead, 1, "ann", other, lang="en", directory=tmp_path).correct
    costs = get_lesson("costs_vn_rules", "en")
    band = exercise(costs, 1, "ann", "en")
    assert grade(costs, 1, "ann", final_of(band), lang="en", directory=tmp_path).correct
    floor_only = json.dumps({"floor": json.loads(final_of(band))["floor"], "ceiling": 1})
    partial = grade(costs, 1, "ann", floor_only, lang="en", directory=tmp_path)
    assert not partial.correct and 0 < partial.score < 1


def test_empty_answers_are_refused(tmp_path):
    for text in ("", "   \n"):
        with pytest.raises(LearnError, match="answer"):
            grade(LESSON, 1, "ann", text, directory=tmp_path)
    assert not (tmp_path / "progress.json").exists()


# ------------------------------------------------------------------------------- progress


def test_progress_counts_attempts_and_persists_between_runs(tmp_path):
    assert all(r["done"] == 0 and r["attempts"] == 0 for r in progress("ann", directory=tmp_path))
    grade(LESSON, 1, "ann", "wrong", lang="en", directory=tmp_path)
    ex = exercise(LESSON, 1, "ann", "en")
    grade(LESSON, 1, "ann", final_of(ex), lang="en", directory=tmp_path)
    row = progress("ann", lang="en", directory=tmp_path)[0]
    assert (row["lesson"], row["done"], row["total"], row["attempts"]) == (LESSON, 1, 4, 2)
    assert not row["completed"]
    saved = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    slot = saved["students"]["ann"]["lessons"][LESSON]["1"]
    assert slot == {"attempts": 2, "best_score": 1.0, "correct": True, "revealed": False}


def test_a_later_wrong_answer_does_not_undo_a_correct_one(tmp_path):
    ex = exercise(LESSON, 3, "ann", "en")
    grade(LESSON, 3, "ann", final_of(ex), lang="en", directory=tmp_path)
    grade(LESSON, 3, "ann", "0", lang="en", directory=tmp_path)
    assert progress("ann", directory=tmp_path)[0]["done"] == 1


def test_a_lesson_completes_when_every_exercise_is_correct(tmp_path):
    for n in range(1, 5):
        grade(
            LESSON,
            n,
            "ann",
            final_of(exercise(LESSON, n, "ann", "en")),
            lang="en",
            directory=tmp_path,
        )
    rows = progress("ann", directory=tmp_path)
    assert rows[0]["completed"] and rows[0]["done"] == 4
    assert not any(r["completed"] for r in rows[1:])


def test_revealed_exercises_do_not_count_as_done(tmp_path):
    ex = exercise(LESSON, 1, "ann", "en")
    assert reveal(LESSON, 1, "ann", lang="en", directory=tmp_path) == ex.solution
    grade(LESSON, 1, "ann", final_of(ex), lang="en", directory=tmp_path)
    row = progress("ann", directory=tmp_path)[0]
    assert row["done"] == 0 and row["revealed"] == 1 and row["attempts"] == 1


def test_students_do_not_see_each_others_progress(tmp_path):
    grade(
        LESSON, 1, "ann", final_of(exercise(LESSON, 1, "ann", "en")), lang="en", directory=tmp_path
    )
    assert progress("ann", directory=tmp_path)[0]["done"] == 1
    assert progress("bao", directory=tmp_path)[0]["done"] == 0
    # bao's own numbers differ, so ann's answer is not bao's answer
    assert not grade(
        LESSON, 1, "bao", final_of(exercise(LESSON, 1, "ann", "en")), lang="en", directory=tmp_path
    ).correct


def test_the_progress_file_is_byte_stable_for_the_same_history(tmp_path):
    for name in ("a", "b"):
        folder = tmp_path / name
        grade(LESSON, 1, "ann", "x", lang="en", directory=folder)
        grade(
            LESSON,
            2,
            "ann",
            final_of(exercise(LESSON, 2, "ann", "en")),
            lang="en",
            directory=folder,
        )
    assert (tmp_path / "a" / "progress.json").read_bytes() == (
        tmp_path / "b" / "progress.json"
    ).read_bytes()
    assert not list((tmp_path / "a").glob(".progress-*"))  # no temp files left behind


def test_the_home_directory_is_used_only_when_no_directory_is_given(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    assert default_dir() == home / ".vietquant" / "learn"
    explicit = tmp_path / "explicit"
    grade(LESSON, 1, "ann", "x", lang="en", directory=explicit)
    assert (explicit / "progress.json").is_file() and not home.exists()
    grade(LESSON, 1, "ann", "x", lang="en")
    assert (home / ".vietquant" / "learn" / "progress.json").is_file()


def test_a_damaged_progress_file_is_an_error_not_silently_reset(tmp_path):
    (tmp_path / "progress.json").write_text("{oops", encoding="utf-8")
    with pytest.raises(LearnError, match="unreadable"):
        progress("ann", directory=tmp_path)
    (tmp_path / "progress.json").write_text('{"schema": "other", "students": {}}', encoding="utf-8")
    with pytest.raises(LearnError, match="not a vietquant.learn/1"):
        grade(LESSON, 1, "ann", "x", directory=Path(tmp_path))
    assert (tmp_path / "progress.json").read_text(encoding="utf-8").startswith('{"schema": "other"')


def test_lessons_load_from_a_zipped_install(tmp_path, monkeypatch):
    # zipimport serves package resources as zipfile.Path, which cannot be compared with "<"
    import types
    import zipfile

    from vietquant.learn import course

    archive = tmp_path / "vietquant.zip"
    source = Path(course.__file__).parent / "lessons"
    with zipfile.ZipFile(archive, "w") as zf:
        for path in sorted(source.rglob("*.md")):
            zf.write(path, f"vietquant/learn/lessons/{path.relative_to(source).as_posix()}")
    expected = {lang: list_lessons(lang) for lang in ("vi", "en")}
    zipped = zipfile.ZipFile(archive)
    fake = types.SimpleNamespace(files=lambda package: zipfile.Path(zipped, "vietquant/learn/"))
    monkeypatch.setattr(course, "resources", fake)
    for lang, lessons in expected.items():
        assert course.list_lessons(lang) == lessons
