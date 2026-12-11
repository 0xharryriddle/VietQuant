"""``vietquant learn``: an eighteen-lesson course in Vietnamese and English with graded exercises.

See ``docs/learn.md``.
"""

from vietquant.learn.course import (
    LANGS,
    SCHEMA,
    Exercise,
    Grade,
    LearnError,
    Lesson,
    default_dir,
    exercise,
    exercises_for,
    get_lesson,
    grade,
    list_lessons,
    progress,
    reveal,
)

__all__ = [
    "LANGS",
    "SCHEMA",
    "Exercise",
    "Grade",
    "LearnError",
    "Lesson",
    "default_dir",
    "exercise",
    "exercises_for",
    "get_lesson",
    "grade",
    "list_lessons",
    "progress",
    "reveal",
]
