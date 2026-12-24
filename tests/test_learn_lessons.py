"""The lessons themselves: they parse, their code runs and prints what they say, text is clean."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pytest
from learn_support import blocks, execute

from vietquant.learn import LANGS, list_lessons
from vietquant.studio.textcheck import compliance_issues
from vietquant.training.tasks import list_generators

LESSON_DIR = Path(__file__).resolve().parent.parent / "src" / "vietquant" / "learn" / "lessons"
IDS = [
    "returns",
    "risk_drawdown",
    "sharpe",
    "lookahead_survivorship",
    "multiple_testing",
    "costs_vn_rules",
    "backtest_card",
    "portfolio",
    "options_basics",
    "product_compliance",
    "math_foundations",
    "time_series",
    "stochastic_calculus",
    "microstructure",
    "market_making",
    "optimal_execution",
    "hft_engineering",
    "ab_vs_simulation",
]


@pytest.mark.parametrize("lang", LANGS)
def test_the_lessons_come_in_course_order_with_exercises(lang):
    lessons = list_lessons(lang)
    assert [lesson.id for lesson in lessons] == IDS
    assert [lesson.number for lesson in lessons] == list(range(1, len(IDS) + 1))
    known = {g.name for g in list_generators()}
    for lesson in lessons:
        assert lesson.title and lesson.summary and len(lesson.exercises) >= 2, lesson.id
        assert set(lesson.exercises) <= known, lesson.id
        assert lesson.body.startswith("## "), lesson.id
        assert f"vietquant learn exercise {lesson.id}" in lesson.body, lesson.id
        assert 25 <= len(lesson.body.splitlines()) <= 200, lesson.id


def test_both_languages_teach_the_same_course():
    vi, en = list_lessons("vi"), list_lessons("en")
    assert [x.id for x in vi] == [x.id for x in en]
    assert [x.exercises for x in vi] == [x.exercises for x in en]
    for a, b in zip(vi, en, strict=True):
        shape_vi = [(blk.lang, blk.expected is not None) for blk in blocks(a.body)]
        shape_en = [(blk.lang, blk.expected is not None) for blk in blocks(b.body)]
        assert shape_vi == shape_en, a.id
        assert len(re.findall(r"^## ", a.body, re.M)) == len(re.findall(r"^## ", b.body, re.M))


def test_the_course_covers_every_topic_in_the_brief():
    text = " ".join(x.id for x in list_lessons("en"))
    for topic in (
        "returns",
        "risk",
        "sharpe",
        "lookahead",
        "multiple_testing",
        "costs",
        "backtest",
        "portfolio",
        "options",
        "product",
        "math",
        "time_series",
        "stochastic",
        "microstructure",
        "market_making",
        "execution",
        "hft",
    ):
        assert topic in text


@pytest.mark.parametrize("lang", LANGS)
def test_every_lesson_has_runnable_code_and_the_output_it_states(lang, tmp_path):
    for lesson in list_lessons(lang):
        found = blocks(lesson.body)
        assert any(b.lang == "python" for b in found) or any(b.lang == "bash" for b in found)
        directory = tmp_path / lesson.id
        directory.mkdir()
        namespace: dict = {"__name__": "lesson"}
        for blk in found:
            printed = execute(blk, namespace, directory)
            if blk.expected is not None:
                assert printed == blk.expected, f"{lang}/{lesson.id}: output differs\n{printed}"


@pytest.mark.parametrize("lang", LANGS)
def test_lesson_two_computes_cvar_the_way_its_exercises_are_graded(lang, tmp_path):
    # expected shortfall at 95%: the mean of the worst 5% of T losses; 0.05·T = 37.8 here, so the
    # 38th worst loss counts with weight 0.8 (the historical_cvar exercises use this definition)
    lesson = next(x for x in list_lessons(lang) if x.id == "risk_drawdown")
    namespace: dict = {"__name__": "lesson"}
    for blk in blocks(lesson.body):
        execute(blk, namespace, tmp_path)
    worst = sorted((-r for r in namespace["returns"]), reverse=True)
    tail = 0.05 * len(worst)
    whole = int(tail)
    want = (sum(worst[:whole]) + (tail - whole) * worst[whole]) / tail
    assert namespace["cvar95"] == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("lang", LANGS)
def test_lesson_prose_has_no_advisory_wording(lang):
    for lesson in list_lessons(lang):
        prose = re.sub(r"```.*?```", "", lesson.body, flags=re.DOTALL)
        assert compliance_issues(prose, lang) == [], lesson.id
        assert compliance_issues(lesson.title + " " + lesson.summary, lang) == [], lesson.id


def test_vietnamese_files_are_nfc_with_full_diacritics():
    for path in sorted((LESSON_DIR / "vi").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        assert unicodedata.normalize("NFC", text) == text, path.name
        letters = [c for c in text if c.isalpha()]
        accented = [c for c in letters if ord(c) > 127]
        assert len(accented) / len(letters) > 0.08, path.name  # not stripped of diacritics
        assert "\r" not in text and not text.endswith("\n\n"), path.name


def test_english_lessons_are_ascii_prose_plus_documented_symbols():
    for path in sorted((LESSON_DIR / "en").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        assert "\r" not in text and not text.endswith("\n\n"), path.name
        stray = {c for c in text if ord(c) > 127} - set("√×Σ≤·ᵀ²-ó–±éμσ")
        assert not stray, (path.name, stray)


def test_lesson_file_names_follow_course_order():
    slugs = [
        "returns",
        "risk-drawdown",
        "sharpe",
        "lookahead-survivorship",
        "multiple-testing",
        "costs-vn-rules",
        "backtest-and-card",
        "portfolio",
        "options-basics",
        "product-compliance",
        "math-foundations",
        "time-series",
        "stochastic-calculus",
        "microstructure",
        "market-making",
        "optimal-execution",
        "hft-engineering",
        "ab-vs-simulation",
    ]
    for lang in LANGS:
        names = sorted(p.name for p in (LESSON_DIR / lang).glob("*.md"))
        assert names == [f"{i:02d}-{slug}.md" for i, slug in enumerate(slugs, 1)]
