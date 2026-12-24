"""Evalbench leaderboard: ranking, comparability, Markdown, JSON and the HTML page."""

from __future__ import annotations

import copy
import json
import re

import pytest
from evalbench_support import oracle_reply, small_set

from vietquant.card.page import BOARD_CSS, BOARD_SCRIPT
from vietquant.evalbench import leaderboard, score
from vietquant.evalbench.tasks import BenchError, build

FULL = build("v1")
SET = small_set(40)


def make(model: str, correct: int, *, date: str = "2026-12-01", run=None, selection=SET):
    """A result in which the first ``correct`` items are right and the rest blank."""
    responses = {
        i.id: (oracle_reply(i) if k < correct else "") for k, i in enumerate(selection.items)
    }
    graded = score.grade(selection.items, responses, policy=FULL.policy)
    return score.make_result(
        selection, graded, model=model, runner="answers", run=run or {}, run_date=date, full=FULL
    )


def board_of(*results, **kw):
    return leaderboard.build_board(list(results), **kw)


def test_rows_are_ranked_by_overall_with_ties_sharing_a_rank() -> None:
    board = board_of(
        make("low", 10), make("high", 36), make("tie-b", 20), make("tie-a", 20), make("zero", 0)
    )
    assert [(r["rank"], r["model"]) for r in board["rows"]] == [
        (1, "high"),
        (2, "tie-a"),
        (2, "tie-b"),
        (4, "low"),
        (5, "zero"),
    ]
    assert board["rows"][0]["overall"] == make("high", 36)["scores"]["overall"]  # CI carried over


def test_ranking_does_not_depend_on_input_order() -> None:
    a, b, c = make("a", 5), make("b", 30), make("c", 17)
    assert board_of(a, b, c) == board_of(c, a, b)
    assert leaderboard.to_json(board_of(a, b, c)) == leaderboard.to_json(board_of(b, c, a))


def test_a_stated_training_relation_is_marked_beside_the_model() -> None:
    tuned = {**make("tuned", 30), "training_relation": "bank"}
    base = {**make("base", 10), "training_relation": "none"}
    board = board_of(tuned, base, make("unstated", 5))
    assert [r.get("training_relation") for r in board["rows"]] == ["bank", "none", None]
    md = leaderboard.to_markdown(board)
    assert "| tuned (trained on the bank) |" in md and "| base (not trained on the bank) |" in md
    assert "| unstated |" in md
    page = leaderboard.to_html(board, lang="vi")
    assert '<span class="flag">đã huấn luyện trên ngân hàng bài tập</span>' in page
    # a board of results that state nothing is the same as before the field existed
    plain = board_of(make("a", 5), make("b", 30))
    assert all("training_relation" not in row for row in plain["rows"])


def test_runs_of_other_task_sets_or_subsets_are_refused() -> None:
    base = make("a", 10)
    other_sha = copy.deepcopy(make("b", 10))
    other_sha["task_set"]["sha256"] = "0" * 64
    with pytest.raises(BenchError, match=r"result 2 \(b\).*not comparable"):
        board_of(base, other_sha)
    subset = make("c", 5, selection=FULL.select(lang="en", limit=12))
    with pytest.raises(BenchError, match="different task set or subset"):
        board_of(base, subset)
    merged = board_of(base, other_sha, allow_mixed=True)
    assert merged["task_set"]["sha256"] == "mixed" and len(merged["rows"]) == 2


def test_empty_and_invalid_inputs_are_errors() -> None:
    with pytest.raises(BenchError, match="no result files"):
        leaderboard.build_board([])
    broken = make("a", 1)
    broken["scores"]["overall"]["mean"] = 4
    with pytest.raises(BenchError, match=r"result 1\.scores\.overall\.mean"):
        board_of(broken)


def test_date_and_config_hash_are_the_recorded_ones() -> None:
    result = make("a", 10, date="2025-03-04", run={"temperature": 0.2})
    row = board_of(result)["rows"][0]
    assert row["date"] == "2025-03-04" and row["config_hash"] == result["config_hash"]


def test_missing_and_failed_items_are_flagged_on_the_row() -> None:
    result = make("a", 10)
    result["missing"], result["errors"] = 3, ["x", "y"]
    row = board_of(result)["rows"][0]
    assert (row["missing"], row["errors"]) == (3, 2)
    md = leaderboard.to_markdown(board_of(result))
    assert "a (3 missing, 2 failed)" in md


def test_markdown_table_has_every_required_column_in_rank_order() -> None:
    board = board_of(make("beta", 10), make("alpha", 30))
    md = leaderboard.to_markdown(board)
    lines = [ln for ln in md.splitlines() if ln.startswith("|")]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    assert header[:4] == ["Rank", "Model", "Overall", "95% CI"]
    for name in ("Quant exercises", "Research methods", "Backtest traps", "VN market rules"):
        assert name in header
    assert header[-3:] == ["Items", "Run date", "Config"]
    assert [ln.split("|")[2].strip() for ln in lines[2:]] == ["alpha", "beta"]
    top = board["rows"][0]
    assert f"{top['overall']['mean'] * 100:.1f}%" in lines[2]
    assert f"`{top['config_hash'][:12]}`" in lines[2] and "2026-12-01" in lines[2]
    assert "bootstrap" in md and "investment advice" in md


def test_markdown_escapes_pipes_in_model_names() -> None:
    md = leaderboard.to_markdown(board_of(make("a|b", 3)))
    assert "a\\|b" in md


def test_html_page_is_self_contained_and_follows_the_design_tokens() -> None:
    board = board_of(make("alpha", 30), make("beta", 10), make("gamma", 2))
    page = leaderboard.to_html(board)
    assert page.startswith("<!doctype html>") and '<html lang="en">' in page
    for token in ("--bg:", "--accent:", "--up:", "--sp-4:", "--font-ui:", "prefers-color-scheme"):
        assert token in page
    assert "<table" in page and page.count("<tr>") == 1 + len(board["rows"])
    assert 'aria-sort="descending"' in page and '<meta name="viewport"' in page
    assert not re.search(r"src=|@import|url\(", page)  # no assets are fetched
    hrefs = re.findall(r'href="([^"]*)"', page)
    # without base_url the only absolute links are to the project on GitHub; the favicon is inline
    assert hrefs and all(
        h.startswith(
            ("data:image/svg+xml,", "https://github.com/0xharryriddle/VietQuant", "vi.html")
        )
        for h in hrefs
    )
    assert "<script>" in page and page.count("<script") == 1  # one script: the table sort
    names = re.findall(r'<td class="model sticky" data-v="([^"]+)"', page)
    assert names == ["alpha", "beta", "gamma"]
    # no raw colour literal outside the token block
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", BOARD_CSS + BOARD_SCRIPT)


def test_html_shows_ci_run_date_and_hash_from_the_result() -> None:
    result = make("alpha", 25, date="2024-02-29")
    page = leaderboard.to_html(board_of(result))
    o = result["scores"]["overall"]
    assert f"{o['ci_low'] * 100:.1f}% – {o['ci_high'] * 100:.1f}%" in page
    assert "2024-02-29" in page and result["config_hash"][:12] in page
    assert f"{o['mean'] * 100:.1f}%" in page


def test_html_escapes_untrusted_model_names() -> None:
    evil = make('<script>alert("x")</script>', 5)
    page = leaderboard.to_html(board_of(evil))
    assert "<script>alert" not in page and "&lt;script&gt;alert" in page
    assert page.count("<script") == 1


def test_html_marks_the_best_value_of_each_score_column() -> None:
    page = leaderboard.to_html(board_of(make("alpha", 30), make("beta", 10)))
    assert page.count('class="best"') >= 1
    rows = re.findall(r"<tr>(.*?)</tr>", page, re.S)[1:]
    assert 'class="best"' in rows[0] and 'class="best"' not in rows[1]


def test_vietnamese_page_and_markdown() -> None:
    board = board_of(make("alpha", 30))
    page = leaderboard.to_html(board, lang="vi")
    assert '<html lang="vi">' in page and "Bảng xếp hạng Evalbench v1" in page
    md = leaderboard.to_markdown(board, lang="vi")
    assert "Khoảng tin cậy 95%" in md and re.search(r"\d,\d%", md)
    with pytest.raises(BenchError, match="lang"):
        leaderboard.to_html(board, lang="fr")
    with pytest.raises(BenchError, match="lang"):
        leaderboard.to_markdown(board, lang="fr")


def test_statement_names_a_tie() -> None:
    board = board_of(make("a", 20), make("b", 20), make("c", 5))
    assert "share the top score" in leaderboard.to_html(board)
    single = leaderboard.to_html(board_of(make("a", 20), make("c", 5)))
    assert "a leads with" in single


def test_runs_are_counted_with_real_plurals() -> None:
    one = leaderboard.to_html(board_of(make("a", 20)))
    two = leaderboard.to_html(board_of(make("a", 20), make("c", 5)))
    assert "1 run compared" in one and "2 runs compared" in two
    assert "(s)" not in one + two and "1 items" not in one
    tie = leaderboard.to_markdown(board_of(make("a", 20), make("b", 20), make("c", 5)))
    assert "a and 1 other run share the top score" in tie and "3 runs compared" in tie
    vi = leaderboard.to_html(board_of(make("a", 20), make("c", 5)), lang="vi")
    assert "đã so sánh 2 lượt chạy" in vi and "(s)" not in vi


def test_the_runner_is_named_in_words_not_by_its_code() -> None:
    results = [make("alpha", 30), make("beta", 10), make("gamma", 2)]
    for result, runner in zip(results, ("openai", "first-option", "custom-x"), strict=True):
        result["runner"] = runner
    page = leaderboard.to_html(board_of(*results))
    assert "OpenAI-compatible endpoint" in page
    assert "Baseline: always picks the first option" in page
    assert ">custom-x<" in page  # an unknown runner is shown as written
    vi = leaderboard.to_html(board_of(*results), lang="vi")
    assert "Endpoint tương thích OpenAI" in vi and "Mốc so sánh: luôn chọn phương án đầu" in vi


def test_page_has_navigation_a_description_a_branded_title_and_a_note() -> None:
    board = board_of(make("alpha", 30), make("beta", 10))
    page = leaderboard.to_html(board, registry_url="../research/")
    assert "<title>Evalbench v1 leaderboard · VietQuant</title>" in page
    assert re.search(r'<meta name="description" content="alpha leads with [^"]{20,}', page)
    assert '<header class="vq-top">' in page and ">VietQuant</a>" in page
    assert '<a href="../research/">Research registry</a>' in page  # in the nav and in the note
    assert page.count('href="../research/"') == 2
    assert 'href="vi.html" hreflang="vi" lang="vi">Tiếng Việt</a>' in page
    assert "evalbench.md" in page  # the docs link falls back to GitHub without a docs URL
    assert 'rel="canonical"' not in page
    vi = leaderboard.to_html(board, lang="vi", registry_url="../research/vi/")
    assert 'href="./" hreflang="en" lang="en">English</a>' in vi
    assert "<title>Bảng xếp hạng Evalbench v1 · VietQuant</title>" in vi


def test_base_url_adds_canonical_alternates_and_the_docs_links() -> None:
    base = "https://example.org/VietQuant/leaderboard/"
    board = board_of(make("alpha", 30))
    en = leaderboard.to_html(board, base_url=base)
    vi = leaderboard.to_html(board, lang="vi", base_url=base)
    assert f'<link rel="canonical" href="{base}">' in en
    assert f'<link rel="canonical" href="{base}vi.html">' in vi
    for page in (en, vi):
        assert f'<link rel="alternate" hreflang="en" href="{base}">' in page
        assert f'<link rel="alternate" hreflang="vi" href="{base}vi.html">' in page
        assert '<a href="https://0xharryriddle.github.io/VietQuant/">VietQuant</a>' in page
        assert 'href="https://0xharryriddle.github.io/VietQuant/evalbench/"' in page
        assert 'rel="icon" href="https://0xharryriddle.github.io/VietQuant/assets/logo.svg"' in page
    assert f'<meta property="og:url" content="{base}">' in en
    custom = leaderboard.to_html(board, base_url=base, docs_url="https://docs.example.org/x")
    assert 'href="https://docs.example.org/x/evalbench/"' in custom


def test_outputs_are_byte_identical_for_equal_inputs() -> None:
    a = board_of(make("x", 12), make("y", 33))
    b = board_of(make("x", 12), make("y", 33))
    assert leaderboard.to_html(a) == leaderboard.to_html(b)
    assert leaderboard.to_markdown(a) == leaderboard.to_markdown(b)
    assert json.loads(leaderboard.to_json(a))["schema"] == leaderboard.BOARD_SCHEMA


def test_interval_bar_positions_follow_the_numbers() -> None:
    result = make("a", 30)
    o = result["scores"]["overall"]
    page = leaderboard.to_html(board_of(result))
    match = re.search(
        r'<i style="left:([\d.]+)%;width:([\d.]+)%"></i><b style="left:([\d.]+)%">', page
    )
    assert match
    left, width, mean = map(float, match.groups())
    assert left == pytest.approx(o["ci_low"] * 100, abs=0.01)
    assert left + width == pytest.approx(max(o["ci_high"] * 100, left + 0.5), abs=0.02)
    assert mean == pytest.approx(o["mean"] * 100, abs=0.01)


def test_runs_graded_under_different_policies_are_refused() -> None:
    a, b = make("a", 10), make("b", 5)
    b["scorer_policy"] = "answer/2"
    with pytest.raises(BenchError, match="scorer policy"):
        leaderboard.build_board([a, b])
    mixed = leaderboard.build_board([a, b], allow_mixed=True)
    assert mixed["task_set"]["scorer_policy"] == "mixed"
    legacy = copy.deepcopy(a)
    del legacy["scorer_policy"]  # published v1 result files predate the field
    board = leaderboard.build_board([legacy, make("c", 3)])
    assert board["task_set"]["scorer_policy"] == "answer/1"
    assert "scorer answer/1" in leaderboard.to_markdown(board)
    assert "scorer answer/1" in leaderboard.to_html(board)
