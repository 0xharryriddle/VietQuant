"""Metrics, suite aggregate, leaderboard and Research Card of ``vietquant.evals.report``."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import replace
from math import comb

import pytest
from test_evals_run import make_items, result_for, spec

from vietquant.card import load_card, verify_card
from vietquant.evals import report
from vietquant.evals.core import EvalError, EvalItem
from vietquant.evals.run import evaluate


def test_pass_at_k_matches_hand_values() -> None:
    assert report.pass_at_k(4, 1, 2) == pytest.approx(0.5)
    assert report.pass_at_k(4, 2, 2) == pytest.approx(5 / 6)
    assert report.pass_at_k(10, 3, 5) == pytest.approx(11 / 12)
    assert report.pass_at_k(5, 0, 3) == 0.0 and report.pass_at_k(5, 5, 3) == 1.0
    assert report.pass_at_k(3, 1, 3) == 1.0  # n - c < k: any draw of k includes the right one
    assert report.pass_at_k(7, 2, 1) == pytest.approx(2 / 7)
    # the estimator equals the exact probability over all k-subsets
    n, c, k = 6, 2, 3
    assert report.pass_at_k(n, c, k) == pytest.approx(1 - comb(n - c, k) / comb(n, k))
    with pytest.raises(EvalError):
        report.pass_at_k(3, 1, 4)


def test_majority_uses_normalised_reads_and_first_sampled_wins_ties() -> None:
    def s(read, score):
        return {"read": read, "score": score}

    assert report.majority_score([s("1,000", 1.0), s("1000", 1.0), s("7", 0.0)]) == 1.0
    assert report.majority_score([s("a", 0.0), s("b", 1.0)]) == 0.0  # tie: a was sampled first
    assert report.majority_score([s(None, 0.0), s(None, 1.0)]) == 0.0  # nothing readable
    assert report.majority_score([s("Hà Nội", 1.0), s("ha nội", 0.0), s("x", 0.0)]) == 1.0


def test_compute_metrics_needs_equal_sample_counts() -> None:
    items = make_items(2)
    samples = {items[0].id: [{"score": 1.0, "read": "1"}], items[1].id: []}
    with pytest.raises(EvalError):
        report.compute_metrics(items, samples)
    with pytest.raises(EvalError):
        report.compute_metrics([], {})


def test_bootstrap_seed_changes_interval_but_not_mean() -> None:
    items = make_items(97)
    samples = {
        i.id: [{"score": float(j % 3 == 0), "read": str(j), "label": None}]
        for j, i in enumerate(items)
    }
    a = report.compute_metrics(items, samples, seed=0)
    assert a == report.compute_metrics(items, samples, seed=0)
    b = report.compute_metrics(items, samples, seed=4)
    assert a["mean"] == b["mean"] and (a["ci_low"], a["ci_high"]) != (b["ci_low"], b["ci_high"])
    assert a["ci_low"] < a["mean"] < a["ci_high"]


def board_inputs() -> list[dict]:
    items = make_items(8)
    strong = result_for(lambda i, k: i < 6, items=items, label="strong")
    weak = result_for(lambda i, k: i < 2, items=items, label="weak")
    return [weak, strong]


def test_suite_result_macro_by_domain() -> None:
    a = result_for(lambda i, k: i < 4, items=make_items(8), label="m")  # 0.5, domain quant
    other_items = [
        EvalItem(i.id.replace("syn", "oth"), "syn-fin", i.split, i.messages, i.target, i.id)
        for i in make_items(4)
    ]
    b = evaluate(
        other_items,
        {i.id: ["Final answer: 1"] for i in other_items},  # only the first item is right
        spec=spec("syn-fin"),
        model="fake-model",
        label="m",
    )
    suite = report.suite_result([a, b], suite="demo", paths={"syn-num": "syn-num.json"})
    assert suite["schema"] == "vietquant.evals.suite/1" and suite["suite"] == "demo"
    assert [r["benchmark"] for r in suite["benchmarks"]] == ["syn-fin", "syn-num"]
    assert suite["macro"] == pytest.approx((0.25 + 0.5) / 2)
    assert suite["domains"]["quant"] == {"macro": pytest.approx(0.375), "n_benchmarks": 2}
    assert suite["benchmarks"][1]["file"] == "syn-num.json"
    assert "Macro average" in report.suite_markdown(suite)
    with pytest.raises(EvalError, match="one model"):
        report.suite_result([a, result_for(lambda i, k: True, label="x")])
    with pytest.raises(EvalError, match="twice"):
        report.suite_result([a, a])


def test_leaderboard_ranks_and_refuses_different_items() -> None:
    weak, strong = board_inputs()
    board = report.build_leaderboard([weak, strong])
    assert [m["label"] for m in board["models"]] == ["strong", "weak"]
    assert [m["rank"] for m in board["models"]] == [1, 2]
    assert board["models"][0]["macro"] == pytest.approx(6 / 8)
    rows = board["benchmarks"]["syn-num"]["rows"]
    assert [r["rank"] for r in rows] == [1, 2] and rows[0]["mean"] == pytest.approx(0.75)
    tied = report.build_leaderboard([strong, copy.deepcopy(strong) | {"label": "twin"}])
    assert [m["rank"] for m in tied["models"]] == [1, 1]

    changed = copy.deepcopy(weak)
    changed["items_sha256"] = "0" * 64
    with pytest.raises(EvalError, match="different items"):
        report.build_leaderboard([changed, strong])
    with pytest.raises(EvalError, match="use --label"):
        report.build_leaderboard([strong, copy.deepcopy(strong)])
    with pytest.raises(EvalError):
        report.build_leaderboard([])


def test_two_models_that_share_only_a_directory_name_are_not_put_together() -> None:
    def result(benchmark: str, model: str, label: str | None = None) -> dict:
        items = [replace(i, benchmark=benchmark) for i in make_items(4)]
        replies = {i.id: ["Final answer: 1"] for i in items}
        return evaluate(items, replies, spec=spec(benchmark), model=model, label=label)

    sft = result("syn-a", "/ckpts/sft/checkpoint-500")
    dpo = result("syn-b", "/ckpts/dpo/checkpoint-500")
    assert sft["label"] == dpo["label"] == "checkpoint-500"
    for put_together in (report.build_leaderboard, report.report_markdown):
        with pytest.raises(EvalError, match="/dpo/checkpoint-500 are both .* use --label"):
            put_together([sft, dpo])
    # one label for both is a choice: one checkpoint that two servers know by other names
    sft = result("syn-a", "/ckpts/sft/checkpoint-500", "sft")
    board = report.build_leaderboard([sft, result("syn-b", "my-sft", "sft")])
    assert [(m["label"], m["complete"]) for m in board["models"]] == [("sft", True)]


def test_models_missing_a_benchmark_are_listed_unranked() -> None:
    weak, strong = board_inputs()
    items = [
        EvalItem(f"x-{i}", "syn-fin", "test", m.messages, m.target, f"x-{i}")
        for i, m in enumerate(make_items(2))
    ]
    fin = evaluate(
        items,
        {i.id: ["Final answer: 1"] for i in items},
        spec=spec("syn-fin"),
        model="fake-model",
        label="strong",
    )
    board = report.build_leaderboard([weak, strong, fin])
    assert [(m["label"], m["rank"], m["complete"]) for m in board["models"]] == [
        ("strong", 1, True),
        ("weak", None, False),
    ]
    assert "not ranked" in report.board_markdown(board)


def test_board_renderings_escape_and_parse() -> None:
    weak, strong = board_inputs()
    strong["label"] = '<script>alert("x")</script>'
    board = report.build_leaderboard([weak, strong])
    html = report.board_html(board)
    assert "<script>alert" not in html.split("<main>")[1].split("<script>")[0]
    assert "&lt;script&gt;" in html and html.startswith("<!doctype html>")
    assert 'aria-sort="descending"' in html and "pass@1" in html
    assert json.loads(report.board_json(board))["schema"] == "vietquant.evals.leaderboard/1"
    assert "| 2 | weak |" in report.board_markdown(board)
    assert "weak" in report.report_markdown([weak, strong])


def test_reports_show_the_share_of_unread_replies_only_where_there_are_some() -> None:
    weak, strong = board_inputs()
    items = make_items(8)
    chatty = evaluate(
        items,
        {
            item.id: [f"Final answer: {i + 1}" if i < 6 else "Hard to say."]
            for i, item in enumerate(items)
        },
        spec=spec(),
        model="chatty",
    )
    assert "Unread" not in report.report_markdown([strong])
    text = report.report_markdown([strong, chatty])
    assert "| 25.0% |" in text and "Unread is the share of replies" in text
    assert "Unread" not in report.board_html(report.build_leaderboard([weak, strong]))
    board = report.build_leaderboard([strong, chatty])
    for lang, word, share in (("en", "Unread", "25.0%"), ("vi", "Không đọc được", "25,0%")):
        page, table = report.board_html(board, lang=lang), report.board_markdown(board, lang=lang)
        assert f">{word}</th>" in page and f">{share}</td>" in page
        assert f"| {word} |" in table and f"| {share} |" in table
        assert page.count(f"{word} ") == 1  # the note that says how to read the column
    (finding,) = report.make_card(chatty).evidence["findings"]
    assert finding["id"] == "unread_responses" and finding["title"].startswith("25.0% ")
    assert report.make_card(strong).evidence["findings"] == []


def test_reports_and_cards_count_the_items_whose_requests_failed() -> None:
    items = make_items(8)
    answers = {item.id: [f"Final answer: {i + 1}"] for i, item in enumerate(items)}
    down, half = items[0].id, items[1].id  # no reply at all, and one reply of two
    del answers[down]
    broken = evaluate(
        items,
        {ident: texts * (1 if ident == half else 2) for ident, texts in answers.items()},
        spec=spec(),
        model="broken",
        errors={down: "HTTP 503", half: "HTTP 503"},
    )
    whole = evaluate(items, {i.id: ["x", "x"] for i in items}, spec=spec(), model="whole")
    board = report.build_leaderboard([broken, whole])
    for lang, word in (("en", "Failed"), ("vi", "Số câu lỗi")):
        page, table = report.board_html(board, lang=lang), report.board_markdown(board, lang=lang)
        assert f">{word}</th>" in page and f"| {word} |" in table
        rows = [
            line.split("|") for line in table.splitlines() if line.startswith(("| 1 |", "| 2 |"))
        ]
        assert {row[2].strip(): row[-2].strip() for row in rows} == {"broken": "2", "whole": "0"}
        assert page.count(f"{word} ") == 1  # the note that says how to read the column
    assert "Failed" in report.report_markdown([broken])
    assert "Failed" not in report.report_markdown([board_inputs()[0]])
    findings = {f["id"]: f["title"] for f in report.make_card(broken).evidence["findings"]}
    assert findings["missing_responses"].startswith("1 item(s)")
    assert findings["ungraded_responses"].startswith("1 item(s) lack")
    # an imported result lists what it left out, which is no item of it
    noted = board_inputs()[0] | {"errors": ["3 infrastructure-error simulation(s) excluded"]}
    assert report.failed_items(noted) == set()


def test_a_card_lists_replies_that_were_cut_off_at_the_token_limit() -> None:
    items = make_items(4)
    responses = {item.id: [f"Final answer: {i + 1}"] for i, item in enumerate(items)}
    result = evaluate(items, responses, spec=spec(), model="m", cut_off={items[0].id: [True]})
    findings = {f["id"]: f["title"] for f in report.make_card(result).evidence["findings"]}
    assert set(findings) == {"unread_responses", "cut_off_responses"}
    assert findings["cut_off_responses"].startswith("25.0% ")


def test_result_files_round_trip_and_are_checked(tmp_path) -> None:
    weak, _ = board_inputs()
    path = report.write_json(tmp_path / "sub" / "r.json", weak)
    assert report.load_result(path) == json.loads(path.read_text())
    assert report.item_scores(weak)["syn-000"] == 1.0
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema": "other"}')
    with pytest.raises(EvalError):
        report.load_result(bad)
    bad.write_text("nope")
    with pytest.raises(EvalError, match="invalid JSON"):
        report.load_result(bad)


def test_research_card_is_a_sealed_descriptive_bench_card(tmp_path) -> None:
    r = result_for(lambda i, k: i < 3, n=2, items=make_items(6), label="ckpt-1")
    card = report.make_card(r, command="vietquant evals run syn-num --model m", code_version="0")
    assert card.kind == "bench" and card.verdict == "descriptive"
    assert verify_card(card) == []
    keys = {m.key for m in card.metrics}
    assert {"mean", "items", "pass_at_2", "maj_at_n", "missing"} <= keys
    assert "ckpt-1" in card.claim and "50.0%" in card.claim
    assert card.provenance["data"]["fingerprint"] == r["items_sha256"]
    path = card.write(tmp_path / "c.json")
    assert verify_card(load_card(path)) == []


def test_board_in_vietnamese_uses_comma_decimals_and_keeps_the_numbers() -> None:
    weak, strong = board_inputs()
    board = report.build_leaderboard([weak, strong])
    en, vi = report.board_html(board), report.board_html(board, lang="vi")
    assert '<html lang="vi">' in vi and "Bảng xếp hạng VietQuant evals" in vi
    assert "Sắp xếp theo Mô hình" in vi and "2 mô hình" in vi and "Notes" not in vi
    # the same values in both languages: sort keys are equal, only the shown text differs
    keys = re.compile(r'data-v="([^"]+)"')
    assert keys.findall(en) == keys.findall(vi)
    shown = re.compile(r"\d+[.,]\d%")
    assert [t.replace(",", ".") for t in shown.findall(vi)] == shown.findall(en)
    assert "," in shown.findall(vi)[0]
    md = report.board_markdown(board, lang="vi")
    assert md.startswith("# Bảng xếp hạng VietQuant evals") and "| Hạng | Mô hình |" in md
    assert "2 models compared" in report.board_markdown(board)
    with pytest.raises(EvalError, match="lang must be"):
        report.board_html(board, lang="fr")
