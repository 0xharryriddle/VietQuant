"""Research Card model, hashes, rendering and meter: tamper detection and round trips."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from vietquant.card import (
    CardError,
    Cost,
    Meter,
    Metric,
    ResearchCard,
    format_metric,
    load_card,
    to_html,
    to_markdown,
    verify_card,
)


def make_card(**over) -> ResearchCard:
    base = dict(
        kind="ask",
        title="SMA 20/50",
        question="Does the 20/50 SMA crossover work?",
        claim="On synthetic data the Sharpe ratio was 0.72, so the hypothesis is not supported.",
        verdict="not_supported",
        lang="en",
        hypothesis="The strategy earns a positive Sharpe ratio.",
        metrics=(
            Metric("sharpe", "Sharpe ratio", 0.72, "number", 2, "2019-2021", True),
            Metric("cagr", "CAGR", 0.0856, "pct", 1, "", True),
            Metric("trades", "Trades", 1260, "int", 0, ""),
        ),
        evidence={"trials": {"n": 3, "budget": 3}, "deflated_sharpe": 0.86, "pbo": None},
        limits=("Synthetic data.",),
        provenance={"seed": 7, "command": "vietquant ask 'q' --seed 7", "code_version": "x"},
        cost=Cost(wall_s=1.5, cpu_s=1.4, trials=3),
    )
    base.update(over)
    return ResearchCard(**base).sealed()


def test_sealed_card_verifies_and_has_stable_id():
    card = make_card()
    assert verify_card(card) == []
    assert card.id == f"ask-{card.result_sha256[:12]}"
    assert make_card().result_sha256 == card.result_sha256


def test_unsealed_card_is_reported():
    card = replace(make_card(), result_sha256="", card_sha256="")
    assert verify_card(card) == ["card is not sealed (missing hashes)"]


@pytest.mark.parametrize(
    "change",
    [
        {"claim": "On synthetic data the Sharpe ratio was 1.72, so the hypothesis is supported."},
        {"verdict": "supported"},
        {"question": "Another question?"},
        {"evidence": {"trials": {"n": 1, "budget": 3}, "deflated_sharpe": 0.99, "pbo": None}},
        {"metrics": (Metric("sharpe", "Sharpe ratio", 9.9, "number", 2, "", True),)},
    ],
)
def test_editing_a_result_field_breaks_both_hashes(change):
    tampered = replace(make_card(), **change)
    problems = verify_card(tampered)
    assert any("result_sha256" in p for p in problems)
    assert any("card_sha256" in p for p in problems)


def test_cost_is_outside_the_hashes_but_command_is_inside_the_card_hash_only():
    card = make_card()
    slower = replace(card, cost=Cost(wall_s=99.0, cpu_s=98.0, trials=3))
    assert verify_card(slower) == []
    other_cmd = replace(card, provenance={**card.provenance, "command": "vietquant ask 'z'"})
    problems = verify_card(other_cmd)
    assert not any("result_sha256" in p for p in problems)
    assert any("card_sha256" in p for p in problems)
    other_version = replace(card, provenance={**card.provenance, "code_version": "y"})
    assert not any("result_sha256" in p for p in verify_card(other_version))


def test_json_round_trip_keeps_hashes(tmp_path: Path):
    card = make_card()
    path = card.write(tmp_path / "card.json")
    again = load_card(path)
    assert again == card or again.to_dict() == card.to_dict()
    assert verify_card(again) == []


@pytest.mark.parametrize("suffix", ["md", "html"])
def test_markdown_and_html_embed_the_card(tmp_path: Path, suffix: str):
    card = make_card(limits=("Contains --> and </script> text.",))
    path = card.write(tmp_path / f"card.{suffix}")
    again = load_card(path)
    assert verify_card(again) == []
    assert again.limits == card.limits
    assert again.result_sha256 == card.result_sha256


def test_editing_the_embedded_json_is_detected(tmp_path: Path):
    path = make_card().write(tmp_path / "card.html")
    text = path.read_text(encoding="utf-8").replace(
        '"verdict": "not_supported"', '"verdict": "supported"', 1
    )
    assert '"verdict": "supported"' in text
    path.write_text(text, encoding="utf-8")
    assert verify_card(load_card(path))


def test_write_rejects_unknown_suffix(tmp_path: Path):
    with pytest.raises(CardError, match=r"\.json, \.md or \.html"):
        make_card().write(tmp_path / "card.txt")


def test_rendered_pages_have_claim_verdict_and_disclaimer():
    en = make_card()
    vi = make_card(
        lang="vi",
        claim="Trên dữ liệu mô phỏng, Sharpe là 0,72.",
        title="Giao cắt SMA 20/50",
        question="Chiến lược có hiệu quả không?",
    )
    assert "Not supported" in to_markdown(en)
    assert "Không được ủng hộ" in to_markdown(vi)
    html = to_html(vi)
    assert "Trên dữ liệu mô phỏng, Sharpe là 0,72." in html
    assert "không phải khuyến nghị đầu tư" in html
    assert "<script src" not in html and "http://" not in html.split("<body", 1)[1]


@pytest.mark.parametrize(
    ("metric", "vi", "en"),
    [
        (Metric("a", "a", 0.0123, "pct", 2), "1,23%", "1.23%"),
        (Metric("a", "a", -0.143, "pct", 1), "−14,3%", "−14.3%"),
        (Metric("a", "a", 1260, "int", 0), "1.260", "1,260"),
        (Metric("a", "a", 0.7194, "number", 2), "0,72", "0.72"),
        (Metric("a", "a", 25, "bps", 0), "25 bps", "25 bps"),
        (Metric("a", "a", None, "number", 2), "—", "—"),
        (Metric("a", "a", "T+2", "text", 0), "T+2", "T+2"),
    ],
)
def test_metric_formatting_in_both_languages(metric, vi, en):
    assert format_metric(metric, "vi") == vi
    assert format_metric(metric, "en") == en


def test_malformed_cards_name_the_field():
    good = make_card().to_dict()
    for key, value, text in [
        ("verdict", "great", "verdict"),
        ("kind", "mystery", "kind"),
        ("lang", "fr", "lang"),
        ("claim", "", "claim"),
    ]:
        with pytest.raises(CardError, match=text):
            ResearchCard.from_dict({**good, key: value})
    dup = {**good, "metrics": [good["metrics"][0], good["metrics"][0]]}
    with pytest.raises(CardError, match="duplicate"):
        ResearchCard.from_dict(dup)
    bad_value = {**good, "metrics": [{**good["metrics"][0], "value": math.inf}]}
    with pytest.raises(CardError, match="NaN or infinity"):
        ResearchCard.from_dict(bad_value)


def test_non_finite_numbers_are_stored_as_null():
    card = make_card(evidence={"deflated_sharpe": float("nan"), "pbo": 0.5})
    data = json.loads(card.to_json())
    assert data["evidence"]["deflated_sharpe"] is None
    assert verify_card(load_card_from_text(card.to_json())) == []


def load_card_from_text(text: str) -> ResearchCard:
    return ResearchCard.from_dict(json.loads(text))


def test_meter_accumulates_time_trials_and_llm_use():
    with Meter() as meter:
        sum(range(10_000))
        meter.add_llm(1, 120)
        meter.add_llm(2, 80)
    cost = meter.cost(trials=4)
    assert cost.trials == 4
    assert cost.llm_calls == 3 and cost.llm_tokens == 200
    assert cost.wall_s >= 0 and cost.cpu_s >= 0
    running = Meter().__enter__()
    assert running.cost().wall_s >= 0
