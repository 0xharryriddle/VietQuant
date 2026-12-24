"""Research Card model, hashes, rendering and meter: tamper detection and round trips."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import pytest

from vietquant.card import (
    CardError,
    Cost,
    Meter,
    Metric,
    ResearchCard,
    check_display,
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


@pytest.mark.parametrize("lang", ["vi", "en"])
@pytest.mark.parametrize("suffix", ["md", "html"])
@pytest.mark.parametrize("wall", [1.0951, 1])
def test_display_matches_the_recorded_time_after_loading(tmp_path, lang, suffix, wall):
    # 1.0951 s and 1.095 s would give different two-decimal strings. An integer
    # duration also has to survive JSON reload as the same representation.
    card = make_card(lang=lang, cost=Cost(wall_s=wall, cpu_s=0.0049))
    path = card.write(tmp_path / f"card.{suffix}")
    assert check_display(path).status == "matches"
    assert ("0,005 giây" if lang == "vi" else "0.005 s") in path.read_text(encoding="utf-8")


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


FINDINGS = [
    {
        "id": "concentration",
        "severity": "high",
        "title": "The top 3 trades make 179% of the total profit",
        "fix": "The edge rests on a few outliers. Re-run without the best trades; if the result "
        "disappears, widen the sample or find what makes those trades special.",
    },
    {
        "id": "leverage_rejects",
        "severity": "low",
        "title": "2 order(s) were rejected by the leverage limit",
        "fix": "Size positions to the account's max_leverage, or raise it only if the broker "
        "really lends that much.",
    },
    {"id": "new", "severity": "info", "title": "A finding no table knows", "fix": ""},
]


def visible(html: str) -> str:
    return re.sub(r"<(script|style).*?</\1>", "", html, flags=re.DOTALL)


def test_diagnostics_are_translated_on_vietnamese_cards_and_severity_is_a_word():
    ev = {"trials": {"n": 1, "budget": None}, "findings": FINDINGS}
    vi = visible(to_html(make_card(lang="vi", evidence=ev)))
    assert "3 giao dịch lớn nhất tạo ra 179% tổng lợi nhuận" in vi
    assert "2 lệnh bị từ chối bởi giới hạn đòn bẩy" in vi
    assert "Lợi thế dựa vào vài giao dịch ngoại lệ" in vi
    assert ">Cao<" in vi and ">Thấp<" in vi and "[high]" not in vi
    assert "A finding no table knows" in vi  # no pattern: shown as stored
    assert "Re-run without" not in vi and "order(s)" not in vi
    en = visible(to_html(make_card(evidence=ev)))
    assert "The top 3 trades make 179% of the total profit" in en
    assert ">High<" in en and ">Low<" in en and ">Info<" in en
    assert "Cao" not in en
    md = to_markdown(make_card(lang="vi", evidence=ev))
    assert "Cao: 3 giao dịch lớn nhất" in md and "[high]" not in md


@pytest.mark.parametrize("plural", ["order(s) were", "orders were", "order was"])
def test_diagnostic_plural_forms_are_all_recognised(plural):
    finding = {
        "id": "x",
        "severity": "warn",
        "title": f"3 {plural} rejected by the leverage limit",
        "fix": "",
    }
    vi = to_html(make_card(lang="vi", evidence={"findings": [finding]}))
    assert "3 lệnh bị từ chối bởi giới hạn đòn bẩy" in vi


def test_evidence_uses_words_never_repeats_the_figures_and_shows_the_rule_under_the_verdict():
    ev = {
        "trials": {"n": 3, "budget": 3},
        "deflated_sharpe": 0.086,
        "pbo": 0.98,
        "psr": 0.4,
        "lookahead_audit": "not_run",
        "lockbox": "not_used",
        "n_obs": 1007,
        "task_set_sha256": "ab" * 32,
        "rejection_rule": "Reject if the deflated Sharpe probability is below 0.95.",
        "mystery_key": "x",
    }
    metrics = (
        Metric("deflated_sharpe", "Deflated Sharpe probability", 0.086, "pct", 0, "", True),
        Metric("n_obs", "Observations", 1007, "int", 0),
    )
    page = visible(to_html(make_card(evidence=ev, metrics=metrics)))
    assert "Decision rule:" in page and page.index("Decision rule:") > page.index("Verdict:")
    assert page.count("Deflated Sharpe probability") == 1  # in the headline only
    assert page.count("Observations") == 1
    assert "98%" in page and "0.980" not in page  # pbo is not a metric: shown once, as a percent
    assert "Not run" in page and "Not used" in page and "not_run" not in page
    assert "abababababab<" in page and "ab" * 32 not in page
    assert "mystery" not in page and "n obs" not in page and "rejection rule" not in page.lower()
    vi = visible(to_html(make_card(lang="vi", evidence=ev, metrics=metrics)))
    assert "Quy tắc kết luận:" in vi and "Chưa chạy" in vi and "Chưa dùng" in vi
    assert "Hộp khóa (lockbox)" in vi and "Mã băm bộ câu hỏi" in vi


def test_a_blocked_record_is_visible_even_without_the_app():
    card = make_card(
        evidence={"eligibility": "blocked", "eligibility_reasons": ["ledger_gap", "other_reason"]}
    )
    for text in (visible(to_html(card)), to_markdown(card).split("<!--")[0]):
        assert "Blocked" in text and "Trial records are missing or out of sequence." in text
        assert "other_reason" in text


def test_every_eligibility_reason_has_a_sentence_on_cards_and_dashboards():
    from vietquant.research.study import BLOCKING_REASONS, LIMITING_REASONS

    script = files("vietquant.viz").joinpath("assets/dashboard.js").read_text(encoding="utf-8")
    table = script[script.index("const STUDY_REASONS = {") :]
    dashboard = dict(re.findall(r'^  (\w+): "([^"]+)",$', table[: table.index("};")], re.M))
    codes = BLOCKING_REASONS + LIMITING_REASONS
    assert set(dashboard) == set(codes)
    for code in codes:
        evidence = {"eligibility": "limited", "eligibility_reasons": [code]}
        assert dashboard[code] in to_markdown(make_card(evidence=evidence))
        translated = re.search(rf'^  "{re.escape(dashboard[code])}": ("[^"]+"),$', script, re.M)
        assert translated, f"the dashboards have no Vietnamese sentence for {code}"
        assert json.loads(translated[1]) in to_markdown(make_card(lang="vi", evidence=evidence))


def test_the_extra_overfitting_figures_have_words_and_units():
    ev = {
        "pbo": 0.4,
        "pbo_se": 0.021,
        "prob_oos_loss": 0.31,
        "deflated_sharpe_iid": 0.957,
        "autocorrelation": 0.224,
    }
    en = to_markdown(make_card(evidence=ev))
    for label, value in (
        ("Standard error of the overfitting probability", "2%"),
        ("Probability of an out-of-sample loss", "31%"),
        ("Deflated Sharpe probability if returns were independent", "96%"),
        ("Return autocorrelation the Sharpe tests allow for", "0.22"),
    ):
        assert re.search(rf"{label}\W+{re.escape(value)}", en), label
    vi = to_markdown(make_card(lang="vi", evidence=ev))
    assert re.search(r"được tính trong kiểm định Sharpe\W+0,22", vi)
    metric = Metric("pbo", "Probability of overfitting (PBO)", 0.4, "pct", 0, "±4% from sampling")
    assert "Standard error" not in to_markdown(make_card(evidence=ev, metrics=(metric,)))


def test_provenance_is_a_short_human_line_with_hashes_cut_to_12_characters():
    prov = {
        "data": {
            "source": "synthetic(seed=7)",
            "period": "2019-01-01 to 2021-01-25",
            "fingerprint": "1fb1c4e4" * 8,
        },
        "seed": 7,
        "config_hash": "14752d5c3887" + "0" * 52,
        "code_version": "0.3.1",
        "command": "vietquant ask 'q' --seed 7",
    }
    card = make_card(provenance=prov)
    en = re.search(r'<ul class="prov">(.*?)</ul>', to_html(card), re.S).group(1)
    items = re.findall(r"<li>(.*?)</li>", en)
    assert items == [
        "Data: synthetic, seed 7",
        "data hash 1fb1c4e41fb1",
        "2019-01-01 to 2021-01-25",
        "VietQuant 0.3.1",
        "config 14752d5c3887",
        f"result {card.result_sha256[:12]}",
    ]
    vi = make_card(lang="vi", provenance=prov)
    items = re.findall(
        r"<li>(.*?)</li>", re.search(r'<ul class="prov">(.*?)</ul>', to_html(vi), re.S).group(1)
    )
    assert items[:5] == [
        "Dữ liệu: mô phỏng, seed 7",
        "mã băm dữ liệu 1fb1c4e41fb1",
        "2019-01-01 đến 2021-01-25",
        "VietQuant 0.3.1",
        "cấu hình 14752d5c3887",
    ]
    assert "overflow-wrap: anywhere" in to_html(card)  # long values wrap on a phone


def test_equity_series_is_drawn_as_a_labelled_inline_svg():
    series = {
        "id": "equity",
        "kind": "series",
        "role": "equity",
        "name": "sma 20",
        "points": [["2020-01-01", 100.0], ["2020-01-02", 90.5], ["2020-01-03", 120.0]],
    }
    en = to_html(make_card(artifacts=(series,)))
    svg = re.search(r"<svg.*?</svg>", en, re.S).group(0)
    assert 'role="img"' in svg and "Equity curve: sma 20. 2020-01-01 100.0, 2020-01-03 120.0" in svg
    assert "low 90.5, high 120.0" in svg
    assert re.search(r'<path class="line" d="M0.0 \d+\.\d L300.0 \d+\.\d L600.0 4.0"/>', svg)
    assert "<span>120.0</span><span>90.5</span>" in en and "<span>2020-01-03</span>" in en
    assert "#" not in svg  # drawn with the page tokens, so it follows the dark theme
    vi = to_html(make_card(lang="vi", artifacts=(series,)))
    assert "Đường vốn: sma 20." in vi and "thấp nhất 90,5, cao nhất 120,0" in vi


def test_long_equity_series_draws_the_low_its_label_names():
    points = [[f"d{i:04d}", 100_000.0 + 10 * i] for i in range(1000)]
    points[501][1] = 60_000.0  # a one-session crash, recovered the next session
    series = {"id": "equity", "kind": "series", "role": "equity", "points": points}
    page = to_html(make_card(artifacts=(series,)))
    assert "low 60,000.0" in page
    path = re.search(r'<path class="line" d="([^"]+)"', page).group(1)
    lowest = max(float(y) for y in re.findall(r"[ML][\d.]+ ([\d.]+)", path))
    assert lowest == 156.0  # the bottom of the 160 px plot (4 px padding): the low is drawn


@pytest.mark.parametrize(
    "artifacts",
    [
        (),
        ({"id": "equity", "kind": "series", "points": [["2020-01-01", 100.0]]},),
        ({"id": "equity", "kind": "series", "points": [["d", "x"], ["e", "y"]]},),
        ({"id": "equity", "kind": "series", "points": [["d", 1.0], ["e", float("inf")]]},),
        ({"id": "other", "kind": "table", "role": "x", "points": [["d", 1.0], ["e", 2.0]]},),
    ],
)
def test_no_chart_without_a_usable_equity_series(artifacts):
    assert "<svg" not in to_html(make_card(artifacts=artifacts))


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
