"""Research pitch: claim first, evidence and trial count, limits and disclaimer, both formats."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest
from products_support import make_card

from vietquant.card import load_card
from vietquant.products import ProductError, pitch_html, pitch_markdown
from vietquant.studio.textcheck import DISCLAIMER


def test_markdown_leads_with_claim_and_shows_trials_limits_and_disclaimer() -> None:
    card = make_card()
    md = pitch_markdown(card)
    assert md == pitch_markdown(card)
    lines = [ln for ln in md.splitlines() if ln.strip()]
    assert lines[0] == "# SMA crossover on synthetic stocks"
    assert lines[1] == f"**{card.claim}**"
    assert lines[2] == "Verdict: Inconclusive · Trials counted: 3 of 20"
    assert lines[3].startswith(f"> {DISCLAIMER['en']}")
    assert md.index("## What this does not show") < md.index("## Reproduce it")
    assert "- Synthetic data." in md and "- Probability of backtest overfitting: not recorded" in md
    assert "```bash\nvietquant lab backtest lab.json\n```" in md
    assert f"Result hash `{card.result_sha256}`" in md
    assert md.rstrip().endswith(f"_{DISCLAIMER['en']}_")


def test_markdown_says_when_trials_were_not_recorded() -> None:
    card = make_card()
    ev = {k: v for k, v in card.evidence.items() if k != "trials"}
    md = pitch_markdown(replace(card, evidence=ev).sealed())
    assert "Trials counted: not recorded" in md
    assert "unadjusted for multiple testing" in md


def test_prereg_sentence_only_when_a_hypothesis_exists() -> None:
    assert "written before the run" in pitch_markdown(make_card())
    bare = replace(make_card(), hypothesis="").sealed()
    assert "written before the run" not in pitch_markdown(bare)
    assert "written before the run" not in pitch_html(bare)


def test_html_is_self_contained_uses_tokens_and_shows_notices() -> None:
    card = make_card()
    html = pitch_html(card)
    assert html == pitch_html(card)
    assert html.startswith("<!doctype html>") and '<html lang="en">' in html
    assert "--bg:" in html
    assert "<script" not in html and "http://" not in html and "https://" not in html
    assert not re.search(r"#[0-9a-fA-F]{6}\b", html.split("</style>")[1])
    assert (
        html.index('class="claim"')
        < html.index("Trials counted")
        < html.index("What this does not show")
    )
    assert DISCLAIMER["en"] in html and "Synthetic data." in html
    assert card.result_sha256 in html and "<pre>vietquant lab backtest lab.json</pre>" in html


def test_html_escapes_card_text() -> None:
    card = make_card(title="A <b>bold</b> & title")
    html = pitch_html(card)
    assert "<title>A &lt;b&gt;bold&lt;/b&gt; &amp; title</title>" in html
    assert "<b>bold</b>" not in html


def test_vietnamese_pitch() -> None:
    card = make_card("vi")
    md = pitch_markdown(card)
    assert "Số lần thử được đếm: 3 trên 20" in md and "Những gì kết quả này chưa chứng minh" in md
    assert DISCLAIMER["vi"] in md
    html = pitch_html(card)
    assert '<html lang="vi">' in html and "Tóm tắt nghiên cứu" in html


def test_pitch_refuses_advice_and_promises() -> None:
    bad = make_card(claim="Guaranteed 12.5% a year, buy now.")
    for render in (pitch_markdown, pitch_html):
        with pytest.raises(ProductError) as err:
            render(bad)
        assert any("buy now" in i for i in err.value.issues)
        assert any("guaranteed" in i for i in err.value.issues)
    with pytest.raises(ProductError, match="lang"):
        pitch_markdown(make_card(), lang="vi")


def test_pitch_works_from_a_card_file_roundtrip(tmp_path) -> None:
    path = make_card().write(tmp_path / "c.md")
    card = load_card(path)
    assert pitch_markdown(card) == pitch_markdown(make_card())
