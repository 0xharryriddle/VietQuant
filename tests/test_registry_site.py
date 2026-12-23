"""The static registry site: every card renders, filters are pages, output is reproducible."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from registry_support import make_card

from vietquant.card import load_card
from vietquant.card.badge import LEGACY_POLICY
from vietquant.registry import RegistryError, add_card, apply_badge_policy, record_reproduction
from vietquant.registry import site as site_module
from vietquant.registry.site import build_site


def recipe(lang: str, seed: int):
    """One language of a recipe card, paired with the other by its ``recipe:`` tag."""
    en = lang == "en"
    return make_card(
        seed=seed,
        kind="recipe",
        verdict="descriptive",
        lang=lang,
        title="Zebra moving average" if en else "Đường trung bình vằn",
        claim=f"Sharpe 0.{seed}2 over 1,260 bars." if en else f"Sharpe 0,{seed}2 trên 1.260 phiên.",
        limits=("Synthetic data.",) if en else ("Dữ liệu tổng hợp.",),
        tags=("recipe:zebra-ma",),
        evidence={
            "trials": {"n": 1, "budget": None},
            "lockbox": "not_used",
            "findings": [
                {
                    "id": "param_count",
                    "severity": "warn",
                    "title": "The strategy has 24 parameters: a high risk of overfitting",
                    "fix": "Cut it to at most 10 parameters, fix the weak ones by theory, and "
                    "count the search when you tuned them.",
                }
            ],
        },
        artifacts=(
            {
                "id": "equity",
                "kind": "series",
                "role": "equity",
                "name": "zebra",
                "points": [["2020-01-01", 100.0], ["2020-01-02", 101.5], ["2020-01-03", 99.0]],
            },
        ),
    )


CARDS = {
    "backtest": make_card(seed=3, kind="backtest", verdict="supported"),
    "study": make_card(seed=4, kind="study", verdict="inconclusive", limits=()),  # not verified
    "fund_vi": make_card(
        seed=5,
        kind="fund",
        verdict="descriptive",
        lang="vi",
        title="Báo cáo quỹ mô phỏng",
        claim="Quỹ mô phỏng lãi 4,2% trong năm.",
        limits=("Dữ liệu tổng hợp.",),
        evidence={"trials": {"n": 1, "budget": None}},
    ),
    "evil": make_card(seed=6, title="<b onmouseover=alert(1)>crossover</b>"),
    "recipe_en": recipe("en", 7),
    "recipe_vi": recipe("vi", 8),
    "bench": make_card(
        seed=9,
        kind="bench",
        verdict="descriptive",
        title="Evalbench v1: some model",
        claim="Some model scored 10.0% on 316 items.",
        tags=("evalbench",),
        evidence={"runner": "openai", "task_set_sha256": "ab" * 32, "lockbox": None},
    ),
}
EN_TREE = ("backtest", "evil", "study", "recipe_en", "bench")  # cards of the English tree
VI_TREE = ("fund_vi", "recipe_vi", "bench")
BASE = "https://example.org/VietQuant/research/"


@pytest.fixture
def reg(tmp_path: Path) -> Path:
    root = tmp_path / "registry"
    for card in CARDS.values():
        add_card(root, card, by="alice", at="2026-12-01")
    record_reproduction(root, CARDS["backtest"].id, by="bob", at="2026-12-02", rerun=lambda c: c)
    record_reproduction(
        root, CARDS["backtest"].id, by="carol", at="2026-12-03", rerun=lambda c: "0" * 64
    )
    return root


def read(out: Path, rel: str) -> str:
    return (out / rel).read_text(encoding="utf-8")


def listed(page: str) -> list[str]:
    """Card ids in the order a list page shows them."""
    return re.findall(r'<td class="title"[^>]*><a href="(?:\.\./)?cards/([^"]+)\.html"', page)


def ids(*names: str) -> list[str]:
    return [CARDS[n].id for n in names]


def build_both(reg: Path, tmp_path: Path, **kw) -> Path:
    out = tmp_path / "site"
    build_site(reg, out, lang="en", **kw)
    build_site(reg, out / "vi", lang="vi", **kw)
    return out


def test_every_card_of_a_language_gets_a_page_and_a_json_copy_that_still_verifies(reg, tmp_path):
    out = tmp_path / "site"
    for lang, names, sub in (("en", EN_TREE, ""), ("vi", VI_TREE, "vi/")):
        written = build_site(reg, out / sub, lang=lang)
        assert written == sorted(written)
        assert sorted(p for p in written if p.startswith("cards/")) == sorted(
            f"cards/{i}.{ext}" for i in ids(*names) for ext in ("html", "json")
        )
        for card_id in ids(*names):
            page = read(out, f"{sub}cards/{card_id}.html")
            assert page.count("<main>") == 1 and page.count('<header class="vq-top">') == 1
            # the embedded card JSON is the registered card: hashes still verify
            assert load_card(out / f"{sub}cards/{card_id}.html") == load_card(
                reg / f"cards/{card_id}.json"
            )


def test_each_tree_lists_only_its_own_cards_plus_the_benchmarks_sorted_by_kind_then_title(
    reg, tmp_path
):
    out = build_both(reg, tmp_path)
    en, vi = read(out, "index.html"), read(out, "vi/index.html")
    # kind (backtest, bench, recipe, study), then title
    assert listed(en) == ids("evil", "backtest", "bench", "recipe_en", "study")
    assert listed(vi) == ids("bench", "fund_vi", "recipe_vi")
    assert ">5 cards<" in en and ">3 thẻ<" in vi
    assert CARDS["recipe_vi"].id not in en and CARDS["recipe_en"].id not in vi
    assert not (out / "vi" / "cards" / f"{CARDS['backtest'].id}.html").exists()
    assert not (out / "cards" / f"{CARDS['recipe_vi'].id}.html").exists()
    # the benchmark page exists once per tree
    for sub in ("", "vi/"):
        assert (out / f"{sub}cards/{CARDS['bench'].id}.html").is_file()


def test_the_two_languages_of_a_recipe_link_to_each_other(reg, tmp_path):
    out = build_both(reg, tmp_path)
    en_id, vi_id = CARDS["recipe_en"].id, CARDS["recipe_vi"].id
    en = read(out, f"cards/{en_id}.html")
    vi = read(out, f"vi/cards/{vi_id}.html")
    assert f'<a href="../vi/cards/{vi_id}.html" hreflang="vi" lang="vi">Tiếng Việt</a>' in en
    assert f'<a href="../../cards/{en_id}.html" hreflang="en" lang="en">English</a>' in vi
    # the link resolves to a real page in the other tree
    assert (out / "cards" / ".." / "vi" / "cards" / f"{vi_id}.html").is_file()
    assert (out / "vi" / "cards" / ".." / ".." / "cards" / f"{en_id}.html").is_file()
    # a card with no twin links to the other tree's index
    assert 'href="../vi/index.html" hreflang="vi"' in read(
        out, f"cards/{CARDS['backtest'].id}.html"
    )
    assert 'href="../../index.html" hreflang="en"' in read(
        out, f"vi/cards/{CARDS['fund_vi'].id}.html"
    )


def test_every_page_has_the_top_navigation_with_the_brand_and_the_other_language(reg, tmp_path):
    out = build_both(reg, tmp_path, leaderboard_url="../leaderboard/")
    index = read(out, "index.html")
    assert '<ol class="vq-trail"><li><a href="https://github.com/0xharryriddle/VietQuant">' in index
    assert 'href="vi/index.html" hreflang="vi" lang="vi">Tiếng Việt</a>' in index
    assert '<a href="../leaderboard/">Leaderboard</a>' in index
    card = read(out, f"cards/{CARDS['backtest'].id}.html")
    assert '<a href="../index.html">Research registry</a>' in card
    assert 'aria-current="page"' in card and "../leaderboard/" in card
    vi_filter = read(out, "vi/by/kind-recipe.html")
    assert 'href="../index.html">Kho nghiên cứu</a>' in vi_filter
    assert 'href="../../index.html" hreflang="en" lang="en">English</a>' in vi_filter
    assert "../../leaderboard/" in vi_filter  # relative links are rebased on the page depth
    for path in out.rglob("*.html"):
        assert read(out, path.relative_to(out).as_posix()).count('class="vq-top"') == 1, path


def test_base_url_adds_canonical_hreflang_and_og_url_and_points_at_the_docs(reg, tmp_path):
    out = build_both(reg, tmp_path, base_url=BASE)
    en_id, vi_id = CARDS["recipe_en"].id, CARDS["recipe_vi"].id
    en = read(out, f"cards/{en_id}.html")
    vi = read(out, f"vi/cards/{vi_id}.html")
    own = f'<link rel="canonical" href="{BASE}cards/{en_id}.html">'
    assert own in en and f'<meta property="og:url" content="{BASE}cards/{en_id}.html">' in en
    assert f'<link rel="canonical" href="{BASE}vi/cards/{vi_id}.html">' in vi
    for page in (en, vi):
        assert f'<link rel="alternate" hreflang="en" href="{BASE}cards/{en_id}.html">' in page
        assert f'<link rel="alternate" hreflang="vi" href="{BASE}vi/cards/{vi_id}.html">' in page
        assert '<a href="https://0xharryriddle.github.io/VietQuant/">VietQuant</a>' in page
        assert 'rel="icon" href="https://0xharryriddle.github.io/VietQuant/assets/logo.svg"' in page
    # one canonical per benchmark card: the English tree, from both trees
    bench = CARDS["bench"].id
    for sub in ("", "vi/"):
        page = read(out, f"{sub}cards/{bench}.html")
        assert f'<link rel="canonical" href="{BASE}cards/{bench}.html">' in page
        assert 'rel="alternate"' not in page
    assert f'<link rel="canonical" href="{BASE}vi/">' in read(out, "vi/index.html")
    index = read(out, "index.html")
    assert f'<link rel="canonical" href="{BASE}">' in index
    assert f'hreflang="vi" href="{BASE}vi/">' in index
    # docs links in the legend follow the docs URL; a custom one wins
    assert 'href="https://0xharryriddle.github.io/VietQuant/research-cards/"' in index
    custom = tmp_path / "custom"
    build_site(reg, custom, base_url=BASE, docs_url="https://docs.example.org/vq")
    page = read(custom, "index.html")
    assert 'href="https://docs.example.org/vq/badges/"' in page
    assert 'rel="icon" href="https://docs.example.org/vq/assets/logo.svg"' in page


def test_without_base_url_no_page_names_an_absolute_site_url(reg, tmp_path):
    out = build_both(reg, tmp_path)
    for path in out.rglob("*.html"):
        text = read(out, path.relative_to(out).as_posix())
        assert 'rel="canonical"' not in text and 'rel="alternate"' not in text, path
        assert 'property="og:url"' not in text, path
        assert 'rel="icon" href="data:image/svg+xml,' in text, path
        assert "github.io" not in text, path


def test_every_page_has_a_branded_title_a_description_and_the_claim_is_cut(reg, tmp_path):
    out = build_both(reg, tmp_path)
    long_claim = "word " * 80
    long = make_card(seed=11, kind="study", claim=long_claim.strip())
    add_card(reg, long, by="alice", at="2026-12-01")
    build_site(reg, out / "again")
    index = read(out, "index.html")
    assert "<title>Research registry · VietQuant</title>" in index
    assert '<meta name="description" content="5 sealed research cards with verdicts' in index
    vi_index = read(out, "vi/index.html")
    assert "<title>Kho nghiên cứu · VietQuant</title>" in vi_index
    card = read(out, f"cards/{CARDS['backtest'].id}.html")
    assert "<title>Moving-average crossover on synthetic bars · VietQuant research registry" in card
    assert f'<meta name="description" content="{CARDS["backtest"].claim}">' in card
    vi_card = read(out, f"vi/cards/{CARDS['fund_vi'].id}.html")
    assert "· Kho nghiên cứu VietQuant</title>" in vi_card
    page = read(out / "again", f"cards/{long.id}.html")
    desc = re.search(r'<meta name="description" content="([^"]*)"', page).group(1)
    assert len(desc) <= 155 and desc.endswith("…")


def test_the_index_explains_the_verdicts_and_links_the_docs(reg, tmp_path):
    out = build_both(reg, tmp_path)
    en, vi = read(out, "index.html"), read(out, "vi/index.html")
    assert "the test was run and failed its own rule" in en
    assert "đã kiểm định và không đạt quy tắc của chính nó" in vi
    for page in (en, vi):
        assert "research-cards" in page and "badges.md" in page  # GitHub docs pages by default
    assert 'class="legend"' not in read(
        out, "by/kind-recipe.html"
    )  # the legend is on the index only


def test_index_lists_all_cards_of_the_tree_with_badges_and_reproduction_counts(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    page = read(out, "index.html")
    for card_id in ids(*EN_TREE):
        assert f'href="cards/{card_id}.html"' in page
    assert page.count("<tr>") == 6  # header + five cards
    assert "1 matched, 1 mismatched" in page and "Not yet reproduced" in page
    assert 'aria-label="VietQuant: reproduced"' in page
    assert 'aria-label="VietQuant: checked"' in page
    assert "Báo cáo quỹ mô phỏng" not in page
    vi = tmp_path / "vi"
    build_site(reg, vi, lang="vi")
    assert "Báo cáo quỹ mô phỏng" in read(vi, "index.html") and 'lang="vi"' in read(
        vi, "index.html"
    )


def test_a_card_without_a_badge_shows_a_dash_with_the_reason_not_the_word_none(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    page = read(out, "index.html")
    assert 'title="No badge yet">—</span><span class="sr">No badge yet</span>' in page
    assert ">none<" not in page


def test_kinds_are_translated_in_the_filter_and_the_column(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out, lang="vi")
    page = read(out, "index.html")
    assert ">Công thức<" in page and ">Đánh giá mô hình<" in page
    assert ">recipe<" not in page and ">bench<" not in page


def test_filters_by_kind_verdict_and_badge_are_static_pages(reg, tmp_path):
    out = tmp_path / "site"
    written = build_site(reg, out)
    assert {
        "by/kind-backtest.html",
        "by/kind-study.html",
        "by/kind-recipe.html",
        "by/kind-bench.html",
        "by/verdict-supported.html",
        "by/verdict-descriptive.html",
        "by/badge-verified.html",
        "by/badge-reproduced.html",
    } <= set(written)
    assert "by/kind-fund.html" not in written  # a Vietnamese card: not in this tree
    assert "by/badge-lockbox.html" not in written  # nobody earned it: no empty page
    study = read(out, "by/kind-study.html")
    assert study.count("<tr>") == 2 and 'aria-current="page"' in study
    assert 'href="../cards/' in study and 'href="../index.html"' in study
    reproduced = read(out, "by/badge-reproduced.html")
    assert reproduced.count("<tr>") == 2 and ">1 card<" in reproduced
    supported = read(out, "by/verdict-supported.html")
    assert supported.count("<tr>") == 2
    assert "<title>Research registry: Supported · VietQuant</title>" in supported


def test_card_page_shows_unmet_rules_reproductions_and_who_added_it(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    page = read(out, f"cards/{CARDS['backtest'].id}.html")
    assert "bob" in page and "carol" in page and "Mismatch" in page
    assert "Added by alice on 2026-12-01" in page
    assert "Lockbox: Not met" in page and "No lockbox was used for this card." in page
    assert "lockbox_opened" not in page and "None" not in page  # no rule id, no Python None
    unverified = read(out, f"cards/{CARDS['study'].id}.html")
    assert "Checked: Not met" in unverified and "limits are empty" in unverified
    assert 'aria-label="VietQuant: not checked"' in unverified
    bench = read(out, f"cards/{CARDS['bench'].id}.html")
    assert "Lockbox: Not met" in bench and "None" not in bench


def test_card_page_says_what_was_checked_and_what_was_not(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    page = read(out, f"cards/{CARDS['backtest'].id}.html")
    assert "<h3>What was checked</h3>" in page
    assert "Hashes: both verify" in page
    assert "Rerun: the recorded command is one that vietquant card reproduce reruns" in page
    assert "Claim: 1 figure(s) or phrase(s) agree with the card; the rest of" in page
    evidence = "Evidence: no contradiction between the trial count, its budget, the eligibility"
    assert evidence in page  # 12 trials against a budget of 50
    assert "Lockbox: not used, as the card itself reports." in page
    vi = tmp_path / "vi"
    build_site(reg, vi, lang="vi")
    page = read(vi, f"cards/{CARDS['fund_vi'].id}.html")
    assert "Đã kiểm tra những gì" in page and "Phát biểu: chưa kiểm tra" in page
    assert "Lockbox: không dùng, theo thẻ tự báo." in page


def test_a_card_with_more_trials_than_its_budget_is_shown_as_contradicting_itself(tmp_path):
    root = tmp_path / "registry"
    evidence = {"trials": {"n": 51, "budget": 50}, "deflated_sharpe": 0.41, "pbo": 0.3,
                "lookahead_audit": "pass", "lockbox": "not_used"}  # fmt: skip
    over = make_card(seed=3, evidence=evidence)  # every other rule of `checked` is met
    add_card(root, over, by="alice", at="2026-12-01")
    out = tmp_path / "site"
    written = build_site(root, out)
    assert "by/badge-verified.html" not in written
    page = read(out, f"cards/{over.id}.html")
    assert "Evidence: contradicts itself (more trials than the budget" in page
    assert 'aria-label="VietQuant: not checked"' in page and "Checked: Not met" in page


def test_the_site_shows_current_badges_for_a_legacy_index(tmp_path):
    root = tmp_path / "registry"
    bench = make_card(
        seed=9, kind="bench", verdict="descriptive", title="Evalbench v1: some model",
        claim="Some model scored 10.0% on 316 items.", tags=("evalbench",),
        provenance={"command": "vietquant evalbench run openai --model m"},
    )  # fmt: skip
    add_card(root, bench, by="alice", at="2026-12-01")
    apply_badge_policy(root, LEGACY_POLICY)
    index_before = (root / "index.json").read_bytes()
    assert '"verified"' in index_before.decode("utf-8")  # what the legacy index recorded
    out = tmp_path / "site"
    written = build_site(root, out)
    assert "by/badge-verified.html" not in written
    page = read(out, f"cards/{bench.id}.html")
    assert 'aria-label="VietQuant: not checked"' in page
    assert "Rerun: vietquant card reproduce cannot rerun the recorded command." in page
    assert (root / "index.json").read_bytes() == index_before  # the index is not rewritten


def test_vietnamese_card_pages_and_index_use_vietnamese_words(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out, lang="vi")
    index = read(out, "index.html")
    assert "Kho nghiên cứu" in index and "Tất cả" in index and "Tái lập" in index
    page = read(out, f"cards/{CARDS['fund_vi'].id}.html")
    assert "Chưa đạt" in page and "Hộp khóa (lockbox): Chưa đạt" in page
    assert "Tất cả thẻ" not in page and "a strategy card needs" not in page
    assert "Thẻ đã niêm phong" not in page  # the verified rules are met for this card
    recipe = read(out, f"cards/{CARDS['recipe_vi'].id}.html")
    visible = re.sub(r"<script.*?</script>", "", recipe, flags=re.DOTALL)
    assert "Chiến lược có 24 tham số: nguy cơ quá khớp cao" in visible
    assert "Cut it to at most" not in visible and "Hãy giảm xuống tối đa 10 tham số" in visible


def test_untrusted_card_text_is_escaped(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    for rel in ("index.html", *[f"cards/{i}.html" for i in ids(*EN_TREE)]):
        html = re.sub(r"<script.*?</script>", "", read(out, rel), flags=re.DOTALL)
        assert "<b onmouseover" not in html, rel
    assert "&lt;b onmouseover=alert(1)&gt;crossover&lt;/b&gt;" in read(out, "index.html")


def test_site_needs_no_scripts_and_fetches_nothing(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    for path in out.rglob("*.html"):
        text = path.read_text(encoding="utf-8")
        scripts = re.findall(r"<script[^>]*>", text)
        assert all('type="application/vnd.vietquant.card+json"' in s for s in scripts), path
        assert "src=" not in text and "@import" not in text, path
        assert "http://" not in text.replace("http://www.w3.org/2000/svg", ""), path
        assert 'name="viewport"' in text and "prefers-color-scheme: dark" in text, path
        assert "max-width: 640px" in text, path


def test_site_css_uses_tokens_only():
    for css in (
        site_module._CSS,
        site_module._LIST_CSS,
        site_module._CARD_CSS,
        site_module._CARD_TABLE_CSS,
    ):
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b", css)
        assert "transition" not in css and "animation" not in css
        assert "gradient" not in css


def test_badge_files_are_written_and_well_formed(reg, tmp_path):
    out = tmp_path / "site"
    build_site(reg, out)
    names = sorted(p.name for p in (out / "badges").glob("*.svg"))
    assert names == [
        "lockbox-not.svg",
        "lockbox.svg",
        "reproduced-not.svg",
        "reproduced.svg",
        "verified-not.svg",
        "verified.svg",
    ]
    for p in (out / "badges").glob("*.svg"):
        ET.fromstring(p.read_text(encoding="utf-8"))


def test_the_same_registry_always_builds_the_same_bytes(reg, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    build_site(reg, a)
    build_site(reg, b)
    files_a = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    assert files_a == sorted(p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file())
    assert all((a / f).read_bytes() == (b / f).read_bytes() for f in files_a)


def test_site_refuses_a_registry_that_does_not_verify(reg, tmp_path):
    victim = next((reg / "cards").glob("backtest-*.json"))
    victim.write_text(victim.read_text(encoding="utf-8").replace("Sharpe", "Sharpe!"), "utf-8")
    with pytest.raises(RegistryError, match="fails verification"):
        build_site(reg, tmp_path / "site")
    assert not (tmp_path / "site").exists()


def test_an_empty_registry_is_an_error_and_an_unknown_language_too(tmp_path, reg):
    with pytest.raises(RegistryError, match="no index.json"):
        build_site(tmp_path / "empty", tmp_path / "site")
    with pytest.raises(RegistryError, match="lang"):
        build_site(reg, tmp_path / "site", lang="fr")
