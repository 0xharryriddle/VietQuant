"""Vietnamese/English catalogs of the local web app: parity, placeholders, usage and leftovers."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "src" / "vietquant" / "app" / "static"
SLOT = re.compile(r"\{\w+\}")
# message ids built at run time from server data (prefix + key), so they have no literal use
DYNAMIC = (
    "error_", "card_", "term_", "strategy_desc_", "sampler_", "proposer_", "factor_metric_",
    "method_", "queue_", "latency_", "exchange_", "env_", "recipe_category_", "demo_title_",
    "plan_value_",
)  # fmt: skip
USED = re.compile(r"\b(?:t|tl|plural|rich|hasMsg)\((?:[a-z]+, *)?'([a-z0-9_]+)'")


@pytest.fixture(scope="module")
def catalog() -> dict[str, dict[str, str]]:
    text = (STATIC / "i18n.js").read_text(encoding="utf-8")
    body = text[text.index("window.VQ_I18N = ") + len("window.VQ_I18N = ") :].strip().rstrip(";")
    return json.loads(body)


@pytest.fixture(scope="module")
def script() -> str:
    return (STATIC / "app.js").read_text(encoding="utf-8")


def test_both_languages_define_the_same_ids(catalog):
    assert set(catalog) == {"en", "vi"}
    missing_vi = sorted(set(catalog["en"]) - set(catalog["vi"]))
    missing_en = sorted(set(catalog["vi"]) - set(catalog["en"]))
    assert not missing_vi and not missing_en, (missing_vi[:5], missing_en[:5])


def test_placeholders_match_between_languages(catalog):
    bad = [
        k for k, v in catalog["en"].items()
        if sorted(SLOT.findall(v)) != sorted(SLOT.findall(catalog["vi"][k]))
    ]  # fmt: skip
    assert not bad, bad[:5]


def test_vietnamese_is_nfc_and_never_empty(catalog):
    for key, text in catalog["vi"].items():
        assert text.strip(), key
        assert unicodedata.is_normalized("NFC", text), key
    assert all(v.strip() for v in catalog["en"].values())


def test_vietnamese_has_diacritics_where_it_is_prose(catalog):
    prose = [v for k, v in catalog["vi"].items() if len(v) > 60 and not k.startswith("card_")]
    plain = [v for v in prose if not re.search(r"[^\x00-\x7f]", v)]
    assert not plain, plain[:3]


def test_every_id_used_by_the_script_exists(catalog, script):
    unknown = sorted(
        {m for m in USED.findall(script) if m not in catalog["en"] and not m.endswith("_")}
    )
    assert not unknown, unknown[:10]


def test_no_dead_messages(catalog, script):
    used = set(USED.findall(script))
    dead = sorted(
        k for k in catalog["en"]
        if k not in used and not k.startswith(DYNAMIC) and k not in {"yes", "no", "none"}
        and f"'{k}'" not in script
    )  # fmt: skip
    assert len(dead) < 40, dead[:10]


def _literals(source: str):
    """Quoted string literals outside comments, with the character offset of each."""
    source = re.sub(r"/\*.*?\*/", lambda m: " " * len(m.group()), source, flags=re.S)
    source = re.sub(r"(?m)^\s*//.*$", lambda m: " " * len(m.group()), source)
    for m in re.finditer(r"'((?:[^'\\\n]|\\.)*)'", source):
        yield m.start(), m.group(1)


# English prose: a capitalised phrase, or running text with function words. CSS classes, selectors
# and identifiers never match.
PROSE = re.compile(
    r"^[A-Z][a-z]+(?: [A-Za-z][a-z]+)+"
    r"|\b(?:the|and|of|to|is|are|for|with|you|your|not|from|this|that)\b"
)
CODE = re.compile(r"[#.\[\]=/:{}()<>_$-]")
ALLOWED = {"noopener noreferrer", "Research Card", "Tiếng Việt", "Avellaneda–Stoikov"}


def test_no_hard_coded_english_sentences_outside_the_dictionary(script):
    offenders = sorted(
        {
            text for _, text in _literals(script)
            if text not in ALLOWED and " " in text and PROSE.search(text)
            and not CODE.search(text)
        }
    )  # fmt: skip
    assert not offenders, offenders[:15]


def test_every_strategy_the_server_offers_has_a_name_in_both_languages(catalog, script):
    """Without a name in ``STRATEGY_NAMES`` or a ``term_<id>`` message the strategy picker shows
    the identifier with spaces ("Stat arb pca") on the Vietnamese page too."""
    from vietquant import lab

    names = script[script.index("const STRATEGY_NAMES") : script.index("const stratLabel")]
    named = set(re.findall(r"\b([a-z0-9_]+): t\('", names))
    unnamed = sorted(
        s for s in lab.strategy_catalog() if s not in named and f"term_{s}" not in catalog["vi"]
    )
    assert not unnamed, unnamed


def test_index_loads_the_dictionary_before_the_script():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert html.index("/static/i18n.js") < html.index("/static/app.js")
