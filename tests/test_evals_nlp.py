"""FinBen task adapters, the ``ner_f1`` and ``rouge`` scorers, and the parquet reader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from vietquant.evals import ner, rouge
from vietquant.evals.benchmarks import _tabular, nlp
from vietquant.evals.core import EvalError, Target, score


def _fake_parquet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spec_id: str, rows) -> Path:
    """Make the adapter of ``spec_id`` read ``rows`` as if its parquet file held them."""
    spec = next(s for s in nlp.SPECS if s.id == spec_id)
    path = tmp_path / spec.sources[0].paths[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"PAR1")
    real = _tabular.read_rows

    def read(p: Path):
        return iter(rows) if p == path else real(p)

    monkeypatch.setattr(nlp, "read_rows", read)
    return tmp_path


def oracle(target: Target) -> str:
    if target.scorer == "label":
        return f"Final answer: {target.value}"
    if target.scorer == "rouge":
        return f"Final answer:\n{target.value}"
    pairs = target.value
    if target.meta.get("format") == "triples":
        return "Final answer:\n" + "\n".join(f"{h} ; {r}" for h, r in pairs)
    return "Final answer:\n" + "\n".join(f"{n}, {t}" for n, t in pairs)


# ---------------------------------------------------------------------- classification


def test_fomc_label_set_and_oracle(monkeypatch, tmp_path) -> None:
    labels = ["dovish", "hawkish", "neutral"]
    rows = [
        {
            "id": f"fomc{i}",
            "query": f"Classify the stance.\nText: sentence {i}.\nAnswer:",
            "answer": labels[i % 3],
            "text": f"sentence {i}.",
            "choices": labels,
            "gold": i % 3,
        }
        for i in range(6)
    ]
    raw = _fake_parquet(monkeypatch, tmp_path, "finben-fomc", rows)
    items = list(nlp.ADAPTERS["finben-fomc"](raw, "test"))
    assert [i.target.value for i in items] == ["dovish", "hawkish", "neutral"] * 2
    assert all(i.target.options == tuple(labels) for i in items)
    assert not items[0].messages[1]["content"].endswith("Answer:")
    assert items[0].meta["question"] == "sentence 0."
    assert len({i.id for i in items}) == 6
    for item in items:
        assert score(item.target, oracle(item.target)).value == 1.0
    assert score(items[0].target, "Final answer: hawkish").value == 0.0


def test_headlines_yes_no_and_label_type(monkeypatch, tmp_path) -> None:
    rows = [
        {
            "id": "h1",
            "query": "Is there a Price? Please answer Yes or No.\nText: gold up\nAnswer:",
            "answer": "No",
            "choices": ["Yes", "No"],
            "gold": 1,
            "label_type": "Price or Not",
        }
    ]
    raw = _fake_parquet(monkeypatch, tmp_path, "finben-headlines", rows)
    (item,) = nlp.ADAPTERS["finben-headlines"](raw, "test")
    assert item.target.value == "No" and item.target.options == ("Yes", "No")
    assert item.meta["label_type"] == "Price or Not"
    assert score(item.target, "Final answer: No").value == 1.0
    assert score(item.target, "Final answer: Yes").value == 0.0


def test_gold_index_outside_choices_is_an_error(monkeypatch, tmp_path) -> None:
    rows = [
        {"id": "g", "query": "q\nAnswer:", "answer": "good", "choices": ["good", "bad"], "gold": 5}
    ]
    raw = _fake_parquet(monkeypatch, tmp_path, "finben-german", rows)
    with pytest.raises(EvalError, match="gold 5"):
        list(nlp.ADAPTERS["finben-german"](raw, "test"))


def test_only_the_test_split_exists(monkeypatch, tmp_path) -> None:
    raw = _fake_parquet(monkeypatch, tmp_path, "finben-fpb", [])
    with pytest.raises(EvalError, match="split test only"):
        list(nlp.ADAPTERS["finben-fpb"](raw, "train"))


# ---------------------------------------------------------------------- NER, relations, summaries


def test_ner_adapter_builds_entity_targets(monkeypatch, tmp_path) -> None:
    rows = [
        {
            "query": "Find entities.\nText: Acme Corp hired Jane Roe.\nAnswer:",
            "answer": "Acme Corp, ORG\nJane Roe, PER",
            "label": ["B-ORG", "I-ORG"],
            "text": "Acme Corp hired Jane Roe.",
        },
        {
            "query": "Find entities.\nText: Nothing here.\nAnswer:",
            "answer": "",
            "label": [],
            "text": "Nothing here.",
        },
    ]
    raw = _fake_parquet(monkeypatch, tmp_path, "finben-ner", rows)
    first, empty = nlp.ADAPTERS["finben-ner"](raw, "test")
    assert first.target.value == [["Acme Corp", "ORG"], ["Jane Roe", "PER"]]
    assert empty.target.value == []
    assert score(first.target, oracle(first.target)).value == 1.0
    assert score(empty.target, "Final answer: none").value == 1.0
    assert score(empty.target, "Final answer: Acme, ORG").value == 0.0


def test_finred_triples_and_ectsum_reference(monkeypatch, tmp_path) -> None:
    rows = [
        {
            "id": "finred0",
            "query": "Find triples.\nAnswer:",
            "text": "s",
            "answer": "A ; B ; subsidiary",
            "label": ["A ; B ; subsidiary", "C ; D ; owner_of"],
        }
    ]
    raw = _fake_parquet(monkeypatch, tmp_path, "finben-finred", rows)
    (item,) = nlp.ADAPTERS["finben-finred"](raw, "test")
    assert item.target.meta["format"] == "triples" and len(item.target.value) == 2
    assert score(item.target, oracle(item.target)).value == 1.0
    half = score(item.target, "Final answer:\nA ; B ; subsidiary")
    assert half.value == pytest.approx(2 / 3) and half.detail == "tp=1 fp=0 fn=1"

    sentences = ["Revenue rose.", "We moved offices.", "Margins improved."]
    rows = [
        {
            "id": "e0",
            "query": "x",
            "answer": "1\n0\n1",
            "label": [1, 0, 1],
            "text": "\n".join(sentences),
        }
    ]
    raw = _fake_parquet(monkeypatch, tmp_path, "finben-ectsum", rows)
    (summary,) = nlp.ADAPTERS["finben-ectsum"](raw, "test")
    assert summary.target.value == "Revenue rose.\nMargins improved."
    assert "We moved offices." in summary.messages[1]["content"]
    assert score(summary.target, oracle(summary.target)).value == 1.0
    rows[0]["label"] = [1, 0]
    raw = _fake_parquet(monkeypatch, tmp_path, "finben-ectsum", rows)
    with pytest.raises(EvalError, match="2 flags for 3 sentences"):
        list(nlp.ADAPTERS["finben-ectsum"](raw, "test"))


def test_vi_banking_sentiment_checks_flag_columns(tmp_path: Path) -> None:
    path = tmp_path / "rows/default/test.jsonl"
    path.parent.mkdir(parents=True)
    rows = [
        {
            "id_paragraph": 1,
            "text_paragraph": "Nợ xấu tăng.",
            "chu_de": "Nợ xấu",
            "tieu_cuc": "x",
            "tich_cuc": "nan",
            "trung_lap": "nan",
            "label": 0,
        },
        {
            "id_paragraph": 2,
            "text_paragraph": "Lãi suất ổn định.",
            "chu_de": "Lãi suất",
            "tieu_cuc": "nan",
            "tich_cuc": "nan",
            "trung_lap": "x",
            "label": 2,
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    items = list(nlp.ADAPTERS["vi-banking-sentiment"](tmp_path, "test"))
    assert [i.target.value for i in items] == ["negative", "neutral"]
    assert items[0].target.options == ("negative", "positive", "neutral")
    assert all(score(i.target, oracle(i.target)).value == 1.0 for i in items)
    rows[0]["label"] = 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    with pytest.raises(EvalError, match="disagrees"):
        list(nlp.ADAPTERS["vi-banking-sentiment"](tmp_path, "test"))


def test_specs_are_consistent() -> None:
    ids = [s.id for s in nlp.SPECS]
    assert ids == list(nlp.ADAPTERS) and len(set(ids)) == len(ids)
    by_id = {s.id: s for s in nlp.SPECS}
    assert by_id["finben-fomc"].gated is False and by_id["finben-fomc"].commercial is False
    assert by_id["finben-fpb"].gated is True
    assert by_id["finben-ner"].scorer == "ner_f1" and by_id["finben-ectsum"].scorer == "rouge"
    for spec in nlp.SPECS:
        assert all(len(s.revision) == 40 for s in spec.sources)


# ---------------------------------------------------------------------- parquet reader


def test_parquet_without_pyarrow_names_the_extra(monkeypatch, tmp_path) -> None:
    path = tmp_path / "x.parquet"
    path.write_bytes(b"PAR1")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(EvalError, match=r"vietquant\[data\]"):
        list(_tabular.read_rows(path))


def test_parquet_roundtrip_with_pyarrow(tmp_path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    table = pa.table({"query": ["q\nAnswer:"], "choices": [["a", "b"]], "gold": [1]})
    pq.write_table(table, tmp_path / "t.parquet")
    (row,) = _tabular.read_rows(tmp_path / "t.parquet")
    assert row == {"query": "q\nAnswer:", "choices": ["a", "b"], "gold": 1}


# ---------------------------------------------------------------------- ner_f1 scorer


def test_bio_entities_follow_conlleval_rules() -> None:
    tags = ["B-PER", "I-PER", "O", "B-LOC", "I-ORG", "B-ORG", "B-ORG"]
    assert ner.bio_entities(tags) == {
        ("PER", 0, 2),
        ("LOC", 3, 4),
        ("ORG", 4, 5),
        ("ORG", 5, 6),
        ("ORG", 6, 7),
    }
    assert ner.bio_entities(["I-PER", "I-PER"]) == {("PER", 0, 2)}
    with pytest.raises(EvalError, match="unsupported tag"):
        ner.bio_entities(["S-PER"])


def test_tag_f1_matches_seqeval_on_a_documented_example() -> None:
    # seqeval 1.2.2: precision = recall = f1 = 2/3 for exactly this pair.
    gold = [["B-PER", "I-PER", "O", "B-LOC", "O", "B-ORG", "I-ORG"]]
    pred = [["B-PER", "O", "O", "B-LOC", "O", "B-ORG", "I-ORG"]]
    precision, recall, f1 = ner.tag_f1(gold, pred)
    assert precision == pytest.approx(2 / 3) and recall == pytest.approx(2 / 3)
    assert f1 == pytest.approx(2 / 3)
    # adding a second, perfect sequence: tp=3, fp=1, fn=1 -> p = r = f1 = 3/4
    assert ner.tag_f1([*gold, ["B-LOC"]], [*pred, ["B-LOC"]]) == pytest.approx((0.75, 0.75, 0.75))


def test_ner_scorer_hand_computed_cases() -> None:
    target = Target("ner_f1", [["Apple Inc", "ORG"], ["Tim Cook", "PER"], ["Cupertino", "LOC"]])
    exact = score(target, "Final answer:\nApple Inc, ORG\nTim Cook, PER\nCupertino, LOC")
    assert exact.value == 1.0
    # one right, one wrong type, one missing, one spurious: tp=1 fp=2 fn=2 -> p=1/3 r=1/3 f1=1/3
    mixed = score(target, "Final answer:\nApple Inc, ORG\nTim Cook, ORG\nMicrosoft, ORG")
    assert mixed.value == pytest.approx(1 / 3) and mixed.detail == "tp=1 fp=2 fn=2"
    # semicolons, bullets, a think block and a lower-case type are tolerated
    loose = score(target, "<think>x</think>Final answer: - Apple Inc, org; Tim Cook, PER")
    assert loose.value == pytest.approx(0.8) and loose.detail == "tp=2 fp=0 fn=1"
    assert score(target, "Final answer: none").value == 0.0


def test_ner_repeated_entities_count_as_a_multiset() -> None:
    target = Target("ner_f1", [["Acme", "ORG"], ["Acme", "ORG"]])
    assert score(target, "Final answer:\nAcme, ORG").value == pytest.approx(2 / 3)
    assert score(target, "Final answer:\nAcme, ORG\nAcme, ORG").value == 1.0


# ---------------------------------------------------------------------- rouge scorer

# rouge-score 0.1.2 (use_stemmer False or True give the same numbers here):
#   score('The quick brown fox jumps over the lazy dog', 'The quick brown dog jumps on the log.')
#   rouge1 P=.75 R=.6667 F=.7059, rouge2 P=.2857 R=.25 F=.2667, rougeL P=.625 R=.5556 F=.5882
_REF = "The quick brown fox jumps over the lazy dog"
_CAND = "The quick brown dog jumps on the log."


def test_rouge_matches_the_published_package_on_its_example() -> None:
    scores = rouge.rouge_scores(_CAND, _REF)
    assert scores["rouge1"].precision == pytest.approx(0.75)
    assert scores["rouge1"].recall == pytest.approx(0.6666666666666666)
    assert scores["rouge1"].fmeasure == pytest.approx(0.7058823529411765)
    assert scores["rouge2"].precision == pytest.approx(0.2857142857142857)
    assert scores["rouge2"].fmeasure == pytest.approx(0.26666666666666666)
    assert scores["rougeL"].precision == pytest.approx(0.625)
    assert scores["rougeL"].recall == pytest.approx(0.5555555555555556)
    assert scores["rougeL"].fmeasure == pytest.approx(0.5882352941176471)


def test_rouge_counts_clipped_ngrams_and_handles_empty() -> None:
    # package: score('a a b', 'a b b b') -> rouge1 F = 0.5714, rouge2 F = 0.4, rougeL F = 0.5714
    scores = rouge.rouge_scores("a b b b", "a a b")
    assert scores["rouge1"].fmeasure == pytest.approx(0.5714285714285715)
    assert scores["rouge2"].fmeasure == pytest.approx(0.4)
    assert rouge.rouge_scores("", "text")["rougeL"].fmeasure == 0.0


def test_rouge_scorer_variants() -> None:
    target = Target("rouge", _REF)
    mean = (0.7058823529411765 + 0.26666666666666666 + 0.5882352941176471) / 3
    assert score(target, f"Final answer: {_CAND}").value == pytest.approx(mean)
    only_l = Target("rouge", _REF, meta={"metric": "rougeL"})
    assert score(only_l, _CAND).value == pytest.approx(0.5882352941176471)
    best = Target("rouge", ["unrelated words", _REF])
    assert score(best, _REF).value == 1.0
    multi = score(Target("rouge", "one two\nthree four"), "Final answer:\none two\nthree four")
    assert multi.value == 1.0 and "rouge1=1.0000" in multi.detail
    with pytest.raises(EvalError, match="unknown rouge metric"):
        score(Target("rouge", "x", meta={"metric": "rougeX"}), "x")


def test_rouge_unicode_tokenizer_keeps_vietnamese_words() -> None:
    ascii_only = Target("rouge", "doanh thu tăng", meta={"metric": "rouge1"})
    unicode_ok = Target(
        "rouge", "doanh thu tăng", meta={"metric": "rouge1", "tokenizer": "unicode"}
    )
    assert score(unicode_ok, "doanh thu tăng").value == 1.0
    assert score(ascii_only, "doanh thu tăng").value == 1.0  # same text, both sides lose "ă"
    assert score(unicode_ok, "doanh thu tang").value == pytest.approx(2 / 3)
