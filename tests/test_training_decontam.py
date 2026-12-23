"""Tests for :mod:`vietquant.training.decontam` and the task identity it matches on."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from vietquant.training import identity, tasks
from vietquant.training.decontam import (
    NgramIndex,
    contaminated,
    decontaminate,
    drop_problems,
    ngrams,
    problem_overlap,
    tokens,
)
from vietquant.training.records import Example, TrainingDataError

REF = (
    "Cho danh mục gồm ba cổ phiếu với lợi suất kỳ vọng lần lượt là 8 phần trăm 10 phần trăm "
    "và 12 phần trăm hãy tính độ biến động của danh mục theo phương pháp trung bình phương sai"
)


@dataclass
class Item:
    id: str
    text: str


def test_tokens_are_nfc_casefolded_words() -> None:
    decomposed = "Co\u0302ng Ty, CP-VN30!"
    assert tokens(decomposed) == ["công", "ty", "cp", "vn30"]


def test_ngrams_windows_and_short_text() -> None:
    assert ngrams("a b c d", 2) == ["a b", "b c", "c d"]
    assert ngrams("a b", 5) == ["a b"]  # shorter than n: one gram of all tokens
    assert ngrams("  ", 3) == []
    with pytest.raises(TrainingDataError, match="n must"):
        ngrams("a b c", 0)


def test_overlap_fraction_counts_distinct_shared_grams() -> None:
    index = NgramIndex(["one two three four five six"], n=3)
    assert len(index) == 4
    flagged, fraction = contaminated("one two three four zzz yyy", index, n=3)
    assert flagged and fraction == pytest.approx(2 / 4)
    assert contaminated("totally different words here", index, n=3) == (False, 0.0)


def test_threshold_is_strict_and_validated() -> None:
    index = NgramIndex(["one two three four five six"], n=3)
    text = "one two three four zzz yyy"  # overlap 0.5
    assert contaminated(text, index, n=3, threshold=0.5)[0] is False
    assert contaminated(text, index, n=3, threshold=0.49)[0] is True
    with pytest.raises(TrainingDataError, match="threshold"):
        contaminated(text, index, n=3, threshold=1.0)


def test_n_must_match_index() -> None:
    index = NgramIndex([REF], n=5)
    with pytest.raises(TrainingDataError, match="does not match"):
        contaminated(REF, index, n=13)


def test_decontaminate_with_texts_and_prebuilt_index_agree() -> None:
    train = [
        Item(
            "a", "Giá trị hôm nay " + REF.upper() + " và thêm vài từ khác"
        ),  # case and accents kept
        Item("b", "Một bài toán hoàn toàn khác về tỷ số Sharpe của một chiến lược giao dịch cặp"),
        Item("c", REF.split(" và ")[0]),  # first half: 13+ words shared
    ]
    by_texts = decontaminate(train, [REF], text_of=lambda r: r.text, n=13)
    by_index = decontaminate(train, NgramIndex([REF], n=13), text_of=lambda r: r.text, n=13)
    assert by_texts == by_index
    kept, dropped = by_texts
    assert [r.id for r in kept] == ["b"]
    assert dropped == ["a", "c"]


def test_short_overlap_below_n_is_not_flagged() -> None:
    kept, dropped = decontaminate(
        [Item("x", "độ biến động của danh mục")], [REF], text_of=lambda r: r.text
    )
    assert dropped == [] and len(kept) == 1


def test_short_reference_matches_only_whole_short_text() -> None:
    ref = "Tính VaR 95% của danh mục"
    kept, dropped = decontaminate(
        [Item("same", "tính var 95% của danh mục"), Item("longer", ref + " trong một tháng")],
        [ref],
        text_of=lambda r: r.text,
        n=13,
    )
    assert dropped == ["same"] and [r.id for r in kept] == ["longer"]


def test_mapping_records_are_supported() -> None:
    kept, dropped = decontaminate(
        [{"id": "m1", "t": REF}, {"id": "m2", "t": "khác hẳn"}], [REF], text_of=lambda r: r["t"]
    )
    assert dropped == ["m1"] and kept == [{"id": "m2", "t": "khác hẳn"}]


# ---------------------------------------------------------------------- structural identity


def raw_key(example: Example) -> tuple[str, str]:
    """The problem an example poses, keyed as Reviewer 09 keyed it (generator and the drawn
    inputs), independently of :mod:`vietquant.training.identity`."""
    return example.task, json.dumps(example.meta["inputs"], sort_keys=True, default=str)


def find(generator: str, lang: str, accept) -> Example:
    """The first problem of ``generator`` on seeds 1.. that ``accept`` takes."""
    for seed in range(1, 2000):
        example = tasks.generate(generator, seed=seed, lang=lang)
        if accept(example):
            return example
    raise AssertionError(f"no {generator} problem found")


def test_structured_decontam_drops_only_the_same_problem() -> None:
    # min_backtest_length draws from 20 inputs, so another seed poses the same problem
    reference = tasks.generate("min_backtest_length", seed=0, lang="en")
    twin = find("min_backtest_length", "vi", lambda e: raw_key(e) == raw_key(reference))
    variant = reference.meta["variant"]
    other = find(
        "min_backtest_length",
        "en",
        lambda e: raw_key(e) != raw_key(reference) and e.meta["variant"] == variant,
    )
    kept, dropped = drop_problems([twin, other], identity.keys_of([reference]))
    assert dropped == [twin.id] and kept == [other]  # other wording and language, same problem
    # an n-gram index flags the template the other problem shares; the structure does not
    _, by_text = decontaminate([other], [reference.prompt], text_of=lambda e: e.prompt, n=5)
    assert by_text == [other.id]


def test_input_digest_ignores_wording_language_and_last_bit_float_drift() -> None:
    # Python 3.11 and 3.12 sum the same returns to these two values (R09-14)
    a = identity.input_digest("same_bar", {"sharpe": -0.4914847008843437, "n": 3})
    assert a == identity.input_digest("same_bar", {"n": 3, "sharpe": -0.4914847008843425})
    assert a != identity.input_digest("same_bar", {"n": 3, "sharpe": -0.49148470088})
    assert a != identity.input_digest("other_generator", {"n": 3, "sharpe": -0.4914847008843437})
    vi = tasks.generate("garch_half_life", seed=5, lang="vi")
    en = tasks.generate("garch_half_life", seed=5, lang="en")
    assert vi.prompt != en.prompt and vi.meta["input_digest"] == en.meta["input_digest"]


def test_training_generation_never_draws_a_heldout_problem() -> None:
    examples = tasks.generate_many(None, n=600, seed=7)
    assert len(examples) == 1200  # a held-out draw is replaced, not dropped
    assert not any(identity.is_heldout(e.meta["input_digest"]) for e in examples)
    # on a tiny input space the two sides split the problems between them
    held = tasks.generate_heldout("min_backtest_length", count=20, base_seed=0, langs=("en",))
    train = tasks.generate_many(["min_backtest_length"], n=400, seed=3, langs=("en",))
    held_keys, train_keys = {raw_key(e) for e in held}, {raw_key(e) for e in train}
    assert held_keys and train_keys and not held_keys & train_keys
    assert len(held_keys | train_keys) == 20  # trials 5 choices x target 4 choices


def test_problem_overlap_reports_exact_and_family_overlap_separately() -> None:
    mbl = tasks.generate("min_backtest_length", seed=0, lang="en")
    train = identity.keys_of([mbl, tasks.generate("simple_return", seed=1, lang="en")])
    twin = find("min_backtest_length", "vi", lambda e: raw_key(e) == raw_key(mbl))
    same_family = find("min_backtest_length", "en", lambda e: raw_key(e) != raw_key(mbl))
    unrelated = tasks.generate("garch_half_life", seed=2, lang="en")
    curated = {"id": "m1", "meta": {"bank_families": ["simple_return"]}}
    unkeyed = {"id": "m2", "meta": {"topic": "costs"}}
    report = problem_overlap(train, [twin, same_family, unrelated, curated, unkeyed])
    assert report["items"] == 5 and report["keyed"] == 3
    assert report["exact"] == 1 and report["exact_items"] == [twin.id]
    assert report["family"] == 3
    assert report["by_family"] == {
        "min_backtest_length": {"items": 2, "exact": 1},
        "simple_return": {"items": 1, "exact": 0},
    }
    assert (report["train_problems"], report["train_families"]) == (2, 2)


def test_rows_without_a_bank_identity_are_kept() -> None:
    rows = [{"id": "r1", "meta": {"task": "x"}}, {"id": "r2"}]
    reference = identity.keys_of([tasks.generate("simple_return", seed=1, lang="en")])
    assert drop_problems(rows, reference) == (rows, [])
