"""Tests for :mod:`vietquant.training.decontam`."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from vietquant.training.decontam import NgramIndex, contaminated, decontaminate, ngrams, tokens
from vietquant.training.records import TrainingDataError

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
