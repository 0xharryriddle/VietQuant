"""Narration: spoken forms, timing estimates, captions, SRT/VTT, retime."""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from vietquant.video.brief import example_brief, parse_brief
from vietquant.video.narration import (
    Cue,
    captions,
    estimate_seconds,
    retime,
    spoken,
    to_srt,
    to_vtt,
)
from vietquant.video.plan import plan
from vietquant.video.storyboard import Scene, Storyboard, VideoError

VI = [
    ("0", "không"),
    ("5", "năm"),
    ("10", "mười"),
    ("14", "mười bốn"),
    ("15", "mười lăm"),
    ("20", "hai mươi"),
    ("21", "hai mươi mốt"),
    ("24", "hai mươi tư"),
    ("25", "hai mươi lăm"),
    ("101", "một trăm linh một"),
    ("105", "một trăm linh năm"),
    ("110", "một trăm mười"),
    ("1.000", "một nghìn"),
    ("1.005", "một nghìn không trăm linh năm"),
    ("1.010", "một nghìn không trăm mười"),
    ("1.000.000", "một triệu"),
    ("2.000.001", "hai triệu không trăm linh một"),
    ("1.234,5", "một nghìn hai trăm ba mươi tư phẩy năm"),
    ("0,05", "không phẩy không năm"),
    ("12,5 tỷ đồng", "mười hai phẩy năm tỷ đồng"),
    ("-1,2%", "giảm một phẩy hai phần trăm"),
    ("+1,2%", "tăng một phẩy hai phần trăm"),
    ("giảm 1,2%", "giảm một phẩy hai phần trăm"),
    ("giảm -1,2%", "giảm một phẩy hai phần trăm"),
    ("ở mức -0,5%", "ở mức âm không phẩy năm phần trăm"),
    ("-5", "âm năm"),
    ("10-20%", "mười đến hai mươi phần trăm"),
    ("2,10 điểm %", "hai phẩy một không điểm phần trăm"),
    ("03/12/2026", "ngày ba tháng mười hai năm hai nghìn không trăm hai mươi sáu"),
    ("ngày 04/04/2026", "ngày bốn tháng tư năm hai nghìn không trăm hai mươi sáu"),
    ("VN30 và HPG", "vê en ba mươi và hát pê giê"),
    ("VN30F2603 giảm", "vê en ba mươi ép hai sáu không ba giảm"),
    ("VN30F1M", "vê en ba mươi ép một em"),
    ("gấp 12,5x", "gấp mười hai phẩy năm lần"),
    ("VN-Index tăng 3,24%", "vê en in đếch tăng ba phẩy hai bốn phần trăm"),
    ("Giá (15,43%).", "Giá, mười lăm phẩy bốn ba phần trăm."),
]
EN = [
    ("0", "zero"),
    ("5", "five"),
    ("15", "fifteen"),
    ("21", "twenty-one"),
    ("101", "one hundred one"),
    ("1,000,000", "one million"),
    ("1,234.5", "one thousand two hundred thirty-four point five"),
    ("0.05", "zero point zero five"),
    ("-1.2%", "minus one point two percent"),
    ("+1.2%", "plus one point two percent"),
    ("fell -1.2%", "fell one point two percent"),
    ("10-20%", "ten to twenty percent"),
    ("VND 12.5bn", "twelve point five billion dong"),
    ("2.10 pp", "two point one zero percentage points"),
    ("3 Dec 2026", "the third of December twenty twenty-six"),
    ("2026-12-03", "the third of December twenty twenty-six"),
    ("VN30 and HPG", "V N thirty and H P G"),
    ("VN30F2603 fell", "V N thirty F two six zero three fell"),  # contract March 2026
    ("VN30F1M rose", "V N thirty F one M rose"),
    ("12.5x the average", "twelve point five times the average"),
]


@pytest.mark.parametrize(("text", "words"), VI)
def test_spoken_vi(text: str, words: str) -> None:
    assert spoken(text, "vi") == words


@pytest.mark.parametrize(("text", "words"), EN)
def test_spoken_en(text: str, words: str) -> None:
    assert spoken(text, "en") == words


def test_spoken_leaves_no_digits_for_fact_formatted_text() -> None:
    for lang in ("vi", "en"):
        sb = plan(parse_brief(example_brief(lang)))
        for scene in sb.scenes:
            assert not re.search(r"\d", spoken(scene.narration, lang)), scene.id


def test_spoken_rejects_unknown_language() -> None:
    with pytest.raises(VideoError):
        spoken("1", "fr")


def test_estimate_seconds_rates_and_pauses() -> None:
    assert estimate_seconds("một hai ba bốn năm sáu", "vi") == pytest.approx(6 / 4.6, abs=0.01)
    base = estimate_seconds("one two three four five", "en")
    assert base == pytest.approx(5 / 2.5, abs=0.01)
    assert estimate_seconds("one two three four five.", "en") == pytest.approx(base + 0.45)
    assert estimate_seconds("one, two three four five", "en") == pytest.approx(base + 0.2)
    # numbers cost their spoken length
    assert estimate_seconds("1.234,5", "vi") > estimate_seconds("5", "vi") * 4


def _board(narrations: list[tuple[str, float]], lang: str = "vi", fmt: str = "portrait"):
    scenes = tuple(
        Scene(id=f"s{i}", kind="callout", duration=d, narration=n, data={"text": "x"})
        for i, (n, d) in enumerate(narrations)
    )
    return Storyboard(
        title="t",
        lang=lang,
        format=fmt,
        platform="generic",
        theme="dark",
        as_of=__import__("datetime").date(2026, 12, 3),
        scenes=scenes,
    )


def test_captions_cover_narration_in_order_without_overlap() -> None:
    for lang in ("vi", "en"):
        for fmt in ("portrait", "landscape"):
            d = example_brief(lang)
            d["platform"] = "generic"
            d["format"] = fmt
            sb = plan(parse_brief(d), template="explainer")
            cues = captions(sb)
            joined = " ".join(c.text.replace("\n", " ") for c in cues)
            expected = " ".join(s.narration for s in sb.scenes if s.narration)
            assert " ".join(joined.split()) == " ".join(expected.split())
            width = 42 if fmt == "landscape" else 32
            for c in cues:
                assert len(c.text.splitlines()) <= 2
                assert all(len(line) <= width for line in c.text.splitlines())
                assert c.end - c.start <= 7.0 + 1e-9
            assert all(a.end <= b.start + 1e-9 for a, b in zip(cues, cues[1:], strict=False))
            assert cues[-1].end <= sb.duration + 1e-6


def test_caption_timing_is_proportional_and_stays_inside_scene() -> None:
    sb = _board([("Ngắn. Câu thứ hai dài hơn nhiều so với câu đầu tiên nhé.", 10.0), ("Hết.", 3.0)])
    cues = captions(sb, max_chars=20, max_lines=1)
    first_scene = [c for c in cues if c.start < 10.0]
    assert first_scene[0].start == 0.0
    assert all(c.end <= 10.0 + 1e-6 for c in first_scene)
    assert cues[-1].start >= 10.0 and cues[-1].text == "Hết."
    short = estimate_seconds("Ngắn.", "vi")
    assert first_scene[0].end - first_scene[0].start < sum(
        c.end - c.start for c in first_scene[1:]
    ), short


def test_caption_min_duration_merges_tiny_cues() -> None:
    sb = _board([("Một. Hai. Ba. Bốn. Năm. Sáu.", 4.0)])
    cues = captions(sb, max_chars=40)
    assert len(cues) < 6
    assert all(c.end - c.start >= 1.0 - 1e-9 for c in cues)


def test_caption_max_cue_seven_seconds() -> None:
    sb = _board([("Một câu rất dài. " * 3, 60.0)])
    assert all(c.end - c.start <= 7.0 + 1e-9 for c in captions(sb))


def test_srt_and_vtt_formats() -> None:
    cues = [Cue(0.0, 1.5, "Hello"), Cue(3661.0415, 3662.5, "Two\nlines")]
    srt = to_srt(cues)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,500\nHello\n\n2\n")
    assert "01:01:01,042 --> 01:01:02,500\nTwo\nlines\n" in srt
    vtt = to_vtt(cues)
    assert vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500\nHello\n")
    assert "," not in vtt.split("\n")[2]
    blocks = srt.strip().split("\n\n")
    assert [b.splitlines()[0] for b in blocks] == ["1", "2"]
    assert re.fullmatch(r"\d\d:\d\d:\d\d,\d{3} --> \d\d:\d\d:\d\d,\d{3}", blocks[0].splitlines()[1])


def test_retime_uses_voice_plus_tail_or_reading_floor() -> None:
    sb = plan(parse_brief(example_brief("en")))
    scene = sb.scenes[1]
    out = retime(sb, {scene.id: 10.0})
    assert out.scenes[1].duration == pytest.approx(10.6)
    assert out.scenes[0].duration == sb.scenes[0].duration
    tiny = retime(sb, {scene.id: 0.5})
    assert tiny.scenes[1].duration > 1.1  # on-screen reading time wins over voice + tail
    assert tiny.meta["retimed"] is True and "retimed" not in sb.meta


@pytest.mark.parametrize("bad", [{"nope": 3.0}, {"hook": float("nan")}, {"hook": -1.0}])
def test_retime_rejects_bad_input(bad: dict) -> None:
    sb = plan(parse_brief(example_brief("en")))
    with pytest.raises(VideoError):
        retime(sb, bad)


def test_retime_changes_scene_only() -> None:
    sb = plan(parse_brief(example_brief("vi")))
    out = retime(sb, {sb.scenes[2].id: 12.0})
    assert replace(out.scenes[2], duration=sb.scenes[2].duration) == sb.scenes[2]
