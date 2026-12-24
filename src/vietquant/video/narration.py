"""Narration: TTS-ready text, speaking-time estimates, captions and re-timing.

The display text of a scene (``1.234,5``, ``-1,2%``, ``03/12/2026``, ``VN30``) is what viewers
read; a text-to-speech engine needs words.  :func:`spoken` converts one into the other for
Vietnamese or English:

* Vietnamese numbers follow the usual rules: ``mười`` for 10-19 and ``mươi`` after 20; ``mốt``
  after ``mươi`` (21), ``lăm`` for a final 5 after a tens digit (15, 25), ``tư`` for a final 4
  after ``mươi`` (24; 14 stays ``mười bốn``); ``linh`` between a hundred and a lone unit (105);
  ``không trăm`` for an empty hundreds place inside a longer number (2026 = "hai nghìn không
  trăm hai mươi sáu"); ``nghìn``, ``triệu``, ``tỷ`` and their compounds.  Decimals read the
  fraction digit by digit after ``phẩy``.
* A signed percent reads ``giảm ... phần trăm`` / ``tăng ...`` when it follows no direction verb
  and no word like ``là``/``mức``; otherwise ``âm``/``cộng`` are used and, after a verb that
  already says the direction (``giảm``, ``rose``), the sign is dropped.  English reads ``minus``
  and ``plus`` the same way.
* Dates read as day, month, year words; tickers (``HPG``, ``VN30``, ``VN30F2603``,
  ``VN30F1M``) are spelled letter by letter with Vietnamese letter names, a run of up to three
  digits reads as a number and a longer run (a contract month such as ``2603``) digit by digit.
  A number followed by ``x`` (``12.5x``) reads ``lần`` / ``times``.

Honest limits: this is rule-based text normalisation, not a language model.  Unusual layouts (a
number glued to words, an ambiguous ``1.234`` in the wrong language) are read by the rule that
matches the brief's language, which is how :func:`~vietquant.studio.facts.format_value` writes
them.  Speaking time is an *estimate* from fixed rates (:data:`VI_SYLLABLES_PER_SECOND`,
:data:`EN_WORDS_PER_SECOND`) and pauses; measure the real voice-over and call :func:`retime`.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any

from vietquant.video.storyboard import Scene, Storyboard, VideoError

__all__ = [
    "CAPTION_MAX_CHARS",
    "EN_WORDS_PER_SECOND",
    "READING_WORDS_PER_SECOND",
    "TAIL_SECONDS",
    "VI_SYLLABLES_PER_SECOND",
    "Cue",
    "captions",
    "estimate_seconds",
    "onscreen_reading_seconds",
    "onscreen_strings",
    "retime",
    "spoken",
    "to_srt",
    "to_vtt",
]

#: Vietnamese narration speed: syllables (written words) per second, before pauses
VI_SYLLABLES_PER_SECOND = 4.6
#: English narration speed: 150 words per minute, before pauses
EN_WORDS_PER_SECOND = 2.5
#: pause after a sentence end, and after a comma, semicolon or colon, in seconds
SENTENCE_PAUSE = 0.45
CLAUSE_PAUSE = 0.2
#: silence kept after the voice-over of a scene by :func:`retime`
TAIL_SECONDS = 0.6
#: viewers read about 4 words per second of on-screen text that the voice does not say
READING_WORDS_PER_SECOND = 4.0
_READ_FLOOR = 1.0
#: default caption line length per canvas
CAPTION_MAX_CHARS = {"landscape": 42, "portrait": 32, "square": 32, "feed": 32}
_MIN_CUE = 1.0
_MAX_CUE = 7.0

# --------------------------------------------------------------------------- numbers: Vietnamese

_VI_DIGIT = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")
_VI_SCALE = ("", "nghìn", "triệu", "tỷ", "nghìn tỷ", "triệu tỷ", "tỷ tỷ")


def _vi_group(n: int, leading: bool) -> str:
    """Words for 1..999; a non-leading group says 'không trăm' for an empty hundreds place."""
    hundreds, rest = divmod(n, 100)
    tens, unit = divmod(rest, 10)
    words: list[str] = []
    if hundreds or not leading:
        words.append(f"{_VI_DIGIT[hundreds]} trăm")
    if tens == 0:
        if unit:
            if hundreds or not leading:
                words.append("linh")
            words.append(_VI_DIGIT[unit])
    elif tens == 1:
        words.append("mười")
        if unit:
            words.append("lăm" if unit == 5 else _VI_DIGIT[unit])
    else:
        words.append(f"{_VI_DIGIT[tens]} mươi")
        if unit:
            words.append({1: "mốt", 4: "tư", 5: "lăm"}.get(unit, _VI_DIGIT[unit]))
    return " ".join(words)


def _digits(text: str, table: tuple[str, ...]) -> str:
    return " ".join(table[int(c)] for c in text)


def vi_cardinal(n: int) -> str:
    """Vietnamese words for a non-negative integer (``2026`` -> hai nghìn không trăm ...)."""
    if n < 0:
        raise ValueError("vi_cardinal takes a non-negative integer")
    if n == 0:
        return _VI_DIGIT[0]
    groups: list[int] = []
    rest = n
    while rest:
        rest, part = divmod(rest, 1000)
        groups.append(part)
    if len(groups) > len(_VI_SCALE):
        return _digits(str(n), _VI_DIGIT)
    words: list[str] = []
    leading = True
    for index in range(len(groups) - 1, -1, -1):
        part = groups[index]
        if part == 0:
            continue
        words.append(_vi_group(part, leading))
        if _VI_SCALE[index]:
            words.append(_VI_SCALE[index])
        leading = False
    return " ".join(words)


# --------------------------------------------------------------------------- numbers: English

_EN_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_EN_SCALE = ("", "thousand", "million", "billion", "trillion", "quadrillion")
_EN_ORDINAL = (
    "zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth "
    "twenty-first twenty-second twenty-third twenty-fourth twenty-fifth twenty-sixth "
    "twenty-seventh twenty-eighth twenty-ninth thirtieth thirty-first"
).split()
_EN_MONTHS = (
    "January February March April May June July August September October November December"
).split()
_EN_MONTH_ABBR = tuple(m[:3] for m in _EN_MONTHS)
_VI_MONTH = (
    "một",
    "hai",
    "ba",
    "tư",
    "năm",
    "sáu",
    "bảy",
    "tám",
    "chín",
    "mười",
    "mười một",
    "mười hai",
)


def _en_below_1000(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    words: list[str] = []
    if hundreds:
        words.append(f"{_EN_ONES[hundreds]} hundred")
    if rest:
        if rest < 20:
            words.append(_EN_ONES[rest])
        else:
            tens, unit = divmod(rest, 10)
            words.append(_EN_TENS[tens] + (f"-{_EN_ONES[unit]}" if unit else ""))
    return " ".join(words)


def en_cardinal(n: int) -> str:
    """English words for a non-negative integer, no 'and' (``1234`` -> one thousand two ...)."""
    if n < 0:
        raise ValueError("en_cardinal takes a non-negative integer")
    if n == 0:
        return "zero"
    groups: list[int] = []
    rest = n
    while rest:
        rest, part = divmod(rest, 1000)
        groups.append(part)
    if len(groups) > len(_EN_SCALE):
        return _digits(str(n), tuple(_EN_ONES[:10]))
    words: list[str] = []
    for index in range(len(groups) - 1, -1, -1):
        if groups[index]:
            words.append(_en_below_1000(groups[index]))
            if _EN_SCALE[index]:
                words.append(_EN_SCALE[index])
    return " ".join(words)


def _en_year(year: int) -> str:
    if 2000 <= year <= 2009 or not 1000 <= year <= 2999:
        return en_cardinal(year)
    high, low = divmod(year, 100)
    if low == 0:
        return f"{en_cardinal(high)} hundred"
    if low < 10:
        return f"{en_cardinal(high)} oh {_EN_ONES[low]}"
    return f"{en_cardinal(high)} {en_cardinal(low)}"


# --------------------------------------------------------------------------- tokens

_VI_LETTERS = {
    "A": "a",
    "B": "bê",
    "C": "xê",
    "D": "đê",
    "E": "e",
    "F": "ép",
    "G": "giê",
    "H": "hát",
    "I": "i",
    "J": "di",
    "K": "ca",
    "L": "eo",
    "M": "em",
    "N": "en",
    "O": "o",
    "P": "pê",
    "Q": "quy",
    "R": "e rờ",
    "S": "ét",
    "T": "tê",
    "U": "u",
    "V": "vê",
    "W": "đúp liu",
    "X": "ích",
    "Y": "i dài",
    "Z": "dét",
}
_WORDS = {
    "vi": {"VND": "đồng", "USD": "đô la Mỹ", "YTD": "từ đầu năm"},
    "en": {"VND": "dong", "USD": "U S dollars", "YTD": "year to date"},
}
_DIRECTION = {
    "vi": {"tăng", "giảm", "tăng thêm", "giảm thêm"},
    "en": {"rose", "fell", "up", "down", "gained", "lost", "rises", "falls", "climbed", "dropped"},
}
_LEVEL_WORDS = {"vi": {"là", "mức", "đạt", "ở", "còn", "chỉ"}, "en": {"is", "at", "was", "of"}}
_WINDOW = {
    "vi": {"D": "ngày", "W": "tuần", "M": "tháng", "Y": "năm"},
    "en": {"D": "day", "W": "week", "M": "month", "Y": "year"},
}
_NUM = {
    "vi": r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?",
    "en": r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?",
}
_MONTHS_RE = "|".join(_EN_MONTH_ABBR)


def _master(lang: str) -> re.Pattern[str]:
    vnd = rf"|(?P<vnd>\bVND\s+(?P<vnum>{_NUM['en']})(?P<vscale>bn|m)?\b)" if lang == "en" else ""
    return re.compile(
        r"(?P<iso>\b\d{4}-\d{2}-\d{2}\b)"
        r"|(?P<slash>\b\d{1,2}/\d{1,2}/\d{4}\b)"
        rf"|(?P<endate>\b\d{{1,2}} (?:{_MONTHS_RE}) \d{{4}}\b)"
        + vnd
        + r"|(?P<vnindex>\bVN-Index\b)"
        r"|(?P<window>\b\d+[DWMY]\b)"
        r"|(?P<quarter>\bQ[1-4]\b)"
        r"|(?P<ticker>(?<!\w)[A-Z]{2,6}(?:\d{1,4}[A-Z]{1,3})*\d{0,4}(?!\w))"
        rf"|(?P<number>(?P<sign>[+\-\u2212])?(?P<digits>{_NUM[lang]})"
        r"(?P<unit>\s?%|\s+điểm\s?%|\s+pp\b|x\b)?)"
    )


_MASTER = {lang: _master(lang) for lang in ("vi", "en")}


def _number_words(digits: str, lang: str) -> str:
    """Words for an unsigned display number in ``lang`` conventions."""
    thousands, decimal = (".", ",") if lang == "vi" else (",", ".")
    whole, _, fraction = digits.partition(decimal)
    integer = int(whole.replace(thousands, ""))
    words = vi_cardinal(integer) if lang == "vi" else en_cardinal(integer)
    if fraction:
        point = "phẩy" if lang == "vi" else "point"
        table = _VI_DIGIT if lang == "vi" else tuple(_EN_ONES[:10])
        words += f" {point} {_digits(fraction, table)}"
    return words


def _previous_word(text: str) -> str:
    found = re.search(r"([^\W\d_]+)\W*$", text)
    return found.group(1).casefold() if found else ""


def _date_words(day: int, month: int, year: int, lang: str, prev: str) -> str:
    if not (1 <= month <= 12 and 1 <= day <= 31):
        raise ValueError("not a calendar date")
    if lang == "vi":
        lead = "" if prev == "ngày" else "ngày "
        return f"{lead}{vi_cardinal(day)} tháng {_VI_MONTH[month - 1]} năm {vi_cardinal(year)}"
    return f"the {_EN_ORDINAL[day]} of {_EN_MONTHS[month - 1]} {_en_year(year)}"


def _ticker_words(token: str, lang: str) -> str:
    known = _WORDS[lang].get(token)
    if known:
        return known
    words = []
    for part in re.findall(r"[A-Z]+|\d+", token):
        if part.isdigit():
            table = _VI_DIGIT if lang == "vi" else tuple(_EN_ONES[:10])
            words.append(_number_words(part, lang) if len(part) <= 3 else _digits(part, table))
        else:
            words.append(" ".join(_VI_LETTERS[c] for c in part) if lang == "vi" else " ".join(part))
    return " ".join(words)


def spoken(text: str, lang: str) -> str:
    """Text-to-speech form of display ``text``: numbers, signs, percents, dates, units, tickers.

    ``lang`` is 'vi' or 'en'; the number format must be that language's (``1.234,5`` vi,
    ``1,234.5`` en).  Raises :class:`~vietquant.video.storyboard.VideoError` for another
    language.  Output is NFC and has single spaces; punctuation is kept for pauses.
    """
    if lang not in _MASTER:
        raise VideoError(f"spoken.lang: {lang!r} is not one of vi, en")
    text = unicodedata.normalize("NFC", text)
    out: list[str] = []
    pos = 0
    percent = "phần trăm" if lang == "vi" else "percent"
    for match in _MASTER[lang].finditer(text):
        out.append(text[pos : match.start()])
        so_far = "".join(out)
        pos = match.end()
        prev = _previous_word(so_far)
        try:
            out.append(_convert(match, lang, text, prev, percent))
        except ValueError:
            out.append(match.group())
    out.append(text[pos:])
    result = "".join(out)
    for src in "—–()":
        result = result.replace(src, ", ")
    result = result.replace("&", " và " if lang == "vi" else " and ")
    result = re.sub(r"\s+([,.;:!?])", r"\1", result)
    result = re.sub(r",(\s*,)+", ",", result)
    result = re.sub(r",\s*([.!?;:])", r"\1", result)
    result = re.sub(r"\s+", " ", result).strip()
    return result.lstrip(", ").rstrip(", ")


def _convert(match: re.Match[str], lang: str, text: str, prev: str, pct: str) -> str:
    if match.group("iso"):
        year, month, day = (int(p) for p in match.group("iso").split("-"))
        return _date_words(day, month, year, lang, prev)
    if match.group("slash"):
        day, month, year = (int(p) for p in match.group("slash").split("/"))
        return _date_words(day, month, year, lang, prev)
    if match.group("endate"):
        day_s, mon, year_s = match.group("endate").split()
        return _date_words(int(day_s), _EN_MONTH_ABBR.index(mon) + 1, int(year_s), lang, prev)
    if lang == "en" and match.group("vnd"):
        words = _number_words(match.group("vnum"), "en")
        scale = {"bn": " billion", "m": " million", None: ""}[match.group("vscale")]
        return f"{words}{scale} dong"
    if match.group("vnindex"):
        return "vê en in đếch" if lang == "vi" else "V N Index"
    if match.group("window"):
        token = match.group("window")
        count, letter = int(token[:-1]), token[-1]
        unit = _WINDOW[lang][letter]
        if lang == "en" and count != 1:
            unit += "s"
        return f"{_number_words(str(count), lang)} {unit}"
    if match.group("quarter"):
        number = int(match.group("quarter")[1])
        return f"quý {_VI_MONTH[number - 1]}" if lang == "vi" else f"quarter {_EN_ONES[number]}"
    if match.group("ticker"):
        return _ticker_words(match.group("ticker"), lang)
    # plain number
    sign = match.group("sign")
    digits = match.group("digits")
    unit = match.group("unit")
    before = text[match.start() - 1] if match.start() > 0 else ""
    words = _number_words(digits, lang)
    lead = ""
    if sign:
        if before and (before.isalnum() or before in ")%"):
            if sign in "-\u2212":
                lead = " đến " if lang == "vi" else " to "
            else:
                lead = " cộng " if lang == "vi" else " plus "
        else:
            minus = sign in "-\u2212"
            if prev in _DIRECTION[lang] and unit:
                lead = ""
            elif unit and prev not in _LEVEL_WORDS[lang]:
                if lang == "vi":
                    lead = "giảm " if minus else "tăng "
                else:
                    lead = "minus " if minus else "plus "
            elif lang == "vi":
                lead = "âm " if minus else "cộng "
            else:
                lead = "minus " if minus else "plus "
    tail = ""
    if unit:
        compact = unit.replace(" ", "")
        if compact == "%":
            tail = f" {pct}"
        elif compact == "điểm%":
            tail = " điểm phần trăm"
        elif compact == "x":
            tail = " lần" if lang == "vi" else " times"
        else:
            tail = " percentage points"
    return f"{lead}{words}{tail}"


# --------------------------------------------------------------------------- timing

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def _syllables(word: str) -> int:
    return 1 if len(word) <= 7 else math.ceil(len(word) / 5)


def estimate_seconds(text: str, lang: str) -> float:
    """Seconds to say display ``text`` aloud: spoken form at the documented rate plus pauses.

    Vietnamese: every written word is one syllable (longer loan words count ``len / 5``) at
    :data:`VI_SYLLABLES_PER_SECOND`; English: words at :data:`EN_WORDS_PER_SECOND`.  Each
    sentence end adds :data:`SENTENCE_PAUSE`, each comma, semicolon or colon :data:`CLAUSE_PAUSE`.
    """
    form = spoken(text, lang)
    words = _WORD.findall(form)
    if lang == "vi":
        seconds = sum(_syllables(w) for w in words) / VI_SYLLABLES_PER_SECOND
    else:
        seconds = len(words) / EN_WORDS_PER_SECOND
    seconds += SENTENCE_PAUSE * len(re.findall(r"[.!?…]", form))
    seconds += CLAUSE_PAUSE * len(re.findall(r"[,;:]", form))
    return round(seconds, 3)


_SKIP_KEYS = frozenset(
    {
        "x",
        "y",
        "matrix",
        "id",
        "fact",
        "direction",
        "role",
        "scale",
        "align",
        "highlight",
        "published",
        "baseline",
        "value_num",
    }
)


def _strings(value: Any, key: str = "") -> Iterator[str]:
    if isinstance(value, str):
        if key not in _SKIP_KEYS and value.strip():
            yield value
    elif isinstance(value, Mapping):
        for k, v in value.items():
            if str(k) not in _SKIP_KEYS:
                yield from _strings(v, str(k))
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _strings(v, key)


def onscreen_strings(scene: Scene) -> list[str]:
    """Display strings of a scene: its headline and every text in its data.

    Machine fields (chart coordinates, ids, fact keys, ISO dates) are skipped; the ``sources``
    scene lists source ids, which the renderer replaces by names, so it contributes none.
    """
    found = [scene.headline] if scene.headline.strip() else []
    if scene.kind != "sources":
        found.extend(_strings(scene.data))
    return found


def onscreen_reading_seconds(scene: Scene) -> float:
    """Minimum time to read the scene's on-screen text.

    A floor of 1 s plus 4 words a second for every on-screen string the narration does not
    already say word for word (a title scene counts its headline only).
    """
    spoken_text = " ".join(scene.narration.split())
    strings = [scene.headline] if scene.kind == "title" else onscreen_strings(scene)
    words = sum(
        len(text.split())
        for text in strings
        if text.strip().rstrip(".") not in spoken_text and text.strip()
    )
    return round(_READ_FLOOR + words / READING_WORDS_PER_SECOND, 3)


# --------------------------------------------------------------------------- captions


@dataclass(frozen=True)
class Cue:
    """One caption: shown from ``start`` to ``end`` seconds on the storyboard timeline."""

    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)


def _wrap(text: str, width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        trial = f"{current} {word}" if current else word
        if len(trial) <= width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _fits(text: str, width: int, max_lines: int) -> bool:
    return len(_wrap(text, width)) <= max_lines


def _pieces(narration: str, width: int, max_lines: int) -> list[str]:
    """Split ``narration`` at sentence and clause boundaries into caption-sized pieces."""
    pieces: list[str] = []
    for sentence in re.split(r"(?<=[.!?…])\s+", " ".join(narration.split())):
        if not sentence:
            continue
        current = ""
        for clause in re.split(r"(?<=[,;:])\s+", sentence):
            trial = f"{current} {clause}".strip()
            if _fits(trial, width, max_lines):
                current = trial
                continue
            if current:
                pieces.append(current)
                current = ""
            if _fits(clause, width, max_lines):
                current = clause
                continue
            for word in clause.split():  # a clause longer than one cue: pack words
                trial = f"{current} {word}".strip()
                if _fits(trial, width, max_lines) or not current:
                    current = trial
                else:
                    pieces.append(current)
                    current = word
        if current:
            pieces.append(current)
    return pieces


def _merge_short(cues: list[list[Any]], width: int, max_lines: int) -> list[list[Any]]:
    """Merge cues shorter than 1 s into a neighbour while the text still fits the lines."""
    blocked: set[int] = set()
    while True:
        short = [
            i
            for i, c in enumerate(cues)
            if c[1] - c[0] < _MIN_CUE and id(c) not in blocked and len(cues) > 1
        ]
        if not short:
            return cues
        i = min(short, key=lambda k: (cues[k][1] - cues[k][0], k))
        options = []
        if i > 0:
            options.append(i - 1)
        if i < len(cues) - 1:
            options.append(i + 1)
        options.sort(key=lambda k: (cues[k][1] - cues[k][0], k))
        for j in options:
            first, second = (j, i) if j < i else (i, j)
            joined = f"{cues[first][2]} {cues[second][2]}"
            if _fits(joined, width, max_lines):
                cues[first] = [cues[first][0], cues[second][1], joined]
                del cues[second]
                break
        else:
            blocked.add(id(cues[i]))


def captions(
    storyboard: Storyboard, *, max_chars: int | None = None, max_lines: int = 2
) -> list[Cue]:
    """Caption cues for every scene's narration, in reading order, never overlapping.

    Text splits at sentence ends, then at commas, then at words so each cue wraps to at most
    ``max_lines`` lines of ``max_chars`` (default 42 landscape, 32 otherwise).  Cues share the
    scene's window in proportion to their spoken length (the voice is assumed to start with the
    scene and to fill its estimated length, or the whole scene when that is shorter); a cue
    under 1 s merges into a neighbour when the text still fits, and no cue lasts over 7 s.  No
    text is dropped: a cue that must be read faster than the caption-speed target is reported
    by :func:`vietquant.video.checks.check_text`.
    """
    width = max_chars if max_chars is not None else CAPTION_MAX_CHARS[storyboard.format]
    if width < 8 or max_lines < 1:
        raise VideoError("captions: max_chars must be at least 8 and max_lines at least 1")
    cues: list[Cue] = []
    clock = 0.0
    for scene in storyboard.scenes:
        start, end = clock, clock + scene.duration
        clock = end
        pieces = _pieces(scene.narration, width, max_lines)
        if not pieces:
            continue
        weights = [max(estimate_seconds(p, storyboard.lang), 0.05) for p in pieces]
        span = scene.duration
        total = sum(weights)
        items: list[list[Any]] = []
        cursor = start
        for piece, weight in zip(pieces, weights, strict=True):
            length = span * weight / total
            items.append([cursor, cursor + length, piece])
            cursor += length
        for first, second, text in _merge_short(items, width, max_lines):
            stop = min(second, first + _MAX_CUE)
            cues.append(Cue(round(first, 3), round(stop, 3), "\n".join(_wrap(text, width))))
    for index in range(1, len(cues)):  # rounding can overlap by a millisecond
        if cues[index].start < cues[index - 1].end:
            cues[index - 1] = replace(cues[index - 1], end=cues[index].start)
    return cues


def _stamp(seconds: float, comma: bool) -> str:
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{',' if comma else '.'}{millis:03d}"


def to_srt(cues: list[Cue]) -> str:
    """SubRip text: numbered cues, ``HH:MM:SS,mmm --> HH:MM:SS,mmm``, blank-line separated."""
    blocks = [
        f"{i}\n{_stamp(c.start, True)} --> {_stamp(c.end, True)}\n{c.text}\n"
        for i, c in enumerate(cues, 1)
    ]
    return "\n".join(blocks)


def to_vtt(cues: list[Cue]) -> str:
    """WebVTT text: ``WEBVTT`` header, cues with ``HH:MM:SS.mmm`` times."""
    blocks = [f"{_stamp(c.start, False)} --> {_stamp(c.end, False)}\n{c.text}\n" for c in cues]
    return "WEBVTT\n\n" + "\n".join(blocks)


# --------------------------------------------------------------------------- retime


def retime(storyboard: Storyboard, durations: Mapping[str, float]) -> Storyboard:
    """Set scene durations from measured voice-over seconds (scene id -> seconds).

    A listed scene lasts ``max(voice + 0.6 s, minimum reading time of its on-screen text)``,
    rounded up to 0.1 s; scenes not listed keep their duration.  An unknown scene id, a
    non-finite or non-positive time, or a result over 600 s raises
    :class:`~vietquant.video.storyboard.VideoError`.
    """
    known = {scene.id for scene in storyboard.scenes}
    unknown = sorted(set(durations) - known)
    if unknown:
        raise VideoError(f"retime: unknown scene id(s) {', '.join(unknown)}")
    scenes: list[Scene] = []
    for scene in storyboard.scenes:
        if scene.id not in durations:
            scenes.append(scene)
            continue
        voice = durations[scene.id]
        if isinstance(voice, bool) or not isinstance(voice, int | float):
            raise VideoError(f"retime.{scene.id}: expected seconds, got {voice!r}")
        if not math.isfinite(voice) or voice <= 0:
            raise VideoError(f"retime.{scene.id}: seconds must be finite and positive")
        wanted = max(voice + TAIL_SECONDS, onscreen_reading_seconds(scene))
        seconds = math.ceil(wanted * 10 - 1e-9) / 10
        if seconds > 600:
            raise VideoError(f"retime.{scene.id}: {seconds} s is longer than a scene may last")
        scenes.append(replace(scene, duration=seconds))
    meta = {**storyboard.meta, "retimed": True}
    return replace(storyboard, scenes=tuple(scenes), meta=meta)
