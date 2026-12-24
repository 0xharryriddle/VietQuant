"""The numbers a question states: lengths of time, rates and dates, and what each is for.

"Does a 20-day breakout work over 3 years after 0.15% fees?" names a window, a sample and a fee.
:class:`Numbers` tells them apart by their wording, so a window is never taken for the length of
the data, nor a fee or a seed for a window.  It works on folded text (``intents.fold``) and marks
every number it hands out; what nobody asked for is :meth:`Numbers.unused`.
"""

from __future__ import annotations

import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

__all__ = ["Day", "Length", "Numbers", "Rate"]

_BARS = {
    "d": 1, "day": 1, "session": 1, "bar": 1, "ngay": 1, "phien": 1,
    "w": 5, "week": 5, "tuan": 5, "month": 21, "thang": 21, "y": 252, "year": 252, "nam": 252,
}  # fmt: skip
_VIETNAMESE = ("ngay", "phien", "tuan", "thang", "nam")
MIN_SAMPLE = 30  # bars; anything shorter can only be a window
MAX_FORMATION = 252  # "winners over the last 6 months" is a signal, "... 5 years" a sample

_LENGTH = re.compile(
    r"(?<![\w.,/$+-])(?<!\bthang )(?<!\bquy )(\d{1,2}[.,]\d{3}|\d{1,4})[ -]?"
    r"(days?|d|sessions?|bars?|weeks?|w|months?|years?|y|ngay|phien|tuan|thang|nam)\b"
)
_NEXT_BEFORE = re.compile(
    r"\b(?:next|following|subsequent|coming|(?:predicts?|forecasts?)(?: the)?(?: next)?|"
    r"(?:du bao|du doan)(?: loi suat)?|sau)(?: the)? $"
)
_NEXT_AFTER = re.compile(
    r"^ (?:ahead|later|afterwards?|forward|toi|ke tiep|tiep theo|sau do|"
    r"after(?! (?:\w+ )?(?:costs?|fees?|commission))|"
    r"sau(?! (?:khi )?(?:tru )?(?:phi|thue)))\b"
)
_SAMPLE_BEFORE = re.compile(
    r"(?:\b(?:over|across|during|through|throughout|in|on|for|using|with|from|last|past|previous|"
    r"recent)(?: the)?(?: (?:last|past|previous|recent))?|"
    r"\b(?:sample|history|data|dataset|backtest)(?: of| for| over| covering|:)?|"
    r"\b(?:tren|trong|qua|suot|voi|mau|du lieu|lich su)(?: khoang| suot)?) $"
)
_SAMPLE_AFTER = re.compile(
    r"^[ -](?:(?:long |full )?(?:sample|history|backtest|dataset|data)|"
    r"of (?:\w+ ){0,3}(?:data|history|prices|bars)|du lieu|lich su|gan day|gan nhat|vua qua|qua)\b"
)
# a price move or a signal right before the preposition: the length is what the signal looks at
_FORMATION = re.compile(
    r"\b(?:winners?|losers?|momentum|reversal|volatility|breakouts?|returns?|average|rose|risen|"
    r"trend(?: following)?|xu huong|"
    r"gained|fell|fallen|dropped|(?:went|gone) (?:up|down)|highs?|lows?|dong luong|dao chieu|"
    r"pha vo|bien dong|tang(?: gia| manh)*|giam(?: gia| manh)*|dinh|trung binh)(?: the most)?"
    r"(?: (?:over|in|across|during|for|of|trong|qua|tren))?(?: the)?(?: (?:last|past|previous))? $"
)
_RATE = re.compile(
    r"(?<![\w.,])(\d+(?:[.,]\d+)?) ?(bps?\b|basis points?\b|diem co ban\b|%|percent\b|phan tram\b)"
)
_FEE = r"(?:phi|hoa hong|truot gia|costs?|fees?|commissions?|slippage)"
_FEE_BEFORE = re.compile(rf"\b{_FEE}(?: giao dich| mua ban| of| la| at| at least)*[ :=(]*$")
_FEE_AFTER = re.compile(
    rf"^ ?(?:(?:of |in )?(?:\w+ ){{0,2}}{_FEE}|per (?:trade|side)|moi (?:lenh|chieu|giao dich))\b"
)
_TAX_BEFORE = re.compile(r"\b(?:tax|thue)(?: ban| on sales| of| la| at)*[ :=(]*$")
_TAX_AFTER = re.compile(r"^ ?(?:of |in )?(?:\w+ )?(?:tax|thue)\b")
_SEED = re.compile(r"\bseed[ =:]*\d{1,9}\b")
_YEAR = r"(?:19|20)\d{2}"
_DAY = re.compile(
    rf"(?<![\w.,/-])(?:({_YEAR})-(\d{{2}})-(\d{{2}})|(?:(\d{{1,2}})/)?(\d{{1,2}})/({_YEAR})|"
    rf"({_YEAR})(?: ?- ?({_YEAR}))?)(?![\w%]|[.,/-]\d)"
)
_UNIT = r"(?:[ -]?(?:days?|bars?|sessions?|ngay|phien))?"
# "20/50", "50-day and 200-day", "ma50 cat ma200", "12, 26"
_PAIR = re.compile(
    rf"(?<![\d.,+-])(\d{{1,3}}){_UNIT}"
    r"(?: ?[/&,x>-] ?| (?:and|va|vs\.?|voi|with|over|above|below|"
    r"cross\w*(?: over| above| below)?|cat(?: len| xuong| qua)?)(?: the| its| tren| duoi)? | )"
    r"(?:[es]?ma ?)?(\d{1,3})(?![\d%]|[.,]\d)"
)


@dataclass
class Length:
    """A length of ``bars`` daily bars.  ``use`` is ``sample`` (how much data), ``next`` (what
    follows an event), ``past`` (the move a signal looks back on), ``window`` once a strategy took
    it, or ``""`` while its wording says nothing.  ``noun`` is false for an English modifier
    ("60-day ..."), which describes the next word and is never a sample by itself."""

    bars: int
    start: int
    end: int
    use: str = ""
    noun: bool = True


@dataclass
class Rate:
    """A rate in basis points; ``percent`` when written as one."""

    bps: float
    percent: bool
    start: int
    end: int
    used: bool = False


@dataclass
class Day:
    """A date of the question, kept as its parts: ``None`` for a part it does not state."""

    year: int
    month: int | None
    day: int | None
    start: int
    end: int
    period: bool = False  # "2015-2020"
    used: bool = False

    def last(self) -> date | None:
        """The date, or the last day of the month or year it names; ``None`` when there is no
        such date, or a period names two."""
        month = 12 if self.month is None else self.month
        if self.period or not 1 <= month <= 12:
            return None
        end = monthrange(self.year, month)[1]
        day = end if self.day is None else self.day
        return date(self.year, month, day) if 1 <= day <= end else None


def _days(text: str, taken: list[tuple[int, int]]) -> list[Day]:
    out = []
    for m in _DAY.finditer(text):
        if any(m.start() < end and m.end() > start for start, end in taken):
            continue  # "2000 days", "seed 2020"
        if m[1]:
            parts = (int(m[1]), int(m[2]), int(m[3]))
        elif m[6]:
            parts = (int(m[6]), int(m[5]), int(m[4]) if m[4] else None)
        else:
            parts = (int(m[7]), None, None)
        out.append(Day(*parts, m.start(), m.end(), period=bool(m[8])))
    return out


def _lengths(text: str) -> list[Length]:
    out = []
    for m in _LENGTH.finditer(text):
        count, unit = int(re.sub(r"[.,]", "", m[1])), m[2]
        base = unit if unit in _BARS else unit[:-1]
        before, after = text[: m.start()], text[m.end() :]
        noun = base in _VIETNAMESE or count == 1 or unit != base
        item = Length(count * _BARS[base], m.start(), m.end(), noun=noun)
        if _NEXT_BEFORE.search(before) or _NEXT_AFTER.match(after):
            item.use = "next"
        elif _SAMPLE_AFTER.match(after) or (noun and _SAMPLE_BEFORE.search(before)):
            signal = item.bars <= MAX_FORMATION and _FORMATION.search(before)
            item.use = "past" if signal else "sample"
        out.append(item)
    return out


class Numbers:
    """The lengths, rates and dates of a folded question; every method marks what it returns."""

    def __init__(self, folded: str) -> None:
        self.folded = folded
        self.lengths = _lengths(folded)
        self.rates = [
            Rate(
                float(Decimal(m[1].replace(",", ".")) * (1 if m[2][0] in "bd" else 100)),
                m[2][0] not in "bd",
                m.start(),
                m.end(),
            )
            for m in _RATE.finditer(folded)
        ]
        taken = [(x.start, x.end) for x in (*self.lengths, *self.rates)]
        taken += [m.span() for m in _SEED.finditer(folded)]
        self.days = _days(folded, taken)
        taken += [(x.start, x.end) for x in self.days]
        #: The question with its lengths, rates, dates and seed blanked out, position for position.
        self.text = _blank(folded, taken)

    def window(self, lo: int = 0, hi: int | None = None) -> int | None:
        """The window stated between two positions: a length with no other use, else the move a
        signal looks back on, else a "sample" too short to be one."""
        here = [x for x in self.lengths if x.start >= lo and x.end <= _end(hi, self.folded)]
        wanted = (
            lambda x: x.use == "",
            lambda x: x.use == "past",
            lambda x: x.use == "sample" and x.bars < MIN_SAMPLE,
        )
        for want in wanted:
            for item in here:
                if want(item):
                    item.use = "window"
                    return item.bars
        return None

    def after(self, pattern: str, lo: int = 0, hi: int | None = None) -> int | None:
        """The bare number written right after ``pattern`` ("donchian 55", "ma200")."""
        m = re.search(
            rf"(?:{pattern})(?: window| lookback| cua so| chu ky)?[ (=]*"
            r"(\d{1,3})(?![\w%]|[.,/-]\d)",
            self.text[lo : _end(hi, self.folded)],
        )
        return int(m[m.re.groups]) if m and int(m[m.re.groups]) > 1 else None

    def pair(self, lo: int = 0, hi: int | None = None) -> tuple[int, int] | None:
        """Two windows of a crossover, the shorter first."""
        end = _end(hi, self.folded)
        hidden = [(x.start, x.end) for x in self.lengths if x.use in ("sample", "next")]
        hidden += [(x.start, x.end) for x in (*self.rates, *self.days)]
        hidden += [m.span() for m in _SEED.finditer(self.folded)]
        for m in _PAIR.finditer(_blank(self.folded, hidden)[:end], lo):
            a, b = sorted((int(m[1]), int(m[2])))
            inside = [x for x in self.lengths if x.start < m.end() and x.end > m.start()]
            # "sma 20 3 nam": two numbers side by side, but the second one is a length of its own
            apart = m[0][len(m[1]) : -len(m[2])] == " " and any(
                x.start == m.start(2) for x in inside
            )
            if 0 < a < b <= 400 and not apart:
                for item in inside:
                    item.use = "window"
                return a, b
        return None

    def horizon(self, most: int) -> int | None:
        """The bars after an event, at most ``most``."""
        for use in ("next", ""):
            for item in self.lengths:
                if item.use == use and item.bars <= most:
                    item.use = "window"
                    return item.bars
        return None

    def sample(self) -> Length | None:
        """The length of the data; ask for the windows first."""
        for item in self.lengths:
            if item.use == "sample":
                return item
        for item in self.lengths:
            if item.use == "" and item.noun and item.bars >= MIN_SAMPLE:
                item.use = "sample"
                return item
        return None

    def costs(self) -> tuple[float | None, float | None]:
        """Commission and sell tax in basis points, ``None`` for one the question does not state.
        A rate in basis points is a commission unless it is called a tax; a percentage only
        beside a word for a fee or a tax."""
        fee = tax = None
        for rate in self.rates:
            before, after = self.folded[: rate.start], self.folded[rate.end :]
            is_fee = bool(_FEE_BEFORE.search(before))
            if _TAX_BEFORE.search(before) or (not is_fee and _TAX_AFTER.match(after)):
                if tax is None:
                    tax, rate.used = rate.bps, True
            elif fee is None and (not rate.percent or is_fee or _FEE_AFTER.match(after)):
                fee, rate.used = rate.bps, True
        return fee, tax

    def percent(self) -> float | None:
        """The first percentage nobody used, as a fraction."""
        for rate in self.rates:
            if rate.percent and not rate.used:
                rate.used = True
                return rate.bps / 1e4
        return None

    def date(self, *, day_first: bool) -> date | None:
        """The first date, a month or year as its last day.  ``3/4/2020`` is read only when the
        order of day and month is known (``day_first``) or cannot be mistaken."""
        for item in self.days:
            slashed = "/" in self.folded[item.start : item.end]
            if item.day and item.month and slashed and not day_first:
                if max(item.day, item.month) <= 12 and item.day != item.month:
                    continue
                if item.month > 12:
                    item.day, item.month = item.month, item.day
            found = item.last()
            if found is not None:
                item.used = True
                return found
        return None

    def unused(self) -> list[tuple[int, int]]:
        """Positions of the lengths, rates and dates no part of the plan took."""
        left = [(x.start, x.end) for x in self.lengths if x.use not in ("sample", "window")]
        return sorted(left + [(x.start, x.end) for x in (*self.rates, *self.days) if not x.used])


def _end(hi: int | None, text: str) -> int:
    return len(text) if hi is None else hi


def _blank(text: str, spans: list[tuple[int, int]]) -> str:
    for start, end in spans:
        text = text[:start] + " " * (end - start) + text[end:]
    return text
