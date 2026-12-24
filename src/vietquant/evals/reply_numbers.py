"""The number that a free-text reply concludes with.

Benchmark prompts ask for a ``Final answer:`` line; this module reads the numeric replies without
one, in English, Vietnamese or Chinese.  The number is the one after ``the answer is``, else the
one that the reply opens with (``5.2%`` on a line of its own), else the one that the last sentence
with a number states: ``1224 - 1220 = 4``, ``the ratio is approximately 1.81``, ``revenue
decreased by 5%``.  Notes and courtesies at the end are left out.  The more text follows, the
clearer the sentence must be: the last one may give its number in passing, one before it must
state it, and one far from the end must also draw a conclusion (``therefore``).

``None`` stands for a reply that is not understood: the sentence has several numbers and no word
that picks one, the reply stops before its result, or it ends by saying that the number cannot be
worked out or by asking for more data.  Such a reply scores 0, like a wrong one, and is counted as
unread; a number of the working read as the answer would score a wrong reply as right.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from typing import NamedTuple

from vietquant.evals.answers import _BLANKS, _PLAIN
from vietquant.training.verify import plain_text

__all__ = ["Number", "read_number", "read_numbers"]

_I = re.IGNORECASE

# ---------------------------------------------------------------------- the text around a number

#: ``5 * 3``, unlike the stars around ``**5**``.
_TIMES = re.compile(r"(?<=[\w)%*]) \*+ (?=[\w(\\$*])|(?<=\d)\*(?=\d)")
#: An amount that looks like a year without its currency sign: ``$2019``.
_LIKE_A_YEAR = re.compile(r"(?<=[$€£¥₫])(\s?[-–+]?[12])(?=[09]\d\d(?![\d,.]*\d))")
#: The letters of a currency right before an amount: ``US$12.5``, ``HK$ 3``, ``VND12,500``.
_CURRENCY = re.compile(
    r"\b(?:[A-Z]{1,3}(?=\$\s?[-–+]?\d)|(?:USD|VND|EUR|GBP|CNY|RMB|JPY|HKD|SGD|Rs\.)(?=[-–+]?\d))"
)
_MARKUP = re.compile(r"[*`$#€£¥₫]+|__")
_EXPONENT = re.compile(r"\^\s*\{[^{}]*\}")
_SUBSCRIPT = re.compile(r"_\{[^{}]*\}")
#: Thousands set apart by spaces, with a point or a comma before the decimals: ``1 234 567,8``.
_GROUPS = re.compile(r"(?<![\w.,])(\d{1,3}(?: \d{3})+)(?:[.,](\d+))?(?![.,]?\d)")
#: A loss as accountants write it: ``net income was (45) million``, ``(3.5)%`` alone in a line.
_IN_BRACKETS = re.compile(
    r"(?:(\b(?:is|are|was|were|of)\s+|=\s*)(?=\(\s?\d[\d,.]*\d)"
    r"|^ ?(?=\([^()\n]*\)[ %]*(?:[mbtr]+illion|thousand|[mb]n)?[ .]*$))"
    r"\(\s?(?!(?:19|20)\d\d\s?\))(\d[\d,.]*)\s?(%?)\s?\)(?!\s*[+*/×÷=^(-])",
    _I | re.MULTILINE,
)
#: A minus sign apart from its number: ``= - 20``, or ``- 20`` as the whole reply; in more lines
#: it is an item of a list.  An en dash after ``is`` may be a pause.
_APART = re.compile(r"(?:(\A ?(?=.*\s*\Z)|[=≈:] ?)[-–]|(\b(?:is|are|was|were|be) )-) (?=\d)", _I)
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|(?-i:May)|june?|july?|aug(?:ust)?"
    r"|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?"
)
#: Numbers in a date (a year alone aside) or a name: ``March 31``, ``2018-19``, ``S&P 500``.
_DATE_OR_NAME = re.compile(
    rf"\b{_MONTH}\s+\d{{1,2}}(?!\d|[.,]\d|\s?%)|(?<![\d.,])\d{{1,2}}\s+(?={_MONTH})"
    r"|\b(?:19|20)\d\d([-/])\d\d(?:\1\d\d)?\b(?!\s?%)|\b\d{1,2}([-/])\d{1,2}\2(?:19|20)\d\d\b"
    r"|\b(?:ngày|tháng|quý)\s+\d{1,2}(?:/\d{1,2})?\b"
    r"|\b(?:(?:S&P|FASB|SFAS|FIN|IFRS|IAS|ASC|ASU|TK|section)(?:\s+No\.)?\s+\d{1,4}(?:-\d\d)?"
    r"|(?:type|level|tier|step|note|table|bước)\s+\d{1,2}"
    r"|(?:asset|bond|stock|company|firm|project|customer|investment|scenario|case)\s+\d)\b"
    r"(?!\s?%|[.,]\d|\s+(?:[mbtr]+illion|thousand|dollars|shares|units|years|points)\b)",
    _I,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_LIST_MARKER = re.compile(r"^[^\w\n]*(?:1?\d|[a-z])[.)] (?=\S)", _I | re.MULTILINE)

#: A number that is a value of its own, not part of ``Q3``, ``10-K``, ``3rd``, ``COVID-19``,
#: ``x_1``, ``3月`` or ``Step 3: divide``.  Chinese writes no space before it: ``下降了5%``.
_VALUE = re.compile(
    r"(?<![.,^第])(?<![^\W\u3400-\u9fff])(?<![^\W\d_\u3400-\u9fff]-)"
    r"[-–+]?\d(?:[\d.,]*\d)?(?:e[-+]?\d+)?"
    r"(?!\d|[.,]\d|(?:st|nd|rd|th)\b|[A-Za-z]+\d|-[A-Za-z]|:\s|[月日])",
    _I,
)
#: Several numbers without a space, not one with thousands separators: ``1,2,3``.
_SEVERAL = re.compile(r"\d{1,2}(?:,\d{1,2}){2,}")
_DIGITS = re.compile(r"\d+")
#: Vietnamese thousands: ``1.234.567,5``.
_DOTTED = re.compile(r"[-+]?\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?")
_YEAR = re.compile(r"(?:19|20)\d\d")
#: ... unless it counts something: ``2000 million``.
_COUNTS = re.compile(
    r"\s?(?:%|(?:[mbtr]+illion|thousand|dollars|USD|VND|units|đồng|triệu|tỷ)\b|[元万亿])", _I
)
#: What makes a number a label of a period: ``at the end of year 10``.
_PERIOD = re.compile(r"\b(?:year|quarter|month|week|day|period|năm|tháng)\s+$", _I)
_WORDS = re.compile(r"[^\W\d_]+")
#: The words of an answer that is nothing but numbers: ``$9 million and $13 million``.
_UNITS = frozenset(
    "and million billion thousand hundred mn m bn b k percent usd us dollars years year months"
    " month days day times x".split()
)

# ---------------------------------------------------------------------- vocabulary

_ABOUT = r"approximately|about|around|roughly|nearly|only|just|khoảng|xấp\s+xỉ"
#: Before a number; elsewhere ``1 234`` may be two: ``in year 1 234 units were sold``.
_DUE = re.compile(
    r"(?:^|[\n:=≈是为]|\b(?:is|are|was|were|be|equals?|worth|now|by|to|of|from|at|negative|minus"
    rf"|USD|VND|là|bằng|âm|{_ABOUT}))\s*\(?\s?(?:[-–+]\s?)?$",
    _I,
)
#: The unit between a number and what is said next about it.
_UNIT = (
    r"(?:\s?(?:x|[mb]n?|k)\b)?[\s%]*"
    r"(?:(?:percentage|basis|points?|[mbtr]+illion|thousand|dollars|USD|VND|triệu|tỷ)\s+)*"
)
#: A number that is no year.
_NEXT = r"[-–+]?(?!(?:19|20)\d\d(?![.,]?\d|\s?%))\d"
_ANSWER_CUE = re.compile(
    r"(?:\banswer(?:\s+to\s+(?:\w+\s+){1,3}question)?|đáp\s+(?:án|số)|答案)\s*"
    r"(?:\b(?:is|was|would\s+be|là)\b|[:是为])"
    r"(?!\s*(?:(?:not|không|found|obtained|calculated|computed|derived|given|based|shown)\b|不))",
    _I,
)
#: The next question of a model that does not stop after its answer, and the answer to it.
_NEXT_QUESTION = re.compile(
    r"\n ?(?:question|câu hỏi|问题) ?\d* ?:[^\n]*\n+ ?(?:answer|trả lời|đáp án|答案)\b", _I
)
#: What follows an answer given first: ``It is 5%. Here's how to calculate it: ...``.
_WORKING = re.compile(
    r"\bhere(?:'s|\s+is)\s+(?:why|how\s+(?:(?:to|we|i|you)\s+)?(?:\w+\s+){1,2}(?:it|that|this))\b",
    _I,
)
#: Words that draw a conclusion; the number of a sentence far from the end needs one.
_CONCLUDES = re.compile(
    r"\b(?:therefore|thus|hence|consequently|conclusion|so(?=,|\s+the\b)|vậy|do\s+đó)\b|因此|所以",
    _I,
)
#: A heading of what follows the result: ``Important Notes:``, ``Key Points``, ``Explanation:``.
_NOTES = re.compile(
    r"\n[^\w\n]{0,9}(?:\d+\.\s*)?(?:(?:important|additional|further|other|key|final|a)\s+){0,2}"
    r"(?:notes?|considerations?|points?|takeaways?|information|thoughts?|remarks?|disclaimer"
    r"|caveats?|assumptions?|limitations?|explanation|interpretation|lưu\s+ý|ghi\s+chú"
    r"|giải\s+thích|注意|说明|解释)[^\w\n:]*(?:\n|:)",
    _I,
)
_COURTESY = re.compile(
    r"\W*(?:(?:please\s+)?(?:let\s+me\s+know|feel\s+free)|(?:i\s+)?hope\s+(?:this|that|it)"
    r"|if\s+you(?:\s+(?:have|need|want|would)|'d)|would\s+you\s+like|do\s+you\s+(?:have|need|want)"
    r"|hy\s+vọng|nếu\s+bạn\s+(?:có|cần|muốn))\b|\W*(?:希望|如果[你您])",
    _I,
)
#: A sentence that takes back what the reply said before it.
_CORRECTS = re.compile(
    r"\W*(?:(?:wait|correction|actually|sorry|hmm+|on\s+second\s+thought|xin\s+lỗi|đính\s+chính)"
    r"\b|更正|等等)",
    _I,
)
_EQUALS = re.compile(r"[=≈]")
#: What stands right before the number that a sentence is about: ``the 10-year rate is about``.
_IS_NUMBER = re.compile(
    r"(?:\b(?:is|are|was|were|be|equals?|worth|là|bằng)\b|[是为=≈])\s*"
    rf"(?:(?:equal\s+to|worth|now|a|negative|minus|âm|{_ABOUT})\s+|约|大约|负)*$",
    _I,
)
#: ... of the number before it: ``45 million, which is 12% of sales``.
_WHICH = re.compile(r"\bwhich\s+(?:is|was|are|were)\s[^,;]*$", _I)
_SHARE_OF = re.compile(r"\s?%\s+of\b", _I)
#: Words for a move down and up.
_FALLING = (
    r"\b(?:decreas(?:e[sd]?|ing)|declin(?:e[sd]?|ing)|drop(?:s|ped)?|f[ae]ll(?:s|en)?"
    r"|reduc(?:e[sd]?|tion)|shr[aiu]nk|slipped|contracted|plunged|loss|lost|down|lower|giảm|lỗ)\b"
    r"|下降|减少|降低|亏损"
)
_RISING = (
    r"\b(?:increas\w*|rise[ns]?|rose|grew|grow\w*|gain\w*|up|higher|tăng|lãi)\b|上升|增加|增长"
)
#: ... or, when the sentence has no such number, before a rounded one, the size of a change or an
#: outcome: ``you can withdraw about $800 after 30 years``, ``it rose from 5 to 7, an increase of
#: 2``, ``dividing by 400 gives 0.3``, ``it fell 5% to 95``.
_GIVES_NUMBER = re.compile(
    r"(?:\b(?:approximately|about|around|roughly|khoảng|xấp\s+xỉ|an?\s+(?:\w+\s+){1,3}of|gives"
    r"|yields|get|(?:comes|amounts)\s+(?:out\s+)?to|representing)\s+|约"
    rf"|(?:{_FALLING}|{_RISING})\s*(?:by\s+|了)?(?:(?:{_ABOUT}|an?)\s+|约)*)$",
    _I,
)
#: ... and right after a number that is the subject: ``107 million is the carrying value``.
_IS_SUBJECT = re.compile(rf"{_UNIT}(?:is|was)\s+the\b", _I)
#: ... unless another number follows at once: ``are 15 and 16``, ``about 90-100%``, ``was 10
#: million in 2018 and 12 million in 2019``.  ``3 to 1`` is the ratio 3.
_ANOTHER = re.compile(
    rf"{_UNIT}(?:[-–]|,\s*|\(?(?:or|to(?!\s+1(?:\.0+)?(?![.,]?\d|\s?%))|hoặc|đến)\s+)"
    rf"(?:(?:and|or|và)\s+)?{_NEXT}|{_UNIT}(?:[^\s,;.]{{1,20}}\s+){{0,4}}?\(?(?:and|và)\s+{_NEXT}"
    rf"|[\u4e00-\u9fff%]{{0,3}}[和与或到至]\s*{_NEXT}",
    _I,
)
#: Several numbers, one for each thing named before: ``are 5% and 7%, respectively``.
_ONE_EACH = re.compile(r"\brespectively\b|\blần\s+lượt\b|分别", _I)
_CONDITION = re.compile(
    r"\b(?:if|when|where|assuming|given|unless|nếu|khi|với)\b|如果|假设|若|当", _I
)
#: The name of a list item before its sentence: ``2. Net income: since ...``.
_LABEL = r"\W*(?:[^:.?!\n]{1,60}:\s+)?"
#: A reason or a condition that opens a sentence: ``Since the price is below 1,000, ...``.
_OPENING = re.compile(
    _LABEL + r"(?:(?:since|because|as|vì|do)\b|因为|由于|(?P<if>(?:if|when|nếu|khi)\b|如果|若|当))"
    r"(?:[^,\n]|,(?=\d))*,(?!\d)",
    _I,
)
#: A minus sign in words: ``negative $72.1``.
_MINUS = re.compile(r"(?:\b(?:negative|minus|âm)\s+|负)$", _I)
#: A number that the sentence denies: ``the rate is 5%, not 7%``.
_DENIED = re.compile(rf"(?:\b(?:not|không\s+phải(?:\s+là)?)\s+(?:(?:{_ABOUT})\s+)?|不是|并非)$", _I)
#: A remark in brackets: ``94 million (18.8% of sales)``.  ``(or 3.25%)`` is a second answer, and
#: ``2 (1 + 0.05)`` and ``is (120 - 100) / 100`` are sums.
_REMARK = re.compile(
    r"(?<=[^\s+*/×÷=^(-] )(?<!\bis )(?<!\bare )(?<!\bwas )(?<!\bwere )"
    r"\((?!\s*(?:or|hoặc)\b)[^()+*×÷=^]*\)(?!\s*[/×÷^])",
    _I,
)
#: What makes a number part of a sum: ``= 0.15 + \text{premium}``, ``3/4``, ``120 - 100``, ``5% of
#: 200``.  A number may end in ``×``: ``4.86×``.
_SUM_AFTER = re.compile(
    rf"\s?\([\d(]|{_UNIT}(?:[+^]|(?:[×÷x/]|\\times|\\cdot)\s*[\d(\\]|\s(?:[×÷]|\\times|\\cdot)\s"
    rf"|[-–]\s+\d|(?:of|plus|minus|less|times|(?:multiplied|divided)\s+by)\s+{_NEXT})",
    _I,
)
_SUM_BEFORE = re.compile(r"[\w)%]\s*(?:[+×÷]|\\times|\\cdot)\s*\(?$")

#: A sentence about the result before it, not a result: a note, what a number above 1 means, or
#: how the result compares.
_COMMENT = re.compile(
    _LABEL
    + r"(?:(?:(?:important|please|also)\s+)*note\b|keep\s+in\s+mind\b|disclaimer\b|remember\b"
    r"|for\s+(?:example|instance)\b|this\s+(?:is\s+because|assumes)\b|lưu\s+ý\b|ví\s+dụ\b|注意"
    r"|例如|(?:this|that|it|which)\s+is\s+(?:\w+\s+)?(?:above|below|(?:greater|less"
    r"|higher|lower|more|better|worse)\s+than)\b|an?\s+(?:\w+\s+){1,3}(?:(?:above|below|over|under"
    rf"|between|(?:greater|less|higher|lower|more)\s+than)\s+{_NEXT}"
    r"|of\s+\d[\d.,]*%?\s+or\s+(?:more|less|higher|lower|above|below)\b))",
    _I,
)
#: A sentence that explains the result; one with no clear number leaves it to the one before.
_EXPLAINS = re.compile(
    _LABEL + r"(?:(?:this|that|it|which)\s+(?:means|indicates|implies|suggests|shows|represents)\b"
    r"|in\s+other\s+words\b|(?:điều\s+này|nghĩa\s+là|tức\s+là)\b|这(?:意味着|表明|说明))",
    _I,
)
#: A sentence about the number before it: ``This gain is reported in the cash flow statement``.
_REFERS = re.compile(r"\W*(?:(?:this|that|it)\b|这)", _I)
#: A reply that cannot tell, or asks for what it needs to tell.
_CANNOT_SAY = re.compile(
    r"\b(?:can\s?not|can't|could\s?n[o']t|unable\s+to|(?:im|(?:not|isn't)\s+)possible\s+to)\s+"
    r"(?:be\s+)?(?:\w+ly\s+)?(?:(?:calculat|comput|determin|deriv|estimat|answer)\w*"
    r"|(?:provid|giv|find|stat)\w*\s+(?:\w+\s+){0,3}(?:answer|value|figure|number|amount|result)\b)"
    r"|(?:\bnot|n't)\s+(?:\w+\s+){0,2}(?:enough|sufficient)\s+(?:\w+\s+)?(?:information|data)\b"
    r"|(?:\bnot|n't)\s+(?:\w+ly\s+)?(?:provided?|disclosed?|specif(?:y|ied)|available)\b"
    r"|\b(?:insufficient|missing)\s+(?:information|data)\b"
    r"|\bmore\s+information\s+is\s+(?:needed|required)\b"
    r"|\b(?:you|we|i)(?:'d|'ll|\s+(?:would|will|still|also))?\s+need\s+(?:the|more|additional"
    r"|further|some|to\s+know)\b|\bplease\s+(?:provide|share|specify)\b"
    r"|\bif\s+you\s+(?:have|provide|share|give|can\s+(?:provide|share))\s+(?:me\s+)?(?:the|more"
    r"|these|those|access|additional|any\s+further)\b(?![^.!?\n]*\bquestion)"
    r"|\b(?:không|chưa)\s+(?:thể\s+(?:tính|xác\s+định|trả\s+lời)|(?:có\s+)?đủ\s+(?:thông\s+tin"
    r"|dữ\s+liệu))|无法(?:计算|确定|回答|得出)|(?:信息|数据)不足",
    _I,
)
#: What a reply opens with that found no number in its source: ``The text does not include it``.
_LACKS = re.compile(
    r"\b(?:text|table|context|filing|document|report|data|information|question|statement)s?\s"
    r"(?:\S+\s+){0,4}?(?:do|does|did)(?:\s+not|n't)\s+(?:\w+ly\s+)?(?:contain|include|provide|give"
    r"|have|show|disclose|state|specify|mention)\b",
    _I,
)
#: How a reply ends that stops in the middle of a sum or a sentence, and one that may.
_UNFINISHED = re.compile(
    r"(?:[-–+/÷=≈(,:\\{\[_]|\s×|\b(?:and|or|the|an?|of|by|to|is|are|was|were|for|in|at|on|with"
    r"|from|than|that|as|và|là|của|bằng))\s*\Z",
    _I,
)
_NO_FULL_STOP = re.compile(r"[^\W\d_]\s*\Z")

#: A word for a move, in the direction it gives to the number after it.
_MOVE = re.compile(rf"(?P<fall>{_FALLING})|{_RISING}", _I)
#: What may stand between that word and the size of the move (``decreased to 5`` is a level).
_MOVE_SIZE = re.compile(rf"(?:.*\b(?:by|of)\b)?了?\s*(?:(?:{_ABOUT}|an?|约|大约)\s*)*", _I)
#: The size of a fall that is the subject of its sentence: ``the percentage decrease is 5%``.
_FALL_IS = re.compile(
    r"\b(?<!\bof a )(?:decrease|decline|drop|fall|reduction|loss|(?:mức|khoản)\s+(?:giảm|lỗ))\b"
    r"[^,;]{0,80}"
    rf"(?:\b(?:is|was|equals|là|bằng)\s+|[:=≈]\s*)(?:(?:{_ABOUT}|an?)\s+)*$",
    _I,
)
_FALL_AFTER = re.compile(
    rf"{_UNIT}(?:lower|less|smaller|decrease|decline|drop|reduction|fall|loss)\b", _I
)


# ---------------------------------------------------------------------- reading

#: How clearly a sentence must give its number: ``is 5``; also ``about 5`` and ``fell 5%``; or at
#: all.
_STATED, _GIVEN, _NAMED = range(3)


class Number(NamedTuple):
    """A number read from a reply: ``text`` starts with it and holds the few words after it (its
    unit); ``falls`` says that the reply gives it as the size of a fall (``decreased by 5%``, ``5%
    lower``), which is the change -5%."""

    text: str
    falls: bool = False


class _Value(NamedTuple):
    """A number in a sentence: where it stands, its size (0.05 for ``5%``), and where its mention
    starts and ends when the sentence writes it twice (``0.238 or 23.8%``)."""

    match: re.Match[str]
    size: float
    percent: bool
    start: int
    end: int


def _printed(text: str) -> str:
    return _CURRENCY.sub("", plain_text(text.translate(_PLAIN)))


def _joined(number: re.Match[str]) -> str:
    """A match of :data:`_GROUPS` as one number, ``1234567.8``."""
    whole, decimals = number.groups()
    start = number.start()
    if whole.count(" ") == 1 and not _DUE.search(number.string, max(start - 20, 0), start):
        return number.group()
    return whole.replace(" ", "") + (f".{decimals}" if decimals else "")


def _clean(text: str) -> str:
    """``text`` without markup, currency signs and the numbers of dates and names; a loss has its
    minus sign."""
    head, _, line = text.rstrip().rpartition("\n")
    if head and len(line.strip()) > 2 and not line.strip("-_* "):
        text = head  # it ends with a Markdown rule
    text = _LIKE_A_YEAR.sub(r"\1,", _TIMES.sub(" × ", _printed(text)))
    text = _MARKUP.sub("", _SUBSCRIPT.sub(" ", _EXPONENT.sub("^", text)))
    text = _GROUPS.sub(_joined, _BLANKS.sub(" ", text))
    text = _APART.sub(r"\1\2-", _IN_BRACKETS.sub(r"\1-\2\3", text))
    return _BLANKS.sub(" ", _DATE_OR_NAME.sub(" ", text))


def _found(text: str, start: int = 0) -> Iterator[re.Match[str]]:
    for match in _VALUE.finditer(text, start):
        if _SEVERAL.fullmatch(match.group()):
            yield from _DIGITS.finditer(text, *match.span())
        else:
            yield match


def _from(text: str, value: re.Match[str]) -> str:
    """The number ``value`` with the few words after it, which may hold its unit."""
    return text[value.start() : value.end() + 40]


def _only_numbers(text: str) -> bool:
    """Whether ``text`` has no words but units."""
    return _UNITS.issuperset(_WORDS.findall(_VALUE.sub(" ", text).casefold()))


def _is_year(match: re.Match[str]) -> bool:
    return _YEAR.fullmatch(match.group()) is not None and not _COUNTS.match(
        match.string, match.end()
    )


def _size(number: str) -> float | None:
    """How large ``number`` is; ``31.12.2019`` is none."""
    if _DOTTED.fullmatch(number):
        number = number.replace(".", "").replace(",", ".")
    try:
        return float(number.replace(",", "").replace("–", "-"))
    except ValueError:
        return None


def _bare(sentence: str) -> str:
    """``sentence`` with its remarks in brackets blanked out."""
    return _REMARK.sub(lambda remark: " " * len(remark.group()), sentence)


def _values(sentence: str, start: int, years: bool) -> list[_Value]:
    """The numbers of ``sentence`` that may be its result: those after ``start`` and the last
    ``=``, without what it says in brackets or denies.  A fraction next to its percentage is one
    number, the percentage.  ``year 10`` counts when it is alone, 2019 when ``years`` is set or
    when the sentence states it and no other number."""
    for match in _EQUALS.finditer(sentence, start):
        start = match.end()
    values: list[_Value] = []
    for match in _found(sentence, start):
        size = _size(match.group())
        if size is None or _DENIED.search(sentence, max(match.start() - 40, 0), match.start()):
            continue
        percent = sentence.startswith(("%", " %"), match.end())
        size = size / 100 if percent else size
        value = _Value(match, size, percent, match.start(), match.end())
        if values:
            last = values[-1]
            if last.percent is not percent and math.isclose(last.size, size, rel_tol=0.01):
                values[-1] = (value if percent else last)._replace(start=last.start, end=value.end)
                continue
        values.append(value)
    bare = _bare(sentence)
    values = [v for v in values if not bare[v.start].isspace()]
    if years:
        return values
    counted = [v for v in values if not _is_year(v.match)]
    plain = [v for v in counted if not _PERIOD.search(sentence, max(v.start - 20, 0), v.start)]
    return (
        plain
        or counted
        or [v for v in values if _IS_NUMBER.search(sentence, max(v.start - 60, 0), v.start)]
    )


def _result(sentence: str, values: list[_Value], how: int) -> _Value | None:
    """The number that a sentence gives as clearly as ``how`` asks, or ``None``."""

    def after(words: re.Pattern[str]) -> list[_Value]:
        return [
            value
            for value in values
            if words.search(sentence, max(value.start - 60, 0), value.start)
            and _ANOTHER.match(sentence, value.end) is None
        ]

    stated = after(_IS_NUMBER)
    main = [v for v in stated if not _WHICH.search(sentence, max(v.start - 60, 0), v.start)]
    stated = [v for v in stated if v in main or not _SHARE_OF.match(sentence, v.end)]
    # "the value if the rate is 5% is 10": no condition stands between 5% and 10
    ends = [0, *(value.end for value in stated)]
    free = [
        value
        for end, value in zip(ends, stated, strict=False)
        if _CONDITION.search(sentence, end, value.start) is None
    ]
    clear = [stated, main, free]
    if how >= _GIVEN:
        clear += [after(_GIVES_NUMBER), [v for v in values if _IS_SUBJECT.match(sentence, v.end)]]
    if how >= _NAMED:
        clear = [values, *clear]
    for found in clear:
        if len({value.size for value in found}) == 1:
            start, end = found[0].start, found[0].end
            part = _SUM_AFTER.match(sentence, end) or _SUM_BEFORE.search(
                sentence, max(start - 20, 0), start
            )
            return None if part else found[0]
    return None


def _falls(sentence: str, value: _Value) -> bool:
    """Whether the sentence gives ``value`` as the size of a fall."""
    if _FALL_AFTER.match(sentence, value.end) or _FALL_IS.search(sentence, 0, value.start):
        return True
    move = None
    for move in _MOVE.finditer(sentence, 0, value.start):  # noqa: B007
        pass
    return (
        move is not None
        and move["fall"] is not None
        and _MOVE_SIZE.fullmatch(sentence, move.end(), value.start) is not None
    )


def _given(sentence: str, start: int, years: bool, how: int = _NAMED) -> tuple[Number | None, bool]:
    """The number that ``sentence`` gives after ``start``, and whether it has any there."""
    values = _values(sentence, start, years)
    for each in _ONE_EACH.finditer(sentence, start):
        values = [value for value in values if value.start > each.end()]
        if not values:
            return None, True
    result = _result(_bare(sentence), values, how)
    if result is None:
        return None, bool(values)
    minus = _MINUS.search(sentence, max(result.start - 20, 0), result.start)
    sign = "-" if minus and result.match.group()[0].isdigit() else ""
    return Number(sign + _from(sentence, result.match), _falls(sentence, result)), True


def _alone(sentence: str) -> bool:
    """Whether a line holds one number and nothing else: ``$6 million``, ``2018: 5%``."""
    return (
        len(sentence) <= 80
        and _EQUALS.search(sentence) is None
        and _only_numbers(sentence)
        and len(_values(sentence, 0, True)) == 1
    )


def _listed(before: str, last: str) -> bool:
    """Whether two lines say the same of different numbers: ``2018: 5%`` and ``2019: 6%``."""
    if _EQUALS.search(before) or _EQUALS.search(last):
        return False
    a, b = ([v.size for v in _values(line, 0, False)] for line in (before, last))
    same = _WORDS.findall(before.casefold()) == _WORDS.findall(last.casefold())
    return same and bool(a) and bool(b) and a != b


def _sentences(text: str) -> list[str]:
    text = _LIST_MARKER.sub("", text)
    return [sentence.strip() for sentence in _SENTENCE_END.split(text) if sentence.strip()]


def _refuses(text: str) -> bool:
    """Whether the last thing a reply says is that it cannot tell, or a request for more data."""
    for sentence in reversed(_sentences(text)):
        if _CANNOT_SAY.search(sentence):
            return not _values(sentence, 0, False)
        if not _COMMENT.match(sentence) and not _COURTESY.match(sentence):
            break
    return False


def _read(text: str, refuses: bool, stated: bool = False) -> Number | None:
    """The number of ``text``, a reply or what stands before its notes; ``refuses``: only one
    after ``the answer is`` counts; ``stated``: ``The loan runs for 3 years`` gives none."""
    sentences = _sentences(text)
    for at in range(len(sentences) - 1, 0, -1):
        if _CORRECTS.match(sentences[at]):
            sentences = sentences[at:]
            break
    if not sentences:
        return None
    years = all(_is_year(match) for match in _found(text))
    first, last = sentences[0], sentences[-1]
    if len(sentences) > 1 and _NO_FULL_STOP.search(text) and not _values(last, 0, years):
        return None  # it stops in the middle of a sentence, before its result
    told = [at for at in range(len(sentences) - 1, -1, -1) if not sentences[at].endswith("?")]
    for sentence in (sentences[at] for at in told):
        cue = _ANSWER_CUE.search(sentence)
        if cue is not None:
            number, several = _given(sentence, cue.end(), years)
            if number is not None or several:
                return number
    if refuses:
        return None
    if len(sentences) > 1 and _alone(first) and not _alone(sentences[1]):
        return _given(first, 0, years)[0]
    if _UNFINISHED.search(text) or last.count("(") > last.count(")"):
        return None
    after = 0  # sentences without a number that follow
    stated = stated or _LACKS.search(first) is not None
    for at in told:
        sentence = sentences[at]
        refusals = [refusal.end() for refusal in _CANNOT_SAY.finditer(sentence)]
        if not refusals and (_COMMENT.match(sentence) or _COURTESY.match(sentence)):
            continue
        opening = _OPENING.match(sentence)
        start = max([opening.end() if opening else 0, *refusals])
        if refusals or (opening and opening["if"]):
            how = _STATED
        else:
            how = _GIVEN if (after or stated) and not _alone(sentence) else _NAMED
        number, several = _given(sentence, start, years, how)
        if number is not None:
            if (
                sentence.startswith("|")  # a row of a table
                or (at and _listed(sentences[at - 1], sentence))
                or (after > 3 and not _CONCLUDES.search(sentence))
            ):
                return None
            return number
        if refusals or (several and not _EXPLAINS.match(sentence)):
            return None
        after += several or _REFERS.match(sentence) is None
    return None


def read_number(text: str) -> Number | None:
    """The number that ``text`` concludes with, or ``None`` when it has no number, several of
    which none is clearly the result, or ends by saying that it cannot be worked out."""
    text = _clean(text)
    concluded, equals = (
        max((match.end() for match in pattern.finditer(text)), default=0)
        for pattern in (_CONCLUDES, _EQUALS)
    )
    refuses = _refuses(text)
    for end, stated in (
        (_NEXT_QUESTION.search(text), False),
        (_WORKING.search(text, concluded), True),
        (_NOTES.search(text, max(concluded, equals)), False),
    ):
        if end is not None and (number := _read(text[: end.start()], refuses, stated)) is not None:
            return number
    return _read(text, refuses)


def read_numbers(text: str) -> tuple[list[str], bool]:
    """Every number in ``text`` with the words after it, and whether the text holds nothing else
    but units (``$9 million; $13 million``)."""
    text = _printed(text)
    return [_from(text, value) for value in _found(text)], _only_numbers(text)
