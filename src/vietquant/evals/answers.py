"""The option or label that a model's reply commits to.

Benchmark prompts ask for a ``Final answer:`` line, and :func:`vietquant.evals.core.final_text`
cuts a reply down to it.  This module reads the replies that ignore the format, in English,
Vietnamese or Chinese free text.

A reply is cut into sentences and clauses.  A clause *states* an answer when it consists of one
answer (an option letter, an option's text or a label) and of known words that lead to it or
assert it: ``so the answer is B``, ``B is correct``, ``chọn B``, ``B mới đúng``, ``故选B``.  A
label is also stated by a sentence about what is judged (``this news has a positive sentiment``,
``the closing price will rise``).  A bare answer counts where a reply opens or ends with it, not
in between.  What stands in brackets is read apart from the sentence around it.

Any other word makes the clause state nothing, so ``the worst answer is A``, ``many would pick
A`` or ``A decrease in rates`` cannot be read as option A.  Nor can a condition (``if yields
fell, the answer would be A``), a question the reply goes on to answer, an answer it rejects or
takes back (``A is wrong``, ``not A``, ``A. Wait, ...``), or a list of the options with or
without comments.

Two different answers, or none, give ``None``.  ``A is correct`` does not compete with ``the
answer is D``: it may be one true statement of several.  A reply that is not understood scores 0,
like a wrong one, and is counted as unread; a wrong option read as the answer would score a wrong
reply as right.
"""

from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Iterator, Mapping
from typing import NamedTuple

__all__ = ["read_answer"]

_I = re.IGNORECASE

# ---------------------------------------------------------------------- plain text

_PLAIN = str.maketrans(
    {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\xa0": " ", "\u2212": "-"}
    | {"。": ". ", "，": ", ", "、": ", ", "：": ": ", "；": "; ", "？": "? ", "！": "! "}
    | {"（": " (", "）": ") ", "【": " [", "】": "] "}
)
_LATEX = re.compile(r"\\(?:text|textbf|mathrm|mathbf|boxed)\{([^{}]*)\}")
_LATEX_ESCAPE = re.compile(r"\\([%$&#_,; ])")
_LATEX_COMMAND = re.compile(r"\\[A-Za-z]+")
#: ``\[ … \]``, ``\( … \)`` and ``$$ … $$``, also cut off at the end of the reply.
_FORMULA = re.compile(
    r"\\\[(?:(?!\\\[).)*?(?:\\\]|\Z)|\\\((?:(?!\\\().)*?(?:\\\)|\Z)|\$\$(?:(?!\$\$).)*(?:\$\$|\Z)",
    re.DOTALL,
)
_MARKUP = re.compile(r"[*`$#]+")
_CJK_EDGE = re.compile(r"(?<=[\u4e00-\u9fff])(?=[A-Za-z])|(?<=[A-Za-z])(?=[\u4e00-\u9fff])")
_LETTER_IN_BRACKETS = re.compile(r"[(\[] ?([A-Za-z]) ?[)\]]")
_BLANKS = re.compile(r"[^\S\n]+")
_LIST_MARKER = re.compile(r"^[^\w\n]*\d+[.)] (?=\S)", re.MULTILINE)
_NUMBER_NOISE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))|(?<=\d) (?=%)|(?<=\d)(?=\.0+(?!\d))\.0+")
_TRAILING_ZEROS = re.compile(r"(\d\.\d*?[1-9])0+(?!\d)")
_WORD = re.compile(r"(?<!\w)-?\d+(?:[.,]\d+)*%?|\w+")
_WRAPPING = " \t\r\n\"'.,;:!?()[]{}<>=~_/\\|"
_DASHES = "-–—"


def _formula(match: re.Match[str]) -> str:
    """An answer written as a formula (``\\(B\\)``, ``\\[4\\%\\]``) without its delimiters.  The
    letters of any other formula are variables (``A = P(1 + r)^n``), so a word that states
    nothing takes its place."""
    body = match.group()[2:].removesuffix("$$").removesuffix("\\]").removesuffix("\\)")
    return " formula " if re.search(r"[\\=^{}]", body) else f" {body.strip()} "


def _letter(match: re.Match[str]) -> str:
    """``(B)`` as ``B``, or as ``B.`` where the text of the option follows."""
    after = match.string[match.end() : match.end() + 2].lstrip()[:1]
    return f"{match[1]}." if after.isupper() or after.isdigit() or after == "$" else match[1]


def _plain(text: str) -> str:
    """``text`` without markup: LaTeX wrappers, formulas, Markdown emphasis, curly quotes,
    full-width punctuation and runs of blanks."""
    text = unicodedata.normalize("NFC", text).translate(_PLAIN)
    if "\\" in text or "$$" in text:
        text = _LATEX.sub(r"\1", _LATEX.sub(r"\1", text))  # \boxed{\text{B}}
        text = _FORMULA.sub(_formula, _LATEX_ESCAPE.sub(r"\1", text))
        text = _LATEX_COMMAND.sub(" ", text)
    return _BLANKS.sub(" ", _CJK_EDGE.sub(" ", _MARKUP.sub("", text)))


def _strip(text: str) -> str:
    """``text`` without the punctuation, bullets and dashes around it; a minus sign stays."""
    text = text.strip(_WRAPPING).rstrip(_DASHES)
    bare = text.lstrip(_DASHES)
    signed = len(bare) < len(text) and bare[:1].isdigit()
    return f"-{bare}".rstrip(_WRAPPING) if signed else bare.strip(_WRAPPING)


def _key(text: str) -> str:
    """How two texts are compared: without case and punctuation, but with the sign, the decimal
    point and the percent sign of a number (``-1.5%`` is not ``15%``; ``4.0%`` is ``4%``)."""
    text = _NUMBER_NOISE.sub("", text.casefold().replace("–", "-"))
    return " ".join(_WORD.findall(_TRAILING_ZEROS.sub(r"\1", text)))


# ---------------------------------------------------------------------- vocabulary

#: Where a sentence ends; a heading such as ``Explanation:`` starts a new one.
_SENTENCE_END = re.compile(
    r"(?<=[.!?])\s+|(?<=;)\s*|\n+"
    r"|\s+(?=(?:explanation|reason(?:ing)?|giải\s+thích|lý\s+do|解析|解释|理由)\s*:)",
    _I,
)
#: The next question of a model that does not stop after its answer.
_NEXT_QUESTION = re.compile(r"\n[^\S\n]*(?:question|câu\s+hỏi|问题)\s*\d*\s*:", _I)

#: Where a clause ends.  What follows ``so`` or ``but`` is what the sentence concludes; what
#: follows ``because``, ``although`` or ``rather than`` is a reason, a concession or the loser of
#: a comparison and states nothing.
_BREAK = re.compile(
    r"(?P<concludes>=>|→|⇒|\b(?:so|thus|hence|therefore|leav(?:es|ing)|yet|however"
    r"|(?<!all\s)(?<!thing\s)but|nhưng|mà|nên|vậy(?:\s+nên)?|vì\s+vậy|do\s+đó|tức\s+là)\b"
    r"|因此|所以|故(?=选|答)|但是?|而是)"
    r"|(?P<explains>\b(?:because|since|due\s+to|(?:even\s+)?though|although|while|whereas|unlike"
    r"|rather\s+than|instead\s+of|compared\s+(?:to|with)|bởi(?:\s+vì)?|vì|(?:mặc\s+)?dù|tuy"
    r"(?:\s+nhiên)?|khác\s+với|so\s+với)\b|因为|由于|虽然|尽管|而不是)"
    r"|(?P<open>[(\[])|(?P<close>[)\]])|[{}]|(?P<colon>:(?=[\s\"]|$))|(?P<equals>=(?=[\s\"]|$))"
    r"|,(?=\s)|\s[-–—]+\s|\b(?:and|và|chứ|còn(?!\s+lại))\b",
    _I,
)
#: A sentence in which only what it concludes is the reply's own claim: a condition, or what
#: somebody else thinks.
_NOT_CLAIMED = re.compile(
    r"\b(?:if|unless|whether|suppose|assuming|nếu|giả\s+sử|trừ\s+khi|at\s+first|thoạt\s+nhìn"
    r"|ban\s+đầu|(?:nhiều|có)\s+người|bạn\s+có\s+thể|cho\s+rằng|(?<!\bi\s)(?<!\bwe\s)(?:might|may|could"
    r"|would)\s+(?:think|say|pick|choose|look|seem)|(?:some|many|people|others|user|students?)"
    r"(?:\W+\w+){0,3}?\W+(?:say|think|pick|choose|believe|claim)s?)\b"
    r"|如果|若(?!干)|假如|(?<!市场)假设(?!检验)|有人(?:会|可能)?(?:认为|觉得|以为|说|选)",
    _I,
)
#: A clause that takes back or doubts what the reply said before.
_RETRACTS = re.compile(
    r"(?:(?:no|oh|but|actually)\W+)?(?:hmm+|sorry|(?:wait|correction)(?=\W*$|\W+(?:no|the|that|this"
    r"|it|i|let|actually|a\s+(?:minute|moment|second))\b)|on\s+second\s+thought|let\s+me"
    r"\s+(?:re|double[\s-])?-?(?:check|consider|think\s+again)|(?:this|that|it)\s+(?:can't|cannot"
    r"|doesn't|does\s+not|isn't|is\s+not)\s+(?:be\s+|seem\s+|look\s+|sound\s+)?(?:right|fit|the"
    r"\s+answer)|xin\s+lỗi|à\s+(?:không|nhầm)|đợi\s+đã|khoan|hình\s+như)\b|等等|更正|不对",
    _I,
)
#: A reply that will look at the options in turn, or that cannot answer or offers to help: a
#: bare answer in it is a list marker, a pronoun or a courtesy.
_NO_BARE = re.compile(
    r"\b(?:let\s+me|let's|let\s+us|i\s+will|i'll|hãy|xét|xem\s+xét)\b[^.\n]{0,60}\b(?:options?"
    r"|choices?|each|one\s+by\s+one|phương\s+án|đáp\s+án|từng)\b"
    r"|\bi(?:,[^,\n]{0,40},)?\s+(?:can(?:'t|not)?|am\s+unable\s+to|could)\s+(?:not\s+)?(?:help|assist"
    r"|answer|determine|provide|tell)|\bi'd\s+be\s+happy\s+to|\bplease\s+(?:provide|share)|\bnot\s+enough"
    r"\s+information|\btôi\s+(?:không\s+)?(?:có\s+)?thể\s+(?:giúp|xác\s+định|trả\s+lời)|逐一|逐项"
    r"|无法(?:确定|判断|回答|提供|给出|得出|选择|帮助|协助)",
    _I,
)
_WRONG = re.compile(
    r"\b(?:wrong|incorrect|false|sai|(?:not|isn't|aren't|hardly|almost|partly)\s+(?:the\s+)?"
    r"(?:correct|right|true|best|answer)|(?:do|does)(?:\s+not|n't)\s+(?:fit|match)"
    r"|(?:không|chưa)\s+(?:phải\s+là\s+)?(?:hẳn\s+)?(?:đúng|chính\s+xác|phù\s+hợp|hợp\s+lý))\b"
    r"|错误?的?(?=是?$|说法|选项|答案|表述)|(?:是|为)错|有误|不正确|不对(?!称|等|应)|不符",
    _I,
)
_WRONG_ALONE = re.compile(
    r"(?:(?:this|that|it|which|đây|(?:điều|ý)\s+(?:này|đó)|cái\s+này)\s+)?(?:(?:is|are|là)\s+)?"
    r"(?:wrong|incorrect|false|sai|(?:not|không|chưa)\s+(?:the\s+)?(?:correct|right|true|answer|đúng))"
    r"|(?:是)?错误?的?",
    _I,
)
#: "A is right too" gives a second answer; "A is right" may only judge a statement.
_ALSO = re.compile(r"\b(?:also|too|as\s+well|cũng)\b|也", _I)
_RIGHT_ALONE = re.compile(
    r"(?:(?:this|that)\s+is\s+)?(?:the\s+)?(?:correct|right|true)(?:\s+(?:answer|option|choice))?"
    r"|đúng|chính\s+xác|正确",
    _I,
)
#: What follows "A and C" when the reply calls both right.
_ALL_RIGHT = re.compile(
    r"\s*(?:are|is|cùng|đều|都|均|皆|也)?\s*(?:both\s+|all\s+|是)?"
    r"(?:correct|right|true|đúng|chính\s+xác|正确|对)",
    _I,
)
#: "This option" in place of the letter named just before.
_THIS_OPTION = re.compile(
    r"\b(?:this|that)\s+(?:option|choice|answer|one)\b|\b(?:phương|đáp)\s+án\s+này\b|该选项", _I
)
#: Words that make a rejection one of the other options, or of none in particular.
_OTHERS = re.compile(r"\b(?:others?|rest|remaining|any|khác|còn\s+lại|nào)\b|其他|其余|任何", _I)
#: A question that asks for the wrong or the least fitting option: "B is correct" rejects B.
_ASKS_FOR_WRONG = re.compile(
    r"\b(?:question|asks?|asked)\b[^.\n]{0,60}\b(?:not|incorrect|false|wrong|except|least)\b", _I
)
_NEGATION = re.compile(
    r"\b(?:not|never|cannot|neither|nor|no\s+longer|\w+n't|không|chưa|chẳng|đừng)\b|\bnon-"
    r"|不(?!良|动产|变|同|仅|断|足|确定)|并非|排除",
    _I,
)
_BEST = (
    r"(?:final|correct|right|best|closest|nearest|overall|most\s+(?:likely|appropriate|accurate))"
)
#: Words before an answer that make the clause a statement of it.
_CUE = re.compile(
    rf"(?:(?:here\s+is\s+)?(?:the\s+|my\s+)?(?:{_BEST}\s+)*(?:answer|(?<=[a-z]\s)(?:option|choice)"
    r"|label|sentiment|tone|stance|prediction)(?:(?:\s+here|\s+of(?:\s+\w+){1,5}?)?\s+(?:is"
    rf"|(?:would|should|must)\s+be))?|the\s+{_BEST}\s+is"
    r"|(?:(?:i|we)(?:'d|'ll|'ve|\s+would|\s+will|\s+have)?\s+)?(?:choose|chose|pick(?:ed)?"
    r"|select(?:ed)?|go\s+with|say|predict|think|believe|(?:classify|label|rate|call|consider)"
    r"\s+(?:this|it))|(?:the\s+)?statement(?:\s+is|(?=$))"
    r"|it\s+(?:must|should)\s+be|overall|nhìn\s+chung(?:\s+là)?|kết\s+luận(?:\s+là)?"
    r"|(?:đáp\s+án|câu\s+trả\s+lời|trả\s+lời|nhãn|cảm\s+xúc)(?:\s+(?!không|sai|nhiễu|chưa)\w{2,})"
    r"{0,6}?\s+là|(?:đáp\s+án|câu\s+trả\s+lời|trả\s+lời|nhãn|cảm\s+xúc)(?:\s+(?:đúng|chính\s+xác"
    r"|cuối\s+cùng)(?:\s+nhất)?)?"
    r"|(?:phương\s+án|lựa\s+chọn)(?:\s+(?:trả\s+lời|nào))?(?:\s+(?:đúng|chính\s+xác)(?:\s+nhất)?"
    r"(?:\s+là)?|\s+là)"
    r"|(?:(?:tôi|mình|em)\s+)?(?:chọn|(?:phân\s+loại|đánh\s+giá)(?:\s+(?:đây|nó|tin\s+này))?\s+là)"
    r"|kết\s+quả(?:\s+phân\s+loại)?(?:\s+là)?|còn\s+lại(?:\s+là)?)(?!\w)"
    r"|(?:(?:最?正确|最终|标准|本题)?的?答案|最?(?:正确|佳)的?选项)(?:应?该?是|应?为|应?选)?"
    r"|(?:故|我?建议)?应?该?选(?:择|(?!项))|我?建议|(?:情感|情绪)(?:倾向)?(?:是|为)?",
    _I,
)
#: Words before an answer that add nothing to it, or only name it (``option B``).
_FILLER = re.compile(
    r"(?:it\s+is|it's|(?:this|that)\s+is|là|that|only|chỉ|then|otherwise|sure"
    r"|yes|no|okay|actually|probably|most\s+likely|likely|slightly|mostly|very|clearly"
    r"|there\s+is\s+no\s+doubt|hơi|rất|khá|có\s+lẽ|theo\s+(?:tôi|mình)|dạ|đây\s+là|option|choice|letter"
    r"|phương\s+án|lựa\s+chọn|ý|câu)(?!\w)|选项",
    _I,
)
_ARTICLE = re.compile(r"(?:an?|the)\s+(?=\S)", _I)
#: The start of an alternative to the answer just given: ``B, or C``, ``B, maybe C``.
_HEDGE = re.compile(r"(?:(?:or|maybe|perhaps|possibly|hoặc|hay|có\s+thể)(?!\w)|或)", _I)
#: Words after an answer that assert it.
_ASSERTED = re.compile(
    r"(?:\s+|(?<=[\u4e00-\u9fff\"'])(?=[是为正]))"
    r"(?:(?:is|would\s+be)\s+(?:(?:most\s+likely|probably|clearly|indeed|also)\s+)?(?:the\s+)?"
    r"(?:(?:only\s+|most\s+)?(?:correct|right|true|best|better|accurate|appropriate)"
    r"(?:\s+(?:answer|option|choice|one|label))?|answer)"
    r"(?:\s+(?:too|as\s+well|(?:of|among)\s+(?:all\s+)?(?:the\s+|these\s+)?"
    r"(?:(?:given|listed)\s+)?(?:options|choices|answers)(?:\s+(?:given|listed|above))?))?"
    r"|(?:mới\s+|cũng\s+)?(?:là\s+)?(?:(?:đáp\s+án|phương\s+án|câu\s+trả\s+lời"
    r"|lựa\s+chọn)\s+)?(?:đúng|chính\s+xác)(?:\s+nhất)?"
    r"(?:\s+trong(?:\s+số)?(?:\s+các)?\s+(?:đáp\s+án|phương\s+án|lựa\s+chọn|câu)"
    r"(?:\s+(?:trên|đã\s+cho))?)?|hợp\s+lý(?:\s+hơn|\s+nhất)|phù\s+hợp(?:\s+nhất)?"
    r"|(?:选?项)?也?(?:是|为)?正确(?:的|答案)?)$",
    _I,
)
#: Words after an answer that only name what it is: ``B ạ``, ``a hawkish stance``.
_QUALITY = r"sentiment|tone|stance|mood|(?:credit\s+)?risk"
_AFTER_ANSWER = re.compile(
    rf"\s+(?:ạ|nhé|nha|选?项|{_QUALITY}|statement|sentence|news|headline)$", _I
)

# How a sentence about what is judged (a text, its tone, a price, an applicant) gives a label:
# "the tone of the text is LABEL", "the news conveys a LABEL sentiment", "the price will LABEL".
_JUDGED = (
    rf"(?:(?:.*\W)?\b(?:{_QUALITY}|text|sentence|statement|headline|news|tweet|post|article|passage"
    r"|report|price|stock|shares?|customer|applicant|borrower|it|this|cảm\s+xúc|sắc\s+thái|tin|đoạn"
    r"|câu|bài\s+viết|tiêu\s+đề|bình\s+luận|giá|cổ\s+phiếu|rủi\s+ro)\b"
    r"|.*(?:情感|情绪|新闻|标题|文本|句子|整体|股价|风险))"
)
_IS = (
    r"(?:\b(?:is|are|be|seems?|sounds?|appears?|looks?|expresses|conveys|reflects|indicates|carries"
    r"|has|as|(?:đây\s+)?là(?:\s+tin)?|này|(?:mang|thể\s+hiện|nghiêng\s+về)(?:\s+(?:tính|sắc\s+thái"
    r"|cảm\s+xúc))?)\b|是|为|属于|呈|偏)\s*(?:\b(?:very|slightly|mostly|clearly|an?|the)\s+)*"
)
_SUBJECT_IS = re.compile(rf"{_JUDGED}(?:.*\W|\w*)?{_IS}|đây\s+là\s+(?:\w+\s+){{0,2}}", _I)
_SOMETHING_IS = re.compile(rf"(?:.*\W|\w*)?{_IS}", _I)
_WILL = re.compile(
    rf"{_JUDGED}.*?(?:\b(?:will|would|should|to|sẽ)\b|会|将)"
    r"\s*(?:\b(?:likely|probably|be|have|see|go|move|continue\s+to|an?)\s+)*",
    _I,
)
_MOVES = frozenset({"rise", "fall", "up", "down", "increase", "decrease", "tăng", "giảm"})
_AFTER_LABEL = re.compile(
    rf"\s*的?\s*(?:in\s+)?(?P<quality>(?:{_QUALITY})\b)?(?:(?:statement|sentence|news|headline|one)\b)?"
    r"(?:\s+(?:by|on|at|tomorrow|today|during|over)\b.*)?",
    _I,
)
_DOUBT = re.compile(
    r"\b(?:may|might|could|can|or|perhaps|possibly|previous|first|second|có\s+thể|hoặc)\b|或|可能",
    _I,
)

#: A heading that the option after it completes: ``The most likely result is:``.
_COMPLETED = re.compile(r".*(?:\b(?:is|be|là)|是|为)", _I)
#: ... unless it introduces the question, or one option among others.
_INTRODUCES = re.compile(
    r"\b(?:questions?|examples?|first|second|third|next|last|another|other|possible|given"
    r"|(?:an?|one)\s+(?:\w+\s+)?(?:option|choice|answer|statement)|câu\s+hỏi|ví\s+dụ|đầu\s+tiên"
    r"|tiếp\s+theo|khác|có\s+thể)\b|问题|题目|例如|第[一二三四]|另|其他|其中|可能",
    _I,
)
#: Before a colon these introduce the list of options.
_FOLLOWING = re.compile(r"\bfollowing\b|\b(?:sau|dưới)\s+đây\b|以下|下列", _I)


# ---------------------------------------------------------------------- reading


#: What stands in brackets inside a sentence.
_ASIDE = re.compile(r"[(\[]([^()\[\]]*)[)\]]")


class _Clause(NamedTuple):
    text: str
    concluding: bool = False  # it follows a word such as "so" or "but"
    aside: bool = False  # it stands in brackets
    heading: bool = False  # it ends with a colon or an equals sign
    equation: bool = False  # ... with an equals sign
    after_comma: bool = False


class _Said(NamedTuple):
    """A clause made of known words: the answer it holds, if any (``The answer is`` has none)."""

    answer: str | None
    cued: bool = False  # its words lead to the answer or assert it
    hedged: bool = False  # it is an alternative to the answer before ("or C")
    judged: bool = False  # it only calls the option right: "B is correct"


def _clauses(sentence: str) -> Iterator[_Clause]:
    """The clauses of a sentence that may state something: without reasons and concessions, and
    without what the reply does not claim itself.  A condition inside a reason leaves what
    stands before the reason alone (``B is right, because if yields rise, prices fall``).  What
    stands in brackets comes after the clause around it (``B (a fall) is right``)."""
    asides = deque(_ASIDE.finditer(sentence))
    outer = _ASIDE.sub(lambda aside: " " * len(aside.group()), sentence)
    marks = list(_BREAK.finditer(outer))
    unclaimed = _NOT_CLAIMED.search(sentence)
    reason = next((mark.start() for mark in marks if mark.group("explains")), len(outer))
    claimed = 0  # how much of the sentence the reply claims itself
    if unclaimed is None:
        claimed = len(outer)
    elif reason < unclaimed.start():
        claimed = reason
    concluding = explaining = after_comma = False
    depth = start = 0
    for mark in [*marks, None]:
        end = len(outer) if mark is None else mark.start()
        text = _strip(_BLANKS.sub(" ", outer[start:end]))
        equation = mark is not None and mark.group("equals") is not None
        heading = equation or (mark is not None and mark.group("colon") is not None)
        claims = not explaining and (concluding or end <= claimed)
        if claims and text:
            yield _Clause(text, concluding, depth > 0, heading, equation, after_comma)
        while asides and asides[0].start() < end:
            body = asides.popleft().group(1)
            if claims:
                yield from (clause._replace(aside=True) for clause in _clauses(body))
        if mark is None:
            return
        start = mark.end()
        if mark.group("open"):
            depth += 1
        elif mark.group("close"):
            depth = max(depth - 1, 0)
        if text or mark.group("concludes"):  # "so, B": the comma does not end the conclusion
            concluding = mark.group("concludes") is not None
        explaining = mark.group("explains") is not None
        after_comma = mark.group() == ","


class _Reader:
    """Reads one reply; ``answers`` as in :func:`read_answer`."""

    def __init__(self, answers: Mapping[str, str]) -> None:
        self._letters = {a for a in answers if len(a) == 1 and a.isupper()}
        self._order = [a.upper() for a in answers]
        plain = {answer: _strip(_plain(text)) for answer, text in answers.items()}
        keys = {answer: _key(text) for answer, text in plain.items()}
        self._texts: dict[str, str | None] = {"": None}
        for answer, key in keys.items():  # two options that read the same name neither
            self._texts[key] = None if key in self._texts else answer
        for answer, key in keys.items():  # "10" is "10%" when no option is 10 of something else
            if key.endswith("%") and key[:-1] not in keys.values():
                self._texts[key[:-1]] = answer
        self._longest = 200 + max(map(len, answers.values()))  # of a clause that states an answer
        tokens = [
            rf"(?-i:{a})" if a in self._letters else re.escape(a)
            for a in sorted(answers, key=len, reverse=True)
        ]
        token = rf"(?<![\w'])(?:{'|'.join(tokens)})(?![\w'])"
        if any("\u4e00" <= c <= "\u9fff" for a in answers for c in a):  # no blanks between words
            token = f"(?:{'|'.join(tokens)})"
        self._token = re.compile(token, _I)
        and_or = r"(?:\s*,)?\s*(?:\b(?:and|or|và|hoặc|hay)\b|还是|或者?|[&/和与])\s*"
        one = rf"(?:(?:options?|choices?|(?:đáp|phương)\s+án|选项)\s+)?{token}(?:\s*选?项)?"
        #: "A, B and D"
        self._joined = re.compile(rf"{one}(?:\s*,\s*{one}){{0,25}}(?:{and_or}{one})+", _I)
        self._item = re.compile(
            rf"\W*(?:(?:option|choice|(?:đáp|phương)\s+án|lựa\s+chọn|ý|câu|选项)\s+)?({token})\s*"
            r"(?:[.):–—-]|$)",
            _I,
        )
        own = [rf"(?-i:{a}) ?[.):]? ?{re.escape(plain[a])}" for a in self._letters if plain[a]]
        #: an option repeated with its text, inside a line
        self._echo = re.compile(
            rf"(?<![\w'])(?:{'|'.join(own) or '(?!)'})(?= ?(?:$|[.,;:!?)\n–—-]|(?-i:[A-Z])[.):] ))",
            _I | re.MULTILINE,
        )
        #: an option's text that goes on as a description of the option, not as a reason
        self._described = re.compile(
            rf"(?:{'|'.join(own) or '(?!)'})"
            r"(?! ?(?:[.,;!?)\n–—-]|$|because|since|as\b|due|vì|bởi|do\b|因为))",
            _I,
        )
        self._inverted = False  # the question asks for the wrong option
        self._stated: set[str] = set()
        self._called_right: set[str] = set()  # "B is right": the answer, or one true statement
        self._answered = False  # some words gave the answer: "the answer is B", "so B"
        self._rejected: set[str] = set()
        self._either: list[set[str]] = []  # "the answer is A or B": one of these
        self._last: str | None = None  # what "this is incorrect" refers to
        self._subject: str | None = None  # the option that the sentence comments on
        self._given: str | None = None  # the last clause of the sentence gave this answer
        self._alone: str | None = None  # ... and nothing else
        self._expected = False  # the last clause led to an answer without giving it

    def _exact(self, text: str) -> str | None:
        """The answer that ``text`` is, and nothing else: ``B``, an option's text, or both."""
        text = _strip(text)
        if text.upper() in self._letters:
            return text.upper()
        named = self._texts.get(_key(text))
        if named is None and text[:1].upper() in self._letters and not text[1:2].isalnum():
            if self._texts.get(_key(text[1:])) == text[0].upper():
                return text[0].upper()
        return named

    def _said(self, text: str) -> _Said | None:
        """What a clause made of known words and at most one answer says; ``None`` when it has
        any other word."""
        if len(text) > self._longest:
            return None
        cued = hedged = False
        while (answer := self._exact(text)) is None:
            plain = _AFTER_ANSWER.sub("", text)
            asserted = _ASSERTED.sub("", plain)
            if asserted != text and (answer := self._exact(asserted)) is not None:
                if asserted != plain and self._inverted:
                    return None
                return _Said(answer, cued or asserted != plain, hedged, asserted != plain)
            cue, hedge = _CUE.match(text), _HEDGE.match(text)
            lead = cue or hedge or _FILLER.match(text)
            if lead is None and (cued or self._letters):
                lead = _ARTICLE.match(text)
            if lead is None or self._exact(lead.group()) is not None:  # "Yes or no"
                return None
            cued, hedged = cued or cue is not None, hedged or hedge is not None
            text = _strip(text[lead.end() :])
            if not text:
                break
        return _Said(answer, cued, hedged)

    def _judged(self, text: str) -> str | None:
        """The label that a sentence about the judged text or price gives it."""
        named = list(self._token.finditer(text))
        if self._letters or len(named) != 1 or len(text) > self._longest:
            return None
        label, before, after = named[0], text[: named[0].start()], text[named[0].end() :]
        if any(p.search(f"{before} , {after}") for p in (_NEGATION, _WRONG, _DOUBT)):
            return None
        rest = _AFTER_LABEL.fullmatch(after)
        if rest is None:
            return None
        if label.group().casefold() in _MOVES:
            lead = _WILL
        else:
            lead = _SOMETHING_IS if rest.group("quality") else _SUBJECT_IS
        return self._exact(label.group()) if lead.fullmatch(before) is not None else None

    def _clause(self, clause: _Clause, *, edge: bool, comment: bool) -> bool:
        """Read one clause.  ``edge``: a bare answer counts here; ``comment``: it names the
        option that the rest of the sentence comments on.  Returns whether a bare answer after
        it still opens the reply: the clause was only a lead-in or a rejection."""
        text = clause.text
        if _RETRACTS.match(text) is not None:
            self._stated.clear()
            self._called_right.clear()
            self._answered = False
        expected, self._expected = self._expected, False
        given, self._given = self._given, None
        alone, self._alone = self._alone, None
        said = self._said(text)
        if said is None and (label := self._judged(text)) is not None:
            said = _Said(label, cued=True)
        if said is None and (cue := _CUE.match(text)) is not None:
            named_at_once = [self._exact(part) for part in text[cue.end() :].split("/")]
            if None not in named_at_once:
                self._either.append({a for a in named_at_once if a is not None})
        right = _RIGHT_ALONE.fullmatch(text) is not None
        if said is not None and said.answer is None and not (clause.aside and right):
            self._expected = said.cued
            return True
        if said is not None and said.answer is not None:
            self._last = self._given = said.answer
            bare = self._exact(text) is not None
            if bare:
                self._alone = said.answer
            if clause.after_comma and not clause.heading and (bare or said.hedged):
                other = given  # "the answer is A, B", "the answer is B, maybe C"
            else:
                other = None if said.cued and not said.hedged else alone
            if clause.equation and bare and not expected:
                return False  # "C = 500": a variable, or a number on the way to the result
            if other is not None and other != said.answer:
                for stated in (self._stated, self._called_right):
                    stated.discard(other)  # "A, B", "b) <the text of A>", "B, maybe C"
            elif comment and not expected:
                pass
            elif said.cued or expected or clause.concluding:
                # "the answer is B; C is also right": as right as the answer
                also = self._answered and self._called_right <= self._stated and _ALSO.search(text)
                if said.judged and not (expected or clause.concluding or also):
                    self._called_right.add(said.answer)
                else:
                    self._stated.add(said.answer)
                    self._answered = True
                self._rejected.discard(said.answer)  # it concludes what it had called wrong
            elif edge and not clause.aside:
                self._stated.add(said.answer)
            return False
        if right or _WRONG_ALONE.fullmatch(text) is not None:
            if clause.heading or self._last is None:  # "Correct: B", "Incorrect: A, C"
                self._expected = right
            elif right:
                self._called_right.add(self._last)
            else:
                self._rejected.add(self._last)
            return right
        tokens = self._token.finditer(text)
        named = [(m.start(), a) for m in tokens if (a := self._exact(m.group())) is not None]
        if alone is not None and clause.after_comma and named and named[0][0] == 0:
            self._stated.discard(alone)  # "A, B sai": are both wrong, or only B?
        negation = _NEGATION.search(text)
        # "The statement is false" gives the label False and rejects nothing
        if _WRONG.search(self._token.sub(" ", text)) is not None:
            self._rejected.update(a for _, a in named)
            about = self._last if _THIS_OPTION.search(text) is not None else self._subject
            if not named and about is not None and _OTHERS.search(text) is None:
                self._rejected.add(about)
        elif negation is not None:  # "Không" may itself be a label
            named = [(at, a) for at, a in named if at > negation.start()]
            self._rejected.update(a for _, a in named)
        elif len(named) == 1:
            self._last = named[0][1]  # "Option A (wrong) is cheaper"
            return False
        else:
            return False
        if named:
            self._last = named[-1][1]
        return bool(named)

    def _sentences(self, text: str) -> tuple[list[str], set[int], str]:
        """The sentences of ``text``, the indices of those that only repeat an option (``B. Bond
        prices fall`` becomes ``B``), and the questions left out because the reply goes on to
        answer them (``A? No.``)."""
        text = self._echo.sub(lambda m: f"\n{m.group().lstrip()[0]}\x00\n", text)
        text = _LIST_MARKER.sub("", text)
        parts = [part.strip() for part in _SENTENCE_END.split(text) if _strip(part)]
        asked = " ".join(s for s in parts[:-1] if s.endswith("?"))
        parts = [s for s in parts[:-1] if not s.endswith("?")] + parts[-1:]
        sentences: list[str] = []
        echoed: set[int] = set()
        for part in parts:
            before = re.search(r"(?<![\w'])([A-Za-z])[.)]$", sentences[-1]) if sentences else None
            named = self._texts.get(_key(part)) if before is not None else None
            if before is not None and named not in (None, before.group(1).upper()):
                sentences[-1] = f"{sentences[-1][:-1]}/{named}"  # a letter with another's text
                continue
            if part.endswith("\x00"):
                echoed.add(len(sentences))
            sentences.append(part.rstrip("\x00"))
        return sentences, echoed, asked

    @staticmethod
    def _completed(lead: _Clause, answer: str, items: list[str | None]) -> bool:
        """Whether ``answer`` completes the statement in ``lead`` (``The most likely result
        is:``): it leads to one option, and ``items``, those named after it, hold no other."""
        return (
            _COMPLETED.fullmatch(lead.text) is not None
            and _INTRODUCES.search(lead.text) is None
            and not (lead.heading and _FOLLOWING.search(lead.text))
            and all(item in (None, answer.upper()) for item in items)
        )

    def read(self, reply: str) -> str | None:
        text = _LETTER_IN_BRACKETS.sub(_letter, _plain(reply)).strip()
        if (whole := self._exact(text)) is not None:
            return whole
        if (first := self._token.match(text)) is not None:  # "B B B B"
            if not self._token.sub("", text).strip(_WRAPPING):
                same = {self._exact(m) for m in self._token.findall(text)}
                return self._exact(first.group()) if len(same) == 1 else None
        sentences, echoed, asked = self._sentences(text)
        if not sentences:
            return None
        exacts = [self._exact(s) for s in sentences]
        opens = exacts[0]
        items = [m.group(1).upper() if (m := self._item.match(s)) else None for s in sentences]
        listed = [a for a in items if a is not None]
        order = list(dict.fromkeys(listed))
        listing = len(order) > 1
        in_turn = listing and order[:2] == self._order[:2]
        described = self._described.search(text) is not None
        # "D. <its text>", an explanation, then the options from A on: it answered first.
        # "A. ...\nB. ..." only starts a list.
        led = (
            opens is not None
            and len(listed) > 1
            and 1 not in echoed
            and listed[1:2] != self._order[self._order.index(listed[0]) + 1 :][:1]
            and self._described.match(text) is None
        )
        no_bare = (
            _NO_BARE.search(text) is not None
            or _WRONG.search(asked) is not None
            or any(_ALL_RIGHT.match(text, m.end()) for m in self._joined.finditer(text))
        )
        self._inverted = _ASKS_FOR_WRONG.search(text) is not None
        since = 0  # the sentence that named the option the next one comments on
        refused = False  # the sentence before led to an option that it rejects
        for i, sentence in enumerate(sentences):
            whole_sentence = _strip(sentence)
            exact = exacts[i]
            in_a_row = exact is not None and any(  # "The answer is:\nA\nB", "B.\nC."
                exacts[j] not in (None, exact) and (i in echoed) == (j in echoed)
                for j in (i - 1, i + 1)
                if 0 <= j < len(sentences)
            )
            if led and i == 0:
                comment = False
            elif exact is None:
                comment = items[i] is not None and (listing or described)
            else:  # "Option A: it leaks.\nB." stops in its list
                marked = i in echoed or sentence[-1] in ".):"
                in_list = in_turn or described or (listing and opens is None) or len(echoed) > 1
                comment = refused or in_a_row or (marked and in_list)
            if in_a_row:
                self._expected = False
            said = self._said(whole_sentence)
            if said is not None and said.answer is not None:
                clauses = [_Clause(whole_sentence)]
                comment = comment and not said.cued
            else:
                joined = self._joined.sub(
                    lambda m: "/".join(t.group() for t in self._token.finditer(m.group())), sentence
                )
                clauses = list(_clauses(joined))
            edge = (i in (0, len(sentences) - 1) and not no_bare) or (led and i == 0)
            calculates = "=" in sentence and re.search(r"\d", sentence) is not None
            if exact is None and (calculates or re.match(r"I(?=,| )", sentence)):
                edge = False  # a calculation, not its result; the pronoun, not option I
            if (about := items[i] or (exact if i in echoed else None)) is not None:
                self._subject, since = about, i
            elif i > since + 1:
                self._subject = None
            self._given = self._alone = None
            for clause in clauses:
                around = self._expected, self._given, self._alone
                opens_reply = self._clause(clause, edge=edge, comment=comment)
                if clause.aside:  # "the answer is B (a fall), C": the sentence goes on
                    self._expected, self._given, self._alone = around
                else:
                    edge = edge and opens_reply
                comment = False
            refused = False
            answer = exacts[i + 1] if i + 1 < len(sentences) else None
            if answer is not None and not self._expected and clauses:
                lead = clauses[-1]
                if lead.heading or _COMPLETED.fullmatch(lead.text) is not None:
                    refused = any(p.search(lead.text) is not None for p in (_WRONG, _NEGATION))
                    self._expected = not refused and self._completed(lead, answer, items[i + 2 :])
        found = self._stated - self._rejected
        if not self._answered:  # else "A is right" may be why the answer is "all of the above"
            found |= self._called_right - self._rejected
        if len(found) != 1 or any(found.isdisjoint(either) for either in self._either):
            return None
        return found.pop()


def read_answer(text: str, answers: Mapping[str, str]) -> str | None:
    """The answer ``text`` commits to: a key of ``answers``, or ``None`` when it states none or
    more than one.

    ``answers`` maps each option letter to the text of its option (``""`` when the item does not
    list its options), or each label to itself."""
    if not answers or not text.strip():
        return None
    first, *more = _NEXT_QUESTION.split(text, maxsplit=1)
    if more and (answer := _Reader(answers).read(first)) is not None:
        return answer
    return _Reader(answers).read(text)
