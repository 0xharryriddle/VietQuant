"""Text checks for publishable Studio output: X length, number provenance, compliance lint.

Three independent gates run on every thread and article before it leaves the machine:

* :func:`x_length` measures a post the way X does (twitter-text v3 weighted length).
* :func:`check_numbers` rejects any numeric token that is not a formatted fact of the sheet.
* :func:`compliance_issues` rejects buy/sell/hold advice and profit promises.

Honest limits: the length rules mirror the public twitter-text v3 configuration, but X may change
them, and the emoji detector covers the common emoji blocks, ZWJ sequences, skin tones, flags and
keycaps rather than the full Unicode emoji data.  The compliance lint is a phrase list, not a
legal opinion: it catches the obvious advisory wording in Vietnamese and English and passes data
phrases such as "khối ngoại mua ròng" or "net bought".  A clean lint does not make a text
lawful; the owner remains responsible for what is published.  Number checking is textual: it
proves every figure in the text equals a formatted fact, not that the sentence around it is
true.  Facts glued to a leading letter (``VN30``, ``MA200``, ``T+2``, ``Q3``), thread counters
(``1/7``), URLs, Markdown code spans and Markdown link targets are not treated as numbers.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vietquant.studio.facts import FactSheet

DISCLAIMER = {
    "vi": "Thống kê từ dữ liệu quá khứ, không phải khuyến nghị đầu tư.",
    "en": "Historical statistics, not investment advice.",
}
#: opens every thread and caption built from a synthetic dataset
SYNTHETIC_PREFIX = {"vi": "[Dữ liệu mô phỏng] ", "en": "[Synthetic data] "}
X_LIMIT = 280
URL_WEIGHT = 23
EMOJI_WEIGHT = 2

# twitter-text v3: ranges weigh 1, everything else 2.
_LIGHT_RANGES = ((0, 4351), (8192, 8205), (8208, 8223), (8242, 8247))

_EMOJI_BASE = (
    "[\U0001f000-\U0001faff\u2600-\u27bf\u2b50\u2b55\u2b1b\u2b1c\u231a\u231b\u23e9-\u23f3"
    "\u23f8-\u23fa\u25b6\u25c0\u25fb-\u25fe\u2934\u2935\u2b05-\u2b07\u3030\u303d\u3297\u3299]"
)
_EMOJI_MOD = "[\ufe0f\U0001f3fb-\U0001f3ff]"
_X_TOKEN = re.compile(
    r"(?P<url>https?://[^\s]+)"
    r"|(?P<emoji>[0-9#*]\ufe0f?\u20e3"
    r"|[\U0001f1e6-\U0001f1ff]{2}"
    rf"|{_EMOJI_BASE}{_EMOJI_MOD}*(?:\u200d{_EMOJI_BASE}{_EMOJI_MOD}*)*)"
)
_URL_TRAIL = ".,;:!?)]}\"'"


def x_length(text: str) -> int:
    """Weighted length of ``text`` on X (twitter-text v3); a post must be <= :data:`X_LIMIT`."""
    text = unicodedata.normalize("NFC", text)
    total = 0
    pos = 0
    for match in _X_TOKEN.finditer(text):
        total += _plain_weight(text[pos : match.start()])
        if match.group("url") is not None:
            url = match.group("url")
            stripped = url.rstrip(_URL_TRAIL)
            total += URL_WEIGHT + _plain_weight(url[len(stripped) :])
        else:
            total += EMOJI_WEIGHT
        pos = match.end()
    return total + _plain_weight(text[pos:])


def _plain_weight(text: str) -> int:
    total = 0
    for char in text:
        code = ord(char)
        total += 1 if any(lo <= code <= hi for lo, hi in _LIGHT_RANGES) else 2
    return total


_SKIP = re.compile(r"`[^`\n]*`|\]\([^)\n]*\)|https?://\S+")
_TOKEN = re.compile(
    r"(?P<iso>\d{4}-\d{2}-\d{2})"
    r"|(?P<date>\d{1,2}/\d{1,2}/\d{2,4})"
    r"|(?P<counter>\d+/\d+)"
    r"|(?P<num>[+\-\u2212]?\d(?:[\d.,]*\d)?%?)"
)


def _norm_token(token: str) -> str:
    return token.replace("\u2212", "-").strip()


def number_tokens(text: str) -> list[str]:
    """Numeric tokens of ``text`` in order, keeping sign and ``%``.

    Tokens glued to a preceding letter or underscore (``VN30``, ``MA200``, ``Q3``, ``T+2``) are
    ignored, as are thread counters (``1/7``), URLs, backtick code spans and Markdown link
    targets.  Full dates (``25/11/2026``, ``2026-11-25``) are single tokens.  A sign that follows
    a digit is a range dash (``10-20%``) and is dropped.
    """
    cleaned = _SKIP.sub(" ", text)
    tokens: list[str] = []
    for match in _TOKEN.finditer(cleaned):
        if match.lastgroup == "counter":
            continue
        token = match.group()
        before = cleaned[match.start() - 1] if match.start() > 0 else ""
        if match.lastgroup == "num" and token[0] in "+-\u2212":
            if before.isalpha() or before == "_":
                continue
            if before.isdigit():
                token = token[1:]
        elif before.isalnum() or before == "_":
            continue
        tokens.append(_norm_token(token))
    return tokens


def check_numbers(text: str, allowed: set[str]) -> list[str]:
    """Problems for every numeric token of ``text`` that is not in ``allowed`` (deduplicated)."""
    known = {_norm_token(item) for item in allowed}
    for item in allowed:
        known.update(number_tokens(item))
    problems: list[str] = []
    for token in number_tokens(text):
        message = f"number not in fact sheet: {token}"
        if token not in known and message not in problems:
            problems.append(message)
    return problems


FORBIDDEN: dict[str, tuple[str, ...]] = {
    "vi": (
        "nên mua",
        "nên bán",
        "nên nắm giữ",
        "nên chốt lời",
        "nên cắt lỗ",
        "khuyến nghị mua",
        "khuyến nghị bán",
        "khuyến nghị nắm giữ",
        "giá mục tiêu",
        "mục tiêu giá",
        "điểm mua",
        "điểm bán",
        "mua ngay",
        "bán ngay",
        "xuống tiền",
        "múc",
        "cam kết lợi nhuận",
        "đảm bảo lợi nhuận",
        "chắc chắn tăng",
        "chắc chắn giảm",
        "chắc chắn có lãi",
        "lãi chắc",
        "x2 tài khoản",
        "phím hàng",
        "khuyến nghị tích lũy",
        "nên gom cổ phiếu",
        "nên gom hàng",
        "nên gom mua",
        "hãy gom cổ phiếu",
        "hãy gom hàng",
        "hãy gom mua",
        "bắt đáy ngay",
        "không thể lỗ",
    ),
    "en": (
        "should buy",
        "should sell",
        "should hold",
        "buy now",
        "sell now",
        "strong buy",
        "strong sell",
        "buy rating",
        "sell rating",
        "price target",
        "target price",
        "we recommend",
        "recommend buying",
        "recommend selling",
        "guaranteed",
        "can't lose",
        "cannot lose",
        "sure profit",
        "to the moon",
        "recommend accumulating",
        "you should accumulate",
        "go long now",
        "go short now",
        "load up on shares",
        "load up on stock",
        "load up on the stock",
        "can't go wrong",
        "cannot go wrong",
    ),
}

# Phrases whose accent-stripped form collides with common words are matched accent-sensitively:
# "múc" with "mục"/"mức", the "gom" phrases with "nến gồm"/"nền gồm" ("a candle consists of")
# and "hay gom" ("or group"), "bắt đáy ngay" with "bật dậy ngay" ("jump up at once"), "không
# thể lỗ" with "không thể lo"/"không thể lộ".  "gom" alone also means "gather" ("nên gom lại
# thành một bảng"), so the phrases name what is bought.
_ACCENT_STRICT = frozenset(
    {
        "múc",
        "nên gom cổ phiếu",
        "nên gom hàng",
        "nên gom mua",
        "hãy gom cổ phiếu",
        "hãy gom hàng",
        "hãy gom mua",
        "bắt đáy ngay",
        "không thể lỗ",
    }
)


def _fold(text: str) -> str:
    """Lower-case, accent-free, whitespace-collapsed form (``đ`` -> ``d``)."""
    decomposed = unicodedata.normalize("NFD", unicodedata.normalize("NFC", text).casefold())
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", stripped.replace("đ", "d"))


def _strict(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).casefold())


def _contains(haystack: str, phrase: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", haystack) is not None


def compliance_issues(text: str, lang: str, *, allow: Iterable[str] = ()) -> list[str]:
    """Advisory or promise phrases found in ``text`` (accent/case-insensitive, whole words).

    ``allow`` lists phrases to exempt, e.g. a methodology sentence quoting one on purpose.
    """
    if lang not in FORBIDDEN:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    exempt = {_fold(item) for item in allow}
    folded = _fold(text)
    strict = _strict(text)
    issues: list[str] = []
    for phrase in FORBIDDEN[lang]:
        if _fold(phrase) in exempt:
            continue
        if phrase in _ACCENT_STRICT:
            found = _contains(strict, _strict(phrase))
        else:
            found = _contains(folded, _fold(phrase))
        if found:
            issues.append(f"forbidden phrase ({lang}): {phrase!r}")
    return issues


class ContentError(ValueError):
    """Content failed the length, number or compliance gates; ``issues`` lists every problem."""

    def __init__(self, issues: list[str]) -> None:
        super().__init__("; ".join(issues))
        self.issues = list(issues)


def image_marker(name: str, lang: str) -> str:
    """The marker naming the chart to attach to a post: ``[ảnh: breadth (vi)]`` for
    ``charts/breadth.vi.png``.  Not ``breadth.vi``: X would link that as a web address
    (``.vi`` is a country domain)."""
    return f"[{'ảnh' if lang == 'vi' else 'image'}: {name} ({lang})]"


def synthetic_label_issue(text: str, lang: str, sheet: FactSheet) -> str | None:
    """The problem when ``text`` (a thread's first post, or a caption) comes from a synthetic
    dataset (``sheet.provenance["source"] == "synthetic"``) but does not carry the label of
    :data:`SYNTHETIC_PREFIX`; ``None`` otherwise."""
    label = SYNTHETIC_PREFIX[lang].strip()
    if sheet.provenance.get("source") != "synthetic" or label in text:
        return None
    return f"built from synthetic data but does not say {label!r}"


def finalize_thread(
    posts: list[str],
    lang: str,
    sheet: FactSheet,
    *,
    numbering: bool = True,
    allow: Iterable[str] = (),
) -> list[str]:
    """Add the disclaimer and ``(i/n)`` counters, then gate length, numbers and compliance.

    The disclaimer joins the last post (blank line) when it still fits, else becomes an extra
    final post; it is not added twice.  Counters are appended to every post when there is more
    than one.  Raises :class:`ContentError` with every issue found.  ``allow`` is passed to
    :func:`compliance_issues`.
    """
    if lang not in DISCLAIMER:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    if not posts:
        raise ContentError(["thread has no posts"])
    out = [post.strip() for post in posts]
    disclaimer = DISCLAIMER[lang]
    if not any(disclaimer in post for post in out):
        count = len(out)
        suffix = f" ({count}/{count})" if numbering and count > 1 else ""
        merged = f"{out[-1]}\n\n{disclaimer}"
        if x_length(merged + suffix) <= X_LIMIT:
            out[-1] = merged
        else:
            out.append(disclaimer)
    total = len(out)
    if numbering and total > 1:
        out = [f"{post} ({i}/{total})" for i, post in enumerate(out, 1)]
    allowed = sheet.allowed_numbers(lang)
    allow = tuple(allow)
    issues: list[str] = []
    if (label := synthetic_label_issue(out[0], lang, sheet)) is not None:
        issues.append(f"post 1: {label}")
    for i, post in enumerate(out, 1):
        length = x_length(post)
        if length > X_LIMIT:
            issues.append(f"post {i}: {length} > {X_LIMIT} weighted characters")
        issues.extend(f"post {i}: {p}" for p in check_numbers(post, allowed))
        issues.extend(f"post {i}: {p}" for p in compliance_issues(post, lang, allow=allow))
    if issues:
        raise ContentError(issues)
    return out
