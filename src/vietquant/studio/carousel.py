"""TikTok photo-mode carousels: slide + caption containers and their gates.

A :class:`Carousel` holds 1..35 JPEG slides of exactly 1080x1920 (9:16), a title (<= 90 UTF-16
units) and a description (<= 4000 UTF-16 units).  ``Slide.text`` lists every word and number
visible on the slide so the same number-provenance and compliance gates as for posts can run on
images.  Image bytes are never decoded here: dimensions come from the JPEG SOF header (stdlib).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from vietquant.studio.facts import FactSheet
from vietquant.studio.textcheck import (
    DISCLAIMER,
    ContentError,
    check_numbers,
    compliance_issues,
    synthetic_label_issue,
)

TITLE_LIMIT = 90
DESCRIPTION_LIMIT = 4000
MAX_SLIDES = 35
SLIDE_SIZE = (1080, 1920)

_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class Slide:
    name: str
    image: bytes
    text: str  # every word/number visible on the slide (for checks)


@dataclass(frozen=True)
class Carousel:
    lang: str
    title: str
    description: str
    slides: tuple[Slide, ...]


def utf16_len(text: str) -> int:
    """Length of ``text`` in UTF-16 code units (how TikTok counts)."""
    return len(text.encode("utf-16-le")) // 2


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """``(width, height)`` from the first SOF marker of a JPEG, or None if not a readable JPEG."""
    if data[:2] != b"\xff\xd8":
        return None
    pos = 2
    n = len(data)
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            return None
        marker = data[pos + 1]
        if marker == 0xFF:  # fill byte
            pos += 1
            continue
        if marker in (0x01, *range(0xD0, 0xDA)):  # standalone markers (no length)
            pos += 2
            continue
        length = int.from_bytes(data[pos + 2 : pos + 4], "big")
        if length < 2:
            return None
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if length < 8 or pos + 9 > n:
                return None
            height = int.from_bytes(data[pos + 5 : pos + 7], "big")
            width = int.from_bytes(data[pos + 7 : pos + 9], "big")
            return width, height
        if marker == 0xDA:  # start of scan before any frame header
            return None
        pos += 2 + length
    return None


def check_name(name: str) -> str | None:
    """Problem with a slide name (it becomes part of a file name), else None."""
    return None if _NAME.match(name) else f"slide name {name!r} must match [A-Za-z0-9_-]+"


def check_image(label: str, image: bytes) -> list[str]:
    size = jpeg_size(image)
    if size is None:
        return [f"{label}: not a readable JPEG"]
    if size != SLIDE_SIZE:
        return [f"{label}: {size[0]}x{size[1]} is not {SLIDE_SIZE[0]}x{SLIDE_SIZE[1]}"]
    return []


def check_slide_text(label: str, text: str, lang: str, sheet: FactSheet) -> list[str]:
    found = [*check_numbers(text, sheet.allowed_numbers(lang)), *compliance_issues(text, lang)]
    return [f"{label}: {issue}" for issue in found]


def check_caption(
    title: str,
    description: str,
    lang: str,
    sheet: FactSheet,
    *,
    allow: Iterable[str] = (),
) -> list[str]:
    """Limit, number, compliance and disclaimer problems of a caption."""
    issues: list[str] = []
    if "\n" in title:
        issues.append("title must be a single line")
    size = utf16_len(title)
    if not title.strip():
        issues.append("title is empty")
    if size > TITLE_LIMIT:
        issues.append(f"title: {size} > {TITLE_LIMIT} UTF-16 units")
    size = utf16_len(description)
    if size > DESCRIPTION_LIMIT:
        issues.append(f"description: {size} > {DESCRIPTION_LIMIT} UTF-16 units")
    if DISCLAIMER[lang] not in description:
        issues.append("description lacks the disclaimer")
    text = f"{title}\n{description}"
    if (label := synthetic_label_issue(text, lang, sheet)) is not None:
        issues.append(label)
    issues.extend(check_numbers(text, sheet.allowed_numbers(lang)))
    issues.extend(compliance_issues(text, lang, allow=allow))
    return issues


def finalize_caption(
    title: str,
    description: str,
    lang: str,
    sheet: FactSheet,
    *,
    hashtags: Sequence[str] = (),
    allow: Iterable[str] = (),
) -> tuple[str, str]:
    """Normalise (NFC), append disclaimer and hashtags, then gate the caption.

    Hashtags must start with ``#``, contain no digits and no forbidden phrases.  Raises
    :class:`ContentError` listing every problem.
    """
    if lang not in DISCLAIMER:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    title = unicodedata.normalize("NFC", title).strip()
    description = unicodedata.normalize("NFC", description).strip()
    tags = [unicodedata.normalize("NFC", tag).strip() for tag in hashtags]
    issues: list[str] = []
    for tag in tags:
        if not tag.startswith("#") or len(tag) < 2 or re.search(r"[\s#]", tag[1:]):
            issues.append(f"hashtag {tag!r} must be '#' followed by one word")
        if re.search(r"\d", tag):
            issues.append(f"hashtag {tag!r} contains a digit")
        issues.extend(f"hashtag {tag!r}: {p}" for p in compliance_issues(tag, lang, allow=allow))
    disclaimer = DISCLAIMER[lang]
    if disclaimer not in description:
        description = f"{description}\n\n{disclaimer}" if description else disclaimer
    if tags:
        description = f"{description}\n\n{' '.join(tags)}"
    issues.extend(check_caption(title, description, lang, sheet, allow=allow))
    if issues:
        raise ContentError(list(dict.fromkeys(issues)))
    return title, description


def check_carousel(c: Carousel, sheet: FactSheet) -> list[str]:
    """Every problem of a carousel (``[]`` = OK)."""
    if c.lang not in DISCLAIMER:
        return [f"unsupported language {c.lang!r}"]
    problems: list[str] = []
    if not 1 <= len(c.slides) <= MAX_SLIDES:
        problems.append(f"slide count {len(c.slides)} not in 1..{MAX_SLIDES}")
    seen: set[str] = set()
    for i, slide in enumerate(c.slides, 1):
        label = f"slide {i} ({slide.name})"
        if (issue := check_name(slide.name)) is not None:
            problems.append(f"{label}: {issue}")
        if slide.name in seen:
            problems.append(f"{label}: duplicate slide name")
        seen.add(slide.name)
        problems.extend(check_image(label, slide.image))
        problems.extend(check_slide_text(label, slide.text, c.lang, sheet))
    problems.extend(f"caption: {p}" for p in check_caption(c.title, c.description, c.lang, sheet))
    return problems
