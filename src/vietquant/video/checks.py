"""Text and provenance checks for a storyboard: what the video says, not how it looks.

:func:`check_text` audits a :class:`~vietquant.video.storyboard.Storyboard` and returns a list of
:class:`~vietquant.video.storyboard.Issue` (an ``error`` blocks a render, a ``warning`` is
reported), each with a concrete ``fix``.  Codes:

``advice`` (error)
    buy/sell/hold advice or a profit promise in any headline, narration or on-screen text, via
    :func:`vietquant.studio.textcheck.compliance_issues`.
``unsourced_number`` (error)
    a number in any on-screen text or narration that is not a formatted storyboard fact
    (:func:`vietquant.studio.textcheck.check_numbers` against a
    :class:`~vietquant.studio.facts.FactSheet` built from the facts).
``unknown_fact`` / ``fact_mismatch`` (error)
    a scene cites a fact key that does not exist, or shows a value that is not that fact.
``missing_disclaimer`` (error)
    no outro scene carries the language's :data:`~vietquant.studio.textcheck.DISCLAIMER`.
``missing_source`` (error)
    a scene cites a source the sources scene does not list, a news item has no source, or a
    fact or listed source is not in the storyboard's sources.
``reading_speed`` (error over 10 % too long, else warning)
    the estimated voice-over is longer than the scene.
``caption_speed`` (warning)
    a caption cue needs more than 17 characters per second.
``duration_platform`` (error)
    the video is longer than the platform accepts.
``headline_length`` / ``headline_style`` (warning)
    a headline is over 60 characters (landscape) or 42 (other canvases); an exclamation mark or
    an emoji in a headline.
``causal_claim`` (warning)
    causal wording (``vì``, ``do``, ``because``, ``caused``, ``due to``, ``triggered`` ...).  A
    move that coincided with a news item may be reported, never explained.
``hook_length`` / ``scene_count`` (warning)
    on short-video platforms the first scene lasts more than 3 s, or there are over 12 scenes.
``duration_template`` (warning)
    the length is more than 10 % outside the template's range recorded in ``meta``.

Honest limits: checks are textual.  A number that equals a formatted fact passes even when the
sentence around it is wrong; the phrase lists catch common advisory and causal wording in
Vietnamese and English, not every way of saying it; a clean result is not legal advice.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from vietquant.studio.facts import FactSheet, format_value
from vietquant.studio.textcheck import DISCLAIMER, check_numbers, compliance_issues
from vietquant.video.narration import captions, estimate_seconds, onscreen_strings
from vietquant.video.plan import SHORT_PLATFORMS, TEMPLATES, headline_limit
from vietquant.video.storyboard import PLATFORMS, Issue, Scene, Storyboard

__all__ = ["CAPTION_CHARS_PER_SECOND", "check_text"]

#: caption speed target in characters per second
CAPTION_CHARS_PER_SECOND = 17.0
_HOOK_SECONDS = 3.0
_MAX_SHORT_SCENES = 12

_CAUSAL = {
    "vi": (
        "vì",
        "bởi vì",
        "bởi",
        "do đó",
        "do vậy",
        "do",
        "nhờ",
        "khiến",
        "gây ra",
        "dẫn đến",
        "kéo theo",
        "làm cho",
    ),
    "en": (
        "because",
        "caused",
        "causes",
        "causing",
        "due to",
        "owing to",
        "triggered",
        "triggers",
        "driven by",
        "led to",
        "leads to",
        "thanks to",
        "as a result",
        "resulted from",
    ),
}
_CAUSAL_RE = {
    lang: re.compile(
        r"(?<!\w)(?:"
        + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
        + r")(?!\w)",
        re.IGNORECASE,
    )
    for lang, words in _CAUSAL.items()
}


def _emoji(text: str) -> bool:
    return any(
        ord(c) >= 0x1F000 or 0x2600 <= ord(c) <= 0x27BF or 0x2B00 <= ord(c) <= 0x2BFF for c in text
    )


def _sheet(storyboard: Storyboard) -> FactSheet:
    sheet = FactSheet("video", storyboard.as_of, storyboard.title, storyboard.title)
    for fact in storyboard.facts:
        sheet.add(fact.key, fact.value, fact.kind, decimals=fact.decimals)
    return sheet


def _strings(scene: Scene) -> list[str]:
    found = onscreen_strings(scene)
    if scene.narration.strip():
        found.append(scene.narration)
    return found


def _items(scene: Scene) -> list[Any]:
    items = scene.data.get("items")
    return list(items) if isinstance(items, list | tuple) else []


def check_text(storyboard: Storyboard) -> list[Issue]:
    """Audit what ``storyboard`` says; deterministic, no I/O.  See the module docstring."""
    sb = storyboard
    lang = sb.lang
    issues: list[Issue] = []
    sheet = _sheet(sb)
    allowed = sheet.allowed_numbers(lang)
    fact_by_key = {f.key: f for f in sb.facts}
    source_ids = {s.id for s in sb.sources}
    limit = headline_limit(sb.format)

    def add(code: str, severity: str, message: str, fix: str, scene: str | None = None) -> None:
        issues.append(Issue(code, severity, message, fix, scene))

    # ---- facts and the storyboard's own sources
    for fact in sb.facts:
        if fact.source and fact.source not in source_ids:
            add(
                "missing_source",
                "error",
                f"fact {fact.key!r} cites source {fact.source!r}, which is not in sources",
                "add the source to the storyboard sources or clear the fact's source",
            )

    # ---- per scene
    for scene in sb.scenes:
        seen: set[tuple[str, str]] = set()
        for text in _strings(scene):
            for problem in check_numbers(text, allowed):
                token = problem.rsplit(": ", 1)[-1]
                if ("number", token) in seen:
                    continue
                seen.add(("number", token))
                add(
                    "unsourced_number",
                    "error",
                    f"{token!r} is not a formatted fact ({scene.id}: {text[:60]!r})",
                    "write the figure from a fact exactly as formatted, or add a fact with its "
                    "value and source",
                    scene.id,
                )
            for problem in compliance_issues(text, lang):
                if ("advice", problem) in seen:
                    continue
                seen.add(("advice", problem))
                add(
                    "advice",
                    "error",
                    f"{problem} in scene {scene.id}",
                    "rewrite as a description of past data; never say what to buy, sell or hold "
                    "or promise a result",
                    scene.id,
                )
            for match in _CAUSAL_RE[lang].finditer(unicodedata.normalize("NFC", text)):
                word = match.group().casefold()
                if ("causal", word) in seen:
                    continue
                seen.add(("causal", word))
                add(
                    "causal_claim",
                    "warning",
                    f"causal wording {word!r} in scene {scene.id}",
                    "say the move coincided with the news (cùng lúc với / coincided with) "
                    "instead of explaining it",
                    scene.id,
                )
        # headline
        head = scene.headline
        if len(head) > limit:
            add(
                "headline_length",
                "warning",
                f"headline has {len(head)} characters; the limit for {sb.format} is {limit}",
                "shorten it to the one takeaway",
                scene.id,
            )
        if "!" in head or _emoji(head):
            add(
                "headline_style",
                "warning",
                "headline contains an exclamation mark or an emoji",
                "state the takeaway plainly, without emphasis marks or emoji",
                scene.id,
            )
        # voice-over fits the scene
        if scene.narration.strip():
            spoken_seconds = estimate_seconds(scene.narration, lang)
            if spoken_seconds > scene.duration:
                severe = spoken_seconds > scene.duration * 1.1
                add(
                    "reading_speed",
                    "error" if severe else "warning",
                    f"voice-over needs about {spoken_seconds:.1f} s but the scene lasts "
                    f"{scene.duration:.1f} s",
                    f"set the duration to at least {spoken_seconds + 0.6:.1f} s or shorten the "
                    "narration",
                    scene.id,
                )
        # facts cited by kpi items
        if scene.kind == "kpi":
            for item in _items(scene):
                if not isinstance(item, dict) or "fact" not in item:
                    continue
                key = item["fact"]
                fact = fact_by_key.get(key)
                if fact is None:
                    add(
                        "unknown_fact",
                        "error",
                        f"kpi item cites fact {key!r}, which does not exist",
                        "use a key from the storyboard facts",
                        scene.id,
                    )
                    continue
                if fact.value is None or fact.kind in ("text", "date"):
                    continue
                forms = {
                    format_value(v, fact.kind, lang, decimals=fact.decimals, signed=s)
                    for v in (fact.value, abs(float(fact.value)))
                    for s in (False, True)
                }
                if not any(form in str(item.get("value", "")) for form in forms):
                    add(
                        "fact_mismatch",
                        "error",
                        f"kpi value {item.get('value')!r} is not fact {key!r} ({sorted(forms)[0]})",
                        "show the fact exactly as formatted",
                        scene.id,
                    )
        # news items cite a source
        if scene.kind == "news":
            if not scene.sources:
                add(
                    "missing_source",
                    "error",
                    "news scene lists no sources",
                    "add the news publishers' ids to the scene sources",
                    scene.id,
                )
            for i, item in enumerate(_items(scene)):
                if not isinstance(item, dict) or not str(item.get("source", "")).strip():
                    add(
                        "missing_source",
                        "error",
                        f"news item {i + 1} has no source",
                        "name the publisher in the item's source",
                        scene.id,
                    )

    # ---- sources scene lists everything referenced
    listed: set[str] = set()
    has_sources_scene = False
    for scene in sb.scenes:
        if scene.kind == "sources":
            has_sources_scene = True
            for item in scene.data.get("items", []):
                listed.add(str(item))
                if str(item) not in source_ids:
                    add(
                        "missing_source",
                        "error",
                        f"sources scene lists {item!r}, which is not in sources",
                        "list only ids from the storyboard sources",
                        scene.id,
                    )
    referenced = {s for scene in sb.scenes if scene.kind != "sources" for s in scene.sources}
    missing = sorted(referenced - listed)
    if missing:
        add(
            "missing_source",
            "error",
            "no sources scene lists " + ", ".join(missing)
            if not has_sources_scene
            else "the sources scene does not list " + ", ".join(missing),
            "add a sources scene that lists every source the scenes cite",
        )

    # ---- disclaimer
    disclaimer = DISCLAIMER[lang]
    outros = [s for s in sb.scenes if s.kind == "outro"]
    if not outros:
        add(
            "missing_disclaimer",
            "error",
            "the storyboard has no outro scene",
            f"end with an outro scene whose disclaimer is {disclaimer!r}",
        )
    for scene in outros:
        if disclaimer not in str(scene.data.get("disclaimer", "")):
            add(
                "missing_disclaimer",
                "error",
                "the outro scene does not carry the disclaimer",
                f"set data.disclaimer to {disclaimer!r}",
                scene.id,
            )

    # ---- whole video
    platform_max = float(PLATFORMS[sb.platform]["max_seconds"])
    if sb.duration > platform_max:
        add(
            "duration_platform",
            "error",
            f"the video lasts {sb.duration:.1f} s; {sb.platform} accepts {platform_max:g} s",
            "drop optional scenes or pick a longer-form platform",
        )
    if sb.platform in SHORT_PLATFORMS:
        if sb.scenes[0].duration > _HOOK_SECONDS:
            add(
                "hook_length",
                "warning",
                f"the first scene lasts {sb.scenes[0].duration:.1f} s; short-video viewers "
                f"decide within {_HOOK_SECONDS:g} s",
                "cut the opening to one short line and the takeaway headline",
                sb.scenes[0].id,
            )
        if len(sb.scenes) > _MAX_SHORT_SCENES:
            add(
                "scene_count",
                "warning",
                f"{len(sb.scenes)} scenes for a short video; more than {_MAX_SHORT_SCENES} feels "
                "rushed",
                "drop the least important scenes",
            )
    template = TEMPLATES.get(str(sb.meta.get("template", "")))
    if template is not None and not (
        template.min_seconds * 0.9 <= sb.duration <= template.max_seconds * 1.1
    ):
        add(
            "duration_template",
            "warning",
            f"{sb.duration:.1f} s is outside the {template.name} range "
            f"{template.min_seconds:g}-{template.max_seconds:g} s",
            "add data for more scenes, or pick the template that matches the length",
        )

    # ---- captions
    starts: list[tuple[float, float, str]] = []
    clock = 0.0
    for scene in sb.scenes:
        starts.append((clock, clock + scene.duration, scene.id))
        clock += scene.duration
    for cue in captions(sb):
        length = len(cue.text.replace("\n", " "))
        speed = length / max(cue.end - cue.start, 1e-6)
        if speed > CAPTION_CHARS_PER_SECOND:
            owner = next((sid for a, b, sid in starts if a <= cue.start < b), None)
            add(
                "caption_speed",
                "warning",
                f"caption {cue.text.replace(chr(10), ' ')[:40]!r} needs {speed:.0f} characters "
                f"per second (target {CAPTION_CHARS_PER_SECOND:g})",
                "lengthen the scene or shorten its narration",
                owner,
            )
    return issues
