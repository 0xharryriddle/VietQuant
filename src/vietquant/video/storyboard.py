"""The storyboard: the one document every video stage reads and writes.

A :class:`Storyboard` is the contract between the stages of :mod:`vietquant.video`:

* ``analyze`` turns an agent's brief (series, news, notes) into facts and ranked insights;
* ``plan`` turns those into a storyboard of typed scenes with narration and on-screen text;
* ``checks`` and ``layout`` audit it (numbers, wording, reading speed, fit, contrast, safe zones);
* ``render`` draws every scene as SVG/PNG frames and writes captions, a voice-over script, a
  preview player and an encode plan.

An agent may edit the JSON between any two stages: :func:`parse_storyboard` validates strictly
and raises :class:`VideoError` naming the field, never substituting a default the caller did not
ask for.  Facts reuse the kinds of :mod:`vietquant.studio.facts`, so every figure on screen or in
the narration can be traced to a fact and formatted identically in Vietnamese and English.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from vietquant.studio.facts import KINDS, LANGS

__all__ = [
    "FORMATS",
    "PLATFORMS",
    "SCENE_KINDS",
    "THEMES",
    "Fact",
    "Issue",
    "Scene",
    "Source",
    "Storyboard",
    "VideoError",
    "parse_storyboard",
]

VERSION = 1

#: canvas name -> (width, height) in pixels
FORMATS: dict[str, tuple[int, int]] = {
    "landscape": (1920, 1080),
    "portrait": (1080, 1920),
    "square": (1080, 1080),
    "feed": (1080, 1350),
}

#: platform -> allowed formats and the longest duration in seconds it accepts for this use
PLATFORMS: dict[str, dict[str, Any]] = {
    "youtube": {"formats": ("landscape",), "max_seconds": 1800.0},
    "shorts": {"formats": ("portrait",), "max_seconds": 180.0},
    "tiktok": {"formats": ("portrait",), "max_seconds": 600.0},
    "reels": {"formats": ("portrait", "feed"), "max_seconds": 180.0},
    "x": {"formats": ("landscape", "square", "feed"), "max_seconds": 140.0},
    "generic": {"formats": tuple(FORMATS), "max_seconds": 3600.0},
}

THEMES = ("dark", "light")

#: scene kind -> required keys of ``Scene.data`` (optional keys are documented per kind)
SCENE_KINDS: dict[str, tuple[str, ...]] = {
    "title": (),  # optional: kicker, subtitle, date
    "kpi": ("items",),  # items: [{label, value, fact?, delta?, direction?, context?}] 1..3
    "line": ("series",),  # series: [{name, x, y, role?}]; optional: unit, annotations, baseline
    "bars": ("items",),  # items: [{label, value, display}]; optional: unit, highlight
    "news": ("items",),  # items: [{headline, source, published?, summary?, move?}] 1..3
    "timeline": ("events",),  # events: [{date, label, detail?}] 2..8
    "table": ("columns", "rows"),  # columns: [{label, align}], rows: [[cell, ...]]
    "callout": ("text",),  # optional: attribution
    "compare": ("left", "right"),  # each {label, value, caption?}
    "heatmap": ("labels", "matrix"),  # optional: scale ("corr" | "diverging")
    "sources": ("items",),  # items: source ids
    "outro": ("disclaimer",),  # optional: credit
}

_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_MAX_SCENES = 60
_MAX_TEXT = 4000


class VideoError(ValueError):
    """A brief, storyboard or render request is invalid; the message names the field."""


@dataclass(frozen=True)
class Fact:
    """One number or label the video may show or say (kinds of :mod:`vietquant.studio.facts`)."""

    key: str
    value: float | int | str | None
    kind: str
    label: str = ""
    decimals: int = 2
    source: str = ""  # Source.id the value comes from, "" for computed by VietQuant


@dataclass(frozen=True)
class Source:
    """Where data or a news item came from; shown on the sources scene."""

    id: str
    name: str
    url: str = ""
    published: str = ""  # ISO date or datetime as given by the agent
    accessed: str = ""


@dataclass(frozen=True)
class Scene:
    """One shot.  ``narration`` is spoken; ``headline`` is the on-screen takeaway title."""

    id: str
    kind: str
    duration: float
    headline: str = ""
    narration: str = ""
    data: Mapping[str, Any] = field(default_factory=dict)
    sources: tuple[str, ...] = ()
    builds: int = 1  # reveal steps inside the scene (1 = static)
    notes: str = ""  # production notes for the editor; never shown


@dataclass(frozen=True)
class Issue:
    """One audit finding.  ``error`` blocks a render; ``warning`` is reported."""

    code: str
    severity: str
    message: str
    fix: str = ""
    scene: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "scene": self.scene,
            "message": self.message,
            "fix": self.fix,
        }


@dataclass(frozen=True)
class Storyboard:
    title: str
    lang: str
    format: str
    platform: str
    theme: str
    as_of: date
    scenes: tuple[Scene, ...]
    facts: tuple[Fact, ...] = ()
    sources: tuple[Source, ...] = ()
    fps: int = 30
    meta: Mapping[str, Any] = field(default_factory=dict)
    version: int = VERSION

    @property
    def size(self) -> tuple[int, int]:
        return FORMATS[self.format]

    @property
    def duration(self) -> float:
        return round(sum(scene.duration for scene in self.scenes), 3)

    def fact(self, key: str) -> Fact:
        for item in self.facts:
            if item.key == key:
                return item
        raise VideoError(f"unknown fact {key!r}")

    def source(self, source_id: str) -> Source:
        for item in self.sources:
            if item.id == source_id:
                return item
        raise VideoError(f"unknown source {source_id!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "title": self.title,
            "lang": self.lang,
            "format": self.format,
            "platform": self.platform,
            "theme": self.theme,
            "fps": self.fps,
            "as_of": self.as_of.isoformat(),
            "facts": [
                {
                    "key": f.key,
                    "value": f.value,
                    "kind": f.kind,
                    "label": f.label,
                    "decimals": f.decimals,
                    "source": f.source,
                }
                for f in self.facts
            ],
            "sources": [
                {
                    "id": s.id,
                    "name": s.name,
                    "url": s.url,
                    "published": s.published,
                    "accessed": s.accessed,
                }
                for s in self.sources
            ],
            "scenes": [
                {
                    "id": s.id,
                    "kind": s.kind,
                    "duration": s.duration,
                    "headline": s.headline,
                    "narration": s.narration,
                    "data": _plain(s.data),
                    "sources": list(s.sources),
                    "builds": s.builds,
                    "notes": s.notes,
                }
                for s in self.scenes
            ],
            "meta": _plain(self.meta),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"

    def sha256(self) -> str:
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# --------------------------------------------------------------------------- parsing


def _get(obj: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in obj:
        raise VideoError(f"{where}: missing required field {key!r}")
    return obj[key]


def _text(value: Any, where: str, *, empty: bool = True, limit: int = _MAX_TEXT) -> str:
    if not isinstance(value, str):
        raise VideoError(f"{where}: expected text, got {type(value).__name__}")
    if not empty and not value.strip():
        raise VideoError(f"{where}: must not be empty")
    if len(value) > limit:
        raise VideoError(f"{where}: longer than {limit} characters")
    return value


def _choice(value: Any, options: Sequence[str], where: str) -> str:
    if value not in options:
        raise VideoError(f"{where}: {value!r} is not one of {', '.join(options)}")
    return value


def _ident(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _ID.match(value):
        raise VideoError(f"{where}: {value!r} must match {_ID.pattern} (lower-case id)")
    return value


def _keys(obj: Any, allowed: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise VideoError(f"{where}: expected an object")
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise VideoError(f"{where}: unknown field(s) {', '.join(unknown)}")
    return obj


def _fact(raw: Any, i: int) -> Fact:
    where = f"facts[{i}]"
    obj = _keys(raw, {"key", "value", "kind", "label", "decimals", "source"}, where)
    kind = _choice(_get(obj, "kind", where), KINDS, f"{where}.kind")
    value = _get(obj, "value", where)
    if kind in ("text", "date"):
        if value is not None and not isinstance(value, str):
            raise VideoError(f"{where}.value: {kind} facts hold text")
        if kind == "date" and isinstance(value, str):
            try:
                date.fromisoformat(value)
            except ValueError:
                raise VideoError(f"{where}.value: {value!r} is not an ISO date") from None
    elif value is not None and (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(float(value))
    ):
        raise VideoError(f"{where}.value: {kind} facts hold a finite number or null")
    decimals = obj.get("decimals", 2)
    if isinstance(decimals, bool) or not isinstance(decimals, int) or not 0 <= decimals <= 6:
        raise VideoError(f"{where}.decimals: whole number from 0 to 6")
    return Fact(
        key=_ident(_get(obj, "key", where), f"{where}.key"),
        value=value,
        kind=kind,
        label=_text(obj.get("label", ""), f"{where}.label", limit=200),
        decimals=decimals,
        source=_text(obj.get("source", ""), f"{where}.source", limit=48),
    )


def _source(raw: Any, i: int) -> Source:
    where = f"sources[{i}]"
    obj = _keys(raw, {"id", "name", "url", "published", "accessed"}, where)
    url = _text(obj.get("url", ""), f"{where}.url", limit=2000)
    if url and not url.startswith(("https://", "http://")):
        raise VideoError(f"{where}.url: must start with https:// or http://")
    return Source(
        id=_ident(_get(obj, "id", where), f"{where}.id"),
        name=_text(_get(obj, "name", where), f"{where}.name", empty=False, limit=200),
        url=url,
        published=_text(obj.get("published", ""), f"{where}.published", limit=40),
        accessed=_text(obj.get("accessed", ""), f"{where}.accessed", limit=40),
    )


def _scene(raw: Any, i: int) -> Scene:
    where = f"scenes[{i}]"
    obj = _keys(
        raw,
        {"id", "kind", "duration", "headline", "narration", "data", "sources", "builds", "notes"},
        where,
    )
    kind = _choice(_get(obj, "kind", where), tuple(SCENE_KINDS), f"{where}.kind")
    duration = _get(obj, "duration", where)
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int | float)
        or not (math.isfinite(duration) and 0.5 <= duration <= 600)
    ):
        raise VideoError(f"{where}.duration: seconds from 0.5 to 600")
    data = obj.get("data", {})
    if not isinstance(data, Mapping):
        raise VideoError(f"{where}.data: expected an object")
    missing = [key for key in SCENE_KINDS[kind] if key not in data]
    if missing:
        raise VideoError(f"{where}.data: a {kind} scene needs {', '.join(missing)}")
    sources = obj.get("sources", [])
    if not isinstance(sources, list):
        raise VideoError(f"{where}.sources: expected a list of source ids")
    builds = obj.get("builds", 1)
    if isinstance(builds, bool) or not isinstance(builds, int) or not 1 <= builds <= 8:
        raise VideoError(f"{where}.builds: whole number from 1 to 8")
    try:
        json.dumps(data, allow_nan=False)
    except ValueError:
        raise VideoError(f"{where}.data: NaN or infinity is not allowed; use null") from None
    return Scene(
        id=_ident(_get(obj, "id", where), f"{where}.id"),
        kind=kind,
        duration=float(duration),
        headline=_text(obj.get("headline", ""), f"{where}.headline", limit=200),
        narration=_text(obj.get("narration", ""), f"{where}.narration"),
        data=data,
        sources=tuple(_ident(s, f"{where}.sources") for s in sources),
        builds=builds,
        notes=_text(obj.get("notes", ""), f"{where}.notes"),
    )


def parse_storyboard(obj: Any) -> Storyboard:
    """Validate a storyboard dict (as written by :meth:`Storyboard.to_dict`)."""
    top = _keys(
        obj,
        {
            "version",
            "title",
            "lang",
            "format",
            "platform",
            "theme",
            "fps",
            "as_of",
            "facts",
            "sources",
            "scenes",
            "meta",
        },
        "storyboard",
    )
    version = top.get("version", VERSION)
    if version != VERSION:
        raise VideoError(f"storyboard.version: only version {VERSION} is supported")
    fps = top.get("fps", 30)
    if fps not in (24, 25, 30, 50, 60):
        raise VideoError("storyboard.fps: one of 24, 25, 30, 50, 60")
    as_of_text = _text(_get(top, "as_of", "storyboard"), "storyboard.as_of")
    try:
        as_of = date.fromisoformat(as_of_text)
    except ValueError:
        raise VideoError("storyboard.as_of: ISO date such as 2026-12-03") from None
    fmt = _choice(_get(top, "format", "storyboard"), tuple(FORMATS), "storyboard.format")
    platform = _choice(_get(top, "platform", "storyboard"), tuple(PLATFORMS), "storyboard.platform")
    if fmt not in PLATFORMS[platform]["formats"]:
        allowed = ", ".join(PLATFORMS[platform]["formats"])
        raise VideoError(f"storyboard.format: {platform} takes {allowed}, not {fmt}")
    raw_scenes = _get(top, "scenes", "storyboard")
    if not isinstance(raw_scenes, list) or not 1 <= len(raw_scenes) <= _MAX_SCENES:
        raise VideoError(f"storyboard.scenes: a list of 1 to {_MAX_SCENES} scenes")
    facts = tuple(_fact(raw, i) for i, raw in enumerate(_list(top.get("facts", []), "facts")))
    sources = tuple(
        _source(raw, i) for i, raw in enumerate(_list(top.get("sources", []), "sources"))
    )
    scenes = tuple(_scene(raw, i) for i, raw in enumerate(raw_scenes))
    for label, ids in (
        ("fact", [f.key for f in facts]),
        ("source", [s.id for s in sources]),
        ("scene", [s.id for s in scenes]),
    ):
        dupes = sorted({x for x in ids if ids.count(x) > 1})
        if dupes:
            raise VideoError(f"storyboard: duplicate {label} id(s) {', '.join(dupes)}")
    known = {s.id for s in sources}
    for scene in scenes:
        unknown = [s for s in scene.sources if s not in known]
        if unknown:
            raise VideoError(f"scene {scene.id}: unknown source id(s) {', '.join(unknown)}")
    meta = top.get("meta", {})
    if not isinstance(meta, Mapping):
        raise VideoError("storyboard.meta: expected an object")
    return Storyboard(
        title=_text(_get(top, "title", "storyboard"), "storyboard.title", empty=False, limit=200),
        lang=_choice(_get(top, "lang", "storyboard"), LANGS, "storyboard.lang"),
        format=fmt,
        platform=platform,
        theme=_choice(top.get("theme", "dark"), THEMES, "storyboard.theme"),
        as_of=as_of,
        scenes=scenes,
        facts=facts,
        sources=sources,
        fps=fps,
        meta=meta,
    )


def _list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise VideoError(f"storyboard.{where}: expected a list")
    return value
