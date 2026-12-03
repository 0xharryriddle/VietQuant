"""JSON Schema (draft 2020-12) of the storyboard document.

It mirrors :func:`vietquant.video.storyboard.parse_storyboard`; the parser stays the authority
(it also checks cross-references such as scene sources), the schema lets an agent edit the JSON
with confidence.  The brief's schema is ``vietquant.video.brief.BRIEF_SCHEMA``.
"""

from __future__ import annotations

from typing import Any

from vietquant.studio.facts import KINDS, LANGS
from vietquant.video.storyboard import (
    FORMATS,
    PLATFORMS,
    SCENE_KINDS,
    THEMES,
    VERSION,
)

__all__ = ["STORYBOARD_SCHEMA"]

_ID = "^[a-z0-9][a-z0-9_-]{0,47}$"
_STR: dict[str, Any] = {"type": "string"}


def _build() -> dict[str, Any]:
    required_data = {kind: list(keys) for kind, keys in SCENE_KINDS.items()}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "VietQuant video storyboard",
        "description": (
            "The document every video stage reads and writes. Edit it between `plan` and "
            "`render`; `vietquant video check` audits numbers, wording, reading speed and layout."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": ["title", "lang", "format", "platform", "as_of", "scenes"],
        "properties": {
            "version": {"const": VERSION},
            "title": {"type": "string", "minLength": 1, "maxLength": 200},
            "lang": {"enum": list(LANGS)},
            "format": {
                "enum": list(FORMATS),
                "description": "canvas: "
                + ", ".join(f"{k} {w}x{h}" for k, (w, h) in FORMATS.items()),
            },
            "platform": {
                "enum": list(PLATFORMS),
                "description": "limits how long the video may be and which formats it takes",
            },
            "theme": {"enum": list(THEMES), "default": "dark"},
            "fps": {"enum": [24, 25, 30, 50, 60], "default": 30},
            "as_of": {"type": "string", "format": "date", "description": "ISO date of the data"},
            "facts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["key", "value", "kind"],
                    "properties": {
                        "key": {"type": "string", "pattern": _ID},
                        "value": {"type": ["number", "string", "null"]},
                        "kind": {"enum": list(KINDS)},
                        "label": {"type": "string", "maxLength": 200},
                        "decimals": {"type": "integer", "minimum": 0, "maximum": 6},
                        "source": {"type": "string", "maxLength": 48},
                    },
                },
            },
            "sources": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "name"],
                    "properties": {
                        "id": {"type": "string", "pattern": _ID},
                        "name": {"type": "string", "minLength": 1, "maxLength": 200},
                        "url": {"type": "string", "pattern": "^$|^https?://", "maxLength": 2000},
                        "published": {"type": "string", "maxLength": 40},
                        "accessed": {"type": "string", "maxLength": 40},
                    },
                },
            },
            "scenes": {
                "type": "array",
                "minItems": 1,
                "maxItems": 60,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "kind", "duration"],
                    "properties": {
                        "id": {"type": "string", "pattern": _ID},
                        "kind": {"enum": list(SCENE_KINDS)},
                        "duration": {"type": "number", "minimum": 0.5, "maximum": 600},
                        "headline": {"type": "string", "maxLength": 200},
                        "narration": {**_STR, "maxLength": 4000},
                        "data": {
                            "type": "object",
                            "description": "per kind, required keys: "
                            + "; ".join(
                                f"{kind}: {', '.join(keys) or 'none'}"
                                for kind, keys in required_data.items()
                            ),
                        },
                        "sources": {"type": "array", "items": {"type": "string"}},
                        "builds": {"type": "integer", "minimum": 1, "maximum": 8},
                        "notes": {**_STR, "maxLength": 4000},
                    },
                },
            },
            "meta": {"type": "object"},
        },
    }


STORYBOARD_SCHEMA: dict[str, Any] = _build()
