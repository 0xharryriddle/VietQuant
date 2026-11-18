"""Strict JSON decoding and Unicode validation for local inputs."""

from __future__ import annotations

import json
from typing import Any


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _validate_json_unicode(value: object) -> None:
    """Reject malformed Unicode anywhere in a decoded or in-memory JSON request."""
    try:
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("JSON contains invalid Unicode scalar values") from None
    except (TypeError, ValueError):
        raise ValueError("request must contain valid JSON values") from None


def _load_strict_json(value: str | bytes) -> object:
    """Reject duplicate object keys and malformed Unicode before a CLI operation."""
    result = json.loads(value, object_pairs_hook=_unique_json_object)
    _validate_json_unicode(result)
    return result
