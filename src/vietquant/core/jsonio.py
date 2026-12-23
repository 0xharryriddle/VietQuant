"""Strict JSON decoding and Unicode validation for local inputs, JSONL lines, and JSON inside model
text."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from urllib.error import HTTPError

_DECODER = json.JSONDecoder()


def _json_at(text: str, start: int = 0) -> tuple[Any, int] | None:
    """The JSON value that starts at ``text[start]`` and the index where it ends, or ``None``.

    For text a model wrote: a reply that loops can nest thousands of levels or write a number of
    thousands of digits, which Python refuses to decode with an error other than malformed JSON.
    """
    try:
        return _DECODER.raw_decode(text, start)
    except (ValueError, RecursionError):
        return None


def _json_lines(text: str) -> Iterator[tuple[int, str]]:
    """The lines of a JSONL text that are not blank, with their numbers.  ``str.splitlines`` also
    splits at U+2028 and U+0085, which a JSON string may hold as they are."""
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip():
            yield number, line


def _refusal_reason(error: HTTPError, authorization: str | None) -> str:
    """Why a model server refused a prompt or a model (HTTP 400, 404, 413, 422), in its own words,
    on one line and without the bearer key: ``: System role not supported``.  Empty when it does
    not say, and for other refusals, which may name a key or an account."""
    from http.client import HTTPException

    if error.code not in (400, 404, 413, 422):
        return ""
    try:
        said = json.loads(error.read(65_536))
    except (OSError, ValueError, RecursionError, HTTPException):
        return ""
    if isinstance(said, dict):
        said = said.get("error") or said
    if isinstance(said, dict):
        said = said.get("message") or said.get("detail")
    if isinstance(said, list) and said and isinstance(said[0], dict):  # FastAPI
        said = " ".join(str(said[0][key]) for key in ("msg", "loc") if key in said[0])
    if not isinstance(said, str):
        return ""
    words = " ".join("".join(c if c.isprintable() else " " for c in said).split())
    if key := (authorization or "").removeprefix("Bearer "):
        words = words.replace(key, "***")
    return f": {words[:300]}" if words else ""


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
