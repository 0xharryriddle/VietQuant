"""Strict JSON decoding and Unicode validation for local inputs, JSONL lines, and JSON inside model
text."""

from __future__ import annotations

import json
import re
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


# a bracket that can start a JSON value: braces of LaTeX and of prose mostly cannot
_OPENING = re.compile(r'\{(?=[ \t\n\r]*["}])|\[(?=[ \t\n\r]*[]["{\dtfnNI-])')
_STRUCTURE = re.compile(r'"(?:[^"\\]|\\.)*"|["{}\[\]]', re.DOTALL)


def _json_spans(text: str, opening: str = "{[") -> Iterator[tuple[Any, int, int]]:
    """Every JSON object or array in ``text`` that is not part of another one, left to right, with
    the indices where it starts and ends; ``opening="{"`` looks for objects only.

    The time is proportional to the length of the text: the values that are open where one breaks
    off break off there too, and are not read again.  A value nested too deep to read is left out.
    """
    broken: set[int] = set()
    cut = 0  # characters dropped from the start: an error of ``json`` counts the lines before it
    at = _OPENING.search(text)
    while at is not None:
        if at.start() > 10_000:
            cut += at.start()
            text = text[at.start() :]
            at = _OPENING.match(text)
            continue
        start = at.start()
        end = start + 1
        if text[start] in opening and cut + start not in broken:
            unclosed: list[int] = []
            try:
                value, end = _DECODER.raw_decode(text, start)
            except json.JSONDecodeError as exc:
                unclosed, _ = _still_open(text, start, exc.pos)
            except RecursionError:
                unclosed, stop = _still_open(text, start, len(text))
                if not unclosed:
                    end = stop
            except ValueError:  # a number of thousands of digits
                pass
            else:
                yield value, cut + start, cut + end
            broken.update(cut + bracket for bracket in unclosed)
        at = _OPENING.search(text, end)


def _still_open(text: str, start: int, end: int) -> tuple[list[int], int]:
    """The brackets of the value that starts at ``start`` that are open at ``end``, and ``end``.
    The scan stops before where the value ends, a string does not or the brackets do not match."""
    unclosed: list[int] = []
    for mark in _STRUCTURE.finditer(text, start, end):
        if mark[0] in "{[":
            unclosed.append(mark.start())
        elif mark[0] in "}]":
            if (text[unclosed[-1]] == "{") != (mark[0] == "}"):
                return unclosed, mark.start()
            unclosed.pop()
            if not unclosed:
                return unclosed, mark.end()
        elif mark[0] == '"':
            return unclosed, mark.start()
    return unclosed, end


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
