"""JSON inside text that a model wrote: every value is found, a reply that loops costs little."""

from __future__ import annotations

import random
import time
from typing import Any

import pytest

from vietquant.core.jsonio import _json_at, _json_spans

PIECES = [
    *'{}[]",:1a \\\n', '"a":', '"x"', "[1, ", '{"a":', '{"answer": [1, 2]}', "```", "2]", "null",
    '"q [1] ', '"{', "{}", "[]",
]  # fmt: skip


def _tried_at_every_bracket(text: str, opening: str) -> list[tuple[Any, int, int]]:
    found, at = [], 0
    while at < len(text):
        read = _json_at(text, at) if text[at] in opening else None
        if read is not None:
            found.append((read[0], at, read[1]))
        at = at + 1 if read is None else read[1]
    return found


@pytest.mark.parametrize("opening", ["{[", "{"])
def test_every_json_value_in_a_text_is_found(opening: str) -> None:
    rng = random.Random(5)
    values = 0
    for pieces in [*(rng.randint(1, 14) for _ in range(20_000)), 20_000, 20_000]:
        text = "".join(rng.choice(PIECES) for _ in range(pieces))
        expected = _tried_at_every_bracket(text, opening)
        assert list(_json_spans(text, opening)) == expected, text
        values += len(expected)
    assert values > 10_000


@pytest.mark.parametrize(
    "unit", ["[1, ", '{"a":', "[", '{"a":[', "{", "{ ", '["', "[]", '{"a":{}},']
)
@pytest.mark.parametrize("tail", ["", "x", "]", "}"])
def test_a_text_that_loops_is_read_in_a_moment(unit: str, tail: str) -> None:
    start = time.perf_counter()
    found = list(_json_spans(unit * (100_000 // len(unit)) + tail + ' so {"answer": 1}'))
    assert found[-1][0] == {"answer": 1}
    assert time.perf_counter() - start < 2


def test_a_value_nested_too_deep_to_read_is_left_out() -> None:
    start = time.perf_counter()
    text = "[" * 50_000 + "]" * 50_000 + " then [7]"
    assert [value for value, _, _ in _json_spans(text)] == [[7]]
    assert time.perf_counter() - start < 2
