"""Security audit M1: search expressions must not burn CPU or memory with ``**`` or ``*``."""

from __future__ import annotations

import os
import time

import pytest

from vietquant.research.search import SearchError, compile_expression

# hosted runners are slower and share their cores between test workers
_TIME_SCALE = float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))


@pytest.mark.parametrize(
    "text",
    ["9**9**9", "10**100000", "2**65", "'a'*4*10**9", "[0]*10**9", "(1,)*5", "x**y"],
)
def test_m1_expensive_expressions_are_refused_quickly(text):
    run = compile_expression(text)
    started = time.monotonic()
    with pytest.raises((SearchError, NameError)):
        run({"x": 10**30, "y": 10**9})
    assert time.monotonic() - started < 1.0 * _TIME_SCALE


def test_m1_ordinary_arithmetic_still_works():
    assert compile_expression("fast * 2 + slow ** 2")({"fast": 3, "slow": 4}) == 22
    assert compile_expression("0.5 ** 2")({}) == 0.25
    assert compile_expression("2 ** -1")({}) == 0.5
    assert compile_expression("fast < slow * 3")({"fast": 5, "slow": 2}) is True
