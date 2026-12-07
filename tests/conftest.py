"""Session hooks for the test suite."""

from __future__ import annotations

import pytest

# Files whose tests take minutes (nested verification runs, pure-Python frontiers).  They start
# first, so that under pytest-xdist they overlap with the rest instead of ending the run alone.
_SLOW_FIRST = ("test_verify_execution_guard.py", "test_viz_research.py")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    items.sort(key=lambda item: item.path.name not in _SLOW_FIRST)
