"""Session hooks for the test suite."""

from __future__ import annotations

from typing import Any

import pytest

# Files whose tests take minutes (nested verification runs, pure-Python frontiers).  They start
# first, so that under pytest-xdist they overlap with the rest instead of ending the run alone.
_SLOW_FIRST = ("test_verify_execution_guard.py", "test_viz_research.py")
# Files whose tests are independent of each other and take a minute or more each: under
# ``--dist loadfile`` each of their tests may go to a different worker.
_SPLIT = ("test_verify_execution_guard.py",)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    items.sort(key=lambda item: item.path.name not in _SLOW_FIRST)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config: pytest.Config, log: Any) -> Any:
    """``--dist loadfile`` with the files of ``_SPLIT`` scheduled test by test."""
    if config.getvalue("dist") != "loadfile":
        return None
    from xdist.scheduler.loadfile import LoadFileScheduling

    class Scheduler(LoadFileScheduling):
        def _split_scope(self, nodeid: str) -> str:
            path = nodeid.split("::", 1)[0]
            return nodeid if path.rsplit("/", 1)[-1] in _SPLIT else path

    return Scheduler(config, log)
