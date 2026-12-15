"""Wait for a state a background thread produces without polling the clock.

``Changes`` counts notifications.  ``wait_for`` re-checks a predicate after every notification, so
it returns as soon as the code under test has made the change, however slow the host is.  The
only timeout is a guard against a hang (a notification that never comes); a passing test never
reaches it.  ``tap`` makes an existing method of the code under test the notifier.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any, TypeVar

T = TypeVar("T")

HANG_GUARD_S = 120.0


class Changes:
    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._count = 0

    def notify(self) -> None:
        with self._cv:
            self._count += 1
            self._cv.notify_all()

    def wait_for(self, predicate: Callable[[], T], what: str) -> T:
        """The first truthy value of ``predicate``, re-evaluated after each notification.

        The predicate runs outside the lock, so it may call into the code that notifies."""
        while True:
            with self._cv:
                seen = self._count
            value = predicate()
            if value:
                return value
            with self._cv:
                if not self._cv.wait_for(lambda seen=seen: self._count != seen, HANG_GUARD_S):
                    raise AssertionError(f"timed out waiting for {what}")

    def tap(self, monkeypatch: Any, target: object, name: str) -> None:
        """Notify after every call of ``target.name`` (undone with the monkeypatch)."""
        original = getattr(target, name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return original(*args, **kwargs)
            finally:
                self.notify()

        monkeypatch.setattr(target, name, wrapper)
