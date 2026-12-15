"""Shared fakes for the evalbench tests: an in-process OpenAI-compatible endpoint."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from typing import Any

from vietquant.evalbench.runners import TransportError
from vietquant.evalbench.tasks import Item, TaskSet, build, format_answer

Reply = Callable[[Item], str]


def small_set(n: int = 24) -> TaskSet:
    """The first ``n`` items of every category, in task-set order (fast and mixed)."""
    full = build("v1")
    per = max(1, n // 4)
    picked: list[Item] = []
    for category in ("quant", "methods", "traps", "vn_rules"):
        picked += [i for i in full.items if i.category == category][:per]
    return TaskSet(full.version, tuple(picked))


def oracle_reply(item: Item) -> str:
    return format_answer(item.answer, item.lang)


def completion(text: str, tokens: int = 7) -> bytes:
    return json.dumps(
        {
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"total_tokens": tokens},
        }
    ).encode("utf-8")


class FakeEndpoint:
    """Callable transport ``(url, headers, body) -> bytes`` that answers from the task set."""

    def __init__(self, items: TaskSet, reply: Reply = oracle_reply, *, delay: float = 0.0):
        self.by_prompt = {i.prompt: i for i in items.items}
        self.reply = reply
        self.delay = delay
        self.calls: list[dict[str, Any]] = []
        self.fail: Callable[[Item, int], TransportError | None] = lambda item, n: None
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0
        self._attempts: dict[str, int] = {}

    def __call__(self, url: str, headers: dict[str, str], body: bytes) -> bytes:
        payload = json.loads(body)
        item = self.by_prompt[payload["messages"][-1]["content"]]
        with self._lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
            n = self._attempts[item.id] = self._attempts.get(item.id, 0) + 1
            self.calls.append(
                {"url": url, "headers": dict(headers), "payload": payload, "id": item.id}
            )
        try:
            if self.delay:
                time.sleep(self.delay)
            error = self.fail(item, n)
            if error is not None:
                raise error
            return completion(self.reply(item))
        finally:
            with self._lock:
                self._active -= 1

    @property
    def ids(self) -> list[str]:
        return [c["id"] for c in self.calls]
