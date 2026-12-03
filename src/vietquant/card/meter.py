"""Measure what a research result costs: wall time, CPU time, trials and language-model use."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from vietquant.card.model import Cost

__all__ = ["Meter"]


@dataclass
class Meter:
    """Context manager: ``with Meter() as m: ...; card.cost = m.cost(trials=n)``.

    ``add_llm(calls, tokens)`` records language-model use by the code inside the block.
    """

    _wall0: float = 0.0
    _cpu0: float = 0.0
    wall_s: float = 0.0
    cpu_s: float = 0.0
    llm_calls: int = 0
    llm_tokens: int = 0
    _running: bool = field(default=False, repr=False)

    def __enter__(self) -> Meter:
        self._wall0 = time.perf_counter()
        self._cpu0 = time.process_time()
        self._running = True
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def stop(self) -> None:
        if self._running:
            self.wall_s += time.perf_counter() - self._wall0
            self.cpu_s += time.process_time() - self._cpu0
            self._running = False

    def add_llm(self, calls: int, tokens: int) -> None:
        self.llm_calls += calls
        self.llm_tokens += tokens

    def cost(self, *, trials: int = 0) -> Cost:
        if self._running:
            self.stop()
            self.__enter__()
        return Cost(
            wall_s=self.wall_s,
            cpu_s=self.cpu_s,
            trials=trials,
            llm_calls=self.llm_calls,
            llm_tokens=self.llm_tokens,
        )
