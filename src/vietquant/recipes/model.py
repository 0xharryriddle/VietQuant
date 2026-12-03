"""The :class:`Recipe` record: a named research question with its planner parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["Recipe"]


@dataclass(frozen=True)
class Recipe:
    """One classic research question, as data.

    ``intent`` and ``params`` are what the planner extracts from ``question`` (so asking the
    question text gives the same plan); ``data`` holds the synthetic-data hints (days, symbols,
    market, volatility) that keep the run fast and relevant.
    """

    id: str
    category: str
    title: dict[str, str]
    question: dict[str, str]
    intent: str
    params: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)

    def plan(
        self,
        *,
        lang: str,
        seed: int,
        options: dict[str, Any] | None = None,
        max_trials: int | None = None,
        question: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> Any:
        """The :class:`~vietquant.ask.plan.ResearchPlan` of this recipe in ``lang``."""
        from vietquant.ask.plan import AskError, finish_plan

        if lang not in self.question:
            raise AskError("lang: vi or en")
        hints = {**self.data, **(data or {})}
        opts = dict(options or {})
        for key in ("days", "market", "csv", "pack"):
            if opts.get(key) is not None:
                hints[key] = opts[key]
        return finish_plan(
            question=question or self.question[lang],
            lang=lang,
            intent=self.intent,
            params=dict(self.params),
            hints=hints,
            seed=seed,
            recipe=self.id,
            options=opts,
            max_trials=max_trials,
        )
