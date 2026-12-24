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
        """The :class:`~vietquant.ask.plan.ResearchPlan` of this recipe in ``lang``.

        A market asked for in ``options`` or ``data`` must be a registered market id; otherwise
        :class:`AskError` is raised."""
        from vietquant.ask.plan import AskError, _check_market, finish_plan

        if lang not in self.question:
            raise AskError("lang: vi or en")
        opts = dict(options or {})
        asked = opts["market"] if opts.get("market") is not None else (data or {}).get("market")
        if asked is not None:
            _check_market(asked)
        hints = {**self.data, **(data or {})}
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

    def uses_market(self) -> bool:
        """Whether the market changes the recipe's steps (trading rules, price bands, costs):
        ``True`` when two registered markets give different steps."""
        import json

        from vietquant.ask.intents import build_draft
        from vietquant.markets import list_markets

        steps = {
            json.dumps(build_draft(self.intent, dict(self.params), "en", m).steps, default=str)
            for m in list_markets()
        }
        return len(steps) > 1
