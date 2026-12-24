"""The research plan: what a question turns into before anything runs.

A :class:`ResearchPlan` is the pre-registration of one piece of research: the question, a
falsifiable hypothesis, the rejection rule, the data, the tool steps and the trial budget.  The
plan is data (:meth:`ResearchPlan.to_dict` / :meth:`ResearchPlan.from_dict`) and
:meth:`ResearchPlan.from_dict` validates strictly, so a plan proposed by anything else (the
optional language-model planner, a file, an MCP client) is checked against the same schema as the
rule-based one before it can run.
"""

# ruff: noqa: E501  (messages are kept on one line per sentence)

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from vietquant.ask.intents import (
    DEFAULT_DAYS,
    INTENTS,
    MAX_DAYS,
    build_draft,
    detect_lang,
    fold,
    parse_question,
)

__all__ = [
    "ALLOWED_STEPS",
    "AskError",
    "DataSpec",
    "ResearchPlan",
    "plan_command",
    "plan_question",
]

DEFAULT_SEED = 7
MAX_SYMBOLS = 16
MAX_BUDGET = 200
ALLOWED_STEPS = (
    "backtest",
    "audit_lookahead",
    "factor_eval",
    "markets",
    "stat_seasonality",
    "stat_regime",
    "stat_autocorr",
    "stat_limit_hits",
    "stat_kelly",
)
_TESTS = (
    "strategy", "compare", "seasonality", "regime", "autocorr", "price_band", "factor",
    "lookahead", "rules", "risk", "kelly", "refused",
)  # fmt: skip
_SYMBOL = re.compile(r"^[A-Za-z0-9._-]{1,12}$")


class AskError(ValueError):
    """A question or plan cannot be used; ``suggestions`` lists questions that would work."""

    def __init__(self, message: str, suggestions: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.suggestions = tuple(suggestions)


@dataclass(frozen=True)
class DataSpec:
    """Where the bars come from: seeded synthetic data (default) or a CSV under allowed roots."""

    kind: str = "synthetic"
    days: int = DEFAULT_DAYS
    symbols: tuple[str, ...] = ("AAA", "BBB", "CCC", "DDD")
    market: str | None = None
    annual_vol: float | None = None
    annual_drift: float | None = None
    jump_intensity: float | None = None
    path: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("synthetic", "csv", "pack"):
            raise AskError(f"data.kind: 'synthetic', 'csv' or 'pack', not {self.kind!r}")
        if isinstance(self.days, bool) or not isinstance(self.days, int):
            raise AskError("data.days: whole number")
        if not 30 <= self.days <= MAX_DAYS:
            raise AskError(f"data.days: from 30 to {MAX_DAYS}")
        if not self.symbols or len(self.symbols) > MAX_SYMBOLS:
            raise AskError(f"data.symbols: 1 to {MAX_SYMBOLS} symbols")
        for s in self.symbols:
            if not isinstance(s, str) or not _SYMBOL.match(s):
                raise AskError(f"data.symbols: invalid symbol {s!r}")
        if len(set(self.symbols)) != len(self.symbols):
            raise AskError("data.symbols: duplicates")
        if self.kind in ("csv", "pack") and not self.path:
            raise AskError(f"data.path: required when kind is {self.kind}")
        if self.kind == "synthetic" and self.path:
            raise AskError("data.path: only for kind csv or pack")
        for name in ("annual_vol", "annual_drift", "jump_intensity"):
            v = getattr(self, name)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int | float)):
                raise AskError(f"data.{name}: number")
        if self.annual_vol is not None and not 0 < self.annual_vol <= 3:
            raise AskError("data.annual_vol: in (0, 3]")
        if self.jump_intensity is not None and not 0 <= self.jump_intensity <= 50:
            raise AskError("data.jump_intensity: from 0 to 50")
        if self.market is not None and not isinstance(self.market, str):
            raise AskError("data.market: text")

    def synthetic_args(self, seed: int) -> dict[str, Any]:
        args: dict[str, Any] = {"seed": seed, "symbols": list(self.symbols), "days": self.days}
        for name in ("annual_vol", "annual_drift", "jump_intensity"):
            if getattr(self, name) is not None:
                args[name] = getattr(self, name)
        return args

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind, "days": self.days, "symbols": list(self.symbols)}
        for name in ("market", "annual_vol", "annual_drift", "jump_intensity", "path"):
            if getattr(self, name) is not None:
                out[name] = getattr(self, name)
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> DataSpec:
        if not isinstance(raw, Mapping):
            raise AskError("plan.data: expected an object")
        unknown = set(raw) - {
            "kind", "days", "symbols", "market", "annual_vol", "annual_drift", "jump_intensity", "path",
        }  # fmt: skip
        if unknown:
            raise AskError(f"plan.data: unknown field(s) {', '.join(sorted(unknown))}")
        symbols = raw.get("symbols", cls.symbols)
        if not isinstance(symbols, list | tuple):
            raise AskError("data.symbols: expected a list")
        return cls(
            kind=raw.get("kind", "synthetic"),
            days=raw.get("days", DEFAULT_DAYS),
            symbols=tuple(symbols),
            market=raw.get("market"),
            annual_vol=raw.get("annual_vol"),
            annual_drift=raw.get("annual_drift"),
            jump_intensity=raw.get("jump_intensity"),
            path=raw.get("path"),
        )


Step = tuple[str, dict[str, Any]]


@dataclass(frozen=True)
class ResearchPlan:
    """Question, hypothesis, rejection rule, data, steps and budget, fixed before running."""

    question: str
    lang: str
    intent: str
    hypothesis: str
    rejection_rule: str
    data: DataSpec
    steps: tuple[Step, ...]
    budget: int
    recipe: str | None = None
    seed: int = DEFAULT_SEED
    meta: Mapping[str, Any] = field(default_factory=dict)
    options: Mapping[str, Any] = field(default_factory=dict)  # planner options kept in the command

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "lang": self.lang,
            "intent": self.intent,
            "hypothesis": self.hypothesis,
            "rejection_rule": self.rejection_rule,
            "data": self.data.to_dict(),
            "steps": [{"tool": tool, "args": args} for tool, args in self.steps],
            "budget": self.budget,
            "recipe": self.recipe,
            "seed": self.seed,
            "meta": dict(self.meta),
            "options": dict(self.options),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> ResearchPlan:
        """Strictly validated plan: unknown fields, unknown tools or odd arguments raise."""
        if not isinstance(raw, Mapping):
            raise AskError("plan: expected an object")
        allowed = {
            "question", "lang", "intent", "hypothesis", "rejection_rule", "data", "steps",
            "budget", "recipe", "seed", "meta", "options",
        }  # fmt: skip
        unknown = set(raw) - allowed
        if unknown:
            raise AskError(f"plan: unknown field(s) {', '.join(sorted(unknown))}")
        for key in ("question", "hypothesis", "rejection_rule"):
            v = raw.get(key)
            if not isinstance(v, str) or not v.strip():
                raise AskError(f"plan.{key}: required text")
            if len(v) > 2000:
                raise AskError(f"plan.{key}: longer than 2000 characters")
        if raw.get("lang") not in ("vi", "en"):
            raise AskError("plan.lang: vi or en")
        if raw.get("intent") not in INTENTS:
            raise AskError(f"plan.intent: one of {', '.join(INTENTS)}")
        seed = raw.get("seed", DEFAULT_SEED)
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise AskError("plan.seed: whole number from 0 to 4294967295")
        budget = raw.get("budget")
        if isinstance(budget, bool) or not isinstance(budget, int) or not 0 <= budget <= MAX_BUDGET:
            raise AskError(f"plan.budget: whole number from 0 to {MAX_BUDGET}")
        recipe = raw.get("recipe")
        if recipe is not None and not isinstance(recipe, str):
            raise AskError("plan.recipe: text or null")
        steps_raw = raw.get("steps")
        if not isinstance(steps_raw, list | tuple):
            raise AskError("plan.steps: expected a list")
        if len(steps_raw) > 40:
            raise AskError("plan.steps: at most 40 steps")
        steps: list[Step] = []
        for i, item in enumerate(steps_raw):
            if isinstance(item, Mapping):
                tool, args = item.get("tool"), item.get("args", {})
                if set(item) - {"tool", "args"}:
                    raise AskError(f"plan.steps[{i}]: only tool and args")
            elif isinstance(item, list | tuple) and len(item) == 2:
                tool, args = item
            else:
                raise AskError(f"plan.steps[{i}]: expected {{tool, args}}")
            steps.append(_check_step(i, tool, args))
        meta = raw.get("meta", {})
        options = raw.get("options", {})
        if not isinstance(meta, Mapping) or not isinstance(options, Mapping):
            raise AskError("plan.meta and plan.options: objects")
        if meta.get("test") not in _TESTS:
            raise AskError(f"plan.meta.test: one of {', '.join(_TESTS)}")
        if (raw["intent"] == "advice") != (meta.get("test") == "refused"):
            raise AskError("plan.meta.test: refused exactly for advice questions")
        if meta.get("test") == "refused" and steps:
            raise AskError("plan.steps: a refused plan has no steps")
        return cls(
            question=raw["question"],
            lang=raw["lang"],
            intent=raw["intent"],
            hypothesis=raw["hypothesis"],
            rejection_rule=raw["rejection_rule"],
            data=DataSpec.from_dict(raw.get("data", {})),
            steps=tuple(steps),
            budget=budget,
            recipe=recipe,
            seed=seed,
            meta=dict(meta),
            options=dict(options),
        )


def _json_safe(value: Any, where: str, depth: int = 0) -> None:
    if depth > 6:
        raise AskError(f"{where}: nested too deeply")
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise AskError(f"{where}: keys must be text")
            if k.endswith("_file"):
                raise AskError(f"{where}: key {k!r} would read a file")
            _json_safe(v, f"{where}.{k}", depth + 1)
    elif isinstance(value, list | tuple):
        if len(value) > 60:
            raise AskError(f"{where}: more than 60 items")
        for v in value:
            _json_safe(v, where, depth + 1)
    elif value is not None and not isinstance(value, bool | int | float | str):
        raise AskError(f"{where}: JSON values only")
    elif isinstance(value, str) and len(value) > 500:
        raise AskError(f"{where}: text longer than 500 characters")


def _check_step(i: int, tool: Any, args: Any) -> Step:
    if tool not in ALLOWED_STEPS:
        raise AskError(f"plan.steps[{i}].tool: one of {', '.join(ALLOWED_STEPS)}, not {tool!r}")
    if not isinstance(args, Mapping):
        raise AskError(f"plan.steps[{i}].args: expected an object")
    args = {str(k): v for k, v in args.items()}
    _json_safe(args, f"plan.steps[{i}].args")
    if tool != "markets" and args.get("dataset") != "$data":
        raise AskError(f'plan.steps[{i}].args.dataset: must be "$data"')
    return tool, args


def expected_trials(steps: tuple[Step, ...] | list[Step]) -> int:
    """Study trials the steps will record (what the budget has to cover)."""
    total = 0
    for tool, args in steps:
        if tool == "backtest":
            total += 1
        elif tool == "factor_eval":
            total += len(set(args.get("expressions", [])))
        elif tool == "stat_seasonality":
            effect, value = args.get("effect"), args.get("value")
            if value is None and effect == "day_of_week":
                total += 5
            elif value is None and effect == "month":
                total += 12
            else:
                total += 1
    return total


def plan_command(plan: ResearchPlan) -> str:
    """The exact CLI line that rebuilds and reruns ``plan``."""
    if plan.recipe and not plan.options.get("ask"):
        parts = ["vietquant", "recipes", "run", plan.recipe, "--lang", plan.lang]
        parts += ["--seed", str(plan.seed)]
    else:
        parts = ["vietquant", "ask", plan.question, "--lang", plan.lang, "--seed", str(plan.seed)]
    for key, flag in (
        ("days", "--days"),
        ("market", "--market"),
        ("csv", "--csv"),
        ("pack", "--pack"),
        ("max_trials", "--max-trials"),
    ):
        if plan.options.get(key) is not None:
            parts += [flag, str(plan.options[key])]
    if plan.options.get("llm"):
        parts.append("--llm")
    return " ".join(shlex.quote(p) for p in parts)


def _suggestions(question: str, lang: str, count: int = 3) -> tuple[str, ...]:
    from vietquant.recipes import list_recipes

    words = set(fold(question).split())
    scored = []
    for recipe in list_recipes():
        text = recipe.question[lang]
        other = set(fold(text).split())
        score = len(words & other) / max(1, len(words | other))
        scored.append((-score, recipe.id, text))
    scored.sort()
    return tuple(text for _, _, text in scored[:count])


def _norm_q(text: str) -> str:
    return re.sub(r"[^\w]+", " ", fold(text)).strip()


def _recipe_for(question: str) -> Any:
    from vietquant.recipes import list_recipes

    key = _norm_q(question)
    for recipe in list_recipes():
        if key in (_norm_q(recipe.question["vi"]), _norm_q(recipe.question["en"])):
            return recipe
    return None


def finish_plan(
    *,
    question: str,
    lang: str,
    intent: str,
    params: dict[str, Any],
    hints: dict[str, Any],
    seed: int,
    recipe: str | None = None,
    options: dict[str, Any] | None = None,
    max_trials: int | None = None,
    unused: Sequence[str] = (),
) -> ResearchPlan:
    """Assemble a plan from an intent, its parameters and data hints (shared with recipes).

    ``unused`` is wording of the question that no part of the plan took; the card says so."""
    options = dict(options or {})
    market = hints.get("market")
    draft = build_draft(intent, params, lang, market)
    if unused:
        draft.meta["unused"] = list(unused)
    spec: dict[str, Any] = {**draft.data}
    n_sym = hints.get("symbols_n")
    if n_sym and not hints.get("symbols"):
        spec["symbols"] = [f"S{i:02d}" for i in range(1, n_sym + 1)]
    spec.setdefault("symbols", ["AAA", "BBB", "CCC", "DDD"])
    for key in ("days", "symbols", "market", "annual_vol", "annual_drift", "jump_intensity"):
        if hints.get(key) is not None:
            spec[key] = hints[key]
    if market:
        spec["market"] = market
    csv, pack = hints.get("csv"), hints.get("pack")
    if csv and pack:
        raise AskError("data: give either a CSV or a data pack, not both")
    if pack:
        spec.update(kind="pack", path=pack, symbols=["PACK"])
        csv = None
    if csv:
        spec.update(kind="csv", path=csv)
        spec.pop("symbols", None)
        spec["symbols"] = ["CSV"]  # replaced by the file's own symbols when it is loaded
    data = DataSpec.from_dict({**{"kind": "synthetic"}, **spec})
    if data.kind == "synthetic" and draft.meta["test"] not in {"refused", "rules"}:
        # No security master or sector universe is resolved from a free-text question.
        # State the boundary even for a plausible ticker or a recognised exchange profile.
        note = (
            "Chỉ kiểm tra trên dữ liệu mô phỏng. Kết quả không trả lời cho cổ phiếu, ngành hay thị trường thật được nêu trong câu hỏi."
            if lang == "vi"
            else "Synthetic data only. This does not answer the question for any real security, sector or market named in it."
        )
        draft.meta["scope_limit"] = note
    steps = tuple(_check_step(i, t, a) for i, (t, a) in enumerate(draft.steps))
    budget = expected_trials(steps)
    if max_trials is not None:
        if max_trials < 0:
            raise AskError("max_trials: zero or more")
        budget = max_trials
        options["max_trials"] = max_trials
    if hints.get("days") is not None and not recipe:
        options.setdefault("days", hints["days"])
    notes = (draft.meta.get("scope_limit"), unused_note(lang, unused))
    return ResearchPlan(
        question=question,
        lang=lang,
        intent=intent,
        hypothesis=" ".join(filter(None, (draft.hypothesis, *notes))),
        rejection_rule=draft.rejection_rule,
        data=data,
        steps=steps,
        budget=min(budget, MAX_BUDGET),
        recipe=recipe,
        seed=seed,
        meta=draft.meta,
        options=options,
    )


def unused_note(lang: str, unused: Sequence[str]) -> str:
    """What to say about the lengths and rates of a question that its test has no use for."""
    if not unused:
        return ""
    quoted = ", ".join(f"“{text}”" for text in unused)
    if lang == "vi":
        return f"Phần sau của câu hỏi không được dùng trong phép thử: {quoted}."
    return f"This part of the question was not used in the test: {quoted}."


def _check_market(market: str) -> None:
    """Refuse a market id that no profile registers; the message lists the known ids."""
    from vietquant.markets import list_markets

    known = list_markets()
    if market not in known:
        raise AskError(f"market: unknown market {market!r}; choose from {known}")


def plan_question(
    question: str,
    *,
    lang: str | None = None,
    seed: int | None = None,
    days: int | None = None,
    market: str | None = None,
    csv: str | None = None,
    pack: str | None = None,
    max_trials: int | None = None,
) -> ResearchPlan:
    """Turn a question into a pre-registered :class:`ResearchPlan` (rule based, no network).

    ``seed``, ``days``, ``market``, ``csv`` and ``pack`` override what the question says.  Raises
    :class:`AskError` with three suggested questions when the question is not understood.
    """
    if not isinstance(question, str) or not question.strip():
        raise AskError("question: required text")
    question = " ".join(question.split())
    if len(question) > 500:
        raise AskError("question: longer than 500 characters")
    if lang is not None and lang not in ("vi", "en"):
        raise AskError("lang: vi or en")
    if market is not None:
        _check_market(market)
    lang = lang or detect_lang(question)
    options: dict[str, Any] = {}
    for key, value in (("days", days), ("market", market), ("csv", csv), ("pack", pack)):
        if value is not None:
            options[key] = value
    recipe = _recipe_for(question)
    if recipe is not None:
        return recipe.plan(
            lang=recipe_lang(recipe, question),
            seed=DEFAULT_SEED if seed is None else seed,
            options={**options, "ask": True},
            max_trials=max_trials,
            question=question,
        )
    parsed = parse_question(question, lang)
    if parsed is None:
        raise AskError(
            "I could not tell what to test. Ask about a strategy, a calendar effect, a portfolio, "
            "a factor, a look-ahead audit or a market rule. Closest questions: "
            + " | ".join(_suggestions(question, lang)),
            _suggestions(question, lang),
        )
    hints = dict(parsed.data)
    hints.update(
        {
            k: v
            for k, v in (("days", days), ("market", market), ("csv", csv), ("pack", pack))
            if v is not None
        }
    )
    if parsed.intent == "advice":
        hints = {}
    # a CSV or a pack is used whole, whatever length of data the question names
    whole = (parsed.sample,) if parsed.sample and (hints.get("csv") or hints.get("pack")) else ()
    plan_seed = seed if seed is not None else hints.pop("seed", DEFAULT_SEED)
    hints.pop("seed", None)
    return finish_plan(
        question=question,
        lang=lang,
        intent=parsed.intent,
        params=parsed.params,
        hints=hints,
        seed=plan_seed,
        options=options,
        max_trials=max_trials,
        unused=(*whole, *parsed.unused),
    )


def recipe_lang(recipe: Any, question: str) -> str:
    key = _norm_q(question)
    return "vi" if key == _norm_q(recipe.question["vi"]) else "en"
