"""MCP ``ask`` toolset: plan a question, run it, browse and run recipes, verify a card.

``ask_plan`` is read only: it returns the pre-registered :class:`~vietquant.ask.ResearchPlan`
(hypothesis, rejection rule, steps, budget) and runs nothing.  ``ask_run`` and ``recipe_run``
execute through the calling session, so every backtest, factor and calendar bucket they try is a
counted trial of the session study and obeys its budget and its sealed lockbox; they return a
sealed Research Card.  ``recipes_list`` and ``card_verify`` are read only.  Results are
statistics and simulations, never advice.
"""

# ruff: noqa: E501  (tool descriptions are kept on one line per sentence)

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vietquant.mcp.tools import (
    _BOOL,
    _INT,
    _OBJ,
    _STR,
    Tool,
    ToolError,
    _obj,
    _out,
    sanitize,
)

if TYPE_CHECKING:
    from vietquant.mcp.tools import ResearchSession

__all__ = ["install"]

_READ = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True,
         "openWorldHint": False}  # fmt: skip
_RECORD = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False,
           "openWorldHint": False}  # fmt: skip
_LANG = {"type": "string", "enum": ["vi", "en"]}
_PLAN_FIELDS: dict[str, Any] = {
    "question": {"type": "string", "minLength": 1, "maxLength": 500,
                 "description": "a research question in Vietnamese or English"},
    "lang": _LANG,
    "seed": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1},
    "days": {"type": "integer", "minimum": 30, "maximum": 3000},
    "market": {"type": "string", "description": "venue id such as vn.hose"},
    "csv": {"type": "string", "description": "bars CSV under the server's --root"},
    "pack": {"type": "string", "description": "data pack (pack.json or directory) under --root"},
    "max_trials": {"type": "integer", "minimum": 0, "maximum": 200},
}  # fmt: skip


def _plan_args(args: dict[str, Any]) -> dict[str, Any]:
    return {
        k: args[k]
        for k in ("lang", "seed", "days", "market", "csv", "pack", "max_trials")
        if k in args
    }


def _ask_plan(args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.ask import AskError, plan_question

    try:
        plan = plan_question(args["question"], **_plan_args(args))
    except AskError as exc:
        raise ToolError(str(exc)) from None
    return sanitize({"plan": plan.to_dict()})


def _result_payload(result: Any) -> dict[str, Any]:
    card = result.card
    return sanitize(
        {
            "card": card.to_dict(),
            "verdict": card.verdict,
            "claim": card.claim,
            "result_sha256": card.result_sha256,
            "plan": result.plan.to_dict(),
            "transcript": result.transcript,
        }
    )


def _run(session: ResearchSession, plan: Any) -> dict[str, Any]:
    from vietquant.ask import AskError
    from vietquant.ask.run import execute_plan
    from vietquant.card import Meter

    with Meter() as meter:
        try:
            result, _ = execute_plan(plan, session.study, meter, session=session)
        except AskError as exc:
            raise ToolError(str(exc)) from None
    return _result_payload(result)


def _ask_run(session: ResearchSession, args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.ask import AskError, ResearchPlan, plan_question

    try:
        if "plan" in args:
            if "question" in args:
                raise ToolError("give either question or plan, not both")
            plan = ResearchPlan.from_dict(args["plan"])
        elif "question" in args:
            plan = plan_question(args["question"], **_plan_args(args))
        else:
            raise ToolError("give question or plan")
    except AskError as exc:
        raise ToolError(str(exc)) from None
    return _run(session, plan)


def _recipes_list(args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.ask import AskError
    from vietquant.recipes import list_recipes

    try:
        rows = list_recipes(args.get("category"))
    except AskError as exc:
        raise ToolError(str(exc)) from None
    lang = args.get("lang", "en")
    return {
        "recipes": [
            {"id": r.id, "category": r.category, "title": r.title[lang],
             "question": r.question[lang], "intent": r.intent} for r in rows
        ]
    }  # fmt: skip


def _recipe_run(session: ResearchSession, args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.ask import AskError
    from vietquant.recipes import get_recipe

    try:
        recipe = get_recipe(args["id"])
        data = {k: args[k] for k in ("days", "market") if k in args}
        plan = recipe.plan(lang=args.get("lang", "en"), seed=args.get("seed", 7), data=data,
                           options=data, max_trials=args.get("max_trials"))  # fmt: skip
    except AskError as exc:
        raise ToolError(str(exc)) from None
    return _run(session, plan)


def _card_verify(session: ResearchSession, args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.card import CardError, ResearchCard, check_display, load_card, verify_card
    from vietquant.card.badge import assess

    path = None
    try:
        if "card" in args:
            card = ResearchCard.from_dict(args["card"])
        elif "path" in args:
            path = session.contain_file(args["path"], "path")
            card = load_card(path)
        else:
            raise ToolError("give card or path")
    except (CardError, ValueError) as exc:
        raise ToolError(f"not a valid card: {exc}") from None
    problems = verify_card(card)
    out: dict[str, Any] = {"id": card.id, "result_sha256": card.result_sha256,
                           "verdict": card.verdict, "assessment": assess(card).to_dict()}  # fmt: skip
    if path is not None:  # a .md or .html file: its visible text against the sealed JSON
        display = check_display(path, card)
        problems += display.problems
        out["display"] = {"status": display.status, "problems": list(display.problems)}
    return {"ok": not problems, "problems": problems, **out}


def install(session: ResearchSession) -> None:
    """Register the ask tools on ``session``."""
    card_out = _out({"card": _OBJ, "verdict": _STR, "claim": _STR, "result_sha256": _STR,
                     "plan": _OBJ, "transcript": {"type": "array", "items": _OBJ}},
                    ["card", "verdict", "claim", "result_sha256"])  # fmt: skip
    session.add_tool(Tool(
        "ask_plan", "Plan a research question",
        "Turn a Vietnamese or English research question into a pre-registered plan: a falsifiable "
        "hypothesis, the rejection rule stated before running, the data, the tool steps and the "
        "trial budget. Runs nothing. Advice questions (what to buy or sell) are planned as "
        "refused.",
        _obj(_PLAN_FIELDS, ["question"]), _out({"plan": _OBJ}, ["plan"]), _ask_plan, _READ,
    ))  # fmt: skip
    session.add_tool(Tool(
        "ask_run", "Ask and run",
        "Plan a question (or run a plan from ask_plan) and execute it in this session: every "
        "trial is counted in the session study and the trial budget applies. Returns a sealed "
        "Research Card with the verdict decided from the stated rejection rule. Statistics and "
        "simulations, not advice.",
        _obj({**_PLAN_FIELDS, "plan": {**_OBJ, "description": "a plan returned by ask_plan"}}),
        card_out, lambda args: _ask_run(session, args), _RECORD,
    ))  # fmt: skip
    session.add_tool(Tool(
        "recipes_list", "List research recipes",
        "List the ready-made research questions (id, category, title, question).",
        _obj({"category": _STR, "lang": _LANG}),
        _out({"recipes": {"type": "array", "items": _OBJ}}, ["recipes"]), _recipes_list, _READ,
    ))  # fmt: skip
    session.add_tool(Tool(
        "recipe_run", "Run a recipe",
        "Run one recipe from recipes_list in this session on seeded synthetic data and return its "
        "sealed Research Card. Every trial is counted in the session study.",
        _obj({"id": _STR, "lang": _LANG, "seed": _INT, "days": _INT, "market": _STR,
              "max_trials": _INT}, ["id"]),  # fmt: skip
        card_out, lambda args: _recipe_run(session, args), _RECORD,
    ))  # fmt: skip
    session.add_tool(Tool(
        "card_verify", "Verify a Research Card",
        "Re-hash a Research Card (given inline or as a path under --root) and report whether it was "
        "edited after it was sealed; for a .md or .html path, also whether its visible title, claim, "
        "verdict and page description are the sealed ones (display). ok covers only these checks. "
        "assessment reports every other check on its own and runs nothing: replay support (the "
        "command is parsed, never run), the structured claim and evidence checks (the rest of the "
        "claim's wording is never checked), the lockbox state the card reports about itself, and the "
        "badges under the current policy. A hash that verifies does not make the claim true.",
        _obj({"card": _OBJ, "path": _STR}),
        _out({"ok": _BOOL, "problems": {"type": "array", "items": _STR}, "id": _STR,
              "result_sha256": _STR, "verdict": _STR, "assessment": _OBJ, "display": _OBJ},
             ["ok", "problems"]),  # fmt: skip
        lambda args: _card_verify(session, args), _READ,
    ))  # fmt: skip
