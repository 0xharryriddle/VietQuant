"""MCP ``evals`` toolset: browse the post-training eval registry, grade one response, compare runs.

Everything here is read only.  ``evals_list`` and ``evals_info`` read the registry
(:mod:`vietquant.evals.registry`); ``evals_items`` reads prompts (never targets) from the local
cache and refuses to download, so a missing cache is an error that names the CLI command;
``evals_score`` and ``training_reward`` grade one response in process; ``evals_compare`` reads two
``vietquant.evals.result/1`` files under the server's ``--root`` directories.  Nothing here samples
a model: generation belongs to ``vietquant evals run``.
"""

# ruff: noqa: E501  (tool descriptions are kept on one line per sentence)

from __future__ import annotations

import json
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

__all__ = ["MAX_ITEMS", "MAX_TEXT_CHARS", "install"]

MAX_ITEMS = 20
MAX_TEXT_CHARS = 200_000
_READ = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True,
         "openWorldHint": False}  # fmt: skip


def _evals_error(exc: Exception) -> ToolError:
    return ToolError(str(exc))


def _evals_list(args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.evals import registry
    from vietquant.evals.core import EvalError

    try:
        specs = registry.select(suite=args.get("suite"), domain=args.get("domain"),
                                tier=args.get("tier"))  # fmt: skip
    except EvalError as exc:
        raise _evals_error(exc) from None
    rows = [
        {"id": s.id, "title": s.title, "domain": s.domain, "family": s.family, "tier": s.tier,
         "license": s.license, "gated": s.gated, "commercial": s.commercial}
        for s in specs
    ]  # fmt: skip
    return {"benchmarks": rows, "count": len(rows)}


def _evals_info(args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.evals import registry
    from vietquant.evals.core import EvalError

    try:
        spec = registry.get(args["id"]).to_dict()
    except EvalError as exc:
        raise _evals_error(exc) from None
    reported = spec.pop("reported")
    return sanitize({"spec": spec, "reported": reported})


def _evals_items(args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.evals import registry
    from vietquant.evals.core import EvalError
    from vietquant.evals.fetch import fetch, load_items

    if args.get("offline", True) is not True:
        raise ToolError("evals_items reads the local cache only; it never downloads "
                        f"(run `vietquant evals fetch {args['id']}`)")  # fmt: skip
    limit = args.get("limit", 5)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 0 <= limit <= MAX_ITEMS:
        raise ToolError(f"limit must be a whole number from 0 to {MAX_ITEMS}")
    try:
        spec = registry.get(args["id"])
        split = args.get("split") or spec.eval_split
        try:
            fetch(spec, offline=True, split=split)
        except EvalError:
            note = (
                ""
                if split == spec.eval_split
                else f"; for split {split!r} use `vietquant evals export {spec.id} --split {split}`"
            )
            raise ToolError(
                f"{spec.id} is not in the local cache; run `vietquant evals fetch {spec.id}` "
                f"first{note}"
            ) from None
        items = load_items(spec.id, split=split, limit=limit, offline=True)
    except (EvalError, OSError) as exc:
        raise _evals_error(exc) from None
    return sanitize({"id": spec.id, "split": split, "count": len(items),
                     "items": [i.to_dict(with_target=False) for i in items]})  # fmt: skip


def _text(args: dict[str, Any], key: str) -> str:
    value = args[key]
    if not isinstance(value, str):
        raise ToolError(f"{key} must be a string")
    return value


def _evals_score(args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.evals.core import EvalError, Target, score

    response = _text(args, "response")
    try:
        target = Target.from_dict(args["target"])
        graded = score(target, response)
    except (EvalError, TypeError, ValueError, KeyError, AttributeError) as exc:
        raise ToolError(f"cannot grade: {exc}") from None
    return sanitize({"scorer": target.scorer, "score": graded.value, "read": graded.read,
                     "label": graded.label, "detail": graded.detail})  # fmt: skip


def _training_reward(args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.training.rewards import breakdown

    completion = args["completion"]
    if not isinstance(completion, str | list):
        raise ToolError("completion must be a string or a list of chat messages")
    truth = args["ground_truth"]
    if isinstance(truth, str):
        try:
            json.loads(truth)
        except ValueError:
            raise ToolError("ground_truth is not valid JSON") from None
    try:
        parts = breakdown(completion, truth)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ToolError(f"cannot compute the reward: {exc}") from None
    return sanitize({"reward": parts.total, "breakdown": parts.to_dict()})


def _evals_compare(session: ResearchSession, args: dict[str, Any]) -> dict[str, Any]:
    from vietquant.evals import compare, report
    from vietquant.evals.core import EvalError

    paths = [session._resolve_csv(args[key]) for key in ("a_path", "b_path")]
    try:
        a, b = (report.load_result(p) for p in paths)
        outcome = compare.compare(a, b)
    except (EvalError, OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
        raise ToolError(f"cannot compare: {exc}") from None
    return sanitize(outcome)


def install(session: ResearchSession) -> None:
    """Register the evals tools on ``session``."""
    session.add_tool(Tool(
        "evals_list", "List post-training evals",
        "List the public benchmarks of the eval registry: id, title, domain, family, tier, licence "
        "and whether the data is gated or restricted to non-commercial use. Filter by suite, "
        "domain or tier.",
        _obj({"suite": _STR, "domain": _STR, "tier": _STR}),
        _out({"benchmarks": {"type": "array", "items": _OBJ}, "count": _INT}, ["benchmarks", "count"]),
        _evals_list, _READ,
    ))  # fmt: skip
    session.add_tool(Tool(
        "evals_info", "Describe one eval",
        "The full spec of one benchmark (sources with pinned revisions, splits, metric, scorer, "
        "licence, paper) and the scores others have published for it, each with its source URL "
        "and date. Published scores are context, never mixed with own results.",
        _obj({"id": _STR}, ["id"]),
        _out({"spec": _OBJ, "reported": {"type": "array", "items": _OBJ}}, ["spec", "reported"]),
        _evals_info, _READ,
    ))  # fmt: skip
    session.add_tool(Tool(
        "evals_items", "Read eval prompts from the cache",
        f"The first prompts (at most {MAX_ITEMS}) of one benchmark split, without their targets, "
        "read from the local cache only. If the data is not fetched this is an error that names "
        "`vietquant evals fetch ID`; the server never downloads.",
        _obj({"id": _STR, "split": _STR,
              "limit": {"type": "integer", "minimum": 0, "maximum": MAX_ITEMS, "default": 5},
              "offline": {"type": "boolean", "default": True,
                          "description": "must be true: the server never downloads"}}, ["id"]),  # fmt: skip
        _out({"id": _STR, "split": _STR, "count": _INT, "items": {"type": "array", "items": _OBJ}},
             ["id", "count", "items"]),
        _evals_items, _READ,
    ))  # fmt: skip
    session.add_tool(Tool(
        "evals_score", "Grade one response",
        "Grade one response against a Target (`scorer`, `value`, optional `options`, `rel`, "
        "`abs_tol`, `meta`) with the scorer it names. Returns the score in [0, 1], what was read "
        "from the response, the predicted label for label scorers and the detail. The `judge` "
        "scorer needs a model endpoint and is refused here.",
        _obj({"target": {**_OBJ, "description": "a Target: {scorer, value, options?, rel?, abs_tol?, meta?}"},
              "response": {"type": "string", "maxLength": MAX_TEXT_CHARS}}, ["target", "response"]),  # fmt: skip
        _out({"scorer": _STR, "score": {"type": "number"}, "read": {"type": ["string", "null"]},
              "label": {"type": ["string", "null"]}, "detail": _STR}, ["scorer", "score"]),
        _evals_score, _READ,
    ))  # fmt: skip
    session.add_tool(Tool(
        "training_reward", "Compute a training reward",
        "The reward of one completion against a ground truth (a Target or an Answer, as an object "
        "or a JSON string), with its breakdown: correctness, format and length parts, the scorer "
        "and what it read. The same function the reward server and the RL integrations call.",
        _obj({"completion": {"type": ["string", "array"], "description": "text, or chat messages"},
              "ground_truth": {"type": ["object", "string"],
                               "description": "a Target or Answer object, or its JSON"}},
             ["completion", "ground_truth"]),  # fmt: skip
        _out({"reward": {"type": "number"}, "breakdown": _OBJ}, ["reward", "breakdown"]),
        _training_reward, _READ,
    ))  # fmt: skip
    session.add_tool(Tool(
        "evals_compare", "Compare two eval runs",
        "Paired, group-clustered bootstrap of mean(B) - mean(A) over the items graded in both "
        "result files, with a confidence interval and, for pass/fail scores, McNemar's test. Items "
        "whose request or judge failed are left out (`n_failed_a`, `n_failed_b`). Both files are "
        "`vietquant.evals.result/1` JSON under the server's --root.",
        _obj({"a_path": _STR, "b_path": _STR}, ["a_path", "b_path"]),
        _out({"benchmark": _STR, "diff": {"type": "number"}, "significant": _BOOL},
             ["benchmark", "diff", "significant"]),
        lambda args: _evals_compare(session, args), _READ,
    ))  # fmt: skip
