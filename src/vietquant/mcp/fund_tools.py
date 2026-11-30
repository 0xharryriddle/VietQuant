"""MCP ``fund`` toolset: run a simulated hedge fund from one spec and read its report.

``fund_run`` takes the strict fund spec of :mod:`vietquant.fund.runner` (synthetic global
universe, pods, platform, fee terms, investors, risk) and returns the
:class:`~vietquant.fund.report.FundReport` as JSON plus the Markdown letter/risk report as an
embedded resource.  Every pod backtest is recorded as one counted trial of the session study, so
a fund assembled from many tries is priced into ``study_report``.

Bounds (the agent owns no machine): at most 8 pods, 2000 calendar days of history, 50 investors;
no ``study``, ``*_file`` or other path-reading keys; the trial budget must cover every pod.
Results are simulations, and the report says so.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vietquant.mcp.registry import ToolOutput, embedded_text
from vietquant.mcp.tools import (
    _OBJ,
    _RECORDS,
    _STR,
    Tool,
    ToolError,
    _obj,
    _out,
    _reject_file_params,
    code_version,
    fingerprint_config,
    sanitize,
)

if TYPE_CHECKING:
    from vietquant.mcp.tools import ResearchSession

__all__ = ["MAX_INVESTORS", "MAX_PERIODS", "MAX_PODS", "install"]

MAX_PODS = 8
MAX_PERIODS = 2000
MAX_INVESTORS = 50
MAX_PATH_POINTS = 260
_FORBIDDEN = ("study", "macro", "store")


def _thin(rows: list[Any], limit: int) -> list[Any]:
    if len(rows) <= limit:
        return rows
    step = -(-len(rows) // limit)
    kept = rows[::step]
    if (len(rows) - 1) % step:
        kept.append(rows[-1])
    return kept


def _fund_run(session: ResearchSession, args: dict[str, Any]) -> ToolOutput:
    from vietquant.fund.runner import FundConfigError, parse_fund_spec, run_fund

    spec = args["spec"]
    if isinstance(spec, dict):
        blocked = [k for k in _FORBIDDEN if k in spec]
        if blocked:
            raise ToolError(
                f"spec keys {blocked} are not available over MCP; the session study counts the "
                "trials"
            )
    _reject_file_params(spec)
    try:
        parsed = parse_fund_spec(spec)
    except FundConfigError as exc:
        raise ToolError(str(exc)) from None
    if len(parsed.pods) > MAX_PODS:
        raise ToolError(f"fund_run allows at most {MAX_PODS} pods, got {len(parsed.pods)}")
    if parsed.periods > MAX_PERIODS:
        raise ToolError(f"fund_run allows at most {MAX_PERIODS} periods, got {parsed.periods}")
    if parsed.n_investors > MAX_INVESTORS:
        raise ToolError(
            f"fund_run allows at most {MAX_INVESTORS} investors, got {parsed.n_investors}"
        )
    state = session.budget_state()
    remaining = state["remaining"]
    if remaining is not None and remaining < len(parsed.pods):
        raise ToolError(
            f"trial budget too small: the fund needs {len(parsed.pods)} trials (one per pod) "
            f"and {remaining} remain of {state['max_trials']}"
        )
    try:
        run = run_fund(parsed, study=session.study, study_source="agent")
    except FundConfigError as exc:
        raise ToolError(str(exc)) from None
    except (ValueError, TypeError, ArithmeticError) as exc:
        raise ToolError(f"fund run failed: {type(exc).__name__}: {exc}") from None
    report = run.report()
    payload = report.to_dict()
    total = len(payload["nav_path"])
    payload["nav_path"] = _thin(payload["nav_path"], MAX_PATH_POINTS)
    payload["nav_path_points"] = {"total": total, "returned": len(payload["nav_path"])}
    payload["evidence"] = {
        "config_hash": fingerprint_config(parsed.raw),
        "code_version": code_version(),
        "study": session.study.name,
        "trial_ids": list(run.trial_ids),
        "n_trials": run.n_trials,
        "seed": run.seed,
    }
    uri = f"vietquant://funds/{payload['evidence']['config_hash'][:12]}/report.md"
    markdown = embedded_text(uri, report.to_markdown(), "text/markdown")
    return ToolOutput(sanitize(payload), content=(markdown,))


def install(session: ResearchSession) -> None:
    """Register the fund tools on ``session``."""
    session.add_tool(
        Tool(
            "fund_run",
            "Run a simulated hedge fund",
            "Run a simulated multi-strategy fund from a fund spec: a synthetic global universe "
            "(CME futures, G10 FX, crypto perps), pods that each backtest a registered strategy, "
            "a pod platform (allocation, drawdown ladder, vol target, PM payout), fund fee terms "
            "with equalisation or series accounting, dated investor orders with gates, and a "
            "risk report (exposures, VaR/ES, stress, liquidity, limits). Returns the report "
            "(JSON) and the investor letter / risk report as Markdown. Every pod backtest is one "
            "counted trial in the session study. Limits: 8 pods, 2000 periods, 50 investors. "
            "Results are simulations on synthetic data.",
            _obj(
                {
                    "spec": {
                        **_OBJ,
                        "description": "fund spec: universe, pods, fund (investors, terms), "
                        "optional platform, risk, analysis, title, seed. See "
                        "examples/fund/global_multistrat.json.",
                    }
                },
                ["spec"],
            ),
            _out(
                {
                    "title": _STR,
                    "disclaimer": _STR,
                    "meta": _OBJ,
                    "nav": _OBJ,
                    "fees": _OBJ,
                    "performance": _OBJ,
                    "risk": _OBJ,
                    "invariants": _OBJ,
                    "research": _OBJ,
                    "evidence": _OBJ,
                },
                ["title", "disclaimer", "nav", "evidence"],
            ),
            lambda args: _fund_run(session, args),
            {**_RECORDS, "openWorldHint": False},
        )
    )
