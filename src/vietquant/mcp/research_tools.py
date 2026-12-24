"""Research-capability tools of the MCP server: search, walk-forward, factors, audits, labels,
portfolio construction and analytics, all inside the harness' budget and seal.

Rules every tool here follows:

* **Charge before running.**  A tool that evaluates candidates states its maximum number of
  trials up front; when ``used + reserved`` would exceed ``--max-trials`` it refuses and runs
  nothing.  Candidates the engine rejects as invalid are not recorded, so the study never holds
  more trials than were reserved.
* **Every evaluation is a study trial.**  Search evaluations, factor candidates and portfolio
  allocations are recorded in the study by the engines themselves; ``evidence.trial_ids`` lists
  the trials this call created.
* **Sealed bars are invisible.**  Every tool works on :meth:`ResearchSession._visible`.
* **Bounded.**  Sizes, rows and wall-clock timeouts are capped; timeouts are cooperative (checked
  between evaluations), so one single evaluation still runs to completion.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from vietquant import analytics as va
from vietquant import lab
from vietquant.backtest.config import research_view_config
from vietquant.backtest.strategy import build_strategy
from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData
from vietquant.data.spec import LoadedData
from vietquant.experiments.registry import canonical_json, code_version
from vietquant.mcp.tools import (
    _BOOL,
    _INT,
    _OBJ,
    _STR,
    _STRATEGY_FIELDS,
    Tool,
    ToolError,
    _obj,
    _out,
    _period,
    fingerprint_config,
    sanitize,
)
from vietquant.research import search
from vietquant.research.study import StudyError

if TYPE_CHECKING:
    from vietquant.mcp.tools import ResearchSession

MAX_CALL_TRIALS = 5000  # most trials one call may reserve
MAX_SEARCH_TRIALS = 500  # n_trials of one search (per fold for walk-forward)
MAX_FACTOR_CANDIDATES = 500
MAX_EXPRESSIONS = 50
MAX_EXPRESSION_CHARS = 500
MAX_DIMENSIONS = 16
MAX_CHOICES = 200
MAX_BOUND = 1e15  # magnitude of a dimension's low, high or step
MAX_FOLDS = 60
MAX_PORTFOLIO_ASSETS = 40
MAX_PORTFOLIO_BARS = 1000
MAX_ROWS = 200
DEFAULT_TIMEOUT = 120.0
MAX_TIMEOUT = 900.0
_NUMBER = {"type": "number"}
_TIMEOUT = {
    "type": "number",
    "minimum": 1,
    "maximum": MAX_TIMEOUT,
    "description": f"cooperative wall-clock limit in seconds (default {DEFAULT_TIMEOUT:g})",
}
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,63}$")
_DIM_KEYS = {"type", "low", "high", "min", "max", "log", "step", "choices"}

_EVIDENCE = _out(
    {
        "config_hash": _STR,
        "data_fingerprint": _STR,
        "code_version": _STR,
        "study": _STR,
        "n_trials": _INT,
        "trials_reserved": _INT,
        "trials_recorded": _INT,
        "trial_ids": {"type": "array", "items": _INT},
        "trial_ids_truncated": _BOOL,
        "research_view": _BOOL,
        "result_sha256": _STR,
    },
    [
        "config_hash",
        "data_fingerprint",
        "code_version",
        "study",
        "n_trials",
        "trials_reserved",
        "trials_recorded",
        "trial_ids",
        "research_view",
        "result_sha256",
    ],
)

_DIMENSION = {
    "description": (
        "one search dimension: a list of choices, or {type: int|float|categorical, low, high, "
        "log, step} / {type: categorical, choices}"
    ),
    "type": ["object", "array"],
}
_SPACE = {
    "type": "object",
    "description": (
        "search space {name: dimension}; a bare name sets strategy.params.<name>, a dotted name "
        "(costs.commission_bps, account.initial_cash) sets that path of the run config"
    ),
}
_SEARCH_FIELDS: dict[str, Any] = {
    **_STRATEGY_FIELDS,
    "space": _SPACE,
    "sampler": {"type": "string", "description": "search sampler name (random, grid, tpe, ...)"},
    "objective": {
        "type": "string",
        "maxLength": 64,
        "description": "metric to maximise, e.g. sharpe, sortino, calmar, total_return; "
        "'-name' minimises",
    },
    "seed": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1},
    "timeout": _TIMEOUT,
}
_FACTOR_COMMON: dict[str, Any] = {
    "dataset": {"type": "string"},
    "metric": {"type": "string", "enum": ["rank_ic", "ic_ir", "sharpe"]},
    "horizon": {"type": "integer", "minimum": 1, "maximum": 60},
    "holdout": {
        "type": "number",
        "minimum": 0.05,
        "maximum": 0.5,
        "description": "fraction of the research window held out of scoring (read once for the "
        "leaderboard; not the lockbox)",
    },
    "min_names": {"type": "integer", "minimum": 3, "maximum": 64},
    "top": {"type": "integer", "minimum": 1, "maximum": 50},
    "periods_per_year": _STRATEGY_FIELDS["periods_per_year"],
}


def _view_evaluator(
    config: dict[str, Any],
    view: MarketData,
    instruments: dict,
    print_: str,
    guard: Any = None,
    *,
    synthetic: bool,
    symbols: Sequence[str],
    seal: int | None,
):
    """A LabEvaluator that runs on ``view`` (the research view) instead of loading ``data``.

    ``guard`` re-checks the spec of every trial after the search parameters were applied.  The
    spec is checked against ``symbols`` (the whole dataset's); what belongs to the symbols the
    view hides is dropped, and so are the listing ends after a ``seal``-ed view or after a
    window that ends before the view does
    (:func:`~vietquant.backtest.config.research_view_config`).  The view of a synthetic dataset
    stays synthetic, so any clock inferred from it is 252 for daily calendar-day bars, as on the
    dataset itself."""
    from vietquant.research.optimize import _ResearchViewEvaluator

    loaded = LoadedData(instruments, view, "synthetic" if synthetic else "research view")
    return _ResearchViewEvaluator(config, loaded, print_, guard, symbols, seal)


def _guard_spec(spec: dict[str, Any], contain: Any) -> dict[str, Any]:
    """The trial spec with every file-bearing key refused or contained (``data`` is the
    session's own dataset handle and is not an input here)."""
    body = {k: v for k, v in spec.items() if k != "data"}
    clean = lab.guard_untrusted_config(body, contain)
    return {**clean, "data": spec["data"]} if "data" in spec else clean  # type: ignore[no-any-return]


def session_guard(session: ResearchSession) -> Any:
    """The picklable per-trial guard of an MCP search: no file outside ``--root``, no SQL."""
    from functools import partial

    return partial(_guard_spec, contain=session.contain_file)


def _timeout(args: Mapping[str, Any]) -> float:
    return float(args.get("timeout", DEFAULT_TIMEOUT))


class _Capped:
    """Wraps a proposer: at most ``limit`` expressions in total and none after the deadline."""

    def __init__(self, inner: Any, limit: int, deadline: float) -> None:
        self.inner, self.left, self.deadline = inner, limit, deadline
        self.timed_out = False

    def propose(self, history: Sequence[Any]) -> list[str]:
        if self.left <= 0:
            return []
        if time.monotonic() > self.deadline:
            self.timed_out = True
            return []
        out = [str(x) for x in self.inner.propose(history)][: self.left]
        self.left -= len(out)
        return out


class _Fixed:
    """Proposes a fixed list once."""

    def __init__(self, expressions: Sequence[str]) -> None:
        self.pending: list[str] | None = list(expressions)

    def propose(self, history: Sequence[Any]) -> list[str]:
        out, self.pending = self.pending or [], None
        return out


def _clean_space(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Whitelisted search dimensions: no data paths, no ``*_file`` names, bounded choices."""
    if not raw:
        raise ToolError("space must define at least one dimension")
    if len(raw) > MAX_DIMENSIONS:
        raise ToolError(f"space has more than {MAX_DIMENSIONS} dimensions")
    dims: dict[str, Any] = {}
    for name, spec in raw.items():
        try:
            if not isinstance(name, str) or not _NAME.match(name):
                raise lab.LabConfigError("invalid name")
            lab.check_search_name(name)
        except lab.LabConfigError:
            raise ToolError(
                f"space dimension {name!r} is not allowed (names: letters, digits, '_' and '.'; "
                "a bare strategy parameter, or a dotted path under "
                f"{', '.join(sorted(lab.SEARCH_ROOTS))}; nothing that names data, files or SQL)"
            ) from None
        if isinstance(spec, list):
            dims[name] = _choices(name, spec)
        elif isinstance(spec, dict):
            extra = set(spec) - _DIM_KEYS
            if extra:
                raise ToolError(f"space[{name!r}] has unknown keys {sorted(extra)}")
            body = dict(spec)
            for key in ("low", "high", "min", "max", "step"):
                if key in body:
                    value = body[key]
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int | float)
                        or not math.isfinite(value)
                        or abs(value) > MAX_BOUND
                    ):
                        raise ToolError(
                            f"space[{name!r}].{key} must be a finite number of at most "
                            f"{MAX_BOUND:g} in magnitude"
                        )
            if "choices" in body:
                body["choices"] = _choices(name, body["choices"])
            dims[name] = body
        else:
            raise ToolError(f"space[{name!r}] must be a list of choices or an object")
    try:
        search.Space.from_spec({"params": dims})  # dimension errors are the caller's, not a crash
    except (search.SearchError, TypeError) as exc:
        raise ToolError(f"invalid space: {exc}") from None
    return dims


def _choices(name: str, values: Any) -> list[Any]:
    if not isinstance(values, list) or not 1 <= len(values) <= MAX_CHOICES:
        raise ToolError(f"space[{name!r}] needs 1..{MAX_CHOICES} choices")
    if any(isinstance(v, list | dict) or v is None for v in values):
        raise ToolError(f"space[{name!r}] choices must be numbers, strings or booleans")
    return values


class ResearchTools:
    """The tool implementations; one instance per :class:`ResearchSession`."""

    def __init__(self, session: ResearchSession) -> None:
        self.s = session

    # ------------------------------------------------------------------ shared mechanics
    def _reserve(self, trials: int, what: str) -> None:
        """Refuse before running when ``trials`` more would exceed the study budget."""
        if trials > MAX_CALL_TRIALS:
            raise ToolError(
                f"{what} would reserve {trials} trials; one call may reserve at most "
                f"{MAX_CALL_TRIALS}"
            )
        state = self.s.budget_state()
        limit = state["max_trials"]
        if limit is not None and state["n_trials"] + trials > limit:
            raise ToolError(
                f"trial budget: {what} needs up to {trials} trial(s) but only "
                f"{state['remaining']} of {limit} remain ({state['n_trials']} used); "
                "nothing was run"
            )

    def _last_seq(self) -> int:
        return max((t.seq for t in self.s.study.trials(with_returns=False)), default=0)

    @contextmanager
    def _guard(self, what: str, before: int):
        """Map engine errors to tool errors, saying how many trials were already counted."""
        try:
            yield
        except ToolError:
            raise
        except (
            StudyError,
            ValueError,
            TypeError,
            KeyError,
            ArithmeticError,
            RecursionError,
        ) as exc:
            kept = len([t for t in self.s.study.trials(with_returns=False) if t.seq > before])
            note = (
                f"; {kept} trial(s) were recorded before the failure and stay counted"
                if kept
                else ""
            )
            raise ToolError(f"{what} failed: {type(exc).__name__}: {exc}{note}") from None

    def _finish(
        self,
        payload: dict[str, Any],
        *,
        config: object,
        data_fingerprint: str,
        before: int,
        reserved: int,
        research_view: bool | None = None,
    ) -> dict[str, Any]:
        new = [t for t in self.s.study.trials(with_returns=False) if t.seq > before]
        payload = sanitize(payload)
        ids = [t.id for t in new]
        payload["evidence"] = {
            "config_hash": fingerprint_config(config),
            "data_fingerprint": data_fingerprint,
            "code_version": code_version(),
            "study": self.s.study.name,
            "n_trials": self.s.study.n_trials,
            "trials_reserved": reserved,
            "trials_recorded": len(new),
            "trial_ids": ids[:500],
            "trial_ids_truncated": len(ids) > 500,
            "research_view": self.s.study.sealed_start_ns is not None
            if research_view is None
            else research_view,
            "result_sha256": hashlib.sha256(canonical_json(payload).encode()).hexdigest(),
        }
        return payload

    def _view(self, handle: str) -> tuple[Any, MarketData, str]:
        dataset = self.s._dataset(handle)
        try:
            view = self.s._visible(dataset.data)
        except StudyError as exc:
            raise ToolError(str(exc)) from None
        return dataset, view, self.s._view_fingerprint(dataset, view)

    def _clock(
        self, dataset: Any, timeline: Sequence[int], args: Mapping[str, Any]
    ) -> va.Annualization:
        """The annualization of a tool call: ``periods_per_year`` if given, else inferred."""
        return va.resolve_periods_per_year(
            timeline, args.get("periods_per_year"), synthetic=dataset.synthetic_seed is not None
        )

    @staticmethod
    def _show_clock(payload: dict[str, Any], clock: va.Annualization) -> None:
        """Report the annualization of a tool call in its payload."""
        payload["periods_per_year"] = clock.periods_per_year
        payload["periods_per_year_inferred"] = clock.inferred

    def _search_setup(
        self, args: dict[str, Any]
    ) -> tuple[Any, Any, dict, va.Annualization, str, dict]:
        """Dataset, evaluator over the research view, space, annualization, view print, record
        cfg.  Every trial of the search shares the annualization of the whole research view."""
        dataset, view, view_print = self._view(args["dataset"])
        dataset, _, instruments, strategy, record = self.s._prepare(args)
        space = _clean_space(args.get("space") or {})
        clock = self._clock(dataset, view.timeline, args)
        lab_config = {
            "data": {"dataset": dataset.fingerprint},
            "strategy": strategy,
            **{k: v for k, v in record.items() if k not in ("dataset", "strategy")},
            "analysis": {"periods_per_year": clock.periods_per_year},
        }
        evaluator = _view_evaluator(
            lab_config,
            view,
            dict(dataset.instruments),
            view_print,
            session_guard(self.s),
            synthetic=dataset.synthetic_seed is not None,
            symbols=dataset.data.symbols,
            seal=self.s.study.sealed_start_ns,
        )
        return dataset, evaluator, space, clock, view_print, record

    # ------------------------------------------------------------------ optimize
    def optimize(self, args: dict[str, Any]) -> dict[str, Any]:
        from vietquant.research import optimize as ro

        n_trials = args.get("n_trials", 30)
        self._reserve(n_trials, "optimize")
        _, evaluator, space, clock, view_print, record = self._search_setup(args)
        before = self._last_seq()
        config = {
            "tool": "optimize",
            "base": record,
            "space": space,
            "sampler": args.get("sampler", "random"),
            "objective": args.get("objective"),
            "n_trials": n_trials,
            "seed": args.get("seed", 0),
        }
        with self._guard("optimize", before):
            result = ro.optimize(
                evaluator,
                {"params": space},
                sampler=args.get("sampler", "random"),
                n_trials=n_trials,
                objective=args.get("objective"),
                workers=1,
                engine="serial",
                study=self.s.study,
                seed=args.get("seed", 0),
                timeout=_timeout(args),
            )
        ranked = sorted(
            (t for t in result.trials if t.score is not None),
            key=lambda t: (-t.score, t.index),  # type: ignore[operator]
        )
        keep = ("sharpe", "sortino", "calmar", "total_return", "max_drawdown")
        top = [
            {
                "index": t.index,
                "params": t.params,
                "budget": t.budget,
                "score": t.score,
                "metrics": {k: t.metrics.get(k) for k in keep if k in t.metrics},
            }
            for t in ranked[:20]
        ]
        payload = {
            "best_params": result.best_params,
            "best_score": result.best_score,
            "best_metrics": {k: result.best_metrics.get(k) for k in keep},
            "objective": result.objective,
            "sampler": result.sampler,
            "seed": result.seed,
            "trials": {
                "requested": n_trials,
                "evaluated": result.n_evaluated,
                "cached": result.n_cached,
                "invalid": result.n_invalid,
                "recorded": result.n_recorded,
            },
            "timed_out": result.timed_out,
            "top": top,
            "note": "best_score is in-sample on the research view; judge it with study_report "
            "(deflated Sharpe over every trial), not on its own.",
        }
        self._show_clock(payload, clock)
        return self._finish(
            payload, config=config, data_fingerprint=view_print, before=before, reserved=n_trials
        )

    # ------------------------------------------------------------------ walk_forward
    @staticmethod
    def _splitter(spec: Mapping[str, Any]) -> Any:
        from vietquant.research.splitter import Splitter, SplitterError

        kind = spec.get("kind", "rolling")
        common = {"purge": spec.get("purge", 0), "embargo": spec.get("embargo", 0)}
        try:
            if kind == "rolling":
                return Splitter.rolling(
                    spec["train"],
                    spec["test"],
                    spec.get("step"),
                    anchored=spec.get("anchored", False),
                    **common,
                )
            if kind == "expanding":
                return Splitter.expanding(spec["train"], spec["test"], spec.get("step"), **common)
            return Splitter.calendar(
                spec.get("freq", "year"),
                spec.get("train_periods", 3),
                spec.get("test_periods", 1),
                spec.get("step_periods"),
                anchored=spec.get("anchored", False),
                **common,
            )
        except KeyError as exc:
            raise ToolError(f"splitter kind {kind!r} needs {exc.args[0]!r}") from None
        except SplitterError as exc:
            raise ToolError(str(exc)) from None

    def walk_forward(self, args: dict[str, Any]) -> dict[str, Any]:
        from vietquant.research import optimize as ro
        from vietquant.research.splitter import SplitterError

        n_trials = args.get("n_trials", 20)
        _, evaluator, space, clock, view_print, record = self._search_setup(args)
        splitter = self._splitter(args["splitter"])
        try:
            folds = splitter.split(list(evaluator.timeline()))
        except SplitterError as exc:
            raise ToolError(str(exc)) from None
        if len(folds) > MAX_FOLDS:
            raise ToolError(f"the splitter makes {len(folds)} folds; at most {MAX_FOLDS} allowed")
        reserved = n_trials * len(folds)
        self._reserve(reserved, f"walk_forward ({len(folds)} folds x {n_trials} trials)")
        before = self._last_seq()
        config = {
            "tool": "walk_forward",
            "base": record,
            "space": space,
            "splitter": dict(args["splitter"]),
            "sampler": args.get("sampler", "random"),
            "objective": args.get("objective"),
            "n_trials": n_trials,
            "seed": args.get("seed", 0),
        }
        with self._guard("walk_forward", before):
            result = ro.walk_forward_optimize(
                evaluator,
                {"params": space},
                splitter,
                sampler=args.get("sampler", "random"),
                n_trials=n_trials,
                objective=args.get("objective"),
                workers=1,
                engine="serial",
                study=self.s.study,
                seed=args.get("seed", 0),
                timeout=_timeout(args),
                rank_candidates=args.get("rank_candidates", True),
            )
        payload = result.to_dict()
        payload["n_folds_planned"] = len(folds)
        payload["period"] = _period(result.oos_timestamps) if result.oos_timestamps else None
        payload["note"] = (
            "oos_metrics stitch the test windows only; every search trial of every fold is a "
            "study trial. The confirmation runs on test windows are not new trials."
        )
        self._show_clock(payload, clock)
        return self._finish(
            payload, config=config, data_fingerprint=view_print, before=before, reserved=reserved
        )

    # ------------------------------------------------------------------ factors
    def _mine(
        self,
        args: dict[str, Any],
        proposer: Any,
        *,
        rounds: int,
        limit: int,
        source: str,
        tool: str,
    ) -> dict[str, Any]:
        from vietquant.research.mining import mine

        dataset, _, view_print = self._view(args["dataset"])
        before = self._last_seq()
        deadline = time.monotonic() + _timeout(args)
        capped = _Capped(proposer, limit, deadline)
        with self._guard(tool, before):
            result = mine(
                self.s.study,
                dataset.data,
                capped,
                rounds=rounds,
                metric=args.get("metric", "rank_ic"),
                horizon=args.get("horizon", 1),
                holdout=args.get("holdout"),
                min_names=args.get("min_names", 5),
                top=args.get("top", 10),
                source=source,
                periods_per_year=self._clock(dataset, dataset.data.timeline, args).periods_per_year,
                data_fingerprint=view_print,
            )
        report = result.report.to_dict()
        payload = {
            "leaderboard": result.leaderboard.to_dict(),
            "trials": {
                "reserved": limit,
                "recorded": result.n_recorded,
                "invalid": result.n_invalid,
                "duplicates": result.n_duplicates,
            },
            "train_range": [t.isoformat() for t in result.train_range],
            "holdout_range": None
            if result.holdout_range is None
            else [t.isoformat() for t in result.holdout_range],
            "verdict": report.get("verdict"),
            "timed_out": capped.timed_out,
            "notes": list(result.notes),
        }
        config = {
            "tool": tool,
            "dataset": dataset.fingerprint,
            **{k: v for k, v in args.items() if k != "dataset"},
        }
        return self._finish(
            payload, config=config, data_fingerprint=view_print, before=before, reserved=limit
        )

    def factor_eval(self, args: dict[str, Any]) -> dict[str, Any]:
        expressions = list(dict.fromkeys(args["expressions"]))
        self._reserve(len(expressions), "factor_eval")
        return self._mine(
            args,
            _Fixed(expressions),
            rounds=1,
            limit=len(expressions),
            source="agent:factor_eval",
            tool="factor_eval",
        )

    def factor_mine(self, args: dict[str, Any]) -> dict[str, Any]:
        from vietquant.research.mining import make_proposer

        n = args.get("n_candidates", 50)
        self._reserve(n, "factor_mine")
        batch = args.get("batch", 8)
        options: dict[str, Any] = {"name": args.get("proposer", "grammar_random"), "batch": batch}
        if options["name"] == "grammar_random":
            options["depth"] = args.get("depth", 3)
        try:
            proposer = make_proposer(options, seed=args.get("seed", 0))
        except (ValueError, TypeError) as exc:
            raise ToolError(f"cannot build the proposer: {exc}") from None
        return self._mine(
            args, proposer, rounds=n, limit=n, source="agent:factor_mine", tool="factor_mine"
        )

    # ------------------------------------------------------------------ audit_lookahead
    def audit_lookahead(self, args: dict[str, Any]) -> dict[str, Any]:
        from vietquant.research.lookahead import audit_lookahead

        dataset, view, view_print = self._view(args["dataset"])
        _, config, instruments, strategy, record = self.s._prepare(args)
        sealed = self.s.study.sealed_start_ns is not None
        config = research_view_config(config, dataset.data.symbols, view, cut=sealed)
        instruments = {s: instruments[s] for s in view.symbols}
        deadline = time.monotonic() + _timeout(args)

        def factory(data: MarketData) -> Any:
            if time.monotonic() > deadline:
                raise ToolError("audit_lookahead timed out; lower n_signals or n_quiet")
            return build_strategy(strategy["name"], strategy["params"])

        before = self._last_seq()
        with self._guard("audit_lookahead", before):
            report = audit_lookahead(
                factory,
                view,
                instruments,
                config,
                n_signals=args.get("n_signals", 10),
                n_quiet=args.get("n_quiet"),
                seed=args.get("seed", 0),
            )
        payload = {
            "audit": report.to_dict(),
            "trials": {"reserved": 0, "recorded": 0},
            "note": "an audit reports bias, not performance, so it is not a study trial; it "
            "ran on the research view only. audit.coverage lists the checked and unchecked "
            "decision times; a pass on a sample is not proof that no decision looks ahead.",
        }
        config_id = {"tool": "audit_lookahead", **record, "seed": args.get("seed", 0)}
        return self._finish(
            payload, config=config_id, data_fingerprint=view_print, before=before, reserved=0
        )

    # ------------------------------------------------------------------ labels
    def labels(self, args: dict[str, Any]) -> dict[str, Any]:
        from vietquant.features.events import daily_vol
        from vietquant.features.labels import triple_barrier

        dataset, view, view_print = self._view(args["dataset"])
        symbol = args.get("symbol", view.symbols[0])
        if symbol not in view.symbols:
            raise ToolError(f"unknown symbol {symbol!r}; dataset symbols: {list(view.symbols)}")
        stamps, close = view.series(symbol, "close")
        cols = {f: [float(v) for v in view.series(symbol, f)[1]] for f in ("open", "high", "low")}
        closes = [float(v) for v in close]
        when = [from_ns(t) for t in stamps]
        before = self._last_seq()
        with self._guard("labels", before):
            if "vol_span" in args:
                target: Any = daily_vol(closes, when, args["vol_span"])
            else:
                target = args.get("target", 0.02)
            table = triple_barrier(
                closes,
                when,
                target=target,
                pt_sl=(args.get("pt", 1.0), args.get("sl", 1.0)),
                vertical_bars=args.get("vertical_bars", 10),
                min_ret=args.get("min_ret", 0.0),
                side=args.get("side"),
                open=cols["open"],
                high=cols["high"],
                low=cols["low"],
                intrabar=args.get("intrabar", "pessimistic"),
                entry=args.get("entry", "close"),
                symbol=symbol,
            )
        rows = list(table.rows())
        counts: dict[str, dict[str, int]] = {"touch": {}, "label": {}}
        for row in rows:
            for key in ("touch", "label"):
                counts[key][str(row[key])] = counts[key].get(str(row[key]), 0) + 1
        rets = [float(r["ret"]) for r in rows if isinstance(r["ret"], int | float)]
        held = [int(r["bars_held"]) for r in rows if isinstance(r["bars_held"], int)]  # type: ignore[call-overload]
        shown = rows[: args.get("max_rows", 50)]
        payload = {
            "symbol": symbol,
            "period": _period(stamps),
            "n_events": len(rows),
            "by_touch": counts["touch"],
            "by_label": counts["label"],
            "mean_ret": math.fsum(rets) / len(rets) if rets else None,
            "mean_bars_held": math.fsum(held) / len(held) if held else None,
            "columns": list(table.to_dict()),
            "rows": [
                {k: v for k, v in r.items() if k not in ("label_end", "symbol")} for r in shown
            ],
            "rows_truncated": len(rows) > len(shown),
            "trials": {"reserved": 0, "recorded": 0},
            "note": "labels describe the research view only and score no strategy, so they are "
            "not study trials; models trained on them must be recorded as trials.",
        }
        config = {
            "tool": "labels",
            "dataset": dataset.fingerprint,
            **{k: v for k, v in args.items() if k != "dataset"},
        }
        return self._finish(
            payload, config=config, data_fingerprint=view_print, before=before, reserved=0
        )

    # ------------------------------------------------------------------ portfolio_optimize
    def portfolio_optimize(self, args: dict[str, Any]) -> dict[str, Any]:
        from vietquant import portfolio as pf
        from vietquant.portfolio.hierarchical import herc, nco
        from vietquant.research.optimize import metrics_from_returns

        self._reserve(1, "portfolio_optimize")
        dataset, view, view_print = self._view(args["dataset"])
        symbols = list(args.get("symbols") or view.symbols)
        unknown = [s for s in symbols if s not in view.symbols]
        if unknown or len(set(symbols)) != len(symbols):
            raise ToolError(f"symbols must be distinct dataset symbols; bad: {unknown or symbols}")
        if not 2 <= len(symbols) <= MAX_PORTFOLIO_ASSETS:
            raise ToolError(f"portfolio_optimize needs 2..{MAX_PORTFOLIO_ASSETS} symbols")
        series = {s: dict(zip(*view.series(s, "close"), strict=True)) for s in symbols}
        common = sorted(set.intersection(*(set(v) for v in series.values())))
        lookback = args.get("lookback", 252)
        common = common[-(lookback + 1) :]
        if len(common) < 31:
            raise ToolError("fewer than 30 common return observations in the research view")
        rows = [
            [float(series[s][b]) / float(series[s][a]) - 1.0 for s in symbols]
            for a, b in zip(common, common[1:], strict=False)
        ]
        method = args["method"]
        before = self._last_seq()
        constraints = pf.Constraints(
            long_only=args.get("long_only", True), upper=args.get("max_weight")
        )
        with self._guard("portfolio_optimize", before):
            if method == "mean_risk":
                alloc = pf.optimize(
                    "mean_risk",
                    returns=rows,
                    measure=args.get("measure", "cvar"),
                    objective=args.get("objective", "min_risk"),
                    level=args.get("level", 0.95),
                    risk_aversion=args.get("risk_aversion", 1.0),
                    constraints=constraints,
                    names=symbols,
                )
            elif method == "herc":
                alloc = herc(
                    rows,
                    measure=args.get("risk_measure", "variance"),
                    linkage_method=args.get("linkage", "ward"),
                    distance=args.get("distance", "pearson"),
                    n_clusters=args.get("n_clusters", "gap"),
                    names=symbols,
                )
            else:
                alloc = nco(
                    rows,
                    inner=args.get("inner", "min_variance"),
                    outer=args.get("outer", "min_variance"),
                    linkage_method=args.get("linkage", "ward"),
                    distance=args.get("distance", "pearson"),
                    n_clusters=args.get("n_clusters", "gap"),
                    names=symbols,
                )
            weights = list(alloc.weights)
            series_r = [math.fsum(w * r for w, r in zip(weights, row, strict=True)) for row in rows]
            clock = self._clock(dataset, common, args)
            ppy = clock.periods_per_year
            config = {
                "tool": "portfolio_optimize",
                "dataset": dataset.fingerprint,
                **{k: v for k, v in args.items() if k != "dataset"},
                "symbols": symbols,
            }
            self.s.study.record(
                series_r,
                config=config,
                kind="custom",
                source="agent:portfolio",
                label=f"{method} on {dataset.handle}",
                periods_per_year=ppy,
                timestamps=common[1:],
                data_fingerprint=view_print,
            )
            in_sample = metrics_from_returns(series_r, ppy)
        payload = {
            "method": alloc.method,
            "weights": alloc.as_dict(),
            "cash": alloc.cash,
            "objective": alloc.objective,
            "converged": alloc.converged,
            "info": dict(alloc.info),
            "notes": list(alloc.notes),
            "in_sample": in_sample,
            "period": _period(common[1:]),
            "n_observations": len(rows),
            "trials": {"reserved": 1, "recorded": 1},
            "note": "weights and in_sample metrics use the same research-view window: they are "
            "optimistic. The allocation is recorded as one study trial.",
        }
        self._show_clock(payload, clock)
        return self._finish(
            payload, config=config, data_fingerprint=view_print, before=before, reserved=1
        )

    # ------------------------------------------------------------------ analytics
    def analytics(self, args: dict[str, Any]) -> dict[str, Any]:
        wanted = args["trial_id"]
        trial = next((t for t in self.s.study.trials() if t.id == wanted), None)
        if trial is None:
            raise ToolError(f"study {self.s.study.name!r} has no trial with id {wanted}")
        returns, stamps = list(trial.returns), list(trial.timestamps or ())
        sealed = self.s.study.sealed_start_ns
        if sealed is not None and stamps:
            keep = [i for i, t in enumerate(stamps) if t < sealed]
            returns, stamps = [returns[i] for i in keep], [stamps[i] for i in keep]
        if len(returns) < 3:
            raise ToolError("the trial has fewer than 3 usable return observations")
        ppy = args.get("periods_per_year", trial.periods_per_year)
        equity = va.equity_from_returns(returns)
        if stamps:
            step = stamps[1] - stamps[0] if len(stamps) > 1 else 86_400 * 10**9
            axis = [stamps[0] - step, *stamps]
        else:
            axis = list(range(len(equity)))
        before = self._last_seq()
        with self._guard("analytics", before):
            summary = va.performance_summary(
                axis,
                equity,
                periods_per_year=ppy,
                risk_free=args.get("risk_free", 0.0),
                extended=True,
            )
            records = va.drawdown_records(equity)
            worst = sorted(records, key=lambda d: d.depth)[: args.get("top_drawdowns", 5)]
            n_boot = args.get("bootstrap", 300)
            interval = (
                va.bootstrap_sharpe_interval(
                    returns,
                    n_boot=n_boot,
                    seed=args.get("seed", 0),
                    block=args.get("block", 1),
                    periods_per_year=ppy,
                )
                if n_boot
                else None
            )
            sims = args.get("montecarlo_sims", 0)
            monte = (
                va.montecarlo(
                    returns,
                    sims=sims,
                    seed=args.get("seed", 0),
                    periods_per_year=ppy,
                    method=args.get("montecarlo_method", "iid"),
                )
                if sims
                else None
            )
            monthly = va.monthly_returns(axis, equity)[:240] if stamps else None
            psr = va.psr(returns)
        payload = {
            "trial": {
                "id": trial.id,
                "seq": trial.seq,
                "source": trial.source,
                "label": trial.label,
                "kind": trial.kind,
                "n_obs": len(returns),
                "period": _period(stamps) if stamps else None,
            },
            "summary": summary,
            "probabilistic_sharpe": psr,
            "sharpe_interval": None if interval is None else list(interval),
            "drawdowns": [
                {
                    "start": d.start,
                    "valley": d.valley,
                    "end": d.end,
                    "depth": d.depth,
                    "bars_down": d.bars_down,
                    "bars_recovery": d.bars_recovery,
                }
                for d in worst
            ],
            "monthly_returns": monthly,
            "montecarlo": monte,
            "trials": {"reserved": 0, "recorded": 0},
            "note": "computed from the recorded trial returns (research view); it reads an "
            "existing trial and is not a new one. Judge it with study_report.",
        }
        config = trial.config
        inner = config.get("data", {}) if isinstance(config.get("data"), dict) else {}
        fingerprint = str(config.get("dataset") or inner.get("dataset") or "")
        out = self._finish(
            payload,
            config={
                "tool": "analytics",
                "trial": trial.config_hash,
                **{k: v for k, v in args.items()},
            },
            data_fingerprint=fingerprint,
            before=before,
            reserved=0,
        )
        out["evidence"]["trial_ids"] = [trial.id]
        out["evidence"]["source_config_hash"] = trial.config_hash
        return out


# --------------------------------------------------------------------------- tool table


def build_research_tools(session: ResearchSession) -> list[Tool]:
    """The research tools whose engines are importable in this installation."""
    tools = ResearchTools(session)
    try:
        from vietquant.research.search import samplers

        sampler_names = samplers.names()
    except ImportError:
        sampler_names = []
    out_common = {"evidence": _EVIDENCE, "trials": _OBJ}
    search = {**_SEARCH_FIELDS}
    if sampler_names:
        search["sampler"] = {**search["sampler"], "enum": sampler_names}
    ntrials = {"type": "integer", "minimum": 1, "maximum": MAX_SEARCH_TRIALS}
    splitter = _obj(
        {
            "kind": {"type": "string", "enum": ["rolling", "expanding", "calendar"]},
            "train": {"type": "integer", "minimum": 2, "maximum": 100_000},
            "test": {"type": "integer", "minimum": 2, "maximum": 100_000},
            "step": {"type": "integer", "minimum": 1, "maximum": 100_000},
            "purge": {"type": "integer", "minimum": 0, "maximum": 10_000},
            "embargo": {"type": "integer", "minimum": 0, "maximum": 10_000},
            "anchored": _BOOL,
            "freq": {"type": "string", "enum": ["week", "month", "quarter", "year"]},
            "train_periods": {"type": "integer", "minimum": 1, "maximum": 1000},
            "test_periods": {"type": "integer", "minimum": 1, "maximum": 1000},
            "step_periods": {"type": "integer", "minimum": 1, "maximum": 1000},
        }
    )
    table: list[Tool] = [
        Tool(
            "optimize",
            "Parameter search",
            "Search a parameter space for a strategy with research.optimize on the research "
            "view. Up to n_trials trials are reserved from the budget BEFORE running (refused "
            "when they would not fit); every evaluation is a study trial.",
            _obj(
                {**search, "n_trials": {**ntrials, "description": "evaluations (default 30)"}},
                ["dataset", "strategy", "space"],
            ),
            _out(
                {
                    "best_params": _OBJ,
                    "best_score": _NUMBER,
                    "objective": _STR,
                    "top": {"type": "array", "items": _OBJ},
                    "timed_out": _BOOL,
                    **out_common,
                },
                ["best_params", "best_score", "trials", "evidence"],
            ),
            tools.optimize,
        ),
        Tool(
            "walk_forward",
            "Walk-forward optimisation",
            "Walk-forward optimisation on the research view: each fold searches its train window "
            "and is scored on its test window. folds x n_trials trials are reserved before "
            "running; every search trial is a study trial.",
            _obj(
                {
                    **search,
                    "n_trials": {**ntrials, "description": "evaluations per fold (default 20)"},
                    "splitter": splitter,
                    "rank_candidates": _BOOL,
                },
                ["dataset", "strategy", "space", "splitter"],
            ),
            _out(
                {
                    "folds": {"type": "array", "items": _OBJ},
                    "oos_metrics": _OBJ,
                    "stability": _OBJ,
                    "n_trials": _INT,
                    **out_common,
                },
                ["folds", "oos_metrics", "evidence"],
            ),
            tools.walk_forward,
        ),
        Tool(
            "factor_eval",
            "Evaluate factor expressions",
            "Score expressions (features.expr syntax, e.g. 'Rank(Mean($close, 5) / "
            "Mean($close, 20))') as cross-sectional factors on the research view. Each distinct "
            "expression is one study trial, reserved before running.",
            _obj(
                {
                    **_FACTOR_COMMON,
                    "expressions": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": MAX_EXPRESSION_CHARS,
                        },
                        "minItems": 1,
                        "maxItems": MAX_EXPRESSIONS,
                    },
                    "timeout": _TIMEOUT,
                },
                ["dataset", "expressions"],
            ),
            _out({"leaderboard": _OBJ, "verdict": _STR, **out_common}, ["leaderboard", "evidence"]),
            tools.factor_eval,
        ),
        Tool(
            "factor_mine",
            "Mine factor expressions",
            "Budgeted factor mining (research.mining): a seeded proposer generates up to "
            "n_candidates expressions; every valid new one is a study trial. The whole reservation "
            "is checked against the budget before anything runs.",
            _obj(
                {
                    **_FACTOR_COMMON,
                    "proposer": {"type": "string", "enum": ["grammar_random", "mutate"]},
                    "n_candidates": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_FACTOR_CANDIDATES,
                    },
                    "batch": {"type": "integer", "minimum": 1, "maximum": 50},
                    "depth": {"type": "integer", "minimum": 1, "maximum": 5},
                    "seed": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1},
                    "timeout": _TIMEOUT,
                },
                ["dataset"],
            ),
            _out({"leaderboard": _OBJ, "verdict": _STR, **out_common}, ["leaderboard", "evidence"]),
            tools.factor_mine,
        ),
        Tool(
            "audit_lookahead",
            "Lookahead audit",
            "Freqtrade-style lookahead audit of one strategy on the research view: decisions are "
            "re-derived on truncated data at sampled decision times and compared (n_signals or "
            "n_quiet at or above the number of candidates of that kind checks all of them). "
            "audit.scope and audit.coverage give the checked share and how likely the sample "
            "misses a fault at a few times; a pass covers only the checked times. Reports bias, "
            "not performance, so it is not a trial; bounded by n_signals and the timeout.",
            _obj(
                {
                    **{k: v for k, v in _STRATEGY_FIELDS.items() if k != "periods_per_year"},
                    "n_signals": {"type": "integer", "minimum": 1, "maximum": 40},
                    "n_quiet": {"type": "integer", "minimum": 0, "maximum": 20},
                    "seed": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1},
                    "timeout": _TIMEOUT,
                },
                ["dataset", "strategy"],
            ),
            _out({"audit": _OBJ, **out_common}, ["audit", "evidence"]),
            tools.audit_lookahead,
        ),
        Tool(
            "labels",
            "Triple-barrier labels",
            "Triple-barrier labels (features.labels) of one symbol on the research view: counts "
            "by touch and label plus the first max_rows events. Not a trial.",
            _obj(
                {
                    "dataset": _STR,
                    "symbol": _STR,
                    "target": {"type": "number", "minimum": 0.0001, "maximum": 1},
                    "vol_span": {"type": "integer", "minimum": 2, "maximum": 1000},
                    "pt": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
                    "sl": {"type": ["number", "null"], "minimum": 0, "maximum": 100},
                    "vertical_bars": {"type": "integer", "minimum": 1, "maximum": 1000},
                    "min_ret": {"type": "number", "minimum": 0, "maximum": 1},
                    "side": {"type": "number", "enum": [-1, 1]},
                    "intrabar": {
                        "type": "string",
                        "enum": ["pessimistic", "ohlc", "olhc", "nearest"],
                    },
                    "entry": {"type": "string", "enum": ["close", "next_open"]},
                    "max_rows": {"type": "integer", "minimum": 0, "maximum": MAX_ROWS},
                },
                ["dataset"],
            ),
            _out(
                {
                    "n_events": _INT,
                    "by_touch": _OBJ,
                    "by_label": _OBJ,
                    "rows": {"type": "array"},
                    **out_common,
                },
                ["n_events", "rows", "evidence"],
            ),
            tools.labels,
        ),
        Tool(
            "analytics",
            "Extended analytics of a trial",
            "Extended performance summary of a recorded trial (by evidence trial id): ulcer, "
            "tail ratio, Kelly, drawdown episodes, monthly returns, probabilistic Sharpe, "
            "bootstrap interval and optional Monte Carlo. Reads an existing trial; not a new one.",
            _obj(
                {
                    "trial_id": _INT,
                    "risk_free": {"type": "number", "minimum": 0, "maximum": 1},
                    "periods_per_year": {"type": "integer", "minimum": 1, "maximum": 1_000_000},
                    "top_drawdowns": {"type": "integer", "minimum": 1, "maximum": 20},
                    "bootstrap": {"type": "integer", "minimum": 0, "maximum": 2000},
                    "block": {"type": "integer", "minimum": 1, "maximum": 252},
                    "montecarlo_sims": {"type": "integer", "minimum": 0, "maximum": 2000},
                    "montecarlo_method": {"type": "string", "enum": ["iid", "block"]},
                    "seed": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1},
                },
                ["trial_id"],
            ),
            _out({"trial": _OBJ, "summary": _OBJ, **out_common}, ["trial", "summary", "evidence"]),
            tools.analytics,
        ),
    ]
    portfolio = _portfolio_tool(tools, out_common)
    if portfolio is not None:
        table.append(portfolio)
    return table


def _names(module: str, attribute: str) -> list[str]:
    import importlib

    try:
        return sorted(getattr(importlib.import_module(module), attribute))
    except (ImportError, AttributeError):
        return []


def _portfolio_tool(tools: ResearchTools, out_common: dict[str, Any]) -> Tool | None:
    """``portfolio_optimize`` when the mean-risk and hierarchical optimisers are installed."""
    try:
        from vietquant.portfolio import Constraints  # noqa: F401
        from vietquant.portfolio.hierarchical import DISTANCES, LINKAGES, herc, nco  # noqa: F401
        from vietquant.portfolio.meanrisk import OBJECTIVES, SCENARIO_OPTIMIZERS
        from vietquant.portfolio.optimize import OPTIMIZERS, optimizers
        from vietquant.portfolio.riskmeasures import MEASURES, risk_measures
    except ImportError:
        return None
    on = optimizers.names()
    no_mu = [m for m in OPTIMIZERS if m not in ("mean_variance", "max_sharpe")]
    inner = [m for m in no_mu if m in on]
    inner += [m for m in on if m not in OPTIMIZERS and m not in SCENARIO_OPTIMIZERS]
    return Tool(
        "portfolio_optimize",
        "Portfolio optimisation",
        "Weights for a dataset's symbols from research-view close-to-close returns: scenario "
        "mean-risk, HERC or NCO. The allocation and its in-sample returns are recorded as one "
        "study trial (reserved before running).",
        _obj(
            {
                "dataset": _STR,
                "method": {"type": "string", "enum": ["mean_risk", "herc", "nco"]},
                "symbols": {
                    "type": "array",
                    "items": _STR,
                    "minItems": 2,
                    "maxItems": MAX_PORTFOLIO_ASSETS,
                },
                "lookback": {"type": "integer", "minimum": 30, "maximum": MAX_PORTFOLIO_BARS},
                "measure": {"type": "string", "enum": [m for m in MEASURES if m in risk_measures]},
                "objective": {"type": "string", "enum": list(OBJECTIVES)},
                "level": {"type": "number", "minimum": 0.5, "maximum": 0.999},
                "risk_aversion": {"type": "number", "minimum": 0.000001, "maximum": 1000},
                "risk_measure": {"type": "string", "enum": ["variance", "cvar", "mad"]},
                "linkage": {"type": "string", "enum": list(LINKAGES)},
                "distance": {"type": "string", "enum": list(DISTANCES)},
                "n_clusters": {"type": ["integer", "string"], "minimum": 1, "maximum": 40},
                "inner": {"type": "string", "enum": inner},
                "outer": {"type": "string", "enum": inner},
                "long_only": _BOOL,
                "max_weight": {"type": "number", "minimum": 0.01, "maximum": 1},
                "periods_per_year": _STRATEGY_FIELDS["periods_per_year"],
            },
            ["dataset", "method"],
        ),
        _out({"weights": _OBJ, "in_sample": _OBJ, **out_common}, ["weights", "evidence"]),
        tools.portfolio_optimize,
    )
