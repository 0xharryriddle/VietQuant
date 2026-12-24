"""Execute a :class:`~vietquant.ask.plan.ResearchPlan` and write its Research Card.

Every step runs in-process through :class:`vietquant.mcp.tools.ResearchSession` (the same tools an
MCP agent gets, with the same trial budget and the same study), the built-in analyses of
:mod:`vietquant.ask.analyses` cover the non-backtest questions, and the verdict is decided
mechanically from the rejection rule that the plan stated before anything ran.  The same
question and seed give the same ``result_sha256``: nothing hashed depends on the clock, the
machine or the temporary directory.
"""

# ruff: noqa: E501  (bilingual claims and metric labels are kept on one line per sentence)

from __future__ import annotations

import hashlib
import re
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from vietquant import analytics
from vietquant import markets as market_registry
from vietquant.ask import analyses, venue
from vietquant.ask.intents import _stressed_costs, bucket_name
from vietquant.ask.plan import AskError, ResearchPlan, plan_command, plan_question, unused_note
from vietquant.card import Meter, Metric, ResearchCard, format_metric
from vietquant.features.expr import compile_expr
from vietquant.markets.rulebook import halt_status
from vietquant.mcp.registry import ToolOutput
from vietquant.mcp.tools import ResearchSession, ToolError, fingerprint_config
from vietquant.research.study import MIN_OBS, Study, StudyError, serial_correlation
from vietquant.studio.textcheck import DISCLAIMER, compliance_issues

__all__ = ["AskResult", "ask", "run_plan"]

DSR_BAR = 0.95
PBO_BAR = 0.5
P_BAR = 0.05
MIN_EVENTS = analyses.MIN_GROUP
MIN_COMPARE_OBS = 60
SERIES_POINTS = 260


@dataclass
class AskResult:
    """A finished run: the card, the plan it followed, every step taken and the raw outputs."""

    card: ResearchCard
    plan: ResearchPlan
    transcript: list[dict[str, Any]] = field(default_factory=list)
    outputs: list[dict[str, Any]] = field(default_factory=list)


class _StepError(Exception):
    """A step could not run (budget, bad data, unknown market); the run goes on without it."""


@dataclass
class _Outcome:
    verdict: str
    claim: str
    metrics: list[Metric]
    evidence: dict[str, Any] = field(default_factory=dict)
    limits: list[str] = field(default_factory=list)
    findings: list[dict[str, str]] = field(default_factory=list)
    config: dict[str, Any] | None = None
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)


# ------------------------------------------------------------------------- formatting

_SOURCE_URL = re.compile(r"https?://[^\s);,]*[^\s);,.]")


def _source_title(prefix: str) -> str:
    """The label of a ``"<label>: <url>"`` rulebook note (the text before its URL)."""
    title = prefix.strip().removesuffix(":").strip()
    if title.count("(") > title.count(
        ")"
    ):  # "... 14:45 (ACBS: <url>)": keep what the bracket names
        title = title.rsplit("(", 1)[1].strip()
    elif len(title) > 80:  # a sentence ending in the source: keep the last clause
        title = title.rsplit(". ", 1)[-1].strip()
    return title[:120]


def _t(lang: str, vi: str, en: str) -> str:
    return vi if lang == "vi" else en


def _count(n: int, noun: str) -> str:
    """``n`` English nouns, pluralised (``1 bucket``, ``3 buckets``)."""
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _f(value: float | int | None, unit: str, decimals: int, lang: str) -> str:
    return format_metric(Metric("x", "x", value, unit, decimals), lang)


_VERDICT_WORD = {
    "vi": {
        "supported": "được ủng hộ",
        "not_supported": "không được ủng hộ",
        "inconclusive": "chưa đủ bằng chứng",
    },
    "en": {
        "supported": "supported",
        "not_supported": "not supported",
        "inconclusive": "inconclusive",
    },
}


format_claim_number = _f


def _verdict_word(lang: str, verdict: str) -> str:
    return _VERDICT_WORD[lang][verdict]


def _data_words(plan: ResearchPlan) -> str:
    lang = plan.lang
    if plan.data.kind == "csv":
        return _t(lang, "dữ liệu CSV đã cung cấp", "the supplied CSV data")
    if plan.data.kind == "pack":
        return _t(lang, "gói dữ liệu đã cung cấp", "the supplied data pack")
    return _t(
        lang,
        f"dữ liệu mô phỏng (seed {plan.seed}, {plan.data.days} ngày)",
        f"seeded synthetic data (seed {plan.seed}, {plan.data.days} days)",
    )


def _data_limit(plan: ResearchPlan) -> str:
    if plan.data.kind == "pack":
        return _t(
            plan.lang,
            "Dữ liệu là gói dữ liệu do người dùng cung cấp (mã băm gói ghi trong nguồn gốc); gói chứng minh các tệp giống hệt nhau, không chứng minh dữ liệu đúng hay đầy đủ.",
            "The data is a user-supplied data pack (its hash is in the provenance); a pack proves the files are identical, not that the data is correct or complete.",
        )
    if plan.data.kind == "csv":
        return _t(
            plan.lang,
            "Dữ liệu là tệp CSV do người dùng cung cấp; chưa kiểm tra chất lượng dữ liệu.",
            "The data is a user-supplied CSV file; its quality was not audited.",
        )
    return _t(
        plan.lang,
        "Dữ liệu là mô phỏng từ mô hình nhân tố ngẫu nhiên: kết quả cho thấy phương pháp hoạt "
        "động thế nào, không nói gì về một thị trường thật.",
        "The data is simulated from a random factor model: the result shows how the method "
        "behaves, not how any real market behaves.",
    )


# ------------------------------------------------------------------------- the run


class _Run:
    def __init__(
        self, plan: ResearchPlan, study: Study, roots: Sequence[Path],
        session: ResearchSession | None = None,
    ) -> None:  # fmt: skip
        self.plan = plan
        self.study = study
        self.session = session or ResearchSession(study, roots=roots, max_trials=plan.budget)
        self.initial_trials = study.n_trials
        self.handle = ""
        self.pack: dict[str, str] | None = None
        self.dataset: dict[str, Any] = {}
        self.transcript: list[dict[str, Any]] = []
        self.outputs: list[dict[str, Any]] = []
        self.results: dict[int, dict[str, Any]] = {}

    # -- plumbing
    def tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        out = self.session.tools[name].handler(args)
        return dict(out.payload if isinstance(out, ToolOutput) else out)

    def load_data(self) -> None:
        data = self.plan.data
        try:
            if data.kind == "csv":
                self.dataset = self.tool("dataset_load_csv", {"path": data.path})
            elif data.kind == "pack":
                self.dataset = self._load_pack(data.path or "")
            else:
                self.dataset = self.tool("dataset_synthetic", data.synthetic_args(self.plan.seed))
        except ToolError as exc:
            raise AskError(f"data: {exc}") from None
        self.handle = self.dataset["dataset"]

    def _load_pack(self, path: str) -> dict[str, Any]:
        """Register a verified data pack (the manifest must sit under an allowed root)."""
        from vietquant import lab
        from vietquant.core.spec import _instrument
        from vietquant.data.pack import PackError, load_pack, pack_provenance

        manifest = Path(path)
        if manifest.suffix.lower() != ".json":
            manifest = manifest / "pack.json"
        try:
            resolved = Path(self.session.contain_file(str(manifest), "pack"))
        except lab.LabConfigError as exc:
            raise AskError(f"data: {exc}") from None
        try:
            bars = load_pack(resolved)
            self.pack = pack_provenance(resolved)
        except PackError as exc:
            raise AskError(f"data pack: {exc}") from None
        if len(bars.symbols) > 64:
            raise AskError("data pack: more than 64 symbols")
        instruments = {s: _instrument({}, s) for s in bars.symbols}
        return self.session._register(f"pack:{self.pack['pack_name']}", bars, instruments)

    def _bind(self, args: Mapping[str, Any]) -> dict[str, Any]:
        out = {k: (self.handle if v == "$data" else v) for k, v in args.items()}
        return out

    def execute(self) -> None:
        for i, (tool, args) in enumerate(self.plan.steps):
            bound = self._bind(args)
            entry: dict[str, Any] = {"step": i, "tool": tool, "args": dict(args), "ok": True}
            try:
                if tool.startswith("stat_"):
                    out = self._stat(tool, bound)
                else:
                    out = self._session_tool(tool, bound)
            except (ToolError, _StepError, StudyError, ValueError) as exc:
                entry.update(ok=False, error=str(exc))
                self.transcript.append(entry)
                continue
            self.results[i] = out
            entry["summary"] = _summary(tool, out)
            self.transcript.append(entry)
            self.outputs.append({"step": i, "tool": tool, "output": out})

    def remaining(self) -> int:
        state = self.session.budget_state()
        left = max(0, self.plan.budget - (state["n_trials"] - self.initial_trials))
        return left if state["remaining"] is None else min(left, state["remaining"])

    def _session_tool(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool == "backtest" and not self.remaining():
            raise _StepError(
                f"trial budget {self.plan.budget} is spent; step skipped (raise --max-trials)"
            )
        if tool == "factor_eval":
            remaining = self.remaining()
            need = len(set(args["expressions"]))
            if need > remaining:
                raise _StepError(
                    f"{_count(need, 'candidate')} exceed the {_count(remaining, 'trial')} left"
                )
        return self.tool(tool, args)

    # -- statistical steps
    def _data(self) -> Any:
        """The bars the research may see (a sealed lockbox stays hidden)."""
        return self.session._visible(self.session.datasets[self.handle].data)

    def _market_series(self) -> tuple[list[int], list[float]]:
        return analyses.market_returns(self._data())

    def _record(self, label: str, rets: list[float], stamps: list[int], config: dict) -> None:
        remaining = self.remaining()
        if remaining < 1:
            raise _StepError(f"trial budget {self.plan.budget} is spent")
        dataset = self.session.datasets[self.handle]
        # the session knows whether the bars are synthetic, which settles 252 or 365 for
        # daily bars on all seven days
        synthetic = dataset.synthetic_seed is not None
        clock = analytics.resolve_periods_per_year(stamps, synthetic=synthetic)
        self.study.record(
            rets,
            config={"tool": "ask", "dataset": dataset.fingerprint, **config},
            kind="custom",
            source="agent:ask",
            label=label,
            timestamps=stamps,
            periods_per_year=clock.periods_per_year,
            # the bars the analysis saw, hashed as the MCP tools hash them
            data_fingerprint=self.session._view_fingerprint(dataset, self._data()),
        )

    def _stat(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool == "stat_seasonality":
            stamps, rets = self._market_series()
            res = analyses.seasonality(
                stamps, rets, effect=args["effect"], value=args.get("value"), named=args["named"],
                side=args.get("side"), against=args.get("against"),
            )  # fmt: skip
            need = res["k"]
            remaining = self.remaining()
            if need > remaining:
                raise _StepError(
                    f"{_count(need, 'bucket')} exceed the {_count(remaining, 'trial')} left"
                )
            for label, (s_rets, s_stamps) in res.pop("series").items():
                self._record(f"{args['effect']}:{label}", s_rets, s_stamps,
                             {"effect": args["effect"], "bucket": label})  # fmt: skip
            return res
        if tool == "stat_regime":
            m_stamps, m_rets = self._market_series()
            if args["subject"] == "market":
                return analyses.regime_split(
                    m_stamps, m_rets, m_stamps, m_rets, better=args["better"]
                )
            seq = self.results[args["trial_step"]]["evidence"]["trial_seq"]
            trial = next(t for t in self.study.trials() if t.seq == seq)
            if trial.timestamps is None:
                raise _StepError("the trial has no timestamps")
            return analyses.regime_split(
                list(trial.timestamps), list(trial.returns), m_stamps, m_rets, better=args["better"]
            )
        if tool == "stat_autocorr":
            _, rets = self._market_series()
            return analyses.autocorr(rets, transform=args["transform"], lag=args["lag"])
        if tool == "stat_limit_hits":
            try:
                rules = market_registry.resolve_market(args["market"])
            except ValueError as exc:
                raise _StepError(str(exc)) from None
            if rules.band is None:
                raise _StepError(f"{args['market']} has no daily price band")
            data = self._data()
            return analyses.limit_hits(
                data, band=float(rules.band.pct), side=args["side"], horizon=args["horizon"],
                reversal=bool(args.get("reversal")),
            )  # fmt: skip
        if tool == "stat_kelly":
            data = self._data()
            mixed = _calendar_mix(data)
            if mixed is not None:
                return {"mixed_calendars": mixed}
            synthetic = self.session.datasets[self.handle].synthetic_seed is not None
            stamps, rets = analyses.market_returns(data)
            clock = analytics.resolve_periods_per_year(stamps, synthetic=synthetic)
            return {
                **analyses.kelly(rets, clock.periods_per_year),
                "periods_per_year": clock.periods_per_year,
            }
        raise _StepError(f"unknown analysis {tool!r}")


_CALENDAR_BARS = 20  # bars a symbol needs before its calendar is compared with the others'
_HOUR_NS = 3_600 * 10**9
_DAY_NS = 24 * _HOUR_NS


def _calendar(stamps: Sequence[int]) -> tuple[int, bool, int]:
    """Bar size, trading week and time of day of one symbol's bars.

    The bar size is the 10th-percentile gap between bars, so missing bars of a thin symbol do not
    lengthen it: the gap in minutes below 20 hours, else ``-1`` daily, ``-7`` weekly (under 20
    days) or ``-30`` longer.  The week of daily or shorter bars holds both Saturday and Sunday
    (UTC) only for a market that trades every day; one day of the weekend comes from stamps
    shifted across midnight.  The time is the most common offset of the stamps within a bar of
    daily or shorter bars, in minutes (UTC time of day for daily bars), else ``0``.
    """
    gaps = sorted(b - a for a, b in zip(stamps, stamps[1:], strict=False))
    gap = gaps[len(gaps) // 10]
    if gap < 20 * _HOUR_NS:
        size = max(1, round(gap / (60 * 10**9)))
    else:
        size = -1 if gap < 4 * _DAY_NS else -7 if gap < 20 * _DAY_NS else -30
    if size <= -7:
        return size, False, 0
    bar = _DAY_NS if size == -1 else size * 60 * 10**9
    offsets = Counter(ts % bar // (60 * 10**9) for ts in stamps)
    offset = min(offsets, key=lambda m: (-offsets[m], m))
    days = {(ts // _DAY_NS + 3) % 7 for ts in stamps}  # 1970-01-01 was a Thursday; Monday is 0
    return size, {5, 6} <= days, offset


def _calendar_mix(data: Any) -> list[list[Any]] | None:
    """Two symbols whose calendars differ, as ``[symbol, bar size, every day, time]`` (see
    :func:`_calendar`), or ``None``.

    The equal-weight series averages the symbols that have a bar at each timestamp, so symbols
    on different bar sizes, trading weeks or bar times have no common return per period.  Only
    symbols with at least ``_CALENDAR_BARS`` bars are compared: a thin symbol or a new listing
    shows too few bars to have a calendar of its own.
    """
    seen: dict[tuple[int, bool, int], str] = {}
    for symbol in data.symbols:
        stamps, _ = data.series(symbol, "close")
        if len(stamps) < _CALENDAR_BARS:
            continue
        seen.setdefault(_calendar(stamps), symbol)
        if len(seen) > 1:
            return [[name, *calendar] for calendar, name in seen.items()]
    return None


def _calendar_claim(mixed: Sequence[Sequence[Any]], lang: str) -> str:
    """Why the equal-weight Kelly fraction of two symbols on different calendars is refused."""
    (a, a_size, a_week, a_time), (b, b_size, b_week, b_time) = mixed
    if (a_size, a_week) == (b_size, b_week):
        at_a, at_b = (f"{m // 60:02d}:{m % 60:02d}" for m in (a_time, b_time))
        return _t(
            lang,
            f"Không tính được phân số Kelly: {a} và {b} có nến ở các thời điểm khác nhau"
            f" ({at_a} và {at_b} UTC), nên danh mục tỷ trọng bằng nhau không có một lợi suất"
            " chung cho mỗi kỳ; hãy hỏi về các mã của cùng một thị trường.",
            f"The Kelly fraction could not be computed: {a} and {b} have bars at different times"
            f" ({at_a} and {at_b} UTC), so an equal-weight portfolio has no common return per"
            " period; ask about symbols of one market.",
        )
    words_a = _calendar_words(a_size, a_week, lang)
    words_b = _calendar_words(b_size, b_week, lang)
    return _t(
        lang,
        f"Không tính được phân số Kelly: {a} có {words_a} còn {b} có {words_b}, nên danh mục tỷ"
        " trọng bằng nhau không có một lợi suất chung cho mỗi kỳ; hãy hỏi về các mã của cùng một"
        " thị trường.",
        f"The Kelly fraction could not be computed: {a} has {words_a} but {b} has {words_b}, so"
        " an equal-weight portfolio has no common return per period; ask about symbols of one"
        " market.",
    )


def _calendar_words(size: int, every_day: bool, lang: str) -> str:
    bars = {
        -1: ("nến ngày", "daily bars"),
        -7: ("nến tuần", "weekly bars"),
        -30: ("nến tháng hoặc dài hơn", "monthly or longer bars"),
    }.get(size, (f"nến {size} phút", f"{size}-minute bars"))
    if size <= -7:
        return _t(lang, *bars)
    week = (
        ("vào cả bảy ngày trong tuần", "on all seven days of the week")
        if every_day
        else ("có nghỉ cuối tuần", "with weekend breaks")
    )
    return _t(lang, f"{bars[0]} {week[0]}", f"{bars[1]} {week[1]}")


def _summary(tool: str, out: dict[str, Any]) -> dict[str, Any]:
    if tool == "backtest":
        perf = out["metrics"]["performance"]
        return {
            "sharpe": perf["sharpe"], "total_return": perf["total_return"],
            "max_drawdown": perf["max_drawdown"], "trial_seq": out["evidence"]["trial_seq"],
        }  # fmt: skip
    if tool == "audit_lookahead":
        return {k: out["audit"][k] for k in ("status", "scope", "n_sampled", "n_decision_times")}
    if tool == "factor_eval":
        board = out["leaderboard"]
        return {"best_ic": board["ic_mean"][0] if board["ic_mean"] else None}
    if tool == "markets":
        return {"markets": [m["id"] for m in out["markets"]]}
    return {k: v for k, v in out.items() if isinstance(v, int | float | str) or v is None}


# ------------------------------------------------------------------------- evidence helpers


_SEVERITY = {"high": "high", "warn": "medium", "medium": "medium", "info": "low", "low": "low"}


def _findings(backtest: Mapping[str, Any] | None) -> list[dict[str, str]]:
    if not backtest:
        return []
    out = []
    for f in backtest.get("diagnostics", {}).get("findings", [])[:6]:
        out.append(
            {
                "id": str(f.get("id", "finding")),
                "severity": _SEVERITY.get(str(f.get("severity")), "low"),
                "title": str(f.get("title", "")),
                "fix": str(f.get("fix", "")),
            }
        )
    return out


def _audit_state(run: _Run, step: int | None) -> str:
    if step is None or step not in run.results:
        return "not_run"
    status = run.results[step]["audit"]["status"]
    return "fail" if status == "biased" else status


def _audit_steps(plan: ResearchPlan) -> tuple[int, ...]:
    if plan.meta["test"] == "lookahead":
        return (0,)
    step = plan.meta.get("audit_step")
    if step is None:
        return ()
    if not isinstance(step, int) or isinstance(step, bool):
        raise AskError("plan.meta.audit_step: expected a step number")
    return (step, step + 1) if plan.intent == "cost" else (step,)


def _check_audit_targets(plan: ResearchPlan) -> None:
    """A saved plan must not reuse an unrelated strategy's passing audit."""
    steps = _audit_steps(plan)
    if plan.meta["test"] == "lookahead":
        if not plan.steps or plan.steps[0][0] != "audit_lookahead":
            raise AskError("plan.steps: expected a look-ahead audit")
        return
    target = (
        plan.meta.get("treat_step") if plan.meta["test"] == "compare" else plan.meta.get("primary")
    )
    if plan.meta["test"] in ("strategy", "compare") and not steps:
        raise AskError("plan.steps: missing required look-ahead audit; regenerate the plan")
    if plan.intent == "cost" and (not steps or plan.meta["test"] != "strategy"):
        raise AskError("plan.steps: both commission levels require a look-ahead audit")
    for offset, step in enumerate(steps):
        if not (
            isinstance(target, int)
            and 0 <= target + offset < len(plan.steps)
            and 0 <= step < len(plan.steps)
        ):
            raise AskError("plan.steps: missing required look-ahead audit; regenerate the plan")
        tool, args = plan.steps[step]
        run_tool, run_args = plan.steps[target + offset]
        tested = {k: v for k, v in args.items() if k not in ("seed", "n_signals", "n_quiet")}
        if tool != "audit_lookahead" or run_tool != "backtest" or tested != run_args:
            raise AskError("plan.steps: look-ahead audit does not match its backtest")
        if plan.intent == "cost" and offset:
            base = plan.steps[target][1]
            fees = base.get("costs")
            if not isinstance(fees, dict) or "commission_bps" not in fees:
                raise AskError("plan.steps: a cost comparison needs a commission")
            try:
                stressed = _stressed_costs(fees)
            except (ValueError, TypeError, OverflowError) as exc:
                raise AskError("plan.steps: invalid commission") from exc
            if run_args != {**base, "costs": stressed}:
                raise AskError("plan.steps: expected the same strategy at 50% higher commission")


def _series(run: _Run, out: Mapping[str, Any], name: str, role: str) -> dict[str, Any] | None:
    record = run.session.runs.get(str(out["evidence"]["trial_id"]))
    if record is None:
        return None
    equity, stamps = list(record.result.equity), list(record.result.timestamps)
    if not equity or float(equity[0]) <= 0:
        return None
    step = max(1, -(-len(equity) // SERIES_POINTS))
    idx = list(range(0, len(equity), step))
    if idx[-1] != len(equity) - 1:
        idx.append(len(equity) - 1)
    base = float(equity[0])
    points = [
        [datetime.fromtimestamp(stamps[i] / 1e9, UTC).strftime("%Y-%m-%d"),
         round(100 * float(equity[i]) / base, 4)]
        for i in idx
    ]  # fmt: skip
    return {"kind": "series", "id": role, "name": name, "unit": "index", "role": role,
            "source": "backtest", "points": points}  # fmt: skip


def _lab_config(run: _Run, args: Mapping[str, Any]) -> dict[str, Any]:
    """The lab config that reproduces one backtest step (``vietquant lab backtest``)."""
    plan, ds = run.plan, run.dataset
    if plan.data.kind == "csv":
        data: dict[str, Any] = {"csv": plan.data.path}
    elif plan.data.kind == "pack":
        data = {"pack": {"path": plan.data.path, "sha256": (run.pack or {}).get("pack", "")}}
    else:
        synth = {
            "symbols": list(plan.data.symbols),
            "periods": plan.data.days,
            "seed": plan.seed,
            "start": "2019-01-01T00:00:00Z",
        }
        for key in ("annual_vol", "annual_drift", "jump_intensity"):
            if getattr(plan.data, key) is not None:
                synth[key] = getattr(plan.data, key)
        data = {"synthetic": synth}
    cfg: dict[str, Any] = {
        "data": data,
        "strategy": {"name": args["strategy"], "params": args.get("params", {})},
        "account": dict(args.get("account", {})),
        "costs": dict(args.get("costs", {})),
    }
    if args.get("market"):
        cfg["market"] = args["market"]
    del ds
    return cfg


def _provenance(run: _Run, config: dict[str, Any] | None, command: str) -> dict[str, Any]:
    plan, ds = run.plan, run.dataset
    period = ds["period"]
    prov: dict[str, Any] = {
        "data": {
            "source": ds["source"],
            "fingerprint": ds["data_fingerprint"],
            "period": f"{period['start'][:10]} to {period['end'][:10]}",
        },
        "dataset": ds["dataset"],
        "seed": plan.seed,
        "config_hash": fingerprint_config(plan.to_dict()),
        "code_version": _code_version(),
        "command": command,
    }
    if run.pack:
        prov.update(run.pack)
    if config is not None:
        prov["config"] = config
    return prov


def _code_version() -> str:
    from vietquant.experiments.registry import code_version

    return code_version()


# ------------------------------------------------------------------------- outcomes


def _need(run: _Run, *steps: int | None) -> bool:
    return all(s is not None and s in run.results for s in steps)


def _missing(run: _Run) -> _Outcome:
    plan, lang = run.plan, run.plan.lang
    errors = [e for e in run.transcript if not e["ok"]]
    why = "; ".join(f"{e['tool']}: {e['error']}" for e in errors) or "no result"
    if len(why) > 200:  # whole words where there are spaces
        cut = why.rfind(" ", 0, 200)
        why = why[: cut if cut > 0 else 200].rstrip(" ;:,") + " …"
    claim = _t(
        lang,
        f"Không thể trả lời: một bước cần thiết không chạy được ({why}).",
        f"The question could not be answered: a required step did not run ({why}).",
    )
    fix, limit = (
        _t(lang, "Tăng ngân sách thử hoặc sửa dữ liệu rồi chạy lại.",
           "Raise the trial budget or fix the data, then rerun."),
        _data_limit(plan),
    )  # fmt: skip
    if plan.meta["test"] == "rules":
        fix, limit = (
            _t(lang, "Hỏi về một ngày có quy định được ghi lại; `vietquant markets ID --history` liệt kê các phiên bản.",
               "Ask about a date whose rules are recorded; `vietquant markets ID --history` lists the versions."),
            _rules_limit(lang),
        )  # fmt: skip
    findings = [{"id": "step_failed", "severity": "high", "title": why, "fix": fix}]
    return _Outcome("inconclusive", claim, [], {"findings": findings}, [limit], findings)


def _strategy_inference(
    targets: Sequence[dict[str, Any]],
    report: Mapping[str, Any],
    audit: str,
    rhos: Sequence[float] | None = None,
) -> tuple[str, float | None, int | None, bool]:
    """Assess the named configuration(s), never a neighbour, against the whole search.

    ``rhos`` is the lag-1 autocorrelation each target's test uses
    (:func:`vietquant.research.study.serial_correlation`, ``0.0`` for none); with one, a target
    is judged on the lower of its probabilities for independent and for autocorrelated returns.
    A claim that clears the bar while PBO could not be computed is inconclusive.
    """
    hurdle, pbo = report["expected_max_sharpe"], report["pbo"]
    scores: list[float] = []
    minimum: int | None = None
    positive = True
    short = False
    for metrics, rho in zip(targets, rhos or [0.0] * len(targets), strict=True):
        sig, perf = metrics["significance"], metrics["performance"]
        sr, skew, kurt = sig["trial_sharpe"], sig["trial_skew"], sig["trial_kurtosis"]
        if perf["sharpe"] is None or sr <= 0:
            positive = False
        if hurdle is None or perf["sharpe"] is None or perf["periods"] < MIN_OBS:
            continue
        score = analytics.probabilistic_sharpe_ratio(sr, hurdle, perf["periods"], skew, kurt)
        if rho and score is not None:
            adjusted = analytics.probabilistic_sharpe_ratio(
                sr, hurdle, perf["periods"], skew, kurt, rho=rho
            )
            score = None if adjusted is None else min(score, adjusted)
        if score is not None:
            scores.append(score)
        required = analytics.min_track_record_length(sr, hurdle, skew, kurt, DSR_BAR, rho=rho)
        if required is not None:
            minimum = max(minimum or 0, required)
            short |= perf["periods"] < required
    # A stress claim must clear both thresholds. The smaller score is not a joint probability.
    dsr = min(scores) if scores and len(scores) == len(targets) else None
    if audit == "fail" or not positive:
        verdict = "not_supported"
    elif dsr is None or report["eligibility"] == "blocked" or audit != "pass":
        verdict = "inconclusive"
    elif pbo is not None and pbo > PBO_BAR:
        verdict = "not_supported"
    elif dsr >= DSR_BAR:
        verdict = "supported" if pbo is not None else "inconclusive"
    else:
        verdict = "inconclusive" if short else "not_supported"
    return verdict, dsr, minimum, positive


def _sharpe_fault(lang: str, targets: Sequence[dict[str, Any]]) -> str:
    """Which required Sharpe ratio fails, and how: the strategy's own, or the one at the higher
    commission of a cost question."""
    where, undefined = "", False
    for i, metrics in enumerate(targets):
        undefined = metrics["performance"]["sharpe"] is None
        if undefined or metrics["significance"]["trial_sharpe"] <= 0:
            where = _t(lang, " ở mức phí cao hơn", " at the higher commission") if i else ""
            break
    if undefined:
        return _t(
            lang,
            f" và không tính được tỷ lệ Sharpe{where}",
            f" and the Sharpe ratio{where} could not be computed",
        )
    return _t(
        lang,
        f" và tỷ lệ Sharpe{where} không dương",
        f" and the Sharpe ratio{where} is not positive",
    )


def _strategy(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    primary = meta["primary"]
    targets = (primary, primary + 1) if plan.intent == "cost" else (primary,)
    if not _need(run, *targets):
        return _missing(run)
    bt = run.results[primary]
    perf = bt["metrics"]["performance"]
    psr = bt["metrics"]["significance"]["probabilistic_sharpe"]
    report = run.tool("study_report", {})
    n = report["n_trials"]
    audits = [_audit_state(run, step) for step in _audit_steps(plan)]
    audit = next((s for s in ("fail", "inconclusive", "not_run") if s in audits), "pass")
    recorded = {t.seq: t for t in run.study.trials()}
    trials = [recorded[run.results[t]["evidence"]["trial_seq"]] for t in targets]
    rhos = [serial_correlation(t.statistical_returns)["rho"] for t in trials]
    judged = [run.results[t]["metrics"] for t in targets]
    verdict, dsr, min_trl, positive = _strategy_inference(judged, report, audit, rhos)
    dsr_iid = _strategy_inference(judged, report, audit)[1] if any(rhos) else dsr
    n_obs = perf["periods"]
    short = min_trl is not None and n_obs < min_trl
    min_trl_s = _f(min_trl, "number", 0, lang)
    pbo = report["pbo"]
    pbo_detail = report["pbo_detail"] or {}
    label = meta["label"]
    sharpe_s = _f(perf["sharpe"], "number", 2, lang)
    mdd_s = _f(perf["max_drawdown"], "pct", 1, lang)
    if report["eligibility"] == "blocked":
        tail = _t(
            lang,
            "không đủ điều kiện diễn giải kết quả nghiên cứu",
            "the study cannot support an inference",
        )
    elif dsr is None:
        tail = _t(lang, f"chưa đủ dữ liệu để giảm phát Sharpe ({n} lần thử)",
                  f"insufficient data to deflate Sharpe ({n} trials counted)")  # fmt: skip
    else:
        tail = _t(
            lang,
            f"sau khi đếm {n} lần thử, xác suất Sharpe giảm phát là {_f(dsr, 'pct', 0, lang)}",
            f"after counting {n} trials, the deflated Sharpe probability "
            f"is {_f(dsr, 'pct', 0, lang)}",
        )
    stress = None
    if plan.intent == "cost":
        stress = run.results[primary + 1]["metrics"]["performance"]["sharpe"]
        stress_s = _f(stress, "number", 2, lang)
        tail = _t(
            lang,
            f"khi phí giao dịch tăng 50%, Sharpe là {stress_s}; " + tail,
            f"at 50% higher commission Sharpe was {stress_s}; " + tail,
        )
    dsr_ok = dsr is not None and dsr >= DSR_BAR
    pbo_bad = pbo is not None and pbo > PBO_BAR
    dsr_bar, pbo_bar = _f(DSR_BAR, "pct", 0, lang), _f(PBO_BAR, "pct", 0, lang)
    pbo_s = _f(pbo, "pct", 0, lang)
    if audit == "fail":
        tail += _t(lang, " và kiểm tra nhìn trước thất bại", " and the look-ahead audit failed")
    elif not positive:
        tail += _sharpe_fault(lang, judged)
    elif audit != "pass":
        tail += _t(
            lang,
            " nhưng chưa đủ bằng chứng về nhìn trước",
            " but the look-ahead check is incomplete",
        )
    elif pbo_bad and dsr is not None and report["eligibility"] != "blocked":
        tail += _t(
            lang,
            f"{', nhưng' if dsr_ok else ' và'} xác suất quá khớp backtest (PBO) là {pbo_s}, "
            f"vượt ngưỡng {pbo_bar}",
            f"{', but' if dsr_ok else ' and'} the probability of backtest overfitting (PBO) is "
            f"{pbo_s}, above the {pbo_bar} bar",
        )
    elif pbo is None and dsr_ok and report["eligibility"] != "blocked":
        tail += _t(
            lang,
            ", nhưng không tính được xác suất quá khớp backtest (PBO)",
            ", but the probability of backtest overfitting (PBO) could not be computed",
        )
    elif (
        verdict == "inconclusive"
        and short
        and dsr is not None
        and not dsr_ok
        and report["eligibility"] != "blocked"
    ):
        tail += _t(
            lang,
            f", dưới ngưỡng {dsr_bar}, và mẫu {n_obs} quan sát ngắn hơn độ dài hồ sơ tối thiểu "
            f"({min_trl_s})",
            f", below the {dsr_bar} bar, and the sample of {n_obs} observations is shorter than "
            f"the minimum track record ({min_trl_s})",
        )
    elif dsr is not None and not dsr_ok and report["eligibility"] != "blocked":
        tail += _t(lang, f", dưới ngưỡng {dsr_bar}", f", below the {dsr_bar} bar")
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, {label} đạt tỷ lệ Sharpe {sharpe_s} và sụt giảm tối đa "
        f"{mdd_s}; {tail}, nên giả thuyết {_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, {label} had a Sharpe ratio of {sharpe_s} and a maximum drawdown "
        f"of {mdd_s}; {tail}, so the hypothesis is {_verdict_word(lang, verdict)}.",
    )
    period = bt["period"]
    ppy = bt["metrics"]["significance"]["periods_per_year"]
    clock = _t(lang, f"{ppy} kỳ/năm", f"{ppy} periods/year")
    ctx = f"{period['start'][:10]} → {period['end'][:10]} · {clock}"
    metrics = [
        Metric("sharpe", _t(lang, "Tỷ lệ Sharpe", "Sharpe ratio"), perf["sharpe"], "number", 2, ctx, True),
        Metric("cagr", "CAGR", perf["cagr"], "pct", 1, clock, True),
        Metric("max_drawdown", _t(lang, "Sụt giảm tối đa", "Maximum drawdown"), perf["max_drawdown"], "pct", 1,
               _t(lang, f"dài nhất {perf['max_drawdown_duration']} phiên", f"longest {perf['max_drawdown_duration']} bars"), True),
        Metric("deflated_sharpe", _t(lang, "Xác suất Sharpe giảm phát", "Deflated Sharpe probability"), dsr, "pct", 0,
               _t(lang, f"đã đếm {n} lần thử; ngưỡng 95%", f"{n} trials counted; bar 95%")
               + (_t(lang, f"; nếu lợi suất độc lập {_f(dsr_iid, 'pct', 0, lang)}",
                     f"; {_f(dsr_iid, 'pct', 0, lang)} if returns were independent") if any(rhos) else ""), True),
        Metric("pbo", _t(lang, "Xác suất quá khớp (PBO)", "Probability of overfitting (PBO)"), pbo, "pct", 0,
               _t(lang, "ngưỡng 50%", "bar 50%") + _pbo_spread(pbo_detail, lang)),
        Metric("prob_oos_loss", _t(lang, "Xác suất lỗ ngoài mẫu", "Probability of out-of-sample loss"),
               pbo_detail.get("prob_oos_loss"), "pct", 0, _t(lang, "cấu hình thắng trong mẫu, CSCV", "in-sample winner, CSCV")),
        Metric("psr", _t(lang, "Xác suất Sharpe > 0 (PSR)", "Probabilistic Sharpe (PSR)"), psr, "pct", 0, ""),
        Metric("trades", _t(lang, "Số giao dịch", "Trades"), bt["metrics"]["trading"]["trades"], "int", 0, ""),
        Metric("n_obs", _t(lang, "Số quan sát", "Observations"), n_obs, "int", 0, ""),
    ]  # fmt: skip
    limits = [_data_limit(plan), _costs_limit(lang, bt, plan)]
    if short:
        limits.append(
            _t(
                lang,
                f"Mẫu có {n_obs} quan sát, ngắn hơn độ dài hồ sơ tối thiểu ({min_trl_s}).",
                f"The sample has {n_obs} observations, fewer than the minimum track record ({min_trl_s}).",
            )  # fmt: skip
        )
    limits.append(
        _t(
            lang,
            "Chỉ các cấu hình nằm trong kế hoạch được đếm; mọi lần thử trước đó ngoài công cụ này không được biết.",
            "Only the configurations in the plan are counted; earlier tries outside this tool are unknown.",
        )  # fmt: skip
    )
    if pbo is None:
        limits.append(
            _t(
                lang,
                "Không tính được PBO, nên kết quả không thể được ủng hộ.",
                f"PBO could not be computed ({report['pbo_reason']}), so the result cannot be supported.",
            )  # fmt: skip
        )
    if any(rhos):
        limits.append(
            _t(
                lang,
                f"Lợi suất có tự tương quan bậc 1 là {_f(max(rhos), 'number', 2, lang)}: xác suất thấp hơn (có tính tự tương quan) được dùng để kết luận.",
                f"Returns have a lag-1 autocorrelation of {_f(max(rhos), 'number', 2, lang)}: the lower probability, which allows for it, decides.",
            )  # fmt: skip
        )
    evidence = {
        "trials": {"n": n, "budget": run.session.max_trials},
        "deflated_sharpe": dsr, "deflated_sharpe_iid": dsr_iid, "autocorrelation": max(rhos),
        "pbo": pbo, "pbo_se": pbo_detail.get("pbo_se"), "prob_oos_loss": pbo_detail.get("prob_oos_loss"),
        "psr": psr,
        "eligibility": report["eligibility"], "eligibility_reasons": report["eligibility_reasons"],
        "periods_per_year": ppy, "return_basis": bt["metrics"]["significance"]["return_basis"],
        "lookahead_audit": audit, "lockbox": "not_used",
        "n_obs": n_obs,
    }  # fmt: skip
    if not plan.steps[primary][1].get("market"):
        limits.append(
            _t(
                lang,
                "Không áp dụng quy tắc sàn về biên độ, phiên giao dịch hay thanh toán cổ phiếu.",
                "No venue rules for price bands, trading sessions or share settlement were applied.",
            )
        )
    if plan.intent == "cost":
        metrics.append(
            Metric(
                "stress_sharpe",
                _t(lang, "Sharpe khi tăng phí", "Stressed Sharpe"),
                stress,
                "number",
                2,
                _t(lang, "phí giao dịch +50%", "commission +50%"),
            )
        )
        limits.append(
            _t(
                lang,
                "Báo cáo mức thấp hơn giữa hai xác suất Sharpe giảm phát, không phải xác suất đồng thời.",
                "The lower of two deflated Sharpe probabilities is shown, not a joint probability.",
            )
        )
    cfg = _lab_config(run, plan.steps[primary][1])
    artifacts = [a for a in [_series(run, bt, f"{label}", "equity")] if a]
    return _Outcome(verdict, claim, metrics, evidence, limits, _findings(bt), cfg, artifacts)


def _pbo_spread(detail: Mapping[str, Any], lang: str) -> str:
    """Monte Carlo error of a sampled PBO (2 standard errors) for the metric context."""
    se = detail.get("pbo_se")
    if not se:
        return ""
    spread = _f(2.0 * se, "pct", 0, lang)
    return _t(lang, f"; ±{spread} do lấy mẫu tổ hợp", f"; ±{spread} from sampled combinations")


def _num(value: Any, lang: str) -> str:
    text = f"{float(value):g}"
    return text.replace(".", ",") if lang == "vi" else text


def _costs_limit(lang: str, bt: Mapping[str, Any], plan: ResearchPlan) -> str:
    args = plan.steps[plan.meta.get("primary", plan.meta.get("treat_step", 0))][1]
    costs = args.get("costs") or {}
    names = {
        "commission": _t(lang, "phí giao dịch", "commission"),
        "sell_tax": _t(lang, "thuế bán", "sell tax"),
        "slippage": _t(lang, "trượt giá", "slippage"),
    }
    parts = ", ".join(
        f"{names.get(k.removesuffix('_bps'), k.removesuffix('_bps').replace('_', ' '))} "
        f"{_num(v, lang)} bps"
        for k, v in costs.items()
    )
    slips = bool(args.get("slippage"))
    modelled = _t(
        lang,
        "tác động giá ngoài mức trượt giá đã nêu không được mô hình hoá"
        if slips
        else "không mô hình hoá trượt giá hay tác động giá",
        "no market impact beyond the stated slippage is modelled"
        if slips
        else "no slippage or market impact is modelled",
    )
    return _t(
        lang,
        f"Mô hình chi phí: {parts or 'không có'}; {modelled}.",
        f"Cost model: {parts or 'none'}; {modelled}.",
    )


def _compare(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    b_step, t_step = meta["base_step"], meta["treat_step"]
    if not _need(run, b_step, t_step):
        return _missing(run)
    base_out, treat_out = run.results[b_step], run.results[t_step]
    trials = {t.seq: t for t in run.study.trials()}
    tb, tt = trials[base_out["evidence"]["trial_seq"]], trials[treat_out["evidence"]["trial_seq"]]
    tb_map = dict(zip(tb.timestamps or (), tb.returns, strict=True))
    common = [ts for ts in (tt.timestamps or ()) if ts in tb_map]
    tt_map = dict(zip(tt.timestamps or (), tt.returns, strict=True))
    base = [tb_map[t] for t in common]
    treat = [tt_map[t] for t in common]
    metric = meta["metric"]
    boot = analyses.paired_bootstrap(
        base, treat, metric=metric, seed=plan.seed, periods_per_year=tb.periods_per_year
    )
    audit = _audit_state(run, meta.get("audit_step"))
    p = boot["p_better"]
    if boot["n_obs"] < MIN_COMPARE_OBS:
        verdict = "inconclusive"
    elif audit == "fail" or p < DSR_BAR:
        verdict = "not_supported"
    elif audit != "pass":
        verdict = "inconclusive"
    else:
        verdict = "supported"
    report = run.tool("study_report", {})
    n = report["n_trials"]
    unit = {"sharpe": "number", "volatility": "pct", "max_drawdown": "pct", "total_return": "pct"}[
        metric
    ]
    dec = 2 if unit == "number" else 1
    m_name = {"sharpe": _t(lang, "tỷ lệ Sharpe", "Sharpe ratio"),
              "volatility": _t(lang, "biến động hằng năm", "annualised volatility"),
              "max_drawdown": _t(lang, "sụt giảm tối đa", "maximum drawdown"),
              "total_return": _t(lang, "lợi suất tổng", "total return")}[metric]  # fmt: skip
    t_v, b_v = _f(boot["treat"], unit, dec, lang), _f(boot["base"], unit, dec, lang)
    p_s, bar_s = _f(p, "pct", 0, lang), _f(DSR_BAR, "pct", 0, lang)
    if boot["n_obs"] < MIN_COMPARE_OBS:
        why = _t(
            lang,
            f"chỉ có {boot['n_obs']} quan sát chung, ít hơn {MIN_COMPARE_OBS} cần thiết",
            f"only {boot['n_obs']} shared observations, fewer than the {MIN_COMPARE_OBS} needed",
        )
    elif audit == "fail":
        why = _t(lang, "kiểm tra nhìn trước thất bại", "the look-ahead audit failed")
    elif p < DSR_BAR:
        why = _t(lang, f"dưới ngưỡng {bar_s}", f"below the {bar_s} bar")
    elif audit != "pass":
        why = _t(lang, "chưa đủ bằng chứng về nhìn trước", "look-ahead check incomplete")
    else:
        why = _t(lang, f"đạt ngưỡng {bar_s}", f"meeting the {bar_s} bar")
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, {m_name} của {meta['treat_label']} là {t_v} so với {b_v} của "
        f"{meta['base_label']}; xác suất {meta['treat_label']} tốt hơn theo bootstrap theo khối là "
        f"{p_s} ({why}), nên giả thuyết {_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, the {m_name} of {meta['treat_label']} was {t_v} against {b_v} for "
        f"{meta['base_label']}; the paired block-bootstrap probability that {meta['treat_label']} is "
        f"better is {p_s} ({why}), so the hypothesis is {_verdict_word(lang, verdict)}.",
    )
    metrics = [
        Metric("treat", meta["treat_label"], boot["treat"], unit, dec, m_name, True),
        Metric("base", meta["base_label"], boot["base"], unit, dec, m_name, True),
        Metric("p_better", _t(lang, "Xác suất tốt hơn", "Probability better"), p, "pct", 0,
               _t(lang, "bootstrap theo khối, 400 lần; ngưỡng 95%", "block bootstrap, 400 resamples; bar 95%"), True),
        Metric("diff", _t(lang, "Chênh lệch", "Difference"), boot["diff"], "pp" if unit == "pct" else "number", dec,
               f"{_f(boot['ci_low'], unit, dec, lang)} … {_f(boot['ci_high'], unit, dec, lang)} (95%)", True),
        Metric("n_obs", _t(lang, "Số quan sát", "Observations"), boot["n_obs"], "int", 0, ""),
    ]  # fmt: skip
    if unit == "pct":  # pp metric holds percentage points
        metrics[3] = replace(metrics[3], value=boot["diff"] * 100, unit="pp")
    dsr, pbo = report["deflated_sharpe"], report["pbo"]
    limits = [_data_limit(plan), _costs_limit(lang, treat_out, plan)]
    limits.append(
        _t(
            lang,
            "Hai cấu hình được so sánh trên cùng một mẫu; bootstrap giữ phụ thuộc theo khối 10 phiên.",
            "Both configurations are compared on the same sample; the bootstrap keeps dependence in 10-bar blocks.",
        )  # fmt: skip
    )
    evidence = {
        "trials": {"n": n, "budget": run.session.max_trials},
        "deflated_sharpe": dsr, "pbo": pbo,
        "lookahead_audit": audit, "lockbox": "not_used", "n_obs": boot["n_obs"],
        "bootstrap": {k: boot[k] for k in ("metric", "p_better", "n_boot", "diff", "ci_low", "ci_high")},
    }  # fmt: skip
    artifacts = [
        a for a in (
            _series(run, treat_out, meta["treat_label"], "equity"),
            _series(run, base_out, meta["base_label"], "baseline"),
        ) if a
    ]  # fmt: skip
    return _Outcome(verdict, claim, metrics, evidence, limits, _findings(treat_out),
                    _lab_config(run, plan.steps[t_step][1]), artifacts)  # fmt: skip


def _stat_evidence(run: _Run, n_obs: int, tests: int | None = None) -> dict[str, Any]:
    # A descriptive test is not an investable return series. Don't invent a trial or
    # attach the DSR of a different question in the same MCP session.
    n = run.study.n_trials
    report = run.tool("study_report", {}) if n > run.initial_trials else {}
    return {
        "trials": {"n": n, "budget": run.session.max_trials},
        "statistical_tests": tests if tests is not None else 1,
        "deflated_sharpe": report.get("deflated_sharpe"),
        "pbo": report.get("pbo"),
        "lookahead_audit": "not_run",
        "lockbox": "not_used",
        "n_obs": n_obs,
    }


def _p_verdict(p: float | None, min_group: int) -> str:
    if p is None or min_group < MIN_EVENTS:
        return "inconclusive"
    return "supported" if p < P_BAR else "not_supported"


def _bucket_words(lang: str, bucket: str) -> str:
    if bucket in analyses.DOW:
        return bucket_name(lang, "day_of_week", analyses.DOW.index(bucket))
    return bucket_name(lang, "month", int(bucket.removeprefix("month ")))


def _seasonality(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    if not _need(run, 0):
        return _missing(run)
    res = run.results[0]
    best = res["best"]
    verdict = _p_verdict(res["p_adjusted"], res["min_group"])
    what = meta["what"] if res["named"] else _bucket_words(lang, best["bucket"])
    versus = meta.get("versus")
    adj = _f(res["p_adjusted"], "number", 3, lang)
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, lợi suất trung bình mỗi phiên của nhóm “{what}” là "
        f"{_f(best['mean'], 'pct', 3, lang)} so với {_f(best['rest_mean'], 'pct', 3, lang)} ở "
        f"{f'nhóm “{versus}”' if versus else 'các phiên còn lại'} "
        f"(p = {adj} sau hiệu chỉnh cho {res['k']} nhóm), nên giả thuyết "
        f"{_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, the mean daily return of “{what}” was "
        f"{_f(best['mean'], 'pct', 3, lang)} against {_f(best['rest_mean'], 'pct', 3, lang)} "
        f"{f'for “{versus}”' if versus else 'on all other days'} "
        f"(p = {adj} after adjusting for {_count(res['k'], 'bucket')}), so the hypothesis is "
        f"{_verdict_word(lang, verdict)}.",
    )
    metrics = [
        Metric("mean_inside", _t(lang, "Lợi suất TB trong nhóm", "Mean return in bucket"), best["mean"], "pct", 3, what, True),
        Metric("mean_rest", _t(lang, "Lợi suất TB phần còn lại", "Mean return elsewhere"), best["rest_mean"], "pct", 3, versus or "", True),
        Metric("p_adjusted", _t(lang, "p-value đã hiệu chỉnh", "Adjusted p-value"), res["p_adjusted"], "number", 3,
               _t(lang, "ngưỡng 0,05", "bar 0.05"), True),
        Metric("t_stat", _t(lang, "Thống kê t", "t statistic"), best["t"], "number", 2, "", True),
        Metric("n_bucket", _t(lang, "Quan sát trong nhóm", "Observations in bucket"), best["n"], "int", 0, ""),
        Metric("n_obs", _t(lang, "Tổng quan sát", "Total observations"), res["n_obs"], "int", 0, ""),
    ]  # fmt: skip
    limits = [
        _data_limit(plan),
        _t(
            lang,
            "p-value dùng xấp xỉ chuẩn cho kiểm định Welch.",
            "p-values use the normal approximation to Welch's t.",
        ),
        _t(
            lang,
            "Lợi suất là trung bình các mã cùng trọng số; dữ liệu mô phỏng có một thanh mỗi ngày dương lịch nên thứ trong tuần chỉ là nhãn, không phải phiên giao dịch.",
            "Returns are the equal-weight average of the symbols; synthetic bars are calendar days, so weekdays are labels, not exchange sessions.",
        ),  # fmt: skip
    ]
    if best["n"] < 30:
        limits.append(
            _t(
                lang,
                f"Nhóm chỉ có {best['n']} quan sát.",
                f"The bucket has only {best['n']} observations.",
            )
        )
    return _Outcome(verdict, claim, metrics, _stat_evidence(run, res["n_obs"], res["k"]), limits)


def _regime(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    stat_step = len(plan.steps) - 1
    if not _need(run, stat_step):
        return _missing(run)
    res = run.results[stat_step]
    verdict = _p_verdict(res["p_one_sided"], res["min_group"])
    audit = _audit_state(run, meta.get("audit_step"))
    if audit == "fail":
        verdict = "not_supported"
    elif "audit_step" in meta and audit != "pass" and verdict == "supported":
        verdict = "inconclusive"
    what = meta["what"]
    good = "low" if res["better"] == "low" else "high"
    hi, lo = _f(res["mean_high"], "pct", 3, lang), _f(res["mean_low"], "pct", 3, lang)
    p = _f(res["p_one_sided"], "number", 3, lang)
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, lợi suất trung bình mỗi phiên của {what} là {lo} ở ngày ít biến "
        f"động và {hi} ở ngày nhiều biến động (p một phía = {p}), nên giả thuyết "
        f"{_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, the mean daily return of {what} was {lo} on low-volatility days and "
        f"{hi} on high-volatility days (one-sided p = {p}), so the hypothesis is "
        f"{_verdict_word(lang, verdict)}.",
    )
    metrics = [
        Metric("mean_low", _t(lang, "TB ngày ít biến động", "Mean, low-vol days"), res["mean_low"], "pct", 3, f"n = {res['n_low']}", True),
        Metric("mean_high", _t(lang, "TB ngày nhiều biến động", "Mean, high-vol days"), res["mean_high"], "pct", 3, f"n = {res['n_high']}", True),
        Metric("p_value", _t(lang, "p-value một phía", "One-sided p-value"), res["p_one_sided"], "number", 3,
               _t(lang, "ngưỡng 0,05", "bar 0.05"), True),
        Metric("t_stat", _t(lang, "Thống kê t", "t statistic"), res["t"], "number", 2, good, True),
        Metric("n_obs", _t(lang, "Số quan sát", "Observations"), res["n_obs"], "int", 0, ""),
    ]  # fmt: skip
    limits = [
        _data_limit(plan),
        _t(
            lang,
            "Ngày được chia theo trung vị của cả mẫu: mô tả, không phải quy tắc giao dịch được.",
            "Days are split at the sample median: descriptive, not a tradable rule.",
        ),
        _t(lang, "p-value dùng xấp xỉ chuẩn.", "p-values use the normal approximation."),
    ]
    evidence = _stat_evidence(run, res["n_obs"])
    evidence["lookahead_audit"] = audit
    findings = _findings(run.results.get(meta.get("primary", -1)))
    cfg = (
        _lab_config(run, plan.steps[meta["primary"]][1])
        if "primary" in meta and _need(run, meta["primary"])
        else None
    )
    return _Outcome(verdict, claim, metrics, evidence, limits, findings, cfg)


def _autocorr(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    if not _need(run, 0):
        return _missing(run)
    res = run.results[0]
    verdict = "supported" if res["p_two_sided"] < P_BAR else "not_supported"
    if res["n_obs"] < 60:
        verdict = "inconclusive"
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, tự tương quan bậc {res['lag']} của {meta['what']} là "
        f"{_f(res['rho'], 'number', 3, lang)} (p hai phía = {_f(res['p_two_sided'], 'number', 3, lang)}), "
        f"nên giả thuyết {_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, the lag-{res['lag']} autocorrelation of {meta['what']} was "
        f"{_f(res['rho'], 'number', 3, lang)} (two-sided p = {_f(res['p_two_sided'], 'number', 3, lang)}), "
        f"so the hypothesis is {_verdict_word(lang, verdict)}.",
    )
    metrics = [
        Metric("rho", _t(lang, "Hệ số tự tương quan", "Autocorrelation"), res["rho"], "number", 3, f"lag {res['lag']}", True),
        Metric("p_value", _t(lang, "p-value hai phía", "Two-sided p-value"), res["p_two_sided"], "number", 3,
               _t(lang, "ngưỡng 0,05", "bar 0.05"), True),
        Metric("t_stat", _t(lang, "Thống kê t", "t statistic"), res["t"], "number", 2, "", True),
        Metric("n_obs", _t(lang, "Số quan sát", "Observations"), res["n_obs"], "int", 0, "", True),
    ]  # fmt: skip
    limits = [
        _data_limit(plan),
        _t(
            lang,
            "p-value dùng xấp xỉ chuẩn với sai số chịu được biến động tụ cụm (t = Σxₜxₜ₋ₖ / √Σ(xₜxₜ₋ₖ)²).",
            "p-values use the normal approximation with an error robust to volatility clustering (t = Σxₜxₜ₋ₖ / √Σ(xₜxₜ₋ₖ)²).",
        ),
    ]
    return _Outcome(verdict, claim, metrics, _stat_evidence(run, res["n_obs"]), limits)


def _price_band(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    if not _need(run, 0):
        return _missing(run)
    res = run.results[0]
    verdict = _p_verdict(res["p_one_sided"], res["min_group"])
    side = _t(
        lang,
        "trần" if res["side"] == "up" else "sàn",
        "limit-up" if res["side"] == "up" else "limit-down",
    )
    counts = _t(
        lang,
        f"Trên {_data_words(plan)} với biên độ ±{_f(res['band'], 'pct', 0, lang)}, có {res['n_events']} lần kịch {side} "
        f"trong {res['n_hit_days']} ngày, {res['n_event_days']} ngày trong số đó có mã khác không kịch {side} để so sánh",
        f"On {_data_words(plan)} with a ±{_f(res['band'], 'pct', 0, lang)} band, there were {res['n_events']} {side} closes "
        f"on {res['n_hit_days']} days, {res['n_event_days']} of them with other names that did not hit to compare",
    )
    if res["mean_after"] is None:
        compare = _t(
            lang,
            "; không có ngày như vậy nên chênh lệch không được tính",
            "; with no such day the comparison was not computed",
        )
    else:
        p_text = (
            _t(lang, "không tính được p một phía", "one-sided p not computed")
            if res["p_one_sided"] is None
            else _t(lang, "p một phía = ", "one-sided p = ")
            + _f(res["p_one_sided"], "number", 3, lang)
        )
        compare = _t(
            lang,
            f"; lợi suất {res['horizon']} phiên sau đó của các mã kịch {side} trung bình {_f(res['mean_after'], 'pct', 2, lang)} "
            f"so với {_f(res['mean_other'], 'pct', 2, lang)} của các mã khác cùng ngày ({p_text})",
            f"; on those days the next {res['horizon']}-day return of the names that hit averaged "
            f"{_f(res['mean_after'], 'pct', 2, lang)} against {_f(res['mean_other'], 'pct', 2, lang)} for the other names ({p_text})",
        )
    halt_text, halt_limits = _halt_note(lang, meta["market"])
    claim = (
        counts
        + compare
        + _t(
            lang,
            f", nên giả thuyết {_verdict_word(lang, verdict)}.",
            f", so the hypothesis is {_verdict_word(lang, verdict)}.",
        )
        + halt_text
    )
    metrics = [
        Metric("n_events", _t(lang, "Số lần kịch biên độ", "Limit hits"), res["n_events"], "int", 0, side, True),
        Metric("n_hit_days", _t(lang, "Số ngày có mã kịch biên độ", "Days with a hit"), res["n_hit_days"], "int", 0, side),
        Metric("n_event_days", _t(lang, "Số ngày sự kiện", "Event days"), res["n_event_days"], "int", 0,
               _t(lang, "ngưỡng 10", "bar 10")),
        Metric("mean_after", _t(lang, "TB sau sự kiện", "Mean after event"), res["mean_after"], "pct", 2, f"{res['horizon']}d", True),
        Metric("mean_other", _t(lang, "TB mã khác cùng ngày", "Mean, other names same day"), res["mean_other"], "pct", 2, "", True),
        Metric("p_value", _t(lang, "p-value một phía", "One-sided p-value"), res["p_one_sided"], "number", 3,
               _t(lang, "ngưỡng 0,05", "bar 0.05"), True),
        Metric("band", _t(lang, "Biên độ giá", "Price band"), res["band"], "pct", 0, meta["market"]),
    ]  # fmt: skip
    limits = [
        *halt_limits,
        _data_limit(plan),
        _t(
            lang,
            "Dữ liệu mô phỏng không bị chặn bởi biên độ: kịch biên độ là mức thay đổi đóng cửa đạt ≥98% biên độ.",
            "Synthetic prices are not clamped by the band: a hit is a close-to-close move of at least 98% of the band.",
        ),
        _t(
            lang,
            f"Mỗi ngày sự kiện là một quan sát (mã kịch biên độ trừ mã khác cùng ngày); sai số Bartlett tính đến các cửa sổ {res['horizon']} phiên chồng nhau. Ngày mọi mã cùng kịch biên độ không có so sánh và bị bỏ qua.",
            f"Each event day is one observation (names that hit minus the other names that day); a Bartlett error allows for overlapping {res['horizon']}-day windows. Days on which every name hit have no comparison and are left out.",
        ),
    ]
    return _Outcome(verdict, claim, metrics, _stat_evidence(run, res["n_event_days"]), limits)


def _factor(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    if not _need(run, 0):
        return _missing(run)
    out = run.results[0]
    board = out["leaderboard"]
    if not board["rank"]:
        return _missing(run)
    report = run.tool("study_report", {})
    n = report["n_trials"]
    # the variants tried beside it only count as trials; of several named factors, the best ranked
    names = {compile_expr(expr).hash(): name for expr, name in meta["asked"].items()}
    row = next((i for i, key in enumerate(board["hash"]) if key in names), None)
    if row is None:
        return _missing(run)
    label, expr = names[board["hash"][row]], board["expr"][row]
    ic, ir, dsr = board["ic_mean"][row], board["ic_ir"][row], board["dsr"][row]
    positive = ic is not None and ic > 0
    if meta.get("negative"):  # the step scored the factor times -1; the card shows the factor
        ic, ir = (None if x is None else 0.0 - x for x in (ic, ir))
    if dsr is None or report["eligibility"] == "blocked":
        verdict = "inconclusive"
    elif positive and dsr >= DSR_BAR:
        verdict = "supported"
    else:
        verdict = "not_supported"
    if dsr is None:
        why = ""
    elif not positive:
        why = (
            _t(lang, ", và IC không âm", ", and the IC is not negative")
            if meta.get("negative")
            else _t(lang, ", và IC không dương", ", and the IC is not positive")
        )
    elif dsr < DSR_BAR:
        why = _t(
            lang,
            f", dưới ngưỡng {_f(DSR_BAR, 'pct', 0, lang)}",
            f", below the {_f(DSR_BAR, 'pct', 0, lang)} bar",
        )
    else:
        why = _t(
            lang,
            f", đạt ngưỡng {_f(DSR_BAR, 'pct', 0, lang)}",
            f", meeting the {_f(DSR_BAR, 'pct', 0, lang)} bar",
        )
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, yếu tố “{label}” có IC hạng trung bình {_f(ic, 'number', 3, lang)} "
        f"(IC/độ lệch {_f(ir, 'number', 2, lang)}); sau khi đếm {n} ứng viên, xác suất giảm phát là "
        f"{_f(dsr, 'pct', 0, lang)}{why}, nên giả thuyết {_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, the factor “{label}” had a mean rank IC of {_f(ic, 'number', 3, lang)} "
        f"(IC information ratio {_f(ir, 'number', 2, lang)}); after counting {_count(n, 'candidate')}, its deflated "
        f"probability is {_f(dsr, 'pct', 0, lang)}{why}, so the hypothesis is {_verdict_word(lang, verdict)}.",
    )
    metrics = [
        Metric("ic_mean", _t(lang, "IC hạng trung bình", "Mean rank IC"), ic, "number", 3, label, True),
        Metric("ic_ir", _t(lang, "IC / độ lệch chuẩn", "IC information ratio"), ir, "number", 2, "", True),
        Metric("deflated_sharpe", _t(lang, "Xác suất giảm phát", "Deflated probability"), dsr, "pct", 0,
               _t(lang, f"{n} ứng viên; ngưỡng 95%", f"{_count(n, 'candidate')}; bar 95%"), True),
        Metric("n_candidates", _t(lang, "Số ứng viên", "Candidates"), n, "int", 0, "", True),
    ]  # fmt: skip
    limits = [
        _data_limit(plan),
        _t(
            lang,
            "IC đo trên toàn bộ mẫu nghiên cứu, không có lockbox riêng.",
            "IC is measured on the whole research sample; no separate lockbox.",
        ),
        _t(lang, f"Biểu thức đã chuẩn hóa: {expr}", f"Canonical expression: {expr}"),
    ]
    evidence = {
        "trials": {"n": n, "budget": run.session.max_trials},
        "deflated_sharpe": dsr, "pbo": report["pbo"],
        "eligibility": report["eligibility"], "eligibility_reasons": report["eligibility_reasons"],
        "lookahead_audit": "not_run", "lockbox": "not_used",
        "n_obs": len(run._data().timeline),
    }  # fmt: skip
    return _Outcome(verdict, claim, metrics, evidence, limits)


def _lookahead(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    if not _need(run, 0):
        return _missing(run)
    audit = run.results[0]["audit"]
    state = _audit_state(run, 0)
    verdict = {"pass": "supported", "fail": "not_supported"}.get(state, "inconclusive")
    status_word = _t(
        lang,
        {"pass": "đạt", "fail": "không đạt", "inconclusive": "chưa đủ bằng chứng"}[state],
        audit["status"],
    )
    checked = f"{audit['n_sampled']}/{audit['n_decision_times']}"
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, kiểm tra nhìn trước của {meta['label']} cắt dữ liệu tại "
        f"{checked} thời điểm có thể kiểm và cho kết quả “{status_word}” ({audit['biased_entry_signals']} tín hiệu vào "
        f"và {audit['biased_exit_signals']} tín hiệu ra bị lệch), nên giả thuyết {_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, the look-ahead audit of {meta['label']} truncated the data at "
        f"{checked} candidate times and returned “{status_word}” ({audit['biased_entry_signals']} entry and "
        f"{audit['biased_exit_signals']} exit signals changed), so the hypothesis is {_verdict_word(lang, verdict)}.",
    )
    metrics = [
        Metric("audit", _t(lang, "Kết quả kiểm tra", "Audit result"), status_word, "text", 0, "", True),
        Metric("n_sampled", _t(lang, "Thời điểm được kiểm", "Checked times"), audit["n_sampled"], "int", 0, checked, True),
        Metric("biased_entry", _t(lang, "Tín hiệu vào bị lệch", "Biased entry signals"), audit["biased_entry_signals"], "int", 0, "", True),
        Metric("biased_exit", _t(lang, "Tín hiệu ra bị lệch", "Biased exit signals"), audit["biased_exit_signals"], "int", 0, "", True),
    ]  # fmt: skip
    limits = [
        _data_limit(plan),
        _t(
            lang,
            "Phép kiểm chỉ thay đổi dữ liệu đưa vào chiến lược, không kiểm được nguồn bên ngoài.",
            "Truncation tests only the data passed to the strategy, not external information.",
        ),
    ]
    evidence = {
        "trials": {"n": 0, "budget": plan.budget}, "deflated_sharpe": None, "pbo": None,
        "lookahead_audit": state, "lockbox": "not_used", "n_obs": audit["n_decision_times"],
    }  # fmt: skip
    return _Outcome(verdict, claim, metrics, evidence, limits)


def _halt_note(lang: str, market_id: str, on: date | None = None) -> tuple[str, list[str]]:
    """``(sentence, limits)`` an answer adds when the rulebook version it reads (in force ``on`` a
    date, else the latest, as on a rule page) is suspended: the claim says from when, the first
    limit gives the rulebook's own reason in the answer's language (which names where the market
    went); nothing otherwise."""
    status = halt_status(market_registry.get_rulebook(market_id), on, lang)
    if not status["suspended"]:
        return "", []
    since = status["suspended_from"]
    sentence = _t(
        lang,
        f" {market_id} không nhận lệnh từ ngày {since}; quy định dùng ở đây là của phiên giao dịch cuối cùng trước ngày đó.",
        f" {market_id} takes no orders from {since}; the rules used here are those of its last session before that day.",
    )
    reason = _t(
        lang,
        f"Theo hồ sơ quy định: {status['halt_reason']}.",
        f"The rulebook says: {status['halt_reason']}.",
    )
    return sentence, [reason]


def _rules_limit(lang: str) -> str:
    return _t(
        lang,
        "Câu trả lời lấy từ hồ sơ quy định tích hợp sẵn và có ngày hiệu lực; kiểm tra lại với sàn trước khi dựa vào.",
        "The answer is read from the built-in, dated rulebook; check it with the venue before relying on it.",
    )


# the rules an answer states, and their fields in a rulebook version
_STATED_RULES = {
    "lot_size": ("lô giao dịch", "lot size"),
    "settlement_days": ("thanh toán", "settlement"),
    "band": ("biên độ giá", "price band"),
    "allow_short": ("bán khống", "short selling"),
}


def _dated_rules_limits(lang: str, version: Mapping[str, Any], asked: Sequence[str]) -> list[str]:
    """What the version in force on the date asked does not document, of the rules stated."""
    if version["effective"] is None:
        return [
            _t(
                lang,
                "Sàn này chỉ có một bộ quy định được ghi lại là bộ hiện hành; bộ đó chưa được kiểm chứng cho ngày được hỏi.",
                "Only today's rules are recorded for this venue; they were not checked for the date asked.",
            )
        ]
    fields = {venue.TOPICS[t][1]: venue.label(t, lang).lower() for t in asked}
    fields |= {key: _t(lang, *names) for key, names in _STATED_RULES.items()}
    copied = [name for key, name in fields.items() if key in version["carried"]]
    limits = []
    if copied:
        limits.append(
            _t(
                lang,
                f"Nguồn của giai đoạn này không nêu: {', '.join(copied)}. Giá trị đưa ra lấy từ giai đoạn khác.",
                f"The sources of that period do not state: {', '.join(copied)}. The values given come from another period.",
            )
        )
    if version["unsupported"]:
        listed = "; ".join(version["unsupported"])
        limits.append(
            _t(
                lang,
                f"Hồ sơ còn ghi, bằng tiếng Anh, điều mà các giá trị trên chưa thể hiện: {listed}.",
                f"The rulebook also records what the values above do not show: {listed}.",
            )
        )
    return limits


def _unrecorded(run: _Run) -> _Outcome | None:
    """The answer for a date before the first recorded version of a rulebook."""
    plan, lang, on = run.plan, run.plan.lang, run.plan.meta.get("on")
    if not on:
        return None
    market = plan.meta["market"]
    first = market_registry.get_rulebook(market).versions[0].effective
    if date.fromisoformat(on) >= first:
        return None
    claim = _t(
        lang,
        f"Chưa trả lời được: hồ sơ quy định của {market} bắt đầu từ ngày {first}, chưa có quy định nào được ghi lại cho ngày {on}.",
        f"This cannot be answered: the recorded rules of {market} start on {first}, and none are recorded for {on}.",
    )
    return replace(_missing(run), claim=claim)


def _rules(run: _Run) -> _Outcome:
    plan, lang = run.plan, run.plan.lang
    if not _need(run, 0):
        return _unrecorded(run) or _missing(run)
    m = run.results[0]["markets"][0]
    on, version = m.get("on"), m.get("version")
    day = date.fromisoformat(on) if on else None
    rules = market_registry.resolve_market(m["id"])
    if day:
        rules = market_registry.get_rulebook(m["id"]).in_force(day).rules
    band = None if rules.band is None else float(rules.band.pct)
    band_text = (
        _t(
            lang,
            f"biên độ giá ±{_f(band, 'pct', 0, lang)}",
            f"daily price band ±{_f(band, 'pct', 0, lang)}",
        )
        if band
        else _t(lang, "không có biên độ giá", "no daily price band")
    )
    halt_text, halt_limits = _halt_note(lang, m["id"], day)
    when = _t(lang, f" vào ngày {on}", f" on {on}") if on else ""
    asked = list(plan.meta.get("topics", ()))
    first = "".join(f"{venue.phrase(t, rules, lang)}; " for t in asked)
    lot, settles = venue.lot(rules, lang), f"T+{rules.settlement_days}"
    short_ok = (
        _t(lang, "cho phép bán khống", "short selling allowed")
        if rules.allow_short
        else _t(lang, "không cho phép bán khống", "no short selling")
    )
    claim = (
        _t(
            lang,
            f"Theo hồ sơ quy định của {m['name']} ({m['id']}){when}: {first}lô giao dịch {lot}, thanh toán {settles}, "
            f"{band_text}, {short_ok}.",
            f"According to the rulebook of {m['name']} ({m['id']}){when}: {first}lot size {lot}, settlement {settles}, "
            f"{band_text}, {short_ok}.",
        )
        + halt_text
    )
    metrics = [
        *(Metric(t, venue.label(t, lang), venue.state(t, rules, lang), "text", 0, "", True) for t in asked),
        Metric("lot_size", _t(lang, "Lô giao dịch", "Lot size"), lot, "text", 0, "", True),
        Metric("settlement_days", _t(lang, "Thanh toán", "Settlement"), settles, "text", 0, "", True),
        Metric("band", _t(lang, "Biên độ giá", "Price band"), band, "pct", 0, "", True),
        Metric("allow_short", _t(lang, "Bán khống", "Short selling"),
               _t(lang, "có", "yes") if rules.allow_short else _t(lang, "không", "no"), "text", 0, "", True),
    ]  # fmt: skip
    if version and version["sources"]:
        sources = [
            {"title": f"{urlsplit(url).netloc}: {version['summary']}"[:120], "url": url}
            for url in version["sources"]
        ]
    else:
        sources = []
        for note in rules.notes:
            url = _SOURCE_URL.search(note)
            if url:
                title = _source_title(note[: url.start()]) or urlsplit(url[0]).netloc
                sources.append({"title": title, "url": url[0]})
    gaps = _dated_rules_limits(lang, version, asked) if version else []
    if plan.meta.get("assumed"):
        gaps.insert(
            0,
            _t(
                lang,
                f"Không nhận ra sàn nào trong câu hỏi, nên đây là quy định của {m['id']}.",
                f"The question names no venue VietQuant knows, so these are the rules of {m['id']}.",
            ),
        )
    limits = [*halt_limits, *gaps, _rules_limit(lang)]
    evidence = {"trials": {"n": 0, "budget": plan.budget}, "deflated_sharpe": None, "pbo": None,
                "lookahead_audit": "not_run", "lockbox": "not_used", "n_obs": 0}  # fmt: skip
    return _Outcome("descriptive", claim, metrics, evidence, limits, sources=sources)


def _risk(run: _Run) -> _Outcome:
    plan, lang = run.plan, run.plan.lang
    if not _need(run, 0):
        return _missing(run)
    bt = run.results[0]
    perf = bt["metrics"]["performance"]
    n_sym = len(plan.data.symbols)
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, danh mục tỷ trọng bằng nhau gồm {n_sym} mã có biến động {_f(perf['volatility'], 'pct', 1, lang)} "
        f"mỗi năm, VaR 95% một ngày {_f(perf['var_95'], 'pct', 2, lang)}, CVaR {_f(perf['cvar_95'], 'pct', 2, lang)} và sụt giảm tối đa "
        f"{_f(perf['max_drawdown'], 'pct', 1, lang)}.",
        f"On {_data_words(plan)}, an equal-weight portfolio of {n_sym} symbols had annualised volatility of "
        f"{_f(perf['volatility'], 'pct', 1, lang)}, a one-day 95% VaR of {_f(perf['var_95'], 'pct', 2, lang)}, CVaR of "
        f"{_f(perf['cvar_95'], 'pct', 2, lang)} and a maximum drawdown of {_f(perf['max_drawdown'], 'pct', 1, lang)}.",
    )
    metrics = [
        Metric("volatility", _t(lang, "Biến động hằng năm", "Annualised volatility"), perf["volatility"], "pct", 1, "", True),
        Metric("var_95", _t(lang, "VaR 95% (1 ngày)", "VaR 95% (1 day)"), perf["var_95"], "pct", 2, "", True),
        Metric("cvar_95", _t(lang, "CVaR 95% (1 ngày)", "CVaR 95% (1 day)"), perf["cvar_95"], "pct", 2, "", True),
        Metric("max_drawdown", _t(lang, "Sụt giảm tối đa", "Maximum drawdown"), perf["max_drawdown"], "pct", 1, "", True),
        Metric("skew", _t(lang, "Độ lệch", "Skew"), perf["skew"], "number", 2, ""),
        Metric("kurtosis", _t(lang, "Độ nhọn", "Kurtosis"), perf["kurtosis"], "number", 2, ""),
        Metric("n_obs", _t(lang, "Số quan sát", "Observations"), perf["periods"], "int", 0, ""),
    ]  # fmt: skip
    limits = [_data_limit(plan), _t(lang, "VaR và CVaR lịch sử mô tả mẫu, không dự báo tổn thất tương lai.",
                                    "Historical VaR and CVaR describe the sample; they do not forecast future losses.")]  # fmt: skip
    evidence = {"trials": {"n": run.study.n_trials, "budget": run.session.max_trials}, "deflated_sharpe": None, "pbo": None,
                "lookahead_audit": "not_run", "lockbox": "not_used", "n_obs": perf["periods"]}  # fmt: skip
    artifacts = [
        a
        for a in [
            _series(
                run, bt, _t(lang, "Danh mục tỷ trọng bằng nhau", "Equal-weight portfolio"), "equity"
            )
        ]
        if a
    ]
    return _Outcome("descriptive", claim, metrics, evidence, limits, _findings(bt),
                    _lab_config(run, plan.steps[0][1]), artifacts)  # fmt: skip


def _kelly(run: _Run) -> _Outcome:
    plan, lang = run.plan, run.plan.lang
    if not _need(run, 0):
        return _missing(run)
    res = run.results[0]
    if "mixed_calendars" in res:
        claim = _calendar_claim(res["mixed_calendars"], lang)
        findings = [
            {"id": "mixed_calendars", "severity": "high", "title": claim,
             "fix": _t(lang, "Hỏi lại với các mã có cùng lịch giao dịch.",
                       "Ask again with symbols that share one trading calendar.")},
        ]  # fmt: skip
        evidence = {"findings": findings, "mixed_calendars": res["mixed_calendars"]}
        return _Outcome("inconclusive", claim, [], evidence, [_data_limit(plan)], findings)
    half, full, double = res["rows"]
    ppy = res["periods_per_year"]
    clock = _t(lang, f"{ppy} kỳ/năm", f"{ppy} periods/year")
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, phân số Kelly ước lượng của danh mục tỷ trọng bằng nhau là {_f(res['f_star'], 'number', 2, lang)}; "
        f"tăng trưởng log hằng năm là {_f(half['growth'], 'pct', 1, lang)} ở nửa Kelly, {_f(full['growth'], 'pct', 1, lang)} ở Kelly đầy đủ "
        f"và {_f(double['growth'], 'pct', 1, lang)} ở gấp đôi Kelly.",
        f"On {_data_words(plan)}, the estimated Kelly fraction of an equal-weight portfolio was {_f(res['f_star'], 'number', 2, lang)}; "
        f"annual log growth was {_f(half['growth'], 'pct', 1, lang)} at half Kelly, {_f(full['growth'], 'pct', 1, lang)} at full Kelly and "
        f"{_f(double['growth'], 'pct', 1, lang)} at double Kelly.",
    )
    metrics = [
        Metric("f_star", _t(lang, "Phân số Kelly", "Kelly fraction"), res["f_star"], "number", 2, "", True),
        Metric("growth_half", _t(lang, "Tăng trưởng log, nửa Kelly", "Log growth, half Kelly"), half["growth"], "pct", 1, clock, True),
        Metric("growth_full", _t(lang, "Tăng trưởng log, Kelly", "Log growth, full Kelly"), full["growth"], "pct", 1, clock, True),
        Metric("growth_double", _t(lang, "Tăng trưởng log, gấp đôi", "Log growth, double Kelly"), double["growth"], "pct", 1, clock, True),
        Metric("n_obs", _t(lang, "Số quan sát", "Observations"), res["n_obs"], "int", 0, ""),
    ]  # fmt: skip
    limits = [
        _data_limit(plan),
        _t(
            lang,
            "Phân số Kelly ước lượng trong mẫu rất nhạy với sai số của lợi suất kỳ vọng; thống kê này không phải khuyến nghị tỷ trọng.",
            "An in-sample Kelly fraction is very sensitive to the error in the mean return; this statistic is not a sizing recommendation.",
        ),
    ]
    evidence = {"trials": {"n": 0, "budget": plan.budget}, "deflated_sharpe": None, "pbo": None,
                "lookahead_audit": "not_run", "lockbox": "not_used", "n_obs": res["n_obs"],
                "periods_per_year": ppy}  # fmt: skip
    return _Outcome("descriptive", claim, metrics, evidence, limits)


def _refused(run: _Run) -> _Outcome:
    plan, lang = run.plan, run.plan.lang
    claim = _t(
        lang,
        "VietQuant không đưa ra khuyến nghị mua, bán hay nắm giữ và không dự báo giá; hãy hỏi một giả thuyết có thể kiểm định, "
        "ví dụ “Chiến lược giao cắt SMA 20/50 có hiệu quả không?”.",
        "VietQuant gives no buy, sell or hold recommendations and does not forecast prices; ask a testable "
        "hypothesis instead, for example “Does the SMA 20/50 crossover work?”.",
    )
    evidence = {"trials": {"n": 0, "budget": plan.budget}, "deflated_sharpe": None, "pbo": None,
                "lookahead_audit": "not_run", "lockbox": "not_used", "n_obs": 0}  # fmt: skip
    return _Outcome("refused", claim, [], evidence, [DISCLAIMER[lang]])


_EVALUATORS = {
    "strategy": _strategy, "compare": _compare, "seasonality": _seasonality, "regime": _regime,
    "autocorr": _autocorr, "price_band": _price_band, "factor": _factor, "lookahead": _lookahead,
    "rules": _rules, "risk": _risk, "kelly": _kelly, "refused": _refused,
}  # fmt: skip


# ------------------------------------------------------------------------- entry points


def _study_name(plan: ResearchPlan) -> str:
    digest = hashlib.sha256(f"{plan.question}|{plan.seed}|{plan.lang}".encode()).hexdigest()
    return f"ask-{digest[:10]}"


def _title(plan: ResearchPlan, recipe_title: str | None) -> str:
    if recipe_title:
        return recipe_title
    text = plan.question if len(plan.question) <= 90 else plan.question[:87] + "…"
    return text


def _recipe_title(plan: ResearchPlan) -> str | None:
    if not plan.recipe:
        return None
    from vietquant.recipes import get_recipe

    return get_recipe(plan.recipe).title[plan.lang]


def _build_card(
    run: _Run,
    outcome: _Outcome,
    meter: Meter,
    command: str | None = None,
    kind: str | None = None,
    title: str | None = None,
) -> ResearchCard:
    plan = run.plan
    claim_issues = compliance_issues(outcome.claim, plan.lang) if plan.intent != "advice" else []
    if claim_issues:  # a guard, not a fallback: generated text must never advise
        raise AskError(f"generated claim failed the compliance check: {claim_issues}")
    evidence = dict(outcome.evidence)
    evidence["findings"] = outcome.findings
    steps = _audit_steps(plan)
    if steps and _need(run, *steps) and "lookahead_audit" in evidence:
        reports = [run.results[step]["audit"] for step in steps]
        checked = sum(a["n_sampled"] for a in reports)
        candidates = sum(a["n_decision_times"] for a in reports)
        evidence["lookahead_scope"] = (
            "none" if not checked else "exhaustive" if checked == candidates else "sampled"
        )
        evidence["lookahead_checked"] = checked
        evidence["lookahead_candidates"] = candidates
        if len(reports) > 1:
            outcome.limits.append(
                _t(
                    plan.lang,
                    "Độ phủ tính riêng từng mức phí, kể cả khi trùng thời điểm.",
                    "Coverage counts each commission scenario separately, even at the same time.",
                )
            )
        if checked < candidates:
            outcome.limits.append(
                _t(
                    plan.lang,
                    f"Đã kiểm nhìn trước tại {checked}/{candidates} thời điểm có thể kiểm. Không kết luận về những thời điểm còn lại.",
                    f"Look-ahead checked at {checked}/{candidates} candidate times. No conclusion about unchecked times.",
                )
            )
    if plan.meta.get("unused"):
        outcome.limits.append(unused_note(plan.lang, plan.meta["unused"]))
    command = command or plan_command(plan)
    provenance = (
        _provenance(run, outcome.config, command)
        if run.dataset
        else {
            "seed": plan.seed,
            "command": command,
            "code_version": _code_version(),
            "config_hash": fingerprint_config(plan.to_dict()),
        }  # fmt: skip
    )
    tags = [plan.intent, *(["recipe:" + plan.recipe] if plan.recipe else [])]
    trials = run.study.n_trials
    heading = title or _title(plan, _recipe_title(plan))
    if run.dataset and plan.data.kind == "synthetic":
        heading = _t(plan.lang, "[Dữ liệu mô phỏng] ", "[Synthetic data] ") + heading
        if plan.meta.get("scope_limit"):
            outcome.limits.append(plan.meta["scope_limit"])
    card = ResearchCard(
        kind=kind or ("recipe" if plan.recipe else "ask"),
        title=heading[:200],
        question=plan.question,
        claim=outcome.claim,
        verdict=outcome.verdict,
        lang=plan.lang,
        hypothesis=plan.hypothesis if plan.intent != "advice" else "",
        metrics=tuple(outcome.metrics),
        evidence=evidence,
        limits=tuple(outcome.limits),
        provenance=provenance,
        cost=meter.cost(trials=trials),
        artifacts=tuple(outcome.artifacts),
        sources=tuple(outcome.sources),
        tags=tuple(tags),
    )
    card = replace(card, evidence={**card.evidence, "rejection_rule": plan.rejection_rule})
    return card.sealed()


def execute_plan(
    plan: ResearchPlan,
    study: Study,
    meter: Meter,
    *,
    roots: Sequence[Path | str] = (),
    session: ResearchSession | None = None,
    command: str | None = None,
    title: str | None = None,
) -> tuple[AskResult, _Run]:
    """Run ``plan`` against an open ``study`` (shared by ``research-auto``: every trial counts)."""
    _check_audit_targets(plan)
    run = _Run(plan, study, [Path(r) for r in roots], session)
    if plan.meta["test"] == "refused":
        pass
    elif plan.meta["test"] == "rules":
        run.dataset = {}
    else:
        run.load_data()
    run.execute()
    outcome = _EVALUATORS[plan.meta["test"]](run)
    card = _build_card(run, outcome, meter, command, title=title)
    return AskResult(card=card, plan=plan, transcript=run.transcript, outputs=run.outputs), run


def run_plan(
    plan: ResearchPlan,
    *,
    study_dir: Path | str | None = None,
    roots: Sequence[Path | str] = (),
    max_trials: int | None = None,
    seed: int | None = None,
    meter: Meter | None = None,
) -> AskResult:
    """Run ``plan`` and return its card.  ``seed`` and ``max_trials`` override the plan's."""
    if seed is not None:
        plan = replace(plan, seed=seed)
    if max_trials is not None:
        plan = replace(plan, budget=max_trials, options={**plan.options, "max_trials": max_trials})
    plan = ResearchPlan.from_dict(plan.to_dict())  # the plan that runs is a validated plan
    meter = meter if meter is not None else Meter().__enter__()
    with tempfile.TemporaryDirectory(prefix="vietquant-ask-") as tmp:
        folder = Path(study_dir) if study_dir is not None else Path(tmp)
        folder.mkdir(parents=True, exist_ok=True)
        db = folder / f"{_study_name(plan)}.db"
        if db.exists():
            raise AskError(
                f"{db} already holds a study; use a new study_dir so trials are not mixed"
            )
        study = Study.open(_study_name(plan), path=db, hypothesis=plan.hypothesis)
        result, _ = execute_plan(plan, study, meter, roots=roots)
    return result


def ask(
    question: str,
    *,
    lang: str | None = None,
    seed: int | None = None,
    days: int | None = None,
    market: str | None = None,
    csv: str | None = None,
    pack: str | None = None,
    max_trials: int | None = None,
    study_dir: Path | str | None = None,
    roots: Sequence[Path | str] = (),
    llm: bool = False,
    transport: Any = None,
) -> AskResult:
    """Plan and run ``question``; with ``llm`` the optional language-model planner proposes the plan."""
    meter = Meter().__enter__()
    try:
        if llm:
            from vietquant.ask.llm import plan_with_llm

            plan = plan_with_llm(
                question, lang=lang, seed=seed, days=days, market=market, csv=csv,
                pack=pack, max_trials=max_trials, meter=meter, transport=transport,
            )  # fmt: skip
        else:
            plan = plan_question(
                question,
                lang=lang,
                seed=seed,
                days=days,
                market=market,
                csv=csv,
                pack=pack,
                max_trials=max_trials,
            )
        result = run_plan(plan, study_dir=study_dir, roots=roots, meter=meter)
    finally:
        meter.stop()
    return result
