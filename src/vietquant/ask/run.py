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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from vietquant import analytics
from vietquant import markets as market_registry
from vietquant.ask import analyses
from vietquant.ask.plan import AskError, ResearchPlan, plan_command, plan_question
from vietquant.card import Meter, Metric, ResearchCard, format_metric
from vietquant.mcp.tools import ResearchSession, ToolError, fingerprint_config
from vietquant.research.study import Study, StudyError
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
        self.handle = ""
        self.pack: dict[str, str] | None = None
        self.dataset: dict[str, Any] = {}
        self.transcript: list[dict[str, Any]] = []
        self.outputs: list[dict[str, Any]] = []
        self.results: dict[int, dict[str, Any]] = {}

    # -- plumbing
    def tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        out = self.session.tools[name].handler(args)
        payload = getattr(out, "payload", out)
        return dict(payload)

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
        instruments = {s: lab._instrument({}, s) for s in bars.symbols}  # noqa: SLF001
        return self.session._register(f"pack:{self.pack['pack_name']}", bars, instruments)  # noqa: SLF001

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

    def _session_tool(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool == "backtest" and self.session.budget_state()["exhausted"]:
            raise _StepError(
                f"trial budget {self.plan.budget} is spent; step skipped (raise --max-trials)"
            )
        if tool == "factor_eval":
            remaining = self.session.budget_state()["remaining"]
            need = len(set(args["expressions"]))
            if remaining is not None and need > remaining:
                raise _StepError(
                    f"{_count(need, 'candidate')} exceed the {_count(remaining, 'trial')} left"
                )
        return self.tool(tool, args)

    # -- statistical steps
    def _data(self) -> Any:
        """The bars the research may see (a sealed lockbox stays hidden)."""
        return self.session._visible(self.session.datasets[self.handle].data)  # noqa: SLF001

    def _market_series(self) -> tuple[list[int], list[float]]:
        return analyses.market_returns(self._data())

    def _record(self, label: str, rets: list[float], stamps: list[int], config: dict) -> None:
        remaining = self.session.budget_state()["remaining"]
        if remaining is not None and remaining < 1:
            raise _StepError(f"trial budget {self.plan.budget} is spent")
        self.study.record(
            rets,
            config={
                "tool": "ask",
                "dataset": self.session.datasets[self.handle].fingerprint,
                **config,
            },  # fmt: skip
            kind="custom",
            source="agent:ask",
            label=label,
            timestamps=stamps,
        )

    def _stat(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool == "stat_seasonality":
            stamps, rets = self._market_series()
            res = analyses.seasonality(
                stamps, rets, effect=args["effect"], value=args.get("value"), named=args["named"]
            )
            need = res["k"]
            remaining = self.session.budget_state()["remaining"]
            if remaining is not None and need > remaining:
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
                rules = market_registry.get_market(args["market"])
            except ValueError as exc:
                raise _StepError(str(exc)) from None
            if rules.band is None:
                raise _StepError(f"{args['market']} has no daily price band")
            data = self._data()
            return analyses.limit_hits(
                data, band=float(rules.band.pct), side=args["side"], horizon=args["horizon"]
            )
        if tool == "stat_kelly":
            stamps, rets = self._market_series()
            return analyses.kelly(rets, analytics.infer_periods_per_year(stamps))
        raise _StepError(f"unknown analysis {tool!r}")


def _summary(tool: str, out: dict[str, Any]) -> dict[str, Any]:
    if tool == "backtest":
        perf = out["metrics"]["performance"]
        return {
            "sharpe": perf["sharpe"], "total_return": perf["total_return"],
            "max_drawdown": perf["max_drawdown"], "trial_seq": out["evidence"]["trial_seq"],
        }  # fmt: skip
    if tool == "audit_lookahead":
        return {"status": out["audit"]["status"]}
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
    return status if status in ("pass", "fail") else "not_run"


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
    claim = _t(
        lang,
        f"Không thể trả lời: một bước cần thiết không chạy được ({why[:200]}).",
        f"The question could not be answered: a required step did not run ({why[:200]}).",
    )
    findings = [
        {"id": "step_failed", "severity": "high", "title": why[:200],
         "fix": _t(lang, "Tăng ngân sách thử hoặc sửa dữ liệu rồi chạy lại.",
                   "Raise the trial budget or fix the data, then rerun.")},
    ]  # fmt: skip
    return _Outcome(
        "inconclusive", claim, [], {"findings": findings}, [_data_limit(plan)], findings
    )


def _strategy(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    primary = meta["primary"]
    if not _need(run, primary):
        return _missing(run)
    bt = run.results[primary]
    perf = bt["metrics"]["performance"]
    psr = bt["metrics"]["significance"]["probabilistic_sharpe"]
    report = run.tool("study_report", {})
    n = report["n_trials"]
    dsr, pbo = report["deflated_sharpe"], report["pbo"]
    audit = _audit_state(run, meta.get("audit_step"))
    track = report.get("track_record") or {}
    min_trl = track.get("min_trl_obs_deflated") or track.get("min_trl_obs")
    n_obs = perf["periods"]
    short = min_trl is not None and n_obs < min_trl
    if audit == "fail":
        verdict = "not_supported"
    elif perf["sharpe"] is None or perf["sharpe"] <= 0:
        verdict = "not_supported"
    elif dsr is None:
        verdict = "inconclusive"
    elif dsr >= DSR_BAR and (pbo is None or pbo <= PBO_BAR):
        verdict = "supported"
    elif short and dsr < DSR_BAR and (pbo is None or pbo <= PBO_BAR):
        verdict = "inconclusive"
    else:
        verdict = "not_supported"
    label = meta["label"]
    sharpe_s = _f(perf["sharpe"], "number", 2, lang)
    mdd_s = _f(perf["max_drawdown"], "pct", 1, lang)
    if dsr is None:
        tail = _t(lang, f"mới có {n} lần thử nên chưa thể giảm phát Sharpe",
                  f"only {n} trial was counted, so the Sharpe ratio could not be deflated")  # fmt: skip
    else:
        tail = _t(
            lang,
            f"sau khi đếm {n} lần thử, xác suất Sharpe giảm phát của cấu hình tốt nhất là "
            f"{_f(dsr, 'pct', 0, lang)}",
            f"after counting {n} trials, the deflated Sharpe probability of the best configuration "
            f"is {_f(dsr, 'pct', 0, lang)}",
        )
    dsr_ok = dsr is not None and dsr >= DSR_BAR
    pbo_bad = pbo is not None and pbo > PBO_BAR
    dsr_bar, pbo_bar = _f(DSR_BAR, "pct", 0, lang), _f(PBO_BAR, "pct", 0, lang)
    pbo_s = _f(pbo, "pct", 0, lang)
    if audit == "fail":
        tail += _t(lang, " và kiểm tra nhìn trước thất bại", " and the look-ahead audit failed")
    elif perf["sharpe"] is None or perf["sharpe"] <= 0:
        tail += _t(lang, " và tỷ lệ Sharpe không dương", " and the Sharpe ratio is not positive")
    elif pbo_bad:
        tail += _t(
            lang,
            f"{', nhưng' if dsr_ok else ' và'} xác suất quá khớp backtest (PBO) là {pbo_s}, "
            f"vượt ngưỡng {pbo_bar}",
            f"{', but' if dsr_ok else ' and'} the probability of backtest overfitting (PBO) is "
            f"{pbo_s}, above the {pbo_bar} bar",
        )
    elif verdict == "inconclusive" and short and dsr is not None:
        tail += _t(
            lang,
            f", dưới ngưỡng {dsr_bar}, và mẫu {n_obs} quan sát ngắn hơn độ dài hồ sơ tối thiểu "
            f"({min_trl:.0f})",
            f", below the {dsr_bar} bar, and the sample of {n_obs} observations is shorter than "
            f"the minimum track record ({min_trl:.0f})",
        )
    elif dsr is not None and not dsr_ok:
        tail += _t(lang, f", dưới ngưỡng {dsr_bar}", f", below the {dsr_bar} bar")
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, {label} đạt tỷ lệ Sharpe {sharpe_s} và sụt giảm tối đa "
        f"{mdd_s}; {tail}, nên giả thuyết {_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, {label} had a Sharpe ratio of {sharpe_s} and a maximum drawdown "
        f"of {mdd_s}; {tail}, so the hypothesis is {_verdict_word(lang, verdict)}.",
    )
    period = bt["period"]
    ctx = f"{period['start'][:10]} → {period['end'][:10]}"
    metrics = [
        Metric("sharpe", _t(lang, "Tỷ lệ Sharpe", "Sharpe ratio"), perf["sharpe"], "number", 2, ctx, True),
        Metric("cagr", "CAGR", perf["cagr"], "pct", 1, _t(lang, "lãi kép hằng năm", "compound annual growth"), True),
        Metric("max_drawdown", _t(lang, "Sụt giảm tối đa", "Maximum drawdown"), perf["max_drawdown"], "pct", 1,
               _t(lang, f"dài nhất {perf['max_drawdown_duration']} phiên", f"longest {perf['max_drawdown_duration']} bars"), True),
        Metric("deflated_sharpe", _t(lang, "Xác suất Sharpe giảm phát", "Deflated Sharpe probability"), dsr, "pct", 0,
               _t(lang, f"tốt nhất trong {n} lần thử; ngưỡng 95%", f"best of {n} trials; bar 95%"), True),
        Metric("pbo", _t(lang, "Xác suất quá khớp (PBO)", "Probability of overfitting (PBO)"), pbo, "pct", 0,
               _t(lang, "ngưỡng 50%", "bar 50%")),
        Metric("psr", _t(lang, "Xác suất Sharpe > 0 (PSR)", "Probabilistic Sharpe (PSR)"), psr, "pct", 0, ""),
        Metric("trades", _t(lang, "Số giao dịch", "Trades"), bt["metrics"]["trading"]["trades"], "int", 0, ""),
        Metric("n_obs", _t(lang, "Số quan sát", "Observations"), n_obs, "int", 0, ""),
    ]  # fmt: skip
    limits = [_data_limit(plan), _costs_limit(lang, bt, plan)]
    if short:
        limits.append(
            _t(
                lang,
                f"Mẫu có {n_obs} quan sát, ngắn hơn độ dài hồ sơ tối thiểu ({min_trl:.0f}).",
                f"The sample has {n_obs} observations, fewer than the minimum track record ({min_trl:.0f}).",
            )  # fmt: skip
        )
    limits.append(
        _t(
            lang,
            "Chỉ các cấu hình nằm trong kế hoạch được đếm; mọi lần thử trước đó ngoài công cụ này không được biết.",
            "Only the configurations in the plan are counted; earlier tries outside this tool are unknown.",
        )  # fmt: skip
    )
    evidence = {
        "trials": {"n": n, "budget": plan.budget},
        "deflated_sharpe": dsr, "pbo": pbo, "psr": psr,
        "lookahead_audit": audit, "lockbox": "not_used",
        "n_obs": n_obs,
    }  # fmt: skip
    cfg = _lab_config(run, plan.steps[primary][1])
    artifacts = [a for a in [_series(run, bt, f"{label}", "equity")] if a]
    return _Outcome(verdict, claim, metrics, evidence, limits, _findings(bt), cfg, artifacts)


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
        "trials": {"n": n, "budget": plan.budget},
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
    n = run.study.n_trials or (tests if tests is not None else 1)
    report = run.tool("study_report", {}) if run.study.n_trials else {}
    return {
        "trials": {"n": n, "budget": run.plan.budget},
        "deflated_sharpe": report.get("deflated_sharpe"),
        "pbo": report.get("pbo"),
        "lookahead_audit": "not_run",
        "lockbox": "not_used",
        "n_obs": n_obs,
    }


def _p_verdict(p: float, min_group: int) -> str:
    if min_group < MIN_EVENTS:
        return "inconclusive"
    return "supported" if p < P_BAR else "not_supported"


def _seasonality(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    if not _need(run, 0):
        return _missing(run)
    res = run.results[0]
    best = res["best"]
    verdict = _p_verdict(res["p_adjusted"], res["min_group"])
    what = meta["what"] if res["named"] else best["bucket"]
    adj = _f(res["p_adjusted"], "number", 3, lang)
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, lợi suất trung bình mỗi phiên của nhóm “{what}” là "
        f"{_f(best['mean'], 'pct', 3, lang)} so với {_f(best['rest_mean'], 'pct', 3, lang)} ở các phiên "
        f"còn lại (p = {adj} sau hiệu chỉnh cho {res['k']} nhóm), nên giả thuyết "
        f"{_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, the mean daily return of “{what}” was "
        f"{_f(best['mean'], 'pct', 3, lang)} against {_f(best['rest_mean'], 'pct', 3, lang)} on all other "
        f"days (p = {adj} after adjusting for {_count(res['k'], 'bucket')}), so the hypothesis is "
        f"{_verdict_word(lang, verdict)}.",
    )
    metrics = [
        Metric("mean_inside", _t(lang, "Lợi suất TB trong nhóm", "Mean return in bucket"), best["mean"], "pct", 3, what, True),
        Metric("mean_rest", _t(lang, "Lợi suất TB phần còn lại", "Mean return elsewhere"), best["rest_mean"], "pct", 3, "", True),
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
            "p-value dùng xấp xỉ chuẩn (t = ρ√n).",
            "p-values use the normal approximation (t = ρ√n).",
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
    claim = _t(
        lang,
        f"Trên {_data_words(plan)} với biên độ ±{_f(res['band'], 'pct', 0, lang)}, có {res['n_events']} lần kịch {side}; "
        f"lợi suất {res['horizon']} phiên sau đó trung bình {_f(res['mean_after'], 'pct', 2, lang)} so với "
        f"{_f(res['mean_other'], 'pct', 2, lang)} ở các phiên khác (p một phía = {_f(res['p_one_sided'], 'number', 3, lang)}), "
        f"nên giả thuyết {_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)} with a ±{_f(res['band'], 'pct', 0, lang)} band, there were {res['n_events']} {side} closes; "
        f"the next {res['horizon']}-day return averaged {_f(res['mean_after'], 'pct', 2, lang)} against "
        f"{_f(res['mean_other'], 'pct', 2, lang)} on other days (one-sided p = {_f(res['p_one_sided'], 'number', 3, lang)}), "
        f"so the hypothesis is {_verdict_word(lang, verdict)}.",
    )
    metrics = [
        Metric("n_events", _t(lang, "Số lần kịch biên độ", "Limit hits"), res["n_events"], "int", 0, side, True),
        Metric("mean_after", _t(lang, "TB sau sự kiện", "Mean after event"), res["mean_after"], "pct", 2, f"{res['horizon']}d", True),
        Metric("mean_other", _t(lang, "TB các phiên khác", "Mean other days"), res["mean_other"], "pct", 2, "", True),
        Metric("p_value", _t(lang, "p-value một phía", "One-sided p-value"), res["p_one_sided"], "number", 3,
               _t(lang, "ngưỡng 0,05", "bar 0.05"), True),
        Metric("band", _t(lang, "Biên độ giá", "Price band"), res["band"], "pct", 0, meta["market"]),
    ]  # fmt: skip
    limits = [
        _data_limit(plan),
        _t(
            lang,
            "Dữ liệu mô phỏng không bị chặn bởi biên độ: kịch biên độ là mức thay đổi đóng cửa đạt ≥98% biên độ.",
            "Synthetic prices are not clamped by the band: a hit is a close-to-close move of at least 98% of the band.",
        ),
        _t(
            lang,
            "Sự kiện của nhiều mã trong cùng một ngày được gộp, nên không độc lập.",
            "Events of several symbols on the same day are pooled, so they are not independent.",
        ),
    ]
    return _Outcome(verdict, claim, metrics, _stat_evidence(run, res["n_events"]), limits)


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
    ic, ir, dsr = board["ic_mean"][0], board["ic_ir"][0], board["dsr"][0]
    best_expr = board["expr"][0]
    positive = ic is not None and ic > 0
    if dsr is None:
        verdict = "inconclusive"
    elif positive and dsr >= DSR_BAR:
        verdict = "supported"
    else:
        verdict = "not_supported"
    if dsr is None:
        why = ""
    elif not positive:
        why = _t(lang, ", và IC không dương", ", and the IC is not positive")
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
        f"Trên {_data_words(plan)}, yếu tố “{meta['label']}” có IC hạng trung bình {_f(ic, 'number', 3, lang)} "
        f"(IC/độ lệch {_f(ir, 'number', 2, lang)}); sau khi đếm {n} ứng viên, xác suất giảm phát là "
        f"{_f(dsr, 'pct', 0, lang)}{why}, nên giả thuyết {_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, the factor “{meta['label']}” had a mean rank IC of {_f(ic, 'number', 3, lang)} "
        f"(IC information ratio {_f(ir, 'number', 2, lang)}); after counting {_count(n, 'candidate')}, its deflated "
        f"probability is {_f(dsr, 'pct', 0, lang)}{why}, so the hypothesis is {_verdict_word(lang, verdict)}.",
    )
    metrics = [
        Metric("ic_mean", _t(lang, "IC hạng trung bình", "Mean rank IC"), ic, "number", 3, meta["label"], True),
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
        _t(lang, f"Biểu thức đã chuẩn hóa: {best_expr}", f"Canonical expression: {best_expr}"),
    ]
    evidence = {
        "trials": {"n": n, "budget": plan.budget},
        "deflated_sharpe": dsr, "pbo": report["pbo"],
        "lookahead_audit": "not_run", "lockbox": "not_used",
        "n_obs": len(run._data().timeline),  # noqa: SLF001
    }  # fmt: skip
    return _Outcome(verdict, claim, metrics, evidence, limits)


def _lookahead(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    if not _need(run, 0):
        return _missing(run)
    audit = run.results[0]["audit"]
    status = audit["status"]
    verdict = {"pass": "supported", "fail": "not_supported"}.get(status, "inconclusive")
    state = _audit_state(run, 0)
    status_word = _t(lang, {"pass": "đạt", "fail": "không đạt"}.get(status, status), status)
    claim = _t(
        lang,
        f"Trên {_data_words(plan)}, kiểm tra nhìn trước của {meta['label']} cắt dữ liệu tại "
        f"{audit['n_sampled']} thời điểm mẫu và cho kết quả “{status_word}” ({audit['biased_entry_signals']} tín hiệu vào "
        f"và {audit['biased_exit_signals']} tín hiệu ra bị lệch), nên giả thuyết {_verdict_word(lang, verdict)}.",
        f"On {_data_words(plan)}, the look-ahead audit of {meta['label']} truncated the data at "
        f"{audit['n_sampled']} sampled times and returned “{status}” ({audit['biased_entry_signals']} entry and "
        f"{audit['biased_exit_signals']} exit signals changed), so the hypothesis is {_verdict_word(lang, verdict)}.",
    )
    metrics = [
        Metric("audit", _t(lang, "Kết quả kiểm tra", "Audit result"), status_word, "text", 0, "", True),
        Metric("n_sampled", _t(lang, "Thời điểm được kiểm", "Sampled times"), audit["n_sampled"], "int", 0, "", True),
        Metric("biased_entry", _t(lang, "Tín hiệu vào bị lệch", "Biased entry signals"), audit["biased_entry_signals"], "int", 0, "", True),
        Metric("biased_exit", _t(lang, "Tín hiệu ra bị lệch", "Biased exit signals"), audit["biased_exit_signals"], "int", 0, "", True),
    ]  # fmt: skip
    limits = [
        _data_limit(plan),
        _t(
            lang,
            "Kiểm tra lấy mẫu một số thời điểm; qua kiểm tra không chứng minh không có nhìn trước ở mọi thời điểm.",
            "The audit samples decision times; passing does not prove there is no look-ahead anywhere.",
        ),
    ]
    evidence = {
        "trials": {"n": 0, "budget": plan.budget}, "deflated_sharpe": None, "pbo": None,
        "lookahead_audit": state, "lockbox": "not_used", "n_obs": audit["n_decision_times"],
    }  # fmt: skip
    return _Outcome(verdict, claim, metrics, evidence, limits)


def _rules(run: _Run) -> _Outcome:
    plan, lang, meta = run.plan, run.plan.lang, run.plan.meta
    if not _need(run, 0):
        return _missing(run)
    m = run.results[0]["markets"][0]
    band = None
    rules = market_registry.get_market(m["id"])
    if rules.band is not None:
        band = float(rules.band.pct)
    band_text = (
        _t(
            lang,
            f"biên độ giá ±{_f(band, 'pct', 0, lang)}",
            f"daily price band ±{_f(band, 'pct', 0, lang)}",
        )
        if band
        else _t(lang, "không có biên độ giá", "no daily price band")
    )
    short_ok = (
        _t(lang, "cho phép bán khống", "short selling allowed")
        if m["allow_short"]
        else _t(lang, "không cho phép bán khống", "no short selling")
    )
    claim = _t(
        lang,
        f"Theo hồ sơ quy định của {m['name']} ({m['id']}): lô giao dịch {m['lot_size']} cổ phiếu, thanh toán T+{m['settlement_days']}, "
        f"{band_text}, {short_ok}.",
        f"According to the rulebook of {m['name']} ({m['id']}): lot size {m['lot_size']}, settlement T+{m['settlement_days']}, "
        f"{band_text}, {short_ok}.",
    )
    metrics = [
        Metric("lot_size", _t(lang, "Lô giao dịch", "Lot size"), int(float(m["lot_size"])), "int", 0, "", True),
        Metric("settlement_days", _t(lang, "Thanh toán", "Settlement"), m["settlement_days"], "text", 0, "", True),
        Metric("band", _t(lang, "Biên độ giá", "Price band"), band, "pct", 0, "", True),
        Metric("allow_short", _t(lang, "Bán khống", "Short selling"), "yes" if m["allow_short"] else "no", "text", 0, "", True),
    ]  # fmt: skip
    metrics[1] = replace(metrics[1], value=f"T+{m['settlement_days']}")
    sources = []
    for note in rules.notes:
        url = _SOURCE_URL.search(note)
        if url:
            sources.append({"title": _source_title(note[: url.start()]), "url": url.group(0)})
    limits = [
        _t(
            lang,
            "Câu trả lời lấy từ hồ sơ quy định tích hợp sẵn và có ngày hiệu lực; kiểm tra lại với sàn trước khi dựa vào.",
            "The answer is read from the built-in, dated rulebook; check it with the venue before relying on it.",
        ),
    ]
    evidence = {"trials": {"n": 0, "budget": plan.budget}, "deflated_sharpe": None, "pbo": None,
                "lookahead_audit": "not_run", "lockbox": "not_used", "n_obs": 0}  # fmt: skip
    del meta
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
    evidence = {"trials": {"n": run.study.n_trials, "budget": plan.budget}, "deflated_sharpe": None, "pbo": None,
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
    half, full, double = res["rows"]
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
        Metric("growth_half", _t(lang, "Tăng trưởng log, nửa Kelly", "Log growth, half Kelly"), half["growth"], "pct", 1, "", True),
        Metric("growth_full", _t(lang, "Tăng trưởng log, Kelly", "Log growth, full Kelly"), full["growth"], "pct", 1, "", True),
        Metric("growth_double", _t(lang, "Tăng trưởng log, gấp đôi", "Log growth, double Kelly"), double["growth"], "pct", 1, "", True),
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
                "lookahead_audit": "not_run", "lockbox": "not_used", "n_obs": res["n_obs"]}  # fmt: skip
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
    card = ResearchCard(
        kind=kind or ("recipe" if plan.recipe else "ask"),
        title=title or _title(plan, _recipe_title(plan)),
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
