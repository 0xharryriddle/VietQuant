"""``research-auto``: several related hypotheses under ONE study and ONE trial budget.

The question fixes an intent family; :func:`propose` lists up to ``max_hypotheses`` variations of
it (neighbouring parameters, sibling strategies, other calendar effects, other factors).  They
run one after another in the same :class:`~vietquant.research.study.Study` and the same
:class:`~vietquant.mcp.tools.ResearchSession`, so every trial of every hypothesis is counted in
every deflated Sharpe.  The run stops when the budget cannot pay for the next hypothesis, or
early (``evidence insufficient``) when, after ``min_trials`` trials, the best deflated Sharpe
probability is still below ``dsr_threshold``.  One card is written per hypothesis plus a
summary card (kind ``study``) whose claim reports the best result with the total trial count and
its deflated Sharpe.  Same question and seed give the same card hashes.
"""

# ruff: noqa: E501  (bilingual summary prose are kept on one line per sentence)

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vietquant.ask.intents import ALIASES, VOLATILITY_ALIAS, detect_lang, parse_question
from vietquant.ask.plan import (
    AskError,
    ResearchPlan,
    _check_market,
    _recipe_for,
    expected_trials,
    finish_plan,
)
from vietquant.ask.run import (
    DSR_BAR,
    PBO_BAR,
    _strategy_inference,
    execute_plan,
    format_claim_number,
)
from vietquant.card import Meter, Metric, ResearchCard
from vietquant.mcp.tools import ResearchSession, fingerprint_config
from vietquant.research.study import Study, serial_correlation
from vietquant.studio.textcheck import compliance_issues

__all__ = ["AutoResult", "propose", "research_auto"]

DEFAULT_BUDGET = 40
DEFAULT_HYPOTHESES = 6
DEFAULT_MIN_TRIALS = 8
DEFAULT_DSR_THRESHOLD = 0.5
_FACTORS = ("momentum", "reversal", "low_vol", "flow", "volume", "ma_gap")
_PORTFOLIO_TREAT = ("risk_parity", "min_var", "hrp", "inv_vol", "vol_target")


@dataclass
class AutoResult:
    """The cards of one ``research-auto`` run and why it stopped."""

    summary: ResearchCard
    cards: list[ResearchCard]
    plans: list[ResearchPlan]
    stopped: str  # completed | budget | insufficient
    out: Path | None = None
    transcript: list[dict[str, Any]] = field(default_factory=list)


Proposal = tuple[str, dict[str, Any]]


def _strategy_variants(intent: str, alias_id: str, params: dict[str, Any]) -> list[Proposal]:
    alias = ALIASES[alias_id]
    base = {**alias.defaults, **{k: v for k, v in params.items() if k in alias.defaults}}
    seen: list[dict[str, Any]] = [base]
    if alias.scale:
        for factor in (0.5, 1.5, 0.75, 1.25, 2.0, 0.6, 1.6):
            alt = dict(base)
            for key in alias.scale:
                alt[key] = max(2, round(base[key] * factor))
            if "fast" in alt and alt["fast"] >= alt["slow"]:
                continue
            if alt not in seen:
                seen.append(alt)
    else:
        for extra in alias.variants:
            alt = {**base, **extra}
            if alt not in seen:
                seen.append(alt)
    extras = {k: v for k, v in params.items() if k not in alias.defaults and k != "alias"}
    out: list[Proposal] = [(intent, {"alias": alias_id, **v, **extras, "solo": True}) for v in seen]
    if intent in ("trend", "momentum", "reversal"):
        for sibling in ALIASES.values():
            if sibling.family == alias.family and sibling.id != alias_id:
                out.append((intent, {"alias": sibling.id, "solo": True}))
    elif intent == "lookahead":
        out = [(intent, {"alias": a.id}) for a in ALIASES.values() if a.family == alias.family]
    elif intent == "cost":
        out = [(intent, {"alias": alias_id, **v, **extras}) for v in seen]
    return out


def propose(intent: str, params: dict[str, Any]) -> list[Proposal]:
    """Related hypotheses of one intent family, the asked one first."""
    if intent in ("trend", "momentum", "reversal", "cost", "lookahead"):
        default = {"trend": "sma", "momentum": "xs_mom", "reversal": "reversal"}.get(intent, "sma")
        return _strategy_variants(intent, params.get("alias") or default, params)
    if intent in ("compare", "portfolio", "volatility"):
        first = params.get("treat") or "risk_parity"
        stated = dict(params.get("treat_params", {}))
        if intent == "volatility":
            first = VOLATILITY_ALIAS[params.get("mode", "target")]
            stated = {k: v for k, v in params.items() if k in ALIASES[first].defaults}
        fees = {k: params[k] for k in ("cost_bps", "sell_tax_bps") if k in params}
        order = [first, *(t for t in _PORTFOLIO_TREAT if t != first), "ew"]
        return [
            ("portfolio", {"alias": t, **(stated if t == first else {}), **fees, "solo": True})
            for t in dict.fromkeys(order)
        ]
    if intent == "seasonality":
        asked = {
            k: params[k] for k in ("effect", "value", "named", "side", "against") if k in params
        }
        menu = [
            {"effect": "day_of_week", "value": None, "named": False},
            {"effect": "month", "value": None, "named": False},
            {"effect": "turn_of_month", "value": None, "named": True},
            {"effect": "half_year", "value": None, "named": True},
            {"effect": "quarter_end", "value": None, "named": True},
        ]
        return [("seasonality", p) for p in [asked, *(m for m in menu if m != asked)]]
    if intent == "factor":
        out: list[Proposal] = []
        ahead = {"horizon": params["horizon"]} if "horizon" in params else {}
        sign = {"negative": True} if params.get("negative") else {}
        if params.get("expressions"):
            out.append(("factor", {"expressions": list(params["expressions"]), **ahead, **sign}))
        asked = list(params.get("presets", []))
        window = {"window": params["window"]} if "window" in params else {}
        for key in asked:
            out.append(("factor", {"presets": [key], **window, **ahead, **sign}))
        out.extend(("factor", {"presets": [f], **ahead}) for f in _FACTORS if f not in asked)
        return out
    if intent == "regime":
        subjects = [
            {"subject": "market", "better": params.get("better", "low")},
            {"subject": "trend", "alias": "sma", "better": params.get("better", "low")},
            {"subject": "momentum", "alias": "xs_mom", "better": params.get("better", "low")},
        ]
        asked = dict(params)
        return [("regime", p) for p in [asked or subjects[0], *(s for s in subjects if s != asked)]]
    if intent == "autocorr":
        asked = {"transform": params.get("transform", "level"), "lag": params.get("lag", 1)}
        menu = [{"transform": t, "lag": 1} for t in ("level", "abs", "square")]
        return [("autocorr", p) for p in [asked, *(m for m in menu if m != asked)]]
    if intent == "price_band":
        asked = {"side": params.get("side", "up"), "horizon": params.get("horizon", 1)}
        if params.get("reversal"):
            asked["reversal"] = True
        menu = [{"side": s, "horizon": h} for s in ("up", "down") for h in (1, 5)]
        return [("price_band", p) for p in [asked, *(m for m in menu if m != asked)]]
    raise AskError(
        f"research-auto needs a question that can be varied into several hypotheses; "
        f"{intent!r} questions have a single answer. Ask it with `vietquant ask` instead."
    )


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "hypothesis"


def _auto_command(
    question: str, *, lang: str, seed: int, budget: int, max_hypotheses: int, min_trials: int,
    dsr_threshold: float, days: int | None, market: str | None, pack: str | None,
    out: Path | None,
) -> str:  # fmt: skip
    parts = ["vietquant", "research-auto", question, "--lang", lang, "--seed", str(seed),
             "--budget", str(budget), "--max-hypotheses", str(max_hypotheses),
             "--min-trials", str(min_trials), "--dsr-threshold", f"{dsr_threshold:g}"]  # fmt: skip
    if days is not None:
        parts += ["--days", str(days)]
    if market is not None:
        parts += ["--market", market]
    if pack is not None:
        parts += ["--pack", pack]
    if out is not None:
        parts += ["--out", str(out)]
    return " ".join(shlex.quote(p) for p in parts)


def research_auto(
    question: str,
    *,
    budget: int = DEFAULT_BUDGET,
    max_hypotheses: int = DEFAULT_HYPOTHESES,
    min_trials: int = DEFAULT_MIN_TRIALS,
    dsr_threshold: float = DEFAULT_DSR_THRESHOLD,
    out: Path | str | None = None,
    lang: str | None = None,
    seed: int | None = None,
    days: int | None = None,
    market: str | None = None,
    pack: str | None = None,
    roots: Sequence[Path | str] = (),
) -> AutoResult:
    """Run related hypotheses of ``question`` in one study; write cards to ``out`` if given."""
    for name, value, low in (("budget", budget, 1), ("max_hypotheses", max_hypotheses, 1),
                             ("min_trials", min_trials, 2)):  # fmt: skip
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise AskError(f"{name}: whole number of at least {low}")
    if budget > 200:
        raise AskError("budget: at most 200 trials")
    if max_hypotheses > 12:
        raise AskError("max_hypotheses: at most 12")
    if not 0 <= dsr_threshold <= 1:
        raise AskError("dsr_threshold: from 0 to 1")
    if not isinstance(question, str) or not question.strip():
        raise AskError("question: required text")
    if market is not None:
        _check_market(market)
    question = " ".join(question.split())
    lang = lang or detect_lang(question)
    recipe = _recipe_for(question)
    unused: tuple[str, ...] = ()
    if recipe is not None:
        intent, params, hints = recipe.intent, dict(recipe.params), dict(recipe.data)
    else:
        parsed = parse_question(question, lang)
        if parsed is None:
            raise AskError("I could not tell what to test; see `vietquant recipes list`.")
        if parsed.intent == "advice":
            raise AskError(
                "refused: VietQuant gives no buy, sell or hold advice and does not forecast prices"
            )
        intent, params, hints = parsed.intent, dict(parsed.params), dict(parsed.data)
        unused = parsed.unused
        if seed is None:
            seed = hints.get("seed")
    hints.pop("seed", None)
    seed = 7 if seed is None else seed
    for key, value in (("days", days), ("market", market), ("pack", pack)):
        if value is not None:
            hints[key] = value
    proposals = propose(intent, params)[:max_hypotheses]
    command = _auto_command(
        question, lang=lang, seed=seed, budget=budget, max_hypotheses=max_hypotheses,
        min_trials=min_trials, dsr_threshold=dsr_threshold, days=days, market=market, pack=pack,
        out=Path(out) if out is not None else None,
    )  # fmt: skip
    out_dir = Path(out) if out is not None else None
    meter = Meter().__enter__()
    import tempfile

    with tempfile.TemporaryDirectory(prefix="vietquant-auto-") as tmp:
        folder = (out_dir / "study") if out_dir is not None else Path(tmp)
        folder.mkdir(parents=True, exist_ok=True)
        name = "auto-" + hashlib.sha256(f"{question}|{seed}|{lang}".encode()).hexdigest()[:10]
        db = folder / f"{name}.db"
        if db.exists():
            raise AskError(
                f"{db} already holds a study; choose an empty --out so trials are not mixed"
            )
        study = Study.open(name, path=db, hypothesis=question)
        session = ResearchSession(study, roots=[Path(r) for r in roots], max_trials=budget)
        results: list[Any] = []
        owners: dict[int, int] = {}
        stopped = "completed"
        seen_steps: set[str] = set()
        report: dict[str, Any] = {}
        for index, (p_intent, p_params) in enumerate(proposals, 1):
            plan = finish_plan(
                question=question, lang=lang, intent=p_intent, params=p_params, hints=dict(hints),
                seed=seed, options={}, max_trials=budget, unused=unused,
            )  # fmt: skip
            key = json.dumps([plan.steps, plan.data.to_dict()], sort_keys=True, default=str)
            if key in seen_steps:
                continue
            seen_steps.add(key)
            need = expected_trials(plan.steps)
            remaining = session.budget_state()["remaining"]
            if remaining is not None and need > remaining:
                stopped = "budget"
                break
            before = {t.seq for t in study.trials(with_returns=False)}
            title = f"{len(results) + 1}/{len(proposals)}: {plan.meta.get('label') or plan.meta.get('what') or plan.intent}"
            result, run = execute_plan(
                plan, study, meter, roots=roots, session=session, command=command, title=title
            )
            for t in study.trials(with_returns=False):
                if t.seq not in before:
                    owners[t.seq] = len(results)
            results.append(result)
            report = run.tool("study_report", {})
            dsr = report.get("deflated_sharpe")
            if (
                study.n_trials >= min_trials
                and dsr is not None
                and dsr < dsr_threshold
                and index < len(proposals)
            ):
                stopped = "insufficient"
                break
        if not results:
            raise AskError(f"the trial budget {budget} cannot pay for the first hypothesis")
        summary = _summary_card(
            question, lang, seed, plan_first=results[0].plan, results=results, owners=owners,
            report=report, study=study, stopped=stopped, budget=budget, min_trials=min_trials,
            dsr_threshold=dsr_threshold, planned=len(proposals), command=command, meter=meter,
        )  # fmt: skip
    meter.stop()
    cards = [r.card for r in results]
    if out_dir is not None:
        _write(out_dir, cards, summary)
    return AutoResult(
        summary=summary, cards=cards, plans=[r.plan for r in results], stopped=stopped,
        out=out_dir, transcript=[e for r in results for e in r.transcript],
    )  # fmt: skip


def _summary_card(
    question: str, lang: str, seed: int, *, plan_first: ResearchPlan, results: list[Any],
    owners: dict[int, int], report: dict[str, Any], study: Study, stopped: str, budget: int,
    min_trials: int, dsr_threshold: float, planned: int, command: str, meter: Meter,
) -> ResearchCard:  # fmt: skip
    def t(vi: str, en: str) -> str:
        return vi if lang == "vi" else en

    n = report.get("n_trials", study.n_trials)
    dsr, pbo = report.get("deflated_sharpe"), report.get("pbo")
    best = report.get("best") or {}
    best_owner = results[owners.get(best.get("seq", -1), 0)]
    best_card = best_owner.card
    audit = best_card.evidence.get("lookahead_audit", "not_run") if best else "not_run"
    sharpe = best.get("annualized_sharpe")
    if best and best_owner.plan.meta["test"] == "strategy":
        # Its original card saw only the prefix of the search up to that hypothesis.
        steps = [step["output"] for step in best_owner.outputs if step["tool"] == "backtest"]
        recorded = {trial.seq: trial for trial in study.trials()}
        rhos = [
            serial_correlation(recorded[out["evidence"]["trial_seq"]].statistical_returns)["rho"]
            for out in steps
        ]
        verdict, dsr, _, _ = _strategy_inference(
            [out["metrics"] for out in steps], report, audit, rhos
        )
    elif dsr is None or report.get("eligibility") == "blocked" or audit == "inconclusive":
        verdict = "inconclusive"
    elif audit != "fail" and dsr >= DSR_BAR and pbo is not None and pbo <= PBO_BAR:
        verdict = "supported"
    elif audit != "fail" and dsr >= DSR_BAR and pbo is None:
        verdict = "inconclusive"  # a PBO that could not be computed never counts as a pass
    else:
        verdict = "not_supported"
    if stopped == "insufficient":
        verdict = "inconclusive"
    words = {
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
    }[lang]
    f = format_claim_number
    if dsr is None:
        dsr_text = t(
            "chưa tính được xác suất Sharpe giảm phát",
            "the deflated Sharpe probability could not be computed",
        )
    else:
        dsr_text = t(f"xác suất Sharpe giảm phát là {f(dsr, 'pct', 0, lang)}",
                     f"the deflated Sharpe probability is {f(dsr, 'pct', 0, lang)}")  # fmt: skip
    stop_text = {
        "completed": "",
        "budget": t(" Dừng vì hết ngân sách thử.", " Stopped because the trial budget was spent."),
        "insufficient": t(
            " Dừng sớm: bằng chứng chưa đủ.", " Stopped early: evidence insufficient."
        ),
    }[stopped]
    label = best_card.title.split(": ", 1)[-1]
    if "seasonality" in best_card.tags and best.get("label"):
        label = str(best["label"]).split(":", 1)[-1]
    if not best:
        best_text = t("không xác định được trên cùng cơ sở", "not comparable on a common basis")
    elif sharpe is None:
        best_text = best_card.title
    else:
        best_text = t(f"{label} với Sharpe hằng năm {f(sharpe, 'number', 2, lang)}",
                      f"{label} with an annualised Sharpe of {f(sharpe, 'number', 2, lang)}")  # fmt: skip
    claim = t(
        f"Qua {len(results)} giả thuyết liên quan ({n} lần thử được đếm), kết quả tốt nhất là {best_text}; "
        f"{dsr_text}, nên giả thuyết {words[verdict]}.{stop_text}",
        f"Across {len(results)} related hypotheses ({n} trials counted), the best result was {best_text}; "
        f"{dsr_text}, so the hypothesis is {words[verdict]}.{stop_text}",
    )
    if compliance_issues(claim, lang):
        raise AskError("generated summary failed the compliance check")
    rule = t(
        f"Chỉ ủng hộ khi xác suất Sharpe giảm phát của giả thuyết được chọn đạt 0,95, PBO tính được và không vượt 0,5, "
        f"và kiểm tra nhìn trước bắt buộc đã đạt. Dừng sớm (chưa đủ bằng chứng) nếu sau {min_trials} lần thử "
        f"xác suất tốt nhất vẫn dưới {dsr_threshold:g}.",
        f"Support requires a deflated Sharpe probability of at least 0.95 for the selected hypothesis, a computed PBO of at most 0.5, "
        f"and any required look-ahead audit to pass. Stop early (evidence insufficient) if after {min_trials} trials the best "
        f"probability is still below {dsr_threshold:g}.",
    )
    metrics = [
        Metric("best_sharpe", t("Sharpe hằng năm tốt nhất", "Best annualised Sharpe"), sharpe, "number", 2, label, True),
        Metric("deflated_sharpe", t("Xác suất Sharpe giảm phát", "Deflated Sharpe probability"), dsr, "pct", 0,
               t(f"tốt nhất trong {n} lần thử; ngưỡng 95%", f"best of {n} trials; bar 95%"), True),
        Metric("trials", t("Số lần thử được đếm", "Trials counted"), n, "int", 0, t(f"ngân sách {budget}", f"budget {budget}"), True),
        Metric("hypotheses", t("Số giả thuyết đã chạy", "Hypotheses run"), len(results), "int", 0,
               t(f"đề xuất {planned}", f"{planned} proposed"), True),
        Metric("pbo", t("Xác suất quá khớp (PBO)", "Probability of overfitting (PBO)"), pbo, "pct", 0, t("ngưỡng 50%", "bar 50%")),
    ]  # fmt: skip
    limits = [
        t(
            "Nhiều giả thuyết được thử trong cùng một nghiên cứu: mọi lần thử đều được đếm, và con số tốt nhất vẫn là cận trên.",
            "Many hypotheses were tried in one study: every trial is counted, and the best figure is still an upper bound.",
        ),
        *best_card.limits[:2],
    ]
    if audit != "not_run":
        limits.append(
            t(
                "Kiểm tra nhìn trước chỉ áp dụng cho các quyết định đã kiểm của giả thuyết được chọn.",
                "The audit covers only the checked decisions of the selected hypothesis.",
            )
        )
    if best_owner.plan.intent == "cost":
        limits.append(
            t(
                "Sharpe cao nhất chọn cặp mức phí. Cả hai phải đạt; xác suất hiển thị là mức thấp hơn.",
                "The highest Sharpe selects the fee pair. Both must pass; the lower probability is shown.",
            )
        )
    if stopped != "completed":
        limits.append(t(f"Chạy dừng sau {len(results)} trong {planned} giả thuyết đề xuất.",
                        f"The run stopped after {len(results)} of {planned} proposed hypotheses."))  # fmt: skip
    evidence = {
        "trials": {"n": n, "budget": budget}, "deflated_sharpe": dsr, "pbo": pbo,
        "lookahead_audit": audit, "lockbox": "not_used",
        "n_obs": best.get("n_obs") or best_card.evidence.get("n_obs", 0),
        "findings": best_card.evidence.get("findings", []),
        "rejection_rule": rule,
        "stopped": stopped,
        "eligibility": report.get("eligibility", "limited"),
        "eligibility_reasons": report.get("eligibility_reasons", []),
        "hypotheses": [
            {"id": r.card.id, "title": r.card.title, "verdict": r.card.verdict} for r in results
        ],
    }  # fmt: skip
    if best:
        for key in ("lookahead_scope", "lookahead_checked", "lookahead_candidates"):
            if key in best_card.evidence:
                evidence[key] = best_card.evidence[key]
    first = results[0].card.provenance
    prov = {k: first[k] for k in ("data", "dataset") if k in first}
    prov.update(
        seed=seed,
        config_hash=fingerprint_config({"question": question, "seed": seed, "budget": budget,
                                        "hypotheses": [r.plan.to_dict() for r in results]}),
        code_version=first.get("code_version", ""), command=command,
    )  # fmt: skip
    heading = t(f"Tổng hợp: {question}", f"Summary: {question}")
    if plan_first.data.kind == "synthetic":
        heading = t("[Dữ liệu mô phỏng] ", "[Synthetic data] ") + heading
    card = ResearchCard(
        kind="study",
        title=heading[:200],
        question=question,
        claim=claim,
        verdict=verdict,
        lang=lang,
        hypothesis=best_owner.plan.hypothesis if best else "",
        metrics=tuple(metrics),
        evidence=evidence,
        limits=tuple(limits),
        provenance=prov,
        cost=meter.cost(trials=study.n_trials),
        tags=("research-auto", plan_first.intent),
    )
    return card.sealed()


def _write(out: Path, cards: list[ResearchCard], summary: ResearchCard) -> None:
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for i, card in enumerate(cards, 1):
        stem = f"h{i:02d}-{_slug(card.title.split(': ', 1)[-1])}"
        for ext in ("json", "md", "html"):
            card.write(out / f"{stem}.{ext}")
        index.append(
            {"id": card.id, "file": f"{stem}.json", "verdict": card.verdict, "title": card.title}
        )
    for ext in ("json", "md", "html"):
        summary.write(out / f"summary.{ext}")
    (out / "index.json").write_text(
        json.dumps({"summary": "summary.json", "id": summary.id, "hypotheses": index},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )  # fmt: skip
