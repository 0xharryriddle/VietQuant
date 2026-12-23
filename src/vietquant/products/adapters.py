"""Turn a Research Card into publishable products.

* :func:`thread_from_card` and :func:`article_from_card` build Studio text.  A
  :class:`~vietquant.studio.facts.FactSheet` is made from the card (every metric and evidence
  figure is a typed fact, every free text of the card is a text fact), so the Studio gates apply:
  length (X), number provenance and compliance (``textcheck.finalize_thread``,
  ``check_numbers``, ``compliance_issues``).
* :func:`video_brief_from_card` builds a :mod:`vietquant.video` brief from stored series.
* :func:`runtime_config_from_card` builds a ``vietquant live run`` config (simulation or paper,
  never live orders) from a backtest card's strategy and parameters.
* :func:`make_product` dispatches by name through the ``products`` registry (slot ``products``),
  so a plugged-in adapter is made the same way; the pitch lives in :mod:`vietquant.products.pitch`.

Honest limits: the number gate proves a figure equals a figure of the card, not that the sentence
around it is true, and because the card's own sentences (claim, contexts, limits) are facts too,
a number written inside them is allowed as the card wrote it.  The compliance lint is a phrase
list, not a legal opinion.  The product language is the card language.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from vietquant.card.model import Metric, ResearchCard
from vietquant.card.render import format_metric
from vietquant.plugins import PluginError, Registry
from vietquant.studio.facts import FactSheet
from vietquant.studio.textcheck import (
    DISCLAIMER,
    X_LIMIT,
    ContentError,
    check_numbers,
    compliance_issues,
    finalize_thread,
    x_length,
)
from vietquant.studio.writer import METHOD_MARKER, article_markdown

__all__ = [
    "PRODUCTS",
    "ProductError",
    "article_from_card",
    "fact_sheet_from_card",
    "make_product",
    "product_adapter",
    "product_formats",
    "product_kinds",
    "products",
    "runtime_config_from_card",
    "thread_from_card",
    "video_brief_from_card",
]

PRODUCTS = ("thread", "article", "video-brief", "paper", "pitch")
_Adapter = Callable[..., str]
_POST_LIMIT = X_LIMIT - 20  # room for the "(i/n)" counter
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND = {"pct": "pct", "pp": "pp", "int": "int", "vnd": "vnd", "text": "text"}

WORDS: dict[str, dict[str, str]] = {
    "en": {
        "verdict": "Verdict",
        "supported": "Supported",
        "not_supported": "Not supported",
        "inconclusive": "Inconclusive",
        "descriptive": "Descriptive",
        "refused": "Refused",
        "figures": "Figures",
        "evidence": "Evidence",
        "limits": "Limits",
        "result": "Result",
        "tested": "Question and hypothesis",
        "question": "Question",
        "hypothesis": "Hypothesis",
        "reproduce": "Reproduce",
        "trials": "Trials counted",
        "of": "of",
        "dsr": "Deflated Sharpe probability",
        "pbo": "Probability of backtest overfitting",
        "psr": "Probabilistic Sharpe ratio",
        "audit": "Look-ahead audit",
        "lockbox": "Lockbox",
        "n_obs": "Observations",
        "reproducible": "Reproduced on rerun",
        "diagnostics": "Diagnostics flagged",
        "yes": "yes",
        "no": "no",
        "pass": "pass",
        "fail": "fail",
        "not_run": "not run",
        "sealed": "sealed",
        "opened": "opened",
        "not_used": "not used",
        "not_recorded": "not recorded",
        "high": "high",
        "medium": "medium",
        "low": "low",
        "card": "Card",
        "data_to": "Data to",
        "rerun": "Rerun",
        "label": "Figure",
        "value": "Value",
        "context": "Context",
        "method_card": "Research Card",
        "method_seed": "Seed",
        "method_config": "Config hash",
        "method_data": "Data",
    },
    "vi": {
        "verdict": "Kết luận",
        "supported": "Được ủng hộ",
        "not_supported": "Không được ủng hộ",
        "inconclusive": "Chưa đủ bằng chứng",
        "descriptive": "Mô tả",
        "refused": "Từ chối",
        "figures": "Số liệu",
        "evidence": "Bằng chứng",
        "limits": "Giới hạn",
        "result": "Kết quả",
        "tested": "Câu hỏi và giả thuyết",
        "question": "Câu hỏi",
        "hypothesis": "Giả thuyết",
        "reproduce": "Tái lập",
        "trials": "Số lần thử được đếm",
        "of": "trên",
        "dsr": "Xác suất Sharpe giảm phát",
        "pbo": "Xác suất backtest quá khớp",
        "psr": "Tỷ số Sharpe xác suất",
        "audit": "Kiểm tra nhìn trước",
        "lockbox": "Lockbox",
        "n_obs": "Số quan sát",
        "reproducible": "Khớp khi chạy lại",
        "diagnostics": "Chẩn đoán cảnh báo",
        "yes": "có",
        "no": "không",
        "pass": "đạt",
        "fail": "không đạt",
        "not_run": "chưa chạy",
        "sealed": "đã niêm phong",
        "opened": "đã mở",
        "not_used": "không dùng",
        "not_recorded": "chưa ghi nhận",
        "high": "cao",
        "medium": "trung bình",
        "low": "thấp",
        "card": "Thẻ",
        "data_to": "Dữ liệu đến",
        "rerun": "Chạy lại",
        "label": "Số liệu",
        "value": "Giá trị",
        "context": "Bối cảnh",
        "method_card": "Thẻ nghiên cứu",
        "method_seed": "Seed",
        "method_config": "Mã cấu hình",
        "method_data": "Dữ liệu",
    },
}


class ProductError(ValueError):
    """A product cannot be made from the card; ``issues`` lists every problem found."""

    def __init__(self, message: str | list[str]) -> None:
        self.issues = [message] if isinstance(message, str) else list(message)
        super().__init__("; ".join(self.issues))


def _lang(card: ResearchCard, lang: str | None) -> str:
    if lang is not None and lang != card.lang:
        raise ProductError(
            f"lang: the card is written in {card.lang!r}; products keep the card language "
            f"(asked for {lang!r})"
        )
    return card.lang


def resolve_as_of(card: ResearchCard, as_of: date | str | None) -> date:
    """Explicit ``as_of``, else the latest ISO date in ``provenance.data.period`` / ``as_of``."""
    if as_of is not None:
        try:
            return as_of if isinstance(as_of, date) else date.fromisoformat(str(as_of))
        except ValueError:
            raise ProductError(f"as_of: {as_of!r} is not an ISO date such as 2026-12-03") from None
    prov = card.provenance
    data = prov.get("data")
    candidates = [prov.get("as_of"), prov.get("period")]
    if isinstance(data, dict):
        candidates += [data.get("as_of"), data.get("period")]
    found: list[date] = []
    for item in candidates:
        for text in _ISO.findall(json.dumps(item, default=str)) if item else []:
            try:
                found.append(date.fromisoformat(text))
            except ValueError:
                continue
    if not found:
        raise ProductError(
            "as_of: the card has no data period in its provenance; pass as_of (--as-of YYYY-MM-DD)"
        )
    return max(found)


# ---------------------------------------------------------------------- fact sheet


def fact_sheet_from_card(card: ResearchCard, *, as_of: date | str | None = None) -> FactSheet:
    """Fact sheet whose facts are the card's metrics, evidence figures and texts."""
    day = resolve_as_of(card, as_of)
    sheet = FactSheet(
        kind=f"card.{card.kind}",
        as_of=day,
        title_vi=card.title,
        title_en=card.title,
        provenance={
            "data_sha256": _data_fingerprint(card),
            "code_version": str(card.provenance.get("code_version") or "unknown"),
        },
    )
    try:
        for m in card.metrics:
            kind = _KIND.get(m.unit, "number")
            value = m.value
            if isinstance(value, str):
                kind = "text"
            sheet.add(
                f"m.{m.key}", value, kind, label_en=m.label, label_vi=m.label, decimals=m.decimals
            )
            if m.context:
                sheet.add(f"ctx.{m.key}", m.context, "text")
            sheet.add(f"label.{m.key}", m.label, "text")
        ev = card.evidence
        trials = ev.get("trials")
        if isinstance(trials, dict):
            if isinstance(trials.get("n"), int):
                sheet.add("ev.trials_n", trials["n"], "int")
            if isinstance(trials.get("budget"), int):
                sheet.add("ev.trials_budget", trials["budget"], "int")
        elif isinstance(trials, int) and not isinstance(trials, bool):
            sheet.add("ev.trials_n", trials, "int")
        for key in ("deflated_sharpe", "pbo", "psr"):
            if isinstance(ev.get(key), int | float) and not isinstance(ev.get(key), bool):
                sheet.add(f"ev.{key}", ev[key], "number", decimals=3)
        if isinstance(ev.get("n_obs"), int) and not isinstance(ev.get("n_obs"), bool):
            sheet.add("ev.n_obs", ev["n_obs"], "int")
        findings = _findings(card)
        sheet.add("ev.findings_n", len(findings), "int")
        for i, f in enumerate(findings):
            sheet.add(f"finding.{i}", f[1], "text")
        texts = {"claim": card.claim, "question": card.question, "title": card.title}
        if card.hypothesis:
            texts["hypothesis"] = card.hypothesis
        for i, limit in enumerate(card.limits):
            texts[f"limit.{i}"] = limit
        for i, src in enumerate(card.sources):
            texts[f"source.{i}"] = str(src.get("name", src.get("id", "")))
        for key, text in texts.items():
            sheet.add(f"t.{key}", text, "text")
        sheet.add("as_of", day, "date")
    except ValueError as exc:
        raise ProductError(f"card cannot become a fact sheet: {exc}") from None
    sheet.notes = _method_notes(card)
    return sheet


def _data_fingerprint(card: ResearchCard) -> str:
    data = card.provenance.get("data")
    if isinstance(data, dict):
        return str(data.get("fingerprint") or "")
    return ""


def _method_notes(card: ResearchCard) -> list[str]:
    w = WORDS[card.lang]
    p = card.provenance
    notes = [f"{w['method_card']}: {card.id} · {card.result_sha256[:12]}"]
    if p.get("seed") is not None:
        notes.append(f"{w['method_seed']}: {p['seed']}")
    if p.get("config_hash"):
        notes.append(f"{w['method_config']}: {str(p['config_hash'])[:12]}")
    data = p.get("data")
    if isinstance(data, dict):
        label = ", ".join(f"{k} {v}" for k, v in data.items() if k != "fingerprint" and v)
        if label:
            notes.append(f"{w['method_data']}: {label}")
    return notes


def _findings(card: ResearchCard) -> list[tuple[str, str]]:
    """(severity, text) per diagnostic finding."""
    out = []
    for item in card.evidence.get("findings", []) or []:
        if isinstance(item, dict):
            title = str(item.get("title") or item.get("id", ""))
            fix = str(item.get("fix", ""))
            out.append((str(item.get("severity", "")), title + (f" — {fix}" if fix else "")))
        else:
            out.append(("", str(item)))
    return out


def evidence_items(card: ResearchCard, sheet: FactSheet) -> list[tuple[str, str]]:
    """(label, text) rows of the evidence block; figures come from ``sheet`` formatting."""
    lang, w, ev = card.lang, WORDS[card.lang], card.evidence
    rows: list[tuple[str, str]] = []
    if "ev.trials_n" in sheet.facts:
        text = sheet.fmt("ev.trials_n", lang)
        if "ev.trials_budget" in sheet.facts:
            text += f" {w['of']} {sheet.fmt('ev.trials_budget', lang)}"
        rows.append((w["trials"], text))
    else:
        rows.append((w["trials"], w["not_recorded"]))
    for key, label in (("deflated_sharpe", "dsr"), ("pbo", "pbo"), ("psr", "psr")):
        if f"ev.{key}" in sheet.facts:
            rows.append((w[label], sheet.fmt(f"ev.{key}", lang)))
        elif key in ev and key != "psr":
            rows.append((w[label], w["not_recorded"]))
    for key, label in (("lookahead_audit", "audit"), ("lockbox", "lockbox")):
        if key in ev:
            rows.append((w[label], w.get(str(ev[key]), str(ev[key]))))
    if "ev.n_obs" in sheet.facts:
        rows.append((w["n_obs"], sheet.fmt("ev.n_obs", lang)))
    if isinstance(ev.get("reproducible"), bool):
        rows.append((w["reproducible"], w["yes"] if ev["reproducible"] else w["no"]))
    return rows


def finding_lines(card: ResearchCard) -> list[str]:
    w = WORDS[card.lang]
    return [f"[{w.get(sev, sev)}] {text}" if sev else text for sev, text in _findings(card)]


def display_metrics(card: ResearchCard) -> list[Metric]:
    return list(card.headline) or list(card.metrics[:4])


def gate_text(text: str, card: ResearchCard, sheet: FactSheet, *, numbers: bool = True) -> None:
    """Raise :class:`ProductError` listing number-provenance and compliance problems of ``text``."""
    issues = compliance_issues(text, card.lang)
    if numbers:
        issues = check_numbers(text, sheet.allowed_numbers(card.lang)) + issues
    if issues:
        raise ProductError(issues)


# ---------------------------------------------------------------------- thread


def _pack(blocks: list[list[str]]) -> list[str]:
    posts: list[str] = []
    for lines in blocks:
        cur = ""
        for line in lines:
            candidate = f"{cur}\n{line}" if cur else line
            if x_length(candidate) <= _POST_LIMIT:
                cur = candidate
                continue
            if cur:
                posts.append(cur)
                cur = ""
            if x_length(line) <= _POST_LIMIT:
                cur = line
                continue
            for word in line.split():
                trial = f"{cur} {word}" if cur else word
                if x_length(trial) <= _POST_LIMIT:
                    cur = trial
                else:
                    posts.append(cur)
                    cur = word
        if cur:
            posts.append(cur)
    return posts


def thread_from_card(
    card: ResearchCard, *, as_of: date | str | None = None, lang: str | None = None
) -> list[str]:
    """X thread: claim and verdict, headline figures, evidence, limits, card reference.

    Finalized with :func:`finalize_thread` (disclaimer, counters, length, numbers, compliance);
    :class:`ProductError` lists every problem.
    """
    lang = _lang(card, lang)
    w = WORDS[lang]
    sheet = fact_sheet_from_card(card, as_of=as_of)
    head = [card.claim, f"{w['verdict']}: {w[card.verdict]}."]
    figures = []
    for m in display_metrics(card):
        ctx = f" ({m.context})" if m.context else ""
        figures.append(f"• {m.label}: {format_metric(m, lang)}{ctx}")
    evidence = [f"• {label}: {value}" for label, value in evidence_items(card, sheet)]
    if sheet.value("ev.findings_n"):
        evidence.append(f"• {w['diagnostics']}: {sheet.fmt('ev.findings_n', lang)}")
    limits = [f"{w['limits']}:"] + [f"• {x}" for x in card.limits[:3]] if card.limits else []
    tail = f"{w['card']} `{card.id}` · {w['data_to']} {sheet.fmt('as_of', lang)}"
    command = str(card.provenance.get("command") or "")
    if command and x_length(f"{tail}\n{w['rerun']}: `{command}`") <= _POST_LIMIT:
        tail += f"\n{w['rerun']}: `{command}`"
    posts = _pack([head, figures, evidence, limits, [tail]])
    try:
        return finalize_thread(posts, lang, sheet)
    except ContentError as exc:
        raise ProductError(exc.issues) from None


# ---------------------------------------------------------------------- article


def article_from_card(
    card: ResearchCard, *, as_of: date | str | None = None, lang: str | None = None
) -> str:
    """Markdown article with the card's claim, figures, evidence, limits and a method block."""
    lang = _lang(card, lang)
    w = WORDS[lang]
    sheet = fact_sheet_from_card(card, as_of=as_of)
    sections: list[tuple[str, str]] = [
        (w["result"], f"**{card.claim}**\n\n{w['verdict']}: {w[card.verdict]}."),
        (w["tested"], _qa(card, w)),
    ]
    if card.metrics:
        rows = [f"| {w['label']} | {w['value']} | {w['context']} |", "|---|---:|---|"]
        for m in card.metrics:
            rows.append(f"| {m.label} | {format_metric(m, lang)} | {m.context} |")
        sections.append((w["figures"], "\n".join(rows)))
    ev = [f"- {label}: {value}" for label, value in evidence_items(card, sheet)]
    ev += [f"- {line}" for line in finding_lines(card)]
    sections.append((w["evidence"], "\n".join(ev)))
    if card.limits:
        sections.append((w["limits"], "\n".join(f"- {x}" for x in card.limits)))
    repro = [f"- {w['card']}: `{card.id}`"]
    if card.provenance.get("command"):
        repro.append(f"- {w['rerun']}: `{card.provenance['command']}`")
    sections.append((w["reproduce"], "\n".join(repro)))
    text = article_markdown(sheet, lang, sections)
    body = text.split(METHOD_MARKER)[0]
    gate_text(body, card, sheet)
    gate_text(text, card, sheet, numbers=False)
    if DISCLAIMER[lang] not in text:  # pragma: no cover - article_markdown always adds it
        raise ProductError("article lost its disclaimer")
    return text


def _qa(card: ResearchCard, w: dict[str, str]) -> str:
    lines = [f"**{w['question']}**: {card.question}"]
    if card.hypothesis:
        lines += ["", f"**{w['hypothesis']}**: {card.hypothesis}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------- video brief


def _is_synthetic(card: ResearchCard) -> bool:
    data = card.provenance.get("data")
    text = json.dumps(data, default=str).casefold() if data else ""
    return "synth" in text or "synth" in " ".join(card.tags).casefold()


def _series_from_file(item: dict[str, Any], base_dir: Path | None) -> list[list[Any]]:
    name = str(item["path"])
    path = Path(name)
    if not path.is_absolute():
        if base_dir is None:
            raise ProductError(
                f"artifact {item.get('id')!r}: path {name!r} is relative; pass base_dir"
            )
        path = base_dir / path
    try:
        raw = path.read_bytes()
    except OSError:
        raise ProductError(f"artifact {item.get('id')!r}: cannot read {path}") from None
    if item.get("sha256") and hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ProductError(f"artifact {item.get('id')!r}: {path} differs from the card's sha256")
    try:
        text = raw.decode("utf-8")
        if path.suffix.lower() == ".json":
            points = json.loads(text)
            if isinstance(points, dict):
                points = points.get("points")
            return [list(p) for p in points]
        rows = list(csv.DictReader(io.StringIO(text, newline=None)))
        return [[r["date"], float(r["value"])] for r in rows]
    except (ValueError, KeyError, TypeError) as exc:
        raise ProductError(
            f"artifact {item.get('id')!r}: {path} must hold [date, value] pairs "
            f"(JSON list or CSV with date,value columns): {exc}"
        ) from None


def video_brief_from_card(
    card: ResearchCard,
    *,
    base_dir: Path | str | None = None,
    template: str = "explainer",
    platform: str = "generic",
    theme: str = "dark",
    target_seconds: float | None = None,
) -> dict[str, Any]:
    """Video brief (``vietquant.video.brief`` JSON) from the series stored with the card.

    Series come from artifacts ``{"kind": "series", "id", "name", "unit", "role", "source",
    "points" | "path"}`` or one artifact ``{"kind": "brief", "data": {...}}``.  A card without
    either raises :class:`ProductError` saying what is missing.
    """
    from vietquant.video.brief import parse_brief
    from vietquant.video.storyboard import VideoError

    base = Path(base_dir) if base_dir is not None else None
    arts = [dict(a) for a in card.artifacts if isinstance(a, dict)]
    embedded = [a for a in arts if a.get("kind") == "brief" and isinstance(a.get("data"), dict)]
    series_items = [a for a in arts if a.get("kind") == "series"]
    if embedded:
        raw = dict(embedded[0]["data"])
    elif series_items:
        raw = _brief_from_series(card, series_items, base)
    else:
        raise ProductError(
            "video brief: the card stores no series. Add artifacts of kind 'series' (id, name, "
            "role 'subject' for one of them, points [[YYYY-MM-DD, value], ...] or a CSV/JSON "
            "path) or one artifact of kind 'brief', or rerun the card's command with an option "
            "that stores the equity curve"
        )
    raw.setdefault("template", template)
    raw.setdefault("platform", platform)
    raw.setdefault("theme", theme)
    if target_seconds is not None:
        raw["target_seconds"] = target_seconds
    try:
        brief = parse_brief(raw)
    except VideoError as exc:
        raise ProductError(f"video brief: {exc}") from None
    out = brief.to_dict()
    text = json.dumps(out, ensure_ascii=False)
    issues = compliance_issues(text, card.lang)
    if issues:
        raise ProductError(issues)
    return out


def _brief_from_series(
    card: ResearchCard, items: list[dict[str, Any]], base: Path | None
) -> dict[str, Any]:
    w = WORDS[card.lang]
    sources = [
        {k: v for k, v in dict(s).items() if k in ("id", "name", "url", "published", "accessed")}
        for s in card.sources
        if isinstance(s, dict)
    ]
    card_source = "vietquant-card"
    name = f"{w['method_card']} {card.id}"
    if _is_synthetic(card):
        name = f"Synthetic data, {name}"
    if all(s.get("id") != card_source for s in sources):
        sources.append({"id": card_source, "name": name})
    series = []
    for i, item in enumerate(items):
        if "id" not in item:
            raise ProductError(f"video brief: series artifact #{i} has no 'id'")
        if "points" in item:
            points = item["points"]
        elif "path" in item:
            points = _series_from_file(item, base)
        else:
            raise ProductError(f"video brief: series {item['id']!r} has neither points nor path")
        series.append(
            {
                "id": item["id"],
                "name": item.get("name", item["id"]),
                "unit": item.get("unit", ""),
                "role": item.get("role", "peer"),
                "source": item.get("source", card_source),
                "points": points,
            }
        )
    notes = [card.claim[:500], f"{w['verdict']}: {w[card.verdict]}"]
    notes += [x[:500] for x in card.limits[:3]]
    return {
        "title": card.title,
        "lang": card.lang,
        "series": series,
        "news": [],
        "sources": sources,
        "notes": notes,
    }


# ---------------------------------------------------------------------- runtime config


def runtime_config_from_card(
    card: ResearchCard,
    *,
    provider: str | None = None,
    symbols: list[str] | None = None,
    instruments: list[str] | None = None,
    duration_s: int | None = None,
) -> dict[str, Any]:
    """Node config for ``vietquant live run`` from a backtest card's strategy and parameters.

    The card's ``provenance.config`` is the lab config (``data``, ``strategy``, ``account``,
    ``costs``).  Without ``provider`` the config replays the card's synthetic or CSV data
    through the event runtime (``mode: backtest``); with ``provider`` it paper-trades on that
    provider's public bars (``mode: paper``, simulated fills).  It never sets ``live``.
    """
    if card.kind != "backtest":
        raise ProductError(f"paper config: needs a backtest card, got kind {card.kind!r}")
    lab = card.provenance.get("config")
    if not isinstance(lab, dict) or not isinstance(lab.get("strategy"), dict):
        raise ProductError(
            "paper config: the card has no provenance.config.strategy {name, params}; "
            "rerun the backtest with a card-writing command that records its config"
        )
    strat = lab["strategy"]
    name = strat.get("name")
    if not isinstance(name, str) or not name:
        raise ProductError("paper config: provenance.config.strategy.name is missing")
    params = strat.get("params", {})
    if not isinstance(params, dict):
        raise ProductError("paper config: provenance.config.strategy.params must be an object")
    strategy: dict[str, Any] = {
        "name": name if name.startswith("bar:") else f"bar:{name}",
        "params": dict(params),
    }
    account = lab.get("account") if isinstance(lab.get("account"), dict) else {}
    costs = lab.get("costs") if isinstance(lab.get("costs"), dict) else {}
    venue: dict[str, Any] = {"type": "paper" if provider else "sim"}
    for key in ("commission_bps", "sell_tax_bps"):
        if key in costs:
            venue[key] = str(costs[key])
    desc = {
        "en": f"Simulation of {name} from Research Card {card.id}. Simulated fills, not live "
        "trading; statistics, not investment advice.",
        "vi": f"Mô phỏng {name} từ thẻ nghiên cứu {card.id}. Khớp lệnh mô phỏng, không phải "
        "giao dịch thật; thống kê, không phải khuyến nghị đầu tư.",
    }[card.lang]
    config: dict[str, Any] = {
        "description": desc,
        "account": {
            "currency": account.get("currency", "USD"),
            "initial_cash": str(account.get("initial_cash", "100000")),
        },
        "venue": venue,
        "strategies": [strategy],
        "record": {"dir": f"runs/{card.id}"},
    }
    if provider:
        if not symbols or not instruments:
            raise ProductError(
                "paper config: provider needs symbols and instruments (VENUE:SYMBOL)"
            )
        config["mode"] = "paper"
        config["feeds"] = [{"provider": provider, "symbols": list(symbols), "channels": ["bars"]}]
        strategy["instruments"] = list(instruments)
        if duration_s is not None:
            config["run"] = {"duration_s": int(duration_s)}
    else:
        config["mode"] = "backtest"
        config["replay"] = _replay_from_data(lab.get("data"))
    issues = compliance_issues(json.dumps(config, ensure_ascii=False), card.lang)
    if issues:
        raise ProductError(issues)
    return config


def _replay_from_data(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ProductError("paper config: provenance.config.data is missing")
    if isinstance(data.get("synthetic"), dict):
        syn = dict(data["synthetic"])
        missing = [k for k in ("symbols", "periods", "seed", "start") if k not in syn]
        if missing:
            raise ProductError(f"paper config: data.synthetic lacks {', '.join(missing)}")
        syn.setdefault("interval", "1d")
        return {"synthetic": syn}
    if isinstance(data.get("csv"), dict) or isinstance(data.get("csv"), str):
        csv_spec = data["csv"] if isinstance(data["csv"], dict) else {"path": data["csv"]}
        return {"csv": dict(csv_spec)}
    raise ProductError(
        f"paper config: data source {sorted(data)!r} cannot be replayed; the card needs "
        "data.synthetic or data.csv, or pass a provider with symbols to paper-trade"
    )


# ---------------------------------------------------------------------- dispatch


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def product_formats(*formats: str) -> Callable[[_Adapter], _Adapter]:
    """Decorator that declares the formats a product adapter can write; the first one is the
    default.  It sets the ``formats`` attribute that the ``products`` registry requires."""
    if not formats or not all(isinstance(f, str) and f for f in formats):
        raise ValueError("product_formats needs at least one format name")

    def declare(adapter: _Adapter) -> _Adapter:
        adapter.formats = tuple(formats)  # type: ignore[attr-defined]
        return adapter

    return declare


@product_formats("txt", "json")
def _thread(card: ResearchCard, *, fmt: str, as_of: Any, base_dir: Any, **options: Any) -> str:
    posts = thread_from_card(card, as_of=as_of, **options)
    if fmt == "json":
        return _dump(
            {
                "schema": "vietquant.product.thread/1",
                "card_id": card.id,
                "card_sha256": card.card_sha256,
                "lang": card.lang,
                "posts": posts,
            }
        )
    return "\n\n---\n\n".join(posts) + "\n"


@product_formats("md")
def _article(card: ResearchCard, *, fmt: str, as_of: Any, base_dir: Any, **options: Any) -> str:
    return article_from_card(card, as_of=as_of, **options)


@product_formats("json")
def _video_brief(card: ResearchCard, *, fmt: str, as_of: Any, base_dir: Any, **options: Any) -> str:
    return _dump(video_brief_from_card(card, base_dir=base_dir, **options))


@product_formats("json")
def _paper(card: ResearchCard, *, fmt: str, as_of: Any, base_dir: Any, **options: Any) -> str:
    return _dump(runtime_config_from_card(card, **options))


@product_formats("md", "html")
def _pitch(card: ResearchCard, *, fmt: str, as_of: Any, base_dir: Any, **options: Any) -> str:
    from vietquant.products.pitch import pitch_html, pitch_markdown

    if fmt == "html":
        return pitch_html(card, as_of=as_of, **options)
    return pitch_markdown(card, as_of=as_of, **options)


_BUILTIN: dict[str, _Adapter] = {
    "thread": _thread,
    "article": _article,
    "video-brief": _video_brief,
    "paper": _paper,
    "pitch": _pitch,
}


def _is_adapter(value: object) -> bool:
    formats = getattr(value, "formats", None)
    return (
        callable(value)
        and isinstance(formats, tuple)
        and bool(formats)
        and all(isinstance(f, str) and f for f in formats)
    )


products: Registry[_Adapter] = Registry(
    "product",
    "vietquant.products",
    _is_adapter,
    "a callable adapter(card, *, fmt, as_of, base_dir, **options) -> str with a `formats` "
    "tuple of format names (first is the default; set it with "
    "@vietquant.products.adapters.product_formats('md', ...)); the text must pass the "
    "compliance lint",
    lambda: _BUILTIN,
    usage="make_product(card, N, fmt=...); `vietquant product make CARD --as N`",
    name_pattern=r"[a-z][a-z0-9_-]{0,47}",
)


def product_kinds() -> tuple[str, ...]:
    """Every product kind that can be made now: :data:`PRODUCTS` in order, then plugged-in
    kinds by name.  Kinds that are switched off are left out."""
    names = products.names()
    return (*(k for k in PRODUCTS if k in names), *(k for k in names if k not in _BUILTIN))


def product_adapter(kind: str) -> _Adapter:
    """The adapter of product ``kind``; :class:`ProductError` for an unknown kind or one that
    is switched off."""
    try:
        return products.get(kind)
    except PluginError as exc:
        if isinstance(kind, str) and kind in products.known():
            raise ProductError(str(exc)) from None
        raise ProductError(
            f"unknown product {kind!r}; use one of {', '.join(product_kinds())}"
        ) from None


def make_product(
    card: ResearchCard,
    kind: str,
    *,
    fmt: str | None = None,
    as_of: date | str | None = None,
    base_dir: Path | str | None = None,
    **options: Any,
) -> str:
    """Text of product ``kind`` (see :func:`product_kinds`) in ``fmt`` (``json``, ``md``,
    ``txt``, ``html``); ``fmt=None`` picks the product's default.  Extra ``options`` go to the
    adapter.  The built-in adapters gate their own text; the text of a plugged-in adapter is
    checked with the compliance lint here."""
    adapter = product_adapter(kind)
    allowed: tuple[str, ...] = adapter.formats  # type: ignore[attr-defined]
    fmt = fmt or allowed[0]
    if fmt not in allowed:
        raise ProductError(f"{kind}: format {fmt!r} not available; use {' or '.join(allowed)}")
    text = adapter(card, fmt=fmt, as_of=as_of, base_dir=base_dir, **options)
    if kind not in _BUILTIN:
        if not isinstance(text, str):
            raise ProductError(f"{kind}: the adapter must return text, got {type(text).__name__}")
        issues = compliance_issues(text, card.lang)
        if issues:
            raise ProductError(issues)
    return text
