"""Render a Research Card as Markdown or a self-contained HTML page.

Both forms embed the card JSON (an HTML comment in Markdown, a ``<script type=
"application/vnd.vietquant.card+json">`` block in HTML), so :func:`~vietquant.card.load_card`
reads them back and the hashes still verify.  The HTML page uses the design tokens of
``viz/assets/dashboard.css`` (the single source of the palette, see ``docs/design.md``): the claim
opens the page as the run statement, a mono provenance line follows, at most four headline
figures carry their context, the rest sit in a two-column list, and the verdict is a word, never
a colour alone.  No scripts run and nothing is fetched.
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache
from html import escape
from importlib import resources

from vietquant.card.model import Metric, ResearchCard

__all__ = ["format_metric", "to_html", "to_markdown"]

_WORDS = {
    "en": {
        "supported": "Supported",
        "not_supported": "Not supported",
        "inconclusive": "Inconclusive",
        "descriptive": "Descriptive",
        "refused": "Refused",
        "question": "Question",
        "hypothesis": "Hypothesis",
        "evidence": "Evidence",
        "metrics": "Figures",
        "limits": "Limits",
        "sources": "Sources",
        "cost": "Cost",
        "provenance": "Provenance",
        "reproduce": "Reproduce",
        "trials": "Trials counted",
        "dsr": "Deflated Sharpe probability",
        "pbo": "Probability of backtest overfitting",
        "audit": "Look-ahead audit",
        "lockbox": "Lockbox",
        "findings": "Diagnostics",
        "verdict": "Verdict",
        "none": "none",
        "seconds": "s",
        "wall": "Wall time",
        "cpu": "CPU time",
        "trial_count": "Trials",
        "tokens": "Language-model tokens",
        "disclaimer": "Statistics on historical or simulated data, not investment advice.",
    },
    "vi": {
        "supported": "Được ủng hộ",
        "not_supported": "Không được ủng hộ",
        "inconclusive": "Chưa đủ bằng chứng",
        "descriptive": "Mô tả",
        "refused": "Từ chối",
        "question": "Câu hỏi",
        "hypothesis": "Giả thuyết",
        "evidence": "Bằng chứng",
        "metrics": "Số liệu",
        "limits": "Giới hạn",
        "sources": "Nguồn",
        "cost": "Chi phí",
        "provenance": "Nguồn gốc",
        "reproduce": "Tái lập",
        "trials": "Số lần thử được đếm",
        "dsr": "Xác suất Sharpe giảm phát",
        "pbo": "Xác suất backtest quá khớp",
        "audit": "Kiểm tra nhìn trước",
        "lockbox": "Lockbox",
        "findings": "Chẩn đoán",
        "verdict": "Kết luận",
        "none": "không có",
        "seconds": "giây",
        "wall": "Thời gian thực",
        "cpu": "Thời gian CPU",
        "trial_count": "Số lần thử",
        "tokens": "Token mô hình ngôn ngữ",
        "disclaimer": "Thống kê từ dữ liệu quá khứ hoặc mô phỏng, không phải khuyến nghị đầu tư.",
    },
}
_UNIT_WORD = {
    "en": {"bps": " bps", "days": " days", "years": " years", "usd": " USD"},
    "vi": {"bps": " bps", "days": " ngày", "years": " năm", "usd": " USD"},
}


def format_metric(metric: Metric, lang: str) -> str:
    """Display text of ``metric`` in ``lang`` (vi ``1.234,5``, en ``1,234.5``)."""
    from vietquant.studio.facts import format_value

    value = metric.value
    if value is None:
        return "—"
    if metric.unit == "text" or isinstance(value, str):
        return str(value)
    kind = {"pct": "pct", "pp": "pp", "int": "int", "vnd": "vnd"}.get(metric.unit, "number")
    text = format_value(value, kind, lang, decimals=metric.decimals)
    text = text.replace("-", "−") if text.startswith("-") else text
    return text + _UNIT_WORD[lang].get(metric.unit, "")


def _words(card: ResearchCard) -> dict[str, str]:
    return _WORDS[card.lang]


def _evidence_rows(card: ResearchCard) -> list[tuple[str, str]]:
    w = _words(card)
    ev = card.evidence
    rows: list[tuple[str, str]] = []
    trials = ev.get("trials")
    if isinstance(trials, dict):
        n = trials.get("n")
        budget = trials.get("budget")
        rows.append((w["trials"], f"{n}" + (f" / {budget}" if budget else "")))
    elif trials is not None:
        rows.append((w["trials"], str(trials)))
    for key, label in (("deflated_sharpe", "dsr"), ("pbo", "pbo")):
        value = ev.get(key)
        if isinstance(value, int | float):
            rows.append((w[label], format_metric(Metric(key, key, value, "number", 3), card.lang)))
        elif key in ev:
            rows.append((w[label], w["none"] if value is None else str(value)))
    if "lookahead_audit" in ev:
        rows.append((w["audit"], str(ev["lookahead_audit"])))
    if "lockbox" in ev:
        rows.append((w["lockbox"], str(ev["lockbox"])))
    for key, value in ev.items():
        if key in ("trials", "deflated_sharpe", "pbo", "lookahead_audit", "lockbox", "findings"):
            continue
        if isinstance(value, float):
            shown = format_metric(Metric(key, key, value, "number", 3), card.lang)
            rows.append((key.replace("_", " "), shown))
        elif isinstance(value, str | int | bool):
            rows.append((key.replace("_", " "), str(value)))
    return rows


def _findings(card: ResearchCard) -> list[str]:
    out = []
    for item in card.evidence.get("findings", []) or []:
        if isinstance(item, dict):
            sev = item.get("severity", "")
            title = item.get("title") or item.get("id", "")
            fix = item.get("fix", "")
            out.append(f"[{sev}] {title}" + (f" — {fix}" if fix else ""))
        else:
            out.append(str(item))
    return out


def _prov_items(card: ResearchCard) -> list[str]:
    p = card.provenance
    items = []
    for key in ("data", "dataset", "period", "seed", "config_hash", "code_version", "pack"):
        if key not in p or p[key] in (None, ""):
            continue
        value = p[key]
        if isinstance(value, dict):
            value = ", ".join(f"{k} {v}" for k, v in value.items() if v not in (None, ""))
        text = str(value)
        if key in ("config_hash",) and len(text) > 12:
            text = text[:12]
        items.append(f"{key} {text}")
    items.append(f"result {card.result_sha256[:12]}" if card.result_sha256 else "unsealed")
    return items


def _cost_rows(card: ResearchCard) -> list[tuple[str, str]]:
    w, c, lang = _words(card), card.cost, card.lang
    sec = Metric("s", "s", 0.0, "number", 2)
    return [
        (w["wall"], f"{format_metric(replace(sec, value=c.wall_s), lang)} {w['seconds']}"),
        (w["cpu"], f"{format_metric(replace(sec, value=c.cpu_s), lang)} {w['seconds']}"),
        (w["trial_count"], format_metric(Metric("t", "t", c.trials, "int"), lang)),
        (w["tokens"], format_metric(Metric("k", "k", c.llm_tokens, "int"), lang)),
    ]


def _embed(card: ResearchCard) -> str:
    return json.dumps(card.to_dict(), ensure_ascii=False, sort_keys=True)


def to_markdown(card: ResearchCard) -> str:
    """Markdown with the card JSON embedded at the end (round-trips through ``load_card``)."""
    card = card if card.card_sha256 else card.sealed()
    w = _words(card)
    lines = [f"# {card.title}", "", f"**{card.claim}**", ""]
    lines.append(f"{w['verdict']}: {w[card.verdict]} · " + " · ".join(_prov_items(card)))
    lines += ["", f"**{w['question']}**: {card.question}"]
    if card.hypothesis:
        lines.append(f"**{w['hypothesis']}**: {card.hypothesis}")
    if card.metrics:
        lines += ["", f"## {w['metrics']}", "", "| | |", "|---|---:|"]
        for m in card.metrics:
            ctx = f" ({m.context})" if m.context else ""
            lines.append(f"| {m.label}{ctx} | {format_metric(m, card.lang)} |")
    rows = _evidence_rows(card)
    findings = _findings(card)
    if rows or findings:
        lines += ["", f"## {w['evidence']}", ""]
        lines += [f"- {k}: {v}" for k, v in rows]
        if findings:
            lines.append(f"- {w['findings']}:")
            lines += [f"  - {f}" for f in findings]
    if card.limits:
        lines += ["", f"## {w['limits']}", ""] + [f"- {x}" for x in card.limits]
    if card.sources:
        lines += ["", f"## {w['sources']}", ""]
        for s in card.sources:
            name = s.get("name", s.get("id", ""))
            url = s.get("url", "")
            lines.append(f"- [{name}]({url})" if url else f"- {name}")
    lines += ["", f"## {w['cost']}", ""]
    lines += [f"- {label}: {value}" for label, value in _cost_rows(card)]
    command = card.provenance.get("command")
    if command:
        lines += ["", f"## {w['reproduce']}", "", "```bash", str(command), "```"]
    lines += ["", f"_{w['disclaimer']}_", ""]
    payload = _embed(card).replace("-->", "--\\>")
    lines += ["<!-- vietquant-card", payload, "-->", ""]
    return "\n".join(lines)


@lru_cache(maxsize=1)
def _tokens_css() -> str:
    css = resources.files("vietquant.viz").joinpath("assets/dashboard.css").read_text("utf-8")
    end = css.index("/* ---- end of tokens ---- */")
    return css[:end]


_CSS = """
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text);
  font: var(--fs-md)/var(--lh-text) var(--font-ui); -webkit-font-smoothing: antialiased; }
main { max-width: 880px; margin: 0 auto; padding: var(--sp-6) var(--sp-5) var(--sp-7); }
h1 { margin: 0; font-size: var(--fs-xl); font-weight: 600; line-height: var(--lh-title);
  text-wrap: balance; }
h2 { margin: var(--sp-6) 0 var(--sp-3); font-size: var(--fs-lg); font-weight: 600;
  line-height: var(--lh-title); }
.claim { margin: var(--sp-3) 0 0; font-size: var(--fs-2xl); line-height: var(--lh-title);
  font-weight: 500; text-wrap: balance; font-variant-numeric: tabular-nums; }
.prov { margin: var(--sp-3) 0 0; padding: 0; list-style: none; display: flex; flex-wrap: wrap;
  gap: var(--sp-1) var(--sp-4); font: var(--fs-xs)/var(--lh-text) var(--font-mono);
  color: var(--text-3); }
.verdict { display: inline-flex; align-items: center; gap: var(--sp-2); margin-top: var(--sp-4);
  padding: var(--sp-1) var(--sp-2); border: 1px solid var(--line); border-radius: var(--r-1);
  background: var(--surface); font-size: var(--fs-sm); color: var(--text-2); }
.verdict b { font-weight: 600; color: var(--text); }
.dot { width: var(--sp-2); height: var(--sp-2); border-radius: 50%; background: var(--text-3); }
.v-supported .dot { background: var(--up); }
.v-not_supported .dot, .v-refused .dot { background: var(--down); }
.v-inconclusive .dot { background: var(--warn); }
.qa { margin: var(--sp-5) 0 0; display: grid; grid-template-columns: max-content 1fr;
  gap: var(--sp-2) var(--sp-4); }
.qa dt { color: var(--text-3); font-size: var(--fs-sm); }
.qa dd { margin: 0; max-width: 75ch; text-wrap: pretty; }
.heads { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: var(--sp-4) var(--sp-5); margin-top: var(--sp-5); padding: var(--sp-4) 0;
  border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }
.head .lab { font-size: var(--fs-sm); color: var(--text-2); }
.head .val { font-size: var(--fs-2xl); font-weight: 600; line-height: var(--lh-title);
  font-variant-numeric: tabular-nums; }
.head .ctx { font-size: var(--fs-xs); color: var(--text-3); }
.list { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 0 var(--sp-6); margin: 0; }
.row { display: flex; justify-content: space-between; gap: var(--sp-4);
  padding: var(--sp-2) 0; border-bottom: 1px solid var(--line); font-size: var(--fs-sm); }
.row dt { color: var(--text-2); }
.row dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
ul.plain { margin: 0; padding-left: var(--sp-5); }
ul.plain li { margin: var(--sp-1) 0; max-width: 75ch; text-wrap: pretty; }
pre { margin: 0; padding: var(--sp-3); background: var(--sunken); border: 1px solid var(--line);
  border-radius: var(--r-2); overflow-x: auto; font: var(--fs-sm)/var(--lh-text) var(--font-mono); }
a { color: var(--accent); }
a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.note { margin-top: var(--sp-6); font-size: var(--fs-xs); color: var(--text-3); }
@media (max-width: 480px) { main { padding: var(--sp-5) var(--sp-4); }
  .claim { font-size: var(--fs-xl); } .qa { grid-template-columns: 1fr; } }
"""


def _metric_html(m: Metric, lang: str) -> str:
    return escape(format_metric(m, lang))


def to_html(card: ResearchCard) -> str:
    """One self-contained page following ``docs/design.md`` (both themes, no scripts run)."""
    card = card if card.card_sha256 else card.sealed()
    w = _words(card)
    e = escape
    parts = [
        "<!doctype html>",
        f'<html lang="{card.lang}"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{e(card.title)}</title>",
        f"<style>{_tokens_css()}{_CSS}</style></head><body><main>",
        f"<h1>{e(card.title)}</h1>",
        f'<p class="claim">{e(card.claim)}</p>',
        '<ul class="prov">' + "".join(f"<li>{e(i)}</li>" for i in _prov_items(card)) + "</ul>",
        f'<div class="verdict v-{card.verdict}"><span class="dot" aria-hidden="true"></span>'
        f"{e(w['verdict'])}: <b>{e(w[card.verdict])}</b></div>",
        '<dl class="qa">',
        f"<dt>{e(w['question'])}</dt><dd>{e(card.question)}</dd>",
    ]
    if card.hypothesis:
        parts.append(f"<dt>{e(w['hypothesis'])}</dt><dd>{e(card.hypothesis)}</dd>")
    parts.append("</dl>")
    heads = card.headline
    if heads:
        parts.append('<section class="heads">')
        for m in heads:
            parts.append(
                f'<div class="head"><div class="lab">{e(m.label)}</div>'
                f'<div class="val">{_metric_html(m, card.lang)}</div>'
                f'<div class="ctx">{e(m.context)}</div></div>'
            )
        parts.append("</section>")
    rest = [m for m in card.metrics if m not in heads]
    if rest:
        parts.append(f'<h2>{e(w["metrics"])}</h2><dl class="list">')
        for m in rest:
            label = m.label + (f" ({m.context})" if m.context else "")
            parts.append(
                f'<div class="row"><dt>{e(label)}</dt><dd>{_metric_html(m, card.lang)}</dd></div>'
            )
        parts.append("</dl>")
    rows = _evidence_rows(card)
    findings = _findings(card)
    if rows or findings:
        parts.append(f"<h2>{e(w['evidence'])}</h2>")
        if rows:
            parts.append('<dl class="list">')
            parts += [f'<div class="row"><dt>{e(k)}</dt><dd>{e(v)}</dd></div>' for k, v in rows]
            parts.append("</dl>")
        if findings:
            parts.append(f'<h2>{e(w["findings"])}</h2><ul class="plain">')
            parts += [f"<li>{e(f)}</li>" for f in findings]
            parts.append("</ul>")
    if card.limits:
        parts.append(f'<h2>{e(w["limits"])}</h2><ul class="plain">')
        parts += [f"<li>{e(x)}</li>" for x in card.limits]
        parts.append("</ul>")
    if card.sources:
        parts.append(f'<h2>{e(w["sources"])}</h2><ul class="plain">')
        for s in card.sources:
            name = e(str(s.get("name", s.get("id", ""))))
            url = str(s.get("url", ""))
            if url.startswith(("https://", "http://")):
                parts.append(f'<li><a href="{e(url)}">{name}</a></li>')
            else:
                parts.append(f"<li>{name}</li>")
        parts.append("</ul>")
    parts.append(f'<h2>{e(w["cost"])}</h2><dl class="list">')
    for label, value in _cost_rows(card):
        parts.append(f'<div class="row"><dt>{e(label)}</dt><dd>{e(value)}</dd></div>')
    parts.append("</dl>")
    command = card.provenance.get("command")
    if command:
        parts.append(f"<h2>{e(w['reproduce'])}</h2><pre>{e(str(command))}</pre>")
    parts.append(
        f'<p class="note">{e(w["disclaimer"])} card {e(card.card_sha256[:16])} · '
        f"result {e(card.result_sha256[:16])}</p>"
    )
    payload = _embed(card).replace("</", "<\\/")
    parts.append(f'<script type="application/vnd.vietquant.card+json">{payload}</script>')
    parts.append("</main></body></html>\n")
    return "\n".join(parts)
