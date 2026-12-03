"""Investor-style research pitch from a Research Card: Markdown and one self-contained HTML page.

The pitch leads with the claim, states the verdict, the number of trials counted and the
disclaimer in the first screen, then shows the question as pre-registered, the figures, the
evidence (and what was not recorded), the limits before the reproduction recipe, and the card's
hashes.  It is research material, not an offer: it carries no price target, no promise and no
advice, every figure is a card figure and the text passes the compliance lint.  The HTML uses the
design tokens of ``viz/assets/dashboard.css`` (``docs/design.md``), runs no script and fetches
nothing.
"""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from html import escape
from importlib import resources

from vietquant.card.model import ResearchCard
from vietquant.card.render import format_metric
from vietquant.products.adapters import (
    WORDS,
    _lang,
    evidence_items,
    fact_sheet_from_card,
    finding_lines,
    gate_text,
)
from vietquant.studio.textcheck import DISCLAIMER

__all__ = ["pitch_html", "pitch_markdown"]

_EXTRA = {
    "en": {
        "kicker": "Research pitch",
        "tested": "What was tested",
        "prereg": "The question and hypothesis were written before the run.",
        "head": "Headline figures",
        "other": "Other figures",
        "evidence": "Evidence and trial count",
        "limits": "What this does not show",
        "repro": "Reproduce it",
        "hashes": "Hashes",
        "caveat": "Results come from historical or simulated data. Past statistics do not "
        "forecast future outcomes. This page is research material, not an offer.",
        "no_trials": "The card does not state how many variants were tried; read the figures "
        "as unadjusted for multiple testing.",
        "result_hash": "Result hash",
        "card_hash": "Card hash",
    },
    "vi": {
        "kicker": "Tóm tắt nghiên cứu",
        "tested": "Điều đã được kiểm tra",
        "prereg": "Câu hỏi và giả thuyết được viết trước khi chạy.",
        "head": "Số liệu chính",
        "other": "Số liệu khác",
        "evidence": "Bằng chứng và số lần thử",
        "limits": "Những gì kết quả này chưa chứng minh",
        "repro": "Tái lập kết quả",
        "hashes": "Mã băm",
        "caveat": "Kết quả đến từ dữ liệu quá khứ hoặc mô phỏng. Thống kê quá khứ không dự báo "
        "kết quả tương lai. Trang này là tài liệu nghiên cứu, không phải lời chào bán.",
        "no_trials": "Thẻ không ghi số biến thể đã thử; hãy đọc các số liệu như chưa hiệu chỉnh "
        "cho kiểm định nhiều lần.",
        "result_hash": "Mã băm kết quả",
        "card_hash": "Mã băm thẻ",
    },
}


def _lead(card: ResearchCard, w: dict[str, str], rows: list[tuple[str, str]]) -> str:
    trials = next((v for k, v in rows if k == w["trials"]), w["not_recorded"])
    return f"{w['verdict']}: {w[card.verdict]} · {w['trials']}: {trials}"


def _parts(card: ResearchCard, as_of: date | str | None):
    lang = card.lang
    w, x = WORDS[lang], _EXTRA[lang]
    sheet = fact_sheet_from_card(card, as_of=as_of)
    rows = evidence_items(card, sheet)
    heads = list(card.headline)
    rest = [m for m in card.metrics if m not in heads]
    return lang, w, x, sheet, rows, heads, rest


def pitch_markdown(
    card: ResearchCard, *, as_of: date | str | None = None, lang: str | None = None
) -> str:
    """The pitch as Markdown (deterministic; compliance and number gates applied)."""
    _lang(card, lang)
    lang, w, x, sheet, rows, heads, rest = _parts(card, as_of)
    lines = [f"# {card.title}", "", f"**{card.claim}**", "", _lead(card, w, rows), ""]
    lines += [f"> {DISCLAIMER[lang]} {x['caveat']}", ""]
    lines += [f"## {x['tested']}", "", f"**{w['question']}**: {card.question}"]
    if card.hypothesis:
        lines.append(f"**{w['hypothesis']}**: {card.hypothesis}")
    lines.append("")
    if card.hypothesis:
        lines += [f"_{x['prereg']}_", ""]
    if heads:
        lines += [f"## {x['head']}", ""]
        for m in heads:
            ctx = f" ({m.context})" if m.context else ""
            lines.append(f"- **{format_metric(m, lang)}** {m.label}{ctx}")
        lines.append("")
    lines += [f"## {x['evidence']}", ""]
    lines += [f"- {k}: {v}" for k, v in rows]
    if "ev.trials_n" not in sheet.facts:
        lines.append(f"- {x['no_trials']}")
    lines += [f"- {line}" for line in finding_lines(card)]
    lines.append("")
    lines += [f"## {x['limits']}", ""]
    lines += [f"- {item}" for item in card.limits] or [f"- {w['not_recorded']}"]
    lines.append("")
    if rest:
        lines += [f"## {x['other']}", "", f"| {w['label']} | {w['value']} |", "|---|---:|"]
        for m in rest:
            ctx = f" ({m.context})" if m.context else ""
            lines.append(f"| {m.label}{ctx} | {format_metric(m, lang)} |")
        lines.append("")
    lines += [f"## {x['repro']}", ""]
    command_block = (
        ["```bash", str(card.provenance["command"]), "```", ""]
        if card.provenance.get("command")
        else []
    )
    lines += [
        f"{w['card']} `{card.id}` · {w['data_to']} {sheet.fmt('as_of', lang)}",
        f"{x['result_hash']} `{card.result_sha256 or card.sealed().result_sha256}`",
        f"{x['card_hash']} `{card.card_sha256 or card.sealed().card_sha256}`",
        "",
        f"_{DISCLAIMER[lang]}_",
        "",
    ]
    gate_text("\n".join(lines), card, sheet)  # hashes sit in code spans; the command is added after
    at = lines.index(f"## {x['repro']}") + 2
    lines[at:at] = command_block
    gate_text("\n".join(command_block), card, sheet, numbers=False)
    return "\n".join(lines)


@lru_cache(maxsize=1)
def _tokens_css() -> str:
    css = resources.files("vietquant.viz").joinpath("assets/dashboard.css").read_text("utf-8")
    return css[: css.index("/* ---- end of tokens ---- */")]


_CSS = """
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text);
  font: var(--fs-md)/var(--lh-text) var(--font-ui); -webkit-font-smoothing: antialiased; }
main { max-width: 880px; margin: 0 auto; padding: var(--sp-6) var(--sp-5) var(--sp-7); }
h1 { margin: 0; font-size: var(--fs-xl); font-weight: 600; line-height: var(--lh-title);
  text-wrap: balance; }
h2 { margin: var(--sp-6) 0 var(--sp-3); font-size: var(--fs-lg); font-weight: 600;
  line-height: var(--lh-title); }
.meta { margin: var(--sp-1) 0 0; font-size: var(--fs-sm); color: var(--text-3); }
.claim { margin: var(--sp-4) 0 0; font-size: var(--fs-2xl); line-height: var(--lh-title);
  font-weight: 500; text-wrap: balance; font-variant-numeric: tabular-nums; }
.lead { margin: var(--sp-3) 0 0; display: flex; flex-wrap: wrap; gap: var(--sp-1) var(--sp-4);
  font-size: var(--fs-sm); color: var(--text-2); }
.lead b { color: var(--text); font-weight: 600; }
.notice { margin: var(--sp-4) 0 0; padding: var(--sp-3); border: 1px solid var(--line-strong);
  border-radius: var(--r-2); background: var(--sunken); font-size: var(--fs-sm);
  max-width: 75ch; text-wrap: pretty; }
.notice b { font-weight: 600; }
.heads { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: var(--sp-4) var(--sp-5); padding: var(--sp-4) 0; border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line); }
.head .lab { font-size: var(--fs-sm); color: var(--text-2); }
.head .val { font-size: var(--fs-2xl); font-weight: 600; line-height: var(--lh-title);
  font-variant-numeric: tabular-nums; }
.head .ctx { font-size: var(--fs-xs); color: var(--text-3); }
.qa { margin: 0; display: grid; grid-template-columns: max-content 1fr;
  gap: var(--sp-2) var(--sp-4); }
.qa dt { color: var(--text-3); font-size: var(--fs-sm); }
.qa dd { margin: 0; max-width: 75ch; text-wrap: pretty; }
.list { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 0 var(--sp-6); margin: 0; }
.row { display: flex; justify-content: space-between; gap: var(--sp-4);
  padding: var(--sp-2) 0; border-bottom: 1px solid var(--line); font-size: var(--fs-sm); }
.row dt { color: var(--text-2); }
.row dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
ul.plain { margin: 0; padding-left: var(--sp-5); }
ul.plain li { margin: var(--sp-1) 0; max-width: 75ch; text-wrap: pretty; }
pre, .mono { font: var(--fs-sm)/var(--lh-text) var(--font-mono); }
pre { margin: 0; padding: var(--sp-3); background: var(--sunken); border: 1px solid var(--line);
  border-radius: var(--r-2); overflow-x: auto; }
.hash { font: var(--fs-xs)/var(--lh-text) var(--font-mono); color: var(--text-3);
  overflow-wrap: anywhere; margin: var(--sp-1) 0; }
.note { margin-top: var(--sp-6); font-size: var(--fs-xs); color: var(--text-3); }
@media (max-width: 480px) { main { padding: var(--sp-5) var(--sp-4); }
  .claim { font-size: var(--fs-xl); } .qa { grid-template-columns: 1fr; } }
"""


def pitch_html(
    card: ResearchCard, *, as_of: date | str | None = None, lang: str | None = None
) -> str:
    """The pitch as one self-contained HTML page (both themes, no script, nothing fetched)."""
    _lang(card, lang)
    lang, w, x, sheet, rows, heads, rest = _parts(card, as_of)
    e = escape
    sealed = card if card.card_sha256 else card.sealed()
    p = [
        "<!doctype html>",
        f'<html lang="{lang}"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{e(card.title)}</title>",
        f"<style>{_tokens_css()}{_CSS}</style></head><body><main>",
        f"<h1>{e(card.title)}</h1>",
        f'<p class="meta">{e(x["kicker"])} · {e(sheet.fmt("as_of", lang))}</p>',
        f'<p class="claim">{e(card.claim)}</p>',
        f'<p class="lead"><span>{e(w["verdict"])}: <b>{e(w[card.verdict])}</b></span>'
        f"<span>{e(w['trials'])}: <b>"
        f"{e(next((v for k, v in rows if k == w['trials']), w['not_recorded']))}</b></span></p>",
        f'<p class="notice"><b>{e(DISCLAIMER[lang])}</b> {e(x["caveat"])}</p>',
        f"<h2>{e(x['tested'])}</h2>",
        f'<dl class="qa"><dt>{e(w["question"])}</dt><dd>{e(card.question)}</dd>',
    ]
    if card.hypothesis:
        p.append(f"<dt>{e(w['hypothesis'])}</dt><dd>{e(card.hypothesis)}</dd>")
    p.append("</dl>")
    if card.hypothesis:
        p.append(f'<p class="meta">{e(x["prereg"])}</p>')
    if heads:
        p.append(f'<h2>{e(x["head"])}</h2><section class="heads">')
        for m in heads:
            p.append(
                f'<div class="head"><div class="lab">{e(m.label)}</div>'
                f'<div class="val">{e(format_metric(m, lang))}</div>'
                f'<div class="ctx">{e(m.context)}</div></div>'
            )
        p.append("</section>")
    p.append(f'<h2>{e(x["evidence"])}</h2><dl class="list">')
    for k, v in rows:
        p.append(f'<div class="row"><dt>{e(k)}</dt><dd>{e(v)}</dd></div>')
    p.append("</dl>")
    extra = [x["no_trials"]] if "ev.trials_n" not in sheet.facts else []
    extra += finding_lines(card)
    if extra:
        p.append('<ul class="plain">' + "".join(f"<li>{e(t)}</li>" for t in extra) + "</ul>")
    p.append(f'<h2>{e(x["limits"])}</h2><div class="notice"><ul class="plain">')
    p += [f"<li>{e(item)}</li>" for item in card.limits] or [f"<li>{e(w['not_recorded'])}</li>"]
    p.append("</ul></div>")
    if rest:
        p.append(f'<h2>{e(x["other"])}</h2><dl class="list">')
        for m in rest:
            label = m.label + (f" ({m.context})" if m.context else "")
            p.append(
                f'<div class="row"><dt>{e(label)}</dt><dd>{e(format_metric(m, lang))}</dd></div>'
            )
        p.append("</dl>")
    p.append(f"<h2>{e(x['repro'])}</h2>")
    if card.provenance.get("command"):
        p.append(f"<pre>{e(str(card.provenance['command']))}</pre>")
    p += [
        f'<p class="hash">{e(w["card"])} {e(card.id)} · {e(w["data_to"])} '
        f"{e(sheet.fmt('as_of', lang))}</p>",
        f'<p class="hash">{e(x["result_hash"])} {e(sealed.result_sha256)}</p>',
        f'<p class="hash">{e(x["card_hash"])} {e(sealed.card_sha256)}</p>',
        f'<p class="note">{e(DISCLAIMER[lang])}</p>',
        "</main></body></html>\n",
    ]
    text = "\n".join(p)
    prose = "\n".join([card.claim, card.question, card.hypothesis, *card.limits, *extra])
    gate_text(prose, card, sheet)
    gate_text(" ".join([x["caveat"], *(f"{k} {v}" for k, v in rows)]), card, sheet)
    return text
