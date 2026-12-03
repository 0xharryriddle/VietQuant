"""Build a static, self-contained website from a registry directory.

The site is plain HTML and CSS: no scripts, no network, no build tool, so it can be served by
GitHub Pages or opened from disk.  Filters by kind, verdict and badge are real pages (``by/…``)
linked from every list, which keeps them working without JavaScript.  Each card page is
:func:`vietquant.card.to_html` with a registry panel added (badges with the reason for every
rule not met, and the reproductions on record).  Styles reuse the tokens of
``viz/assets/dashboard.css`` (``docs/design.md``): both themes, 390 px wide and up.

The site is built only from a registry that passes :func:`verify_registry`, and the same
registry always produces the same bytes.
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from pathlib import Path
from typing import Any

from vietquant.card.badge import LEVELS, RULES, badge_svg
from vietquant.card.model import ResearchCard
from vietquant.card.render import _WORDS, _tokens_css, to_html
from vietquant.registry.store import (
    RegistryError,
    card_badges,
    list_cards,
    load_registry_card,
    read_reproductions,
    verify_registry,
)

__all__ = ["build_site"]

_SITE_WORDS = {
    "en": {
        "title": "Research registry",
        "lead": "Sealed Research Cards. Each was re-hashed when this site was built. "
        "A badge reports what was checked, not whether the method is right.",
        "count": "{n} cards",
        "count_one": "1 card",
        "all": "All",
        "kind": "Kind",
        "verdict": "Verdict",
        "badge": "Badge",
        "filters": "Filters",
        "card": "Card",
        "badges": "Badges",
        "repro": "Reproductions",
        "result": "Result hash",
        "none": "none",
        "empty": "No card matches this filter.",
        "match": "{n} matched",
        "mismatch": "{n} mismatched",
        "registry": "Registry",
        "back": "All cards",
        "who": "Reproduced by",
        "when": "When",
        "method": "Method",
        "outcome": "Outcome",
        "matched": "Match",
        "differs": "Mismatch",
        "no_repro": "No reproduction is on record.",
        "unmet": "Not met",
        "raw": "Card as JSON",
        "added": "Added by {who} on {when}",
        "rule_level": {
            "verified": "Verified",
            "reproduced": "Reproduced",
            "lockbox": "Lockbox",
        },
        "disclaimer": "Statistics on historical or simulated data, not investment advice.",
    },
    "vi": {
        "title": "Kho nghiên cứu",
        "lead": "Các Thẻ nghiên cứu đã niêm phong. Mỗi thẻ được băm lại khi dựng trang này. "
        "Huy hiệu cho biết điều gì đã được kiểm tra, không cho biết phương pháp có đúng hay không.",
        "count": "{n} thẻ",
        "count_one": "1 thẻ",
        "all": "Tất cả",
        "kind": "Loại",
        "verdict": "Kết luận",
        "badge": "Huy hiệu",
        "filters": "Bộ lọc",
        "card": "Thẻ",
        "badges": "Huy hiệu",
        "repro": "Tái lập",
        "result": "Mã băm kết quả",
        "none": "không có",
        "empty": "Không có thẻ nào khớp bộ lọc này.",
        "match": "{n} khớp",
        "mismatch": "{n} lệch",
        "registry": "Kho nghiên cứu",
        "back": "Tất cả thẻ",
        "who": "Người tái lập",
        "when": "Thời điểm",
        "method": "Cách chạy",
        "outcome": "Kết quả",
        "matched": "Khớp",
        "differs": "Lệch",
        "no_repro": "Chưa có lần tái lập nào được ghi lại.",
        "unmet": "Chưa đạt",
        "raw": "Thẻ dạng JSON",
        "added": "Thêm bởi {who} ngày {when}",
        "rule_level": {
            "verified": "Đã xác minh",
            "reproduced": "Đã tái lập",
            "lockbox": "Lockbox",
        },
        "disclaimer": "Thống kê từ dữ liệu quá khứ hoặc mô phỏng, không phải khuyến nghị đầu tư.",
    },
}

_CSS = """
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text);
  font: var(--fs-md)/var(--lh-text) var(--font-ui); -webkit-font-smoothing: antialiased; }
main { max-width: 1040px; margin: 0 auto; padding: var(--sp-6) var(--sp-5) var(--sp-7); }
h1 { margin: 0; font-size: var(--fs-xl); font-weight: 600; line-height: var(--lh-title);
  text-wrap: balance; }
.lead { margin: var(--sp-2) 0 0; max-width: 75ch; color: var(--text-2); text-wrap: pretty; }
a { color: var(--accent); }
a:hover { color: var(--accent-hover); }
a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.filters { margin: var(--sp-5) 0 var(--sp-4); display: grid; gap: var(--sp-2); }
.group { display: flex; flex-wrap: wrap; align-items: baseline; gap: var(--sp-1) var(--sp-3); }
.group .gl { min-width: 72px; font-size: var(--fs-sm); color: var(--text-3); }
.group ul { display: flex; flex-wrap: wrap; gap: var(--sp-1) var(--sp-2); margin: 0; padding: 0;
  list-style: none; }
.group a { display: inline-block; padding: var(--sp-1) var(--sp-2); border: 1px solid var(--line);
  border-radius: var(--r-1); background: var(--surface); font-size: var(--fs-sm);
  text-decoration: none; color: var(--text-2); }
.group a:hover { border-color: var(--line-strong); color: var(--text); }
.group a[aria-current="page"] { border-color: var(--accent); background: var(--accent-soft);
  color: var(--text); font-weight: 500; }
.count { margin: var(--sp-4) 0 var(--sp-2); font-size: var(--fs-sm); color: var(--text-2);
  font-variant-numeric: tabular-nums; }
table { width: 100%; border-collapse: collapse; font-size: var(--fs-sm); }
th { text-align: left; font-weight: 500; color: var(--text-2); background: var(--sunken);
  padding: var(--sp-2) var(--sp-3); border-bottom: 1px solid var(--line); }
td { padding: var(--sp-3); border-bottom: 1px solid var(--line); vertical-align: baseline; }
td.title a { font-size: var(--fs-md); font-weight: 500; }
td.title .claim { display: block; margin-top: var(--sp-1); color: var(--text-2);
  max-width: 60ch; text-wrap: pretty; }
td.hash, .mono { font-family: var(--font-mono); font-size: var(--fs-xs); color: var(--text-3); }
.badges { display: flex; flex-wrap: wrap; gap: var(--sp-1); align-items: center; }
.badges svg { display: block; max-width: 100%; height: auto; }
.verdict { display: inline-flex; align-items: center; gap: var(--sp-2); white-space: nowrap; }
.dot { width: var(--sp-2); height: var(--sp-2); border-radius: 50%; background: var(--text-3); }
.v-supported .dot { background: var(--up); }
.v-not_supported .dot, .v-refused .dot { background: var(--down); }
.v-inconclusive .dot { background: var(--warn); }
.empty { padding: var(--sp-5) 0; color: var(--text-2); }
.note { margin-top: var(--sp-6); font-size: var(--fs-xs); color: var(--text-3); }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
@media (max-width: 640px) {
  main { padding: var(--sp-5) var(--sp-4); }
  thead { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
  table, tbody, tr, td { display: block; }
  tr { padding: var(--sp-3) 0; border-bottom: 1px solid var(--line); }
  td { border: 0; padding: var(--sp-1) 0; }
  td[data-label]::before { content: attr(data-label); display: block; font-size: var(--fs-xs);
    color: var(--text-3); }
}
"""

_CARD_CSS = """
.vq-reg { margin-top: var(--sp-6); padding-top: var(--sp-4); border-top: 1px solid var(--line); }
.vq-reg h2 { margin: 0 0 var(--sp-3); font-size: var(--fs-lg); font-weight: 600; }
.vq-reg h3 { margin: var(--sp-4) 0 var(--sp-2); font-size: var(--fs-md); font-weight: 600; }
.vq-reg .badges { margin-bottom: var(--sp-2); }
.vq-reg ul { margin: 0; padding-left: var(--sp-5); font-size: var(--fs-sm); color: var(--text-2); }
.vq-reg li { margin: var(--sp-1) 0; max-width: 75ch; }
.vq-reg table { margin-top: var(--sp-2); }
.vq-crumb { margin: 0 0 var(--sp-4); font-size: var(--fs-sm); }
.vq-level { margin-top: var(--sp-3); }
"""


def _w(lang: str) -> dict[str, Any]:
    if lang not in _SITE_WORDS:
        raise RegistryError("lang: vi or en")
    return _SITE_WORDS[lang]


def _svg(level: str, earned: bool, lang: str) -> str:
    return badge_svg(level, earned=earned, lang=lang).strip()


def _repro_text(entry: dict[str, Any], w: dict[str, Any]) -> str:
    counts = entry.get("reproductions") or {}
    match, mismatch = counts.get("match", 0), counts.get("mismatch", 0)
    if not match and not mismatch:
        return escape(w["none"])
    parts = [w["match"].format(n=match)]
    if mismatch:
        parts.append(w["mismatch"].format(n=mismatch))
    return escape(", ".join(parts))


def _page(lang: str, title: str, body: str, *, extra_css: str = "") -> str:
    return (
        "<!doctype html>\n"
        f'<html lang="{lang}"><head><meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(title)}</title>\n"
        f"<style>{_tokens_css()}{_CSS}{extra_css}</style></head>\n"
        f"<body><main>\n{body}\n</main></body></html>\n"
    )


def _value_label(group: str, value: str, lang: str) -> str:
    if group == "verdict":
        return _WORDS[lang][value]
    if group == "badge":
        return _w(lang)["rule_level"][value]
    return value


def _filter_groups(entries: Sequence[dict[str, Any]]) -> list[tuple[str, list[str]]]:
    kinds = sorted({e["kind"] for e in entries})
    verdicts = sorted({e["verdict"] for e in entries})
    badges = [lv for lv in LEVELS if any(lv in e["badges"] for e in entries)]
    return [("kind", kinds), ("verdict", verdicts), ("badge", badges)]


def _filter_nav(
    entries: Sequence[dict[str, Any]], lang: str, up: str, current: tuple[str, str] | None
) -> str:
    w = _w(lang)
    rows = []
    for group, values in _filter_groups(entries):
        if not values:
            continue
        label = {"kind": w["kind"], "verdict": w["verdict"], "badge": w["badge"]}[group]
        items = []
        for value in values:
            text = _value_label(group, value, lang)
            here = ' aria-current="page"' if current == (group, value) else ""
            items.append(
                f'<li><a href="{up}by/{group}-{escape(value)}.html"{here}>{escape(text)}</a></li>'
            )
        rows.append(
            f'<div class="group"><span class="gl">{escape(label)}</span><ul>{"".join(items)}</ul>'
            "</div>"
        )
    all_here = ' aria-current="page"' if current is None else ""
    head = f'<div class="group"><span class="gl">{escape(w["filters"])}</span><ul><li>'
    head += f'<a href="{up}index.html"{all_here}>{escape(w["all"])}</a></li></ul></div>'
    return f'<nav class="filters" aria-label="{escape(w["filters"])}">{head}{"".join(rows)}</nav>'


def _list_page(
    entries: Sequence[dict[str, Any]],
    shown: Sequence[dict[str, Any]],
    lang: str,
    *,
    up: str,
    current: tuple[str, str] | None,
) -> str:
    w = _w(lang)
    words = _WORDS[lang]
    count = w["count_one"] if len(shown) == 1 else w["count"].format(n=len(shown))
    head = (
        f'<h1>{escape(w["title"])}</h1><p class="lead">{escape(w["lead"])}</p>'
        + _filter_nav(entries, lang, up, current)
        + f'<p class="count">{escape(count)}</p>'
    )
    if not shown:
        return head + f'<p class="empty">{escape(w["empty"])}</p>'
    rows = []
    for e in shown:
        badges = "".join(_svg(lv, True, lang) for lv in LEVELS if lv in e["badges"])
        badges = badges or escape(w["none"])
        rows.append(
            "<tr>"
            f'<td class="title" data-label="{escape(w["card"])}">'
            f'<a href="{up}cards/{escape(e["id"])}.html" lang="{escape(e["lang"])}">'
            f"{escape(e['title'])}</a>"
            f'<span class="claim" lang="{escape(e["lang"])}">{escape(e["claim"])}</span></td>'
            f'<td data-label="{escape(w["kind"])}">{escape(e["kind"])}</td>'
            f'<td data-label="{escape(w["verdict"])}"><span class="verdict v-{e["verdict"]}">'
            f'<span class="dot" aria-hidden="true"></span>{escape(words[e["verdict"]])}'
            "</span></td>"
            f'<td data-label="{escape(w["badges"])}"><div class="badges">{badges}</div></td>'
            f'<td data-label="{escape(w["repro"])}">{_repro_text(e, w)}</td>'
            f'<td class="hash" data-label="{escape(w["result"])}">'
            f"{escape(e['result_sha256'][:12])}</td>"
            "</tr>"
        )
    cols = ("card", "kind", "verdict", "badges", "repro", "result")
    header = "".join(f'<th scope="col">{escape(w[c])}</th>' for c in cols)
    return (
        head
        + f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        + f'<p class="note">{escape(w["disclaimer"])}</p>'
    )


def _card_panel(root: Path, entry: dict[str, Any], card: ResearchCard) -> str:
    w = _w(card.lang)
    outcomes = card_badges(root, card.id)
    parts = [f'<section class="vq-reg"><h2>{escape(w["registry"])}</h2>']
    parts.append('<div class="badges">')
    parts += [_svg(lv, outcomes[lv].earned, card.lang) for lv in LEVELS]
    parts.append("</div>")
    rule_vi = {rule.id: rule.text_vi for rule in RULES}
    for lv in LEVELS:
        if outcomes[lv].earned:
            continue
        parts.append(
            f'<div class="vq-level"><b>{escape(w["rule_level"][lv])}: {escape(w["unmet"])}</b><ul>'
        )
        for reason in outcomes[lv].reasons:
            rid, _, text = reason.partition(": ")
            if card.lang == "vi":
                text = rule_vi[rid]
            text = text.replace("`", "")
            parts.append(f'<li><span class="mono">{escape(rid)}</span> {escape(text)}</li>')
        parts.append("</ul></div>")
    repros = read_reproductions(root, card.id)
    parts.append(f"<h3>{escape(w['repro'])}</h3>")
    if repros:
        parts.append(
            "<table><thead><tr>"
            + "".join(
                f'<th scope="col">{escape(w[k])}</th>' for k in ("who", "when", "method", "outcome")
            )
            + "</tr></thead><tbody>"
        )
        for r in repros:
            outcome = w["matched"] if r["match"] else w["differs"]
            parts.append(
                f'<tr><td data-label="{escape(w["who"])}">{escape(r["by"])}</td>'
                f'<td data-label="{escape(w["when"])}">{escape(r["at"])}</td>'
                f'<td data-label="{escape(w["method"])}">'
                f'<span class="mono">{escape(r["method"])}</span></td>'
                f'<td data-label="{escape(w["outcome"])}">{escape(outcome)}</td></tr>'
            )
        parts.append("</tbody></table>")
    else:
        parts.append(f'<p class="lead">{escape(w["no_repro"])}</p>')
    if entry.get("added_by") or entry.get("added_at"):
        who = entry.get("added_by") or "—"
        when = entry.get("added_at") or "—"
        parts.append(f'<p class="lead">{escape(w["added"].format(who=who, when=when))}</p>')
    parts.append(
        f'<p class="lead"><a href="{escape(card.id)}.json">{escape(w["raw"])}</a></p></section>'
    )
    return "".join(parts)


def _card_page(root: Path, entry: dict[str, Any], card: ResearchCard) -> str:
    w = _w(card.lang)
    html = to_html(card)
    for marker in ("<main>", "</style>", '<p class="note">'):
        if html.count(marker) != 1:
            raise RegistryError(f"card page: render layout changed, {marker!r} not found once")
    crumb = f'<nav class="vq-crumb"><a href="../index.html">{escape(w["back"])}</a></nav>'
    html = html.replace("<main>", f"<main>{crumb}", 1)
    html = html.replace("</style>", f"{_CARD_CSS}{_CARD_TABLE_CSS}</style>", 1)
    html = html.replace('<p class="note">', _card_panel(root, entry, card) + '<p class="note">', 1)
    return html


_CARD_TABLE_CSS = """
.vq-reg table { width: 100%; border-collapse: collapse; font-size: var(--fs-sm); }
.vq-reg th { text-align: left; font-weight: 500; color: var(--text-2); background: var(--sunken);
  padding: var(--sp-2) var(--sp-3); border-bottom: 1px solid var(--line); }
.vq-reg td { padding: var(--sp-2) var(--sp-3); border-bottom: 1px solid var(--line); }
.vq-reg .mono { font-family: var(--font-mono); font-size: var(--fs-xs); color: var(--text-3); }
.vq-reg .badges { display: flex; flex-wrap: wrap; gap: var(--sp-1); }
.vq-reg .lead { margin: var(--sp-2) 0 0; color: var(--text-2); max-width: 75ch; }
@media (max-width: 640px) { .vq-reg thead { position: absolute; width: 1px; height: 1px;
  overflow: hidden; clip: rect(0 0 0 0); } .vq-reg table, .vq-reg tbody, .vq-reg tr,
  .vq-reg td { display: block; } .vq-reg td { border: 0; padding: var(--sp-1) 0; }
  .vq-reg td[data-label]::before { content: attr(data-label); display: block;
  font-size: var(--fs-xs); color: var(--text-3); } .vq-reg tr { padding: var(--sp-2) 0;
  border-bottom: 1px solid var(--line); } }
"""


def build_site(root: Path | str, out: Path | str, *, lang: str = "en") -> list[str]:
    """Write the site into ``out`` and return the relative paths written (sorted).

    ``lang`` sets the language of the index and filter pages; each card page uses the card's own
    language.  Raises :class:`RegistryError` when the registry does not verify.
    """
    root, out = Path(root), Path(out)
    _w(lang)
    problems = verify_registry(root)
    if problems:
        raise RegistryError("registry fails verification: " + "; ".join(problems[:5]))
    entries = list_cards(root)
    title = _w(lang)["title"]
    files: dict[str, str] = {
        "index.html": _page(lang, title, _list_page(entries, entries, lang, up="", current=None))
    }
    for group, values in _filter_groups(entries):
        for value in values:
            shown = [
                e
                for e in entries
                if (e[group] == value if group != "badge" else value in e["badges"])
            ]
            label = _value_label(group, value, lang)
            files[f"by/{group}-{value}.html"] = _page(
                lang,
                f"{_w(lang)['title']}: {label}",
                _list_page(entries, shown, lang, up="../", current=(group, value)),
            )
    for e in entries:
        card = load_registry_card(root, e["id"])
        files[f"cards/{e['id']}.html"] = _card_page(root, e, card)
        files[f"cards/{e['id']}.json"] = (root / "cards" / f"{e['id']}.json").read_text("utf-8")
    for lv in LEVELS:
        for earned in (True, False):
            name = f"badges/{lv}{'' if earned else '-not'}.svg"
            files[name] = badge_svg(lv, earned=earned, lang=lang)
    for rel, text in files.items():
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return sorted(files)
