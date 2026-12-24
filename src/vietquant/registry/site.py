"""Build a static, self-contained website from a registry directory.

The site is plain HTML and CSS: no scripts, no network, no build tool, so it can be served by
GitHub Pages or opened from disk.  Filters by kind, verdict and badge are real pages (``by/…``)
linked from every list, which keeps them working without JavaScript.  Each card page is
:func:`vietquant.card.to_html` with a registry panel added (badges with the reason for every
rule not met, what was checked and what was not, and the reproductions on record).  Styles reuse
the tokens of ``viz/assets/dashboard.css`` (``docs/design.md``): both themes, 390 px wide and up.

The pages show badges under the current badge policy (:data:`vietquant.card.badge.POLICY`),
recomputed from the cards and reproductions when the site is built.  ``index.json`` is not
rewritten: an index sealed under an older policy keeps its bytes and verifies under that policy.

One tree is built per language: it lists and writes the cards of its own language, plus the
benchmark cards, which exist once (in English) and appear in both.  The two versions of a recipe
are paired by their ``recipe:<slug>`` tag and link to each other.  The convention is the English
tree at the site root and the Vietnamese tree in its ``vi/`` subdirectory, so the language links
are relative: build ``--lang en`` into ``DIR`` and ``--lang vi`` into ``DIR/vi``.

Every page carries a top navigation (the VietQuant brand, the registry, the other language),
a branded title, a meta description and a favicon.  With ``base_url`` (the absolute URL of the
English tree) the pages also carry canonical and ``hreflang`` links and ``og:url``; without it no
absolute URL is written except the brand link to the project on GitHub.

The site is built only from a registry that passes :func:`verify_registry`, and the same
registry always produces the same bytes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

from vietquant.card.badge import LEVELS, POLICY, RULES, Assessment, badge_svg
from vietquant.card.model import VERDICTS, ResearchCard
from vietquant.card.page import NAV_CSS, Docs, cut, docs_links, head_tags, tokens_css, top_nav
from vietquant.card.render import _WORDS, to_html
from vietquant.registry.store import (
    RegistryError,
    card_report,
    list_cards,
    load_registry_card,
    read_reproductions,
    verify_registry,
)

__all__ = ["build_site"]

_SITE_WORDS = {
    "en": {
        "title": "Research registry",
        "brand_title": "Research registry · VietQuant",
        "card_suffix": "VietQuant research registry",
        "lead": "Sealed Research Cards. Each was re-hashed when this site was built. "
        "A badge reports what was checked mechanically, not whether the claim is true or the "
        "method is right.",
        "description": "{n} sealed research cards with verdicts and badges that state what was "
        "checked.",
        "description_one": "1 sealed research card with a verdict and badges that state what "
        "was checked.",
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
        "none": "No badge yet",
        "not_reproduced": "Not yet reproduced",
        "empty": "No card matches this filter.",
        "match": "{n} matched",
        "mismatch": "{n} mismatched",
        "registry": "Registry",
        "leaderboard": "Leaderboard",
        "other_lang": "Tiếng Việt",
        "nav": "VietQuant",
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
        "checks": "What was checked",
        "check_hashes": "Hashes: both verify. This does not authenticate the author or rule out "
        "editing and resealing.",
        "check_replay": "Rerun: the recorded command is one that vietquant card reproduce "
        "reruns (it was parsed, not run).",
        "check_no_replay": "Rerun: vietquant card reproduce cannot rerun the recorded command.",
        "check_claim_none": "Claim: not checked; its wording follows no phrasing VietQuant checks.",
        "check_claim_some": "Claim: {n} figure(s) or phrase(s) agree with the card; the rest of "
        "the wording is not checked.",
        "check_claim_bad": "Claim: contradicts the card's own figures or verdict.",
        "check_evidence": "Evidence: no contradiction between the trial count, its budget, the "
        "eligibility, audit coverage and the verdict.",
        "check_evidence_bad": "Evidence: contradicts itself (more trials than the budget, "
        "inconsistent look-ahead coverage, or a supported verdict with blocked eligibility).",
        "check_lockbox": "Lockbox: {state}, as the card itself reports.",
        "lockbox_states": {"not_used": "not used", "opened": "opened", "sealed": "kept sealed"},
        "rule_level": {
            "verified": "Checked",
            "reproduced": "Reproduced",
            "lockbox": "Lockbox",
        },
        "kinds": {
            "ask": "Questions",
            "backtest": "Backtests",
            "study": "Studies",
            "search": "Parameter searches",
            "factor": "Factors",
            "portfolio": "Portfolios",
            "event_study": "Event studies",
            "fund": "Funds",
            "video": "Videos",
            "training": "Training data",
            "bench": "Benchmarks",
            "recipe": "Recipes",
            "feed": "Feeds",
        },
        "legend_title": "How to read the verdicts",
        "legend": {
            "supported": "the pre-stated test passed.",
            "not_supported": "the test was run and failed its own rule.",
            "inconclusive": "too little data to decide.",
            "descriptive": "reports facts, no hypothesis tested.",
            "refused": "the question was declined and no test was run.",
        },
        "legend_rule": "How a verdict is decided",
        "legend_badges": "What the badges check",
        "disclaimer": "Statistics on historical or simulated data, not investment advice.",
    },
    "vi": {
        "title": "Kho nghiên cứu",
        "brand_title": "Kho nghiên cứu · VietQuant",
        "card_suffix": "Kho nghiên cứu VietQuant",
        "lead": "Các Thẻ nghiên cứu đã niêm phong. Mỗi thẻ được băm lại khi dựng trang này. "
        "Huy hiệu cho biết điều gì đã được kiểm tra một cách máy móc, không cho biết phát biểu có "
        "đúng hay phương pháp có đúng hay không.",
        "description": "{n} thẻ nghiên cứu đã niêm phong, kèm kết luận và huy hiệu cho biết điều "
        "gì đã được kiểm tra.",
        "description_one": "1 thẻ nghiên cứu đã niêm phong, kèm kết luận và huy hiệu cho biết "
        "điều gì đã được kiểm tra.",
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
        "none": "Chưa có huy hiệu",
        "not_reproduced": "Chưa tái lập",
        "empty": "Không có thẻ nào khớp bộ lọc này.",
        "match": "{n} khớp",
        "mismatch": "{n} lệch",
        "registry": "Kho nghiên cứu",
        "leaderboard": "Bảng xếp hạng",
        "other_lang": "English",
        "nav": "VietQuant",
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
        "checks": "Đã kiểm tra những gì",
        "check_hashes": "Mã băm: cả hai đều khớp. Điều này không xác thực tác giả và không loại "
        "trừ việc sửa rồi niêm phong lại.",
        "check_replay": "Chạy lại: lệnh đã ghi là lệnh vietquant card reproduce chạy lại được "
        "(lệnh chỉ được phân tích, không được chạy).",
        "check_no_replay": "Chạy lại: vietquant card reproduce không chạy lại được lệnh đã ghi.",
        "check_claim_none": "Phát biểu: chưa kiểm tra; câu chữ không theo mẫu nào VietQuant "
        "kiểm được.",
        "check_claim_some": "Phát biểu: {n} con số hoặc cụm từ khớp với thẻ; phần câu chữ còn lại "
        "không được kiểm tra.",
        "check_claim_bad": "Phát biểu: mâu thuẫn với chính số liệu hoặc kết luận của thẻ.",
        "check_evidence": "Bằng chứng: số lần thử, ngân sách thử, điều kiện diễn giải, phạm vi "
        "kiểm tra nhìn trước và kết luận không mâu thuẫn nhau.",
        "check_evidence_bad": "Bằng chứng: tự mâu thuẫn (số lần thử vượt ngân sách, phạm vi kiểm "
        "tra nhìn trước không nhất quán, hoặc kết luận được ủng hộ khi điều kiện diễn giải "
        "bị chặn).",
        "check_lockbox": "Lockbox: {state}, theo thẻ tự báo.",
        "lockbox_states": {"not_used": "không dùng", "opened": "đã mở", "sealed": "vẫn niêm phong"},
        "rule_level": {
            "verified": "Đã kiểm tra",
            "reproduced": "Đã tái lập",
            "lockbox": "Hộp khóa (lockbox)",
        },
        "kinds": {
            "ask": "Câu hỏi",
            "backtest": "Backtest",
            "study": "Nghiên cứu",
            "search": "Tìm kiếm tham số",
            "factor": "Yếu tố",
            "portfolio": "Danh mục",
            "event_study": "Nghiên cứu sự kiện",
            "fund": "Quỹ",
            "video": "Video",
            "training": "Dữ liệu huấn luyện",
            "bench": "Đánh giá mô hình",
            "recipe": "Công thức",
            "feed": "Nguồn tin",
        },
        "legend_title": "Cách đọc kết luận",
        "legend": {
            "supported": "kiểm định nêu trước đã đạt.",
            "not_supported": "đã kiểm định và không đạt quy tắc của chính nó.",
            "inconclusive": "dữ liệu quá ít để kết luận.",
            "descriptive": "chỉ báo cáo số liệu, không kiểm định giả thuyết.",
            "refused": "câu hỏi bị từ chối và không có kiểm định nào được chạy.",
        },
        "legend_rule": "Kết luận được quyết định thế nào",
        "legend_badges": "Huy hiệu kiểm tra điều gì",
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

_LIST_CSS = """
.legend { margin: var(--sp-5) 0 0; padding: var(--sp-4); background: var(--surface);
  border: 1px solid var(--line); border-radius: var(--r-2); }
.legend h2 { margin: 0 0 var(--sp-3); font-size: var(--fs-md); font-weight: 600; }
.legend dl { display: grid; grid-template-columns: max-content 1fr; gap: var(--sp-2) var(--sp-4);
  margin: 0; font-size: var(--fs-sm); }
.legend dt { margin: 0; }
.legend dd { margin: 0; color: var(--text-2); }
.legend .verdict { gap: var(--sp-2); }
.legend p { margin: var(--sp-3) 0 0; font-size: var(--fs-sm); color: var(--text-2); }
.legend p a + a { margin-left: var(--sp-4); }
td.hash { white-space: nowrap; }
td .nobadge { color: var(--text-3); }
@media (max-width: 640px) { .legend dl { grid-template-columns: 1fr; gap: var(--sp-1); }
  .legend dd { margin-bottom: var(--sp-2); }
  td.hash { white-space: normal; overflow-wrap: anywhere; } }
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


@dataclass(frozen=True)
class _Tree:
    """What one language tree needs to render any of its pages."""

    lang: str
    docs: Docs
    base_url: str | None  # absolute URL of the English tree, with a trailing slash
    leaderboard_url: str | None
    entries: tuple[dict[str, Any], ...]  # the cards of this tree
    pairs: dict[str, dict[str, str]]  # recipe slug -> {lang: card id}

    @property
    def w(self) -> dict[str, Any]:
        return _w(self.lang)

    @property
    def other(self) -> str:
        return "vi" if self.lang == "en" else "en"

    def root_url(self, lang: str) -> str | None:
        """Absolute URL of the tree of ``lang`` (English at ``base_url``, Vietnamese in vi/)."""
        if self.base_url is None:
            return None
        return self.base_url + ("vi/" if lang == "vi" else "")

    def other_href(self, up: str, rel: str) -> str:
        """Relative link from a page ``up`` levels deep into the other tree at ``rel``."""
        return f"{up}{'vi/' if self.lang == 'en' else '../'}{rel}"

    def outside(self, up: str) -> str | None:
        """The leaderboard link as seen from a page ``up`` levels deep."""
        url = self.leaderboard_url
        if not url:
            return None
        return url if "://" in url or url.startswith(("/", "#")) else up + url


def _w(lang: str) -> dict[str, Any]:
    if lang not in _SITE_WORDS:
        raise RegistryError("lang: vi or en")
    return _SITE_WORDS[lang]


def _svg(level: str, earned: bool, lang: str) -> str:
    return badge_svg(level, earned=earned, lang=lang).strip()


def _slug(entry: dict[str, Any]) -> str | None:
    return next((t[7:] for t in entry.get("tags", ()) if t.startswith("recipe:")), None)


def _repro_text(entry: dict[str, Any], w: dict[str, Any]) -> str:
    counts = entry.get("reproductions") or {}
    match, mismatch = counts.get("match", 0), counts.get("mismatch", 0)
    if not match and not mismatch:
        return escape(w["not_reproduced"])
    parts = [w["match"].format(n=match)]
    if mismatch:
        parts.append(w["mismatch"].format(n=mismatch))
    return escape(", ".join(parts))


def _page(tree: _Tree, head: str, nav: str, body: str, *, extra_css: str = "") -> str:
    return (
        "<!doctype html>\n"
        f'<html lang="{tree.lang}"><head>{head}\n'
        f"<style>{tokens_css()}{_CSS}{_LIST_CSS}{NAV_CSS}{extra_css}</style></head>\n"
        f"<body><main>\n{nav}\n{body}\n</main></body></html>\n"
    )


def _head(
    tree: _Tree,
    *,
    title: str,
    description: str,
    rel: str,
    canonical_lang: str | None = None,
    alternates: dict[str, str] | None = None,
) -> str:
    """Head tags of the page at ``rel`` in this tree.  ``canonical_lang`` names the tree that
    holds the canonical copy (default: this one); ``alternates`` maps a language to the
    relative path of the same page in that language's tree."""
    canonical = None
    links: tuple[tuple[str, str], ...] = ()
    if tree.base_url is not None:
        canonical = f"{tree.root_url(canonical_lang or tree.lang)}{rel}"
        links = tuple(
            (lang, f"{tree.root_url(lang)}{path}") for lang, path in (alternates or {}).items()
        )
    return head_tags(
        lang=tree.lang,
        title=title,
        description=description,
        docs=tree.docs,
        canonical=canonical,
        alternates=links,
    )


def _nav(
    tree: _Tree, *, up: str, here: str | None, switch: str, registry_href: str | None = None
) -> str:
    """Top navigation: VietQuant › Registry [› ``here``], then Leaderboard and the language
    switch (``switch`` is the relative link to the other tree)."""
    w = tree.w
    registry_href = registry_href if registry_href is not None else f"{up}index.html"
    trail: tuple[tuple[str, str | None], ...] = (
        ((w["title"], registry_href), (here, None)) if here else ((w["title"], None),)
    )
    links: list[tuple[str, str, str | None]] = []
    board = tree.outside(up)
    if board:
        links.append((w["leaderboard"], board, None))
    links.append((w["other_lang"], switch, tree.other))
    return top_nav(docs=tree.docs, trail=trail, links=tuple(links), label=w["nav"])


def _value_label(group: str, value: str, lang: str) -> str:
    w = _w(lang)
    if group == "verdict":
        return _WORDS[lang][value]
    if group == "badge":
        return w["rule_level"][value]
    return w["kinds"].get(value, value)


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


def _legend(tree: _Tree) -> str:
    """What each verdict means, with links to the pages that explain how it is decided."""
    w = tree.w
    present = {e["verdict"] for e in tree.entries}
    rows = "".join(
        f'<dt><span class="verdict v-{v}"><span class="dot" aria-hidden="true"></span>'
        f"{escape(_WORDS[tree.lang][v])}</span></dt><dd>{escape(w['legend'][v])}</dd>"
        for v in VERDICTS
        if v in present or v != "refused"
    )
    return (
        f'<section class="legend" aria-labelledby="legend-title">'
        f'<h2 id="legend-title">{escape(w["legend_title"])}</h2><dl>{rows}</dl>'
        f'<p><a href="{escape(tree.docs.page("research-cards"), quote=True)}">'
        f"{escape(w['legend_rule'])}</a>"
        f'<a href="{escape(tree.docs.page("badges"), quote=True)}">{escape(w["legend_badges"])}</a>'
        "</p></section>"
    )


def _list_page(
    tree: _Tree,
    shown: Sequence[dict[str, Any]],
    *,
    up: str,
    current: tuple[str, str] | None,
) -> str:
    lang, w = tree.lang, tree.w
    words = _WORDS[lang]
    count = w["count_one"] if len(shown) == 1 else w["count"].format(n=len(shown))
    head = f'<h1>{escape(w["title"])}</h1><p class="lead">{escape(w["lead"])}</p>'
    if current is None:
        head += _legend(tree)
    head += _filter_nav(tree.entries, lang, up, current) + f'<p class="count">{escape(count)}</p>'
    if not shown:
        return head + f'<p class="empty">{escape(w["empty"])}</p>'
    rows = []
    for e in shown:
        badges = "".join(_svg(lv, True, lang) for lv in LEVELS if lv in e["badges"])
        badges = badges or (
            f'<span class="nobadge" aria-hidden="true" title="{escape(w["none"], quote=True)}">'
            f'—</span><span class="sr">{escape(w["none"])}</span>'
        )
        rows.append(
            "<tr>"
            f'<td class="title" data-label="{escape(w["card"])}">'
            f'<a href="{up}cards/{escape(e["id"])}.html" lang="{escape(e["lang"])}">'
            f"{escape(e['title'])}</a>"
            f'<span class="claim" lang="{escape(e["lang"])}">{escape(e["claim"])}</span></td>'
            f'<td data-label="{escape(w["kind"])}">{escape(_value_label("kind", e["kind"], lang))}'
            "</td>"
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


def _checks(report: Assessment, w: dict[str, Any]) -> str:
    """What was checked and what was not, one line each (``vietquant card check`` in prose)."""
    claim = report.claim
    if claim.contradictions:
        claim_text = w["check_claim_bad"]
    elif claim.checked:
        claim_text = w["check_claim_some"].format(n=len(claim.checked))
    else:
        claim_text = w["check_claim_none"]
    items = [
        w["check_hashes"],
        w["check_replay"] if report.replay_supported else w["check_no_replay"],
        claim_text,
        w["check_evidence_bad"] if report.evidence_contradictions else w["check_evidence"],
        w["check_lockbox"].format(state=w["lockbox_states"].get(report.lockbox, report.lockbox)),
    ]
    rows = "".join(f"<li>{escape(text)}</li>" for text in items)
    return f"<h3>{escape(w['checks'])}</h3><ul>{rows}</ul>"


def _card_panel(root: Path, entry: dict[str, Any], card: ResearchCard) -> str:
    w = _w(card.lang)
    report = card_report(root, card.id)
    outcomes = report.badges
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
            parts.append(f"<li>{escape(text)}</li>")
        parts.append("</ul></div>")
    parts.append(_checks(report, w))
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


def _card_page(tree: _Tree, root: Path, entry: dict[str, Any], card: ResearchCard) -> str:
    w = tree.w
    own = entry["kind"] != "bench"
    slug = _slug(entry) if own else None
    twin = tree.pairs.get(slug, {}).get(tree.other) if slug else None
    if not own:  # a benchmark card has one copy per tree, canonical in the English tree
        twin = card.id
    switch = tree.other_href("../", f"cards/{twin}.html" if twin else "index.html")
    alternates = None
    if twin and own:
        by_lang = {tree.lang: card.id, tree.other: twin}
        alternates = {lang: f"cards/{cid}.html" for lang, cid in by_lang.items()}
    head = _head(
        tree,
        title=f"{card.title} · {w['card_suffix']}",
        description=cut(card.claim),
        rel=f"cards/{card.id}.html",
        canonical_lang=None if own else "en",
        alternates=alternates,
    )
    nav = _nav(tree, up="../", here=card.title, switch=switch)
    return to_html(
        card,
        head=head,
        nav=nav,
        panel=_card_panel(root, entry, card),
        extra_css=_CARD_CSS + _CARD_TABLE_CSS,
    )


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


def _trees(
    entries: Sequence[dict[str, Any]],
    lang: str,
    docs: Docs,
    base_url: str | None,
    board: str | None,
) -> _Tree:
    pairs: dict[str, dict[str, str]] = {}
    for e in entries:
        slug = _slug(e)
        if slug and e["kind"] != "bench":
            pairs.setdefault(slug, {})[e["lang"]] = e["id"]
    own = [e for e in entries if e["lang"] == lang or e["kind"] == "bench"]
    own.sort(key=lambda e: (e["kind"], e["title"].casefold(), e["id"]))
    return _Tree(lang, docs, base_url, board, tuple(own), pairs)


def build_site(
    root: Path | str,
    out: Path | str,
    *,
    lang: str = "en",
    base_url: str | None = None,
    docs_url: str | None = None,
    leaderboard_url: str | None = None,
) -> list[str]:
    """Write the ``lang`` tree of the site into ``out`` and return the relative paths written
    (sorted).

    The tree holds the cards in ``lang`` and the benchmark cards; see the module docstring for
    the layout of the two trees.  ``base_url`` is the absolute URL where the *English* tree is
    hosted (``https://host/registry/``); it adds canonical, ``hreflang`` and ``og:url`` links and
    points the brand link and the favicon at the VietQuant docs.  ``docs_url`` overrides the docs
    location.  ``leaderboard_url`` adds a Leaderboard link to every page (absolute, or relative to
    the tree's ``index.html``).  Raises :class:`RegistryError` when the registry does not verify.
    """
    root, out = Path(root), Path(out)
    _w(lang)
    problems = verify_registry(root)
    if problems:
        raise RegistryError("registry fails verification: " + "; ".join(problems[:5]))
    base = None if base_url is None else base_url.rstrip("/") + "/"
    entries = list_cards(root, policy=POLICY)
    tree = _trees(entries, lang, docs_links(base, docs_url), base, leaderboard_url)
    w = tree.w
    n = len(tree.entries)
    describe = w["description_one"] if n == 1 else w["description"].format(n=n)
    index_alt = {"en": "", "vi": ""}
    files: dict[str, str] = {}

    def listing(
        rel: str,
        shown: Sequence[dict[str, Any]],
        up: str,
        current: tuple[str, str] | None,
        title: str,
        *,
        alt: dict[str, str] | None,
    ) -> None:
        files[rel] = _page(
            tree,
            _head(
                tree,
                title=title,
                description=describe,
                rel="" if rel == "index.html" else rel,
                alternates=alt,
            ),
            _nav(
                tree,
                up=up,
                here=None if current is None else _value_label(*current, lang),
                switch=tree.other_href(up, "index.html"),
            ),
            _list_page(tree, shown, up=up, current=current),
        )

    listing("index.html", tree.entries, "", None, w["brand_title"], alt=index_alt)
    for group, values in _filter_groups(tree.entries):
        for value in values:
            shown = [
                e
                for e in tree.entries
                if (e[group] == value if group != "badge" else value in e["badges"])
            ]
            label = _value_label(group, value, lang)
            listing(
                f"by/{group}-{value}.html",
                shown,
                "../",
                (group, value),
                f"{w['title']}: {label} · VietQuant",
                alt=None,
            )
    for e in tree.entries:
        card = load_registry_card(root, e["id"])
        files[f"cards/{e['id']}.html"] = _card_page(tree, root, e, card)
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
