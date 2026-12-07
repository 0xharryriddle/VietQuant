"""Shared parts of the generated HTML pages: head metadata, top navigation, design tokens, tables.

The Research Card page, the registry site and the Evalbench leaderboard are built by separate
generators, and all three are user features (``vietquant registry site`` builds a user's own
registry).  This module holds what they have in common, so the pages carry the same chrome:
a branded title, a meta description, a favicon, Open Graph tags and one top navigation whose
first item is the VietQuant brand.

Absolute URLs appear only when the caller passes ``base_url`` (where the page tree is hosted):
canonical, alternate-language and ``og:url`` links.  Without it every link between the pages is
relative and the favicon is inline, so a site still works when opened from disk.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from html import escape
from importlib import resources
from typing import Any
from urllib.parse import quote, urljoin

__all__ = [
    "BOARD_CSS",
    "BOARD_SCRIPT",
    "BRAND",
    "DOCS_URL",
    "NAV_CSS",
    "REPO_URL",
    "Docs",
    "cut",
    "docs_links",
    "head_tags",
    "interval_html",
    "runner_label",
    "tokens_css",
    "top_nav",
]

BRAND = "VietQuant"
DOCS_URL = "https://0xharryriddle.github.io/VietQuant/"
REPO_URL = "https://github.com/0xharryriddle/VietQuant"

_LOGO = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
    "<rect x='1' y='1' width='30' height='30' rx='6' fill='#155aa7'/>"
    "<path d='M6 22 L12 15 L17 19 L26 9' fill='none' stroke='#ffffff' stroke-width='2.6' "
    "stroke-linecap='round' stroke-linejoin='round'/>"
    "<circle cx='26' cy='9' r='2.2' fill='#ffffff'/></svg>"
)
_INLINE_ICON = "data:image/svg+xml," + quote(_LOGO, safe="")
_LOCALE = {"en": "en_US", "vi": "vi_VN"}

_RUNNERS = {
    "openai": ("OpenAI-compatible endpoint", "Endpoint tương thích OpenAI"),
    "answers": ("Answers file scored offline", "Tệp câu trả lời chấm ngoại tuyến"),
    "first-option": (
        "Baseline: always picks the first option",
        "Mốc so sánh: luôn chọn phương án đầu",
    ),
    "blank": ("Baseline: leaves every item blank", "Mốc so sánh: bỏ trống mọi câu"),
    "oracle": ("Baseline: always answers correctly", "Mốc so sánh: luôn trả lời đúng"),
}


def runner_label(runner: str, lang: str) -> str:
    """What a result file's ``runner`` means, in words; an unknown runner is shown as it is."""
    pair = _RUNNERS.get(runner)
    return pair[0 if lang == "en" else 1] if pair else runner


def cut(text: str, limit: int = 155) -> str:
    """``text`` on one line, at most ``limit`` characters, cut at a word with an ellipsis."""
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    head = flat[: limit - 1]
    space = head.rfind(" ")
    if space > limit // 2:
        head = head[:space]
    return head.rstrip(" ,;:.-") + "…"


@dataclass(frozen=True)
class Docs:
    """Where the project documentation lives.

    ``base`` is the absolute URL of the docs site, or None when none is known; then the brand
    link and the docs links point at the project on GitHub and the favicon is inline.
    """

    base: str | None

    @property
    def home(self) -> str:
        return self.base or REPO_URL

    def page(self, slug: str) -> str:
        """The page ``docs/<slug>.md``, on the docs site or else on GitHub."""
        if self.base:
            return f"{self.base}{slug}/"
        return f"{REPO_URL}/blob/main/docs/{slug}.md"

    @property
    def favicon(self) -> str:
        return urljoin(self.base, "assets/logo.svg") if self.base else _INLINE_ICON


def _slash(url: str) -> str:
    return url if url.endswith("/") else url + "/"


def docs_links(base_url: str | None = None, docs_url: str | None = None) -> Docs:
    """The docs location: ``docs_url`` if given, else the VietQuant docs when the pages are
    published (``base_url`` is set), else none."""
    if docs_url:
        return Docs(_slash(docs_url))
    return Docs(DOCS_URL if base_url else None)


def head_tags(
    *,
    lang: str,
    title: str,
    description: str,
    docs: Docs,
    canonical: str | None = None,
    alternates: tuple[tuple[str, str], ...] = (),
) -> str:
    """The ``<head>`` lines: charset, viewport, title, description, favicon, canonical,
    ``hreflang`` alternates (``(lang, url)`` pairs) and Open Graph / Twitter tags."""
    e = escape
    lines = [
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{e(title)}</title>",
        f'<meta name="description" content="{e(description, quote=True)}">',
        f'<link rel="icon" href="{e(docs.favicon, quote=True)}" type="image/svg+xml">',
    ]
    if canonical:
        lines.append(f'<link rel="canonical" href="{e(canonical, quote=True)}">')
    lines += [
        f'<link rel="alternate" hreflang="{e(code)}" href="{e(url, quote=True)}">'
        for code, url in alternates
    ]
    lines += [
        f'<meta property="og:title" content="{e(title, quote=True)}">',
        f'<meta property="og:description" content="{e(description, quote=True)}">',
        '<meta property="og:type" content="website">',
        f'<meta property="og:site_name" content="{BRAND}">',
        f'<meta property="og:locale" content="{_LOCALE.get(lang, lang)}">',
    ]
    if canonical:
        lines.append(f'<meta property="og:url" content="{e(canonical, quote=True)}">')
    lines.append('<meta name="twitter:card" content="summary">')
    return "\n".join(lines)


def top_nav(
    *,
    docs: Docs,
    trail: tuple[tuple[str, str | None], ...],
    links: tuple[tuple[str, str, str | None], ...] = (),
    label: str = BRAND,
) -> str:
    """The top navigation: the brand (a link to the docs home), then ``trail`` as
    ``(text, href)`` pairs (the last has no href: it is the current page), and on the right
    ``links`` as ``(text, href, language code or None)``."""
    e = escape
    items = [f'<li><a href="{e(docs.home, quote=True)}">{BRAND}</a></li>']
    for i, (text, href) in enumerate(trail):
        if i == len(trail) - 1 and href is None:
            items.append(
                f'<li class="cur" aria-current="page" title="{e(text, quote=True)}">{e(text)}</li>'
            )
        else:
            items.append(f'<li><a href="{e(href or "", quote=True)}">{e(text)}</a></li>')
    right = []
    for text, href, code in links:
        lang_attr = f' hreflang="{code}" lang="{code}"' if code else ""
        right.append(f'<li><a href="{e(href, quote=True)}"{lang_attr}>{e(text)}</a></li>')
    return (
        f'<header class="vq-top"><nav aria-label="{e(label, quote=True)}">'
        f'<ol class="vq-trail">{"".join(items)}</ol>'
        + (f'<ul class="vq-links">{"".join(right)}</ul>' if right else "")
        + "</nav></header>"
    )


NAV_CSS = """
.vq-top { margin: 0 0 var(--sp-5); padding-bottom: var(--sp-3);
  border-bottom: 1px solid var(--line); font-size: var(--fs-sm); }
.vq-top nav { display: flex; flex-wrap: wrap; align-items: baseline;
  justify-content: space-between; gap: var(--sp-1) var(--sp-4); }
.vq-top ol, .vq-top ul { display: flex; margin: 0; padding: 0; list-style: none; min-width: 0; }
.vq-trail { flex: 1 1 24ch; align-items: baseline; }
.vq-trail li { min-width: 0; }
.vq-trail li + li::before { content: "\\203A"; margin: 0 var(--sp-2); color: var(--text-3); }
.vq-trail li:first-child a { font-weight: 600; }
.vq-trail .cur { color: var(--text-2); overflow: hidden; text-overflow: ellipsis;
  white-space: nowrap; }
.vq-links { flex: none; gap: var(--sp-4); }
"""


@lru_cache(maxsize=1)
def tokens_css() -> str:
    """The design tokens of ``viz/assets/dashboard.css`` (``docs/design.md``), for a page's
    ``<style>``."""
    css = resources.files("vietquant.viz").joinpath("assets/dashboard.css").read_text("utf-8")
    return css[: css.index("/* ---- end of tokens ---- */")]


# A leaderboard page: run statement, provenance line, one sortable table with interval bars.
BOARD_CSS = """
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text);
  font: var(--fs-md)/var(--lh-text) var(--font-ui); -webkit-font-smoothing: antialiased; }
main { max-width: calc(var(--sp-7) * 28); margin: 0 auto;
  padding: var(--sp-6) var(--sp-5) var(--sp-7); }
h1 { margin: 0; font-size: var(--fs-xl); font-weight: 600; line-height: var(--lh-title);
  text-wrap: balance; }
h2 { margin: var(--sp-6) 0 var(--sp-3); font-size: var(--fs-lg); font-weight: 600;
  line-height: var(--lh-title); }
.statement { margin: var(--sp-3) 0 0; max-width: 75ch; font-size: var(--fs-lg);
  line-height: var(--lh-text); text-wrap: pretty; font-variant-numeric: tabular-nums; }
.prov { margin: var(--sp-3) 0 0; padding: 0; list-style: none; display: flex; flex-wrap: wrap;
  gap: var(--sp-1) var(--sp-4); font: var(--fs-xs)/var(--lh-text) var(--font-mono);
  color: var(--text-3); }
.about { margin: var(--sp-3) 0 0; max-width: 75ch; font-size: var(--fs-sm); color: var(--text-2);
  text-wrap: pretty; }
a { color: var(--accent); }
a:hover { color: var(--accent-hover); }
a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.table-wrap { margin-top: var(--sp-5); overflow-x: auto; background: var(--surface);
  border: 1px solid var(--line); border-radius: var(--r-2); }
.table-wrap:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: var(--fs-sm);
  font-variant-numeric: tabular-nums; }
th { position: sticky; top: 0; background: var(--sunken); color: var(--text-2); font-weight: 500;
  text-align: left; padding: 0; border-bottom: 1px solid var(--line-strong);
  vertical-align: bottom; }
th.num, td.num { text-align: right; }
th button { all: unset; box-sizing: border-box; display: flex; align-items: flex-end;
  gap: var(--sp-1); width: 100%; min-height: calc(var(--sp-5) + var(--sp-3));
  padding: var(--sp-2); cursor: pointer; color: inherit; font: inherit;
  line-height: var(--lh-title); }
th.num button { flex-direction: row-reverse; justify-content: flex-start; text-align: right; }
th button:hover { background: var(--line); }
th button:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
th .dir { display: inline-block; min-width: var(--sp-3); color: var(--text); }
td { padding: var(--sp-2); border-bottom: 1px solid var(--line); white-space: nowrap;
  vertical-align: baseline; }
tbody tr:last-child td { border-bottom: 0; }
td.model { white-space: normal; min-width: calc(var(--sp-7) * 3);
  max-width: calc(var(--sp-7) * 5); }
td.model .runner { display: block; color: var(--text-3); font-size: var(--fs-xs); }
td.model .flag { display: block; color: var(--warn); font-size: var(--fs-xs); }
td .best { font-weight: 600; }
td .score { display: block; }
td.mono { font-family: var(--font-mono); font-size: var(--fs-xs); color: var(--text-3); }
.interval { display: inline-flex; flex-direction: column; align-items: flex-end;
  gap: var(--sp-1); margin-top: var(--sp-1); }
.interval .ci { color: var(--text-3); font-size: var(--fs-xs); }
.track { position: relative; display: block; width: calc(var(--sp-7) * 2);
  height: var(--sp-2); background: var(--line); border-radius: var(--r-1); overflow: hidden; }
.track i { position: absolute; top: 0; bottom: 0; background: var(--text-3); }
.track b { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px;
  background: var(--text); }
.sticky { position: sticky; left: 0; background: var(--surface); }
th.sticky { background: var(--sunken); z-index: 1; }
ul.plain { margin: 0; padding-left: var(--sp-5); }
ul.plain li { margin: var(--sp-1) 0; max-width: 75ch; text-wrap: pretty; }
@media (max-width: 480px) {
  main { padding: var(--sp-5) var(--sp-4); }
  .statement { font-size: var(--fs-md); }
  td.model { min-width: calc(var(--sp-7) * 3); }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""

# Sorts the first table of the page by the column whose header button was pressed.
BOARD_SCRIPT = """
(function () {
  var table = document.querySelector("table");
  var heads = table.querySelectorAll("th");
  var body = table.tBodies[0];
  function value(row, col, kind) {
    var cell = row.cells[col];
    var raw = cell.getAttribute("data-v");
    return kind === "num" ? parseFloat(raw) : raw.toLowerCase();
  }
  heads.forEach(function (th, col) {
    var button = th.querySelector("button");
    button.addEventListener("click", function () {
      var kind = th.getAttribute("data-kind");
      var next = th.getAttribute("aria-sort") === "descending" ? "ascending" : "descending";
      if (kind === "text" && !th.getAttribute("aria-sort")) next = "ascending";
      heads.forEach(function (h) {
        h.removeAttribute("aria-sort");
        h.querySelector(".dir").textContent = "";
      });
      th.setAttribute("aria-sort", next);
      th.querySelector(".dir").textContent = next === "ascending" ? "\\u25B2" : "\\u25BC";
      var rows = Array.prototype.slice.call(body.rows);
      var sign = next === "ascending" ? 1 : -1;
      rows.sort(function (a, b) {
        var x = value(a, col, kind), y = value(b, col, kind);
        if (x < y) return -sign;
        if (x > y) return sign;
        return a.rowIndex - b.rowIndex;
      });
      rows.forEach(function (r) { body.appendChild(r); });
    });
  });
})();
"""


def interval_html(o: Mapping[str, Any], label: str) -> str:
    """A confidence interval as a bar on a 0 to 100% track with ``label`` beside it.  ``o`` holds
    ``mean``, ``ci_low`` and ``ci_high`` as fractions."""
    lo, hi, mean = o["ci_low"] * 100, o["ci_high"] * 100, o["mean"] * 100
    return (
        f'<span class="interval"><span class="track" aria-hidden="true">'
        f'<i style="left:{lo:.2f}%;width:{max(hi - lo, 0.5):.2f}%"></i>'
        f'<b style="left:{mean:.2f}%"></b></span>'
        f'<span class="ci">{escape(label)}</span>'
        "</span>"
    )
