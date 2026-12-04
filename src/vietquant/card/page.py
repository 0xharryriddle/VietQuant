"""Shared parts of the generated HTML pages: head metadata, top navigation, runner labels.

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

from dataclasses import dataclass
from html import escape
from urllib.parse import quote, urljoin

__all__ = [
    "BRAND",
    "DOCS_URL",
    "NAV_CSS",
    "REPO_URL",
    "Docs",
    "cut",
    "docs_links",
    "head_tags",
    "runner_label",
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
