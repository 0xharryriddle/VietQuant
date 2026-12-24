"""Templates and article assembly for Studio text.

:func:`render` fills ``{key}`` placeholders from a fact sheet so every number in the text is a
formatted fact; :func:`article_markdown` lays out a Markdown article with a provenance block.
:class:`Draft` is the finished pair of threads and articles that :mod:`vietquant.studio.bundle`
packs.

Honest limits: rendering only guarantees where numbers come from.  Wording is the author's; run
:func:`vietquant.studio.textcheck.finalize_thread` (threads) and the bundle verifier (articles)
for the length, number and compliance gates.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.studio.facts import FactSheet, format_value
from vietquant.studio.textcheck import DISCLAIMER

METHOD_MARKER = "<!-- method -->"
_PLACEHOLDER = re.compile(r"\{\{|\}\}|\{([^{}]*)\}|[{}]")
_METHOD_HEADING = {"vi": "Phương pháp và dữ liệu", "en": "Method and data"}


@dataclass(frozen=True)
class Draft:
    """Finalized content: ``threads`` (lang -> posts) and ``articles`` (lang -> Markdown)."""

    threads: dict[str, list[str]]
    articles: dict[str, str]


def render(template: str, sheet: FactSheet, lang: str) -> str:
    """Fill ``{key}`` (``{key:+}`` signed) from ``sheet``; ``{{``/``}}`` are literal braces.

    An unknown key raises ``KeyError`` naming it; malformed braces raise ``ValueError``.
    """

    def substitute(match: re.Match[str]) -> str:
        token = match.group()
        if token == "{{":
            return "{"
        if token == "}}":
            return "}"
        spec = match.group(1)
        if spec is None:
            raise ValueError(f"unbalanced brace in template: {template!r}")
        key, _, flag = spec.partition(":")
        if flag not in ("", "+"):
            raise ValueError(f"unsupported format spec {flag!r} for {key!r}; use '+' or none")
        return sheet.fmt(key, lang, signed=flag == "+")

    return _PLACEHOLDER.sub(substitute, template)


def _code_version(sheet: FactSheet) -> str:
    version = sheet.provenance.get("code_version")
    if version:
        return str(version)
    try:
        import vietquant

        return str(vietquant.__version__)
    except Exception:
        return "unknown"


#: Notes for whoever publishes a report (images left out, the LLM's trouble).  They stay in
#: ``facts.json``, out of the article.
PUBLISHER_NOTES = ("Images skipped", "LLM (")


def article_markdown(
    sheet: FactSheet,
    lang: str,
    sections: list[tuple[str, str]],
    *,
    charts: Sequence[str] = (),
) -> str:
    """Markdown article: title, as-of date, sections, chart links, method block, disclaimer.

    ``sections`` are ``(heading, body)`` with the body already rendered.  ``charts`` are image
    names (``charts/<name>.png``).  The method block (after :data:`METHOD_MARKER`) copies the
    sheet notes for readers, data hash and code version; the bundle verifier does not
    number-check it.
    """
    if lang not in DISCLAIMER:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    title = sheet.title_vi if lang == "vi" else sheet.title_en
    as_of = format_value(sheet.as_of, "date", lang)
    lines = [f"# {title}", "", f"*{as_of}*", ""]
    for heading, body in sections:
        lines += [f"## {heading}", "", body.strip(), ""]
    for name in charts:
        stem = name[:-4] if name.endswith(".png") else name
        lines += [f"![{stem}](charts/{stem}.png)", ""]
    labels = (
        ("Dữ liệu (sha256)", "Phiên bản mã") if lang == "vi" else ("Data (sha256)", "Code version")
    )
    lines += [METHOD_MARKER, f"## {_METHOD_HEADING[lang]}", ""]
    lines += [f"- {note}" for note in sheet.notes if not note.startswith(PUBLISHER_NOTES)]
    data_hash = sheet.provenance.get("data_sha256")
    if data_hash:
        lines.append(f"- {labels[0]}: `{data_hash}`")
    lines.append(f"- {labels[1]}: `{_code_version(sheet)}`")
    lines += ["", f"> {DISCLAIMER[lang]}", ""]
    return "\n".join(lines)
