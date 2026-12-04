"""MkDocs hook: keep links working on the website as they do on GitHub.

The documentation links to repository files outside ``docs/`` (examples, LICENSE, CHANGELOG)
with relative paths, and a few pages use raw HTML (``<img src>``, ``<a href>``) that MkDocs does
not rewrite.  On GitHub both work; on the built site they would 404.  This hook rewrites, per
page and before rendering:

* a link to an existing repository file or folder outside ``docs/`` into its GitHub URL;
* a link to ``docs/README.md`` (not built: the home page includes it) into ``index.md``;
* a raw-HTML ``src``/``href`` to a file inside ``docs/`` into the URL the site serves it at.

It also declares the Vietnamese home page (``vi.md``) as ``<html lang="vi">``: the theme language
is one setting for the whole site, so the page-level language is set after rendering.

Links that resolve to nothing are left alone, so ``mkdocs build --strict`` still reports them.
Registered in ``mkdocs.yml`` under ``hooks``; it runs only when the site is built.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

REPO = "https://github.com/0xharryriddle/VietQuant"
BRANCH = "main"

_MD_LINK = re.compile(r"(!?\[[^\]\n]*\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")
_HTML_ATTR = re.compile(r"""((?:src|href)=")([^"]+)(")""")
_EXTERNAL = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|#|/)", re.IGNORECASE)


def _split(target: str) -> tuple[str, str]:
    path, sep, anchor = target.partition("#")
    return path, (sep + anchor)


def _outside(resolved: str, repo_root: Path) -> str | None:
    """GitHub URL for a path that leaves docs/ and exists in the repository."""
    if not resolved.startswith("../"):
        return None
    rel = posixpath.normpath(resolved[3:])
    if rel.startswith("../"):
        return None
    target = repo_root / rel
    if target.is_file():
        return f"{REPO}/blob/{BRANCH}/{rel}"
    if target.is_dir():
        return f"{REPO}/tree/{BRANCH}/{rel}"
    return None


def _site_relative(dest_url: str, page_url: str) -> str:
    """``dest_url`` (site-relative) as seen from the page served at ``page_url``."""
    base = page_url if page_url.endswith("/") or not page_url else posixpath.dirname(page_url)
    rel = posixpath.relpath(dest_url or ".", base or ".")
    if dest_url.endswith("/") and not rel.endswith("/"):
        rel += "/"
    return rel


def on_page_markdown(markdown, page, config, files):  # noqa: ARG001 - MkDocs hook signature
    docs_dir = Path(config["docs_dir"])
    repo_root = docs_dir.parent
    src_dir = posixpath.dirname(page.file.src_uri)

    def resolve(path: str) -> str:
        return posixpath.normpath(posixpath.join(src_dir, path))

    def markdown_link(match: re.Match[str]) -> str:
        head, target, tail = match.groups()
        if _EXTERNAL.match(target):
            return match.group(0)
        path, anchor = _split(target)
        if not path:
            return match.group(0)
        resolved = resolve(path)
        url = _outside(resolved, repo_root)
        if url:
            return f"{head}{url}{anchor}{tail}"
        if resolved == "README.md":
            return f"{head}{posixpath.relpath('index.md', src_dir or '.')}{anchor}{tail}"
        return match.group(0)

    def html_attr(match: re.Match[str]) -> str:
        head, target, tail = match.groups()
        if _EXTERNAL.match(target):
            return match.group(0)
        path, anchor = _split(target)
        if not path:
            return match.group(0)
        resolved = resolve(path)
        url = _outside(resolved, repo_root)
        if url:
            return f"{head}{url}{anchor}{tail}"
        if resolved == "README.md":
            resolved = "index.md"
        file = files.get_file_from_path(resolved)
        if file is None:
            return match.group(0)
        return f"{head}{_site_relative(file.url, page.url)}{anchor}{tail}"

    markdown = _MD_LINK.sub(markdown_link, markdown)
    return _HTML_ATTR.sub(html_attr, markdown)


def on_post_page(output, page, config):  # noqa: ARG001 - MkDocs hook signature
    if page.file.src_uri == "vi.md":
        return output.replace('<html lang="en"', '<html lang="vi"', 1)
    return output
