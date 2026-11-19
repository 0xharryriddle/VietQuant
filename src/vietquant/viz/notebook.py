"""Notebook display: the full dashboard inside a sandboxed ``<iframe srcdoc>``.

Jupyter, VS Code and Colab render ``_repr_html_`` output without executing page scripts
unless the notebook is trusted.  An iframe with ``srcdoc`` and ``sandbox="allow-scripts"``
runs the self-contained dashboard in its own origin, so no trust prompt is needed and the
page cannot touch the notebook DOM.
"""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from pathlib import Path
from typing import Any

from vietquant.viz.dashboard import render_dashboard

__all__ = ["NotebookView", "show"]

_MIN_HEIGHT = 200
_MAX_HEIGHT = 5_000


class NotebookView:
    """A rendered dashboard; displays itself in notebooks and can be saved as HTML."""

    __slots__ = ("height", "html")

    def __init__(self, html: str, height: int) -> None:
        self.html = html
        self.height = height

    def _repr_html_(self) -> str:
        return (
            f'<iframe srcdoc="{escape(self.html, quote=True)}" sandbox="allow-scripts" '
            f'style="width:100%;height:{self.height}px;border:0;background:#07090c" '
            'loading="lazy"></iframe>'
        )

    def save(self, path: str | Path) -> Path:
        """Write the standalone dashboard page (UTF-8) to ``path``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.html, encoding="utf-8")
        return target


def show(payload: Mapping[str, Any], height: int = 720) -> NotebookView:
    """Validate ``payload`` and wrap its dashboard for display in a notebook cell."""
    if isinstance(height, bool) or not isinstance(height, int):
        raise TypeError("height must be an integer number of pixels")
    if not _MIN_HEIGHT <= height <= _MAX_HEIGHT:
        raise ValueError(f"height must be in [{_MIN_HEIGHT}, {_MAX_HEIGHT}]")
    return NotebookView(render_dashboard(payload), height)
