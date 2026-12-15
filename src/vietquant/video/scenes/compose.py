"""Compose a scene: dispatch to the scene drawer, balance spare height, wrap the SVG document."""

from __future__ import annotations

from dataclasses import replace
from xml.sax.saxutils import escape

from vietquant.video.design import (
    FONT_SANS,
    Box,
)
from vietquant.video.scenes.alt import scene_alt
from vietquant.video.scenes.events import _draw_news, _draw_sources, _draw_timeline
from vietquant.video.scenes.figures import (
    _draw_callout,
    _draw_compare,
    _draw_cover,
    _draw_kpi,
    _draw_outro,
    _draw_title,
)
from vietquant.video.scenes.line import _draw_line
from vietquant.video.scenes.page import ScenePage, _attr, _clean, _frame, _headline, _n, _Page
from vietquant.video.scenes.tables import _draw_bars, _draw_heatmap, _draw_table
from vietquant.video.storyboard import Scene, Storyboard, VideoError


def cover_svg(storyboard: Storyboard) -> str:
    """Thumbnail: the video title and the key figure (first KPI, else the first numeric fact)."""
    scene = Scene(id="cover", kind="title", duration=1.0, headline=storyboard.title, builds=1)
    page = _Page(storyboard, scene, None, caption_zone=False)
    page.box = _frame(page, None)
    _draw_cover(page, page.box)
    return _document(page, storyboard.title, scene_alt(storyboard, scene))


# --------------------------------------------------------------------------- compose and render

_DRAW = {
    "title": _draw_title,
    "kpi": _draw_kpi,
    "line": _draw_line,
    "bars": _draw_bars,
    "news": _draw_news,
    "timeline": _draw_timeline,
    "table": _draw_table,
    "callout": _draw_callout,
    "compare": _draw_compare,
    "heatmap": _draw_heatmap,
    "sources": _draw_sources,
    "outro": _draw_outro,
}


def _document(p: _Page, title: str, desc: str) -> str:
    cv = p.cv
    levels = sorted({lv for lv, _ in p.items})
    body: list[str] = []
    for lv in levels:
        chunk = [svg for level, svg in p.items if level == lv]
        if lv == 1:
            body.extend(chunk)
        else:
            body.append(f'<g data-build="{lv}">' + "".join(chunk) + "</g>")
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{cv.width}" height="{cv.height}" '
        f'viewBox="0 0 {cv.width} {cv.height}" role="img" xml:lang="{p.lang}">'
        f"<title>{escape(_clean(title))}</title><desc>{escape(_clean(desc))}</desc>"
    )
    group = f'<g font-family="{_attr(FONT_SANS)}" style="font-variant-numeric:tabular-nums">'
    return head + group + "\n".join(body) + "</g></svg>\n"


_BALANCED = ("bars", "news", "timeline", "table", "sources", "heatmap")


def _balance_shift(storyboard: Storyboard, scene: Scene, body: Box) -> float:
    """Downward shift that spreads a top-aligned scene's spare height (build independent)."""
    probe = _Page(storyboard, scene, None)
    probe.box = body
    probe._ymax = 0.0
    _DRAW[scene.kind](probe, body)
    spare = body.y1 - probe._ymax
    return round(min(96.0, spare * 0.35), 2) if spare > 8 else 0.0


def _shift_drawn(page: _Page, n_items: int, n_runs: int, dy: float) -> None:
    """Move everything drawn since ``n_items``/``n_runs`` down by ``dy`` px."""
    grouped: list[tuple[int, str]] = []
    for level, svg in page.items[n_items:]:
        if grouped and grouped[-1][0] == level:
            grouped[-1] = (level, grouped[-1][1] + svg)
        else:
            grouped.append((level, svg))
    page.items[n_items:] = [
        (level, f'<g transform="translate(0 {_n(dy)})">{svg}</g>') for level, svg in grouped
    ]
    for i in range(n_runs, len(page.runs)):
        page.runs[i] = replace(page.runs[i], y=page.runs[i].y + dy)


def compose_scene(
    storyboard: Storyboard,
    scene: Scene,
    *,
    build: int | None = None,
    caption: str | None = None,
) -> ScenePage:
    """Compose one frame: its SVG, text boxes and layout findings."""
    if scene.kind not in _DRAW:
        raise VideoError(f"scene {scene.id}: unknown kind {scene.kind!r}")
    if build is not None and (
        isinstance(build, bool) or not isinstance(build, int) or not 1 <= build <= scene.builds
    ):
        raise VideoError(f"build: {build!r} is not a whole number from 1 to {scene.builds}")
    if caption is not None and not isinstance(caption, str):
        raise VideoError("caption: expected text")
    page = _Page(storyboard, scene, build)
    content = _frame(page, caption)
    page.box = content
    if scene.kind != "title":
        body = _headline(page, content)
        page.box = body
    else:
        body = content
    shift = _balance_shift(storyboard, scene, body) if scene.kind in _BALANCED else 0.0
    n_items, n_runs = len(page.items), len(page.runs)
    _DRAW[scene.kind](page, body)
    if shift:
        _shift_drawn(page, n_items, n_runs, shift)
    title = scene.headline or storyboard.title
    return ScenePage(
        svg=_document(page, title, scene_alt(storyboard, scene)),
        runs=tuple(page.runs),
        issues=tuple(page.issues),
        canvas=page.cv,
        scene=scene,
    )


def render_scene_svg(
    storyboard: Storyboard,
    scene: Scene,
    *,
    build: int | None = None,
    caption: str | None = None,
) -> str:
    """Complete SVG document of ``scene`` at the storyboard's pixel size.

    ``build`` (1 to ``scene.builds``) draws the frame after that reveal step, ``None`` the final
    frame; ``caption`` burns a caption plate into the caption zone of the platform.
    """
    return compose_scene(storyboard, scene, build=build, caption=caption).svg
