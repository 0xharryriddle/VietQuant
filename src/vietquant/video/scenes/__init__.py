"""Scene frames for VietQuant videos: one deterministic SVG document per scene and build step.

``render_scene_svg`` draws every scene kind of :data:`vietquant.video.storyboard.SCENE_KINDS`
for all four formats and both themes, on the 12/6-column grid inside the platform safe box and
with the type scale, colours and rules of ``docs/video-design.md``.  ``compose_scene`` returns the
same frame together with its text boxes and layout findings, which
:func:`vietquant.video.layout.layout_issues` audits.  ``scene_alt`` describes a scene in one
factual paragraph and ``cover_svg`` draws a thumbnail with the headline and the key figure.

Elements added at build step *n* carry ``data-build="n"`` so a player can reveal them in turn;
``build=k`` keeps the steps up to *k* and ``None`` draws the final frame.  Only ``rect``,
``line``, ``polyline``, ``polygon``, ``circle``, ``text`` and ``g`` are used (plus ``title`` and
``desc``), no gradients, filters, scripts or ``foreignObject``, so :func:`vietquant.viz.raster.
svg_to_png` can draw a fallback frame; it only has bitmap fonts, so use a browser or ffmpeg with
real fonts for the final render.  Output is byte-identical for equal inputs.

Honest limits: text width is estimated (see :mod:`vietquant.video.layout`), so a fallback font
that is wider than Be Vietnam Pro can wrap differently than planned.  Data a scene cannot draw
honestly raises :class:`~vietquant.video.storyboard.VideoError` naming the field; text that does
not fit is reported as an ``overflow`` issue and never clipped silently.
"""

from __future__ import annotations

from vietquant.video.scenes.alt import scene_alt
from vietquant.video.scenes.compose import compose_scene, cover_svg, render_scene_svg
from vietquant.video.scenes.page import PLATE_OPACITY, ScenePage, caption_probe

__all__ = [
    "PLATE_OPACITY",
    "ScenePage",
    "caption_probe",
    "compose_scene",
    "cover_svg",
    "render_scene_svg",
    "scene_alt",
]
