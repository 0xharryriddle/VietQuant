"""MCP ``video`` toolset: plan and audit a finance explainer video, look at one frame.

The agent gathers the data and news with its own tools and sends a brief; these tools analyze it,
plan a storyboard, audit the storyboard and draw single frames (PNG image plus SVG and alt text).
Everything is a pure function of the input: no file is written, no network is used and no
trial is recorded.  Writing the bundle (data package, captions, animated scenes, animation
spec, preview) is the ``vietquant video export`` command, which runs where the files should land.

Bounds: a brief or storyboard may be at most 1 MB of JSON; a frame PNG at most 1.3 million pixels
(scale 0.1 to 1 of the canvas; the default fits the canvas to about 0.5 megapixel).
The stdlib rasterizer uses bitmap fonts, so the PNG is a layout proof; the SVG is what Chrome
renders in the final bundle.
"""

from __future__ import annotations

import json
from typing import Any

from vietquant.mcp.registry import ToolOutput, embedded_text, image_block
from vietquant.mcp.tools import (
    _INT,
    _OBJ,
    _READS,
    _STR,
    ResearchSession,
    Tool,
    ToolError,
    _obj,
    _out,
)

__all__ = ["MAX_DOCUMENT_BYTES", "MAX_FRAME_PIXELS", "install"]

MAX_DOCUMENT_BYTES = 1_000_000
MAX_FRAME_PIXELS = 1_300_000
_TARGET_PIXELS = 500_000


def _document(args: dict[str, Any], key: str) -> dict[str, Any]:
    value = args.get(key)
    if not isinstance(value, dict):
        raise ToolError(f"{key}: expected a JSON object")
    try:
        size = len(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError):
        raise ToolError(f"{key}: must be plain JSON without NaN or infinity") from None
    if size > MAX_DOCUMENT_BYTES:
        raise ToolError(f"{key}: {size} characters exceeds the {MAX_DOCUMENT_BYTES} limit")
    return value


def _storyboard(args: dict[str, Any]) -> Any:
    from vietquant.video.storyboard import VideoError, parse_storyboard

    try:
        return parse_storyboard(_document(args, "storyboard"))
    except VideoError as exc:
        raise ToolError(str(exc)) from None


def _brief(args: dict[str, Any]) -> Any:
    from vietquant.video.brief import parse_brief
    from vietquant.video.storyboard import VideoError

    try:
        return parse_brief(_document(args, "brief"))
    except VideoError as exc:
        raise ToolError(str(exc)) from None


def _guarded(call: Any) -> Any:
    from vietquant.video.storyboard import VideoError

    try:
        return call()
    except VideoError as exc:
        raise ToolError(str(exc)) from None


# --------------------------------------------------------------------------- tools


def _schema_tool() -> Tool:
    def handler(args: dict[str, Any]) -> dict[str, Any]:
        which = args.get("which", "brief")
        if which == "brief":
            from vietquant.video.brief import BRIEF_SCHEMA as schema
        elif which == "storyboard":
            from vietquant.video.schema import STORYBOARD_SCHEMA as schema
        else:
            raise ToolError("which: brief or storyboard")
        return {"which": which, "schema": schema}

    return Tool(
        "video_brief_schema",
        "JSON Schema of the video brief or storyboard",
        "Return the JSON Schema of the brief an agent writes for `video_plan` (default) or of "
        "the storyboard `video_check` and `video_frame` read. Write the brief from data and news "
        "you gathered and cited yourself; VietQuant fetches nothing.",
        _obj({"which": {"type": "string", "enum": ["brief", "storyboard"]}}),
        _out({"which": _STR, "schema": _OBJ}, ["which", "schema"]),
        handler,
        {**_READS, "openWorldHint": False},
    )


def _guide_tool() -> Tool:
    def handler(args: dict[str, Any]) -> dict[str, Any]:
        from vietquant.video.guide import guide_text, guide_topics

        topic = args.get("topic")
        text = _guarded(lambda: guide_text(topic))
        return {"topic": topic, "topics": list(guide_topics()), "markdown": text}

    return Tool(
        "video_guide",
        "Workflow guide for making a finance explainer video",
        "Return the Markdown guide for coding agents: gather data, write the brief, analyze, plan, "
        "edit, check, export, voice, retime; the rules (cite sources, numbers only from "
        "facts, no advice, neutral causality) and the design summary. Optional `topic`: workflow, "
        "rules, design, never, commands.",
        _obj({"topic": {"type": "string", "maxLength": 40}}),
        _out(
            {"topic": {"type": ["string", "null"]}, "topics": {"type": "array"}, "markdown": _STR},
            ["markdown"],
        ),
        handler,
        {**_READS, "openWorldHint": False},
    )


def _analyze_tool() -> Tool:
    def handler(args: dict[str, Any]) -> dict[str, Any]:
        from vietquant.mcp.tools import sanitize
        from vietquant.video.analyze import analyze

        brief = _brief(args)
        return sanitize(_guarded(lambda: analyze(brief).to_dict()))

    return Tool(
        "video_analyze",
        "Analyze a video brief into facts and ranked insights",
        "Compute the facts (returns, drawdown, volatility, correlation, news against moves) and "
        "ranked insights of a brief. Descriptive statistics of the past, not advice. Brief at "
        "most 1 MB of JSON; see video_brief_schema.",
        _obj({"brief": {**_OBJ, "description": "the brief; see video_brief_schema"}}, ["brief"]),
        _out({}),
        handler,
        {**_READS, "openWorldHint": False},
    )


def _plan_tool() -> Tool:
    def handler(args: dict[str, Any]) -> dict[str, Any]:
        from vietquant.mcp.tools import sanitize
        from vietquant.video.analyze import analyze
        from vietquant.video.plan import plan

        brief = _brief(args)
        template = args.get("template")
        storyboard = _guarded(lambda: plan(brief, analyze(brief), template=template))
        return sanitize(
            {
                "storyboard": storyboard.to_dict(),
                "duration": storyboard.duration,
                "scenes": [s.id for s in storyboard.scenes],
            }
        )

    return Tool(
        "video_plan",
        "Plan a video storyboard from a brief",
        "Plan typed scenes with headlines, narration, on-screen data and sources from a brief. "
        "Edit the returned storyboard, then audit it with video_check and look at scenes with "
        "video_frame. `template` overrides the brief's (market_wrap, news_brief, explainer, "
        "deep_dive).",
        _obj(
            {
                "brief": {**_OBJ, "description": "the brief; see video_brief_schema"},
                "template": {"type": "string", "maxLength": 40},
            },
            ["brief"],
        ),
        _out(
            {"storyboard": _OBJ, "duration": {"type": "number"}, "scenes": {"type": "array"}},
            ["storyboard"],
        ),
        handler,
        {**_READS, "openWorldHint": False},
    )


def _check_tool() -> Tool:
    def handler(args: dict[str, Any]) -> dict[str, Any]:
        from vietquant.video.checks import check_text
        from vietquant.video.layout import layout_issues

        storyboard = _storyboard(args)
        issues = [*check_text(storyboard), *layout_issues(storyboard)]
        errors = sum(1 for i in issues if i.severity == "error")
        return {
            "ok": errors == 0,
            "errors": errors,
            "warnings": len(issues) - errors,
            "issues": [i.to_dict() for i in issues],
        }

    return Tool(
        "video_check",
        "Audit a storyboard: wording, numbers, reading speed, layout",
        "Audit a storyboard for advice wording, numbers no fact backs, unsourced claims, reading "
        "speed, text fit, contrast and safe zones. `ok` is false when any error remains; errors "
        "block `vietquant video export`, warnings are for you to read.",
        _obj(
            {
                "storyboard": {
                    **_OBJ,
                    "description": "storyboard; see video_brief_schema which=storyboard",
                }
            },
            ["storyboard"],
        ),
        _out(
            {
                "ok": {"type": "boolean"},
                "errors": _INT,
                "warnings": _INT,
                "issues": {"type": "array"},
            },
            ["ok", "issues"],
        ),
        handler,
        {**_READS, "openWorldHint": False},
    )


def _frame_tool() -> Tool:
    def handler(args: dict[str, Any]) -> ToolOutput:
        from vietquant.video.scenes import render_scene_svg, scene_alt
        from vietquant.viz.raster import svg_to_png

        storyboard = _storyboard(args)
        scene_id = args.get("scene")
        scene = next((s for s in storyboard.scenes if s.id == scene_id), None)
        if scene is None:
            ids = ", ".join(s.id for s in storyboard.scenes)
            raise ToolError(f"scene: {scene_id!r} is not one of {ids}")
        build = args.get("build")
        if build is not None and (
            isinstance(build, bool) or not isinstance(build, int) or not 1 <= build <= scene.builds
        ):
            raise ToolError(f"build: whole number from 1 to {scene.builds} for this scene")
        width, height = storyboard.size
        scale = args.get("scale")
        if scale is None:
            scale = min(1.0, (_TARGET_PIXELS / (width * height)) ** 0.5)
        if isinstance(scale, bool) or not isinstance(scale, int | float) or not 0.1 <= scale <= 1:
            raise ToolError("scale: a number from 0.1 to 1")
        if width * height * scale * scale > MAX_FRAME_PIXELS:
            raise ToolError(
                f"scale: {width}x{height} at {scale:g} exceeds {MAX_FRAME_PIXELS} pixels"
            )
        svg = _guarded(
            lambda: render_scene_svg(storyboard, scene, build=build if scene.builds > 1 else None)
        )
        png = svg_to_png(svg, scale=float(scale))
        alt = scene_alt(storyboard, scene)
        suffix = "" if build is None else f"-b{build}"
        uri = f"vietquant://video/frames/{scene.id}{suffix}.svg"
        payload = {
            "scene": scene.id,
            "build": build,
            "alt": alt,
            "width": width,
            "height": height,
            "png_width": round(width * scale),
            "png_height": round(height * scale),
            "uri_svg": uri,
            "engine": "stdlib raster (bitmap fonts); an exported PNG may use Chrome",
        }
        return ToolOutput(
            payload,
            content=(image_block(png), embedded_text(uri, svg, "image/svg+xml")),
            text=f"Frame {scene.id}: {alt}",
        )

    return Tool(
        "video_frame",
        "Draw one scene of a storyboard as PNG and SVG",
        "Draw one scene (optionally one reveal step, `build`, 1-based) as a PNG image, the "
        "SVG source and the alt text, so you can look at the layout before rendering. The PNG "
        "uses the stdlib rasterizer with bitmap fonts at a reduced scale (default about 0.5 "
        "megapixel, at most 1.3); the SVG is the reference.",
        _obj(
            {
                "storyboard": {
                    **_OBJ,
                    "description": "storyboard (video_brief_schema which=storyboard)",
                },
                "scene": {"type": "string", "description": "scene id"},
                "build": {"type": "integer", "minimum": 1, "maximum": 8},
                "scale": {"type": "number", "minimum": 0.1, "maximum": 1},
            },
            ["storyboard", "scene"],
        ),
        _out(
            {"scene": _STR, "alt": _STR, "png_width": _INT, "png_height": _INT, "uri_svg": _STR},
            ["scene", "alt"],
        ),
        handler,
        {**_READS, "openWorldHint": False},
    )


def install(session: ResearchSession) -> None:
    """Register the video tools on ``session``."""
    for tool in (
        _schema_tool(),
        _guide_tool(),
        _analyze_tool(),
        _plan_tool(),
        _check_tool(),
        _frame_tool(),
    ):
        session.add_tool(tool)
