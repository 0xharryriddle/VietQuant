"""Animation for scenes: animated SVG, embeddable HTML components and a machine-readable spec.

VietQuant does not edit video.  An agent's own tool (Remotion, Motion Canvas, After Effects,
CapCut, ffmpeg run by the agent) needs three things per scene, all derived from the one SVG that
:func:`vietquant.video.scenes.render_scene_svg` draws, whose reveal groups carry
``data-build="n"`` (1-based build step ``n``):

* :func:`animated_svg`: the finished scene with CSS keyframes.  Build ``n`` fades in (and rises
  8 px when its group has no ``transform`` attribute) at the time the timeline gives it; chart
  lines without a dash pattern are drawn left to right (``pathLength="1"`` and a dash offset).
  ``prefers-reduced-motion: reduce`` removes every animation, so the finished picture shows.
* :func:`scene_component`: one self-contained HTML page with that SVG, a JSON copy of the spec
  and ``window.vqScene`` (``seek(seconds)``, ``play()``, ``duration``, ``spec``).  ``?t=1.5`` in
  the URL freezes the scene at 1.5 s, which is how a renderer captures frame by frame.
* :func:`animation_spec`: elements with ids, bounding boxes, appear time, duration, hold and
  easing, plus chart path data and label positions, so the motion can be re-created in any tool.

Bounding boxes are computed from SVG attributes: exact for ``rect``, ``circle``, ``ellipse``,
``line`` and ``polyline``/``polygon``; for ``path`` the box of its points and control points;
for ``text`` an estimate (0.55 em per character), because the width depends on the font.
``transform`` attributes other than ``translate`` are not applied.
"""

from __future__ import annotations

import html
import json
import re
from typing import Any
from xml.etree import ElementTree

from vietquant.video.storyboard import Scene, Storyboard

__all__ = ["EASING", "animated_svg", "animation_spec", "build_start", "scene_component"]

SVG_NS = "http://www.w3.org/2000/svg"
EASING = "cubic-bezier(0.23, 1, 0.32, 1)"
FADE_SECONDS = 0.45
DRAW_SECONDS = 0.6
RISE_PX = 8
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_PATH_TOKEN = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")

ElementTree.register_namespace("", SVG_NS)
ElementTree.register_namespace("xlink", "http://www.w3.org/1999/xlink")

Box = tuple[float, float, float, float]  # x0, y0, x1, y1


def build_start(scene_duration: float, builds: int, step: int) -> float:
    """Seconds into the scene at which build step ``step`` (1-based) appears.

    The last build is on screen by the middle of the scene: step ``k`` of ``n`` appears at
    ``duration * 0.5 * (k - 1) / (n - 1)`` (0, 0.25 and 0.5 of it for three builds).
    """
    if builds <= 1 or step <= 1:
        return 0.0
    return scene_duration * 0.5 * (step - 1) / (builds - 1)


def _local(tag: object) -> str:
    return str(tag).rsplit("}", 1)[-1]


def _num(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    found = _NUM.match(value.strip())
    return float(found.group()) if found else default


def _round(value: float) -> float:
    return round(value, 2)


# --------------------------------------------------------------------------- geometry


def _union(boxes: list[Box]) -> Box | None:
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def _path_points(d: str) -> list[tuple[float, float]]:
    """End points and control points of a path (arc radii and flags are skipped)."""
    tokens = _PATH_TOKEN.findall(d)
    points: list[tuple[float, float]] = []
    command, args = "", []
    x = y = 0.0
    sx = sy = 0.0

    def flush() -> None:
        nonlocal x, y, sx, sy
        c = command
        rel = c.islower()
        upper = c.upper()
        size = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "A": 7, "Z": 0}[
            upper
        ]
        if upper == "Z":
            x, y = sx, sy
            return
        for i in range(0, len(args) - size + 1, size):
            chunk = args[i : i + size]
            ox, oy = (x, y) if rel else (0.0, 0.0)
            if upper == "H":
                x = chunk[0] + (x if rel else 0.0)
                points.append((x, y))
            elif upper == "V":
                y = chunk[0] + (y if rel else 0.0)
                points.append((x, y))
            elif upper == "A":
                x, y = chunk[5] + ox, chunk[6] + oy
                points.append((x, y))
            else:
                for j in range(0, size - 2, 2):
                    points.append((chunk[j] + ox, chunk[j + 1] + oy))
                x, y = chunk[size - 2] + ox, chunk[size - 1] + oy
                points.append((x, y))
            if upper == "M":
                sx, sy = x, y

    for letter, number in tokens:
        if letter:
            if command:
                flush()
            command, args = letter, []
        else:
            args.append(float(number))
    if command:
        flush()
    return points


def _pairs(text: str) -> list[tuple[float, float]]:
    values = [float(v) for v in _NUM.findall(text)]
    return list(zip(values[0::2], values[1::2], strict=False))


def _translate(elem: ElementTree.Element) -> tuple[float, float]:
    found = re.search(
        r"translate\(\s*([-+.\d eE]+?)[\s,]+([-+.\d eE]+?)\s*\)", elem.get("transform", "")
    )
    if found:
        return float(found.group(1)), float(found.group(2))
    single = re.search(r"translate\(\s*([-+.\d eE]+?)\s*\)", elem.get("transform", ""))
    return (float(single.group(1)), 0.0) if single else (0.0, 0.0)


def _text_box(elem: ElementTree.Element) -> Box:
    content = " ".join("".join(elem.itertext()).split())
    size = _num(elem.get("font-size"), 16.0)
    x, y = _num(elem.get("x")), _num(elem.get("y"))
    width = len(content) * size * 0.55
    anchor = elem.get("text-anchor", "start")
    left = x - width if anchor == "end" else x - width / 2 if anchor == "middle" else x
    return (left, y - size * 0.8, left + width, y + size * 0.25)


def _bbox(elem: ElementTree.Element) -> Box | None:
    tag = _local(elem.tag)
    box: Box | None
    if tag == "rect":
        x, y = _num(elem.get("x")), _num(elem.get("y"))
        box = (x, y, x + _num(elem.get("width")), y + _num(elem.get("height")))
    elif tag == "circle":
        cx, cy, r = _num(elem.get("cx")), _num(elem.get("cy")), _num(elem.get("r"))
        box = (cx - r, cy - r, cx + r, cy + r)
    elif tag == "ellipse":
        cx, cy = _num(elem.get("cx")), _num(elem.get("cy"))
        rx, ry = _num(elem.get("rx")), _num(elem.get("ry"))
        box = (cx - rx, cy - ry, cx + rx, cy + ry)
    elif tag == "line":
        x1, y1, x2, y2 = (_num(elem.get(k)) for k in ("x1", "y1", "x2", "y2"))
        box = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    elif tag in ("polyline", "polygon"):
        pts = _pairs(elem.get("points", ""))
        box = _union([(x, y, x, y) for x, y in pts])
    elif tag == "path":
        pts = _path_points(elem.get("d", ""))
        box = _union([(x, y, x, y) for x, y in pts])
    elif tag == "text":
        box = _text_box(elem)
    else:
        box = _union([b for child in elem if (b := _bbox(child)) is not None])
    if box is None:
        return None
    dx, dy = _translate(elem)
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def _rect_list(box: Box | None) -> list[float] | None:
    if box is None:
        return None
    return [_round(box[0]), _round(box[1]), _round(box[2] - box[0]), _round(box[3] - box[1])]


# --------------------------------------------------------------------------- walking


def _is_drawn_line(elem: ElementTree.Element) -> bool:
    return (
        _local(elem.tag) in ("polyline", "path")
        and elem.get("fill", "none") == "none"
        and elem.get("stroke", "none") != "none"
        and not elem.get("stroke-dasharray")
    )


def _label(elem: ElementTree.Element, shift: tuple[float, float]) -> dict[str, Any]:
    return {
        "text": " ".join("".join(elem.itertext()).split()),
        "x": _round(_num(elem.get("x")) + shift[0]),
        "y": _round(_num(elem.get("y")) + shift[1]),
        "anchor": elem.get("text-anchor", "start"),
        "size": _num(elem.get("font-size"), 16.0),
        "weight": elem.get("font-weight", "400"),
        "fill": elem.get("fill", ""),
    }


def _path_entry(
    elem: ElementTree.Element, ident: str, shift: tuple[float, float]
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": ident,
        "tag": _local(elem.tag),
        "stroke": elem.get("stroke", ""),
        "fill": elem.get("fill", ""),
        "draw": _is_drawn_line(elem),
    }
    if shift != (0.0, 0.0):
        entry["translate"] = [shift[0], shift[1]]
    if elem.get("d"):
        entry["d"] = elem.get("d")
    if elem.get("points"):
        entry["points"] = elem.get("points")
    return entry


def _collect(
    elem: ElementTree.Element,
    shift: tuple[float, float],
    labels: list[dict[str, Any]],
    paths: list[dict[str, Any]],
) -> None:
    tag = _local(elem.tag)
    dx, dy = _translate(elem)
    here = (shift[0] + dx, shift[1] + dy)
    if tag == "text":
        labels.append(_label(elem, here))
        return
    if tag in ("path", "polyline", "polygon", "line"):
        paths.append(_path_entry(elem, elem.get("id", ""), here))
    for child in elem:
        _collect(child, here, labels, paths)


def _prepare(svg: str) -> ElementTree.Element:
    """Parse the scene and give every reveal group and line an id (document order)."""
    root = ElementTree.fromstring(svg)
    roots, _ = _reveal_roots(root)
    for index, elem in enumerate(roots, start=1):
        if not elem.get("id"):
            elem.set("id", f"vq-b{_step(elem)}-{index}")
    count = 0
    for node in root.iter():
        if _local(node.tag) in ("path", "polyline", "polygon", "line") and not node.get("id"):
            count += 1
            node.set("id", f"vq-p{count}")
    return root


def _reveal_roots(root: ElementTree.Element) -> tuple[list[ElementTree.Element], list[Any]]:
    """Outermost elements with ``data-build`` and the elements outside any of them."""
    roots: list[ElementTree.Element] = []
    static: list[ElementTree.Element] = []

    def walk(elem: ElementTree.Element) -> None:
        for child in elem:
            if child.get("data-build") is not None:
                roots.append(child)
            elif _local(child.tag) in ("defs", "style", "clipPath", "title", "desc"):
                continue
            elif _local(child.tag) in ("g", "svg"):
                walk(child)
            else:
                static.append(child)

    walk(root)
    return roots, static


def _step(elem: ElementTree.Element) -> int:
    value = elem.get("data-build", "1")
    return max(1, int(_num(value, 1.0)))


# --------------------------------------------------------------------------- spec


def animation_spec(
    storyboard: Storyboard, scene: Scene, svg: str, *, start: float, frames: list[str] | None = None
) -> dict[str, Any]:
    """The machine-readable animation of one scene (see the module docstring).

    ``svg`` is the finished scene (every build drawn); ``start`` is the scene's absolute time.
    Times inside ``builds`` and ``elements`` are seconds from the scene start.
    """
    root = _prepare(svg)
    roots, static = _reveal_roots(root)
    elements: list[dict[str, Any]] = []
    for elem in roots:
        step = min(_step(elem), max(scene.builds, 1))
        labels: list[dict[str, Any]] = []
        paths: list[dict[str, Any]] = []
        _collect(elem, (0.0, 0.0), labels, paths)
        at = round(build_start(scene.duration, scene.builds, step), 3)
        draws = any(p["draw"] for p in paths)
        duration = DRAW_SECONDS if draws else FADE_SECONDS
        elements.append(
            {
                "id": elem.get("id"),
                "tag": _local(elem.tag),
                "build": step,
                "bbox": _rect_list(_bbox(elem)),
                "at": at,
                "duration": duration,
                "hold": round(max(scene.duration - at - duration, 0.0), 3),
                "easing": EASING,
                "effect": "draw" if draws else "fade",
                "rise_px": 0 if elem.get("transform") else RISE_PX,
                "labels": labels,
                "paths": paths,
            }
        )
    static_labels: list[dict[str, Any]] = []
    static_paths: list[dict[str, Any]] = []
    for elem in static:
        _collect(elem, (0.0, 0.0), static_labels, static_paths)
    return {
        "scene": scene.id,
        "kind": scene.kind,
        "start": round(start, 3),
        "duration": scene.duration,
        "builds": [
            {
                "step": k,
                "at": round(build_start(scene.duration, scene.builds, k), 3),
                "elements": [e["id"] for e in elements if e["build"] == k],
            }
            for k in range(1, scene.builds + 1)
        ],
        "elements": elements,
        "static": {"labels": static_labels, "paths": static_paths},
        "frames": frames or [],
    }


# --------------------------------------------------------------------------- animated svg


def animated_svg(storyboard: Storyboard, scene: Scene, svg: str) -> str:
    """The finished scene with CSS keyframes for its build steps (see the module docstring)."""
    root = _prepare(svg)
    roots, _ = _reveal_roots(root)
    for elem in roots:
        for node in elem.iter():
            if _is_drawn_line(node):
                node.set("pathLength", "1")
                node.set("class", (node.get("class", "") + " vq-draw").strip())
        if not elem.get("transform"):
            elem.set("class", (elem.get("class", "") + " vq-rise").strip())
    delays = "".join(
        f'[data-build="{k}"]{{--vq-delay:{build_start(scene.duration, scene.builds, k):.3f}s}}'
        for k in range(1, scene.builds + 1)
    )
    css = (
        f"@keyframes vq-in{{from{{opacity:0}}to{{opacity:1}}}}"
        f"@keyframes vq-rise{{from{{opacity:0;transform:translateY({RISE_PX}px)}}"
        f"to{{opacity:1;transform:none}}}}"
        "@keyframes vq-draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}"
        f"{delays}"
        f"[data-build]{{animation:vq-in {FADE_SECONDS}s {EASING} var(--vq-delay,0s) both}}"
        f".vq-rise{{animation-name:vq-rise}}"
        f".vq-draw{{stroke-dasharray:1;stroke-dashoffset:0;"
        f"animation:vq-draw {DRAW_SECONDS}s {EASING} var(--vq-delay,0s) both}}"
        "@media (prefers-reduced-motion:reduce){[data-build],.vq-draw{animation:none}}"
    )
    style = ElementTree.Element(f"{{{SVG_NS}}}style")
    style.text = css
    root.insert(0, style)
    return ElementTree.tostring(root, encoding="unicode")


# --------------------------------------------------------------------------- component

_COMPONENT_JS = """\
(function(){
"use strict";
var spec=JSON.parse(document.getElementById("vq-spec").textContent);
function all(){return document.getAnimations?document.getAnimations():[]}
function seek(t){all().forEach(function(a){a.pause();a.currentTime=Math.max(0,t)*1000});return t}
function play(){all().forEach(function(a){a.currentTime=0;a.play()})}
window.vqScene={id:spec.scene,duration:spec.duration,spec:spec,seek:seek,play:play};
var q=new URLSearchParams(location.search).get("t");
if(q!==null&&q!==""&&isFinite(Number(q)))seek(Number(q));
})();
"""


def component_script() -> str:
    """The component's JavaScript (for ``node --check``)."""
    return _COMPONENT_JS


def scene_component(
    storyboard: Storyboard, scene: Scene, animated: str, spec: dict[str, Any], *, alt: str
) -> str:
    """One self-contained HTML page for the scene: animated SVG, spec and ``window.vqScene``."""
    width, height = storyboard.size
    data = json.dumps(spec, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return (
        "<!doctype html>\n"
        f'<html lang="{html.escape(storyboard.lang)}">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(scene.headline or scene.id)}</title>\n"
        "<style>html,body{margin:0;height:100%;background:transparent}"
        f"#vq{{width:100vw;height:100vh;aspect-ratio:{width} / {height};overflow:hidden}}"
        "#vq svg{display:block;width:100%;height:100%}</style>\n</head>\n<body>\n"
        f'<div id="vq" role="img" aria-label="{html.escape(alt, quote=True)}">\n'
        f"{animated}\n</div>\n"
        f'<script type="application/json" id="vq-spec">{data}</script>\n'
        f"<script>\n{_COMPONENT_JS}</script>\n</body>\n</html>\n"
    )
