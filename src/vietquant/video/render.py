"""Export a storyboard as a bundle of assets for an agent's own video tool.

VietQuant does not edit or encode video.  ``export_bundle`` writes everything a tool such as
Remotion, Motion Canvas, After Effects, CapCut or an agent-run ffmpeg needs, in one directory::

    storyboard.json  analysis.json  checks.json  script.md  voiceover.json  sources.json
    captions.srt     captions.vtt   timeline.json animation.json  preview.html
    cover.svg        frames/NN-<scene>-b<k>[-c<m>].svg    (static pictures, optional .png)
    animated/NN-<scene>.svg       (CSS keyframes, honours prefers-reduced-motion)
    components/NN-<scene>.html    (self-contained, ``window.vqScene.seek(seconds)``, ``?t=``)
    manifest.json                 (every file with sha256 and bytes)

Frames and the timeline
-----------------------
Each scene has ``builds`` reveal steps, numbered from 1.  Build ``k`` of ``n`` for a scene of
duration ``D`` appears at ``D * 0.5 * (k - 1) / (n - 1)``: the last build is on screen by the
middle of the scene and the second half is left for reading the finished picture (0, 0.25 and
0.5 of ``D`` for three builds).  With ``captions="burned"`` a frame is also cut at every caption
cue inside the scene, so one file is one picture that stays unchanged for its whole duration:
``-b<k>`` is the build, ``-c<m>`` the 1-based cue of the scene (``-g<m>`` the gap after ``m``
cues).  Frame times are whole milliseconds and always add up to the storyboard duration.

PNG (optional, default none)
----------------------------
``png="chrome"`` screenshots every static SVG in headless Chrome or Chromium at the exact canvas
size (system fonts); ``png="stdlib"`` uses :func:`vietquant.viz.raster.svg_to_png` (bitmap fonts,
coarser typography); ``png="auto"`` picks Chrome when found, else stdlib, and the manifest
records the choice.  Outputs are deterministic: equal storyboards give byte-identical SVG, HTML,
text and manifest files (PNG bytes depend on the engine, whose version the manifest records).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from vietquant.video.animation import EASING, build_start
from vietquant.video.storyboard import Issue, Scene, Storyboard, VideoError

__all__ = [
    "Bundle",
    "FrameRecord",
    "export_bundle",
    "find_chrome",
]

PNG_ENGINES = ("auto", "chrome", "stdlib", "none")
CAPTION_MODES = ("burned", "sidecar", "off")
MAX_WORKERS = 4
CHROME_ENV = "VIETQUANT_CHROME"
_CHROME_PATHS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/snap/bin/chromium",
)
_CHROME_NAMES = (
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
    "chrome",
    "msedge",
)
_STDLIB_WARNING = (
    "PNG frames were drawn by the stdlib rasterizer (bitmap fonts, coarser typography than "
    "Chrome); pass --png chrome for publishable quality."
)
_SCHEMA = "vietquant.video.bundle/2"


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class FrameRecord:
    """One picture on the timeline; times are seconds from the start of the video."""

    name: str  # file stem, e.g. 02-kpi-b1-c1
    scene: str
    build: int
    cue: int | None
    start: float
    duration: float
    caption: str | None = None

    @property
    def svg(self) -> str:
        return f"frames/{self.name}.svg"

    @property
    def png(self) -> str:
        return f"frames/{self.name}.png"


@dataclass(frozen=True)
class Bundle:
    """A rendered bundle: where it is, what it holds and what the audit found."""

    out_dir: Path
    files: tuple[str, ...]  # paths relative to out_dir, sorted
    frames: tuple[FrameRecord, ...]
    manifest: dict[str, Any]
    issues: tuple[Issue, ...] = field(default_factory=tuple)

    def path(self, name: str) -> Path:
        return self.out_dir / name


# --------------------------------------------------------------------------- tools


def _resolve(explicit: str | os.PathLike[str] | None, env: str, tool: str) -> str | None:
    """An explicit path or the env var must work (never silently ignored)."""
    for origin, value in (("the argument", explicit), (f"${env}", os.environ.get(env))):
        if value:
            found = shutil.which(str(value))
            if found is None:
                raise VideoError(
                    f"{tool} not found at {value!r} (from {origin}); install {tool}, fix the "
                    f"path or set ${env}"
                )
            return found
    return None


def _which_any(names: Sequence[str]) -> str | None:
    return next((found for name in names if (found := shutil.which(name))), None)


def find_chrome(explicit: str | os.PathLike[str] | None = None) -> str | None:
    """Path of headless-capable Chrome or Chromium, or None.

    Order: ``explicit``, ``$VIETQUANT_CHROME``, standard macOS/Linux install paths, then PATH
    names.  An explicit or environment value that does not exist raises :class:`VideoError`.
    """
    found = _resolve(explicit, CHROME_ENV, "Chrome")
    if found:
        return found
    for path in _CHROME_PATHS:
        if os.access(path, os.X_OK):
            return path
    return _which_any(_CHROME_NAMES)


def _version(command: Sequence[str]) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    lines = (done.stdout or done.stderr).strip().splitlines()
    return lines[0].strip() if lines else "unknown"


def _need_chrome(explicit: str | os.PathLike[str] | None) -> str:
    path = find_chrome(explicit)
    if path is None:
        raise VideoError(
            "Chrome or Chromium not found: install it, set VIETQUANT_CHROME to its executable, "
            "pass --chrome PATH, or use --png stdlib"
        )
    return path


# --------------------------------------------------------------------------- timeline


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _segments(
    storyboard: Storyboard, cues: Sequence[Any] | None
) -> list[tuple[int, Scene, int, int | None, str | None, int, int, int]]:
    """``(scene index, scene, build, cue, caption, start_ms, end_ms, gap)`` in time order."""
    out: list[tuple[int, Scene, int, int | None, str | None, int, int, int]] = []
    cursor = 0
    for index, scene in enumerate(storyboard.scenes, start=1):
        start, end = cursor, cursor + _ms(scene.duration)
        cursor = end
        builds = [
            start + _ms(build_start(scene.duration, scene.builds, k))
            for k in range(1, scene.builds + 1)
        ]
        spans: list[tuple[int, int, str]] = []
        for cue in cues or ():
            lo, hi = max(_ms(cue.start), start), min(_ms(cue.end), end)
            if hi > lo:
                spans.append((lo, hi, cue.text))
        points = sorted({start, end, *builds, *(p for lo, hi, _ in spans for p in (lo, hi))})
        points = [p for p in points if start <= p <= end]
        previous: tuple[int, int | None] | None = None
        for t0, t1 in zip(points, points[1:], strict=False):
            build = max(k for k, b in enumerate(builds, start=1) if b <= t0)
            cue = next((m for m, (lo, hi, _) in enumerate(spans, 1) if lo <= t0 < hi), None)
            gap = sum(1 for lo, hi, _ in spans if hi <= t0)
            if previous == (build, cue) and out:
                row = out[-1]
                out[-1] = (*row[:6], t1, row[7])
                continue
            previous = (build, cue)
            text = spans[cue - 1][2] if cue else None
            out.append((index, scene, build, cue, text, t0, t1, gap))
    return out


def _frame_name(index: int, scene: Scene, build: int, cue: int | None, gap: int, has_cues: bool):
    name = f"{index:02d}-{scene.id}-b{build}"
    if cue is not None:
        return f"{name}-c{cue}"
    return f"{name}-g{gap}" if has_cues else name


# --------------------------------------------------------------------------- PNG engines


def _png_size(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise VideoError("the PNG engine returned something that is not a PNG")
    return struct.unpack(">II", data[16:24])


def _chrome_png(chrome: str, svg: Path, png: Path, size: tuple[int, int], scale: float) -> None:
    width, height = size
    with tempfile.TemporaryDirectory(prefix="vq-chrome-") as profile:
        command = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--hide-scrollbars",
            "--force-color-profile=srgb",
            f"--force-device-scale-factor={scale:g}",
            f"--window-size={width},{height}",
            f"--user-data-dir={profile}",
            f"--screenshot={png}",
            svg.resolve().as_uri(),
        ]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise VideoError(f"Chrome could not render {svg.name}: {exc}") from exc
    if done.returncode != 0 or not png.is_file():
        tail = "\n".join((done.stderr or "").strip().splitlines()[-3:])
        raise VideoError(f"Chrome failed on {svg.name} (exit {done.returncode}): {tail}")
    want = (round(width * scale), round(height * scale))
    got = _png_size(png.read_bytes())
    if got != want:
        raise VideoError(
            f"Chrome drew {svg.name} at {got[0]}x{got[1]}, expected {want[0]}x{want[1]}"
        )


def _stdlib_png(svg: Path, png: Path, scale: float) -> None:
    from vietquant.viz.raster import svg_to_png

    png.write_bytes(svg_to_png(svg.read_text(encoding="utf-8"), scale=scale))


def _rasterize(
    engine: str,
    jobs: Sequence[tuple[Path, Path]],
    size: tuple[int, int],
    scale: float,
    chrome: str | None,
) -> None:
    if engine == "chrome":
        assert chrome is not None
        workers = max(1, min(MAX_WORKERS, os.cpu_count() or 1, len(jobs)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(lambda j: _chrome_png(chrome, j[0], j[1], size, scale), jobs):
                pass
    else:
        for svg, png in jobs:
            _stdlib_png(svg, png, scale)


# --------------------------------------------------------------------------- text outputs


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _clock(ms: int) -> str:
    total = ms // 1000
    return f"{total // 60:02d}:{total % 60:02d}.{ms % 1000:03d}"


def _svg_texts(svg: str) -> list[str]:
    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError:
        return []
    out: list[str] = []
    for element in root.iter():
        if element.tag.rsplit("}", 1)[-1] == "text":
            text = " ".join("".join(element.itertext()).split())
            if text and (not out or out[-1] != text):
                out.append(text)
    return out


def _script_md(
    storyboard: Storyboard, svgs: Mapping[str, str], alt: Mapping[str, str], issues: Sequence[Issue]
) -> str:
    width, height = storyboard.size
    lines = [
        f"# {storyboard.title}",
        "",
        f"Shooting script. Language {storyboard.lang}, {storyboard.format} {width}×{height}, "
        f"{storyboard.fps} fps, {_clock(_ms(storyboard.duration))[:5]} long, data as of "
        f"{storyboard.as_of.isoformat()}. Statistics, not investment advice.",
        "",
    ]
    cursor = 0
    for number, scene in enumerate(storyboard.scenes, start=1):
        end = cursor + _ms(scene.duration)
        lines += [
            f"## {number}. {scene.headline or scene.kind}",
            "",
            f"- Time: {_clock(cursor)} to {_clock(end)} ({scene.duration:g} s), kind {scene.kind}"
            + (f", {scene.builds} builds" if scene.builds > 1 else ""),
            f"- Narration: {scene.narration or '(none)'}",
        ]
        shown = _svg_texts(svgs[scene.id])
        lines.append("- On screen: " + (" | ".join(shown) if shown else "(nothing)"))
        lines.append(f"- Alt text: {alt.get(scene.id) or '(none)'}")
        names = []
        for sid in scene.sources:
            source = storyboard.source(sid)
            names.append(f"{source.name} ({source.url})" if source.url else source.name)
        lines.append("- Sources: " + ("; ".join(names) if names else "(none)"))
        if scene.notes:
            lines.append(f"- Production notes: {scene.notes}")
        lines.append("")
        cursor = end
    warnings = [i for i in issues if i.severity != "error"]
    if warnings:
        lines += ["## Open warnings", ""]
        lines += [f"- {i.code}{f' ({i.scene})' if i.scene else ''}: {i.message}" for i in warnings]
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inventory(out: Path, names: Sequence[str]) -> list[dict[str, Any]]:
    return [
        {"path": n, "bytes": (out / n).stat().st_size, "sha256": _sha256(out / n)}
        for n in sorted(names)
    ]


def _write_manifest(out: Path, manifest: dict[str, Any], names: Sequence[str]) -> None:
    manifest["files"] = _inventory(out, names)
    (out / "manifest.json").write_text(_dump(manifest), encoding="utf-8")


# --------------------------------------------------------------------------- export


def _error_list(issues: Sequence[Issue]) -> str:
    return "\n".join(
        f"  - [{i.code}]{f' scene {i.scene}:' if i.scene else ''} {i.message}"
        + (f" Fix: {i.fix}" if i.fix else "")
        for i in issues
    )


def _clear(directory: Path, suffixes: Sequence[str]) -> None:
    if directory.is_dir():
        for path in directory.iterdir():
            if path.suffix in suffixes:
                path.unlink()


def export_bundle(
    storyboard: Storyboard,
    out_dir: str | os.PathLike[str],
    *,
    analysis: Any | None = None,
    png: str = "none",
    captions: str = "burned",
    strict: bool = True,
    chrome: str | os.PathLike[str] | None = None,
    png_scale: float = 1.0,
) -> Bundle:
    """Write the bundle described in the module docstring and return it.

    ``strict`` refuses a storyboard with audit errors before anything is written.  ``png`` is
    ``none`` (default), ``stdlib``, ``chrome`` or ``auto``; ``captions`` is ``burned`` (drawn
    into the static frames), ``sidecar`` (only captions.srt/vtt) or ``off``.  ``png_scale``
    scales the PNG files (1 = exact canvas size).
    """
    from vietquant.video import narration
    from vietquant.video.animation import (
        animated_svg,
        animation_spec,
        scene_component,
    )
    from vietquant.video.checks import check_text
    from vietquant.video.layout import layout_issues
    from vietquant.video.player import PreviewFrame, preview_html
    from vietquant.video.scenes import cover_svg, render_scene_svg, scene_alt

    if png not in PNG_ENGINES:
        raise VideoError(f"png: {png!r} is not one of {', '.join(PNG_ENGINES)}")
    if captions not in CAPTION_MODES:
        raise VideoError(f"captions: {captions!r} is not one of {', '.join(CAPTION_MODES)}")
    if not 0.05 <= png_scale <= 4:
        raise VideoError("png_scale: a number from 0.05 to 4")

    issues = [*check_text(storyboard), *layout_issues(storyboard)]
    errors = [i for i in issues if i.severity == "error"]
    if strict and errors:
        raise VideoError(
            f"{len(errors)} error(s) in the storyboard; fix them or export with --no-strict:\n"
            + _error_list(errors)
        )

    chrome_path: str | None = None
    engine = png
    if png == "chrome":
        chrome_path = _need_chrome(chrome)
    elif png == "auto":
        chrome_path = find_chrome(chrome)
        engine = "chrome" if chrome_path else "stdlib"

    out = Path(out_dir)
    for sub in ("frames", "animated", "components"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    _clear(out / "frames", (".svg", ".png"))
    _clear(out / "animated", (".svg",))
    _clear(out / "components", (".html",))
    written: list[str] = []

    def put(name: str, text: str) -> None:
        (out / name).write_text(text, encoding="utf-8")
        written.append(name)

    cues = narration.captions(storyboard) if captions != "off" else []
    alt = {s.id: scene_alt(storyboard, s) for s in storyboard.scenes}
    svg_cache: dict[tuple[str, int, str | None], str] = {}

    def draw(scene: Scene, build: int, caption: str | None) -> str:
        key = (scene.id, build, caption)
        if key not in svg_cache:
            svg_cache[key] = render_scene_svg(
                storyboard, scene, build=build if scene.builds > 1 else None, caption=caption
            )
        return svg_cache[key]

    # ---- static frames
    burned = cues if captions == "burned" else None
    records: list[FrameRecord] = []
    for index, scene, build, cue, text, t0, t1, gap in _segments(storyboard, burned):
        name = _frame_name(index, scene, build, cue, gap, bool(burned))
        records.append(FrameRecord(name, scene.id, build, cue, t0 / 1000, (t1 - t0) / 1000, text))
        put(f"frames/{name}.svg", draw(scene, build, text))
    put("cover.svg", cover_svg(storyboard))

    # ---- caption-free pictures (preview, script) and animation per scene
    preview = [
        PreviewFrame(scene.id, build, t0 / 1000, (t1 - t0) / 1000, draw(scene, build, None))
        for _, scene, build, _, _, t0, t1, _ in _segments(storyboard, None)
    ]
    finished = {s.id: draw(s, s.builds, None) for s in storyboard.scenes}
    scene_specs: list[dict[str, Any]] = []
    cursor = 0.0
    for index, scene in enumerate(storyboard.scenes, start=1):
        stem = f"{index:02d}-{scene.id}"
        spec = animation_spec(
            storyboard,
            scene,
            finished[scene.id],
            start=cursor,
            frames=[r.svg for r in records if r.scene == scene.id],
        )
        animated = animated_svg(storyboard, scene, finished[scene.id])
        spec["animated_svg"] = f"animated/{stem}.svg"
        spec["component"] = f"components/{stem}.html"
        put(spec["animated_svg"], animated)
        put(
            spec["component"],
            scene_component(storyboard, scene, animated, spec, alt=alt[scene.id]),
        )
        scene_specs.append(spec)
        cursor += scene.duration
    width, height = storyboard.size
    put(
        "animation.json",
        _dump(
            {
                "schema": "vietquant.video.animation/1",
                "fps": storyboard.fps,
                "width": width,
                "height": height,
                "duration": storyboard.duration,
                "theme": storyboard.theme,
                "easing": EASING,
                "build_reveal": "build k of n appears at scene duration * 0.5 * (k - 1) / (n - 1)",
                "notes": (
                    "Times are seconds; element times are relative to the scene start. bbox is "
                    "[x, y, width, height] in canvas pixels (text boxes are estimates)."
                ),
                "scenes": scene_specs,
            }
        ),
    )

    # ---- PNG (optional)
    warnings: list[str] = []
    tools: dict[str, str] = {}
    if engine in ("chrome", "stdlib"):
        jobs = [(out / r.svg, out / r.png) for r in records] + [
            (out / "cover.svg", out / "cover.png")
        ]
        _rasterize(engine, jobs, storyboard.size, png_scale, chrome_path)
        written.extend(p.relative_to(out).as_posix() for _, p in jobs)
        if engine == "chrome":
            assert chrome_path is not None
            tools["chrome"] = _version([chrome_path, "--version"])
        else:
            warnings.append(_STDLIB_WARNING)
    if png_scale != 1.0 and engine != "none":
        warnings.append(f"PNG frames are scaled by {png_scale:g}; they are not canvas size.")
    if captions == "off":
        warnings.append("Captions are off: no captions.srt/vtt, nothing burned into frames.")

    # ---- data package
    put("storyboard.json", storyboard.to_json())
    put("facts.json", _dump(storyboard.to_dict()["facts"]))
    put("sources.json", _dump(storyboard.to_dict()["sources"]))
    if analysis is not None:
        put("analysis.json", _dump(analysis.to_dict()))
    summary = {"errors": len(errors), "warnings": sum(1 for i in issues if i.severity != "error")}
    put("checks.json", _dump({"summary": summary, "issues": [i.to_dict() for i in issues]}))
    if captions != "off":
        put("captions.srt", narration.to_srt(cues))
        put("captions.vtt", narration.to_vtt(cues))
    voiceover, cursor = [], 0.0
    for scene in storyboard.scenes:
        if scene.narration.strip():
            voiceover.append(
                {
                    "scene": scene.id,
                    "start": round(cursor, 3),
                    "duration": scene.duration,
                    "text": scene.narration,
                    "spoken": narration.spoken(scene.narration, storyboard.lang),
                }
            )
        cursor += scene.duration
    put("voiceover.json", _dump(voiceover))
    put("script.md", _script_md(storyboard, finished, alt, issues))

    timeline: dict[str, Any] = {
        "fps": storyboard.fps,
        "width": width,
        "height": height,
        "duration": storyboard.duration,
        "build_reveal": "build k of n appears at scene duration * 0.5 * (k - 1) / (n - 1)",
        "scenes": [
            {"id": s["scene"], "start": s["start"], "duration": s["duration"]} for s in scene_specs
        ],
        "frames": [
            {
                "file": r.svg,
                "png": r.png if engine in ("chrome", "stdlib") else None,
                "scene": r.scene,
                "build": r.build,
                "cue": r.cue,
                "start": round(r.start, 3),
                "duration": round(r.duration, 3),
            }
            for r in records
        ],
    }
    put("timeline.json", _dump(timeline))
    put("preview.html", preview_html(storyboard, preview, cues, alt=alt))

    manifest: dict[str, Any] = {
        "schema": _SCHEMA,
        "title": storyboard.title,
        "lang": storyboard.lang,
        "video": {
            "format": storyboard.format,
            "width": width,
            "height": height,
            "fps": storyboard.fps,
            "duration": storyboard.duration,
            "scenes": len(storyboard.scenes),
            "frames": len(records),
            "theme": storyboard.theme,
        },
        "storyboard_sha256": storyboard.sha256(),
        "engine": {"png": engine, "requested": png, "scale": png_scale, "captions": captions},
        "tools": tools,
        "checks": summary,
        "warnings": warnings,
    }
    _write_manifest(out, manifest, written)
    return Bundle(
        out, tuple(sorted([*written, "manifest.json"])), tuple(records), manifest, tuple(issues)
    )
