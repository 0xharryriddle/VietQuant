"""``export_bundle``: deterministic bundle, strict audit, PNG engines and animation."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

import pytest

from vietquant.video.animation import component_script
from vietquant.video.player import preview_script
from vietquant.video.render import (
    export_bundle,
)
from vietquant.video.storyboard import Storyboard, VideoError, parse_storyboard


def tiny(
    *, closing: str = "The data ends here.", builds: int = 1, close_seconds: float = 3.5
) -> Storyboard:
    return parse_storyboard(
        {
            "title": "Synthetic index wrap",
            "lang": "en",
            "format": "square",
            "platform": "generic",
            "theme": "dark",
            "as_of": "2026-11-30",
            "fps": 30,
            "sources": [{"id": "syn", "name": "Synthetic data"}],
            "scenes": [
                {
                    "id": "open",
                    "kind": "title",
                    "duration": 4.0,
                    "headline": "Synthetic index wrap",
                    "narration": "A short look at synthetic data.",
                    "builds": builds,
                    "sources": ["syn"],
                },
                {
                    "id": "refs",
                    "kind": "sources",
                    "duration": 3.0,
                    "headline": "Where the data comes from",
                    "data": {"items": ["syn"]},
                    "sources": ["syn"],
                },
                {
                    "id": "close",
                    "kind": "outro",
                    "duration": close_seconds,
                    "headline": "Past data only",
                    "narration": closing,
                    "data": {"disclaimer": "Historical statistics, not investment advice."},
                },
            ],
        }
    )


def manifest_of(path: Path) -> dict[str, Any]:
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def test_bundle_is_deterministic_and_manifest_matches_files(tmp_path: Path) -> None:
    first = export_bundle(tiny(), tmp_path / "a")
    second = export_bundle(tiny(), tmp_path / "b")
    assert (tmp_path / "a" / "manifest.json").read_bytes() == (
        tmp_path / "b" / "manifest.json"
    ).read_bytes()
    assert first.files == second.files
    manifest = manifest_of(tmp_path / "a")
    listed = {f["path"]: f for f in manifest["files"]}
    for name in (
        "storyboard.json",
        "checks.json",
        "captions.srt",
        "captions.vtt",
        "script.md",
        "voiceover.json",
        "timeline.json",
        "preview.html",
        "cover.svg",
        "animation.json",
        "facts.json",
        "sources.json",
    ):
        assert name in listed, name
    for name, entry in listed.items():
        data = (tmp_path / "a" / name).read_bytes()
        assert entry["bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    assert set(first.files) == set(listed) | {"manifest.json"}
    assert manifest["storyboard_sha256"] == tiny().sha256()
    assert manifest["engine"]["png"] == "none"


def test_synthetic_label_is_on_the_cover_and_every_frame(tmp_path: Path) -> None:
    from vietquant.video.brief import example_brief, parse_brief
    from vietquant.video.plan import plan

    storyboard = plan(parse_brief(example_brief("en")))  # synthetic example data
    export_bundle(storyboard, tmp_path)
    pictures = [tmp_path / "cover.svg", *sorted((tmp_path / "frames").glob("*.svg"))]
    assert len(pictures) > 10
    for picture in pictures:
        text = picture.read_text(encoding="utf-8")
        assert "Synthetic data" in text or "Source: Synthetic" in text, picture.name
        assert "Synthetic data \u00b7 Source: Synthetic" not in text, picture.name  # said once


def test_timeline_adds_up_and_voiceover_follows_scenes(tmp_path: Path) -> None:
    storyboard = tiny(builds=3)
    bundle = export_bundle(storyboard, tmp_path, captions="sidecar")
    timeline = json.loads((tmp_path / "timeline.json").read_text())
    frames = timeline["frames"]
    assert sum(f["duration"] for f in frames) == pytest.approx(storyboard.duration, abs=1e-6)
    assert frames[0]["start"] == 0
    for before, after in zip(frames, frames[1:], strict=False):
        assert before["start"] + before["duration"] == pytest.approx(after["start"], abs=1e-6)
    opening = [f for f in frames if f["scene"] == "open"]
    assert [f["build"] for f in opening] == [1, 2, 3]
    assert [f["start"] for f in opening] == [0, 1.0, 2.0]  # 0, 0.25, 0.5 of 4 s
    assert all(f["png"] is None for f in frames)
    voice = json.loads((tmp_path / "voiceover.json").read_text())
    assert [(v["scene"], v["start"], v["duration"]) for v in voice] == [
        ("open", 0, 4.0),
        ("close", 7.0, 3.5),
    ]
    assert voice[0]["text"] == "A short look at synthetic data."
    assert {"spoken"} <= set(voice[0])
    assert (tmp_path / "captions.srt").read_text().startswith("1\n")
    assert (tmp_path / "captions.vtt").read_text().startswith("WEBVTT")
    assert len(bundle.frames) == len(frames)


def test_burned_captions_cut_frames_at_cues(tmp_path: Path) -> None:
    long = "First the index rose. " * 6 + "Then it fell back. " * 6
    storyboard = tiny(closing=long, close_seconds=40)
    export_bundle(storyboard, tmp_path, captions="burned")
    frames = json.loads((tmp_path / "timeline.json").read_text())["frames"]
    closing = [f for f in frames if f["scene"] == "close"]
    assert len([f for f in closing if f["cue"]]) >= 2
    assert sum(f["duration"] for f in frames) == pytest.approx(storyboard.duration, abs=1e-6)
    for f in frames:
        assert (tmp_path / f["file"]).is_file()
    names = [f["file"] for f in frames]
    assert len(names) == len(set(names))


def test_captions_off_writes_no_caption_files(tmp_path: Path) -> None:
    bundle = export_bundle(tiny(), tmp_path, captions="off")
    assert "captions.srt" not in bundle.files and "captions.vtt" not in bundle.files
    assert any("Captions are off" in w for w in bundle.manifest["warnings"])


def test_stdlib_png_frames(tmp_path: Path) -> None:
    bundle = export_bundle(tiny(), tmp_path, png="stdlib", png_scale=0.2, captions="sidecar")
    pngs = sorted(p for p in bundle.files if p.endswith(".png"))
    assert "cover.png" in pngs and len(pngs) == len(bundle.frames) + 1
    data = (tmp_path / pngs[0]).read_bytes()
    assert data.startswith(b"\x89PNG") and struct.unpack(">II", data[16:24]) == (216, 216)
    assert bundle.manifest["engine"]["png"] == "stdlib"
    assert any("stdlib" in w for w in bundle.manifest["warnings"])
    assert not (tmp_path / "encode.sh").exists() and "video.mp4" not in bundle.files


def test_animation_spec_animated_svg_and_component(tmp_path: Path) -> None:
    storyboard = tiny(builds=3)
    bundle = export_bundle(storyboard, tmp_path)
    spec = json.loads((tmp_path / "animation.json").read_text())
    assert spec["duration"] == storyboard.duration and spec["easing"].startswith("cubic-bezier")
    scenes = {s["scene"]: s for s in spec["scenes"]}
    assert [b["at"] for b in scenes["open"]["builds"]] == [0.0, 1.0, 2.0]
    assert scenes["close"]["start"] == 7.0
    for entry in scenes.values():
        for el in entry["elements"]:
            assert 0 <= el["at"] <= entry["duration"] and el["duration"] > 0
            assert el["hold"] >= 0 and el["id"]
        assert entry["animated_svg"] in bundle.files and entry["component"] in bundle.files
        assert (tmp_path / entry["animated_svg"]).read_text().startswith("<svg")
    animated = (tmp_path / scenes["open"]["animated_svg"]).read_text()
    assert "prefers-reduced-motion" in animated and "@keyframes" in animated
    component = (tmp_path / scenes["open"]["component"]).read_text()
    assert "window.vqScene" in component and "vq-spec" in component
    node = shutil.which("node")
    if node:
        script = tmp_path / "component.js"
        script.write_text(component_script(), encoding="utf-8")
        done = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


def test_strict_refuses_advice_and_writes_nothing(tmp_path: Path) -> None:
    bad = tiny(closing="You should buy this index now, it will double.")
    with pytest.raises(VideoError, match="error"):
        export_bundle(bad, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    bundle = export_bundle(bad, tmp_path / "draft", strict=False)
    assert bundle.manifest["checks"]["errors"] >= 1
    assert any(i.severity == "error" for i in bundle.issues)
    checks = json.loads((tmp_path / "draft" / "checks.json").read_text())
    assert checks["summary"]["errors"] == bundle.manifest["checks"]["errors"]


def test_unknown_options_and_missing_tools_are_clear_errors(tmp_path: Path) -> None:
    with pytest.raises(VideoError, match="png: 'svg'"):
        export_bundle(tiny(), tmp_path, png="svg")
    with pytest.raises(VideoError, match="captions: 'loud'"):
        export_bundle(tiny(), tmp_path, captions="loud")
    with pytest.raises(VideoError, match="Chrome not found"):
        export_bundle(tiny(), tmp_path, png="chrome", chrome=tmp_path / "no-chrome")
    assert not list(tmp_path.iterdir())


def test_preview_is_self_contained_and_script_parses(tmp_path: Path) -> None:
    export_bundle(tiny(), tmp_path)
    page = (tmp_path / "preview.html").read_text()
    assert "\\u003csvg" in page and "Synthetic index wrap" in page
    for forbidden in ("http://cdn", "https://", "<link ", "src="):
        assert forbidden not in page.replace("http://www.w3.org", "")
    assert "prefers-reduced-motion" in page and "prefers-color-scheme" in page
    node = shutil.which("node")
    if node:
        script = tmp_path / "player.js"
        script.write_text(preview_script(), encoding="utf-8")
        done = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    "names",
    [
        ("Synthetic daily index closes", "Synthetic newswire"),
        ("Dữ liệu mô phỏng", "Tin giả lập"),
    ],
)
def test_synthetic_portrait_export_fits_and_labels_every_picture(tmp_path: Path, names) -> None:
    import copy
    import re

    from vietquant.video.brief import example_brief, parse_brief
    from vietquant.video.plan import plan

    raw = copy.deepcopy(example_brief("en"))
    raw["format"], raw["platform"] = "portrait", "shorts"
    for source, name in zip(raw["sources"], names, strict=True):
        source["name"] = name
    export_bundle(plan(parse_brief(raw)), tmp_path)  # strict: a footer overflow would raise
    for picture in [tmp_path / "cover.svg", *sorted((tmp_path / "frames").glob("*.svg"))]:
        svg = re.sub(r"<(title|desc)>.*?</\1>", "", picture.read_text(encoding="utf-8"), flags=re.S)
        shown = re.sub(r"<[^>]+>", " ", svg).casefold()
        assert any(w in shown for w in ("synthetic", "mô phỏng", "giả lập")), picture.name


@pytest.mark.parametrize("lang", ["en", "vi"])
@pytest.mark.parametrize(
    ("fmt", "platform"), [("portrait", "shorts"), ("portrait", "tiktok"), ("square", "x")]
)
def test_series_a_session_apart_still_export(tmp_path: Path, lang, fmt, platform) -> None:
    import copy

    from vietquant.video.brief import example_brief, parse_brief
    from vietquant.video.plan import plan

    cases = {"late": ("vn30", slice(1, None)), "early": ("vn30", slice(None, -1))}
    cases["peer"] = (("vnindex", "vn30"), slice(1, None))  # only the peer covers one more day
    for name, (ids, keep) in cases.items():
        raw = copy.deepcopy(example_brief(lang))
        raw["format"], raw["platform"] = fmt, platform
        for series in raw["series"]:
            if series["id"] in ids:
                series["points"] = series["points"][keep]
        storyboard = plan(parse_brief(raw))
        export_bundle(storyboard, tmp_path / name)  # strict
        line = next(s for s in storyboard.scenes if s.kind == "line")
        assert ("2026" in line.data["unit"]) == (name != "peer"), name
        assert ("2026" in line.narration) == (name != "peer"), name


@pytest.mark.parametrize(
    ("lang", "source"),
    [("en", "HOSE closing prices adjusted"), ("vi", "Giá đóng cửa điều chỉnh HOSE")],
)
def test_square_export_with_a_real_and_a_synthetic_source(tmp_path: Path, lang, source) -> None:
    import copy

    from vietquant.video.brief import example_brief, parse_brief
    from vietquant.video.plan import plan

    raw = copy.deepcopy(example_brief(lang))
    raw["format"], raw["platform"] = "square", "x"
    raw["sources"][0]["name"] = source  # the prices are real, the news is synthetic
    export_bundle(plan(parse_brief(raw)), tmp_path)


@pytest.mark.parametrize("template", ["explainer", "deep_dive"])
@pytest.mark.parametrize(("fmt", "platform"), [("portrait", "shorts"), ("square", "x")])
def test_example_long_templates_export_on_narrow_canvases(
    tmp_path: Path, template, fmt, platform
) -> None:
    from vietquant.video.brief import example_brief, parse_brief
    from vietquant.video.plan import plan

    raw = example_brief("en") | {"template": template, "format": fmt, "platform": platform}
    storyboard = plan(parse_brief(raw))
    export_bundle(storyboard, tmp_path)  # strict
    line = next(s for s in storyboard.scenes if s.id == "line")
    assert "numbers on the chart" in line.narration  # what a narrow canvas draws
