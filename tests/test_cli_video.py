"""``vietquant video …``: exit codes and outputs on tmp files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from vietquant.cli.video import add_video_parser, run_video_command


def run(*argv: str) -> int:
    """Run ``vietquant video ...`` through its own parser (independent of main's wiring)."""
    top = argparse.ArgumentParser(prog="vietquant")
    add_video_parser(top.add_subparsers(dest="command", required=True))
    try:
        args = top.parse_args(["video", *argv])
    except SystemExit as exc:
        return int(exc.code or 0)
    return run_video_command(args)


@pytest.fixture
def brief(tmp_path: Path) -> Path:
    path = tmp_path / "brief.json"
    assert run("example", "--lang", "en", "--out", str(path)) == 0
    return path


@pytest.fixture
def storyboard(tmp_path: Path, brief: Path) -> Path:
    path = tmp_path / "storyboard.json"
    assert run("plan", str(brief), "--out", str(path)) == 0
    return path


def test_schema_and_guide_print(capsys: pytest.CaptureFixture) -> None:
    assert run("schema") == 0
    assert json.loads(capsys.readouterr().out)["type"] == "object"
    assert run("schema", "storyboard") == 0
    assert "scenes" in json.loads(capsys.readouterr().out)["properties"]
    assert run("guide", "rules") == 0
    assert "Cite every source" in capsys.readouterr().out
    assert run("guide", "nonsense") == 2


def test_example_analyze_plan_check(
    tmp_path: Path, brief: Path, storyboard: Path, capsys: pytest.CaptureFixture
) -> None:
    analysis = tmp_path / "analysis.json"
    assert run("analyze", str(brief), "--out", str(analysis)) == 0
    assert isinstance(json.loads(analysis.read_text()), dict)
    assert json.loads(storyboard.read_text())["scenes"]
    capsys.readouterr()
    assert run("check", str(storyboard), "--json") in (0, 1)
    report = json.loads(capsys.readouterr().out)
    assert report["errors"] == sum(1 for i in report["issues"] if i["severity"] == "error")


def test_export_a_brief_and_a_storyboard_without_png(
    tmp_path: Path, brief: Path, storyboard: Path, capsys: pytest.CaptureFixture
) -> None:
    out = tmp_path / "bundle"
    assert run("export", str(brief), "--out", str(out), "--no-strict") == 0
    assert "png engine: none" in capsys.readouterr().out
    manifest = json.loads((out / "manifest.json").read_text())
    assert (out / "analysis.json").is_file() and manifest["video"]["scenes"] >= 3
    again = tmp_path / "again"
    assert run("export", str(storyboard), "--out", str(again), "--no-strict") == 0
    assert not (again / "analysis.json").exists()
    assert (again / "preview.html").is_file()


def test_frame_writes_svg_and_png(tmp_path: Path, storyboard: Path) -> None:
    first = json.loads(storyboard.read_text())["scenes"][0]["id"]
    svg = tmp_path / "f.svg"
    assert run("frame", str(storyboard), first, "--out", str(svg)) == 0
    assert svg.read_text().lstrip().startswith("<svg")
    png = tmp_path / "f.png"
    assert run("frame", str(storyboard), first, "--png", "stdlib", "--out", str(png)) == 0
    assert png.read_bytes().startswith(b"\x89PNG")


def test_retime_changes_scene_durations(tmp_path: Path, storyboard: Path) -> None:
    scenes = json.loads(storyboard.read_text())["scenes"]
    durations = tmp_path / "d.json"
    durations.write_text(json.dumps({scenes[0]["id"]: 12.5}))
    out = tmp_path / "re.json"
    assert run("retime", str(storyboard), str(durations), "--out", str(out)) == 0
    assert json.loads(out.read_text())["scenes"][0]["duration"] >= 12.5


def test_outputs_never_replace_an_input(
    tmp_path: Path, brief: Path, storyboard: Path, capsys: pytest.CaptureFixture
) -> None:
    first = json.loads(storyboard.read_text())["scenes"][0]["id"]
    alias = tmp_path / "alias.json"
    alias.symlink_to(brief)
    saved = brief.read_bytes(), storyboard.read_bytes()
    for argv in (
        ("analyze", str(brief), "--out", str(alias)),
        ("plan", str(brief), "--out", str(brief)),
        ("frame", str(storyboard), first, "--out", str(storyboard)),
        ("export", str(storyboard), "--out", str(tmp_path / "bundle"), "--card", str(storyboard)),
    ):
        assert run(*argv) == 2
        assert "is an input of this command" in capsys.readouterr().err
    assert (brief.read_bytes(), storyboard.read_bytes()) == saved
    # the documented retime workflow writes the storyboard in place
    durations = tmp_path / "d.json"
    durations.write_text(json.dumps({first: 12.5}))
    assert run("retime", str(storyboard), str(durations), "--out", str(storyboard)) == 0
    assert json.loads(storyboard.read_text())["scenes"][0]["duration"] >= 12.5
    assert run("retime", str(storyboard), str(durations), "--out", str(durations)) == 2


def test_bad_input_exits_2(
    tmp_path: Path, brief: Path, storyboard: Path, capsys: pytest.CaptureFixture
) -> None:
    missing = tmp_path / "missing.json"
    garbage = tmp_path / "garbage.json"
    garbage.write_text("{not json")
    capsys.readouterr()
    assert run("analyze", str(missing)) == 2
    assert "vietquant: error:" in capsys.readouterr().err
    assert run("plan", str(garbage)) == 2
    assert "invalid JSON" in capsys.readouterr().err
    assert run("check", str(brief)) == 2  # a brief is not a storyboard
    assert "vietquant video plan" in capsys.readouterr().err
    assert run("frame", str(storyboard), "no-such-scene", "--out", str(tmp_path / "x.svg")) == 2
    capsys.readouterr()
    assert (
        run(
            "export",
            str(storyboard),
            "--out",
            str(tmp_path / "o"),
            "--chrome",
            str(tmp_path / "nope"),
            "--png",
            "chrome",
            "--no-strict",
        )
        == 2
    )
    assert "Chrome not found" in capsys.readouterr().err
    assert run("export", str(storyboard), "--out", str(tmp_path / "o"), "--template", "x") == 2
    bad = json.loads(brief.read_text())
    bad["lang"] = "xx"
    wrong = tmp_path / "bad.json"
    wrong.write_text(json.dumps(bad))
    assert run("analyze", str(wrong)) == 2
