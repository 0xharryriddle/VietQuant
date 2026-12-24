"""``vietquant video …``: turn an agent's JSON brief into a finance explainer video bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from vietquant.cli.common import _refuse_input_overwrite

_STAGES = (
    "schema, example, analyze, plan, check, frame, export, retime, guide: "
    "brief -> analysis -> storyboard -> data package, captions, animated scenes, preview"
)


def add_video_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``video`` and its subcommands on the top-level parser."""
    video = commands.add_parser(
        "video",
        help="make a finance/quant video editing kit from a JSON brief (frames, captions)",
        description=(
            "Agents gather market data and news, write a JSON brief, and VietQuant analyzes it "
            f"and produces the video assets. Stages: {_STAGES}. Run `vietquant video guide` for "
            "the workflow. Results are statistics, not investment advice."
        ),
    )
    actions = video.add_subparsers(dest="video_command", required=True)

    schema = actions.add_parser("schema", help="print the JSON Schema of the brief or storyboard")
    schema.add_argument("which", nargs="?", choices=("brief", "storyboard"), default="brief")

    example = actions.add_parser("example", help="print or write a synthetic example brief")
    example.add_argument("--lang", choices=("vi", "en"), default="vi")
    example.add_argument("--out", type=Path, metavar="FILE")

    analyze = actions.add_parser("analyze", help="analyze a brief: facts and ranked insights")
    analyze.add_argument("brief", type=Path)
    analyze.add_argument("--out", type=Path, metavar="FILE")

    plan = actions.add_parser("plan", help="plan a storyboard from a brief")
    plan.add_argument("brief", type=Path)
    plan.add_argument("--template", metavar="NAME", help="override the brief's template")
    plan.add_argument("--out", type=Path, metavar="FILE")

    check = actions.add_parser("check", help="audit a storyboard (wording, numbers, layout)")
    check.add_argument("storyboard", type=Path)
    check.add_argument("--json", action="store_true", help="print the issues as JSON")

    frame = actions.add_parser("frame", help="draw one scene as SVG or PNG")
    frame.add_argument("storyboard", type=Path)
    frame.add_argument("scene", help="scene id")
    frame.add_argument("--build", type=int, metavar="N", help="reveal step (default: complete)")
    frame.add_argument(
        "--png",
        nargs="?",
        const="auto",
        choices=("auto", "chrome", "stdlib"),
        help="write a PNG with this engine instead of SVG (bare flag: auto)",
    )
    frame.add_argument("--chrome", metavar="PATH", help="Chrome or Chromium executable")
    frame.add_argument("--out", type=Path, required=True, metavar="FILE")

    export = actions.add_parser(
        "export",
        help="export the bundle: data package, captions, animated scenes, animation spec, preview",
    )
    export.add_argument("input", type=Path, help="storyboard JSON, or a brief (planned first)")
    export.add_argument("--out", type=Path, required=True, metavar="DIR")
    export.add_argument("--template", metavar="NAME", help="template when INPUT is a brief")
    export.add_argument(
        "--png",
        choices=("none", "auto", "chrome", "stdlib"),
        default="none",
        help="also write a PNG per static frame (default none; auto: Chrome if found, else stdlib)",
    )
    export.add_argument(
        "--captions",
        choices=("burned", "sidecar", "off"),
        default="burned",
        help="burned: drawn into the static frames; sidecar: SRT/VTT only (default burned)",
    )
    export.add_argument("--chrome", metavar="PATH", help="Chrome or Chromium executable")
    export.add_argument(
        "--no-strict", action="store_true", help="export even when the audit finds errors"
    )
    export.add_argument(
        "--card", type=Path, metavar="OUT", help="write a Research Card (.json, .md or .html)"
    )

    retime = actions.add_parser("retime", help="set scene durations from measured voice-over")
    retime.add_argument("storyboard", type=Path)
    retime.add_argument("durations", type=Path, help='JSON {"scene-id": seconds, ...}')
    retime.add_argument("--out", type=Path, metavar="FILE")

    guide = actions.add_parser("guide", help="print the agent workflow guide (Markdown)")
    guide.add_argument("topic", nargs="?", help="workflow, rules, design, never or commands")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_video_command(args: argparse.Namespace) -> int:
    """Dispatch a video subcommand; invalid input exits 2 with a short message."""
    from vietquant.video.storyboard import VideoError

    try:
        return _HANDLERS[args.video_command](args)
    except VideoError as exc:
        return _fail(str(exc))
    except json.JSONDecodeError as exc:
        return _fail(f"invalid JSON: {exc}")
    except OSError as exc:
        return _fail(f"unable to read or write a file: {exc.filename or exc}")
    except (ValueError, TypeError, UnicodeError) as exc:
        return _fail(str(exc) or "invalid video input")


# --------------------------------------------------------------------------- helpers


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _emit(text: str, out: Path | None) -> None:
    if out is None:
        print(text, end="" if text.endswith("\n") else "\n")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")


def _is_brief(obj: Any) -> bool:
    return isinstance(obj, dict) and "scenes" not in obj and "series" in obj


def _planned(obj: Any, template: str | None) -> tuple[Any, Any]:
    """``(storyboard, analysis or None)`` from a storyboard or a brief document."""
    from vietquant.video.analyze import analyze
    from vietquant.video.brief import parse_brief
    from vietquant.video.plan import plan
    from vietquant.video.storyboard import parse_storyboard

    if _is_brief(obj):
        brief = parse_brief(obj)
        analysis = analyze(brief)
        return plan(brief, analysis, template=template), analysis
    if template is not None:
        from vietquant.video.storyboard import VideoError

        raise VideoError("--template applies to a brief, not to a storyboard")
    return parse_storyboard(obj), None


def _storyboard(path: Path) -> Any:
    from vietquant.video.storyboard import VideoError, parse_storyboard

    obj = _read(path)
    if _is_brief(obj):
        raise VideoError(f"{path} is a brief; run `vietquant video plan {path}` first")
    return parse_storyboard(obj)


# --------------------------------------------------------------------------- stages


def _schema(args: argparse.Namespace) -> int:
    if args.which == "brief":
        from vietquant.video.brief import BRIEF_SCHEMA as schema
    else:
        from vietquant.video.schema import STORYBOARD_SCHEMA as schema
    print(_dump(schema), end="")
    return 0


def _example(args: argparse.Namespace) -> int:
    from vietquant.video.brief import example_brief

    _emit(_dump(example_brief(args.lang)), args.out)
    return 0


def _analyze(args: argparse.Namespace) -> int:
    from vietquant.video.analyze import analyze
    from vietquant.video.brief import parse_brief

    _refuse_input_overwrite(args, ["brief"], ["out"])
    _emit(_dump(analyze(parse_brief(_read(args.brief))).to_dict()), args.out)
    return 0


def _plan(args: argparse.Namespace) -> int:
    from vietquant.video.analyze import analyze
    from vietquant.video.brief import parse_brief
    from vietquant.video.plan import plan

    _refuse_input_overwrite(args, ["brief"], ["out"])
    brief = parse_brief(_read(args.brief))
    _emit(plan(brief, analyze(brief), template=args.template).to_json(), args.out)
    return 0


def _check(args: argparse.Namespace) -> int:
    from vietquant.video.checks import check_text
    from vietquant.video.layout import layout_issues

    storyboard = _storyboard(args.storyboard)
    issues = [*check_text(storyboard), *layout_issues(storyboard)]
    errors = sum(1 for i in issues if i.severity == "error")
    if args.json:
        print(_dump({"errors": errors, "issues": [i.to_dict() for i in issues]}), end="")
    else:
        for i in issues:
            where = f" [{i.scene}]" if i.scene else ""
            print(f"{i.severity}: {i.code}{where}: {i.message}")
            if i.fix:
                print(f"    fix: {i.fix}")
        print(f"{errors} error(s), {len(issues) - errors} warning(s)")
    return 1 if errors else 0


def _frame(args: argparse.Namespace) -> int:
    from vietquant.video.scenes import render_scene_svg
    from vietquant.video.storyboard import VideoError

    _refuse_input_overwrite(args, ["storyboard"], ["out"])
    storyboard = _storyboard(args.storyboard)
    scene = next((s for s in storyboard.scenes if s.id == args.scene), None)
    if scene is None:
        ids = ", ".join(s.id for s in storyboard.scenes)
        raise VideoError(f"unknown scene {args.scene!r}; the storyboard has {ids}")
    svg = render_scene_svg(storyboard, scene, build=args.build)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.png is None:
        args.out.write_text(svg, encoding="utf-8")
    else:
        from vietquant.video import render

        engine = args.png
        chrome = None
        if engine in ("auto", "chrome"):
            chrome = render.find_chrome(args.chrome)
            if chrome is None and engine == "chrome":
                raise VideoError("Chrome or Chromium not found; set VIETQUANT_CHROME or use stdlib")
        if chrome is not None:
            svg_path = args.out.with_suffix(".svg")
            svg_path.write_text(svg, encoding="utf-8")
            try:
                render._chrome_png(chrome, svg_path, args.out, storyboard.size, 1.0)
            finally:
                svg_path.unlink(missing_ok=True)
        else:
            from vietquant.viz.raster import svg_to_png

            args.out.write_bytes(svg_to_png(svg))
    print(f"wrote {args.out}")
    return 0


def _export(args: argparse.Namespace) -> int:
    from vietquant.video.render import export_bundle

    _refuse_input_overwrite(args, ["input"], ["card"])
    storyboard, analysis = _planned(_read(args.input), args.template)
    bundle = export_bundle(
        storyboard,
        args.out,
        analysis=analysis,
        png=args.png,
        captions=args.captions,
        strict=not args.no_strict,
        chrome=args.chrome,
    )
    checks = bundle.manifest["checks"]
    print(f"wrote {bundle.out_dir} ({len(bundle.files)} files, {len(bundle.frames)} frames)")
    print(f"png engine: {bundle.manifest['engine']['png']}; ", end="")
    print(f"duration {bundle.manifest['video']['duration']:g} s")
    print(f"checks: {checks['errors']} error(s), {checks['warnings']} warning(s)")
    for warning in bundle.manifest["warnings"]:
        print(f"warning: {warning}")
    print(f"open {bundle.out_dir / 'preview.html'}")
    if args.card is not None:
        import shlex

        from vietquant.card.adapters import card_from_video_bundle

        command = (
            f"vietquant video export {shlex.quote(str(args.input))} "
            f"--out {shlex.quote(str(args.out))}"
        )
        card_from_video_bundle(bundle.manifest, command=command).write(args.card)
        print(f"wrote {args.card}")
    return 0


def _retime(args: argparse.Namespace) -> int:
    from vietquant.video.narration import retime

    # writing the retimed storyboard over its input is the documented workflow
    _refuse_input_overwrite(args, ["durations"], ["out"])
    durations = _read(args.durations)
    if not isinstance(durations, dict):
        from vietquant.video.storyboard import VideoError

        raise VideoError("durations: expected a JSON object of scene id -> seconds")
    _emit(retime(_storyboard(args.storyboard), durations).to_json(), args.out)
    return 0


def _guide(args: argparse.Namespace) -> int:
    from vietquant.video.guide import guide_text

    print(guide_text(args.topic), end="")
    return 0


_HANDLERS = {
    "schema": _schema,
    "example": _example,
    "analyze": _analyze,
    "plan": _plan,
    "check": _check,
    "frame": _frame,
    "export": _export,
    "retime": _retime,
    "guide": _guide,
}
