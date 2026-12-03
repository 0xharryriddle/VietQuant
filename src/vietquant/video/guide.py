"""The agent guide for ``vietquant video``: the end-to-end workflow as Markdown."""

from __future__ import annotations

import re

from vietquant.video.storyboard import VideoError

__all__ = ["AGENT_GUIDE", "guide_text", "guide_topics"]

AGENT_GUIDE = """\
# Make a finance explainer video with VietQuant

You (a coding agent) gather the market data and the latest news with your own tools. VietQuant
turns your brief into an analysis, a storyboard, a narration script, captions, animated scene
components and a machine-readable animation spec. It does not edit or encode video: you build the
video in your own tool (Remotion, Motion Canvas, After Effects, CapCut, or ffmpeg that you run).
It never fetches data and it never gives advice: every figure comes from your brief, and every
result is a statistic about the past.

## Workflow

1. **Gather.** Collect price or index series, ratios and the news items you will cite. Note, for
   each, the publisher, URL, publication time and when you accessed it.
2. **Write the brief.** One JSON file. `vietquant video schema brief` prints its JSON Schema;
   `vietquant video example --out brief.json` writes a complete synthetic example to start from.
3. **Analyze.** `vietquant video analyze brief.json --out analysis.json` computes facts
   (returns, drawdown, volatility, correlation, news dates against moves) and ranks insights.
   Read it: it says what the data supports and what it does not.
4. **Plan.** `vietquant video plan brief.json --out storyboard.json` (optionally
   `--template NAME`) writes the storyboard: typed scenes with a headline, narration, on-screen
   data and sources. `vietquant video schema storyboard` prints its schema.
5. **Edit.** Open `storyboard.json` and improve it: sharpen headlines into takeaways, cut scenes
   that do not carry the story, fix wording. Change facts only through the brief.
6. **Check.** `vietquant video check storyboard.json` audits numbers against facts, wording
   (advice, hype, causal claims), reading speed, fit, contrast and safe zones. Errors block an
   export; fix every error and read every warning.
7. **Look.** `vietquant video frame storyboard.json SCENE --png --out scene.png` draws one
   scene; `vietquant video export storyboard.json --out bundle` writes the bundle and
   `bundle/preview.html` plays it on its real timeline.
8. **Voice.** Record `bundle/voiceover.json` with your own text-to-speech: one clip per scene
   (`text` is what to say, `spoken` is the same text with numbers and symbols written out for the
   voice). Measure each clip's length in seconds.
9. **Retime.** Write `{"scene-id": seconds, ...}` to `durations.json`, run
   `vietquant video retime storyboard.json durations.json --out storyboard.json`, and export
   again so captions, frames and the animation spec follow the real speech.
10. **Build the video in your tool** from the bundle (next section).

## What the bundle gives your video tool

- Data: `storyboard.json`, `facts.json`, `analysis.json`, `sources.json`, `script.md`,
  `voiceover.json`, `captions.srt`, `captions.vtt`, `timeline.json`.
- `animated/NN-scene.svg`: the finished scene with CSS keyframes (fade, rise, line draw) and
  `prefers-reduced-motion` support.
- `components/NN-scene.html`: a self-contained page per scene. `window.vqScene.seek(seconds)`
  freezes it at a time; `?t=1.5` does the same from the URL, so a renderer can capture frames.
- `animation.json`: per scene, the elements with ids, bounding boxes, appear time, duration, hold
  time and easing, plus chart path data and label positions, to re-create the motion elsewhere.
- `frames/*.svg` (and `.png` with `--png`): static pictures per build step and caption cue.
- `manifest.json`: every file with its hash.

## Rules

- **Cite every source.** Each news item and series has an entry in `sources`; the video ends on a
  sources scene. Never use a source you did not read.
- **Numbers only from facts.** Every figure on screen or in the narration is a `fact` of the
  storyboard, formatted by VietQuant. Do not type numbers into narration by hand; the check
  rejects a number that no fact backs.
- **No advice.** Describe what happened and what the data shows. Never tell viewers to buy, sell
  or hold, never give targets or "best" picks, never promise returns. The outro carries a
  disclaimer; keep it.
- **Neutral causality.** A news item and a price move on the same day are "at the same time" or
  "followed", not "caused". Say what the data cannot show. Use "after" and "while", not "because".
- **Say what is uncertain.** Mention the period, the data cut-off (`as_of`) and the main caveat.
- **Past data only.** Statistics describe a period; they do not describe the future.
- **Same language everywhere.** Narration, headlines and captions use the brief's `lang`.

## Design rules (summary)

The full rules are in `docs/video-design.md`.

- One idea per scene. The headline is the takeaway ("The index fell 8.2% in October"), not a
  label ("October performance").
- At most three figures on a screen, each with its comparison or period.
- Bars start at zero, axes carry units, series are labelled directly; no 3-D, no pie charts.
- Text stays inside the safe zone of the platform and keeps 4.5:1 contrast; captions are at most
  two lines.
- Gains and losses use green and red with a sign or a word, never colour alone.
- Text stays within the word limit of its scene kind (the check warns as `text_density`);
  captions read at 17 characters per second or slower; motion only shows what comes next.

## Never

- Never invent, estimate or round a number by hand; change the brief and run `analyze` again.
- Never edit the frames or the SVG by hand; edit the storyboard and export again.
- Never publish with unresolved errors (`--no-strict` is for drafts) or without reading warnings.
- Never present a scenario or simulation as a forecast.
- Never use data you are not licensed to publish; the sources scene is not a licence.
- Never skip the `retime` step after recording voice: captions and scenes must follow the audio.
- Never put secrets, personal data or licensed data in a brief.

## Commands

- `vietquant video schema [brief|storyboard]`: JSON Schema.
- `vietquant video example [--out FILE]`: a synthetic example brief.
- `vietquant video analyze BRIEF [--out FILE]`: facts and insights.
- `vietquant video plan BRIEF [--template NAME] [--out FILE]`: storyboard.
- `vietquant video check STORYBOARD [--json]`: audit; exit 1 when it finds errors.
- `vietquant video frame STORYBOARD SCENE [--build N] [--png] --out FILE`: one frame.
- `vietquant video export STORYBOARD_OR_BRIEF --out DIR [--png none|auto|chrome|stdlib]
  [--captions burned|sidecar|off] [--no-strict]`: the bundle.
- `vietquant video retime STORYBOARD DURATIONS.json [--out FILE]`: apply measured durations.
- `vietquant video guide [TOPIC]`: this guide.

MCP tools with the same stages (`video_brief_schema`, `video_analyze`, `video_plan`,
`video_check`, `video_frame`, `video_guide`) only read and return data; they write no files.
"""

_HEADING = re.compile(r"^## (.+)$", re.MULTILINE)


def _sections() -> dict[str, str]:
    matches = list(_HEADING.finditer(AGENT_GUIDE))
    out: dict[str, str] = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(AGENT_GUIDE)
        out[match.group(1).strip().lower().split()[0]] = AGENT_GUIDE[match.start() : end].rstrip()
    return out


def guide_topics() -> tuple[str, ...]:
    """The topic names ``guide_text`` accepts."""
    return tuple(_sections())


def guide_text(topic: str | None = None) -> str:
    """The whole guide, or one section (``workflow``, ``rules``, ``design``, ``never``,
    ``commands``) as Markdown."""
    if topic is None:
        return AGENT_GUIDE
    sections = _sections()
    key = topic.strip().lower()
    if key not in sections:
        raise VideoError(f"guide topic {topic!r} is not one of {', '.join(sections)}")
    return sections[key] + "\n"
