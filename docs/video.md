# Video assets for finance explainers

`vietquant video` turns a JSON brief into everything a person or an agent needs to make a finance or quant explainer video: facts and ranked insights, a storyboard, narration and captions, a shooting script, animated scenes and a machine-readable animation spec. It does not edit, render or encode video. You build the video in your own tool (Remotion, Motion Canvas, After Effects, CapCut, or ffmpeg that you run) from the bundle.

An AI agent (Claude Code, Codex, OMP) gathers the market data and the latest news with its own tools, writes the brief and runs the stages below. VietQuant never fetches data, and every number on screen or in the narration comes from the brief. Results are statistics about the past, not investment advice. The design rules are in [Video design](video-design.md); the agent workflow is printed by `vietquant video guide`.

## Quick start

The example brief is synthetic data and says so everywhere it can:

```bash
vietquant video example --lang en --out brief.json
vietquant video plan brief.json --out storyboard.json
vietquant video check storyboard.json
vietquant video export storyboard.json --out bundle
```

```text
wrote brief.json
wrote storyboard.json
0 error(s), 0 warning(s)
wrote bundle (44 files, 19 frames)
png engine: none; duration 70.2 s
checks: 0 error(s), 0 warning(s)
open bundle/preview.html
```

(`export` also accepts the brief and plans it first: `vietquant video export brief.json --out bundle`.) Open `bundle/preview.html` to watch the video on its real timeline.

## Stages

| Command | Result |
|---|---|
| `vietquant video schema [brief\|storyboard]` | JSON Schema of the brief (default) or the storyboard |
| `vietquant video example [--lang vi\|en] [--out FILE]` | a synthetic example brief |
| `vietquant video analyze BRIEF [--out FILE]` | facts and ranked insights as JSON |
| `vietquant video plan BRIEF [--template NAME] [--out FILE]` | the storyboard |
| `vietquant video check STORYBOARD [--json]` | the audit: wording, numbers, reading speed, layout; exit 1 when it finds errors |
| `vietquant video frame STORYBOARD SCENE [--build N] [--png [auto\|chrome\|stdlib]] --out FILE` | one scene as SVG or PNG |
| `vietquant video export INPUT --out DIR [--png ENGINE] [--captions MODE] [--no-strict]` | the bundle |
| `vietquant video retime STORYBOARD DURATIONS.json [--out FILE]` | scene durations from measured voice-over |
| `vietquant video guide [TOPIC]` | the agent guide as Markdown |

Invalid input exits 2 with `vietquant: error: …`.

## The brief

`vietquant video schema brief` prints the full schema. The fields:

| Field | Meaning |
|---|---|
| `title`, `lang` | the video title and `vi` or `en` |
| `series` | `[{id, name, unit, role, source, points: [[date, value], …]}]`; `role` is `subject` (exactly one), `benchmark` or `peer` |
| `news` | `[{id, headline, source, published, summary, url, series: [ids]}]` |
| `sources` | `[{id, name, url, published, accessed}]`; every series and news item cites one |
| `as_of` | the data date; nothing may be dated after it |
| `platform`, `format`, `theme` | `youtube`, `shorts`, `tiktok`, `reels`, `x` or `generic`; `landscape`, `portrait`, `square` or `feed`; `dark` or `light` |
| `template` | `market_wrap`, `news_brief`, `explainer` or `deep_dive` |
| `notes`, `audience`, `target_seconds` | caveats for the editor, who it is for, the length to aim at |

Unknown fields, unsorted or duplicated dates, NaN, unknown source ids and anything dated after `as_of` are rejected with the field named.

Portrait, square and feed canvases are 1080 px wide, so the templates show less on them: the table keeps the period change, volatility and drawdown, the timeline three events, the method card a shorter text, and the line chart numbers its news marks instead of lettering them.

Series may cover different dates. Every comparison (the subject against the benchmark, the ranking, the bars, the table and the line chart rebased to 100) then uses only the dates the subject and the benchmark share. The line, bars and compare scenes then name the shared dates. A peer that does not cover all of those dates is left out of the comparisons, and a benchmark that shares fewer than two observations with the subject is not compared at all. `plan` names each case in its warnings with the date ranges.

## Templates

| Template | Shape |
|---|---|
| `market_wrap` | the default: hook, headline figures, the subject against its benchmark, news that coincided with moves, sources, closing disclaimer |
| `news_brief` | news first, each item against what the market did |
| `explainer` | one idea built up in steps with annotations |
| `deep_dive` | more figures, tables and comparisons |

`plan` reads the brief's `template`; `--template NAME` overrides it.

## The bundle

`export` writes one directory. With `--png none` (the default) it needs nothing but the standard library. When the data is synthetic (a source whose name says "synthetic", "mô phỏng" or "giả lập"), every frame and the cover say so: through that source name where the footer prints it, else with "Synthetic data" / "Dữ liệu mô phỏng" in the footer, so a single picture taken out of the bundle still says so.

| File | For |
|---|---|
| `storyboard.json`, `facts.json`, `sources.json`, `analysis.json` (when the input was a brief) | the data: every figure with its kind and source |
| `checks.json` | the audit that ran before the export |
| `script.md` | the shooting script: time code, headline, narration, on-screen text, alt text and sources per scene |
| `voiceover.json` | `[{scene, start, duration, text, spoken}]`; `spoken` writes numbers and symbols out for a text-to-speech voice |
| `captions.srt`, `captions.vtt` | captions, at most two lines, cut at sentence and clause boundaries |
| `timeline.json` | the ordered frames with start and duration in seconds; they add up to the video duration |
| `animation.json` | the animation spec of every scene (below) |
| `animated/NN-scene.svg` | the finished scene with CSS keyframes |
| `components/NN-scene.html` | one self-contained page per scene with a seek API |
| `frames/NN-scene-b<k>[-c<m>].svg` (and `.png`) | static pictures, one per build step and caption cue |
| `cover.svg` (and `.png`) | a cover image |
| `preview.html` | the preview player |
| `manifest.json` | every file with bytes and SHA-256, the PNG engine, tool versions, the audit summary and warnings |

Equal storyboards give byte-identical files (PNG bytes depend on the engine).

### Builds and the timeline

A scene has `builds` reveal steps, numbered from 1. Build `k` of `n` in a scene of duration `D` appears at `D × 0.5 × (k − 1) / (n − 1)`: the last build is on screen by the middle of the scene and the second half is left for reading. Three builds appear at 0, 0.25 and 0.5 of `D`. With `--captions burned` (the default) the static frames are cut at every caption cue as well, so each file is a picture that stays unchanged for its time span (`-c<m>` is the cue, `-g<m>` the gap after `m` cues). With `--captions sidecar` the frames carry no text for captions and you place `captions.srt` yourself; `--captions off` writes no captions.

### Animated scenes

`animated/NN-scene.svg` is the finished scene. Elements added at build step *n* sit in a `<g data-build="n">` group; the file carries CSS keyframes that fade each group in (with an 8 px rise) at its build time, easing `cubic-bezier(0.23, 1, 0.32, 1)`, and draw chart lines left to right. Elements of build 1 are always visible. With `prefers-reduced-motion: reduce` there is no animation and the finished picture shows.

`components/NN-scene.html` embeds that SVG, the scene's spec and a small API for tools that capture frames:

```js
window.vqScene.duration;   // seconds
window.vqScene.seek(9.5);  // freeze the animation at 9.5 s
window.vqScene.play();     // play from the start
```

`components/03-line.html?t=9.5` opens the scene frozen at 9.5 s.

### The animation spec

`animation.json` lets another tool re-create the motion. For every scene it lists the builds and their times, and for every revealed group:

```json
{
  "id": "vq-b2-1",
  "tag": "g",
  "build": 2,
  "bbox": [160.97, 625.0, 746.21, 285.8],
  "at": 5.3,
  "duration": 0.6,
  "hold": 15.3,
  "easing": "cubic-bezier(0.23, 1, 0.32, 1)",
  "effect": "draw",
  "rise_px": 8,
  "labels": [{"text": "VN-Index", "x": 689.38, "y": 808.2, "anchor": "start", "size": 36.0}],
  "paths": [{"id": "vq-p12", "tag": "polyline", "stroke": "#e3eae6", "draw": true, "points": "160.97,781.58 166.35,791.32 …"}]
}
```

(An excerpt of the `line` scene of the example, with some entries removed.) Times are seconds from the scene start; `bbox` is `[x, y, width, height]` in canvas pixels; `effect` is `draw` when the group holds a chart line. Chart lines carry their `points` or `d` exactly as drawn, and labels carry their position, size and colour. Elements that are always visible are in `static`.

### PNG frames

`--png chrome` screenshots every static SVG in headless Chrome or Chromium at the exact canvas size, with your system fonts and up to four processes at a time. Chrome is found from `--chrome PATH`, `$VIETQUANT_CHROME`, the standard macOS and Linux paths, then `PATH`; if you ask for `chrome` and it is not found, the command stops and says how to fix it. `--png stdlib` uses the built-in rasterizer: no dependency, bitmap fonts, coarser typography; the manifest says so in `warnings`. `--png auto` takes Chrome when it is found and records the choice in `manifest.json`. PNG is optional: Remotion, Motion Canvas and browsers can use the SVG and the components directly.

## The preview player

`preview.html` is one file with the frames inlined and no network use. Space plays and pauses, the arrow keys change scene, C toggles captions, the scrub bar has a mark at every scene, and the scene list jumps. The frame fits the window at the video's aspect ratio, scene changes fade unless `prefers-reduced-motion` is set, and light and dark follow the system, with the tokens of [Interface design](design.md).

## Voice-over and retiming

1. Record `voiceover.json` with your own text-to-speech, one clip per scene, and measure each clip in seconds.
2. Write `{"hook": 3.1, "kpi": 14.2}` (scene id to seconds) to `durations.json`.
3. `vietquant video retime storyboard.json durations.json --out storyboard.json` sets each listed scene to the voice length plus 0.6 s, but not below the time needed to read its on-screen text.
4. Export again: captions, frames, timeline and animation spec follow the new durations.

## Strict mode

`export` audits the storyboard first (`checks.json`). Errors stop it before any file is written, and the message lists them with a fix; warnings are reported. `--no-strict` exports drafts anyway.

## Over MCP

The tools `video_brief_schema`, `video_guide`, `video_analyze`, `video_plan`, `video_check` and `video_frame` are read-only and write no file. `video_frame` returns a PNG image (stdlib rasterizer, about 0.5 megapixel by default, at most 1.3), the SVG as an embedded resource and the alt text. Briefs and storyboards are limited to 1 MB of JSON. Writing the bundle is the `vietquant video export` command.

## Limits

- VietQuant makes assets, not a finished video; the editing, the voice and the encode are yours.
- The stdlib PNG uses bitmap fonts; the SVG and Chrome output are the reference for typography. Fonts that are not installed on the machine that renders fall back to the system's.
- Bounding boxes of text are estimates (0.55 em per character); other shapes are computed from their attributes, and `transform` attributes other than `translate` are not applied.
- The audit finds wording and layout problems it can measure. It cannot tell whether your data or your sources are true.
- Vietnamese and English are supported.
- The analysis describes the past. A news item and a price move on the same day are reported as coinciding, not as cause and effect.
