---
name: vietquant-video
description: Make a finance or quant explainer video from verified numbers with VietQuant. Use when asked for a market wrap, news brief, explainer or deep dive video, a storyboard, captions, a shooting script or animated scenes. VietQuant plans and checks the assets; you gather the data and build the video in your own tool.
license: Apache-2.0
compatibility: Needs the vietquant command. PNG output needs Chrome or uses the built-in stdlib renderer. Data and news are gathered by the agent, never by VietQuant.
---

# VietQuant video assets

`vietquant video` turns a JSON brief into facts and ranked insights, a storyboard, narration, captions, a shooting script and animated scenes. It does not fetch data, edit or encode video. Every number on screen or in the narration comes from the brief. Results are statistics about the past, not investment advice.

## Workflow

1. Gather data and news with your own tools. Record where each series and headline came from: every series and news item cites a source with its publication and access dates.
2. Write the brief. Print its schema first and follow it exactly:

   ```bash
   vietquant video schema brief
   vietquant video example --lang vi --out brief.json
   ```

   To start from a news store instead of writing the JSON by hand: `vietquant news brief --db news.db --series bars.csv --as-of 2026-12-03 --out brief.json`; then review the brief like any other.

   Exactly one series has `role: subject`; the others are `benchmark` or `peer`. Dates are sorted and unique, nothing is dated after `as_of`, there is no NaN. Unknown fields are rejected with the field named.
3. Analyse, plan, check:

   ```bash
   vietquant video analyze brief.json --out analysis.json
   vietquant video plan brief.json --template market_wrap --out storyboard.json
   vietquant video check storyboard.json
   ```

   `check` audits wording, numbers, reading speed and layout and exits 1 on errors; warnings (for example a caption read faster than 17 characters per second) are worth fixing too. Fix the brief or the storyboard and rerun; do not suppress errors.
4. Look at a scene before exporting; scenes are named by id (`hook`, `kpi`, `line`, ...): `vietquant video frame storyboard.json hook --out hook.svg`.
5. Export the bundle: `vietquant video export storyboard.json --out bundle` (add `--png auto` for pictures, `--captions sidecar` to place captions yourself). Open `bundle/preview.html` to watch the video on its real timeline.
6. After recording the voice-over, write the measured seconds per scene id to `durations.json` (`{"hook": 3.1, "kpi": 14.2}`), set them with `vietquant video retime storyboard.json durations.json --out storyboard.json`, then check and export again.

Templates: `market_wrap` (default), `news_brief`, `explainer`, `deep_dive`. Languages: `vi` and `en`; Vietnamese text uses full diacritics and `1.234,5` number format.

## Through MCP

Toolset `video`: `video_brief_schema`, `video_guide`, `video_analyze`, `video_plan`, `video_check`, `video_frame`. Start with `video_guide`, then `video_brief_schema`, then analyse, plan and check; they return what the CLI prints.

## Rules

- **Numbers come from the brief.** Do not type a figure into narration that is not in a series; the audit compares them.
- **No advice.** No buy, sell or hold, price targets or promises. Say what happened and compared with what ("lost 4.1% over the week; the benchmark lost 2.0%").
- **Sources on screen.** Keep the source list and the closing disclaimer the template adds.
- **Equal storyboards give byte-identical files**, so commit the brief and the storyboard, not only the bundle.
- **Read the built-in guide** for the topic you need: `vietquant video guide workflow`, `... rules`, `... design`, `... never`, `... commands`.
