# Video design

This page is the design contract for the explainer videos that `vietquant video` produces. Every frame that `vietquant.video.scenes` draws traces to a token or a rule here, and `vietquant.video.layout.layout_issues` enforces the rules it can measure. Change the contract first, then the code. It extends [Interface design](design.md): same palette, same type rules, same list of things to avoid, adapted to motion graphics on 1080p canvases that are watched on a phone held at arm's length or on a television across a room.

## Register and signature

A VietQuant video is an editorial data explainer, in the register of a Financial Times, Bloomberg or Economist graphic:
- calm, factual, data first;
- one idea per scene, stated as a sentence the viewer can repeat;
- quiet motion that only shows what appears next.

It is never a trading-channel video: no hype, no urgency, no advice. Everything on screen is a statistic or a simulation, and the closing scene says so.

The one memorable element is the **takeaway headline**. Every scene opens with the sentence that the scene proves ("VN-Index đóng cửa tăng 1,2%, thanh khoản cao hơn trung bình 20 phiên"), set large in the top left of the safe area. Below it, the chart or figure is the proof, with the source and date on a mono footer line. This is the product's promise, that every number can be checked, made visible in motion graphics. A short accent bar above the title and the callout is the only ornament.

## Tokens

Colours come from the [interface tokens](design.md#colour). Neutrals are tinted green-grey (OKLCH hue 165, chroma ≤ 0.012). There is one accent, a fountain-pen blue, for the highlighted bar, the kicker and the heatmap legend anchor. Gains and losses keep the market's convention, green up and red down, and each is always paired with a sign and a triangle or a word.

Dark is the default theme for video: it is easier on the eye on a phone at night and it compresses better. Light is for slide-like exports and presentations. The values are the ones in the table; `vietquant.video.design.TOKENS` holds them once.

| Role | Token | Dark (default) | Light |
|---|---|---|---|
| Canvas | `bg` | `#141715` | `#f4f8f6` |
| Cards, caption plate base | `surface` | `#1a1e1c` | `#fcfdfc` |
| Plates, wells | `sunken` | `#0f1211` | `#edf1ef` |
| Hairlines, gridlines | `line` | `#2d322f` | `#d9dedb` |
| Axis, rules (≥ 3:1) | `line_strong` | `#676e6a` | `#878e8b` |
| Primary text | `text` | `#e3eae6` | `#19201d` |
| Secondary text | `text_2` | `#b2b9b6` | `#4a524e` |
| Tertiary text, meta | `text_3` | `#8d9491` | `#676e6a` |
| Accent | `accent` / `accent_soft` / `accent_fg` | `#73b0ee` / `#21374e` / `#141715` | `#155aa7` / `#e0ecfc` / `#ffffff` |
| Gain | `up` / `up_soft` | `#65c67d` / `#1c3121` | `#21763c` / `#e3f6e6` |
| Loss | `down` / `down_soft` | `#f0796b` / `#3f221f` | `#b6322b` / `#ffe9e5` |
| Caution | `warn` / `warn_soft` | `#e3b667` / `#382c15` | `#915c08` / `#fdf1d8` |
| Benchmark | `bench` | `#7b827f` | `#818885` |

**Series.** The subject of a chart is drawn in `text`. A benchmark is `bench`, dashed. Every other series takes `c1` to `c7` in order: blue, orange, teal, purple, olive, violet, vermilion (the Okabe–Ito derived values in [design.md](design.md#colour)). A video chart shows at most four series. One series keeps one colour in every scene of a video. Series colour is never the only way to tell lines apart: every series has a direct end label with its name and last value.

**Text colour on colour.** Every text and background pair is audited:
- body, label and caption text: ≥ 4.5:1;
- numerals of 56 px or more, which count as large text: ≥ 3:1 (the tokens give far more);
- text on a heatmap cell takes the token that has the higher contrast, and cell fills are limited to the steps that keep ≥ 4.5:1 with that token in both themes.

The caption plate is `sunken` at 88% opacity over the scene. The audit takes the blend of the plate with the canvas as the background.

## Type

- **Face:** `"Be Vietnam Pro", "Inter", "Noto Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif`. Be Vietnam Pro and Noto Sans cover every Vietnamese letter and stacked tone mark; the later families are fallbacks that still do. A face without Vietnamese coverage is never first.
- **Mono:** `ui-monospace, "SF Mono", "Cascadia Mono", "Segoe UI Mono", Menlo, Consolas, "DejaVu Sans Mono", monospace`, only for the provenance footer, times in news cards and dates in the sources list.
- **Weights:** 400, 500 and 600 only.
- **Numerals:** every number is tabular (`font-variant-numeric: tabular-nums`), so figures, table columns and axes line up. Figure numerals are the largest thing in a KPI scene.
- **Case:** sentence case. No tracked uppercase, no eyebrow labels above headings (the title scene's kicker is a plain sentence), no all-caps tickers except real tickers.
- **Details:** a real minus sign (−) for negatives, a non-breaking space between a number and its unit, Vietnamese in Unicode NFC, no exclamation marks, no emoji.
- **Minimum size:** 28 px on a 1920 × 1080 canvas and 34 px on the 1080-wide canvases (portrait, square, feed). Nothing smaller is drawn, not tick labels, not the footer. `layout_issues` reports `min_font` when text is smaller.
- **Leading:** 1.18 for display, 1.22 for headlines, 1.2 for statements, 1.35 for body, 1.3 for labels, captions and meta. Vietnamese stacks tone marks above the letters, so leading below 1.15 is not used.

Type scale in px, largest step first. A role shrinks one step at a time until its text fits its box, never below its last step (`layout.fit_text`). Text that does not fit at the last step is reported as `overflow`, never clipped.

| Role | Used for | 1920 × 1080 | 1080 wide |
|---|---|---|---|
| `figure` | KPI and compare numerals | 176, 144, 112, 96, 80 | 200, 160, 128, 104, 88 |
| `display` | title scene headline, cover | 96, 84, 72, 64 | 112, 96, 84, 72 |
| `headline` | takeaway title of every other scene | 64, 56, 52, 48 | 64, 58, 52, 48 |
| `statement` | callout text | 80, 68, 60, 52, 48 | 88, 76, 68, 60, 52 |
| `subhead` | title subtitle, news headlines | 40, 36, 32 | 48, 44, 40 |
| `body` | table cells, timeline, outro, summaries | 36, 32, 30, 28 | 42, 38, 36, 34 |
| `label` | figure labels, axis titles, end labels, chips | 32, 30, 28 | 38, 36, 34 |
| `kicker` | the title scene's kicker | 36, 32, 28 | 40, 36, 34 |
| `caption` | burned-in captions | 44, 40, 36 | 44, 40, 38, 36 |
| `tick` | axis ticks, bar values, heatmap values, annotations | 30, 28 | 36, 34 |
| `meta` | mono footer and provenance | 28 | 34 |

## Space, grid and shape

- **Spacing:** 4, 8, 12, 16, 24, 32, 48, 64 and 96 px. Space inside a group is tighter than space between groups, and space above a heading is larger than space below it.
- **Grid:** 12 columns on 1920 × 1080 (gutter 32 px) and 6 columns on the 1080-wide canvases (gutter 24 px), laid across the safe box. Headlines span 10 of 12 columns on landscape and all 6 on portrait. Left edges align to the safe box's left edge or to a column start, never to an arbitrary pixel.
- **Radii:** 4 px for chips, 6 px for cards and the caption plate. Cards never nest and carry no shadow.
- **Strokes (px at 1080p, so they survive downscaling to a phone):** gridlines and rules 2, the zero or reference line 3, series 6, the benchmark 4 (dash 14 10), leader lines 2. End markers are circles of radius 8.
- **One layout, always:** the caption zone and the footer are reserved in every scene, with or without a burned-in caption, so the content does not move when captions are switched on.

## Safe zones

A platform covers part of the frame with its own interface: title and tabs at the top, the right-hand button rail, the account name and caption block at the bottom. The safe box is the frame minus the larger of the design margin and the platform's keep-out. Everything that is drawn, including the footer and the caption plate, sits inside it.

Design margins (top, right, bottom, left): landscape 72, 96, 72, 96; portrait 96, 72, 120, 72; square and feed 72, 72, 96, 72.

| Platform and format | Keep-out top, right, bottom, left | Safe box (x0–x1, y0–y1) | Basis |
|---|---|---|---|
| TikTok, 1080 × 1920 | 240, 160, 660, 120 | 120–920, 240–1260 | TikTok's In-Feed safe-zone file, measured at 1080 × 1920: 240 top, 660 bottom, 120 sides; 40 px added on the right for the button column |
| Instagram Reels, 1080 × 1920 | 270, 65, 672, 65 | 72–1008, 270–1248 | Meta: 14% top, 35% bottom, 6% sides |
| YouTube Shorts, 1080 × 1920 | 288, 192, 672, 48 | 72–888, 288–1248 | Google's universal vertical safe-zone template |
| Reels in the 4:5 feed, 1080 × 1350 | 0, 0, 96, 0 | 72–1008, 72–1254 | Design estimate: no platform publishes margins for the feed crop |
| YouTube, 1920 × 1080 | 0, 0, 96, 0 | 96–1824, 72–984 | Design estimate for the player's progress bar and controls; title-safe 90% of EBU R 95 is the floor |
| X, 1920 × 1080, 1080 × 1080, 1080 × 1350 | 0, 0, 96, 0 | the design margins, bottom 96 | Design estimate for the inline player's controls |
| Generic | none | the design margins | No platform interface assumed |

Platforms change their interfaces. The numbers above are conservative and the preview player shows the safe box, but a posted video is previewed in the app once before it goes out. TikTok publishes no pixel margins for regular posts, so its row follows the ad template.

## Captions

Burned-in captions repeat the voice-over for viewers who watch muted. They follow broadcast subtitle practice:
- at most 2 lines, centred, at the bottom of the safe box above the footer;
- at most 42 characters per line on landscape and 32 on portrait, square and feed (Netflix: 42 characters per line; the narrower canvases take fewer);
- reading speed at most 17 characters per second (Netflix, adult programmes); the BBC's 160 to 180 words per minute is the equivalent for English;
- break at phrase boundaries, never inside a number or between a number and its unit;
- 44 px (landscape) or 36 to 44 px (narrow), weight 500, `text` on a `sunken` plate at 88% opacity with a 24 px horizontal and 14 px vertical padding and 6 px radius;
- sentence case, no emoji, no all caps.

`narration.captions` cuts the text, `scenes.render_scene_svg(..., caption=...)` draws the plate and `checks.check_text` reports `caption_speed`.

## Words on screen

One idea per scene. The headline states it, the visual proves it, and nothing else competes. `layout_issues` counts the words on screen that contain a letter (axis numbers, dates and values are not counted; the footer and the caption are not counted) and warns as `text_density` above the limit for the scene kind.

| Kind | Words | Kind | Words |
|---|---|---|---|
| `title` | 24 | `table` | 60 |
| `kpi` | 40 | `callout` | 36 |
| `line` | 45 | `compare` | 40 |
| `bars` | 45 | `heatmap` | 40 |
| `news` | 100 | `sources` | 60 |
| `timeline` | 60 | `outro` | 45 |

Limits that depend on size, reported as errors:
- a headline that needs more than 3 lines at the smallest step of its role (headlines take 2 lines whenever a size of the scale allows it; the title scene allows 4);
- more than 4 series in a line scene, more than 10 bars on portrait or 12 on landscape, more than 6 table rows on narrow canvases or 8 on landscape, a heatmap larger than 6 × 6 on narrow canvases or 8 × 8 on landscape (`table_size`);
- content that does not fit its box: 3 news cards on a 1080-wide canvas rarely fit, so show 2 there;
- more than 4 annotations in a line scene.

## Scenes

Every scene has a takeaway headline (except the title, which has a display headline, and the outro), the visual, a footer with the source names and the `as_of` date in mono (except the title and the outro, where the date is part of the scene) and the reserved caption zone.

| Kind | Layout |
|---|---|
| `title` | Accent bar, kicker, display headline, subtitle, a hairline, then date and sources in mono. Block placed slightly above the optical centre. |
| `kpi` | 1 to 3 figures: label, a large tabular numeral, the delta with sign, triangle and, when present, the context. Columns on landscape, rows on portrait. A hairline above each figure; no tiles. |
| `line` | Unit title, thin gridlines, axis labels in `text_3`, the subject in `text`, the benchmark dashed, other series `c1`…, an end marker and direct label (name and last value) for every series, annotations with leader lines and short dated labels. Nice ticks; month names in the video's language. |
| `bars` | Horizontal bars ranked by value from a zero baseline, labels at the left, values at the bar ends, the highlighted bar in `accent`, negatives to the left of the baseline in `down` with a minus sign. |
| `news` | 1 to 3 headline cards: source name and time in mono, the headline, an optional summary, an optional chip "Trùng với …" / "Coincided with …" with the market move. A card is a flat `surface` rectangle with no nested card. |
| `timeline` | A vertical rule with a dot per event: date, label, optional detail. 2 to 8 events. |
| `table` | Header on a strong rule, one hairline per row, no zebra. Text left, numbers right and tabular, signed cells in `up` or `down`. Units in the header. |
| `callout` | One statement, large, attribution below it in `text_2`. |
| `compare` | Two halves split by a hairline and a small "vs": label, figure, caption. |
| `heatmap` | Square cells with the value printed, row and column labels, a stepped diverging legend. Correlation uses `c2` (negative) to `c1` (positive); gain and loss use `down` to `up`. |
| `sources` | One row per source: name, then published date and shortened URL in mono. |
| `outro` | The disclaimer in body size, the credit "Made with VietQuant" in `text_3`, the date in mono. No logo art. |

## Charts

- Show the data: thin `line` gridlines, axes in `text_3`, no glow, no gradient, no shadow, no 3-D.
- Label directly. Each line ends in a marker with its name and last value; there is no legend. Names that are too long wrap to two lines.
- Annotate with a leader line from the point to a short label (date and 2 to 6 words). An annotation says what happened on that day, never why the price moved. On 1080-wide canvases there is no room for labels above the plot, so the point carries a number and a key under the axis lists the number, date and label.
- An end label sits next to its marker; when labels are pushed apart to avoid collisions, a dot in the series colour replaces the connecting line, so no steep connector crosses the plot.
- Area fills are 12% of the series colour or less (the subject's area uses 7% of `text`).
- Bars start at zero and the zero line is drawn. Line charts may start above zero, and the axis labels say so by showing the values.
- Units sit in the unit title or in the labels. Dates on the axis are in the video's language ("Th3 2026", "Mar 2026").
- Charts show their last value, and the value is the figure in the narration.
- One series keeps one colour in every scene. More than four series become a table, or bars of the last values.
- Heatmaps print the value in every cell, so colour is never the only cue.

## Motion

Motion only shows what arrives next. It never decorates.

- A **build** is one reveal step inside a scene: `Scene.builds` steps, `render_scene_svg(build=n)` draws the frame after step *n*, and each step's elements carry `data-build="n"` so the player can fade them in.
- What appears at each step:
  - `title`: 1 headline, 2 kicker, subtitle and provenance;
  - `kpi`, `news`, `timeline`, `table` rows, `sources`: one item or row per step, spread across the builds;
  - `line`: 1 axes, unit and headline, 2 series and end labels, 3 annotations;
  - `bars`: 1 headline and baseline, 2 neutral bars and values, 3 the highlight;
  - `callout`, `outro`: 1 the text, 2 the attribution or credit;
  - `compare`: 1 the left half, 2 the right half;
  - `heatmap`: 1 everything.
- Each step takes 300 to 600 ms: opacity from 0 to 1 with a rise of at most 12 px for text, a left-to-right reveal for lines (600 ms), bars growing from the baseline (400 ms). Easing is `cubic-bezier(0.23, 1, 0.32, 1)` (ease-out).
- Scenes change with a cut or a 300 ms cross-fade.
- Never: bounce or elastic easing, count-up numbers, spinning, zooming or panning on data, parallax, shake, flashing, looping motion, animated gradients.
- Reduced motion (the `prefers-reduced-motion` setting and any `--reduced-motion` encode) replaces every build with a cut: all of a scene's elements appear at once.

## Never

- Gradients, gradient text, glows, glass, blurred colour blobs, drop shadows.
- Neon on near-black, purple or indigo as a default, crypto-style rocket, flame, coin or arrow clip art.
- Stock-ticker tape, scrolling numbers, flashing prices, countdown bars.
- 3-D charts, pie charts for comparisons, gauges, dual axes that suggest a correlation.
- Emoji as icons, exclamation marks, tracked uppercase labels, all-caps headlines.
- Red and green as the only cue: gains and losses carry a sign and a triangle or a word.
- Cards inside cards, coloured stripes down one side of a box, grids of identical icon cards.
- Count-ups, bounce, zoom on data, fade-ins longer than 600 ms.
- Words that promise or advise: "chắc chắn", "đừng bỏ lỡ", "guaranteed", "buy", "sell". The text lint (`vietquant.studio.textcheck.compliance_issues`) runs on the narration and on the on-screen text.
- Four or more items from this list on one frame.

## Audit

`vietquant.video.layout.layout_issues` renders the final state of every scene in the storyboard's format and platform, with the storyboard's theme, and fails with an `error` when:
- `overflow`: a text does not fit its box at the smallest step of its role, or a measured line is wider than its container;
- `safe_zone`: any text box leaves the platform's safe box;
- `min_font`: text below 28 px (landscape) or 34 px (narrow);
- `contrast`: a text and background pair below 4.5:1 (3:1 for numerals of 56 px or more);
- `overlap`: two text boxes intersect;
- `too_many_series`, `too_many_bars`, `table_size`: the limits above.

It reports a `warning` for `text_density`. The caption zone is audited once per storyboard with the longest allowed caption.

Check by eye as well, in both themes and in portrait and landscape, on a phone-sized preview (about 390 px wide) and on a 1080p screen:
- the headline reads in one second at phone size and no other element competes with it;
- the chart shows one thing, the highlighted series or bar is the one the headline names;
- left edges align, gaps between groups are larger than gaps inside groups;
- no number is cut, no label touches a line, no end labels overlap;
- the footer names the source and the date;
- fewer than four items from [Never](#never) appear.

## Sources

- [Interface design](design.md) in this repository: tokens, type rules, charts and the list of things to avoid.
- Netflix, [Timed Text Style Guide: General requirements](https://partnerhelp.netflixstudios.com/hc/en-us/articles/217350977-Timed-Text-Style-Guide-General) (42 characters per line, two lines, reading speed); BBC, [Subtitle guidelines](https://www.bbc.co.uk/accessibility/forproducts/guides/subtitles/) (line length, words per minute, line breaks).
- W3C, [Web Content Accessibility Guidelines 2.2: contrast (minimum)](https://www.w3.org/TR/WCAG22/#contrast-minimum), for the 4.5:1 and 3:1 thresholds and the relative-luminance formula.
- Meta, [safe zones for Reels and Stories](https://www.facebook.com/business/help/980593475366490); Google, [universal safe zones for video ads on YouTube](https://support.google.com/google-ads/answer/13547298); TikTok, [In-Feed ads safe-zone file](https://ads.tiktok.com/resources/help/article/tiktok-auction-in-feed-ads); EBU, [R 95: safe areas for 16:9 television production](https://tech.ebu.ch/docs/r/r095.pdf).
- Financial Times, [Visual Vocabulary](https://github.com/Financial-Times/chart-doctor/tree/main/visual-vocabulary) and Alan Smith's Chart Doctor; Datawrapper, [Academy](https://academy.datawrapper.de/) on direct labels, annotations, zero baselines and colour.
- Okabe and Ito, [Color Universal Design](https://jfly.uni-koeln.de/color/).
- Be Vietnam Pro, [typeface repository](https://github.com/bettergui/BeVietnamPro), designed for Vietnamese diacritics.
- Emil Kowalski, [animations on the web](https://emilkowal.ski/ui/great-animations), for ease-out curves and restraint.
- Edward Tufte, *The Visual Display of Quantitative Information*.
