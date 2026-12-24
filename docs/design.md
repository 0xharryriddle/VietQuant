# Interface design

This page is the design contract for the local app (`vietquant app`) and the HTML dashboards (`--html`, `render_dashboard`). Every visual decision in `src/vietquant/app/static/` and `src/vietquant/viz/assets/` traces to a token or a rule here. Change the contract first, then the code.

The rules come from published guidance on generic, default-driven interfaces and on product interfaces, listed under [Sources](#sources). The rules agree on one thing: generic interfaces are a pile of defaults that nobody chose. The fix is a small set of decisions, written down and applied everywhere.

## Register and signature

VietQuant is a research instrument, used for hours by people who read numbers for a living. It follows the product register:
- standard controls and navigation;
- dense where the data is dense;
- quiet everywhere else.

Nothing animates for show, and no screen is styled like a landing page.

The one memorable element is the **run statement**. Every finished run opens with one plain sentence that says what happened and compared with what. For a moving-average crossover (20 and 100 bars) on four synthetic instruments it reads: "Lost 26.9% over 1,260 bars; the benchmark lost 10.4%." Under it, a provenance line in mono gives the facts needed to reproduce the run: data, seed, bars, duration and the time it finished. This is the product's promise, that every number can be checked, made visible. The rest of the interface stays out of its way.

## Tokens

The tokens live once, at the top of `viz/assets/dashboard.css`. The app loads that file first, so the app shell and every dashboard share one palette. `dashboard.js` reads the same custom properties when it draws a chart, and draws again when the theme changes. The only colour literals outside the token block are the fallbacks that keep a chart readable if a property is missing.

### Colour

Neutrals are tinted slightly green-grey (OKLCH hue 165, chroma ≤ 0.012): the pale green of engineering computation paper. There is one accent, a fountain-pen blue (hue 250 to 255), used only for the primary action, the current selection, links and focus. Gains and losses keep the market's own convention, green and red. Each is paired with a sign or a word, so colour is never the only cue.

| Role | Token | Light | Dark |
|---|---|---|---|
| Canvas | `--bg` | `#f4f8f6` | `#141715` |
| Panels, inputs | `--surface` | `#fcfdfc` | `#1a1e1c` |
| Table heads, code, wells | `--sunken` | `#edf1ef` | `#0f1211` |
| Dividers | `--line` | `#d9dedb` | `#2d322f` |
| Control borders (≥ 3:1) | `--line-strong` | `#878e8b` | `#676e6a` |
| Primary text | `--text` | `#19201d` | `#e3eae6` |
| Secondary text | `--text-2` | `#4a524e` | `#b2b9b6` |
| Tertiary text, meta (≥ 4.5:1) | `--text-3` | `#676e6a` | `#8d9491` |
| Action, selection, focus | `--accent` / `--accent-hover` / `--accent-soft` | `#155aa7` / `#004893` / `#e0ecfc` | `#73b0ee` / `#8cc3fc` / `#21374e` |
| Text on accent | `--accent-fg` | `#ffffff` | `#141715` |
| Gain | `--up` / `--up-soft` | `#21763c` / `#e3f6e6` | `#65c67d` / `#1c3121` |
| Loss, error | `--down` / `--down-soft` | `#b6322b` / `#ffe9e5` | `#f0796b` / `#3f221f` |
| Caution | `--warn` / `--warn-soft` | `#915c08` / `#fdf1d8` | `#e3b667` / `#382c15` |
| Benchmark, reference series | `--bench` | `#818885` | `#7b827f` |

All text roles pass WCAG 4.5:1 on `--bg`, `--surface` and `--sunken` in both themes, and control borders pass 3:1.

**Chart series.** The subject of a chart, such as the strategy's equity, is drawn in `--text`. A benchmark or reference is `--bench`, dashed. Other categories take `--c1` to `--c7` in order:

| Token | Light | Dark |
|---|---|---|
| `--c1` blue | `#1666aa` | `#73b0ee` |
| `--c2` orange | `#d27908` | `#f3ae58` |
| `--c3` teal | `#178771` | `#64c6ad` |
| `--c4` purple | `#a04c9a` | `#d991d2` |
| `--c5` olive | `#778a2d` | `#b4c96d` |
| `--c6` violet | `#554a88` | `#a39bda` |
| `--c7` vermilion | `#ab3415` | `#ee8266` |

The palette is derived from the Okabe–Ito colour-blind-safe set. One series keeps one colour on every chart of a run. More than seven categories become small multiples or a table, never more hues. Heatmaps use one diverging scale, `--down` to `--surface` to `--up` (or `--c1` for correlation), with a legend.

The theme follows the system. The sidebar's theme switch stores `system`, `light` or `dark` per device, and transitions are suppressed while the theme changes.

### Type

- **UI and numbers:** `-apple-system, BlinkMacSystemFont, "Segoe UI Variable Text", "Segoe UI", "Noto Sans", Ubuntu, Cantarell, "Helvetica Neue", Arial, sans-serif`. Numbers use the same face with `font-variant-numeric: tabular-nums`, so columns, KPIs and timers line up without turning the screen into a terminal.
- **Mono:** `ui-monospace, "SF Mono", "Cascadia Mono", "Segoe UI Mono", Menlo, Consolas, "DejaVu Sans Mono", monospace`. Mono is only for identifiers, file names, paths, config JSON, hashes and the provenance line.
- **Scale (px):** 12 meta and captions, 13 table cells, labels and help, 14 body and controls, 16 section titles, 20 page titles, 28 the run statement's figure. Line height is 1.45 for text and 1.25 for titles.
- **Weights:** 400, 500 and 600 only. Weight never changes on hover or selection.
- **Case:** sentence case everywhere. No tracked uppercase labels, no eyebrow labels above headings, no section numbers on things that are not steps.
- **Typography details:** a real minus sign (−) for negatives and a non-breaking space between a number and its unit. `text-wrap: balance` on headings and `pretty` on prose, with prose kept under 75 characters per line.

### Space, shape, elevation, motion

- **Spacing:** 4, 8, 12, 16, 24, 32 and 48 px (`--sp-1` to `--sp-7`). Space inside a group is tighter than space between groups, and space above a heading is larger than space below it.
- **Radii:** three, by role. 4 px for controls and chips, 6 px for panels and tables, 10 px for overlays. A nested radius never exceeds its parent's.
- **Elevation:** resting surfaces use a 1 px `--line` border and no shadow. Only overlays (the command palette, toasts, menus) get a shadow. Cards never nest.
- **Motion:**
  - Durations: 120 ms for feedback and 180 ms for state changes, on `cubic-bezier(0.23, 1, 0.32, 1)`.
  - Only `opacity`, `transform` and colour are animated.
  - Nothing animates on page load, on keyboard actions, on frequent actions (navigation, tab switches, the palette) or in charts.
  - `prefers-reduced-motion` removes movement and keeps colour state changes.

## Components and behaviour

**Shell.** A fixed sidebar holds the wordmark, navigation grouped by job (Research, Market microstructure, Workspace), the command palette (⌘K or Ctrl+K), the theme switch and the version. The page title sits at the top left of the work area, and the current page is in the URL.

**Configure, run, read.** Every run page has the same two panes:
- **Configuration (left):**
  - A preset picker, then sections of fields, then a sticky action bar.
  - The primary button names the action ("Run backtest", "Simulate order book"). It keeps its label while the run is working, and it runs with ⌘Enter or Ctrl+Enter.
  - "Edit as JSON" switches the same configuration to raw JSON.
- **Results (right):**
  - Before the first run, a plain description of what the run will do with the current settings.
  - During a run, the operation, the elapsed time and a Cancel button.
  - After a run, the run statement, its provenance, the export actions and the dashboard.
  - If the configuration changes after a run, the results say so and offer to run again.
  - A failed run keeps the configuration, shows the server's message where the results would be and offers "Try again".

**Fields.**
- Every field has a visible label outside the input, written in the user's words ("Fast window", not `fast`), with units in the label or as a suffix.
- Optional fields say so, and show their default.
- Numbers are text inputs with `inputmode="decimal"`, so the browser locale never turns `0.7` into `0,7`.
- A field is validated when it loses focus. The error appears under the field and says how to fix it ("Enter a whole number from 30 to 10,000."). Running with invalid fields focuses the first one.
- Advanced sections are collapsed until they are used.

**KPIs.**
- A run shows at most four headline figures. Each one has context: a comparison, a period or a sign.
- The other metrics sit in a compact two-column list on rules, not a wall of tiles.
- Precision is set per kind of metric: percentages to 2 decimals, ratios to 2, counts to 0.

**Charts.**
- Show the data: thin `--line` gridlines, axes in `--text-3`, no glow, no gradients and no shadows.
- Area fills are 12% of the series colour or less.
- Bars start at zero, and axes carry units.
- Label series directly when there is room, otherwise with a legend placed next to the chart.
- Under the equity curve, the drawdown panel shares its x-axis.
- The 3-D views are optional and never the default view.

**Tables.**
- Numbers are right-aligned and tabular, text left-aligned, units in the header.
- Headers stick and sort, with a visible direction.
- One row separator, with no zebra striping on top of borders.
- Header cells align with body cells.

**States and copy.**
- Every view designs its empty, loading and error states, and each one offers a next step.
- Buttons are a verb plus an object.
- Errors say what failed and how to fix it, and never apologise.
- No hype words, no welcome copy, no emoji, no `→` decoration.
- Simulated and paper results always carry their caveat.
- Generated data says so, with its seed, in the provenance line and as the first note, on screen and in every export. A seed that the run did not record is never shown.
- A study's numerical verdict is never shown without its eligibility (blocked, limited, or eligible within the recorded study).
- A form never asks for more than the server needs: a field the server fills in is optional and shows the server's default.
- A run moves keyboard focus only on purpose: the run button keeps it while the run works, and in the one-column layout the results come into view and take focus.

## Never

- Gradients, gradient text, glows, glass, blurred colour blobs.
- Purple or indigo by default, or neon on near-black.
- Grids of identical cards made of an icon, a title and a line of text.
- Cards inside cards.
- Coloured stripes down one side of a box.
- Tracked uppercase labels, mono for everything, emoji as icons.
- Count-ups, pulsing dots on static status, fade-in reveals, bounce easing, `transition: all`.
- Placeholder text instead of a label, disabled buttons with no reason given, tooltips that carry errors.
- KPI tile walls without context, sparklines without data behind them, gauges, pie charts for comparisons.
- Status shown by colour alone.

## Audit

Check a page in its default, loading, empty, error and finished states, in light and dark, at 1440 × 900 and at 390 px wide. It fails if:
- a raw colour or spacing value appears outside the tokens;
- text contrast is below 4.5:1;
- a number column is not tabular and right-aligned;
- a run has no visible state;
- an input has no visible label;
- the run statement and the main chart do not fit the first screen at 1440 × 900;
- four or more items from [Never](#never) appear on one screen.

## Sources

- Anthropic, [frontend-design skill](https://github.com/anthropics/skills/blob/main/skills/frontend-design/SKILL.md) and [prompting for frontend aesthetics](https://platform.claude.com/cookbook/coding-prompting-for-frontend-aesthetics).
- Paul Bakaus, Impeccable, on [generic-interface patterns](https://impeccable.style/slop) and [anti-patterns](https://impeccable.style/anti-patterns); [repository](https://github.com/pbakaus/impeccable).
- Vercel, [Web Interface Guidelines](https://vercel.com/design/guidelines) ([agent rules](https://github.com/vercel-labs/web-interface-guidelines/blob/main/AGENTS.md)); Rauno Freiberg, [Web Interface Guidelines](https://interfaces.rauno.me/).
- Anti Web Slop, [what gives away an AI-made website (500+ sites)](https://antiwebslop.com/en/guides/what-gives-away-ai-generated-websites); Carlo D'Agnolo, [30 AI design slop indicators](https://carlodagnolo.com/resources/posts/ai-design-tells); Mowgli, [why every AI-built app looks the same](https://mowgli.ai/blog/why-ai-built-apps-look-the-same); [frontend-slop-guard](https://github.com/airtaxi/frontend-slop-guard); Open Design, [anti-AI-slop](https://github.com/nexu-io/open-design/blob/main/craft/anti-ai-slop.md).
- Emil Kowalski, [animations on the web](https://emilkowal.ski/ui/great-animations).
- Nielsen Norman Group, [10 usability heuristics](https://www.nngroup.com/articles/ten-usability-heuristics/), [form design](https://www.nngroup.com/articles/web-form-design/), [error messages](https://www.nngroup.com/articles/errors-forms-design-guidelines/), [response times](https://www.nngroup.com/articles/response-times-3-important-limits/).
- [Laws of UX](https://lawsofux.com/).
- Edward Tufte, *The Visual Display of Quantitative Information*; Stephen Few, [Common pitfalls in dashboard design](https://www.perceptualedge.com/articles/Whitepapers/Common_Pitfalls.pdf).
- Adam Wathan and Steve Schoger, *Refactoring UI*.
- Okabe and Ito, [Color Universal Design](https://jfly.uni-koeln.de/color/).
