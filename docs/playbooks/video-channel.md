# Playbook: a finance explainer video channel

One person, a short video per finding. VietQuant makes the *material* (data package, scenes as SVG and animated HTML, captions, a script); you add a voice and a video editor. It does not encode video or generate a voice.

The pipeline: **question → backtest → card with series → video brief → storyboard → checked bundle → your edit → upload.** Each stage is a command, and each stage can refuse.

## What you need

- VietQuant installed; a screen recorder or video editor that takes SVG, PNG or HTML scenes and an SRT file (DaVinci Resolve, CapCut, Premiere, `ffmpeg`).
- Your own voice or a text-to-speech tool you are licensed to use. `vietquant video retime` re-times scenes to the measured voice-over.
- For PNG frames: the optional PNG engine (`vietquant video export` reports `png engine: none` when it is absent; SVG always works).

## 1. A finding with series

Run a backtest and keep its payload, which has the equity curve and the benchmark. Build the card (see [Making a card by hand](../products.md#making-a-card-by-hand)) and attach the two curves as `series` artifacts. A card without series cannot become a video, and says so:

```console
$ vietquant lab backtest lab.json --payload payload.json > summary.json
$ python lab_card.py lab.json summary.json card.json
card backtest-3e022fb2857e
$ vietquant product make card.json --as video-brief --out brief.json
vietquant: error: video brief: the card stores no series. Add artifacts of kind 'series' (id, name, role 'subject' for one of them, points [[YYYY-MM-DD, value], ...] or a CSV/JSON path) or one artifact of kind 'brief', or rerun the card's command with an option that stores the equity curve
```

Attach the curves (this script is 15 lines and uses only the payload):

```python
# add_series.py: python add_series.py card.json payload.json card_series.json
import json, sys
from dataclasses import replace
from datetime import UTC, datetime
from vietquant.card import load_card

card = load_card(sys.argv[1])
payload = json.load(open(sys.argv[2]))
days = [datetime.fromtimestamp(t / 1000, UTC).date().isoformat() for t in payload["series"]["t"]]

def series(key, name, role):
    base = payload["series"][key][0]
    return {"kind": "series", "id": key, "name": name, "unit": "index", "role": role,
            "points": [[d, round(v / base * 100, 4)] for d, v in zip(days, payload["series"][key])]}

card = replace(card, artifacts=(series("equity", "SMA 10/40 equity", "subject"),
                                series("benchmark", "Buy and hold", "benchmark"))).sealed()
card.write(sys.argv[3])
```

```console
$ python add_series.py card.json payload.json card_series.json
series: 250 points each; card backtest-3e022fb2857e
```

Exactly one series must have `role: "subject"`; a benchmark is optional. Series can also be `"path": "equity.csv"` (columns `date,value`, with an optional `sha256`).

## 2. Brief, storyboard, checks, bundle

```console
$ vietquant product make card_series.json --as video-brief --out brief.json
wrote brief.json
$ vietquant video analyze brief.json | head -12
{
  "as_of": "2025-09-07",
  "lang": "en",
  "facts": [
    {
      "key": "equity_last",
      "value": 139.1457,
      "kind": "number",
      "label": "SMA 10/40 equity: latest value",
      "decimals": 2,
      "source": "vietquant-card"
    },
$ vietquant video plan brief.json --out storyboard.json
wrote storyboard.json
$ vietquant video check storyboard.json
0 error(s), 0 warning(s)
$ vietquant video export storyboard.json --out bundle
wrote bundle (64 files, 31 frames)
png engine: none; duration 135.8 s
checks: 0 error(s), 0 warning(s)
open bundle/preview.html
```

What the bundle holds (real listing): `script.md` (the narration), `captions.srt` and `captions.vtt`, `frames/` (one SVG per scene and build), `animated/` and `components/` (animated SVG and HTML), `animation.json`, `timeline.json`, `storyboard.json`, `facts.json`, `sources.json`, `checks.json`, `cover.svg` and `preview.html`. Open `preview.html` to watch the scenes.

Things the pipeline does for you:

- The brief is validated strictly: ascending dates, no observation after `as_of` (no look-ahead), known sources. The card's source is named `Synthetic data, Research Card …` when the card's data is synthetic, and the video's sources scene says so.
- Every number in the narration is a fact computed from the series (`facts.json`); `video check` audits wording, number provenance, layout and pacing. News items, if you add them to the brief, are reported as coincidences with price moves, never causes.
- The template defaults to `explainer` (landscape). Change it with `--template market_wrap` (portrait, for Shorts and Reels), `--platform` and `--target-seconds`:

```bash
vietquant product make card_series.json --as video-brief --template market_wrap --platform generic --target-seconds 45 --out brief_short.json
```

## 3. Voice and edit

Read `script.md` aloud, or feed it to a text-to-speech tool you may use commercially. Measure the scene lengths and re-time the storyboard so captions and scenes follow your voice:

```bash
echo '{"hook": 7.5, "line": 12.0}' > durations.json   # scene ids from storyboard.json, seconds you measured
vietquant video retime storyboard.json durations.json --out storyboard_timed.json
vietquant video guide                                    # the full agent workflow, in Markdown
```

Import the frames or the animated scenes and `captions.srt` into your editor. Put the card's claim and verdict in the video description with the link to the card page:

```bash
vietquant product make card_series.json --as pitch --out card-page.html
```

Put the disclaimer on screen and in the description: *Historical statistics, not investment advice* / *Thống kê từ dữ liệu quá khứ, không phải khuyến nghị đầu tư*. The brief's notes carry the claim and the card's limits into the video so they are not forgotten in the edit.

## Compliance notes (Vietnam)

The full reading of the rules, with sources, is in [the newsletter playbook](newsletter.md#compliance-in-vietnam). **It is not legal advice.** For video:

- A channel that explains how a method works and shows results on synthetic or historical data is education. A channel whose videos end in "so this is the stock to buy", or that shows price targets, is giving **securities investment consulting** (Law on Securities 54/2019/QH14, Article 4(32)), which needs an SSC licence; the SSC said in April 2026 that posting buy, sell and hold recommendations on social networks without one is a violation of Article 12(4) and it has fined a company for it.
- The compliance lint refuses advisory phrases in the brief and the products. Thumbnails, titles and spoken ad-libs are outside it; the lint cannot hear you. Do not say what a viewer should do with a named security.
- Do not present simulated results as something you or your viewers earned. Keep "synthetic" and "simulation" on screen.
- Paid memberships that unlock **calls** are the licensed activity in disguise. Memberships that unlock the cards, configs and data are not recommendations.
- Platform rules (YouTube, TikTok, Facebook) on financial content and on disclosure of sponsorship apply on top; read each platform's current policy.

## Pricing ideas

No income is promised; most channels earn little for a long time.

- **Platform revenue and sponsorship**, disclosed as sponsorship. Never let a sponsor change a conclusion.
- **Memberships** that unlock the reproducible material: card JSON, configs, the bundle's data package, a monthly Q&A about methods.
- **A paid mini-course** that walks through one study end to end with the commands of this guide.
- **Custom explainer videos** for a company or a course: you deliver the bundle plus your edit, under a written scope that excludes recommendations about specific securities.

## Honest limits

- VietQuant produces material, not a finished video; voice, taste and the edit are yours.
- The PNG engine is optional; without it you get SVG and HTML.
- A good-looking chart of a backtest is still a backtest. The sources scene and the card's limits are there so the video does not oversell.
