---
description: "Connect an AI agent over MCP, let it read run tables as resources, see charts as PNG images and chart macro series as of a date."
---

# Tutorial 28: AI agents that read the data and see the charts

An agent that only gets a Sharpe ratio back cannot check it. This tutorial connects an AI agent to VietQuant over the Model Context Protocol (MCP) so that it can do three things. It can run counted backtests, as before. It can read the tables behind each result. And it can look at charts of them as images. Then it draws the same charts from the shell, for agents that read image files rather than speak MCP.

Everything is synthetic and seeded, and nothing touches the network. Every output below was produced by the commands shown.

**Prerequisites:** [Tutorial 1](01-first-backtest.md). Read [MCP server for AI agents](../mcp.md) for the guard rails (trial budget, lockbox) this tutorial takes for granted. Allow about 15 minutes, and run every command from the repository root.

## 1. Connect an agent

For Claude Code:

```bash
claude mcp add vietquant -- vietquant mcp --study demo --max-trials 50 --seal 2021-01-01
```

[MCP server for AI agents](../mcp.md#run-it) has the matching configs for Claude Desktop, Codex, Cursor and VS Code. From now on the agent sees tools, resources (`vietquant://...`), prompts and the agent guide at `vietquant://guide`. It needs nothing else. The rest of this tutorial plays the agent's part with a small script, so you can see exactly what goes over the wire.

## 2. One scripted session

`examples/agents/mcp_session.py` starts `vietquant mcp` over stdio, which is the transport Claude Code and Codex use. Through it, the script:

1. loads a synthetic dataset;
2. runs one backtest;
3. reads the run's equity table as a resource;
4. asks for three charts;
5. reads a fourth chart as a resource;
6. reads the study report.

```bash
python examples/agents/mcp_session.py /tmp/vq28
```

```text
protocol 2025-11-25, 47 tools
dataset ds_73b87b1be8: ['AAA', 'BBB', 'CCC', 'DDD'], research view ends 2020-12-31 (580 bars)
backtest trial 1: total return 36.35%, Sharpe 1.09, max drawdown -18.87%
resource links: vietquant://runs/1/summary.json, vietquant://runs/1/equity.csv, vietquant://runs/1/trades.csv, vietquant://runs/1/charts/equity.png
equity.csv: 580 rows, columns timestamp,equity,cash,drawdown,return
chart equity: image/png; Equity curve, 2019-06-01 to 2020-12-31, 580 bars. Strategy equity: first 1,000,000, last 1,363,484, min 971,287 (2019-08-15), max 1,380,818 (2020-12-30).
chart monthly: image/png; Monthly returns heatmap, 2019 to 2020, 19 months. Best +13.98% (2020-03), worst -9.54% (2020-02); 9 up months.
chart prices: image/png; Close prices rebased to 100 at each symbol's first bar, 2019-06-01 to 2020-12-31, 580 bars. AAA: first 100.00, last 165.27, min 89.08 (2019-06-16), max 170.01 (2020-12-30).
resource drawdown.png: image/png
study: 1 trial(s), verdict insufficient
```

What to notice:

- **Use the handle the server returns.** The identifier here is from the v2 data fingerprint. Clients should not derive it from the symbol list, seed or digest prefix.

- **The lockbox holds.** The dataset has 600 days from 2019-06-01, but the server was started with `--seal 2021-01-01`. The dataset, the backtest, the CSV and every chart therefore stop at 2020-12-31. No tool or resource returns a bar from the sealed segment.
- **Results point at their data.** `backtest` returns `resource_link` blocks. The agent reads `equity.csv` with `resources/read` and can recompute the drawdown itself instead of trusting the summary.
- **A chart is an image plus its numbers.** `chart` returns an MCP image block (PNG), which a vision model sees. It also returns a text description with the first, last, min and max values and the period, which a model without vision can use, and which you can check against the CSV. `/tmp/vq28/equity.png` is the image the agent received:

![Equity of the sma_crossover strategy against the benchmark, 2019-06 to 2020-12, as the agent received it](../assets/agents-equity.webp)

- **Reading is free and searching is counted.** The study counts one trial, the backtest. Reading tables and drawing charts never records a trial. With one trial the verdict is `insufficient`, and it stays that way until the evidence supports more.

## 3. Charts from the shell

Agents that work through a terminal, such as Claude Code or Codex without MCP, can open image files. `vietquant chart` draws the same charts as files and prints the same description. The [synthetic macro store](27-world-macro-data.md) of tutorial 27 has one revised value: March 2026 inflation was first published as 1.98% and revised to 1.53% on 2026-06-05. Chart it as known on two dates:

```bash
python examples/macro/make_store.py /tmp/vq28m > /dev/null
vietquant chart macro demo:VN_CPI_YOY --store /tmp/vq28m/macro.sqlite --as-of 2026-05-01 --out /tmp/vq28/cpi-may.png
vietquant chart macro demo:VN_CPI_YOY --store /tmp/vq28m/macro.sqlite --as-of 2026-07-01 --out /tmp/vq28/cpi-jul.png
```

```text
wrote /tmp/vq28/cpi-may.png
Synthetic Vietnam CPI, year on year, 39 observations (M), 2023-01-31 to 2026-03-31, as of 2026-05-01. Unit: percent. Values: first 4.84, last 1.98, min 1.96 (2024-03-31), max 5.31 (2025-04-30).
wrote /tmp/vq28/cpi-jul.png
Synthetic Vietnam CPI, year on year, 41 observations (M), 2023-01-31 to 2026-05-31, as of 2026-07-01. Unit: percent. Values: first 4.84, last 2.25, min 1.53 (2026-03-31), max 5.31 (2025-04-30).
```

In May, the last point is March at 1.98%. By July, March reads 1.53% and has become the series minimum. An agent that drew the July chart to explain a May decision would be using a number nobody had in May. The MCP `macro_series` and `chart` tools take the same `as_of`. Start the server with `--macro-store /tmp/vq28m/macro.sqlite` to let the agent ask for it.

`vietquant chart csv FILE --x COL --y COL[,COL]` charts any CSV, `chart run PAYLOAD` charts a run saved with `vietquant lab backtest CONFIG --payload`, and `chart data SPEC` charts a JSON data spec. Every command takes `--out` with `.png` or `.svg`.

## 4. Charts with no files at all

`vietquant tool` is the closed, file-free JSON interface. `chart_render` turns an agent's own numbers into a chart and returns it inline:

```bash
echo '{"method": "chart_render", "params": {"kind": "bar", "title": "Trades by board", "data": {"categories": ["HOSE", "HNX", "UPCoM"], "values": [12, 5, 3]}}}' | vietquant tool
```

The answer carries `png_base64`, the SVG text, the description, `width` and `height`. The PNG decodes to a 1600x840 image, which is the 800x420 chart at scale 2.

## 5. Where to go next

- [MCP server for AI agents](../mcp.md) lists every tool, resource, prompt and option. It also covers the Streamable HTTP transport (`--http`) and the MCP Apps dashboard view that hosts such as Claude can show inline.
- [Visualization](../visualization.md#png-output) covers `SvgChart.png()` and `svg_to_png` for your own reports.
- [World macro data](27-world-macro-data.md) shows how the point-in-time store behind `macro_series` is built.
