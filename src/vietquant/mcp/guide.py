"""Agent guide resources (``vietquant://guide``) and the built-in prompts."""

from __future__ import annotations

from typing import Any

from vietquant.mcp.registry import (
    Prompt,
    PromptArgument,
    Resource,
    ResourceContents,
    ResourceNotFound,
    ResourceTemplate,
    embedded_text,
    text_block,
)
from vietquant.mcp.tools import ResearchSession

GUIDE_URI = "vietquant://guide"
GUIDE_TEMPLATE = "vietquant://guide/{topic}"
MARKDOWN = "text/markdown"

_WORKFLOW = """\
## Workflow

1. `markets` and `strategies` list what exists; `budget` shows the trial budget and the lockbox.
2. Load data: `dataset_synthetic`, `dataset_load_csv` (only under an operator-granted root) or a
   data tool. Every dataset gets a handle such as `ds_1a2b3c4d5e`.
3. Form ONE hypothesis before you run anything. Write it down in your reply.
4. `backtest` (one trial) or a search tool (`optimize`, `walk_forward`, `factor_eval`,
   `factor_mine`; they reserve their trials up front and refuse when the budget is short).
5. Read `study_report` eligibility and reasons before deflated Sharpe, PBO and trial count.
   A significant numeric diagnostic does not override blocked or limited evidence.
6. Read `diagnostics` in the `backtest` result: ranked findings (`high` first), each with
   evidence and a concrete fix. Fix or explain every `high` one before you trust the numbers.
   Then look at the run: read `vietquant://runs/{trial_id}/summary.json` and ask for charts.
7. Only when the config is frozen, call `lockbox_open` once. It cannot be repeated.

Reading and charting never record trials. Backtests, search evaluations, factor candidates and
portfolio allocations do.

## Rules that protect you from fooling yourself

- **Budget**: `--max-trials` caps the whole study including earlier sessions. A refused call ran
  nothing; do not retry with tiny variations.
- **Lockbox**: bars after the seal date are hidden from every tool and resource. You only ever see
  the research view. `lockbox_open` evaluates the sealed segment once with one frozen config.
- **Counting**: report how many trials you ran next to any headline number.
"""

_DATA = """\
## Reading data

Use `resources/list` and `resources/read`. Everything comes from the research view (never the
sealed segment). Large tables are capped in rows; ask for a symbol or a narrower range.

| URI | Content |
| --- | --- |
| `vietquant://study/report.json` | study report: trials, deflated Sharpe, PBO, lockbox state |
| `vietquant://study/trials.csv` | one row per recorded trial |
| `vietquant://datasets/{dataset}/summary.json` | instruments, range, fingerprint |
| `vietquant://datasets/{dataset}/bars.csv` | research-view bars, all symbols |
| `vietquant://datasets/{dataset}/bars/{symbol}.csv` | bars of one symbol |
| `vietquant://runs/{trial_id}/summary.json` | metrics and evidence of a backtest |
| `vietquant://runs/{trial_id}/equity.csv`, `trades.csv`, `orders.csv`, `positions.csv` | tables |
| `vietquant://runs/{trial_id}/dashboard.json` | the dashboard payload of the run |

Encode `/` inside ids as `%2F`. `resources/templates/list` shows every template and
`completion/complete` fills ids. Runs are kept in memory (oldest evicted), so a `backtest` result
lists the resource links to read while it is fresh.
"""

_MACRO = """\
## Macro data

Point-in-time macro series live in a store the operator mounts (`--macro-store`); without one the
macro tools that need a store refuse and say so. Network fetching is off unless the operator
passes `--allow-network`.

| URI | Content |
| --- | --- |
| `vietquant://macro/providers.json` | data providers and what they cover |
| `vietquant://macro/concepts.json` | concept names mapped to provider series |
| `vietquant://macro/regions.json` | countries and groups (ASEAN, EA, OECD ...) |
| `vietquant://macro/catalog.json` | series present in the store |
| `vietquant://macro/series/{series}.json` | meta, points and point-in-time kinds |
| `vietquant://macro/series/{series}.csv` | the points as CSV |

Values are as known at the as-of date: a revised number never leaks backwards. Say which `as_of`
you used when you cite a macro figure.
"""

_CHARTS = """\
## Charts and images

Chart tools return **image content** (PNG, shown to vision models) plus **resource links** to the
same chart as PNG and SVG. Fetch a link with `resources/read`; PNG comes back as a base64 `blob`,
SVG as text.

| URI | Chart |
| --- | --- |
| `vietquant://runs/{trial_id}/charts/{name}` | `equity`, `drawdown`, `returns`, `monthly` |
| `vietquant://datasets/{dataset}/charts/{name}` | `prices.png`, `<SYMBOL>.png`, `correlation.png` |
| `vietquant://macro/charts/{series}.png` | a macro series (`.svg` too) |
| `ui://vietquant/dashboard.html` | interactive dashboard for clients that support MCP Apps |

Names take `.png` or `.svg`. Ask for PNG when you need to look at it, SVG when you need to
embed or diff it. Charts only draw the research view; a chart never records a trial.
Describe what you see before drawing conclusions and check it against the tables.
"""

_EVIDENCE = """\
## Citing evidence

Every tool result carries `evidence`: config hash, data fingerprint, code version, study name,
trial id(s), trial count so far and the sha256 of the canonical result. When you report a result:

- quote the trial id (the integer `evidence.trial_id`) and the trial count at that point;
- quote the dataset handle and fingerprint, and the cost model used;
- give deflated Sharpe / PSR from `study_report`, not only the raw Sharpe;
- say whether the lockbox is still sealed, and never present a number you did not read from a tool
  or resource;
- point to the resource URIs a reader can open to check you (`vietquant://runs/{id}/summary.json`,
  chart links).
"""

_TOPICS: dict[str, tuple[str, str]] = {
    "workflow": ("Workflow and guard rails", _WORKFLOW),
    "data": ("Reading data resources", _DATA),
    "macro": ("Macro data", _MACRO),
    "charts": ("Charts and images", _CHARTS),
    "evidence": ("Citing evidence", _EVIDENCE),
}

_OVERVIEW = """\
# VietQuant agent guide

VietQuant is a research harness: you run backtests and analyses, and every trial is counted so
the result can be judged honestly. Topics: `vietquant://guide/{topic}` for `workflow`, `data`,
`macro`, `charts`, `evidence` (also included below).

## Tool families

- **Study and guard rails**: `study_report`, `budget`, `lockbox_open`.
- **Data**: `markets`, `dataset_synthetic`, `dataset_load_csv`, plus the dataset tools that
  describe and tabulate loaded data.
- **Research**: `backtest`, `strategies`, `optimize`, `walk_forward`, `factor_eval`,
  `factor_mine`, `audit_lookahead`, `labels`, `portfolio_optimize`, `analytics`.
- **Macro**: point-in-time series, concepts, regions and providers (needs a store).
- **Charts and dashboard**: chart tools returning PNG image content and resource links, and a
  dashboard view for clients that support MCP Apps.

Run `tools/list` for the exact names and input schemas.

## URI scheme

```
vietquant://guide, vietquant://guide/{topic}
vietquant://study/report.json, vietquant://study/trials.csv
vietquant://datasets/{dataset}/summary.json | bars.csv | bars/{symbol}.csv | charts/{name}
vietquant://runs/{trial_id}/summary.json | equity.csv | trades.csv | orders.csv | positions.csv
                                | dashboard.json | charts/{name}
vietquant://macro/providers.json | concepts.json | regions.json | catalog.json
vietquant://macro/series/{series}.json | .csv, vietquant://macro/charts/{series}.png | .svg
ui://vietquant/dashboard.html
```

Prompts: `research_plan`, `backtest_review`, `macro_brief`, `chart_explain`.

"""


def _full_guide() -> str:
    parts = [_OVERVIEW.rstrip(), *(body.rstrip() for _, body in _TOPICS.values())]
    return "\n\n".join(parts) + "\n"


def _topic(name: str) -> str:
    if name not in _TOPICS:
        raise ResourceNotFound(f"{GUIDE_URI}/{name}")
    return _TOPICS[name][1]


def _regions() -> tuple[str, ...]:
    from vietquant.macro.regions import group_names

    return tuple(group_names())


def _starting(options: tuple[str, ...], prefix: str) -> list[str]:
    needle = prefix.lower()
    return [o for o in options if o.lower().startswith(needle)]


def _user(*blocks: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"role": "user", "content": block} for block in blocks]


def _guide_block() -> dict[str, Any]:
    return embedded_text(GUIDE_URI, _full_guide(), MARKDOWN)


def _research_plan(args: dict[str, str]) -> list[dict[str, Any]]:
    dataset = args.get("dataset")
    where = (
        f"Use dataset `{dataset}` (read vietquant://datasets/{dataset}/summary.json first)."
        if dataset
        else "Pick or load a dataset first (`markets`, `dataset_synthetic`, `dataset_load_csv`)."
    )
    text = (
        f"Goal: {args['goal']}\n\n{where}\n\n"
        "Write a research plan before running anything:\n"
        "1. State one falsifiable hypothesis and the evidence that would reject it.\n"
        "2. Call `budget` and decide how many trials you can spend; list the configurations you "
        "will test and why each. Do not add variants after seeing results without counting them.\n"
        "3. Read the data (`vietquant://datasets/{dataset}/summary.json`, a chart of prices) and "
        "check coverage, gaps and the research window; remember the lockbox is hidden.\n"
        "4. Run the planned backtests, then read `study_report` (deflated Sharpe, PBO, trial "
        "count) instead of the best single run.\n"
        "5. Decide go / no-go; only then, with one frozen config, consider `lockbox_open`.\n\n"
        "Cite trial ids and resource URIs for every claim."
    )
    return _user(text_block(text), _guide_block())


def _backtest_review(session: ResearchSession, args: dict[str, str]) -> list[dict[str, Any]]:
    trial = args.get("trial_id") or ""
    if not trial:
        latest = session.runs.latest()
        if latest is None:
            return _user(
                text_block(
                    "No backtest has been run in this server session yet. Run `backtest` "
                    "first, then ask for this review again (or pass a trial_id)."
                )
            )
        trial = latest.trial_id
    base = f"vietquant://runs/{trial}"
    text = (
        f"Review backtest trial {trial}.\n\n"
        "Read, in order:\n"
        f"- `{base}/summary.json` (metrics, config, evidence);\n"
        f"- `{base}/equity.csv`, `{base}/trades.csv` and `{base}/orders.csv`;\n"
        f"- the charts `{base}/charts/equity.png`, `{base}/charts/drawdown.png`, "
        f"`{base}/charts/monthly.png` and `{base}/charts/exposure.png` (look at them);\n"
        "- `vietquant://study/report.json` for the study-wide trial count.\n\n"
        "Check and report on each:\n"
        "1. **Costs**: is a cost model set? Compare gross and net return; re-run with a higher "
        "cost only if you count that trial.\n"
        "2. **PSR / DSR**: the probabilistic and deflated Sharpe given the number of trials, not "
        "the raw Sharpe.\n"
        "3. **Turnover and capacity**: trades per year, average holding period, exposure.\n"
        "4. **Concentration**: do a few trades or one regime produce the profit?\n"
        "5. **Lockbox**: is it still sealed? Confirm nothing you read came from the sealed "
        "segment.\n\n"
        "End with a verdict (keep, rework, discard) and the URIs you relied on."
    )
    return _user(text_block(text))


def _macro_brief(args: dict[str, str]) -> list[dict[str, Any]]:
    region = args["region"]
    as_of = args.get("as_of")
    when = f"as known on {as_of}" if as_of else "as of the latest knowledge in the store"
    text = (
        f"Write a macro brief for {region}, {when}.\n\n"
        "1. Read `vietquant://macro/regions.json` to resolve the region to countries and "
        "`vietquant://macro/catalog.json` to see which series the store holds; if there is no "
        "store, say so and stop.\n"
        "2. For growth, inflation, policy rates, FX and external balance, read the matching "
        "`vietquant://macro/series/{series}.json` (pass the as-of date to the macro tools "
        f"{'(' + as_of + ')' if as_of else ''}).\n"
        "3. Draw `vietquant://macro/charts/{series}.png` for the two or three series that matter "
        "most and describe them.\n"
        "4. Note each series' publication lag and revision kind: never use a figure that was "
        "not yet published at the as-of date.\n\n"
        "Cite the series ids and URIs for every number."
    )
    return _user(text_block(text))


def _chart_explain(args: dict[str, str]) -> list[dict[str, Any]]:
    uri = args["uri"]
    text = (
        f"Explain the chart at `{uri}`.\n\n"
        "Read it with `resources/read` (PNG comes back as an image; use the `.svg` variant for "
        "text). Say what is plotted, the axes and units, the period covered, and the main "
        "features: trend, drawdowns, regime changes, outliers. Then check each claim against the "
        "underlying table (for a run chart, `equity.csv` or `summary.json` of the same run) and "
        "state what the chart cannot show. Do not infer anything about the sealed segment."
    )
    return _user(text_block(text), _guide_block())


def install(session: ResearchSession) -> None:
    """Register the guide resources and the four built-in prompts."""
    registry = session.registry

    def read_guide() -> list[ResourceContents]:
        return [ResourceContents(GUIDE_URI, MARKDOWN, text=_full_guide())]

    registry.add_resource(
        Resource(
            uri=GUIDE_URI,
            name="guide",
            title="VietQuant agent guide",
            description="Workflow, tool families, URI scheme, lockbox and budget rules, evidence.",
            mime_type=MARKDOWN,
            read=read_guide,
            size=len(_full_guide().encode("utf-8")),
        )
    )

    def read_topic(variables: dict[str, str]) -> list[ResourceContents]:
        return [
            ResourceContents(
                f"{GUIDE_URI}/{variables['topic']}", MARKDOWN, text=_topic(variables["topic"])
            )
        ]

    registry.add_template(
        ResourceTemplate(
            uri_template=GUIDE_TEMPLATE,
            name="guide_topic",
            title="Guide topic",
            description="One guide topic: " + ", ".join(_TOPICS) + ".",
            mime_type=MARKDOWN,
            read=read_topic,
            complete=lambda argument, prefix: (
                _starting(tuple(_TOPICS), prefix) if argument == "topic" else []
            ),
        )
    )

    registry.add_prompt(
        Prompt(
            name="research_plan",
            title="Plan a research study",
            description="Turn a goal into a hypothesis, a trial budget and a test plan.",
            arguments=(
                PromptArgument("goal", "What you want to find out or build.", required=True),
                PromptArgument("dataset", "Dataset handle to use (optional)."),
            ),
            render=_research_plan,
        )
    )
    registry.add_prompt(
        Prompt(
            name="backtest_review",
            title="Review a backtest",
            description="Read a run's tables and charts; check costs, PSR/DSR, turnover, lockbox.",
            arguments=(PromptArgument("trial_id", "Trial id; default: the latest run."),),
            render=lambda args: _backtest_review(session, args),
        )
    )
    registry.add_prompt(
        Prompt(
            name="macro_brief",
            title="Macro brief",
            description="Brief a region from point-in-time macro series and charts.",
            arguments=(
                PromptArgument(
                    "region",
                    "Country code or group (VNM, ASEAN, OECD ...).",
                    required=True,
                    complete=lambda prefix: _starting(_regions(), prefix),
                ),
                PromptArgument("as_of", "YYYY-MM-DD knowledge date; default: latest."),
            ),
            render=_macro_brief,
        )
    )
    registry.add_prompt(
        Prompt(
            name="chart_explain",
            title="Explain a chart",
            description="Read a chart resource and explain it, checked against the tables.",
            arguments=(PromptArgument("uri", "Chart resource URI.", required=True),),
            render=_chart_explain,
        )
    )
