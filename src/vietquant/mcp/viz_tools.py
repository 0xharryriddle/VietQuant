"""MCP charts and the dashboard app view: images agents can see, an interactive view for hosts.

* tool ``chart``: a run, dataset, macro or inline-data chart as PNG and/or SVG;
* tool ``dashboard``: the full backtest dashboard for an MCP Apps host, with an equity PNG for
  hosts that cannot render it;
* resource templates ``vietquant://runs/{trial_id}/charts/{name}``,
  ``vietquant://datasets/{dataset}/charts/{name}``, ``vietquant://macro/charts/{name}`` and
  ``vietquant://charts/{chart}`` (inline-data charts, bounded in memory);
* resource ``ui://vietquant/dashboard.html`` (see :mod:`vietquant.mcp.app_view`).

Everything is read-only and never records a trial.  Dataset charts are drawn from the research
view (``session._visible``), so the sealed lockbox never reaches a picture.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from vietquant.mcp.app_view import APP_URI, render_app_html
from vietquant.mcp.registry import (
    APP_MIME,
    Resource,
    ResourceContents,
    ResourceNotFound,
    ResourceTemplate,
    ToolOutput,
    embedded_text,
    image_block,
    resource_link,
)
from vietquant.mcp.tools import ResearchSession, Tool, ToolError, _obj, _out
from vietquant.research.study import StudyError
from vietquant.viz import agent_charts
from vietquant.viz.agent_charts import AgentChart

__all__ = ["MAX_STORED_CHARTS", "install"]

MAX_STORED_CHARTS = 64
DEFAULT_WIDTH = 800
DEFAULT_HEIGHT = 420
RESOURCE_SCALE = 2.0
_EXTENSIONS = {"png": "image/png", "svg": "image/svg+xml"}
_STR = {"type": "string"}
_INT = {"type": "integer"}


@dataclass(slots=True)
class _Stored:
    chart: AgentChart
    scale: float


class _ChartStore:
    """Inline-data charts of this session, newest last, evicting the oldest past the limit."""

    def __init__(self, limit: int = MAX_STORED_CHARTS) -> None:
        self.limit = limit
        self.items: OrderedDict[str, _Stored] = OrderedDict()

    def put(self, chart: AgentChart, scale: float) -> str:
        digest = hashlib.sha256(chart.chart.svg.encode("utf-8")).hexdigest()[:16]
        chart_id = f"c_{digest}"
        self.items[chart_id] = _Stored(chart, scale)
        self.items.move_to_end(chart_id)
        while len(self.items) > self.limit:
            self.items.popitem(last=False)
        return chart_id

    def get(self, chart_id: str) -> _Stored | None:
        return self.items.get(chart_id)


def _png(chart: AgentChart, scale: float) -> bytes:
    return chart.chart.png(scale=scale)


def _split_name(name: str) -> tuple[str, str]:
    """``"equity.png"`` -> ``("equity", "png")``; anything else is not found."""
    stem, dot, ext = name.rpartition(".")
    if not dot or not stem or ext not in _EXTENSIONS:
        raise ResourceNotFound(f"chart name {name!r} must end in .png or .svg")
    return stem, ext


def _contents(
    uri: str, chart: AgentChart, ext: str, scale: float = RESOURCE_SCALE
) -> list[ResourceContents]:
    if ext == "svg":
        return [ResourceContents(uri, "image/svg+xml", text=chart.chart.svg)]
    return [ResourceContents(uri, "image/png", blob=_png(chart, scale))]


def _drawn(build: Callable[[], AgentChart]) -> AgentChart:
    try:
        return build()
    except ValueError as exc:
        raise ResourceNotFound(str(exc)) from None


def _view(session: ResearchSession, handle: str) -> Any:
    dataset = session._dataset(handle)
    try:
        return session._visible(dataset.data)
    except StudyError as exc:
        raise ToolError(str(exc)) from None


def _startswith(values: Sequence[str], prefix: str) -> list[str]:
    return [v for v in values if v.startswith(prefix)]


# --------------------------------------------------------------------------- the chart tool

_CHART_SCHEMA = _obj(
    {
        "source": {
            "type": "string",
            "enum": ["run", "dataset", "macro", "data"],
            "description": "run: a recorded backtest; dataset: bars of a loaded dataset (research "
            "view); macro: a series of the macro store; data: values you supply in `data`",
        },
        "trial_id": {"type": "string", "description": "run: trial id (default latest)"},
        "dataset": {"type": "string", "description": "dataset: handle (default: the only one)"},
        "series": {"type": "string", "description": "macro: series id such as fred:UNRATE"},
        "as_of": {"type": "string", "description": "macro: ISO date/time the data was known"},
        "start": {"type": "string", "description": "macro: first period, e.g. 2015 or 2015-Q1"},
        "end": {"type": "string", "description": "macro: last period"},
        "name": {
            "type": "string",
            "description": "run: equity (default), drawdown, returns, monthly, exposure, trades; "
            "dataset: prices (default), correlation or a symbol",
        },
        "kind": {
            "type": "string",
            "enum": list(agent_charts.DATA_KINDS),
            "description": "data: chart type",
        },
        "data": {
            "type": "object",
            "description": "data: line/area {x?, series:{name:[...]}}; bar {categories, values | "
            "series}; histogram {values, bins?}; scatter {x, y}; heatmap {matrix, labels? | rows, "
            "cols}; every kind also takes title, x_label, y_label. At most 20 series, 10000 "
            "points, heatmap 200 per side and 10000 cells",
        },
        "title": {"type": "string", "maxLength": 200, "description": "replace the chart title"},
        "theme": {"type": "string", "enum": ["light", "dark"]},
        "format": {
            "type": "string",
            "enum": ["png", "svg", "both"],
            "description": "png (default): an image block; svg: the SVG text; both",
        },
        "scale": {"type": "number", "minimum": 1, "maximum": 3, "description": "PNG pixel ratio"},
        "width": {"type": "integer", "minimum": 240, "maximum": 2000},
        "height": {"type": "integer", "minimum": 160, "maximum": 1500},
    },
    ["source"],
)

_CHART_OUTPUT = _out(
    {
        "source": _STR,
        "name": _STR,
        "format": _STR,
        "uri_png": _STR,
        "uri_svg": _STR,
        "alt": _STR,
        "width": _INT,
        "height": _INT,
        "png_width": _INT,
        "png_height": _INT,
        "scale": {"type": "number"},
    },
    ["source", "format", "uri_png", "uri_svg", "alt", "width", "height"],
)

_READ_ONLY = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}


def _chart_tool(session: ResearchSession, store: _ChartStore) -> Tool:
    def draw(args: dict[str, Any], look: dict[str, Any]) -> tuple[AgentChart, str, str | None]:
        """``(chart, name, canonical resource uri or None)`` for the requested source."""
        source = args["source"]
        if source == "run":
            from vietquant.mcp.data_tools import run_record

            record = run_record(session, args.get("trial_id", "latest"))
            name = args.get("name", "equity")
            drawn = agent_charts.run_chart(record, name, **look)
            trial = quote(str(record.trial_id), safe="")
            return drawn, name, f"vietquant://runs/{trial}/charts/{quote(name, safe='')}"
        if source == "dataset":
            handle = args.get("dataset")
            if handle is None:
                if len(session.datasets) != 1:
                    raise ToolError(
                        "pass `dataset`; known handles: " + str(sorted(session.datasets))
                    )
                handle = next(iter(session.datasets))
            name = args.get("name", "prices")
            drawn = agent_charts.dataset_chart(_view(session, handle), name, **look)
            canonical = (
                f"vietquant://datasets/{quote(handle, safe='')}/charts/{quote(name, safe='')}"
            )
            return drawn, name, canonical
        if source == "macro":
            from vietquant.mcp.macro_tools import series_points

            series = args.get("series")
            if not series:
                raise ToolError("source macro needs `series`, for example 'fred:UNRATE'")
            meta, points = series_points(
                session,
                series,
                as_of=args.get("as_of"),
                start=args.get("start"),
                end=args.get("end"),
            )
            drawn = agent_charts.macro_chart(meta, points, as_of=args.get("as_of"), **look)
            windowed = any(k in args for k in ("as_of", "start", "end"))
            return (
                drawn,
                series,
                None if windowed else f"vietquant://macro/charts/{quote(series, safe=':')}",
            )
        kind = args.get("kind")
        if kind is None or "data" not in args:
            raise ToolError(
                f"source data needs `kind` (one of {list(agent_charts.DATA_KINDS)}) and `data`"
            )
        return agent_charts.data_chart(kind, args["data"], **look), kind, None

    def handler(args: dict[str, Any]) -> ToolOutput:
        fmt = args.get("format", "png")
        scale = float(args.get("scale", 2))
        width = args.get("width", DEFAULT_WIDTH)
        height = args.get("height", DEFAULT_HEIGHT)
        if fmt != "svg":
            try:
                agent_charts.check_png_budget(width, height, scale)
            except ValueError as exc:
                raise ToolError(f"{exc} (or ask for format svg)") from None
        look = {
            "width": width,
            "height": height,
            "theme": args.get("theme", "light"),
            "title": args.get("title"),
        }
        try:
            drawn, name, canonical = draw(args, look)
        except ValueError as exc:
            raise ToolError(f"cannot draw the chart: {exc}") from None
        custom = any(k in args for k in ("width", "height", "theme", "title"))
        if canonical is not None and not custom:
            base = canonical
        else:  # the URI must serve exactly the picture returned here
            base = f"vietquant://charts/{store.put(drawn, scale)}"
        uri_png, uri_svg = f"{base}.png", f"{base}.svg"
        chart = drawn.chart
        payload: dict[str, Any] = {
            "source": args["source"],
            "name": name,
            "format": fmt,
            "uri_png": uri_png,
            "uri_svg": uri_svg,
            "alt": drawn.alt,
            "width": chart.width,
            "height": chart.height,
        }
        content: list[dict[str, Any]] = []
        if fmt != "svg":
            payload.update(
                scale=scale,
                png_width=round(chart.width * scale),
                png_height=round(chart.height * scale),
            )
            content.append(image_block(_png(drawn, scale)))
        if fmt == "png":
            content.append(
                resource_link(uri_svg, "chart.svg", mime_type="image/svg+xml", title="SVG source")
            )
        else:
            content.append(embedded_text(uri_svg, chart.svg, "image/svg+xml"))
            if fmt == "svg":
                content.append(
                    resource_link(uri_png, "chart.png", mime_type="image/png", title="PNG render")
                )
        text = f"{drawn.alt}\nPNG: {uri_png}\nSVG: {uri_svg}"
        return ToolOutput(payload=payload, content=tuple(content), text=text)

    return Tool(
        name="chart",
        title="Draw a chart",
        description=(
            "Draw a chart and get it as an image (PNG, default) or SVG, plus a text description "
            "of its numbers. source run: equity, drawdown, returns, monthly, exposure or trades "
            "of a recorded backtest; dataset: prices, correlation or one symbol (research view "
            "only, the lockbox stays hidden); macro: a series from the macro store; data: line, "
            "area, bar, histogram, scatter or heatmap of values you pass. Read-only: never "
            "records a trial."
        ),
        input_schema=_CHART_SCHEMA,
        output_schema=_CHART_OUTPUT,
        handler=handler,
        annotations={"title": "Draw a chart", **_READ_ONLY},
    )


# --------------------------------------------------------------------------- the dashboard tool


def _dashboard_tool(session: ResearchSession) -> Tool:
    def handler(args: dict[str, Any]) -> ToolOutput:
        from vietquant.mcp.data_tools import dashboard_payload, run_record

        record = run_record(session, args.get("trial_id", "latest"))
        payload = dashboard_payload(session, record)
        trial = str(record.trial_id)
        base = f"vietquant://runs/{quote(trial, safe='')}"
        try:
            equity = agent_charts.run_chart(record, "equity")
        except ValueError as exc:
            raise ToolError(f"cannot draw the equity chart: {exc}") from None
        text = (
            f"Dashboard of trial {trial} ({record.label}) is ready for an MCP Apps host. "
            f"{equity.alt}\nEquity chart: {base}/charts/equity.png\n"
            f"Dashboard data: {base}/dashboard.json"
        )
        return ToolOutput(
            payload={"trial_id": trial, "payload": payload},
            text=text,
            content=(
                image_block(_png(equity, 2)),
                resource_link(
                    f"{base}/charts/equity.png",
                    "equity.png",
                    mime_type="image/png",
                    title="Equity curve",
                ),
                resource_link(
                    f"{base}/dashboard.json",
                    "dashboard.json",
                    mime_type="application/json",
                    title="Dashboard payload",
                ),
            ),
        )

    return Tool(
        name="dashboard",
        title="Open the run dashboard",
        description=(
            "Show a recorded backtest as the interactive VietQuant dashboard in hosts that "
            "support MCP Apps; other hosts get an equity-curve image and a text summary. "
            "Read-only: never records a trial."
        ),
        input_schema=_obj(
            {"trial_id": {"type": "string", "description": "trial id (default latest)"}}
        ),
        output_schema=_out(
            {"trial_id": _STR, "payload": {"type": "object"}}, ["trial_id", "payload"]
        ),
        handler=handler,
        annotations={"title": "Open the run dashboard", **_READ_ONLY},
        meta={
            "ui": {"resourceUri": APP_URI, "visibility": ["model", "app"]},
            "ui/resourceUri": APP_URI,
        },
    )


# --------------------------------------------------------------------------- resources


def _macro_ids(session: ResearchSession) -> list[str]:
    path = session.options.macro_store
    if path is None:
        return []
    try:
        from vietquant.macro.store import MacroStore

        with MacroStore.open_readonly(path) as store:
            return [meta.id for meta in store.list_series()]
    except Exception:  # completion is a convenience; a broken store must not break it
        return []


def install(session: ResearchSession) -> None:
    """Register the chart and dashboard tools and the chart/app resources on ``session``."""
    store = _ChartStore()
    registry = session.registry
    session.add_tool(_chart_tool(session, store))
    session.add_tool(_dashboard_tool(session))

    def run_read(variables: dict[str, str]) -> list[ResourceContents]:
        from vietquant.mcp.data_tools import run_record

        stem, ext = _split_name(variables["name"])
        record = run_record(session, variables["trial_id"])
        uri = (
            f"vietquant://runs/{quote(str(record.trial_id), safe='')}"
            f"/charts/{quote(variables['name'], safe='')}"
        )
        return _contents(uri, _drawn(lambda: agent_charts.run_chart(record, stem)), ext)

    def run_complete(argument: str, prefix: str) -> list[str]:
        if argument == "trial_id":
            return _startswith([str(r.trial_id) for r in session.runs], prefix)
        names = [f"{n}.{e}" for n in agent_charts.RUN_CHARTS for e in _EXTENSIONS]
        return _startswith(names, prefix) if argument == "name" else []

    def dataset_read(variables: dict[str, str]) -> list[ResourceContents]:
        stem, ext = _split_name(variables["name"])
        handle = variables["dataset"]
        view = _view(session, handle)
        uri = (
            f"vietquant://datasets/{quote(handle, safe='')}"
            f"/charts/{quote(variables['name'], safe='')}"
        )
        return _contents(uri, _drawn(lambda: agent_charts.dataset_chart(view, stem)), ext)

    def dataset_complete(argument: str, prefix: str) -> list[str]:
        if argument == "dataset":
            return _startswith(sorted(session.datasets), prefix)
        if argument != "name":
            return []
        stems = ["prices", "correlation"]
        for dataset in session.datasets.values():
            stems += [s for s in dataset.data.symbols if s not in stems]
        return _startswith([f"{s}.{e}" for s in stems for e in _EXTENSIONS], prefix)

    def macro_read(variables: dict[str, str]) -> list[ResourceContents]:
        from vietquant.mcp.macro_tools import series_points

        stem, ext = _split_name(variables["name"])
        meta, points = series_points(session, stem)
        uri = f"vietquant://macro/charts/{quote(variables['name'], safe=':.')}"
        return _contents(uri, _drawn(lambda: agent_charts.macro_chart(meta, points)), ext)

    def macro_complete(argument: str, prefix: str) -> list[str]:
        if argument != "name":
            return []
        return _startswith([f"{s}.{e}" for s in _macro_ids(session) for e in _EXTENSIONS], prefix)

    def stored_read(variables: dict[str, str]) -> list[ResourceContents]:
        stem, ext = _split_name(variables["chart"])
        item = store.get(stem)
        if item is None:
            raise ResourceNotFound(
                f"chart {stem!r} is not in memory (the last {store.limit} charts of the chart "
                "tool are kept); call the chart tool again"
            )
        return _contents(f"vietquant://charts/{variables['chart']}", item.chart, ext, item.scale)

    def stored_complete(argument: str, prefix: str) -> list[str]:
        if argument != "chart":
            return []
        return _startswith([f"{k}.{e}" for k in store.items for e in _EXTENSIONS], prefix)

    for uri_template, name, title, description, read, complete in (
        (
            "vietquant://runs/{trial_id}/charts/{name}",
            "run_chart",
            "Run chart",
            "equity, drawdown, returns, monthly, exposure or trades of a recorded run; "
            "name ends in .png or .svg",
            run_read,
            run_complete,
        ),
        (
            "vietquant://datasets/{dataset}/charts/{name}",
            "dataset_chart",
            "Dataset chart",
            "prices, correlation or <SYMBOL> of a dataset's research view; name ends in .png "
            "or .svg",
            dataset_read,
            dataset_complete,
        ),
        (
            "vietquant://macro/charts/{name}",
            "macro_chart",
            "Macro series chart",
            "a macro-store series as known now; name is <series id>.png or .svg",
            macro_read,
            macro_complete,
        ),
        (
            "vietquant://charts/{chart}",
            "inline_chart",
            "Chart from the chart tool",
            "a chart made by the chart tool (inline data, custom size or as-of); name is "
            "<chart id>.png or .svg",
            stored_read,
            stored_complete,
        ),
    ):
        registry.add_template(
            ResourceTemplate(
                uri_template=uri_template,
                name=name,
                title=title,
                description=description,
                mime_type="image/png",
                read=read,
                complete=complete,
            )
        )

    def list_runs() -> list[Resource]:
        found: list[Resource] = []
        for record in session.runs:
            trial = str(record.trial_id)
            for chart_name, what in (("equity", "equity curve"), ("drawdown", "drawdown")):
                file = f"{chart_name}.png"
                found.append(
                    Resource(
                        uri=f"vietquant://runs/{quote(trial, safe='')}/charts/{file}",
                        name=f"{trial}-{file}",
                        title=f"{record.label or trial}: {what}",
                        description=f"{what} of trial {trial} (PNG)",
                        mime_type="image/png",
                        read=lambda trial=trial, file=file: run_read(
                            {"trial_id": trial, "name": file}
                        ),
                    )
                )
        return found

    registry.add_lister(list_runs)

    app_meta = {"ui": {"prefersBorder": True}}
    registry.add_resource(
        Resource(
            uri=APP_URI,
            name="dashboard",
            title="VietQuant dashboard",
            description="MCP Apps view of the dashboard tool: metrics, equity, drawdown, "
            "returns, trades. Self-contained; makes no network requests.",
            mime_type=APP_MIME,
            read=lambda: [
                ResourceContents(APP_URI, APP_MIME, text=render_app_html(), meta=app_meta)
            ],
            meta=app_meta,
        )
    )
