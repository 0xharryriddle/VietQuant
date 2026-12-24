"""MCP data access: study, dataset and run tables as resources and paged tools.

Everything here is read-only: it never records a trial or touches the budget, and every bar an
agent can read comes from the research view (the sealed lockbox stays hidden).  Resources return
whole tables (refused above :data:`MAX_RESOURCE_ROWS`); the tools page.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

from vietquant import analytics as va
from vietquant import lab
from vietquant.data.spec import LoadedData
from vietquant.experiments.registry import code_version
from vietquant.lab.config import _analysis
from vietquant.lab.summary import _pairwise_correlation
from vietquant.mcp.registry import (
    Resource,
    ResourceContents,
    ResourceNotFound,
    ResourceTemplate,
    RunRecord,
    ToolOutput,
)
from vietquant.mcp.tools import ResearchSession, Tool, ToolError, sanitize
from vietquant.research.study import StudyError
from vietquant.viz.dashboard import validate_payload
from vietquant.viz.provenance import attach_data_provenance

__all__ = ["MAX_RESOURCE_ROWS", "dashboard_payload", "install", "run_record"]

MAX_RESOURCE_ROWS = 200_000
_MAX_CORR_SYMBOLS = 64
_JSON = "application/json"
_CSV = "text/csv"
_BAR_COLUMNS = ("symbol", "timestamp", "open", "high", "low", "close", "volume")
_RUN_TABLES = ("equity", "trades", "orders", "positions", "returns")
_TRIAL_COLUMNS = (
    "id",
    "seq",
    "kind",
    "source",
    "label",
    "config_hash",
    "periods_per_year",
    "n_obs",
    "sharpe",
    "annualized_sharpe",
    "skew",
    "kurtosis",
    "created_at",
    "return_basis",
    "risk_free",
)

Table = tuple[list[str], list[list[Any]]]


# --------------------------------------------------------------------------- formatting


def _iso(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else ""
    if isinstance(value, Decimal):
        return format(value, "f")
    return str(value)


def _csv_text(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_cell(value) for value in row])
    return buffer.getvalue()


def _json_cell(value: Any) -> Any:
    """Row value for the JSON form of a table: Decimals as plain strings, NaN as null."""
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json_text(value: Any) -> str:
    return json.dumps(sanitize(value), indent=2, allow_nan=False)


def _guard_rows(count: int, what: str) -> None:
    if count > MAX_RESOURCE_ROWS:
        raise ToolError(
            f"{what} has {count} rows, above the {MAX_RESOURCE_ROWS}-row resource limit; "
            "page it with the run_table / dataset_bars tools (offset, limit) or narrow it "
            "(symbol, start, end, every, max_points)"
        )


# --------------------------------------------------------------------------- runs


def _find_run(session: ResearchSession, trial_id: str) -> RunRecord | None:
    if trial_id == "latest":
        return session.runs.latest()
    for record in session.runs:
        if str(record.trial_id) == str(trial_id):
            return record
    return None


def run_record(session: ResearchSession, trial_id: str) -> RunRecord:
    """The in-memory :class:`RunRecord` of ``trial_id`` (``"latest"`` = newest run)."""
    record = _find_run(session, trial_id)
    if record is not None:
        return record
    known = [str(r.trial_id) for r in session.runs]
    keep = (
        f"runs are kept in memory for this server process only (at most {session.runs.limit}; "
        "the oldest are evicted)"
    )
    if trial_id == "latest":
        raise ToolError(f"no backtest has run yet; call the backtest tool first. {keep}")
    raise ToolError(f"unknown trial id {trial_id!r}; known ids (newest first): {known}. {keep}")


def dashboard_payload(session: ResearchSession, record: RunRecord) -> dict[str, Any]:
    """The validated ``kind="backtest"`` dashboard payload of a run (cached per trial id)."""
    cache: dict[str, dict[str, Any]] = session.__dict__.setdefault("_dashboard_cache", {})
    key = str(record.trial_id)
    if key in cache:
        return cache[key]
    live = {str(r.trial_id) for r in session.runs}
    for stale in [k for k in cache if k not in live]:
        del cache[stale]
    dataset = session.datasets.get(record.dataset)
    source = dataset.source if dataset is not None else record.dataset
    if dataset is not None and dataset.synthetic_seed is not None:
        source = "synthetic"
    loaded = LoadedData(dict(record.instruments), record.view, source)
    analysis = _analysis({"periods_per_year": record.periods_per_year})
    payload = lab.backtest_payload(
        record.result, loaded, record.summary, analysis, title=record.label
    )
    if dataset is not None and dataset.synthetic_seed is not None:
        attach_data_provenance(payload, {"source": "synthetic", "seed": dataset.synthetic_seed})
    if record.result.benchmark_equity is not None:
        payload["benchmark_method"] = (
            "symbol" if record.config.benchmark else "equal_weight_no_costs"
        )
    try:
        validate_payload(payload)
    except ValueError as exc:
        raise ToolError(f"dashboard payload for trial {key} is invalid: {exc}") from None
    cache[key] = payload
    return payload


def _drawdowns(equity: Sequence[Decimal]) -> list[float | None]:
    values = [float(v) for v in equity]
    try:
        return list(va.drawdown_series(values))
    except ValueError:
        return [None] * len(values)


def _equity_table(record: RunRecord) -> Table:
    result = record.result
    returns = result.returns()
    drawdown = _drawdowns(result.equity)
    columns = ["timestamp", "equity", "cash", "drawdown", "return"]
    rows = [
        [
            _iso(ts),
            result.equity[i],
            result.cash[i],
            drawdown[i],
            returns[i - 1] if 0 < i <= len(returns) else None,
        ]
        for i, ts in enumerate(result.timestamps)
    ]
    return columns, rows


def _returns_table(record: RunRecord) -> Table:
    result = record.result
    returns = result.returns()
    rows = [[_iso(ts), r] for ts, r in zip(result.timestamps[1:], returns, strict=False)]
    return ["timestamp", "return"], rows


def _trades_table(record: RunRecord) -> Table:
    columns = ["timestamp", "order_id", "symbol", "side", "quantity", "price", "fee", "liquidity"]
    rows = [
        [
            _iso(f.ts_ns),
            f.order_id,
            f.symbol,
            f.side.value,
            f.quantity,
            f.price,
            f.fee,
            f.liquidity.value,
        ]
        for f in record.result.fills
    ]
    return columns, rows


def _orders_table(record: RunRecord) -> Table:
    columns = [
        "id",
        "timestamp",
        "symbol",
        "side",
        "type",
        "quantity",
        "limit_price",
        "tif",
        "tag",
        "status",
        "filled_quantity",
        "avg_price",
        "reason",
    ]
    rows = []
    for r in record.result.orders:
        o = r.order
        rows.append(
            [
                o.id,
                _iso(o.ts_ns),
                o.symbol,
                o.side.value,
                o.type.value,
                o.quantity,
                o.limit_price,
                o.tif.value,
                o.tag,
                r.status.value,
                r.filled_quantity,
                r.avg_price,
                r.reason,
            ]
        )
    return columns, rows


def _positions_table(record: RunRecord) -> Table:
    columns = ["symbol", "quantity", "avg_price", "realized_pnl"]
    rows = [
        [p.symbol, p.quantity, p.avg_price, p.realized_pnl] for p in record.result.final_positions
    ]
    return columns, rows


_TABLES: dict[str, Callable[[RunRecord], Table]] = {
    "equity": _equity_table,
    "trades": _trades_table,
    "orders": _orders_table,
    "positions": _positions_table,
    "returns": _returns_table,
}


def _run_table_size(record: RunRecord, table: str) -> int:
    result = record.result
    return {
        "equity": len(result.timestamps),
        "returns": max(len(result.timestamps) - 1, 0),
        "trades": len(result.fills),
        "orders": len(result.orders),
        "positions": len(result.final_positions),
    }[table]


def _run_csv(record: RunRecord, table: str) -> str:
    _guard_rows(_run_table_size(record, table), f"{table} of trial {record.trial_id}")
    columns, rows = _TABLES[table](record)
    return _csv_text(columns, rows)


def _headline(record: RunRecord) -> dict[str, Any]:
    performance = record.summary.get("performance", {})
    trading = record.summary.get("trading", {})
    return sanitize(
        {
            "total_return": performance.get("total_return"),
            "sharpe": performance.get("sharpe"),
            "max_drawdown": performance.get("max_drawdown"),
            "trades": trading.get("trades"),
        }
    )


def _run_uris(trial_id: str) -> dict[str, str]:
    base = f"vietquant://runs/{trial_id}"
    uris = {name: f"{base}/{name}.csv" for name in ("equity", "trades", "orders", "positions")}
    uris["summary"] = f"{base}/summary.json"
    uris["dashboard"] = f"{base}/dashboard.json"
    return uris


def _run_summary(session: ResearchSession, record: RunRecord) -> dict[str, Any]:
    summary = record.summary
    result = record.result
    trial = next(
        (t for t in session.study.trials(with_returns=False) if t.seq == record.trial_seq), None
    )
    dataset = session.datasets.get(record.dataset)
    sealed = session.study.sealed_start_ns is not None
    evidence: dict[str, Any] = {
        "study": session.study.name,
        "trial_id": str(record.trial_id),
        "trial_seq": record.trial_seq,
        "n_trials": session.study.n_trials,
        "config_hash": None if trial is None else trial.config_hash,
        "code_version": code_version(),
        "research_view": sealed,
    }
    if dataset is not None:
        evidence["data_fingerprint"] = session._view_fingerprint(dataset, record.view)
    return sanitize(
        {
            "trial_id": str(record.trial_id),
            "trial_seq": record.trial_seq,
            "label": record.label,
            "dataset": record.dataset,
            "strategy": record.strategy,
            "period": {
                "start": _iso(result.timestamps[0]),
                "end": _iso(result.timestamps[-1]),
                "bars": len(result.timestamps),
            },
            "periods_per_year": record.periods_per_year,
            "metrics": {
                key: summary[key]
                for key in ("performance", "significance", "trading", "fills", "orders")
                if key in summary
            },
            "warnings": summary.get("warnings", []),
            "evidence": evidence,
            "resources": _run_uris(str(record.trial_id)),
        }
    )


# --------------------------------------------------------------------------- datasets


def _bar_selection(
    session: ResearchSession,
    handle: str,
    symbol: str | None,
    start_ns: int | None = None,
    end_ns: int | None = None,
) -> list[Any]:
    """Research-view bars of one dataset in (symbol, time) order."""
    dataset = session._dataset(handle)
    view = session._visible(dataset.data)
    if symbol is not None and symbol not in view.symbols:
        raise ToolError(f"unknown symbol {symbol!r}; symbols of {handle}: {list(view.symbols)}")
    bars: list[Any] = []
    for name in [symbol] if symbol is not None else view.symbols:
        for bar in view.rows(name):
            if start_ns is not None and bar.ts_ns < start_ns:
                continue
            if end_ns is not None and bar.ts_ns > end_ns:
                continue
            bars.append(bar)
    return bars


def _bar_row(bar: Any, columns: Sequence[str]) -> list[Any]:
    values = {
        "symbol": bar.symbol,
        "timestamp": _iso(bar.ts_ns),
        "open": bar.open,
        "high": bar.high,
        "low": bar.low,
        "close": bar.close,
        "volume": bar.volume,
    }
    return [values[name] for name in columns]


def _bars_csv(session: ResearchSession, handle: str, symbol: str | None) -> str:
    bars = _bar_selection(session, handle, symbol)
    _guard_rows(len(bars), f"bars of {handle}" + (f" / {symbol}" if symbol else ""))
    return _csv_text(_BAR_COLUMNS, [_bar_row(bar, _BAR_COLUMNS) for bar in bars])


def _parse_bound(text: str, name: str, *, end: bool) -> int:
    """Nanoseconds of an ISO date/datetime; a bare end date covers its whole day."""
    try:
        date_only = len(text) == 10
        if date_only:
            moment = datetime.combine(date.fromisoformat(text), datetime.min.time(), UTC)
        else:
            moment = datetime.fromisoformat(text)
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=UTC)
    except ValueError:
        raise ToolError(f"{name} must be an ISO-8601 date or datetime, got {text!r}") from None
    if end and date_only:
        moment += timedelta(days=1)
    delta = moment - datetime(1970, 1, 1, tzinfo=UTC)
    ns = (delta.days * 86_400 + delta.seconds) * 10**9 + delta.microseconds * 1_000
    return ns - 1 if end and date_only else ns


def _stats_for(view: Any, symbol: str, clock: va.Annualization) -> dict[str, Any]:
    bars = view.rows(symbol)
    closes = [float(b.close) for b in bars]
    returns = va.simple_returns(closes) if len(closes) > 1 else []
    drawdown = None
    if closes and closes[0] > 0:
        try:
            drawdown = va.max_drawdown(closes)[0]
        except ValueError:
            drawdown = None
    return {
        "symbol": symbol,
        "bars": len(bars),
        "first": _iso(bars[0].ts_ns),
        "last": _iso(bars[-1].ts_ns),
        "last_close": str(bars[-1].close),
        "total_return": closes[-1] / closes[0] - 1.0 if closes[0] > 0 else None,
        "periods_per_year": clock.periods_per_year,
        "annualised_volatility": va.annualized_volatility(returns, clock.periods_per_year)
        if len(returns) > 1
        else None,
        "max_drawdown": drawdown,
        "mean_volume": float(sum(b.volume for b in bars) / len(bars)),
        "missing_bars": len(view.timeline) - len(bars),
    }


def _dataset_stats(
    session: ResearchSession, handle: str, periods_per_year: int | None
) -> dict[str, Any]:
    """Statistics of the research view.  ``None`` infers each symbol's periods per year from its
    own bars: the merged timeline of venues that close at different instants has more stamps a
    day than any one symbol.  The top-level ``periods_per_year`` is the value all symbols share,
    or ``None`` when they differ."""
    dataset = session._dataset(handle)
    view = session._visible(dataset.data)
    symbols = list(view.symbols)
    synthetic = dataset.synthetic_seed is not None
    clocks = {
        s: va.resolve_periods_per_year(
            [b.ts_ns for b in view.rows(s)], periods_per_year, synthetic=synthetic
        )
        for s in symbols
    }
    stats = [_stats_for(view, s, clocks[s]) for s in symbols]
    shared = {c.periods_per_year for c in clocks.values()}
    out: dict[str, Any] = {
        "dataset": handle,
        "periods_per_year": shared.pop() if len(shared) == 1 else None,
        "periods_per_year_inferred": periods_per_year is None,
        "research_view": session.study.sealed_start_ns is not None,
        "period": {
            "start": _iso(view.timeline[0]),
            "end": _iso(view.timeline[-1]),
            "bars": len(view.timeline),
        },
        "symbols": stats,
        "correlation": None,
    }
    if len(symbols) > _MAX_CORR_SYMBOLS:
        out["correlation_note"] = (
            f"correlation matrix skipped: more than {_MAX_CORR_SYMBOLS} symbols"
        )
    else:
        returns: dict[str, dict[int, float]] = {}
        for symbol in symbols:
            bars = view.rows(symbol)
            if len(bars) > 2:
                values = va.simple_returns([float(b.close) for b in bars])
                returns[symbol] = {b.ts_ns: r for b, r in zip(bars[1:], values, strict=True)}
        names, matrix = _pairwise_correlation(returns)
        out["correlation"] = {"symbols": names, "matrix": matrix}
    if session.study.sealed_start_ns is not None:
        out["note"] = "statistics use research-view bars only; the sealed lockbox is hidden"
    return sanitize(out)  # type: ignore[no-any-return]


# --------------------------------------------------------------------------- study


def _study_report_json(session: ResearchSession) -> str:
    try:
        return _json_text(session.study.report().to_dict())
    except StudyError as exc:
        raise ToolError(str(exc)) from None


def _trials_csv(session: ResearchSession) -> str:
    rows = []
    for trial in session.study.trials(with_returns=False):
        row = {
            "id": trial.id,
            "seq": trial.seq,
            "kind": trial.kind,
            "source": trial.source,
            "label": trial.label,
            "config_hash": trial.config_hash,
            "periods_per_year": trial.periods_per_year,
            "n_obs": trial.n_obs,
            "sharpe": trial.sharpe,
            "annualized_sharpe": trial.annualized_sharpe,
            "return_basis": trial.return_basis,
            "risk_free": trial.risk_free if isinstance(trial.risk_free, float) else None,
            "skew": trial.skew,
            "kurtosis": trial.kurtosis,
            "created_at": trial.created_at,
        }
        rows.append([row[c] for c in _TRIAL_COLUMNS])
    _guard_rows(len(rows), "the trial list")
    return _csv_text(_TRIAL_COLUMNS, rows)


# --------------------------------------------------------------------------- resources


def _text(uri: str, mime: str, text: str) -> list[ResourceContents]:
    return [ResourceContents(uri, mime, text=text)]


def _install_resources(session: ResearchSession) -> None:
    registry = session.registry

    def study_report() -> list[ResourceContents]:
        return _text("vietquant://study/report.json", _JSON, _study_report_json(session))

    def study_trials() -> list[ResourceContents]:
        return _text("vietquant://study/trials.csv", _CSV, _trials_csv(session))

    registry.add_resource(
        Resource(
            "vietquant://study/report.json",
            "study report",
            "Study report",
            "Search-adjusted verdict on every trial so far (deflated Sharpe, PBO, lockbox).",
            _JSON,
            study_report,
        )
    )
    registry.add_resource(
        Resource(
            "vietquant://study/trials.csv",
            "study trials",
            "Study trials",
            "One row per recorded trial: id, seq, source, label, config_hash, Sharpe, moments.",
            _CSV,
            study_trials,
        )
    )

    def need_run(variables: dict[str, str], uri_name: str) -> RunRecord:
        record = _find_run(session, variables["trial_id"])
        if record is None or variables["trial_id"] == "latest":
            raise ResourceNotFound(uri_name)
        return record

    def need_dataset(handle: str, uri_name: str) -> None:
        if handle not in session.datasets:
            raise ResourceNotFound(uri_name)

    def dataset_summary(handle: str) -> list[ResourceContents]:
        uri = f"vietquant://datasets/{handle}/summary.json"
        need_dataset(handle, uri)
        return _text(uri, _JSON, _json_text(session._describe(session._dataset(handle))))

    def dataset_bars(handle: str, symbol: str | None) -> list[ResourceContents]:
        tail = f"bars/{symbol}.csv" if symbol else "bars.csv"
        uri = f"vietquant://datasets/{handle}/{tail}"
        need_dataset(handle, uri)
        if symbol is not None and symbol not in session._dataset(handle).data.symbols:
            raise ResourceNotFound(uri)
        return _text(uri, _CSV, _bars_csv(session, handle, symbol))

    def run_json(trial_id: str, name: str) -> list[ResourceContents]:
        uri = f"vietquant://runs/{trial_id}/{name}.json"
        record = need_run({"trial_id": trial_id}, uri)
        if name == "summary":
            return _text(uri, _JSON, _json_text(_run_summary(session, record)))
        return _text(uri, _JSON, _json_text(dashboard_payload(session, record)))

    def run_csv(trial_id: str, table: str) -> list[ResourceContents]:
        uri = f"vietquant://runs/{trial_id}/{table}.csv"
        record = need_run({"trial_id": trial_id}, uri)
        return _text(uri, _CSV, _run_csv(record, table))

    def dataset_ids(argument: str, prefix: str) -> list[str]:
        return [h for h in session.datasets if h.startswith(prefix)]

    def run_ids(argument: str, prefix: str) -> list[str]:
        return [str(r.trial_id) for r in session.runs if str(r.trial_id).startswith(prefix)]

    def symbols(argument: str, prefix: str) -> list[str]:
        if argument == "dataset":
            return dataset_ids(argument, prefix)
        found = {s for d in session.datasets.values() for s in d.data.symbols}
        return sorted(s for s in found if s.startswith(prefix))

    def template(
        pattern: str,
        name: str,
        description: str,
        mime: str,
        read: Callable[[dict[str, str]], list[ResourceContents]],
        complete: Callable[[str, str], Sequence[str]] | None,
    ) -> None:
        registry.add_template(
            ResourceTemplate(pattern, name, name, description, mime, read, complete)
        )

    def complete_dataset(argument: str, prefix: str) -> list[str]:
        return symbols(argument, prefix)

    def complete_run(argument: str, prefix: str) -> list[str]:
        return run_ids(argument, prefix)

    template(
        "vietquant://datasets/{dataset}/summary.json",
        "dataset summary",
        "Symbols, research-view period, fingerprint of a registered dataset.",
        _JSON,
        lambda v: dataset_summary(v["dataset"]),
        complete_dataset,
    )
    template(
        "vietquant://datasets/{dataset}/bars.csv",
        "dataset bars",
        "All symbols, research view only: symbol,timestamp,open,high,low,close,volume.",
        _CSV,
        lambda v: dataset_bars(v["dataset"], None),
        complete_dataset,
    )
    template(
        "vietquant://datasets/{dataset}/bars/{symbol}.csv",
        "dataset symbol bars",
        "One symbol's research-view bars as CSV.",
        _CSV,
        lambda v: dataset_bars(v["dataset"], v["symbol"]),
        complete_dataset,
    )
    template(
        "vietquant://runs/{trial_id}/summary.json",
        "run summary",
        "Metrics, warnings, strategy, period and evidence of one in-memory run.",
        _JSON,
        lambda v: run_json(v["trial_id"], "summary"),
        complete_run,
    )
    template(
        "vietquant://runs/{trial_id}/dashboard.json",
        "run dashboard",
        "The kind=backtest dashboard payload of one in-memory run.",
        _JSON,
        lambda v: run_json(v["trial_id"], "dashboard"),
        complete_run,
    )
    for table, description in (
        ("equity", "timestamp, equity, cash, drawdown, return per bar"),
        ("trades", "one row per fill"),
        ("orders", "final state of every order"),
        ("positions", "positions held at the end of the run"),
    ):
        template(
            f"vietquant://runs/{{trial_id}}/{table}.csv",
            f"run {table}",
            description,
            _CSV,
            lambda v, table=table: run_csv(v["trial_id"], table),  # type: ignore[misc]
            complete_run,
        )

    def lister() -> Iterator[Resource]:
        for handle in list(session.datasets):
            base = f"vietquant://datasets/{handle}"
            yield Resource(
                f"{base}/summary.json",
                f"{handle} summary",
                f"Dataset {handle} summary",
                "Symbols, research-view period and fingerprint.",
                _JSON,
                lambda handle=handle: dataset_summary(handle),  # type: ignore[misc]
            )
            yield Resource(
                f"{base}/bars.csv",
                f"{handle} bars",
                f"Dataset {handle} bars",
                "All symbols (research view): symbol,timestamp,open,high,low,close,volume.",
                _CSV,
                lambda handle=handle: dataset_bars(handle, None),  # type: ignore[misc]
            )
        for record in session.runs:
            tid = str(record.trial_id)
            for name, mime in (
                ("summary.json", _JSON),
                ("equity.csv", _CSV),
                ("trades.csv", _CSV),
                ("orders.csv", _CSV),
                ("positions.csv", _CSV),
                ("dashboard.json", _JSON),
            ):
                if name == "positions.csv" and not record.result.final_positions:
                    continue
                kind, ext = name.split(".")
                reader = run_json if ext == "json" else run_csv
                yield Resource(
                    f"vietquant://runs/{tid}/{name}",
                    f"{tid} {kind}",
                    f"Run {tid} {kind}",
                    f"{record.label}: {kind}",
                    mime,
                    lambda tid=tid, kind=kind, reader=reader: reader(tid, kind),  # type: ignore[misc]
                )

    registry.add_lister(lister)


# --------------------------------------------------------------------------- tools

_STR = {"type": "string"}
_INT = {"type": "integer"}
_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}


def _page(rows: list[list[Any]], offset: int, limit: int) -> tuple[list[list[Any]], int | None]:
    chunk = rows[offset : offset + limit]
    end = offset + len(chunk)
    return chunk, end if end < len(rows) else None


def _thin(rows: list[list[Any]], every: int | None, max_points: int | None) -> list[list[Any]]:
    n = len(rows)
    if every is not None and max_points is not None:
        raise ToolError("pass either every or max_points, not both")
    if every is not None:
        picks = list(range(0, n, every))
        if n and picks[-1] != n - 1:
            picks.append(n - 1)
        return [rows[i] for i in picks]
    if max_points is not None and n > max_points:
        if max_points == 1:
            return [rows[-1]]
        picks = sorted({round(i * (n - 1) / (max_points - 1)) for i in range(max_points)})
        return [rows[i] for i in picks]
    return rows


def _limit(session: ResearchSession, args: dict[str, Any]) -> tuple[int, int]:
    cap = session.options.max_rows
    limit = args.get("limit", min(200, cap))
    offset = args.get("offset", 0)
    if limit > cap:
        raise ToolError(f"limit {limit} exceeds the server maximum of {cap} rows per call")
    return offset, limit


def _table_output(
    payload: dict[str, Any], columns: list[str], rows: list[list[Any]], fmt: str
) -> dict[str, Any] | ToolOutput:
    payload["format"] = fmt
    payload["columns"] = columns
    if fmt == "csv":
        return ToolOutput(payload, text=_csv_text(columns, rows))
    payload["rows"] = [[_json_cell(v) for v in row] for row in rows]
    return payload


def _install_tools(session: ResearchSession) -> None:
    cap = session.options.max_rows
    paging = {
        "offset": {**_INT, "minimum": 0, "description": "rows to skip (default 0)"},
        "limit": {
            **_INT,
            "minimum": 1,
            "maximum": cap,
            "description": f"rows per call (default {min(200, cap)}, at most {cap})",
        },
        "format": {
            **_STR,
            "enum": ["json", "csv"],
            "description": "json: {columns, rows, ...}; csv: RFC 4180 text (default json)",
        },
    }
    table_out = {
        "type": "object",
        "properties": {
            "format": _STR,
            "columns": {"type": "array", "items": _STR},
            "rows": {"type": "array"},
            "total": _INT,
            "offset": _INT,
            "next_offset": {"type": ["integer", "null"]},
        },
        "required": ["format", "columns", "total", "offset", "next_offset"],
        "additionalProperties": True,
    }

    def runs(args: dict[str, Any]) -> dict[str, Any]:
        items = [
            {
                "trial_id": str(r.trial_id),
                "seq": r.trial_seq,
                "label": r.label,
                "dataset": r.dataset,
                "strategy": r.strategy.get("name"),
                **_headline(r),
                "resources": _run_uris(str(r.trial_id)),
            }
            for r in session.runs
        ]
        return {
            "runs": items,
            "kept": len(items),
            "max_runs": session.runs.limit,
            "note": "runs live in memory for this server process; the oldest are evicted",
        }

    def run_table(args: dict[str, Any]) -> dict[str, Any] | ToolOutput:
        record = run_record(session, args.get("trial_id", "latest"))
        table = args["table"]
        offset, limit = _limit(session, args)
        columns, rows = _TABLES[table](record)
        if table in ("equity", "returns"):
            rows = _thin(rows, args.get("every"), args.get("max_points"))
        elif "every" in args or "max_points" in args:
            raise ToolError("every / max_points only thin the equity and returns tables")
        chunk, next_offset = _page(rows, offset, limit)
        payload: dict[str, Any] = {
            "trial_id": str(record.trial_id),
            "table": table,
            "total": len(rows),
            "offset": offset,
            "next_offset": next_offset,
        }
        return _table_output(payload, columns, chunk, args.get("format", "json"))

    def dataset_bars(args: dict[str, Any]) -> dict[str, Any] | ToolOutput:
        handle = args["dataset"]
        columns: list[str] = list(args.get("columns") or _BAR_COLUMNS)
        bad = [c for c in columns if c not in _BAR_COLUMNS]
        if bad:
            raise ToolError(f"unknown columns {bad}; choose from {list(_BAR_COLUMNS)}")
        start = args.get("start")
        end = args.get("end")
        start_ns = None if start is None else _parse_bound(start, "start", end=False)
        end_ns = None if end is None else _parse_bound(end, "end", end=True)
        offset, limit = _limit(session, args)
        bars = _bar_selection(session, handle, args.get("symbol"), start_ns, end_ns)
        chunk = bars[offset : offset + limit]
        stop = offset + len(chunk)
        payload: dict[str, Any] = {
            "dataset": handle,
            "total": len(bars),
            "offset": offset,
            "next_offset": stop if stop < len(bars) else None,
        }
        if session.study.sealed_start_ns is not None:
            payload["note"] = "research view only; the sealed lockbox bars are hidden"
        rows = [_bar_row(bar, columns) for bar in chunk]
        return _table_output(payload, columns, rows, args.get("format", "json"))

    def dataset_stats(args: dict[str, Any]) -> dict[str, Any]:
        return _dataset_stats(session, args["dataset"], args.get("ppy"))

    session.add_tool(
        Tool(
            "runs",
            "In-memory runs",
            "List the backtests kept in memory by this server, newest first, with headline "
            "metrics and the resource URIs of their tables. Read-only.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            {
                "type": "object",
                "properties": {"runs": {"type": "array", "items": {"type": "object"}}},
                "required": ["runs"],
                "additionalProperties": True,
            },
            runs,
            _ANNOTATIONS,
        )
    )
    session.add_tool(
        Tool(
            "run_table",
            "Run table",
            "Page one table of an in-memory run: equity, trades, orders, positions or returns. "
            "Equity and returns can be thinned with every or max_points. Read-only.",
            {
                "type": "object",
                "properties": {
                    "trial_id": {**_STR, "description": "trial id or 'latest' (default)"},
                    "table": {**_STR, "enum": list(_RUN_TABLES)},
                    "every": {**_INT, "minimum": 1, "description": "equity/returns: every Nth row"},
                    "max_points": {
                        **_INT,
                        "minimum": 1,
                        "description": "equity/returns: at most this many evenly spaced rows",
                    },
                    **paging,
                },
                "required": ["table"],
                "additionalProperties": False,
            },
            {
                **table_out,
                "properties": {**table_out["properties"], "trial_id": _STR, "table": _STR},
                "required": [*table_out["required"], "trial_id", "table"],
            },
            run_table,
            _ANNOTATIONS,
        )
    )
    session.add_tool(
        Tool(
            "dataset_bars",
            "Dataset bars",
            "Page the bars of a registered dataset (research view only; a sealed lockbox is "
            "never included). Filter by symbol, start/end date and columns. Read-only.",
            {
                "type": "object",
                "properties": {
                    "dataset": _STR,
                    "symbol": _STR,
                    "start": {**_STR, "description": "inclusive ISO-8601 date or datetime"},
                    "end": {**_STR, "description": "inclusive ISO-8601 date or datetime"},
                    "columns": {
                        "type": "array",
                        "items": {**_STR, "enum": list(_BAR_COLUMNS)},
                        "minItems": 1,
                    },
                    **paging,
                },
                "required": ["dataset"],
                "additionalProperties": False,
            },
            {
                **table_out,
                "properties": {**table_out["properties"], "dataset": _STR},
                "required": [*table_out["required"], "dataset"],
            },
            dataset_bars,
            _ANNOTATIONS,
        )
    )
    session.add_tool(
        Tool(
            "dataset_stats",
            "Dataset statistics",
            "Per-symbol descriptive statistics over the research view (bars, period, last "
            "close, total return, annualised volatility, max drawdown, mean volume, missing "
            "bars) and a return correlation matrix. Read-only.",
            {
                "type": "object",
                "properties": {
                    "dataset": _STR,
                    "ppy": {
                        **_INT,
                        "minimum": 1,
                        "maximum": 1_000_000,
                        "description": "periods per year for volatility; omitted: inferred "
                        "per symbol from its own bar spacing (12 monthly, 52 weekly, the "
                        "mean bars of a session day times 252 intraday, 252 daily)",
                    },
                },
                "required": ["dataset"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "dataset": _STR,
                    "symbols": {"type": "array", "items": {"type": "object"}},
                    "correlation": {"type": ["object", "null"]},
                },
                "required": ["dataset", "symbols", "correlation"],
                "additionalProperties": True,
            },
            dataset_stats,
            _ANNOTATIONS,
        )
    )


def install(session: ResearchSession) -> None:
    """Register the study / dataset / run resources and the data tools on ``session``."""
    _install_resources(session)
    _install_tools(session)
