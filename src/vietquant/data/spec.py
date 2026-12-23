"""Market data from a config ``data`` block: synthetic, CSV, Parquet, SQL or a registered source."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import time
from pathlib import Path
from typing import Any

from vietquant import plugins
from vietquant.core.domain import Instrument
from vietquant.core.spec import (
    MAX_PATH_CHARS,
    LabConfigError,
    _call_plugin,
    _instrument,
    _int,
    _number,
    _object,
    _params,
    _plugin,
    _text,
    _timestamp,
)
from vietquant.data.bars import MarketData, load_bars_csv, synthetic_universe
from vietquant.data.sessions import DailyLabel, SessionError, normalize_daily

_SESSION_KEYS = ("session", "market", "close", "off_calendar")
# A real query is long; names and labels keep the 200-character limit of ``_text``.
_MAX_QUERY_CHARS = 100_000


@dataclass(frozen=True, slots=True)
class LoadedData:
    instruments: dict[str, Instrument]
    data: MarketData
    source: str


def load_data(spec: object, *, base_dir: Path | None = None) -> LoadedData:
    """Build market data from one ``synthetic``, ``csv``, ``parquet``, ``sql`` or ``source`` form.

    ``{"source": {"name": "my_feed", "params": {...}}}`` calls the registered data-source
    factory with ``params``; it must return :class:`MarketData`.  ``{"parquet": "bars.parquet"}``
    reads a Parquet file and ``{"sql": {"query": "SELECT ...", "database": "x.duckdb"}}`` runs
    one DuckDB SELECT of at most 100,000 characters that returns the bar columns (``database``
    optional, opened read-only); relative paths resolve against ``base_dir``.

    Daily bars of every form but ``synthetic`` can declare their stamps (the API of
    :func:`vietquant.data.frames.market_data_from_frame`): ``"session"`` (``"close"``,
    ``"end"``, ``"start"`` or ``"utc_date"``) with ``"market"`` (a market id, or an object
    ``{symbol: market id}``) restamps every bar at its venue's daily close through
    :func:`vietquant.data.sessions.normalize_daily`; ``"close"`` (``"HH:MM"``, local time) and
    ``"off_calendar"`` (``"raise"``, ``"keep"``, ``"drop"``) are passed on.  ``"tz"`` (an IANA
    name; ``csv`` and ``parquet`` only) localizes naive timestamps, such as a date column.
    Without these keys the bars are read exactly as written.
    """
    forms = ("synthetic", "csv", "parquet", "sql", "source")
    spec = _object(
        spec, "data", required=set(), optional={*forms, "instruments", "tz", *_SESSION_KEYS}
    )
    if sum(key in spec for key in forms) != 1:
        raise LabConfigError("data needs exactly one of synthetic, csv, parquet, sql or source")
    session = _session(spec)
    if "tz" in spec and not ("csv" in spec or "parquet" in spec):
        raise LabConfigError("data.tz applies to csv and parquet data")
    if "synthetic" in spec:
        if session is not None:
            raise LabConfigError(
                "data.session applies to csv, parquet, sql or source data, not synthetic bars"
            )
        synth = _object(
            spec["synthetic"],
            "data.synthetic",
            required={"symbols", "periods", "seed"},
            optional={"start", "annual_drift", "annual_vol", "n_sectors", "jump_intensity"},
        )
        symbols = synth["symbols"]
        if (
            not isinstance(symbols, list)
            or not 1 <= len(symbols) <= 64
            or len(set(symbols)) != len(symbols)
            or not all(isinstance(item, str) and item for item in symbols)
        ):
            raise LabConfigError("data.synthetic.symbols must be 1-64 unique strings")
        options: dict[str, Any] = {}
        for key, high in (("annual_drift", 2.0), ("annual_vol", 3.0), ("jump_intensity", 50.0)):
            if key in synth:
                options[key] = _number(synth[key], f"data.synthetic.{key}", -high, high)
        if "n_sectors" in synth:
            options["n_sectors"] = _int(synth["n_sectors"], "data.synthetic.n_sectors", 1, 16)
        start = _timestamp(synth.get("start", "2019-01-01T00:00:00Z"), "data.synthetic.start")
        instruments, bars = synthetic_universe(
            symbols,
            start=start,
            periods=_int(synth["periods"], "data.synthetic.periods", 30, 10_000),
            seed=_int(synth["seed"], "data.synthetic.seed", 0, 2**32 - 1),
            **options,
        )
        return LoadedData(instruments, MarketData.from_bars(bars), "synthetic")
    if "source" in spec:
        source = _object(spec["source"], "data.source", required={"name"}, optional={"params"})
        name = _text(source["name"], "data.source.name")
        factory = _plugin(plugins.data_sources, name, "data.source.name")
        data = _call_plugin("data source", name, factory, _params(source, "data.source"))
        if not isinstance(data, MarketData):
            raise LabConfigError(f"data source {name!r} must return MarketData")
        label = f"source:{name}"
    elif "csv" in spec and "tz" not in spec:
        path = Path(_text(spec["csv"], "data.csv", limit=MAX_PATH_CHARS))
        if base_dir is not None and not path.is_absolute():
            path = base_dir / path
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            try:
                bars = load_bars_csv(stream)
            except ValueError as exc:
                raise LabConfigError(f"data.csv {path.name}: {exc}") from None
        data = MarketData.from_bars(bars)
        label = f"csv:{path.name}"
    else:
        data, label = _load_columnar(spec, base_dir)
    if session is not None:
        data = _restamp(data, session)
    declared = spec.get("instruments", {})
    if not isinstance(declared, dict):
        raise LabConfigError("data.instruments must be an object keyed by symbol")
    instruments = {symbol: _instrument(declared.get(symbol, {}), symbol) for symbol in data.symbols}
    return LoadedData(instruments, data, label)


def _session(spec: Mapping[str, Any]) -> dict[str, Any] | None:
    """The validated ``session`` / ``market`` / ``close`` / ``off_calendar`` keys, if any."""
    if not any(key in spec for key in _SESSION_KEYS):
        return None
    if "session" not in spec or "market" not in spec:
        raise LabConfigError(
            "data.session and data.market go together: declare the label and the venue"
        )
    try:
        label = DailyLabel(spec["session"])
    except ValueError:
        choices = ", ".join(repr(k.value) for k in DailyLabel)
        raise LabConfigError(f"data.session must be one of {choices}") from None
    market = spec["market"]
    if isinstance(market, dict):
        if not market:
            raise LabConfigError("data.market must name at least one symbol")
        venues: str | dict[str, str] = {
            _text(symbol, "data.market"): _text(value, f"data.market.{symbol}")
            for symbol, value in market.items()
        }
    else:
        venues = _text(market, "data.market")
        if not venues:
            raise LabConfigError("data.market must be a market id such as 'vn.hose'")
    close = None
    if "close" in spec:
        try:
            close = time.fromisoformat(_text(spec["close"], "data.close"))
        except ValueError:
            raise LabConfigError("data.close must be a local time such as '15:00'") from None
        if close.tzinfo is not None:
            raise LabConfigError("data.close is a local time of the venue, without an offset")
    off_calendar = _text(spec.get("off_calendar"), "data.off_calendar", "raise")
    if off_calendar not in ("raise", "keep", "drop"):
        raise LabConfigError("data.off_calendar must be 'raise', 'keep' or 'drop'")
    return {"label": label, "market": venues, "close": close, "off_calendar": off_calendar}


def _restamp(data: MarketData, session: Mapping[str, Any]) -> MarketData:
    """``data`` with every daily bar checked and restamped at its venue's daily close."""
    bars = [bar for symbol in data.symbols for bar in data.rows(symbol)]
    try:
        restamped = normalize_daily(
            bars,
            session["label"],
            session["market"],
            close=session["close"],
            off_calendar=session["off_calendar"],
        )
    except SessionError as exc:
        raise LabConfigError(f"data.session: {exc}") from None
    if not restamped:
        raise LabConfigError("data.session: no bar is left after off_calendar='drop'")
    return MarketData.from_bars(restamped)


def _load_columnar(spec: Mapping[str, Any], base_dir: Path | None) -> tuple[MarketData, str]:
    """The ``parquet`` and ``sql`` data forms (both need the ``vietquant[data]`` extra) and a
    ``csv`` read with ``tz``."""
    from vietquant.data.frames import DataError
    from vietquant.data.io import read_bars, read_bars_sql

    def resolve(value: object, field: str) -> Path:
        path = Path(_text(value, field, limit=MAX_PATH_CHARS))
        return base_dir / path if base_dir is not None and not path.is_absolute() else path

    form = "csv" if "csv" in spec else "parquet" if "parquet" in spec else "sql"
    tz = _text(spec["tz"], "data.tz") if "tz" in spec else None
    try:
        if form in ("csv", "parquet"):
            path = resolve(spec[form], f"data.{form}")
            return read_bars(path, format=form, tz=tz), f"{form}:{path.name}"
        sql = _object(spec["sql"], "data.sql", required={"query"}, optional={"database"})
        database = resolve(sql["database"], "data.sql.database") if "database" in sql else None
        query = _text(sql["query"], "data.sql.query", limit=_MAX_QUERY_CHARS)
        label = f"sql:{database.name}" if database is not None else "sql"
        return read_bars_sql(query, database=database), label
    except ModuleNotFoundError as exc:
        raise LabConfigError(str(exc)) from None
    except DataError as exc:
        raise LabConfigError(f"data.{form}: {exc}") from None
