"""Market data from a config ``data`` block: synthetic, CSV, Parquet, SQL or a registered source."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vietquant import plugins
from vietquant.core.domain import Instrument
from vietquant.core.spec import (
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
    one DuckDB SELECT that returns the bar columns (``database`` optional, opened read-only);
    relative paths resolve against ``base_dir``.
    """
    forms = ("synthetic", "csv", "parquet", "sql", "source")
    spec = _object(spec, "data", required=set(), optional={*forms, "instruments"})
    if sum(key in spec for key in forms) != 1:
        raise LabConfigError("data needs exactly one of synthetic, csv, parquet, sql or source")
    if "synthetic" in spec:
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
    elif "csv" in spec:
        path = Path(_text(spec["csv"], "data.csv"))
        if base_dir is not None and not path.is_absolute():
            path = base_dir / path
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            bars = load_bars_csv(stream)
        data = MarketData.from_bars(bars)
        label = f"csv:{path.name}"
    else:
        data, label = _load_columnar(spec, base_dir)
    declared = spec.get("instruments", {})
    if not isinstance(declared, dict):
        raise LabConfigError("data.instruments must be an object keyed by symbol")
    instruments = {symbol: _instrument(declared.get(symbol, {}), symbol) for symbol in data.symbols}
    return LoadedData(instruments, data, label)


def _load_columnar(spec: Mapping[str, Any], base_dir: Path | None) -> tuple[MarketData, str]:
    """The ``parquet`` and ``sql`` data forms; both need the ``vietquant[data]`` extra."""
    from vietquant.data.frames import DataError
    from vietquant.data.io import read_bars, read_bars_sql

    def resolve(value: object, field: str) -> Path:
        path = Path(_text(value, field))
        return base_dir / path if base_dir is not None and not path.is_absolute() else path

    form = "parquet" if "parquet" in spec else "sql"
    try:
        if form == "parquet":
            path = resolve(spec["parquet"], "data.parquet")
            return read_bars(path, format="parquet"), f"parquet:{path.name}"
        sql = _object(spec["sql"], "data.sql", required={"query"}, optional={"database"})
        database = resolve(sql["database"], "data.sql.database") if "database" in sql else None
        query = _text(sql["query"], "data.sql.query")
        label = f"sql:{database.name}" if database is not None else "sql"
        return read_bars_sql(query, database=database), label
    except ModuleNotFoundError as exc:
        raise LabConfigError(str(exc)) from None
    except DataError as exc:
        raise LabConfigError(f"data.{form}: {exc}") from None
