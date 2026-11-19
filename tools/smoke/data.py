"""Installed ``vietquant[data]`` surface: Parquet, DuckDB, pandas/polars and the CLI.

Run with the clean-install interpreter in isolated mode (``python -I``) and the project
root as the only argument; the clean venv must have the ``data`` extra installed.
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

BACKTEST_TABLES = ("equity", "fills", "orders", "positions", "trades", "weights")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"data smoke: {message}")


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    cli = Path(sys.executable).with_name("vietquant")
    return subprocess.run([str(cli), *args], capture_output=True, text=True, timeout=300)


def _ok(*args: str) -> subprocess.CompletedProcess[str]:
    result = _cli(*args)
    _require(
        result.returncode == 0, f"{' '.join(args[:2])} exit {result.returncode}: {result.stderr}"
    )
    return result


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _cli_checks(root: Path, work: Path) -> None:
    dirty = _cli("data", "inspect", str(root / "examples/data/bars_dirty.csv"), "--json")
    _require(dirty.returncode == 1, f"dirty inspect exit {dirty.returncode}: {dirty.stderr}")
    counts = json.loads(dirty.stdout)["summary"]["issues"]
    found = {kind for kind, n in counts.items() if n}
    _require(
        found == {"duplicate", "invalid_ohlc", "zero_volume", "gap"}, f"issue kinds {sorted(found)}"
    )

    clean_csv = root / "examples/data/bars_clean.csv"
    parquet = work / "bars.parquet"
    _ok("data", "convert", str(clean_csv), str(parquet))
    _require(parquet.read_bytes()[:4] == b"PAR1", "convert did not write Parquet")
    round_trip = work / "round.csv"
    _ok("data", "convert", str(parquet), str(round_trip))
    original, again = _csv_rows(clean_csv), _csv_rows(round_trip)
    _require(len(original) == len(again) == 30, f"round trip rows {len(again)}")
    key = ("symbol", "open", "high", "low", "close", "volume")
    pick = lambda rows: [tuple(float(r[k]) if k != "symbol" else r[k] for k in key) for r in rows]  # noqa: E731
    _require(pick(original) == pick(again), "csv -> parquet -> csv changed values")
    _ok("data", "inspect", str(parquet))

    weekly = work / "weekly.parquet"
    _ok("data", "resample", str(parquet), str(weekly), "--rule", "1w")
    weekly_csv = work / "weekly.csv"
    _ok("data", "convert", str(weekly), str(weekly_csv))
    rows = _csv_rows(weekly_csv)
    _require(0 < len(rows) < 30 and {r["symbol"] for r in rows} == {"AAA", "BBB"}, "resample")
    _require(
        sum(float(r["volume"]) for r in rows) == sum(float(r["volume"]) for r in original),
        "resample lost volume",
    )

    query = _ok(
        "data",
        "query",
        f"SELECT symbol, count(*) AS n FROM read_parquet('{parquet}') GROUP BY 1 ORDER BY 1",
    )
    _require(
        list(csv.reader(io.StringIO(query.stdout)))
        == [
            ["symbol", "n"],
            ["AAA", "15"],
            ["BBB", "15"],
        ],
        f"query output {query.stdout!r}",
    )
    refused = _cli("data", "query", "DROP TABLE x")
    _require(refused.returncode == 2 and not refused.stdout, "non-SELECT query accepted")

    export = work / "export"
    config = root / "examples/lab/backtest_trend.json"
    exported = json.loads(
        _ok(
            "data", "export-backtest", str(config), "--out", str(export), "--format", "parquet"
        ).stdout
    )
    _require(sorted(exported["files"]) == list(BACKTEST_TABLES), "export table names")
    for name in BACKTEST_TABLES:
        _require((export / f"{name}.parquet").read_bytes()[:4] == b"PAR1", f"{name}.parquet")
    _require(exported["files"]["equity"]["rows"] > 0, "export wrote no equity rows")


def _python_checks(root: Path, work: Path) -> None:
    import pandas
    import polars

    import vietquant as vq
    from vietquant.viz import svg

    data = vq.read_bars(root / "examples/lab/synthetic_bars.csv")
    table = vq.bars_table(data)
    frame = table.to_pandas()
    _require(isinstance(frame, pandas.DataFrame) and len(frame) == len(table), "to_pandas")
    _require(vq.Table.from_frame(frame) == table, "pandas round trip")
    pl_frame = table.to_polars()
    _require(isinstance(pl_frame, polars.DataFrame) and len(pl_frame) == len(table), "to_polars")
    _require(vq.Table.from_frame(pl_frame) == table, "polars round trip")
    _require(vq.Table.from_frame(table.to_arrow()) == table, "arrow round trip")

    parquet = work / "synthetic.parquet"
    vq.write_bars(data, parquet)
    _require(vq.read_bars(parquet).symbols == data.symbols, "parquet bars round trip")
    _require(vq.inspect_bars(frame).summary["rows"] == len(table), "inspect on a DataFrame")

    run = vq.run_backtest_config(
        {
            "title": "Parquet source smoke",
            "data": {
                "parquet": str(parquet),
                "instruments": {s: {"lot_size": "100"} for s in data.symbols},
            },
            "strategy": {
                "name": "inverse_volatility",
                "params": {"window": 60, "rebalance_every": 21},
            },
            "costs": {"commission_bps": "15", "sell_tax_bps": "10"},
            "slippage": {"model": "sqrt_impact", "coefficient": "0.1"},
        }
    )
    _require(run.summary["performance"]["periods"] == 503, "parquet backtest periods")
    tables = run.tables()
    _require(tuple(sorted(tables)) == BACKTEST_TABLES, f"run.tables keys {sorted(tables)}")
    _require(len(tables["equity"]) == 504, "equity table length (503 periods + start)")
    _require(len(tables["equity"].to_pandas()) == 504, "equity to_pandas")

    page = svg.tearsheet(run)

    class _Tags(HTMLParser):
        svgs = 0

        def handle_starttag(self, tag: str, attrs: object) -> None:
            self.svgs += tag == "svg"

    tags = _Tags()
    tags.feed(page)
    _require(tags.svgs >= 2, "tearsheet has no charts")
    start = page.index("<svg")
    ET.fromstring(page[start : page.index("</svg>", start) + len("</svg>")])


def main() -> None:
    root = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        _cli_checks(root, work)
        _python_checks(root, work)
    print("Wheel data extra: CLI Parquet/DuckDB, pandas/polars round trips, tearsheet: OK")


if __name__ == "__main__":
    main()
