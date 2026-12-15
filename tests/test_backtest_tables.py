from __future__ import annotations

import sys
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant import lab
from vietquant.backtest.portfolio import Position
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.tables import result_tables
from vietquant.core.domain import Fill, Instrument, Side, to_ns
from vietquant.data.spec import load_data
from vietquant.tables import Table

CONFIG = {
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 5}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "benchmark": "AAA",
}


@pytest.fixture(scope="module")
def run() -> lab.BacktestRun:
    return lab.run_backtest_config(CONFIG)


def test_table_set_and_columns(run: lab.BacktestRun) -> None:
    loaded = load_data(CONFIG["data"])
    tables = result_tables(run.result, loaded.instruments)
    assert list(tables) == ["equity", "weights", "orders", "fills", "trades", "positions"]
    assert all(isinstance(t, Table) for t in tables.values())
    assert tables["equity"].columns == (
        "ts", "equity", "cash", "benchmark", "gross_exposure", "net_exposure", "returns",
        "drawdown",
    )  # fmt: skip
    assert tables["weights"].columns == ("ts", "symbol", "weight")
    assert tables["fills"].columns[:3] == ("order_id", "ts", "symbol")
    assert "pnl" in tables["trades"].columns and "holding_seconds" in tables["trades"].columns


def test_equity_table_matches_result(run: lab.BacktestRun) -> None:
    equity = result_tables(run.result, load_data(CONFIG["data"]).instruments)["equity"]
    result = run.result
    assert len(equity) == len(result.timestamps) == 120
    assert equity["ts"][0] == datetime(2019, 1, 1, tzinfo=UTC)
    assert list(equity["equity"]) == [float(x) for x in result.equity]
    assert list(equity["benchmark"]) == [float(x) for x in result.benchmark_equity or ()]
    assert equity["returns"][0] is None
    returns = equity["returns"]
    assert returns[5] == pytest.approx(float(result.equity[5] / result.equity[4] - 1))
    peak = 0.0
    for value, dd in zip(equity["equity"], equity["drawdown"], strict=True):
        peak = max(peak, value)
        assert dd == pytest.approx(value / peak - 1)
        assert dd <= 0.0
    assert min(equity["drawdown"]) < 0.0


def test_orders_fills_trades_positions_are_consistent(run: lab.BacktestRun) -> None:
    result = run.result
    tables = result_tables(result, load_data(CONFIG["data"]).instruments)
    assert len(tables["orders"]) == len(result.orders) > 0
    assert len(tables["fills"]) == len(result.fills) > 0
    assert set(tables["orders"]["status"]) <= {s.value for s in type(result.orders[0].status)}
    assert tables["fills"]["side"][0] in {"buy", "sell"}
    bought = sum(
        q
        for q, s in zip(tables["fills"]["quantity"], tables["fills"]["side"], strict=True)
        if s == "buy"
    )
    sold = sum(
        q
        for q, s in zip(tables["fills"]["quantity"], tables["fills"]["side"], strict=True)
        if s == "sell"
    )
    open_quantity = sum(tables["positions"]["quantity"])
    assert bought - sold == pytest.approx(open_quantity)
    trades = tables["trades"]
    assert len(trades) > 0
    for entry, exit_, held in zip(
        trades["entry_ts"], trades["exit_ts"], trades["holding_seconds"], strict=True
    ):
        assert exit_ >= entry and held == (exit_ - entry).total_seconds()


def test_weights_are_long_format(run: lab.BacktestRun) -> None:
    weights = result_tables(run.result, load_data(CONFIG["data"]).instruments)["weights"]
    assert set(weights["symbol"]) <= {"AAA", "BBB"}
    expected = sum(len(w) for w in run.result.weights)
    assert len(weights) == expected
    first = next(w for w in run.result.weights if w)
    symbol, value = next(iter(first.items()))
    assert any(
        s == symbol and v == value
        for s, v in zip(weights["symbol"], weights["weight"], strict=True)
    )


def test_multiplier_scales_trade_pnl_and_notional() -> None:
    def fill(order_id: int, side: Side, price: str, ts: int) -> Fill:
        return Fill(order_id, "ES", side, Decimal(2), Decimal(price), ts, fee=Decimal("1"))

    t0 = to_ns(datetime(2024, 1, 2, tzinfo=UTC))
    t1 = to_ns(datetime(2024, 1, 3, tzinfo=UTC))
    result = BacktestResult(
        timestamps=(t0, t1),
        equity=(Decimal(1000), Decimal(1100)),
        cash=(Decimal(500), Decimal(1100)),
        benchmark_equity=None,
        gross_exposure=(Decimal(500), Decimal(0)),
        net_exposure=(Decimal(500), Decimal(0)),
        weights=({"ES": 0.5}, {}),
        fills=(fill(1, Side.BUY, "100", t0), fill(2, Side.SELL, "110", t1)),
        orders=(),
        records={},
        strategy_name="x",
        strategy_params={},
        warnings=(),
        final_positions=(Position("ES"),),
    )
    es = Instrument("ES", multiplier=Decimal(5))
    tables = result_tables(result, {"ES": es})
    # (110 - 100) * 2 lots * 5 = 100 gross, minus 1 + 1 fees
    assert tables["trades"]["pnl"] == (pytest.approx(98.0),)
    assert tables["trades"]["direction"] == ("long",)
    assert tables["fills"]["notional"] == (1000.0, 1100.0)
    assert tables["equity"]["benchmark"] == (None, None)
    assert len(tables["orders"]) == 0 and len(tables["positions"]) == 0
    assert tables["equity"]["returns"] == (None, pytest.approx(0.1))
    unknown = result_tables(result, {})  # unknown symbols default to multiplier 1
    assert unknown["trades"]["pnl"] == (pytest.approx(18.0),)


def test_tables_export_without_optional_packages(
    run: lab.BacktestRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("pandas", "polars", "pyarrow", "duckdb"):
        monkeypatch.setitem(sys.modules, name, None)
    tables = result_tables(run.result, load_data(CONFIG["data"]).instruments)
    csv_text = tables["equity"].to_csv()
    assert csv_text and csv_text.splitlines()[0].startswith("ts,equity,cash")
    assert tables["fills"].to_dict()["symbol"]
    with pytest.raises(ModuleNotFoundError, match=r"vietquant\[data\]"):
        tables["equity"].to_pandas()
