"""Behaviour of the R package's Python bridge (``r/vietquant/inst/python/vq_bridge.py``).

The R package sends JSON and receives plain values through these functions; the checks here
run without R.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import statistics
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

BRIDGE = Path(__file__).resolve().parents[1] / "r/vietquant/inst/python/vq_bridge.py"


def _load():
    spec = importlib.util.spec_from_file_location("vq_bridge_under_test", BRIDGE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vq = _load()


def _returns(n: int = 250, seed: int = 11) -> dict[str, list[float]]:
    rng = random.Random(seed)
    common = [rng.gauss(0, 0.008) for _ in range(n)]
    return {
        "A": [c + rng.gauss(0, 0.004) for c in common],
        "B": [0.5 * c + rng.gauss(0, 0.02) for c in common],
        "C": [rng.gauss(0, 0.012) for _ in range(n)],
        "D": [-0.3 * c + rng.gauss(0, 0.006) for c in common],
    }


def test_r_safe_turns_ints_outside_the_r_integer_range_into_floats() -> None:
    # R integers are 32-bit (NA is -2**31); reticulate wraps larger Python ints silently
    out = vq.r_safe({"t": [1549756800000, (2**31, True)], "n": 2**31 - 1, "m": -(2**31)})
    assert out == {
        "t": [1549756800000.0, [2147483648.0, True]],
        "n": 2147483647,
        "m": -2147483648.0,
    }
    assert type(out["t"][0]) is float and type(out["n"]) is int and out["t"][1][1] is True


def test_iso_text_without_an_offset_is_utc() -> None:
    assert vq._parse("2020-06-30") == datetime(2020, 6, 30, tzinfo=UTC)
    seven = timezone(timedelta(hours=7))
    assert vq._parse("2020-06-30T09:00:00+07:00") == datetime(2020, 6, 30, 9, tzinfo=seven)


def test_backtest_tables_use_the_venue_multiplier() -> None:
    config = {
        "data": {"synthetic": {"symbols": ["VN30F2501"], "periods": 120, "seed": 4}},
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        "market": {"id": "vn.vn30f", "rules": "current"},
        "account": {"initial_cash": "1000000000"},
    }
    tables = vq.run_backtest(json.dumps(config), None)["tables"]
    fills, trades, equity = tables["fills"], tables["trades"], tables["equity"]
    assert len(tables["positions"]) == 0  # flat at the end
    # VN30F: 100,000 VND per index point
    for price, qty, notional in zip(
        fills["price"], fills["quantity"], fills["notional"], strict=True
    ):
        assert math.isclose(notional, price * qty * 100000, rel_tol=1e-12)
    assert math.isclose(
        sum(float(p) for p in trades["pnl"]),
        float(equity["equity"][-1]) - float(equity["equity"][0]),
        rel_tol=1e-12,
    )


def test_named_constraints_and_budgets_are_matched_by_name() -> None:
    returns = json.dumps(_returns())

    def weights(constraints: dict, options: dict | None = None, method: str = "min_variance"):
        out = vq.optimize(
            returns,
            method,
            "null",
            "sample",
            "{}",
            json.dumps(constraints),
            json.dumps(options or {}),
        )
        return out["weights"]

    by_column = weights({"upper": [1, 1, 1, 0.1]})
    assert math.isclose(by_column[3], 0.1, abs_tol=1e-9)
    assert weights({"upper": {"D": 0.1, "C": 1, "B": 1, "A": 1}}) == by_column
    assert weights({"current": {"C": 1, "A": 0, "B": 0, "D": 0}, "turnover_penalty": 1}) == weights(
        {"current": [0, 0, 1, 0], "turnover_penalty": 1}
    )
    budgets = {"D": 0.1, "C": 0.1, "B": 0.1, "A": 0.7}
    assert weights({}, {"budgets": budgets}, "risk_parity") == weights(
        {}, {"budgets": [0.7, 0.1, 0.1, 0.1]}, "risk_parity"
    )
    with pytest.raises(
        ValueError, match=r"upper names must match the assets \(unknown \['E'\], missing \['D'\]\)"
    ):
        weights({"upper": {"E": 0.1, "C": 1, "B": 1, "A": 1}})


def test_named_lots_are_matched_by_name() -> None:
    weights, prices = json.dumps({"HPG": 0.5, "VCB": 0.5}), json.dumps({"HPG": 27000, "VCB": 90000})
    out = vq.discrete_allocation(
        weights, prices, "100000000", json.dumps({"VCB": 10, "HPG": 100}), "greedy", "{}"
    )
    table = out["table"]
    lots = dict(zip(table["symbol"]["values"], table["lots"]["values"], strict=True))
    shares = dict(zip(table["symbol"]["values"], table["shares"]["values"], strict=True))
    assert shares == {"HPG": lots["HPG"] * 100, "VCB": lots["VCB"] * 10}
    wide = vq.discrete_allocation(
        weights, prices, "100000000", json.dumps({"VCB": 10, "HPG": 100, "FPT": 1}), "greedy", "{}"
    )
    assert wide["table"] == table  # unused names are ignored, as for prices
    with pytest.raises(ValueError, match="no lot size for HPG"):
        vq.discrete_allocation(
            weights, prices, "100000000", json.dumps({"VCB": 10}), "greedy", "{}"
        )


def test_event_study_sorts_prices_and_benchmark_by_time() -> None:
    rng = random.Random(3)
    n = 120
    stamps = [(datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i + 1)) for i in range(n)]
    market = [rng.gauss(0, 0.005) for _ in range(n)]

    def path(start: float, rets: list[float]) -> list[float]:
        out, level = [], start
        for r in rets:
            level *= 1 + r
            out.append(level)
        return out

    iso = [t.strftime("%Y-%m-%dT%H:%M:%S.000000Z") for t in stamps]
    bench = {"ts": iso, "close": path(100, market)}
    rows: dict[str, list] = {"symbol": [], "ts": [], "close": []}
    for sym, day in (("S1", 60), ("S2", 70), ("S3", 80)):
        rets = [m + rng.gauss(0, 0.001) + (0.05 if i == day else 0.0) for i, m in enumerate(market)]
        rows["symbol"] += [sym] * n
        rows["ts"] += iso
        rows["close"] += path(50, rets)
    events = json.dumps({"symbol": ["S1", "S2", "S3"], "ts": [iso[60], iso[70], iso[80]]})
    options = json.dumps({"window": [-2, 5], "n_boot": 50, "seed": 1})
    ordered = vq.event_study(events, json.dumps(rows), json.dumps(bench), options)
    backwards = vq.event_study(
        events,
        json.dumps({k: v[::-1] for k, v in rows.items()}),
        json.dumps({k: v[::-1] for k, v in bench.items()}),
        options,
    )
    assert backwards["table"] == ordered["table"]
    # the planted 5 % jump on the event bar, minus the benchmark move
    car = ordered["table"]["car"]["values"][ordered["table"]["offset"]["values"].index(5)]
    assert math.isclose(car, 0.05, abs_tol=0.01)


def test_random_filter_annualises_with_periods_per_year() -> None:
    rng = random.Random(1)
    returns = [rng.gauss(0.001, 0.01) for _ in range(300)]
    mask = [(i // 10) % 2 == 0 for i in range(300)]
    out = vq.random_filter(json.dumps(returns), json.dumps(mask), 20, "spells", 0, 52)
    held = [r if m else 0.0 for r, m in zip(returns, mask, strict=True)]
    expected = statistics.fmean(held) / statistics.stdev(held) * math.sqrt(52)
    assert math.isclose(out["summary"]["real_sharpe"], expected, rel_tol=1e-12)


def test_model_panels_parse_every_datetime_column() -> None:
    pytest.importorskip("sklearn")
    rng = random.Random(1)
    n = 200
    stamps = [datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=i + 1) for i in range(n)]
    x = [rng.gauss(0, 1) for _ in range(n)]
    panel = {
        "ts": [t.isoformat() for t in stamps],
        "x": x,
        "y": [0.5 * v + rng.gauss(0, 0.1) for v in x],
        "t1": [(t + timedelta(days=3)).isoformat() for t in stamps],
    }
    text = json.dumps(panel)
    common = {"n_groups": 6, "n_test_groups": 2, "embargo": 2}
    by_end = vq.cpcv(text, ["ts", "t1"], ["x"], "y", json.dumps({**common, "label_end": "t1"}))
    by_horizon = vq.cpcv(text, ["ts", "t1"], ["x"], "y", json.dumps({**common, "horizon": 3}))
    # a label resolved three daily bars later is the same purge as horizon = 3
    assert by_end["paths"]["metric"] == by_horizon["paths"]["metric"]


def test_vq_markets_and_vq_market_say_the_hnx_share_market_ended() -> None:
    table = vq.markets_table()
    status = {
        market: (table["suspended"]["values"][i], i in table["suspended_from"]["na"])
        for i, market in enumerate(table["id"]["values"])
    }
    assert status["vn.hnx"] == (True, False) and status["vn.hose"] == (False, True)
    row = table["id"]["values"].index("vn.hnx")
    assert table["suspended_from"]["values"][row] == "2026-12-24"
    page = vq.market_describe("vn.hnx")
    assert (page["suspended"], page["suspended_from"], page["lot_size"]) == (
        True,
        "2026-12-24",
        "100",
    )
    assert "no share is listed on HNX any more" in page["halt_reason"]
    assert vq.market_describe("vn.vn30f")["halt_reason"] is None  # VN30F stays with HNX
