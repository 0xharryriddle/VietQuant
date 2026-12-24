"""Backtest diagnostics: planted cases, a clean run, determinism and the MCP payload."""

from __future__ import annotations

import json
import math
import random
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import SyntheticFill
from vietquant.backtest.margin import MarginEvent
from vietquant.backtest.result import BacktestResult, OrderRecord
from vietquant.backtest.strategy import build_strategy
from vietquant.core.domain import (
    NS_PER_DAY,
    Fill,
    Instrument,
    Order,
    OrderStatus,
    Side,
)
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.lab import summarize
from vietquant.mcp.schema import validate
from vietquant.research.diagnostics import diagnose

D = Decimal
START = datetime(2020, 1, 1, tzinfo=UTC)
T0 = int(START.timestamp() * 1e9)
INSTR = {"AAA": Instrument("AAA")}


def make(
    equity: list[float],
    *,
    fills: tuple[Fill, ...] = (),
    orders: tuple[OrderRecord, ...] = (),
    exposure: float = 1.0,
    benchmark: list[float] | None = None,
    params: dict | None = None,
    margin: tuple[MarginEvent, ...] = (),
    t0: int = T0,
) -> BacktestResult:
    n = len(equity)
    eq = tuple(D(str(v)) for v in equity)
    return BacktestResult(
        timestamps=tuple(t0 + i * NS_PER_DAY for i in range(n)),
        equity=eq,
        cash=eq,
        benchmark_equity=None if benchmark is None else tuple(D(str(v)) for v in benchmark),
        gross_exposure=tuple(v * D(str(exposure)) for v in eq),
        net_exposure=tuple(v * D(str(exposure)) for v in eq),
        weights=tuple({} for _ in eq),
        fills=fills,
        orders=orders,
        records={},
        strategy_name="planted",
        strategy_params=params or {},
        warnings=(),
        final_positions=(),
        margin_events=margin,
    )


def trade(i: int, pnl: float, day: int = 0) -> tuple[Fill, Fill]:
    """A buy at 100 then a sell at 100 + pnl (quantity 1) five bars later."""
    t = T0 + (day + i * 6) * NS_PER_DAY
    return (
        Fill(2 * i, "AAA", Side.BUY, D(1), D(100), t),
        Fill(2 * i + 1, "AAA", Side.SELL, D(1), D(str(100 + pnl)), t + 5 * NS_PER_DAY),
    )


def rejected(reason: str, i: int = 1) -> OrderRecord:
    order = Order(i, "AAA", Side.BUY, D(100), ts_ns=T0 + i * NS_PER_DAY)
    return OrderRecord(order, OrderStatus.REJECTED, D(0), None, reason)


def ids(result: BacktestResult, **kw) -> dict[str, dict]:
    return {f["id"]: f for f in diagnose(result, INSTR, **kw)["findings"]}


def rising(n: int = 300, daily: float = 0.001, noise: float = 0.01, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    out = [100.0]
    for _ in range(n - 1):
        out.append(out[-1] * (1 + daily + rng.gauss(0, noise)))
    return out


def test_few_trades_and_hint() -> None:
    fills = tuple(f for i in range(4) for f in trade(i, 5.0))
    found = ids(make(rising(), fills=fills))
    f = found["few_trades"]
    assert f["severity"] == "high" and f["evidence"]["count"] == 4
    assert len(f["evidence"]["samples"]) <= 5 and f["fix"]
    assert "minimum track record" in f["fix"] or "Sharpe" in f["fix"]


def test_concentration() -> None:
    pnls = [50.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    fills = tuple(f for i, p in enumerate(pnls) for f in trade(i, p))
    f = ids(make(rising(), fills=fills))["concentration"]
    assert f["severity"] == "high"
    flat = tuple(f for i in range(8) for f in trade(i, 2.0))
    assert "concentration" not in ids(make(rising(), fills=flat))


def test_lucky_curve() -> None:
    noisy = next(c for c in (rising(200, 0.0004, 0.02, seed) for seed in range(50)) if c[-1] > c[0])
    f = ids(make(noisy))["lucky_curve"]
    assert f["evidence"]["count"] > 80
    steady = [100.0 * 1.002**i for i in range(200)]
    assert "lucky_curve" not in ids(make(steady))
    # A positive raw mean can be negative against the cash rate.
    assert "lucky_curve" not in ids(make(noisy), risk_free=[0.1] * 199)
    assert "lucky_curve" not in ids(make(noisy), risk_free=0.5, periods_per_year=12)


@pytest.mark.parametrize(
    ("check", "reason"),
    [
        (
            "limit_locked_attempts",
            "price 110 is outside the daily band [93, 107]",
        ),
        ("t2_blocked", "selling 100 but only 0 shares are settled (T+2 on vn_hose, 2024-01-02)"),
        (
            "lot_rejections",
            "quantity 150 is neither a board lot (multiple of 100) nor an odd lot (1-99)",
        ),
        ("leverage_rejects", "leverage limit exceeded"),
    ],
)
def test_rejection_checks(check: str, reason: str) -> None:
    orders = tuple(rejected(reason, i) for i in range(1, 8))
    f = ids(make(rising(), orders=orders))[check]
    assert f["evidence"]["count"] == 7
    assert len(f["evidence"]["samples"]) == 5
    assert ids(make(rising())).get(check) is None


def test_margin_calls() -> None:
    event = MarginEvent(T0 + 5 * NS_PER_DAY, "call", D(50), D(80))
    f = ids(make(rising(), margin=(event,)))["margin_calls"]
    assert f["severity"] == "high"


def test_cost_drag() -> None:
    fills = tuple(
        Fill(i, "AAA", Side.BUY, D(1), D(100), T0 + i * NS_PER_DAY, D(40)) for i in range(5)
    )
    eq = [1000.0] * 5 + [1100.0] * 5  # net +100, fees 200 => gross 300, drag 67%
    f = ids(make(eq, fills=fills))["high_turnover"]
    assert f["severity"] == "warn"
    assert "high_turnover" not in ids(make(eq))


def test_cash_flows_do_not_create_fee_capacity_or_change_dollar_cost_drag():
    # A deposit of 1,000 is not profit. The two fills traded 100 + 110.
    result = replace(make([1000, 2000, 2010], fills=trade(0, 10)), flows=(D(0), D(1000), D(0)))
    note = ids(result)["costs_not_modelled"]["evidence"]
    assert note["count"] == 2 and "476.19 bps" in note["samples"][1]
    summary = summarize(result, INSTR, config=BacktestConfig(max_leverage=D(2)))
    assert summary["trading"]["turnover"] == pytest.approx(210 / 1670)
    for phrase in (
        "No venue rules",
        "No slippage model",
        "No transaction fees",
        "maintenance margin",
    ):
        assert any(phrase in text for text in summary["warnings"])
    paid = replace(
        result,
        equity=(D(1000), D(2000), D(1998)),
        fills=tuple(replace(f, fee=D(6)) for f in result.fills),
    )
    assert ids(paid)["high_turnover"]["severity"] == "high"  # fees 12 > gross 10
    assert "costs_not_modelled" not in ids(paid)


def test_synthetic_cashout_is_not_a_fee_bearing_trade():
    closed = SyntheticFill(2, "AAA", Side.SELL, D(1), D(110), T0 + NS_PER_DAY)
    result = make([1000, 1010], fills=(trade(0, 10)[0], closed))
    evidence = ids(result)["costs_not_modelled"]["evidence"]
    assert evidence["count"] == 1 and "1000.00 bps" in evidence["samples"][1]
    assert "costs_not_modelled" not in ids(replace(result, fills=(closed,)))


def test_idle_capital() -> None:
    assert "idle_capital" in ids(make(rising(), exposure=0.05))
    assert "idle_capital" not in ids(make(rising(), exposure=0.9))


def test_benchmark_beats_strategy() -> None:
    steady_bench = [100.0 * 1.003**i for i in range(100)]
    jumpy = rising(100, daily=0.0, noise=0.02, seed=4)
    assert "benchmark_beats_strategy" in ids(make(jumpy, benchmark=steady_bench))
    assert "benchmark_beats_strategy" not in ids(make(jumpy))
    assert "benchmark_beats_strategy" not in ids(make(steady_bench, benchmark=jumpy))


def test_warmup_trades() -> None:
    early = Fill(1, "AAA", Side.BUY, D(1), D(100), T0 + 3 * NS_PER_DAY)
    late = Fill(2, "AAA", Side.SELL, D(1), D(101), T0 + 90 * NS_PER_DAY)
    found = ids(make(rising(), fills=(early, late), params={"slow": 20}))
    assert found["warmup_trades"]["evidence"]["count"] == 1
    assert "warmup_trades" not in ids(make(rising(), fills=(early, late)))  # not inferable


def test_crisis_periods() -> None:
    t0 = int(datetime(2020, 1, 1, tzinfo=UTC).timestamp() * 1e9)
    eq = [100.0 - 0.3 * i for i in range(150)]
    f = ids(make(eq, t0=t0))["crisis_periods"]
    assert f["severity"] == "info"
    assert any("2020 COVID crash" in s for s in f["evidence"]["samples"])
    assert "crisis_periods" not in ids(make(rising()[:20], t0=t0 + 600 * NS_PER_DAY * 3))


def test_param_count() -> None:
    params = {f"p{i}": i for i in range(11)}
    assert ids(make(rising(), params=params))["param_count"]["evidence"]["count"] == 11
    assert "param_count" not in ids(make(rising(), params={"a": 1}))


def test_cap_sorting_and_truncation() -> None:
    orders = tuple(
        rejected(r, i)
        for i, r in enumerate(
            [
                "leverage limit exceeded",
                "price 1 is outside the daily band [2, 3]",
                "quantity 5 is not a multiple of the lot size 100",
            ],
            1,
        )
    )
    result = make(rising(), orders=orders, params={f"p{i}": i for i in range(12)}, exposure=0.01)
    full = diagnose(result, INSTR)
    order = [f["severity"] for f in full["findings"]]
    assert order == sorted(order, key={"high": 0, "warn": 1, "info": 2}.get)
    capped = diagnose(result, INSTR, limit=2)
    assert len(capped["findings"]) == 2
    assert capped["truncated"] == len(full["findings"]) - 2 > 0
    assert capped["findings"] == full["findings"][:2]


def _clean_run() -> tuple[BacktestResult, dict]:
    instruments, bars = synthetic_universe(
        [f"S{i:02d}" for i in range(6)], start=START, periods=1500, seed=11
    )
    result = run_backtest(
        MarketData.from_bars(bars),
        instruments,
        build_strategy("sma_crossover", {"fast": 5, "slow": 20}),
        BacktestConfig(initial_cash=D(1_000_000)),
    )
    return result, instruments


def test_clean_long_run_has_no_high_findings() -> None:
    result, instruments = _clean_run()
    out = diagnose(result, instruments)
    assert [f for f in out["findings"] if f["severity"] == "high"] == []
    assert len(out["findings"]) <= 10


def test_deterministic_and_json_safe() -> None:
    result, instruments = _clean_run()
    a, b = diagnose(result, instruments), diagnose(result, instruments)
    assert a == b
    assert json.loads(json.dumps(a)) == a
    assert math.isfinite(a["truncated"])
    assert summarize(result, instruments)["diagnostics"] == a


def test_finding_shape() -> None:
    fills = tuple(f for i in range(3) for f in trade(i, 5.0))
    for f in diagnose(make(rising(), fills=fills, exposure=0.05), INSTR)["findings"]:
        assert set(f) == {"id", "severity", "title", "evidence", "fix"}
        assert f["severity"] in ("high", "warn", "info")
        assert set(f["evidence"]) == {"count", "samples"}
        assert len(f["evidence"]["samples"]) <= 5


def test_mcp_backtest_payload_conforms(tmp_path) -> None:
    from test_mcp_server import Client

    client = Client("--study", "diag", "--db", str(tmp_path / "s.db"))
    try:
        client.handshake()
        tools = client.request("tools/list")["result"]["tools"]
        schema = next(t for t in tools if t["name"] == "backtest")["outputSchema"]
        handle = client.ok("dataset_synthetic", {"seed": 7, "days": 400, "start": "2020-01-01"})
        out = client.ok(
            "backtest",
            {
                "dataset": handle["dataset"],
                "strategy": "sma_crossover",
                "params": {"fast": 10, "slow": 40},
            },
        )
        assert "diagnostics" in out and set(out["diagnostics"]) == {"findings", "truncated"}
        assert any("No dated universe" in w for w in out["warnings"])
        assert any("No venue rules" in w for w in out["warnings"])
        assert validate(out, schema) is None
    finally:
        client.proc.kill()
