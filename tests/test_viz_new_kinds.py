"""Portfolio, runtime, markets and agent-market dashboards: payloads, schemas and pages."""

from __future__ import annotations

import copy
import json
import math
import random
import re
from datetime import date
from decimal import Decimal
from typing import Any

import pytest

from vietquant.market.multiagent import simulate_agents
from vietquant.markets import get_market
from vietquant.portfolio import Constraints, estimate_covariance_ext
from vietquant.runtime.events import BarEvent
from vietquant.runtime.node import TradingNode
from vietquant.runtime.noderesult import NodeResult
from vietquant.runtime.recorder import MemorySink
from vietquant.viz import (
    agents_payload,
    market_payload,
    node_payload,
    portfolio_payload,
    render_dashboard,
    validate_payload,
)
from vietquant.viz.notebook import show


def _json_safe(payload: dict[str, Any]) -> dict[str, Any]:
    """Round-trips through strict JSON (no NaN/Infinity), as the page embeds it."""
    return json.loads(json.dumps(payload, allow_nan=False))


def _stable(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k != "generated_at"}


def _bad(payload: dict[str, Any], path: list[str | int], value: Any, match: str) -> None:
    broken = copy.deepcopy(payload)
    node: Any = broken
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        validate_payload(broken)


# ---------------------------------------------------------------------------- portfolio


@pytest.fixture(scope="module")
def returns() -> tuple[dict[str, list[float]], dict[str, list[float]]]:
    """Two correlated pairs (A1, A2) and (B1, B2) plus a loner, driven by two factors."""
    rng = random.Random(4)
    periods = 400
    f1 = [rng.gauss(0.0004, 0.01) for _ in range(periods)]
    f2 = [rng.gauss(0.0002, 0.01) for _ in range(periods)]
    noise = lambda s: [rng.gauss(0.0, s) for _ in range(periods)]  # noqa: E731
    e = {n: noise(0.003) for n in ("A1", "A2", "B1", "B2")}
    loner = noise(0.01)
    data = {
        "A1": [f1[t] + e["A1"][t] for t in range(periods)],
        "B1": [f2[t] + e["B1"][t] for t in range(periods)],
        "L": [x + 0.0003 for x in loner],
        "A2": [f1[t] + e["A2"][t] for t in range(periods)],
        "B2": [f2[t] + e["B2"][t] for t in range(periods)],
    }
    return data, {"f1": f1, "f2": f2}


def test_portfolio_payload_is_consistent(returns: Any) -> None:
    data, factors = returns
    payload = _json_safe(portfolio_payload(data, factors=factors, frontier_points=11))
    validate_payload(payload)
    assert payload["kind"] == "portfolio"
    names = [a["name"] for a in payload["assets"]]
    assert names == list(data)
    assert [p["name"] for p in payload["portfolios"]] == [
        "equal_weight", "inverse_volatility", "min_variance", "risk_parity", "hrp", "max_sharpe",
    ]  # fmt: skip
    for p in payload["portfolios"]:
        assert sum(p["weights"]) == pytest.approx(1.0, abs=1e-9)
        assert sum(p["risk_contributions"]) == pytest.approx(1.0, abs=1e-9)
        assert p["volatility"] > 0
    by_name = {p["name"]: p for p in payload["portfolios"]}
    assert by_name["equal_weight"]["weights"] == pytest.approx([0.2] * 5)
    # risk parity equalises risk shares; minimum variance has the lowest volatility
    assert by_name["risk_parity"]["risk_contributions"] == pytest.approx([0.2] * 5, abs=1e-4)
    assert min(p["volatility"] for p in payload["portfolios"]) == pytest.approx(
        by_name["min_variance"]["volatility"], rel=1e-6
    )
    # no listed portfolio beats the best Sharpe the metrics report
    best = max(p["sharpe"] for p in payload["portfolios"])
    assert {m["key"]: m["value"] for m in payload["metrics"]}["best_sharpe"] == pytest.approx(best)


def test_frontier_is_efficient_and_dominates_the_portfolios(returns: Any) -> None:
    data, _ = returns
    payload = portfolio_payload(data, frontier_points=15)
    vol, ret = payload["frontier"]["volatility"], payload["frontier"]["return"]
    assert len(vol) == len(ret) == 15
    assert all(b >= a - 1e-12 for a, b in zip(vol, vol[1:], strict=False))
    assert all(b > a for a, b in zip(ret, ret[1:], strict=False))
    # every optimiser portfolio sits on or to the right of the frontier
    for p in payload["portfolios"]:
        i = max(k for k, r in enumerate(ret) if r <= p["expected_return"] + 1e-12)
        assert p["volatility"] >= vol[i] - 1e-9


def _ranked_universe(means: list[float]) -> dict[str, list[float]]:
    """Assets ``S0..`` with exactly these sample means."""
    rng = random.Random(7)
    market = [rng.gauss(0.0, 0.008) for _ in range(250)]
    data = {}
    for i, mean in enumerate(means):
        series = [m + rng.gauss(0.0, 0.006 + 0.001 * i) for m in market]
        shift = mean - math.fsum(series) / len(series)
        data[f"S{i}"] = [x + shift for x in series]
    return data


_MEANS = [0.0001, 0.0002, 0.0003, 0.0004, 0.0005, 0.0006, 0.0007, 0.003]


@pytest.mark.parametrize(
    ("means", "constraints", "top"),
    [
        # filling the best assets first: 0.3 of S7, S6 and S5, 0.1 of S4
        (_MEANS, Constraints(upper=0.3), 0.00134),
        # S6 and S7 together at most 0.4: 0.3 of S7, 0.1 of S6, 0.3 of S5 and S4
        (
            _MEANS,
            Constraints(upper=0.3, groups={"g": ["S6", "S7"]}, group_bounds={"g": (None, 0.4)}),
            0.0013,
        ),
        # three names at most, of five: 0.6 of the best (S4) and 0.4 of the next
        (_MEANS[3:], Constraints(upper=0.6, max_assets=3), 0.00208),
    ],
    ids=["capped", "group-capped", "cardinality"],
)
def test_frontier_ends_at_the_highest_return_the_constraints_allow(
    means: list[float], constraints: Constraints, top: float
) -> None:
    payload = portfolio_payload(
        _ranked_universe(means),
        optimizers=("min_variance",),
        constraints=constraints,
        frontier_points=5,
    )
    vol, ret = payload["frontier"]["volatility"], payload["frontier"]["return"]
    assert len(vol) == len(ret) == 5
    assert ret[0] == pytest.approx(payload["portfolios"][0]["expected_return"], rel=1e-6)
    assert ret[-1] == pytest.approx(top * 252, rel=1e-6)
    steps = [b - a for a, b in zip(ret, ret[1:], strict=False)]
    assert steps == pytest.approx([(ret[-1] - ret[0]) / 4] * 4, rel=1e-4)
    assert all(b >= a - 1e-9 for a, b in zip(vol, vol[1:], strict=False))
    assert [w for w in payload["warnings"] if "frontier" in w] == [
        f"Efficient frontier ends at {top * 252:.1%} expected return, the highest the "
        "constraints allow."
    ]


def test_frontier_ends_where_the_tracking_error_limit_does() -> None:
    """Long-short with a slack box, the highest return within a tracking error ``t`` of the
    benchmark ``b`` is ``mu'b + t * sqrt((mu - g)' S^-1 (mu - g))``, where
    ``g = 1'S^-1 mu / 1'S^-1 1``."""
    data = _ranked_universe(_MEANS)
    cov = estimate_covariance_ext(
        [list(r) for r in zip(*data.values(), strict=True)], "ledoit_wolf"
    )
    inverse_mu, inverse_one = _solve(cov, _MEANS), _solve(cov, [1.0] * 8)
    g = sum(inverse_mu) / sum(inverse_one)
    spread = sum((m - g) * (a - g * b) for m, a, b in zip(_MEANS, inverse_mu, inverse_one,
                                                          strict=True))  # fmt: skip
    limit = 0.001
    top = sum(_MEANS) / 8 + limit * math.sqrt(spread)
    constraints = Constraints(
        long_only=False, lower=-1.0, upper=1.0, benchmark=[1 / 8] * 8, tracking_error=limit
    )
    frontier = portfolio_payload(
        data, optimizers=("min_variance",), constraints=constraints, frontier_points=4
    )["frontier"]
    assert len(frontier["return"]) == 4
    assert frontier["return"][-1] == pytest.approx(top * 252, rel=1e-6)


def test_frontier_with_two_of_four_assets_is_efficient_at_every_point() -> None:
    rng = random.Random(37)
    rows = [[rng.gauss(0.0004 * (i % 3), 0.008 + 0.002 * i) for i in range(4)] for _ in range(80)]
    data = {f"a{i}": [row[i] for row in rows] for i in range(4)}
    frontier = portfolio_payload(
        data,
        optimizers=("min_variance",),
        constraints=Constraints(upper=0.8, max_assets=2),
        covariance="sample",
        frontier_points=8,
    )["frontier"]
    mu = [sum(col) / 80 for col in data.values()]
    cov = estimate_covariance_ext(rows, "sample")

    def least_variance(floor: float) -> float:
        """Every pair of assets in closed form: x in the first, 1 − x in the second."""
        found = []
        for i in range(4):
            for j in range(i + 1, 4):
                low, high = 0.2, 0.8
                edge = (floor - mu[j]) / (mu[i] - mu[j])
                low, high = (max(low, edge), high) if mu[i] > mu[j] else (low, min(high, edge))
                if low > high:
                    continue
                best = (cov[j][j] - cov[i][j]) / (cov[i][i] + cov[j][j] - 2 * cov[i][j])
                x = min(max(best, low), high)
                found.append(
                    x * x * cov[i][i] + (1 - x) ** 2 * cov[j][j] + 2 * x * (1 - x) * cov[i][j]
                )
        return min(found)

    vol, ret = frontier["volatility"], frontier["return"]
    assert len(vol) == len(ret) == 8
    assert all(b >= a - 1e-12 for a, b in zip(vol, vol[1:], strict=False))
    for v, r in zip(vol, ret, strict=True):
        assert v**2 / 252 == pytest.approx(least_variance(r / 252 - 1e-12), rel=1e-6)


def test_frontier_from_the_cardinality_heuristic_never_loses_risk_as_return_rises() -> None:
    rng = random.Random(327)
    data = {f"a{i}": [] for i in range(5)}
    for _ in range(80):
        for i, column in enumerate(data.values()):
            column.append(rng.gauss(0.0004 * (i % 3), 0.008 + 0.002 * i))
    frontier = portfolio_payload(
        data,
        optimizers=("min_variance",),
        constraints=Constraints(upper=0.8, max_assets=2, cardinality_exact_max=1),
        covariance="sample",
        frontier_points=8,
    )["frontier"]
    vol = frontier["volatility"]
    assert len(vol) == 8
    assert all(b >= a - 1e-12 for a, b in zip(vol, vol[1:], strict=False))


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Gaussian elimination for a positive definite system."""
    rows = [[*row, value] for row, value in zip(matrix, rhs, strict=True)]
    n = len(rows)
    for i in range(n):
        rows[i] = [v / rows[i][i] for v in rows[i]]
        for k in range(n):
            if k != i:
                factor = rows[k][i]
                rows[k] = [a - factor * b for a, b in zip(rows[k], rows[i], strict=True)]
    return [row[n] for row in rows]


def test_correlation_matrix_is_clustered_valid_and_symmetric(returns: Any) -> None:
    data, _ = returns
    corr = portfolio_payload(data)["correlation"]
    order = corr["assets"]
    assert sorted(order) == sorted(data)
    matrix = corr["matrix"]
    for i in range(5):
        assert matrix[i][i] == pytest.approx(1.0)
        for j in range(5):
            assert matrix[i][j] == pytest.approx(matrix[j][i])
            assert -1.0 <= matrix[i][j] <= 1.0
    # strongly linked pairs end up next to each other in the clustered order
    for pair in (("A1", "A2"), ("B1", "B2")):
        assert abs(order.index(pair[0]) - order.index(pair[1])) == 1


def test_factor_decomposition_shares_add_up(returns: Any) -> None:
    data, factors = returns
    factor = portfolio_payload(data, factors=factors)["factor"]
    assert factor["factors"] == ["f1", "f2"]
    assert factor["assets"] == list(data)
    for entry in factor["portfolios"]:
        total = sum(entry["factor_contributions"]) + entry["specific_share"]
        assert total == pytest.approx(1.0, abs=1e-9)
        assert entry["factor_share"] == pytest.approx(sum(entry["factor_contributions"]))
    assert all(0.0 <= r <= 1.0 for r in factor["r_squared"])
    assert portfolio_payload(data)["factor"] is None


def test_portfolio_payload_rejects_bad_calls(returns: Any) -> None:
    data, _ = returns
    with pytest.raises(ValueError, match="at least two assets"):
        portfolio_payload({"only": data["L"]})
    with pytest.raises(ValueError, match="not listed"):
        portfolio_payload(data, options={"hrp": {}}, optimizers=("equal_weight",))
    with pytest.raises(ValueError, match="distinct"):
        portfolio_payload(data, optimizers=("hrp", "hrp"))
    with pytest.raises(ValueError, match="unknown optimizer"):
        portfolio_payload(data, optimizers=("nope",))


def test_portfolio_schema_rejects_inconsistent_payloads(returns: Any) -> None:
    data, factors = returns
    base = _json_safe(portfolio_payload(data, factors=factors, frontier_points=5))
    _bad(base, ["portfolios", 0, "weights"], [0.5, 0.5], "weights must have 5 entries")
    _bad(base, ["correlation", "assets"], ["A1", "A1", "B1", "B2", "L"], "permutation")
    _bad(base, ["frontier", "return"], [0.1], "equal length")
    _bad(base, ["factor", "assets"], ["x"] * 5, "factor.assets")
    _bad(base, ["portfolios", 0, "sharpe"], "high", "sharpe")


# ----------------------------------------------------------------------------- runtime


def _node_config(*, limit: str = "3000", latency_ns: int = 0) -> dict[str, Any]:
    return {
        "mode": "backtest",
        "account": {"currency": "USD", "initial_cash": "250000"},
        "replay": {
            "synthetic": {
                "symbols": ["AAA", "BBB", "CCC", "DDD", "EEE"],
                "periods": 400,
                "seed": 21,
                "start": "2024-01-01T00:00:00+00:00",
                "interval": "1d",
            }
        },
        "venue": {"type": "sim", "commission_bps": "5", "latency_ns": latency_ns},
        "strategies": [
            {
                "name": "bar:xs_momentum",
                "params": {
                    "lookback": 60,
                    "skip": 5,
                    "top": 2,
                    "bottom": 2,
                    "rebalance_every": 10,
                    "gross": 0.8,
                },
            }  # fmt: skip
        ],
        "risk": {"daily_loss_limit": limit, "max_position_notional": "150000"},
    }


@pytest.fixture(scope="module")
def killed_run() -> tuple[NodeResult, dict[str, list[tuple[int, Decimal]]]]:
    sink = MemorySink()
    result = TradingNode(_node_config(), sinks=[sink]).run()
    prices: dict[str, list[tuple[int, Decimal]]] = {}
    for event in sink.events:
        if isinstance(event, BarEvent):
            prices.setdefault(event.instrument, []).append((event.ts_event, event.close))
    return result, prices


def test_runtime_payload_matches_the_node_result(killed_run: Any) -> None:
    result, prices = killed_run
    assert result.killed  # the scenario must exercise the kill switch
    payload = _json_safe(node_payload(result, prices=prices))
    validate_payload(payload)
    assert payload["kind"] == "runtime"
    summary = result.summary()
    states = dict(
        zip(payload["order_states"]["states"], payload["order_states"]["counts"], strict=True)
    )
    assert {k: v for k, v in states.items() if v} == summary["order_states"]
    assert len(payload["orders"]["id"]) == summary["orders"]
    assert len(payload["fills"]["t"]) == summary["fills"]
    assert payload["equity"]["value"][-1] == pytest.approx(float(result.equity_curve[-1][1]))
    assert len(payload["equity"]["t"]) == len(result.equity_curve)
    # positions rebuilt from fills end where the accounting says they end
    final = {name: 0.0 for name in payload["instruments"]}
    for s in payload["positions"]["series"]:
        final[payload["instruments"][s["instrument"]]] = s["quantity"][-1]
    expected = {name: float(summary["positions"].get(name, 0)) for name in payload["instruments"]}
    assert final == pytest.approx(expected)
    assert payload["prices"]["source"] == "supplied"
    assert payload["latency"] is None  # zero-latency simulation: nothing to histogram


def test_runtime_events_mark_the_kill_switch_and_every_rejection_once(killed_run: Any) -> None:
    result, _ = killed_run
    payload = node_payload(result)
    kinds = [e["kind"] for e in payload["events"]]
    assert kinds.count("kill") == 1
    rejected = [
        i
        for i, s in zip(payload["orders"]["id"], payload["orders"]["state"], strict=True)
        if s == "rejected"
    ]
    assert kinds.count("reject") == len(rejected) > 0
    ids = {
        re.search(r"VQ-\d+", e["message"]).group(0)
        for e in payload["events"]
        if e["kind"] == "reject"
    }  # type: ignore[union-attr]
    assert ids == set(rejected)
    kill = next(e for e in payload["events"] if e["kind"] == "kill")
    assert kill["message"].startswith("KILL SWITCH") and kill["level"] == "error"
    assert payload["run"]["killed"] is True
    assert any("Kill switch armed" in w for w in payload["warnings"])
    # without supplied prices the price panel falls back to the fills, and says so
    assert payload["prices"]["source"] == "fills"


def test_runtime_latency_appears_only_when_orders_are_acknowledged_late() -> None:
    result = TradingNode(_node_config(limit="1000000", latency_ns=45_000_000_000)).run()
    payload = _json_safe(node_payload(result))
    validate_payload(payload)
    lat = payload["latency"]
    assert lat is not None and set(lat["ack_ms"]) == {45_000.0}
    assert len(lat["fill_ms"]) == len(payload["fills"]["t"])
    assert payload["run"]["killed"] is False
    assert not any(e["kind"] == "kill" for e in payload["events"])


def test_runtime_schema_rejects_inconsistent_payloads(killed_run: Any) -> None:
    result, _ = killed_run
    base = _json_safe(node_payload(result))
    _bad(base, ["orders", "instrument", 0], 99, "indices")
    _bad(base, ["fills", "side", 0], "hold", "buy or sell")
    _bad(base, ["order_events", "state", 0], "teleported", "order_states.states")
    _bad(base, ["events", 0, "kind"], "boom", "kill, reject or log")
    _bad(base, ["prices", "source"], "guess", "supplied or fills")
    _bad(base, ["equity", "value"], [1.0], "equal length")


# ----------------------------------------------------------------------------- markets


def test_hose_calendar_is_the_official_2026_list() -> None:
    from vietquant.markets.vn_calendar import OFFICIAL_HOLIDAYS

    payload = _json_safe(market_payload("vn.hose", 2026))
    validate_payload(payload)
    cal = payload["calendar"]
    closed = {e["date"]: e["label"] for e in cal["exceptions"] if e["kind"] == "holiday"}
    assert set(closed) == {d.isoformat() for d in OFFICIAL_HOLIDAYS[2026]}
    assert closed["2026-11-24"] == "Vietnam Culture Day"
    assert cal["weekmask"] == [0, 1, 2, 3, 4] and cal["source"] == "official"
    assert all(date.fromisoformat(d).weekday() < 5 for d in closed)
    trading = {m["key"]: m["value"] for m in payload["metrics"]}["trading_days"]
    assert trading == len(
        get_market("vn.hose").calendar.trading_days(date(2026, 1, 1), date(2026, 12, 31))
    )
    phases = [(s["phase"], s["start"], s["end"]) for s in payload["sessions"]["regular"]]
    assert phases == [
        ("opening_auction", 540.0, 555.0), ("continuous", 555.0, 690.0), ("break", 690.0, 780.0),
        ("continuous", 780.0, 870.0), ("closing_auction", 870.0, 885.0),
    ]  # fmt: skip


def test_us_equity_calendar_has_early_closes_and_a_special_schedule() -> None:
    payload = _json_safe(market_payload("us.equity", 2026))
    validate_payload(payload)
    exceptions = {e["date"]: e for e in payload["calendar"]["exceptions"]}
    assert exceptions["2026-11-26"] == {
        "date": "2026-11-26",
        "kind": "holiday",
        "label": "Thanksgiving Day",
    }
    assert exceptions["2026-11-27"]["kind"] == "early"
    assert exceptions["2026-12-24"]["kind"] == "early"
    (special,) = payload["sessions"]["special"]
    assert special["label"] == "early close" and "2026-11-27" in special["dates"]
    regular_end = max(s["end"] for s in payload["sessions"]["regular"])
    assert max(s["end"] for s in special["sessions"]) < regular_end


def test_price_band_and_ladder_follow_the_venue_rules() -> None:
    rules = get_market("vn.hose")
    payload = _json_safe(market_payload("vn.hose", 2026, reference="48000"))
    prices = payload["prices"]
    floor, ceiling = rules.limits(Decimal("48000")) or (None, None)
    band = prices["band"]
    assert Decimal(band["floor"]) == floor and Decimal(band["ceiling"]) == ceiling
    assert band["pct"] == 0.07
    # walking the grid from the reference reaches the ceiling in exactly that many ticks
    price, up = Decimal(48000), 0
    while price < ceiling:
        price += rules.ticks.tick(price)
        up += 1
    assert (price, up) == (ceiling, band["ticks_to_ceiling"])
    assert band["tick_boundaries"] == ["50000"]  # the 50 -> 100 VND tick step lies inside the band
    rows = prices["ladder"]
    levels = [Decimal(r["price"]) for r in rows]
    assert levels == sorted(levels, reverse=True) and len(rows) == 13
    assert all(rules.ticks.on_grid(p) for p in levels)
    assert sum(r["kind"] == "reference" for r in rows) == 1
    assert [Decimal(s["from"]) for s in prices["steps"]] == [
        Decimal(0),
        Decimal(10000),
        Decimal(50000),
    ]


def test_ladder_steps_down_across_a_tick_boundary() -> None:
    """Above 50,000 the tick is 100 VND, but stepping down from 50,000 uses the 50 VND tick."""
    rows = market_payload("vn.hose", 2026, reference="50000")["prices"]["ladder"]
    prices = [Decimal(r["price"]) for r in rows]
    assert prices[:7] == [Decimal(p) for p in (50600, 50500, 50400, 50300, 50200, 50100, 50000)]
    assert prices[7:] == [Decimal(p) for p in (49950, 49900, 49850, 49800, 49750, 49700)]


def test_venues_without_bands_or_sessions_still_render() -> None:
    crypto = market_payload("crypto.spot", 2026)
    validate_payload(crypto)
    assert crypto["calendar"]["exceptions"] == [] and crypto["sessions"]["regular"] == []
    assert crypto["prices"]["band"] is None
    for market in ("fx.spot", "futures.cme", "vn.vn30f", "vn.hnx", "vn.upcom", "crypto.perp"):
        validate_payload(_json_safe(market_payload(market, 2026)))


def test_globex_payload_counts_trade_dates_and_true_early_closes() -> None:
    """CME books each 17:00 reopening on the next trade date: Sundays are not trading days,
    a holiday that only trades for the next trade date is a closure, and the halt before New
    Year's Day (Globex closes at 16:00 as on any weekday) is not an early close."""
    payload = _json_safe(market_payload("futures.cme", 2026))
    kinds = {e["date"]: e["kind"] for e in payload["calendar"]["exceptions"]}
    holidays = {d for d, k in kinds.items() if k == "holiday"}
    assert holidays == {
        "2026-01-01", "2026-01-19", "2026-02-16", "2026-05-25", "2026-06-19", "2026-07-03",
        "2026-09-07", "2026-11-26", "2026-12-25",
    }  # fmt: skip
    early = {d for d, k in kinds.items() if k == "early"}
    assert early == {"2026-04-03", "2026-11-27", "2026-12-24"}
    assert kinds["2026-12-31"] == "special"
    trading = {m["key"]: m["value"] for m in payload["metrics"]}["trading_days"]
    cal = get_market("futures.cme").calendar
    assert trading == len(cal.trade_dates(date(2026, 1, 1), date(2026, 12, 31))) == 252
    fx = _json_safe(market_payload("fx.spot", 2026))
    assert {m["key"]: m["value"] for m in fx["metrics"]}["trading_days"] == 261


def test_market_payload_rejects_bad_calls_and_schema_breaks() -> None:
    with pytest.raises(ValueError, match="unknown market"):
        market_payload("mars.stock", 2026)
    with pytest.raises(ValueError, match="year"):
        market_payload("vn.hose", 1066)
    with pytest.raises(ValueError, match="positive"):
        market_payload("vn.hose", 2026, reference="0")
    base = _json_safe(market_payload("vn.hose", 2026))
    _bad(base, ["calendar", "exceptions", 0, "date"], "2025-01-01", "fall in 2026")
    _bad(base, ["calendar", "exceptions", 0, "kind"], "party", "kind must be one of")
    _bad(base, ["sessions", "regular", 0, "end"], 10.0, "start < end")
    _bad(base, ["prices", "ladder", 0, "price"], "abc", "decimal")
    _bad(base, ["prices", "steps"], [], "must not be empty")


# ------------------------------------------------------------------------------ agents


@pytest.fixture(scope="module")
def agents() -> dict[str, Any]:
    result = simulate_agents(240, seed=3, snapshot_interval_ms=500, depth=6)
    return agents_payload(result, horizon_s=1.0, max_lag=12)


def test_agents_payload_adds_stylised_facts_to_the_orderbook_kind(agents: dict[str, Any]) -> None:
    payload = _json_safe(agents)
    validate_payload(payload)
    assert payload["kind"] == "orderbook"
    st = payload["stylised"]
    frames_per_horizon = payload["frames"][::2]  # 1 s horizon over 500 ms snapshots
    assert len(st["returns"]) == st["n_returns"] == len(frames_per_horizon) - 1
    assert len(st["acf_returns"]) == len(st["acf_abs"]) == 12
    assert st["white_noise_band"] == pytest.approx(1.96 / math.sqrt(st["n_returns"]))
    # the reported kurtosis is that of the returns the page will plot
    mean = sum(st["returns"]) / len(st["returns"])
    m2 = sum((r - mean) ** 2 for r in st["returns"]) / len(st["returns"])
    m4 = sum((r - mean) ** 4 for r in st["returns"]) / len(st["returns"])
    assert m4 / m2**2 == pytest.approx(st["kurtosis"], rel=1e-9)
    keys = [m["key"] for m in payload["metrics"]]
    assert keys[-3:] == ["kurtosis", "hill_alpha", "acf_abs_1"]


def test_agents_payload_is_deterministic() -> None:
    a = agents_payload(simulate_agents(120, seed=9, snapshot_interval_ms=500, depth=4))
    b = agents_payload(simulate_agents(120, seed=9, snapshot_interval_ms=500, depth=4))
    assert _stable(a) == _stable(b)


def test_stylised_schema_rejects_inconsistent_sections(agents: dict[str, Any]) -> None:
    base = _json_safe(agents)
    _bad(base, ["stylised", "acf_abs"], [0.1], "equal length")
    _bad(base, ["stylised", "white_noise_band"], 0, "white_noise_band")
    _bad(base, ["stylised", "returns"], [0.1], "at least two returns")
    _bad(base, ["stylised", "kurtosis"], "fat", "kurtosis")
    trimmed = copy.deepcopy(base)
    del trimmed["stylised"]
    validate_payload(trimmed)  # the section is optional


# ----------------------------------------------------------------------------- pages


def test_every_new_kind_renders_a_self_contained_page(
    returns: Any, killed_run: Any, agents: dict[str, Any]
) -> None:
    data, factors = returns
    result, prices = killed_run
    payloads = {
        "portfolio": portfolio_payload(data, factors=factors, frontier_points=5),
        "runtime": node_payload(result, prices=prices),
        "markets": market_payload("us.equity", 2026),
        "orderbook": agents,
    }
    for kind, payload in payloads.items():
        page = render_dashboard(payload)
        assert f'"kind":"{kind}"' in page
        assert (
            page.count("<script") == 2
            and "http://" not in page.split("</style>")[1].split('id="vq-data"')[0]
        )
        assert "buildPortfolio" in page and "buildRuntime" in page and "buildMarkets" in page
        embedded = re.search(r'id="vq-data">(.*?)</script>', page, re.S)
        assert embedded and json.loads(embedded.group(1).replace("<\\/", "</"))["kind"] == kind
    notebook = show(payloads["markets"])
    assert (
        "<iframe" in notebook._repr_html_() and 'sandbox="allow-scripts"' in notebook._repr_html_()
    )


def test_markdown_in_titles_cannot_break_out_of_the_page() -> None:
    payload = market_payload("vn.hose", 2026, title="</script><img src=x onerror=boom()>")
    page = render_dashboard(payload)
    assert "</script><img" not in page
    assert "<\\/script><img" in page
