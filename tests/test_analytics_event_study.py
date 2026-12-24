from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.core.domain import to_ns
from vietquant.research.event_study import event_study
from vietquant.tables import Table

START = datetime(2020, 1, 1, tzinfo=UTC)
N_BARS = 450


def stamp(i: int) -> datetime:
    return START + timedelta(days=i)


def world(n_symbols: int, jump_of, seed: int, beta: float = 1.0, events_per: int = 4):
    """Prices ``{symbol: (ts_ns, closes)}``, benchmark, and events with a planted day-0 jump."""
    rng = random.Random(seed)
    stamps = [to_ns(stamp(i)) for i in range(N_BARS)]
    bench_ret = [0.0] + [rng.gauss(0.0004, 0.008) for _ in range(N_BARS - 1)]
    bench = [100.0]
    for r in bench_ret[1:]:
        bench.append(bench[-1] * (1 + r))
    prices, ev_symbol, ev_ts, ev_value = {}, [], [], []
    for s in range(n_symbols):
        idxs = [140 + 70 * k + 3 * s for k in range(events_per)]
        jumps = {}
        for i in idxs:
            value = rng.random()
            jumps[i] = jump_of(value)
            ev_symbol.append(f"S{s:02d}")
            ev_ts.append(stamp(i))
            ev_value.append(value)
        close = [50.0]
        for t in range(1, N_BARS):
            ret = beta * bench_ret[t] + rng.gauss(0.0, 0.01) + jumps.get(t, 0.0)
            close.append(close[-1] * (1 + ret))
        prices[f"S{s:02d}"] = (stamps, close)
    events = Table({"symbol": ev_symbol, "ts": ev_ts, "value": ev_value})
    return prices, (stamps, bench), events


def row(result, group="all", offset=0):
    return next(r for r in result.table.rows() if r["group"] == group and r["offset"] == offset)


@pytest.mark.parametrize("model", ["market_adjusted", "market_model", "mean_adjusted"])
def test_planted_two_percent_car(model: str) -> None:
    prices, bench, events = world(25, lambda v: 0.02, seed=1, beta=1.0)
    result = event_study(
        events, prices, benchmark=bench, model=model, window=(-5, 20), seed=3, n_boot=300
    )
    assert result.skipped == ()
    assert len(result.events) == 100
    for offset in (0, 5, 20):
        r = row(result, offset=offset)
        assert r["n"] == 100
        assert abs(r["car"] - 0.02) < 3.5 * r["se"]
        assert r["ci_low"] < 0.02 < r["ci_high"]
    # the jump is a day-0 event: avg AR at 0 is ~2%, and the pre-event CAR is statistically 0
    assert row(result, offset=0)["avg_ar"] == pytest.approx(0.02, abs=0.004)
    assert row(result, offset=0)["ar_t_stat"] > 8
    pre = row(result, offset=-1)
    assert pre["ci_low"] < 0.0 < pre["ci_high"]
    assert row(result, offset=0)["p_value"] < 1e-6
    assert [r["offset"] for r in result.table.rows()] == list(range(-5, 21))


def test_market_model_removes_a_high_beta_that_market_adjusted_misses() -> None:
    prices, bench, events = world(25, lambda v: 0.0, seed=2, beta=2.0)
    naive = event_study(events, prices, benchmark=bench, model="market_adjusted", n_boot=10)
    fitted = event_study(events, prices, benchmark=bench, model="market_model", n_boot=10)
    # with beta 2 the market-adjusted AR keeps one extra unit of market return
    assert max(abs(r["avg_ar"]) for r in fitted.table.rows()) < max(
        abs(r["avg_ar"]) for r in naive.table.rows()
    )
    assert abs(row(fitted, offset=20)["car"]) < 3.5 * row(fitted, offset=20)["se"]


def test_by_quantile_orders_cars_by_the_planted_size() -> None:
    prices, bench, events = world(30, lambda v: 0.05 * v, seed=4)
    result = event_study(
        events, prices, benchmark=bench, by_quantile="value", quantiles=3, n_boot=50, window=(-2, 5)
    )
    cars = {g: row(result, g, 5)["car"] for g in ("q1", "q2", "q3")}
    assert cars["q1"] < cars["q2"] < cars["q3"]
    # the bucket means of a uniform(0, 1) jump size are 1/6, 1/2 and 5/6 of 5%
    for g, mid in zip(("q1", "q2", "q3"), (1 / 6, 1 / 2, 5 / 6), strict=True):
        r = row(result, g, 5)
        assert abs(r["car"] - 0.05 * mid) < 4 * r["se"] + 0.002
    assert set(result.events["group"]) == {"q1", "q2", "q3"}
    assert row(result, "all", 5)["n"] == 120
    assert sum(row(result, g, 5)["n"] for g in ("q1", "q2", "q3")) == 120


def test_zero_effect_rejects_near_the_nominal_rate() -> None:
    rejections = 0
    runs = 120
    for seed in range(runs):
        prices, bench, events = world(8, lambda v: 0.0, seed=100 + seed, events_per=3)
        result = event_study(events, prices, benchmark=bench, window=(0, 10), n_boot=10)
        rejections += row(result, offset=10)["p_value"] < 0.05
    assert 0.01 <= rejections / runs <= 0.11


def test_equal_abnormal_returns_have_no_t_statistic() -> None:
    """Every event moves by the same 2 %: the spread is rounding noise, not a standard error."""
    stamps = [to_ns(stamp(i)) for i in range(40)]
    bench = [100.0 * 1.001**i for i in range(40)]
    prices = {
        f"S{k}": (
            stamps,
            [(30.0 + 7 * k) * 1.001**i * (1.02 if i >= 20 else 1.0) for i in range(40)],
        )
        for k in range(8)
    }
    events = Table({"symbol": list(prices), "ts": [stamp(20)] * 8})
    result = event_study(events, prices, benchmark=(stamps, bench), model="market_adjusted",
                         window=(-3, 6), n_boot=20)  # fmt: skip
    for r in result.table.rows():
        assert r["t_stat"] is None and r["p_value"] is None and r["ar_t_stat"] is None
    assert row(result, offset=6)["car"] == pytest.approx(0.02 * 1.001, rel=1e-9)


def test_unmeasurable_events_are_skipped_with_a_reason() -> None:
    prices, bench, events = world(2, lambda v: 0.0, seed=5, events_per=2)
    extra = Table(
        {
            "symbol": ["S00", "S00", "NOPE"],
            "ts": [stamp(2), stamp(N_BARS + 5), stamp(200)],
        }
    )
    both = Table(
        {
            "symbol": list(events["symbol"]) + list(extra["symbol"]),
            "ts": list(events["ts"]) + list(extra["ts"]),
        }
    )
    result = event_study(both, prices, benchmark=bench, n_boot=10)
    reasons = {(s, r) for s, _, r in result.skipped}
    assert ("S00", "window outside the price history") in reasons
    assert ("S00", "event after the last bar") in reasons
    assert ("NOPE", "no prices for symbol") in reasons
    assert len(result.events) == 4
    payload = result.to_dict()
    assert payload["skipped"][0][0] == "S00"


def test_no_measurable_event_names_the_reasons_in_the_error() -> None:
    prices, bench, _ = world(1, lambda v: 0.0, seed=8, events_per=1)
    late = [stamp(N_BARS + k) for k in range(6)]
    events = Table({"symbol": ["NOPE", *["S00"] * 6], "ts": [stamp(200), *late]})
    with pytest.raises(ValueError) as info:
        event_study(events, prices, benchmark=bench, n_boot=10)
    text = str(info.value)
    assert "NOPE at 2020-07-19T00:00:00+00:00: no prices for symbol" in text
    assert f"S00 at {late[0].isoformat()}: event after the last bar" in text
    assert text.endswith("; and 2 more")


def test_event_between_bars_uses_the_next_bar_and_integer_ns_work() -> None:
    prices, bench, _ = world(1, lambda v: 0.0, seed=6, events_per=1)
    between = Table({"symbol": ["S00"], "ts": [to_ns(stamp(150)) - 1]})
    exact = Table({"symbol": ["S00"], "ts": [to_ns(stamp(150))]})
    a = event_study(between, prices, benchmark=bench, n_boot=10)
    b = event_study(exact, prices, benchmark=bench, n_boot=10)
    assert [r["car"] for r in a.table.rows()] == [r["car"] for r in b.table.rows()]


def test_validation_errors() -> None:
    prices, bench, events = world(2, lambda v: 0.0, seed=7, events_per=1)
    with pytest.raises(ValueError, match="model"):
        event_study(events, prices, benchmark=bench, model="capm")
    with pytest.raises(ValueError, match="benchmark"):
        event_study(events, prices, model="market_adjusted")
    with pytest.raises(ValueError, match="estimation"):
        event_study(events, prices, benchmark=bench, model="market_model", estimation=(-30, 0))
    with pytest.raises(ValueError, match="window"):
        event_study(events, prices, benchmark=bench, window=(5, 1))
    with pytest.raises(ValueError, match="columns"):
        event_study(Table({"symbol": ["S00"]}), prices, benchmark=bench)
    with pytest.raises(ValueError, match="no event"):
        event_study(
            Table({"symbol": ["S00"], "ts": [stamp(1)]}), prices, benchmark=bench, n_boot=10
        )
    # mean-adjusted needs no benchmark and is deterministic for a fixed seed
    a = event_study(events, prices, model="mean_adjusted", n_boot=20, seed=4)
    b = event_study(events, prices, model="mean_adjusted", n_boot=20, seed=4)
    assert a.table == b.table
