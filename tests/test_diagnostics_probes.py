"""``vietquant.diagnostics``: bucket quantiles, threads, the cost when off, errors, layers.

``tests/test_diagnostics.py`` covers the backtest diagnostics of ``vietquant.research``; this
file covers the probe module and the probes placed in the lab, the engine and the samplers.
"""

from __future__ import annotations

import json
import random
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from vietquant import diagnostics as diag
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import Strategy
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.lab import run_backtest_config
from vietquant.research.search import RandomSampler, Space

COMPONENT = "vietquant.stats.arima"  # a real module, so it has a layer
BACKTEST: dict[str, Any] = {
    "data": {"synthetic": {"symbols": ["AAA"], "periods": 40, "seed": 1}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 10}},
}


@pytest.fixture(autouse=True)
def clean_state():
    """Every test starts with nothing collected and collection off, and leaves it so."""
    was_on = diag.enabled()
    diag.disable()
    diag.reset()
    yield
    diag.disable()
    diag.reset()
    if was_on:
        diag.enable()


def timing(component: str = COMPONENT, operation: str = "op") -> dict[str, Any]:
    rows = [
        r
        for r in diag.snapshot()["timings"]
        if r["component"] == component and r["operation"] == operation
    ]
    assert len(rows) == 1, rows
    return rows[0]


# ----------------------------------------------------------------------------- quantiles


def test_a_single_duration_is_reported_exactly() -> None:
    diag.enable()
    diag.observe(COMPONENT, "op", 1000)
    row = timing()
    assert (row["calls"], row["total_ns"], row["mean_ns"], row["max_ns"]) == (1, 1000, 1000, 1000)
    # the bucket edge is capped at the observed maximum, so one sample has no error at all
    assert row["p50_ns"] == row["p99_ns"] == 1000


def test_quantiles_are_bucket_upper_edges() -> None:
    diag.enable()
    # 100 ns lies in [64, 127]; 1000 ns in [512, 1023]; 100_000 ns in [65536, 131071]
    for ns, n in ((100, 90), (1000, 9), (100_000, 1)):
        for _ in range(n):
            diag.observe(COMPONENT, "op", ns)
    row = timing()
    assert row["calls"] == 100
    assert row["total_ns"] == 90 * 100 + 9 * 1000 + 100_000
    assert row["p50_ns"] == 127  # the 50th sample is a 100 ns one
    assert row["p99_ns"] == 1023  # the 99th sample is the largest of the 1000 ns ones
    assert row["max_ns"] == 100_000
    # exact to the bucket: the reported edge is at least the true value and below twice it
    assert 100 <= row["p50_ns"] < 200
    assert 1000 <= row["p99_ns"] < 2000


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_quantile_error_is_below_a_factor_of_two(seed: int) -> None:
    rng = random.Random(seed)
    values = sorted(int(10 ** rng.uniform(1, 8)) for _ in range(2000))
    diag.enable()
    for v in values:
        diag.observe(COMPONENT, "op", v)
    row = timing()
    for q, got in ((0.5, row["p50_ns"]), (0.99, row["p99_ns"])):
        exact = values[int(q * len(values)) - 1]
        assert exact <= got < 2 * exact + 1, (q, exact, got)


def test_a_duration_of_zero_and_a_negative_one_are_counted() -> None:
    diag.enable()
    diag.observe(COMPONENT, "op", 0)
    diag.observe(COMPONENT, "op", -5)  # a clock step backwards must not corrupt the buckets
    row = timing()
    assert (row["calls"], row["total_ns"], row["p99_ns"]) == (2, 0, 0)


# ----------------------------------------------------------------------------- threads


def test_concurrent_probes_counters_and_gauges_lose_nothing() -> None:
    diag.enable()
    probe = diag.probe(COMPONENT, "op")
    threads, per_thread = 8, 4000
    barrier = threading.Barrier(threads)

    def work(index: int) -> None:
        barrier.wait()
        for i in range(per_thread):
            with probe:
                diag.count(COMPONENT, "messages")
            diag.gauge(COMPONENT, "lag", index * per_thread + i)
            diag.observe(COMPONENT, "waited", 10)
            diag.record_error(COMPONENT, "decode", ValueError("bad frame"))

    pool = [threading.Thread(target=work, args=(i,)) for i in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join()
    total = threads * per_thread
    data = diag.snapshot()
    assert timing()["calls"] == total
    assert timing(operation="waited")["calls"] == total
    assert timing(operation="waited")["total_ns"] == 10 * total
    assert [c["value"] for c in data["counters"]] == [total]
    (gauge,) = data["gauges"]
    assert (gauge["samples"], gauge["min"], gauge["max"]) == (total, 0, total - 1)
    (error,) = data["errors"]
    assert (error["type"], error["count"]) == ("ValueError", total)


class FakeClock:
    """A time source that moves only when the test says so (installed as the probes' clock)."""

    def __init__(self) -> None:
        self.ns = 1_000

    def __call__(self) -> int:
        return self.ns

    def advance_ms(self, ms: int) -> None:
        self.ns += ms * 1_000_000


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock()
    monkeypatch.setattr(diag, "_now", fake)
    return fake


def test_a_probe_is_reentrant_and_per_thread(clock: FakeClock) -> None:
    diag.enable()
    probe = diag.probe(COMPONENT, "op")
    seen: list[int] = []

    def inner() -> None:
        with probe:
            seen.append(1)

    with probe:  # outer block of this thread
        thread = threading.Thread(target=inner)
        thread.start()
        thread.join()
        with probe:  # nested in the same thread
            clock.advance_ms(2)
    row = timing()
    assert row["calls"] == 3 and seen == [1]
    # the thread's block took 0, the nested one 2 ms, and the outer one contains the 2 ms
    assert row["max_ns"] == 2_000_000 and row["total_ns"] == 4_000_000


def test_nested_probes_of_different_components_are_not_counted_twice_per_layer(
    clock: FakeClock,
) -> None:
    diag.enable()
    engine = diag.probe("vietquant.backtest.engine", "run")
    lab = diag.probe("vietquant.lab", "payload")
    leaf = diag.probe("vietquant.stats.arima", "fit")
    with engine:
        clock.advance_ms(2)
        with lab:
            clock.advance_ms(1)
            with leaf:
                clock.advance_ms(4)
    rows = {r["component"]: r for r in diag.snapshot()["timings"]}
    e, m, f = (rows[c] for c in ("vietquant.backtest.engine", "vietquant.lab", COMPONENT))
    assert (e["total_ns"], m["total_ns"], f["total_ns"]) == (7_000_000, 5_000_000, 4_000_000)
    assert (e["self_ns"], m["self_ns"], f["self_ns"]) == (2_000_000, 1_000_000, 4_000_000)
    assert f["self_ns"] == f["total_ns"]
    assert m["self_ns"] == m["total_ns"] - f["total_ns"]
    assert e["self_ns"] == e["total_ns"] - m["total_ns"]
    assert e["self_ns"] + m["self_ns"] + f["self_ns"] == e["total_ns"]  # each ns counted once
    table = diag.report().split("components", 1)[0].splitlines()[2:]
    shares = [line.split()[-1] for line in table if line.strip()]
    assert sum(float(share.rstrip("%")) for share in shares) == pytest.approx(100, abs=0.5)


def test_switching_collection_off_inside_a_block_does_not_corrupt_the_open_blocks() -> None:
    outer = diag.probe(COMPONENT, "outer")
    inner = diag.probe(COMPONENT, "inner")
    diag.enable()
    with inner:  # the probe has been on once, so its exit looks at the open blocks
        pass
    diag.reset()
    with outer:
        diag.disable()
        with inner:  # off: not timed, and it must not close the outer block
            pass
        diag.enable()
    assert timing(operation="outer")["calls"] == 1
    assert [r["operation"] for r in diag.snapshot()["timings"]] == ["outer"]
    with outer:
        pass
    assert timing(operation="outer")["calls"] == 2


# ----------------------------------------------------------------------------- off


def test_nothing_is_collected_while_off() -> None:
    probe = diag.probe(COMPONENT, "op")
    with probe:
        diag.count(COMPONENT, "n")
        diag.gauge(COMPONENT, "g", 1)
        diag.observe(COMPONENT, "o", 5)
        diag.record_error(COMPONENT, "e", RuntimeError("x"))
    probe.observe(7)
    assert diag.snapshot() | {"pid": 0} == {
        "schema": diag.SCHEMA,
        "pid": 0,
        "timings": [],
        "counters": [],
        "gauges": [],
        "errors": [],
    }


def test_a_block_entered_while_off_is_not_recorded_when_collection_starts_inside_it() -> None:
    probe = diag.probe(COMPONENT, "op")
    with probe:
        diag.enable()
    assert diag.snapshot()["timings"] == []
    with probe:  # entered and left while on: recorded
        pass
    assert timing()["calls"] == 1


def test_a_disabled_probe_costs_about_an_empty_with_block() -> None:
    """Stated bound: a probe that is off costs at most twice an empty ``with`` block (measured
    here at about 1.0x; the minimum over several runs removes scheduler noise)."""

    class Empty:
        def __enter__(self) -> Empty:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    def best(manager: Any, loops: int = 100_000, rounds: int = 9) -> float:
        fastest = float("inf")
        for _ in range(rounds):
            start = time.perf_counter_ns()
            for _ in range(loops):
                with manager:
                    pass
            fastest = min(fastest, (time.perf_counter_ns() - start) / loops)
        return fastest

    empty = best(Empty())
    off = best(diag.probe(COMPONENT, "op"))
    assert off <= 2.0 * empty, f"disabled probe {off:.0f} ns vs empty with-block {empty:.0f} ns"
    assert diag.snapshot()["timings"] == []


# ----------------------------------------------------------------------------- errors


def test_an_exception_in_a_block_is_timed_counted_and_raised_again() -> None:
    diag.enable()
    probe = diag.probe(COMPONENT, "decode")
    with pytest.raises(KeyError, match="bad"):
        with probe:
            raise KeyError("bad")
    with probe:
        pass
    row = timing(operation="decode")
    assert (row["calls"], row["errors"]) == (2, 1)
    (error,) = diag.snapshot()["errors"]
    assert (error["operation"], error["type"], error["count"]) == ("decode", "KeyError", 1)
    assert "bad" in error["last"]


def test_handled_errors_are_counted_by_type_and_keep_the_last_message() -> None:
    diag.enable()
    diag.record_error(COMPONENT, "send", ConnectionError("first"))
    diag.record_error(COMPONENT, "send", ConnectionError("second " + "x" * 500))
    diag.record_error(COMPONENT, "send", "a plain message")
    rows = {e["type"]: e for e in diag.snapshot()["errors"]}
    assert rows["ConnectionError"]["count"] == 2
    assert rows["ConnectionError"]["last"].startswith("second ")
    assert len(rows["ConnectionError"]["last"]) <= 300
    assert rows["error"]["count"] == 1


def test_interrupts_and_generator_exit_are_not_errors() -> None:
    diag.enable()
    probe = diag.probe(COMPONENT, "op")
    for kind in (KeyboardInterrupt, GeneratorExit):
        with pytest.raises(kind):
            with probe:
                raise kind()
    assert timing()["errors"] == 0
    assert diag.snapshot()["errors"] == []


# ----------------------------------------------------------------------------- layers


@pytest.mark.parametrize(
    ("component", "layer"),
    [
        ("vietquant.stats.arima", "foundation"),
        ("vietquant.diagnostics", "foundation"),
        ("vietquant", "foundation"),
        ("vietquant.research.search", "models"),
        ("vietquant.backtest.engine", "engines"),
        ("vietquant.lab", "runs"),
        ("vietquant.cli.main", "agents"),
        ("vietquant.ml.strategy", "engines"),  # a bridge module sits in a higher layer
        ("my_plugin.fast_feed", "external"),
        ("vietquantum.thing", "external"),  # a name that only starts like the package
        ("vietquant.not_a_package", "external"),  # in no layer of the stack
    ],
)
def test_each_component_is_attributed_to_its_layer(component: str, layer: str) -> None:
    diag.enable()
    diag.observe(component, "op", 5)
    diag.count(component, "n")
    diag.gauge(component, "g", 1.0)
    diag.record_error(component, "op", "x")
    data = diag.snapshot()
    assert {r["layer"] for k in ("timings", "counters", "gauges", "errors") for r in data[k]} == {
        layer
    }


def test_the_report_rolls_up_by_layer_and_select_filters_one() -> None:
    diag.enable()
    diag.observe("vietquant.backtest.engine", "run", 3_000_000)
    diag.observe("vietquant.stats.arima", "fit", 1_000_000)
    diag.observe("my_plugin.feed", "poll", 500_000)
    diag.record_error("my_plugin.feed", "poll", OSError("down"))
    text = diag.report()
    for needle in ("engines", "foundation", "external", "my_plugin.feed"):
        assert needle in text
    layers_block = text.split("components", 1)[0]
    assert layers_block.index("engines") < layers_block.index("foundation")  # by total time
    only = diag.select(layer="external")
    assert [r["component"] for r in only["timings"]] == ["my_plugin.feed"]
    assert [e["type"] for e in only["errors"]] == ["OSError"]
    assert len(diag.select(top=1)["timings"]) == 1


# ----------------------------------------------------------------------------- files, compare


def test_dump_and_load_round_trip_and_reject_other_files(tmp_path: Path) -> None:
    diag.enable()
    diag.observe(COMPONENT, "op", 42)
    path = diag.dump(tmp_path / "d.json")
    assert diag.load(path)["timings"][0]["total_ns"] == 42
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"schema": "something/1"}), "utf-8")
    with pytest.raises(ValueError, match="not a vietquant.diagnostics/1"):
        diag.load(other)


def make_run(ns: int, calls: int, errors: int = 0) -> dict[str, Any]:
    diag.reset()
    for _ in range(calls):
        diag.observe("vietquant.backtest.engine", "run", ns)
    for _ in range(errors):
        diag.record_error("vietquant.backtest.engine", "run", "boom")
    diag.count("vietquant.backtest.engine", "bars", calls)
    return diag.snapshot()


def test_compare_ranks_what_got_slower() -> None:
    diag.enable()
    before = make_run(1_000, 10)
    after = make_run(4_000, 10, errors=2)
    diag.reset()
    diag.observe("vietquant.lab", "payload", 9_000)  # only in run B
    only_b = diag.snapshot()
    after["timings"] += only_b["timings"]
    changes = diag.compare(before, after)
    second, first = changes["components"]  # the engine grew by 30 us, the new stage by 9 us
    assert (first["component"], first["status"]) == ("vietquant.lab", "new")
    assert first["total_delta"] == 9_000 and first["mean_ratio"] is None
    assert (second["status"], second["total_a"], second["total_b"]) == ("both", 10_000, 40_000)
    assert second["total_delta"] == 30_000 and second["mean_ratio"] == 4.0
    assert (second["errors_a"], second["errors_b"], second["errors_delta"]) == (0, 2, 2)
    assert second["p99_a"] == 1_000 and second["p99_b"] == 4_000
    assert [(c["metric"], c["delta"]) for c in changes["counters"]] == [("bars", 0)]
    text = diag.compare_report(changes)
    assert "x4.00" in text and "0->2" in text
    gone = diag.compare(after, before)["components"]
    assert {r["status"] for r in gone} == {"gone", "both"}


# ----------------------------------------------------------------------------- placed probes


def test_the_lab_and_the_engine_report_their_stages_without_changing_results() -> None:
    baseline = run_backtest_config(BACKTEST).summary
    assert diag.snapshot()["timings"] == []  # off by default: nothing was collected
    diag.enable()
    measured = run_backtest_config(BACKTEST).summary
    assert measured == baseline
    seen = {(r["component"], r["operation"]): r for r in diag.snapshot()["timings"]}
    for key in (
        ("vietquant.lab", "load_data"),
        ("vietquant.lab", "summarize"),
        ("vietquant.lab", "payload"),
        ("vietquant.backtest.engine", "run"),
        ("vietquant.backtest.engine", "strategy.on_bar"),
    ):
        assert seen[key]["calls"] >= 1, key
    assert seen["vietquant.backtest.engine", "strategy.on_bar"]["calls"] == 40
    assert seen["vietquant.lab", "load_data"]["layer"] == "runs"
    assert seen["vietquant.backtest.engine", "run"]["layer"] == "engines"
    counters = {(c["component"], c["metric"]): c["value"] for c in diag.snapshot()["counters"]}
    assert counters["vietquant.backtest.engine", "bars"] == 40


def test_an_exception_in_the_strategy_is_an_error_of_the_engine() -> None:
    class Boom(Strategy):
        name = "boom"

        def on_bar(self, ctx: Any) -> None:
            raise RuntimeError("strategy blew up")

    instruments, bars = synthetic_universe(
        ["AAA"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=5, seed=1
    )
    diag.enable()
    with pytest.raises(RuntimeError, match="blew up"):
        run_backtest(MarketData({"AAA": bars}), instruments, Boom(), BacktestConfig())
    engine = "vietquant.backtest.engine"
    assert timing(engine, "run")["errors"] == 1
    assert timing(engine, "strategy.on_bar")["errors"] == 1
    errors = {(e["operation"], e["type"]) for e in diag.snapshot()["errors"]}
    assert errors == {("run", "RuntimeError"), ("strategy.on_bar", "RuntimeError")}


def test_samplers_time_ask_and_tell() -> None:
    diag.enable()
    sampler = RandomSampler()
    sampler.setup(Space.from_spec({"x": {"type": "float", "low": 0.0, "high": 1.0}}), 5, 1)
    assert len(sampler.ask(3)) == 3
    sampler.tell([])
    calls = {r["operation"]: r["calls"] for r in diag.snapshot()["timings"]}
    assert calls["RandomSampler.ask"] == 1
    assert RandomSampler.ask.__name__ == "ask"  # the wrapper keeps the method's identity
