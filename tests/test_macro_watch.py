"""Watch loop: deterministic with a fake clock and sleep, plus the CLI subcommand."""

from __future__ import annotations

import argparse
import threading
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.adapters.base import AdapterError
from vietquant.cli import macro
from vietquant.data.provenance import Citation
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo, register_macro_provider
from vietquant.macro.store import MacroStore
from vietquant.macro.watch import WatchEvent, parse_duration, watch

T0 = datetime(2026, 11, 27, tzinfo=UTC)


class World:
    """Fake monotonic clock, wall clock and sleep sharing one timeline."""

    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    def now(self) -> datetime:
        return T0 + timedelta(seconds=self.t)

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


class Fake:
    """Provider whose value comes from ``script`` (a callable of the call number) and whose
    fetch times are logged; an ``AdapterError`` instance in the script is raised."""

    min_interval_s = 0.0
    info = MacroProviderInfo(
        "watch-fake", "Fake", "synthetic", ("WLD",), False, "free", "t", "d", "synthetic"
    )

    def __init__(self, world: World, script, interval: float = 0.0) -> None:
        self.world = world
        self.script = script
        self.min_interval_s = interval
        self.times: list[float] = []

    def search(self, query, *, limit=50):
        return []

    def fetch(self, code, *, start=None, end=None, vintage=None) -> FetchResult:
        self.times.append(self.world.t)
        value = self.script(len(self.times))
        if isinstance(value, Exception):
            raise value
        cite = Citation("watch-fake", f"/{code}", {}, T0, "0" * 64)
        return FetchResult(
            SeriesMeta("watch-fake", code, code, "D"),
            (MacroPoint("2026-11-27", Decimal(value)),),
            cite,
        )


@pytest.fixture
def world() -> World:
    return World()


@pytest.fixture
def store(tmp_path: Path):
    with MacroStore(tmp_path / "m.sqlite") as s:
        yield s


def run(store, world, provider, ids=("watch-fake:A",), **kwargs):
    events: list[WatchEvent] = []
    summary = watch(
        store,
        list(ids),
        clock=world.clock,
        sleep=world.sleep,
        now=world.now,
        on_event=events.append,
        make_provider=lambda name: provider,
        jitter=0,
        **kwargs,
    )
    return summary, events


def test_throttle_respects_provider_min_interval(store, world) -> None:
    provider = Fake(world, lambda n: 1, interval=300)
    run(store, world, provider, every=10, iterations=3)
    assert provider.times == [0.0, 300.0, 600.0]


def test_every_above_provider_floor_wins(store, world) -> None:
    provider = Fake(world, lambda n: 1, interval=60)
    run(store, world, provider, every=120, iterations=3)
    assert provider.times == [0.0, 120.0, 240.0]


def test_default_interval_when_nothing_is_stated(store, world) -> None:
    provider = Fake(world, lambda n: 1)
    run(store, world, provider, iterations=2)
    assert provider.times == [0.0, 300.0]


def test_jitter_is_seeded_and_never_shortens_the_interval(store, world) -> None:
    def go(seed):
        w = World()
        p = Fake(w, lambda n: 1, interval=100)
        watch(
            store, ["watch-fake:J"], iterations=4, every=100, seed=seed, jitter=0.5,
            clock=w.clock, sleep=w.sleep, now=w.now, make_provider=lambda name: p,
        )  # fmt: skip
        return w.sleeps

    a, b = go(7), go(7)
    assert a == b and a != go(8)
    assert all(100 <= s <= 150 for s in a)


def test_backoff_doubles_caps_and_resets(store, world) -> None:
    err = AdapterError("down")
    script = lambda n: err if n <= 4 else 1  # noqa: E731
    provider = Fake(world, script, interval=10)
    summary, events = run(store, world, provider, iterations=6, max_backoff=50)
    # failures 1..4 wait 20, 40, 50 (cap), 50; success resets to the 10 s interval
    assert provider.times == [0.0, 20.0, 60.0, 110.0, 160.0, 170.0]
    assert [e.kind for e in events] == ["error"] * 4 + ["fetch"] * 2
    assert [e.failures for e in events[:4]] == [1, 2, 3, 4]
    assert [e.next_in for e in events[:4]] == [20.0, 40.0, 50.0, 50.0]
    stats = summary.stats["watch-fake:A"]
    assert (stats.errors, stats.fetches, stats.last_error) == (4, 2, "down")


def test_stop_event_ends_the_loop(store, world) -> None:
    stop = threading.Event()
    provider = Fake(world, lambda n: 1, interval=60)

    def on_event(event: WatchEvent) -> None:
        if len(provider.times) == 2:
            stop.set()

    summary = watch(
        store, ["watch-fake:A"], stop=stop, clock=world.clock, sleep=world.sleep,
        now=world.now, on_event=on_event, make_provider=lambda name: provider, jitter=0,
    )  # fmt: skip
    assert summary.ended == "stopped" and provider.times == [0.0, 60.0]


def test_stop_set_before_start_fetches_nothing(store, world) -> None:
    stop = threading.Event()
    stop.set()
    provider = Fake(world, lambda n: 1)
    summary, _ = run(store, world, provider, stop=stop)
    assert summary.ended == "stopped" and provider.times == []


def test_keyboard_interrupt_stops_gracefully(store, world) -> None:
    provider = Fake(world, lambda n: 1, interval=60)

    def interrupt(seconds: float) -> None:
        raise KeyboardInterrupt

    summary = watch(
        store, ["watch-fake:A"], clock=world.clock, sleep=interrupt, now=world.now,
        make_provider=lambda name: provider,
    )  # fmt: skip
    assert summary.ended == "interrupted" and summary.fetches == 1


def test_changed_value_is_captured_as_a_revision(store, world) -> None:
    values = {1: 100, 2: 100, 3: 105}
    provider = Fake(world, lambda n: values[n], interval=60)
    summary, events = run(store, world, provider, iterations=3)
    first, same, changed = (e.report for e in events)
    assert (first.new_periods, first.revisions) == (1, 0)
    assert (same.unchanged, same.revisions) == (1, 0)
    assert (changed.revisions, changed.by_pit["captured"]) == (1, 1)
    stats = summary.stats["watch-fake:A"]
    assert (stats.new_periods, stats.revisions, stats.captured, stats.unchanged) == (1, 1, 2, 1)
    rows = store.revisions("watch-fake:A", "2026-11-27")
    assert [r.value for r in rows] == [Decimal(100), Decimal(105)]
    assert rows[1].available_at == T0 + timedelta(seconds=120)


def test_once_mode_fetches_each_series_once_without_sleeping(store, world) -> None:
    provider = Fake(world, lambda n: 1, interval=300)
    summary, events = run(store, world, provider, ids=("watch-fake:A", "watch-fake:B"), once=True)
    assert provider.times == [0.0, 0.0] and world.sleeps == []
    assert [e.next_in for e in events] == [None, None] and summary.ended == "done"


def test_once_mode_reports_an_error_without_retry(store, world) -> None:
    provider = Fake(world, lambda n: AdapterError("nope"), interval=300)
    summary, events = run(store, world, provider, once=True)
    assert provider.times == [0.0] and world.sleeps == []
    assert summary.errors == 1 and events[0].next_in is None


def test_bad_ids_fail_before_any_fetch(store, world) -> None:
    with pytest.raises(ValueError):
        watch(store, ["no-colon"], make_provider=lambda n: Fake(world, lambda k: 1))
    with pytest.raises(ValueError):
        watch(store, [])


@pytest.mark.parametrize(
    ("text", "seconds"), [("30s", 30), ("5m", 300), ("1h", 3600), ("1.5m", 90)]
)
def test_parse_duration(text: str, seconds: float) -> None:
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "5", "m", "0s", "5d", "-1m"])
def test_parse_duration_rejects(text: str) -> None:
    with pytest.raises(ValueError):
        parse_duration(text)


# -- CLI ------------------------------------------------------------------------------------


class CliFake(Fake):
    info = MacroProviderInfo(
        "watch-cli", "Fake", "synthetic", ("WLD",), False, "free", "t", "d", "synthetic"
    )

    def __init__(self) -> None:
        super().__init__(World(), lambda n: 7)


register_macro_provider("watch-cli", CliFake)


def cli(*argv: str) -> int:
    parser = argparse.ArgumentParser(prog="vietquant")
    macro.add_macro_parser(parser.add_subparsers(dest="command", required=True))
    return macro.run_macro(parser.parse_args(["macro", *argv]))


def test_cli_once_prints_a_line_and_summary(tmp_path: Path, capsys) -> None:
    db = tmp_path / "m.sqlite"
    assert cli("watch", "watch-cli:X", "--once", "--store", str(db)) == 0
    out = capsys.readouterr().out
    assert "watch-cli:X: 1 points, 1 new periods, 0 revisions" in out
    assert "watch done: 1 fetches, 0 errors" in out
    with MacroStore(db) as store:
        assert store.list_series()


def test_cli_iterations_and_basket(tmp_path: Path, capsys) -> None:
    basket = tmp_path / "b.json"
    basket.write_text('["watch-cli:Y"]')
    assert cli("watch", "--basket", str(basket), "--iterations", "2", "--every", "0.01s",
               "--store", str(tmp_path / "m.sqlite")) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert out.count("watch-cli:Y: 1 points") == 2
    assert "watch done: 2 fetches, 0 errors" in out
    assert "1 new periods" in out and "0 revisions" in out


def test_cli_usage_errors(tmp_path: Path, capsys) -> None:
    assert cli("watch", "--store", str(tmp_path / "m.sqlite")) == 2
    db = str(tmp_path / "m.sqlite")
    assert cli("watch", "watch-cli:X", "--every", "soon", "--store", db) == 2
