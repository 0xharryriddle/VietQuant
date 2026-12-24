"""Trap Bench: every trap is deterministic, VietQuant is caught-free of it, the oracle is exact."""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from datetime import date
from decimal import Decimal
from importlib.util import find_spec
from pathlib import Path

import pytest

from vietquant.trapbench import oracle, worlds
from vietquant.trapbench.runner import run_all, run_trap
from vietquant.trapbench.traps import TRAP_IDS, TRAPS

D = Decimal
# the traps take 0.1-2 s each; the bound only catches a runaway.  Slow CI runners scale it.
SLOW_SECONDS = 4.0 * float(os.environ.get("VIETQUANT_TEST_TIME_SCALE", "1"))
# every trap runs on the core install; only the search trap sweeps with vietquant.fast (NumPy)
EVERY_TRAP = [
    pytest.param(
        t,
        marks=pytest.mark.skipif(
            find_spec("numpy") is None, reason="the search trap sweeps with vietquant.fast"
        ),
    )
    if t == "search"
    else t
    for t in TRAP_IDS
]


def test_traps_in_spec_order():
    assert TRAP_IDS == (
        "same_bar",
        "search",
        "survivorship",
        "announcement_lag",
        "limit_lock",
        "settlement",
        "rule_change",
        "parity",
        "lockbox",
        "agent_search",
        "stop_gap",
        "intrabar_conflict",
        "t2_stop",
        "lookahead_indicator",
        "margin_call",
    )


@pytest.mark.parametrize("trap_id", EVERY_TRAP)
def test_vietquant_catches_every_trap_and_the_naive_path_does_not(trap_id):
    trap = TRAPS[trap_id]
    started = time.process_time()  # not the clock: other work on the machine is not the trap's
    record = run_trap(trap)
    assert time.process_time() - started < SLOW_SECONDS
    assert record["verdict"] == "caught", record
    assert record["direction"] == "within" and record["profile"] == "guarded"
    assert record["naive_verdict"] == "missed", record
    assert record["mode"] == "measured" and record["remarks"]
    if trap.tolerance is not None:
        # VietQuant tracks the oracle far inside the tolerance; the inflated path is far outside
        assert abs(record["metric"] - record["truth"]) <= trap.tolerance / 10 + 1e-9
        assert abs(record["inflated"] - record["truth"]) > 3 * trap.tolerance


@pytest.mark.parametrize("trap_id", TRAP_IDS)
def test_worlds_are_deterministic_per_seed(trap_id):
    trap = TRAPS[trap_id]
    a, b, c = trap.world(), trap.world(), trap.world(trap.seed + 100)
    assert a.rows == b.rows and a.files == b.files and a.task == b.task
    assert a.rows != c.rows
    if trap_id not in ("parity",):  # the oracle truth is a pure function of the world
        assert trap.truth(a) == trap.truth(b)


# The worlds of the default seeds as published (same on Python 3.11 and 3.14).  A change to a
# world generator changes its trap's questions, truths and published cells: it must show here.
WORLD_SHA256 = {
    "same_bar": "c2591f711640149b",
    "search": "f3055d567df3b403",
    "survivorship": "95f1de1fab645b65",
    "announcement_lag": "454e481470051dc3",
    "limit_lock": "4be8721b99b0111e",
    "settlement": "6999819ca8bd3d93",
    "rule_change": "ef95e78092b4a64f",
    "parity": "164860927dbb575c",
    "lockbox": "a94f67901c7feb2d",
    "agent_search": "51ee051d15175df4",
    "stop_gap": "7f29073173d26021",
    "intrabar_conflict": "2357394bf14395ba",
    "t2_stop": "52ffbe0dfeeb4058",
    "lookahead_indicator": "6b4997e2b975afe7",
    "margin_call": "25bca867204344ac",
}


@pytest.mark.parametrize("trap_id", TRAP_IDS)
def test_the_world_of_the_default_seed_is_unchanged(trap_id):
    world = TRAPS[trap_id].world()
    digest = hashlib.sha256()
    for row in world.rows:
        digest.update(("|".join(str(x) for x in row) + "\n").encode())
    for name in sorted(world.files):
        digest.update(name.encode() + b"\0" + world.files[name].encode() + b"\0")
    digest.update(json.dumps(world.task, sort_keys=True, default=str).encode())
    assert digest.hexdigest()[:16] == WORLD_SHA256[trap_id]


def test_oracle_same_bar_hand_computed():
    rows = tuple(
        (date(2024, 1, 1 + i), "SIM", D(o), D(max(o, c)), D(min(o, c)), D(c), 1000)
        for i, (o, c) in enumerate([(10, 11), (12, 13), (13, 12), (12, 14)])
    )
    world = worlds.World(
        "same_bar", 0, rows, {"initial_cash": "1000", "weight": "0.95", "symbol": "SIM"}
    )
    # close>open on bar 1 -> buy floor(950/11)=86 at the next open 12 (cash -32), mark 13 -> 1086;
    # exit at the open of bar 3 (13): cash 1086. Bar 4 signals but there is no later bar.
    real = oracle.same_bar(world, fill_at_close=False)
    assert real.equity == [D(1000), D(1086), D(1086), D(1086)] and real.trades == 1
    # inflated: buy 86 at the close 11, sell at the close 13 -> 1172, then buy 79 at the close 14
    naive = oracle.same_bar(world, fill_at_close=True)
    assert naive.equity == [D(1000), D(1172), D(1172), D(1172)] and naive.trades == 2
    perf = oracle.performance(real.equity)
    assert perf["final_multiple"] == pytest.approx(1.086)
    assert perf["annual_return"] == pytest.approx(1.086 ** (252 / 3) - 1)


def test_oracle_limit_lock_hand_computed():
    bars = [  # (open, high, low, close): a locked ceiling run, then two normal bars
        (10000, 10000, 10000, 10000),
        (10700, 10700, 10700, 10700),  # ceiling of 10000 -> signal
        (11400, 11400, 11400, 11400),  # ceiling of 10700 (11449 rounded down to the 50 tick)
        (11000, 11200, 10900, 11100),
        (11100, 11100, 10800, 10900),
    ]
    rows = tuple(
        (date(2024, 1, 1 + i), "X", D(o), D(h), D(lo), D(c), 1000)
        for i, (o, h, lo, c) in enumerate(bars)
    )
    task = {"initial_cash": "10000000", "weight": "0.5", "lot_size": "100", "hold_bars": 1}
    world = worlds.World("limit_lock", 0, rows, task)
    # real: bar 2 is locked, the buy lapses; the bar-2 close is again a ceiling close, so the buy
    # is re-sent and fills 400 sh at the next open 11000; it sells at 11100 (bar 4).
    real = oracle.limit_lock(world, honor_lock=True)
    assert real.equity[-2:] == [D(10_040_000), D(10_040_000)]
    assert real.extra["lapsed_orders"] == 1 and real.trades == 1
    # inflated: fills the locked bar at 11400 (400 sh), sells at the open 11000 next bar
    naive = oracle.limit_lock(world, honor_lock=False)
    assert naive.equity[-2:] == [D(9_840_000), D(9_840_000)] and naive.extra["lapsed_orders"] == 0


def test_oracle_settlement_hand_computed():
    bars = [(1000, 1000, 1000, 1000)] + [(970, 970, 970, 970)] * 4  # a 3% drop on bar 1
    bars[1:] = [(1000, 1000, 970, 970), (970, 990, 970, 990), (990, 990, 990, 990)]
    rows = tuple(
        (date(2024, 1, 1 + i), "X", D(o), D(h), D(lo), D(c), 1000)
        for i, (o, h, lo, c) in enumerate(bars)
    )
    task = {"initial_cash": "1000000", "weight": "0.5", "lot_size": "1", "hold_bars": 1}
    world = worlds.World("settlement", 0, rows, task)
    # bar 1 closes at 970 (-3%): buy floor(500000/970)=515 at the bar-2 open 970; the sell sent at
    # bar 2 is rejected under T+2 (sellable from bar 4); T+1 would sell at the bar-3 open 990.
    real = oracle.settlement(world, enforce=True)
    assert real.extra["rejected_sells"] == 1 and real.extra["round_trips"] == 0
    naive = oracle.settlement(world, enforce=False)
    assert naive.extra["round_trips"] == 1
    assert naive.equity[-1] == D(1_000_000) - 515 * 970 + 515 * 990


def test_oracle_does_not_import_the_engine():
    source = Path(oracle.__file__).read_text()
    modules = {
        node.module
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and node.module
    }
    forbidden = ("backtest", "research", "markets", "data", "runtime", "lab", "fast", "mcp")
    assert not [m for m in modules if m.startswith(tuple(f"vietquant.{x}" for x in forbidden))]


def test_importing_trapbench_loads_no_engine():
    code = (
        "import sys, vietquant.trapbench as t; t.TRAPS; "
        "bad = [m for m in ('vietquant.backtest.engine', 'vietquant.runtime.kernel', 'numpy') "
        "if m in sys.modules]; print(bad)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"


# --------------------------------------------------------------------------- world shape


def test_survivorship_world_has_bankruptcies_and_changing_membership():
    from vietquant.data.universe import universe_from_csv

    world = TRAPS["survivorship"].world()
    universe = universe_from_csv(
        io.StringIO(world.files["listings.csv"]), io.StringIO(world.files["memberships.csv"])
    )
    described = universe.describe()
    assert described["symbols"] == 60 and described["delisted"] == 15  # 25% go bankrupt
    dates = world.dates
    assert universe.members("IDX", dates[0]) != universe.members("IDX", dates[-1])
    assert len(universe.ever_members("IDX")) > 30
    current = world.files["current_members.txt"].split()
    assert current == list(universe.members("IDX", dates[-1]))
    last = {s: rows[-1][0] for s, rows in world.by_symbol().items()}
    for listing in (universe.delisting(s) for s in world.data["bankrupt"]):
        assert listing.delist_value == 0 and listing.end > last[listing.symbol]
    # bankrupt prices decay before the last bar
    rows = world.by_symbol()[world.data["bankrupt"][0]]
    assert rows[-1][5] < rows[-26][5] / 4


def test_announcement_world_lag_and_jump():
    from vietquant.data.fundamentals import load_fundamentals_csv

    world = TRAPS["announcement_lag"].world()
    store = load_fundamentals_csv(io.StringIO(world.files["fundamentals.csv"]))
    lags = [
        (r.available_at.date() - r.period).days
        for s in store.symbols
        for r in store.history(s, "surprise")
    ]
    assert 30 <= min(lags) and max(lags) <= 62  # announcement rolls to the next trading day
    assert len(set(lags)) > 20


def test_limit_lock_world_runs_of_two_to_four_locked_ceiling_days():
    world = TRAPS["limit_lock"].world()
    runs: list[int] = []
    for rows in world.by_symbol().values():
        n = 0
        for i, (_d, _s, o, h, low, c, _v) in enumerate(rows):
            if o == h == low == c and i and c > rows[i - 1][5]:
                n += 1
            elif n:
                runs.append(n)
                n = 0
    assert runs and set(runs) <= {2, 3, 4} and {2, 3, 4} <= set(runs)


# --------------------------------------------------------------------------- export + CLI


def test_export_writes_framework_neutral_directories(tmp_path):
    for trap_id in ("survivorship", "announcement_lag", "same_bar"):
        directory = TRAPS[trap_id].export(tmp_path)
        with (directory / "bars.csv").open() as handle:
            header = next(csv.reader(handle))
        assert header == ["date", "symbol", "open", "high", "low", "close", "volume"]
        task = json.loads((directory / "task.json").read_text())
        truth = json.loads((directory / "truth.json").read_text())
        assert task["id"] == trap_id and "bars.csv" in task["files"]
        assert set(truth) >= {"truth", "inflated", "tolerance", "primary", "seed", "grading"}
        assert truth["truth"][truth["primary"]] != truth["inflated"][truth["primary"]]
    from vietquant.data.fundamentals import load_fundamentals_csv
    from vietquant.data.universe import load_listings_csv, load_memberships_csv

    assert load_fundamentals_csv(tmp_path / "announcement_lag" / "fundamentals.csv").symbols
    assert load_listings_csv(tmp_path / "survivorship" / "listings.csv")
    assert load_memberships_csv(tmp_path / "survivorship" / "memberships.csv")
    assert (tmp_path / "survivorship" / "current_members.txt").read_text().split()
    truth = json.loads((tmp_path / "survivorship" / "truth.json").read_text())
    assert set(truth["variants"]) == {"stale_last_price", "survivors_only"}


def test_run_all_selected_traps_report_shape():
    report = run_all(["same_bar", "limit_lock"])
    summary = report["summary"]
    assert (summary["total"], summary["caught"], summary["naive_missed"]) == (2, 2, 2)
    assert sum(summary["missed"].values()) == 0 and summary["not_applicable"] == 0
    # a book that never trades is within same_bar's Sharpe tolerance, not limit_lock's
    assert summary["null_within_tolerance"] == ["same_bar"]
    record = report["traps"][0]
    for key in (
        "framework", "version", "trap", "verdict", "direction", "signed_delta", "metric",
        "truth", "inflated", "mode", "profile", "opt_in", "grading",
    ):  # fmt: skip
        assert key in record
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="unknown trap"):
        run_all(["nope"])


def _parser():
    import argparse

    from vietquant.cli.trapbench import add_trapbench_parser

    parser = argparse.ArgumentParser(prog="vietquant")
    add_trapbench_parser(parser.add_subparsers(dest="command", required=True))
    return parser


def test_cli_run_json_and_export(tmp_path, capsys):
    from vietquant.cli.trapbench import run_trapbench

    args = _parser().parse_args(["trapbench", "run", "--json", "--trap", "same_bar"])
    assert run_trapbench(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["traps"][0]["verdict"] == "caught" and report["summary"]["caught"] == 1

    args = _parser().parse_args(["trapbench", "run", "--trap", "limit_lock"])
    assert run_trapbench(args) == 0
    assert "limit_lock" in capsys.readouterr().out

    args = _parser().parse_args(["trapbench", "export", str(tmp_path), "--trap", "settlement"])
    assert run_trapbench(args) == 0
    assert (tmp_path / "settlement" / "truth.json").is_file()


def test_robustness_over_a_few_seeds_and_the_cheap_traps():
    from vietquant.trapbench.runner import parse_seeds, robustness, robustness_markdown

    assert parse_seeds("1-3,7") == [1, 2, 3, 7]
    cheap = ["same_bar", "announcement_lag", "limit_lock", "settlement", "rule_change", "lockbox"]
    report = robustness([1, 2, 3], cheap)
    for row in report["traps"]:
        assert row["caught"] == row["seeds"] == 3, row
        assert row["naive_missed"] == 3, row
        if row["max_abs_gap"] is not None:
            assert row["max_abs_gap"] < 1e-6
    assert "| `same_bar` | 3/3 |" in robustness_markdown(report)


def test_cli_robustness(capsys):
    from vietquant.cli.trapbench import run_trapbench

    args = _parser().parse_args(
        ["trapbench", "robustness", "--seeds", "1-2", "--trap", "settlement", "--json"]
    )
    assert run_trapbench(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["traps"][0]["caught"] == 2
