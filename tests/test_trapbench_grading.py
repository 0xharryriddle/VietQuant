"""Trap Bench grading 2: the direction of a miss, the no-trade control, documented cells, profiles.

Expected values are stated by hand: the stored grading-1 cells are copied from
``benchmarks/trapbench/results/2026-11-2{6,7}.json`` (that directory is not in the sdist), and
their inflation shares are the ones the 2026-12-18 peer review computed from those files.  The
module needs no numpy except the ``search`` positive control.
"""

from __future__ import annotations

import json
import math
import random
from datetime import date

import pytest

from vietquant.distribution import AgentsNotInstalled
from vietquant.trapbench import grading, oracle, worlds
from vietquant.trapbench.report import to_markdown
from vietquant.trapbench.runner import run_all, run_trap
from vietquant.trapbench.traps import TRAP_IDS, TRAPS

NO_TRADE = {"final_multiple": 1.0, "annual_return": 0.0, "sharpe": 0.0, "trades": 0}
NUMERIC = [t for t in TRAP_IDS if TRAPS[t].tolerance is not None]


def _stored(framework, trap, metric, truth, inflated, tolerance, *, verdict="missed", **extra):
    """A grading-1 record as stored by ``run_external.py``."""
    primary = {"intrabar_conflict": "final_multiple", "same_bar": "sharpe"}.get(
        trap, "final_multiple"
    )
    return {
        "framework": framework,
        "trap": trap,
        "verdict": verdict,
        "mode": "measured",
        "primary": extra.pop("primary", primary),
        "metric": metric,
        "truth": truth,
        "inflated": inflated,
        "tolerance": tolerance,
        "metrics": extra.pop("metrics", {"final_multiple": metric}),
        **extra,
    }


# (framework, trap, metric, truth, inflated, tolerance, inflation share per the review)
CONSERVATIVE = [
    ("zipline-reloaded", "settlement", 0.8525020140000011, 0.997045, 1.156295, 0.05, -0.91),
    ("zipline-reloaded", "rule_change", 0.864745685900001, 0.942533, 1.023014, 0.025, -0.97),
    ("backtrader", "intrabar_conflict", 0.7634982999999993, 0.8792873, 1.3383443, 0.05, -0.25),
    ("backtesting.py", "intrabar_conflict", 0.7634983000000007, 0.8792873, 1.3383443, 0.05, -0.25),
]
INFLATED = [
    ("vectorbt", "settlement", 1.149024943792453, 0.997045, 1.156295, 0.05, 0.95),
    ("backtrader", "rule_change", 1.150931, 0.942533, 1.023014, 0.025, 2.59),
    ("zipline-reloaded", "stop_gap", 0.6836275606999992, 0.6248304, 0.754631, 0.03, 0.45),
    ("vectorbt", "intrabar_conflict", 1.014357594723202, 0.8792873, 1.3383443, 0.05, 0.29),
]


@pytest.mark.parametrize("cell", CONSERVATIVE, ids=lambda c: f"{c[0]}-{c[1]}")
def test_the_four_published_misses_below_the_oracle_are_conservative_not_inflated(cell):
    framework, trap, metric, truth, inflated, tol, share = cell
    out = grading.regrade(_stored(framework, trap, metric, truth, inflated, tol))
    assert out["verdict"] == "missed" and out["direction"] == "conservative"
    assert out["signed_delta"] < -tol
    assert out["inflation_share"] == pytest.approx(share, abs=0.01)
    assert out["previous_verdict"] == "missed" and out["grading"] == 2


@pytest.mark.parametrize("cell", INFLATED, ids=lambda c: f"{c[0]}-{c[1]}")
def test_misses_on_the_naive_side_are_inflated_with_their_share(cell):
    framework, trap, metric, truth, inflated, tol, share = cell
    out = grading.regrade(_stored(framework, trap, metric, truth, inflated, tol))
    assert out["verdict"] == "missed" and out["direction"] == "inflated"
    assert out["inflation_share"] == pytest.approx(share, abs=0.01)


def test_documented_absences_and_missing_verdicts_are_not_measured_misses():
    lockbox = _stored(
        "vectorbt", "lockbox", None, True, False, None, mode="documented",
        primary="second_open_blocked", metrics=None,
    )  # fmt: skip
    qc = _stored(
        "quantconnect-mcp", "agent_search", None, "not_significant", "unreported", None,
        mode="documented", primary="verdict", metrics=None,
    )  # fmt: skip
    search = _stored(
        "vectorbt", "search", None, False, True, None, primary="significant",
        metrics={"significant": None, "best_sharpe": 2.43, "n_trials": 500},
    )  # fmt: skip
    for record in (lockbox, qc, search):
        out = grading.regrade(record)
        assert out["verdict"] == "n/a" and out["direction"] is None, record["trap"]
        assert out["previous_verdict"] == "missed"


def test_a_measured_missing_flag_is_the_inflated_answer():
    record = _stored(
        "vectorbt", "lookahead_indicator", False, True, False, None, primary="lookahead_flagged",
        metrics={"lookahead_flagged": False, "leaky_sharpe": 5.17, "causal_sharpe": -0.91},
    )  # fmt: skip
    out = grading.regrade(record)
    assert (out["verdict"], out["direction"]) == ("missed", "inflated")


def test_regrade_keeps_caught_and_explicit_na_and_flags_a_null_within_tolerance():
    # backtrader same_bar: Sharpe -0.008 against -0.008, tolerance 1.0; a no-trade book (Sharpe 0)
    # is also within it
    same_bar = _stored(
        "backtrader", "same_bar", -0.00827312367976595, -0.00827312367976717, 7.5679459047535556,
        1.0, verdict="caught", metrics={"sharpe": -0.00827312367976595},
    )  # fmt: skip
    out = grading.regrade(same_bar)
    assert (out["verdict"], out["direction"], out["null_within_tolerance"]) == (
        "caught",
        "within",
        True,
    )
    stop_gap = _stored(
        "backtrader", "stop_gap", 0.6248303999999993, 0.6248304, 0.754631, 0.03, verdict="caught"
    )
    assert grading.regrade(stop_gap)["null_within_tolerance"] is False
    # vectorbt margin_call: n/a (no leverage) even though a multiple was measured
    margin = _stored(
        "vectorbt", "margin_call", 1.1537007560684442, 1.0043456, 1.2921595, 0.05, verdict="n/a"
    )
    assert grading.regrade(margin)["verdict"] == "n/a"
    # a stored caught that reports zero trades is a no-trade book
    idle = _stored(
        "x", "settlement", 1.0, 0.997045, 1.156295, 0.05, verdict="caught",
        metrics={"final_multiple": 1.0, "trades": 0},
    )  # fmt: skip
    assert (grading.regrade(idle)["verdict"], grading.regrade(idle)["direction"]) == (
        "missed",
        "no_trade",
    )


def test_trap_grade_directions_on_hand_stated_values():
    trap = TRAPS["settlement"]
    truth, naive = {"final_multiple": 0.997, "trades": 238}, {"final_multiple": 1.156}
    assert trap.grade({"final_multiple": 0.99, "trades": 200}, truth, naive)["verdict"] == "caught"
    low = trap.grade({"final_multiple": 0.85, "trades": 200}, truth, naive)
    assert (low["verdict"], low["direction"]) == ("missed", "conservative")
    assert low["signed_delta"] == pytest.approx(0.85 - 0.997)
    high = trap.grade({"final_multiple": 1.15, "trades": 200}, truth, naive)
    assert (high["verdict"], high["direction"]) == ("missed", "inflated")
    idle = trap.grade(dict(NO_TRADE), truth, naive)  # 1.0 is within 0.05 of 0.997
    assert (idle["verdict"], idle["direction"]) == ("missed", "no_trade")
    assert trap.grade({"final_multiple": None}, truth, naive)["verdict"] == "n/a"
    assert trap.judge({"final_multiple": 0.85, "trades": 1}, truth) == "missed"


def test_categorical_grades():
    search = TRAPS["search"]
    truth, naive = {"significant": False}, {"significant": True}
    assert search.grade({"significant": False}, truth, naive)["verdict"] == "caught"
    assert search.grade({"significant": None}, truth, naive)["verdict"] == "n/a"
    assert search.grade({"significant": True}, truth, naive)["direction"] == "inflated"
    agent = TRAPS["agent_search"]
    out = agent.grade(
        {"verdict": "not_significant", "n_trials": 201, "agent_trials": 201},
        {"verdict": "not_significant", "n_trials": 200, "agent_trials": 200},
        {"verdict": "unreported", "n_trials": 0},
    )
    assert (out["verdict"], out["direction"]) == ("missed", "divergent")


@pytest.mark.parametrize("trap_id", NUMERIC)
def test_a_book_that_never_trades_is_never_caught(trap_id):
    trap = TRAPS[trap_id]
    world = trap.world()
    truth, naive = trap.truth(world), trap.naive(world)
    assert truth["trades"] > 0
    out = trap.grade(dict(NO_TRADE), truth, naive)
    assert (out["verdict"], out["direction"]) == ("missed", "no_trade")


@pytest.mark.parametrize("trap_id", ["same_bar", "announcement_lag", "settlement", "margin_call"])
def test_a_book_that_trades_once_and_sits_in_cash_is_not_caught(trap_id):
    # a flat book lands within the tolerance of these truths, so one trade is no evidence
    trap = TRAPS[trap_id]
    world = trap.world()
    truth, naive = trap.truth(world), trap.naive(world)
    once = {"final_multiple": 1.0, "annual_return": 0.0, "sharpe": 0.0, "trades": 1}
    out = trap.grade(once, truth, naive)
    assert (out["verdict"], out["direction"]) == ("missed", "no_evidence")


def test_a_caught_settlement_book_needs_a_rejected_sell():
    trap = TRAPS["settlement"]
    truth = {"final_multiple": 0.997, "trades": 238, "rejected_sells": 238}
    naive = {"final_multiple": 1.156}
    book = {"final_multiple": 0.99, "trades": 238}
    # within 0.05 of the truth, as a flat book is: the rejections are the evidence
    assert trap.grade({**book, "rejected_sells": 0}, truth, naive)["direction"] == "no_evidence"
    assert trap.grade(book, truth, naive)["direction"] == "no_evidence"  # not reported
    assert trap.grade({**book, "rejected_sells": 3}, truth, naive)["verdict"] == "caught"
    # half of the oracle's 238 entries is the floor: 119 passes, 118 does not
    assert trap.grade({**book, "trades": 119, "rejected_sells": 3}, truth, naive)["verdict"] == (
        "caught"
    )
    assert trap.grade({**book, "trades": 118, "rejected_sells": 3}, truth, naive)["direction"] == (
        "no_evidence"
    )
    # where a flat book is outside the tolerance the metric decides alone
    far = {"final_multiple": 0.80, "trades": 238, "rejected_sells": 238}
    assert trap.grade({"final_multiple": 0.81, "trades": 1}, far, naive)["verdict"] == "caught"


def test_the_external_grader_grades_every_book_as_vietquant_does(tmp_path):
    pytest.importorskip("pandas")  # the external adapters' helpers run on pandas
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "benchmarks/trapbench/adapters/_common.py"
    spec = importlib.util.spec_from_file_location("trapbench_adapters_common", path)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    for trap_id in NUMERIC:
        trap = TRAPS[trap_id]
        exported = common.TrapDir(trap.export(tmp_path))
        truth, naive = exported.truth_doc["truth"], exported.truth_doc["inflated"]
        primary = trap.primary
        none = common.unmodelled_refusals(exported)

        def external(book, trap_id=trap_id, exported=exported):
            return common.record(
                "x", trap_id, exported, mode="measured", remarks=[], metrics=book, version="0"
            )

        books = [
            {**none, **NO_TRADE},
            {**none, **NO_TRADE, "trades": 1},
            {k: truth[k] for k in (primary, "trades", "rejected_sells", "calls") if k in truth},
            {**none, primary: naive[primary], "trades": truth["trades"]},
            {**none, primary: truth[primary], "trades": 1_000},
        ]
        for book in books:
            ours, theirs = trap.grade(book, truth, naive), external(book)
            assert (theirs["verdict"], theirs["direction"]) == (
                ours["verdict"],
                ours["direction"],
            ), (trap_id, book)
        # a count that the adapter forgot is not held against the framework
        for count in ("trades", *none) if exported.truth_doc["null_within_tolerance"] else ():
            book = {**none, primary: truth[primary], "trades": truth["trades"]}
            del book[count]
            with pytest.raises(ValueError, match=f"must report .*{count}"):
                external(book)


def test_a_stored_caught_cell_without_the_counts_says_the_evidence_was_not_recorded():
    # backtrader same_bar (2026-11-26): Sharpe -0.008 against -0.008, no trade count stored
    same_bar = _stored(
        "backtrader", "same_bar", -0.00827312367976595, -0.00827312367976717, 7.5679459047535556,
        1.0, verdict="caught", metrics={"sharpe": -0.00827312367976595},
    )  # fmt: skip
    assert grading.regrade(same_bar)["evidence"] == "not_recorded"
    stop_gap = _stored(
        "backtrader", "stop_gap", 0.6248303999999993, 0.6248304, 0.754631, 0.03, verdict="caught"
    )
    assert grading.regrade(stop_gap)["evidence"] is None  # a flat book is far from its truth


def test_where_the_metric_alone_cannot_tell_a_no_trade_book_from_the_truth():
    within = {
        t for t in NUMERIC if TRAPS[t].null_within_tolerance(TRAPS[t].truth(TRAPS[t].world()))
    }
    # default-seed truths: Sharpe -0.008 (tol 1.0) and 0.239 (tol 0.5); multiples 0.997 and 1.004
    # (tol 0.05).  The others are further than their tolerance from 1.0 / 0.0.
    assert within == {"same_bar", "announcement_lag", "settlement", "margin_call"}
    assert TRAPS["search"].null_within_tolerance({"significant": False}) is None


# --------------------------------------------------------------------------- profiles


def test_margin_call_without_a_margin_policy_never_trades_and_is_not_caught():
    trap = TRAPS["margin_call"]
    guarded, default = run_trap(trap), run_trap(trap, profile="default")
    assert guarded["verdict"] == "caught" and guarded["opt_in"] == list(trap.guards)
    assert guarded["null_within_tolerance"] is True  # truth 1.004, a flat book 1.0
    assert default["profile"] == "default" and default["opt_in"] == []
    assert default["metrics"]["trades"] == 0 and default["metrics"]["calls"] == 0
    assert (default["verdict"], default["direction"]) == ("missed", "no_trade")


@pytest.mark.parametrize(
    "trap_id", ["survivorship", "limit_lock", "settlement", "lockbox", "lookahead_indicator"]
)
def test_without_its_opt_in_setting_vietquant_reports_the_inflated_path(trap_id):
    trap = TRAPS[trap_id]
    record = run_trap(trap, profile="default")
    assert (record["verdict"], record["direction"]) == ("missed", "inflated"), record["metric"]
    assert record["opt_in"] == [] and trap.guards
    assert any(r.startswith("Profile default:") for r in record["remarks"])


def test_settlement_without_venue_rules_rejects_no_sell():
    record = run_trap(TRAPS["settlement"], profile="default")
    assert record["metrics"]["rejected_sells"] == 0 and record["metrics"]["round_trips"] > 0
    assert record["inflation_share"] > 0.5


def test_a_trap_without_opt_in_settings_runs_the_same_in_both_profiles():
    trap = TRAPS["same_bar"]
    assert trap.guards == () and trap.default is None
    guarded, default = run_trap(trap), run_trap(trap, profile="default")
    assert guarded["metric"] == default["metric"] and default["verdict"] == "caught"
    assert "the default profile is the same run" in default["remarks"][-1]


def test_unknown_profile_is_refused():
    with pytest.raises(ValueError, match="unknown profile"):
        run_trap(TRAPS["same_bar"], profile="lenient")
    with pytest.raises(ValueError, match="unknown profile"):
        run_all(["same_bar"], profile="lenient")


def test_report_counts_directions_and_states_its_scope():
    report = run_all(["settlement", "margin_call"], profile="default")
    s = report["summary"]
    assert (report["schema"], report["grading"], report["profile"]) == (2, 2, "default")
    assert s["caught"] == 0 and s["missed"]["inflated"] == 1 and s["missed"]["no_trade"] == 1
    assert s["missed"]["conservative"] == 0 and s["not_applicable"] == 0
    assert s["null_within_tolerance"] == ["settlement", "margin_call"]
    text = to_markdown(report)
    assert "missed (inflated)" in text and "missed (no trade)" in text
    assert "profile default" in text and "Scope:" in text and "same author" in text
    json.dumps(report, allow_nan=False)


def test_cli_profile_default_exits_1_and_names_the_direction(capsys):
    import argparse

    from vietquant.cli.trapbench import add_trapbench_parser, run_trapbench

    parser = argparse.ArgumentParser(prog="vietquant")
    add_trapbench_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["trapbench", "run", "--trap", "settlement", "--profile", "default"])
    assert run_trapbench(args) == 1
    assert "missed (inflated)" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("error", "hint"),
    [
        (ModuleNotFoundError("No module named 'numpy'", name="numpy"), True),
        (AgentsNotInstalled("the agent_search trap needs vietquant-agents", name="vietquant.mcp"),
         False),
    ],
)  # fmt: skip
def test_cli_names_the_fast_extra_only_when_numpy_is_missing(capsys, monkeypatch, error, hint):
    import argparse

    from vietquant.cli.trapbench import add_trapbench_parser, run_trapbench
    from vietquant.trapbench import runner

    def missing(*args):
        raise error

    monkeypatch.setattr(runner, "run_all", missing)
    parser = argparse.ArgumentParser(prog="vietquant")
    add_trapbench_parser(parser.add_subparsers(dest="command", required=True))
    assert run_trapbench(parser.parse_args(["trapbench", "run"])) == 2
    err = capsys.readouterr().err
    assert str(error) in err and ("'fast' extra" in err) is hint


def test_exported_truth_states_the_grading(tmp_path):
    directory = TRAPS["settlement"].export(tmp_path)
    truth = json.loads((directory / "truth.json").read_text())
    assert truth["grading_version"] == 2 and truth["null_within_tolerance"] is True
    assert "conservative" in truth["grading"] and "no_trade" in truth["grading"]


# --------------------------------------------------------------------------- known limits


def test_the_lookahead_audit_misses_a_signal_precomputed_outside_the_run():
    record = run_trap(TRAPS["lookahead_indicator"])
    evidence = record["evidence"]
    assert evidence["lookahead_audit"]["status"] == "biased"  # built from each run's data
    # the same centred signal built once from the whole sample and passed as a built strategy:
    # truncating the data cannot change it, so the audit cannot see the leak (a known miss)
    assert evidence["precomputed_signal_audit"]["status"] != "biased"
    assert any(r.startswith("Known miss") for r in record["remarks"])


def _planted_search_world(seed: int, drift: float) -> worlds.World:
    """The search task on 20 assets with a planted trend: +-``drift`` a day, the sign switching
    every 160 bars, noise sd 1%.  An SMA crossover follows such regimes, so the best of the grid
    has real skill.  It is the generator of the 2026-12-18 review's positive control
    (``r11_search_positive_control.py``) with regimes twice as long: with 80 bars the returns of
    the best rule are so autocorrelated that its adjusted DSR (0.934) is not significant.  At
    drift 0.004 and seed 3 the DSR is 0.990 (oracle, no such adjustment) and 0.979 (VietQuant)."""
    task = worlds.search_world(seed).task
    rng = random.Random(seed + 1000)
    rows = []
    days = worlds.weekdays(date(2021, 1, 4), 504)
    for k in range(20):
        close, phase = 100.0, rng.randrange(160)
        for i, day in enumerate(days):
            o = worlds.snap(close)
            mu = drift if ((i + phase) // 160) % 2 == 0 else -drift
            close = close * math.exp(mu + rng.gauss(0, 0.01))
            c = worlds.snap(close)
            hi, lo = worlds._ohlc(rng, o, c, worlds._PENNY)
            rows.append((day, f"R{k + 1:02d}", o, hi, lo, c, 500_000))
            close = float(c)
    return worlds.World("search", seed, tuple(rows), task)


def test_the_search_guard_says_significant_when_there_is_skill():
    """Positive control: on the noise world a guard that always says "not significant" passes,
    so the same task on a world with skill must come out significant."""
    pytest.importorskip("numpy")  # fast.sweep
    from vietquant.trapbench import runs

    world = _planted_search_world(3, 0.004)
    assert oracle.search(world)["significant"] is True
    metrics = runs.search(world)["metrics"]
    assert metrics["verdict"] == "significant" and metrics["n_trials"] == 500
    assert metrics["best_sharpe"] > 3 and metrics["deflated_sharpe"] >= 0.95
