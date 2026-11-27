"""Trap Bench realism traps: stop gap, intrabar conflict, T+2 stop, look-ahead, margin call.

The oracle micro cases are hand-computed; the seed sweeps check VietQuant against the oracle on
seeds 1-20 and that the naive path is wrong on every one.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

pytest.importorskip("numpy")

from vietquant.trapbench import oracle, worlds  # noqa: E402
from vietquant.trapbench.runner import robustness, run_trap  # noqa: E402
from vietquant.trapbench.traps import TRAPS  # noqa: E402

D = Decimal
NEW = ("stop_gap", "intrabar_conflict", "t2_stop", "lookahead_indicator", "margin_call")


def _world(bars, task, symbol="X"):
    rows = tuple(
        (date(2024, 1, 1 + i), symbol, D(o), D(h), D(lo), D(c), 1000)
        for i, (o, h, lo, c) in enumerate(bars)
    )
    base = {
        "initial_cash": "100000",
        "weight": "0.5",
        "lot_size": "1",
        "tick_size": "0.01",
        "currency": "USD",
        "stop_pct": "0.02",
        "target_pct": None,
    }
    return worlds.World("t", 0, rows, {**base, **task})


# bar 0 closes at 100 -> buy floor(50000/100) = 500 at bar 1's open (100); stop = 98.00
STOP_BARS = [(100, 100, 100, 100), (100, 100, 99, 99), (99, 99, 99, 99), (95, 96, 94, 95)]


def test_bracket_levels_round_stop_down_and_target_up():
    tick = lambda _p: D("0.01")  # noqa: E731
    assert worlds.bracket_levels(D("33.33"), D("0.02"), D("0.02"), tick) == (D("32.66"), D("34.00"))
    assert worlds.bracket_levels(D(100), D("0.02"), None, tick) == (D("98.00"), None)
    # HOSE ladder: 10 below 10,000, 50 below 50,000, else 100
    assert worlds.bracket_levels(D(20_300), D("0.03"), None, worlds.vn_tick)[0] == D(19_650)


def test_oracle_stop_gap_hand_computed():
    world = _world(STOP_BARS, {})
    # bar 1 fills 500 at 100; the stop (98) is live from bar 2 (low 99: no trigger);
    # bar 3 opens at 95, below the stop: a stop order fills at the open 95, not at 98
    real = oracle.stop_gap(world, gap_fill=True)
    assert real.equity[-1] == D(100_000) - 500 * 5 and real.extra["gap_fills"] == 1
    naive = oracle.stop_gap(world, gap_fill=False)
    assert naive.equity[-1] == D(100_000) - 500 * 2 and naive.extra["gap_fills"] == 0


def test_oracle_stop_is_not_live_on_the_entry_bar():
    bars = [(100, 100, 100, 100), (100, 100, 90, 95), (95, 96, 94, 95)]
    # the entry bar trades down to 90 (through the stop 98) but the exits are first live on the
    # next bar, whose open (95) is already below the stop: fill 95
    out = oracle.stop_gap(_world(bars, {}), gap_fill=True)
    assert out.extra["stops"] == 1 and out.equity[-1] == D(100_000) - 500 * 5


TARGET_TASK = {"stop_pct": "0.02", "target_pct": "0.02"}


def test_oracle_intrabar_conflict_hand_computed():
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 103, 97, 100), (100, 100, 100, 100)]
    world = _world(bars, TARGET_TASK)  # stop 98, target 102, both inside bar 2
    pess = oracle.intrabar_conflict(world, pessimistic=True)
    opt = oracle.intrabar_conflict(world, pessimistic=False)
    assert pess.extra["conflicts"] == opt.extra["conflicts"] == 1
    assert pess.equity[-1] == D(100_000) - 500 * 2 and opt.equity[-1] == D(100_000) + 500 * 2


def test_oracle_open_over_target_fills_the_target_at_the_open():
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (104, 104, 97, 100), (100, 100, 100, 100)]
    for pessimistic in (True, False):  # not a conflict: the open already crossed the target
        out = oracle.intrabar_conflict(_world(bars, TARGET_TASK), pessimistic=pessimistic)
        assert out.equity[-1] == D(100_000) + 500 * 4 and out.extra["conflicts"] == 0


def test_oracle_t2_stop_waits_for_settlement_and_sells_at_the_open():
    task = {"stop_pct": "0.03", "settle_days": 2}
    # decision close 100 -> stop 97; filled on bar 1 (open 100, sellable from bar 3); bar 2 breaks
    # the stop (low 96) but the shares are unsettled; bar 3 opens at 93 and the stop sells there
    bars = [
        (100, 100, 100, 100),
        (100, 100, 100, 100),
        (100, 100, 96, 96),
        (93, 94, 92, 93),
        (93, 93, 93, 93),
    ]
    world = _world(bars, task)
    real = oracle.t2_stop(world, enforce=True)
    assert real.extra["waited"] == 1 and real.equity[3] == D(100_000) - 500 * 7
    naive = oracle.t2_stop(world, enforce=False)  # the stop fills at 97 on bar 2
    assert naive.extra["waited"] == 0 and naive.equity[2] == D(100_000) - 500 * 3


def test_oracle_t2_stop_after_settlement_behaves_like_a_plain_stop():
    task = {"stop_pct": "0.03", "settle_days": 2}
    bars = [(100, 100, 100, 100)] * 3 + [(100, 100, 96, 96), (96, 96, 96, 96)]
    world = _world(bars, task)  # the touch happens on bar 3, sellable from bar 3: fill at 97
    real = oracle.t2_stop(world, enforce=True)
    assert real.extra["waited"] == 0 and real.equity[3] == D(100_000) - 500 * 3


MARGIN_TASK = {
    "initial_cash": "100000",
    "weight": "1.9",
    "maintenance_margin": "0.3",
    "buffer": "0.1",
}


def test_oracle_margin_call_hand_computed():
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 100, 60, 60)] + [(60, 60, 60, 60)] * 2
    world = _world(bars, MARGIN_TASK)
    # 1900 shares bought at bar 1's open (100) on a loan of 90,000. Bar 2 closes at 60: equity
    # -90,000 + 114,000 = 24,000 <= 0.3 * 114,000 = 34,200 -> call. The excess requirement is
    # 34,200 - 24,000 / 1.1 = 12,381.82; at 0.3 * 60 = 18 per share that is ceil(687.9) = 688
    # shares, sold at bar 3's open (60). Left: 1,212 shares, requirement 21,816 < equity 24,000.
    real = oracle.margin_call(world, enforce=True)
    assert real.equity == [D(100_000), D(100_000), D(24_000), D(24_000), D(24_000)]
    assert real.extra == {"calls": 1, "forced_shares": D(688)}
    naive = oracle.margin_call(world, enforce=False)
    assert naive.extra["calls"] == 0 and naive.equity[-1] == D(24_000)
    # recovery to 100: the liquidated book owns 1,212 shares, the unmanaged one 1,900
    recover = bars + [(100, 100, 100, 100)]
    assert oracle.margin_call(_world(recover, MARGIN_TASK), enforce=True).equity[-1] == D(
        -90_000 + 688 * 60 + 1212 * 100
    )
    assert oracle.margin_call(_world(recover, MARGIN_TASK), enforce=False).equity[-1] == D(
        -90_000 + 190_000
    )


def test_oracle_margin_call_sells_everything_when_equity_is_not_positive():
    bars = [(100, 100, 100, 100), (100, 100, 100, 100), (100, 100, 40, 40), (40, 40, 40, 40)]
    out = oracle.margin_call(_world(bars, MARGIN_TASK), enforce=True)
    # bar 2: equity 1,900 * 40 - 90,000 = -14,000 -> the whole position goes at bar 3's open
    assert out.extra == {"calls": 1, "forced_shares": D(1900)}
    assert out.equity[-1] == D(-90_000 + 1900 * 40) == D(-14_000)


def test_margin_world_has_a_crash_and_a_call_on_every_default_seed():
    trap = TRAPS["margin_call"]
    truth = trap.truth(trap.world())
    assert truth["calls"] >= 1 and truth["forced_shares"] > 0
    record = run_trap(trap)
    assert "call" in record["evidence"]["margin_events"]
    assert record["evidence"]["margin_events"].count("liquidation") >= 1


def test_oracle_causality_check_by_brute_force():
    closes = [10.0, 11.0, 12.0, 11.0, 13.0, 14.0, 13.0, 15.0]
    assert not oracle.causal_decisions(closes, 3, centred=True)  # the average reaches t + 1
    assert oracle.causal_decisions(closes, 3, centred=False)
    # sma[i] > sma[i-1] centred on i: closes[i+1] > closes[i-2]
    assert oracle.sma_rising(closes, 2, 3, centred=True) is True  # 11 > 10
    assert oracle.sma_rising(closes, 3, 3, centred=True) is True  # 13 > 11
    assert oracle.sma_rising(closes[:4], 3, 3, centred=True) is False  # no t + 1 in the data


@pytest.mark.parametrize("trap_id", NEW)
def test_new_traps_have_a_nonblank_world_and_default_seed_is_caught(trap_id):
    trap = TRAPS[trap_id]
    world = trap.world()
    assert len(world.rows) >= 150 and world.task["id"] == trap_id
    record = run_trap(trap)
    assert record["verdict"] == "caught" and record["naive_verdict"] == "missed"


@pytest.mark.parametrize("trap_id", NEW)
def test_every_seed_1_to_20_vietquant_matches_the_oracle_and_naive_misses(trap_id):
    trap = TRAPS[trap_id]
    for seed in range(1, 21):
        record = run_trap(trap, seed)
        assert record["verdict"] == "caught", (trap_id, seed, record["metric"], record["truth"])
        assert record["naive_verdict"] == "missed", (trap_id, seed)
        if trap.tolerance is not None:
            assert abs(record["metric"] - record["truth"]) <= trap.tolerance / 10 + 1e-9
            assert abs(record["inflated"] - record["truth"]) > 3 * trap.tolerance


def test_stop_gap_worlds_have_gap_and_touch_events():
    record = run_trap(TRAPS["stop_gap"])
    ev = record["evidence"]
    assert 0 < ev["exit_fills_at_the_open"] < ev["exit_fills"]  # gaps fill at the open, touches not


def test_intrabar_world_has_real_conflicts_and_open_gaps():
    truth = TRAPS["intrabar_conflict"].truth(TRAPS["intrabar_conflict"].world())
    assert truth["conflicts"] >= 20 and truth["gap_fills"] >= 5 and truth["targets"] >= 5


def test_t2_world_stops_wait_for_settlement():
    record = run_trap(TRAPS["t2_stop"])
    assert record["metrics"]["waited_for_settlement"] is True
    assert any("waited for settlement" in w for w in record["evidence"]["warnings"])
    truth = TRAPS["t2_stop"].truth(TRAPS["t2_stop"].world())
    assert truth["waited"] > 50


def test_lookahead_audit_flags_only_the_centred_variant():
    ev = run_trap(TRAPS["lookahead_indicator"])["evidence"]
    assert ev["lookahead_audit"]["status"] == "biased"
    assert ev["causal_audit"]["status"] == "pass"
    leaky = TRAPS["lookahead_indicator"].naive(TRAPS["lookahead_indicator"].world())
    assert leaky["leaky_sharpe"] > 3 > leaky["causal_sharpe"]


def test_robustness_includes_the_new_traps():
    report = robustness([1, 2], NEW)
    assert [r["trap"] for r in report["traps"]] == list(NEW)
    assert all(r["caught"] == 2 and r["naive_missed"] == 2 for r in report["traps"])
    assert all(r["failed_seeds"] == [] for r in report["traps"])


def test_new_traps_export_like_the_others(tmp_path):
    from vietquant.trapbench import export_all

    dirs = export_all(str(tmp_path), list(NEW), seed=3)
    for d in dirs:
        names = {p.name for p in (tmp_path / d.rsplit("/", 1)[-1]).iterdir()}
        assert {"bars.csv", "task.json", "truth.json"} <= names
