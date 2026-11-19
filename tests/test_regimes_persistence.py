from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from vietquant.regimes import indicator_lag, regime_persistence


def test_transition_matrix_spells_and_switches_hand_computed() -> None:
    labels = ["a", "a", "b", "a", "a", "a", None, "b", "b"]
    out = regime_persistence(labels)
    cells = {(r["from"], r["to"]): (r["prob"], r["count"]) for r in out.transition.rows()}
    assert cells[("a", "a")] == (pytest.approx(3 / 4), 3)
    assert cells[("a", "b")] == (pytest.approx(1 / 4), 1)
    assert cells[("b", "a")] == (pytest.approx(0.5), 1)
    assert cells[("b", "b")] == (pytest.approx(0.5), 1)  # b->b only inside the last spell
    assert out.n_switches == 2
    spells = [(r["regime"], r["start"], r["end"], r["length"]) for r in out.spells.rows()]
    assert spells == [("a", 0, 1, 2), ("b", 2, 2, 1), ("a", 3, 5, 3), ("b", 7, 8, 2)]
    durations = {r["regime"]: r for r in out.durations.rows()}
    assert durations["a"]["spells"] == 2 and durations["a"]["mean"] == 2.5
    assert durations["a"]["median"] == 2.5 and durations["a"]["max"] == 3
    assert durations["b"]["mean"] == 1.5


def test_rows_of_transition_matrix_sum_to_one() -> None:
    labels = ["x", "y", "y", "z", "x", "x", "z", "y"]
    out = regime_persistence(labels)
    for regime in ("x", "y", "z"):
        total = sum(r["prob"] for r in out.transition.rows() if r["from"] == regime)
        assert total == pytest.approx(1.0)


def test_spell_timestamps_when_ts_given() -> None:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    ts = [start + timedelta(days=i) for i in range(4)]
    out = regime_persistence(["a", "a", "b", "b"], ts=ts)
    assert out.spells["start"] == (ts[0], ts[2])
    assert out.spells["end"] == (ts[1], ts[3])
    assert out.n_switches == 1


def test_persistence_edge_cases() -> None:
    empty = regime_persistence([None, None])
    assert len(empty.spells) == 0 and empty.n_switches == 0
    single = regime_persistence(["a"])
    assert single.transition["prob"] == (None,)
    assert single.durations["max"] == (1,)
    with pytest.raises(ValueError, match="equal length"):
        regime_persistence(["a", "b"], ts=[datetime(2024, 1, 1, tzinfo=UTC)])


def test_indicator_lag_known_values() -> None:
    assert indicator_lag(20, kind="rolling_mean", shift=0) == 9.5
    assert indicator_lag(20, kind="ema", shift=0) == 9.5
    assert indicator_lag(14, kind="wilder", shift=0) == 13.0
    assert indicator_lag(14, kind="wilder") == 14.0
    assert indicator_lag(20, min_duration=5) == 9.5 + 4 + 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 0},
        {"window": 5, "kind": "kalman"},
        {"window": 5, "min_duration": 0},
        {"window": 5, "shift": -1},
        {"window": True},
    ],
)
def test_indicator_lag_rejects_bad_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        indicator_lag(**kwargs)
