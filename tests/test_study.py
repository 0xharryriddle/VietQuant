"""Search accounting: trial ledger, deflated verdicts, PBO, lockbox, sweep/lab/CLI integration."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from vietquant import analytics
from vietquant.cli.study import add_study_parser, run_study
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.research.study import (
    LockboxSpent,
    Study,
    StudyError,
    equity_returns,
    list_studies,
)
from vietquant.stats.overfitting import cscv

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "experiments.db"


def _noise(seed: int, n: int = 250, mean: float = 0.0, sd: float = 0.01) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(mean, sd) for _ in range(n)]


def _market(days: int = 120) -> MarketData:
    _, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=days, seed=11
    )
    return MarketData.from_bars(bars)


# ---------------------------------------------------------------------- significance


def test_pure_noise_search_is_not_significant(db: Path) -> None:
    study = Study.open("noise", path=db, hypothesis="nothing works")
    for seed in range(300):
        study.record(_noise(seed), config={"seed": seed}, source="sweep", label=f"s{seed}")
    report = study.report()
    assert report.n_trials == 300
    assert report.best is not None and report.best["annualized_sharpe"] > 2.0
    assert report.verdict == "not_significant"
    assert report.deflated_sharpe is not None and report.deflated_sharpe < 0.95
    # the same best trial judged alone (no search accounting) looks significant
    best = max(study.trials(), key=lambda t: t.sharpe)
    alone = analytics.probabilistic_sharpe_ratio(
        best.sharpe, 0.0, best.n_obs, best.skew, best.kurtosis
    )
    assert alone is not None and alone > 0.95
    assert report.pbo is not None and 0.0 <= report.pbo <= 1.0
    assert report.pbo_detail["n_aligned_trials"] == 300
    json.dumps(report.to_dict(), allow_nan=False)


def test_strong_signal_with_few_trials_is_significant(db: Path) -> None:
    study = Study.open("signal", path=db)
    study.record(_noise(1, 500, mean=0.002), config={"v": "real"}, label="real")
    for seed in (2, 3):
        study.record(_noise(seed, 500), config={"v": seed}, label=f"noise{seed}")
    report = study.report()
    assert report.verdict == "significant"
    assert report.best["label"] == "real"
    assert report.deflated_sharpe >= 0.95


def test_insufficient_with_one_trial_or_short_series(db: Path) -> None:
    study = Study.open("tiny", path=db)
    assert study.report().verdict == "insufficient"
    study.record(_noise(1, 250, mean=0.01), config=1)
    assert study.report().verdict == "insufficient"
    short = Study.open("short", path=db)
    short.record(_noise(1, 10), config=1)
    short.record(_noise(2, 10), config=2)
    assert short.report().verdict == "insufficient"


def test_every_source_counts_and_duplicates_are_noted(db: Path) -> None:
    study = Study.open("mixed", path=db)
    study.record(_noise(1), config={"a": 1}, source="user")
    study.record(_noise(2), config={"a": 1}, source="agent", kind="agent")
    study.record(_noise(3), config={"a": 2}, source="sweep", kind="sweep")
    report = study.report()
    assert report.n_trials == 3 and report.n_unique_configs == 2
    assert report.by_source == {"user": 1, "agent": 1, "sweep": 1}
    assert any("more than once" in note for note in report.notes)


def test_record_validates_input(db: Path) -> None:
    study = Study.open("bad", path=db)
    with pytest.raises(StudyError, match="at least 2"):
        study.record([0.1], config=1)
    with pytest.raises(StudyError, match="finite"):
        study.record([0.1, float("nan")], config=1)
    with pytest.raises(StudyError, match="kind"):
        study.record([0.1, 0.2], config=1, kind="magic")
    with pytest.raises(StudyError, match="increasing"):
        study.record([0.1, 0.2], config=1, timestamps=[5, 5])
    assert study.n_trials == 0


# ---------------------------------------------------------------------- persistence


def test_trials_persist_across_open_and_processes(db: Path) -> None:
    first = Study.open("persist", path=db, hypothesis="h")
    first.record(_noise(1), config={"x": 1}, label="a", timestamps=list(range(1, 251)))
    again = Study.open("persist", path=db)
    assert again.n_trials == 1
    (trial,) = again.trials()
    assert trial.label == "a" and trial.timestamps[0] == 1 and len(trial.returns) == 250
    code = (
        "import sys; from vietquant.research.study import Study;"
        "s = Study.open('persist', path=sys.argv[1]);"
        "s.record([0.01, -0.02, 0.03], config={'x': 2}, source='agent', kind='agent');"
        "print(s.n_trials)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(db)], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "2"
    assert Study.open("persist", path=db).n_trials == 2
    assert Study.open("persist", path=db).report().hypothesis == "h"
    assert [s["name"] for s in list_studies(db)] == ["persist"]


def test_open_without_create_rejects_unknown(db: Path) -> None:
    with pytest.raises(StudyError, match="no study"):
        Study.open("ghost", path=db, create=False)


# ---------------------------------------------------------------------- PBO


def test_pbo_requires_aligned_trials(db: Path) -> None:
    study = Study.open("align", path=db)
    study.record(_noise(1, 250), config=1)
    report = study.report()
    assert report.pbo is None and "fewer than 2" in report.pbo_reason
    study.record(_noise(2, 300), config=2)  # different length: not aligned
    report = study.report()
    assert report.pbo is None and report.pbo_reason
    assert any("PBO unavailable" in note for note in report.notes)
    study.record(_noise(3, 250), config=3)
    report = study.report()
    assert report.pbo is not None
    assert (
        report.pbo_detail["n_aligned_trials"] == 2 and report.pbo_detail["n_excluded_trials"] == 1
    )


def test_pbo_uses_timestamp_grid_and_flags_short_series(db: Path) -> None:
    study = Study.open("grid", path=db)
    study.record(_noise(1, 100), config=1, timestamps=range(100))
    study.record(_noise(2, 100), config=2, timestamps=range(1, 101))  # same length, other grid
    assert study.report().pbo is None
    short = Study.open("short", path=db)
    short.record(_noise(1, 12), config=1)
    short.record(_noise(2, 12), config=2)
    assert short.report().pbo is None and "too few" in short.report().pbo_reason


def test_cscv_moved_to_stats_and_still_exported_by_rl() -> None:
    from vietquant.rl import cscv as rl_cscv
    from vietquant.rl.validation import cscv as rl_validation_cscv

    assert rl_cscv is cscv is rl_validation_cscv


# ---------------------------------------------------------------------- lockbox


def test_seal_is_idempotent_and_frozen_once_trials_exist(db: Path) -> None:
    study = Study.open("seal", path=db)
    ns = study.seal(date(2020, 3, 1))
    assert ns == int(datetime(2020, 3, 1, tzinfo=UTC).timestamp()) * 10**9
    assert study.seal(datetime(2020, 3, 1, tzinfo=UTC)) == ns
    assert study.seal(ns) == ns
    study.seal(date(2020, 3, 2))  # no trials yet: may still move
    study.record(_noise(1), config=1)
    study.seal(date(2020, 3, 2))
    with pytest.raises(StudyError, match="already sealed"):
        study.seal(date(2020, 3, 3))
    with pytest.raises(StudyError, match="timezone"):
        Study.open("naive", path=db).seal(datetime(2020, 3, 1))


def test_research_view_excludes_lockbox_bars(db: Path) -> None:
    data = _market()
    study = Study.open("view", path=db)
    assert study.research_view(data) is data  # not sealed
    study.seal(date(2020, 3, 1))
    start = study.sealed_start_ns
    view = study.research_view(data)
    assert view.timeline[-1] < start <= data.timeline[-1]
    assert view.timeline == tuple(t for t in data.timeline if t < start)
    assert study.report().lockbox["data_hash_at_research"]


def _evaluate(full: MarketData) -> list[float]:
    return [0.001 * ((i % 5) - 1) for i in range(len(full.timeline))]


def test_lockbox_opens_once_and_force_contaminates(db: Path) -> None:
    data = _market()
    study = Study.open("box", path=db)
    with pytest.raises(StudyError, match="seal"):
        study.open_lockbox(data, _evaluate, config={"k": 1})
    study.seal(date(2020, 3, 1))
    study.research_view(data)
    result = study.open_lockbox(data, _evaluate, config={"k": 1})
    expected = sum(t >= study.sealed_start_ns for t in data.timeline)
    assert result.n_obs == expected and not result.forced
    assert result.config_hash and result.opened_at and result.data_hash
    report = study.report()
    assert report.lockbox["opened"] == 1 and not report.lockbox["contaminated"]
    assert not report.lockbox["data_changed"]
    with pytest.raises(LockboxSpent):
        study.open_lockbox(data, _evaluate, config={"k": 1})
    forced = study.open_lockbox(data, _evaluate, config={"k": 2}, force=True)
    assert forced.forced
    report = study.report()
    assert report.lockbox["contaminated"] and report.lockbox["opened"] == 2
    assert any("CONTAMINATED" in note for note in report.notes)
    json.dumps(report.to_dict(), allow_nan=False)


def test_lockbox_accepts_mapping_and_rejects_misaligned_returns(db: Path) -> None:
    data = _market()
    study = Study.open("map", path=db)
    study.seal(date(2020, 3, 1))
    mapping = {ts: 0.001 * (i % 3 - 1) for i, ts in enumerate(data.timeline)}
    assert study.open_lockbox(data, lambda _full: mapping, config=1).n_obs > 2
    other = Study.open("bad-align", path=db)
    other.seal(date(2020, 3, 1))
    with pytest.raises(StudyError, match="timeline"):
        other.open_lockbox(data, lambda _full: [0.0, 0.1], config=1)
    # a failed evaluation still spends the lockbox
    with pytest.raises(LockboxSpent):
        other.open_lockbox(data, _evaluate, config=1)
    failed = other.report().lockbox["events"][0]
    assert failed["status"] == "failed"


def test_lockbox_data_change_is_visible(db: Path) -> None:
    data = _market()
    study = Study.open("changed", path=db)
    study.seal(date(2020, 3, 1))
    study.research_view(data)
    _, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=120, seed=12
    )
    study.open_lockbox(MarketData.from_bars(bars), _evaluate, config=1)
    report = study.report()
    assert report.lockbox["data_changed"]
    assert any("fingerprints differ" in note for note in report.notes)


def test_trials_touching_lockbox_are_reported(db: Path) -> None:
    study = Study.open("touch", path=db)
    study.seal(100)
    study.record([0.01, -0.01, 0.02], config=1, timestamps=[50, 100, 150])
    study.record([0.01, -0.01, 0.02], config=2, timestamps=[10, 20, 30])
    assert study.report().lockbox["trials_touching_lockbox"] == 1


# ---------------------------------------------------------------------- integrations


def test_sweep_records_every_evaluated_set(db: Path) -> None:
    pytest.importorskip("numpy")
    from vietquant.fast import Panel, sweep

    _, bars = synthetic_universe(
        ["S0", "S1", "S2"], start=datetime(2019, 1, 1, tzinfo=UTC), periods=200, seed=7
    )
    panel = Panel.from_market_data(MarketData.from_bars(bars))
    study = Study.open("sweeps", path=db)
    grid = {"fast": [3, 5, 8], "slow": [20, 30]}
    result = sweep(panel, "sma_crossover", grid, costs_bps=5, study=study)
    assert result.n_trials == 6 and study.n_trials == 6
    sweep(panel, "sma_crossover", {"fast": [4, 6], "slow": [25]}, study=study)
    report = study.report()
    assert report.n_trials == 8 and report.by_source == {"sweep": 8}
    trial = study.trials()[0]
    assert trial.kind == "sweep" and trial.label == "fast=3, slow=20"
    assert trial.config["params"] == {"fast": 3, "slow": 20}
    assert trial.timestamps is not None and len(trial.timestamps) == len(trial.returns) == 199
    assert report.pbo is not None  # all sweep trials share the panel's grid


def test_lab_backtest_records_run_and_sweep(db: Path) -> None:
    from vietquant import lab

    config = {
        "title": "study run",
        "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 200, "seed": 3}},
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        "sweep": {
            "x": {"param": "fast", "values": [3, 5]},
            "y": {"param": "slow", "values": [20, 30]},
        },
    }
    study = Study.open("lab", path=db)
    run = lab.run_backtest_config(deepcopy(config), study=study)
    assert study.n_trials == 5  # 4 grid points + the run itself
    assert {t.source for t in study.trials()} == {"sweep", "user"}
    last = study.trials()[-1]
    assert last.label == "study run" and last.n_obs == len(run.result.equity) - 1
    keyed = deepcopy(config)
    keyed["study"] = {"name": "lab-config", "path": str(db)}
    lab.run_backtest_config(keyed)
    assert Study.open("lab-config", path=db).n_trials == 5
    with pytest.raises(lab.LabConfigError, match="not both"):
        lab.run_backtest_config(keyed, study=study)


def test_lab_runs_on_a_sealed_study_never_see_the_lockbox(db: Path) -> None:
    from vietquant import lab

    config = {
        "data": {
            "synthetic": {
                "symbols": ["AAA", "BBB"],
                "periods": 300,
                "seed": 3,
                "start": "2024-01-01T00:00:00Z",
            }
        },
        "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
        "sweep": {"x": {"param": "fast", "values": [3, 5]}},
    }
    study = Study.open("sealed-lab", path=db)
    seal = study.seal(date(2024, 8, 1))
    run = lab.run_backtest_config(deepcopy(config), study=study)
    assert run.data.timeline[-1] < seal
    assert max(run.result.timestamps) < seal
    assert study.n_trials == 3


def test_record_backtest_derives_returns_from_equity(db: Path) -> None:
    from decimal import Decimal

    class Result:
        equity = (Decimal(100), Decimal(110), Decimal(99), Decimal(99))
        timestamps = (1, 2, 3, 4)

    returns, stamps = equity_returns(Result.equity, Result.timestamps)
    assert returns == pytest.approx([0.1, -0.1, 0.0]) and stamps == [2, 3, 4]
    trial = Study.open("bt", path=db).record_backtest(Result, config={"s": 1}, label="x")
    assert trial.kind == "backtest" and trial.n_obs == 3 and trial.timestamps == (2, 3, 4)


# ---------------------------------------------------------------------- CLI


def _cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    add_study_parser(parser.add_subparsers(dest="command", required=True))
    return run_study(parser.parse_args(argv))


def test_cli_report_json_on_temp_db(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    study = Study.open("cli", path=db, hypothesis="cli hypothesis")
    for seed in range(5):
        study.record(_noise(seed), config={"s": seed}, label=f"t{seed}")
    assert _cli(["study", "--db", str(db), "report", "cli", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_trials"] == 5 and payload["verdict"] in {"significant", "not_significant"}
    assert payload["hypothesis"] == "cli hypothesis"

    assert _cli(["study", "--db", str(db), "list"]) == 0
    assert "cli" in capsys.readouterr().out
    assert _cli(["study", "--db", str(db), "show", "cli", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["trials"]) == 5
    assert _cli(["study", "--db", str(db), "report", "cli"]) == 0
    assert "study cli:" in capsys.readouterr().out
    assert _cli(["study", "--db", str(db), "seal", "cli", "--start", "2020-03-01"]) == 0
    capsys.readouterr()
    assert _cli(["study", "--db", str(db), "seal", "cli", "--start", "2020-04-01"]) == 2
    assert "already sealed" in capsys.readouterr().err
    assert _cli(["study", "--db", str(db), "seal", "fresh", "--start", "2020-03-01"]) == 0
    assert Study.open("fresh", path=db).sealed_start_ns is not None


def test_cli_unknown_study_fails_cleanly(db: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _cli(["study", "--db", str(db), "report", "ghost"]) == 2
    assert "no study" in capsys.readouterr().err
