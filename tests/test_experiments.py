"""Experiment registry: round trip, identity hashing, concurrency, query, reproduce, CLI."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import threading
from copy import deepcopy
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant import lab
from vietquant.cli.exp import add_exp_parser, run_exp
from vietquant.core.domain import Bar
from vietquant.data.bars import MarketData
from vietquant.experiments import (
    ExperimentError,
    ExperimentStore,
    backtest_metrics,
    code_version,
    compare,
    config_hash,
    default_path,
    fingerprint,
    log_backtest,
    log_regime,
    log_rl,
    reproduce,
    search,
    track,
)
from vietquant.tables import Table

CONFIG = {
    "title": "tiny sma",
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 120, "seed": 3}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
}


@pytest.fixture
def store(tmp_path: Path) -> ExperimentStore:
    return ExperimentStore(tmp_path / "runs.db")


def test_track_round_trip_and_wal(store: ExperimentStore, tmp_path: Path) -> None:
    artifact = tmp_path / "out.txt"
    artifact.write_text("hello")
    with track(
        "ml", {"model": "ridge", "alpha": 1.0}, name="r1", tags=["a", "b"], store=store
    ) as r:
        assert store.get(r.id).status == "running"
        r.log_params(window=20)
        r.log_metrics(ic=0.05, hit=0.52)
        r.set_data(Table({"x": [1, 2]}))
        entry = r.log_artifact(artifact)
    run = store.get(r.id)
    assert (run.kind, run.name, run.status, run.tags) == ("ml", "r1", "ok", ("a", "b"))
    assert run.config == {"alpha": 1.0, "model": "ridge"}
    assert run.params == {"window": 20}
    assert run.metrics == {"ic": 0.05, "hit": 0.52}
    assert run.duration_s is not None and run.duration_s >= 0
    assert run.config_hash == config_hash({"alpha": 1.0, "model": "ridge"})
    assert run.artifacts[0]["sha256"] == entry["sha256"] and run.artifacts[0]["bytes"] == 5
    assert store.get(r.id[:6]).id == r.id  # unique prefix
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_failed_run_is_recorded_and_reraised(store: ExperimentStore) -> None:
    with pytest.raises(RuntimeError, match="boom"), track("custom", {}, store=store) as r:
        raise RuntimeError("boom")
    run = store.get(r.id)
    assert run.status == "failed" and "RuntimeError: boom" in run.error
    with pytest.raises(ExperimentError, match="only 'ok'"):
        reproduce(r.id, store=store)


def test_rejects_bad_input(store: ExperimentStore, tmp_path: Path) -> None:
    with pytest.raises(ExperimentError, match="kind"):
        store.create("nonsense", {})
    with pytest.raises(ExperimentError, match="JSON"):
        store.create("custom", {"bad": object()})
    with pytest.raises(ExperimentError, match="JSON"):
        store.create("custom", {"x": float("nan")})
    with track("custom", {}, store=store) as r:
        with pytest.raises(ExperimentError, match="'sharpe' must be finite"):
            r.log_metrics(sharpe=float("nan"))
        with pytest.raises(ExperimentError, match="'sharpe' must be a number"):
            r.log_metrics(sharpe="high")  # type: ignore[arg-type]
        with pytest.raises(ExperimentError, match="not a file"):
            r.log_artifact(tmp_path / "missing")
    with pytest.raises(ExperimentError, match="unknown run id"):
        store.get("abcdef")
    with pytest.raises(ExperimentError, match="invalid run id"):
        store.get("../etc")


def test_fingerprints_preserve_field_and_input_boundaries() -> None:
    def data(close: int, volume: int) -> MarketData:
        bar = Bar("A", 1, Decimal(100), Decimal(200), Decimal(1), Decimal(close), Decimal(volume))
        return MarketData.from_bars([bar])

    assert fingerprint(data(12, 34)) != fingerprint(data(123, 4))
    assert fingerprint(data(12, 34)) == fingerprint(data(12, 34))
    assert fingerprint(b"one\x00bytestwo") != fingerprint(b"one", b"two")
    assert fingerprint(b'one\x00json"two"') != fingerprint(b"one", "two")
    assert fingerprint(b"a") == fingerprint(bytearray(b"a"))
    assert fingerprint(Table({"x|[1]|y": [2]})) != fingerprint(Table({"x": [1], "y": [2]}))
    day = date(2026, 1, 1)
    assert fingerprint(Table({"t": [day]})) != fingerprint(Table({"t": [day.isoformat()]}))
    with pytest.raises(ExperimentError, match="JSON-serialisable"):
        fingerprint(Table({"value": [float("nan")]}))


def test_equal_numbers_hash_alike_whatever_their_written_form() -> None:
    # A CSV writes volume 1000 and a close of 12.30; its Parquet copy reads back 1000.0 or 1E+3
    # and 12.3.  The bars are the same, so the fingerprint is too.
    def data(close: str, volume: str) -> MarketData:
        bar = Bar(
            "A", 1, Decimal("12"), Decimal("13"), Decimal("11"), Decimal(close), Decimal(volume)
        )
        return MarketData.from_bars([bar])

    same = {
        fingerprint(data(c, v))
        for c in ("12.30", "12.3", "1.23E+1")
        for v in ("1000", "1000.0", "1E+3")
    }
    assert len(same) == 1
    assert fingerprint(data("12.3", "1000")) != fingerprint(data("12.3", "1001"))
    assert fingerprint(data("12.3", "0.00")) == fingerprint(data("12.3", "-0"))
    assert fingerprint(data("12.3", "1000")) != fingerprint(data("12.30000001", "1000"))
    assert fingerprint(Table({"v": [1000, 2]})) == fingerprint(Table({"v": [1000.0, 2.0]}))
    assert fingerprint(Table({"v": [1000.5]})) != fingerprint(Table({"v": [1000]}))


def test_hashing_and_fingerprints(tmp_path: Path) -> None:
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})
    t = Table({"x": [1.0, 2.0], "s": ["a", "b"]})
    assert fingerprint(t) == fingerprint(Table({"x": [1.0, 2.0], "s": ["a", "b"]}))
    assert fingerprint(t) != fingerprint(Table({"x": [1.0, 2.5], "s": ["a", "b"]}))
    assert fingerprint() == ""
    path = tmp_path / "d.csv"
    path.write_text("a,b\n1,2\n")
    before = fingerprint(path)
    path.write_text("a,b\n1,3\n")
    assert fingerprint(path) != before
    assert fingerprint(1, 2) != fingerprint(2, 1)
    with pytest.raises(ExperimentError, match="not a file"):
        fingerprint(tmp_path / "nope.csv")
    assert code_version().startswith(("0.", "0+source"))


def test_code_version_names_a_commit_only_for_its_own_checkout(tmp_path: Path) -> None:
    from vietquant.experiments.registry import _git_suffix

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "repo"
    own = repo / "src" / "vietquant"
    own.mkdir(parents=True)
    (own / "x.py").write_text("x = 1\n")
    # a wheel installed in a virtual environment inside an unrelated repository
    foreign = repo / ".venv" / "lib" / "site-packages" / "vietquant"
    foreign.mkdir(parents=True)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "init"]):
        subprocess.run([*git, *args], cwd=repo, check=True, capture_output=True)
    head = ["git", "rev-parse", "--short=12", "HEAD"]
    sha = subprocess.run(head, cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    assert _git_suffix(own.resolve()) == f"+g{sha}"
    assert _git_suffix(foreign.resolve()) == ""
    (own / "x.py").write_text("x = 2\n")
    assert _git_suffix(own.resolve()) == f"+g{sha}.dirty"


def test_concurrent_writers(store: ExperimentStore) -> None:
    errors: list[BaseException] = []
    ids: list[str] = []
    guard = threading.Lock()

    def worker(n: int) -> None:
        try:
            for k in range(8):
                with track("custom", {"n": n, "k": k}, store=store) as r:
                    r.log_metrics(value=float(n * 100 + k))
                with guard:
                    ids.append(r.id)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    runs = store.runs()
    assert len(runs) == 64 == len(set(ids))
    assert all(r.status == "ok" for r in runs)
    assert sorted(r.metrics["value"] for r in runs) == sorted(
        float(n * 100 + k) for n in range(8) for k in range(8)
    )


def test_search_and_compare(store: ExperimentStore) -> None:
    for name, sharpe, tags in (("a", 0.5, ["x"]), ("b", 1.5, ["x", "y"]), ("c", 2.5, [])):
        with track(
            "backtest", {"n": name}, name=name, tags=tags, params={"fast": 5}, store=store
        ) as r:
            r.log_metrics(sharpe=sharpe)
    with track("ml", {"n": "z"}, name="ZZ-model", store=store) as r:
        r.log_metrics(ic=0.1)
    assert [x.name for x in search({"kind": "ml"}, store=store)] == ["ZZ-model"]
    assert {x.name for x in search({"metrics": ["sharpe>1"]}, store=store)} == {"b", "c"}
    assert {x.name for x in search({"metrics": ["sharpe>1", "sharpe<2"]}, store=store)} == {"b"}
    assert {x.name for x in search({"tag": ["x", "y"]}, store=store)} == {"b"}
    assert [x.name for x in search({"name": "zz"}, store=store)] == ["ZZ-model"]
    assert len(search({"kind": "backtest"}, store=store, limit=2)) == 2
    assert search({"params": {"fast": 6}}, store=store) == []
    assert search({"since": "2999-01-01"}, store=store) == []
    with pytest.raises(ExperimentError, match="unknown search filter"):
        search({"colour": "red"}, store=store)
    with pytest.raises(ExperimentError, match="sharpe>1"):
        search({"metrics": ["sharpe is big"]}, store=store)

    a, b = (x.id for x in search({"name": "a"}, store=store) + search({"name": "b"}, store=store))
    table = compare([a, b], store=store)
    rows = {row["field"]: row for row in table.rows()}
    assert rows["metric.sharpe"][a] == 0.5 and rows["metric.sharpe"][b] == 1.5
    assert rows["metric.sharpe"]["delta"] == pytest.approx(1.0)
    assert rows["param.fast"][a] == 5
    with pytest.raises(ExperimentError, match="distinct"):
        compare([a, a], store=store)


def test_log_backtest_metrics_and_reproduce(store: ExperimentStore) -> None:
    run = lab.run_backtest_config(deepcopy(CONFIG))
    logged = log_backtest(run, CONFIG, tags=["demo"], store=store)
    assert logged.kind == "backtest" and logged.name == "tiny sma"
    assert logged.status == "ok" and logged.duration_s is None  # run time unknown unless passed
    assert logged.metrics["sharpe"] == run.summary["performance"]["sharpe"]
    assert logged.metrics["trade_trades"] == run.summary["trading"]["trades"]
    assert logged.params["strategy.fast"] == 5
    assert logged.data_fingerprint == fingerprint(run.data)
    assert set(logged.metrics) == set(backtest_metrics(run.summary))

    report = reproduce(logged.id, store=store)
    assert report.ok and report.compared == len(logged.metrics)
    assert report.config_hash_match and report.data_match is True
    assert len(store.runs()) == 1  # reproduce does not log


def test_reproduce_detects_changed_metric(store: ExperimentStore) -> None:
    run = lab.run_backtest_config(deepcopy(CONFIG))
    logged = log_backtest(run, CONFIG, store=store)
    with sqlite3.connect(store.path) as conn:
        metrics = dict(logged.metrics, sharpe=logged.metrics["sharpe"] + 0.25)
        conn.execute("UPDATE runs SET metrics = ? WHERE id = ?", (json.dumps(metrics), logged.id))
    report = reproduce(logged.id, store=store)
    assert not report.ok
    assert [d.metric for d in report.differences] == ["sharpe"]
    assert report.differences[0].stored == pytest.approx(logged.metrics["sharpe"] + 0.25)
    assert report.differences[0].rerun == pytest.approx(logged.metrics["sharpe"])

    changed = deepcopy(CONFIG)
    changed["strategy"]["params"]["fast"] = 8
    store.update(logged.id, metrics=logged.metrics)  # restore
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE runs SET config = ? WHERE id = ?", (json.dumps(changed), logged.id))
    drifted = reproduce(logged.id, store=store)
    assert not drifted.ok and not drifted.config_hash_match
    with pytest.raises(ExperimentError, match="cannot reproduce"):
        with track("ml", {}, store=store) as r:
            pass
        reproduce(r.id, store=store)


def test_log_rl_and_regime(store: ExperimentStore) -> None:
    from vietquant.regimes.study import DEMO_REGIME_STUDY, run_regime_study
    from vietquant.rl.experiment import run_rl_experiment

    rl_config = {
        "seed": 1,
        "env": {
            "id": "vietquant/Trading-v0",
            "config": {
                "data": {"synthetic": {"symbols": ["SYN"], "periods": 300, "seed": 3}},
                "features": ["returns:1", "rsi:14"],
                "episode_length": 20,
                "random_start": True,
            },
        },
        "split": {"train_end": "2019-10-01T00:00:00Z"},
        "agent": {"name": "q_learning", "params": {"bins": 3}},
        "train": {"episodes": 6, "eval_every": 3, "eval_episodes": 2},
        "evaluate": {"episodes": 3, "n_boot": 100},
    }
    rl = log_rl(run_rl_experiment(rl_config), rl_config, store=store)
    assert rl.kind == "rl" and rl.params["agent"] == "q_learning"
    assert any(k.startswith("test.policies.agent") for k in rl.metrics)
    assert "train.episodes" in rl.metrics and rl.metrics["train.episodes"] == 6
    assert reproduce(rl.id, store=store).ok

    keep = ("title", "symbol", "seed", "spec", "acf", "indicators")
    config = {k: deepcopy(v) for k, v in DEMO_REGIME_STUDY.items() if k in keep}
    config["data"] = {"synthetic": {"symbols": ["IDX"], "periods": 800, "seed": 21}}
    study = run_regime_study(config)
    reg = log_regime(study, config, store=store)
    assert reg.kind == "regime" and reg.metrics["bars"] == 800
    assert any(k.startswith("regimes.share.") for k in reg.metrics)
    assert reproduce(reg.id, store=store).ok


def _write_bars(path: Path, seed: int, days: int) -> None:
    import random
    from datetime import UTC, datetime, timedelta

    rng, price, start = random.Random(seed), 100.0, datetime(2020, 1, 1, 7, 45, tzinfo=UTC)
    lines = ["symbol,timestamp,open,high,low,close,volume"]
    for i in range(days):
        close = price * (1 + rng.gauss(0, 0.01))
        high, low = max(price, close) * 1.001, min(price, close) * 0.999
        stamp = (start + timedelta(days=i)).isoformat()
        lines.append(f"SYN,{stamp},{price:.4f},{high:.4f},{low:.4f},{close:.4f},1000")
        price = close
    path.write_text("\n".join(lines) + "\n")


REGIME_CSV = {
    "title": "regimes on a csv",
    "data": {"csv": "bars.csv"},
    "symbol": "SYN",
    "seed": 1,
    "spec": {"vol_window": 20, "dir_window": 20, "percentile_window": 60},
}


def test_regime_and_rl_fingerprints_cover_the_bars_they_read(
    store: ExperimentStore, tmp_path: Path
) -> None:
    from vietquant.regimes.study import run_regime_study
    from vietquant.rl.experiment import run_rl_experiment

    bars = tmp_path / "bars.csv"
    _write_bars(bars, seed=1, days=400)
    reg = log_regime(
        run_regime_study(REGIME_CSV, base_dir=tmp_path), REGIME_CSV, base_dir=tmp_path, store=store
    )
    rl_config = {
        "seed": 1,
        "env": {
            "id": "vietquant/Trading-v0",
            "config": {
                "data": {"csv": "bars.csv"},
                "features": ["returns:1"],
                "episode_length": 20,
                "random_start": True,
            },
        },
        "split": {"train_end": "2020-10-01T00:00:00Z"},
        "agent": {"name": "q_learning", "params": {"bins": 3}},
        "train": {"episodes": 4, "eval_every": 2, "eval_episodes": 2},
        "evaluate": {"episodes": 2, "n_boot": 100},
    }
    rl = log_rl(
        run_rl_experiment(rl_config, base_dir=tmp_path), rl_config, base_dir=tmp_path, store=store
    )
    for run in (reg, rl):
        same = reproduce(run.id, store=store)
        assert same.ok and same.data_match is True

    _write_bars(bars, seed=2, days=400)  # same file name and settings, other prices
    for run in (reg, rl):
        changed = reproduce(run.id, store=store)
        assert changed.config_hash_match and changed.data_match is False


def test_reproduce_cannot_compare_a_fingerprint_of_the_data_settings(
    store: ExperimentStore, tmp_path: Path
) -> None:
    from vietquant.regimes.study import run_regime_study

    _write_bars(tmp_path / "bars.csv", seed=1, days=400)
    reg = log_regime(
        run_regime_study(REGIME_CSV, base_dir=tmp_path), REGIME_CSV, base_dir=tmp_path, store=store
    )
    # what older versions stored: the hash of {"csv": "bars.csv"}, the same for any prices
    store.update(reg.id, data_fingerprint=fingerprint(REGIME_CSV["data"]))
    report = reproduce(reg.id, store=store)
    assert report.ok and report.data_match is None
    assert report.data_note.startswith("unknown") and report.to_dict()["data_match"] is None


RL_TRAIN = {"episodes": 2, "eval_every": 1, "eval_episodes": 2}
RL_EVALUATE = {"episodes": 2, "n_boot": 100}
BAR_EPISODES = {"episode_length": 20, "random_start": True}


def test_regime_and_rl_fingerprints_hash_the_bars_of_the_run_from_one_fetch(
    store: ExperimentStore,
) -> None:
    from datetime import UTC, datetime

    from vietquant import plugins
    from vietquant.data.bars import synthetic_universe
    from vietquant.regimes.study import run_regime_study
    from vietquant.rl.experiment import run_rl_experiment

    fetched: list[MarketData] = []

    def live_feed(params: object) -> MarketData:  # a vendor whose last bar is still forming
        start = datetime(2020, 1, 1, tzinfo=UTC)
        _, bars = synthetic_universe(["SYN"], start=start, periods=400, seed=len(fetched))
        fetched.append(MarketData.from_bars(bars))
        return fetched[-1]

    source = {"source": {"name": "test_live_feed"}}
    regime_config = {**REGIME_CSV, "data": source}
    rl_config = {
        "env": {"id": "vietquant/Trading-v0", "config": {"data": source, **BAR_EPISODES}},
        "split": {"train_end": "2020-10-01T00:00:00Z"},
        "agent": {"name": "q_learning", "params": {"bins": 3}},
        "train": RL_TRAIN,
        "evaluate": RL_EVALUATE,
    }
    plugins.data_sources.register("test_live_feed", live_feed)
    try:
        reg = log_regime(run_regime_study(regime_config), regime_config, store=store)
        rl = log_rl(run_rl_experiment(rl_config), rl_config, store=store)
        assert len(fetched) == 2  # one fetch per run, none to log it
        assert reg.data_fingerprint == fingerprint(fetched[0])
        assert rl.data_fingerprint == fingerprint(rl_config["env"], fingerprint(fetched[1]))
        for run in (reg, rl):  # every later fetch gives other bars
            assert reproduce(run.id, store=store).data_match is False
    finally:
        plugins.data_sources.unregister("test_live_feed")


def test_rl_fingerprints_cover_the_lake_window_and_the_recordings_read(
    store: ExperimentStore, tmp_path: Path
) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    from datetime import UTC, datetime

    from vietquant.data.bars import synthetic_universe
    from vietquant.lake import Lake
    from vietquant.rl.experiment import run_rl_experiment
    from vietquant.runtime.recorder import JsonlSink
    from vietquant.runtime.replay import bar_events

    def bars(year: int, periods: int, seed: int) -> list[Bar]:
        start = datetime(year, 1, 1, tzinfo=UTC)
        return synthetic_universe(["AAA"], start=start, periods=periods, seed=seed)[1]

    def config(env_config: dict[str, object]) -> dict[str, object]:
        return {
            "env": {
                "id": "vietquant/RuntimeTrading-v0",
                "config": {**env_config, "interval": "1d"},
            },
            "agent": {"name": "linear_q"},
            "train": RL_TRAIN,
            "evaluate": RL_EVALUATE,
        }

    lake = Lake(tmp_path / "lake")
    lake.write_bars(MarketData.from_bars(bars(2020, 300, 1)), venue="SIM", interval="1d")
    window = config(
        {
            "lake": {
                "root": str(tmp_path / "lake"),
                "instruments": ["SIM:AAA"],
                "start": "2020-01-01T00:00:00+00:00",
                "end": "2020-10-01T00:00:00+00:00",
            }
        }
    )
    sink = JsonlSink(tmp_path / "recordings")
    for event in bar_events(bars(2020, 300, 1), venue="SIM", interval="1d"):
        sink.write(event)
    sink.close()
    replay = config(
        {"node": {"replay": {"files": [str(tmp_path / "recordings")]}}, "instrument": "SIM:AAA"}
    )
    lake_run, replay_run = [log_rl(run_rl_experiment(c), c, store=store) for c in (window, replay)]

    lake.write_bars(MarketData.from_bars(bars(2024, 50, 2)), venue="SIM", interval="1d")
    (tmp_path / "recordings" / ".DS_Store").write_bytes(b"x")  # not a recording
    for run in (lake_run, replay_run):  # neither is data the run reads
        report = reproduce(run.id, store=store)
        assert report.ok and report.data_match is True

    lake.write_bars(MarketData.from_bars(bars(2020, 300, 3)), venue="SIM", interval="1d")
    assert reproduce(lake_run.id, store=store).data_match is False  # other bars in the window


@pytest.mark.parametrize(
    "setup",
    [
        {
            "env": {"id": "vietquant/Trading-v0", "config": {"data": None, **BAR_EPISODES}},
            "split": {"train_end": "2022-01-01T00:00:00Z"},
        },
        {"env": {"id": "vietquant/RuntimeTrading-v0", "config": {"node": None}}},
    ],
)
def test_rl_runs_with_a_null_data_or_node_log_and_reproduce(
    store: ExperimentStore, setup: dict[str, object]
) -> None:
    from vietquant.rl.experiment import run_rl_experiment

    config = {**setup, "agent": {"name": "linear_q"}, "train": RL_TRAIN, "evaluate": RL_EVALUATE}
    report = reproduce(log_rl(run_rl_experiment(config), config, store=store).id, store=store)
    assert report.ok and report.data_match is True


def test_concurrent_tag_appends_keep_every_tag(store: ExperimentStore, tmp_path: Path) -> None:
    from vietquant.experiments.registry import Tracker

    artifact = tmp_path / "a.txt"
    artifact.write_text("x")
    with track("custom", {"a": 1}, store=store) as t:
        run_id = t.id

    def worker(prefix: str) -> None:
        tracker = Tracker(ExperimentStore(store.path), run_id)  # a store per thread, one file
        for i in range(40):
            tracker.add_tags(f"{prefix}{i}")
            tracker.log_artifact(artifact, name=f"{prefix}{i}")

    threads = [threading.Thread(target=worker, args=(p,)) for p in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    run = store.get(run_id)
    assert len(run.tags) == 80 and len(run.artifacts) == 80


def test_invalid_search_and_tolerance_raise_registry_errors(store: ExperimentStore) -> None:
    with track("backtest", {"n": 1}, store=store) as r:
        r.log_metrics(sharpe=1.0)
    assert [x.id for x in search({"metrics": ["sharpe>=1e0"]}, store=store)] == [r.id]
    with pytest.raises(ExperimentError, match="sharpe>1"):
        search({"metrics": ["sharpe>1.2.3"]}, store=store)
    run = lab.run_backtest_config(deepcopy(CONFIG))
    logged = log_backtest(run, CONFIG, store=store)
    with pytest.raises(ExperimentError, match="non-negative"):
        reproduce(logged.id, store=store, rel_tol=-1e-9)


def test_cli_read_commands_refuse_a_missing_registry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "typo.db"
    for argv in (["ls"], ["show", "abc123"], ["reproduce", "abc123"], ["rm", "abc123"]):
        assert _cli("--db", str(missing), *argv) == 2
        assert f"no experiment registry at {missing}" in capsys.readouterr().err
    assert not missing.exists()


def test_cli_reproduce_rejects_a_negative_tolerance(
    store: ExperimentStore, capsys: pytest.CaptureFixture[str]
) -> None:
    logged = log_backtest(lab.run_backtest_config(deepcopy(CONFIG)), CONFIG, store=store)
    assert _cli("--db", str(store.path), "reproduce", logged.id, "--rel-tol", "-1") == 2
    assert "non-negative" in capsys.readouterr().err


def test_default_path_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("VIETQUANT_EXPERIMENTS", str(tmp_path / "x" / "e.db"))
    assert default_path() == tmp_path / "x" / "e.db"
    with track("custom", {"a": 1}) as r:
        r.log_metrics(v=1.0)
    assert (tmp_path / "x" / "e.db").exists()


def _cli(*argv: str) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    add_exp_parser(parser.add_subparsers(dest="command", required=True))
    return run_exp(parser.parse_args(["exp", *argv]))


def test_cli_session(store: ExperimentStore, capsys: pytest.CaptureFixture[str]) -> None:
    run = lab.run_backtest_config(deepcopy(CONFIG))
    one = log_backtest(run, CONFIG, tags=["demo"], store=store)
    db = ["--db", str(store.path)]
    assert _cli(*db, "ls") == 0
    out = capsys.readouterr().out
    assert one.id in out and "tiny sma" in out and "backtest" in out
    assert _cli(*db, "ls", "--kind", "ml") == 0
    assert "no runs" in capsys.readouterr().out
    assert _cli(*db, "show", one.id[:6]) == 0
    assert "strategy.fast = 5" in capsys.readouterr().out
    assert _cli(*db, "show", one.id, "--json") == 0
    assert json.loads(capsys.readouterr().out)["id"] == one.id
    two = log_backtest(run, CONFIG, name="again", store=store)
    assert _cli(*db, "compare", one.id, two.id) == 0
    assert "metric.sharpe" in capsys.readouterr().out
    assert _cli(*db, "reproduce", one.id) == 0
    assert "REPRODUCED" in capsys.readouterr().out
    assert _cli(*db, "rm", one.id) == 0
    assert [r.id for r in store.runs()] == [two.id]
    assert _cli(*db, "show", one.id) == 2
    assert "vietquant: error: unknown run id" in capsys.readouterr().err
