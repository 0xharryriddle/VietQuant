"""Experiment registry: round trip, identity hashing, concurrency, query, reproduce, CLI."""

from __future__ import annotations

import json
import sqlite3
import threading
from copy import deepcopy
from pathlib import Path

import pytest

from vietquant import lab
from vietquant.cli.exp import add_exp_parser, run_exp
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
    assert code_version().startswith(("0.", "unknown"))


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
        except BaseException as exc:  # noqa: BLE001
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
