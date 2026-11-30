"""Security audit M2: the desktop app must contain every file a config can name, not only
``data.csv``, and never echo file contents back."""

from __future__ import annotations

import http.client
import json

import pytest

from vietquant.app.server import AppServer

HEADERS = {"Content-Type": "application/json", "X-VietQuant": "1"}
OUTSIDE = "/etc/hosts"
SECRET = "TOP-SECRET-MARKER-4711"
LAB = {
    "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 120, "seed": 3}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("app-attack")
    workspace = root / "ws"
    workspace.mkdir()
    secret = root / "secret.txt"
    secret.write_text(SECRET + "\n")
    app = AppServer(port=0, workspace=workspace).start()
    yield app, root, secret
    app.shutdown()


def post(app, path, body):
    host, port = app._httpd.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=120)
    try:
        conn.request("POST", path, body=json.dumps(body).encode(), headers=HEADERS)
        response = conn.getresponse()
        return response.status, response.read().decode()
    finally:
        conn.close()


def leak(secret):
    return f"SELECT error(content) FROM read_text('{secret}')"


def test_m2_backtest_rejects_sql_and_never_leaks(world):
    app, _, secret = world
    status, raw = post(app, "/api/backtest", {**LAB, "data": {"sql": {"query": leak(secret)}}})
    assert status == 400, raw
    assert SECRET not in raw


def test_m2_backtest_rejects_detail_bars_sql(world):
    app, _, secret = world
    cfg = {**LAB, "execution": {"detail": {"bars": {"sql": {"query": leak(secret)}}}}}
    status, raw = post(app, "/api/backtest", cfg)
    assert status == 400, raw
    assert SECRET not in raw


@pytest.mark.parametrize("key", ["corporate_actions", "statuses"])
def test_m2_backtest_contains_path_sections(world, key):
    app, _, _ = world
    status, raw = post(app, "/api/backtest", {**LAB, key: {"path": OUTSIDE}})
    assert status == 400, raw
    assert "workspace" in raw


def test_m2_backtest_forbids_study_and_does_not_create_files(world):
    app, root, _ = world
    target = root / "made" / "s.db"
    status, raw = post(app, "/api/backtest", {**LAB, "study": {"name": "x", "path": str(target)}})
    assert status == 400, raw
    assert not target.parent.exists()


def test_m2_backtest_forbids_macro_store(world):
    app, root, _ = world
    macro = {"store": str(root / "m.sqlite"), "series": [{"name": "a", "series": "b"}]}
    status, raw = post(app, "/api/backtest", {**LAB, "macro": macro})
    assert status == 400, raw


def test_m2_nested_strategy_file_param_is_contained(world):
    app, _, _ = world
    nested = {
        "name": "macro_filter",
        "params": {
            "inner": {"name": "ml_signal", "params": {"predictions_file": OUTSIDE}},
            "condition": {"series": "x", "op": ">", "value": 0},
        },
    }
    status, raw = post(app, "/api/backtest", {**LAB, "strategy": nested})
    assert status == 400, raw
    assert "workspace" in raw


def test_m2_regime_study_and_rl_contain_files(world):
    app, _, secret = world
    regime = {
        "data": {"sql": {"query": leak(secret)}},
        "strategies": {"a": {"name": "sma_crossover", "params": {}, "allow": ["x"]}},
    }
    status, raw = post(app, "/api/regime-study", regime)
    assert status == 400 and SECRET not in raw, raw
    rl = {"env": {"id": "vietquant/Trading-v0", "config": {"data": {"parquet": OUTSIDE}}}}
    status, raw = post(app, "/api/rl-experiment", rl)
    assert status == 400 and SECRET not in raw, raw


@pytest.mark.parametrize(
    "space",
    [
        {"execution.detail.bars.sql.query": ["SELECT 1"]},
        {"predictions_file": [OUTSIDE]},
        {"corporate_actions.path": [OUTSIDE]},
        {"study.path": ["/tmp/x"]},
        {"params": {"fast": [3, 4]}, "derived": {"statuses.path": "'/etc/hosts'"}},
    ],
)
def test_m2_optimize_space_is_an_allowlist(world, space):
    app, _, _ = world
    status, raw = post(app, "/api/optimize", {"config": LAB, "space": space, "trials": 2})
    assert status == 400, raw


def test_m2_optimize_rechecks_each_trial_spec(world):
    app, _, secret = world
    space = {"execution": [{"detail": {"bars": {"sql": {"query": leak(secret)}}}}]}
    status, raw = post(app, "/api/optimize", {"config": LAB, "space": space, "trials": 2})
    assert SECRET not in raw
    assert status == 400, raw
