"""Security audit H1/H4: the API server must not read, create or leak files outside its workspace
through search spaces, nested strategies, ``study``/``macro`` blocks or SQL data forms."""

from __future__ import annotations

import http.client
import json
import os

import pytest

from vietquant.server import BackgroundServer, ServerConfig, TokenStore, hash_token

TRADER = "attack-trader-token"
TOKENS = f"alice:trader:{hash_token(TRADER)}"
SYMS = ["AAA", "BBB", "CCC"]
LAB = {
    "data": {"synthetic": {"symbols": SYMS, "periods": 150, "seed": 3}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "costs": {"commission_bps": "5"},
}
OUTSIDE = "/etc/hosts"  # exists, outside any workspace; never /dev/zero (unbounded read)
SECRET = "TOP-SECRET-MARKER-4711"
LEAK_SQL = "SELECT error(content) FROM read_text('{path}')"


def call(srv, method, path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=120)
    try:
        headers = {"Authorization": f"Bearer {TRADER}"}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        raw = response.read()
        return response.status, json.loads(raw) if raw else None
    finally:
        conn.close()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("attack")
    workspace = root / "workspace"
    workspace.mkdir()
    secret = root / "secret.txt"
    secret.write_text(SECRET + "\n")
    config = ServerConfig(
        port=0,
        tokens=TokenStore.parse(TOKENS),
        rate_per_minute=100_000,
        workspace=str(workspace),
        max_trials=6,
        max_workers=2,
    )
    with BackgroundServer(config) as running:
        yield running, workspace, secret, root


def _text(body) -> str:
    return json.dumps(body)


SEARCH_NAMES = [
    "execution.detail.bars.sql.query",
    "execution.detail.bars.csv",
    "predictions_file",
    "strategy.params.inner.params.predictions_file",
    "corporate_actions.path",
    "statuses.path",
    "study.path",
    "macro.store",
    "sweep.x.param",
]


@pytest.mark.parametrize("name", SEARCH_NAMES)
@pytest.mark.parametrize("route", ["/optimize", "/walk-forward"])
def test_h1_search_space_cannot_name_file_bearing_paths(world, name, route):
    srv, _, secret, _ = world
    body = {
        "config": LAB,
        "space": {name: [LEAK_SQL.format(path=secret), "x.csv"]},
        "n_trials": 1,
    }
    if route == "/walk-forward":
        body["splitter"] = {"train": 70, "test": 40}
    status, reply = call(srv, "POST", route, body)
    assert status == 400, reply
    assert SECRET not in _text(reply)


def test_h1_derived_keys_are_checked(world):
    srv, _, secret, _ = world
    body = {
        "config": LAB,
        "space": {
            "params": {"fast": {"type": "int", "low": 3, "high": 8}},
            "derived": {"execution.detail.bars.sql.query": f"'{LEAK_SQL.format(path=secret)}'"},
        },
        "n_trials": 1,
    }
    status, reply = call(srv, "POST", "/optimize", body)
    assert status == 400, reply
    assert SECRET not in _text(reply)


def test_h1_post_apply_guard_catches_file_bearing_choice_values(world):
    """A choice *value* that is a dict smuggling a file key under an allowed name."""
    srv, _, secret, _ = world
    body = {
        "config": LAB,
        "space": {
            "execution": [{"detail": {"bars": {"sql": {"query": LEAK_SQL.format(path=secret)}}}}]
        },
        "n_trials": 1,
    }
    status, reply = call(srv, "POST", "/optimize", body)
    assert SECRET not in _text(reply)
    assert status == 400, reply


def test_h1_sql_error_text_never_reaches_the_client(world):
    srv, _, secret, _ = world
    cfg = {
        **LAB,
        "execution": {"detail": {"bars": {"sql": {"query": LEAK_SQL.format(path=secret)}}}},
    }
    for route, body in (
        ("/backtest", cfg),
        ("/optimize", {"config": cfg, "space": {"fast": [3, 4]}, "n_trials": 1}),
    ):
        status, reply = call(srv, "POST", route, body)
        assert status == 400, reply
        assert SECRET not in _text(reply)


@pytest.mark.parametrize(
    "extra",
    [
        {"study": {"name": "x", "path": "{root}/created/a/b.db"}},
        {"macro": {"store": "{root}/m.sqlite", "series": [{"name": "a", "series": "b"}]}},
        {"analysis": {"risk_free": {"series": "r", "store": "{root}/m.sqlite"}}},
        {
            "analysis": {
                "report_currency": {
                    "currency": "USD",
                    "series": "r",
                    "quote": "X",
                    "store": "{root}/m.sqlite",
                }
            }
        },
        {"sweep": {"x": {"param": "predictions_file", "values": [OUTSIDE]}}},
    ],
)
def test_h4_backtest_forbids_study_macro_and_file_forms(world, extra):
    srv, _, _, root = world
    extra = json.loads(json.dumps(extra).replace("{root}", str(root)))
    status, reply = call(srv, "POST", "/backtest", {**LAB, **extra})
    assert status == 400, reply
    assert not (root / "created").exists()


def test_h4_study_does_not_create_files(world):
    srv, _, _, root = world
    target = root / "created2" / "x.db"
    status, _ = call(srv, "POST", "/backtest", {**LAB, "study": {"name": "x", "path": str(target)}})
    assert status == 400
    assert not target.parent.exists()


NESTED = {
    "name": "macro_filter",
    "params": {
        "inner": {"name": "ml_signal", "params": {"predictions_file": OUTSIDE}},
        "condition": {"series": "x", "op": ">", "value": 0},
    },
}


@pytest.mark.parametrize("route", ["/backtest", "/audit/lookahead"])
def test_h4_nested_strategy_file_params_are_contained(world, route):
    srv, _, _, _ = world
    config = {**LAB, "strategy": NESTED}
    body = config if route == "/backtest" else {"config": config}
    status, reply = call(srv, "POST", route, body)
    assert status == 400, reply
    assert "workspace" in reply["error"]["message"]


def test_h4_regime_study_strategy_params_are_contained(world):
    srv, _, _, _ = world
    body = {
        "data": LAB["data"],
        "strategies": {
            "a": {"name": "ml_signal", "params": {"predictions_file": OUTSIDE}, "allow": ["bull"]}
        },
    }
    status, reply = call(srv, "POST", "/regime-study", body)
    assert status == 400, reply
    assert "workspace" in reply["error"]["message"]


@pytest.mark.parametrize("name", ["a" * 300 + ".csv", "\ud800.csv"], ids=["too-long", "surrogate"])
def test_a_name_no_file_can_have_is_a_bad_request(world, name):
    srv, _, _, _ = world
    status, reply = call(srv, "POST", "/backtest", {**LAB, "data": {"csv": name}})
    assert status == 400, reply
    assert "not found in the workspace" in _text(reply)


def test_h4_symlink_file_param_escape_rejected(world):
    srv, workspace, secret, _ = world
    link = workspace / "link.csv"
    if not link.exists():
        os.symlink(secret, link)
    config = {**LAB, "strategy": {"name": "ml_signal", "params": {"predictions_file": "link.csv"}}}
    status, reply = call(srv, "POST", "/backtest", config)
    assert status == 400, reply
    assert SECRET not in _text(reply)


def test_duckdb_untrusted_mode_has_no_external_access(tmp_path):
    pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    from vietquant.data.io import DataError, _query_arrow, untrusted_sql

    secret = tmp_path / "s.txt"
    secret.write_text(SECRET)
    query = LEAK_SQL.format(path=secret)
    with pytest.raises(DataError) as trusted:
        _query_arrow(query, None, None)
    assert SECRET in str(trusted.value)  # trusted callers keep full DuckDB
    with untrusted_sql():
        with pytest.raises(DataError) as locked:
            _query_arrow(query, None, None)
        assert SECRET not in str(locked.value)
        with pytest.raises(DataError):
            _query_arrow("SELECT 1", tmp_path / "x.db", None)
        with pytest.raises(DataError):
            _query_arrow("SELECT * FROM read_csv('https://example.invalid/x.csv')", None, None)
