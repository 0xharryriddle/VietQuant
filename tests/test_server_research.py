"""API server research endpoints: auth, strict schemas, sync/async results, limits, OpenAPI."""

from __future__ import annotations

import http.client
import json
import threading

import pytest

from vietquant.server import BackgroundServer, ServerConfig, TokenStore, hash_token

TRADER = "trader-secret-token"
VIEWER = "viewer-secret-token"
TOKENS = f"alice:trader:{hash_token(TRADER)},bob:{hash_token(VIEWER)}"

SYMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
LAB = {
    "data": {"synthetic": {"symbols": SYMS[:3], "periods": 150, "seed": 3}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "costs": {"commission_bps": "5"},
}
SPACE = {
    "fast": {"type": "int", "low": 3, "high": 10},
    "slow": {"type": "int", "low": 15, "high": 30},
}
PRICES = {"synthetic": {"symbols": SYMS[:4], "periods": 160, "seed": 5}}
REQUESTS = {
    "/optimize": {"config": LAB, "space": SPACE, "n_trials": 4, "seed": 1},
    "/walk-forward": {
        "config": LAB,
        "space": SPACE,
        "n_trials": 3,
        "splitter": {"train": 70, "test": 40},
    },
    "/factor/eval": {
        "expression": "Mean($close, 5) / Mean($close, 20) - 1",
        "data": {"synthetic": {"symbols": SYMS[:3], "periods": 80, "seed": 2}},
        "tail": 5,
    },
    "/factor/mine": {
        "data": {"synthetic": {"symbols": SYMS, "periods": 120, "seed": 2}},
        "rounds": 2,
        "batch": 3,
        "seed": 4,
    },
    "/hft": {"data": {"source": "synthetic", "seed": 1, "duration_s": 2}},
    "/portfolio/optimize": {"data": PRICES, "method": "herc"},
    "/audit/lookahead": {"config": LAB, "n_signals": 3, "n_quiet": 1, "min_signals": 1},
}


def call(srv, method, path, body=None, token=TRADER):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=120)
    try:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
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
def srv(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("workspace")
    from vietquant.hft.data import save_csv, synthetic_events

    asset, events = synthetic_events(seed=3, duration_s=2)
    save_csv(events, workspace / "tape.csv", asset)
    from datetime import UTC, datetime

    from vietquant.data.bars import synthetic_universe

    _, bars = synthetic_universe(
        SYMS[:3], start=datetime(2020, 1, 1, tzinfo=UTC), periods=150, seed=3
    )
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for b in bars:
        stamp = datetime.fromtimestamp(b.ts_ns // 10**9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows.append(f"{b.symbol},{stamp},{b.open},{b.high},{b.low},{b.close},{b.volume}")
    (workspace / "bars.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    config = ServerConfig(
        port=0,
        tokens=TokenStore.parse(TOKENS),
        rate_per_minute=100_000,
        workspace=str(workspace),
        max_trials=6,
        max_workers=2,
    )
    with BackgroundServer(config) as running:
        yield running


# ------------------------------------------------------------------------------ auth


@pytest.mark.parametrize("path", sorted(REQUESTS))
def test_auth_is_required(srv, path):
    assert call(srv, "POST", path, REQUESTS[path], token=None)[0] == 401
    assert call(srv, "POST", path, REQUESTS[path], token=VIEWER)[0] == 403


# ------------------------------------------------------------------------------ results


@pytest.mark.parametrize("path", sorted(REQUESTS))
def test_sync_result_carries_evidence(srv, path):
    status, body = call(srv, "POST", path, REQUESTS[path])
    assert status == 200, body
    evidence = body["evidence"]
    assert evidence["endpoint"] == path.lstrip("/")
    assert len(evidence["config_hash"]) == 64
    assert evidence["limits"]["max_trials"] == 6
    again = call(srv, "POST", path, REQUESTS[path])[1]
    assert again["evidence"]["config_hash"] == evidence["config_hash"]
    assert again["result"] == body["result"]  # seeded: deterministic
    if path != "/hft":
        assert len(evidence["data_hash"]) == 64


def test_optimize_result_and_study_evidence(srv):
    body = call(srv, "POST", "/optimize", REQUESTS["/optimize"])[1]
    result = body["result"]
    assert result["n_trials"] == 4 and set(result["best_params"]) == {"fast", "slow"}
    assert len(result["trials"]["score"]) == 4
    assert body["evidence"]["study"]["n_trials"] >= 1


def test_walk_forward_folds(srv):
    result = call(srv, "POST", "/walk-forward", REQUESTS["/walk-forward"])[1]["result"]
    assert result["n_folds"] == len(result["folds"]) >= 2
    assert result["oos_equity"][0] == 1.0


def test_factor_eval_matches_hand_computation(srv):
    request = dict(REQUESTS["/factor/eval"], symbols=["AAA"], tail=3)
    body = call(srv, "POST", "/factor/eval", request)[1]["result"]
    assert body["n_rows"] == 80 and body["columns"] == ["symbol", "ts", "value"]
    from datetime import UTC, datetime

    import vietquant as vq

    _, bars = vq.synthetic_universe(
        SYMS[:3], start=datetime(2020, 1, 1, tzinfo=UTC), periods=80, seed=2
    )
    closes = [float(b.close) for b in bars if b.symbol == "AAA"]
    want = sum(closes[-5:]) / 5 / (sum(closes[-20:]) / 20) - 1
    assert body["tail"]["value"][-1] == pytest.approx(want, rel=1e-9)
    assert body["tail"]["symbol"] == ["AAA"] * 3


def test_factor_mine_counts_every_candidate(srv):
    body = call(srv, "POST", "/factor/mine", REQUESTS["/factor/mine"])[1]
    result = body["result"]
    assert result["n_recorded"] + result["n_invalid"] + result["n_duplicates"] <= 6
    assert body["evidence"]["study"]["n_trials"] == result["n_trials"]


def test_hft_result_is_bounded_and_tape_is_hashed(srv):
    body = call(srv, "POST", "/hft", {"data": {"source": "csv", "path": "tape.csv"}})[1]
    assert body["result"]["n_fills"] >= 0 and "stats" in body["result"]
    assert len(body["evidence"]["tape_sha256"]) == 64


def test_portfolio_methods_give_fully_invested_weights(srv):
    for method, params in (
        ("herc", {}),
        ("nco", {"n_clusters": 2}),
        ("mean_risk", {"measure": "cvar"}),
    ):
        request = {"data": PRICES, "method": method, "params": params, "lookback": 100}
        status, body = call(srv, "POST", "/portfolio/optimize", request)
        assert status == 200, body
        weights = body["result"]["weights"]
        assert set(weights) == set(SYMS[:4])
        assert sum(weights.values()) == pytest.approx(1.0, abs=1e-6)
        assert all(w >= -1e-9 for w in weights.values())


def test_audit_passes_a_causal_strategy(srv):
    result = call(srv, "POST", "/audit/lookahead", REQUESTS["/audit/lookahead"])[1]["result"]
    assert result["status"] in ("pass", "inconclusive") and result["biased_quiet"] == 0


@pytest.mark.parametrize("path", sorted(REQUESTS))
def test_async_job_result_matches_sync(srv, path):
    status, accepted = call(srv, "POST", f"{path}?async=1", REQUESTS[path])
    assert status == 202
    job_id = accepted["job"]["id"]
    for _ in range(600):
        polled = call(srv, "GET", f"/jobs/{job_id}")[1]["job"]
        if polled["state"] in ("done", "failed"):
            break
        threading.Event().wait(0.1)
    assert polled["state"] == "done", polled
    sync = call(srv, "POST", path, REQUESTS[path])[1]
    assert polled["result"]["evidence"]["config_hash"] == sync["evidence"]["config_hash"]
    assert polled["result"]["result"] == sync["result"]


# ------------------------------------------------------------------------------ rejection


def with_(path, **changes):
    body = dict(REQUESTS[path])
    body.update(changes)
    return body


@pytest.mark.parametrize(
    ("path", "body", "text"),
    [
        ("/optimize", with_("/optimize", extra=1), "unknown keys"),
        ("/optimize", {"space": SPACE}, "missing"),
        ("/optimize", with_("/optimize", n_trials="5"), "n_trials"),
        ("/optimize", with_("/optimize", n_trials=True), "n_trials"),
        ("/optimize", with_("/optimize", sampler="nope"), "sampler"),
        ("/optimize", with_("/optimize", space={"data.csv": [1, 2]}), "cannot be searched"),
        ("/optimize", with_("/optimize", space={}), "parameters"),
        ("/optimize", with_("/optimize", config=dict(LAB, study="x")), "study"),
        ("/optimize", with_("/optimize", config=dict(LAB, sweep={})), "sweep"),
        ("/optimize", with_("/optimize", objective="no_such_metric"), ""),
        ("/walk-forward", with_("/walk-forward", splitter={"train": 70}), "missing"),
        (
            "/walk-forward",
            with_("/walk-forward", splitter={"train": 70, "test": 1}),
            "test must be",
        ),
        (
            "/walk-forward",
            with_("/walk-forward", splitter={"train": 20, "test": 2}),
            "folds",
        ),
        ("/factor/eval", with_("/factor/eval", expression=""), "expression"),
        ("/factor/eval", with_("/factor/eval", expression="Nope($close)"), ""),
        ("/factor/eval", with_("/factor/eval", expression="Ref($close, -1)"), ""),
        ("/factor/eval", with_("/factor/eval", engine="cuda"), "engine"),
        ("/factor/eval", with_("/factor/eval", symbols=[]), "symbols"),
        ("/factor/mine", with_("/factor/mine", metric="vibes"), "metric"),
        ("/factor/mine", with_("/factor/mine", holdout=0.9), "holdout"),
        ("/hft", {"data": {"source": "jsonl", "path": "x"}}, "synthetic"),
        ("/hft", {"strategy": {"callable": "os:system"}}, "callable"),
        ("/hft", {"surprise": 1}, "unknown keys"),
        ("/hft", {"data": {"source": "csv", "path": "../x.csv"}}, "relative"),
        ("/hft", {"data": {"source": "csv", "path": "missing.csv"}}, "not found"),
        ("/portfolio/optimize", with_("/portfolio/optimize", method="magic"), "method"),
        ("/portfolio/optimize", with_("/portfolio/optimize", symbols=["AAA"]), "symbols"),
        ("/portfolio/optimize", with_("/portfolio/optimize", symbols=["AAA", "ZZZ"]), "not in"),
        (
            "/portfolio/optimize",
            with_("/portfolio/optimize", constraints={"long_only": True}),
            "mean_risk",
        ),
        (
            "/portfolio/optimize",
            with_("/portfolio/optimize", params={"distance": "kendall"}),
            "distance",
        ),
        ("/audit/lookahead", {"config": dict(LAB, bogus=1)}, "unknown keys"),
        ("/audit/lookahead", {"config": {"data": LAB["data"]}}, "strategy"),
        ("/audit/lookahead", {"config": LAB, "n_signals": 0}, "n_signals"),
    ],
)
def test_invalid_requests_are_client_errors(srv, path, body, text):
    status, answer = call(srv, "POST", path, body)
    assert status == 400, answer
    assert answer["error"]["code"] == "invalid_config" and text in answer["error"]["message"]


def test_non_object_and_bad_json_bodies(srv):
    assert call(srv, "POST", "/optimize", [1, 2])[0] == 400
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=30)
    conn.request(
        "POST",
        "/hft",
        body=b"{not json",
        headers={"Authorization": f"Bearer {TRADER}", "Content-Type": "application/json"},
    )
    assert conn.getresponse().status == 400
    conn.close()


@pytest.mark.parametrize("path", ["/optimize", "/factor/eval", "/portfolio/optimize", "/hft"])
def test_data_is_restricted(srv, path):
    def patched(data):
        if path == "/optimize":
            return with_(path, config=dict(LAB, data=data))
        if path == "/hft":
            return {"data": data}
        return with_(path, data=data)

    for data in (
        {"parquet": "x.parquet"},
        {"sql": {"query": "select 1"}},
        {"csv": "../etc/passwd"},
        {"csv": "/etc/passwd"},
        {"csv": "missing.csv"},
    ):
        status, answer = call(srv, "POST", path, patched(data))
        assert status == 400, (data, answer)
    corp = dict(LAB, corporate_actions={"path": "/etc/passwd"})
    assert call(srv, "POST", "/optimize", with_("/optimize", config=corp))[0] == 400
    assert call(srv, "POST", "/backtest", corp)[0] == 400
    params = {"name": "sma_crossover", "params": {"signals_file": "/etc/passwd"}}
    assert call(srv, "POST", "/audit/lookahead", {"config": dict(LAB, strategy=params)})[0] == 400


@pytest.mark.parametrize("path", ["/optimize", "/walk-forward", "/audit/lookahead"])
def test_searches_read_a_workspace_csv_and_refuse_one_outside(srv, path, tmp_path):
    inside = call(srv, "POST", path, with_(path, config=dict(LAB, data={"csv": "bars.csv"})))
    assert inside[0] == 200, inside[1]
    (tmp_path / "bars.csv").write_text("symbol,timestamp,open,high,low,close,volume\n")
    for name in (str(tmp_path / "bars.csv"), "../bars.csv", "missing.csv"):
        refused = call(srv, "POST", path, with_(path, config=dict(LAB, data={"csv": name})))
        assert refused[0] == 400, (name, refused[1])


# ------------------------------------------------------------------------------ limits


def test_trial_and_size_limits_are_enforced(srv):
    over = call(srv, "POST", "/optimize", with_("/optimize", n_trials=7))
    assert over[0] == 400 and "between 1 and 6" in over[1]["error"]["message"]
    workers = call(srv, "POST", "/optimize", with_("/optimize", workers=3))
    assert workers[0] == 400 and "workers" in workers[1]["error"]["message"]
    assert call(srv, "POST", "/optimize", with_("/optimize", n_trials=6))[0] == 200
    assert call(srv, "POST", "/optimize", with_("/optimize", workers=2))[0] == 200
    mine = call(srv, "POST", "/factor/mine", with_("/factor/mine", rounds=3, batch=3))
    assert mine[0] == 400 and "candidates" in mine[1]["error"]["message"]
    big = {"synthetic": {"symbols": ["A"], "periods": 5001, "seed": 1}}
    assert call(srv, "POST", "/factor/eval", with_("/factor/eval", data=big))[0] == 400
    long_tape = {"data": {"source": "synthetic", "duration_s": 10_000}}
    assert call(srv, "POST", "/hft", long_tape)[0] == 400
    dense = {"data": {"source": "synthetic", "duration_s": 300, "snapshot_interval_ms": 1}}
    assert call(srv, "POST", "/hft", dense)[0] == 400
    many = [f"S{i:02d}" for i in range(31)]
    wide = {"synthetic": {"symbols": many, "periods": 50, "seed": 1}}
    assert (
        call(srv, "POST", "/portfolio/optimize", with_("/portfolio/optimize", data=wide))[0] == 400
    )
    audit = {"config": LAB, "n_signals": 40, "n_quiet": 10}
    assert call(srv, "POST", "/audit/lookahead", audit)[0] == 400


def test_timeout_stops_the_search_and_is_reported(srv):
    request = with_("/optimize", n_trials=6, timeout=0.001)
    status, body = call(srv, "POST", "/optimize", request)
    assert status == 200 and body["result"]["timed_out"] is True
    assert body["result"]["n_trials"] < 6
    over = call(srv, "POST", "/optimize", with_("/optimize", timeout=10_000))
    assert over[0] == 400


def test_queue_limit_applies_to_research_jobs(tmp_path):
    config = ServerConfig(
        port=0, tokens=TokenStore.parse(TOKENS), rate_per_minute=100_000, max_jobs=1, max_queue=0
    )
    with BackgroundServer(config) as small:
        first = call(small, "POST", "/optimize?async=1", REQUESTS["/optimize"])
        second = call(small, "POST", "/optimize?async=1", REQUESTS["/optimize"])
        assert first[0] == 202 and second[0] in (202, 429)


# ------------------------------------------------------------------------------ OpenAPI


def test_openapi_lists_research_endpoints(srv):
    status, spec = call(srv, "GET", "/openapi.json", token=None)
    assert status == 200
    for path in REQUESTS:
        post = spec["paths"][path]["post"]
        assert post["x-vietquant-role"] == "trader"
        assert post["security"] == [{"bearerAuth": []}]
        assert {p["name"] for p in post["parameters"]} == {"async"}
        assert "202" in post["responses"] and "413" in post["responses"]
        assert post["responses"]["200"]["content"]["application/json"]["schema"] == {
            "$ref": "#/components/schemas/ResearchResult"
        }
    assert "ResearchResult" in spec["components"]["schemas"]
    props = spec["paths"]["/optimize"]["post"]["requestBody"]["content"]["application/json"]
    assert "n_trials" in props["schema"]["properties"]
    assert props["schema"]["additionalProperties"] is False


def test_portfolio_optimize_goes_through_the_portfolio_slots(srv, monkeypatch):
    from vietquant import layers
    from vietquant.portfolio.optimize import Allocation

    monkeypatch.setattr(layers, "_session", {})
    seen = []

    def even(cov, *, mu=None, constraints=None, names=None, returns=None, **options):
        seen.append(len(cov))
        return Allocation((1.0 / len(cov),) * len(cov), tuple(range(len(cov))), "even_test")

    def post(method, **params):
        request = {"data": PRICES, "method": method, "params": params, "lookback": 100}
        return call(srv, "POST", "/portfolio/optimize", request)

    layers.plug("optimizers", "even_test", even)
    try:
        status, body = post("nco", inner="even_test", n_clusters=2)
        assert status == 200, body
        assert seen and sum(body["result"]["weights"].values()) == pytest.approx(1.0, abs=1e-6)
    finally:
        layers.unplug("optimizers", "even_test")
    status, body = post("nco", inner="even_test")
    assert status == 400 and "inner must be one of" in body["error"]["message"]
    layers.disable("optimizers", "hrp")
    layers.disable("risk_measures", "mad")
    status, body = post("nco", outer="hrp")
    assert status == 400 and "'hrp'" not in body["error"]["message"]
    status, body = post("mean_risk", measure="mad")
    assert status == 400 and "measure must be one of" in body["error"]["message"]
    assert post("mean_risk", measure="cvar")[0] == 200
    layers.disable("optimizers", "mean_risk")
    status, body = post("mean_risk", measure="cvar")
    assert status == 400 and "method must be one of ['herc', 'nco']" in body["error"]["message"]
