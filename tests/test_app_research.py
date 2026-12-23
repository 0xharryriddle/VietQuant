"""Local web app: optimise, factor lab, portfolio and tick-level endpoints, and the new catalog."""

from __future__ import annotations

import http.client
import json
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.app.server import AppServer
from vietquant.viz import validate_payload

ROOT = Path(__file__).resolve().parents[1]
JSON_HEADERS = {"Content-Type": "application/json", "X-VietQuant": "1"}
SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
DATA = {"synthetic": {"symbols": SYMBOLS[:4], "periods": 200, "seed": 3}}
WIDE = {"synthetic": {"symbols": SYMBOLS, "periods": 220, "seed": 4}}
BACKTEST = {
    "title": "tiny",
    "data": DATA,
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "costs": {"commission_bps": "5"},
}
SPACE = {
    "fast": {"type": "int", "low": 3, "high": 12},
    "slow": {"type": "int", "low": 20, "high": 40, "step": 5},
}
OPTIMIZE = {"config": BACKTEST, "space": SPACE, "sampler": "random", "trials": 6, "seed": 1}
FACTOR = {"expression": "Mean($close, 5) / Mean($close, 20) - 1", "data": WIDE, "horizons": [1, 5]}
MINE = {"data": WIDE, "study": "app-test-mining", "rounds": 2, "batch": 4, "min_names": 4}
PORTFOLIO = {"data": WIDE, "constraints": {"max_weight": 0.5}, "lookback": 120}
HFT = {"data": {"source": "synthetic", "seed": 1, "duration_s": 5}}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    app = AppServer(port=0, workspace=tmp_path_factory.mktemp("research-workspace")).start()
    yield app
    app.shutdown()


def post(server, path, body, headers=JSON_HEADERS):
    host, port = server._httpd.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=120)
    try:
        conn.request("POST", path, body=json.dumps(body).encode(), headers=headers)
        response = conn.getresponse()
        return response.status, response, response.read()
    finally:
        conn.close()


def ok(server, path, body):
    status, _, raw = post(server, path, body)
    assert status == 200, raw
    return json.loads(raw)


def bad(server, path, body, status=400):
    code, _, raw = post(server, path, body)
    assert code == status, raw
    return json.loads(raw)["error"]


def catalog(server):
    host, port = server._httpd.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=30)
    try:
        conn.request("GET", "/api/catalog")
        return json.loads(conn.getresponse().read())
    finally:
        conn.close()


# ---------------------------------------------------------------------------- catalog


def test_catalog_is_data_driven_from_the_libraries(server):
    from vietquant.backtest.execution import SLIPPAGE_MODELS, build_slippage
    from vietquant.backtest.orders import INTRABAR_POLICIES, TRAIL_UPDATES
    from vietquant.portfolio.estimators import COVARIANCE_METHODS_EXT
    from vietquant.research.mining import METRICS
    from vietquant.research.search import LOSSES, SAMPLERS

    cat = catalog(server)
    assert cat["intrabar_policies"] == list(INTRABAR_POLICIES)
    assert cat["trail_updates"] == list(TRAIL_UPDATES)
    for model in cat["slippage_models"]:  # every advertised default builds
        build_slippage(model["name"], {k: v for k, v in model["params"].items() if v is not None})
    assert {m["name"] for m in cat["slippage_models"]} == set(SLIPPAGE_MODELS)
    samplers = {s["name"] for s in cat["optimize"]["samplers"]}
    assert samplers == set(SAMPLERS) - {"bayes"} and all(
        s["summary"] for s in cat["optimize"]["samplers"]
    )
    assert set(cat["optimize"]["losses"]) <= set(LOSSES)
    assert cat["portfolio"]["covariance"] == list(COVARIANCE_METHODS_EXT)
    assert {m["name"] for m in cat["factor"]["metrics"]} == set(METRICS)
    assert {"pipeline", "executor_controller"} <= set(cat["strategies"])
    assert cat["limits"]["opt_max_trials"] >= 1 and cat["limits"]["hft_max_duration_s"] > 0
    assert {"through", "prob", "queue"} <= {p["name"] for p in cat["fill_policies"]}


# ---------------------------------------------------------------------------- backtest additions


def test_backtest_accepts_exits_fills_and_new_slippage(server):
    config = {
        **BACKTEST,
        "exits": {
            "stop_loss_pct": 0.05,
            "take_profit_pct": 0.1,
            "trailing_pct": 0.04,
            "time_stop_bars": 30,
        },
        "execution": {
            "intrabar": "nearest",
            "emulate_conditional": False,
            "stop_latency_bars": 1,
            "trail_update": "intrabar",
            "fill": {"policy": "prob", "p": 0.5, "seed": 2},
            "type_participation": {"market": "0.2"},
        },
        "slippage": {"model": "almgren_chriss", "gamma": "0.3", "seed": 4},
    }
    result = ok(server, "/api/backtest", config)
    validate_payload(result["payload"])


def test_backtest_exit_errors_name_the_setting(server):
    error = bad(server, "/api/backtest", {**BACKTEST, "exits": {"stop_loss_pct": 1.5}})
    assert "stop_loss_pct" in error["message"]
    error = bad(server, "/api/backtest", {**BACKTEST, "execution": {"fill": {"policy": "nope"}}})
    assert "policy" in error["message"]


@pytest.mark.parametrize(
    "strategy",
    [
        {
            "name": "pipeline",
            "params": {
                "schedule": {"every": 21},
                "select": {"top": 2, "by": "momentum"},
                "weigh": "risk_parity",
                "lookback": 60,
            },
        },
        {
            "name": "executor_controller",
            "params": {
                "executor": {
                    "type": "position",
                    "side": "buy",
                    "quantity": "100",
                    "barriers": {"stop_loss": "0.03", "time_limit": 5},
                },
                "every": 10,
            },
        },
    ],
)
def test_structured_strategies_run_from_json_params(server, strategy):
    result = ok(server, "/api/backtest", {**BACKTEST, "strategy": strategy})
    validate_payload(result["payload"])


# ---------------------------------------------------------------------------- optimize


def test_optimize_returns_dashboard_best_config_and_counts_trials_in_the_study(server):
    from vietquant.research.study import Study

    body = {**OPTIMIZE, "study": "app-test-opt"}
    result = ok(server, "/api/optimize", body)
    validate_payload(result["payload"])
    assert result["payload"]["kind"] == "optimization"
    summary = result["summary"]
    assert summary["n_trials"] == 6 and summary["parameters"] == ["fast", "slow"]
    assert set(summary["best_params"]) == {"fast", "slow"}
    best = summary["best_config"]["strategy"]["params"]
    assert (
        best["fast"] == summary["best_params"]["fast"]
        and best["slow"] == summary["best_params"]["slow"]
    )
    before = Study.open("app-test-opt", path=server.studies_path).n_trials
    assert before == summary["study"]["n_trials"] == 6 - summary["n_invalid"]
    ok(server, "/api/optimize", {**body, "seed": 2})  # another run adds to the same study
    assert Study.open("app-test-opt", path=server.studies_path).n_trials > before


def test_optimize_summary_puts_eligibility_next_to_the_numerical_verdict(server):
    """The page shows the verdict with how far it may be relied on, read from the study itself."""
    from vietquant.research.study import Study
    from vietquant.viz.builders_research import study_eligibility

    summary = ok(server, "/api/optimize", {**OPTIMIZE, "study": "app-test-eligibility"})["summary"]
    report = Study.open("app-test-eligibility", path=server.studies_path).report().to_dict()
    block = summary["study"]
    assert block["verdict"] == report["verdict"]
    assert (block["eligibility"], block["eligibility_reasons"]) == study_eligibility(report)
    assert block["eligibility"] in {"blocked", "limited", "eligible_within_record"}
    assert all(isinstance(r, str) and r for r in block["eligibility_reasons"])


def test_research_dashboards_name_their_data_and_seed(server):
    """UX-02: allocations, factors and searches on generated prices say so, with the seed, in
    their JSON and in the downloaded report (the dashboard shows the first warning on top)."""
    result = ok(server, "/api/portfolio", PORTFOLIO)
    payload = result["payload"]
    assert payload["data_provenance"] == {"source": "synthetic", "seed": 4}
    assert payload["warnings"][0].startswith("Synthetic data, seed 4:")
    status, _, raw = post(server, "/api/portfolio/html", PORTFOLIO)
    assert status == 200 and b'"data_provenance":{"source":"synthetic","seed":4}' in raw
    assert b"Synthetic data, seed 4: generated by a random model" in raw
    for path, body, seed in (("/api/factor/eval", FACTOR, 4), ("/api/optimize", OPTIMIZE, 3)):
        assert ok(server, path, body)["payload"]["data_provenance"]["seed"] == seed, path
    tape = ok(server, "/api/hft", {"data": {"source": "synthetic", "duration_s": 5}})
    # an omitted tape seed is the one the generator used, written back before the run
    assert tape["payload"]["data_provenance"] == {"source": "synthetic", "seed": 0}
    same = ok(server, "/api/hft", {"data": {"source": "synthetic", "seed": 0, "duration_s": 5}})
    assert same["summary"] == tape["summary"]


def test_optimize_pair_keeps_fast_below_slow(server):
    space = {
        "params": {
            "fast": {"type": "int", "low": 5, "high": 30},
            "slow": {"type": "int", "low": 10, "high": 30},
        },
        "pairs": [["fast", "<", "slow"]],
    }
    result = ok(server, "/api/optimize", {**OPTIMIZE, "space": space, "trials": 12})
    trials = result["payload"]["trials"]["params"]
    assert all(f < s for f, s in zip(trials["fast"], trials["slow"], strict=True))


def test_optimize_searches_exit_parameters(server):
    space = {"exits.stop_loss_pct": {"type": "float", "low": 0.02, "high": 0.1}}
    result = ok(server, "/api/optimize", {**OPTIMIZE, "space": space, "trials": 4})
    assert 0.02 <= result["summary"]["best_config"]["exits"]["stop_loss_pct"] <= 0.1


def test_optimize_walk_forward_and_export(server):
    body = {**OPTIMIZE, "trials": 4, "walk_forward": {"train": 80, "test": 40, "step": 40}}
    result = ok(server, "/api/optimize", body)
    validate_payload(result["payload"])
    assert result["summary"]["walk_forward"] and result["summary"]["folds"] == 3
    assert result["payload"]["walk_forward"]["folds"]["params"]["fast"]
    status, response, raw = post(server, "/api/optimize/html", body)
    assert (
        status == 200
        and raw.startswith(b"<!doctype html")
        and "attachment" in response.getheader("Content-Disposition")
    )


def test_optimize_workers_give_the_same_result(server):
    one = ok(server, "/api/optimize", {**OPTIMIZE, "trials": 4})["summary"]
    two = ok(server, "/api/optimize", {**OPTIMIZE, "trials": 4, "workers": 2})["summary"]
    assert one["best_params"] == two["best_params"] and one["best_score"] == two["best_score"]


@pytest.mark.parametrize(
    ("changes", "needle"),
    [
        ({"sampler": "annealing"}, "sampler"),
        ({"trials": 10_000}, "trials"),
        ({"workers": 9}, "workers"),
        ({"space": {"data.seed": [1, 2]}}, "data"),
        ({"space": {}}, "space"),
        ({"space": {"fast": {"type": "int", "low": 9, "high": 3}}}, "low"),
        ({"objective": "no such metric!"}, "metric"),
        ({"study": "bad/name"}, "study"),
        ({"walk_forward": {"train": 150, "test": 150}}, "fold"),
        ({"walk_forward": {"train": 20, "test": 10, "step": 10}, "trials": 200}, "backtests"),
        ({"config": {"strategy": {"name": "sma_crossover"}}}, "config"),
        ({"surprise": 1}, "surprise"),
    ],
)
def test_optimize_rejects_bad_requests(server, changes, needle):
    error = bad(server, "/api/optimize", {**OPTIMIZE, **changes})
    assert needle in error["message"], error


def test_optimize_data_is_bounded_and_stays_in_the_workspace(server):
    big = {**BACKTEST, "data": {"synthetic": {"symbols": ["A", "B"], "periods": 9_000, "seed": 1}}}
    assert "bars" in bad(server, "/api/optimize", {**OPTIMIZE, "config": big})["message"]
    csv = {**BACKTEST, "data": {"csv": "../escape.csv"}}
    assert "workspace" in bad(server, "/api/optimize", {**OPTIMIZE, "config": csv})["message"]


# ---------------------------------------------------------------------------- factor lab


def test_factor_validate_returns_the_parser_message(server):
    good = ok(server, "/api/factor/validate", {"expression": "Mean($close, 5)"})
    assert good["ok"] and good["lookback"] == 4 and good["fields"] == ["close"]
    wrong = ok(server, "/api/factor/validate", {"expression": "Foo($close)"})
    assert wrong["ok"] is False and "unknown operator 'Foo'" in wrong["message"]
    future = ok(server, "/api/factor/validate", {"expression": "Ref($close, -2)"})
    assert future["ok"] is False and "future" in future["message"]
    label = ok(server, "/api/factor/validate", {"expression": "Ref($close, -2)", "label": True})
    assert label["ok"] and label["lookahead"] == 2


def test_factor_eval_returns_factor_dashboard(server):
    result = ok(server, "/api/factor/eval", FACTOR)
    validate_payload(result["payload"])
    assert result["payload"]["kind"] == "factor"
    assert result["summary"]["symbols"] == 6 and result["summary"]["n_dates"] > 100
    status, _, raw = post(server, "/api/factor/eval/html", FACTOR)
    assert status == 200 and raw.startswith(b"<!doctype html")


def test_factor_eval_with_label_and_groups(server):
    groups = {s: ("a" if i % 2 else "b") for i, s in enumerate(SYMBOLS)}
    body = {**FACTOR, "label": "Ref($close, -3) / $close - 1", "horizons": [3], "groups": groups}
    result = ok(server, "/api/factor/eval", body)
    assert result["payload"]["ic_by_group"] is not None


@pytest.mark.parametrize(
    ("changes", "field", "needle"),
    [
        ({"expression": "Foo($close)"}, "expression", "unknown operator"),
        ({"expression": "Mean($close,"}, "expression", "expected a value"),
        ({"expression": ""}, "expression", "non-empty"),
        ({"label": "Mean($close,", "horizons": [3]}, "label", "expected a value"),
        ({"quantiles": 7}, "quantiles", "at least 7 symbols"),
        ({"label": "Ref($close, -3) / $close - 1"}, "horizons", "one period"),
        ({"horizons": [0]}, "horizons", "1 to 252"),
        ({"groups": {"ZZZ": "x"}}, "groups", "not in the data"),
    ],
)
def test_factor_eval_errors_are_attached_to_a_field(server, changes, field, needle):
    error = bad(server, "/api/factor/eval", {**FACTOR, **changes})
    assert error["field"] == field and needle in error["message"], error


def test_factor_mine_reports_study_verdict_and_leaderboard(server):
    from vietquant.research.study import Study

    result = ok(server, "/api/factor/mine", MINE)
    summary = result["summary"]
    assert summary["study"] == "app-test-mining" and summary["n_recorded"] > 0
    assert summary["verdict"] in {"insufficient", "not_significant", "significant"}
    assert Study.open("app-test-mining", path=server.studies_path).n_trials == summary["n_trials"]
    rows = result["leaderboard"]
    assert (
        rows
        and rows[0]["rank"] == 1
        and all(a["score"] >= b["score"] for a, b in zip(rows, rows[1:], strict=False))
    )
    validate_payload(result["payload"])
    status, _, raw = post(server, "/api/factor/mine/html", MINE)
    assert status == 200 and raw.startswith(b"<!doctype html")
    again = ok(server, "/api/factor/mine", {**MINE, "seed": 9})["summary"]
    assert again["n_trials"] > summary["n_trials"]  # the study keeps counting
    # the numerical verdict travels with its eligibility, as the study report gives them
    from vietquant.viz.builders_research import study_eligibility

    report = Study.open("app-test-mining", path=server.studies_path).report().to_dict()
    assert (again["eligibility"], again["eligibility_reasons"]) == study_eligibility(report)
    assert again["verdict"] == report["verdict"]


@pytest.mark.parametrize(
    ("changes", "needle"),
    [
        ({"rounds": 100, "batch": 16}, "scores at most"),
        ({"study": ""}, "study"),
        ({"proposer": "guess"}, "proposer"),
        ({"metric": "luck"}, "metric"),
        ({"depth": 9}, "depth"),
        ({"min_names": 20}, "symbols"),
    ],
)
def test_factor_mine_rejects_bad_requests(server, changes, needle):
    assert needle in bad(server, "/api/factor/mine", {**MINE, **changes})["message"]


# ---------------------------------------------------------------------------- portfolio


@pytest.mark.parametrize("method", ["min_variance", "risk_parity", "hrp", "herc", "nco"])
def test_portfolio_methods_return_dashboards(server, method):
    body = {**PORTFOLIO, "method": method}
    if method != "min_variance":
        body = {"data": WIDE, "method": method, "lookback": 120}
    result = ok(server, "/api/portfolio", body)
    validate_payload(result["payload"])
    assert result["payload"]["kind"] == "portfolio_opt"
    weights = result["payload"]["allocations"][0]["weights"]
    assert abs(sum(weights) - 1) < 1e-6 and min(weights) > -1e-9


def test_portfolio_respects_constraints_and_estimator(server):
    body = {
        **PORTFOLIO,
        "covariance": "gerber",
        "constraints": {"max_weight": 0.3, "max_assets": 4},
    }
    result = ok(server, "/api/portfolio", body)
    weights = result["payload"]["allocations"][0]["weights"]
    assert max(weights) <= 0.3 + 1e-6 and sum(w > 1e-6 for w in weights) <= 4
    assert result["payload"]["covariance"] == "gerber"
    groups = {"first": {"symbols": SYMBOLS[:3], "max": 0.4}}
    grouped = ok(server, "/api/portfolio", {**PORTFOLIO, "constraints": {"groups": groups}})
    assert sum(grouped["payload"]["allocations"][0]["weights"][:3]) <= 0.4 + 1e-6


def test_portfolio_mean_risk_with_measure(server):
    body = {
        "data": WIDE,
        "method": "mean_risk",
        "measure": "mad",
        "lookback": 60,
        "constraints": {"max_weight": 0.6},
    }
    result = ok(server, "/api/portfolio", body)
    assert result["summary"]["measure"] == "mad"
    assert abs(sum(w for _, w in result["summary"]["held"]) - 1) < 1e-6


def test_portfolio_whole_lot_allocation_adds_up(server):
    body = {**PORTFOLIO, "allocation": {"cash": "50000000", "lot_size": 100}}
    allocation = ok(server, "/api/portfolio", body)["allocation"]
    assert Decimal(allocation["spent"]) + Decimal(allocation["leftover"]) == Decimal("50000000")
    for row in allocation["rows"]:
        assert row["shares"] == row["lots"] * 100
        assert Decimal(row["notional"]) == Decimal(str(row["price"])) * row["shares"]
    status, _, raw = post(server, "/api/portfolio/html", body)
    assert status == 200 and raw.startswith(b"<!doctype html")


@pytest.mark.parametrize(
    ("changes", "needle"),
    [
        ({"method": "magic"}, "method"),
        ({"covariance": "guess"}, "covariance"),
        ({"measure": "vibes"}, "measure"),
        ({"constraints": {"max_weight": 0.05}}, ""),  # 6 assets cannot sum to 100% under 5%
        ({"constraints": {"groups": {"g": {"symbols": ["ZZZ"], "max": 0.5}}}}, "not in the data"),
        ({"constraints": {"nonsense": 1}}, "nonsense"),
        ({"lookback": 5}, "lookback"),
        ({"allocation": {"cash": "-5"}}, "cash"),
        ({"data": {"synthetic": {"symbols": SYMBOLS[:2], "periods": 200, "seed": 1}}}, "three"),
        (
            {
                "data": {
                    "synthetic": {
                        "symbols": [f"S{i}" for i in range(50)],
                        "periods": 200,
                        "seed": 1,
                    }
                }
            },
            "at most",
        ),
    ],
)
def test_portfolio_rejects_bad_requests(server, changes, needle):
    error = bad(server, "/api/portfolio", {**PORTFOLIO, **changes})
    assert needle in error["message"] and error["message"], error


@pytest.mark.parametrize("method", ["hrp", "risk_parity", "herc", "nco"])
def test_portfolio_constraints_unsupported_by_a_method_are_explained(server, method):
    groups = {"first": {"symbols": SYMBOLS[:3], "max": 0.4}}
    error = bad(
        server, "/api/portfolio", {**PORTFOLIO, "method": method, "constraints": {"groups": groups}}
    )
    assert (
        error["code"] == "invalid_config"
        and "constraint" in error["message"].lower()
        or "group" in error["message"]
    )


# ---------------------------------------------------------------------------- tick level


def test_hft_returns_dashboard(server):
    result = ok(server, "/api/hft", HFT)
    validate_payload(result["payload"])
    assert result["payload"]["kind"] == "hft"
    summary = result["summary"]
    assert summary["events"] > 100 and summary["fills"] >= summary["maker_fills"] >= 0
    status, _, raw = post(server, "/api/hft/html", HFT)
    assert status == 200 and raw.startswith(b"<!doctype html")


def test_hft_models_change_the_outcome(server):
    slow = {
        **HFT,
        "latency": {"model": "constant", "entry_ns": 2_000_000_000, "response_ns": 2_000_000_000},
    }
    base = ok(server, "/api/hft", HFT)["summary"]
    late = ok(server, "/api/hft", slow)["summary"]
    assert base["fills"] != late["fills"] or base["pnl"] != late["pnl"]
    for extra in (
        {"queue": "front"},
        {"queue": {"model": "prob", "fn": "power2", "n": 2}},
        {"exchange": "partial"},
    ):
        validate_payload(ok(server, "/api/hft", {**HFT, **extra})["payload"])


def test_hft_replays_a_workspace_tape(server):
    from vietquant.hft.data import save_csv, synthetic_events

    asset, events = synthetic_events(seed=2, duration_s=4)
    save_csv(events, server.workspace / "tape.csv", asset)
    result = ok(server, "/api/hft", {"data": {"source": "csv", "file": "tape.csv"}})
    assert result["summary"]["source"] == "csv" and result["summary"]["events"] >= len(events)
    assert (
        "found"
        in bad(server, "/api/hft", {"data": {"source": "csv", "file": "none.csv"}})["message"]
    )


@pytest.mark.parametrize(
    ("changes", "needle"),
    [
        ({"data": {"source": "synthetic", "duration_s": 5_000}}, "duration_s"),
        ({"data": {"source": "synthetic", "depth": 500}}, "depth"),
        ({"data": {"source": "synthetic", "snapshot_interval_ms": 1}}, "snapshot_interval_ms"),
        ({"data": {"source": "csv", "path": "/etc/passwd"}}, "path"),
        ({"data": {"source": "csv", "file": "../x.csv"}}, "workspace"),
        ({"data": {"source": "lake"}}, "data.source"),
        ({"strategy": {"callable": "os:system"}}, "callable"),
        ({"strategy": {"name": "other"}}, "market_maker"),
        ({"latency": {"model": "intp", "table": "/etc/passwd"}}, "latency.model"),
        ({"queue": "magic"}, "queue"),
        ({"exchange": "magic"}, "exchange"),
        ({"record_interval_ns": 1}, "record_interval_ns"),
        ({"asset": {"tick_size": "0"}}, "could not start"),
    ],
)
def test_hft_rejects_bad_requests(server, changes, needle):
    error = bad(server, "/api/hft", {**HFT, **changes})
    assert needle in error["message"], error


# ---------------------------------------------------------------------------- guards and shell


@pytest.mark.parametrize(
    "path",
    [
        "/api/optimize",
        "/api/optimize/html",
        "/api/factor/validate",
        "/api/factor/eval",
        "/api/factor/mine",
        "/api/portfolio",
        "/api/hft",
    ],
)
def test_new_posts_need_the_csrf_header_and_json(server, path):
    assert post(server, path, {}, headers={"Content-Type": "application/json"})[0] == 403
    assert (
        post(server, path, {}, headers={"X-VietQuant": "1", "Content-Type": "text/plain"})[0] == 403
    )


def test_unexpected_research_failure_hides_details(server, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("secret path /tmp/x")

    monkeypatch.setattr("vietquant.hft.engine.HftBacktest.finish", boom)
    status, _, raw = post(
        server, "/api/hft", {**HFT, "data": {"source": "synthetic", "seed": 77, "duration_s": 3}}
    )
    assert status == 500 and b"secret" not in raw and b"Traceback" not in raw


def test_new_pages_are_wired_into_the_app_shell():
    script = (ROOT / "src/vietquant/app/static/app.js").read_text(encoding="utf-8")
    for needle in (
        "id: 'rl'", "/api/rl-experiment/html", "route: 'rl'", "t('train_an_rl_agent')",
        "id: 'optimize'", "id: 'factor'", "id: 'portfolio'", "id: 'hft'",
        "/api/optimize/html", "/api/factor/mine/html", "/api/portfolio/html", "/api/hft/html",
        "t('orders_and_exits')", "t('fills_and_slippage')", "t('open_best_in_backtest')",
    ):  # fmt: skip
        assert needle in script, needle
    nav = "[t('research'), ['ask', 'backtest', 'optimize', 'factor', 'portfolio', 'regime', 'rl']]"
    assert nav in script and "[t('market_microstructure'), ['book', 'hft', 'live', 'mm']]" in script


# ---------------------------------------------------------------------------- CLI --html


def _cli(*argv):
    import argparse

    from vietquant.cli.factor import add_factor_parser, run_factor
    from vietquant.cli.hft import add_hft_parser, run_hft
    from vietquant.cli.optimize import add_optimize_parser, run_optimize

    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    add_optimize_parser(commands)
    add_factor_parser(commands)
    add_hft_parser(commands)
    args = parser.parse_args([str(a) for a in argv])
    return {"optimize": run_optimize, "factor": run_factor, "hft": run_hft}[args.command](args)


def _page_kind(path: Path) -> str:
    """The ``kind`` of the dashboard payload embedded in a standalone page."""
    import re

    text = path.read_text(encoding="utf-8")
    assert text.startswith("<!doctype html")
    return re.search(r'"kind":\s*"(\w+)"', text).group(1)


def test_optimize_cli_writes_the_dashboard(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(BACKTEST))
    (tmp_path / "space.json").write_text(json.dumps(SPACE))
    base = ["optimize", tmp_path / "config.json", "--space", tmp_path / "space.json", "--trials", 4]
    assert _cli(*base, "--html", tmp_path / "search.html") == 0
    assert _cli(*base, "--wfo", "80,40,40", "--html", tmp_path / "wfo.html") == 0
    assert _page_kind(tmp_path / "search.html") == "optimization"
    assert _page_kind(tmp_path / "wfo.html") == "optimization"


def test_factor_cli_writes_eval_and_mining_dashboards(tmp_path):
    from vietquant.data.spec import load_data

    data = load_data(WIDE).data
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    from vietquant.core.domain import from_ns

    for symbol in data.symbols:
        rows += [
            f"{symbol},{from_ns(b.ts_ns).isoformat()},{b.open},{b.high},{b.low},{b.close},{b.volume}"
            for b in data.rows(symbol)
        ]
    (tmp_path / "bars.csv").write_text("\n".join(rows) + "\n")
    expression = "Mean($close,5)/Mean($close,20)-1"
    assert (
        _cli(
            "factor",
            "eval",
            expression,
            "--data",
            tmp_path / "bars.csv",
            "--tail",
            1,
            "--html",
            tmp_path / "f.html",
        )
        == 0
    )
    assert _page_kind(tmp_path / "f.html") == "factor"
    mine = [
        "factor",
        "mine",
        "--data",
        tmp_path / "bars.csv",
        "--study",
        "cli",
        "--store",
        tmp_path / "s.db",
        "--rounds",
        2,
        "--batch",
        4,
    ]
    assert _cli(*mine, "--html", tmp_path / "m.html") == 0
    assert _page_kind(tmp_path / "m.html") == "factor"
    assert (
        _cli(
            "factor",
            "eval",
            expression,
            "--data",
            tmp_path / "bars.csv",
            "--label",
            "--html",
            tmp_path / "x.html",
        )
        == 2
    )


def test_hft_cli_writes_the_dashboard(tmp_path):
    (tmp_path / "hft.json").write_text(
        json.dumps({"data": {"source": "synthetic", "duration_s": 3}})
    )
    assert _cli("hft", "run", tmp_path / "hft.json", "--html", tmp_path / "hft.html") == 0
    assert _page_kind(tmp_path / "hft.html") == "hft"


# ------------------------------------------------------- boards, venue and composed strategies

FRAMEWORK = {
    "alpha": {"name": "momentum"},
    "portfolio": "equal",
    "risk": {"name": "trailing_stop"},
    "execution": "immediate",
    "alpha_every": 1,
    "rebalance_every": 21,
}
NESTED = {
    "outer": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
    "algo": "twap",
    "timeframe": "1d",
    "tz": "UTC",
    "carry": False,
}


def test_catalog_lists_account_modes_and_composed_strategies(server):
    from vietquant.backtest.boards import OMS_MODES

    cat = catalog(server)
    assert cat["oms_modes"] == list(OMS_MODES)
    assert {"framework", "nested"} <= set(cat["strategies"])
    assert set(cat["strategies"]["framework"]["params"]) >= set(FRAMEWORK)


@pytest.mark.parametrize(
    "strategy", [{"name": "framework", "params": FRAMEWORK}, {"name": "nested", "params": NESTED}]
)
def test_backtest_runs_the_composed_strategies(server, strategy):
    result = ok(server, "/api/backtest", {**BACKTEST, "strategy": strategy})
    validate_payload(result["payload"])


def test_backtest_accepts_boards_hedging_and_rejections(server):
    config = {
        **BACKTEST,
        "account": {"initial_cash": "1000000", "oms": "hedging"},
        "execution": {
            "plo": {"participation": "0.1"},
            "negotiated": {"discount_bps": "40", "cap_adv": "0.02"},
            "odd_lot": {"discount_bps": "25", "participation": "0.01"},
            "reject_prob": 0.05,
            "reject_seed": 7,
        },
    }
    validate_payload(ok(server, "/api/backtest", config)["payload"])
    on = {**BACKTEST, "execution": {"plo": {}, "negotiated": {}, "odd_lot": {}}}
    validate_payload(ok(server, "/api/backtest", on)["payload"])


@pytest.mark.parametrize(
    ("patch", "needle"),
    [
        ({"account": {"initial_cash": "1000", "oms": "pairs"}}, "account.oms"),
        ({"execution": {"reject_prob": 1.5}}, "reject_prob"),
        ({"execution": {"plo": {"participation": "2"}}}, "execution.plo.participation"),
        ({"execution": {"negotiated": {"discount_bps": "10000"}}}, "discount_bps"),
        ({"execution": {"odd_lot": {"cap": "1"}}}, "execution.odd_lot"),
    ],
)
def test_backtest_board_errors_name_the_setting(server, patch, needle):
    assert needle in bad(server, "/api/backtest", {**BACKTEST, **patch})["message"]


def test_app_js_exposes_boards_and_composed_strategies():
    js = (Path(__file__).parents[1] / "src/vietquant/app/static/app.js").read_text(encoding="utf-8")
    for text in (
        "t('boards_and_venue')",
        "execution.reject_prob",
        "account.oms",
        "t('alpha_framework_demo')",
        "t('nested_execution_demo')",
        "t('the_outer_strategy_decides_on_daily_bars')",
    ):
        assert text in js
