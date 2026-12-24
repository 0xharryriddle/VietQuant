"""Research dashboards: schemas (accept and reject) and builders on real small results."""

from __future__ import annotations

import copy
import json
import math
import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant.features import factor_report
from vietquant.hft import (
    ConstantLatency,
    HftAsset,
    HftBacktest,
    RiskAverseQueue,
    depth_event,
    trade_event,
)
from vietquant.portfolio import Constraints
from vietquant.portfolio.covariance import as_returns
from vietquant.portfolio.hierarchical import herc
from vietquant.portfolio.optimize import equal_weight
from vietquant.research.event_study import event_study
from vietquant.research.optimize import optimize, walk_forward_optimize
from vietquant.research.search import Categorical, Int, Space
from vietquant.research.splitter import Splitter
from vietquant.research.study import Study
from vietquant.tables import Table
from vietquant.viz import (
    event_study_payload,
    factor_payload,
    hft_payload,
    optimization_payload,
    portfolio_opt_payload,
    render_dashboard,
    validate_payload,
    write_dashboard,
)
from vietquant.viz.builders_research import _bins, _effects, _scenario_frontier


def _strict(payload: dict[str, Any]) -> dict[str, Any]:
    """Round-trips through strict JSON (no NaN/Infinity), as the page embeds it."""
    return json.loads(json.dumps(payload, allow_nan=False))


def _bad(payload: dict[str, Any], path: list[str | int], value: Any, match: str) -> None:
    broken = copy.deepcopy(payload)
    node: Any = broken
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError, match=match):
        validate_payload(broken)


# ------------------------------------------------------------------------------ optimisation

N_BARS = 900
DAY_NS = 86_400 * 10**9
T0_NS = 1_600_000_000 * 10**9


def _series(k: int) -> list[float]:
    rng = random.Random(f"w/{k}")
    return [rng.gauss(0.003 if k == 4 else 0.0, 0.01) for _ in range(N_BARS)]


WORLD = {k: _series(k) for k in range(6)}


def planted(params: dict, window: tuple[int, int] | None = None) -> dict:
    lo, hi = window if window else (0, N_BARS)
    return {"returns": WORLD[params["a"]][lo + 1 : hi]}


SPACE = Space({"a": Int(0, 5), "b": Categorical(["x", "y"])})


@pytest.fixture(scope="module")
def search(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    study = Study.open("viz", path=tmp_path_factory.mktemp("study") / "s.db")
    result = optimize(planted, SPACE, sampler="random", n_trials=30, seed=3, study=study)
    stamps = [T0_NS + i * DAY_NS for i in range(N_BARS)]
    walk = walk_forward_optimize(
        planted, SPACE, Splitter.rolling(300, 100), timestamps=stamps, n_trials=10, seed=1
    )
    return {"study": study, "result": result, "walk": walk, "stamps": stamps}


def test_optimization_payload_matches_the_result(search: dict[str, Any]) -> None:
    result, walk = search["result"], search["walk"]
    payload = optimization_payload(result, walk_forward=walk, study=search["study"])
    validate_payload(payload)
    _strict(payload)
    trials = payload["trials"]
    assert trials["trial"] == [t.index for t in result.trials]
    assert trials["score"] == [t.score for t in result.trials]
    assert trials["params"]["a"] == [t.params["a"] for t in result.trials]
    assert trials["params"]["b"] == [t.params["b"] for t in result.trials]
    assert payload["param_kinds"] == {"a": "num", "b": "cat"}
    assert payload["best"]["params"] == result.best_params
    assert payload["best"]["score"] == result.best_score
    wf = payload["walk_forward"]
    assert wf["stitched"]["equity"][-1] == walk.oos_equity[-1]
    assert len(wf["stitched"]["t"]) == len(walk.oos_returns)
    assert wf["stitched"]["t"][0] == walk.oos_timestamps[0] // 10**6
    assert wf["folds"]["percentile"] == [f.selection_percentile for f in walk.folds]
    assert wf["folds"]["params"]["a"] == [f.params["a"] for f in walk.folds]
    study = payload["study"]
    report = search["study"].report()
    assert study["n_trials"] == report.n_trials == 30
    assert study["deflated_sharpe"] == report.deflated_sharpe
    keys = {m["key"] for m in payload["metrics"]}
    assert {"best_score", "dsr", "oos_return", "folds"} <= keys


def test_importance_finds_the_one_parameter_that_drives_the_score(search: dict[str, Any]) -> None:
    result = search["result"]
    payload = optimization_payload(result)
    by_param = {e["param"]: e["importance"] for e in payload["importance"]}
    # the score is a pure function of ``a`` and a has <= 6 distinct values: one bin per value
    assert by_param["a"] == pytest.approx(1.0)
    assert by_param["b"] < 0.3
    assert payload["importance"][0]["param"] == "a"
    marginal = payload["marginal"]["a"]
    scores: dict[int, list[float]] = {}
    for t in result.trials:
        scores.setdefault(t.params["a"], []).append(t.score)
    assert marginal["x"] == sorted(scores)
    assert marginal["y"] == pytest.approx([sum(scores[a]) / len(scores[a]) for a in sorted(scores)])
    assert marginal["n"] == [len(scores[a]) for a in sorted(scores)]
    assert payload["walk_forward"] is None and payload["study"] is None


def test_effects_closed_form() -> None:
    # two categories, scores 1,1 | 3,3: the category explains all variance
    importance, marginal = _effects(
        {"c": ["x", "x", "y", "y"]}, {"c": "cat"}, [1.0, 1.0, 3.0, 3.0], [1.0] * 4
    )
    assert importance == [{"param": "c", "importance": 1.0, "n": 4}]
    assert marginal["c"] == {"kind": "cat", "x": ["x", "y"], "y": [1.0, 3.0], "n": [2, 2]}
    # a parameter unrelated to the score (each category has the same mean) explains none
    importance, _ = _effects(
        {"c": ["x", "y", "x", "y"]}, {"c": "cat"}, [1.0, 1.0, 3.0, 3.0], [1.0] * 4
    )
    assert importance[0]["importance"] == pytest.approx(0.0)
    # only the highest budget counts; unscored trials are ignored
    importance, marginal = _effects(
        {"c": ["x", "y", "x", "y", "y"]},
        {"c": "cat"},
        [9.0, 9.0, 1.0, 3.0, None],
        [0.5, 0.5, 1, 1, 1],
    )
    assert marginal["c"]["n"] == [1, 1] and importance[0]["importance"] == 1.0


def test_numeric_bins_never_split_equal_values() -> None:
    values = [1.0] * 7 + [2.0] * 3 + [float(v) for v in range(3, 20)]
    groups = _bins(values, "num")
    assert 2 <= len(groups) <= 5
    assert sorted(i for g in groups for i in g) == list(range(len(values)))
    for g in groups:
        chunk = [values[i] for i in g]
        assert all(values[i] not in chunk for i in range(len(values)) if i not in g)


def test_optimization_needs_a_result_and_rejects_bad_payloads(search: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="OptimizeResult"):
        optimization_payload()
    payload = optimization_payload(
        search["result"], walk_forward=search["walk"], study=search["study"]
    )
    for path, value, match in [
        (["trials", "score", 0], "high", "finite numbers"),
        (["trials", "cached"], [1] * 30, "booleans"),
        (["trials", "params", "a"], [0], "30 entries"),
        (["trials", "params", "b", 0], 3.5, "strings"),
        (["param_kinds", "a"], "ordinal", "num or cat"),
        (["best", "trial"], 999, "best.trial"),
        (["importance", 0, "importance"], 1.5, "share"),
        (["marginal", "zzz"], {"kind": "num", "x": [], "y": [], "n": []}, "unknown parameter"),
        (["study", "verdict"], "great", "verdict"),
        (["walk_forward", "stitched", "equity"], [1.0], "entries"),
        (["walk_forward", "folds", "fold"], [], "equal length"),
        (["objective"], 3, "objective"),
    ]:
        _bad(payload, path, value, match)
    broken = copy.deepcopy(payload)
    broken["trials"] = None
    with pytest.raises(ValueError, match="best, importance and marginal need trials"):
        validate_payload(broken)
    broken["best"] = None
    broken["importance"] = []
    broken["marginal"] = {}
    validate_payload(broken)  # walk-forward alone is a valid payload
    broken["walk_forward"] = None
    with pytest.raises(ValueError, match="trials or walk_forward"):
        validate_payload(broken)


def test_study_block_keeps_the_verdict_and_says_how_far_it_holds(search: dict[str, Any]) -> None:
    """The verdict stays the report's numerical label; eligibility sits next to it. A report
    written before eligibility existed reads as limited and says why, never as eligible."""
    report = search["study"].report().to_dict()
    legacy = {k: v for k, v in report.items() if k not in ("eligibility", "eligibility_reasons")}
    old = optimization_payload(search["result"], study=legacy)["study"]
    assert old["verdict"] == report["verdict"]
    assert old["eligibility"] == "limited" and old["eligibility_reasons"]
    for eligibility, reasons in (("blocked", ["lockbox opened"]), ("eligible_within_record", [])):
        given = {**report, "eligibility": eligibility, "eligibility_reasons": reasons}
        block = optimization_payload(search["result"], study=given)["study"]
        assert (block["verdict"], block["eligibility"]) == (report["verdict"], eligibility)
        assert block["eligibility_reasons"] == reasons
    payload = optimization_payload(search["result"], study=report)
    _bad(payload, ["study", "eligibility"], "significant", "eligibility")
    _bad(payload, ["study", "eligibility_reasons"], [3], "strings")
    unlabelled = copy.deepcopy(payload)
    del unlabelled["study"]["eligibility"], unlabelled["study"]["eligibility_reasons"]
    validate_payload(unlabelled)  # a report exported before the labels still opens


def test_walk_forward_only_payload(search: dict[str, Any]) -> None:
    payload = optimization_payload(walk_forward=search["walk"])
    validate_payload(payload)
    assert payload["trials"] is None and payload["best"] is None
    assert "trials" in payload["subtitle"]


# ------------------------------------------------------------------------------ factor

N_SYMBOLS, N_DATES = 10, 12
DATES = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(N_DATES)]


@pytest.fixture(scope="module")
def panel() -> Table:
    cols: dict[str, list[Any]] = {
        "symbol": [], "ts": [], "alpha": [], "fwd_ret_1": [], "fwd_ret_5": [],
    }  # fmt: skip
    for d, ts in enumerate(DATES):
        for s in range(N_SYMBOLS):
            cols["symbol"].append(f"S{s:02d}")
            cols["ts"].append(ts)
            cols["alpha"].append(float(s))
            cols["fwd_ret_1"].append(0.001 * s + 0.0005 * d)
            cols["fwd_ret_5"].append(0.002 * s)
    return Table(cols)


def test_factor_payload_cumulative_quantiles_match_hand_compounding(panel: Table) -> None:
    report = factor_report(panel, "alpha", horizons=(1, 5), quantiles=5, extended=True)
    payload = factor_payload(report, table=panel)
    validate_payload(payload)
    _strict(payload)
    cum = {c["horizon"]: c for c in payload["cumulative"]}
    for q in range(1, 6):  # symbols 2(q-1) and 2(q-1)+1 form quantile q: mean index 2q - 1.5
        level, path = 1.0, []
        for d in range(N_DATES):
            level *= 1.0 + 0.001 * (2 * q - 1.5) + 0.0005 * d
            path.append(level - 1.0)
        assert cum[1]["quantiles"][q - 1]["quantile"] == q
        assert cum[1]["quantiles"][q - 1]["values"] == pytest.approx(path)
        level, path = 1.0, []
        for _ in range(0, N_DATES, 5):  # every 5th date: 0, 5, 10
            level *= 1.0 + 0.002 * (2 * q - 1.5)
            path.append(level - 1.0)
        assert cum[5]["quantiles"][q - 1]["values"] == pytest.approx(path)
    assert len(cum[1]["t"]) == N_DATES and len(cum[5]["t"]) == 3
    assert cum[1]["t"][1] - cum[1]["t"][0] == 86_400_000  # epoch milliseconds
    # a factor that orders the returns perfectly: IC 1 on every date, no turnover, ranks persist
    assert set(payload["ic"]["ic"]) == {1.0}
    assert set(payload["turnover"]["turnover"]) == {0.0}
    assert set(payload["rank_autocorr"]["autocorr"]) == {1.0}
    assert payload["quantile_returns"]["quantile"][:5] == [1, 2, 3, 4, 5]
    spread = next(m for m in payload["metrics"] if m["key"] == "spread")["value"]
    assert spread == pytest.approx(0.001 * 8 + 0.0)  # Q5 minus Q1 at horizon 1: 8 symbols apart


def test_factor_monthly_ic_is_rebuilt_without_the_extended_report(panel: Table) -> None:
    report = factor_report(panel, "alpha", horizons=(1,), quantiles=5)
    assert report.ic_monthly is None
    payload = factor_payload(report)
    validate_payload(payload)
    assert payload["cumulative"] is None and payload["rank_autocorr"] is None
    month = payload["ic_monthly"]
    assert month["month"] == ["2024-01"] and month["n_dates"] == [N_DATES]
    assert month["mean_ic"] == [1.0]


def test_factor_payload_with_groups_and_alpha(panel: Table) -> None:
    groups = {f"S{s:02d}": "even" if s % 2 == 0 else "odd" for s in range(N_SYMBOLS)}
    market = {ts: 0.001 * d for d, ts in enumerate(DATES)}
    report = factor_report(
        panel, "alpha", horizons=(1, 5), groups=groups, extended=True, market_returns=market
    )
    payload = factor_payload(report)
    validate_payload(payload)
    assert sorted(set(payload["ic_by_group"]["group"])) == ["even", "odd"]
    assert payload["factor_alpha_beta"]["horizon"] == [1, 5]
    assert payload["spread_ci"]["horizon"] == [1, 5]


def test_factor_schema_rejects(panel: Table) -> None:
    payload = factor_payload(
        factor_report(panel, "alpha", horizons=(1, 5), extended=True), table=panel
    )
    for path, value, match in [
        (["ic", "horizon", 0], 99, "listed horizons"),
        (["ic", "ic", 0], "x", "finite numbers"),
        (["quantiles"], 1, "at least 2"),
        (["quantile_returns", "quantile", 0], 9, "in 1..5"),
        (["summary", "n_dates"], [1], "equal length"),
        (["cumulative", 0, "quantiles"], [], "5 series"),
        (["cumulative", 0, "quantiles", 0, "values"], [1.0], "entries"),
        (["turnover", "t"], [], "equal length"),
        (["ic_monthly", "month", 0], 202401, "strings"),
        (["rank_autocorr", "period"], [0], "equal length"),
    ]:
        _bad(payload, path, value, match)
    short = copy.deepcopy(payload)
    short["summary"] = {k: v[:1] for k, v in short["summary"].items()}
    with pytest.raises(ValueError, match="one row per horizon"):
        validate_payload(short)
    missing = {k: v for k, v in payload.items() if k != "ic_monthly"}
    with pytest.raises(ValueError, match="missing key 'ic_monthly'"):
        validate_payload(missing)


# ------------------------------------------------------------------------------ HFT


@pytest.fixture(scope="module")
def hft_run() -> tuple[Any, HftAsset]:
    asset = HftAsset("VN30F", tick_size=Decimal("0.5"), lot_size=Decimal(100))
    ms = 1_000_000
    tape = [
        depth_event(0, 0, 1, 100, 1),
        depth_event(0, 0, -1, 102, 1),
        trade_event(400 * ms, 400 * ms, -1, 99, 1),  # through our bid at 100
        depth_event(2_000 * ms, 2_000 * ms, 1, 110, 1),
        depth_event(2_000 * ms, 2_000 * ms, -1, 102, 0),
        depth_event(2_000 * ms, 2_000 * ms, -1, 112, 1),
        depth_event(3_000 * ms, 3_000 * ms, 1, 110, 1),
    ]
    bt = HftBacktest(
        tape,
        asset,
        latency=ConstantLatency(entry_ns=300_000, response_ns=200_000),
        queue=RiskAverseQueue(),
        initial_cash=1000,
        record_interval_ns=1_000 * ms,
    )
    bt.elapse(1 * ms)
    bt.submit_buy_ticks(1, 100, 2)
    bt.submit_sell_ticks(2, 130, 1)  # never reached: stays resting
    while bt.elapse(1_000 * ms):
        pass
    return bt.finish(), asset


def test_hft_payload_converts_ticks_lots_and_times(hft_run: tuple[Any, HftAsset]) -> None:
    result, asset = hft_run
    payload = hft_payload(result, asset, title="scripted", currency="VND")
    validate_payload(payload)
    _strict(payload)
    fills = payload["fills"]
    assert fills["price"] == [50.0]  # 100 ticks of 0.5
    assert fills["qty"] == [200.0]  # 2 lots of 100
    assert fills["side"] == ["buy"] and fills["maker"] == [True]
    assert fills["t"] == [400]  # milliseconds
    eq = payload["equity"]
    assert eq["value"] == [float(e) for e in result.equity]
    assert eq["t"] == [s[0] // 1_000_000 for s in result.samples]
    assert eq["position"][-1] == 200.0
    orders = payload["orders"]
    by_id = dict(zip(orders["order_id"], range(len(orders["order_id"])), strict=True))
    first = by_id[1]
    assert orders["entry_latency_us"][first] == pytest.approx(300.0)  # 300_000 ns
    assert orders["status"][first] == "filled" and orders["executed"][first] == 200.0
    # rests at 1.3 ms (send 1 ms + 0.3 ms entry latency) and fills at 400 ms
    assert orders["wait_ms"][first] == pytest.approx(398.7)
    assert orders["queue_ahead"][first] == pytest.approx(1.0)  # the one lot already at 100
    second = by_id[2]
    assert orders["wait_ms"][second] is None and orders["status"][second] == "new"
    metrics = {m["key"]: m["value"] for m in payload["metrics"]}
    assert metrics["fills"] == 1 and metrics["pnl"] == float(result.stats["pnl"])
    assert metrics["fill_ratio"] == pytest.approx(0.5)  # one of two orders executed
    assert payload["run"]["currency"] == "VND" and payload["run"]["tick_size"] == 0.5


def test_hft_needs_samples_and_schema_rejects(hft_run: tuple[Any, HftAsset]) -> None:
    result, asset = hft_run
    payload = hft_payload(result, asset)
    for path, value, match in [
        (["equity", "t"], list(reversed(payload["equity"]["t"])), "ascending"),
        (["fills", "side", 0], "hold", "buy or sell"),
        (["fills", "maker", 0], 1, "booleans"),
        (["equity", "mid", 0], "x", "finite numbers"),
        (["orders", "executed"], [], "equal length"),
        (["run", "tick_size"], "0.5", "finite number"),
    ]:
        _bad(payload, path, value, match)
    result_empty = copy.copy(result)
    result_empty.samples = []
    with pytest.raises(ValueError, match="record_interval_ns"):
        hft_payload(result_empty, asset)


# ------------------------------------------------------------------------------ event study

STAMPS = [T0_NS + i * DAY_NS for i in range(120)]


def _prices_with_jump(n_symbols: int, jump: float) -> tuple[dict, tuple, Table]:
    rng = random.Random(8)
    bench_ret = [0.0] + [rng.gauss(0.0004, 0.008) for _ in range(119)]
    bench = [100.0]
    for r in bench_ret[1:]:
        bench.append(bench[-1] * (1 + r))
    prices, symbols, stamps = {}, [], []
    for s in range(n_symbols):
        event_bar = 40 + 7 * s
        close = [50.0]
        for t in range(1, 120):  # return = benchmark return (+ jump on the event bar)
            close.append(close[-1] * (1 + bench_ret[t] + (jump if t == event_bar else 0.0)))
        prices[f"S{s}"] = (STAMPS, close)
        symbols.append(f"S{s}")
        stamps.append(STAMPS[event_bar])
    return prices, (STAMPS, bench), Table({"symbol": symbols, "ts": stamps})


def test_event_study_payload_recovers_a_planted_jump() -> None:
    prices, bench, events = _prices_with_jump(8, 0.02)
    result = event_study(
        events, prices, benchmark=bench, model="market_adjusted", window=(-3, 6), n_boot=50, seed=1
    )
    payload = event_study_payload(result, model="market_adjusted")
    validate_payload(payload)
    _strict(payload)
    group = payload["groups"][0]
    assert group["name"] == "all" and group["offset"] == list(range(-3, 7))
    for offset, car, avg_ar in zip(group["offset"], group["car"], group["avg_ar"], strict=True):
        assert car == pytest.approx(0.02 if offset >= 0 else 0.0, abs=1e-12)
        assert avg_ar == pytest.approx(0.02 if offset == 0 else 0.0, abs=1e-12)
    table = result.table
    assert group["t_stat"] == [v if v is None else pytest.approx(v) for v in table["t_stat"]]
    assert payload["events"]["car"] == pytest.approx([0.02] * 8)
    assert payload["window"] == [-3, 6] and payload["model"] == "market_adjusted"
    metrics = {m["key"]: m["value"] for m in payload["metrics"]}
    assert metrics["events"] == 8 and metrics["skipped"] == 0
    assert metrics["car_end"] == pytest.approx(0.02)


def test_event_study_groups_and_skipped_events() -> None:
    prices, bench, events = _prices_with_jump(8, 0.02)
    ghost = Table(
        {
            "symbol": [*events["symbol"], "ZZZ"],
            "ts": [*events["ts"], STAMPS[50]],
            "size": [float(i) for i in range(9)],
        }
    )
    result = event_study(
        ghost, prices, benchmark=bench, model="market_adjusted", window=(-3, 6),
        by_quantile="size", quantiles=2, n_boot=20, seed=1,
    )  # fmt: skip
    payload = event_study_payload(result)
    validate_payload(payload)
    assert [g["name"] for g in payload["groups"]] == ["all", "q1", "q2"]
    assert len(payload["skipped"]) == 1 and payload["skipped"][0][0] == "ZZZ"
    assert any("could not be measured" in w for w in payload["warnings"])
    for path, value, match in [
        (["window"], [5, -5], "first offset"),
        (["groups", 1, "name"], "all", "distinct"),
        (["groups", 0, "offset", 0], 99, "ascending"),
        (["events", "group", 0], "nope", "listed group"),
        (["skipped", 0], ["only", "two"], "symbol, time, reason"),
        (["groups"], [], "must not be empty"),
    ]:
        _bad(payload, path, value, match)


# ------------------------------------------------------------------------------ portfolio


def _block_returns() -> dict[str, list[float]]:
    rng = random.Random(11)
    f1 = [rng.gauss(0.0004, 0.01) for _ in range(400)]
    f2 = [rng.gauss(0.0003, 0.01) for _ in range(400)]
    out = {}
    for name, factor in (("A1", f1), ("A2", f1), ("A3", f1), ("B1", f2), ("B2", f2), ("B3", f2)):
        out[name] = [x + rng.gauss(0.0, 0.004) for x in factor]
    return out


@pytest.fixture(scope="module")
def blocks() -> dict[str, list[float]]:
    return _block_returns()


def test_portfolio_opt_payload_is_consistent(blocks: dict[str, list[float]]) -> None:
    names, rows = as_returns(blocks)
    allocations = {"hierarchical": herc(rows, names=names, n_clusters=2)}
    # the frontiers are asserted in the next test; the CVaR one is a pure-Python LP per point
    payload = portfolio_opt_payload(
        blocks, allocations, frontier_measures=("variance",), frontier_points=3
    )
    validate_payload(payload)
    _strict(payload)
    entry = payload["allocations"][0]
    assert sum(entry["weights"]) == pytest.approx(1.0)
    assert sum(entry["risk_contributions"]) == pytest.approx(1.0)  # Euler contributions add up
    assert entry["name"] == "hierarchical" and entry["method"] == "herc"
    tree = payload["tree"]
    assert sorted(tree["order"]) == list(range(6)) and len(tree["merges"]) == 5
    heights = [m["height"] for m in tree["merges"]]
    assert all(h >= 0 for h in heights)
    # two independent factor blocks: the 2-cluster cut recovers them
    labels = tree["clusters"]
    assert labels[0] == labels[1] == labels[2] != labels[3] and labels[3] == labels[4] == labels[5]
    assert tree["clusters_from"] == "hierarchical"
    # leaf order keeps each block together
    first_three = {names[i] for i in tree["order"][:3]}
    assert first_three in ({"A1", "A2", "A3"}, {"B1", "B2", "B3"})
    assert payload["correlation"]["assets"] == [names[i] for i in tree["order"]]


def test_portfolio_opt_frontiers_are_efficient(blocks: dict[str, list[float]]) -> None:
    # 120 scenarios: the CVaR linear programme grows with the number of scenarios
    sample = {name: series[:120] for name, series in blocks.items()}
    payload = portfolio_opt_payload(
        sample, frontier_measures=("variance", "cvar"), frontier_points=9
    )
    validate_payload(payload)
    assert [f["measure"] for f in payload["frontiers"]] == ["variance", "cvar"]
    assert {a["name"] for a in payload["allocations"]} >= {"equal_weight", "min_variance", "hrp"}
    var = payload["frontiers"][0]
    assert var["annualised"] is True
    assert var["return"] == sorted(var["return"])
    assert all(b >= a - 1e-9 for a, b in zip(var["risk"], var["risk"][1:], strict=False))
    for p in var["points"]:  # no allocation beats the frontier at its own return
        lo, hi = var["return"][0], var["return"][-1]
        if lo <= p["return"] <= hi:
            at = _interp(var["return"], var["risk"], p["return"])
            assert p["risk"] >= at - 1e-4
    cvar = payload["frontiers"][1]
    assert cvar["annualised"] is False and len(cvar["risk"]) == len(cvar["return"])
    assert all(r > 0 for r in cvar["risk"])
    min_var = next(a for a in payload["allocations"] if a["name"] == "min_variance")
    assert min_var["volatility"] == pytest.approx(
        min(a["volatility"] for a in payload["allocations"]), rel=1e-3
    )


def test_portfolio_opt_frontiers_end_at_the_capped_maximum(
    blocks: dict[str, list[float]],
) -> None:
    sample = {name: series[:120] for name, series in blocks.items()}
    means = sorted((sum(series) / 120 for series in sample.values()), reverse=True)
    top = 0.3 * sum(means[:3]) + 0.1 * means[3]  # filling the best assets first
    payload = portfolio_opt_payload(
        sample,
        {"equal_weight": equal_weight(list(sample))},
        constraints=Constraints(upper=0.3),
        frontier_measures=("variance", "cvar"),
        frontier_points=5,
    )
    for line in payload["frontiers"]:
        assert len(line["risk"]) == len(line["return"]) == 5
        assert line["return"][-1] == pytest.approx(top * 252, rel=1e-6)
        assert all(b >= a - 1e-9 for a, b in zip(line["risk"], line["risk"][1:], strict=False))
    assert [w for w in payload["warnings"] if "frontier" in w] == [
        f"Efficient frontier ends at {top * 252:.1%} expected return, the highest the "
        "constraints allow.",
        f"The CVaR 95% frontier ends at {top * 252:.1%} expected return, the highest the "
        "constraints allow.",
    ]


def _interp(xs: list[float], ys: list[float], x: float) -> float:
    for (x0, y0), (x1, y1) in zip(
        zip(xs, ys, strict=True), list(zip(xs, ys, strict=True))[1:], strict=False
    ):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    raise AssertionError("return outside the frontier")


def test_portfolio_opt_rejects_bad_input_and_payloads(blocks: dict[str, list[float]]) -> None:
    with pytest.raises(ValueError, match="at least three assets"):
        portfolio_opt_payload({k: blocks[k] for k in ("A1", "B1")})
    with pytest.raises(ValueError, match="frontier_measures"):
        portfolio_opt_payload(blocks, frontier_measures=("sharpe",))
    names, rows = as_returns(blocks)
    other = herc(rows, names=tuple(reversed(names)))
    with pytest.raises(ValueError, match="not over the return columns"):
        portfolio_opt_payload(blocks, {"x": other})
    payload = portfolio_opt_payload(
        blocks, {"h": herc(rows, names=names)}, frontier_measures=("variance",)
    )
    for path, value, match in [
        (["tree", "order"], [0, 1, 2, 3, 4, 4], "permutation"),
        (["tree", "merges"], [], "5 entries"),
        (["tree", "merges", 0, "left"], 99, "earlier nodes"),
        (["allocations", 0, "weights"], [1.0], "6 entries"),
        (["allocations", 0, "converged"], "yes", "boolean"),
        (["frontiers", 0, "points", 0, "name"], "ghost", "allocation"),
        (["frontiers", 0, "return"], [0.0], "entries"),
        (["correlation", "assets", 0], "ZZ", "permutation"),
        (["volatility"], [0.1], "6 entries"),
        (["assets"], ["A", "B"], "at least three"),
    ]:
        _bad(payload, path, value, match)


# ------------------------------------------------------------------------------ rendering


def test_every_kind_renders_and_writes(
    tmp_path: Path,
    search: dict[str, Any],
    panel: Table,
    hft_run: tuple[Any, HftAsset],
    blocks: dict[str, list[float]],
) -> None:
    prices, bench, events = _prices_with_jump(6, 0.01)
    study_result = event_study(events, prices, benchmark=bench, window=(-2, 4), n_boot=20)
    payloads = {
        "optimization": optimization_payload(
            search["result"], walk_forward=search["walk"], study=search["study"]
        ),
        "factor": factor_payload(factor_report(panel, "alpha", horizons=(1, 5)), table=panel),
        "hft": hft_payload(*hft_run),
        "event_study": event_study_payload(study_result),
        "portfolio_opt": portfolio_opt_payload(blocks, frontier_measures=("variance",)),
    }
    for kind, payload in payloads.items():
        html = render_dashboard(payload)
        assert f'"kind":"{kind}"' in html and "<script" in html
        target = write_dashboard(payload, tmp_path / f"{kind}.html")
        assert target.read_text(encoding="utf-8") == html
    hostile = copy.deepcopy(payloads["event_study"])
    hostile["title"] = "</script><script>alert(1)</script>"
    hostile["groups"][0]["name"] = "</script>"
    hostile["events"]["group"] = ["</script>"] * len(hostile["events"]["group"])
    html = render_dashboard(hostile)
    assert "</script><script>alert" not in html
    assert not math.isnan(len(html))


def test_scenario_frontier_solves_the_last_point_at_the_tracking_error_limit() -> None:
    rng = random.Random(505)
    n = rng.randint(3, 8)
    rows = [[rng.gauss(0.0004 * (i % 3), 0.008 + 0.002 * i) for i in range(n)] for _ in range(80)]
    mu = [sum(col) / 80 for col in zip(*rows, strict=True)]
    constraints = Constraints(
        long_only=False, lower=-0.3, upper=0.6, benchmark=[1 / n] * n,
        tracking_error=rng.choice([0.001, 0.002, 0.004]),
    )  # fmt: skip
    names = [f"a{i}" for i in range(n)]
    frontier, warnings = _scenario_frontier(rows, mu, "semi_variance", constraints, 8, 1.0, names)
    assert not [w for w in warnings if "could not" in w]
    assert len(frontier["return"]) == len(frontier["risk"]) == 8
    assert all(b >= a - 1e-12 for a, b in zip(frontier["risk"], frontier["risk"][1:], strict=False))
