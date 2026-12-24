"""Schemas of the research dashboards: ``optimization``, ``factor``, ``hft``, ``event_study``,
``portfolio_opt``.  :func:`vietquant.viz.dashboard.validate_payload` dispatches here; the
checks raise ``ValueError("invalid dashboard payload: ...")`` like the others."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vietquant.viz.dashboard import (
    _check_matrix,
    _fail,
    _is_number,
    _list,
    _mapping,
    _numbers,
    _record,
    _require,
    _sized,
    _strings,
)

KINDS = ("optimization", "factor", "hft", "event_study", "portfolio_opt")
_VERDICTS = ("insufficient", "not_significant", "significant")
_ELIGIBILITY = ("blocked", "limited", "eligible_within_record")
_SIDES = ("buy", "sell")


def _cols(obj: object, where: str, spec: Mapping[str, str]) -> int:
    """Parallel columns of one length.  Kinds: ``num``, ``num?``, ``int``, ``int?``, ``str``,
    ``bool``, ``side``, ``mixed?`` (number, string or null)."""
    node = _mapping(obj, where)
    _require(node, tuple(spec), where)
    lengths: set[int] = set()
    for key, kind in spec.items():
        here = f"{where}.{key}"
        items = _list(node[key], here)
        lengths.add(len(items))
        for item in items:
            if kind in ("num", "num?"):
                if not (_is_number(item) or (item is None and kind == "num?")):
                    raise _fail(f"{here} must contain only finite numbers")
            elif kind in ("int", "int?"):
                ok = isinstance(item, int) and not isinstance(item, bool)
                if not (ok or (item is None and kind == "int?")):
                    raise _fail(f"{here} must contain only integers")
            elif kind == "str":
                if not isinstance(item, str):
                    raise _fail(f"{here} must contain only strings")
            elif kind == "bool":
                if not isinstance(item, bool):
                    raise _fail(f"{here} must contain only booleans")
            elif kind == "side":
                if item not in _SIDES:
                    raise _fail(f"{here} must contain only buy or sell")
            elif kind == "mixed?":
                if item is not None and not (_is_number(item) or isinstance(item, str)):
                    raise _fail(f"{here} must contain numbers, strings or null")
            else:  # pragma: no cover - programming error
                raise AssertionError(kind)
    if len(lengths) > 1:
        raise _fail(f"{where} columns must have equal length")
    return lengths.pop() if lengths else 0


def _named_columns(
    obj: object, where: str, n: int, kinds: Mapping[str, str] | None, kind: str
) -> list[str]:
    """``{name: column}`` of ``n`` entries each; ``kinds`` (name -> num|cat) constrains params."""
    node = _mapping(obj, where)
    for name, col in node.items():
        here = f"{where}.{name}"
        items = _list(col, here)
        if len(items) != n:
            raise _fail(f"{here} must have {n} entries")
        numeric = kinds is None or kinds.get(name) != "cat"
        for item in items:
            if item is None:
                continue
            if kind == "metrics" or numeric:
                if not _is_number(item):
                    raise _fail(f"{here} must contain only finite numbers or null")
            elif not isinstance(item, str):
                raise _fail(f"{here} must contain only strings or null")
    return list(node)


def _param_kinds(value: object, where: str) -> Mapping[str, str]:
    node = _mapping(value, where)
    for name, kind in node.items():
        if kind not in ("num", "cat"):
            raise _fail(f"{where}.{name} must be num or cat")
    return node


def _check_walk_forward(w: object) -> None:
    node = _mapping(w, "walk_forward")
    _require(
        node,
        ("stitched", "folds", "param_kinds", "stability", "selection_percentile", "oos_metrics"),
        "walk_forward",
    )
    stitched = _mapping(node["stitched"], "walk_forward.stitched")
    _require(stitched, ("t", "equity", "initial"), "walk_forward.stitched")
    t = _numbers(stitched["t"], "walk_forward.stitched.t")
    _sized(stitched["equity"], len(t), "walk_forward.stitched.equity", nullable=False)
    if not t:
        raise _fail("walk_forward.stitched must not be empty")
    if not _is_number(stitched["initial"]):
        raise _fail("walk_forward.stitched.initial must be a finite number")
    folds = _mapping(node["folds"], "walk_forward.folds")
    n = _cols(
        folds,
        "walk_forward.folds",
        {
            "fold": "int", "train_start": "int", "train_end": "int", "test_start": "int",
            "test_end": "int", "train_score": "num?", "test_score": "num?", "test_return": "num?",
            "percentile": "num?", "n_candidates": "int",
        },
    )  # fmt: skip
    if not n:
        raise _fail("walk_forward.folds must not be empty")
    kinds = _param_kinds(node["param_kinds"], "walk_forward.param_kinds")
    _require(folds, ("params",), "walk_forward.folds")
    named = _named_columns(folds["params"], "walk_forward.folds.params", n, kinds, "params")
    if sorted(named) != sorted(kinds):
        raise _fail("walk_forward.folds.params must hold exactly the param_kinds names")
    stability = _mapping(node["stability"], "walk_forward.stability")
    for name in stability:
        if name not in kinds:
            raise _fail(f"walk_forward.stability names unknown parameter {name!r}")
        _record(
            stability[name], f"walk_forward.stability.{name}",
            {"kind": "str", "stability": "num?", "change_rate": "num?"},
        )  # fmt: skip
    _record({"v": node["selection_percentile"]}, "walk_forward.selection_percentile", {"v": "num?"})
    for key, value in _mapping(node["oos_metrics"], "walk_forward.oos_metrics").items():
        _record({"v": value}, f"walk_forward.oos_metrics.{key}", {"v": "num?"})


def _check_optimization(p: Mapping[str, Any]) -> None:
    _require(
        p,
        ("objective", "trials", "best", "importance", "marginal", "study", "walk_forward"),
        "payload",
    )
    if p["trials"] is None and p["walk_forward"] is None:
        raise _fail("an optimization payload needs trials or walk_forward")
    if not isinstance(p["objective"], str):
        raise _fail("objective must be a string")
    if p["trials"] is not None:
        t = _mapping(p["trials"], "trials")
        n = _cols(
            t, "trials",
            {"trial": "int", "budget": "num", "score": "num?", "cached": "bool"},
        )  # fmt: skip
        if not n:
            raise _fail("trials must not be empty")
        _require(t, ("params", "metrics"), "trials")
        kinds = _param_kinds(p.get("param_kinds"), "param_kinds")
        named = _named_columns(t["params"], "trials.params", n, kinds, "params")
        if sorted(named) != sorted(kinds):
            raise _fail("trials.params must hold exactly the param_kinds names")
        _named_columns(t["metrics"], "trials.metrics", n, None, "metrics")
        best = _record(p["best"], "best", {"trial": "num", "score": "num"})
        if best["trial"] not in t["trial"]:
            raise _fail("best.trial must be one of trials.trial")
        _mapping(best.get("params"), "best.params")
        for key, value in _mapping(best.get("metrics"), "best.metrics").items():
            _record({"v": value}, f"best.metrics.{key}", {"v": "num?"})
        for i, entry in enumerate(_list(p["importance"], "importance")):
            item = _record(
                entry, f"importance[{i}]", {"param": "str", "importance": "num", "n": "num"}
            )
            if item["param"] not in kinds or not 0 <= item["importance"] <= 1:
                raise _fail(f"importance[{i}] must name a parameter with a share in [0, 1]")
        for name, entry in _mapping(p["marginal"], "marginal").items():
            if name not in kinds:
                raise _fail(f"marginal names unknown parameter {name!r}")
            node = _mapping(entry, f"marginal.{name}")
            _require(node, ("kind", "x", "y", "n"), f"marginal.{name}")
            size = len(_list(node["x"], f"marginal.{name}.x"))
            if node["kind"] == "cat":
                _strings(node["x"], f"marginal.{name}.x")
            else:
                _numbers(node["x"], f"marginal.{name}.x")
            _sized(node["y"], size, f"marginal.{name}.y", nullable=False)
            _sized(node["n"], size, f"marginal.{name}.n", nullable=False)
    elif p["best"] is not None or p["importance"] or p["marginal"]:
        raise _fail("best, importance and marginal need trials")
    if p["study"] is not None:
        s = _record(
            p["study"], "study",
            {"n_trials": "num", "n_unique_configs": "num", "deflated_sharpe": "num?",
             "expected_max_sharpe": "num?", "best_sharpe": "num?", "pbo": "num?", "verdict": "str"},
        )  # fmt: skip
        if s["verdict"] not in _VERDICTS:
            raise _fail(f"study.verdict must be one of {', '.join(_VERDICTS)}")
        # optional: payloads written before eligibility labels existed still render
        if s.get("eligibility") is not None and s["eligibility"] not in _ELIGIBILITY:
            raise _fail(f"study.eligibility must be one of {', '.join(_ELIGIBILITY)}")
        _strings(s.get("eligibility_reasons", []), "study.eligibility_reasons")
        _strings(s.get("notes", []), "study.notes")
    if p["walk_forward"] is not None:
        _check_walk_forward(p["walk_forward"])


def _check_factor(p: Mapping[str, Any]) -> None:
    _require(
        p,
        (
            "factor",
            "horizons",
            "quantiles",
            "ic",
            "summary",
            "quantile_returns",
            "turnover",
            "ic_monthly",
        ),
        "payload",
    )
    horizons = _numbers(p["horizons"], "horizons")
    q = p["quantiles"]
    if not horizons or isinstance(q, bool) or not isinstance(q, int) or q < 2:
        raise _fail("horizons must not be empty and quantiles must be an integer of at least 2")
    known = set(horizons)

    def horizon_ok(col: Sequence[Any], where: str) -> None:
        if not set(col) <= known:
            raise _fail(f"{where} must only use the listed horizons")

    _cols(p["ic"], "ic", {"t": "int", "horizon": "int", "ic": "num?"})
    horizon_ok(p["ic"]["horizon"], "ic.horizon")
    n = _cols(
        p["summary"], "summary",
        {"horizon": "int", "mean_ic": "num?", "std_ic": "num?", "ic_ir": "num?", "t_stat": "num?",
         "hit_rate": "num?", "n_dates": "int"},
    )  # fmt: skip
    if n != len(horizons):
        raise _fail("summary must have one row per horizon")
    _cols(
        p["quantile_returns"], "quantile_returns",
        {"horizon": "int", "quantile": "int", "mean_return": "num?", "count": "int"},
    )  # fmt: skip
    if not set(p["quantile_returns"]["quantile"]) <= set(range(1, q + 1)):
        raise _fail(f"quantile_returns.quantile must be in 1..{q}")
    horizon_ok(p["quantile_returns"]["horizon"], "quantile_returns.horizon")
    _cols(p["turnover"], "turnover", {"t": "int", "quantile": "int", "turnover": "num?"})
    _cols(
        p["ic_monthly"], "ic_monthly",
        {"month": "str", "horizon": "int", "mean_ic": "num?", "n_dates": "int"},
    )  # fmt: skip
    if p.get("cumulative") is not None:
        for i, entry in enumerate(_list(p["cumulative"], "cumulative")):
            node = _mapping(entry, f"cumulative[{i}]")
            _require(node, ("horizon", "t", "quantiles"), f"cumulative[{i}]")
            m = len(_numbers(node["t"], f"cumulative[{i}].t"))
            series = _list(node["quantiles"], f"cumulative[{i}].quantiles")
            if len(series) != q:
                raise _fail(f"cumulative[{i}].quantiles must have {q} series")
            for s in series:
                item = _mapping(s, f"cumulative[{i}].quantiles[]")
                _require(item, ("quantile", "values"), f"cumulative[{i}].quantiles[]")
                _sized(item["values"], m, f"cumulative[{i}].quantiles[].values", nullable=False)
    optional = {
        "rank_autocorr": {"ts": "int", "period": "int", "autocorr": "num?"},
        "ic_by_group": {"group": "str", "horizon": "int", "mean_ic": "num?", "std_ic": "num?",
                        "t_stat": "num?", "p_value": "num?", "n_dates": "int"},
        "factor_returns": {"ts": "int", "horizon": "int", "factor_return": "num?"},
        "spread_ci": {"horizon": "int", "mean_spread": "num?", "se": "num?", "t_stat": "num?",
                      "p_value": "num?", "ci_low": "num?", "ci_high": "num?", "n_dates": "int"},
        "factor_alpha_beta": {"horizon": "int", "alpha": "num?", "beta": "num?", "alpha_t": "num?",
                              "beta_t": "num?", "alpha_p": "num?", "beta_p": "num?", "r2": "num?",
                              "n": "int"},
    }  # fmt: skip
    for key, spec in optional.items():
        if p.get(key) is not None:
            _cols(p[key], key, spec)


def _check_hft(p: Mapping[str, Any]) -> None:
    _require(p, ("run", "equity", "fills", "orders", "stats"), "payload")
    _record(
        p["run"], "run",
        {"symbol": "str", "tick_size": "num", "lot_size": "num", "multiplier": "num",
         "currency": "str", "events": "num", "start_ms": "num", "end_ms": "num"},
    )  # fmt: skip
    n = _cols(p["equity"], "equity", {"t": "int", "value": "num", "position": "num", "mid": "num?"})
    if not n:
        raise _fail("equity must not be empty")
    if p["equity"]["t"] != sorted(p["equity"]["t"]):
        raise _fail("equity.t must be ascending")
    _cols(
        p["fills"], "fills",
        {"t": "int", "side": "side", "price": "num", "qty": "num", "maker": "bool", "fee": "num",
         "order_id": "int"},
    )  # fmt: skip
    _cols(
        p["orders"], "orders",
        {"order_id": "int", "side": "side", "status": "str", "qty": "num", "executed": "num",
         "sent_ms": "num", "entry_latency_us": "num?", "queue_ahead": "num?", "wait_ms": "num?"},
    )  # fmt: skip
    _mapping(p["stats"], "stats")


def _check_event_study(p: Mapping[str, Any]) -> None:
    _require(p, ("window", "groups", "events", "skipped"), "payload")
    window = _numbers(p["window"], "window")
    if len(window) != 2 or window[0] > window[1]:
        raise _fail("window must be [first offset, last offset]")
    groups = _list(p["groups"], "groups")
    if not groups:
        raise _fail("groups must not be empty")
    names = []
    for i, g in enumerate(groups):
        where = f"groups[{i}]"
        _require(_mapping(g, where), ("name",), where)
        if not isinstance(g["name"], str):
            raise _fail(f"{where}.name must be a string")
        names.append(g["name"])
        _cols(
            g, where,
            {"offset": "int", "avg_ar": "num?", "ar_t_stat": "num?", "car": "num?", "se": "num?",
             "t_stat": "num?", "p_value": "num?", "ci_low": "num?", "ci_high": "num?", "n": "int"},
        )  # fmt: skip
        if g["offset"] != sorted(g["offset"]):
            raise _fail(f"{where}.offset must be ascending")
    if len(set(names)) != len(names):
        raise _fail("group names must be distinct")
    _cols(p["events"], "events", {"symbol": "str", "t": "int?", "group": "str", "car": "num?"})
    if not set(p["events"]["group"]) <= set(names):
        raise _fail("events.group must name a listed group")
    for i, row in enumerate(_list(p["skipped"], "skipped")):
        if len(_strings(row, f"skipped[{i}]")) != 3:
            raise _fail(f"skipped[{i}] must be [symbol, time, reason]")


def _check_portfolio_opt(p: Mapping[str, Any]) -> None:
    _require(
        p,
        ("assets", "allocations", "frontiers", "tree", "correlation", "periods_per_year"),
        "payload",
    )
    assets = _strings(p["assets"], "assets")
    n = len(assets)
    if n < 3 or len(set(assets)) != n:
        raise _fail("assets must list at least three distinct names")
    allocations = _list(p["allocations"], "allocations")
    if not allocations:
        raise _fail("allocations must not be empty")
    labels = []
    for i, a in enumerate(allocations):
        where = f"allocations[{i}]"
        node = _record(
            a, where,
            {"name": "str", "method": "str", "volatility": "num", "expected_return": "num",
             "effective_n": "num?", "converged": "bool"},
        )  # fmt: skip
        labels.append(node["name"])
        _sized(node.get("weights"), n, f"{where}.weights", nullable=False)
        _sized(node.get("risk_contributions"), n, f"{where}.risk_contributions", nullable=False)
        _strings(node.get("notes", []), f"{where}.notes")
    if len(set(labels)) != len(labels):
        raise _fail("allocation names must be distinct")
    for i, f in enumerate(_list(p["frontiers"], "frontiers")):
        where = f"frontiers[{i}]"
        node = _record(f, where, {"measure": "str", "label": "str", "annualised": "bool"})
        m = len(_numbers(node.get("risk"), f"{where}.risk"))
        _sized(node.get("return"), m, f"{where}.return", nullable=False)
        for j, pt in enumerate(_list(node.get("points"), f"{where}.points")):
            point = _record(
                pt, f"{where}.points[{j}]", {"name": "str", "risk": "num", "return": "num"}
            )
            if point["name"] not in labels:
                raise _fail(f"{where}.points[{j}] must name an allocation")
    tree = _mapping(p["tree"], "tree")
    _require(tree, ("linkage", "distance", "order", "merges", "clusters", "clusters_from"), "tree")
    order = _list(tree["order"], "tree.order")
    if sorted(order) != list(range(n)):
        raise _fail("tree.order must be a permutation of the asset indices")
    merges = _list(tree["merges"], "tree.merges")
    if len(merges) != n - 1:
        raise _fail(f"tree.merges must have {n - 1} entries")
    for i, m in enumerate(merges):
        where = f"tree.merges[{i}]"
        node = _record(m, where, {"left": "num", "right": "num", "height": "num", "size": "num"})
        if not (0 <= node["left"] < n + i and 0 <= node["right"] < n + i and node["height"] >= 0):
            raise _fail(f"{where} must join earlier nodes at a nonnegative height")
    if tree["clusters"] is not None:
        _sized(tree["clusters"], n, "tree.clusters", nullable=False)
    corr = _mapping(p["correlation"], "correlation")
    _require(corr, ("assets", "matrix"), "correlation")
    if sorted(_strings(corr["assets"], "correlation.assets")) != sorted(assets):
        raise _fail("correlation.assets must be a permutation of the asset names")
    _check_matrix(corr["matrix"], n, n, "correlation.matrix")
    _sized(p.get("volatility"), n, "volatility", nullable=False)


CHECKS: Mapping[str, Callable[[Mapping[str, Any]], None]] = {
    "optimization": _check_optimization,
    "factor": _check_factor,
    "hft": _check_hft,
    "event_study": _check_event_study,
    "portfolio_opt": _check_portfolio_opt,
}
