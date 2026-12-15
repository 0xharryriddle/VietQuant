"""The ``kind = "regime"`` dashboard payload of the regime study."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from vietquant.regimes.classify import (
    REGIME_LABELS,
    VOLATILITY_INDICATORS,
)
from vietquant.regimes.study.common import LOOK_AHEAD_NOTE, _equity, _fin, _fins, _ms
from vietquant.tables import Table


def _metric(key: str, label: str, value: Any, fmt: str) -> dict[str, Any]:
    return {"key": key, "label": label, "value": _fin(value), "format": fmt}


def _table_cols(table: Table, columns: Sequence[str]) -> dict[str, list[Any]]:
    return {c: [_fin(v) if isinstance(v, float) else v for v in table[c]] for c in columns}


def _build_payload(ctx: dict[str, Any]) -> dict[str, Any]:
    cfg, base, spec = ctx["cfg"], ctx["base"], ctx["spec"]
    tables, summary = ctx["tables"], ctx["summary"]
    ts = [_ms(t) for t in base.table["ts"]]
    reg = summary["regimes"]
    metrics = [
        _metric("bars", "Bars", len(ts), "int"),
        _metric("switches", "Switches", reg["n_switches"], "int"),
        _metric("switches_single", "Switches (raw)", reg["n_switches_single_threshold"], "int"),
        _metric("mean_spell", "Mean spell", reg["mean_spell"], "periods"),
        _metric("indicator_lag", "Decision lag", reg["decision_lag_bars"], "periods"),
        _metric("short_spells", "Spells < lag", reg["share_spells_shorter_than_lag"], "pct"),
    ]  # fmt: skip
    if "acf" in summary:
        metrics += [
            _metric("acf_ret", "ACF(1) returns", summary["acf"]["returns"]["lag1"], "ratio"),
            _metric("acf_abs", "ACF(1) |returns|", summary["acf"]["abs_returns"]["lag1"], "ratio"),
        ]
    for key, row in summary.get("uses", {}).get("series", {}).items():
        if key.endswith("_base"):
            name = key[:-5].replace("_", " ").capitalize()
            metrics.append(_metric(f"sharpe_{key}", f"{name} Sharpe", row["sharpe"], "ratio"))
        elif key.endswith("_filter"):
            name = key[:-7].replace("_", " ").capitalize() + " Sharpe, gated"
            metrics.append(_metric(f"sharpe_{key}", name, row["sharpe"], "ratio"))
    v = summary.get("validation")
    if v:
        wf = v["walk_forward"]["stitched_sharpe"]
        metrics.append(_metric("wf_sharpe", "Walk-forward Sharpe", wf, "ratio"))
        if v.get("random"):
            pct = v["random"]["percentile"]
            share = None if pct is None else pct / 100
            metrics.append(_metric("random_pct", "Beats random", share, "pct"))
            p_value = v["random"]["p_value"]
            metrics.append(_metric("random_p", "Random p-value", p_value, "ratio"))
        if v.get("holdout"):
            hold = v["holdout"]["sharpe"]
            metrics.append(_metric("holdout_sharpe", "Holdout Sharpe", hold, "ratio"))
    payload: dict[str, Any] = {
        "kind": "regime",
        "title": cfg["title"],
        "subtitle": (
            f"{cfg['symbol']} · {spec.volatility} × {spec.direction} · {len(ts)} bars · "
            f"{ctx['loaded'].source}"
        ),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warnings": list(summary["warnings"]),
        "metrics": metrics,
        "price": {
            "symbol": cfg["symbol"],
            "labels": list(REGIME_LABELS),
            "t": ts,
            "close": [float(x) for x in base.table["close"]],
            "regime": base.labels,
            "regime_single": list(tables["regimes"]["regime_single_threshold"]),
        },
    }
    ind = ctx["indicator_values"]
    panels = []
    for name in cfg["indicators"]:
        is_vol = name in VOLATILITY_INDICATORS
        q = spec.vol_quantile if is_vol else spec.dir_quantile
        main = name in (spec.volatility, spec.direction)
        panels.append(
            {
                "name": name,
                "axis": "volatility" if is_vol else "direction",
                "values": ind["values"][name],
                "pct": ind["pct"][name],
                "enter": q + spec.hysteresis if main else None,
                "exit": q - spec.hysteresis if main else None,
                "quantile": q if main else None,
                "lag": summary["indicators"]["lags"][name],
            }
        )
    names = cfg["indicators"]
    corr = {(r["a"], r["b"]): r["pearson"] for r in tables["indicator_correlation"].rows()}
    payload["indicators"] = {
        "panels": panels,
        "correlation": {"names": names, "matrix": [[_fin(corr[(a, b)]) for b in names]
                                                    for a in names]},
    }  # fmt: skip
    if "acf" in tables:
        t = tables["acf"]
        sel = {}
        for series in ("returns", "abs_returns"):
            idx = [i for i, s in enumerate(t["series"]) if s == series]
            sel[series] = {
                c: [(_fin(t[c][i]) if c != "lag" else int(t[c][i])) for i in idx]
                for c in ("lag", "acf", "lower", "upper", "p_value")
            }
            sel[series]["ljung_box_p"] = summary["acf"][series]["ljung_box_p"]
        payload["acf"] = sel
    labels_present = [r for r in REGIME_LABELS]
    pt = tables["persistence_transition"]
    tm = {(r["from"], r["to"]): _fin(r["prob"]) for r in pt.rows()}
    present = [r for r in labels_present if any(k[0] == r for k in tm)]
    spells = tables["persistence_spells"]
    payload["persistence"] = {
        "labels": present,
        "matrix": [[tm.get((a, b)) for b in present] for a in present],
        "spell_regime": list(spells["regime"]),
        "spell_length": [int(x) for x in spells["length"]],
        "lag": reg["decision_lag_bars"],
    }
    payload["whipsaw"] = _table_cols(
        tables["whipsaw"], ["variant", "n_switches", "spells", "mean_spell",
                            "share_shorter_than_lag"]
    )  # fmt: skip
    perf = tables["regime_performance"]
    subjects = list(dict.fromkeys(perf["subject"]))
    payload["performance"] = {
        "subjects": [
            {
                "name": s,
                **_table_cols(
                    Table({c: [v for v, sub in zip(perf[c], perf["subject"], strict=True)
                               if sub == s] for c in perf.columns}),
                    ["regime", "bars", "share", "ann_return", "ann_vol", "sharpe", "hit_rate",
                     "max_drawdown"],
                ),
            }
            for s in subjects
        ]
    }  # fmt: skip
    if "uses_returns" in tables:
        ur = tables["uses_returns"]
        payload["uses"] = {
            "t": ts,
            "series": [
                {
                    "key": r["key"],
                    "strategy": r["strategy"],
                    "use": r["use"],
                    "equity": _equity(list(ur[r["key"]])),
                    "sharpe": _fin(r["sharpe"]),
                    "ann_return": _fin(r["ann_return"]),
                    "max_drawdown": _fin(r["max_drawdown"]),
                    "exposure": _fin(r["exposure"]),
                }
                for r in tables["uses_summary"].rows()
            ],
        }
    la = tables["lookahead"]
    payload["lookahead"] = {
        "note": LOOK_AHEAD_NOTE,
        "label_agreement": summary["lookahead"]["label_agreement"],
        **_table_cols(la, ["strategy", "variant", "label", "look_ahead", "sharpe", "ann_return",
                           "sharpe_vs_causal"]),
    }  # fmt: skip
    if ctx["hmm_info"] is not None:
        f = ctx["hmm_info"]["filtered"]
        s = ctx["hmm_info"]["smoothed"]
        k = summary["hmm"]["n_states"]
        feats = summary["hmm"]["features"]
        hp = tables["hmm_params"]
        payload["hmm"] = {
            "t": [_ms(x) for x in f["ts"]],
            "filtered": [list(f[f"p_state_{j}"]) for j in range(k)],
            "smoothed": [list(s[f"p_state_{j}"]) for j in range(k)],
            "features": feats,
            "means": [[_fin(hp[f"mean_{x}"][j]) for x in feats] for j in range(k)],
            "variances": [[_fin(hp[f"var_{x}"][j]) for x in feats] for j in range(k)],
            "transition": [
                [_fin(r["prob"]) for r in tables["hmm_transition"].rows() if r["from"] == i]
                for i in range(k)
            ],
            "in_sample": summary["hmm"]["parameters_in_sample"],
        }
    if ctx["jump_info"] is not None:
        on, back = ctx["jump_info"]["online"], ctx["jump_info"]["insample"]
        js = summary["jump"]
        k = js["n_states"]
        payload["jump"] = {
            "t": [_ms(x) for x in on["ts"]],
            "online": [_fins(list(on[f"p_state_{j}"])) for j in range(k)],
            "insample": [_fins(list(back[f"p_state_{j}"])) for j in range(k)],
            "states": js["states"],
            "transition": [
                [_fin(r["prob"]) for r in tables["jump_transition"].rows() if r["from"] == i]
                for i in range(k)
            ],
            "features": js["features"],
            "jump_penalty": js["jump_penalty"],
            "label_agreement": js["label_agreement"],
            "in_sample": js["parameters_in_sample"],
        }
    if ctx["trade_info"]:
        payload["trades"] = {"strategies": list(ctx["trade_info"].values())}
    if "snooping" in summary:
        payload["snooping"] = summary["snooping"]
    if ctx["validation_info"] is not None:
        vi = dict(ctx["validation_info"])
        folds = vi["folds"]
        vi["folds"] = {
            "fold": folds["fold"],
            "oos_start": [_ms(x) for x in folds["oos_start"]],
            "oos_end": [_ms(x) for x in folds["oos_end"]],
            "sign": folds["sign"],
            "q": _fins(folds["q"]),
            "is_sharpe": _fins(folds["is_sharpe"]),
            "oos_sharpe": _fins(folds["oos_sharpe"]),
        }
        vi["curve"] = {k: _fins(v) if k != "sign" else v for k, v in vi["curve"].items()}
        vi["stability"] = summary["validation"]["walk_forward"]["stability"]
        vi["stitched_sharpe"] = summary["validation"]["walk_forward"]["stitched_sharpe"]
        payload["validation"] = vi
    return payload
