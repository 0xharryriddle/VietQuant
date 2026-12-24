"""Regime study sections computed from the data alone: ACF, indicators, regimes, HMM, jump."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any

from vietquant.core.spec import (
    LabConfigError,
)
from vietquant.data.bars import MarketData
from vietquant.regimes.classify import (
    _DIR_WINDOW_MIN,
    REGIME_LABELS,
    VOLATILITY_INDICATORS,
    RegimeResult,
    RegimeSpec,
    apply_hysteresis,
)
from vietquant.regimes.hmm import _feature_rows, hmm_regimes
from vietquant.regimes.jump import jump_regimes
from vietquant.regimes.persistence import indicator_lag, regime_persistence
from vietquant.regimes.study.common import _classified, _fin, _fins, _iso
from vietquant.tables import Table

_LAG_KIND = {
    "realized_vol": "rolling_mean",
    "atr_pct": "wilder",
    "garch": "ema",
    "efficiency_ratio": "rolling_mean",
    "adx": "wilder",
    "variance_ratio": "rolling_mean",
    "hurst": "rolling_mean",
    "regression_r2": "rolling_mean",
}


def _acf_section(ret: list[float], nlags: int) -> tuple[Table, dict[str, Any]]:
    from vietquant.stats import acf_table

    if len(ret) <= nlags + 2:
        raise LabConfigError(f"acf.nlags={nlags} needs more than {nlags + 2} bars")
    rows: list[dict[str, object]] = []
    summary: dict[str, Any] = {"nlags": nlags, "look_ahead": False, "whole_sample": True}
    for series, values in (("returns", ret), ("abs_returns", [abs(x) for x in ret])):
        table = acf_table(values, nlags)
        for row in table.rows():
            rows.append({"series": series, **row})
        last = list(table.rows())[-1]
        first = next(iter(table.rows()))
        band = zip(_fins(table["lower"]), _fins(table["acf"]), _fins(table["upper"]), strict=True)
        outside = sum(
            1 for lo, r, hi in band if lo is None or r is None or hi is None or not lo <= r <= hi
        )
        summary[series] = {
            "lag1": _fin(first["acf"]),
            "ljung_box_q": _fin(last["q_stat"]),
            "ljung_box_p": _fin(last["p_value"]),
            "lags_outside_band": outside,
        }
    cols = ["series", "lag", "acf", "lower", "upper", "q_stat", "p_value"]
    return Table.from_rows(rows, cols, name="acf"), summary


def _window_of(name: str, spec: RegimeSpec) -> int:
    """Window the study uses for ``name``: ``dir_window``, raised to the indicator's minimum."""
    if name in VOLATILITY_INDICATORS:
        return spec.vol_window
    return max(spec.dir_window, _DIR_WINDOW_MIN.get(name, 2))


def _indicator_section(
    data: MarketData, symbol: str, spec: RegimeSpec, base: RegimeResult, names: list[str]
) -> tuple[dict[str, Table], dict[str, Any], dict[str, dict[str, list[float | None]]]]:
    values: dict[str, list[float | None]] = {}
    pcts: dict[str, list[float | None]] = {}
    for name in names:
        if name in VOLATILITY_INDICATORS:
            result = (
                base
                if name == spec.volatility
                else _classified(data, symbol, replace(spec, volatility=name))
            )
            values[name] = _fins(result.table["vol"])
            pcts[name] = _fins(result.table["vol_pct"])
        else:
            result = (
                base
                if name == spec.direction
                else _classified(
                    data, symbol, replace(spec, direction=name, dir_window=_window_of(name, spec))
                )
            )
            values[name] = _fins(result.table["direction"])
            pcts[name] = _fins(result.table["dir_pct"])
    columns: dict[str, Sequence[object]] = {"ts": list(base.table["ts"])}
    for name in names:
        columns[name] = values[name]
        columns[f"{name}_pct"] = pcts[name]
    lag_rows = []
    for name in names:
        window = _window_of(name, spec)
        kind = _LAG_KIND[name]
        lag_rows.append(
            {
                "indicator": name,
                "axis": "volatility" if name in VOLATILITY_INDICATORS else "direction",
                "window": window,
                "kind": kind,
                "lag": indicator_lag(
                    window, kind=kind, min_duration=spec.min_duration, shift=spec.shift
                ),
            }
        )
    corr_rows = []
    from vietquant.research.trades import correlation_report

    pair_table = Table({n: values[n] for n in names}, name="indicator_values")
    for a in names:
        for b in names:
            try:
                rep = correlation_report(pair_table, a, b)
            except ValueError:
                rep = {"pearson": None, "spearman": None, "n": 0}
            corr_rows.append(
                {
                    "a": a,
                    "b": b,
                    "pearson": _fin(rep["pearson"]),
                    "spearman": _fin(rep["spearman"]),
                    "n": rep["n"],
                }
            )
    tables = {
        "indicators": Table(columns, name="indicators"),
        "indicator_lags": Table.from_rows(
            lag_rows, ["indicator", "axis", "window", "kind", "lag"], name="indicator_lags"
        ),
        "indicator_correlation": Table.from_rows(
            corr_rows, ["a", "b", "pearson", "spearman", "n"], name="indicator_correlation"
        ),
    }
    summary = {
        "names": names,
        "lags": {r["indicator"]: r["lag"] for r in lag_rows},
        "look_ahead": False,
    }
    return tables, summary, {"values": values, "pct": pcts}  # type: ignore[dict-item]


def _single_threshold(base: RegimeResult) -> list[str | None]:
    """Same percentiles, one threshold per axis, no hysteresis, no minimum duration."""
    spec = base.spec
    high = apply_hysteresis(
        _fins(base.table["vol_pct"]), enter=spec.vol_quantile, exit=spec.vol_quantile,
        min_duration=1,
    )  # fmt: skip
    trend = apply_hysteresis(
        _fins(base.table["dir_pct"]), enter=spec.dir_quantile, exit=spec.dir_quantile,
        min_duration=1,
    )  # fmt: skip
    out: list[str | None] = []
    for hv, tr in zip(high, trend, strict=True):
        out.append(
            None if hv is None or tr is None
            else ("trend" if tr else "range") + ("_volatile" if hv else "_quiet")
        )  # fmt: skip
    return out


def _switches(labels: Sequence[str | None]) -> int:
    return sum(
        1
        for a, b in zip(labels, labels[1:], strict=False)
        if a is not None and b is not None and a != b
    )


def _regime_section(
    base: RegimeResult,
    ts: list[datetime],
    single: list[str | None],
    spec: RegimeSpec,
    lags: Mapping[str, float],
) -> tuple[dict[str, Table], dict[str, Any]]:
    labels = base.labels
    decision_lag = max(lags[spec.volatility], lags[spec.direction])
    table = base.table
    regimes = Table(
        {
            "ts": ts,
            "close": table["close"],
            "ret": _fins(table["ret"]),
            "vol_pct": _fins(table["vol_pct"]),
            "dir_pct": _fins(table["dir_pct"]),
            "high_vol": table["high_vol"],
            "trending": table["trending"],
            "regime": labels,
            "regime_single_threshold": single,
        },
        name="regimes",
    )
    pers = regime_persistence(labels, ts=ts)
    pers_single = regime_persistence(single, ts=ts)
    share = base.share()
    n_defined = sum(1 for x in labels if x is not None)
    share_table = Table.from_rows(
        [
            {"regime": r, "bars": round(share[r] * n_defined), "share": share[r]}
            for r in REGIME_LABELS
        ],
        ["regime", "bars", "share"],
        name="regime_share",
    )

    def short_share(p: Any) -> float | None:
        lengths = list(p.spells["length"])
        return sum(1 for x in lengths if x < decision_lag) / len(lengths) if lengths else None

    def mean_spell(p: Any) -> float | None:
        lengths = list(p.spells["length"])
        return math.fsum(lengths) / len(lengths) if lengths else None

    n_single = _switches(single)
    whip = Table.from_rows(
        [
            {
                "variant": "single_threshold",
                "n_switches": n_single,
                "spells": len(pers_single.spells),
                "mean_spell": mean_spell(pers_single),
                "share_shorter_than_lag": short_share(pers_single),
            },
            {
                "variant": "hysteresis",
                "n_switches": base.n_switches,
                "spells": len(pers.spells),
                "mean_spell": mean_spell(pers),
                "share_shorter_than_lag": short_share(pers),
            },
        ],
        ["variant", "n_switches", "spells", "mean_spell", "share_shorter_than_lag"],
        name="whipsaw",
    )
    w = list(whip.rows())
    tables = {
        "regimes": regimes,
        "regime_share": share_table,
        "persistence_transition": pers.transition,
        "persistence_durations": pers.durations,
        "persistence_spells": pers.spells,
        "whipsaw": whip,
    }
    summary = {
        "share": share,
        "n_switches": base.n_switches,
        "n_switches_single_threshold": n_single,
        "whipsaw_ratio": (n_single / base.n_switches if base.n_switches else None),
        "decision_lag_bars": decision_lag,
        "mean_spell": w[1]["mean_spell"],
        "share_spells_shorter_than_lag": w[1]["share_shorter_than_lag"],
        "share_spells_shorter_than_lag_single_threshold": w[0]["share_shorter_than_lag"],
        "look_ahead": False,
    }
    return tables, summary


def _hmm_section(
    data: MarketData, symbol: str, cfg: Mapping[str, Any], seed: int
) -> tuple[dict[str, Table], dict[str, Any], dict[str, Any]]:
    try:
        filtered = hmm_regimes(
            data, symbol, n_states=cfg["n_states"], features=cfg["features"],
            train_end=cfg["train_end"], probabilities="filtered", seed=seed,
        )  # fmt: skip
    except ValueError as exc:
        raise LabConfigError(f"hmm: {exc}") from None
    model = filtered.model
    stamps, rows = _feature_rows(data, symbol, filtered.features)
    probs = model.smooth(rows)
    k = filtered.n_states
    smooth_cols: dict[str, list[Any]] = {
        "ts": list(filtered.table["ts"]),
        "state": [max(range(k), key=p.__getitem__) for p in probs],
    }
    for j in range(k):
        smooth_cols[f"p_state_{j}"] = [p[j] for p in probs]
    smoothed = Table(smooth_cols, name="hmm_smoothed")
    params = []
    for j in range(k):
        row: dict[str, Any] = {"state": j}
        for f, m, v in zip(filtered.features, model.means[j], model.variances[j], strict=True):
            row[f"mean_{f}"] = _fin(m)
            row[f"var_{f}"] = _fin(v)
        params.append(row)
    pcols = ["state"] + [f"{p}_{f}" for f in filtered.features for p in ("mean", "var")]
    trans = [
        {"from": i, "to": j, "prob": _fin(model.transmat[i][j])} for i in range(k) for j in range(k)
    ]
    tables = {
        "hmm": filtered.table,
        "hmm_smoothed": smoothed,
        "hmm_params": Table.from_rows(params, pcols, name="hmm_params"),
        "hmm_transition": Table.from_rows(trans, ["from", "to", "prob"], name="hmm_transition"),
    }
    in_sample = cfg["train_end"] is None
    summary = {
        "n_states": k,
        "features": list(filtered.features),
        "train_end": None if cfg["train_end"] is None else _iso(cfg["train_end"]),
        "n_train": filtered.n_train,
        "loglik": _fin(model.loglik),
        "parameters_in_sample": in_sample,
        "look_ahead": False,
        "warnings": (
            ["hmm.train_end is not set: parameters are fitted on the whole sample, so even "
             "filtered probabilities are in-sample."] if in_sample else []
        ),
    }  # fmt: skip
    info = {"filtered": filtered.table, "smoothed": smoothed, "model": model, "result": filtered}
    return tables, summary, info


def _jump_section(
    data: MarketData, symbol: str, cfg: Mapping[str, Any], seed: int
) -> tuple[dict[str, Table], dict[str, Any], dict[str, Any]]:
    options = {
        "n_states": cfg["n_states"],
        "jump_penalty": cfg["jump_penalty"],
        "continuous": cfg["continuous"],
        "halflives": cfg["halflives"],
        "kinds": cfg["kinds"],
        "train_end": cfg["train_end"],
        "seed": seed,
    }
    try:
        online = jump_regimes(data, symbol, online=True, **options)
        insample = jump_regimes(data, symbol, online=False, **options)
    except ValueError as exc:
        raise LabConfigError(f"jump: {exc}") from None
    k = online.n_states
    matrix = online.model.transition_matrix()
    trans = [{"from": i, "to": j, "prob": _fin(matrix[i][j])} for i in range(k) for j in range(k)]
    back = Table({c: list(insample.table[c]) for c in insample.table.columns}, name="jump_insample")
    pairs = list(zip(online.table["state"], insample.table["state"], strict=True))
    agreement = sum(1 for a, b in pairs if a == b) / len(pairs) if pairs else None
    tables = {
        "jump": online.table,
        "jump_insample": back,
        "jump_states": online.states,
        "jump_transition": Table.from_rows(trans, ["from", "to", "prob"], name="jump_transition"),
    }
    in_sample = cfg["train_end"] is None
    summary = {
        "n_states": k,
        "jump_penalty": cfg["jump_penalty"],
        "continuous": cfg["continuous"],
        "features": list(online.features),
        "train_end": None if cfg["train_end"] is None else _iso(cfg["train_end"]),
        "n_train": online.n_train,
        "objective": _fin(online.model.objective),
        "label_agreement": agreement,
        "parameters_in_sample": in_sample,
        "look_ahead": False,
        "states": [
            {key: _fin(v) if isinstance(v, float) else v for key, v in row.items()}
            for row in online.states.rows()
        ],
        "warnings": (
            ["jump.train_end is not set: centroids are fitted on the whole sample, so even "
             "online labels are in-sample."] if in_sample else []
        ),
    }  # fmt: skip
    return tables, summary, {"online": online.table, "insample": back}
