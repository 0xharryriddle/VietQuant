"""Regime study sections that run strategies: the uses of regimes and the look-ahead check."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any

from vietquant import lab
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import build_strategy
from vietquant.core.spec import (
    LabConfigError,
)
from vietquant.data.bars import MarketData
from vietquant.data.spec import LoadedData
from vietquant.regimes.classify import (
    RegimeResult,
    RegimeSpec,
)
from vietquant.regimes.performance import apply_regime
from vietquant.regimes.study.common import LOOK_AHEAD_NOTE, _classified, _fin, _perf, _Subject
from vietquant.tables import Table


def _run_one(
    single: MarketData,
    loaded: LoadedData,
    symbol: str,
    key: str,
    name: str,
    params: Mapping[str, Any],
    allow_short: bool,
) -> tuple[Any, list[float | None], list[float]]:
    try:
        strategy = build_strategy(name, dict(params))
        config = lab.backtest_config({"account": {"allow_short": allow_short}}, [symbol])
        result = run_backtest(single, {symbol: loaded.instruments[symbol]}, strategy, config)
    except LabConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise LabConfigError(f"strategies.{key}: {exc}") from None
    stamps, _ = single.series(symbol, "close")
    equity = {t: float(e) for t, e in zip(result.timestamps, result.equity, strict=True)}
    weights = {t: w for t, w in zip(result.timestamps, result.weights, strict=True)}
    returns: list[float | None] = [None]
    for prev, cur in zip(stamps, stamps[1:], strict=False):
        returns.append(equity[cur] / equity[prev] - 1.0 if equity.get(prev) else 0.0)
    exposure = [abs(float(weights.get(t, {}).get(symbol, 0.0))) for t in stamps]
    return result, returns, exposure


def _uses_section(
    subjects: list[_Subject],
    labels: list[str | None],
    spec: RegimeSpec,
    ts: list[datetime],
    single: MarketData,
    loaded: LoadedData,
    symbol: str,
    ppy: int,
) -> tuple[dict[str, Table], dict[str, Any], list[dict[str, Any]]]:
    """The four uses of regimes per strategy: filter, size, adapt, allocate."""
    n = len(ts)
    shift = spec.shift
    series: list[dict[str, Any]] = []
    columns: dict[str, Sequence[object]] = {"ts": ts}

    def add(
        key: str, strategy: str, use: str, returns: Sequence[float | None], exposure: list[float]
    ) -> None:
        columns[key] = [0.0 if x is None else x for x in returns]
        p = _perf(returns, exposure, ppy)
        series.append({"key": key, "strategy": strategy, "use": use, **p})

    produced: dict[str, dict[str, list[float | None]]] = {}
    for s in subjects:
        allow_mask = [None if x is None else x in s.allow for x in labels]
        weights = [None if x is None else s.sizes[x] for x in labels]
        w_f = [0.0 if m is None else float(m) for m in allow_mask]
        w_s = [0.0 if w is None else w for w in weights]
        out = {
            "base": s.returns,
            "filter": apply_regime(s.returns, allow_mask, shift=shift),
            "size": apply_regime(s.returns, weights, shift=shift),
        }
        add(f"{s.key}_base", s.key, "base", s.returns, s.exposure)
        add(
            f"{s.key}_filter", s.key, "filter", out["filter"],
            [e * (w_f[t - shift] if t >= shift else 0.0) for t, e in enumerate(s.exposure)],
        )  # fmt: skip
        add(
            f"{s.key}_size", s.key, "size", out["size"],
            [e * (w_s[t - shift] if t >= shift else 0.0) for t, e in enumerate(s.exposure)],
        )  # fmt: skip
        if s.cfg and s.cfg["adapt"]:
            runs = {
                regime: _run_one(
                    single, loaded, symbol, s.key, s.cfg["name"], params, s.cfg["allow_short"]
                )
                for regime, params in s.cfg["adapt"].items()
            }
            ad_r: list[float | None] = []
            ad_e: list[float] = []
            for t in range(n):
                regime = labels[t - shift] if t >= shift else None
                if regime in runs:
                    _, r, e = runs[regime]
                else:
                    r, e = s.returns, s.exposure
                ad_r.append(r[t])
                ad_e.append(e[t])
            out["adapt"] = ad_r
            add(f"{s.key}_adapt", s.key, "adapt", ad_r, ad_e)
        produced[s.key] = out

    portfolio: dict[str, Any] | None = None
    if len(subjects) >= 2:
        static = [
            math.fsum(s.returns[t] or 0.0 for s in subjects) / len(subjects) for t in range(n)
        ]
        static_exp = [math.fsum(s.exposure[t] for s in subjects) / len(subjects) for t in range(n)]
        add("portfolio_static", "portfolio", "allocation_static", static, static_exp)
        alloc_r: list[float | None] = []
        alloc_e: list[float] = []
        for t in range(n):
            regime = labels[t - shift] if t >= shift else None
            active = [s for s in subjects if regime is not None and regime in s.allow]
            w = 1.0 / len(active) if active else 0.0
            alloc_r.append(math.fsum(w * (s.returns[t] or 0.0) for s in active))
            alloc_e.append(math.fsum(w * s.exposure[t] for s in active))
        add("portfolio_regime", "portfolio", "allocation_regime", alloc_r, alloc_e)
        portfolio = {"strategies": [s.key for s in subjects]}
    tables = {
        "uses_returns": Table(columns, name="uses_returns"),
        "uses_summary": Table.from_rows(
            series,
            ["key", "strategy", "use", "sharpe", "ann_return", "ann_vol", "max_drawdown",
             "exposure"],
            name="uses_summary",
        ),
    }  # fmt: skip
    summary = {
        "series": {r["key"]: {k: _fin(r[k]) for k in ("sharpe", "ann_return", "exposure")}
                   for r in series},
        "portfolio": portfolio,
        "look_ahead": False,
    }  # fmt: skip
    return tables, summary, series


def _lookahead_section(
    data: MarketData,
    symbol: str,
    spec: RegimeSpec,
    base: RegimeResult,
    subjects: list[_Subject],
    hmm_info: dict[str, Any] | None,
    jump_info: dict[str, Any] | None,
    ts: list[datetime],
    ppy: int,
) -> tuple[dict[str, Table], dict[str, Any]]:
    full = _classified(data, symbol, replace(spec, full_sample=True))
    causal = base.labels
    both = [(a, b) for a, b in zip(causal, full.labels, strict=True) if a and b]
    agreement = sum(1 for a, b in both if a == b) / len(both) if both else None
    ahead = Table(
        {"ts": ts, "regime_causal": causal, "regime_full_sample": full.labels},
        name="lookahead_labels",
    )
    shift = spec.shift
    rows: list[dict[str, Any]] = []
    index: dict[object, int] = {t: i for i, t in enumerate(ts)}

    def hmm_mask(table: Table) -> list[bool | None]:
        mask: list[bool | None] = [None] * len(ts)
        for t, state in zip(table["ts"], table["state"], strict=True):
            mask[index[t]] = state == 0
        return mask

    for s in subjects:
        variants: list[tuple[str, str, bool, list[float]]] = []
        causal_mask = [None if x is None else x in s.allow for x in causal]
        full_mask = [None if x is None else x in s.allow for x in full.labels]
        variants.append(("rule_causal", "rule-based, trailing percentiles, lagged one bar",
                         False, apply_regime(s.returns, causal_mask, shift=shift)))  # fmt: skip
        variants.append(("rule_full_sample", "rule-based, percentiles over the whole sample",
                         True, apply_regime(s.returns, full_mask, shift=shift)))  # fmt: skip
        variants.append(("rule_same_bar", "rule-based, regime of the same bar (shift 0)",
                         True, apply_regime(s.returns, causal_mask, shift=0)))  # fmt: skip
        if hmm_info is not None:
            variants.append(("hmm_filtered", "HMM calm state, filtered probabilities",
                             False, apply_regime(s.returns, hmm_mask(hmm_info["filtered"]),
                                                 shift=shift)))  # fmt: skip
            variants.append(("hmm_smoothed", "HMM calm state, smoothed probabilities",
                             True, apply_regime(s.returns, hmm_mask(hmm_info["smoothed"]),
                                                shift=shift)))  # fmt: skip
        if jump_info is not None:
            variants.append(("jump_online", "jump model calm state, online labels",
                             False, apply_regime(s.returns, hmm_mask(jump_info["online"]),
                                                 shift=shift)))  # fmt: skip
            variants.append(("jump_insample", "jump model calm state, back-tracked path",
                             True, apply_regime(s.returns, hmm_mask(jump_info["insample"]),
                                                shift=shift)))  # fmt: skip
        reference: dict[str, float | None] = {"rule": None, "hmm": None, "jump": None}
        for variant, label, look, returns in variants:
            p = _perf(returns, None, ppy)
            held = sum(1 for x in returns[1:] if x != 0.0) / max(1, len(returns) - 1)
            row = {
                "strategy": s.key,
                "variant": variant,
                "label": label,
                "look_ahead": look,
                "sharpe": _fin(p["sharpe"]),
                "ann_return": _fin(p["ann_return"]),
                "active_share": held,
            }
            family = variant.split("_", 1)[0]
            if not look:
                reference[family] = row["sharpe"]
            row["sharpe_vs_causal"] = (
                None
                if look is False or row["sharpe"] is None or reference[family] is None
                else row["sharpe"] - reference[family]
            )
            rows.append(row)
    cols = ["strategy", "variant", "label", "look_ahead", "sharpe", "ann_return", "active_share",
            "sharpe_vs_causal"]  # fmt: skip
    summary = {
        "look_ahead": True,
        "note": LOOK_AHEAD_NOTE,
        "label_agreement": agreement,
        "rows": [{k: r[k] for k in ("strategy", "variant", "look_ahead", "sharpe",
                                    "sharpe_vs_causal")} for r in rows],
    }  # fmt: skip
    return {
        "lookahead": Table.from_rows(rows, cols, name="lookahead"),
        "lookahead_labels": ahead,
    }, summary
