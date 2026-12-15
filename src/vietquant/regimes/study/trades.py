"""The trade analysis section of the regime study."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping
from typing import Any

from vietquant import lab
from vietquant.core.domain import to_ns
from vietquant.core.spec import (
    LabConfigError,
)
from vietquant.data.bars import MarketData
from vietquant.data.spec import LoadedData
from vietquant.regimes.classify import (
    REGIME_LABELS,
)
from vietquant.regimes.study.common import _fin, _fins, _Subject
from vietquant.tables import Table


def _trades_section(
    trades_cfg: Mapping[str, Any],
    subject: _Subject,
    single: MarketData,
    loaded: LoadedData,
    labels: list[str | None],
    ts_ns: list[int],
    seed: int,
) -> tuple[dict[str, Table], dict[str, Any], dict[str, Any]]:
    from vietquant.research.trades import (
        binned_analysis,
        correlation_report,
        heatmap_analysis,
        trade_analysis,
    )

    key = subject.key
    run = lab.BacktestRun(subject.result, {}, {}, {k: v for k, v in loaded.instruments.items()
                                                   if k in single.symbols}, single)  # fmt: skip
    try:
        table = trade_analysis(run, risk=trades_cfg["risk"], indicators=trades_cfg["indicators"])
    except ValueError as exc:
        raise LabConfigError(f"trades: {exc}") from None
    regimes: list[str | None] = []
    for entry in table["entry_ts"]:
        i = bisect_right(ts_ns, to_ns(entry)) - 1  # type: ignore[arg-type]
        regimes.append(labels[i - 1] if i >= 1 else None)
    cols = table.to_dict()
    cols["regime_entry"] = regimes
    full = Table(cols, name=f"trades_{key}")
    ind_cols = [c for c in full.columns if c.endswith("_entry") and c != "regime_entry"]
    r_values = _fins(full["r_multiple"])
    n_r = sum(1 for v in r_values if v is not None)
    out_tables: dict[str, Table] = {f"trades_{key}": full}
    info: dict[str, Any] = {
        "name": key,
        "n": len(full),
        "n_with_r": n_r,
        "indicators": ind_cols,
        "x": {c: _fins(full[c]) for c in ind_cols},
        "r": r_values,
        "regime": regimes,
        "mae_r": _fins(full["mae_r"]),
        "mfe_r": _fins(full["mfe_r"]),
        "binned": [],
        "correlation": [],
        "heatmap": None,
    }
    summary: dict[str, Any] = {
        "trades": len(full),
        "with_r_multiple": n_r,
        "mean_r": (math.fsum(v for v in r_values if v is not None) / n_r) if n_r else None,
        "look_ahead": False,
        "notes": [],
    }
    bins = trades_cfg["bins"]
    if n_r < max(bins, 8):
        summary["notes"].append(
            f"only {n_r} trades with an R-multiple; need {max(bins, 8)} for binned analysis"
        )
        return out_tables, summary, info
    binned_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []
    for c in ind_cols:
        name = c[: -len("_entry")]
        try:
            corr = correlation_report(full, c, "r_multiple")
            corr_rows.append({"strategy": key, "indicator": name,
                              **{k: _fin(v) if isinstance(v, float) else v
                                 for k, v in corr.items()}})  # fmt: skip
            b = binned_analysis(full, c, "r_multiple", bins=bins,
                                n_boot=trades_cfg["n_boot"], seed=seed)  # fmt: skip
        except ValueError as exc:
            summary["notes"].append(f"{name}: {exc}")
            continue
        rows = [{"strategy": key, "indicator": name, **r} for r in b.rows()]
        binned_rows.extend(rows)
        info["binned"].append({"indicator": name, "rows": rows})
        info["correlation"].append(corr_rows[-1])
    ccols = ["strategy", "indicator", "pearson", "spearman", "n", "p_value", "spearman_p_value"]
    bcols = ["strategy", "indicator", "bin", "lo", "hi", "n", "mean", "ci_low", "ci_high",
             "p_value", "significant_bh"]  # fmt: skip
    out_tables["trade_correlation"] = Table.from_rows(corr_rows, ccols, name="trade_correlation")
    out_tables["trade_binned"] = Table.from_rows(binned_rows, bcols, name="trade_binned")
    summary["significant_bins"] = sum(1 for r in binned_rows if r["significant_bh"])
    summary["tested_bins"] = len(binned_rows)
    hm = trades_cfg["heatmap"]
    if hm is not None:
        hb = (min(4, bins), min(4, bins))
        try:
            heat = heatmap_analysis(full, f"{hm[0]}_entry", f"{hm[1]}_entry", "r_multiple",
                                    bins=hb, min_count=3)  # fmt: skip
        except (ValueError, KeyError) as exc:
            summary["notes"].append(f"heatmap: {exc}")
        else:
            hrows = [{"strategy": key, **r} for r in heat.rows()]
            out_tables["trade_heatmap"] = Table.from_rows(
                hrows, ["strategy", *heat.columns], name="trade_heatmap"
            )
            info["heatmap"] = {"x": hm[0], "y": hm[1], "rows": list(heat.rows())}
    groups: dict[str, list[int]] = {}
    for i, g in enumerate(regimes):
        if g is not None:
            groups.setdefault(g, []).append(i)
    mm_rows = []
    for g in REGIME_LABELS:
        idx = groups.get(g, [])
        if not idx:
            continue

        def mean(col: str, idx: list[int] = idx) -> float | None:
            v = [x for x in (_fin(full[col][i]) for i in idx) if x is not None]
            return math.fsum(v) / len(v) if v else None

        mm_rows.append(
            {
                "strategy": key,
                "regime": g,
                "trades": len(idx),
                "mean_mae": mean("mae"),
                "mean_mfe": mean("mfe"),
                "mean_mae_r": mean("mae_r"),
                "mean_mfe_r": mean("mfe_r"),
                "mean_r": mean("r_multiple"),
            }  # fmt: skip
        )
    out_tables["trade_mae_mfe"] = Table.from_rows(
        mm_rows,
        [
            "strategy",
            "regime",
            "trades",
            "mean_mae",
            "mean_mfe",
            "mean_mae_r",
            "mean_mfe_r",
            "mean_r",
        ],
        name="trade_mae_mfe",
    )
    info["mae_mfe"] = mm_rows
    return out_tables, summary, info
