"""The regime study entry point."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from vietquant import analytics as va
from vietquant.core.domain import to_ns
from vietquant.core.payload import SIMULATION_WARNING
from vietquant.data.spec import LoadedData
from vietquant.regimes.classify import (
    REGIME_LABELS,
)
from vietquant.regimes.performance import regime_performance
from vietquant.regimes.study.common import (
    LOOK_AHEAD_NOTE,
    RegimeStudy,
    _classified,
    _fin,
    _lagged,
    _safe,
    _single,
    _Subject,
)
from vietquant.regimes.study.config import _GAP, _MARKET_ALLOW, _parse
from vietquant.regimes.study.payload import _build_payload
from vietquant.regimes.study.sections import (
    _acf_section,
    _hmm_section,
    _indicator_section,
    _jump_section,
    _regime_section,
    _single_threshold,
)
from vietquant.regimes.study.strategies import _lookahead_section, _run_one, _uses_section
from vietquant.regimes.study.trades import _trades_section
from vietquant.regimes.study.validation import _validation_section
from vietquant.tables import Table


def run_regime_study(config: Mapping[str, Any], *, base_dir: Path | None = None) -> RegimeStudy:
    """Run every section of the config and return summary, tables and dashboard payload."""
    cfg = _parse(config, base_dir)
    loaded: LoadedData = cfg["loaded"]
    symbol, spec, ppy, seed = cfg["symbol"], cfg["spec"], cfg["ppy"], cfg["seed"]
    data = loaded.data
    base = _classified(data, symbol, spec)
    ts = list(base.table["ts"])
    ts_ns = [to_ns(t) for t in ts]
    clock = va.resolve_periods_per_year(ts_ns, ppy, synthetic=loaded.source == "synthetic")
    ppy = clock.periods_per_year
    labels = base.labels
    tables: dict[str, Table] = {}
    summary: dict[str, Any] = {
        "title": cfg["title"],
        "symbol": symbol,
        "bars": len(ts),
        "spec": spec.to_dict(),
        "seed": seed,
        "periods_per_year": ppy,
        "periods_per_year_inferred": clock.inferred,
        "warnings": [SIMULATION_WARNING] if loaded.source == "synthetic" else [],
    }
    ret = [float(x) for x in base.table["ret"][1:]]
    if cfg["acf"] is not None:
        tables["acf"], summary["acf"] = _acf_section(ret, cfg["acf"])
    ind_tables, summary["indicators"], ind_values = _indicator_section(
        data, symbol, spec, base, cfg["indicators"]
    )
    tables.update(ind_tables)
    single_labels = _single_threshold(base)
    reg_tables, summary["regimes"] = _regime_section(
        base, single_labels, spec, summary["indicators"]["lags"]
    )
    tables.update(reg_tables)

    hmm_info = None
    if cfg["hmm"] is not None:
        hmm_tables, summary["hmm"], hmm_info = _hmm_section(data, symbol, cfg["hmm"], seed)
        tables.update(hmm_tables)
        summary["warnings"].extend(summary["hmm"]["warnings"])
    jump_info = None
    if cfg["jump"] is not None:
        jump_tables, summary["jump"], jump_info = _jump_section(data, symbol, cfg["jump"], seed)
        tables.update(jump_tables)
        summary["warnings"].extend(summary["jump"]["warnings"])

    single = _single(data, symbol)
    market_returns: list[float | None] = [None if x is None else float(x)
                                          for x in base.table["ret"]]  # fmt: skip
    subjects = [
        _Subject(
            "market",
            market_returns,
            [1.0] * len(ts),
            list(_MARKET_ALLOW),
            {r: 1.0 if r in _MARKET_ALLOW else _GAP for r in REGIME_LABELS},
        )  # fmt: skip
    ]
    strategies: list[_Subject] = []
    for key, sc in cfg["strategies"].items():
        result, returns, exposure = _run_one(
            single, loaded, symbol, key, sc["name"], sc["params"], sc["allow_short"]
        )
        strategies.append(_Subject(key, returns, exposure, sc["allow"], sc["sizes"], result, sc))
    subjects.extend(strategies)

    perf_rows: list[dict[str, Any]] = []
    for s in subjects:
        table = regime_performance(s.returns, _lagged(labels, spec.shift), periods_per_year=ppy)
        perf_rows.extend({"subject": s.key, **r} for r in table.rows())
    pcols = ["subject", "regime", "bars", "share", "ann_return", "ann_vol", "sharpe", "hit_rate",
             "max_drawdown"]  # fmt: skip
    tables["regime_performance"] = Table.from_rows(perf_rows, pcols, name="regime_performance")
    summary["performance"] = {
        s.key: {r["regime"]: {"sharpe": _fin(r["sharpe"]), "bars": r["bars"]}
                for r in perf_rows if r["subject"] == s.key}
        for s in subjects
    }  # fmt: skip

    if strategies:
        uses_tables, summary["uses"], _ = _uses_section(
            strategies, labels, spec, ts, single, loaded, symbol, ppy
        )
        tables.update(uses_tables)
    look_tables, summary["lookahead"] = _lookahead_section(
        data, symbol, spec, base, subjects, hmm_info, jump_info, ts, ppy
    )
    tables.update(look_tables)

    trade_info: dict[str, Any] = {}
    if cfg["trades"] is not None:
        parts: dict[str, list[Table]] = {}
        summary["trades"] = {}
        for s in strategies:
            t_tables, t_summary, info = _trades_section(
                cfg["trades"], s, single, loaded, labels, ts_ns, seed
            )
            summary["trades"][s.key] = t_summary
            trade_info[s.key] = info
            for name, table in t_tables.items():
                parts.setdefault(name, []).append(table)
        for name, items in parts.items():
            if name.startswith("trades_"):
                tables[name] = items[0]
            else:
                merged = {c: [v for t in items for v in t[c]] for c in items[0].columns}
                tables[name] = Table(merged, name=name)
        sn = cfg["trades"]["snooping"]
        if sn is not None:
            from vietquant.research.trades import snooping_experiment

            summary["snooping"] = snooping_experiment(seed=seed, **sn)
            tables["snooping"] = Table.from_rows(
                [summary["snooping"]], list(summary["snooping"]), name="snooping"
            )

    validation_info = None
    if cfg["validation"] is not None:
        vcfg = cfg["validation"]
        pick = vcfg["strategy"] or (strategies[0].key if strategies else "market")
        subject = next(s for s in subjects if s.key == pick)
        v_tables, summary["validation"], validation_info = _validation_section(
            vcfg, single, symbol, spec, subject, ts, seed, ppy
        )
        tables.update(v_tables)

    payload = _build_payload(
        {
            "cfg": cfg, "base": base, "spec": spec, "loaded": loaded, "tables": tables,
            "summary": summary, "indicator_values": ind_values, "hmm_info": hmm_info,
            "jump_info": jump_info,
            "trade_info": trade_info, "validation_info": validation_info,
        }
    )  # fmt: skip
    if summary["lookahead"]["look_ahead"]:
        summary["warnings"].append(LOOK_AHEAD_NOTE + " See the look-ahead comparison.")
    payload["warnings"] = list(summary["warnings"])
    return RegimeStudy(_safe(summary), tables, _safe(payload))
