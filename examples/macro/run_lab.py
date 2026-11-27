"""Run one lab config of tutorial 27 and print the parts of the summary the tutorial discusses.

``vietquant lab backtest CONFIG`` prints the whole summary as one JSON line; this prints the
macro-related fields only: result, ``macro_coverage``, ``risk_free``, ``report_currency``
(without its curves) and the warnings that mention macro data.

Run from the output directory of make_store.py:  python run_lab.py gate_pmi.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from vietquant.lab import run_backtest_config


def main(path: Path) -> None:
    spec = json.loads(path.read_text(encoding="utf-8"))
    summary = run_backtest_config(spec, base_dir=path.resolve().parent).summary
    perf = summary["performance"]
    sharpe = _fmt(perf["sharpe"])
    print(f"fills {summary['fills']}  total_return {perf['total_return']:.4f}  sharpe {sharpe}")
    if "macro_coverage" in summary:
        for name, item in summary["macro_coverage"]["series"].items():
            print(
                f"macro_coverage {name}: lookups {item['lookups']} missing {item['missing']} "
                f"estimated {item['estimated']} (share {item['estimated_share']:.2f}) "
                f"strict {item['strict']}"
            )
    if "risk_free" in summary:
        rf = summary["risk_free"]
        print(
            f"risk_free {rf['series']} {rf['unit']}: "
            f"mean annual rate {rf['mean_annual_rate']:.4f}, {rf['periods']} periods, "
            f"{rf['missing']} missing, {rf['estimated']} estimated"
        )
    if "report_currency" in summary:
        rc = {k: v for k, v in summary["report_currency"].items() if k not in ("equity", "returns")}
        print("report_currency", json.dumps(rc, sort_keys=True))
    for warning in summary["warnings"]:
        if warning.startswith(("macro", "analysis")):
            print("warning:", warning)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


if __name__ == "__main__":
    main(Path(sys.argv[1]))
