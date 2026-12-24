"""Run the external adapters on exported Trap Bench directories and write the results.

    vietquant trapbench export /tmp/x
    $TMPDIR/vq-ext/.venv/bin/python benchmarks/trapbench/run_external.py \
        --traps /tmp/x --out benchmarks/trapbench/results

Adapters live in ``adapters/<name>_adapter.py``; each is graded on its idiomatic default path.
The zipline adapter needs its own interpreter (python 3.11, numpy 1.26): run this script there
with ``--frameworks zipline``; results of both runs merge into one file via ``--merge``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import traceback
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

TRAPS = (
    "same_bar", "search", "survivorship", "announcement_lag", "limit_lock",
    "settlement", "rule_change", "parity", "lockbox", "agent_search",
    "stop_gap", "intrabar_conflict", "t2_stop", "lookahead_indicator", "margin_call",
)  # fmt: skip
DEFAULT = ("vectorbt", "backtrader", "backtesting", "bt", "nautilus", "qlib", "quantconnect")


def _load(name: str):
    return importlib.import_module(f"adapters.{name}_adapter")


def run(traps_dir: Path, frameworks: list[str], only: list[str]) -> list[dict]:
    from adapters._common import TrapDir

    records: list[dict] = []
    for name in frameworks:
        try:
            adapter = _load(name)
        except Exception as exc:  # the framework is not installed in this interpreter
            print(f"{name}: cannot import ({exc})", file=sys.stderr)
            continue
        for trap_id in [t for t in (only or TRAPS) if t in getattr(adapter, "ONLY", TRAPS)]:
            started = time.perf_counter()
            trap = TrapDir(traps_dir / trap_id)
            try:
                rec = adapter.run(trap_id, trap)
            except Exception as exc:
                rec = {
                    "framework": adapter.FRAMEWORK, "trap": trap_id, "verdict": "error",
                    "mode": "measured", "remarks": [f"{type(exc).__name__}: {exc}"],
                    "traceback": traceback.format_exc(limit=4),
                }  # fmt: skip
                try:
                    from adapters._common import framework_version

                    rec["version"] = framework_version(getattr(adapter, "DIST", adapter.FRAMEWORK))
                except Exception:
                    rec["version"] = "unknown"
            rec["seconds"] = round(time.perf_counter() - started, 2)
            rec["python"] = sys.version.split()[0]
            records.append(rec)
            print(f"{adapter.FRAMEWORK:12s} {trap_id:17s} {rec['verdict']:8s} {rec.get('metric')}")
    return records


def markdown(doc: dict) -> str:
    traps = doc["traps"]
    names = list(dict.fromkeys(r["framework"] for r in doc["records"]))
    versions = {r["framework"]: r["version"] for r in doc["records"]}
    cell = {(r["framework"], r["trap"]): r for r in doc["records"]}

    def fmt(r: dict) -> str:
        v = r["verdict"]
        if v == "missed" and r.get("direction"):
            v = f"missed ({r['direction'].replace('_', ' ')})"
        tag = "" if r["mode"] == "measured" else " (doc)"
        m = r.get("metric")
        numeric = isinstance(m, int | float) and not isinstance(m, bool)
        if r["verdict"] in ("caught", "missed") and numeric:
            return f"{v}{tag}: {m:.3g}"
        return f"{v}{tag}"

    lines = [
        f"Trap Bench external results, {doc['date']} (grading 2: a miss says whether it is "
        "inflated or conservative; a documented cell is n/a)",
        "",
        "| framework | " + " | ".join(f"`{t}`" for t in traps) + " |",
        "|---|" + "---|" * len(traps),
    ]
    truth = doc["truth"]
    lines.append("| *oracle truth* | " + " | ".join(str(truth[t]) for t in traps) + " |")
    for n in names:
        row = [fmt(cell[(n, t)]) if (n, t) in cell else "-" for t in traps]
        lines.append(f"| {n} {versions[n]} | " + " | ".join(row) + " |")
    lines += ["", "## Remarks", ""]
    for n in names:
        for t in traps:
            r = cell.get((n, t))
            if r:
                lines.append(
                    f"- **{n} / {t}** ({r['verdict']}, {r['mode']}): " + " ".join(r["remarks"])
                )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--traps", required=True, type=Path, help="directory from `trapbench export`")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--frameworks", nargs="*", default=list(DEFAULT))
    ap.add_argument("--only", nargs="*", default=[], help="trap ids")
    ap.add_argument("--merge", action="store_true", help="merge into today's results file")
    args = ap.parse_args()
    records = run(args.traps, args.frameworks, args.only)
    args.out.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    path = args.out / f"{today}.json"
    prior: list[dict] = []
    if args.merge and path.exists():
        prior = [r for r in json.loads(path.read_text())["records"]
                 if r["framework"] not in {x["framework"] for x in records}]  # fmt: skip
    truth = {}
    for t in args.only or TRAPS:
        d = json.loads((args.traps / t / "truth.json").read_text())
        truth[t] = f"{d['primary']} = {d['truth'][d['primary']]}"
        if isinstance(d["truth"][d["primary"]], float):
            truth[t] = f"{d['primary']} = {d['truth'][d['primary']]:.3g}"
    doc = {
        "date": today,
        "grading": 2,
        "traps": list(args.only or TRAPS),
        "truth": truth,
        "records": prior + records,
    }
    path.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    (args.out / f"{today}.md").write_text(markdown(doc))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
