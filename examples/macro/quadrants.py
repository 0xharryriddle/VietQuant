"""Growth / inflation quadrants of the synthetic store, tutorial 27 section 3.

Growth is the PMI (level), inflation the CPI year-on-year; each month's label uses only what was
public on the 10th of that month, against the median of the previous 12 monthly values.

Run from the output directory of make_store.py:  python quadrants.py macro.sqlite
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import UTC, datetime

from vietquant.macro.regime import QUADRANTS, macro_quadrants
from vietquant.macro.store import MacroStore


def main(path: str) -> None:
    instants = [
        datetime(year, month, 10, tzinfo=UTC)
        for year in (2024, 2025, 2026)
        for month in range(1, 13)
        if (year, month) <= (2026, 11)
    ]
    with MacroStore(path) as store:
        regimes = macro_quadrants(
            store,
            instants,
            growth={"series": "demo:VN_PMI"},
            inflation={"series": "demo:VN_CPI_YOY"},
            method="median",
            window=12,
        )
    counts = Counter(label for label in regimes.labels if label is not None)
    labelled = sum(counts.values())
    print(f"instants {len(instants)}  labelled {labelled}  unlabelled {len(instants) - labelled}")
    for name in QUADRANTS:
        print(f"{name:<12}{counts[name]:>3}")
    print("last six months:")
    for when, growth, inflation, label in list(
        zip(regimes.instants, regimes.growth, regimes.inflation, regimes.labels, strict=True)
    )[-6:]:
        print(f"  {when:%Y-%m-%d}  pmi {growth:6.2f}  cpi {inflation:5.2f}  {label}")


if __name__ == "__main__":
    main(sys.argv[1])
