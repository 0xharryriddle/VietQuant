"""Print a synthetic snapshot-group strategy request for the local JSON tool.

The input CSV is a bundled synthetic fixture, not market data. Pipe stdout to
``vietquant tool``; do not send data to a third party without appropriate rights.
"""

from __future__ import annotations

import argparse
import base64
import json
from hashlib import sha256
from pathlib import Path

from vietquant import ResourceRef, encode_temporal_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("backtest_snapshot_group", "select_snapshot_group", "walk_forward_snapshot_group"),
        default="backtest_snapshot_group",
    )
    method = parser.parse_args().method
    header, *rows = (
        Path(__file__)
        .with_name("synthetic_selection_prices.csv")
        .read_text(encoding="utf-8")
        .splitlines(keepends=True)
    )
    series = ResourceRef("series", "synthetic", "CPI", "v1")
    envelopes = [
        encode_temporal_snapshot((header + "".join(part)).encode("utf-8"), series, {})[0]
        for part in (rows[:7], rows[7:])
    ]
    params = {
        "snapshot_ids": [sha256(item).hexdigest() for item in envelopes],
        "snapshots_base64": [base64.b64encode(item).decode("ascii") for item in envelopes],
        "decisions": [f"2025-01-{day:02d}T10:00:00Z" for day in range(1, 16)],
        "initial_cash": "1000",
        "currency": "SYNTH",
        "instrument": "example:asset",
        "quantity": "2",
        "fee": "1",
    }
    if method == "backtest_snapshot_group":
        params.update(fast_window=1, slow_window=3)
    else:
        params["candidates"] = [
            {"fast_window": 1, "slow_window": 2},
            {"fast_window": 1, "slow_window": 3},
        ]
        if method == "select_snapshot_group":
            params["candidates"].append({"fast_window": 2, "slow_window": 3})
            params.update(test_size=7, gap=1)
        else:
            params.update(train_size=5, test_size=5, holdout_size=5)
    print(json.dumps({"method": method, "params": params}, ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
