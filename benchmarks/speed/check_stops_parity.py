"""Explain every trade on which VietQuant's fast engine and vectorbt disagree (stops only).

    PYTHONPATH=src $EXT benchmarks/speed/check_stops_parity.py [numpy|numba]

Runs both engines on the stop grids of ``bench_stops_*`` without signal exits (untimed) and
classifies each trade whose exit bar or exit price differs:

* ``gap_through_target``: the bar opens at or beyond the take-profit and its range also reaches the
  stop. The repository's contract fills the target at the open; vectorbt applies the stop. This is
  the only case allowed;
* ``other``: anything else (the script exits with status 1 if there is any).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import stops_common as c  # noqa: E402


def main(engine: str = "numpy") -> int:
    import vectorbt as vbt

    from vietquant.fast import Panel, StopSpec, from_signals

    warnings.filterwarnings("ignore")
    other = 0
    for name, stem, (sl_grid, tp_grid) in c.SWEEPS:
        data = c.load(stem)
        entries, _ = c.signals(data["close"])
        n_sym = entries.shape[1]
        sl = np.repeat(sl_grid, len(tp_grid))
        tp = np.tile(tp_grid, len(sl_grid))
        sets = len(sl)
        panel = Panel.from_arrays(data["open"], data["close"], high=data["high"], low=data["low"])
        res = from_signals(
            panel,
            entries,
            None,
            size=c.SIZE,
            size_type="amount",
            stops=StopSpec(sl=sl, tp=tp),
            init_cash=c.CASH,
            keep_weights=False,
            engine=engine,
        )
        index = pd.RangeIndex(len(data["close"]))
        wide = {k: pd.DataFrame(np.tile(v, (1, sets)), index=index) for k, v in data.items()}
        pf = vbt.Portfolio.from_signals(
            wide["close"],
            entries=pd.DataFrame(np.tile(c.shift(entries), (1, sets)), index=index),
            open=wide["open"],
            high=wide["high"],
            low=wide["low"],
            price=wide["open"],
            size=c.SIZE,
            size_type="amount",
            init_cash=c.CASH,
            fees=0.0,
            slippage=0.0,
            freq="D",
            stop_entry_price="fillprice",
            sl_stop=np.repeat(sl, n_sym),
            tp_stop=np.repeat(tp, n_sym),
        )
        r = pf.trades.records
        mine = {
            (int(s), int(y), int(e)): (int(x), float(p))
            for s, y, e, x, p in zip(
                res.trades.set,
                res.trades.symbol,
                res.trades.entry_idx,
                res.trades.exit_idx,
                res.trades.exit_price,
                strict=True,
            )
        }
        theirs = {
            (int(col) // n_sym, int(col) % n_sym, int(e)): (int(x), float(p))
            for col, e, x, p in zip(
                r["col"], r["entry_idx"], r["exit_idx"], r["exit_price"], strict=True
            )
        }
        assert mine.keys() == theirs.keys(), f"{name}: entry bars differ"
        gap = bad = 0
        for key, (x, p) in mine.items():
            tx, tpr = theirs[key]
            if x == tx and abs(p - tpr) < 1e-6:
                continue
            s, sym, entry = key
            o, h, low = (data[k][tx, sym] for k in ("open", "high", "low"))
            fill = data["open"][entry, sym]
            if o >= fill * (1 + tp[s]) and low <= fill * (1 - sl[s]) and x == tx:
                gap += 1
            else:
                bad += 1
        other += bad
        print(f"{name}: {len(mine)} trades, gap_through_target={gap}, other={bad}")
    return 1 if other else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "numpy"))
