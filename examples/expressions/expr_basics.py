"""Tutorial 26: expressions, lookahead refusals, Alpha360 and a point-in-time screen.

Run from the repository root:  python examples/expressions/expr_basics.py /tmp/vq26/planted.csv
"""

import sys
from datetime import UTC, datetime

from vietquant.data.io import read_bars
from vietquant.data.screen import screen
from vietquant.features.alpha360 import alpha360, alpha360_names
from vietquant.features.expr import ExprError, compile_expr, compile_label

data = read_bars(sys.argv[1])

reversal = compile_expr("CSRank(Mean($close, 5) / $close)")
print("lookback", reversal.lookback, "lookahead", reversal.lookahead)
print(reversal)

# the same expression spelled differently has the same hash
other = compile_expr("CSRank( Div( Mean($close,5) , $close ) )")
print("same hash:", other.hash() == reversal.hash())

for text in ("Ref($close, -1) / $close - 1", "Meen($close, 5)", "$clsoe / 2"):
    try:
        compile_expr(text)
    except ExprError as exc:
        print("refused:", exc)

label = compile_label("Ref($close, -2) / Ref($close, -1) - 1")  # a target: looks ahead
print("label lookahead", label.lookahead)

wide = alpha360(data, window=60)
print(len(alpha360_names()), wide.columns[2], wide.columns[-1], len(wide))

liquid = screen(data, "CSRankDesc(Mean($close * $volume, 20)) <= 10", lag=1)
ts = data.timeline[100]
day = datetime.fromtimestamp(ts / 1e9, UTC).date()
print(f"top-10 by traded value, as known on {day}:", sorted(liquid.members(ts)))
