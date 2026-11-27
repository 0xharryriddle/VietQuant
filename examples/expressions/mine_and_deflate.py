"""Tutorial 26: one pre-registered factor versus a mined one, on planted and noise data.

Run from the repository root after
``python examples/expressions/make_bars.py /tmp/vq26``:
``python examples/expressions/mine_and_deflate.py /tmp/vq26``
"""

import sys
import tempfile
from pathlib import Path

from vietquant.data.io import read_bars
from vietquant.research.mining import GrammarRandom, Mutator, mine
from vietquant.research.study import Study


class Fixed:
    """A proposer that proposes one expression decided in advance."""

    def __init__(self, expr: str) -> None:
        self.expr, self.used = expr, False

    def propose(self, history):
        out = [] if self.used else [self.expr]
        self.used = True
        return out


def run(folder: Path, name: str, db: str) -> None:
    data = read_bars(folder / f"{name}.csv")
    opts = {"metric": "rank_ic", "holdout": 0.25, "min_names": 10, "top": 1}

    # 1. the hypothesis you wrote down before looking: a 5-day reversal
    one = Study.open(f"{name}-hypothesis", path=db)
    res = mine(one, data, Fixed("CSRank(Mean($close, 5) / $close)"), rounds=1, **opts)
    row = {c: res.leaderboard[c][0] for c in ("ic_mean", "holdout_ic", "dsr", "significant")}
    print(f"{name:8} 1 trial   verdict {res.report.verdict:16} {row}")

    # 2. the same data searched by a miner: 10 random rounds, then 10 mutation rounds
    many = Study.open(f"{name}-mined", path=db)
    mine(many, data, GrammarRandom(seed=1, depth=3, batch=8), rounds=10, **opts)
    res = mine(many, data, Mutator(seed=2, batch=8), rounds=10, **opts)
    row = {c: res.leaderboard[c][0] for c in ("ic_mean", "holdout_ic", "dsr", "significant")}
    print(f"{name:8} {res.n_trials} trials verdict {res.report.verdict:16} {row}")
    rep = res.report
    print(
        f"         expected max per-period SR of {rep.n_trials} unskilled trials: "
        f"{rep.expected_max_sharpe:.3f} (SR variance across trials {rep.sr_variance:.4f})"
    )
    print("         best:", res.leaderboard["expr"][0][:70])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    db = str(Path(tempfile.mkdtemp()) / "mining.db")
    for name in ("planted", "noise"):
        run(folder, name, db)
