"""Factor mining: a planted factor is recovered; best-of-noise is rejected by the DSR."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from vietquant.core.domain import Bar, to_ns
from vietquant.data.bars import MarketData
from vietquant.features.expr import compile_expr
from vietquant.research.mining import (
    GrammarRandom,
    Mutator,
    make_proposer,
    mine,
)
from vietquant.research.study import Study

PLANTED = "Div(Mean($volume,5),Mean($volume,20))"


def _bar(sym: str, i: int, o: float, c: float, rng: random.Random) -> Bar:
    hi = max(o, c) * (1 + 0.002 * rng.random())
    lo = min(o, c) * (1 - 0.002 * rng.random())
    q = lambda x: Decimal(f"{x:.4f}")  # noqa: E731
    start = datetime(2022, 1, 3, 8, tzinfo=UTC)
    return Bar(
        sym,
        to_ns(start + timedelta(days=i)),
        q(o),
        q(max(hi, o, c)),
        q(min(lo, o, c)),
        q(c),
        Decimal(int(1e5 * (1 + rng.random()))),
    )


def universe(*, planted: float, n_sym: int = 14, n_bars: int = 330, seed: int = 3) -> MarketData:
    """Next-bar returns load on the cross-sectionally demeaned ``Mean(volume,5)/Mean(volume,20)``
    (volume is exogenous AR(1), so there is no feedback) with strength ``planted``;
    ``planted=0`` is pure noise."""
    rng = random.Random(seed)
    logv = [[11.0 + rng.gauss(0, 0.3)] for _ in range(n_sym)]
    for _ in range(n_bars - 1):
        for lv in logv:
            lv.append(11.0 + 0.8 * (lv[-1] - 11.0) + 0.3 * rng.gauss(0, 1))
    vol = [[math.exp(x) for x in lv] for lv in logv]
    paths = [[50.0 + 10 * rng.random()] for _ in range(n_sym)]
    for t in range(n_bars - 1):
        sig = []
        for v in vol:
            w5, w20 = v[max(0, t - 4) : t + 1], v[max(0, t - 19) : t + 1]
            sig.append(sum(w5) / len(w5) / (sum(w20) / len(w20)) - 1.0)
        mean = sum(sig) / n_sym
        for p, s in zip(paths, sig, strict=True):
            p.append(p[-1] * math.exp(planted * (s - mean) + 0.01 * rng.gauss(0, 1)))
    bars = []
    for k, p in enumerate(paths):
        for i, c in enumerate(p):
            o = p[i - 1] if i else c
            bar = _bar(f"S{k:02d}", i, o, c, rng)
            bars.append(replace(bar, volume=Decimal(int(vol[k][i]))))
    return MarketData.from_bars(bars)


@pytest.fixture
def study(tmp_path):
    return Study.open("mine-test", path=tmp_path / "exp.db")


def test_planted_factor_recovered_in_top3(study):
    data = universe(planted=0.15)
    result = mine(study, data, GrammarRandom(3, depth=2, batch=10), rounds=40, holdout=0.25, top=3)
    exprs = [row["expr"] for row in result.leaderboard.rows()]
    assert PLANTED in exprs
    assert result.n_trials == study.n_trials == result.n_recorded
    top = next(r for r in result.leaderboard.rows() if r["expr"] == PLANTED)
    assert top["score"] > 0.3 and top["holdout_ic"] > 0.1  # holds out of sample


def test_mutator_proposes_valid_new_variants_of_the_best(study):
    data = universe(planted=0.15)
    first = mine(study, data, GrammarRandom(3, depth=2, batch=10), rounds=20, top=3)
    mutator = Mutator(9, parents=2, batch=12)
    proposals = mutator.propose(first.candidates)
    assert 0 < len(proposals) <= 12
    seen = {c.expr for c in first.candidates}
    for text in proposals:
        assert compile_expr(text).lookahead == 0
        assert text not in seen
    # the mutator runs end to end inside mine()
    second = mine(study, data, mutator, rounds=3, top=3)
    assert second.n_recorded > 0


def test_dsr_rejects_best_of_noise(study):
    data = universe(planted=0.0, seed=8)
    result = mine(study, data, GrammarRandom(2, depth=3, batch=10), rounds=50)
    assert result.n_recorded >= 400
    assert result.report.verdict == "not_significant"
    assert not any(r["significant"] for r in result.leaderboard.rows())
    # without deflation the best noise IC would look "good"
    assert result.leaderboard["score"][0] > 0.02


def test_every_valid_candidate_is_a_trial_and_invalid_counted(study):
    class Fixed:
        def propose(self, history):
            return [
                "Mean($close, 5)",
                "Mean($close,5)",
                "Mean($clsoe, 5)",
                "Ref($close,-1)",
                "$vwap",
            ]

    data = universe(planted=0.0, n_sym=6, n_bars=60)
    result = mine(study, data, Fixed(), rounds=2)
    assert result.n_recorded == 1  # only the first is new and valid
    assert result.n_duplicates >= 1 and result.n_invalid >= 3
    assert study.n_trials == 1


def test_holdout_is_never_in_trial_returns(study):
    data = universe(planted=0.5, n_sym=8, n_bars=120)
    result = mine(study, data, GrammarRandom(1, batch=3), rounds=2, holdout=0.25)
    cut = to_ns(result.holdout_range[0])
    for t in study.trials():
        assert t.timestamps[-1] < cut
    assert result.train_range[1] < result.holdout_range[0]


def test_sealed_lockbox_is_excluded(study):
    data = universe(planted=0.5, n_sym=8, n_bars=120)
    seal = data.timeline[90]
    study.seal(seal)
    mine(study, data, GrammarRandom(1, batch=3), rounds=2)
    assert all(t.timestamps[-1] < seal for t in study.trials())


def test_deterministic_for_a_seed(tmp_path):
    data = universe(planted=0.5, n_sym=8, n_bars=100)
    runs = []
    for k in range(2):
        s = Study.open("d", path=tmp_path / f"{k}.db")
        runs.append([c.expr for c in mine(s, data, GrammarRandom(4, batch=5), rounds=3).candidates])
    assert runs[0] == runs[1]


def test_generated_expressions_compile_and_are_causal():
    gen = GrammarRandom(0, depth=4, batch=50)
    for text in gen.propose(()):
        e = compile_expr(text)
        assert e.lookahead == 0


def test_inputs_rejected(study):
    data = universe(planted=0.0, n_sym=6, n_bars=60)
    with pytest.raises(ValueError, match="metric"):
        mine(study, data, GrammarRandom(0), rounds=1, metric="nope")
    with pytest.raises(ValueError, match="rounds"):
        mine(study, data, GrammarRandom(0), rounds=0)
    with pytest.raises(ValueError, match="holdout"):
        mine(study, data, GrammarRandom(0), rounds=1, holdout=1.5)
    with pytest.raises(ValueError, match="unknown proposer"):
        make_proposer("nope", seed=0)
