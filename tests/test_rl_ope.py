"""Off-policy evaluation against exact values of a finite MDP."""

from __future__ import annotations

import statistics as st
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_rl_offline import COVER, GAMMA, POOR, Mixture, chain  # noqa: E402

from vietquant.rl import ope  # noqa: E402
from vietquant.rl.offline import TransitionDataset, collect  # noqa: E402

ENV = chain(horizon=12)
TARGET = Mixture([[0.8, 0.15, 0.05]] * 4)
TRUTH = ENV.policy_value(TARGET.table, GAMMA, horizon=ENV.horizon)
FQE = {"iterations": 25}


def small_dataset() -> TransitionDataset:
    """Two episodes with hand-computable ratios (see the test)."""
    return TransitionDataset(
        [(0.0,), (1.0,), (0.0,)],
        [0, 1, 1],
        [1.0, 2.0, 3.0],
        [(1.0,), (1.0,), (1.0,)],
        [False, True, True],
        [False, False, False],
        [0, 0, 1],
        [0, 1, 0],
        behaviour_probs=[0.5, 0.25, 0.5],
        n_actions=2,
    )


def test_estimators_match_hand_computation():
    data = small_dataset()
    pol = lambda obs, info=None: 0 if obs[0] == 0.0 else 1  # noqa: E731
    # rho: episode 0 -> (2, 4); episode 1 -> (0,).  G = (1 + .5*2, 3) = (2, 3); w = (8, 0)
    kw = {"gamma": 0.5}
    assert ope.target_probabilities(data, pol) == [1.0, 1.0, 0.0]
    assert ope.importance_sampling(data, pol, **kw) == pytest.approx((8 * 2 + 0) / 2)
    assert ope.weighted_importance_sampling(data, pol, **kw) == pytest.approx(2.0)
    # PDIS: episode 0 = 1*2 + .5 * 2 * (2*4) = 10, episode 1 = 3 * 0
    assert ope.per_decision_importance_sampling(data, pol, **kw) == pytest.approx(5.0)
    # WPDIS: t=0: (2*1 + 0*3)/(2 + 0) = 1; t=1: .5 * (8*2)/8 = 1
    assert ope.weighted_per_decision_importance_sampling(data, pol, **kw) == pytest.approx(2.0)
    # clipped ratios (2, 2): w = 4, G = 2, so (4 * 2 + 0) / 2
    assert ope.importance_sampling(data, pol, gamma=0.5, clip=2.0) == pytest.approx(4.0)
    assert ope.effective_sample_size([8.0, 0.0]) == pytest.approx(1.0)
    assert ope.effective_sample_size([1.0, 1.0, 1.0]) == pytest.approx(3.0)


def test_on_policy_data_gives_the_behaviour_value_and_full_ess():
    data = collect(ENV, COVER, 60, seed=1)
    table = ope.evaluate_offline(
        data, COVER, ["behaviour", "is", "wis", "pdis", "wpdis"], gamma=GAMMA, n_boot=20
    )
    est = dict(zip(table["method"], table["estimate"], strict=True))
    assert len({round(v, 9) for v in est.values()}) == 1  # all weights are 1
    assert all(e == pytest.approx(60.0) for e in table["ess"] if e is not None)
    assert est["is"] == pytest.approx(st.fmean(data.returns(GAMMA)))


def test_estimators_are_unbiased_and_wis_has_lower_variance():
    runs: dict[str, list[float]] = {k: [] for k in ("is", "wis", "pdis", "dr", "fqe")}
    for k in range(250):
        data = collect(ENV, COVER, 40, seed=1000 * k)
        runs["is"].append(ope.importance_sampling(data, TARGET, gamma=GAMMA))
        runs["wis"].append(ope.weighted_importance_sampling(data, TARGET, gamma=GAMMA))
        runs["pdis"].append(ope.per_decision_importance_sampling(data, TARGET, gamma=GAMMA))
        runs["dr"].append(ope.doubly_robust(data, TARGET, gamma=GAMMA, fqe=FQE))
        runs["fqe"].append(ope.fitted_q_evaluation(data, TARGET, gamma=GAMMA, fqe=FQE))
    sd = {k: st.stdev(v) for k, v in runs.items()}
    for key in ("is", "pdis", "dr"):  # unbiased: the mean over datasets hits the truth
        se = sd[key] / len(runs[key]) ** 0.5
        assert abs(st.fmean(runs[key]) - TRUTH) < 4 * se, key
    assert abs(st.fmean(runs["fqe"]) - TRUTH) < 0.1  # tabular model is right: tiny bias
    assert sd["wis"] < 0.7 * sd["is"]
    assert sd["pdis"] < sd["is"]
    assert sd["dr"] < 0.5 * sd["pdis"]
    assert sd["fqe"] < sd["dr"]


def test_doubly_robust_stays_unbiased_with_a_bad_q_model():
    # one FQE iteration gives Qhat = one-step reward means: wrong, DR must still be unbiased
    runs = [
        ope.doubly_robust(
            collect(ENV, COVER, 40, seed=7000 + k), TARGET, gamma=GAMMA, fqe={"iterations": 1}
        )
        for k in range(200)
    ]
    se = st.stdev(runs) / len(runs) ** 0.5
    assert abs(st.fmean(runs) - TRUTH) < 4 * se


def test_bootstrap_interval_coverage():
    hits = {"pdis": 0, "wis": 0}
    trials = 80
    for k in range(trials):
        data = collect(ENV, COVER, 60, seed=50_000 + k)
        table = ope.evaluate_offline(
            data, TARGET, ["pdis", "wis"], gamma=GAMMA, n_boot=100, alpha=0.1, seed=k
        )
        for method, lo, hi in zip(table["method"], table["ci_low"], table["ci_high"], strict=True):
            hits[method] += lo <= TRUTH <= hi
    # nominal 90 %; WIS is biased in small samples, so allow a wide margin
    assert hits["pdis"] / trials >= 0.78
    assert hits["wis"] / trials >= 0.7


def test_evaluate_offline_table_and_fqe_interval():
    data = collect(ENV, COVER, 120, seed=3)
    table = ope.evaluate_offline(
        data, TARGET, gamma=GAMMA, n_boot=40, fqe={"iterations": 20}, fqe_n_boot=10
    )
    assert table.columns == (
        "method",
        "estimate",
        "ci_low",
        "ci_high",
        "std_error",
        "ess",
        "ess_fraction",
        "n_episodes",
    )
    assert list(table["method"]) == ["behaviour", "is", "wis", "pdis", "dr", "fqe"]
    for m, est, lo, hi in zip(
        table["method"], table["estimate"], table["ci_low"], table["ci_high"], strict=True
    ):
        assert lo <= hi and (m == "behaviour" or abs(est - TRUTH) < 6)
    rows = {r["method"]: r for r in table.rows()}
    assert rows["fqe"]["ess"] is None and rows["is"]["ess"] <= 120
    assert rows["behaviour"]["estimate"] == pytest.approx(st.fmean(data.returns(GAMMA)))
    assert abs(rows["dr"]["estimate"] - TRUTH) < 1.0
    # ess shrinks as the target moves away from the behaviour
    greedy = lambda obs, info=None: 0  # noqa: E731
    far = ope.evaluate_offline(data, greedy, ["is"], gamma=GAMMA, n_boot=0)
    assert far["ess"][0] < rows["is"]["ess"] and far["ci_low"][0] is None


def test_evaluate_offline_errors():
    data = collect(ENV, COVER, 10, seed=3)
    with pytest.raises(ValueError, match="methods"):
        ope.evaluate_offline(data, TARGET, ["magic"])
    no_probs = collect(ENV, lambda o, i=None: 0, 5, seed=0, behaviour_probs=False)
    with pytest.raises(ValueError, match="behaviour_probs"):
        ope.evaluate_offline(no_probs, TARGET, ["is"], n_boot=0)
    # a model-based method does not need behaviour probabilities
    assert ope.evaluate_offline(no_probs, TARGET, ["fqe"], gamma=GAMMA, n_boot=0)["estimate"][0] < 0
    box = TransitionDataset([(0.0,)], [(1.0,)], [0.0], [(0.0,)], [True], [False], [0], [0])
    with pytest.raises(ValueError, match="discrete"):
        ope.evaluate_offline(box, TARGET, ["fqe"])
    with pytest.raises(ValueError, match="folds"):
        ope.doubly_robust(data.subset([0]), TARGET, folds=2)
    bad = lambda obs, info=None: 7  # noqa: E731
    with pytest.raises(ValueError, match="invalid discrete action"):
        ope.importance_sampling(data, bad)


def test_poor_coverage_is_flagged_by_ess():
    # logs of a policy that (almost) never traps cannot tell us about a trapping target
    trap = Mixture([[0.0, 0.0, 1.0]] * 4)
    data = collect(ENV, POOR, 100, seed=5)
    table = ope.evaluate_offline(data, trap, ["is"], gamma=GAMMA, n_boot=0)
    assert table["ess_fraction"][0] < 0.05


def test_monte_carlo_value_matches_exact_value():
    mean, se = ope.monte_carlo_value(ENV, TARGET, 3000, seed=11, gamma=GAMMA)
    assert abs(mean - TRUTH) < 4 * se
