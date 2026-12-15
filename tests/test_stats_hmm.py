from __future__ import annotations

import math
import random

import pytest

from vietquant.stats import GaussianHMM


def simulate(n=2000, seed=3, stay=(0.98, 0.95), means=(0.0005, -0.001), sds=(0.008, 0.025)):
    rng = random.Random(seed)
    state, xs, states = 0, [], []
    for _ in range(n):
        if rng.random() > stay[state]:
            state = 1 - state
        states.append(state)
        xs.append(rng.gauss(means[state], sds[state]))
    return xs, states


@pytest.fixture(scope="module")
def data():
    return simulate()


@pytest.fixture(scope="module")
def fitted(data):
    return GaussianHMM(seed=1).fit(data[0])


def accuracy(prob, truth):
    return sum((p[1] > 0.5) == (s == 1) for p, s in zip(prob, truth, strict=True)) / len(truth)


def test_recovers_two_separated_regimes(fitted, data):
    assert fitted.n_features == 1
    assert fitted.variances[0][0] == pytest.approx(0.008**2, rel=0.25)
    assert fitted.variances[1][0] == pytest.approx(0.025**2, rel=0.25)
    assert fitted.variances[0][0] < fitted.variances[1][0]  # sorted by variance
    assert fitted.transmat[0][0] == pytest.approx(0.98, abs=0.02)
    assert fitted.transmat[1][1] == pytest.approx(0.95, abs=0.04)
    for row in fitted.transmat:
        assert sum(row) == pytest.approx(1.0)
    assert sum(fitted.startprob) == pytest.approx(1.0)
    assert fitted.loglik == pytest.approx(fitted.score(data[0]), rel=1e-9)
    assert accuracy(fitted.filter(data[0]), data[1]) > 0.88
    assert accuracy(fitted.smooth(data[0]), data[1]) >= accuracy(fitted.filter(data[0]), data[1])
    path = fitted.viterbi(data[0])
    assert sum(p == s for p, s in zip(path, data[1], strict=True)) / len(path) > 0.9


def test_filter_never_uses_future_data_but_smooth_does(fitted, data):
    xs = data[0]
    changed = xs[:1000] + [x * 10 for x in xs[1000:]]
    f_a, f_b = fitted.filter(xs), fitted.filter(changed)
    assert f_a[:1000] == f_b[:1000]
    assert f_a[1100] != f_b[1100]
    s_a, s_b = fitted.smooth(xs), fitted.smooth(changed)
    assert max(abs(a[1] - b[1]) for a, b in zip(s_a[:1000], s_b[:1000], strict=True)) > 1e-6
    # filtering a prefix equals the prefix of filtering the whole
    assert fitted.filter(xs[:500]) == f_a[:500]
    assert fitted.smooth(xs[:500]) != s_a[:500]


def test_probabilities_are_distributions_and_filter_matches_smooth_at_the_end(fitted, data):
    f, s = fitted.filter(data[0]), fitted.smooth(data[0])
    for row in (*f[:5], *s[:5], f[-1], s[-1]):
        assert sum(row) == pytest.approx(1.0) and all(0.0 <= p <= 1.0 for p in row)
    assert f[-1] == pytest.approx(s[-1])


def test_multifeature_fit_and_determinism(data):
    xs = data[0]
    rows = [[x, abs(x)] for x in xs[:1200]]
    a = GaussianHMM(seed=2, restarts=2).fit(rows)
    b = GaussianHMM(seed=2, restarts=2).fit(rows)
    assert a.n_features == 2 and (a.means, a.transmat, a.loglik) == (b.means, b.transmat, b.loglik)
    assert a.variances[0][0] < a.variances[1][0]
    assert len(a.filter(rows)[0]) == 2
    with pytest.raises(ValueError):
        a.filter(xs)  # wrong feature count


def test_three_states():
    rng = random.Random(7)
    xs, sds, st = [], (0.005, 0.015, 0.04), 0
    for _ in range(1500):
        if rng.random() > 0.97:
            st = rng.randrange(3)
        xs.append(rng.gauss(0.0, sds[st]))
    m = GaussianHMM(3, seed=0).fit(xs)
    v = [row[0] for row in m.variances]
    assert v == sorted(v) and v[2] > 6 * v[0]
    assert len(m.filter(xs)[0]) == 3


def test_unfitted_and_bad_arguments_rejected(data):
    m = GaussianHMM()
    for call in (lambda: m.filter([0.1]), lambda: m.smooth([0.1]), lambda: m.viterbi([0.1])):
        with pytest.raises(RuntimeError):
            call()
    for kwargs in (
        {"n_states": 1},
        {"n_iter": 0},
        {"restarts": 0},
        {"tol": 0},
        {"min_variance": 0},
    ):
        with pytest.raises(ValueError):
            GaussianHMM(**kwargs)
    for bad in ([], [0.1] * 5, [0.1, float("nan")] * 20, [[0.1, 0.2], [0.3]] * 20):
        with pytest.raises(ValueError):
            GaussianHMM().fit(bad)


def test_min_variance_floor_is_respected():
    xs = [0.0] * 60 + [1.0, -1.0] * 30
    m = GaussianHMM(seed=0, min_variance=1e-4).fit(xs)
    assert all(v[0] >= 1e-4 for v in m.variances)
    assert math.isfinite(m.loglik)


def test_em_log_likelihood_never_decreases(data):
    rows = [[x, abs(x) * 3.0 + 0.001 * math.sin(i)] for i, x in enumerate(data[0][:800])]
    for features, k in ((data[0][:800], 2), (rows, 2), (rows, 3)):
        for seed in (0, 1, 2):
            # n_iter <= 15 keeps the whole run in one EM stage, so the trace is complete
            model = GaussianHMM(k, seed=seed, restarts=1, n_iter=15, tol=1e-14).fit(features)
            trace = model.loglik_trace
            assert len(trace) == 16
            gaps = [b - a for a, b in zip(trace, trace[1:], strict=False)]
            assert min(gaps) >= -1e-9 * (1.0 + abs(trace[0]))
            assert trace[-1] > trace[0]
            assert trace[-1] == pytest.approx(model.loglik, rel=1e-12)
            assert model.loglik == pytest.approx(model.score(features), rel=1e-9)


def test_converged_flag_distinguishes_a_spent_budget(data):
    assert GaussianHMM(seed=1).fit(data[0]).converged
    capped = GaussianHMM(n_iter=2, restarts=1, tol=1e-12, seed=1).fit(data[0])
    assert not capped.converged
    assert len(capped.loglik_trace) == 3  # two EM steps plus the score of the returned parameters
