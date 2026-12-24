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


def test_min_variance_floor_is_a_fraction_of_the_feature_variance():
    xs = [0.0] * 60 + [1.0, -1.0] * 30  # variance 0.5; the calm state holds the zeros
    m = GaussianHMM(seed=0, min_variance=1e-3).fit(xs)
    assert m.variances[0][0] == pytest.approx(1e-3 * 0.5, rel=1e-12)
    assert m.variances[1][0] >= 1e-3 * 0.5
    assert math.isfinite(m.loglik)
    with pytest.raises(ValueError, match="feature 1 is constant"):
        GaussianHMM().fit([[x, 2.0] for x in xs])
    # constant up to rounding: 0.3 written two ways, the daily returns of a 5% deposit index;
    # both used to be fitted with a state variance of order 1e-34 for the noise
    deposit = [(1 + 0.05 / 252) ** (i + 1) / (1 + 0.05 / 252) ** i - 1 for i in range(len(xs))]
    for flat in ([0.3 if i % 2 else 0.1 + 0.2 for i in range(len(xs))], deposit):
        with pytest.raises(ValueError, match="feature 1 is constant"):
            GaussianHMM().fit([[x, v] for x, v in zip(xs, flat, strict=True)])


def test_fit_does_not_depend_on_the_units_of_the_returns():
    # one-minute returns of a quiet instrument: calm sd 0.5 bp, volatile 1.5 bp, so the calm
    # variance 2.5e-9 lies below 1e-8; in percent the same returns must give the same model.
    # EM stops on a gain relative to |loglik|, which shifts by n log(100) between the two
    # units, so both fits run to a tight tolerance
    xs, states = simulate(3000, 5, (0.99, 0.99), (0.0, 0.0), (5e-5, 1.5e-4))
    raw = GaussianHMM(seed=0, tol=1e-12).fit(xs)
    pct = GaussianHMM(seed=0, tol=1e-12).fit([100.0 * x for x in xs])
    assert raw.variances[0][0] == pytest.approx(5e-5**2, rel=0.1)  # generating variance
    for a, b in zip(raw.variances, pct.variances, strict=True):
        assert a[0] == pytest.approx(b[0] / 1e4, rel=1e-6)
    f_raw, f_pct = raw.filter(xs), pct.filter([100.0 * x for x in xs])
    assert max(abs(p[1] - q[1]) for p, q in zip(f_raw, f_pct, strict=True)) < 1e-9
    assert accuracy(f_raw, states) > 0.95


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


# ----------------------------------------------------------------------------- hmmlearn oracle
# Reference values from hmmlearn 0.3.3 (numpy 2.5.5), diagonal covariances, with every parameter
# fixed (no initialisation) and the priors switched off (covars_prior=0, startprob_prior=1,
# transmat_prior=1, means_weight=0) so that EM is the plain Baum-Welch update of this module.
# The inputs and the exact script (the data are built with random.Random, as below):
#
# # hmmlearn reference values for tests/test_stats_hmm.py (hmmlearn 0.3.3, numpy 2.5.5).
# import math
# import random
#
# import numpy as np
# from hmmlearn.hmm import GaussianHMM
#
#
# def simulate(n, seed, stay, means, sds):
#     rng = random.Random(seed)
#     state, xs = 0, []
#     for _ in range(n):
#         if rng.random() > stay[state]:
#             state = 1 - state
#         xs.append(rng.gauss(means[state], sds[state]))
#     return xs
#
#
# X1 = [[x] for x in simulate(80, 5, (0.9, 0.85), (0.0005, -0.001), (0.008, 0.025))]
# X2 = [[x, 3.0 * abs(x) + 0.002 * math.sin(i)] for i, (x,) in enumerate(X1[:60])]
#
# CASES = {
#     "one_feature_two_states": (
#         X1,
#         [0.7, 0.3],
#         [[0.9, 0.1], [0.2, 0.8]],
#         [[0.0], [-0.002]],
#         [[6e-5], [5e-4]],
#     ),
#     "two_features_three_states": (
#         X2,
#         [0.5, 0.3, 0.2],
#         [[0.8, 0.1, 0.1], [0.15, 0.7, 0.15], [0.05, 0.25, 0.7]],
#         [[0.0, 0.01], [0.001, 0.04], [-0.003, 0.07]],
#         [[4e-5, 1e-5], [2e-4, 4e-4], [8e-4, 2e-3]],
#     ),
# }
#
#
# def make(k, start, trans, means, covars, n_iter):
#     m = GaussianHMM(
#         k, covariance_type="diag", init_params="", params="stmc", n_iter=n_iter, tol=-1.0,
#         min_covar=1e-12, covars_prior=0.0, covars_weight=1.0,
#         startprob_prior=1.0, transmat_prior=1.0, means_prior=0.0, means_weight=0.0,
#     )
#     m.startprob_, m.transmat_ = np.array(start), np.array(trans)
#     m.means_, m.covars_ = np.array(means), np.array(covars)
#     return m
#
#
#
#
#
# for name, (X, start, trans, means, covars) in CASES.items():
#     k, arr = len(start), np.array(X)
#     m = make(k, start, trans, means, covars, 1)
#     print(name, "score", m.score(arr), "viterbi", m.predict(arr).tolist())
#     post = m.predict_proba(arr)  # smoothed posteriors at rows 0, 17 and the last
#     for t in (1, 10, 40):  # filtered: the last posterior of a prefix
#         make(k, start, trans, means, covars, 1).predict_proba(arr[:t])[-1]
#     for n_iter in (1, 10):  # n_iter EM iterations from the fixed start
#         m = make(k, start, trans, means, covars, n_iter).fit(arr)
#         print(m.startprob_, m.transmat_, m.means_, np.diagonal(m.covars_, axis1=1, axis2=2))
#
# One difference is a convention, not a bug: this module floors a start probability at 1e-10
# before renormalising, hmmlearn does not, so a start probability that EM drives to ~1e-22
# differs by 2e-10.
HMMLEARN = {
    "one_feature_two_states": {
        "score": 237.90082622169675,
        "viterbi": (
            "11000000011100000000000000000000000000000001110000000000011111110000000000000000"
        ),
        "smooth": {
            0: [0.4577656396005474, 0.5422343603994564],
            17: [0.7906169703931427, 0.20938302960684316],
            79: [0.9104828695432821, 0.08951713045672101],
        },
        "filter": {
            1: [0.8710287755032412, 0.12897122449675893],
            10: [0.5505525755703409, 0.4494474244296574],
            40: [0.7534430933980675, 0.24655690660192767],
        },
        "em1": {
            "startprob": [0.45776563960054567, 0.5422343603994544],
            "transmat": [
                [0.8943919335571546, 0.10560806644284536],
                [0.280258206973467, 0.719741793026533],
            ],
            "means": [[0.0005534881888216638], [0.005417238441861862]],
            "variances": [[6.942084528878459e-05], [0.00034679603928522055]],
            "score": 241.35797797343037,
        },
        "em10": {
            "startprob": [0.0008454707044712954, 0.9991545292955287],
            "transmat": [
                [0.8576232669012812, 0.14237673309871876],
                [0.433351269343682, 0.5666487306563179],
            ],
            "means": [[0.00018685406928957253], [0.006823534990538729]],
            "variances": [[7.24817165215492e-05], [0.0003463337408721536]],
            "score": 242.18010441564,
        },
    },
    "two_features_three_states": {
        "score": 303.1713319233496,
        "viterbi": "020011110222111111110110000011000000111100022111111001111101",
        "smooth": {
            0: [0.3716479711681723, 0.2573407014796367, 0.3710113273521779],
            17: [0.23770624981233882, 0.721190864125361, 0.041102886062292614],
            59: [7.914182596990246e-18, 0.8260902872189502, 0.1739097127810294],
        },
        "filter": {
            1: [0.6233528296113513, 0.2877491187289048, 0.08889805165974386],
            10: [6.453205128225286e-49, 0.7469799960552138, 0.25302000394478297],
            40: [4.7078631966707263e-20, 0.8891696666312882, 0.1108303333687244],
        },
        "em1": {
            "startprob": [0.37164797116817716, 0.2573407014796401, 0.3710113273521828],
            "transmat": [
                [0.5260858855347186, 0.33054555559373294, 0.14336855887154848],
                [0.23173454194073595, 0.7008362657255822, 0.06742919233368193],
                [0.16671483315301242, 0.3760411624464643, 0.45724400440052326],
            ],
            "means": [
                [0.00015223139460477842, 0.00799842970207427],
                [0.0024230000137603885, 0.02690314129267474],
                [0.009712997732943165, 0.06511073084179377],
            ],
            "variances": [
                [1.0067873833817419e-05, 3.323456985001418e-05],
                [0.00011941216449038244, 0.0004069625486680524],
                [0.000571385981719575, 0.0017367482781538793],
            ],
            "score": 353.39022647976674,
        },
        "em10": {
            "startprob": [1.0, 5.476215920186542e-22, 8.258117680829547e-29],
            "transmat": [
                [0.259773011928817, 0.5433580677395401, 0.1968689203316429],
                [0.48964732616420675, 0.3883898604383497, 0.12196281339744343],
                [0.19511679903188772, 0.4700629806323862, 0.33482022033572606],
            ],
            "means": [
                [3.486539095881475e-05, 0.003632680187545143],
                [-5.552628464578935e-06, 0.024744660737182383],
                [0.015192742675218604, 0.07702284154040141],
            ],
            "variances": [
                [2.1925232912473045e-06, 6.985042169107518e-06],
                [7.869212103607675e-05, 9.998169603510061e-05],
                [0.0005031013154476105, 0.0006690512861268747],
            ],
            "score": 383.39755688891205,
        },
    },
}


def oracle_inputs():
    one = [[x] for x in simulate(80, 5, (0.9, 0.85), (0.0005, -0.001), (0.008, 0.025))[0]]
    two = [[x, 3.0 * abs(x) + 0.002 * math.sin(i)] for i, (x,) in enumerate(one[:60])]
    return {
        "one_feature_two_states": (
            one,
            [0.7, 0.3],
            [[0.9, 0.1], [0.2, 0.8]],
            [[0.0], [-0.002]],
            [[6e-5], [5e-4]],
        ),
        "two_features_three_states": (
            two,
            [0.5, 0.3, 0.2],
            [[0.8, 0.1, 0.1], [0.15, 0.7, 0.15], [0.05, 0.25, 0.7]],
            [[0.0, 0.01], [0.001, 0.04], [-0.003, 0.07]],
            [[4e-5, 1e-5], [2e-4, 4e-4], [8e-4, 2e-3]],
        ),
    }


ORACLE = oracle_inputs()


def fixed_model(name):
    _, start, trans, means, variances = ORACLE[name]
    model = GaussianHMM(len(start))
    model.startprob, model.transmat = list(start), [list(r) for r in trans]
    model.means, model.variances = [list(r) for r in means], [list(r) for r in variances]
    model.n_features = len(means[0])
    return model


def close_rows(got, want, abs_tol):
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert g == pytest.approx(w, rel=1e-9, abs=abs_tol)


@pytest.mark.parametrize("name", sorted(ORACLE))
def test_score_viterbi_and_posteriors_match_hmmlearn(name):
    x = ORACLE[name][0]
    ref = HMMLEARN[name]
    model = fixed_model(name)
    assert model.score(x) == pytest.approx(ref["score"], rel=1e-12, abs=1e-9)
    assert "".join(map(str, model.viterbi(x))) == ref["viterbi"]
    smooth = model.smooth(x)
    for t, want in ref["smooth"].items():
        close_rows([smooth[t]], [want], 1e-12)
    for t, want in ref["filter"].items():
        close_rows([model.filter(x[:t])[-1]], [want], 1e-12)


@pytest.mark.parametrize("name", sorted(ORACLE))
@pytest.mark.parametrize("iterations", [1, 10])
def test_em_iterations_from_fixed_parameters_match_hmmlearn(name, iterations):
    x, start, trans, means, variances = ORACLE[name]
    ref = HMMLEARN[name][f"em{iterations}"]
    # _run_em is the Baum-Welch loop fit() restarts from its own initialisation; calling it
    # directly pins the update to hmmlearn's from identical starting parameters
    ll, mu, var, tr, pi, _, trace = GaussianHMM(len(start), tol=1e-300)._run_em(
        x,
        [list(r) for r in means],
        [list(r) for r in variances],
        [list(r) for r in trans],
        list(start),
        n_iter=iterations,
    )
    assert len(trace) == iterations + 1
    close_rows(mu, ref["means"], 1e-12)
    close_rows(var, ref["variances"], 1e-14)
    close_rows(tr, ref["transmat"], 1e-12)
    close_rows([pi], [ref["startprob"]], 1e-9)  # the 1e-10 floor, see above
    assert ll == pytest.approx(ref["score"], rel=1e-12, abs=1e-8)


# hmmlearn 0.3.3 (numpy 2.5.5): the maximum-likelihood fit of the two-state, one-feature model
# to simulate() with its defaults (2000 bars), EM run to convergence (tol=1e-12) from a start
# well away from the answer.  Starting from the fit of this module instead lands on the same
# point to 1e-7, so the optimum is unique and independent of the initialisation:
#
#   m = hmmlearn.hmm.GaussianHMM(2, covariance_type="diag", init_params="", params="stmc",
#       n_iter=5000, tol=1e-12, min_covar=1e-12, covars_prior=0.0, covars_weight=1.0,
#       startprob_prior=1.0, transmat_prior=1.0, means_prior=0.0, means_weight=0.0)
#   m.startprob_, m.transmat_ = np.array([.5, .5]), np.array([[.8, .2], [.3, .7]])
#   m.means_, m.covars_ = np.array([[0.0014], [-0.0002]]), np.array([[1.2e-4], [1.2e-3]])
#   X = np.array(simulate()[0]).reshape(-1, 1)
#   m.fit(X)
#   m.means_, m.covars_, m.transmat_, m.score(X)
MLE_MEANS = [0.000823045657759163, -0.0023828609761924434]
MLE_VARIANCES = [6.134725771656294e-05, 0.000608698895628913]
MLE_TRANSMAT = [
    [0.9789929178411618, 0.02100708215883816],
    [0.06190893609546643, 0.9380910639045336],
]
MLE_LOGLIK = 6128.865062246263


def test_fit_reaches_the_maximum_likelihood_optimum_found_by_hmmlearn(fitted):
    # EM here stops when the gain falls below 1e-6 of |loglik| (6e-3 nats), so the fit sits a
    # few 1e-5 nats short of the optimum: parameters agree to ~1e-4 relative.  The recovery
    # test above compares with the generating parameters instead, where the 25% / 0.04 margins
    # are sampling error of one 2000-bar path (the MLE transition probability is 0.938 against
    # a true 0.95), not slack in the fitter.
    assert [r[0] for r in fitted.means] == pytest.approx(MLE_MEANS, rel=1e-3)
    assert [r[0] for r in fitted.variances] == pytest.approx(MLE_VARIANCES, rel=1e-3)
    for got, want in zip(fitted.transmat, MLE_TRANSMAT, strict=True):
        assert got == pytest.approx(want, abs=2e-4)
    assert fitted.loglik <= MLE_LOGLIK + 1e-6
    assert fitted.loglik == pytest.approx(MLE_LOGLIK, abs=1e-3)
