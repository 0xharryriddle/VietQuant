"""Tests for ``vietquant.optimal.microprice`` and ``vietquant.optimal.queue``."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.numerics import matvec
from vietquant.optimal.microprice import (
    fit_microprice,
    solve_microprice_chain,
    weighted_mid,
)
from vietquant.optimal.queue import (
    CLLParams,
    QueueReactiveModel,
    cont_larrard_prob_up,
    cont_larrard_prob_up_diffusion,
    expected_time_numeric,
    fill_probability_markov,
    make_queue_reactive,
    prob_up_numeric,
    queue_fill_probability,
    simulate_next_price_move,
    simulate_queue_reactive,
)

# ---------------------------------------------------------------------------------------------
# Micro-price: chains solved by hand
# ---------------------------------------------------------------------------------------------

# Two states u (bid heavy) and d (ask heavy), mirror images.  From u: stay transient in u / d
# with 0.2 / 0.1; mid up to u / d with 0.3 / 0.1; mid down to u / d with 0.1 / 0.2.
Q2 = [[0.2, 0.1], [0.1, 0.2]]
R2 = [[0.4, 0.3], [0.3, 0.4]]
RD2 = [0.1, -0.1]  # 0.4 (+1) + 0.3 (-1)


def test_two_state_chain_solved_by_hand() -> None:
    # (I-Q)^-1 = [[.8, .1], [.1, .8]] / .63  ->  G1 = +-1/9, B = [[5/9, 4/9], [4/9, 5/9]];
    # antisymmetric part of B has eigenvalue 1/9, so G* = (1/9) / (1 - 1/9) = 1/8.
    s = solve_microprice_chain(Q2, R2, RD2)
    assert s.g1 == pytest.approx((1 / 9, -1 / 9), abs=1e-14)
    assert s.b[0] == pytest.approx((5 / 9, 4 / 9), abs=1e-14)
    assert s.stationary == pytest.approx((0.5, 0.5), abs=1e-14)
    assert s.g_star == pytest.approx((0.125, -0.125), abs=1e-14)


# Three states d, m, u with mirror symmetry d <-> u; m is its own mirror.
Q3 = [[0.2, 0.15, 0.1], [0.1, 0.3, 0.1], [0.1, 0.15, 0.2]]
R3 = [[0.25, 0.15, 0.15], [0.15, 0.2, 0.15], [0.15, 0.15, 0.25]]
RD3 = [-0.15, 0.0, 0.15]


def test_three_state_chain_symmetry_series_and_martingale() -> None:
    s = solve_microprice_chain(Q3, R3, RD3)
    g = s.g_star
    assert g[1] == pytest.approx(0.0, abs=1e-14)  # I = 1/2 has no adjustment
    assert g[0] == pytest.approx(-g[2], abs=1e-14)  # antisymmetry
    assert sum(p * x for p, x in zip(s.stationary, g, strict=True)) == pytest.approx(0, abs=1e-14)
    # independent route: truncated series sum_i B^i G1
    b = [list(row) for row in s.b]
    term = list(s.g1)
    total = [0.0] * 3
    for _ in range(400):
        total = [t + x for t, x in zip(total, term, strict=True)]
        term = matvec(b, term)
    assert total == pytest.approx(g, abs=1e-12)
    # one-step martingale: E[dM + G*(x')] = G*(x), i.e. G* = (Q + R) G* + R_delta
    one_step = matvec(
        [[q + r for q, r in zip(qr, rr, strict=True)] for qr, rr in zip(Q3, R3, strict=True)], g
    )
    assert [o + d for o, d in zip(one_step, RD3, strict=True)] == pytest.approx(g, abs=1e-13)
    # micro-price inside a one-tick spread around the mid
    assert all(abs(x) < 0.5 for x in g)


def test_chain_solver_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="sums to"):
        solve_microprice_chain([[0.5]], [[0.4]], [0.0])
    with pytest.raises(ValueError, match="not zero"):
        solve_microprice_chain(Q2, R2, [0.3, 0.1])  # mid drifts up in both states
    centred = solve_microprice_chain(Q2, R2, [0.3, 0.1], center=True)
    assert centred.g_star == pytest.approx((0.125, -0.125), abs=1e-12)  # mean 0.2 removed
    with pytest.raises(ValueError, match="singular"):
        solve_microprice_chain([[1.0]], [[0.0]], [0.0])
    with pytest.raises(ValueError):
        solve_microprice_chain([], [], [])


# ---------------------------------------------------------------------------------------------
# Micro-price estimated from simulated snapshots
# ---------------------------------------------------------------------------------------------

# transitions of the 3-state chain above as (probability, destination, mid change in ticks)
_CHAIN3 = {
    2: [(.1, 0, 0), (.15, 1, 0), (.2, 2, 0), (.05, 0, 1), (.1, 1, 1), (.2, 2, 1),
        (.1, 0, -1), (.05, 1, -1), (.05, 2, -1)],
    0: [(.1, 2, 0), (.15, 1, 0), (.2, 0, 0), (.05, 2, -1), (.1, 1, -1), (.2, 0, -1),
        (.1, 2, 1), (.05, 1, 1), (.05, 0, 1)],
    1: [(.1, 0, 0), (.3, 1, 0), (.1, 2, 0), (.05, 0, 1), (.1, 1, 1), (.1, 2, 1),
        (.05, 2, -1), (.1, 1, -1), (.1, 0, -1)],
}  # fmt: skip
_SIZES = {0: (10.0, 90.0), 1: (50.0, 50.0), 2: (90.0, 10.0)}


def _simulate_chain3(
    steps: int, seed: int
) -> tuple[list[float], list[float], list[float], list[float]]:
    rng = random.Random(seed)
    state, mid = 1, 100.0
    bid, ask, bs, asz = [], [], [], []

    def emit() -> None:
        bid.append(mid - 0.5)
        ask.append(mid + 0.5)
        bs.append(_SIZES[state][0])
        asz.append(_SIZES[state][1])

    emit()
    for _ in range(steps):
        r = rng.random()
        for p, nxt, dm in _CHAIN3[state]:  # noqa: B007
            if r < p:
                break
            r -= p
        state, mid = nxt, mid + dm
        emit()
    return bid, ask, bs, asz


def test_fit_recovers_known_chain() -> None:
    bid, ask, bs, asz = _simulate_chain3(60_000, seed=1)
    model = fit_microprice(bid, ask, bs, asz, tick=1.0, n_imbalance=3, max_spread_ticks=2)
    # exact solution 3/16 (see test_three_state_chain...), sampling error ~0.01 at this length
    assert model.adjustments[(2, 1)] == pytest.approx(0.1875, abs=0.02)
    assert model.adjustments[(0, 1)] == pytest.approx(-model.adjustments[(2, 1)], abs=1e-12)
    assert model.adjustments[(1, 1)] == pytest.approx(0.0, abs=1e-12)  # I = 1/2
    # callable: mid + adjustment, always inside the (one tick) spread
    p = model(99.5, 100.5, 90.0, 10.0)
    assert p == pytest.approx(100.0 + model.adjustments[(2, 1)], abs=1e-12)
    assert 99.5 <= p <= 100.5
    assert model(99.5, 100.5, 10.0, 90.0) - 100.0 == pytest.approx(-(p - 100.0), abs=1e-12)
    assert model(99.5, 100.5, 50.0, 50.0) == pytest.approx(100.0, abs=1e-12)
    # naive weighted mid overshoots: imbalance 0.9 -> 100.4 vs micro-price ~100.19
    assert weighted_mid(99.5, 100.5, 90.0, 10.0) == pytest.approx(100.4, abs=1e-12)


def test_fit_two_state_chain_matches_hand_value() -> None:
    rng = random.Random(7)
    tbl = {
        "u": [(.2, "u", 0), (.1, "d", 0), (.3, "u", 1), (.1, "d", 1), (.1, "u", -1), (.2, "d", -1)],
        "d": [(.2, "d", 0), (.1, "u", 0), (.3, "d", -1), (.1, "u", -1), (.1, "d", 1), (.2, "u", 1)],
    }  # fmt: skip
    sizes = {"u": (90.0, 10.0), "d": (10.0, 90.0)}
    state, mid = "u", 50.0
    rows = [(mid - 0.5, mid + 0.5, *sizes[state])]
    for _ in range(80_000):
        r = rng.random()
        for p, nxt, dm in tbl[state]:  # noqa: B007
            if r < p:
                break
            r -= p
        state, mid = nxt, mid + dm
        rows.append((mid - 0.5, mid + 0.5, *sizes[state]))
    cols = list(zip(*rows, strict=True))
    model = fit_microprice(*cols, tick=1.0, n_imbalance=3, max_spread_ticks=1)  # type: ignore[arg-type]
    assert model.adjustments[(2, 1)] == pytest.approx(0.125, abs=0.01)  # hand value 1/8
    assert (1, 1) not in model.adjustments
    with pytest.raises(ValueError, match="not observed"):
        model(49.5, 50.5, 50.0, 50.0)
    assert model(49.5, 50.5, 50.0, 50.0, unseen="nearest") in (
        50.0 + model.adjustments[(0, 1)],
        50.0 + model.adjustments[(2, 1)],
    )
    with pytest.raises(ValueError, match="unseen"):
        model(49.5, 50.5, 50.0, 50.0, unseen="zero")


def test_fit_is_deterministic_and_validates_input() -> None:
    cols = _simulate_chain3(3000, seed=4)
    a = fit_microprice(*cols, tick=1.0, n_imbalance=3, max_spread_ticks=2)
    b = fit_microprice(*cols, tick=1.0, n_imbalance=3, max_spread_ticks=2)
    assert a.adjustments == b.adjustments
    bid, ask, bs, asz = cols
    with pytest.raises(ValueError):
        fit_microprice(bid, ask, bs, asz[:-1], tick=1.0)
    with pytest.raises(ValueError):
        fit_microprice(bid, ask, bs, asz, tick=0.0)
    with pytest.raises(ValueError):
        fit_microprice(bid[:1], ask[:1], bs[:1], asz[:1], tick=1.0)
    with pytest.raises(ValueError, match="no usable"):
        fit_microprice([1.0, 1.0], [1.0, 2.0], [1.0, 1.0], [1.0, 1.0], tick=1.0)
    with pytest.raises(ValueError, match="no usable"):
        fit_microprice([1.0, 1.0], [2.0, 2.0], [0.0, 1.0], [0.0, 1.0], tick=1.0)


def test_weighted_mid_properties() -> None:
    assert weighted_mid(10.0, 10.5, 1.0, 1.0) == pytest.approx(10.25)
    assert weighted_mid(10.0, 10.5, 3.0, 1.0) == pytest.approx(10.375)  # toward the ask
    assert weighted_mid(10.0, 10.5, 0.0, 5.0) == 10.0
    with pytest.raises(ValueError):
        weighted_mid(10.5, 10.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        weighted_mid(10.0, 10.5, 0.0, 0.0)


# ---------------------------------------------------------------------------------------------
# Cont-de Larrard
# ---------------------------------------------------------------------------------------------


def test_cont_larrard_prop2_oracles() -> None:
    # scipy 1.17.1 scipy.integrate.quad of the paper's Proposition 2 integrand
    assert cont_larrard_prob_up(1, 1) == pytest.approx(0.5, abs=1e-12)
    assert cont_larrard_prob_up(2, 1) == pytest.approx(0.6976527263135505, abs=1e-12)
    assert cont_larrard_prob_up(5, 3) == pytest.approx(0.6547578008618229, abs=1e-12)
    assert cont_larrard_prob_up(3, 7) == pytest.approx(0.258651458088199, abs=1e-12)
    assert cont_larrard_prob_up(20, 15) == pytest.approx(0.5902890878079975, abs=1e-11)
    assert cont_larrard_prob_up(0, 4) == 0.0 and cont_larrard_prob_up(4, 0) == 1.0


def test_cont_larrard_harmonic_and_complementary() -> None:
    for n, p in [(2, 3), (4, 1), (6, 6)]:
        assert cont_larrard_prob_up(n, p) + cont_larrard_prob_up(p, n) == pytest.approx(
            1.0, abs=1e-12
        )
        phi = cont_larrard_prob_up
        neighbours = phi(n + 1, p) + phi(n - 1, p) + phi(n, p + 1) + phi(n, p - 1)
        assert 4 * phi(n, p) == pytest.approx(neighbours, abs=1e-11)  # discrete Laplace eq. (8)
    assert cont_larrard_prob_up(5, 2) > cont_larrard_prob_up(4, 2) > cont_larrard_prob_up(3, 2)


def test_cont_larrard_diffusion_limit() -> None:
    assert cont_larrard_prob_up_diffusion(1.0, 1.0) == pytest.approx(0.5)
    assert cont_larrard_prob_up_diffusion(0.0, 3.0) == 0.0
    assert cont_larrard_prob_up_diffusion(3.0, 0.0) == 1.0
    exact = cont_larrard_prob_up(60, 40)
    assert cont_larrard_prob_up_diffusion(60, 40) == pytest.approx(exact, abs=2e-3)
    assert cont_larrard_prob_up_diffusion(60, 40) == pytest.approx(2 / math.pi * math.atan(1.5))


def test_grid_solvers_match_reference_and_closed_form() -> None:
    sym = CLLParams.symmetric(2.0, 3.0)
    # scipy 1.17.1 sparse solve of the same truncated (cap = 30) linear systems
    assert prob_up_numeric(4, 3, sym, cap=30) == pytest.approx(0.6098008890295451, abs=1e-9)
    assert expected_time_numeric(4, 3, sym, cap=30) == pytest.approx(1.6498879157261506, abs=1e-8)
    skew = CLLParams(2.0, 3.0, 3.5, 3.0)
    assert expected_time_numeric(4, 3, skew, cap=30) == pytest.approx(2.6668032582287746, abs=1e-8)
    assert prob_up_numeric(4, 3, CLLParams(2.0, 3.0, 1.5, 2.5), cap=30) == pytest.approx(
        0.5902386083744334, abs=1e-9
    )
    # balanced flow: grid solution reproduces the closed form (truncation error ~1e-5)
    bal = CLLParams.symmetric(3.0, 3.0)
    assert prob_up_numeric(5, 3, bal) == pytest.approx(cont_larrard_prob_up(5, 3), abs=1e-4)
    # one huge queue: the time is that of the small queue emptying, n / (nu - lam)
    huge = expected_time_numeric(3, 40, CLLParams.symmetric(1.0, 2.0), cap=60)
    assert huge == pytest.approx(3.0, rel=0.02)


def test_monte_carlo_agrees_with_exact_next_move() -> None:
    sym = CLLParams.symmetric(2.0, 3.0)
    est = simulate_next_price_move(4, 3, sym, n_paths=6000, seed=1)
    assert est.censored == 0
    assert abs(est.prob_up - prob_up_numeric(4, 3, sym)) < 4 * est.prob_up_se
    assert abs(est.mean_time - expected_time_numeric(4, 3, sym)) < 4 * est.mean_time_se
    # balanced flow: Proposition 2 (rates drop out); duration has infinite mean so only P(up)
    bal = simulate_next_price_move(5, 3, CLLParams.symmetric(3.0, 3.0), n_paths=6000, seed=1,
                                   max_events=5000)  # fmt: skip
    assert bal.censored < 0.01 * bal.n_paths
    assert abs(bal.prob_up - cont_larrard_prob_up(5, 3)) < 4 * bal.prob_up_se
    again = simulate_next_price_move(4, 3, sym, n_paths=6000, seed=1)
    assert again == est  # seeded


def test_queue_input_validation() -> None:
    with pytest.raises(ValueError):
        CLLParams(0.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        cont_larrard_prob_up(0, 0)
    with pytest.raises(ValueError):
        cont_larrard_prob_up(-1, 2)
    with pytest.raises(ValueError, match="infinite"):
        expected_time_numeric(3, 3, CLLParams.symmetric(2.0, 2.0))
    with pytest.raises(ValueError):
        prob_up_numeric(0, 3, CLLParams.symmetric(1.0, 2.0))
    with pytest.raises(ValueError):
        simulate_next_price_move(0, 3, CLLParams.symmetric(1.0, 2.0))
    with pytest.raises(ValueError):
        make_queue_reactive(limit_scale=0.0)
    with pytest.raises(ValueError):
        QueueReactiveModel(2, lambda lv, q: 1.0, lambda lv, q: 0.0, lambda q: 1.0, refill_mean=0.5)


# ---------------------------------------------------------------------------------------------
# Queue-reactive model and fill probabilities
# ---------------------------------------------------------------------------------------------


def test_queue_reactive_limit_only_conserves_orders() -> None:
    model = QueueReactiveModel(3, lambda lv, q: 1.0, lambda lv, q: 0.0, lambda q: 0.0)
    path = simulate_queue_reactive(model, 500, seed=2, initial_bid=(2, 3, 4), initial_ask=(1, 1, 1))
    assert sum(path.final_bid) + sum(path.final_ask) == 9 + 3 + 500
    assert path.move_dirs == () and path.mid_ticks == 0


def test_queue_reactive_is_seeded_and_moves_are_consistent() -> None:
    model = make_queue_reactive(limit_base=1.0, cancel_per_order=0.5, market_rate=1.5)
    a = simulate_queue_reactive(model, 4000, seed=11)
    assert a == simulate_queue_reactive(model, 4000, seed=11)
    assert a != simulate_queue_reactive(model, 4000, seed=12)
    assert len(a.move_dirs) > 20 and set(a.move_dirs) <= {-1, 1}
    assert list(a.move_times) == sorted(a.move_times) and a.move_times[-1] <= a.duration
    assert a.mid_ticks == sum(a.move_dirs)
    assert all(q >= 1 for q in (a.final_bid[0], a.final_ask[0]))
    # symmetric model: neither side's queue is systematically larger
    assert abs(a.mean_bid[0] - a.mean_ask[0]) < 0.35 * a.mean_bid[0]


def test_queue_reactive_deep_queue_is_poisson_stationary() -> None:
    # arrivals 40, each order cancels at rate 1, no market orders: level 2 is an M/M/inf queue,
    # stationary Poisson(40); sd of the time average ~ sqrt(2 * 40 / T), T ~ n_events / 160.
    model = QueueReactiveModel(2, lambda lv, q: 40.0, lambda lv, q: 1.0 * q, lambda q: 0.0)
    path = simulate_queue_reactive(
        model, 40_000, seed=5, initial_bid=(40, 40), initial_ask=(40, 40)
    )
    se = math.sqrt(2 * 40.0 / path.duration)
    assert not path.move_dirs
    for level_mean in (path.mean_bid[1], path.mean_ask[1], path.mean_bid[0], path.mean_ask[0]):
        assert abs(level_mean - 40.0) < 4 * se


def test_fill_probability_exact_matches_poisson_tail() -> None:
    for ahead, m, h in [(0, 1.5, 0.7), (3, 1.0, 2.0), (7, 2.5, 4.0)]:
        tail = 1.0 - sum(
            math.exp(-m * h) * (m * h) ** j / math.factorial(j) for j in range(ahead + 1)
        )
        assert fill_probability_markov(ahead, m, 0.0, h) == pytest.approx(tail, abs=1e-12)
    # scipy 1.17.1 scipy.linalg.expm of the same generator
    assert fill_probability_markov(3, 1.0, 0.5, 2.0) == pytest.approx(
        0.39460573965648094, abs=1e-12
    )
    assert fill_probability_markov(6, 2.0, 0.3, 1.0) == pytest.approx(
        0.024969450976075225, abs=1e-12
    )
    # cancellations of orders ahead help; a longer horizon helps; a longer queue hurts
    assert fill_probability_markov(3, 1.0, 0.5, 2.0) > fill_probability_markov(3, 1.0, 0.0, 2.0)
    assert fill_probability_markov(3, 1.0, 0.5, 4.0) > fill_probability_markov(3, 1.0, 0.5, 2.0)
    assert fill_probability_markov(5, 1.0, 0.5, 2.0) < fill_probability_markov(3, 1.0, 0.5, 2.0)
    assert fill_probability_markov(3, 1.0, 0.5, 0.0) == 0.0


def test_fill_probability_monte_carlo_matches_exact() -> None:
    # constant market rate, per-order cancel rate; the arrival rate must not matter
    for limit_base in (0.0, 3.0):
        model = make_queue_reactive(limit_base=limit_base, limit_scale=1e9, cancel_per_order=0.5,
                                    market_rate=1.0)  # fmt: skip
        est = queue_fill_probability(model, 3, horizon=2.0, behind=2, n_paths=4000, seed=3)
        assert abs(est.prob - fill_probability_markov(3, 1.0, 0.5, 2.0)) < 4 * est.se
    assert est == queue_fill_probability(model, 3, horizon=2.0, behind=2, n_paths=4000, seed=3)
    with pytest.raises(ValueError):
        queue_fill_probability(model, -1, horizon=1.0)
    with pytest.raises(ValueError):
        fill_probability_markov(2, 0.0, 0.1, 1.0)


def test_symmetrisation_buckets_are_exact_on_edges() -> None:
    # integer lot sizes put the imbalance exactly on bucket edges (3:7 -> 0.3 with n = 10);
    # the mirror of every state must be n - 1 - bucket, so adjustments stay monotone/antisymmetric.
    sizes = [(1, 4), (2, 3), (1, 1), (3, 2), (4, 1), (1, 9), (9, 1), (3, 7), (7, 3)]
    rng = random.Random(3)
    bid, ask, bs, asz = [], [], [], []
    mid = 100.0
    state = (1, 1)
    for _ in range(40_000):
        bid.append(mid - 0.5)
        ask.append(mid + 0.5)
        bs.append(float(state[0]))
        asz.append(float(state[1]))
        up_prob = state[0] / (state[0] + state[1])
        mid += 1.0 if rng.random() < up_prob else -1.0
        state = rng.choice(sizes)
    m = fit_microprice(bid, ask, bs, asz, tick=1.0, n_imbalance=10, max_spread_ticks=1)
    adj = {i: m.adjustments[(i, 1)] for (i, _s) in m.adjustments}
    keys = sorted(adj)
    assert all(adj[a] <= adj[b] + 1e-12 for a, b in zip(keys, keys[1:], strict=False))
    for i in keys:
        assert adj[9 - i] == pytest.approx(-adj[i], abs=1e-12)
    for bsz, asz_ in sizes:
        if bsz == asz_:
            continue  # I = 1/2 is itself an edge for even n: no self-mirror bucket
        assert m.state(99.5, 100.5, bsz, asz_)[0] == 9 - m.state(99.5, 100.5, asz_, bsz)[0]


def test_fit_segments_and_invalid_rows_are_skipped() -> None:
    bid, ask, bs, asz = _simulate_chain3(3000, seed=4)
    ref = fit_microprice(bid, ask, bs, asz, tick=1.0, n_imbalance=3, max_spread_ticks=2)
    assert ref.n_skipped == 0 and ref.n_transitions == 3000
    # a corrupt row (locked book, zero sizes) no longer raises
    bid2, ask2, bs2, asz2 = list(bid), list(ask), list(bs), list(asz)
    ask2[100] = bid2[100]
    bs2[200] = asz2[200] = 0.0
    bad = fit_microprice(bid2, ask2, bs2, asz2, tick=1.0, n_imbalance=3, max_spread_ticks=2)
    assert bad.n_skipped == 4 and bad.n_transitions == 2996
    # segments: no transition crosses a label change
    seg = [0] * 1500 + [1] * 1501
    seg_fit = fit_microprice(bid, ask, bs, asz, tick=1.0, n_imbalance=3, max_spread_ticks=2,
                             segments=seg)  # fmt: skip
    assert seg_fit.n_skipped == 1 and seg_fit.n_transitions == 2999
    with pytest.raises(ValueError, match="segments"):
        fit_microprice(bid, ask, bs, asz, tick=1.0, segments=[0])
