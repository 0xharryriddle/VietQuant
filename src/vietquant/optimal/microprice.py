"""Micro-price: the martingale-consistent fair price from level-1 quotes (Stoikov 2018).

Reference: S. Stoikov, "The micro-price: a high-frequency estimator of future prices",
*Quantitative Finance* 18(12), 1959-1966 (2018), DOI 10.1080/14697688.2018.1489139
(SSRN 2970694).

Let ``M`` be the mid and ``x = (I, S)`` the state of the level-1 book: the imbalance
``I = Q_b / (Q_b + Q_a)`` cut into ``n`` buckets and the spread ``S`` in ticks.  Observing the
book at successive events, the chain splits into

* ``Q``: transitions after which the mid is unchanged (transient part),
* ``R``: transitions after which the mid has moved, ``R_delta[x]`` the expected mid change.

With ``G1 = (I - Q)^{-1} R_delta`` (expected mid move at the next mid change) and
``B = (I - Q)^{-1} R`` (state at the next mid change), the expected mid at the end of all moves
is ``G* = sum_{i>=0} B^i G1``, and the micro-price is ``M + G*(x)``.  ``B`` is stochastic, so
the series converges only when the stationary mean of ``G1`` is zero; the paper obtains this
by symmetrising the data (``G*(1 - I, S) = -G*(I, S)``).  :func:`solve_microprice_chain`
computes ``G*`` without iterating, from ``(I - B + 1 pi^T) G* = G1`` with ``pi`` the stationary
law of ``B`` (the fundamental-matrix solution of the series, ``pi . G* = 0``).

:func:`fit_microprice` estimates the chain from snapshots and returns a
:class:`MicroPriceModel` (callable).  Fitting looks at the whole sample (it is an in-sample
estimator): fit on past data and apply to later data to avoid look-ahead.  Prices, ``tick`` and
the returned adjustments share one price unit.  :func:`weighted_mid` is the naive
``I P_a + (1 - I) P_b`` estimator the micro-price improves on.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from vietquant.numerics import LinAlgError, inv, matmul, solve

__all__ = [
    "MicroPriceModel",
    "MicroPriceSolution",
    "fit_microprice",
    "solve_microprice_chain",
    "weighted_mid",
]


def weighted_mid(bid: float, ask: float, bid_size: float, ask_size: float) -> float:
    """Size-weighted mid ``I ask + (1 - I) bid`` with ``I = bid_size / (bid_size + ask_size)``.

    A large bid queue pushes the estimate toward the ask.  Always lies in ``[bid, ask]``.
    """
    if not all(math.isfinite(v) for v in (bid, ask, bid_size, ask_size)):
        raise ValueError("quotes and sizes must be finite")
    if bid > ask:
        raise ValueError("bid must not exceed ask")
    if bid_size < 0.0 or ask_size < 0.0 or bid_size + ask_size <= 0.0:
        raise ValueError("sizes must be nonnegative with a positive sum")
    imbalance = bid_size / (bid_size + ask_size)
    return imbalance * ask + (1.0 - imbalance) * bid


@dataclass(frozen=True, slots=True)
class MicroPriceSolution:
    """Solution of a micro-price chain: ``g1``, ``b``, stationary ``pi`` and ``g_star``."""

    g1: tuple[float, ...]
    b: tuple[tuple[float, ...], ...]
    stationary: tuple[float, ...]
    g_star: tuple[float, ...]


def solve_microprice_chain(
    q: Sequence[Sequence[float]],
    r: Sequence[Sequence[float]],
    r_delta: Sequence[float],
    *,
    center: bool = False,
    tol: float = 1e-8,
) -> MicroPriceSolution:
    """Solve ``G* = sum_i B^i G1`` for transient ``Q``, absorbing ``R`` and mean move ``R_delta``.

    Rows of ``Q + R`` must sum to one.  Unless ``center`` is true the stationary mean of ``G1``
    must vanish (within ``tol`` of its scale), otherwise the series diverges and ``ValueError``
    is raised; ``center=True`` subtracts that mean first.
    """
    n = len(q)
    if n == 0 or len(r) != n or len(r_delta) != n:
        raise ValueError("q, r and r_delta must have the same non-zero size")
    for i in range(n):
        if len(q[i]) != n or len(r[i]) != n:
            raise ValueError("q and r must be square")
        row = sum(q[i]) + sum(r[i])
        if abs(row - 1.0) > 1e-9:
            raise ValueError(f"row {i} of q + r sums to {row!r}, expected 1")
        if min(min(q[i]), min(r[i])) < 0.0:
            raise ValueError("q and r must be nonnegative")
    imq = [[(1.0 if i == j else 0.0) - q[i][j] for j in range(n)] for i in range(n)]
    try:
        imq_inv = inv(imq)
    except LinAlgError as exc:
        raise ValueError("I - Q is singular: some state never changes the mid") from exc
    g1 = [sum(imq_inv[i][j] * r_delta[j] for j in range(n)) for i in range(n)]
    b = matmul(imq_inv, r)
    # stationary law of B: pi (I - B) = 0, sum pi = 1 (replace one equation by normalisation)
    a = [[(1.0 if i == j else 0.0) - b[j][i] for j in range(n)] for i in range(n)]
    a[-1] = [1.0] * n
    rhs = [0.0] * (n - 1) + [1.0]
    pi = solve(a, rhs)
    mean_g1 = sum(p * g for p, g in zip(pi, g1, strict=True))
    scale = max(max(abs(g) for g in g1), 1e-300)
    if center:
        g1 = [g - mean_g1 for g in g1]
    elif abs(mean_g1) > tol * scale:
        raise ValueError(
            "stationary mean of G1 is not zero (mid has drift under the chain); "
            "symmetrise the data or pass center=True"
        )
    fund = [[(1.0 if i == j else 0.0) - b[i][j] + pi[j] for j in range(n)] for i in range(n)]
    g_star = solve(fund, g1)
    return MicroPriceSolution(tuple(g1), tuple(tuple(row) for row in b), tuple(pi), tuple(g_star))


@dataclass(frozen=True, slots=True, eq=False)
class MicroPriceModel:
    """Fitted micro-price: ``adjustments[(imbalance_bucket, spread_ticks)]`` in price units.

    Call the model with ``(bid, ask, bid_size, ask_size)`` to get ``mid + adjustment``.  A state
    never seen in the fit raises ``ValueError`` unless ``unseen="nearest"``, which uses the
    nearest observed imbalance bucket at the same spread.
    """

    tick: float
    n_imbalance: int
    max_spread_ticks: int
    adjustments: dict[tuple[int, int], float]
    n_transitions: int
    n_skipped: int = 0

    def state(self, bid: float, ask: float, bid_size: float, ask_size: float) -> tuple[int, int]:
        """``(imbalance_bucket, spread_ticks)`` of a level-1 snapshot."""
        return _state(bid, ask, bid_size, ask_size, self.tick, self.n_imbalance)

    def adjustment(
        self,
        bid: float,
        ask: float,
        bid_size: float,
        ask_size: float,
        *,
        unseen: str = "raise",
    ) -> float:
        """Micro-price minus mid for the snapshot, in price units."""
        i, s = self.state(bid, ask, bid_size, ask_size)
        if (i, s) in self.adjustments:
            return self.adjustments[(i, s)]
        if unseen == "nearest":
            same = [j for (j, sp) in self.adjustments if sp == s]
            if same:
                return self.adjustments[(min(same, key=lambda j: abs(j - i)), s)]
        elif unseen != "raise":
            raise ValueError("unseen must be 'raise' or 'nearest'")
        raise ValueError(f"state (imbalance bucket {i}, spread {s} ticks) was not observed")

    def __call__(
        self,
        bid: float,
        ask: float,
        bid_size: float,
        ask_size: float,
        *,
        unseen: str = "raise",
    ) -> float:
        return 0.5 * (bid + ask) + self.adjustment(bid, ask, bid_size, ask_size, unseen=unseen)


def _state(
    bid: float, ask: float, bid_size: float, ask_size: float, tick: float, n_imb: int
) -> tuple[int, int]:
    if not all(math.isfinite(v) for v in (bid, ask, bid_size, ask_size)):
        raise ValueError("quotes and sizes must be finite")
    if ask <= bid:
        raise ValueError("ask must exceed bid")
    if bid_size < 0.0 or ask_size < 0.0 or bid_size + ask_size <= 0.0:
        raise ValueError("sizes must be nonnegative with a positive sum")
    total = bid_size + ask_size
    # Exactly mirror-symmetric buckets: bucket(1 - I) = n - 1 - bucket(I), also on bucket edges.
    # The smaller side defines the bucket (edges go to the upper bucket); the other side mirrors.
    if bid_size <= ask_size:
        bucket = min(n_imb - 1, int(bid_size * n_imb / total))
    else:
        bucket = n_imb - 1 - min(n_imb - 1, int(ask_size * n_imb / total))
    spread = max(1, round((ask - bid) / tick))
    return bucket, spread


def fit_microprice(
    bid: Sequence[float],
    ask: Sequence[float],
    bid_size: Sequence[float],
    ask_size: Sequence[float],
    *,
    tick: float,
    n_imbalance: int = 11,
    max_spread_ticks: int = 3,
    symmetrize: bool = True,
    segments: Sequence[object] | None = None,
) -> MicroPriceModel:
    """Estimate the Stoikov (2018) micro-price from level-1 snapshots at book events.

    ``bid``, ``ask`` (price units) and ``bid_size``, ``ask_size`` are aligned sequences, one row
    per level-1 change.  ``tick`` is the price increment; the imbalance is cut into
    ``n_imbalance`` equal buckets (odd gives a centre bucket with exactly zero adjustment when
    ``symmetrize``) and spreads of ``1 .. max_spread_ticks`` ticks are kept; consecutive rows
    with either state outside are skipped.  With ``symmetrize`` every transition also counts as
    its mirror image (bucket ``i -> n-1-i``, mid change negated).  States left without outgoing
    transitions after dropping unseen successors are removed.  The fit uses the whole sample.

    ``segments`` (optional, one label per row, e.g. the trading date or session id) stops any
    transition from crossing a change of label, so overnight and lunch gaps are not counted.
    Invalid rows (non-finite values, zero total size, locked or crossed book as in ATO/ATC) and
    transitions touching a spread above ``max_spread_ticks`` are skipped, not raised;
    ``n_skipped`` is the number of consecutive-row pairs not used.  ``n_transitions`` is the
    number of observed transitions used (mirror images are not counted).  A single ``tick`` is
    assumed: for stocks whose tick changes with the price level, fit within a price band.
    """
    if tick <= 0.0 or not math.isfinite(tick):
        raise ValueError("tick must be a positive finite number")
    if n_imbalance < 2 or max_spread_ticks < 1:
        raise ValueError("n_imbalance must be >= 2 and max_spread_ticks >= 1")
    rows = len(bid)
    if rows < 2 or not (len(ask) == len(bid_size) == len(ask_size) == rows):
        raise ValueError("inputs must be aligned sequences with at least two rows")
    if segments is not None and len(segments) != rows:
        raise ValueError("segments must have one label per row")
    states: list[tuple[int, int] | None] = []
    for t in range(rows):
        try:
            states.append(_state(bid[t], ask[t], bid_size[t], ask_size[t], tick, n_imbalance))
        except ValueError:
            states.append(None)
    eps = 1e-6 * tick
    # counts[x][y] -> (n_unchanged, n_moved, sum of mid change)
    counts: dict[tuple[int, int], dict[tuple[int, int], list[float]]] = {}

    def add(x: tuple[int, int], y: tuple[int, int], dm: float) -> None:
        cell = counts.setdefault(x, {}).setdefault(y, [0.0, 0.0, 0.0])
        if abs(dm) <= eps:
            cell[0] += 1.0
        else:
            cell[1] += 1.0
            cell[2] += dm

    n_used = 0
    n_skipped = 0
    for t in range(rows - 1):
        x, y = states[t], states[t + 1]
        if (
            x is None
            or y is None
            or x[1] > max_spread_ticks
            or y[1] > max_spread_ticks
            or (segments is not None and segments[t] != segments[t + 1])
        ):
            n_skipped += 1
            continue
        n_used += 1
        dm = 0.5 * (bid[t + 1] + ask[t + 1]) - 0.5 * (bid[t] + ask[t])
        add(x, y, dm)
        if symmetrize:
            add((n_imbalance - 1 - x[0], x[1]), (n_imbalance - 1 - y[0], y[1]), -dm)
    # drop successors that are never observed as a source, until stable
    while True:
        sources = set(counts)
        pruned = {x: {y: c for y, c in row.items() if y in sources} for x, row in counts.items()}
        pruned = {x: row for x, row in pruned.items() if row}
        if pruned == counts:
            break
        counts = pruned
    if not counts:
        raise ValueError("no usable transitions")
    order = sorted(counts)
    index = {x: i for i, x in enumerate(order)}
    m = len(order)
    qm = [[0.0] * m for _ in range(m)]
    rm = [[0.0] * m for _ in range(m)]
    rd = [0.0] * m
    for x, row in counts.items():
        total = sum(c[0] + c[1] for c in row.values())
        for y, c in row.items():
            qm[index[x]][index[y]] = c[0] / total
            rm[index[x]][index[y]] = c[1] / total
            rd[index[x]] += c[2] / total
    sol = solve_microprice_chain(qm, rm, rd, center=not symmetrize)
    adjustments = {x: sol.g_star[index[x]] for x in order}
    return MicroPriceModel(tick, n_imbalance, max_spread_ticks, adjustments, n_used, n_skipped)
