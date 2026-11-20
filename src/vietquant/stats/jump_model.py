"""Statistical jump models: discrete and continuous, fitted by coordinate descent (stdlib only).

A jump model clusters feature vectors ``x_t`` into ``K`` states and penalises every change of
state, so regimes persist without a parametric transition model.

* **Discrete** (Nystrup, Lindström and Madsen 2020; Nystrup, Kolm and Lindström 2021)::

      min_{Θ, s}  Σ_t ½‖x_t − θ_{s_t}‖² + λ Σ_t 1{s_t ≠ s_{t−1}}

* **Continuous** (Aydınhan, Kolm, Mulvey and Shu, "Identifying patterns in financial markets:
  extending the statistical jump model for regime identification", *Annals of Operations
  Research*, 2024): the state ``s_t`` is a probability vector, the loss is
  ``Σ_k s_{t,k} ½‖x_t − θ_k‖²`` and the penalty ``λ/4 ‖s_t − s_{t−1}‖₁²``.  As in the authors'
  reference implementation the simplex is discretised on the grid ``{m/grid}`` and the
  optional *mode loss* adds ``log Σ_j exp(−Λ_ij)`` (minus its value for the first grid
  point) to every row ``i`` of the penalty matrix ``Λ``.

Fitting alternates an exact dynamic-programming state assignment (the E step) with a centroid
update (weighted means), from ``n_init`` k-means++ starts, and keeps the lowest objective.  An
emptied state keeps its previous centroid.

Look-ahead
----------
``predict(..., online=True)`` returns, at each ``t``, the last state of the optimal path of
``x_0..x_t``: the argmin of the forward value, which uses observations ``<= t`` only.
``online=False`` returns the back-tracked optimal path of the whole input, so every label uses
future observations; it is for description, not decisions.  The centroids come from whatever
``fit`` saw: fit on a training window for any out-of-sample claim.

Cost: one E step is ``O(T C²)`` for ``C`` candidate states (``K`` discrete, ``C(grid + K − 1,
K − 1)`` continuous), all in pure Python.  Two states with ``grid = 10`` is cheap; three states
with a fine grid over thousands of rows is slow.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from vietquant.stats._validate import int_at_least

Rows = list[list[float]]


def _as_rows(X: Sequence[Sequence[float]], n_features: int | None = None) -> Rows:
    rows: Rows = []
    for row in X:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise ValueError("X must be a sequence of feature rows")
        values = []
        for v in row:
            if v is None or isinstance(v, bool) or not math.isfinite(v):
                raise ValueError("X must contain only finite numbers")
            values.append(float(v))
        rows.append(values)
    if not rows:
        raise ValueError("X must not be empty")
    width = len(rows[0]) if n_features is None else n_features
    if width < 1 or any(len(r) != width for r in rows):
        raise ValueError(f"every row of X must have {width} feature(s)")
    return rows


def _compositions(total: int, parts: int) -> list[tuple[int, ...]]:
    """All ``parts``-tuples of non-negative integers summing to ``total`` (lexicographic)."""
    if parts == 1:
        return [(total,)]
    out: list[tuple[int, ...]] = []
    for first in range(total + 1):
        out.extend((first, *rest) for rest in _compositions(total - first, parts - 1))
    return out


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum((x - y) * (x - y) for x, y in zip(a, b, strict=True))


class JumpModel:
    """Discrete or continuous statistical jump model (see the module docstring).

    ``jump_penalty`` is ``λ`` in units of the half squared distance, so it scales with the
    number and the scale of the features (standardise them first).  ``grid`` is the number of
    simplex steps of the continuous model (ignored by the discrete one); ``mode_loss`` applies
    the continuous model's mode loss.  After :meth:`fit`: ``centers`` (``K`` rows),
    ``objective`` (best value), ``labels`` and ``proba`` (the in-sample optimal path, a
    look-ahead description) and ``n_iter`` of the winning start.
    """

    def __init__(
        self,
        n_states: int = 2,
        jump_penalty: float = 50.0,
        *,
        continuous: bool = False,
        grid: int = 10,
        mode_loss: bool = True,
        n_init: int = 10,
        max_iter: int = 100,
        tol: float = 1e-8,
        seed: int = 0,
    ) -> None:
        self.n_states = int_at_least(n_states, "n_states", 2)
        if (
            isinstance(jump_penalty, bool)
            or not isinstance(jump_penalty, int | float)
            or not math.isfinite(jump_penalty)
            or jump_penalty < 0
        ):
            raise ValueError("jump_penalty must be a finite number >= 0")
        self.jump_penalty = float(jump_penalty)
        if not isinstance(continuous, bool):
            raise ValueError("continuous must be a bool")
        self.continuous = continuous
        self.grid = int_at_least(grid, "grid", 1)
        if not isinstance(mode_loss, bool):
            raise ValueError("mode_loss must be a bool")
        self.mode_loss = mode_loss
        self.n_init = int_at_least(n_init, "n_init", 1)
        self.max_iter = int_at_least(max_iter, "max_iter", 1)
        if isinstance(tol, bool) or not isinstance(tol, int | float) or not tol >= 0:
            raise ValueError("tol must be a number >= 0")
        self.tol = float(tol)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        self.seed = seed
        self.candidates, self.penalty = self._state_space()
        self.centers: Rows | None = None
        self.objective: float | None = None
        self.labels: list[int] | None = None
        self.proba: Rows | None = None
        self.n_iter = 0

    # ---- state space ------------------------------------------------------------------
    def _state_space(self) -> tuple[Rows, Rows]:
        k = self.n_states
        if not self.continuous:
            cands = [[1.0 if j == i else 0.0 for j in range(k)] for i in range(k)]
            pen = [[0.0 if i == j else self.jump_penalty for j in range(k)] for i in range(k)]
            return cands, pen
        cands = [[c / self.grid for c in comp] for comp in _compositions(self.grid, k)]
        pen = [[self.jump_penalty * (_l1(a, b) / 2.0) ** 2 for b in cands] for a in cands]
        if self.mode_loss:
            lse = [_logsumexp([-v for v in row]) for row in pen]
            for row, value in zip(pen, lse, strict=True):
                offset = value - lse[0]
                for j in range(len(row)):
                    row[j] += offset
        return cands, pen

    # ---- E step -----------------------------------------------------------------------
    def _loss(self, rows: Rows, centers: Rows) -> Rows:
        per_state = [[0.5 * _sq_dist(x, c) for c in centers] for x in rows]
        if not self.continuous:
            return per_state
        return [
            [math.fsum(p * v for p, v in zip(cand, loss, strict=True)) for cand in self.candidates]
            for loss in per_state
        ]

    def _forward(self, loss: Rows) -> Rows:
        pen = self.penalty
        n = len(pen)
        values = [list(loss[0])]
        for row in loss[1:]:
            prev = values[-1]
            values.append([row[j] + min(prev[i] + pen[i][j] for i in range(n)) for j in range(n)])
        return values

    def _backtrack(self, values: Rows) -> tuple[list[int], float]:
        pen = self.penalty
        n = len(pen)
        last = min(range(n), key=values[-1].__getitem__)
        path = [last]
        for t in range(len(values) - 2, -1, -1):
            nxt = path[-1]
            path.append(min(range(n), key=lambda i, t=t, nxt=nxt: values[t][i] + pen[i][nxt]))
        path.reverse()
        return path, values[-1][last]

    def _e_step(self, rows: Rows, centers: Rows) -> tuple[list[int], float]:
        return self._backtrack(self._forward(self._loss(rows, centers)))

    def _m_step(self, rows: Rows, path: Sequence[int], previous: Rows) -> Rows:
        width = len(rows[0])
        out: Rows = []
        for k in range(self.n_states):
            weights = [self.candidates[c][k] for c in path]
            total = math.fsum(weights)
            if total <= 0.0:
                out.append(list(previous[k]))
                continue
            out.append(
                [
                    math.fsum(w * x[f] for w, x in zip(weights, rows, strict=True)) / total
                    for f in range(width)
                ]
            )
        return out

    def _kmeans_pp(self, rows: Rows, rng: random.Random) -> Rows:
        centers = [list(rows[rng.randrange(len(rows))])]
        while len(centers) < self.n_states:
            d2 = [min(_sq_dist(x, c) for c in centers) for x in rows]
            total = math.fsum(d2)
            if total <= 0.0:
                centers.append(list(rows[rng.randrange(len(rows))]))
                continue
            u, acc = rng.random() * total, 0.0
            pick = len(rows) - 1
            for i, d in enumerate(d2):
                acc += d
                if acc >= u:
                    pick = i
                    break
            centers.append(list(rows[pick]))
        return centers

    # ---- public API ---------------------------------------------------------------------
    def fit(self, X: Sequence[Sequence[float]]) -> JumpModel:
        """Fit the centroids on ``X`` (rows in time order); returns ``self``."""
        rows = _as_rows(X)
        if len(rows) < self.n_states:
            raise ValueError(f"need at least {self.n_states} rows to fit {self.n_states} states")
        rng = random.Random(self.seed)
        best: tuple[float, Rows, list[int], int] | None = None
        for _ in range(self.n_init):
            centers = self._kmeans_pp(rows, rng)
            path, value = self._e_step(rows, centers)
            iterations = 0
            while iterations < self.max_iter:
                iterations += 1
                centers = self._m_step(rows, path, centers)
                new_path, new_value = self._e_step(rows, centers)
                improved = value - new_value
                same = new_path == path
                path, value = new_path, new_value
                if same or improved <= self.tol:
                    break
            if best is None or value < best[0] - 1e-12:
                best = (value, centers, path, iterations)
        assert best is not None
        self.objective, self.centers, path, self.n_iter = best
        self.proba = [list(self.candidates[c]) for c in path]
        self.labels = [self._argmax(p) for p in self.proba]
        return self

    @staticmethod
    def _argmax(p: Sequence[float]) -> int:
        return max(range(len(p)), key=p.__getitem__)

    def _check_fitted(self) -> Rows:
        if self.centers is None:
            raise ValueError("call fit() first")
        return self.centers

    def predict_proba(self, X: Sequence[Sequence[float]], *, online: bool = True) -> Rows:
        """State probabilities per row (one-hot for the discrete model); see *Look-ahead*."""
        centers = self._check_fitted()
        rows = _as_rows(X, len(centers[0]))
        values = self._forward(self._loss(rows, centers))
        if online:
            picks = [min(range(len(v)), key=v.__getitem__) for v in values]
        else:
            picks, _ = self._backtrack(values)
        return [list(self.candidates[c]) for c in picks]

    def predict(self, X: Sequence[Sequence[float]], *, online: bool = True) -> list[int]:
        """Most likely state per row (``argmax`` of :meth:`predict_proba`)."""
        return [self._argmax(p) for p in self.predict_proba(X, online=online)]

    def reorder(self, order: Sequence[int]) -> None:
        """Relabel states so that new state ``i`` is old state ``order[i]``.

        The candidate set and the penalty depend on distances between probability vectors
        only, so they are unchanged by a permutation of the labels.
        """
        centers = self._check_fitted()
        if sorted(order) != list(range(self.n_states)):
            raise ValueError(f"order must be a permutation of 0..{self.n_states - 1}")
        self.centers = [centers[k] for k in order]
        if self.proba is not None:
            self.proba = [[p[k] for k in order] for p in self.proba]
            self.labels = [self._argmax(p) for p in self.proba]

    def transition_matrix(self) -> Rows:
        """Empirical transition frequencies of the in-sample labels (rows sum to 1 or 0)."""
        if self.labels is None:
            raise ValueError("call fit() first")
        k = self.n_states
        counts = [[0.0] * k for _ in range(k)]
        for a, b in zip(self.labels, self.labels[1:], strict=False):
            counts[a][b] += 1.0
        return [[c / s if (s := math.fsum(row)) > 0 else 0.0 for c in row] for row in counts]


def _l1(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(abs(x - y) for x, y in zip(a, b, strict=True))


def _logsumexp(values: Sequence[float]) -> float:
    top = max(values)
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


__all__ = ["JumpModel"]
