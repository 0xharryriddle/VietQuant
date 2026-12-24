"""Gaussian hidden Markov model with diagonal covariances (standard library only).

Baum-Welch (EM) with scaled forward-backward recursions, several restarts, and Viterbi
decoding (Hamilton, 1989, for the regime-switching idea).

Look-ahead warning
------------------
* :meth:`GaussianHMM.filter` returns ``P(state_t | x_0..x_t)`` — **causal**, usable for
  trading decisions *given parameters fit on past data*.
* :meth:`GaussianHMM.smooth` returns ``P(state_t | x_0..x_T)`` and :meth:`GaussianHMM.viterbi`
  the best *whole-path*: both use the future and are for description only.  Backtesting a
  strategy on smoothed probabilities is a classic look-ahead error.
* Fitting itself uses every observation passed to :meth:`fit`; fit on a training window and
  :meth:`filter` forward on later data.

States are sorted by ascending variance of the first feature, so label 0 is the calm regime.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

from vietquant.stats._validate import int_at_least, is_flat

_LOG_2PI = math.log(2.0 * math.pi)
_FLOOR = 1e-10

Rows = list[list[float]]


def _as_rows(X: Sequence[float] | Sequence[Sequence[float]], n_features: int | None) -> Rows:
    rows: Rows = []
    for item in X:
        row = [float(item)] if isinstance(item, int | float) else [float(v) for v in item]
        if any(isinstance(v, bool) or not math.isfinite(v) for v in row):
            raise ValueError("X must contain only finite numbers")
        rows.append(row)
    if not rows:
        raise ValueError("X must not be empty")
    width = len(rows[0])
    if width == 0 or any(len(r) != width for r in rows):
        raise ValueError("every observation must have the same, non-zero number of features")
    if n_features is not None and width != n_features:
        raise ValueError(f"expected {n_features} feature(s), got {width}")
    return rows


class GaussianHMM:
    """``n_states`` Gaussian regimes with diagonal covariance, fit by Baum-Welch.

    Attributes after :meth:`fit`: ``means`` / ``variances`` (``n_states x n_features``),
    ``transmat`` (row-stochastic), ``startprob``, ``loglik`` (of the training data, at the
    returned parameters), ``n_features``, ``converged`` (``False`` when the final EM stage used
    all ``n_iter`` iterations before the log-likelihood gain fell below ``tol``) and
    ``loglik_trace`` (the log-likelihood at the start of every iteration of that stage, then at
    the returned parameters; EM never decreases it).

    ``min_variance`` is a fraction of each feature's variance over the data passed to
    :meth:`fit`: no state variance of feature ``f`` falls below ``min_variance * var(x_f)``, so
    the floor follows the units and scale of the features (returns as fractions or in percent,
    one-minute or daily bars).  The default ``1e-4`` gives daily returns with 1% volatility the
    floor of ``1e-8`` they had when the floor was absolute; a caller who passes an absolute
    floor now gets that number times the feature variance (divide by the variance to keep the
    old floor).  A feature that is constant over the training data, up to rounding (a range
    of at most ``1e-9`` of its largest magnitude), is rejected.
    """

    def __init__(
        self,
        n_states: int = 2,
        *,
        n_iter: int = 200,
        tol: float = 1e-6,
        restarts: int = 5,
        seed: int = 0,
        min_variance: float = 1e-4,
    ) -> None:
        self.n_states = int_at_least(n_states, "n_states", 2)
        self.n_iter = int_at_least(n_iter, "n_iter")
        self.restarts = int_at_least(restarts, "restarts")
        if not tol > 0.0:
            raise ValueError("tol must be positive")
        if not min_variance > 0.0:
            raise ValueError("min_variance must be positive")
        self.tol = tol
        self.seed = seed
        self.min_variance = min_variance
        self.means: Rows = []
        self.variances: Rows = []
        self.transmat: Rows = []
        self.startprob: list[float] = []
        self.loglik = float("nan")
        self.converged = False
        self.loglik_trace: list[float] = []
        self.n_features = 0

    # ----------------------------------------------------------------- internals
    def _check_fitted(self) -> None:
        if not self.means:
            raise RuntimeError("GaussianHMM is not fitted; call fit() first")

    def _emissions(self, rows: Rows, params: tuple[Rows, Rows]) -> tuple[Rows, list[float]]:
        """Return per-bar emission densities scaled by their max, and the log scale."""
        means, variances = params
        k, d = self.n_states, len(rows[0])
        consts = [[-0.5 * (_LOG_2PI + math.log(v)) for v in variances[j]] for j in range(k)]
        inv = [[0.5 / v for v in variances[j]] for j in range(k)]
        cols = [[r[f] for r in rows] for f in range(d)]
        per_state: list[list[float]] = []
        for j in range(k):
            lp = [sum(consts[j]) for _ in rows]
            for f in range(d):
                mu, iv = means[j][f], inv[j][f]
                lp = [a - (x - mu) ** 2 * iv for a, x in zip(lp, cols[f], strict=True)]
            per_state.append(lp)
        exp = math.exp
        dens: Rows = []
        scale: list[float] = []
        for tup in zip(*per_state, strict=True):
            m = max(tup)
            dens.append([exp(v - m) for v in tup])
            scale.append(m)
        return dens, scale

    def _forward(self, dens: Rows, pi: list[float], trans: Rows) -> tuple[Rows, list[float]]:
        k = self.n_states
        alphas: Rows = []
        cs: list[float] = []
        prev: list[float] = []
        if k == 2:
            (a00, a01), (a10, a11) = trans
            p0, p1 = pi[0] * dens[0][0], pi[1] * dens[0][1]
            u = v = 0.0
            for t, (b0, b1) in enumerate(dens):
                if t:
                    p0, p1 = (u * a00 + v * a10) * b0, (u * a01 + v * a11) * b1
                c = p0 + p1
                if c <= 0.0:
                    raise ValueError("observation impossible under the model (underflow)")
                u, v = p0 / c, p1 / c
                alphas.append([u, v])
                cs.append(c)
            return alphas, cs
        for t, b in enumerate(dens):
            if t == 0:
                a = [pi[j] * b[j] for j in range(k)]
            else:
                a = [sum(prev[i] * trans[i][j] for i in range(k)) * b[j] for j in range(k)]
            c = sum(a)
            if c <= 0.0:
                raise ValueError("observation impossible under the model (numerical underflow)")
            prev = [v / c for v in a]
            alphas.append(prev)
            cs.append(c)
        return alphas, cs

    def _backward(self, dens: Rows, cs: list[float], trans: Rows) -> Rows:
        k = self.n_states
        n = len(dens)
        betas: Rows = [[1.0] * k for _ in range(n)]
        if k == 2:
            (a00, a01), (a10, a11) = trans
            u = v = 1.0
            for t in range(n - 2, -1, -1):
                d0, d1 = dens[t + 1]
                c = cs[t + 1]
                x0, x1 = d0 * u / c, d1 * v / c
                u, v = a00 * x0 + a01 * x1, a10 * x0 + a11 * x1
                betas[t] = [u, v]
            return betas
        for t in range(n - 2, -1, -1):
            nxt = [dens[t + 1][j] * betas[t + 1][j] / cs[t + 1] for j in range(k)]
            betas[t] = [sum(trans[i][j] * nxt[j] for j in range(k)) for i in range(k)]
        return betas

    def _floors(self, rows: Rows) -> list[float]:
        """Per-feature variance floor: ``min_variance`` times the feature's variance."""
        n = len(rows)
        floors = []
        for f in range(len(rows[0])):
            col = [r[f] for r in rows]
            mean = math.fsum(col) / n
            var = math.fsum((v - mean) ** 2 for v in col) / n
            if var == 0.0 or is_flat(col):  # its variance would be the rounding of the mean
                raise ValueError(f"feature {f} is constant over the data to fit")
            floors.append(self.min_variance * var)
        return floors

    def _initial(self, rows: Rows, attempt: int, rng: random.Random) -> tuple[Rows, Rows]:
        k, d, n = self.n_states, len(rows[0]), len(rows)
        floors = self._floors(rows)
        mean0 = sum(r[0] for r in rows) / n
        if attempt == 0:
            order = sorted(range(n), key=lambda i: abs(rows[i][0] - mean0))
            labels = [0] * n
            for rank, i in enumerate(order):
                labels[i] = rank * k // n
        else:
            centers = [rows[i] for i in rng.sample(range(n), k)]
            sd = [
                math.sqrt(sum((r[f] - sum(q[f] for q in rows) / n) ** 2 for r in rows) / n) or 1.0
                for f in range(d)
            ]
            labels = [
                min(
                    range(k),
                    key=lambda j, r=r: sum(((r[f] - centers[j][f]) / sd[f]) ** 2 for f in range(d)),
                )
                for r in rows
            ]
        means: Rows = []
        variances: Rows = []
        overall = [sum(r[f] for r in rows) / n for f in range(d)]
        for j in range(k):
            members = [r for r, lab in zip(rows, labels, strict=True) if lab == j]
            if len(members) < 2:
                members = rows
            m = [sum(r[f] for r in members) / len(members) for f in range(d)]
            means.append(m)
            variances.append(
                [
                    max(
                        sum((r[f] - m[f]) ** 2 for r in members) / len(members),
                        floors[f],
                    )
                    for f in range(d)
                ]
            )
        del overall
        return means, variances

    def _run_em(
        self,
        rows: Rows,
        means: Rows,
        variances: Rows,
        trans: Rows | None = None,
        pi: list[float] | None = None,
        n_iter: int | None = None,
    ) -> tuple[float, Rows, Rows, Rows, list[float], bool, list[float]]:
        k, d, n = self.n_states, len(rows[0]), len(rows)
        floors = self._floors(rows)
        stay = 0.9
        if trans is None or pi is None:
            trans = [
                [stay if i == j else (1.0 - stay) / (k - 1) for j in range(k)] for i in range(k)
            ]
            pi = [1.0 / k] * k
        previous = -math.inf
        ll = -math.inf
        converged = False
        trace: list[float] = []
        for _ in range(self.n_iter if n_iter is None else n_iter):
            dens, scale = self._emissions(rows, (means, variances))
            alphas, cs = self._forward(dens, pi, trans)
            ll = sum(math.log(c) for c in cs) + sum(scale)
            trace.append(ll)
            if ll - previous < self.tol * (1.0 + abs(ll)) and previous > -math.inf:
                converged = True
                break
            previous = ll
            betas = self._backward(dens, cs, trans)
            gamma = [[a[j] * b[j] for j in range(k)] for a, b in zip(alphas, betas, strict=True)]
            xi = [[0.0] * k for _ in range(k)]
            if k == 2:
                acc = [0.0, 0.0, 0.0, 0.0]
                for t in range(n - 1):
                    (u, v), (d0, d1), (e0, e1), c = alphas[t], dens[t + 1], betas[t + 1], cs[t + 1]
                    x0, x1 = d0 * e0 / c, d1 * e1 / c
                    acc[0] += u * x0
                    acc[1] += u * x1
                    acc[2] += v * x0
                    acc[3] += v * x1
                xi = [
                    [acc[0] * trans[0][0], acc[1] * trans[0][1]],
                    [acc[2] * trans[1][0], acc[3] * trans[1][1]],
                ]
            else:
                for t in range(n - 1):
                    nxt = [dens[t + 1][j] * betas[t + 1][j] / cs[t + 1] for j in range(k)]
                    at = alphas[t]
                    for i in range(k):
                        row = xi[i]
                        ai = at[i]
                        ti = trans[i]
                        for j in range(k):
                            row[j] += ai * ti[j] * nxt[j]
            pi = [max(g, _FLOOR) for g in gamma[0]]
            total = sum(pi)
            pi = [g / total for g in pi]
            new_trans: Rows = []
            for i in range(k):
                row = [max(v, _FLOOR) for v in xi[i]]
                s = sum(row)
                new_trans.append([v / s for v in row])
            trans = new_trans
            cols = [[r[f] for r in rows] for f in range(d)]
            for j in range(k):
                gj = [g[j] for g in gamma]
                w = sum(gj)
                if w <= 1e-9:
                    continue
                for f in range(d):
                    m = sum([g * x for g, x in zip(gj, cols[f], strict=True)]) / w
                    v = sum([g * (x - m) ** 2 for g, x in zip(gj, cols[f], strict=True)]) / w
                    means[j][f] = m
                    variances[j][f] = max(v, floors[f])
        else:
            # the last M-step ran after the last evaluation: score the parameters returned
            dens, scale = self._emissions(rows, (means, variances))
            _, cs = self._forward(dens, pi, trans)
            ll = sum(math.log(c) for c in cs) + sum(scale)
            trace.append(ll)
        return ll, means, variances, trans, pi, converged, trace

    # ----------------------------------------------------------------- public API
    def fit(self, X: Sequence[float] | Sequence[Sequence[float]]) -> GaussianHMM:
        """Fit by EM on all of ``X`` (look-ahead for those bars); returns ``self``."""
        rows = _as_rows(X, None)
        if len(rows) < 10 * self.n_states:
            raise ValueError(f"need at least {10 * self.n_states} observations to fit")
        rng = random.Random(self.seed)
        best: tuple[float, Rows, Rows, Rows, list[float], bool, list[float]] | None = None
        for attempt in range(self.restarts):
            means, variances = self._initial(rows, attempt, rng)
            try:
                result = self._run_em(rows, means, variances, n_iter=min(self.n_iter, 15))
            except ValueError:
                continue
            if best is None or result[0] > best[0]:
                best = result
        if best is None:
            raise ValueError("EM failed from every restart")
        if self.n_iter > 15:
            best = self._run_em(rows, best[1], best[2], best[3], best[4])
        ll, means, variances, trans, pi, converged, trace = best
        order = sorted(range(self.n_states), key=lambda j: variances[j][0])
        self.means = [means[j] for j in order]
        self.variances = [variances[j] for j in order]
        self.transmat = [[trans[i][j] for j in order] for i in order]
        self.startprob = [pi[j] for j in order]
        self.loglik = ll
        self.converged = converged
        self.loglik_trace = trace
        self.n_features = len(rows[0])
        return self

    def _prepare(self, X: Sequence[float] | Sequence[Sequence[float]]) -> tuple[Rows, Rows]:
        self._check_fitted()
        rows = _as_rows(X, self.n_features)
        dens, _ = self._emissions(rows, (self.means, self.variances))
        return rows, dens

    def filter(self, X: Sequence[float] | Sequence[Sequence[float]]) -> list[list[float]]:
        """Forward probabilities ``P(state_t | x_0..x_t)`` per bar (**causal**)."""
        _, dens = self._prepare(X)
        return self._forward(dens, self.startprob, self.transmat)[0]

    def smooth(self, X: Sequence[float] | Sequence[Sequence[float]]) -> list[list[float]]:
        """Forward-backward ``P(state_t | x_0..x_T)`` (**LOOK-AHEAD**: uses later bars)."""
        _, dens = self._prepare(X)
        alphas, cs = self._forward(dens, self.startprob, self.transmat)
        betas = self._backward(dens, cs, self.transmat)
        out: Rows = []
        for a, b in zip(alphas, betas, strict=True):
            g = [x * y for x, y in zip(a, b, strict=True)]
            s = sum(g)
            out.append([v / s for v in g])
        return out

    def viterbi(self, X: Sequence[float] | Sequence[Sequence[float]]) -> list[int]:
        """Most likely state path (**LOOK-AHEAD**: a whole-sample decoding)."""
        rows, _ = self._prepare(X)
        k = self.n_states
        means, variances = self.means, self.variances
        d = self.n_features
        log_a = [[math.log(v) for v in row] for row in self.transmat]
        consts = [[-0.5 * (_LOG_2PI + math.log(v)) for v in variances[j]] for j in range(k)]

        def emit(x: list[float]) -> list[float]:
            return [
                sum(
                    consts[j][f] - 0.5 * (x[f] - means[j][f]) ** 2 / variances[j][f]
                    for f in range(d)
                )
                for j in range(k)
            ]

        delta = [math.log(self.startprob[j]) + e for j, e in enumerate(emit(rows[0]))]
        back: list[list[int]] = []
        for x in rows[1:]:
            e = emit(x)
            nxt = []
            ptr = []
            for j in range(k):
                i_best = max(range(k), key=lambda i, j=j: delta[i] + log_a[i][j])
                ptr.append(i_best)
                nxt.append(delta[i_best] + log_a[i_best][j] + e[j])
            delta = nxt
            back.append(ptr)
        state = max(range(k), key=delta.__getitem__)
        path = [state]
        for ptr in reversed(back):
            state = ptr[state]
            path.append(state)
        path.reverse()
        return path

    def score(self, X: Sequence[float] | Sequence[Sequence[float]]) -> float:
        """Log-likelihood of ``X`` under the fitted model."""
        rows, _ = self._prepare(X)
        dens, scale = self._emissions(rows, (self.means, self.variances))
        _, cs = self._forward(dens, self.startprob, self.transmat)
        return sum(math.log(c) for c in cs) + sum(scale)
