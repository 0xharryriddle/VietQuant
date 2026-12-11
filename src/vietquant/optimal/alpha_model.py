"""Online short-horizon alpha for a market maker: ridge regression with forgetting, trained on
the forward return of the traded mid with an embargo.

Three pieces, all standard library and sans-IO (a time in nanoseconds and plain floats in, a
float out; no clock, no I/O, deterministic):

* :class:`OnlineRidge` - exponentially weighted recursive ridge regression on online
  standardised features.  The normal equations ``S = rho S + z z'``, ``b = rho b + z y`` are
  updated recursively (so it *is* recursive least squares with forgetting factor ``rho``) and
  solved with a constant ridge ``S + lambda I`` after each update; that avoids the covariance
  wind-up of the matrix-inversion-lemma form when the features stop exciting some direction.
  Coefficients and predictions are capped.
* :class:`EmbargoedTarget` - holds each feature vector until the horizon ``h`` has elapsed and
  only then releases it with its label, the forward return in bps, so a model never trains on
  a target that overlaps the decision it will be used for.
* :class:`AlphaModel` - the two together, in the order a causal learner needs: train on every
  sample that matured, predict from the current features, then queue the current features.

Units.  ``y`` is the forward return ``1e4 * (m_{t+h} / base_t - 1)`` in basis points, where
``m`` is the traded mid and ``base`` is the price the prediction will be added to.  With
``base`` the mid at ``t`` this is the plain forward mid return; with ``base`` the maker's fair
value before the alpha term it is the *residual* the fair value left, which is what to
regress on when the fair value already contains a lead from another venue (otherwise the lead
is counted twice).  A prediction of ``a`` bps is applied as ``fair * (1 + a * 1e-4)``.

Standardisation uses the exponentially weighted mean and variance of each feature *before* the
current sample, so no value depends on a later one.  The coefficients are therefore in bps per
standard deviation of the feature.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence

from vietquant.numerics import solve
from vietquant.numerics.linalg import LinAlgError

__all__ = ["AlphaModel", "EmbargoedTarget", "OnlineRidge"]

_NS = 1_000_000_000


def _positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0.0:
        raise ValueError(f"{name} must be a positive number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


class OnlineRidge:
    """Recursive ridge regression with forgetting on online standardised features.

    ``forgetting`` is ``rho`` in ``(0, 1]`` (the effective window is ``1 / (1 - rho)`` samples),
    ``ridge`` the penalty ``lambda`` in pseudo-observations (the penalised problem is
    ``(S + lambda I) w = b`` on standardised features), ``coef_cap`` an optional bound on each
    standardised coefficient (bps per standard deviation), ``pred_cap`` an optional bound on the
    prediction, ``min_obs`` the number of updates before :meth:`predict` is nonzero.  There is
    no intercept: a forward return has no drift worth fitting.
    """

    __slots__ = (
        "_b",
        "_mean",
        "_s",
        "_var",
        "_w",
        "coef_cap",
        "forgetting",
        "min_obs",
        "n",
        "n_features",
        "pred_cap",
        "ridge",
        "weight",
    )

    def __init__(
        self,
        n_features: int,
        *,
        forgetting: float = 0.9995,
        ridge: float = 10.0,
        coef_cap: float | None = None,
        pred_cap: float | None = None,
        min_obs: int = 30,
    ) -> None:
        if isinstance(n_features, bool) or not isinstance(n_features, int) or n_features < 1:
            raise ValueError("n_features must be a positive integer")
        if not (isinstance(forgetting, int | float) and 0.0 < forgetting <= 1.0):
            raise ValueError("forgetting must be in (0, 1]")
        self.n_features = n_features
        self.forgetting = float(forgetting)
        self.ridge = _positive("ridge", ridge)
        self.coef_cap = None if coef_cap is None else _positive("coef_cap", coef_cap)
        self.pred_cap = None if pred_cap is None else _positive("pred_cap", pred_cap)
        if isinstance(min_obs, bool) or not isinstance(min_obs, int) or min_obs < 1:
            raise ValueError("min_obs must be a positive integer")
        self.min_obs = min_obs
        self.n = 0
        self.weight = 0.0  # effective number of observations behind the statistics
        self._mean = [0.0] * n_features
        self._var = [0.0] * n_features
        self._s = [[0.0] * n_features for _ in range(n_features)]
        self._b = [0.0] * n_features
        self._w = [0.0] * n_features

    # ---------------------------------------------------------------- standardisation
    def transform(self, x: Sequence[float]) -> list[float]:
        """``x`` standardised with the statistics seen so far (zeros before two updates)."""
        if len(x) != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {len(x)}")
        if self.n < 2:
            return [0.0] * self.n_features
        out = []
        for value, mean, var in zip(x, self._mean, self._var, strict=True):
            sd = math.sqrt(var)
            out.append((value - mean) / sd if sd > 1e-12 else 0.0)
        return out

    # ---------------------------------------------------------------- learning
    def update(self, x: Sequence[float], y: float) -> None:
        """Learn the sample ``(x, y)``: standardise ``x`` with the earlier statistics, fold it
        into them, update the normal equations and solve for the coefficients."""
        z = self.transform(x)
        rho = self.forgetting
        self.n += 1
        # exponentially weighted mean / variance (West), weights decay with the same rho
        self.weight = rho * self.weight + 1.0
        gain = 1.0 / self.weight
        for i, value in enumerate(x):
            delta = value - self._mean[i]
            self._mean[i] += gain * delta
            self._var[i] = (1.0 - gain) * (self._var[i] + gain * delta * delta)
        s, b = self._s, self._b
        for i in range(self.n_features):
            zi = z[i]
            row = s[i]
            for j in range(self.n_features):
                row[j] = rho * row[j] + zi * z[j]
            b[i] = rho * b[i] + zi * y
        self._solve()

    def _solve(self) -> None:
        n = self.n_features
        a = [row[:] for row in self._s]
        for i in range(n):
            a[i][i] += self.ridge
        try:
            w = solve(a, self._b)
        except LinAlgError:  # a ridge keeps this positive definite; belt and braces
            return
        cap = self.coef_cap
        if cap is not None:
            w = [max(-cap, min(cap, v)) for v in w]
        self._w = list(w)

    # ---------------------------------------------------------------- prediction
    @property
    def coefficients(self) -> tuple[float, ...]:
        """The coefficients, in prediction units per standard deviation of each feature."""
        return tuple(self._w)

    def predict(self, x: Sequence[float]) -> float:
        """The prediction for ``x``; ``0.0`` until ``min_obs`` samples were learned."""
        if len(x) != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {len(x)}")
        if self.n < self.min_obs:
            return 0.0
        z = self.transform(x)
        value = sum(w * v for w, v in zip(self._w, z, strict=True))
        cap = self.pred_cap
        if cap is not None:
            value = max(-cap, min(cap, value))
        return value


class EmbargoedTarget:
    """Hold ``(features, base price)`` pairs until ``horizon_ns`` has passed, then label them.

    :meth:`push` queues a sample taken at ``now``; :meth:`mature` returns, oldest first, every
    queued sample at least ``horizon_ns`` old together with its label
    ``1e4 * (mid / base - 1)`` computed from the mid at the time of the call (the first
    observation at or after the horizon, never earlier).  A sample is released once.
    """

    __slots__ = ("_queue", "horizon_ns")

    def __init__(self, horizon_ns: int) -> None:
        if isinstance(horizon_ns, bool) or not isinstance(horizon_ns, int) or horizon_ns < 1:
            raise ValueError("horizon_ns must be a positive integer")
        self.horizon_ns = horizon_ns
        self._queue: deque[tuple[int, tuple[float, ...], float]] = deque()

    def __len__(self) -> int:
        return len(self._queue)

    def push(self, now: int, x: Sequence[float], base: float) -> None:
        """Queue the features seen at ``now`` for a prediction that will multiply ``base``."""
        self._queue.append((now, tuple(x), base))

    def mature(self, now: int, mid: float) -> list[tuple[tuple[float, ...], float]]:
        """The samples whose horizon has elapsed, labelled with the forward return of ``mid``."""
        out = []
        queue = self._queue
        while queue and now - queue[0][0] >= self.horizon_ns:
            _, x, base = queue.popleft()
            out.append((x, (mid / base - 1.0) * 1e4))
        return out


class AlphaModel:
    """:class:`OnlineRidge` trained through an :class:`EmbargoedTarget`.

    ``update(now, x, mid, base)`` trains on every sample that has matured at ``now``, returns
    the prediction for ``x`` in bps (``0.0`` for ``warmup_s`` after the first call, until the
    ridge has ``min_obs`` samples, and whenever a feature is not finite), and queues ``x`` with
    ``base`` for its own label ``horizon_s`` later.  ``cap_bps`` bounds the prediction and
    ``coef_cap`` each standardised coefficient (default: ``cap_bps``).  Everything it knows at
    time ``now`` comes from events at or before ``now``.
    """

    __slots__ = ("_first", "_target", "_warmup_ns", "alpha_bps", "model", "trained")

    def __init__(
        self,
        n_features: int,
        *,
        horizon_s: float = 1.0,
        forgetting: float = 0.9995,
        ridge: float = 10.0,
        cap_bps: float = 3.0,
        coef_cap: float | None = None,
        warmup_s: float = 60.0,
        min_obs: int = 30,
    ) -> None:
        horizon = _positive("horizon_s", horizon_s)
        if not (isinstance(warmup_s, int | float) and math.isfinite(warmup_s) and warmup_s >= 0):
            raise ValueError("warmup_s must be a finite number >= 0")
        cap = _positive("cap_bps", cap_bps)
        self.model = OnlineRidge(
            n_features,
            forgetting=forgetting,
            ridge=ridge,
            coef_cap=cap if coef_cap is None else coef_cap,
            pred_cap=cap,
            min_obs=min_obs,
        )
        self._target = EmbargoedTarget(max(1, int(horizon * _NS)))
        self._warmup_ns = int(warmup_s * _NS)
        self._first: int | None = None
        self.alpha_bps = 0.0
        self.trained = 0

    @property
    def horizon_ns(self) -> int:
        return self._target.horizon_ns

    def set_horizon(self, horizon_s: float) -> None:
        self._target.horizon_ns = max(1, int(_positive("horizon_s", horizon_s) * _NS))

    @property
    def cap_bps(self) -> float:
        assert self.model.pred_cap is not None
        return self.model.pred_cap

    def set_cap(self, cap_bps: float) -> None:
        cap = _positive("cap_bps", cap_bps)
        self.model.pred_cap = self.model.coef_cap = cap

    def update(self, now: int, x: Sequence[float], mid: float, base: float | None = None) -> float:
        """Train on the matured samples, then predict for ``x`` (see the class docstring)."""
        if self._first is None:
            self._first = now
        for past, label in self._target.mature(now, mid):
            self.model.update(past, label)
            self.trained += 1
        if not all(math.isfinite(v) for v in x):
            self.alpha_bps = 0.0
            return 0.0
        self._target.push(now, x, mid if base is None else base)
        if now - self._first < self._warmup_ns:
            self.alpha_bps = 0.0
        else:
            self.alpha_bps = self.model.predict(x)
        return self.alpha_bps
