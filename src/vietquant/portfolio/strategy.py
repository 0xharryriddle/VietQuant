"""``optimized_portfolio``: periodic portfolio re-optimisation as a backtest strategy.

Every ``rebalance_every`` bars the strategy estimates a covariance matrix (and, for
``mean_variance`` / ``max_sharpe``, mean returns) from the last ``lookback`` simple close-to-close
returns of each symbol, runs the chosen optimiser and moves to the target weights with
``Context.rebalance``.  Causal: only ``Context.history`` (bars up to the decision bar) is read,
and orders fill at the next bar like every other strategy.

Model limits: returns are aligned by position, so bars must be synchronous across symbols (as in
the synthetic universe); symbols with fewer than ``lookback + 1`` bars or a constant price in the
window are left out of that rebalance (and sold if held).  The turnover penalty is measured against
the previous *target* weights, not the drifted holdings.  Expected returns are plain sample means
(noisy; prefer ``min_variance`` / ``risk_parity`` / ``hrp`` unless you supply a better signal in a
subclass by overriding :meth:`OptimizedPortfolio.expected_returns`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from vietquant.backtest.strategy import Context, Strategy
from vietquant.portfolio.covariance import COVARIANCE_METHODS, estimate_covariance
from vietquant.portfolio.optimize import OPTIMIZERS, Constraints, optimize

_SOLVER_BASED = ("min_variance", "mean_variance", "max_sharpe")


class OptimizedPortfolio(Strategy):
    """Re-optimise portfolio weights every ``rebalance_every`` bars (see module docstring).

    Parameters (all JSON scalars / lists):

    * ``optimizer``: one of :data:`~vietquant.portfolio.optimize.OPTIMIZERS`.
    * ``covariance``: ``sample``, ``ewma``, ``ledoit_wolf`` or ``ledoit_wolf_identity``;
      ``ewma_lambda`` is the RiskMetrics decay for ``ewma``.
    * ``lookback`` returns per estimate, ``rebalance_every`` bars between estimates.
    * ``gross``: target ``Σ w`` (fraction of equity invested; the rest stays cash).
    * ``max_weight``: per-asset cap (fraction of equity).  ``long_only=False`` allows
      ``-max_weight ≤ w ≤ max_weight`` (default cap 1) and ``max_gross`` bounds ``Σ|w|``.
    * ``risk_aversion`` for ``mean_variance``; ``turnover_penalty`` (objective units, solver-based
      optimisers only).
    * ``symbols``: universe (default all).
    """

    name = "optimized_portfolio"

    def __init__(
        self,
        optimizer: str = "min_variance",
        covariance: str = "ledoit_wolf",
        lookback: int = 126,
        rebalance_every: int = 21,
        gross: float = 0.95,
        max_weight: float | None = None,
        long_only: bool = True,
        max_gross: float | None = None,
        risk_aversion: float = 1.0,
        ewma_lambda: float = 0.94,
        turnover_penalty: float = 0.0,
        symbols: Sequence[str] | None = None,
    ) -> None:
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {list(OPTIMIZERS)}")
        if covariance not in COVARIANCE_METHODS:
            raise ValueError(f"covariance must be one of {list(COVARIANCE_METHODS)}")
        for label, value, floor in (
            ("lookback", lookback, 2),
            ("rebalance_every", rebalance_every, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < floor:
                raise ValueError(f"{label} must be an integer >= {floor}")
        for label, v in (("gross", gross), ("risk_aversion", risk_aversion)):
            if not (isinstance(v, int | float) and math.isfinite(v) and v > 0):
                raise ValueError(f"{label} must be positive and finite")
        if not (isinstance(ewma_lambda, int | float) and 0 < ewma_lambda < 1):
            raise ValueError("ewma_lambda must satisfy 0 < ewma_lambda < 1")
        if max_weight is not None and not (
            isinstance(max_weight, int | float) and math.isfinite(max_weight) and max_weight > 0
        ):
            raise ValueError("max_weight must be positive and finite")
        if max_gross is not None and not (
            isinstance(max_gross, int | float) and math.isfinite(max_gross) and max_gross > 0
        ):
            raise ValueError("max_gross must be positive and finite")
        if not (isinstance(turnover_penalty, int | float) and turnover_penalty >= 0):
            raise ValueError("turnover_penalty must be nonnegative")
        if not isinstance(long_only, bool):
            raise ValueError("long_only must be a boolean")
        if optimizer not in _SOLVER_BASED and (turnover_penalty > 0 or max_gross is not None):
            raise ValueError(f"{optimizer} does not support turnover_penalty or max_gross")
        if optimizer == "risk_parity" and (max_weight is not None or not long_only):
            raise ValueError("risk_parity supports only long-only without max_weight")
        if symbols is not None and (isinstance(symbols, str) or len(set(symbols)) < 1):
            raise ValueError("symbols must be a nonempty list of symbol names")
        super().__init__(
            optimizer=optimizer,
            covariance=covariance,
            lookback=lookback,
            rebalance_every=rebalance_every,
            gross=gross,
            max_weight=max_weight,
            long_only=long_only,
            max_gross=max_gross,
            risk_aversion=risk_aversion,
            ewma_lambda=ewma_lambda,
            turnover_penalty=turnover_penalty,
            symbols=None if symbols is None else list(symbols),
        )
        self._optimizer, self._covariance = optimizer, covariance
        self._lookback, self._every, self._gross = lookback, rebalance_every, gross
        self._max_weight, self._long_only, self._max_gross = max_weight, long_only, max_gross
        self._gamma, self._lambda, self._tau = risk_aversion, ewma_lambda, turnover_penalty
        self._selection = None if symbols is None else tuple(symbols)
        self._universe: tuple[str, ...] = ()
        self._since: int | None = None
        self._last: dict[str, float] = {}

    def on_start(self, ctx: Context) -> None:  # noqa: B027
        chosen = self._selection if self._selection is not None else ctx.symbols
        unknown = sorted(set(chosen) - set(ctx.symbols))
        if unknown:
            raise ValueError(f"unknown symbols: {', '.join(unknown)}")
        self._universe = tuple(chosen)
        self._since = None
        self._last = {}
        if (
            self._long_only
            and self._max_weight is not None
            and self._max_weight * len(self._universe) < self._gross - 1e-12
        ):
            raise ValueError("max_weight times the number of symbols is below gross")

    def on_bar(self, ctx: Context) -> None:
        if self._since is not None:
            self._since += 1
            if self._since < self._every:
                return
        weights = self._target(ctx)
        if weights is not None:
            ctx.rebalance(weights)
            self._since = 0
            self._last = weights

    def expected_returns(self, rows: Sequence[Sequence[float]]) -> list[float]:
        """Mean-return forecast used by ``mean_variance`` / ``max_sharpe``: sample mean."""
        n = len(rows)
        return [math.fsum(col) / n for col in zip(*rows, strict=True)]

    def _target(self, ctx: Context) -> dict[str, float] | None:
        need = self._lookback + 1
        columns: dict[str, list[float]] = {}
        for symbol in self._universe:
            closes = ctx.history(symbol, need)
            if len(closes) < need:
                continue
            values = [float(c) for c in closes]
            rets = [b / a - 1.0 for a, b in zip(values, values[1:], strict=False)]
            if max(rets) > min(rets):
                columns[symbol] = rets
        names = sorted(columns)
        if len(names) < 2:
            return None
        rows = [[columns[s][t] for s in names] for t in range(self._lookback)]
        cov = estimate_covariance(
            rows, self._covariance, **({"lam": self._lambda} if self._covariance == "ewma" else {})
        )
        if self._long_only:
            upper = self._max_weight if self._max_weight is not None else max(1.0, self._gross)
            constraints = (
                Constraints(
                    long_only=True,
                    upper=upper,
                    budget=self._gross,
                    current=[self._last.get(s, 0.0) for s in names],
                    turnover_penalty=self._tau,
                )
                if self._optimizer in _SOLVER_BASED
                else Constraints(long_only=True, upper=upper, budget=self._gross)
            )
        else:
            cap = self._max_weight if self._max_weight is not None else 1.0
            constraints = Constraints(
                long_only=False,
                lower=-cap,
                upper=cap,
                budget=self._gross,
                max_gross=self._max_gross,
                current=[self._last.get(s, 0.0) for s in names],
                turnover_penalty=self._tau,
            )
        options: dict[str, float] = {}
        mu = None
        if self._optimizer == "mean_variance":
            options["risk_aversion"] = self._gamma
        if self._optimizer in ("mean_variance", "max_sharpe"):
            mu = self.expected_returns(rows)
        alloc = optimize(
            self._optimizer, cov, mu=mu, constraints=constraints, names=names, **options
        )
        return alloc.as_dict()
