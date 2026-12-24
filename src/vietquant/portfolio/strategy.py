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

import contextlib
import math
from collections.abc import Mapping, Sequence
from decimal import Decimal

from vietquant.backtest.strategy import Context, Strategy
from vietquant.portfolio._qp import InfeasibleError
from vietquant.portfolio.discrete import discrete_allocation
from vietquant.portfolio.estimators import covariance_estimators, estimate_covariance_ext
from vietquant.portfolio.meanrisk import OBJECTIVES, SCENARIO_OPTIMIZERS, _highest_return
from vietquant.portfolio.optimize import OPTIMIZERS, Constraints, optimize, optimizers
from vietquant.portfolio.riskmeasures import MEASURES, _builtin_measure, risk_measures

_SOLVER_BASED = ("min_variance", "mean_variance", "max_sharpe")
_ALIAS_MEASURE = {
    "min_cvar": "cvar",
    "min_mad": "mad",
    "min_semi_mad": "semi_mad",
    "min_cdar": "cdar",
    "min_worst": "worst",
    "min_evar": "evar",
    "min_mdd": "mdd",
    "min_gmd": "gmd",
}


class OptimizedPortfolio(Strategy):
    """Re-optimise portfolio weights every ``rebalance_every`` bars (see module docstring).

    Parameters (all JSON scalars / lists):

    * ``optimizer``: one of :data:`~vietquant.portfolio.optimize.OPTIMIZERS`, a scenario
      optimiser (below) or a name plugged into the ``optimizers`` slot; a plugged-in optimiser
      is called with the covariance, :meth:`expected_returns`, the ``lookback`` return rows and
      the budget and bound constraints.
    * ``covariance``: any of :data:`~vietquant.portfolio.estimators.COVARIANCE_METHODS_EXT` or a
      name plugged into the ``covariance_estimators`` slot (``ledoit_wolf`` default);
      ``ewma_lambda`` is the RiskMetrics decay for ``ewma``.
    * ``lookback`` returns per estimate, ``rebalance_every`` bars between estimates.
    * ``gross``: target ``Σ w`` (fraction of equity invested; the rest stays cash).
    * ``max_weight``: per-asset cap (fraction of equity).  ``long_only=False`` allows
      ``-max_weight ≤ w ≤ max_weight`` (default cap 1) and ``max_gross`` bounds ``Σ|w|``.
    * ``risk_aversion`` for ``mean_variance`` / ``mean_risk``; ``turnover_penalty`` (objective
      units, solver-based and scenario optimisers only).
    * Scenario optimisers (:data:`~vietquant.portfolio.meanrisk.SCENARIO_OPTIMIZERS`:
      ``mean_risk``, ``min_cvar``, ``min_mad``, ``min_cdar``, ...): the last ``scenario_window``
      (default ``lookback``) return rows are the scenario matrix; ``risk_measure`` (for
      ``mean_risk``, default ``cvar``), ``confidence`` (CVaR/EVaR/CDaR level) and ``objective``
      (``min_risk``, ``max_return``, ``utility``, ``ratio``; the last three use
      :meth:`expected_returns`).
    * ``max_assets``, ``min_weight``, ``max_turnover`` (hard, against the previous target), ``l2``
      and ``groups`` / ``group_bounds`` (``{name: [symbols]}``, ``{name: [low, high]}``) for the
      solver-based and scenario optimisers.
    * ``discrete``: rebalance to whole lots (``Instrument.lot_size``) through
      :func:`~vietquant.portfolio.discrete.discrete_allocation` with ``discrete_method``
      (``greedy``/``lp``/``exact``) on the current equity, instead of ``Context.rebalance``.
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
        risk_measure: str | None = None,
        confidence: float = 0.95,
        scenario_window: int | None = None,
        objective: str = "min_risk",
        max_assets: int | None = None,
        min_weight: float | None = None,
        max_turnover: float | None = None,
        l2: float = 0.0,
        groups: Mapping[str, Sequence[str]] | None = None,
        group_bounds: Mapping[str, Sequence[float | None]] | None = None,
        discrete: bool = False,
        discrete_method: str = "greedy",
    ) -> None:
        if optimizer not in optimizers:
            if isinstance(optimizer, str):
                optimizers.require_enabled(optimizer)
            raise ValueError(f"optimizer must be one of {optimizers.names()}")
        if covariance not in covariance_estimators:
            if isinstance(covariance, str):
                covariance_estimators.require_enabled(covariance)
            raise ValueError(f"covariance must be one of {covariance_estimators.names()}")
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
        if (
            optimizer not in _SOLVER_BASED
            and optimizer not in SCENARIO_OPTIMIZERS
            and (turnover_penalty > 0 or max_gross is not None)
        ):
            raise ValueError(f"{optimizer} does not support turnover_penalty or max_gross")
        constrained = (
            max_assets is not None
            or min_weight is not None
            or max_turnover is not None
            or l2
            or groups is not None
        )
        if constrained and optimizer not in _SOLVER_BASED and optimizer not in SCENARIO_OPTIMIZERS:
            raise ValueError(
                f"{optimizer} does not support max_assets, min_weight, max_turnover, l2 or groups"
            )
        if optimizer in _ALIAS_MEASURE and risk_measure not in (None, _ALIAS_MEASURE[optimizer]):
            raise ValueError(f"{optimizer} fixes the risk measure; drop risk_measure")
        if risk_measure is not None:
            if not isinstance(risk_measure, str) or risk_measure not in risk_measures.known():
                raise ValueError(
                    f"risk_measure must be one of {[m for m in MEASURES if m in risk_measures]}"
                )
            _builtin_measure(risk_measure, "a scenario optimiser")
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {list(OBJECTIVES)}")
        if objective != "min_risk" and optimizer != "mean_risk":
            raise ValueError("objective other than min_risk needs optimizer='mean_risk'")
        if not (isinstance(confidence, int | float) and 0.5 <= confidence < 1.0):
            raise ValueError("confidence must satisfy 0.5 <= confidence < 1")
        if scenario_window is not None and (
            isinstance(scenario_window, bool)
            or not isinstance(scenario_window, int)
            or not 2 <= scenario_window <= lookback
        ):
            raise ValueError("scenario_window must be an integer in [2, lookback]")
        for label, value in (("max_assets", max_assets),):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{label} must be a positive integer")
        for label, value in (("min_weight", min_weight), ("max_turnover", max_turnover)):
            if value is not None and not (isinstance(value, int | float) and value >= 0):
                raise ValueError(f"{label} must be nonnegative")
        if not (isinstance(l2, int | float) and math.isfinite(l2) and l2 >= 0):
            raise ValueError("l2 must be nonnegative and finite")
        if (groups is None) != (group_bounds is None):
            raise ValueError("groups and group_bounds must be given together")
        if groups is not None and group_bounds is not None:
            if set(groups) != set(group_bounds) or any(len(v) != 2 for v in group_bounds.values()):
                raise ValueError("group_bounds must map every group to [low, high]")
        if not isinstance(discrete, bool):
            raise ValueError("discrete must be a boolean")
        if discrete and not long_only:
            raise ValueError("discrete rebalancing is long-only")
        if discrete_method not in ("greedy", "lp", "exact"):
            raise ValueError("discrete_method must be 'greedy', 'lp' or 'exact'")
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
            risk_measure=risk_measure,
            confidence=confidence,
            scenario_window=scenario_window,
            objective=objective,
            max_assets=max_assets,
            min_weight=min_weight,
            max_turnover=max_turnover,
            l2=l2,
            groups=None if groups is None else {k: list(v) for k, v in groups.items()},
            group_bounds=(
                None if group_bounds is None else {k: list(v) for k, v in group_bounds.items()}
            ),
            discrete=discrete,
            discrete_method=discrete_method,
        )
        self._optimizer, self._covariance = optimizer, covariance
        self._lookback, self._every, self._gross = lookback, rebalance_every, gross
        self._max_weight, self._long_only, self._max_gross = max_weight, long_only, max_gross
        self._gamma, self._lambda, self._tau = risk_aversion, ewma_lambda, turnover_penalty
        self._selection = None if symbols is None else tuple(symbols)
        if optimizer in _ALIAS_MEASURE:
            self._measure = _ALIAS_MEASURE[optimizer]
        else:
            self._measure = risk_measure if risk_measure is not None else "cvar"
        self._objective, self._confidence = objective, confidence
        self._window = scenario_window
        self._max_assets, self._min_weight = max_assets, min_weight
        self._max_turnover, self._l2 = max_turnover, l2
        self._groups = None if groups is None else {k: list(v) for k, v in groups.items()}
        self._group_bounds = (
            None if group_bounds is None else {k: (v[0], v[1]) for k, v in group_bounds.items()}
        )
        self._discrete, self._discrete_method = discrete, discrete_method
        self._universe: tuple[str, ...] = ()
        self._since: int | None = None
        self._last: dict[str, float] = {}

    def on_start(self, ctx: Context) -> None:
        chosen = self._selection if self._selection is not None else ctx.symbols
        unknown = sorted(set(chosen) - set(ctx.symbols))
        if unknown:
            raise ValueError(f"unknown symbols: {', '.join(unknown)}")
        self._universe = tuple(chosen)
        self._since = None
        self._last = {}
        if (
            self._max_weight is not None
            and self._max_weight * len(self._universe) < self._gross - 1e-12
        ):
            raise ValueError("max_weight times the number of symbols is below gross")
        if self._groups is not None:
            for gname, members in self._groups.items():
                missing = sorted(set(members) - set(self._universe))
                if missing:
                    raise ValueError(f"group {gname!r} names unknown symbols: {', '.join(missing)}")
        groups, group_bounds = self._present_groups(self._universe)
        allowed = self._placeable(self._universe, groups, group_bounds)
        if allowed < self._gross:
            raise ValueError(
                f"the position caps allow {allowed:.4g} of the gross target {self._gross:g} "
                "even with every symbol"
            )

    def on_bar(self, ctx: Context) -> None:
        if self._since is not None:
            self._since += 1
            if self._since < self._every:
                return
        weights = self._target(ctx)
        if weights is not None:
            if self._discrete:
                self._rebalance_discrete(ctx, weights)
            else:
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
        scenario = self._optimizer in SCENARIO_OPTIMIZERS
        cov = (
            None
            if scenario
            else estimate_covariance_ext(
                rows,
                self._covariance,
                **({"lam": self._lambda} if self._covariance == "ewma" else {}),
            )
        )
        current = [self._last.get(s, 0.0) for s in names]
        groups, group_bounds = self._present_groups(names)
        # fewer eligible symbols than the universe (late listing, a halt): the caps may not
        # reach the gross target; the rest stays in cash and the run records how much
        budget = self._placeable(names, groups, group_bounds)
        if budget < self._gross:
            ctx.record(cash_from_caps=self._gross - budget)
        # weight of a symbol that left (it is sold) must be bought elsewhere, so the hard
        # turnover limit bounds the trading on top of that shortfall
        max_turnover = (
            self._max_turnover + abs(budget - math.fsum(current))
            if self._max_turnover is not None and self._last
            else None
        )
        if self._long_only:
            upper = self._max_weight if self._max_weight is not None else max(1.0, self._gross)
            constraints = (
                Constraints(
                    long_only=True,
                    upper=upper,
                    budget=budget,
                    current=current,
                    turnover_penalty=self._tau,
                    max_assets=self._max_assets,
                    min_weight=self._min_weight,
                    max_turnover=max_turnover,
                    l2=self._l2,
                    groups=groups,
                    group_bounds=group_bounds,
                )
                if self._optimizer in _SOLVER_BASED or scenario
                else Constraints(long_only=True, upper=upper, budget=budget)
            )
        else:
            cap = self._max_weight if self._max_weight is not None else 1.0
            constraints = Constraints(
                long_only=False,
                lower=-cap,
                upper=cap,
                budget=budget,
                max_gross=self._max_gross,
                current=current,
                turnover_penalty=self._tau,
                max_assets=self._max_assets,
                min_weight=self._min_weight,
                max_turnover=max_turnover,
                l2=self._l2,
                groups=groups,
                group_bounds=group_bounds,
            )
        options: dict[str, object] = {}
        mu = None
        if self._optimizer == "mean_variance":
            options["risk_aversion"] = self._gamma
        if scenario:
            window = rows[-self._window :] if self._window else rows
            measure = self._measure
            if self._optimizer in ("mean_risk", "risk_budget"):
                options["measure"] = measure
            if self._optimizer == "mean_risk":
                options["objective"] = self._objective
                options["risk_aversion"] = self._gamma
            options["level"] = self._confidence
            if self._optimizer == "mean_risk" and self._objective != "min_risk":
                mu = self.expected_returns(window)
            rows = window
        elif (
            self._optimizer in ("mean_variance", "max_sharpe") or self._optimizer not in OPTIMIZERS
        ):
            mu = self.expected_returns(rows)
        try:
            alloc = optimize(
                self._optimizer, cov, mu=mu, constraints=constraints, names=names, returns=rows,
                **options,
            )  # fmt: skip
        except ValueError as exc:
            raise ValueError(
                f"optimized_portfolio: no target weights at {ctx.now:%Y-%m-%d %H:%M} UTC: {exc}"
            ) from exc
        return alloc.as_dict()

    def _placeable(
        self,
        names: Sequence[str],
        groups: dict[str, Sequence[str | int]] | None,
        group_bounds: dict[str, tuple[float | None, float | None]] | None,
    ) -> float:
        """``gross``, or what the position caps (``max_weight``, ``max_assets``, group upper
        bounds) allow over ``names`` when that is less."""
        cap = self._max_weight
        if cap is None:
            cap = max(1.0, self._gross) if self._long_only else 1.0
        held = len(names) if self._max_assets is None else min(len(names), self._max_assets)
        total = min(self._gross, cap * held)
        if groups is not None:
            limits = Constraints(
                long_only=self._long_only,
                lower=0.0 if self._long_only else -cap,
                upper=cap,
                budget=total,
                cash=True,
                groups=groups,
                group_bounds=group_bounds,
            )
            # without group floors that cannot be met (the optimiser reports those)
            with contextlib.suppress(InfeasibleError):
                reached = _highest_return([1.0] * len(names), limits, (), names).objective
                assert reached is not None
                total = reached
        return total if total < self._gross - 1e-12 else self._gross

    def _present_groups(
        self, names: Sequence[str]
    ) -> tuple[
        dict[str, Sequence[str | int]] | None, dict[str, tuple[float | None, float | None]] | None
    ]:
        """The groups and their bounds restricted to the symbols that have enough history at
        this rebalance; ``(None, None)`` when no group keeps a member."""
        if self._groups is None or self._group_bounds is None:
            return None, None
        present = set(names)
        groups: dict[str, Sequence[str | int]] = {}
        bounds: dict[str, tuple[float | None, float | None]] = {}
        for gname, members in self._groups.items():
            kept = [s for s in members if s in present]
            if kept:
                groups[gname] = kept
                lo, hi = self._group_bounds[gname]
                bounds[gname] = (lo, hi)
        return (groups, bounds) if groups else (None, None)

    def _rebalance_discrete(self, ctx: Context, weights: dict[str, float]) -> None:
        """Whole-lot targets: allocate current equity over ``weights`` with the instruments'
        lot sizes and prices, then order the share targets (held symbols not targeted close)."""
        prices: dict[str, Decimal] = {}
        lots: dict[str, int] = {}
        usable: dict[str, float] = {}
        for symbol, weight in weights.items():
            price = ctx.price(symbol)
            if price is None or weight <= 0:
                continue
            instrument = ctx.instruments[symbol]
            prices[symbol] = price * instrument.multiplier
            lots[symbol] = max(int(instrument.lot_size), 1)
            usable[symbol] = weight
        total = sum(usable.values())
        if total > 1.0:
            usable = {s: w / total for s, w in usable.items()}
        result = discrete_allocation(
            usable, prices, ctx.portfolio.equity, lots, self._discrete_method
        )
        held = {p.symbol for p in ctx.portfolio.positions}
        for symbol in sorted(set(result.shares) | held):
            ctx.order_target_quantity(symbol, Decimal(result.shares.get(symbol, 0)))
