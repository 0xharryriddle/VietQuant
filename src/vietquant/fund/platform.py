"""Multi-manager pod platform simulator.

A *pod* is a portfolio manager with a capital allocation and a return stream.  The platform
allocates firm capital across pods, applies a drawdown ladder (stop rules), scales the book to a
firm volatility target, pays PMs a share of positive P&L, passes costs through, nets positions
across pods and monitors factor exposure.

Conventions
-----------
* A pod return series is a list of simple periodic returns **per unit of capital the pod is
  allocated** (so ``0.01`` earns 1 % of whatever capital it holds that period).  Dollar P&L of
  pod ``i`` in period ``t`` is ``capital[i][t] * r[i][t]``.
* Money here is ``float`` (a simulator, not the books).  Fund accounting with ``Decimal`` NAV
  lives in :mod:`vietquant.fund.accounting`.
* Firm P&L is measured on the **initial total capital** with no reinvestment (fixed capital
  base), so returns are additive across pods and periods.
* Causality: every allocation weight, ladder state, leverage and factor exposure used in period
  ``t`` is a function of data **strictly before** ``t`` (the pod return of ``t`` is earned with
  capital decided at the start of ``t``).  Whole-sample estimates are labelled look-ahead.

Sources
-------
* Drawdown ladder defaults: Wall Street Journal, "The Giant Hedge Fund That Hates Risk and Still
  Wins" (2024), as restated by Business Insider (Oct 2024): a PM allocated $1bn can lose about
  $50m before buying power is cut in half and a further $25m before dismissal.  That is 5 % and
  7.5 % of the original allocation.  Press-reported, not contractual: every threshold, the
  measurement base and the peak definition are parameters.
* Diversification closed forms: for ``N`` pods of equal volatility ``sigma`` and mean pairwise
  correlation ``rho``, ``sigma_firm = sigma * sqrt((1 + (N-1) rho) / N)`` (variance of an equal
  weighted average of equicorrelated variables), Sharpe uplift
  ``SR_firm / SR_pod = sqrt(N / (1 + (N-1) rho))`` at equal mean per pod, and the leverage to a
  firm target is ``target / sigma_firm``.
* Factor-neutral pods and a centre book that nets and hedges: modelled from public descriptions
  of multi-manager platforms; no firm's actual limits are implied.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from vietquant.analytics import sharpe_ratio
from vietquant.portfolio import fit_factor_model

_EPS = 1e-12


# --------------------------------------------------------------------------------------------
# Pods
# --------------------------------------------------------------------------------------------


def _finite_series(values: Sequence[float], field_name: str) -> tuple[float, ...]:
    out = tuple(float(v) for v in values)
    for i, v in enumerate(out):
        if not math.isfinite(v):
            raise ValueError(f"{field_name}[{i}] must be finite, got {v!r}")
    return out


@dataclass(frozen=True)
class Pod:
    """One portfolio manager.

    ``returns``: simple periodic returns per unit of allocated capital, or a
    :class:`~vietquant.backtest.engine.BacktestResult` (its :meth:`returns` are used, with
    ``timestamps[1:]`` and the weights held into each return period as ``positions``).
    ``capital``: initial allocation in money units (> 0), also the base of the original-capital
    stop rules.  ``risk_budget``: relative risk weight for the ``risk_budget`` allocation rule
    (``None`` = 1).  ``positions``: optional per-period position weights as a fraction of the
    pod's capital (``positions[t]`` is held *during* return period ``t``), used for netting.
    """

    name: str
    returns: Any
    capital: float
    risk_budget: float | None = None
    positions: Any = None
    timestamps: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a nonempty string")
        returns, positions, stamps = self.returns, self.positions, self.timestamps
        if hasattr(returns, "equity") and hasattr(returns, "returns"):
            res = returns
            returns = res.returns()
            if stamps is None:
                stamps = res.timestamps[1:]
            if positions is None and len(res.weights) == len(res.equity):
                positions = res.weights[:-1]
        returns = _finite_series(returns, "returns")
        if not returns:
            raise ValueError("returns must not be empty")
        if not math.isfinite(self.capital) or self.capital <= 0:
            raise ValueError(f"capital must be positive, got {self.capital!r}")
        if self.risk_budget is not None and not (
            math.isfinite(self.risk_budget) and self.risk_budget > 0
        ):
            raise ValueError(f"risk_budget must be positive, got {self.risk_budget!r}")
        if positions is not None:
            positions = tuple({str(k): float(v) for k, v in p.items()} for p in positions)
            if len(positions) != len(returns):
                raise ValueError(
                    f"positions has {len(positions)} periods, returns has {len(returns)}"
                )
        if stamps is not None:
            stamps = tuple(stamps)
            if len(stamps) != len(returns):
                raise ValueError(f"timestamps has {len(stamps)} values, returns {len(returns)}")
        object.__setattr__(self, "returns", returns)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "timestamps", stamps)


def pods_from_stack(
    multi: Any,
    capital: float | Mapping[str, float],
    risk_budget: Mapping[str, float] | None = None,
    *,
    with_positions: bool = True,
) -> list[Pod]:
    """Build pods from a :func:`vietquant.backtest.compose.stack` result.

    Each strategy of the stack becomes a pod; ``capital`` is one number for all or a mapping.
    Pod returns are ``multi.returns[name]`` on ``multi.timestamps[1:]``.  With
    ``with_positions`` the weights each result held at the start of every return period are
    attached (carried forward when an ``outer`` stack has a gap); an unknown weight is ``{}``.
    """
    pods: list[Pod] = []
    stamps = multi.timestamps
    for name in multi.names:
        cap = capital[name] if isinstance(capital, Mapping) else capital
        positions = None
        if with_positions:
            res = multi.results[name]
            by_ts = {t: dict(w) for t, w in zip(res.timestamps, res.weights, strict=True)}
            last: dict[str, float] = {}
            positions = []
            for t in stamps[:-1]:
                last = by_ts.get(t, last)
                positions.append(last)
        budget = None if risk_budget is None else risk_budget.get(name)
        pods.append(Pod(name, multi.returns[name], cap, budget, positions, tuple(stamps[1:])))
    return pods


def _check_pods(pods: Sequence[Pod]) -> int:
    if not pods:
        raise ValueError("pods must not be empty")
    names = [p.name for p in pods]
    if len(set(names)) != len(names):
        raise ValueError("pods must have distinct names")
    n = len(pods[0].returns)
    for p in pods:
        if len(p.returns) != n:
            raise ValueError(f"pod {p.name!r} has {len(p.returns)} returns, expected {n}")
    return n


# --------------------------------------------------------------------------------------------
# Drawdown ladder
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LadderRule:
    """Drawdown ladder (stop rule) parameters.

    Defaults are the press-reported Millennium-style ladder: cut capital by half once the pod has
    lost 5 % of its original allocation, terminate at 7.5 % cumulative.

    * ``cut_loss`` / ``terminate_loss``: loss thresholds as fractions of the base ``D``.
    * ``cut_factor``: capital multiplier after the cut (0 < f < 1).
    * ``basis``: ``"original"`` measures cumulative loss from the reference peak against the
      original allocation ``K0``; ``"current"`` measures against the *current* (cut) capital and
      restarts the reference peak at the cut, so the terminate threshold becomes a further
      ``terminate_loss`` of the reduced capital.
    * ``peak``: ``"all_time"`` reference is the highest cumulative P&L ever (since inception or
      the last reset); ``"rolling"`` uses the highest over the last ``window`` periods.
    * ``capital_base``: ``"deployed"`` (default) measures losses against the capital the pod
      actually trades (allocation weight × total × firm leverage, before the ladder multiplier):
      the P&L fed to the ladder is rescaled so a loss of ``x`` % of deployed capital counts as
      ``x`` % of ``K0``.  ``"nominal"`` compares raw dollar losses with ``Pod.capital`` even if
      the pod trades more or less than that.  Identical for fixed allocation and leverage 1.
    * ``reinstate_gain``: a cut pod regains full capital after earning this fraction of ``K0``
      since the cut (``None`` = never).
    * ``restart_after``: a terminated seat is refilled after this many periods at
      ``restart_multiplier`` (default ``cut_factor``) of capital with a fresh reference peak
      (``None`` = terminated for good).
    """

    cut_loss: float = 0.05
    terminate_loss: float = 0.075
    cut_factor: float = 0.5
    basis: str = "original"
    peak: str = "all_time"
    window: int | None = None
    capital_base: str = "deployed"
    reinstate_gain: float | None = None
    restart_after: int | None = None
    restart_multiplier: float | None = None

    def __post_init__(self) -> None:
        if not 0 < self.cut_loss < self.terminate_loss:
            raise ValueError("need 0 < cut_loss < terminate_loss")
        if not 0 < self.cut_factor < 1:
            raise ValueError("cut_factor must be in (0, 1)")
        if self.capital_base not in ("deployed", "nominal"):
            raise ValueError("capital_base must be 'deployed' or 'nominal'")
        if self.basis not in ("original", "current"):
            raise ValueError("basis must be 'original' or 'current'")
        if self.peak not in ("all_time", "rolling"):
            raise ValueError("peak must be 'all_time' or 'rolling'")
        if self.peak == "rolling" and (self.window is None or self.window < 1):
            raise ValueError("window must be a positive int when peak='rolling'")
        if self.reinstate_gain is not None and self.reinstate_gain <= 0:
            raise ValueError("reinstate_gain must be positive")
        if self.restart_after is not None and self.restart_after < 1:
            raise ValueError("restart_after must be a positive int")
        if self.restart_multiplier is not None and not 0 < self.restart_multiplier <= 1:
            raise ValueError("restart_multiplier must be in (0, 1]")


@dataclass(frozen=True)
class LadderEvent:
    """A ladder transition after period ``index`` (applies from ``index + 1``)."""

    index: int
    kind: str  # "cut" | "terminate" | "reinstate" | "restart"
    capital_multiplier: float


class Ladder:
    """Stateful ladder for one pod.  Feed dollar P&L of each period to :meth:`step`.

    ``multiplier`` is the capital multiplier for the *next* period (1 full, ``cut_factor`` cut,
    0 terminated).  Uses only the P&L fed so far, so it is causal by construction.
    """

    def __init__(self, rule: LadderRule, capital: float):
        if capital <= 0:
            raise ValueError("capital must be positive")
        self.rule = rule
        self.k0 = float(capital)
        self.stage = 0
        self.multiplier = 1.0
        self.pnl = 0.0
        self.events: list[LadderEvent] = []
        self._index = -1
        self._hist = [0.0]
        self._peak = 0.0
        self._cut_pnl = 0.0
        self._idle = 0

    def _reset_reference(self) -> None:
        self._hist = [self.pnl]
        self._peak = self.pnl

    def _reference(self) -> float:
        rule = self.rule
        if rule.peak == "rolling":
            assert rule.window is not None
            return max(self._hist[-(rule.window + 1) :])
        return self._peak

    def _event(self, kind: str) -> None:
        self.events.append(LadderEvent(self._index, kind, self.multiplier))

    def step(self, pnl: float) -> float:
        """Book one period of dollar P&L; return the capital multiplier for the next period."""
        if not math.isfinite(pnl):
            raise ValueError("pnl must be finite")
        rule = self.rule
        self._index += 1
        self.pnl += pnl
        self._hist.append(self.pnl)
        self._peak = max(self._peak, self.pnl)
        if self.stage == 2:
            self._idle += 1
            if rule.restart_after is not None and self._idle >= rule.restart_after:
                self.stage = 1
                self.multiplier = (
                    rule.cut_factor if rule.restart_multiplier is None else rule.restart_multiplier
                )
                self._cut_pnl = self.pnl
                self._reset_reference()
                self._event("restart")
            return self.multiplier
        loss = self._reference() - self.pnl
        base = self.k0 if rule.basis == "original" else self.k0 * self.multiplier
        slack = 1.0 - 1e-12
        if loss >= rule.terminate_loss * base * slack:
            self.stage, self.multiplier, self._idle = 2, 0.0, 0
            self._event("terminate")
        elif self.stage == 0 and loss >= rule.cut_loss * base * slack:
            self.stage, self.multiplier = 1, rule.cut_factor
            self._cut_pnl = self.pnl
            if rule.basis == "current":
                self._reset_reference()
            self._event("cut")
        elif (
            self.stage == 1
            and rule.reinstate_gain is not None
            and self.pnl - self._cut_pnl >= rule.reinstate_gain * self.k0 * slack
        ):
            self.stage, self.multiplier = 0, 1.0
            if rule.basis == "current":
                self._reset_reference()
            self._event("reinstate")
        return self.multiplier

    @property
    def capital(self) -> float:
        """Current dollar capital ``K0 * multiplier``."""
        return self.k0 * self.multiplier


@dataclass(frozen=True)
class LadderPath:
    """Result of :func:`ladder_path`: ``multiplier[t]`` is the state after ``t`` periods."""

    multiplier: tuple[float, ...]
    capital: tuple[float, ...]
    cumulative_pnl: tuple[float, ...]
    events: tuple[LadderEvent, ...]


def ladder_path(pnl: Sequence[float], capital: float, rule: LadderRule | None = None) -> LadderPath:
    """Run a ladder over a list of dollar P&L per period.

    ``pnl`` is taken as given (it is *not* rescaled when capital is cut), so this reproduces a
    cumulative-loss table such as: ``capital`` 1000, losses 30 → full; cumulative 50 → capital
    500; cumulative 75 → terminated.  ``multiplier[0]`` is 1; ``multiplier[t]`` is the state after
    ``pnl[:t]`` (so there are ``len(pnl) + 1`` entries).
    """
    ladder = Ladder(rule or LadderRule(), capital)
    mult = [1.0]
    cum: list[float] = []
    for x in pnl:
        mult.append(ladder.step(x))
        cum.append(ladder.pnl)
    return LadderPath(
        tuple(mult),
        tuple(capital * m for m in mult),
        tuple(cum),
        tuple(ladder.events),
    )


# --------------------------------------------------------------------------------------------
# Allocation rules
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AllocationRule:
    """Capital allocation across pods; weights sum to 1 and use trailing data only.

    ``kind``:
    * ``"fixed"``: proportional to ``Pod.capital``.
    * ``"equal"``: ``1/N``.
    * ``"inverse_vol"``: ``w_i ∝ 1 / sigma_i`` (trailing ``window`` periods before ``t``).
    * ``"risk_budget"``: ``w_i ∝ budget_i / sigma_i`` (``Pod.risk_budget``, default 1); each pod's
      standalone risk then matches its budget share.  Ignores correlation.
    * ``"performance"``: ``w_i ∝ base_i * (perf_floor + max(SR_i, 0))`` with ``SR_i`` the
      annualised trailing Sharpe ratio and ``base`` the fixed weights.
    Until ``min_obs`` returns exist, the fixed (capital) weights are used.  ``max_weight`` caps
    every weight (excess redistributed pro rata to uncapped pods; needs ``max_weight * N >= 1``).
    """

    kind: str = "fixed"
    window: int = 60
    min_obs: int = 20
    max_weight: float | None = None
    perf_floor: float = 0.5
    periods_per_year: int = 252

    def __post_init__(self) -> None:
        if self.kind not in ("fixed", "equal", "inverse_vol", "risk_budget", "performance"):
            raise ValueError(f"unknown allocation kind {self.kind!r}")
        if self.window < 2:
            raise ValueError("window must be at least 2")
        if not 2 <= self.min_obs <= self.window:
            raise ValueError("min_obs must be in [2, window]")
        if self.max_weight is not None and not 0 < self.max_weight <= 1:
            raise ValueError("max_weight must be in (0, 1]")
        if self.perf_floor < 0:
            raise ValueError("perf_floor must be non-negative")
        if self.periods_per_year < 1:
            raise ValueError("periods_per_year must be positive")


def _cap_weights(w: list[float], cap: float | None) -> list[float]:
    if cap is None:
        return w
    n = len(w)
    if cap * n < 1 - 1e-12:
        raise ValueError(f"max_weight {cap} is infeasible for {n} pods")
    w = list(w)
    fixed = [False] * n
    for _ in range(n):
        over = [i for i in range(n) if not fixed[i] and w[i] > cap + _EPS]
        if not over:
            break
        for i in over:
            w[i] = cap
            fixed[i] = True
        free = [i for i in range(n) if not fixed[i]]
        room = 1.0 - cap * sum(fixed)
        mass = sum(w[i] for i in free)
        if not free:
            break
        for i in free:
            w[i] = room * (w[i] / mass if mass > 0 else 1.0 / len(free))
    return w


def _std(xs: Sequence[float]) -> float:
    m = math.fsum(xs) / len(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def allocation_weights(
    pods: Sequence[Pod], t: int, rule: AllocationRule | None = None
) -> dict[str, float]:
    """Weights for period ``t`` using pod returns at indices ``< t`` only (causal)."""
    rule = rule or AllocationRule()
    _check_pods(pods)
    total = sum(p.capital for p in pods)
    base = [p.capital / total for p in pods]
    if rule.kind == "fixed":
        raw = base
    elif rule.kind == "equal":
        raw = [1.0 / len(pods)] * len(pods)
    else:
        lo = max(0, t - rule.window)
        hist = [p.returns[lo:t] for p in pods]
        if t < rule.min_obs:
            raw = base
        else:
            vols = [max(_std(h), _EPS) for h in hist]
            if rule.kind == "inverse_vol":
                score = [1.0 / v for v in vols]
            elif rule.kind == "risk_budget":
                score = [(p.risk_budget or 1.0) / v for p, v in zip(pods, vols, strict=True)]
            else:
                ann = math.sqrt(rule.periods_per_year)
                score = [
                    b * (rule.perf_floor + max(math.fsum(h) / len(h) / v * ann, 0.0))
                    for b, h, v in zip(base, hist, vols, strict=True)
                ]
                if sum(score) <= 0:
                    score = base
            s = sum(score)
            raw = [x / s for x in score]
    capped = _cap_weights(list(raw), rule.max_weight)
    return {p.name: w for p, w in zip(pods, capped, strict=True)}


# --------------------------------------------------------------------------------------------
# Firm-level controls, costs, factor policy
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VolTarget:
    """Firm vol targeting: ``leverage_t = clip(target / sigma_hat, min_leverage, max_leverage)``.

    ``target`` is annualised volatility of firm return on initial capital; ``sigma_hat`` is the
    annualised sample std of the unlevered firm return over the last ``window`` periods before
    ``t`` (needs ``min_obs``, otherwise ``initial_leverage``).
    """

    target: float
    window: int = 60
    min_obs: int = 20
    max_leverage: float = 5.0
    min_leverage: float = 0.0
    initial_leverage: float = 1.0

    def __post_init__(self) -> None:
        if self.target <= 0:
            raise ValueError("target must be positive")
        if self.window < 2 or not 2 <= self.min_obs <= self.window:
            raise ValueError("need window >= 2 and 2 <= min_obs <= window")
        if not 0 <= self.min_leverage <= self.max_leverage:
            raise ValueError("need 0 <= min_leverage <= max_leverage")


@dataclass(frozen=True)
class PlatformCosts:
    """PM payout and pass-through cost.

    * ``payout_rate``: share of each pod's **positive** net P&L over a payout block paid to the
      PM.  Pods with a negative block pay nothing and the firm never claws back, so the firm can
      lose while paying out (netting risk).  ``payout_carry_losses`` carries a negative block
      into the next one instead.
    * ``payout_period``: periods per payout block (252 ≈ annual); a final short block is paid at
      the end of the sample.
    * ``pass_through_bps``: annual cost in bps of the pod's effective capital (PM salary, data,
      technology), charged to investors each period.
    * ``ladder_net_of_costs``: feed ladders P&L net of the pass-through cost.
    """

    payout_rate: float = 0.0
    payout_period: int = 252
    payout_carry_losses: bool = False
    pass_through_bps: float = 0.0
    ladder_net_of_costs: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.payout_rate <= 1:
            raise ValueError("payout_rate must be in [0, 1]")
        if self.payout_period < 1:
            raise ValueError("payout_period must be a positive int")
        if self.pass_through_bps < 0:
            raise ValueError("pass_through_bps must be non-negative")


@dataclass(frozen=True)
class FactorPolicy:
    """Factor-neutrality monitoring for pods.

    Exposures of each pod are re-estimated (OLS with intercept via
    :func:`vietquant.portfolio.fit_factor_model`) every ``refit_every`` periods from the trailing
    ``window`` periods before ``t``.  Period-``t`` factor return ``sum_k beta_k f_kt`` is the
    factor P&L; the rest is residual (alpha).

    * ``limits``: per-factor ``|beta|`` limit (missing factor = unlimited); breaches are reported.
    * ``charge_back``: pod payout is computed on residual P&L (the PM is not paid for factor beta).
    * ``hedge_excess``: the centre book hedges exposure above a limit, removing its factor P&L
      from the pod at cost ``hedge_cost_bps`` of hedged notional per period.
    """

    window: int = 60
    min_obs: int | None = None
    refit_every: int = 1
    limits: Mapping[str, float] | None = None
    charge_back: bool = True
    hedge_excess: bool = False
    hedge_cost_bps: float = 0.0

    def __post_init__(self) -> None:
        if self.window < 3:
            raise ValueError("window must be at least 3")
        if self.min_obs is not None and not 3 <= self.min_obs <= self.window:
            raise ValueError("min_obs must be in [3, window]")
        if self.refit_every < 1:
            raise ValueError("refit_every must be a positive int")
        if self.hedge_cost_bps < 0:
            raise ValueError("hedge_cost_bps must be non-negative")
        for k, v in (self.limits or {}).items():
            if v < 0:
                raise ValueError(f"limits[{k!r}] must be non-negative")


@dataclass(frozen=True)
class FactorMonitor:
    """Per-pod factor decomposition.  ``exposures[factor][t]`` is ``None`` before ``min_obs``."""

    factors: tuple[str, ...]
    exposures: dict[str, tuple[float | None, ...]]
    factor_return: tuple[float, ...]
    residual_return: tuple[float, ...]
    breaches: dict[str, tuple[int, ...]]


def factor_monitor(
    returns: Sequence[float],
    factors: Mapping[str, Sequence[float]],
    *,
    window: int = 60,
    min_obs: int | None = None,
    refit_every: int = 1,
    limits: Mapping[str, float] | None = None,
) -> FactorMonitor:
    """Rolling, causal factor exposures of one return series.

    Exposures used at ``t`` are fitted on ``[t - window, t)``; the factor return at ``t`` is
    ``sum_k beta_k f_kt`` and the residual ``r_t - factor_return_t`` (zero factor part until
    ``min_obs`` observations exist; ``min_obs`` defaults to ``max(10, 2*(k+1))``).  The intercept
    is estimated but not subtracted.  ``breaches[factor]`` lists the periods with
    ``|beta| > limit``.
    """
    names = tuple(factors)
    if not names:
        raise ValueError("factors must not be empty")
    r = _finite_series(returns, "returns")
    f = {k: _finite_series(v, f"factors[{k!r}]") for k, v in factors.items()}
    for k, v in f.items():
        if len(v) != len(r):
            raise ValueError(f"factors[{k!r}] has {len(v)} values, returns has {len(r)}")
    if window < 3 or refit_every < 1:
        raise ValueError("need window >= 3 and refit_every >= 1")
    need = max(10, 2 * (len(names) + 1)) if min_obs is None else min_obs
    need = min(max(need, len(names) + 2), window)
    exp: dict[str, list[float | None]] = {k: [] for k in names}
    fret: list[float] = []
    beta: list[float] | None = None
    for t in range(len(r)):
        if t >= need and ((t - need) % refit_every == 0 or beta is None):
            lo = max(0, t - window)
            try:
                model = fit_factor_model({"y": r[lo:t]}, {k: f[k][lo:t] for k in names})
                beta = list(model.exposures[0])
            except ValueError:
                pass  # collinear / constant window: keep the previous exposures
        if beta is None:
            for k in names:
                exp[k].append(None)
            fret.append(0.0)
        else:
            for k, b in zip(names, beta, strict=True):
                exp[k].append(b)
            fret.append(math.fsum(b * f[k][t] for k, b in zip(names, beta, strict=True)))
    lim = dict(limits or {})
    breaches = {
        k: tuple(
            t for t, b in enumerate(exp[k]) if b is not None and k in lim and abs(b) > lim[k] + _EPS
        )
        for k in names
    }
    return FactorMonitor(
        names,
        {k: tuple(v) for k, v in exp.items()},
        tuple(fret),
        tuple(x - y for x, y in zip(r, fret, strict=True)),
        breaches,
    )


# --------------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PerfStats:
    """Fixed-capital-base performance: ``ann_return = mean * ppy`` (arithmetic)."""

    ann_return: float
    ann_vol: float
    sharpe: float | None
    max_drawdown: float
    worst_period: float
    total_pnl: float


def perf_stats(pnl: Sequence[float], base: float, periods_per_year: int = 252) -> PerfStats:
    """Statistics of dollar P&L ``pnl`` per period on a fixed ``base`` capital.

    ``max_drawdown`` is the deepest fall of cumulative P&L below its running peak (the peak
    starts at 0), divided by ``base`` (non-positive).  It is *not* relative to peak equity:
    +50 then -30 on a base of 100 gives -0.30.
    """
    if not pnl:
        raise ValueError("pnl must not be empty")
    if base <= 0:
        raise ValueError("base must be positive")
    rets = [x / base for x in pnl]
    mean = math.fsum(rets) / len(rets)
    vol = _std(rets) * math.sqrt(periods_per_year) if len(rets) > 1 else 0.0
    depth, peak = 0.0, 0.0
    for c in _cumsum(rets):
        peak = max(peak, c)
        depth = min(depth, c - peak)
    return PerfStats(
        mean * periods_per_year,
        vol,
        sharpe_ratio(rets, periods_per_year) if len(rets) > 1 else None,
        depth,
        min(rets),
        math.fsum(pnl),
    )


def _cumsum(xs: Sequence[float]) -> list[float]:
    out, acc = [], 0.0
    for x in xs:
        acc += x
        out.append(acc)
    return out


@dataclass(frozen=True)
class PlatformResult:
    """Simulation output.  All series are indexed by period; money in the pods' capital units.

    ``capital[name][t]`` is the pod's effective capital in period ``t`` (allocation weight ×
    total × ladder multiplier × leverage).  ``pod_pnl`` is gross of cost and payout;
    ``pod_net_pnl = pod_pnl - pass_through - payout`` is what the firm keeps from the pod.
    """

    names: tuple[str, ...]
    total_capital: float
    periods_per_year: int
    weights: dict[str, tuple[float, ...]]
    multiplier: dict[str, tuple[float, ...]]
    capital: dict[str, tuple[float, ...]]
    leverage: tuple[float, ...]
    pod_pnl: dict[str, tuple[float, ...]]
    factor_pnl: dict[str, tuple[float, ...]]
    pass_through: dict[str, tuple[float, ...]]
    payout: dict[str, tuple[float, ...]]
    pod_net_pnl: dict[str, tuple[float, ...]]
    events: dict[str, tuple[LadderEvent, ...]]
    breaches: dict[str, dict[str, tuple[int, ...]]] = field(default_factory=dict)
    initial_capital: dict[str, float] = field(default_factory=dict)

    @property
    def firm_gross_pnl(self) -> tuple[float, ...]:
        """Sum of pod P&L (before pass-through cost and payouts)."""
        return tuple(math.fsum(self.pod_pnl[n][t] for n in self.names) for t in self._range)

    @property
    def firm_net_pnl(self) -> tuple[float, ...]:
        """Investor P&L: pod P&L less pass-through cost and PM payouts."""
        return tuple(math.fsum(self.pod_net_pnl[n][t] for n in self.names) for t in self._range)

    @property
    def _range(self) -> range:
        return range(len(self.leverage))

    @property
    def firm_returns(self) -> tuple[float, ...]:
        """Net firm return per period on initial total capital."""
        return tuple(x / self.total_capital for x in self.firm_net_pnl)

    def stats(self) -> dict[str, PerfStats]:
        """Net-of-cost statistics for each pod (on its initial capital) and for ``"FIRM"``."""
        out = {
            n: perf_stats(self.pod_net_pnl[n], self.initial_capital[n], self.periods_per_year)
            for n in self.names
        }
        out["FIRM"] = perf_stats(self.firm_net_pnl, self.total_capital, self.periods_per_year)
        return out

    def gross_stats(self) -> dict[str, PerfStats]:
        """As :meth:`stats` but on gross pod P&L (before pass-through cost and payouts)."""
        out = {
            n: perf_stats(self.pod_pnl[n], self.initial_capital[n], self.periods_per_year)
            for n in self.names
        }
        out["FIRM"] = perf_stats(self.firm_gross_pnl, self.total_capital, self.periods_per_year)
        return out

    def netting(self, pods: Sequence[Pod], cost_bps: float) -> NettingResult:
        """Net ``pods`` at this run's effective capitals (see :func:`net_positions`)."""
        return net_positions(pods, self.capital, cost_bps)


def simulate_platform(
    pods: Sequence[Pod],
    *,
    allocation: AllocationRule | None = None,
    ladder: LadderRule | None = LadderRule(),
    vol_target: VolTarget | None = None,
    costs: PlatformCosts | None = None,
    factors: Mapping[str, Sequence[float]] | None = None,
    factor_policy: FactorPolicy | None = None,
    periods_per_year: int = 252,
) -> PlatformResult:
    """Run the platform over the pods' common history.

    Per period ``t`` (all decisions use data before ``t``): allocation weights
    (:func:`allocation_weights`) × total initial capital × ladder multiplier × firm leverage give
    each pod's capital; pod P&L is ``capital * r_t``; the ladder sees the pod's dollar P&L and sets
    the next multiplier.  ``ladder=None`` disables stops.  ``vol_target`` sets firm leverage from
    the trailing unlevered firm return.  ``costs`` applies pass-through and PM payout (a share of
    positive block P&L, never clawed back).  ``factors`` (``name -> returns`` aligned with the
    pods) with ``factor_policy`` monitors exposure; without a policy the default
    :class:`FactorPolicy` is used.  Pod P&L is on the fixed initial capital base (no compounding).
    """
    n = _check_pods(pods)
    rule = allocation or AllocationRule()
    cost = costs or PlatformCosts()
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be positive")
    total = sum(p.capital for p in pods)
    names = tuple(p.name for p in pods)
    monitors: dict[str, FactorMonitor] = {}
    policy = factor_policy
    if factors is not None:
        policy = policy or FactorPolicy()
        for p in pods:
            monitors[p.name] = factor_monitor(
                p.returns,
                factors,
                window=policy.window,
                min_obs=policy.min_obs,
                refit_every=policy.refit_every,
                limits=policy.limits,
            )
    elif factor_policy is not None:
        raise ValueError("factor_policy needs factors")
    ladders = {p.name: Ladder(ladder, p.capital) for p in pods} if ladder else {}
    pt_rate = cost.pass_through_bps / 1e4 / periods_per_year
    series: dict[str, dict[str, list[float]]] = {
        key: {nm: [] for nm in names} for key in ("w", "m", "cap", "pnl", "fac", "pt", "pay", "net")
    }
    leverage: list[float] = []
    unlevered: list[float] = []
    block_net = {nm: 0.0 for nm in names}
    block_base = {nm: 0.0 for nm in names}
    for t in range(n):
        weights = allocation_weights(pods, t, rule)
        lev = 1.0
        if vol_target is not None:
            lev = vol_target.initial_leverage
            hist = unlevered[max(0, t - vol_target.window) : t]
            if len(hist) >= vol_target.min_obs:
                sigma = _std(hist) * math.sqrt(periods_per_year)
                lev = vol_target.max_leverage if sigma <= _EPS else vol_target.target / sigma
                lev = min(vol_target.max_leverage, max(vol_target.min_leverage, lev))
        leverage.append(lev)
        unlev_pnl = 0.0
        for p in pods:
            nm = p.name
            m = ladders[nm].multiplier if ladders else 1.0
            base_cap = weights[nm] * total * m
            cap = base_cap * lev
            r = p.returns[t]
            pnl = cap * r
            unlev_pnl += base_cap * r
            fpnl = 0.0
            if nm in monitors and policy is not None:
                mon = monitors[nm]
                fpnl = cap * mon.factor_return[t]
                if policy.hedge_excess and policy.limits:
                    hedge_pnl = 0.0
                    hedged = 0.0
                    for k in mon.factors:
                        b = mon.exposures[k][t]
                        lim = policy.limits.get(k)
                        if b is None or lim is None or abs(b) <= lim:
                            continue
                        excess = b - math.copysign(lim, b)
                        hedge_pnl -= excess * factors[k][t]  # type: ignore[index]
                        hedged += abs(excess)
                    pnl += cap * hedge_pnl - cap * hedged * policy.hedge_cost_bps / 1e4
                    fpnl += cap * hedge_pnl
            pt = pt_rate * cap
            series["w"][nm].append(weights[nm])
            series["m"][nm].append(m)
            series["cap"][nm].append(cap)
            series["pnl"][nm].append(pnl)
            series["fac"][nm].append(fpnl)
            series["pt"][nm].append(pt)
            charged = fpnl if policy is not None and policy.charge_back else 0.0
            block_net[nm] += pnl - charged - pt
            block_base[nm] += pnl - pt
            if ladders:
                seen = pnl - pt if cost.ladder_net_of_costs else pnl
                if ladder is not None and ladder.capital_base == "deployed":
                    ref = weights[nm] * total * lev  # capital deployed at full multiplier
                    seen = seen * p.capital / ref if ref > 0 else 0.0
                ladders[nm].step(seen)
        unlevered.append(unlev_pnl / total)
        end_of_block = (t + 1) % cost.payout_period == 0 or t == n - 1
        for nm in names:
            pay = 0.0
            if end_of_block and cost.payout_rate > 0:
                pay = cost.payout_rate * max(0.0, block_net[nm])
                if cost.payout_carry_losses:
                    block_net[nm] = min(0.0, block_net[nm])
                else:
                    block_net[nm] = 0.0
            elif end_of_block:
                block_net[nm] = 0.0
            series["pay"][nm].append(pay)
            series["net"][nm].append(series["pnl"][nm][t] - series["pt"][nm][t] - pay)
    return PlatformResult(
        names=names,
        total_capital=total,
        periods_per_year=periods_per_year,
        weights={k: tuple(v) for k, v in series["w"].items()},
        multiplier={k: tuple(v) for k, v in series["m"].items()},
        capital={k: tuple(v) for k, v in series["cap"].items()},
        leverage=tuple(leverage),
        pod_pnl={k: tuple(v) for k, v in series["pnl"].items()},
        factor_pnl={k: tuple(v) for k, v in series["fac"].items()},
        pass_through={k: tuple(v) for k, v in series["pt"].items()},
        payout={k: tuple(v) for k, v in series["pay"].items()},
        pod_net_pnl={k: tuple(v) for k, v in series["net"].items()},
        events={nm: tuple(ladders[nm].events) if ladders else () for nm in names},
        breaches={nm: monitors[nm].breaches for nm in monitors},
        initial_capital={p.name: p.capital for p in pods},
    )


@dataclass(frozen=True)
class StopComparison:
    """Same platform with and without the ladder."""

    with_stops: PlatformResult
    without_stops: PlatformResult

    def table(self, gross: bool = False) -> dict[str, tuple[PerfStats, PerfStats]]:
        """``name -> (stats with stops, stats without stops)`` including ``"FIRM"``."""
        a = self.with_stops.gross_stats() if gross else self.with_stops.stats()
        b = self.without_stops.gross_stats() if gross else self.without_stops.stats()
        return {k: (a[k], b[k]) for k in a}


def compare_stops(
    pods: Sequence[Pod], ladder: LadderRule | None = None, **kwargs: Any
) -> StopComparison:
    """Run :func:`simulate_platform` with ``ladder`` (default rule) and with ``ladder=None``.

    A stopped pod has truncated downside, which flatters pod and firm statistics measured only
    after stops; compare the two columns of :meth:`StopComparison.table`.
    """
    return StopComparison(
        simulate_platform(pods, ladder=ladder or LadderRule(), **kwargs),
        simulate_platform(pods, ladder=None, **kwargs),
    )


# --------------------------------------------------------------------------------------------
# Netting / centre book
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NettingResult:
    """Cross-pod position netting (all in money units; per period unless stated).

    * ``gross_exposure``: ``sum_i sum_s |cap_i w_is|``; ``net_exposure``:
      ``sum_s |sum_i cap_i w_is|``.
    * ``gross_trades`` / ``net_trades``: same on dollar position changes (including capital
      changes at constant weights) since the previous period (the
      first period builds from flat).  ``saved_trades = gross_trades - net_trades`` is traded
      notional internalised by crossing pods against each other.
    * ``saving[t] = saved_trades[t] * cost_bps / 1e4``; ``saving_bps`` is the total saving over
      the sample in bps of ``mean(sum_i cap_i)`` (the capital deployed), ``saving_bps_per_year`` the
      annualised equivalent.
    """

    gross_exposure: tuple[float, ...]
    net_exposure: tuple[float, ...]
    gross_trades: tuple[float, ...]
    net_trades: tuple[float, ...]
    saved_trades: tuple[float, ...]
    saving: tuple[float, ...]
    total_saving: float
    saving_bps: float
    saving_bps_per_year: float
    internalisation_ratio: float


def net_positions(
    pods: Sequence[Pod],
    capitals: Mapping[str, float | Sequence[float]],
    cost_bps: float,
    *,
    periods_per_year: int = 252,
) -> NettingResult:
    """Aggregate pod positions, net them by security and price the internalisation.

    ``capitals[name]`` is a constant or a per-period capital (e.g. ``PlatformResult.capital``);
    position dollars are ``capital * weight`` with weights as held during the period.  A trade is
    the change in dollar position ``cap_t w_t - cap_{t-1} w_{t-1}``, so a capital change (ladder
    cut, leverage, reallocation) with unchanged weights also counts as trading; price drift
    between rebalances is not modelled.
    ``cost_bps`` is the one-way cost per unit traded notional that crossing avoids.  Every pod
    needs ``positions``.
    """
    n = _check_pods(pods)
    if cost_bps < 0:
        raise ValueError("cost_bps must be non-negative")
    for p in pods:
        if p.positions is None:
            raise ValueError(f"pod {p.name!r} has no positions")
        if p.name not in capitals:
            raise ValueError(f"capitals is missing pod {p.name!r}")
    cap: dict[str, list[float]] = {}
    for p in pods:
        c = capitals[p.name]
        series = [float(c)] * n if isinstance(c, int | float) else [float(x) for x in c]
        if len(series) != n:
            raise ValueError(f"capitals[{p.name!r}] has {len(series)} values, expected {n}")
        if any(x < 0 for x in series):
            raise ValueError(f"capitals[{p.name!r}] must be non-negative")
        cap[p.name] = series
    gross_e, net_e, gross_t, net_t = [], [], [], []
    prev: dict[str, dict[str, float]] = {p.name: {} for p in pods}
    for t in range(n):
        agg: dict[str, float] = {}
        trade: dict[str, float] = {}
        ge = gt = 0.0
        for p in pods:
            cur = {s: cap[p.name][t] * w for s, w in p.positions[t].items()}
            ge += math.fsum(abs(v) for v in cur.values())
            for s in cur.keys() | prev[p.name].keys():
                d = cur.get(s, 0.0) - prev[p.name].get(s, 0.0)
                trade[s] = trade.get(s, 0.0) + d
                gt += abs(d)
            for s, v in cur.items():
                agg[s] = agg.get(s, 0.0) + v
            prev[p.name] = cur
        gross_e.append(ge)
        net_e.append(math.fsum(abs(v) for v in agg.values()))
        gross_t.append(gt)
        net_t.append(math.fsum(abs(v) for v in trade.values()))
    saved = [g - h for g, h in zip(gross_t, net_t, strict=True)]
    saving = [s * cost_bps / 1e4 for s in saved]
    mean_cap = math.fsum(sum(cap[p.name][t] for p in pods) for t in range(n)) / n
    total = math.fsum(saving)
    bps = total / mean_cap * 1e4 if mean_cap > 0 else 0.0
    gt_sum = math.fsum(gross_t)
    return NettingResult(
        tuple(gross_e),
        tuple(net_e),
        tuple(gross_t),
        tuple(net_t),
        tuple(saved),
        tuple(saving),
        total,
        bps,
        bps * periods_per_year / n,
        math.fsum(saved) / gt_sum if gt_sum > 0 else 0.0,
    )


# --------------------------------------------------------------------------------------------
# Diversification (closed forms and a simulation check)
# --------------------------------------------------------------------------------------------


def _check_equicorr(n: int, rho: float) -> None:
    if n < 1:
        raise ValueError("n must be at least 1")
    if n > 1 and not -1.0 / (n - 1) <= rho <= 1.0:
        raise ValueError(f"rho must be in [-1/(n-1), 1] for n={n}, got {rho!r}")


def equicorrelated_firm_vol(n: int, sigma: float, rho: float) -> float:
    """Volatility of the equal-weighted average of ``n`` pods with vol ``sigma`` and common
    pairwise correlation ``rho``: ``sigma * sqrt((1 + (n-1) rho) / n)`` (same units as sigma)."""
    _check_equicorr(n, rho)
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    return sigma * math.sqrt((1.0 + (n - 1) * rho) / n)


def sharpe_uplift(n: int, rho: float) -> float:
    """``SR_firm / SR_pod = sqrt(n / (1 + (n-1) rho))`` for equal mean, vol and correlation."""
    _check_equicorr(n, rho)
    return math.sqrt(n / (1.0 + (n - 1) * rho))


def leverage_to_target(sigma_firm: float, target: float) -> float:
    """Leverage ``target / sigma_firm`` that scales the firm to a volatility ``target``."""
    if sigma_firm <= 0 or target <= 0:
        raise ValueError("sigma_firm and target must be positive")
    return target / sigma_firm


def simulate_equicorrelated(
    n: int,
    sigma: float,
    rho: float,
    periods: int,
    seed: int,
    mu: float = 0.0,
) -> list[list[float]]:
    """``n`` return series of per-period mean ``mu`` and vol ``sigma`` with pairwise correlation
    ``rho >= 0`` from one common factor: ``r_i = mu + sigma (sqrt(rho) z + sqrt(1-rho) e_i)``."""
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    if n < 1 or periods < 1:
        raise ValueError("n and periods must be positive")
    rng = random.Random(seed)
    a, b = math.sqrt(rho), math.sqrt(1.0 - rho)
    out: list[list[float]] = [[] for _ in range(n)]
    for _ in range(periods):
        z = rng.gauss(0.0, 1.0)
        for row in out:
            row.append(mu + sigma * (a * z + b * rng.gauss(0.0, 1.0)))
    return out
