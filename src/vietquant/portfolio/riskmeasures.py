"""Risk measures on a return series or a scenario matrix, with subgradients and Euler contributions.

All measures are *risks*: larger means riskier, and a loss is ``-return``.  Series functions take
the portfolio's per-period returns; the scenario functions take weights ``w`` and a scenario matrix
``R[t][i]`` (rows are periods, columns assets) and evaluate the series ``r_t = R_t·w``.

=================  ==============================================================================
name               definition (``T`` scenarios, ``r̄`` the scenario mean)
=================  ==============================================================================
``variance``       ``Σ(r − r̄)²/(T − 1)``;  ``std`` its square root
``mad``            mean absolute deviation ``Σ|r − r̄|/T``
``semi_mad``       ``Σ max(r̄ − r, 0)/T`` (= ``mad/2``); ``flpm``: first lower partial moment about
                   ``target`` (default the mean)
``slpm``           ``sqrt(Σ max(target − r, 0)²/T)`` (downside deviation);
                   ``semi_variance`` is its square
``cvar``           Rockafellar–Uryasev expected shortfall at ``level`` (fractional tail weight;
                   :func:`vietquant.analytics.conditional_value_at_risk`)
``evar``           entropic VaR ``inf_{z>0} z·ln(mean(exp(−r/z))/(1 − level))``
``worst``          worst realisation ``−min r``
``gmd``            Gini mean difference, mean of ``|r_s − r_t|`` over pairs
``mdd``            maximum drawdown of the cumulative-return path ``C_t = Σ_{s≤t} r_s``
``add``            average drawdown;  ``cdar``: CVaR of the drawdown path;  ``ulcer``: root mean
                   square drawdown
=================  ==============================================================================

Drawdowns are measured on the *uncompounded* cumulative return path (peak taken from the start,
``C_0 = 0``), which is linear in the weights and is what makes ``mdd``/``add``/``cdar`` linear
programmes; :func:`drawdown_path` also offers the compounded wealth path for reporting.

``risk_gradient`` returns a subgradient of the measure with respect to the weights (exact gradient
where differentiable); :func:`euler_contributions` returns ``w_i · ∂risk/∂w_i / degree`` which sums
to the measure for every positively homogeneous measure (all of the above except ``flpm``/``slpm``/
``semi_variance`` with a non-zero fixed ``target``, for which it raises).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from vietquant import analytics
from vietquant.plugins import Registry
from vietquant.portfolio.risk import _level, historical_cvar

__all__ = [
    "CUT_MEASURES",
    "LP_MEASURES",
    "MEASURES",
    "average_drawdown",
    "cdar",
    "check_scenarios",
    "cvar",
    "drawdown_path",
    "euler_contributions",
    "evar",
    "evar_with_z",
    "flpm",
    "gini_mean_difference",
    "lower_partial_moment",
    "mad",
    "max_drawdown",
    "measure_value",
    "omega_ratio",
    "portfolio_risk",
    "risk_gradient",
    "risk_measures",
    "semi_deviation",
    "semi_mad",
    "semi_variance",
    "slpm",
    "sortino_ratio",
    "ulcer_index",
    "worst_realization",
]

LP_MEASURES = ("mad", "semi_mad", "flpm", "cvar", "cdar", "mdd", "add", "worst")
CUT_MEASURES = ("variance", "std", "slpm", "semi_variance", "ulcer", "gmd", "evar")
MEASURES = LP_MEASURES + CUT_MEASURES


def _series(r: Sequence[float], minimum: int = 2) -> list[float]:
    out = [float(v) for v in r]
    if len(out) < minimum or not all(math.isfinite(v) for v in out):
        raise ValueError(f"need at least {minimum} finite returns")
    return out


def _mean(r: Sequence[float]) -> float:
    return math.fsum(r) / len(r)


# ----------------------------------------------------------------------------------------
# Series measures
# ----------------------------------------------------------------------------------------


def mad(r: Sequence[float]) -> float:
    """Mean absolute deviation about the mean."""
    x = _series(r)
    m = _mean(x)
    return math.fsum(abs(v - m) for v in x) / len(x)


def lower_partial_moment(r: Sequence[float], order: int = 1, target: float | None = None) -> float:
    """``Σ max(target − r, 0)^order / T`` (``target`` defaults to the mean return)."""
    if not (isinstance(order, int) and order >= 1):
        raise ValueError("order must be a positive integer")
    x = _series(r)
    tau = _mean(x) if target is None else float(target)
    return math.fsum(max(tau - v, 0.0) ** order for v in x) / len(x)


def flpm(r: Sequence[float], target: float | None = None) -> float:
    """First lower partial moment ``E[max(target − r, 0)]``."""
    return lower_partial_moment(r, 1, target)


def semi_mad(r: Sequence[float]) -> float:
    """First lower partial moment about the mean (equals ``mad/2``)."""
    return lower_partial_moment(r, 1, None)


def slpm(r: Sequence[float], target: float | None = None) -> float:
    """Downside deviation ``sqrt(E[max(target − r, 0)²])``."""
    return math.sqrt(lower_partial_moment(r, 2, target))


def semi_variance(r: Sequence[float], target: float | None = None) -> float:
    """``E[max(target − r, 0)²]`` (``target`` defaults to the mean)."""
    return lower_partial_moment(r, 2, target)


def semi_deviation(r: Sequence[float], target: float | None = None) -> float:
    """Square root of :func:`semi_variance`."""
    return slpm(r, target)


def cvar(r: Sequence[float], level: float = 0.95) -> float:
    """Expected shortfall (mean of the worst ``(1 − level)·T`` losses, fractional boundary)."""
    return historical_cvar(r, level)


def worst_realization(r: Sequence[float]) -> float:
    """Largest single-period loss ``−min r``."""
    return -min(_series(r, 1))


def gini_mean_difference(r: Sequence[float]) -> float:
    """Mean of ``|r_s − r_t|`` over the ``T(T−1)/2`` unordered pairs."""
    x = sorted(_series(r))
    t = len(x)
    total = math.fsum((2 * k - t + 1) * v for k, v in enumerate(x))
    return total / (t * (t - 1) / 2.0)


def _entropic(losses: Sequence[float], z: float, level: float) -> float:
    top = max(losses)
    s = math.fsum(math.exp((v - top) / z) for v in losses) / len(losses)
    return top + z * math.log(s) - z * math.log(1.0 - level)


def evar(r: Sequence[float], level: float = 0.95) -> float:
    """Entropic value at risk (see :func:`evar_with_z`)."""
    return evar_with_z(r, level)[0]


def evar_with_z(r: Sequence[float], level: float = 0.95) -> tuple[float, float]:
    """``(EVaR, z*)``: the minimum over ``z > 0`` of the convex ``z ln(M(1/z)/(1 − level))`` found
    by ternary search in ``ln z`` (to ~1e-12 relative).  A constant series returns its loss."""
    lev = _level(level)
    if lev <= 0.0:
        raise ValueError("EVaR needs level > 0")
    losses = [-v for v in _series(r)]
    spread = max(losses) - min(losses)
    if spread <= 1e-300:
        return losses[0], 1.0
    lo, hi = math.log(spread * 1e-6), math.log(spread * 1e4)
    for _ in range(90):
        a, b = lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0
        if _entropic(losses, math.exp(a), lev) <= _entropic(losses, math.exp(b), lev):
            hi = b
        else:
            lo = a
    z = math.exp(0.5 * (lo + hi))
    return _entropic(losses, z, lev), z


def drawdown_path(r: Sequence[float], compounded: bool = False) -> list[float]:
    """Drawdown ``DD_t ≥ 0`` after each period, as a positive number (a risk).

    Uncompounded (default, in return units): ``max(0, max_{s≤t} C_s) − C_t`` with
    ``C_t = Σ_{s≤t} r_s``; this additive path is linear in the weights.  Compounded: the
    negated :func:`vietquant.analytics.drawdown_series` of the wealth path
    ``W_t = Π(1 + r_s)`` started at 1, ``1 − W_t / max(1, max_{s≤t} W_s)``."""
    x = _series(r, 1)
    if compounded:
        return [0.0 - d for d in analytics.drawdown_series(analytics.equity_from_returns(x))[1:]]
    out: list[float] = []
    c = peak = 0.0
    for v in x:
        c += v
        peak = max(peak, c)
        out.append(peak - c)
    return out


def max_drawdown(r: Sequence[float], compounded: bool = False) -> float:
    """Largest drawdown of the path (see :func:`drawdown_path`).

    The default additive path is not the drawdown reports show, which compounds wealth
    (:func:`vietquant.analytics.max_drawdown`); ``compounded=True`` gives that number as a
    positive loss."""
    return max(drawdown_path(r, compounded))


def average_drawdown(r: Sequence[float], compounded: bool = False) -> float:
    """Mean drawdown over the periods."""
    path = drawdown_path(r, compounded)
    return math.fsum(path) / len(path)


def _tail_weights(values: Sequence[float], level: float) -> list[float]:
    """Weights of the Rockafellar–Uryasev tail mean of ``values`` (largest ``(1−level)·T``)."""
    t = len(values)
    k = (1.0 - level) * t
    k = max(k, 1e-12)
    # float noise guard: level·T within 1e-9 of an integer counts as that integer
    nearest = round(k)
    if abs(k - nearest) <= 1e-9 * max(1.0, t):
        k = float(max(nearest, 1))
    order = sorted(range(t), key=lambda i: -values[i])
    weights = [0.0] * t
    remaining = k
    for i in order:
        take = min(1.0, remaining)
        weights[i] = take / k
        remaining -= take
        if remaining <= 1e-15:
            break
    return weights


def cdar(r: Sequence[float], level: float = 0.95, compounded: bool = False) -> float:
    """Conditional drawdown at risk: mean of the worst ``(1 − level)·T`` drawdowns."""
    lev = _level(level)
    path = drawdown_path(r, compounded)
    w = _tail_weights(path, lev)
    return math.fsum(a * b for a, b in zip(w, path, strict=True))


def ulcer_index(r: Sequence[float], compounded: bool = False) -> float:
    """Root mean square drawdown."""
    path = drawdown_path(r, compounded)
    return math.sqrt(math.fsum(v * v for v in path) / len(path))


def omega_ratio(r: Sequence[float], target: float = 0.0) -> float:
    """``E[(r − target)+] / E[(target − r)+]`` (``inf`` if no return falls below ``target``)."""
    x = _series(r)
    up = math.fsum(max(v - target, 0.0) for v in x)
    down = math.fsum(max(target - v, 0.0) for v in x)
    return math.inf if down == 0.0 else up / down


def sortino_ratio(r: Sequence[float], target: float = 0.0) -> float | None:
    """Per-period ``(mean − target) / downside deviation about target``, from
    :func:`vietquant.analytics.sortino_ratio`; ``None`` when there is no downside (undefined,
    never ``inf``/``nan``)."""
    return analytics.sortino_ratio(_series(r), 1, target)


def _variance(x: list[float]) -> float:
    m = _mean(x)
    return math.fsum((v - m) ** 2 for v in x) / (len(x) - 1)


def _std(x: list[float]) -> float:
    return math.sqrt(_variance(x))


Measure = Callable[..., float]


def _plain(fn: Callable[[list[float]], float]) -> Measure:
    def measure(r: list[float], *, level: float = 0.95, target: float | None = None) -> float:
        return fn(r)

    return _named(measure, fn)


def _with_level(fn: Callable[[list[float], float], float]) -> Measure:
    def measure(r: list[float], *, level: float = 0.95, target: float | None = None) -> float:
        return fn(r, level)

    return _named(measure, fn)


def _with_target(fn: Callable[[list[float], float | None], float]) -> Measure:
    def measure(r: list[float], *, level: float = 0.95, target: float | None = None) -> float:
        return fn(r, target)

    return _named(measure, fn)


def _named(measure: Measure, fn: Callable[..., float]) -> Measure:
    measure.__name__ = measure.__qualname__ = fn.__name__
    return measure


_BUILTIN_MEASURES: dict[str, Measure] = {
    "mad": _plain(mad),
    "semi_mad": _plain(semi_mad),
    "flpm": _with_target(flpm),
    "cvar": _with_level(cvar),
    "cdar": _with_level(cdar),
    "mdd": _plain(max_drawdown),
    "add": _plain(average_drawdown),
    "worst": _plain(worst_realization),
    "variance": _plain(_variance),
    "std": _plain(_std),
    "slpm": _with_target(slpm),
    "semi_variance": _with_target(semi_variance),
    "ulcer": _plain(ulcer_index),
    "gmd": _plain(gini_mean_difference),
    "evar": _with_level(evar),
}

risk_measures: Registry[Measure] = Registry(
    "risk measure",
    "vietquant.risk_measures",
    callable,
    "a callable measure(returns, *, level, target) -> float: the risk (larger is riskier) of "
    "a list of per-period portfolio returns; level is the confidence and target the "
    "threshold the caller passed (target may be None)",
    lambda: _BUILTIN_MEASURES,
    usage="measure_value(N, r); portfolio_risk(N, weights, scenarios).  A plugged-in measure "
    "is a plain function without LP form or subgradient, so risk_gradient, "
    "euler_contributions, mean_risk, risk_budgeting and the strategy config "
    '"risk_measure" refuse it',
)


def measure_value(
    name: str,
    r: Sequence[float],
    *,
    level: float = 0.95,
    target: float | None = None,
) -> float:
    """Value of the named measure on the return series ``r`` (``level`` for ``cvar``/``evar``/
    ``cdar``, ``target`` for ``flpm``/``slpm``/``semi_variance``).  ``name`` is any name of the
    :data:`risk_measures` slot, built-in or plugged in."""
    measure = risk_measures.get(name)
    return measure(_series(r), level=level, target=target)


def _builtin_measure(name: str, user: str) -> None:
    """Refuse an unknown or switched-off name, and a plugged-in measure where ``user`` needs
    the LP form or the subgradient that only the built-in measures have."""
    risk_measures.get(name)
    if name not in MEASURES:
        raise ValueError(
            f"risk measure {name!r} is a plug-in without LP form or subgradient; {user} "
            f"supports only the built-in measures {list(MEASURES)}"
        )


# ----------------------------------------------------------------------------------------
# Scenario matrix API
# ----------------------------------------------------------------------------------------


def check_scenarios(scenarios: Sequence[Sequence[float]]) -> tuple[list[list[float]], int, int]:
    """Validate a rectangular finite scenario matrix; returns ``(rows, T, N)``."""
    rows = [[float(v) for v in row] for row in scenarios]
    if len(rows) < 2 or not rows[0]:
        raise ValueError("need at least two scenarios and one asset")
    n = len(rows[0])
    if any(len(r) != n for r in rows) or not all(math.isfinite(v) for r in rows for v in r):
        raise ValueError("scenario matrix must be rectangular and finite")
    return rows, len(rows), n


def _check_weights(w: Sequence[float], n: int) -> list[float]:
    out = [float(v) for v in w]
    if len(out) != n or not all(math.isfinite(v) for v in out):
        raise ValueError("weights must hold one finite value per scenario column")
    return out


def portfolio_risk(
    name: str,
    weights: Sequence[float],
    scenarios: Sequence[Sequence[float]],
    *,
    level: float = 0.95,
    target: float | None = None,
) -> float:
    """Measure of the portfolio series ``R·w``."""
    rows, _, n = check_scenarios(scenarios)
    w = _check_weights(weights, n)
    return measure_value(
        name, [math.fsum(a * b for a, b in zip(row, w, strict=True)) for row in rows],
        level=level, target=target,
    )  # fmt: skip


def _degree(name: str, target: float | None) -> int:
    if name in ("variance", "semi_variance"):
        homogeneous, degree = name == "variance" or target in (None, 0.0), 2
    elif name in ("flpm", "slpm"):
        homogeneous, degree = target in (None, 0.0), 1
    else:
        homogeneous, degree = True, 1
    if not homogeneous:
        raise ValueError(
            f"{name} with a fixed non-zero target is not homogeneous; Euler contributions "
            "need target=None (mean) or 0"
        )
    return degree


def risk_gradient(
    name: str,
    weights: Sequence[float],
    scenarios: Sequence[Sequence[float]],
    *,
    level: float = 0.95,
    target: float | None = None,
) -> list[float]:
    """A subgradient of the measure with respect to the weights (see the module docstring)."""
    _builtin_measure(name, "risk_gradient")
    rows, t, n = check_scenarios(scenarios)
    w = _check_weights(weights, n)
    r = [math.fsum(a * b for a, b in zip(row, w, strict=True)) for row in rows]
    col_mean = [math.fsum(rows[s][i] for s in range(t)) / t for i in range(n)]
    rbar = _mean(r)

    def combine(coef: Sequence[float], centred: bool) -> list[float]:
        out = [0.0] * n
        for s, c in enumerate(coef):
            if c != 0.0:
                row = rows[s]
                for i in range(n):
                    out[i] += c * (row[i] - col_mean[i] if centred else row[i])
        return out

    if name in ("variance", "std"):
        g = combine([2.0 * (v - rbar) / (t - 1) for v in r], True)
        if name == "std":
            sd = math.sqrt(_variance(r))
            return [v / (2.0 * sd) for v in g] if sd > 0 else [0.0] * n
        return g
    if name == "mad":
        return combine([(1.0 if v > rbar else -1.0 if v < rbar else 0.0) / t for v in r], True)
    if name in ("semi_mad", "flpm", "slpm", "semi_variance"):
        mean_target = name == "semi_mad" or target is None
        tau = rbar if mean_target else float(target)  # type: ignore[arg-type]
        short = [max(tau - v, 0.0) for v in r]
        if name in ("semi_mad", "flpm"):
            return combine([-(1.0 if s > 0 else 0.0) / t for s in short], mean_target)
        g = combine([-2.0 * s / t for s in short], mean_target)
        if name == "semi_variance":
            return g
        value = math.sqrt(math.fsum(s * s for s in short) / t)
        return [v / (2.0 * value) for v in g] if value > 0 else [0.0] * n
    if name == "cvar":
        weights_t = _tail_weights([-v for v in r], _level(level))
        return combine([-p for p in weights_t], False)
    if name == "worst":
        k = min(range(t), key=lambda s: r[s])
        return [-v for v in rows[k]]
    if name == "gmd":
        order = sorted(range(t), key=lambda s: r[s])
        pairs = t * (t - 1) / 2.0
        coef = [0.0] * t
        for k, s in enumerate(order):
            coef[s] = (2 * k - t + 1) / pairs
        return combine(coef, False)
    if name == "evar":
        _, z = evar_with_z(r, level)
        losses = [-v for v in r]
        top = max(losses)
        e = [math.exp((v - top) / z) for v in losses]
        total = math.fsum(e)
        return combine([-v / total for v in e], False)
    # drawdown family: path C_t, DD_t and the gradient of each DD_t
    cum = [[0.0] * n]
    for row in rows:
        cum.append([a + b for a, b in zip(cum[-1], row, strict=True)])
    c_path, peak_at, dd = [0.0], [0], []
    for s in range(1, t + 1):
        c_path.append(c_path[-1] + r[s - 1])
        peak_at.append(s if c_path[s] > c_path[peak_at[-1]] else peak_at[-1])
        dd.append(c_path[peak_at[s]] - c_path[s])
    grads = [[a - b for a, b in zip(cum[peak_at[s]], cum[s], strict=True)] for s in range(1, t + 1)]

    def mix(coef: Sequence[float]) -> list[float]:
        out = [0.0] * n
        for c, g in zip(coef, grads, strict=True):
            if c != 0.0:
                for i in range(n):
                    out[i] += c * g[i]
        return out

    if name == "mdd":
        k = max(range(t), key=lambda s: dd[s])
        return list(grads[k])
    if name == "add":
        return mix([1.0 / t] * t)
    if name == "cdar":
        return mix(_tail_weights(dd, _level(level)))
    ulcer = math.sqrt(math.fsum(v * v for v in dd) / t)
    return mix([v / (t * ulcer) for v in dd]) if ulcer > 0 else [0.0] * n


def euler_contributions(
    name: str,
    weights: Sequence[float],
    scenarios: Sequence[Sequence[float]],
    *,
    level: float = 0.95,
    target: float | None = None,
) -> list[float]:
    """Euler risk contributions ``w_i ∂risk/∂w_i / degree``; they sum to the measure value."""
    degree = _degree(name, target)
    w = _check_weights(weights, len(scenarios[0]))
    g = risk_gradient(name, w, scenarios, level=level, target=target)
    return [wi * gi / degree for wi, gi in zip(w, g, strict=True)]
