"""Zero curves: interpolation, bootstrapping, Nelson-Siegel and Svensson, key-rate durations.

A :class:`ZeroCurve` holds pillar times ``t_1 < ... < t_n`` (years) and continuously compounded
zero rates ``z_i``.  The discount factor is ``P(t) = exp(-z(t) t)`` with

    linear_zero            z(t) linear between pillars
    log_linear_discount    ln P(t) linear between pillars (piecewise-constant forward rates)

Outside ``[t_1, t_n]`` the ``extrapolation`` argument decides: ``"raise"`` (default) raises
``ValueError``; ``"flat_zero"`` holds the nearest pillar's zero rate; ``"flat_forward"`` holds
the first zero rate below ``t_1`` and the last instantaneous forward rate above ``t_n``.
``P(0) = 1`` under every rule.

Nelson-Siegel, with ``x = t / tau``:

    zero(t)    = b0 + b1 (1 - e^-x) / x + b2 ((1 - e^-x) / x - e^-x)
    forward(t) = b0 + b1 e^-x + b2 x e^-x

Svensson adds a second hump with its own decay ``tau2`` and ``y = t / tau2``:

    zero(t)    += b3 ((1 - e^-y) / y - e^-y)
    forward(t) += b3 y e^-y

* :class:`ZeroCurve` -- ``discount(t)``, ``zero(t, compounding=...)``, ``forward(t1, t2)``,
  ``instantaneous_forward(t)``, ``bumped(shift, pillar=None)``.
* :class:`ParInstrument` -- a deposit, par coupon bond or par swap used as bootstrap input.
* :func:`par_instrument_price` -- price of a par instrument on a curve (1 when it reprices).
* :func:`bootstrap_curve` -- zero curve that reprices par instruments, in maturity order.
* :func:`nelson_siegel_zero`, :func:`nelson_siegel_forward`, :func:`svensson_zero`,
  :func:`svensson_forward` -- evaluate the parametric curves.
* :func:`fit_nelson_siegel`, :func:`fit_svensson` -- least-squares fit to zero yields.
* :func:`fit_nelson_siegel_bonds`, :func:`fit_svensson_bonds` -- least-squares fit to bond
  prices.
* :class:`CurveFit` -- fitted parameters, RMSE and convergence flag; also a curve with
  ``zero(t)``, ``forward(t)`` and ``discount(t)``.
* :func:`key_rate_durations` -- sensitivity of a cash-flow set to each pillar's zero rate.

Units and conventions: times in years, rates as decimals per year.  Pillar rates, parametric
zero rates and forward rates are continuously compounded.  A deposit quotes a simple rate; a
par bond or par swap quotes an annual rate paid ``frequency`` times a year.  One curve both
projects and discounts (single-curve setting).

References:
    Nelson, C. R. and Siegel, A. F. (1987), "Parsimonious modeling of yield curves", Journal
    of Business 60(4), 473, doi:10.1086/296409.
    Svensson, L. E. O. (1994), "Estimating and interpreting forward interest rates: Sweden
    1992-1994", NBER Working Paper 4871, doi:10.3386/w4871.
    Hagan, P. S. and West, G. (2006), "Interpolation methods for curve construction", Applied
    Mathematical Finance 13(2), 89-129, doi:10.1080/13504860500396032.
    Ho, T. S. Y. (1992), "Key rate durations", Journal of Fixed Income 2(2), 29-44,
    doi:10.3905/jfi.1992.408049.
    Hull, J. C., Options, Futures, and Other Derivatives, Pearson.

Not covered: multi-curve (OIS and IBOR) construction, calendars and business-day adjustment,
spline interpolation (monotone convex, cubic), futures convexity adjustments, and smoothing
splines for bond fitting.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.numerics.linalg import LinAlgError, lstsq
from vietquant.numerics.optimize import levenberg_marquardt
from vietquant.numerics.roots import RootError, bracket_root, brentq
from vietquant.rates.bonds import (
    CashFlows,
    Compounding,
    FixedCouponBond,
    _check_cash_flows,
    _check_finite,
    _check_frequency,
    _check_positive,
    _periods,
    _rate_from_log,
    yield_to_maturity,
)

__all__ = [
    "CurveFit",
    "Extrapolation",
    "Interpolation",
    "ParInstrument",
    "ZeroCurve",
    "bootstrap_curve",
    "fit_nelson_siegel",
    "fit_nelson_siegel_bonds",
    "fit_svensson",
    "fit_svensson_bonds",
    "key_rate_durations",
    "nelson_siegel_forward",
    "nelson_siegel_zero",
    "par_instrument_price",
    "svensson_forward",
    "svensson_zero",
]

Interpolation = Literal["linear_zero", "log_linear_discount"]
Extrapolation = Literal["raise", "flat_zero", "flat_forward"]

_INTERPOLATIONS = ("linear_zero", "log_linear_discount")
_EXTRAPOLATIONS = ("raise", "flat_zero", "flat_forward")
_EDGE = 1e-12
_NS_TAUS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0)
_SV_TAUS = (0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
_TAU_MIN, _TAU_MAX = 1e-3, 100.0


# ------------------------------------------------------------------------------------ the curve
@dataclass(frozen=True, slots=True)
class ZeroCurve:
    """Immutable zero curve on pillar times with continuously compounded zero rates.

    Attributes:
        times: pillar times in years, non-negative and strictly increasing.
        rates: continuously compounded zero rates at the pillars.
        interpolation: ``"linear_zero"`` or ``"log_linear_discount"``.
        extrapolation: ``"raise"``, ``"flat_zero"`` or ``"flat_forward"`` (see the module
            docstring).

    With ``"linear_zero"`` a pillar at ``t = 0`` is allowed; its rate is the short rate.  With
    ``"log_linear_discount"`` a pillar at ``t = 0`` is refused: ``ln P(0) = 0`` whatever its
    rate, so the rate would be ignored (the short rate is then the first pillar's zero rate,
    under a flat extrapolation rule).  Query times within 1e-12 of the first or last pillar
    are treated as that pillar.
    """

    times: tuple[float, ...]
    rates: tuple[float, ...]
    interpolation: Interpolation = "linear_zero"
    extrapolation: Extrapolation = "raise"

    def __post_init__(self) -> None:
        times = tuple(_check_finite(t, "times") for t in self.times)
        rates = tuple(_check_finite(r, "rates") for r in self.rates)
        if not times:
            raise ValueError("times must not be empty")
        if len(times) != len(rates):
            raise ValueError("times and rates must have the same length")
        if times[0] < 0.0:
            raise ValueError("times must be non-negative")
        if any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("times must be strictly increasing")
        if self.interpolation not in _INTERPOLATIONS:
            raise ValueError("interpolation must be 'linear_zero' or 'log_linear_discount'")
        if self.extrapolation not in _EXTRAPOLATIONS:
            raise ValueError("extrapolation must be 'raise', 'flat_zero' or 'flat_forward'")
        if times[0] == 0.0 and self.interpolation == "log_linear_discount":
            raise ValueError(
                "times must start after 0 for 'log_linear_discount': a zero rate at t = 0 "
                "does not enter ln P and would be ignored"
            )
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "rates", rates)

    # ---- internals
    def _last_forward(self) -> float:
        times, rates = self.times, self.rates
        if len(times) == 1:
            return rates[0]
        t0, t1, r0, r1 = times[-2], times[-1], rates[-2], rates[-1]
        if self.interpolation == "linear_zero":
            return r1 + t1 * (r1 - r0) / (t1 - t0)
        return (r1 * t1 - r0 * t0) / (t1 - t0)

    def _outside(self, t: float) -> ValueError:
        return ValueError(
            f"t = {t!r} is outside the pillar range [{self.times[0]!r}, {self.times[-1]!r}] "
            "and extrapolation is 'raise'"
        )

    def _rate_time(self, t: float) -> float:
        """``z(t) * t = -ln P(t)`` for a validated ``t >= 0``."""
        times, rates = self.times, self.rates
        if t == 0.0:
            return 0.0
        first, last = times[0], times[-1]
        if t < first - _EDGE:
            if self.extrapolation == "raise":
                raise self._outside(t)
            return rates[0] * t
        if t > last + _EDGE:
            if self.extrapolation == "raise":
                raise self._outside(t)
            if self.extrapolation == "flat_zero":
                return rates[-1] * t
            return rates[-1] * last + self._last_forward() * (t - last)
        if len(times) == 1 or t <= first:
            return rates[0] * t
        if t >= last:
            return rates[-1] * t
        j = bisect_right(times, t)
        t0, t1, r0, r1 = times[j - 1], times[j], rates[j - 1], rates[j]
        w = (t - t0) / (t1 - t0)
        if self.interpolation == "linear_zero":
            return (r0 + w * (r1 - r0)) * t
        return r0 * t0 + w * (r1 * t1 - r0 * t0)

    @staticmethod
    def _time(t: float, name: str = "t") -> float:
        tt = _check_finite(t, name)
        if tt < 0.0:
            raise ValueError(f"{name} must be non-negative")
        return tt

    # ---- public queries
    def discount(self, t: float) -> float:
        """Discount factor ``P(t)``; ``P(0) = 1``."""
        return math.exp(-self._rate_time(self._time(t)))

    def instantaneous_forward(self, t: float) -> float:
        """Instantaneous forward rate ``f(t) = -d ln P(t) / dt`` (continuously compounded).

        The forward rate jumps at pillars; the value returned at an interior pillar is the one
        of the segment to its right, and at the last pillar the one of the segment to its
        left.  Outside the pillar range the extrapolation rule applies.
        """
        tt = self._time(t)
        times, rates = self.times, self.rates
        first, last = times[0], times[-1]
        if tt < first - _EDGE:
            if self.extrapolation == "raise":
                raise self._outside(tt)
            return rates[0]
        if tt > last + _EDGE:
            if self.extrapolation == "raise":
                raise self._outside(tt)
            return rates[-1] if self.extrapolation == "flat_zero" else self._last_forward()
        if len(times) == 1:
            return rates[0]
        j = min(max(bisect_right(times, tt), 1), len(times) - 1)
        t0, t1, r0, r1 = times[j - 1], times[j], rates[j - 1], rates[j]
        if self.interpolation == "linear_zero":
            slope = (r1 - r0) / (t1 - t0)
            return r0 + slope * (tt - t0) + tt * slope
        return (r1 * t1 - r0 * t0) / (t1 - t0)

    def zero(self, t: float, *, compounding: Compounding = "continuous") -> float:
        """Zero rate for maturity ``t`` in the stated compounding.

        At ``t = 0`` the result is the limit: the instantaneous forward rate at 0, converted to
        the stated compounding for an infinitesimal period.
        """
        tt = self._time(t)
        m = _periods(compounding)
        if tt == 0.0:
            short = self.instantaneous_forward(0.0)
            return short if m <= 0 else m * math.expm1(short / m)
        return _rate_from_log(self._rate_time(tt), tt, m)

    def forward(self, t1: float, t2: float, *, compounding: Compounding = "continuous") -> float:
        """Forward rate between ``t1`` and ``t2 > t1`` implied by ``P(t1) / P(t2)``."""
        a = self._time(t1, "t1")
        b = self._time(t2, "t2")
        if b <= a:
            raise ValueError("t2 must be greater than t1")
        diff = self._rate_time(b) - self._rate_time(a)
        return _rate_from_log(diff, b - a, _periods(compounding))

    def bumped(self, shift: float, pillar: int | None = None) -> ZeroCurve:
        """A new curve with ``shift`` added to every pillar rate, or to one ``pillar`` index."""
        s = _check_finite(shift, "shift")
        if pillar is None:
            rates = tuple(r + s for r in self.rates)
        else:
            if isinstance(pillar, bool) or not isinstance(pillar, int):
                raise ValueError("pillar must be an integer index or None")
            if not 0 <= pillar < len(self.rates):
                raise ValueError("pillar must index an existing pillar")
            rates = tuple(r + s if i == pillar else r for i, r in enumerate(self.rates))
        return ZeroCurve(self.times, rates, self.interpolation, self.extrapolation)


# ------------------------------------------------------------------------------------ bootstrap
@dataclass(frozen=True, slots=True)
class ParInstrument:
    """A par instrument for :func:`bootstrap_curve`.

    Attributes:
        kind: ``"deposit"`` (simple rate, one payment ``1 + rate * maturity``), ``"bond"``
            (coupon bond priced at par) or ``"swap"`` (par swap rate against a floating leg
            worth ``1 - P(maturity)``).
        maturity: years to the final payment, positive.
        rate: the quoted rate as a decimal per year.
        frequency: fixed payments per year for a bond or swap; ignored for a deposit.
            ``maturity * frequency`` must be a whole number.
    """

    kind: Literal["deposit", "bond", "swap"]
    maturity: float
    rate: float
    frequency: int = 1

    def __post_init__(self) -> None:
        _check_finite(self.rate, "rate")
        mat = _check_positive(self.maturity, "maturity")
        freq = _check_frequency(self.frequency)
        if self.kind not in ("deposit", "bond", "swap"):
            raise ValueError("kind must be 'deposit', 'bond' or 'swap'")
        if self.kind == "deposit":
            if 1.0 + self.rate * mat <= 0.0:
                raise ValueError("rate must satisfy 1 + rate * maturity > 0")
        elif abs(mat * freq - round(mat * freq)) > 1e-9:
            raise ValueError("maturity must be a multiple of 1 / frequency")

    def cash_flows(self) -> list[tuple[float, float]]:
        """Payments per unit notional, including the notional at maturity."""
        if self.kind == "deposit":
            return [(self.maturity, 1.0 + self.rate * self.maturity)]
        n = round(self.maturity * self.frequency)
        coupon = self.rate / self.frequency
        flows = [(self.maturity * (i + 1) / n, coupon) for i in range(n)]
        flows[-1] = (self.maturity, 1.0 + coupon)
        return flows


def par_instrument_price(curve: ZeroCurve, instrument: ParInstrument) -> float:
    """Present value of the instrument's payments per unit notional; 1 when it is at par.

    For a swap this is the fixed leg plus the notional at maturity, which equals 1 exactly
    when the fixed rate is the par swap rate of the curve.
    """
    return math.fsum(c * curve.discount(t) for t, c in instrument.cash_flows())


def bootstrap_curve(
    instruments: Sequence[ParInstrument],
    *,
    interpolation: Interpolation = "linear_zero",
    extrapolation: Extrapolation = "raise",
) -> ZeroCurve:
    """Zero curve with one pillar per instrument that reprices every instrument to par.

    Instruments are processed in maturity order.  Each one adds a pillar at its maturity; the
    pillar's zero rate is solved with Brent's method so that the instrument's price is 1,
    with earlier coupon dates read from the curve built so far under the chosen
    ``interpolation``.  Every cash flow must fall on or after the first pillar, so the
    shortest instrument must have a single payment (a deposit, or a bond or swap with one
    period).  Raises ``ValueError`` on duplicate maturities or when no rate reprices an
    instrument.
    """
    items = sorted(instruments, key=lambda inst: inst.maturity)
    if not items:
        raise ValueError("instruments must not be empty")
    if any(not isinstance(inst, ParInstrument) for inst in items):
        raise ValueError("instruments must be ParInstrument objects")
    if interpolation not in _INTERPOLATIONS:
        raise ValueError("interpolation must be 'linear_zero' or 'log_linear_discount'")
    if extrapolation not in _EXTRAPOLATIONS:
        raise ValueError("extrapolation must be 'raise', 'flat_zero' or 'flat_forward'")
    times: list[float] = []
    rates: list[float] = []
    for inst in items:
        flows = inst.cash_flows()
        mat = inst.maturity
        if times and mat <= times[-1] + 1e-9:
            raise ValueError(f"instruments must have distinct maturities (got {mat!r} twice)")
        first = times[0] if times else mat
        if flows[0][0] < first - 1e-9:
            raise ValueError(
                f"instrument maturing at {mat!r} pays at {flows[0][0]!r}, before the first "
                f"pillar {first!r}; add a shorter deposit"
            )
        if len(flows) == 1:
            rates.append(math.log(flows[0][1]) / mat)
            times.append(mat)
            continue
        base_t, base_r = tuple(times), tuple(rates)

        def error(
            z: float,
            flows: list[tuple[float, float]] = flows,
            base_t: tuple[float, ...] = base_t,
            base_r: tuple[float, ...] = base_r,
            mat: float = mat,
        ) -> float:
            trial = ZeroCurve((*base_t, mat), (*base_r, z), interpolation, "raise")
            return math.fsum(c * trial.discount(t) for t, c in flows) - 1.0

        guess = rates[-1]
        try:
            lo, hi = bracket_root(error, guess - 0.01, guess + 0.01, lower=-1.0, upper=5.0)
            rates.append(brentq(error, lo, hi, xtol=1e-16))
        except RootError as exc:
            raise ValueError(
                f"no zero rate reprices the instrument maturing at {mat!r}: {exc}"
            ) from exc
        times.append(mat)
    return ZeroCurve(tuple(times), tuple(rates), interpolation, extrapolation)


# ------------------------------------------------------------------- Nelson-Siegel and Svensson
def _slope_load(x: float) -> float:
    """``(1 - e^-x) / x`` with the limit 1 at ``x = 0``."""
    return 1.0 if x < 1e-12 else -math.expm1(-x) / x


def _check_ns(t: float, tau: float, name: str = "tau") -> tuple[float, float]:
    tt = _check_finite(t, "t")
    ta = _check_finite(tau, name)
    if tt < 0.0:
        raise ValueError("t must be non-negative")
    if ta <= 0.0:
        raise ValueError(f"{name} must be positive")
    return tt, ta


def _check_betas(*betas: float) -> None:
    for i, b in enumerate(betas):
        _check_finite(b, f"beta{i}")


def nelson_siegel_zero(t: float, beta0: float, beta1: float, beta2: float, tau: float) -> float:
    """Nelson-Siegel continuously compounded zero rate; ``beta0 + beta1`` at ``t = 0``."""
    tt, ta = _check_ns(t, tau)
    _check_betas(beta0, beta1, beta2)
    x = tt / ta
    load = _slope_load(x)
    return beta0 + beta1 * load + beta2 * (load - math.exp(-x))


def nelson_siegel_forward(t: float, beta0: float, beta1: float, beta2: float, tau: float) -> float:
    """Nelson-Siegel instantaneous forward rate at ``t``."""
    tt, ta = _check_ns(t, tau)
    _check_betas(beta0, beta1, beta2)
    x = tt / ta
    return beta0 + (beta1 + beta2 * x) * math.exp(-x)


def svensson_zero(
    t: float, beta0: float, beta1: float, beta2: float, beta3: float, tau1: float, tau2: float
) -> float:
    """Svensson continuously compounded zero rate; ``beta0 + beta1`` at ``t = 0``."""
    tt, t1 = _check_ns(t, tau1, "tau1")
    _, t2 = _check_ns(t, tau2, "tau2")
    _check_betas(beta0, beta1, beta2, beta3)
    x, y = tt / t1, tt / t2
    lx = _slope_load(x)
    return (
        beta0 + beta1 * lx + beta2 * (lx - math.exp(-x)) + beta3 * (_slope_load(y) - math.exp(-y))
    )


def svensson_forward(
    t: float, beta0: float, beta1: float, beta2: float, beta3: float, tau1: float, tau2: float
) -> float:
    """Svensson instantaneous forward rate at ``t``."""
    tt, t1 = _check_ns(t, tau1, "tau1")
    _, t2 = _check_ns(t, tau2, "tau2")
    _check_betas(beta0, beta1, beta2, beta3)
    x, y = tt / t1, tt / t2
    return beta0 + (beta1 + beta2 * x) * math.exp(-x) + beta3 * y * math.exp(-y)


def _ns(t: float, p: Sequence[float]) -> float:
    x = t / p[3]
    load = _slope_load(x)
    return p[0] + p[1] * load + p[2] * (load - math.exp(-x))


def _sv(t: float, p: Sequence[float]) -> float:
    x, y = t / p[4], t / p[5]
    lx = _slope_load(x)
    return p[0] + p[1] * lx + p[2] * (lx - math.exp(-x)) + p[3] * (_slope_load(y) - math.exp(-y))


@dataclass(frozen=True, slots=True)
class CurveFit:
    """Result of a Nelson-Siegel or Svensson fit.

    Attributes:
        model: ``"nelson_siegel"`` or ``"svensson"``.
        params: ``(beta0, beta1, beta2, tau)`` or ``(beta0, beta1, beta2, beta3, tau1, tau2)``.
            ``tau1`` is the decay shared by the ``beta1`` and ``beta2`` terms and may be
            larger or smaller than ``tau2``.
        rmse: root mean squared residual: zero-yield errors (decimals) for a yield fit,
            weighted price errors for a bond fit.
        converged: whether Levenberg-Marquardt met a tolerance from the best start.

    The object is also a curve: ``zero(t)``, ``forward(t)`` and ``discount(t)`` evaluate the
    fitted formula for any ``t >= 0``.  The formula is defined for every maturity, so nothing
    stops evaluation beyond the fitted range; that is extrapolation by the model.
    """

    model: Literal["nelson_siegel", "svensson"]
    params: tuple[float, ...]
    rmse: float
    converged: bool

    def zero(self, t: float) -> float:
        """Continuously compounded zero rate of the fitted curve."""
        if self.model == "nelson_siegel":
            return nelson_siegel_zero(t, *self.params)
        return svensson_zero(t, *self.params)

    def forward(self, t: float) -> float:
        """Instantaneous forward rate of the fitted curve."""
        if self.model == "nelson_siegel":
            return nelson_siegel_forward(t, *self.params)
        return svensson_forward(t, *self.params)

    def discount(self, t: float) -> float:
        """Discount factor ``exp(-zero(t) * t)``."""
        return math.exp(-self.zero(t) * t)


def _check_taus(tau_starts: Sequence[float] | None, default: tuple[float, ...]) -> list[float]:
    if tau_starts is None:
        return list(default)
    taus = [_check_finite(v, "tau_starts") for v in tau_starts]
    if not taus:
        raise ValueError("tau_starts must not be empty")
    if any(not _TAU_MIN <= v <= _TAU_MAX for v in taus):
        raise ValueError(f"tau_starts must lie in [{_TAU_MIN}, {_TAU_MAX}]")
    return sorted(set(taus))


def _check_yields(
    times: Sequence[float], yields: Sequence[float], minimum: int
) -> tuple[list[float], list[float]]:
    ts = [_check_finite(t, "times") for t in times]
    ys = [_check_finite(y, "yields") for y in yields]
    if len(ts) != len(ys):
        raise ValueError("times and yields must have the same length")
    if len(ts) < minimum:
        raise ValueError(f"times needs at least {minimum} observations, got {len(ts)}")
    if any(t <= 0.0 for t in ts):
        raise ValueError("times must be positive")
    return ts, ys


def _tau_bounds(n_beta: int, n_tau: int) -> tuple[list[float], list[float]]:
    lower = [-math.inf] * n_beta + [_TAU_MIN] * n_tau
    upper = [math.inf] * n_beta + [_TAU_MAX] * n_tau
    return lower, upper


def _polish(
    model: Literal["nelson_siegel", "svensson"],
    residuals: Callable[[list[float]], list[float]],
    starts: list[tuple[float, list[float]]],
    n_obs: int,
    keep: int,
) -> CurveFit:
    """Run Levenberg-Marquardt from the ``keep`` best starts and return the best fit."""
    n_tau = 1 if model == "nelson_siegel" else 2
    lower, upper = _tau_bounds(len(starts[0][1]) - n_tau, n_tau)
    best = None
    for _, x0 in sorted(starts, key=lambda s: s[0])[:keep]:
        res = levenberg_marquardt(residuals, x0, lower=lower, upper=upper, max_iter=400)
        if best is None or res.cost < best.cost:
            best = res
    assert best is not None
    rmse = math.sqrt(2.0 * best.cost / n_obs)
    return CurveFit(model, tuple(best.x), rmse, best.converged)


def _linear_starts(
    ts: list[float],
    ys: list[float],
    tau_sets: list[tuple[float, ...]],
    func: Callable[[float, Sequence[float]], float],
) -> list[tuple[float, list[float]]]:
    """For each fixed decay set, the betas are a linear least-squares problem."""
    starts: list[tuple[float, list[float]]] = []
    for taus in tau_sets:
        rows = []
        for t in ts:
            row = [1.0]
            x = t / taus[0]
            load = _slope_load(x)
            row += [load, load - math.exp(-x)]
            if len(taus) == 2:
                y = t / taus[1]
                row.append(_slope_load(y) - math.exp(-y))
            rows.append(row)
        try:
            betas = lstsq(rows, ys)
        except LinAlgError:
            continue
        x0 = [*betas, *taus]
        sse = math.fsum((func(t, x0) - y) ** 2 for t, y in zip(ts, ys, strict=True))
        starts.append((sse, x0))
    if not starts:
        raise ValueError("times do not identify the curve parameters (rank deficient design)")
    return starts


def fit_nelson_siegel(
    times: Sequence[float],
    yields: Sequence[float],
    *,
    tau_starts: Sequence[float] | None = None,
) -> CurveFit:
    """Fit Nelson-Siegel to continuously compounded zero yields by least squares.

    Multi-start: for each decay in ``tau_starts`` (default 0.25 to 12 years) the three betas
    are solved by linear least squares; the three best starts are refined over all four
    parameters with Levenberg-Marquardt (``tau`` bounded to ``[0.001, 100]``).  Needs at least
    4 observations.  ``rmse`` is in yield units (decimals).
    """
    ts, ys = _check_yields(times, yields, 4)
    taus = _check_taus(tau_starts, _NS_TAUS)
    starts = _linear_starts(ts, ys, [(tau,) for tau in taus], _ns)

    def residuals(p: list[float]) -> list[float]:
        return [_ns(t, p) - y for t, y in zip(ts, ys, strict=True)]

    return _polish("nelson_siegel", residuals, starts, len(ts), 3)


def fit_svensson(
    times: Sequence[float],
    yields: Sequence[float],
    *,
    tau_starts: Sequence[float] | None = None,
) -> CurveFit:
    """Fit Svensson to continuously compounded zero yields by least squares.

    Multi-start over every ordered pair ``(tau1, tau2)`` of distinct values from
    ``tau_starts`` (default 0.5 to 10 years): linear least squares for the four betas, then
    Levenberg-Marquardt over all six parameters from the four best pairs.  Needs at least 6
    observations.  ``tau1`` also drives the ``beta1`` term, so the two decays are not
    interchangeable and no ordering is imposed on the result.  The problem is poorly
    conditioned when the two decays are close; check ``rmse`` and ``converged``.
    """
    ts, ys = _check_yields(times, yields, 6)
    taus = _check_taus(tau_starts, _SV_TAUS)
    if len(taus) < 2:
        raise ValueError("tau_starts needs at least 2 distinct values for Svensson")
    pairs = [(a, b) for a in taus for b in taus if a != b]
    starts = _linear_starts(ts, ys, pairs, _sv)

    def residuals(p: list[float]) -> list[float]:
        return [_sv(t, p) - y for t, y in zip(ts, ys, strict=True)]

    return _polish("svensson", residuals, starts, len(ts), 4)


def _fit_bonds(
    model: Literal["nelson_siegel", "svensson"],
    bonds: Sequence[FixedCouponBond | CashFlows],
    prices: Sequence[float],
    weights: Sequence[float] | None,
    tau_sets: list[tuple[float, ...]],
) -> CurveFit:
    n_beta = 3 if model == "nelson_siegel" else 4
    flows = [
        b.cash_flows() if isinstance(b, FixedCouponBond) else _check_cash_flows(b) for b in bonds
    ]
    px = [_check_positive(p, "prices") for p in prices]
    if len(flows) != len(px):
        raise ValueError("bonds and prices must have the same length")
    minimum = n_beta + len(tau_sets[0])
    if len(flows) < minimum:
        raise ValueError(f"bonds needs at least {minimum} instruments, got {len(flows)}")
    if weights is None:
        w = [1.0] * len(px)
    else:
        w = [_check_positive(v, "weights") for v in weights]
        if len(w) != len(px):
            raise ValueError("weights and prices must have the same length")
    if any(t <= 0.0 for fl in flows for t, _ in fl):
        raise ValueError("cash_flows time must be positive for a curve fit")
    func = _ns if model == "nelson_siegel" else _sv
    level = math.fsum(
        yield_to_maturity(fl, p, compounding="continuous") for fl, p in zip(flows, px, strict=True)
    ) / len(px)

    def residuals(p: list[float]) -> list[float]:
        out = []
        for fl, target, wi in zip(flows, px, w, strict=True):
            model_price = math.fsum(c * math.exp(-func(t, p) * t) for t, c in fl)
            out.append(wi * (model_price - target))
        return out

    starts: list[tuple[float, list[float]]] = []
    for taus in tau_sets:

        def beta_residuals(b: list[float], taus: tuple[float, ...] = taus) -> list[float]:
            return residuals([*b, *taus])

        beta0 = [level, -0.01, 0.01] + ([0.01] if n_beta == 4 else [])
        stage = levenberg_marquardt(beta_residuals, beta0, max_iter=100)
        starts.append((stage.cost, [*stage.x, *taus]))
    return _polish(model, residuals, starts, len(px), 2)


def fit_nelson_siegel_bonds(
    bonds: Sequence[FixedCouponBond | CashFlows],
    prices: Sequence[float],
    *,
    weights: Sequence[float] | None = None,
    tau_starts: Sequence[float] | None = None,
) -> CurveFit:
    """Fit Nelson-Siegel to dirty bond prices by least squares.

    The residual of bond ``i`` is ``weights[i] * (model price - prices[i])`` with the model
    price ``sum_j c_j exp(-zero(t_j) t_j)``.  ``weights`` default to 1 (price errors); pass
    ``1 / (duration * price)`` to approximate yield errors.  Multi-start: for each decay in
    ``tau_starts`` (default 1, 2, 5 years) the betas are fitted with the decay fixed, starting
    from the average bond yield; the two best starts are refined over all parameters.  Needs
    at least 4 bonds.
    """
    taus = _check_taus(tau_starts, (1.0, 2.0, 5.0))
    return _fit_bonds("nelson_siegel", bonds, prices, weights, [(tau,) for tau in taus])


def fit_svensson_bonds(
    bonds: Sequence[FixedCouponBond | CashFlows],
    prices: Sequence[float],
    *,
    weights: Sequence[float] | None = None,
    tau_starts: Sequence[float] | None = None,
) -> CurveFit:
    """Fit Svensson to dirty bond prices by least squares.

    As :func:`fit_nelson_siegel_bonds`, with starts on every ordered pair ``(tau1, tau2)`` of
    distinct values from ``tau_starts`` (default 1, 3, 8 years).  Needs at least 6 bonds.
    Six parameters are weakly identified by few bonds; check ``rmse`` and ``converged``.
    """
    taus = _check_taus(tau_starts, (1.0, 3.0, 8.0))
    if len(taus) < 2:
        raise ValueError("tau_starts needs at least 2 distinct values for Svensson")
    pairs = [(a, b) for a in taus for b in taus if a != b]
    return _fit_bonds("svensson", bonds, prices, weights, pairs)


# --------------------------------------------------------------------------- key-rate durations
def key_rate_durations(
    bond: FixedCouponBond | CashFlows, curve: ZeroCurve, *, bump: float = 1e-4
) -> tuple[float, ...]:
    """Key-rate duration of the cash flows for each pillar of ``curve``.

    Entry ``i`` is ``-(PV(z_i + bump) - PV(z_i - bump)) / (2 * bump * PV)``: the pillar's zero
    rate moves alone and the interpolation spreads the move to the neighbouring segments.
    With ``linear_zero`` the entries sum to the duration for a parallel shift of the zero
    curve, provided no cash flow lies outside the pillars.
    """
    if not isinstance(curve, ZeroCurve):
        raise ValueError("curve must be a ZeroCurve")
    h = _check_positive(bump, "bump")
    flows = bond.cash_flows() if isinstance(bond, FixedCouponBond) else _check_cash_flows(bond)

    def pv(c: ZeroCurve) -> float:
        return math.fsum(a * c.discount(t) for t, a in flows)

    base = pv(curve)
    if base == 0.0:
        raise ValueError("cash_flows have zero present value; durations are undefined")
    return tuple(
        (pv(curve.bumped(-h, i)) - pv(curve.bumped(h, i))) / (2.0 * h * base)
        for i in range(len(curve.times))
    )
