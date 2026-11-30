"""Queue models of the limit order book: next-move probability, durations, queue-reactive model.

**Cont-de Larrard (2013)** - R. Cont and A. de Larrard, "Price dynamics in a Markovian limit
order market", *SIAM Journal on Financial Mathematics* 4(1), 1-25 (2013), DOI 10.1137/110856605,
arXiv:1104.4596.  The best bid and ask queues (sizes ``n`` and ``p`` in units of the average
order) are independent birth-death processes: arrivals at rate ``lam`` and departures
(market orders plus cancellations) at rate ``nu = mu + theta``.  The price moves when a queue
empties: up if the ask queue empties first.  For a balanced flow (``lam = nu`` on both sides)
the probability of an up move does not depend on the rates (their Proposition 2)::

    phi(n, p) = (1 / pi) int_0^pi (2 - cos t - sqrt((2 - cos t)^2 - 1))^p
                                   sin(n t) cos(t / 2) / sin(t / 2) dt

:func:`cont_larrard_prob_up` evaluates it by adaptive quadrature;
:func:`cont_larrard_prob_up_diffusion` is the large-queue limit ``(2/pi) arctan(n/p)``.  For
unequal rates :func:`prob_up_numeric` and :func:`expected_time_numeric` solve the discrete
Dirichlet / mean-exit-time equations on a truncated grid (successive over-relaxation), and
:func:`simulate_next_price_move` is an exact Monte Carlo of the same chain.  The expected time to
the next price move is finite only if some queue drifts to zero (``nu > lam`` on one side); for a
balanced flow its mean is infinite (their Proposition 1).

**Huang-Lehalle-Rosenbaum (2015)** - W. Huang, C.-A. Lehalle and M. Rosenbaum, "Simulating and
analyzing order book data: the queue-reactive model", *Journal of the American Statistical
Association* 110(509), 107-122 (2015), DOI 10.1080/01621459.2014.982278, arXiv:1312.0563.
:class:`QueueReactiveModel` keeps ``n_levels`` queues per side whose limit-order, cancellation
and (best level only) market-order intensities depend on the queue's own size.  This simulator
uses the large-tick simplification of one-tick spread: when the best bid (ask) empties the mid
moves one tick down (up), the far queue on that side is redrawn and the opposite side is
shifted outward with a fresh best queue.  :func:`make_queue_reactive` builds an illustrative
parametric version (arrival ``a exp(-q/s)``, cancellation ``theta q``, constant market rate);
the shapes are not calibrated to any market.  Fill probabilities of a passive order at a queue
position come from :func:`queue_fill_probability` (Monte Carlo under the model's intensities) and,
for constant rates, :func:`fill_probability_markov` (exact, matrix exponential).

All simulations are seeded (``random.Random(seed)``), so equal inputs give equal outputs; none
looks ahead.  Times are in the unit of the supplied rates.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

from vietquant.numerics import quad

from .market_making import metzler_exp_scaled

__all__ = [
    "CLLParams",
    "FillEstimate",
    "NextMoveEstimate",
    "QRPath",
    "QueueReactiveModel",
    "cont_larrard_prob_up",
    "cont_larrard_prob_up_diffusion",
    "expected_time_numeric",
    "fill_probability_markov",
    "make_queue_reactive",
    "prob_up_numeric",
    "queue_fill_probability",
    "simulate_next_price_move",
    "simulate_queue_reactive",
]


def _pos(name: str, value: object, *, strict: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out) or out < 0.0 or (strict and out == 0.0):
        raise ValueError(f"{name} must be a finite number {'> 0' if strict else '>= 0'}")
    return out


def _size(name: str, value: object, low: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{name} must be an integer >= {low}")
    return value


@dataclass(frozen=True, slots=True)
class CLLParams:
    """Rates of the Cont-de Larrard queues: arrival ``lam_*`` and departure ``nu_*`` per side.

    ``nu = mu + theta`` (market orders plus cancellations).  The bid queue is ``n`` and the ask
    queue ``p`` in the functions below.
    """

    lam_bid: float
    nu_bid: float
    lam_ask: float
    nu_ask: float

    def __post_init__(self) -> None:
        for name in ("lam_bid", "nu_bid", "lam_ask", "nu_ask"):
            _pos(name, getattr(self, name))

    @classmethod
    def symmetric(cls, lam: float, nu: float) -> CLLParams:
        """Same rates on both sides."""
        return cls(lam, nu, lam, nu)

    @property
    def balanced(self) -> bool:
        """``lam == nu`` on both sides (exact equality)."""
        return self.lam_bid == self.nu_bid and self.lam_ask == self.nu_ask


# --------------------------------------------------------------------------------------------
# Probability of the next move
# --------------------------------------------------------------------------------------------


def cont_larrard_prob_up(n: int, p: int) -> float:
    """Probability that the next mid move is up, balanced flow (Cont-de Larrard Prop. 2).

    ``n`` orders at the best bid, ``p`` at the best ask (integers; ``n = 0`` gives 0, ``p = 0``
    gives 1, both zero is rejected).  Independent of the arrival rate.  ``phi(n, p) +
    phi(p, n) = 1``.  Adaptive quadrature; accurate to about ``1e-10`` for queues up to a
    few hundred.
    """
    n = _size("n", n)
    p = _size("p", p)
    if n == 0 and p == 0:
        raise ValueError("both queues empty: the next move is undefined")
    if n == 0:
        return 0.0
    if p == 0:
        return 1.0

    def integrand(t: float) -> float:
        one_minus_cos = 2.0 * math.sin(0.5 * t) ** 2
        r = math.asinh(math.sqrt(one_minus_cos * (2.0 + one_minus_cos)))
        return math.exp(-r * p) * math.sin(n * t) * math.cos(0.5 * t) / math.sin(0.5 * t)

    return quad(integrand, 0.0, math.pi, abs_tol=1e-13, rel_tol=1e-12) / math.pi


def cont_larrard_prob_up_diffusion(n: float, p: float) -> float:
    """Diffusion-limit probability of an up move, ``(2 / pi) arctan(n / p)``.

    The balanced flow in the quadrant of queue sizes becomes a driftless planar Brownian
    motion whose exit side has harmonic measure ``(2/pi) arctan(n/p)``; it approximates
    :func:`cont_larrard_prob_up` for large queues (error of order ``1 / n``).
    """
    n = _pos("n", n, strict=False)
    p = _pos("p", p, strict=False)
    if n == 0.0 and p == 0.0:
        raise ValueError("both queues empty: the next move is undefined")
    return 2.0 / math.pi * math.atan2(n, p)


def _grid_solve(
    n: int, p: int, params: CLLParams, cap: int, *, time_mode: bool, tol: float, max_sweeps: int
) -> float:
    lb, nb, la, na = params.lam_bid, params.nu_bid, params.lam_ask, params.nu_ask
    size = cap + 1
    val = [[0.0 if time_mode else 0.5] * size for _ in range(size)]
    if not time_mode:
        for x in range(1, size):
            val[x][0] = 1.0  # ask queue empty: price up
            val[0][x] = 0.0
    omega = 1.0
    if not time_mode and params.balanced:
        omega = 2.0 / (1.0 + math.sin(math.pi / (cap + 1)))
    for _ in range(max_sweeps):
        change = 0.0
        for x in range(1, size):
            col = val[x]
            up, dn = val[x + 1] if x < cap else None, val[x - 1]
            for y in range(1, size):
                total = nb + na
                acc = nb * dn[y] + na * col[y - 1]
                if x < cap and up is not None:
                    total += lb
                    acc += lb * up[y]
                if y < cap:
                    total += la
                    acc += la * col[y + 1]
                new = ((1.0 if time_mode else 0.0) + acc) / total
                new = col[y] + omega * (new - col[y])
                change = max(change, abs(new - col[y]))
                col[y] = new
        if change < tol:
            return val[n][p]
    raise ValueError("grid solver did not converge; increase cap or max_sweeps")


def _check_grid(n: int, p: int, cap: int | None) -> int:
    n = _size("n", n)
    p = _size("p", p)
    if n == 0 or p == 0:
        raise ValueError("n and p must be >= 1 for the grid solvers")
    c = 4 * max(n, p) + 20 if cap is None else _size("cap", cap, max(n, p) + 1)
    return c


def prob_up_numeric(
    n: int,
    p: int,
    params: CLLParams,
    *,
    cap: int | None = None,
    tol: float = 1e-12,
    max_sweeps: int = 200_000,
) -> float:
    """Probability that the next mid move is up for any rates (discrete chain, grid solution).

    Solves ``phi(x, y) R = lam_b phi(x+1, y) + nu_b phi(x-1, y) + lam_a phi(x, y+1) + nu_a
    phi(x, y-1)`` with ``phi(x, 0) = 1``, ``phi(0, y) = 0`` on ``[0, cap]^2`` (arrivals beyond
    ``cap`` rejected) by SOR.  ``cap`` defaults to ``4 max(n, p) + 20``; a truncation error remains
    when queues drift upward.  Reproduces :func:`cont_larrard_prob_up` for balanced rates.
    """
    c = _check_grid(n, p, cap)
    return _grid_solve(n, p, params, c, time_mode=False, tol=tol, max_sweeps=max_sweeps)


def expected_time_numeric(
    n: int,
    p: int,
    params: CLLParams,
    *,
    cap: int | None = None,
    tol: float = 1e-11,
    max_sweeps: int = 200_000,
) -> float:
    """Expected time until the next mid move (discrete chain, truncated-grid solution).

    Finite only if one queue drifts to zero (``nu > lam`` on the bid or the ask side); otherwise
    ``ValueError`` (the mean is infinite for balanced flow, Cont-de Larrard Prop. 1).  For a
    queue that drifts upward the reflecting cap bounds the answer: increase ``cap`` to check.
    """
    if params.nu_bid <= params.lam_bid and params.nu_ask <= params.lam_ask:
        raise ValueError("expected time is infinite unless nu > lam on at least one side")
    c = _check_grid(n, p, cap)
    return _grid_solve(n, p, params, c, time_mode=True, tol=tol, max_sweeps=max_sweeps)


@dataclass(frozen=True, slots=True)
class NextMoveEstimate:
    """Monte Carlo estimate of the next mid move from queue sizes ``(n, p)``.

    ``censored`` paths hit ``max_events`` without a move and are excluded from every average.
    """

    prob_up: float
    prob_up_se: float
    mean_time: float
    mean_time_se: float
    n_paths: int
    censored: int


def simulate_next_price_move(
    n: int,
    p: int,
    params: CLLParams,
    *,
    n_paths: int = 5000,
    seed: int = 0,
    max_events: int = 20_000,
) -> NextMoveEstimate:
    """Exact simulation of the Cont-de Larrard queues until one empties (seeded)."""
    n = _size("n", n, 1)
    p = _size("p", p, 1)
    n_paths = _size("n_paths", n_paths, 2)
    max_events = _size("max_events", max_events, 1)
    rng = random.Random(seed)
    lb, nb, la, na = params.lam_bid, params.nu_bid, params.lam_ask, params.nu_ask
    total = lb + nb + la + na
    c1, c2, c3 = lb / total, (lb + nb) / total, (lb + nb + la) / total
    ups = 0
    times: list[float] = []
    censored = 0
    for _ in range(n_paths):
        x, y = n, p
        elapsed = 0.0
        for _ in range(max_events):
            elapsed += rng.expovariate(total)
            u = rng.random()
            if u < c1:
                x += 1
            elif u < c2:
                x -= 1
                if x == 0:
                    break
            elif u < c3:
                y += 1
            else:
                y -= 1
                if y == 0:
                    ups += 1
                    break
        else:
            censored += 1
            continue
        times.append(elapsed)
    done = len(times)
    if done < 2:
        raise ValueError("almost every path was censored; raise max_events")
    prob = ups / done
    mean_t = sum(times) / done
    var_t = sum((t - mean_t) ** 2 for t in times) / (done - 1)
    return NextMoveEstimate(
        prob,
        math.sqrt(prob * (1.0 - prob) / done),
        mean_t,
        math.sqrt(var_t / done),
        n_paths,
        censored,
    )


# --------------------------------------------------------------------------------------------
# Queue-reactive model
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QueueReactiveModel:
    """Queue-reactive order book: size-dependent intensities per level.

    ``limit_rate(level, size)`` and ``cancel_rate(level, size)`` are the total rates of limit
    arrivals and cancellations of a queue (``level`` 1 is the best), ``market_rate(size)`` the
    rate of market orders at the best queue of one side (zero for an empty queue), each shared
    by both sides.  ``refill_mean >= 1`` is the mean (geometric) size of a queue drawn fresh after
    a price move.
    """

    n_levels: int
    limit_rate: Callable[[int, int], float]
    cancel_rate: Callable[[int, int], float]
    market_rate: Callable[[int], float]
    refill_mean: float = 3.0

    def __post_init__(self) -> None:
        _size("n_levels", self.n_levels, 1)
        if not math.isfinite(self.refill_mean) or self.refill_mean < 1.0:
            raise ValueError("refill_mean must be >= 1")


def make_queue_reactive(
    *,
    n_levels: int = 2,
    limit_base: float = 2.0,
    limit_scale: float = 5.0,
    cancel_per_order: float = 0.5,
    market_rate: float = 1.0,
    refill_mean: float = 3.0,
) -> QueueReactiveModel:
    """Illustrative parametric queue-reactive model.

    Arrivals ``limit_base * exp(-size / limit_scale)`` (crowded queues attract less flow),
    cancellations ``cancel_per_order * size`` (each order cancels independently) and a constant
    market-order rate at the best queue.  Not calibrated to any market.
    """
    lb = _pos("limit_base", limit_base, strict=False)
    ls = _pos("limit_scale", limit_scale)
    cp = _pos("cancel_per_order", cancel_per_order, strict=False)
    mr = _pos("market_rate", market_rate, strict=False)
    return QueueReactiveModel(
        n_levels,
        lambda _level, size: lb * math.exp(-size / ls),
        lambda _level, size: cp * size,
        lambda size: mr if size > 0 else 0.0,
        refill_mean,
    )


def _fresh(rng: random.Random, mean: float) -> int:
    if mean <= 1.0:
        return 1
    q = 1.0 - 1.0 / mean
    return int(math.log(1.0 - rng.random()) / math.log(q)) + 1


@dataclass(frozen=True, slots=True)
class QRPath:
    """Result of :func:`simulate_queue_reactive`.

    ``move_times`` / ``move_dirs`` list every mid move (``+1`` up, ``-1`` down), ``mean_bid`` and
    ``mean_ask`` are the time-averaged queue sizes per level (best first), ``final_*`` the state at
    the end and ``duration`` the elapsed time.
    """

    n_events: int
    duration: float
    move_times: tuple[float, ...]
    move_dirs: tuple[int, ...]
    mean_bid: tuple[float, ...]
    mean_ask: tuple[float, ...]
    final_bid: tuple[int, ...]
    final_ask: tuple[int, ...]

    @property
    def mid_ticks(self) -> int:
        """Net mid displacement in ticks."""
        return sum(self.move_dirs)


def simulate_queue_reactive(
    model: QueueReactiveModel,
    n_events: int,
    *,
    seed: int = 0,
    initial_bid: tuple[int, ...] | None = None,
    initial_ask: tuple[int, ...] | None = None,
) -> QRPath:
    """Gillespie simulation of ``n_events`` book events (seeded).

    The initial queues default to ``round(refill_mean)`` in every level.
    """
    n_events = _size("n_events", n_events, 1)
    k = model.n_levels
    start = max(1, round(model.refill_mean))
    bid = list(initial_bid) if initial_bid is not None else [start] * k
    ask = list(initial_ask) if initial_ask is not None else [start] * k
    if len(bid) != k or len(ask) != k or min(bid + ask) < 0 or bid[0] == 0 or ask[0] == 0:
        raise ValueError("initial queues need n_levels entries, >= 0, best queues >= 1")
    rng = random.Random(seed)
    now = 0.0
    area_b = [0.0] * k
    area_a = [0.0] * k
    move_times: list[float] = []
    move_dirs: list[int] = []
    for _ in range(n_events):
        # channels: (side, level, kind, rate); side 0 bid, 1 ask; kind 0 limit, 1 cancel, 2 market
        channels: list[tuple[int, int, int, float]] = []
        total = 0.0
        for side, book in ((0, bid), (1, ask)):
            for lvl in range(k):
                size = book[lvl]
                for kind, rate in (
                    (0, model.limit_rate(lvl + 1, size)),
                    (1, model.cancel_rate(lvl + 1, size) if size > 0 else 0.0),
                    (2, model.market_rate(size) if (lvl == 0 and size > 0) else 0.0),
                ):
                    if rate < 0.0 or not math.isfinite(rate):
                        raise ValueError("intensities must be finite and nonnegative")
                    if rate > 0.0:
                        channels.append((side, lvl, kind, rate))
                        total += rate
        if total <= 0.0:
            raise ValueError("all intensities are zero: the book is frozen")
        dt = rng.expovariate(total)
        for lvl in range(k):
            area_b[lvl] += bid[lvl] * dt
            area_a[lvl] += ask[lvl] * dt
        now += dt
        u = rng.random() * total
        side, lvl, kind = channels[-1][:3]
        for ch in channels:
            u -= ch[3]
            if u < 0.0:
                side, lvl, kind = ch[:3]
                break
        book = bid if side == 0 else ask
        book[lvl] += 1 if kind == 0 else -1
        if lvl == 0 and book[0] == 0:
            other = ask if side == 0 else bid
            book[:] = [*book[1:], _fresh(rng, model.refill_mean)]
            other[:] = [_fresh(rng, model.refill_mean), *other[:-1]]
            move_times.append(now)
            move_dirs.append(-1 if side == 0 else 1)
    return QRPath(
        n_events,
        now,
        tuple(move_times),
        tuple(move_dirs),
        tuple(a / now for a in area_b),
        tuple(a / now for a in area_a),
        tuple(bid),
        tuple(ask),
    )


# --------------------------------------------------------------------------------------------
# Fill probability of a queue position
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FillEstimate:
    """Monte Carlo probability that a passive order fills within the horizon."""

    prob: float
    se: float
    n_paths: int


def queue_fill_probability(
    model: QueueReactiveModel,
    ahead: int,
    *,
    horizon: float,
    behind: int = 0,
    n_paths: int = 2000,
    seed: int = 0,
) -> FillEstimate:
    """Probability that a passive order at the best queue is filled within ``horizon``.

    The order joins with ``ahead`` orders in front and ``behind`` behind (level 1, FIFO).  It is
    filled when a market order reaches it; cancellations remove one of the other orders
    uniformly (rate ``cancel_rate(1, q) / q`` per order, ``q`` the total size including the
    order), arrivals join behind, and the order itself is never cancelled.  Rates follow the
    model's size-dependent intensities.  Seeded Monte Carlo.
    """
    ahead = _size("ahead", ahead)
    behind = _size("behind", behind)
    n_paths = _size("n_paths", n_paths, 2)
    h = _pos("horizon", horizon)
    rng = random.Random(seed)
    fills = 0
    for _ in range(n_paths):
        a, b = ahead, behind
        t = 0.0
        while True:
            q = a + b + 1
            lim = model.limit_rate(1, q)
            can = model.cancel_rate(1, q) * (a + b) / q
            mkt = model.market_rate(q)
            total = lim + can + mkt
            if total <= 0.0:
                break
            t += rng.expovariate(total)
            if t > h:
                break
            u = rng.random() * total
            if u < lim:
                b += 1
            elif u < lim + can:
                if rng.random() * (a + b) < a:
                    a -= 1
                else:
                    b -= 1
            elif a == 0:
                fills += 1
                break
            else:
                a -= 1
    prob = fills / n_paths
    return FillEstimate(prob, math.sqrt(prob * (1.0 - prob) / n_paths), n_paths)


def fill_probability_markov(
    ahead: int, market_rate: float, cancel_rate: float, horizon: float
) -> float:
    """Exact fill probability with constant market rate ``m`` and per-order cancel rate ``c``.

    The number of orders ahead falls from ``k`` to ``k - 1`` at rate ``m + c k`` and the order
    fills at rate ``m`` once it is first; the probability of having filled by ``horizon`` is an
    entry of the matrix exponential of that generator.  With ``c = 0`` it equals
    ``P(Poisson(m horizon) >= ahead + 1)``.  Independent of arrivals behind the order.
    """
    ahead = _size("ahead", ahead)
    m = _pos("market_rate", market_rate)
    c = _pos("cancel_rate", cancel_rate, strict=False)
    h = _pos("horizon", horizon, strict=False)
    size = ahead + 2
    gen = [[0.0] * size for _ in range(size)]
    for kk in range(ahead + 1):
        gen[kk][kk] = -(m + c * kk)
        gen[kk][kk - 1 if kk > 0 else size - 1] = m + c * kk
    e, log_scale = metzler_exp_scaled(gen, h)
    return min(1.0, e[ahead][size - 1] * math.exp(log_scale))
