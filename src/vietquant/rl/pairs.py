"""Pairs-trading / statistical-arbitrage environment on a cointegrated pair.

Task.  Trade the *spread* of two assets ``A`` and ``B`` whose log prices are cointegrated
(Engle and Granger 1987): ``s_t = log A_t - alpha_t - beta_t log B_t`` is stationary and mean
reverting, so going long the spread when it is low and short when it is high earns the
reversion.  One unit of spread position is ``+N`` notional of ``A`` against ``-beta N`` notional
of ``B`` (``N = leverage * initial_equity``), the hedge that makes the P&L track ``ds``.

Data.  Without ``data`` each episode draws a fresh pair from
:func:`vietquant.synth.cointegrated_pair` (common random-walk trend + Ornstein-Uhlenbeck
spread; parameters ``beta``, ``kappa``, ``sigma_spread``, ``sigma_common``, ``p0``).  With a
:class:`~vietquant.data.bars.MarketData` and two symbols the closes of the common timestamps
are used; ``episode_length`` then cuts a random window per episode (the whole series if it is
``None``).

Causal estimation.  Everything the agent observes at bar ``t`` uses closes up to and including
``t``.  Logs are centred on the first bar of the episode, then

* ``hedge="kalman"``: the dynamic regression ``log A = alpha + beta log B`` with random-walk
  coefficients is tracked by a Kalman filter (:func:`kalman_hedge`; state noise
  ``delta / (1 - delta)``, observation variance ``kalman_obs_var``; Chan 2013, ch. 3;
  Montana, Triantafyllopoulos and Tsagaris 2009);
* ``hedge="rolling_ols"``: OLS on the last ``hedge_window`` bars (:func:`rolling_ols_hedge`);
* ``hedge="fixed"``: ``beta = fixed_hedge``, no intercept.

The spread uses the *updated* coefficients at ``t``; ``zscore`` standardises it with the
rolling mean and standard deviation of the last ``zscore_window`` spreads (the spreads
computed online, not re-estimated retrospectively).

Observation: ``zscore`` (clipped to +-5), ``velocity`` (one-bar change of the z-score,
clipped to +-5), ``half_life`` (bars, from an AR(1) fit ``s_t = c + b s_{t-1}`` over the
window, ``-ln 2 / ln b``; 0 if ``b <= 0``, ``half_life_cap`` if ``b >= 1``), ``position`` and
``time_remaining``.

Actions.  ``actions="discrete"``: ``0`` short spread, ``1`` flat, ``2`` long spread.
``actions="continuous"``: a spread position in ``[-1, 1]``.  The order is decided on bar
``t`` and filled at the close of bar ``t + 1`` (no fill at a price already seen), so a
position earns from ``t + 1`` on.  Costs ``commission_bps + slippage_bps`` apply to the
traded notional of *both* legs.  Between trades the share counts are held; a new position
from flat (or a sign flip) locks the hedge ratio of the decision bar, and ``rehedge=True``
re-hedges to the current ratio and re-sizes at every step instead (more turnover).  At the last
bar open positions are closed (``liquidate_at_end``) and charged.

Reward: ``(equity_{t+1} - equity_t) / initial_equity``, i.e. spread P&L net of costs.  With
``gross_pnl = shares_A (A_{t+1} - A_t) + shares_B (B_{t+1} - B_t)`` of the position held
into the bar and ``cost`` the fees of the fills at ``t + 1``, ``reward = (gross_pnl - cost) /
initial_equity`` exactly and the rewards of an episode sum to the total net return.  ``info``
also reports ``equity``, ``position``, ``hedge_ratio`` (the locked one), ``hedge_estimate``,
``spread``, ``spread_std``, ``zscore``, the prices, the shares, ``commission``, ``slippage``
and ``turnover`` (traded notional / ``N``).

Baselines (:func:`baseline_policies`): ``flat`` (the buy-and-hold of nothing: zero reward),
``bollinger`` (Gatev, Goetzmann and Rouwenhorst 2006: open at ``|z| > 2``, close at the
mean) and ``bertram`` (:func:`ou_threshold`: Bertram 2010's return-rate-maximising OU
entry/exit level given the round-trip cost, applied symmetrically to the z-score).

Bertram's level is the continuous-time optimum for a *known* OU spread; with daily bars,
one-bar fill delay and an estimated z-score, wider levels do better (about 1.2 instead of 0.5
std on the default synthetic pair), so ``bertram`` is a reference, not an upper bound.

Limits: no borrow cost on the short leg, no financing of the cash balance, no market impact
beyond ``slippage_bps``, one bar of execution delay, and a stationary synthetic spread is
the best case: on real pairs cointegration breaks, so beating ``flat`` here proves little.
"""

from __future__ import annotations

import bisect
import copy
import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from vietquant.data.bars import MarketData
from vietquant.rl.core import Action, Env, Info, Observation, StepResult
from vietquant.rl.spaces import Box, Discrete
from vietquant.rl.trading import (
    check_flag,
    check_int,
    check_keys,
    check_number,
    load_market,
    parse_time,
)

_CONFIG_KEYS = {
    "data",
    "symbols",
    "episode_length",
    "warmup",
    "hedge",
    "fixed_hedge",
    "hedge_window",
    "zscore_window",
    "delta",
    "kalman_obs_var",
    "actions",
    "commission_bps",
    "slippage_bps",
    "rehedge",
    "leverage",
    "initial_equity",
    "liquidate_at_end",
    "beta",
    "kappa",
    "sigma_spread",
    "sigma_common",
    "p0",
    "half_life_cap",
    "seed",
}
_SEED_STRIDE = 1_000_003
OBSERVATION_NAMES = ("zscore", "velocity", "half_life", "position", "time_remaining")
DISCRETE_POSITIONS = (-1.0, 0.0, 1.0)
DISCRETE_NAMES = ("short_spread", "flat", "long_spread")
Policy = Callable[..., Action]


# ------------------------------------------------------------------ estimators


def kalman_hedge(
    log_a: Sequence[float],
    log_b: Sequence[float],
    *,
    delta: float = 1e-5,
    obs_var: float = 1e-3,
    initial_hedge: float = 1.0,
    prior: tuple[float, float] = (0.1, 1.0),
) -> tuple[list[float], list[float]]:
    """Filtered ``(alpha_t, beta_t)`` of ``log A = alpha + beta log B`` (random-walk state).

    State ``theta = (alpha, beta)`` with transition noise ``V_w = delta/(1-delta) I``,
    observation ``y_t = [1, x_t] theta + e_t`` of variance ``obs_var``; both series are
    centred on their first value.  The estimate at ``t`` uses observations ``0..t`` only.
    Returns ``(alpha, beta)`` per bar, in the *centred* coordinates (so ``alpha`` is the
    intercept after subtracting ``log A_0 - beta log B_0``).
    """
    n = len(log_a)
    if n != len(log_b) or n < 1:
        raise ValueError("log_a and log_b must be non-empty and equally long")
    if not 0.0 < delta < 1.0 or obs_var <= 0.0:
        raise ValueError("delta must be in (0, 1) and obs_var positive")
    q = delta / (1.0 - delta)
    y0, x0 = log_a[0], log_b[0]
    alpha, beta = 0.0, initial_hedge
    p00, p01, p11 = prior[0], 0.0, prior[1]
    alphas: list[float] = []
    betas: list[float] = []
    for t in range(n):
        y, x = log_a[t] - y0, log_b[t] - x0
        p00 += q
        p11 += q
        error = y - alpha - beta * x
        s = p00 + 2.0 * x * p01 + x * x * p11 + obs_var
        k0, k1 = (p00 + x * p01) / s, (p01 + x * p11) / s
        h0, h1 = p00 + x * p01, p01 + x * p11
        alpha += k0 * error
        beta += k1 * error
        p00 -= k0 * h0
        p01 -= k0 * h1
        p11 -= k1 * h1
        alphas.append(alpha)
        betas.append(beta)
    return alphas, betas


def rolling_ols_hedge(
    log_a: Sequence[float], log_b: Sequence[float], window: int
) -> tuple[list[float], list[float]]:
    """OLS ``(alpha_t, beta_t)`` over the last ``window`` bars ending at ``t`` (centred logs).

    With fewer than 3 bars, or a degenerate regressor, ``(0, 1)`` is returned.
    """
    n = len(log_a)
    if n != len(log_b) or n < 1 or window < 3:
        raise ValueError("log series must be equally long and window at least 3")
    y0, x0 = log_a[0], log_b[0]
    ys = [v - y0 for v in log_a]
    xs = [v - x0 for v in log_b]
    sx = [0.0]
    sy = [0.0]
    sxx = [0.0]
    sxy = [0.0]
    for x, y in zip(xs, ys, strict=True):
        sx.append(sx[-1] + x)
        sy.append(sy[-1] + y)
        sxx.append(sxx[-1] + x * x)
        sxy.append(sxy[-1] + x * y)
    alphas: list[float] = []
    betas: list[float] = []
    for t in range(n):
        lo, hi = max(0, t + 1 - window), t + 1
        m = hi - lo
        if m < 3:
            alphas.append(0.0)
            betas.append(1.0)
            continue
        a, b = sx[hi] - sx[lo], sy[hi] - sy[lo]
        var = m * (sxx[hi] - sxx[lo]) - a * a
        if var <= 1e-18:
            alphas.append(0.0)
            betas.append(1.0)
            continue
        beta = (m * (sxy[hi] - sxy[lo]) - a * b) / var
        alphas.append((b - beta * a) / m)
        betas.append(beta)
    return alphas, betas


def half_life_ar1(values: Sequence[float], cap: float) -> float:
    """Mean-reversion half-life in bars from ``s_t = c + b s_{t-1} + e``: ``-ln 2 / ln b``.

    ``0`` if ``b <= 0`` (reverts within a bar), ``cap`` if ``b >= 1`` or the fit is
    degenerate; always at most ``cap``.
    """
    n = len(values) - 1
    if n < 3:
        return cap
    xs, ys = values[:-1], values[1:]
    mx, my = sum(xs) / n, sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var <= 1e-18:
        return cap
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / var
    if b <= 0.0:
        return 0.0
    if b >= 1.0:
        return cap
    return min(-math.log(2.0) / math.log(b), cap)


def erfi(x: float) -> float:
    """Imaginary error function ``(2/sqrt(pi)) sum x^{2n+1} / (n! (2n+1))`` (series)."""
    term, total, n = x, x, 0
    while abs(term) > 1e-17 * abs(total) and n < 500:
        n += 1
        term *= x * x / n
        total += term / (2 * n + 1)
    return 2.0 / math.sqrt(math.pi) * total


def ou_threshold(cost_z: float) -> float:
    """Bertram's (2010) optimal symmetric entry level, in units of the stationary std.

    For ``dX = -kappa X dt + sigma dW`` with round-trip cost ``c``, a long position opened at
    ``-m`` and closed at ``+m`` (and symmetrically short) earns ``2m - c`` per cycle of
    expected duration ``(pi/kappa)(erfi(m sqrt(kappa)/sigma) - erfi(-m sqrt(kappa)/sigma))``.
    In units of the stationary standard deviation ``sigma/sqrt(2 kappa)`` the cycle time is
    proportional to ``erfi(m / sqrt 2)`` and the maximiser of ``(2m - c) / erfi(m / sqrt 2)``
    depends on the cost ``cost_z`` (also in those units) alone.  Found by golden-section
    search (the objective is unimodal on ``m > c/2``); ``cost_z = 0`` returns ``1e-3``.

    Reference: Bertram, "Analytic solutions for optimal statistical arbitrage trading",
    Physica A 389 (2010) 2234-2243.
    """
    if cost_z < 0.0 or not math.isfinite(cost_z):
        raise ValueError("cost_z must be finite and nonnegative")
    if cost_z == 0.0:
        return 1e-3

    def rate(m: float) -> float:
        return (2.0 * m - cost_z) / erfi(m / math.sqrt(2.0))

    lo, hi = cost_z / 2.0 + 1e-9, max(cost_z, 1.0) + 6.0
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
    for _ in range(200):
        if rate(c) > rate(d):
            hi, d = d, c
            c = hi - phi * (hi - lo)
        else:
            lo, c = c, d
            d = lo + phi * (hi - lo)
        if hi - lo < 1e-10:
            break
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------ features


class _Features:
    """Causal per-bar features of one price pair."""

    __slots__ = ("alpha", "beta", "half_life", "spread", "spread_std", "velocity", "z")

    def __init__(
        self,
        price_a: Sequence[float],
        price_b: Sequence[float],
        env: PairsTradingEnv,
    ) -> None:
        log_a = [math.log(v) for v in price_a]
        log_b = [math.log(v) for v in price_b]
        if env.hedge == "kalman":
            alpha, beta = kalman_hedge(log_a, log_b, delta=env.delta, obs_var=env.kalman_obs_var)
        elif env.hedge == "rolling_ols":
            alpha, beta = rolling_ols_hedge(log_a, log_b, env.hedge_window)
        else:
            alpha = [0.0] * len(log_a)
            beta = [env.fixed_hedge] * len(log_a)
        y0, x0 = log_a[0], log_b[0]
        spread = [
            (la - y0) - al - be * (lb - x0)
            for la, lb, al, be in zip(log_a, log_b, alpha, beta, strict=True)
        ]
        window = env.zscore_window
        z: list[float] = []
        std: list[float] = []
        half: list[float] = []
        for t in range(len(spread)):
            w = spread[max(0, t + 1 - window) : t + 1]
            mean = sum(w) / len(w)
            sd = math.sqrt(sum((v - mean) ** 2 for v in w) / len(w)) if len(w) > 1 else 0.0
            std.append(sd)
            z.append(0.0 if sd <= 1e-12 else (spread[t] - mean) / sd)
            half.append(half_life_ar1(w, env.half_life_cap) if len(w) > 3 else env.half_life_cap)
        self.alpha, self.beta, self.spread = alpha, beta, spread
        self.z, self.spread_std, self.half_life = z, std, half
        self.velocity = [0.0] + [b - a for a, b in zip(z, z[1:], strict=False)]


# ------------------------------------------------------------------ environment


class PairsTradingEnv(Env):
    """Statistical arbitrage on one pair (see the module docstring)."""

    id: ClassVar[str] = "vietquant/PairsTrading-v0"
    observation_names = OBSERVATION_NAMES

    def __init__(
        self,
        data: MarketData | None = None,
        symbols: Sequence[str] | None = None,
        *,
        episode_length: int | None = None,
        warmup: int = 60,
        hedge: str = "kalman",
        fixed_hedge: float = 1.0,
        hedge_window: int = 60,
        zscore_window: int = 40,
        delta: float = 1e-5,
        kalman_obs_var: float = 1e-3,
        actions: str = "discrete",
        commission_bps: float = 5.0,
        slippage_bps: float = 2.0,
        rehedge: bool = False,
        leverage: float = 1.0,
        initial_equity: float = 1.0,
        liquidate_at_end: bool = True,
        beta: float = 1.0,
        kappa: float = 0.05,
        sigma_spread: float = 0.01,
        sigma_common: float = 0.01,
        p0: float = 100.0,
        half_life_cap: float = 100.0,
        seed: int = 0,
    ) -> None:
        if hedge not in ("kalman", "rolling_ols", "fixed"):
            raise ValueError("hedge must be 'kalman', 'rolling_ols' or 'fixed'")
        if actions not in ("discrete", "continuous"):
            raise ValueError("actions must be 'discrete' or 'continuous'")
        self.hedge = hedge
        self.fixed_hedge = check_number(fixed_hedge, "fixed_hedge", 0.01, 100.0)
        self.hedge_window = check_int(hedge_window, "hedge_window", 3, 10_000)
        self.zscore_window = check_int(zscore_window, "zscore_window", 5, 10_000)
        self.warmup = check_int(warmup, "warmup", 5, 100_000)
        need = max(self.zscore_window, self.hedge_window if hedge == "rolling_ols" else 0)
        if self.warmup < need:
            raise ValueError(f"warmup must be at least {need} (the longest estimation window)")
        self.delta = check_number(delta, "delta", 1e-12, 0.5)
        self.kalman_obs_var = check_number(kalman_obs_var, "kalman_obs_var", 1e-12, 10.0)
        self.continuous = actions == "continuous"
        self.commission_bps = check_number(commission_bps, "commission_bps", 0.0, 1000.0)
        self.slippage_bps = check_number(slippage_bps, "slippage_bps", 0.0, 1000.0)
        self.rehedge = check_flag(rehedge, "rehedge")
        self.leverage = check_number(leverage, "leverage", 1e-6, 100.0)
        self.initial_equity = check_number(initial_equity, "initial_equity", 1e-9, 1e15)
        self.liquidate_at_end = check_flag(liquidate_at_end, "liquidate_at_end")
        self.beta = check_number(beta, "beta", 0.01, 100.0)
        self.kappa = check_number(kappa, "kappa", 1e-4, 5.0)
        self.sigma_spread = check_number(sigma_spread, "sigma_spread", 1e-6, 1.0)
        self.sigma_common = check_number(sigma_common, "sigma_common", 0.0, 1.0)
        self.p0 = check_number(p0, "p0", 1e-6, 1e12)
        self.half_life_cap = check_number(half_life_cap, "half_life_cap", 1.0, 1e6)
        self.seed = check_int(seed, "seed", 0, 2**63 - 1)
        self._series: tuple[list[float], list[float]] | None = None
        self._ts: list[int] = []
        self._fixed: _Features | None = None
        self.symbols: tuple[str, str] | None = None
        if data is not None:
            self.symbols, self._series, self._ts = self._pair_from_data(data, symbols)
        elif symbols is not None:
            raise ValueError("symbols needs data")
        if episode_length is None:
            episode_length = None if data is not None else 300
        if episode_length is not None:
            episode_length = check_int(episode_length, "episode_length", 5, 1_000_000)
        self.episode_length = episode_length
        #: decision bars of fixed data lie in ``[_lo, _hi - 1]``; bar ``_hi`` is the last one seen
        self._lo = self.warmup
        self._hi = len(self._ts) - 1
        self._first = self.warmup
        if self._series is not None:
            available = self._hi - self._lo
            if available < 5 or (episode_length is not None and episode_length > available):
                raise ValueError("data is too short for warmup and episode_length")
            self._fixed = _Features(*self._series, self)
        if self.continuous:
            self.action_space: Discrete | Box = Box((-1.0,), (1.0,))
            self.action_names: tuple[str, ...] = ("spread_position",)
        else:
            self.action_space = Discrete(3)
            self.action_names = DISCRETE_NAMES
        self.observation_space = Box(
            (-5.0, -5.0, 0.0, -1.0, 0.0), (5.0, 5.0, self.half_life_cap, 1.0, 1.0)
        )
        self._base_seed = self.seed
        self._episode = 0
        self._active = False
        self._a: list[float] = []
        self._b: list[float] = []
        self._f: _Features | None = None
        self._t = 0
        self._last = 0
        self._cash = 0.0
        self._qa = self._qb = 0.0
        self._pos = 0.0
        self._beta_ref = 1.0
        self._equity = initial_equity

    # ---- construction ---------------------------------------------------------------
    @staticmethod
    def _pair_from_data(
        data: MarketData, symbols: Sequence[str] | None
    ) -> tuple[tuple[str, str], tuple[list[float], list[float]], list[int]]:
        names = tuple(symbols) if symbols is not None else data.symbols[:2]
        if len(names) != 2 or names[0] == names[1] or any(s not in data.symbols for s in names):
            raise ValueError("symbols must name two different symbols present in the data")
        ts_a, close_a = data.series(names[0], "close")
        ts_b, close_b = data.series(names[1], "close")
        common = sorted(set(ts_a) & set(ts_b))
        pa = dict(zip(ts_a, close_a, strict=True))
        pb = dict(zip(ts_b, close_b, strict=True))
        return (
            (names[0], names[1]),
            ([float(pa[t]) for t in common], [float(pb[t]) for t in common]),
            common,
        )

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> PairsTradingEnv:
        """Build from a JSON-ready mapping.

        Keys (all optional): ``data`` (lab data config such as ``{"csv": "bars.csv"}``; default
        synthetic cointegrated pairs), ``symbols`` (two names; default the first two of the
        data), ``episode_length``, ``warmup``, ``hedge`` (``"kalman"``, ``"rolling_ols"``,
        ``"fixed"``), ``fixed_hedge``, ``hedge_window``, ``zscore_window``, ``delta``,
        ``kalman_obs_var``, ``actions`` (``"discrete"``/``"continuous"``), ``commission_bps``,
        ``slippage_bps``, ``rehedge``, ``leverage``, ``initial_equity``, ``liquidate_at_end``,
        synthetic pair parameters ``beta``, ``kappa``, ``sigma_spread``, ``sigma_common``,
        ``p0``, ``half_life_cap`` and ``seed``.
        """
        config = check_keys(config, _CONFIG_KEYS)
        kwargs = {k: v for k, v in config.items() if k not in ("data", "symbols")}
        symbols = config.get("symbols")
        if symbols is not None and (
            isinstance(symbols, (str, bytes))
            or not isinstance(symbols, Sequence)
            or not all(isinstance(s, str) for s in symbols)
        ):
            raise ValueError("symbols must be a list of two strings")
        data = None
        if config.get("data") is not None:
            data = load_market(config["data"], list(symbols or ["A", "B"]))
        return cls(data, symbols, **kwargs)

    # ---- accessors ------------------------------------------------------------------
    @property
    def nominal_hedge(self) -> float:
        """The true (synthetic) or fixed hedge ratio used to size baselines' cost, else 1."""
        if self.hedge == "fixed":
            return self.fixed_hedge
        return self.beta if self._series is None else 1.0

    @property
    def nominal_spread_std(self) -> float | None:
        """Stationary std of the synthetic spread ``sigma_spread / sqrt(2 kappa)``."""
        if self._series is not None:
            return None
        return self.sigma_spread / math.sqrt(2.0 * self.kappa)

    def action_for_position(self, position: float) -> Action:
        """The action closest to the spread position ``position`` in ``[-1, 1]``."""
        position = min(max(float(position), -1.0), 1.0)
        if self.continuous:
            return (position,)
        return min(range(3), key=lambda i: abs(DISCRETE_POSITIONS[i] - position))

    @property
    def uses_fixed_data(self) -> bool:
        """True when built from ``data`` (fixed bars); False for per-episode synthetic pairs."""
        return self._series is not None

    @property
    def bar_times(self) -> tuple[int, ...]:
        """Timestamps (ns, UTC) of the bars both symbols share (empty for synthetic pairs)."""
        return tuple(self._ts)

    def split(self, *, start: str | None = None, end: str | None = None) -> PairsTradingEnv:
        """A sibling env whose *decision* bars lie in ``[start, end]`` (ISO, inclusive).

        Bars before ``start`` stay available as causal history (hedge and z-score estimation
        run over the whole prefix, so features at the first decision equal the full-series
        ones).  Bars after ``end`` are never used: the last decision is the bar before
        ``end``'s last bar, whose close is the final fill.  Needs fixed data and a window with
        at least ``episode_length`` decisions (and 5 in any case).  For disjoint train/test
        windows give non-overlapping ranges.
        """
        if self._series is None:
            raise ValueError(
                "split needs data: synthetic pairs are redrawn per episode seed, "
                "so use disjoint seeds for train and test"
            )
        start_ns, end_ns = parse_time(start, "start"), parse_time(end, "end")
        lo = self._lo if start_ns is None else max(self._lo, bisect.bisect_left(self._ts, start_ns))
        hi = (
            self._hi if end_ns is None else min(self._hi, bisect.bisect_right(self._ts, end_ns) - 1)
        )
        window = hi - lo
        if window < 5 or (self.episode_length is not None and self.episode_length > window):
            raise ValueError("start/end leave too few decision bars for warmup and episode_length")
        child = copy.copy(self)
        child._lo, child._hi = lo, hi
        child._series = (self._series[0][: hi + 1], self._series[1][: hi + 1])
        child._ts = self._ts[: hi + 1]
        child._fixed = _Features(*child._series, child)
        child._active = False
        return child

    # ---- dynamics -------------------------------------------------------------------
    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        if seed is not None:
            self._base_seed = check_int(seed, "seed", -(2**63), 2**63 - 1)
            self._episode = 0
        rng = random.Random(self._base_seed * _SEED_STRIDE + self._episode)
        self._episode += 1
        if self._series is None:
            from vietquant.synth import cointegrated_pair

            assert self.episode_length is not None
            n_bars = self.warmup + self.episode_length + 1
            self._a, self._b = cointegrated_pair(
                n_bars - 1,
                rng,
                beta=self.beta,
                kappa=self.kappa,
                sigma_spread=self.sigma_spread,
                sigma_common=self.sigma_common,
                p0=self.p0,
            )
            f = _Features(self._a, self._b, self)
            self._first, self._last = self.warmup, n_bars - 1
        else:
            assert self._fixed is not None  # built together with the series
            self._a, self._b = self._series
            f = self._fixed
            if self.episode_length is None:
                self._first, self._last = self._lo, self._hi
            else:
                self._first = rng.randrange(self._lo, self._hi - self.episode_length + 1)
                self._last = self._first + self.episode_length
        self._t = self._first
        self._cash = self.initial_equity
        self._qa = self._qb = 0.0
        self._pos = 0.0
        self._f = f
        self._beta_ref = f.beta[self._t]
        self._equity = self.initial_equity
        self._active = True
        return self._observe(), self._info()

    def _observe(self) -> Observation:
        f, t = self._f, self._t
        assert f is not None
        return (
            float(min(max(f.z[t], -5.0), 5.0)),
            float(min(max(f.velocity[t], -5.0), 5.0)),
            float(min(max(f.half_life[t], 0.0), self.half_life_cap)),
            float(min(max(self._pos, -1.0), 1.0)),
            float((self._last - t) / (self._last - self._first)),
        )

    def _info(self, **extra: Any) -> Info:
        f, t = self._f, self._t
        assert f is not None
        info: Info = {
            "bar": t,
            "equity": float(self._equity),
            "position": float(self._pos),
            "hedge_ratio": float(self._beta_ref),
            "hedge_estimate": float(f.beta[t]),
            "spread": float(f.spread[t]),
            "spread_std": float(f.spread_std[t]),
            "zscore": float(f.z[t]),
            "price_a": float(self._a[t]),
            "price_b": float(self._b[t]),
            "shares_a": float(self._qa),
            "shares_b": float(self._qb),
            "gross_pnl": 0.0,
            "cost": 0.0,
            "commission": 0.0,
            "slippage": 0.0,
            "turnover": 0.0,
        }
        info.update(extra)
        return info

    def _target(self, action: Action) -> float:
        if self.continuous:
            if isinstance(action, (str, bytes)) or not isinstance(action, Sequence):
                raise ValueError("action must be a sequence of one float")
            if len(action) != 1 or isinstance(action[0], bool) or not math.isfinite(action[0]):
                raise ValueError("action must be one finite number")
            return min(max(float(action[0]), -1.0), 1.0)
        if isinstance(action, bool) or not isinstance(action, int) or not 0 <= action < 3:
            raise ValueError("action must be 0 (short spread), 1 (flat) or 2 (long spread)")
        return DISCRETE_POSITIONS[action]

    def step(self, action: Action) -> StepResult:
        if not self._active:
            raise RuntimeError("call reset() before step()")
        f = self._f
        assert f is not None
        target = self._target(action)
        t = self._t
        nxt = t + 1
        done = nxt >= self._last
        if done and self.liquidate_at_end:
            target = 0.0
        a0, b0, a1, b1 = self._a[t], self._b[t], self._a[nxt], self._b[nxt]
        equity_before = self._cash + self._qa * a0 + self._qb * b0
        gross = self._qa * (a1 - a0) + self._qb * (b1 - b0)
        # decide the new share counts; fills at the close of the next bar
        if target == 0.0:
            new_qa = new_qb = 0.0
        elif target == self._pos and not self.rehedge:
            new_qa, new_qb = self._qa, self._qb  # unchanged order: hold the shares
        else:
            relock = self.rehedge or self._pos == 0.0 or target * self._pos < 0.0
            if relock:
                self._beta_ref = f.beta[t]
            notional = self.leverage * self.initial_equity * target
            new_qa = notional / a1
            new_qb = -self._beta_ref * notional / b1
        traded_a, traded_b = abs(new_qa - self._qa) * a1, abs(new_qb - self._qb) * b1
        traded = traded_a + traded_b
        commission = traded * self.commission_bps / 1e4
        slippage = traded * self.slippage_bps / 1e4
        cost = commission + slippage
        self._cash -= (new_qa - self._qa) * a1 + (new_qb - self._qb) * b1 + cost
        self._qa, self._qb, self._pos = new_qa, new_qb, target
        self._t = nxt
        equity = self._cash + self._qa * a1 + self._qb * b1
        reward = (equity - equity_before) / self.initial_equity
        self._equity = equity
        if self._pos == 0.0:
            self._beta_ref = f.beta[nxt]
        if done:
            self._active = False
        info = self._info(
            gross_pnl=float(gross),
            cost=float(cost),
            commission=float(commission),
            slippage=float(slippage),
            turnover=float(traded_a / (self.leverage * self.initial_equity)),
        )
        return self._observe(), float(reward), done, False, info


# ------------------------------------------------------------------ baseline policies


def baseline_policies(
    env: PairsTradingEnv,
    *,
    entry: float = 2.0,
    exit: float = 0.0,
    spread_std: float | None = None,
) -> dict[str, Policy]:
    """Reference policies ``policy(observation, info=None) -> action`` for ``env``.

    * ``flat`` – never trade (reward 0).
    * ``bollinger`` – Gatev, Goetzmann and Rouwenhorst (2006): open short the spread at
      ``z > entry`` and long at ``z < -entry``; close when ``z`` crosses back to ``exit``
      (default 0, the mean; ``exit = 0`` closes on the crossing).
    * ``bertram`` – Bertram (2010): enter at ``-+m*`` and flip at the opposite level, where
      ``m*`` = :func:`ou_threshold` of the round-trip cost (``2 (1 + beta)
      (commission + slippage)`` in log-spread units divided by the spread std; the std is the
      rolling ``info["spread_std"]``, else ``spread_std``, else the synthetic stationary std).

    The z-score is the observation's first component and the position its fourth, so the
    policies keep no state of their own.
    """
    if not isinstance(env, PairsTradingEnv):
        raise ValueError("baseline_policies needs a PairsTradingEnv")
    if entry <= 0.0 or exit < 0.0 or exit >= entry:
        raise ValueError("need 0 <= exit < entry")
    cost = 2.0 * (1.0 + env.nominal_hedge) * (env.commission_bps + env.slippage_bps) / 1e4

    def flat(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Action:
        return env.action_for_position(0.0)

    def bollinger(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Action:
        z, position = observation[0], observation[3]
        if position == 0.0:
            return env.action_for_position(-1.0 if z > entry else 1.0 if z < -entry else 0.0)
        if (position > 0 and z >= -exit) or (position < 0 and z <= exit):
            return env.action_for_position(0.0)
        return env.action_for_position(position)

    def bertram(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Action:
        sd = (info or {}).get("spread_std") or spread_std or env.nominal_spread_std
        if not sd:
            raise ValueError("bertram needs spread_std (the data has no analytic spread std)")
        m = ou_threshold(cost / sd)
        z, position = observation[0], observation[3]
        if z >= m:
            return env.action_for_position(-1.0)
        if z <= -m:
            return env.action_for_position(1.0)
        return env.action_for_position(position)

    return {"flat": flat, "bollinger": bollinger, "bertram": bertram}
