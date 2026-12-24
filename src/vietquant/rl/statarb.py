"""Multi-asset statistical arbitrage on out-of-sample factor residuals.

Task.  After Guijarro-Ordonez, Pelger and Zanotti ("Deep Learning Statistical Arbitrage",
*Management Science* 72(9), 2026): remove the common factors from a universe of ``N`` assets,
read a signal from each asset's recent *residual* path, and allocate across the residual
portfolios.  The paper learns the signal and the allocation jointly with a CNN-transformer;
this environment provides the same decision problem so any agent (including the torch agents
of ``vietquant[drl]``) can learn the allocation, and ships the parametric Ornstein–Uhlenbeck
rule of Avellaneda and Lee (2010) as a baseline.  The paper's network itself, trained end to
end on a return matrix, is :func:`vietquant.rl.deep_statarb.deep_statarb` (``[drl]``).

Residuals (:func:`vietquant.portfolio.statarb.pca_residuals`).  At bar ``t`` the last
``pca_window`` returns give ``n_factors`` eigenportfolios and the composition matrix ``Φ_t``;
residual returns are always computed with the composition estimated *before* them.

Observation, per asset ``i`` (in symbol order): ``s_i`` — the s-score of the cumulative
residual over the last ``lookback`` bars, clipped to ±5; ``half_life_i`` — its AR(1)
mean-reversion half-life in bars, capped at ``half_life_cap``; ``weight_i`` — the current
residual allocation; then ``time_remaining``.

Action: a vector in ``[−1, 1]^N`` of residual positions, normalised to unit L1 norm (all zeros
means flat).  The asset portfolio is ``w = Φ_t' w^ε`` scaled to unit L1 norm and to a gross
notional of ``leverage · initial_equity``.  As in the other environments the order decided at
bar ``t`` fills at the close of bar ``t + 1`` and earns from there on.  Costs
``commission_bps + slippage_bps`` apply to the traded notional; positions drift with returns
between fills.

Reward: ``(gross_pnl − cost) / initial_equity`` per step; rewards sum to the net return on
the initial equity.  With ``reward="mean_variance"`` the step reward is ``x − (risk_aversion /
2) x²`` for that ``x``.

Data.  Without ``data`` each episode draws a fresh universe from
:func:`vietquant.synth.factor_residual_returns` (``n_assets``, ``n_factors``, mean-reverting
residuals of rate ``kappa``).  With :class:`~vietquant.data.bars.MarketData` the closes of the
common timestamps of ``symbols`` are used.

Limits: no borrow cost or short-sale constraint, no market impact beyond ``slippage_bps``,
equal costs for every asset.  A synthetic universe with mean-reverting residuals is the best
case: on real data residual mean reversion is weak and unstable, so a positive result here
proves little about live trading.
"""

from __future__ import annotations

import bisect
import copy
import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from vietquant.data.bars import MarketData
from vietquant.portfolio.statarb import pca_residuals, residual_signals
from vietquant.rl.core import Action, Env, Info, Observation, StepResult
from vietquant.rl.spaces import Box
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
    "n_assets",
    "n_factors",
    "pca_window",
    "refit_every",
    "lookback",
    "half_life_cap",
    "commission_bps",
    "slippage_bps",
    "leverage",
    "initial_equity",
    "liquidate_at_end",
    "reward",
    "risk_aversion",
    "kappa",
    "sigma_resid",
    "factor_vol",
    "beta_sd",
    "seed",
}
_SEED_STRIDE = 1_000_003
Policy = Callable[..., Action]


class _Universe:
    """Returns, compositions and signals of one universe (index ``j`` = bar ``j + 1``)."""

    __slots__ = ("comps", "returns", "signals")

    def __init__(self, returns: list[list[float]], env: StatArbEnv) -> None:
        resid, comps = pca_residuals(
            returns, n_factors=env.n_factors, window=env.pca_window, refit_every=env.refit_every
        )
        self.returns = returns
        self.comps = comps
        self.signals = residual_signals(resid, lookback=env.lookback)


class StatArbEnv(Env):
    """Statistical arbitrage across factor residuals (see the module docstring)."""

    id: ClassVar[str] = "vietquant/StatArb-v0"

    def __init__(
        self,
        data: MarketData | None = None,
        symbols: Sequence[str] | None = None,
        *,
        episode_length: int | None = None,
        n_assets: int = 10,
        n_factors: int = 2,
        pca_window: int = 120,
        refit_every: int = 5,
        lookback: int = 30,
        half_life_cap: float = 100.0,
        commission_bps: float = 2.0,
        slippage_bps: float = 1.0,
        leverage: float = 1.0,
        initial_equity: float = 1.0,
        liquidate_at_end: bool = True,
        reward: str = "pnl",
        risk_aversion: float = 10.0,
        kappa: float = 0.1,
        sigma_resid: float = 0.01,
        factor_vol: float = 0.01,
        beta_sd: float = 0.5,
        seed: int = 0,
    ) -> None:
        if reward not in ("pnl", "mean_variance"):
            raise ValueError("reward must be 'pnl' or 'mean_variance'")
        self.reward_kind = reward
        self.n_factors = check_int(n_factors, "n_factors", 0, 20)
        self.pca_window = check_int(pca_window, "pca_window", 10, 100_000)
        self.refit_every = check_int(refit_every, "refit_every", 1, 10_000)
        self.lookback = check_int(lookback, "lookback", 5, 10_000)
        self.half_life_cap = check_number(half_life_cap, "half_life_cap", 1.0, 1e6)
        self.commission_bps = check_number(commission_bps, "commission_bps", 0.0, 1000.0)
        self.slippage_bps = check_number(slippage_bps, "slippage_bps", 0.0, 1000.0)
        self.leverage = check_number(leverage, "leverage", 1e-6, 100.0)
        self.initial_equity = check_number(initial_equity, "initial_equity", 1e-9, 1e15)
        self.liquidate_at_end = check_flag(liquidate_at_end, "liquidate_at_end")
        self.risk_aversion = check_number(risk_aversion, "risk_aversion", 0.0, 1e6)
        self.kappa = check_number(kappa, "kappa", 1e-4, 5.0)
        self.sigma_resid = check_number(sigma_resid, "sigma_resid", 0.0, 1.0)
        self.factor_vol = check_number(factor_vol, "factor_vol", 0.0, 1.0)
        self.beta_sd = check_number(beta_sd, "beta_sd", 0.0, 10.0)
        self.seed = check_int(seed, "seed", 0, 2**63 - 1)
        self._fixed: _Universe | None = None
        self._ts: list[int] = []
        if data is not None:
            names, returns, self._ts = self._from_data(data, symbols)
            self.symbols: tuple[str, ...] = names
        elif symbols is not None:
            raise ValueError("symbols needs data")
        else:
            count = check_int(n_assets, "n_assets", 2, 200)
            self.symbols = tuple(f"A{i:02d}" for i in range(count))
        if self.n_factors >= len(self.symbols):
            raise ValueError("n_factors must be smaller than the number of assets")
        self.warmup = self.pca_window + self.lookback
        if episode_length is None:
            episode_length = None if data is not None else 250
        if episode_length is not None:
            episode_length = check_int(episode_length, "episode_length", 5, 1_000_000)
        self.episode_length = episode_length
        self._lo = self.warmup
        self._hi = len(self._ts) - 1
        if data is not None:
            available = self._hi - self._lo
            if available < 5 or (episode_length is not None and episode_length > available):
                raise ValueError("data is too short for pca_window + lookback and episode_length")
            self._fixed = _Universe(returns, self)
        n = len(self.symbols)
        self.observation_names = (
            *(f"s_{s}" for s in self.symbols),
            *(f"half_life_{s}" for s in self.symbols),
            *(f"weight_{s}" for s in self.symbols),
            "time_remaining",
        )
        self.action_names = tuple(f"residual_{s}" for s in self.symbols)
        self.action_space = Box((-1.0,) * n, (1.0,) * n)
        self.observation_space = Box(
            (-5.0,) * n + (0.0,) * n + (-1.0,) * n + (0.0,),
            (5.0,) * n + (self.half_life_cap,) * n + (1.0,) * n + (1.0,),
        )
        self._base_seed = self.seed
        self._episode = 0
        self._active = False
        self._u: _Universe | None = None
        self._t = self._first = self._last = 0
        self._dollars = [0.0] * n
        self._resid_w = [0.0] * n
        self._equity = self.initial_equity

    # ---- construction ---------------------------------------------------------------
    @staticmethod
    def _from_data(
        data: MarketData, symbols: Sequence[str] | None
    ) -> tuple[tuple[str, ...], list[list[float]], list[int]]:
        names = tuple(symbols) if symbols is not None else tuple(data.symbols)
        if len(names) < 2 or len(set(names)) != len(names):
            raise ValueError("symbols must name at least two different symbols")
        if any(s not in data.symbols for s in names):
            raise ValueError("every symbol must be present in the data")
        series = {s: dict(zip(*data.series(s, "close"), strict=True)) for s in names}
        common = sorted(set.intersection(*(set(v) for v in series.values())))
        closes = [[float(series[s][t]) for s in names] for t in common]
        if any(c <= 0 for row in closes for c in row):
            raise ValueError("closes must be positive")
        returns = [
            [b / a - 1.0 for a, b in zip(prev, cur, strict=True)]
            for prev, cur in zip(closes, closes[1:], strict=False)
        ]
        return names, returns, common

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> StatArbEnv:
        """Build from a JSON-ready mapping.

        Keys (all optional): ``data`` (lab data config; default synthetic universes),
        ``symbols``, ``episode_length``, ``n_assets`` (synthetic), ``n_factors``,
        ``pca_window``, ``refit_every``, ``lookback``, ``half_life_cap``, ``commission_bps``,
        ``slippage_bps``, ``leverage``, ``initial_equity``, ``liquidate_at_end``, ``reward``
        (``"pnl"``/``"mean_variance"``), ``risk_aversion``, synthetic parameters ``kappa``,
        ``sigma_resid``, ``factor_vol``, ``beta_sd`` and ``seed``.
        """
        config = check_keys(config, _CONFIG_KEYS)
        kwargs = {k: v for k, v in config.items() if k not in ("data", "symbols")}
        symbols = config.get("symbols")
        if symbols is not None and (
            isinstance(symbols, (str, bytes))
            or not isinstance(symbols, Sequence)
            or not all(isinstance(s, str) for s in symbols)
        ):
            raise ValueError("symbols must be a list of strings")
        data = None
        if config.get("data") is not None:
            data = load_market(config["data"], list(symbols or []))
        return cls(data, symbols, **kwargs)

    @property
    def uses_fixed_data(self) -> bool:
        """True when built from ``data``; False for per-episode synthetic universes."""
        return self._fixed is not None

    @property
    def bar_times(self) -> tuple[int, ...]:
        """Timestamps (ns, UTC) of the bars every symbol shares (empty for synthetic data)."""
        return tuple(self._ts)

    def split(self, *, start: str | None = None, end: str | None = None) -> StatArbEnv:
        """A sibling env whose decision bars lie in ``[start, end]`` (ISO, inclusive).

        Earlier bars stay available as causal history; bars after ``end`` are never used.
        """
        if self._fixed is None:
            raise ValueError(
                "split needs data: synthetic universes are redrawn per episode seed, "
                "so use disjoint seeds for train and test"
            )
        start_ns, end_ns = parse_time(start, "start"), parse_time(end, "end")
        lo = self._lo if start_ns is None else max(self._lo, bisect.bisect_left(self._ts, start_ns))
        hi = (
            self._hi if end_ns is None else min(self._hi, bisect.bisect_right(self._ts, end_ns) - 1)
        )
        window = hi - lo
        if window < 5 or (self.episode_length is not None and self.episode_length > window):
            raise ValueError("start/end leave too few decision bars for the episode")
        child = copy.copy(self)
        child._lo, child._hi = lo, hi
        child._ts = self._ts[: hi + 1]
        child._fixed = _Universe(self._fixed.returns[:hi], child)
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
        if self._fixed is None:
            from vietquant.synth import factor_residual_returns

            assert self.episode_length is not None
            n_bars = self.warmup + self.episode_length + 1
            returns = factor_residual_returns(
                len(self.symbols),
                n_bars - 1,
                rng,
                n_factors=self.n_factors,
                factor_vol=self.factor_vol,
                beta_sd=self.beta_sd,
                kappa=self.kappa,
                sigma_resid=self.sigma_resid,
            )
            self._u = _Universe(returns, self)
            self._first, self._last = self.warmup, n_bars - 1
        else:
            self._u = self._fixed
            if self.episode_length is None:
                self._first, self._last = self._lo, self._hi
            else:
                self._first = rng.randrange(self._lo, self._hi - self.episode_length + 1)
                self._last = self._first + self.episode_length
        self._t = self._first
        n = len(self.symbols)
        self._dollars = [0.0] * n
        self._resid_w = [0.0] * n
        self._equity = self.initial_equity
        self._active = True
        return self._observe(), self._info()

    def _signal(self, t: int) -> tuple[list[float], list[float]]:
        assert self._u is not None
        sig = self._u.signals[t - 1]
        if sig is None:
            n = len(self.symbols)
            return [0.0] * n, [math.inf] * n
        return sig

    def _observe(self) -> Observation:
        scores, lives = self._signal(self._t)
        span = self._last - self._first
        return (
            *(min(max(s, -5.0), 5.0) for s in scores),
            *(min(max(h, 0.0), self.half_life_cap) for h in lives),
            *(min(max(w, -1.0), 1.0) for w in self._resid_w),
            float((self._last - self._t) / span),
        )

    def _info(self, **extra: Any) -> Info:
        notional = self.leverage * self.initial_equity
        info: Info = {
            "bar": self._t,
            "equity": float(self._equity),
            "gross_pnl": 0.0,
            "cost": 0.0,
            "commission": 0.0,
            "slippage": 0.0,
            "turnover": 0.0,
            "gross_exposure": float(math.fsum(abs(d) for d in self._dollars) / notional),
            "net_exposure": float(math.fsum(self._dollars) / notional),
        }
        info.update(extra)
        return info

    def _allocation(self, action: Action) -> list[float]:
        n = len(self.symbols)
        if isinstance(action, (str, bytes)) or not isinstance(action, Sequence) or len(action) != n:
            raise ValueError(f"action must be a sequence of {n} numbers")
        values = []
        for v in action:
            if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
                raise ValueError("action entries must be finite numbers")
            values.append(min(max(float(v), -1.0), 1.0))
        total = math.fsum(abs(v) for v in values)
        return [0.0] * n if total < 1e-12 else [v / total for v in values]

    def step(self, action: Action) -> StepResult:
        if not self._active:
            raise RuntimeError("call reset() before step()")
        u = self._u
        assert u is not None
        resid_w = self._allocation(action)
        t = self._t
        nxt = t + 1
        done = nxt >= self._last
        if done and self.liquidate_at_end:
            resid_w = [0.0] * len(resid_w)
        comp = u.comps[t - 1]
        assert comp is not None
        n = len(self.symbols)
        weights = [math.fsum(comp[k][i] * resid_w[k] for k in range(n)) for i in range(n)]
        gross_w = math.fsum(abs(w) for w in weights)
        notional = self.leverage * self.initial_equity
        target = [0.0] * n if gross_w < 1e-12 else [notional * w / gross_w for w in weights]
        r_next = u.returns[t]  # return of bar t + 1
        gross = math.fsum(d * r for d, r in zip(self._dollars, r_next, strict=True))
        drifted = [d * (1.0 + r) for d, r in zip(self._dollars, r_next, strict=True)]
        traded = math.fsum(abs(a - b) for a, b in zip(target, drifted, strict=True))
        commission = traded * self.commission_bps / 1e4
        slippage = traded * self.slippage_bps / 1e4
        cost = commission + slippage
        self._dollars = target
        self._resid_w = resid_w
        self._equity += gross - cost
        self._t = nxt
        x = (gross - cost) / self.initial_equity
        reward = x if self.reward_kind == "pnl" else x - 0.5 * self.risk_aversion * x * x
        if done:
            self._active = False
        info = self._info(
            gross_pnl=float(gross),
            cost=float(cost),
            commission=float(commission),
            slippage=float(slippage),
            turnover=float(traded / notional),
        )
        return self._observe(), float(reward), done, False, info


# ------------------------------------------------------------------ baseline policies


def baseline_policies(
    env: StatArbEnv,
    *,
    open_long: float = -1.25,
    open_short: float = 1.25,
    close_long: float = -0.5,
    close_short: float = 0.75,
    max_half_life: float | None = None,
) -> dict[str, Policy]:
    """Reference policies ``policy(observation, info=None) -> action`` for ``env``.

    * ``flat`` – no position.
    * ``ou_threshold`` – Avellaneda and Lee (2010): per residual, open long below
      ``open_long`` and short above ``open_short``; close a long above ``close_long`` and a
      short below ``close_short``; only residuals whose half-life is at most
      ``max_half_life`` (default ``lookback / 2``) are opened.  The open side is read from the
      sign of the observed residual weight, so the policy keeps no state.
    * ``contrarian`` – residual positions ``−s / 5``: linear in the s-score, no thresholds.
    """
    if not isinstance(env, StatArbEnv):
        raise ValueError("baseline_policies needs a StatArbEnv")
    if not open_long < close_long < close_short < open_short:
        raise ValueError("need open_long < close_long < close_short < open_short")
    n = len(env.symbols)
    cap = env.lookback / 2.0 if max_half_life is None else float(max_half_life)

    def flat(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Action:
        return (0.0,) * n

    def ou_threshold(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Action:
        out = []
        for i in range(n):
            s, half, w = observation[i], observation[n + i], observation[2 * n + i]
            if w > 0:
                out.append(0.0 if s > close_long else 1.0)
            elif w < 0:
                out.append(0.0 if s < close_short else -1.0)
            elif half <= cap and s < open_long:
                out.append(1.0)
            elif half <= cap and s > open_short:
                out.append(-1.0)
            else:
                out.append(0.0)
        return tuple(out)

    def contrarian(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Action:
        return tuple(min(max(-observation[i] / 5.0, -1.0), 1.0) for i in range(n))

    return {"flat": flat, "ou_threshold": ou_threshold, "contrarian": contrarian}


__all__ = ["StatArbEnv", "baseline_policies"]
