"""Multi-asset allocation environment with turnover costs and next-open rebalancing.

Same timing as :mod:`vietquant.rl.trading`: the action chosen at the close of bar *t* (on
features up to *t*) sets target weights executed at the **open of bar t+1**; the reward is the
portfolio equity change from close *t* to close *t+1* (overnight gap earned on the old weights,
open-to-close on the new ones).  Between rebalances weights drift with prices.

Model and limits
----------------
* Raw action ``a`` (a Box of ``n_assets`` values) maps to target weights ``w`` per ``weights``:

  - ``"softmax"`` (long-only, ``a`` in ``[-10, 10]``): ``w_i = exp(a_i) / (1 + sum_j exp(a_j))``;
    the implicit cash logit is 0, so cash is always positive and ``sum(w) < 1``.
  - ``"long_only"`` (``a`` in ``[0, 1]``): ``w = a``, divided by ``sum(a)`` when that exceeds 1;
    the remainder is cash.
  - ``"long_short"`` (``a`` in ``[-1, 1]``): ``w = a * min(1, max_leverage / sum|a|)``, so gross
    leverage is at most ``max_leverage``; cash is ``1 - sum(w)`` and may be negative (borrowing).
    There is no financing, borrow or margin model.

* Turnover is ``sum_i |target_i - drifted_weight_i|``; cost is ``turnover * equity_at_open *
  (commission_bps + slippage_bps) / 1e4``.  With ``rebalance_every = k`` only every k-th
  decision trades (the first always does); the action is still validated on other steps but
  ignored.
* Assets must share one aligned timeline (identical timestamps); otherwise ``ValueError``.
* ``benchmark="equal_weight"``: the reward is computed on the excess over an equal-weight
  portfolio rebalanced every bar at zero cost; ``info["benchmark_equity"]`` tracks it.
* Feature normalisation, warm-up and termination follow :mod:`vietquant.rl.trading`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from vietquant.data.bars import MarketData
from vietquant.rl.core import Action, Info, Observation, StepResult
from vietquant.rl.spaces import Box
from vietquant.rl.trading import (
    BarEnv,
    Prepared,
    check_int,
    check_keys,
    check_normalisation,
    check_number,
    load_market,
    parse_features,
    prepare,
)

__all__ = ["PortfolioEnv"]

SOFTMAX_BOUND = 10.0
_WEIGHT_CAP = 10.0
_WEIGHT_MODES = ("softmax", "long_only", "long_short")
_CONFIG_KEYS = {
    "data",
    "symbols",
    "features",
    "window",
    "weights",
    "max_leverage",
    "rebalance_every",
    "commission_bps",
    "slippage_bps",
    "reward",
    "benchmark",
    "episode_length",
    "random_start",
    "start",
    "end",
    "initial_equity",
    "stop_equity",
    "normalize",
    "clip",
    "seed",
}


class PortfolioEnv(BarEnv):
    """Allocate across assets plus cash; see the module docstring for the model.

    Observation (stable order): for each asset in ``symbols`` order, each feature in spec order
    (``AAA:returns_5``; with ``window > 1`` the oldest row comes first and names end in
    ``[t-j]``); then ``weight:<symbol>`` per asset, ``cash_weight`` and ``time_remaining``.
    Weights are the drifted weights held at the close, clipped to +-10 (+-1 unless long_short).

    ``info``: ``ts``, ``equity``, ``weight:<symbol>``, ``target_weight:<symbol>`` (weights held
    after the last fill), ``cash_weight``, ``gross_leverage``, ``cost``, ``turnover``, ``pnl``
    (gross of ``cost``), ``drawdown``, ``rebalanced``, ``step``, ``episode_seed``, ``ruined``
    (equity at or below ``stop_equity * initial_equity``: the episode ends early) and, with a
    benchmark, ``benchmark_equity``.
    """

    id: ClassVar[str] = "vietquant/Portfolio-v0"

    def __init__(
        self,
        data: MarketData,
        symbols: Sequence[str] | None = None,
        *,
        features: Sequence[str | Mapping[str, Any]] | None = None,
        window: int = 1,
        weights: str = "softmax",
        max_leverage: float = 1.0,
        rebalance_every: int = 1,
        commission_bps: float = 1.0,
        slippage_bps: float = 1.0,
        reward: object = "log_return",
        benchmark: str | None = None,
        episode_length: int | None = None,
        random_start: bool = False,
        start: str | None = None,
        end: str | None = None,
        initial_equity: float = 1.0,
        stop_equity: float = 0.0,
        normalize: str = "expanding",
        clip: float = 5.0,
        seed: int = 0,
        _prepared: dict[str, Prepared] | None = None,
    ) -> None:
        if not isinstance(data, MarketData):
            raise ValueError("data must be MarketData")
        if symbols is None:
            symbols = data.symbols
        if (
            isinstance(symbols, str | bytes)
            or not isinstance(symbols, Sequence)
            or not symbols
            or len(set(symbols)) != len(symbols)
        ):
            raise ValueError("symbols must be a non-empty list of unique symbols")
        unknown = [s for s in symbols if s not in data.symbols]
        if unknown:
            raise ValueError(f"symbols not in data: {', '.join(map(str, unknown))}")
        self.symbols = tuple(symbols)
        if weights not in _WEIGHT_MODES:
            raise ValueError(f"weights must be one of {', '.join(_WEIGHT_MODES)}")
        self.weights_mode = weights
        self.max_leverage = check_number(max_leverage, "max_leverage", 1e-6, 10.0)
        self.rebalance_every = check_int(rebalance_every, "rebalance_every", 1, 10**6)
        self.commission_bps = check_number(commission_bps, "commission_bps", 0.0, 10_000.0)
        self.slippage_bps = check_number(slippage_bps, "slippage_bps", 0.0, 10_000.0)
        self._rate = (self.commission_bps + self.slippage_bps) / 1e4
        if benchmark not in (None, "equal_weight"):
            raise ValueError("benchmark must be null or 'equal_weight'")
        self.benchmark = benchmark
        normalize, clip = check_normalisation(normalize, clip)
        specs = parse_features(features)
        self._data = data
        self._params: dict[str, Any] = {
            "features": features,
            "window": window,
            "weights": weights,
            "max_leverage": max_leverage,
            "rebalance_every": rebalance_every,
            "commission_bps": commission_bps,
            "slippage_bps": slippage_bps,
            "reward": reward,
            "benchmark": benchmark,
            "episode_length": episode_length,
            "random_start": random_start,
            "start": start,
            "end": end,
            "initial_equity": initial_equity,
            "stop_equity": stop_equity,
            "normalize": normalize,
            "clip": clip,
            "seed": seed,
        }
        prepared = _prepared or prepare(data, self.symbols, specs, normalize, clip)
        self._prepared = prepared
        series = [prepared[s] for s in self.symbols]
        if any(p.ts != series[0].ts for p in series):
            raise ValueError(
                "assets have different timelines; align the data to common timestamps first"
            )
        super().__init__(
            ts=series[0].ts,
            first_ok=max(p.first_ok for p in series),
            window=window,
            start=start,
            end=end,
            episode_length=episode_length,
            random_start=random_start,
            initial_equity=initial_equity,
            stop_equity=stop_equity,
            reward=reward,
            seed=seed,
        )
        self._opens = [p.open for p in series]
        self._closes = [p.close for p in series]
        n = len(self.symbols)
        feature_names = series[0].names
        self._joint: list[tuple[float, ...] | None] = []
        for i in range(len(series[0].ts)):
            rows = [p.rows[i] for p in series]
            self._joint.append(
                None if any(r is None for r in rows) else tuple(v for r in rows for v in r)  # type: ignore[union-attr]
            )
        self._w = [0.0] * n
        self._tgt = [0.0] * n
        self._bench_equity = 0.0
        self._build_spaces(feature_names, clip)

    # ---- construction ---------------------------------------------------------------
    def _build_spaces(self, names: tuple[str, ...], clip: float) -> None:
        n, w = len(self.symbols), self.window
        per_row = [f"{s}:{f}" for s in self.symbols for f in names]
        if w == 1:
            feature_names = tuple(per_row)
        else:
            feature_names = tuple(
                f"{x}[t]" if j == 0 else f"{x}[t-{j}]"
                for j in range(w - 1, -1, -1)
                for x in per_row
            )
        self.observation_names = (
            *feature_names,
            *(f"weight:{s}" for s in self.symbols),
            "cash_weight",
            "time_remaining",
        )
        cap = _WEIGHT_CAP if self.weights_mode == "long_short" else 1.0
        low_w = -cap if self.weights_mode == "long_short" else 0.0
        nf = len(per_row) * w
        self.observation_space = Box(
            (-clip,) * nf + (low_w,) * n + (-cap, 0.0), (clip,) * nf + (cap,) * n + (cap, 1.0)
        )
        if self.weights_mode == "softmax":
            self.action_space = Box.uniform(-SOFTMAX_BOUND, SOFTMAX_BOUND, n)
        elif self.weights_mode == "long_only":
            self.action_space = Box.uniform(0.0, 1.0, n)
        else:
            self.action_space = Box.uniform(-1.0, 1.0, n)
        self.action_names = tuple(f"{self.weights_mode}:{s}" for s in self.symbols)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> PortfolioEnv:
        """Build from a JSON-ready mapping.

        Keys (all optional): ``data`` (lab data config; default four synthetic symbols
        ``AAA..DDD``, 1500 bars), ``symbols`` (subset and observation order; default all,
        sorted), ``features``, ``window``, ``weights`` (``"softmax"`` | ``"long_only"`` |
        ``"long_short"``), ``max_leverage``, ``rebalance_every``, ``commission_bps``,
        ``slippage_bps``, ``reward`` (as in ``TradingEnv``), ``benchmark`` (``null`` |
        ``"equal_weight"``), ``episode_length``, ``random_start``, ``start``/``end``,
        ``initial_equity``, ``stop_equity``, ``normalize``, ``clip``, ``seed``.
        """
        config = check_keys(config, _CONFIG_KEYS)
        kwargs = {k: v for k, v in config.items() if k not in ("data", "symbols")}
        data = load_market(config.get("data"), ("AAA", "BBB", "CCC", "DDD"))
        return cls(data, config.get("symbols"), **kwargs)

    def split(self, *, start: str | None = None, end: str | None = None) -> PortfolioEnv:
        """A sibling env on the same data and features restricted to ``start``/``end``."""
        params = {**self._params, "start": start, "end": end}
        return PortfolioEnv(self._data, self.symbols, _prepared=self._prepared, **params)

    # ---- accessors ------------------------------------------------------------------
    def _bar_iso(self, i: int) -> str:
        return self._prepared[self.symbols[0]].iso(i)

    def price_history(self, n: int) -> tuple[tuple[float, ...], ...]:
        """Per asset (in ``symbols`` order) up to ``n`` closes ending at the current bar."""
        self._require_active()
        lo = max(0, self._t - n + 1)
        return tuple(tuple(c[lo : self._t + 1]) for c in self._closes)

    def weights_from_action(self, action: Sequence[float]) -> tuple[float, ...]:
        """Map a raw action to target asset weights (see the module docstring)."""
        a = self._check_action(action)
        if self.weights_mode == "softmax":
            m = max(0.0, max(a))
            exps = [math.exp(x - m) for x in a]
            denom = math.exp(-m) + sum(exps)
            return tuple(e / denom for e in exps)
        if self.weights_mode == "long_only":
            total = sum(a)
            return tuple(x / total for x in a) if total > 1.0 else a
        gross = sum(abs(x) for x in a)
        scale = min(1.0, self.max_leverage / gross) if gross > 0.0 else 1.0
        return tuple(x * scale for x in a)

    def action_for_weights(self, weights: Sequence[float]) -> tuple[float, ...]:
        """A raw action whose mapped weights are ``weights``.

        Exact when representable.  For ``softmax`` a fully invested target is approximated with
        roughly ``exp(-10)`` cash (the largest logit is pinned at the action bound).
        """
        if len(weights) != len(self.symbols):
            raise ValueError(f"weights needs {len(self.symbols)} entries")
        w = [float(x) for x in weights]
        if self.weights_mode == "long_only" or self.weights_mode == "long_short":
            low = 0.0 if self.weights_mode == "long_only" else -1.0
            if any(not low <= x <= 1.0 for x in w):
                raise ValueError("weights outside the action range")
            return tuple(w)
        if any(x < 0.0 for x in w) or sum(w) > 1.0 + 1e-12:
            raise ValueError("softmax weights must be >= 0 and sum to at most 1")
        cash = 1.0 - sum(w)
        if cash >= math.exp(-SOFTMAX_BOUND):
            logits = [math.log(x / cash) if x > 0.0 else -SOFTMAX_BOUND for x in w]
        else:
            logits = [math.log(x) + SOFTMAX_BOUND if x > 0.0 else -SOFTMAX_BOUND for x in w]
        return tuple(min(max(x, -SOFTMAX_BOUND), SOFTMAX_BOUND) for x in logits)

    def _check_action(self, action: object) -> tuple[float, ...]:
        if isinstance(action, str | bytes) or not isinstance(action, Sequence):
            raise ValueError("action must be a sequence with one value per asset")
        if not self.action_space.contains(action):
            raise ValueError(
                f"action must have {len(self.symbols)} finite values inside {self.action_space}"
            )
        return tuple(float(x) for x in action)

    # ---- dynamics -------------------------------------------------------------------
    def _observe(self, t: int) -> Observation:
        joint = self._joint
        if self.window == 1:
            features = joint[t]
        else:
            features = tuple(v for j in range(t - self.window + 1, t + 1) for v in joint[j])  # type: ignore[union-attr]
        cap = _WEIGHT_CAP if self.weights_mode == "long_short" else 1.0
        low = -cap if self.weights_mode == "long_short" else 0.0
        weights = tuple(min(max(x, low), cap) for x in self._w)
        cash = min(max(1.0 - sum(self._w), -cap), cap)
        return features + weights + (cash, self._time_left)  # type: ignore[operator]

    def _info(
        self, cost: float = 0.0, turnover: float = 0.0, pnl: float = 0.0, rebalanced: bool = False
    ) -> Info:
        info: Info = {"ts": self._bar_iso(self._t), "equity": self._equity}
        for s, w, g in zip(self.symbols, self._w, self._tgt, strict=True):
            info[f"weight:{s}"] = w
            info[f"target_weight:{s}"] = g
        info.update(
            cash_weight=1.0 - sum(self._w),
            gross_leverage=sum(abs(x) for x in self._w),
            cost=cost,
            turnover=turnover,
            pnl=pnl,
            drawdown=self._dd,
            rebalanced=rebalanced,
            step=self._step_count,
            episode_seed=self._episode_seed,
            ruined=self._ruined,
        )
        if self.benchmark is not None:
            info["benchmark_equity"] = self._bench_equity
        return info

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        self._begin(seed, options)
        n = len(self.symbols)
        self._w = [0.0] * n
        self._tgt = [0.0] * n
        self._bench_equity = self.initial_equity
        return self._observe(self._t), self._info()

    def step(self, action: Action) -> StepResult:
        self._require_active()
        target = self.weights_from_action(action)  # type: ignore[arg-type]
        t, e0 = self._t, self._equity
        n = len(self.symbols)
        gap = [self._opens[i][t + 1] / self._closes[i][t] for i in range(n)]
        intra = [self._closes[i][t + 1] / self._opens[i][t + 1] for i in range(n)]
        values = [self._w[i] * e0 * gap[i] for i in range(n)]
        e_open = (1.0 - sum(self._w)) * e0 + sum(values)
        rebalance = self._step_count % self.rebalance_every == 0
        turnover = cost = 0.0
        if e_open > 0.0:
            drifted = [v / e_open for v in values]
            tgt = list(target) if rebalance else drifted
            if rebalance:
                turnover = sum(abs(tgt[i] - drifted[i]) for i in range(n))
                cost = turnover * e_open * self._rate
            e_fill = e_open - cost
            e1 = max(e_fill * (1.0 - sum(tgt) + sum(tgt[i] * intra[i] for i in range(n))), 0.0)
        else:  # wiped out by the overnight gap
            tgt, e_fill, e1 = [0.0] * n, 0.0, 0.0
        w_end = [tgt[i] * intra[i] * e_fill / e1 for i in range(n)] if e1 > 0.0 else [0.0] * n
        bench_ret = sum(self._closes[i][t + 1] / self._closes[i][t] - 1.0 for i in range(n)) / n
        if self.benchmark is not None:
            self._bench_equity *= 1.0 + bench_ret
        dd_change = self._account(e1)
        reward = self._reward(
            e1 / e0 - 1.0, e0, turnover, dd_change, bench_ret if self.benchmark else 0.0
        )
        self._t, self._w, self._tgt = t + 1, w_end, tgt
        self._step_count += 1
        terminated = self._done()
        info = self._info(cost, turnover, e1 - e0 + cost, rebalance)
        return self._observe(self._t), float(reward), terminated, False, info
