"""Single-asset trading environment on OHLC bars, plus the machinery ``PortfolioEnv`` shares.

Timing (the contract every test pins down).  At decision *t* the agent sees features computed
from bars up to and including the close of bar *t*.  Its action sets the target position,
executed at the **open of bar t+1** against the agent (slippage) with commission on the traded
fraction.  The step reward is the equity change from close *t* to close *t+1*: the overnight
gap is earned on the *old* position, open-to-close on the *new* one.

Model and limits
----------------
* Position is a fraction of equity in ``[-1, 1]`` (no leverage, no financing or borrow cost,
  perfectly divisible, fills always complete at the open).  Between decisions the position
  weight drifts with the price.  Turnover at a rebalance is ``|target - drifted weight|``;
  cost is ``turnover * equity_at_open * (commission_bps + slippage_bps) / 1e4``.
* Features come from :func:`vietquant.features.panel.compute_features` (causal).  With
  ``normalize="expanding"`` each feature is standardised by the mean and standard deviation of
  *its own history up to the current bar* (never the full sample) and clipped to ``+-clip``;
  ``"none"`` only clips.  Bars before every feature exists, plus 20 bars for the expanding
  statistics to settle, are not tradable; a feature that becomes ``None`` or non-finite later
  raises ``ValueError`` instead of being filled.
* ``episode_length`` reaching its horizon, the data ending, or equity falling to
  ``stop_equity * initial_equity`` all set ``terminated`` (time remaining is in the
  observation, so the horizon is part of the state); ``truncated`` is never set.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, ClassVar

from vietquant.core.domain import from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.features.panel import FeatureSpec, compute_features
from vietquant.rl.core import Action, Env, Info, Observation, StepResult, _note_read
from vietquant.rl.spaces import Box, Discrete

__all__ = ["DEFAULT_FEATURES", "TradingEnv"]

DEFAULT_FEATURES = (
    "returns:1",
    "returns:5",
    "returns:21",
    "rsi:14",
    "realized_volatility:21",
    "efficiency_ratio:20",
)
_STAT_WARMUP = 20
_DSR_CLIP = 10.0


# ------------------------------------------------------------------ validation helpers


def check_number(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number in [{low}, {high}]")
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise ValueError(f"{name} must be a number in [{low}, {high}]")
    return result


def check_int(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def check_flag(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def check_keys(config: object, allowed: set[str], where: str = "config") -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise ValueError(f"{where} must be a mapping")
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {', '.join(map(str, unknown))}; "
            f"allowed: {', '.join(sorted(allowed))}"
        )
    return config


def parse_time(value: object, name: str) -> int | None:
    """ISO-8601 timestamp with UTC offset to ``ts_ns``; ``None`` stays ``None``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO-8601 string with a UTC offset")
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"{name} must be an ISO-8601 string with a UTC offset") from None
    if moment.tzinfo is None:
        raise ValueError(f"{name} must include a UTC offset")
    return to_ns(moment)


def load_market(spec: object, symbols: Sequence[str]) -> MarketData:
    """Market data from a lab ``data`` config; ``None`` builds a seeded synthetic universe."""
    from vietquant.data.spec import load_data

    if spec is None:
        spec = {"synthetic": {"symbols": list(symbols), "periods": 1500, "seed": 0}}
    data = load_data(spec).data
    _note_read(data)
    return data


# ------------------------------------------------------------------ features


class Prepared:
    """One symbol's float bars and normalised feature rows (immutable once built)."""

    __slots__ = ("close", "first_ok", "iso_cache", "names", "open", "rows", "symbol", "ts")

    def __init__(
        self,
        symbol: str,
        ts: list[int],
        open_: list[float],
        close: list[float],
        names: tuple[str, ...],
        rows: list[tuple[float, ...] | None],
        first_ok: int,
    ) -> None:
        self.symbol = symbol
        self.ts = ts
        self.open = open_
        self.close = close
        self.names = names
        self.rows = rows
        self.first_ok = first_ok
        self.iso_cache: dict[int, str] = {}

    def iso(self, i: int) -> str:
        text = self.iso_cache.get(i)
        if text is None:
            text = self.iso_cache[i] = from_ns(self.ts[i]).isoformat()
        return text


def parse_features(features: object) -> list[FeatureSpec]:
    if features is None:
        features = DEFAULT_FEATURES
    if isinstance(features, str | bytes) or not isinstance(features, Sequence) or not features:
        raise ValueError("features must be a non-empty list of feature specs")
    try:
        return [FeatureSpec.parse(f) for f in features]
    except ValueError as exc:
        raise ValueError(f"features: {exc}") from None


def prepare(
    data: MarketData,
    symbols: Sequence[str],
    specs: Sequence[FeatureSpec],
    normalize: str,
    clip: float,
) -> dict[str, Prepared]:
    """Features for ``symbols``, normalised causally (see the module docstring)."""
    try:
        table = compute_features(data, specs, horizons=(1,))
    except ValueError as exc:
        raise ValueError(f"features: {exc}") from None
    names = tuple(c for spec in specs for c in spec.columns)
    owners = table["symbol"]
    out: dict[str, Prepared] = {}
    for symbol in symbols:
        index = [i for i, s in enumerate(owners) if s == symbol]
        ts, closes = data.series(symbol, "close")
        opens = data.series(symbol, "open")[1]
        close = [float(c) for c in closes]
        open_ = [float(o) for o in opens]
        if min(close) <= 0 or min(open_) <= 0:
            raise ValueError(f"{symbol}: open and close prices must be positive")
        cols = [[table[name][i] for i in index] for name in names]
        out[symbol] = _normalise(symbol, ts, open_, close, names, cols, normalize, clip)
    return out


def _normalise(
    symbol: str,
    ts: list[int],
    open_: list[float],
    close: list[float],
    names: tuple[str, ...],
    cols: list[list[Any]],
    normalize: str,
    clip: float,
) -> Prepared:
    n = len(ts)
    first = next((i for i in range(n) if all(c[i] is not None for c in cols)), None)
    if first is None:
        raise ValueError(f"{symbol}: not enough bars ({n}) for the requested features")
    rows: list[tuple[float, ...] | None] = [None] * n
    k = len(cols)
    mean = [0.0] * k
    m2 = [0.0] * k
    for i in range(first, n):
        count = i - first + 1
        z = []
        for j, col in enumerate(cols):
            v = col[i]
            if v is None or not math.isfinite(v):
                raise ValueError(
                    f"{symbol}: feature {names[j]} is missing or non-finite at bar {i}"
                )
            v = float(v)
            if normalize == "expanding":
                delta = v - mean[j]
                mean[j] += delta / count
                m2[j] += delta * (v - mean[j])
                std = math.sqrt(m2[j] / (count - 1)) if count > 1 else 0.0
                v = (v - mean[j]) / std if std > 1e-12 else 0.0
            z.append(min(max(v, -clip), clip))
        rows[i] = tuple(z)
    warmup = _STAT_WARMUP if normalize == "expanding" else 0
    return Prepared(symbol, ts, open_, close, names, rows, first + warmup)


def check_normalisation(normalize: object, clip: object) -> tuple[str, float]:
    if normalize not in ("expanding", "none"):
        raise ValueError("normalize must be 'expanding' or 'none'")
    return str(normalize), check_number(clip, "clip", 1e-6, 1e6)


# ------------------------------------------------------------------ rewards

_REWARD_KEYS: dict[str, set[str]] = {
    "log_return": set(),
    "pnl": set(),
    "differential_sharpe": {"eta"},
    "risk_adjusted": {"drawdown_penalty", "turnover_penalty"},
}


class Reward:
    """Per-step reward from the step's simple return ``ret`` (equity_{t+1}/equity_t - 1).

    * ``log_return``: ``log(1 + ret)`` (floored at ``log(1e-9)`` for ruin).
    * ``pnl``: ``ret * equity_before / initial_equity``.
    * ``differential_sharpe``: Moody-Saffell differential Sharpe ratio with EMA rate ``eta``
      (default 0.01) of the first and second moments; 0 while the variance estimate is
      degenerate, clipped to ``+-10``.  State restarts every episode.
    * ``risk_adjusted``: ``log(1 + ret) - drawdown_penalty * d(drawdown) - turnover_penalty *
      turnover``; the drawdown term telescopes to ``drawdown_penalty * final drawdown``.

    With a benchmark return ``b`` the reward is computed on the excess (``ret - b``).
    """

    def __init__(self, spec: object, initial_equity: float) -> None:
        kind, params = ("log_return", {}) if spec is None else self._split(spec)
        self.kind = kind
        self.eta = check_number(params.get("eta", 0.01), "reward.eta", 1e-6, 1.0)
        self.drawdown_penalty = check_number(
            params.get("drawdown_penalty", 0.0), "reward.drawdown_penalty", 0.0, 1e6
        )
        self.turnover_penalty = check_number(
            params.get("turnover_penalty", 0.0), "reward.turnover_penalty", 0.0, 1e6
        )
        self._initial = initial_equity
        self._a = 0.0
        self._b = 0.0

    @staticmethod
    def _split(spec: object) -> tuple[str, Mapping[str, Any]]:
        if isinstance(spec, str):
            kind, params = spec, {}
        elif isinstance(spec, Mapping):
            check_keys(spec, {"type", *{k for v in _REWARD_KEYS.values() for k in v}}, "reward")
            kind, params = spec.get("type"), spec
        else:
            raise ValueError("reward must be a string or a mapping with a 'type'")
        if kind not in _REWARD_KEYS:
            raise ValueError(f"reward type must be one of {', '.join(_REWARD_KEYS)}")
        extra = sorted(set(params) - {"type"} - _REWARD_KEYS[kind])
        if extra:
            raise ValueError(f"reward: {kind} does not take {', '.join(extra)}")
        return str(kind), params

    def reset(self) -> None:
        self._a = self._b = 0.0

    def __call__(
        self,
        ret: float,
        equity_before: float,
        turnover: float,
        drawdown_change: float,
        benchmark_return: float = 0.0,
    ) -> float:
        kind = self.kind
        if kind == "pnl":
            return (ret - benchmark_return) * equity_before / self._initial
        if kind == "differential_sharpe":
            return self._dsr(ret - benchmark_return)
        value = math.log(max(1.0 + ret, 1e-9)) - math.log(max(1.0 + benchmark_return, 1e-9))
        if kind == "risk_adjusted":
            value -= self.drawdown_penalty * drawdown_change + self.turnover_penalty * turnover
        return value

    def _dsr(self, r: float) -> float:
        a, b = self._a, self._b
        da, db = r - a, r * r - b
        variance = b - a * a
        value = 0.0
        if variance > 1e-14:
            value = (b * da - 0.5 * a * db) / variance**1.5
            value = min(max(value, -_DSR_CLIP), _DSR_CLIP)
        self._a = a + self.eta * da
        self._b = b + self.eta * db
        return value


# ------------------------------------------------------------------ shared episode logic


class BarEnv(Env):
    """Episode bookkeeping shared by the bar-based environments.

    Decision indices run over ``t0 .. t_max`` (``t_max + 1`` is the last bar inside ``end``);
    an episode takes ``episode_length`` decisions starting at ``t0`` or, with ``random_start``,
    at an offset drawn from the episode seed.  Without ``random_start`` every episode is the same
    window of the same data, whatever the seed.
    """

    def __init__(
        self,
        *,
        ts: list[int],
        first_ok: int,
        window: int,
        start: str | None,
        end: str | None,
        episode_length: int | None,
        random_start: bool,
        initial_equity: float,
        stop_equity: float,
        reward: object,
        seed: int,
    ) -> None:
        self.window = check_int(window, "window", 1, 1000)
        start_ns, end_ns = parse_time(start, "start"), parse_time(end, "end")
        lo = bisect_left(ts, start_ns) if start_ns is not None else 0
        hi = bisect_right(ts, end_ns) - 1 if end_ns is not None else len(ts) - 1
        self._t0 = max(lo, first_ok + self.window - 1)
        self._t_max = hi - 1
        if self._t_max < self._t0:
            raise ValueError(
                "start/end leave no tradable bars (features need warm-up and a next bar to fill)"
            )
        self.n_steps = self._t_max - self._t0 + 1
        if episode_length is not None:
            episode_length = check_int(episode_length, "episode_length", 1, 10**9)
            if episode_length > self.n_steps:
                raise ValueError(
                    f"episode_length {episode_length} exceeds the {self.n_steps} tradable steps"
                )
        self.random_start = check_flag(random_start, "random_start")
        if self.random_start and episode_length is None:
            raise ValueError("random_start needs episode_length")
        self.episode_length = episode_length
        self.initial_equity = check_number(initial_equity, "initial_equity", 1e-9, 1e12)
        self.stop_equity = check_number(stop_equity, "stop_equity", 0.0, 0.999)
        self._reward = Reward(reward, self.initial_equity)
        self._base_seed = check_int(seed, "seed", 0, 2**63 - 1)
        self._episode = -1
        self._ts = ts
        self._active = False
        self._t = self._s = self._stop = self._step_count = self._length = 0
        self._equity = self._peak = self._dd = 0.0
        self._episode_seed = 0

    # ---- subclass hooks -------------------------------------------------------------
    def _bar_iso(self, i: int) -> str:
        raise NotImplementedError

    @property
    def timeline(self) -> tuple[str, ...]:
        """ISO timestamps of the decision bars (the closes at which an agent may act)."""
        return tuple(self._bar_iso(i) for i in range(self._t0, self._t_max + 1))

    @property
    def bar_times(self) -> tuple[int, ...]:
        """Timestamps (ns, UTC) of every bar the environment reads: its own calendar."""
        return tuple(self._ts)

    def _begin(self, seed: int | None, options: Mapping[str, Any] | None) -> None:
        if options:
            raise ValueError("reset options are not supported")
        if seed is not None:
            self._base_seed = check_int(seed, "seed", 0, 2**63 - 1)
            self._episode = 0
        else:
            self._episode += 1
        self._episode_seed = random.Random(f"{self._base_seed}/{self._episode}").getrandbits(31)
        self._length = self.episode_length or self.n_steps
        offset = 0
        if self.random_start:
            offset = random.Random(self._episode_seed).randrange(self.n_steps - self._length + 1)
        self._s = self._t = self._t0 + offset
        self._stop = self._s + self._length
        self._step_count = 0
        self._equity = self._peak = self.initial_equity
        self._dd = 0.0
        self._reward.reset()
        self._active = True

    def _require_active(self) -> None:
        if not self._active:
            raise RuntimeError("call reset() before step(), and again after an episode ends")

    def _account(self, equity: float) -> float:
        """Record the new equity; returns the change in drawdown."""
        self._peak = max(self._peak, equity)
        dd = 1.0 - equity / self._peak
        change = dd - self._dd
        self._dd = dd
        self._equity = equity
        return change

    @property
    def _ruined(self) -> bool:
        return self._equity <= self.stop_equity * self.initial_equity

    def _done(self) -> bool:
        done = self._ruined or self._t >= self._stop
        self._active = not done
        return done

    @property
    def _time_left(self) -> float:
        return (self._length - self._step_count) / self._length


# ------------------------------------------------------------------ TradingEnv

_CONFIG_KEYS = {
    "data",
    "symbol",
    "features",
    "window",
    "actions",
    "allow_short",
    "commission_bps",
    "slippage_bps",
    "reward",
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


class TradingEnv(BarEnv):
    """Take a position in one asset; see the module docstring for timing and cost model.

    ``actions``: ``"discrete3"`` (short, flat, long; needs ``allow_short``), ``"long_flat"``,
    ``{"positions": [...]}`` (ascending fractions in [-1, 1]) or ``"continuous"`` (a one-element
    target position in ``[-1, 1]``, or ``[0, 1]`` without shorting).

    Observation: window of normalised feature rows (oldest first, then the newest), then
    ``position`` (current weight, clipped to [-1, 1]), ``time_remaining`` in [0, 1] and
    ``drawdown`` in [0, 1].

    ``info``: ``ts`` (bar just closed), ``equity``, ``position`` (weight held at that close),
    ``target_position`` (what the last action asked for), ``price`` (close), ``cost``
    (commission plus slippage, in equity units), ``turnover``, ``pnl`` (gross of ``cost``; per
    step ``pnl - cost`` is the equity change), ``drawdown``, ``step``, ``episode_seed``,
    ``ruined`` (equity at or below ``stop_equity * initial_equity``: the episode ends early).
    """

    id: ClassVar[str] = "vietquant/Trading-v0"

    def __init__(
        self,
        data: MarketData,
        symbol: str | None = None,
        *,
        features: Sequence[str | Mapping[str, Any]] | None = None,
        window: int = 1,
        actions: str | Mapping[str, Any] = "discrete3",
        allow_short: bool = True,
        commission_bps: float = 1.0,
        slippage_bps: float = 1.0,
        reward: object = "log_return",
        episode_length: int | None = None,
        random_start: bool = False,
        start: str | None = None,
        end: str | None = None,
        initial_equity: float = 1.0,
        stop_equity: float = 0.0,
        normalize: str = "expanding",
        clip: float = 5.0,
        seed: int = 0,
        _prepared: Prepared | None = None,
    ) -> None:
        if not isinstance(data, MarketData):
            raise ValueError("data must be MarketData")
        if symbol is None:
            if len(data.symbols) != 1:
                raise ValueError(f"symbol is required; data has {', '.join(data.symbols)}")
            symbol = data.symbols[0]
        if symbol not in data.symbols:
            raise ValueError(f"symbol {symbol!r} not in data ({', '.join(data.symbols)})")
        self.allow_short = check_flag(allow_short, "allow_short")
        self._positions, self._continuous = self._parse_actions(actions)
        self.commission_bps = check_number(commission_bps, "commission_bps", 0.0, 10_000.0)
        self.slippage_bps = check_number(slippage_bps, "slippage_bps", 0.0, 10_000.0)
        self._rate = (self.commission_bps + self.slippage_bps) / 1e4
        normalize, clip = check_normalisation(normalize, clip)
        specs = parse_features(features)
        self._data = data
        self.symbol = symbol
        self._params: dict[str, Any] = {
            "features": features,
            "window": window,
            "actions": actions,
            "allow_short": allow_short,
            "commission_bps": commission_bps,
            "slippage_bps": slippage_bps,
            "reward": reward,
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
        prepared = _prepared or prepare(data, [symbol], specs, normalize, clip)[symbol]
        self._prepared = prepared
        super().__init__(
            ts=prepared.ts,
            first_ok=prepared.first_ok,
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
        self._open, self._close, self._rows = prepared.open, prepared.close, prepared.rows
        self._pos = 0.0
        self._target = 0.0
        self._build_spaces(prepared.names, clip)

    # ---- construction ---------------------------------------------------------------
    def _parse_actions(self, actions: object) -> tuple[tuple[float, ...], bool]:
        if actions == "continuous":
            return (), True
        if actions == "discrete3":
            if not self.allow_short:
                raise ValueError("actions 'discrete3' needs allow_short true; use 'long_flat'")
            return (-1.0, 0.0, 1.0), False
        if actions == "long_flat":
            return (0.0, 1.0), False
        if isinstance(actions, Mapping):
            check_keys(actions, {"positions"}, "actions")
            raw = actions.get("positions")
            if isinstance(raw, str | bytes) or not isinstance(raw, Sequence) or len(raw) < 2:
                raise ValueError("actions.positions must list at least two positions")
            positions = tuple(
                sorted(
                    check_number(p, "actions.positions[]", -1.0 if self.allow_short else 0.0, 1.0)
                    for p in raw
                )
            )
            if len(set(positions)) != len(positions):
                raise ValueError("actions.positions must be unique")
            return positions, False
        raise ValueError(
            "actions must be 'discrete3', 'long_flat', 'continuous' or {'positions': [...]}"
        )

    def _build_spaces(self, names: tuple[str, ...], clip: float) -> None:
        k, w = len(names), self.window
        if w == 1:
            feature_names = names
        else:
            feature_names = tuple(
                f"{n}[t]" if j == 0 else f"{n}[t-{j}]" for j in range(w - 1, -1, -1) for n in names
            )
        self.observation_names = (*feature_names, "position", "time_remaining", "drawdown")
        self.observation_space = Box(
            (-clip,) * (k * w) + (-1.0, 0.0, 0.0), (clip,) * (k * w) + (1.0, 1.0, 1.0)
        )
        if self._continuous:
            self.action_space = Box((-1.0 if self.allow_short else 0.0,), (1.0,))
            self.action_names = ("target_position",)
        else:
            self.action_space = Discrete(len(self._positions))
            labels = {-1.0: "short", 0.0: "flat", 1.0: "long"}
            self.action_names = tuple(labels.get(p, f"position={p:g}") for p in self._positions)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> TradingEnv:
        """Build from a JSON-ready mapping.

        Keys (all optional): ``data`` (lab data config; default one synthetic symbol, 1500
        bars), ``symbol``, ``features`` (specs such as ``"rsi:14"``), ``window``, ``actions``,
        ``allow_short``, ``commission_bps``, ``slippage_bps``, ``reward`` (``"log_return"``,
        ``"pnl"``, ``"differential_sharpe"`` or ``{"type": "risk_adjusted",
        "drawdown_penalty": x, "turnover_penalty": y}``), ``episode_length``, ``random_start``,
        ``start``/``end`` (ISO timestamps), ``initial_equity``, ``stop_equity``, ``normalize``,
        ``clip``, ``seed``.
        """
        config = check_keys(config, _CONFIG_KEYS)
        kwargs = {k: v for k, v in config.items() if k not in ("data", "symbol")}
        symbol = config.get("symbol")
        if symbol is not None and not isinstance(symbol, str):
            raise ValueError("symbol must be a string")
        data = load_market(config.get("data"), [symbol or "SYN"])
        return cls(data, symbol, **kwargs)

    def split(self, *, start: str | None = None, end: str | None = None) -> TradingEnv:
        """A sibling env on the same data and features restricted to ``start``/``end``.

        Features are normalised from the same causal history, so a test split has no
        statistics of its own.  Use disjoint ranges for train and test (a decision at the last
        training bar fills at the next bar, so leave one bar between them).
        """
        params = {**self._params, "start": start, "end": end}
        return TradingEnv(self._data, self.symbol, _prepared=self._prepared, **params)

    # ---- accessors ------------------------------------------------------------------
    def _bar_iso(self, i: int) -> str:
        return self._prepared.iso(i)

    @property
    def positions(self) -> tuple[float, ...]:
        """The position fraction of each discrete action (empty for continuous actions)."""
        return self._positions

    def price_history(self, n: int) -> tuple[float, ...]:
        """Up to ``n`` closes ending at the current decision bar (causal), oldest first."""
        self._require_active()
        return tuple(self._close[max(0, self._t - n + 1) : self._t + 1])

    def action_for_position(self, position: float) -> Action:
        """The action whose target position is closest to ``position`` (after clipping)."""
        low = -1.0 if self.allow_short else 0.0
        position = min(max(float(position), low), 1.0)
        if self._continuous:
            return (position,)
        return min(range(len(self._positions)), key=lambda i: abs(self._positions[i] - position))

    # ---- dynamics -------------------------------------------------------------------
    def _observe(self, t: int) -> Observation:
        rows = self._rows
        if self.window == 1:
            features = rows[t]
        else:
            features = tuple(v for j in range(t - self.window + 1, t + 1) for v in rows[j])  # type: ignore[union-attr]
        extra = (min(max(self._pos, -1.0), 1.0), self._time_left, min(max(self._dd, 0.0), 1.0))
        return features + extra  # type: ignore[operator]

    def _info(self, cost: float = 0.0, turnover: float = 0.0, pnl: float = 0.0) -> Info:
        t = self._t
        return {
            "ts": self._bar_iso(t),
            "equity": self._equity,
            "position": self._pos,
            "target_position": self._target,
            "price": self._close[t],
            "cost": cost,
            "turnover": turnover,
            "pnl": pnl,
            "drawdown": self._dd,
            "step": self._step_count,
            "episode_seed": self._episode_seed,
            "ruined": self._ruined,
        }

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        self._begin(seed, options)
        self._pos = self._target = 0.0
        return self._observe(self._t), self._info()

    def _target_position(self, action: Action) -> float:
        if self._continuous:
            if isinstance(action, str | bytes) or not isinstance(action, Sequence):
                raise ValueError("continuous action must be a sequence with one target position")
            if not self.action_space.contains(action):
                raise ValueError(f"action must be one target position in {self.action_space}")
            return float(action[0])
        if not self.action_space.contains(action):
            raise ValueError(f"action must be an int in [0, {len(self._positions) - 1}]")
        return self._positions[action]  # type: ignore[index]

    def step(self, action: Action) -> StepResult:
        self._require_active()
        q = self._target_position(action)
        t, p, e0 = self._t, self._pos, self._equity
        o, c0, c1 = self._open[t + 1], self._close[t], self._close[t + 1]
        e_open = e0 * (1.0 + p * (o / c0 - 1.0))
        if e_open > 0.0:
            w_open = p * (o / c0) * e0 / e_open
            turnover = abs(q - w_open)
            cost = turnover * e_open * self._rate
            e_fill = e_open - cost
            e1 = max(e_fill * (1.0 + q * (c1 / o - 1.0)), 0.0)
        else:  # wiped out by the overnight gap
            turnover = cost = e1 = e_fill = 0.0
        w_end = q * (c1 / o) * e_fill / e1 if e1 > 0.0 else 0.0
        dd_change = self._account(e1)
        reward = self._reward(e1 / e0 - 1.0, e0, turnover, dd_change)
        self._t, self._pos, self._target = t + 1, w_end, q
        self._step_count += 1
        terminated = self._done()
        info = self._info(cost, turnover, e1 - e0 + cost)
        return self._observe(self._t), float(reward), terminated, False, info
