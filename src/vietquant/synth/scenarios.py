"""Scenario specs for domain randomisation, stress presets and OHLCV construction.

A *spec* is a JSON-ready dict::

    {"name": "my-scenario", "model": "gbm", "n_steps": 252, "dt": 0.003968,
     "params": {"mu": 0.05, "sigma": 0.2},
     "randomize": {"sigma": [0.1, 0.4], "mu": {"loguniform": [0.01, 0.2]}},
     "cost_multiplier": 1.0, "volume_multiplier": 1.0}

``randomize`` entries override ``params``; each is ``[lo, hi]`` (uniform), ``{"uniform":
[lo, hi]}``, ``{"loguniform": [lo, hi]}`` or ``{"choice": [...]}``.
:func:`sample_scenario` draws one concrete :class:`Scenario`; its ``simulate`` produces
price paths and ``to_dict`` is JSON-ready (log it with the experiment so a run is
reproducible).  ``cost_multiplier`` / ``volume_multiplier`` are *hints* for the consumer
(scale cost models, volumes); they do not alter prices.

Models (``params`` keys, annualised, ``dt`` in years): ``gbm`` (``mu, sigma``), ``heston``
(``v0, kappa, theta, xi, rho, r``), ``merton`` (``mu, sigma, jump_intensity, jump_mean,
jump_std``), ``ou`` (log-price OU: ``kappa, theta, sigma``; price = ``s0 exp(x)`` with
``x0 = 0``), ``garch`` (``omega, alpha, beta, mu`` per step; optional ``dist, nu``),
``regime`` (``mus, sigmas, transition`` per step), ``cointegrated`` (``beta, kappa,
sigma_spread, sigma_common`` per step; each path yields two series).

Stress presets (:data:`PRESETS`, :func:`preset`):

* ``crash`` – Merton with frequent large negative jumps (about 8 per year, mean log jump -8%).
* ``vol_spike`` – two-regime returns, calm vs. a sticky stress state with 4x volatility.
* ``liquidity_drought`` – plain GBM with ``cost_multiplier=5`` and ``volume_multiplier=0.25``.
* ``trend`` – GBM with strong positive drift (mu 0.6, sigma 0.15).
* ``mean_reverting`` – log-price OU with a half-life of about 10 bars.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from vietquant.core.domain import NS_PER_DAY, Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.synth import models

MODELS = ("gbm", "heston", "merton", "ou", "garch", "regime", "cointegrated")
_TRADING_DAYS = 252.0
_SPEC_KEYS = {
    "name",
    "model",
    "n_steps",
    "dt",
    "params",
    "randomize",
    "cost_multiplier",
    "volume_multiplier",
}
_REQUIRED = {
    "gbm": {"mu", "sigma"},
    "heston": {"v0", "kappa", "theta", "xi", "rho", "r"},
    "merton": {"mu", "sigma", "jump_intensity", "jump_mean", "jump_std"},
    "ou": {"kappa", "theta", "sigma"},
    "garch": {"omega", "alpha", "beta"},
    "regime": {"mus", "sigmas", "transition"},
    "cointegrated": set(),
}
_OPTIONAL = {
    "garch": {"mu", "dist", "nu"},
    "cointegrated": {"beta", "kappa", "sigma_spread", "sigma_common"},
}


@dataclass(frozen=True, slots=True)
class Scenario:
    """A concrete (fully sampled) scenario."""

    name: str
    model: str
    params: dict[str, Any]
    n_steps: int
    dt: float
    cost_multiplier: float = 1.0
    volume_multiplier: float = 1.0
    sampled: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready; ``sampled`` records the randomised draws."""
        return {
            "name": self.name,
            "model": self.model,
            "n_steps": self.n_steps,
            "dt": self.dt,
            "params": dict(self.params),
            "cost_multiplier": self.cost_multiplier,
            "volume_multiplier": self.volume_multiplier,
            "sampled": dict(self.sampled),
        }

    def simulate(
        self, rng: random.Random, n_paths: int = 1, s0: float = 100.0
    ) -> list[list[float]]:
        """Price paths ``[path][t]`` (n_steps + 1 points); cointegrated: 2 * n_paths series."""
        p, n, m = self.params, self.n_steps, self.model
        if m == "gbm":
            return models.gbm_paths(s0, p["mu"], p["sigma"], self.dt, n, n_paths, rng)
        if m == "heston":
            prices, _ = models.heston_paths(
                s0, p["v0"], p["kappa"], p["theta"], p["xi"], p["rho"], p["r"], self.dt, n,
                n_paths, rng,
            )  # fmt: skip
            return prices
        if m == "merton":
            return models.merton_paths(
                s0, p["mu"], p["sigma"], p["jump_intensity"], p["jump_mean"], p["jump_std"],
                self.dt, n, n_paths, rng,
            )  # fmt: skip
        if m == "ou":
            xs = models.ou_paths(0.0, p["kappa"], p["theta"], p["sigma"], self.dt, n, n_paths, rng)
            return [[s0 * math.exp(x) for x in path] for path in xs]
        if m == "garch":
            rets, _ = models.garch_returns(
                p["omega"], p["alpha"], p["beta"], n, n_paths, rng,
                p.get("dist", "normal"), p.get("nu", 5.0),
            )  # fmt: skip
            return returns_to_prices(rets, s0, p.get("mu", 0.0))
        if m == "regime":
            rets, _ = models.regime_switching_returns(
                p["mus"], p["sigmas"], p["transition"], n, n_paths, rng
            )
            return returns_to_prices(rets, s0)
        out: list[list[float]] = []
        for _ in range(n_paths):
            a, b = models.cointegrated_pair(n, rng, p0=s0, **p)
            out.extend((a, b))
        return out


def returns_to_prices(
    returns: Sequence[Sequence[float]], s0: float = 100.0, drift: float = 0.0
) -> list[list[float]]:
    """Compound log returns into price paths starting at ``s0``."""
    if not s0 > 0:
        raise ValueError("s0 must be positive")
    out = []
    for path in returns:
        s, prices = s0, [s0]
        for r in path:
            s *= math.exp(r + drift)
            prices.append(s)
        out.append(prices)
    return out


def _draw(name: str, rule: Any, rng: random.Random) -> Any:
    if isinstance(rule, (list, tuple)):
        rule = {"uniform": rule}
    if not isinstance(rule, dict) or len(rule) != 1:
        raise ValueError(f"randomize[{name!r}] must be [lo, hi] or a single-key dict")
    ((kind, arg),) = rule.items()
    if kind == "choice":
        if not isinstance(arg, (list, tuple)) or not arg:
            raise ValueError(f"randomize[{name!r}].choice must be a nonempty list")
        return arg[rng.randrange(len(arg))]
    if kind in ("uniform", "loguniform"):
        if not isinstance(arg, (list, tuple)) or len(arg) != 2 or not arg[0] <= arg[1]:
            raise ValueError(f"randomize[{name!r}].{kind} must be [lo, hi] with lo <= hi")
        lo, hi = float(arg[0]), float(arg[1])
        if kind == "uniform":
            return lo + (hi - lo) * rng.random()
        if lo <= 0:
            raise ValueError(f"randomize[{name!r}].loguniform bounds must be positive")
        return math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * rng.random())
    raise ValueError(f"randomize[{name!r}]: unknown rule {kind!r}")


def validate_spec(spec: dict[str, Any]) -> None:
    """Raise ``ValueError`` naming the offending field for an invalid spec."""
    if not isinstance(spec, dict):
        raise ValueError("spec must be a mapping")
    unknown = set(spec) - _SPEC_KEYS
    if unknown:
        raise ValueError(f"unknown spec keys: {sorted(unknown)}")
    model = spec.get("model")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    for key in ("n_steps",):
        v = spec.get(key)
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"{key} must be an integer >= 1")
    if not spec.get("dt", 1.0 / _TRADING_DAYS) > 0:
        raise ValueError("dt must be positive")
    for key in ("cost_multiplier", "volume_multiplier"):
        if not spec.get(key, 1.0) > 0:
            raise ValueError(f"{key} must be positive")
    params, rand = spec.get("params", {}), spec.get("randomize", {})
    if not isinstance(params, dict) or not isinstance(rand, dict):
        raise ValueError("params and randomize must be mappings")
    allowed = _REQUIRED[model] | _OPTIONAL.get(model, set())
    bad = (set(params) | set(rand)) - allowed
    if bad:
        raise ValueError(f"params/randomize keys not valid for model {model!r}: {sorted(bad)}")
    missing = _REQUIRED[model] - set(params) - set(rand)
    if missing:
        raise ValueError(f"missing params for model {model!r}: {sorted(missing)}")


def sample_scenario(spec: dict[str, Any], rng: random.Random) -> Scenario:
    """Draw one concrete scenario from ``spec`` (domain randomisation); deterministic in ``rng``."""
    validate_spec(spec)
    params = dict(spec.get("params", {}))
    sampled: dict[str, Any] = {}
    for name, rule in spec.get("randomize", {}).items():
        sampled[name] = params[name] = _draw(name, rule, rng)
    return Scenario(
        name=spec.get("name", spec["model"]),
        model=spec["model"],
        params=params,
        n_steps=spec["n_steps"],
        dt=spec.get("dt", 1.0 / _TRADING_DAYS),
        cost_multiplier=spec.get("cost_multiplier", 1.0),
        volume_multiplier=spec.get("volume_multiplier", 1.0),
        sampled=sampled,
    )


_DT = 1.0 / _TRADING_DAYS
PRESETS: dict[str, dict[str, Any]] = {
    "crash": {
        "name": "crash",
        "model": "merton",
        "n_steps": 252,
        "dt": _DT,
        "params": {
            "mu": 0.05,
            "sigma": 0.2,
            "jump_intensity": 8.0,
            "jump_mean": -0.08,
            "jump_std": 0.04,
        },
    },  # fmt: skip
    "vol_spike": {
        "name": "vol_spike",
        "model": "regime",
        "n_steps": 252,
        "dt": _DT,
        "params": {
            "mus": [0.0004, -0.001],
            "sigmas": [0.008, 0.032],
            "transition": [[0.99, 0.01], [0.05, 0.95]],
        },
    },
    "liquidity_drought": {
        "name": "liquidity_drought",
        "model": "gbm",
        "n_steps": 252,
        "dt": _DT,
        "params": {"mu": 0.05, "sigma": 0.25},
        "cost_multiplier": 5.0,
        "volume_multiplier": 0.25,
    },
    "trend": {
        "name": "trend",
        "model": "gbm",
        "n_steps": 252,
        "dt": _DT,
        "params": {"mu": 0.6, "sigma": 0.15},
    },
    "mean_reverting": {
        "name": "mean_reverting",
        "model": "ou",
        "n_steps": 252,
        "dt": 1.0,
        "params": {"kappa": math.log(2.0) / 10.0, "theta": 0.0, "sigma": 0.02},
    },
}


def preset(name: str, **overrides: Any) -> dict[str, Any]:
    """Copy of a stress preset spec; ``overrides`` replace top-level keys (``params`` is merged)."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    spec = {k: (dict(v) if isinstance(v, dict) else v) for k, v in PRESETS[name].items()}
    for key, value in overrides.items():
        if key == "params":
            spec["params"].update(value)
        else:
            spec[key] = value
    return spec


def to_market_data(
    series: Sequence[float] | Sequence[Sequence[float]],
    symbols: Sequence[str],
    start: datetime,
    interval: int | timedelta = NS_PER_DAY,
    *,
    kind: str = "prices",
    s0: float = 100.0,
    rng: random.Random | None = None,
    gap_noise: float = 0.3,
    wick: float = 0.5,
    base_volume: float = 1e6,
    volume_noise: float = 0.3,
    volume_activity: float = 0.5,
    volume_multiplier: float = 1.0,
    tick_size: str = "0.01",
) -> MarketData:
    """Build an OHLCV :class:`MarketData` from price paths (or return paths) for ``symbols``.

    ``series`` is one path (flat floats; needs ``len(symbols) == 1``) or one path per
    symbol.  ``kind="returns"`` compounds log returns from ``s0`` first.  Bar ``i`` closes at
    ``start + i * interval`` with ``close = path[i]``.  The open is the *previous* close
    times ``exp(gap_noise * sigma * Z)`` (``sigma`` = the path's realised log-return sd;
    first bar gaps from its own close), high/low extend the ``open/close`` envelope by
    ``|Z| * wick * sigma``, so ``low <= min(open, close) <= max(open, close) <= high`` always.
    Volume is ``base_volume * volume_multiplier * exp(volume_noise Z + volume_activity *
    min(|r|/sigma, 6))`` (bigger moves trade more).  Prices are snapped to ``tick_size``.
    Gap/wick/volume noise uses ``rng`` (default ``Random(0)``) so output is deterministic.
    """
    if kind not in ("prices", "returns"):
        raise ValueError("kind must be 'prices' or 'returns'")
    names = list(symbols)
    if not names or len(set(names)) != len(names):
        raise ValueError("symbols must be nonempty and unique")
    if start.tzinfo is None:
        raise ValueError("start must be timezone-aware")
    for name, v in (("gap_noise", gap_noise), ("wick", wick), ("volume_noise", volume_noise),
                    ("volume_activity", volume_activity)):  # fmt: skip
        if not v >= 0:
            raise ValueError(f"{name} must be nonnegative")
    if not base_volume > 0 or not volume_multiplier > 0:
        raise ValueError("base_volume and volume_multiplier must be positive")
    step_ns = int(interval.total_seconds() * 1e9) if isinstance(interval, timedelta) else interval
    if step_ns < 1:
        raise ValueError("interval must be positive")
    paths: Sequence[Sequence[float]] = (
        [series] if series and not isinstance(series[0], Sequence) else list(series)  # type: ignore[list-item]
    )
    if len(paths) != len(names):
        raise ValueError(f"got {len(paths)} series for {len(names)} symbols")
    if kind == "returns":
        paths = returns_to_prices(paths, s0)
    rng = rng or random.Random(0)
    first = to_ns(start)
    bars: list[Bar] = []
    for name, path in zip(names, paths, strict=True):
        if len(path) < 2 or any(not (p > 0 and math.isfinite(p)) for p in path):
            raise ValueError(f"series for {name} must have >= 2 positive finite prices")
        inst = Instrument(name, tick_size=Decimal(tick_size))
        tick = float(inst.tick_size)

        def ticks(price: float, tick: float = tick) -> int:
            return max(1, round(price / tick))

        logs = [math.log(p) for p in path]
        rets = [b - a for a, b in zip(logs, logs[1:], strict=False)]
        mean = sum(rets) / len(rets)
        sigma = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)) or 1e-9
        prev = logs[0]
        for i, lc in enumerate(logs):
            lo_ = prev + gap_noise * sigma * rng.gauss(0.0, 1.0)
            up = abs(rng.gauss(0.0, 1.0)) * wick * sigma
            down = abs(rng.gauss(0.0, 1.0)) * wick * sigma
            activity = min(abs(lc - prev) / sigma, 6.0)
            volume = (
                base_volume * volume_multiplier
                * math.exp(volume_noise * rng.gauss(0.0, 1.0) + volume_activity * activity)
            )  # fmt: skip
            o, c = ticks(math.exp(lo_)), ticks(math.exp(lc))
            high = max(o, c, ticks(math.exp(max(lo_, lc) + up)))
            low = min(o, c, ticks(math.exp(min(lo_, lc) - down)))
            bars.append(
                Bar(
                    name,
                    first + i * step_ns,
                    inst.from_ticks(o),
                    inst.from_ticks(high),
                    inst.from_ticks(max(1, low)),
                    inst.from_ticks(c),
                    Decimal(max(1, round(volume))),
                )
            )
            prev = lc
    return MarketData.from_bars(bars)
