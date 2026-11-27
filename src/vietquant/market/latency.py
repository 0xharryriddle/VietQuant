"""ABIDES-style latency models and the exchange pipeline of the agent-based market.

In ABIDES (Byrd, Hybinette and Balch, 2020) every message between an agent and the exchange
takes time: the agent's order travels to the exchange, the exchange spends computation time
matching it, and market data travels back.  An agent with a shorter path sees the book earlier
and reaches the matching engine first.  This module holds the delay models and the
:class:`ExchangePipeline` that :class:`vietquant.market.multiagent.AgentMarket` consumes:

* ``order_entry``  - agent to exchange delay of every order or cancel message (seconds);
* ``matching_s``   - exchange processing time added after arrival (a fixed number of seconds);
* ``market_data``  - exchange to agent delay: an agent that wakes at ``t`` decides on the book
  as it stood at ``t - delay``.

Each delay is a :class:`LatencyModel`.  A plain number means :class:`ConstantLatency`.

* :class:`ConstantLatency` - the same delay for everybody.
* :class:`MatrixLatency` - a delay per agent, looked up by the agent's name (``"noise3"``), then
  by its kind (``"noise"``), then the default.
* :class:`JitterLatency` - ``base + U(0, jitter)``.
* :class:`CubicLatency` - ``min + scale * (x**-3 - 1)`` with ``x ~ U(clip, 1)``: a floor with a
  bounded heavy right tail, in the spirit of the cubic jitter model of ABIDES (the
  parametrisation here is this library's own, not a port of the ABIDES code).

Randomness comes from the ``random.Random`` the market passes in, which it derives from its seed,
so equal seeds give equal latencies.  ``bound()`` is the largest delay a model can return.

Limits.  Acknowledgements, fills and own-account updates reach the agent without delay; only
the book view (best bid, ask, mid and the mid history) is delayed; the fundamental value and
the volatility estimate are not.  Messages from one agent can overtake each other when the
delay is random.  There is no bandwidth or queueing model: the matching delay is a constant.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "ConstantLatency",
    "CubicLatency",
    "ExchangePipeline",
    "JitterLatency",
    "LatencyModel",
    "MatrixLatency",
    "latency_from_spec",
]


def _seconds(name: str, value: object, high: float = 3600.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number of seconds in [0, {high}]")
    out = float(value)
    if not math.isfinite(out) or not 0.0 <= out <= high:
        raise ValueError(f"{name} must be a number of seconds in [0, {high}]")
    return out


@runtime_checkable
class LatencyModel(Protocol):
    """A delay in seconds for one message of one agent."""

    def sample(self, agent: str, kind: str, rng: Any) -> float: ...

    def bound(self) -> float: ...


@dataclass(frozen=True)
class ConstantLatency:
    """The same delay for every agent and message."""

    seconds: float = 0.0

    def __post_init__(self) -> None:
        _seconds("latency.seconds", self.seconds)

    def sample(self, agent: str, kind: str, rng: Any) -> float:
        return float(self.seconds)

    def bound(self) -> float:
        return float(self.seconds)


@dataclass(frozen=True)
class MatrixLatency:
    """A delay per agent: ``per_agent[name]``, else ``per_agent[kind]``, else ``default``."""

    per_agent: Mapping[str, float] = field(default_factory=dict)
    default: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.per_agent, Mapping):
            raise ValueError("latency.per_agent must be a mapping of agent name or kind to seconds")
        for key, value in self.per_agent.items():
            _seconds(f"latency.per_agent[{key!r}]", value)
        _seconds("latency.default", self.default)

    def sample(self, agent: str, kind: str, rng: Any) -> float:
        table = self.per_agent
        if agent in table:
            return float(table[agent])
        if kind in table:
            return float(table[kind])
        return float(self.default)

    def bound(self) -> float:
        return float(max([self.default, *self.per_agent.values()]))


@dataclass(frozen=True)
class JitterLatency:
    """``base_s`` plus a uniform jitter in ``[0, jitter_s]``."""

    base_s: float = 0.0
    jitter_s: float = 0.0

    def __post_init__(self) -> None:
        _seconds("latency.base_s", self.base_s)
        _seconds("latency.jitter_s", self.jitter_s)

    def sample(self, agent: str, kind: str, rng: Any) -> float:
        return self.base_s + self.jitter_s * rng.random()

    def bound(self) -> float:
        return float(self.base_s + self.jitter_s)


@dataclass(frozen=True)
class CubicLatency:
    """``min_s + scale_s * (x**-3 - 1)`` with ``x`` uniform in ``[clip, 1]``.

    The draw equals ``min_s`` at ``x = 1`` and is at most ``min_s + scale_s * (clip**-3 - 1)``.
    Its mean is :meth:`mean`.
    """

    min_s: float = 0.0
    scale_s: float = 0.0
    clip: float = 0.1

    def __post_init__(self) -> None:
        _seconds("latency.min_s", self.min_s)
        _seconds("latency.scale_s", self.scale_s)
        if (
            isinstance(self.clip, bool)
            or not isinstance(self.clip, (int, float))
            or not 0.0 < self.clip < 1.0
        ):
            raise ValueError("latency.clip must be a number in (0, 1)")

    def sample(self, agent: str, kind: str, rng: Any) -> float:
        x = self.clip + (1.0 - self.clip) * rng.random()
        return self.min_s + self.scale_s * (x**-3 - 1.0)

    def bound(self) -> float:
        return float(self.min_s + self.scale_s * (self.clip**-3 - 1.0))

    def mean(self) -> float:
        """``min_s + scale_s * (((clip**-2 - 1) / 2) / (1 - clip) - 1)``."""
        c = self.clip
        return self.min_s + self.scale_s * ((c**-2 - 1.0) / 2.0 / (1.0 - c) - 1.0)


_KINDS: dict[str, type] = {
    "constant": ConstantLatency,
    "matrix": MatrixLatency,
    "jitter": JitterLatency,
    "cubic": CubicLatency,
}


def latency_from_spec(name: str, spec: object) -> LatencyModel:
    """A model from a number (constant), a ready model, or ``{"kind": ..., **fields}``.

    Errors name ``name`` (the config key), for example ``pipeline.order_entry``.
    """
    if isinstance(spec, LatencyModel):
        return spec
    if isinstance(spec, bool):
        raise ValueError(f"{name} must be a number of seconds or a latency mapping")
    if isinstance(spec, (int, float)):
        return ConstantLatency(_seconds(name, spec))
    if not isinstance(spec, Mapping):
        raise ValueError(f"{name} must be a number of seconds or a latency mapping")
    kind = spec.get("kind")
    if kind not in _KINDS:
        raise ValueError(f"{name}.kind must be one of {sorted(_KINDS)}")
    cls = _KINDS[kind]
    params = {k: v for k, v in spec.items() if k != "kind"}
    allowed = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"{name} has unknown keys {unknown}; allowed {sorted(allowed)}")
    try:
        return cls(**params)  # type: ignore[no-any-return]
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None


@dataclass(frozen=True)
class ExchangePipeline:
    """Order-entry delay, matching time and market-data delay of the simulated exchange.

    ``ExchangePipeline()`` has no delays at all and is :attr:`active` only when some delay
    can be positive.  Numbers are accepted for every field and mean constant seconds.
    """

    order_entry: Any = 0.0
    matching_s: float = 0.0
    market_data: Any = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "order_entry", latency_from_spec("pipeline.order_entry", self.order_entry)
        )
        object.__setattr__(
            self, "market_data", latency_from_spec("pipeline.market_data", self.market_data)
        )
        _seconds("pipeline.matching_s", self.matching_s)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ExchangePipeline:
        """Build from ``{"order_entry": ..., "matching_s": ..., "market_data": ...}``."""
        if not isinstance(data, Mapping):
            raise ValueError("pipeline must be a mapping")
        unknown = sorted(set(data) - {"order_entry", "matching_s", "market_data"})
        if unknown:
            raise ValueError(
                f"pipeline has unknown keys {unknown}; "
                "allowed ['market_data', 'matching_s', 'order_entry']"
            )
        return cls(**dict(data))

    @property
    def active(self) -> bool:
        """True when any delay can be positive."""
        return bool(
            self.order_entry.bound() > 0 or self.matching_s > 0 or self.market_data.bound() > 0
        )

    def entry_delay(self, agent: str, kind: str, rng: Any) -> float:
        """Seconds from sending an order to its processing by the matching engine."""
        return float(self.order_entry.sample(agent, kind, rng)) + self.matching_s

    def data_delay(self, agent: str, kind: str, rng: Any) -> float:
        """Seconds by which the agent's view of the book lags."""
        return float(self.market_data.sample(agent, kind, rng))

    def max_data_delay(self) -> float:
        return float(self.market_data.bound())
