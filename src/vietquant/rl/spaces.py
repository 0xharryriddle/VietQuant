"""Action and observation spaces without NumPy.

They mirror the two Gymnasium spaces the environments need.  ``vietquant.rl.gym`` converts
them to ``gymnasium.spaces`` objects when the ``[rl]`` extra is installed.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Discrete:
    """The integers ``0 .. n - 1``."""

    n: int

    def __post_init__(self) -> None:
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 1:
            raise ValueError("Discrete.n must be a positive int")

    def sample(self, rng: random.Random, mask: Sequence[bool] | None = None) -> int:
        """A uniform draw; with ``mask``, uniform over the allowed actions."""
        if mask is None:
            return rng.randrange(self.n)
        if len(mask) != self.n:
            raise ValueError("mask length must equal n")
        allowed = [i for i, ok in enumerate(mask) if ok]
        if not allowed:
            raise ValueError("mask allows no action")
        return allowed[rng.randrange(len(allowed))]

    def contains(self, value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < self.n


@dataclass(frozen=True, slots=True)
class Box:
    """A one-dimensional box ``low[i] <= x[i] <= high[i]``; bounds may be infinite."""

    low: tuple[float, ...]
    high: tuple[float, ...]

    def __post_init__(self) -> None:
        low = tuple(float(v) for v in self.low)
        high = tuple(float(v) for v in self.high)
        if not low or len(low) != len(high):
            raise ValueError("Box needs equally long, non-empty low and high")
        if any(math.isnan(a) or math.isnan(b) or a > b for a, b in zip(low, high, strict=True)):
            raise ValueError("Box needs low <= high and no NaN")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    @classmethod
    def uniform(cls, low: float, high: float, size: int) -> Box:
        """A box with the same bounds in each of ``size`` dimensions."""
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("size must be a positive int")
        return cls((low,) * size, (high,) * size)

    @property
    def shape(self) -> tuple[int]:
        return (len(self.low),)

    @property
    def bounded(self) -> bool:
        return all(math.isfinite(v) for v in (*self.low, *self.high))

    def sample(self, rng: random.Random) -> tuple[float, ...]:
        """A uniform draw; needs finite bounds."""
        if not self.bounded:
            raise ValueError("cannot sample an unbounded Box")
        return tuple(rng.uniform(a, b) for a, b in zip(self.low, self.high, strict=True))

    def contains(self, value: object) -> bool:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            return False
        if len(value) != len(self.low):
            return False
        for v, a, b in zip(value, self.low, self.high, strict=True):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not a <= v <= b:
                return False
        return True

    def clip(self, value: Sequence[float]) -> tuple[float, ...]:
        if len(value) != len(self.low):
            raise ValueError("value length must match the box")
        return tuple(
            min(max(float(v), a), b) for v, a, b in zip(value, self.low, self.high, strict=True)
        )


Space = Discrete | Box
