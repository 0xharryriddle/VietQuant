"""Minimal reverse-mode automatic differentiation (adjoint algorithmic differentiation).

A :class:`Var` is a scalar that records every elementary operation on a :class:`Tape`; one
backward sweep over the tape returns the derivative of the output with respect to *every*
input.  Cost: the forward pass does a constant factor more work than the plain function
(one tuple per operation) and the reverse sweep costs about as much again, so the whole gradient
costs O(1) x one function evaluation, independent of the number of inputs (Baur and Strassen,
*Theoret. Comput. Sci.* 22, 1983; Griewank and Walther, *Evaluating Derivatives*, SIAM 2008;
Giles and Glasserman, "Smoking adjoints", *Risk* 19(1), 2006).  Memory is O(number of
operations), so build a fresh tape per Monte Carlo path.

Differentiating a payoff with a kink (``max(x, 0)``) gives the pathwise derivative almost
surely; for discontinuous payoffs use ``relu(x, smoothing=eps)`` or a smoothed digital.

Example::

    value, g = value_and_grad(lambda x, y: x * y + exp(x) / y, [1.0, 2.0])
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from vietquant.numerics.special import normal_cdf as _ncdf
from vietquant.numerics.special import normal_pdf as _npdf

_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


class Tape:
    """Record of operations: node ``i`` stores its parent indices and partial derivatives."""

    __slots__ = ("nodes",)

    def __init__(self) -> None:
        self.nodes: list[tuple[tuple[int, ...], tuple[float, ...]]] = []

    def var(self, value: float) -> Var:
        """New independent variable (a leaf of the tape)."""
        self.nodes.append(((), ()))
        return Var(float(value), self, len(self.nodes) - 1)

    def gradient(self, out: Var) -> list[float]:
        """Adjoints ``d out / d node`` for every node recorded so far (reverse sweep)."""
        if out.tape is not self:
            raise ValueError("output does not belong to this tape")
        adj = [0.0] * len(self.nodes)
        adj[out.idx] = 1.0
        nodes = self.nodes
        for i in range(out.idx, -1, -1):
            a = adj[i]
            if a == 0.0:
                continue
            parents, partials = nodes[i]
            for p, d in zip(parents, partials, strict=True):
                adj[p] += a * d
        return adj


class Var:
    """Differentiable scalar.  Mixes freely with ``float``/``int`` constants.

    Comparisons, ``==`` included, act on values so that a payoff can branch on them.  A ``Var``
    is therefore not hashable: a hash by value would merge two variables with equal values as
    dict keys, in a set or in a ``functools.lru_cache``, and silently drop the gradient of one of
    them, so these raise ``TypeError``.
    """

    __slots__ = ("idx", "tape", "value")

    def __init__(self, value: float, tape: Tape, idx: int) -> None:
        self.value = value
        self.tape = tape
        self.idx = idx

    def _unary(self, value: float, partial: float) -> Var:
        t = self.tape
        t.nodes.append(((self.idx,), (partial,)))
        return Var(value, t, len(t.nodes) - 1)

    def _binary(self, other: Var, value: float, da: float, db: float) -> Var:
        t = self.tape
        if other.tape is not t:
            raise ValueError("operands belong to different tapes")
        t.nodes.append(((self.idx, other.idx), (da, db)))
        return Var(value, t, len(t.nodes) - 1)

    def __add__(self, o: Var | float) -> Var:
        if isinstance(o, Var):
            return self._binary(o, self.value + o.value, 1.0, 1.0)
        return self._unary(self.value + o, 1.0)

    __radd__ = __add__

    def __sub__(self, o: Var | float) -> Var:
        if isinstance(o, Var):
            return self._binary(o, self.value - o.value, 1.0, -1.0)
        return self._unary(self.value - o, 1.0)

    def __rsub__(self, o: float) -> Var:
        return self._unary(o - self.value, -1.0)

    def __mul__(self, o: Var | float) -> Var:
        if isinstance(o, Var):
            return self._binary(o, self.value * o.value, o.value, self.value)
        return self._unary(self.value * o, o)

    __rmul__ = __mul__

    def __truediv__(self, o: Var | float) -> Var:
        if isinstance(o, Var):
            inv = 1.0 / o.value
            q = self.value * inv
            return self._binary(o, q, inv, -q * inv)
        return self._unary(self.value / o, 1.0 / o)

    def __rtruediv__(self, o: float) -> Var:
        inv = 1.0 / self.value
        q = o * inv
        return self._unary(q, -q * inv)

    def __neg__(self) -> Var:
        return self._unary(-self.value, -1.0)

    def __pos__(self) -> Var:
        return self

    def __abs__(self) -> Var:
        return self._unary(abs(self.value), 1.0 if self.value >= 0.0 else -1.0)

    def __pow__(self, p: Var | float) -> Var:
        if isinstance(p, Var):
            if p.tape is not self.tape:
                raise ValueError("operands belong to different tapes")
            if self.value <= 0.0:
                raise ValueError("Var ** Var requires a positive base")
            v = self.value**p.value
            return self._binary(p, v, p.value * v / self.value, v * math.log(self.value))
        if self.value < 0.0 and p != math.floor(p):
            raise ValueError("Var ** p with a negative base needs an integer exponent")
        v = self.value**p
        return self._unary(v, p * self.value ** (p - 1.0) if p != 0.0 else 0.0)

    def __rpow__(self, b: float) -> Var:
        if b <= 0.0:
            raise ValueError("float ** Var requires a positive base")

        v = b**self.value
        return self._unary(v, v * math.log(b))

    # Comparisons act on values so payoffs can branch (the branch is then differentiated).
    # Equality too; defining __eq__ without __hash__ makes Python set __hash__ to None, so a
    # Var is unhashable (see the class docstring).
    def __eq__(self, o: object) -> bool:
        if isinstance(o, Var):
            return self.value == o.value
        if isinstance(o, int | float):
            return self.value == o
        return NotImplemented

    def __lt__(self, o: Var | float) -> bool:
        return self.value < (o.value if isinstance(o, Var) else o)

    def __le__(self, o: Var | float) -> bool:
        return self.value <= (o.value if isinstance(o, Var) else o)

    def __gt__(self, o: Var | float) -> bool:
        return self.value > (o.value if isinstance(o, Var) else o)

    def __ge__(self, o: Var | float) -> bool:
        return self.value >= (o.value if isinstance(o, Var) else o)

    def __float__(self) -> float:
        return self.value

    def __repr__(self) -> str:
        return f"Var({self.value!r})"


def exp(x: Var | float) -> Var | float:
    """``e**x``."""
    if isinstance(x, Var):
        v = math.exp(x.value)
        return x._unary(v, v)
    return math.exp(x)


def log(x: Var | float) -> Var | float:
    """Natural logarithm (``x > 0``)."""
    if isinstance(x, Var):
        return x._unary(math.log(x.value), 1.0 / x.value)
    return math.log(x)


def sqrt(x: Var | float) -> Var | float:
    """Square root (``x > 0`` for a finite derivative)."""
    if isinstance(x, Var):
        v = math.sqrt(x.value)
        return x._unary(v, 0.5 / v)
    return math.sqrt(x)


def erf(x: Var | float) -> Var | float:
    """Error function."""
    if isinstance(x, Var):
        return x._unary(math.erf(x.value), _TWO_OVER_SQRT_PI * math.exp(-x.value * x.value))
    return math.erf(x)


def normal_cdf(x: Var | float) -> Var | float:
    """Standard normal CDF."""
    if isinstance(x, Var):
        return x._unary(_ncdf(x.value), _npdf(x.value))
    return _ncdf(x)


def normal_pdf(x: Var | float) -> Var | float:
    """Standard normal density."""
    if isinstance(x, Var):
        return x._unary(_npdf(x.value), -x.value * _npdf(x.value))
    return _npdf(x)


def relu(x: Var | float, smoothing: float = 0.0) -> Var | float:
    """``max(x, 0)``; derivative 0 for ``x <= 0`` and 1 for ``x > 0`` (the pathwise choice).

    With ``smoothing = eps > 0`` the softplus ``eps * log(1 + exp(x / eps))`` is used instead:
    smooth everywhere, derivative ``sigmoid(x / eps)``, and within ``eps * log 2`` of the kink.

    Args:
        x: argument.
        smoothing: ``eps >= 0`` in the units of ``x``.
    """
    if smoothing < 0.0:
        raise ValueError("smoothing must be non-negative")
    if not isinstance(x, Var):
        if smoothing == 0.0:
            return max(x, 0.0)
        z = x / smoothing
        return smoothing * (max(z, 0.0) + math.log1p(math.exp(-abs(z))))
    if smoothing == 0.0:
        return x._unary(max(x.value, 0.0), 1.0 if x.value > 0.0 else 0.0)
    z = x.value / smoothing
    value = smoothing * (max(z, 0.0) + math.log1p(math.exp(-abs(z))))
    sig = 1.0 / (1.0 + math.exp(-z)) if z >= 0.0 else math.exp(z) / (1.0 + math.exp(z))
    return x._unary(value, sig)


def maximum(x: Var | float, y: Var | float) -> Var | float:
    """``max(x, y)`` with the derivative of the larger argument (ties go to ``x``)."""
    return x if x >= y else y


def value_and_grad(f: Callable[..., Var | float], x: Sequence[float]) -> tuple[float, list[float]]:
    """Value and gradient of ``f(*x)`` by one forward and one reverse sweep.

    Args:
        f: function of ``len(x)`` scalar arguments built from :class:`Var` operations and the
            functions in this module (``math.exp`` etc. would drop the derivative).
        x: point at which to differentiate.

    Returns:
        ``(f(x), [df/dx_0, ..., df/dx_{n-1}])``.  Inputs the output does not depend on get 0.
        Cost is O(1) times one evaluation of ``f`` whatever ``len(x)`` is.
    """
    tape = Tape()
    xs = [tape.var(v) for v in x]
    y = f(*xs)
    if not isinstance(y, Var):
        return float(y), [0.0] * len(xs)
    adj = tape.gradient(y)
    return y.value, [adj[v.idx] for v in xs]


def grad(f: Callable[..., Var | float], x: Sequence[float]) -> list[float]:
    """Gradient of ``f(*x)`` (see :func:`value_and_grad`)."""
    return value_and_grad(f, x)[1]
