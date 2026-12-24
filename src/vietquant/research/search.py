"""Parameter spaces, seeded samplers and objectives for strategy search (stdlib only).

Spaces
    :class:`Int`, :class:`Float` (optionally ``log``/``step``) and :class:`Categorical`
    dimensions are collected in a :class:`Space`, which adds *conditions* (a callable
    ``params -> bool`` or an expression such as ``"fast < slow"``), *pairs* (``("fast", "<",
    "slow")``) and *derived* parameters (``{"slow": "fast * 3"}``, computed after sampling, so
    two parameters move together).  Every dimension maps to and from the unit interval, so
    all samplers work in the unit cube and the space turns points into parameter dicts.

Samplers (ask/tell, each fully determined by ``seed`` and the scores told so far)
    ``grid``, ``random``, ``lhs`` (Latin hypercube), ``halving`` (successive halving),
    ``hyperband``, ``tpe`` (pure-Python Parzen estimators), ``gp`` (exact Gaussian process with
    expected improvement; NumPy when installed, a stdlib Cholesky otherwise), ``genetic`` and
    ``cmaes`` (separable CMA-ES).  Samplers *maximise* the scores they are told.  Model-based
    samplers propose ``batch_size`` points per round, so a run is the same whatever the number
    of workers; ``batch_size=1`` is the sequential algorithm.

Objectives
    :func:`make_objective` turns a metric name (``"sharpe"``, ``"calmar"``, ``"-volatility"``),
    a loss name (:data:`LOSSES`: freqtrade-style ``sharpe``, ``sortino``, ``calmar``,
    ``max_drawdown``, ``max_drawdown_relative``, ``profit_drawdown``, ``multi_metric``,
    ``trade_count_normalised`` ...) or a callable ``metrics -> float`` into an
    :class:`Objective` that scores a metrics mapping (higher is better, ``None`` = unusable).
    The loss formulas are defined here (documented in ``docs/optimization.md``); they are
    inspired by, not byte-compatible with, freqtrade's hyperopt losses.
"""

from __future__ import annotations

import ast
import functools
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from vietquant import diagnostics as diag
from vietquant.plugins import PluginError, Registry

__all__ = [
    "CMAESSampler",
    "Categorical",
    "Float",
    "GPSampler",
    "GeneticSampler",
    "GridSampler",
    "HalvingSampler",
    "HyperbandSampler",
    "Int",
    "LOSSES",
    "MAX_CONDITIONS",
    "MAX_DRAW_TRIES",
    "MAX_EXPRESSION_CHARS",
    "MAX_GRID_POINTS",
    "LatinHypercubeSampler",
    "Objective",
    "RandomSampler",
    "SAMPLERS",
    "SearchError",
    "SearchTrial",
    "Space",
    "Suggestion",
    "TPESampler",
    "compile_expression",
    "make_objective",
    "check_untrusted_spec",
    "make_sampler",
]


class SearchError(ValueError):
    """Invalid space, sampler or objective specification."""


# ----------------------------------------------------------------------- expressions

_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "int": int,
    "float": float,
    "sqrt": math.sqrt,
    "log": math.log,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}
_ALLOWED = (
    ast.Expression,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.IfExp,
    ast.Name,
    ast.Constant,
    ast.Call,
    ast.Load,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Tuple,
    ast.List,
)


_MAX_INT_BITS = 4096
_MAX_EXPONENT = 64
MAX_GRID_POINTS = 100_000  # points of one (unconditioned) grid, and levels of one dimension
MAX_DRAW_TRIES = 10_000  # rejection-sampling attempts per draw (``Space(max_tries=...)`` clamps)
MAX_CONDITIONS = 32  # conditions, pairs and derived parameters accepted from untrusted callers
MAX_EXPRESSION_CHARS = 1_000
_CHECK_EVERY = 256  # iterations between deadline checks in the draw and grid loops


def _checked_pow(a: Any, b: Any) -> Any:
    """``a ** b`` with the cost of the integer result bounded (a space is untrusted input)."""
    if isinstance(a, int) and isinstance(b, int) and not isinstance(a, bool):
        if b > _MAX_EXPONENT or abs(a).bit_length() * max(b, 0) > _MAX_INT_BITS:
            raise SearchError("expression power is too large")
    elif isinstance(a, str | bytes | list | tuple) or isinstance(b, str | bytes | list | tuple):
        raise SearchError("expression power needs numbers")
    return a**b


def _checked_mul(a: Any, b: Any) -> Any:
    """``a * b`` for numbers only (no string or list repetition), integer size bounded."""
    if isinstance(a, str | bytes | list | tuple) or isinstance(b, str | bytes | list | tuple):
        raise SearchError("expression multiplication needs numbers")
    if isinstance(a, int) and isinstance(b, int):
        if a.bit_length() + b.bit_length() > _MAX_INT_BITS:
            raise SearchError("expression product is too large")
    return a * b


def _checked_mod(a: Any, b: Any) -> Any:
    """``a % b`` for numbers only: ``'%999999999d' % x`` would build a huge string."""
    if isinstance(a, str | bytes | list | tuple) or isinstance(b, str | bytes | list | tuple):
        raise SearchError("expression modulo needs numbers")
    return a % b


class _Bound(ast.NodeTransformer):
    """Route ``*``, ``**`` and ``%`` through the checked helpers."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        helper = {ast.Pow: "__vq_pow", ast.Mult: "__vq_mul", ast.Mod: "__vq_mod"}.get(type(node.op))
        if helper is None:
            return node
        call = ast.Call(ast.Name(helper, ast.Load()), [node.left, node.right], [])
        return ast.copy_location(call, node)


_HELPERS: dict[str, Callable[..., Any]] = {
    "__vq_pow": _checked_pow,
    "__vq_mul": _checked_mul,
    "__vq_mod": _checked_mod,
}


def compile_expression(text: str, names: Sequence[str] | None = None) -> Callable[[Mapping], Any]:
    """Compile a small arithmetic/boolean expression over parameter names.

    Only operators, comparisons, constants, parameter names and the functions
    ``abs min max round int float sqrt log exp floor ceil`` are allowed (no attribute access,
    subscripts or lambdas).  With ``names`` given, unknown names are rejected up front.
    """
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise SearchError(f"invalid expression {text!r}: {exc.msg}") from None
    used: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise SearchError(f"expression {text!r} uses unsupported syntax: {type(node).__name__}")
        if isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords
        ):
            raise SearchError(f"expression {text!r} may only call {sorted(_FUNCS)}")
        if isinstance(node, ast.Name) and node.id not in _FUNCS:
            used.add(node.id)
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Mod)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.left.value, str | bytes)
        ):
            raise SearchError(f"expression {text!r} may not format strings with %")
    if names is not None and used - set(names):
        raise SearchError(f"expression {text!r} uses unknown names {sorted(used - set(names))}")
    tree = ast.fix_missing_locations(_Bound().visit(tree))
    code = compile(tree, "<expression>", "eval")

    def evaluate(params: Mapping[str, Any]) -> Any:
        return eval(code, {"__builtins__": {}, **_FUNCS, **_HELPERS}, dict(params))

    return evaluate


# ----------------------------------------------------------------------- dimensions


def _clip(u: float) -> float:
    return min(max(u, 0.0), math.nextafter(1.0, 0.0))


def _check_levels(count: int, kind: str) -> None:
    if count > MAX_GRID_POINTS:
        raise SearchError(
            f"a {kind} dimension would need {count} levels; the limit is {MAX_GRID_POINTS} "
            "(give a coarser step or fewer points)"
        )


@dataclass(frozen=True, slots=True)
class Int:
    """Integer in ``[low, high]`` every ``step`` (``log=True`` samples log-uniformly, step 1)."""

    low: int
    high: int
    step: int = 1
    log: bool = False

    def __post_init__(self) -> None:
        for name in ("low", "high", "step"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), int):
                raise SearchError(f"Int.{name} must be an int")
        if self.low > self.high or self.step < 1:
            raise SearchError("Int needs low <= high and step >= 1")
        if self.log and (self.low < 1 or self.step != 1):
            raise SearchError("Int(log=True) needs low >= 1 and step == 1")

    @property
    def size(self) -> int:
        return (self.high - self.low) // self.step + 1

    def from_unit(self, u: float) -> int:
        u = _clip(u)
        if self.log:
            lo, hi = math.log(self.low), math.log(self.high + 1)
            return min(self.high, max(self.low, int(math.exp(lo + u * (hi - lo)))))
        return self.low + min(int(u * self.size), self.size - 1) * self.step

    def to_unit(self, value: Any) -> float:
        if self.log:
            lo, hi = math.log(self.low), math.log(self.high + 1)
            return _clip((math.log(value + 0.5) - lo) / (hi - lo))
        return _clip((round((value - self.low) / self.step) + 0.5) / self.size)

    def count(self, points: int | None = None) -> int:
        """Upper bound of ``len(self.levels(points))``, without building the levels."""
        return self.size if points is None or points >= self.size else max(points, 0)

    def levels(self, points: int | None = None) -> list[int]:
        count = self.count(points)
        _check_levels(count, "Int")
        if points is None or points >= self.size:
            return list(range(self.low, self.high + 1, self.step))
        return sorted({self.from_unit((i + 0.5) / points) for i in range(points)})

    def contains(self, value: Any) -> bool:
        return (
            isinstance(value, int)
            and self.low <= value <= self.high
            and (self.log or (value - self.low) % self.step == 0)
        )


@dataclass(frozen=True, slots=True)
class Float:
    """Real in ``[low, high]``; ``log=True`` samples log-uniformly; ``step`` quantises."""

    low: float
    high: float
    log: bool = False
    step: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high)) or self.low > self.high:
            raise SearchError("Float needs finite low <= high")
        if self.log and self.low <= 0:
            raise SearchError("Float(log=True) needs low > 0")
        if self.step is not None and not (math.isfinite(self.step) and self.step > 0):
            raise SearchError("Float.step must be positive")

    def from_unit(self, u: float) -> float:
        u = _clip(u)
        if self.log:
            lo, hi = math.log(self.low), math.log(self.high)
            value = math.exp(lo + u * (hi - lo))
        else:
            value = self.low + u * (self.high - self.low)
        if self.step is not None:
            value = self.low + round((value - self.low) / self.step) * self.step
        return min(max(value, self.low), self.high)

    def to_unit(self, value: Any) -> float:
        if self.high == self.low:
            return 0.5
        if self.log:
            lo, hi = math.log(self.low), math.log(self.high)
            return _clip((math.log(value) - lo) / (hi - lo))
        return _clip((value - self.low) / (self.high - self.low))

    def count(self, points: int | None = None) -> int:
        """``len(self.levels(points))``, without building the levels."""
        if self.step is not None and points is None:
            span = (self.high - self.low) / self.step
            return (1 << 62) if not math.isfinite(span) else min(int(span + 1e-9), 1 << 62) + 1
        return 5 if points is None else points

    def levels(self, points: int | None = None) -> list[float]:
        count = self.count(points)
        if count < 1:
            raise SearchError("points must be >= 1")
        _check_levels(count, "Float")
        if self.step is not None and points is None:
            return [min(self.low + i * self.step, self.high) for i in range(count)]
        n = count
        if n == 1:
            return [self.from_unit(0.5)]
        return [self.from_unit(i / (n - 1)) for i in range(n)]

    def contains(self, value: Any) -> bool:
        return (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and self.low <= value <= self.high
        )


@dataclass(frozen=True, slots=True)
class Categorical:
    """One of a finite list of values (any JSON-able objects, kept in order)."""

    choices: tuple[Any, ...]

    def __init__(self, choices: Sequence[Any]) -> None:
        if isinstance(choices, str) or not len(choices):
            raise SearchError("Categorical needs a nonempty sequence of choices")
        object.__setattr__(self, "choices", tuple(choices))

    @property
    def size(self) -> int:
        return len(self.choices)

    def from_unit(self, u: float) -> Any:
        return self.choices[min(int(_clip(u) * len(self.choices)), len(self.choices) - 1)]

    def index(self, value: Any) -> int:
        for i, choice in enumerate(self.choices):
            if choice == value and type(choice) is type(value):
                return i
        raise SearchError(f"{value!r} is not one of {list(self.choices)}")

    def to_unit(self, value: Any) -> float:
        return (self.index(value) + 0.5) / len(self.choices)

    def count(self, points: int | None = None) -> int:
        return len(self.choices)

    def levels(self, points: int | None = None) -> list[Any]:
        return list(self.choices)

    def contains(self, value: Any) -> bool:
        try:
            self.index(value)
        except SearchError:
            return False
        return True


Dim = Int | Float | Categorical


def _dim_from_spec(name: str, spec: Any) -> Dim:
    if isinstance(spec, Int | Float | Categorical):
        return spec
    if isinstance(spec, Mapping):
        body = dict(spec)
        kind = str(body.pop("type", "")).lower()
        low = body.pop("low", body.pop("min", None))
        high = body.pop("high", body.pop("max", None))
        if "min" in body or "max" in body:  # both spellings given
            raise SearchError(f"space[{name!r}] gives both low/high and min/max")
        try:
            if kind in ("int", "integer"):
                return Int(low, high, **body)
            if kind in ("float", "real", "uniform", "loguniform"):
                if kind == "loguniform":
                    body["log"] = True
                return Float(float(low), float(high), **body)
            if kind in ("categorical", "choice", "cat"):
                return Categorical(body["choices"])
        except (TypeError, KeyError) as exc:
            raise SearchError(f"invalid dimension {name!r}: {exc}") from None
        raise SearchError(f"space[{name!r}].type must be int, float or categorical")
    if isinstance(spec, Sequence) and not isinstance(spec, str):
        return Categorical(spec)
    raise SearchError(f"space[{name!r}] must be a dimension, a list of choices or a spec object")


# ----------------------------------------------------------------------- space

_OPS = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "!=": lambda a, b: a != b,
    "==": lambda a, b: a == b,
}


class Space:
    """Named dimensions plus conditions, pairs and derived parameters.

    ``dims`` maps a name to :class:`Int` / :class:`Float` / :class:`Categorical`, a plain list
    (categorical) or a JSON-like spec ``{"type": "int", "low": 5, "high": 50, "step": 5}``.
    ``conditions`` are callables ``params -> bool`` or expression strings evaluated on the
    sampled *and derived* parameters; ``pairs`` are ``(a, op, b)`` triples with ``op`` in
    ``< <= > >= != ==``; ``derived`` maps a name to an expression or callable computing it from
    the sampled parameters (so ``{"slow": "fast * 3"}`` ties two parameters together).
    Infeasible draws are rejected up to ``max_tries`` times (at most :data:`MAX_DRAW_TRIES`).
    A grid above :data:`MAX_GRID_POINTS` points is refused before it is enumerated, and an
    optional ``deadline`` (``time.monotonic()``) stops the draw and grid loops.
    """

    def __init__(
        self,
        dims: Mapping[str, Any],
        *,
        conditions: Sequence[Callable[[Mapping], bool] | str] = (),
        pairs: Sequence[tuple[str, str, str]] = (),
        derived: Mapping[str, Callable[[Mapping], Any] | str] | None = None,
        max_tries: int = 1000,
    ) -> None:
        if not dims:
            raise SearchError("a space needs at least one dimension")
        if max_tries < 1:
            raise SearchError("max_tries must be >= 1")
        self.deadline: float | None = None  # ``time.monotonic()`` limit for draw/grid loops
        self.dims: dict[str, Dim] = {str(k): _dim_from_spec(str(k), v) for k, v in dims.items()}
        self.names: tuple[str, ...] = tuple(self.dims)
        self.max_tries = min(max_tries, MAX_DRAW_TRIES)
        known = set(self.names) | set(derived or {})
        clash = set(self.names) & set(derived or {})
        if clash:
            raise SearchError(f"derived parameters shadow dimensions: {sorted(clash)}")
        self.derived: dict[str, Callable[[Mapping], Any]] = {}
        for key, rule in (derived or {}).items():
            if isinstance(rule, str):
                rule = compile_expression(rule, self.names)
            self.derived[str(key)] = rule
        self.conditions: list[Callable[[Mapping], Any]] = []
        for cond in conditions:
            self.conditions.append(
                compile_expression(cond, sorted(known)) if isinstance(cond, str) else cond
            )
        for a, op, b in pairs:
            if a not in known or b not in known or op not in _OPS:
                raise SearchError(f"invalid pair ({a!r}, {op!r}, {b!r})")
            fn = _OPS[op]
            self.conditions.append(lambda p, a=a, b=b, fn=fn: fn(p[a], p[b]))

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any] | Space) -> Space:
        """Build from a JSON-like mapping: bare ``{name: dim}`` or
        ``{"params": {...}, "conditions": [...], "pairs": [...], "derived": {...}}``."""
        if isinstance(spec, Space):
            return spec
        if not isinstance(spec, Mapping):
            raise SearchError("space must be a Space or a mapping")
        keys = {"params", "conditions", "pairs", "derived", "max_tries"}
        if "params" in spec and isinstance(spec["params"], Mapping) and set(spec) <= keys:
            return cls(
                spec["params"],
                conditions=spec.get("conditions", ()),
                pairs=[tuple(p) for p in spec.get("pairs", ())],
                derived=spec.get("derived"),
                max_tries=int(spec.get("max_tries", 1000)),
            )
        return cls(spec)

    def __len__(self) -> int:
        return len(self.names)

    @property
    def size(self) -> int | None:
        """Number of points of the unconditioned grid when every dimension is discrete."""
        total = 1
        for dim in self.dims.values():
            if isinstance(dim, Float) and dim.step is None:
                return None
            total *= dim.count()
        return total

    def complete(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """``params`` plus the derived parameters."""
        out = dict(params)
        for key, rule in self.derived.items():
            out[key] = rule(out)
        return out

    def feasible(self, params: Mapping[str, Any]) -> bool:
        """Whether the (completed) parameters satisfy every condition and pair."""
        try:
            return all(bool(cond(params)) for cond in self.conditions)
        except ZeroDivisionError:
            return False

    def from_unit(self, vec: Sequence[float]) -> dict[str, Any]:
        """The completed parameter dict at unit-cube point ``vec`` (feasibility not checked)."""
        return self.complete(
            {n: self.dims[n].from_unit(u) for n, u in zip(self.names, vec, strict=False)}
        )

    def to_unit(self, params: Mapping[str, Any]) -> list[float]:
        return [self.dims[n].to_unit(params[n]) for n in self.names]

    def point(self, vec: Sequence[float]) -> dict[str, Any] | None:
        """Like :meth:`from_unit` but ``None`` when the point is infeasible."""
        params = self.from_unit(vec)
        return params if self.feasible(params) else None

    def _check_deadline(self) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise SearchError("the search deadline passed while sampling the space")

    def draw(self, rng: random.Random) -> dict[str, Any]:
        """One feasible uniform draw (rejection sampling)."""
        for i in range(self.max_tries):
            if i % _CHECK_EVERY == _CHECK_EVERY - 1:
                self._check_deadline()
            params = self.point([rng.random() for _ in self.names])
            if params is not None:
                return params
        raise SearchError(f"no feasible point found in {self.max_tries} draws; check conditions")

    def grid(self, points: int | None = None) -> list[dict[str, Any]]:
        """Cartesian product (first dimension varies slowest), filtered by the conditions.

        ``points`` caps the levels of every dimension (continuous floats default to 5).  The size
        of the grid is computed first and refused above :data:`MAX_GRID_POINTS`."""
        import itertools

        if points is not None and points < 1:
            raise SearchError("points must be >= 1")
        total = 1
        for name in self.names:
            total *= self.dims[name].count(points)
            if total > MAX_GRID_POINTS:
                raise SearchError(
                    f"the grid has more than {MAX_GRID_POINTS} points; "
                    "use fewer dimensions, a coarser step or fewer points per dimension"
                )
        axes = [self.dims[n].levels(points) for n in self.names]
        out = []
        for i, combo in enumerate(itertools.product(*axes)):
            if i % _CHECK_EVERY == _CHECK_EVERY - 1:
                self._check_deadline()
            params = self.complete(dict(zip(self.names, combo, strict=True)))
            if self.feasible(params):
                out.append(params)
        if not out:
            raise SearchError("the conditions reject every grid point")
        return out

    def validate(self, params: Mapping[str, Any]) -> None:
        for name, dim in self.dims.items():
            if name not in params or not dim.contains(params[name]):
                raise SearchError(f"parameter {name!r} is missing or outside its dimension")


def check_untrusted_spec(spec: Mapping[str, Any]) -> None:
    """Refuse a JSON space spec that is too large to be safe to run for an untrusted caller:
    more than :data:`MAX_CONDITIONS` conditions, pairs or derived parameters, an expression
    longer than :data:`MAX_EXPRESSION_CHARS`, or ``max_tries`` above :data:`MAX_DRAW_TRIES`.
    Specs without a ``params`` key carry only dimensions and pass."""
    if not isinstance(spec.get("params"), Mapping):
        return
    for key in ("conditions", "pairs"):
        items = spec.get(key) or ()
        if not isinstance(items, Sequence) or isinstance(items, str):
            raise SearchError(f"space.{key} must be a list")
        if len(items) > MAX_CONDITIONS:
            raise SearchError(f"space.{key} is limited to {MAX_CONDITIONS} entries")
    derived = spec.get("derived") or {}
    if not isinstance(derived, Mapping):
        raise SearchError("space.derived must be an object")
    if len(derived) > MAX_CONDITIONS:
        raise SearchError(f"space.derived is limited to {MAX_CONDITIONS} entries")
    for text in (*(spec.get("conditions") or ()), *derived.values()):
        if not isinstance(text, str) or len(text) > MAX_EXPRESSION_CHARS:
            raise SearchError(
                f"space expressions must be strings of at most {MAX_EXPRESSION_CHARS} characters"
            )
    tries = spec.get("max_tries", 1000)
    if isinstance(tries, bool) or not isinstance(tries, int) or not 1 <= tries <= MAX_DRAW_TRIES:
        raise SearchError(f"space.max_tries must be an integer from 1 to {MAX_DRAW_TRIES}")


# ----------------------------------------------------------------------- samplers


class Suggestion(NamedTuple):
    """A point to evaluate and the fraction of the data/budget to evaluate it on."""

    params: dict[str, Any]
    budget: float = 1.0


@dataclass(frozen=True, slots=True)
class SearchTrial:
    """One evaluation: parameters, budget, maximised ``score`` (``None`` = unusable), metrics."""

    index: int
    params: dict[str, Any]
    budget: float
    score: float | None
    metrics: dict[str, Any] = field(default_factory=dict)
    cached: bool = False
    error: str | None = None


def _rank(value: float | None) -> float:
    return -math.inf if value is None or not math.isfinite(value) else value


def _timed(method: Callable[..., Any], component: str, operation: str) -> Callable[..., Any]:
    probe = diag.probe(component, operation)

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with probe:
            return method(*args, **kwargs)

    return wrapper


class Sampler:
    """Base class: ``setup`` once, then alternate ``ask`` (propose) and ``tell`` (results).

    ``adaptive`` samplers need results between rounds; non-adaptive ones (grid, random, lhs)
    emit a fixed sequence the driver may chunk arbitrarily.  ``multi_fidelity`` samplers
    propose budgets below 1.0.
    """

    name = "sampler"
    adaptive = True
    multi_fidelity = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Time ``ask`` and ``tell`` of every sampler (the sampler's own cost per round, not
        the trials it proposes); the report names the sampler's module and class."""
        super().__init_subclass__(**kwargs)
        for method in ("ask", "tell"):
            own = cls.__dict__.get(method)
            if own is not None:
                setattr(cls, method, _timed(own, cls.__module__, f"{cls.__qualname__}.{method}"))

    def __init__(self, *, batch_size: int = 1) -> None:
        if batch_size < 1:
            raise SearchError("batch_size must be >= 1")
        self.batch_size = batch_size
        self.space: Space | None = None
        self.n_trials = 0
        self.rng = random.Random(0)

    def setup(self, space: Space, n_trials: int, seed: int) -> None:
        self.space = space
        self.n_trials = n_trials
        self.rng = random.Random(f"{self.name}/{seed}")
        self._reset()

    def _reset(self) -> None:  # pragma: no cover - overridden
        pass

    def ask(self, limit: int) -> list[Suggestion]:
        raise NotImplementedError

    def tell(self, trials: Sequence[SearchTrial]) -> None:
        pass

    def _random(self, count: int) -> list[Suggestion]:
        assert self.space is not None
        return [Suggestion(self.space.draw(self.rng)) for _ in range(count)]


class RandomSampler(Sampler):
    """Independent uniform draws (Bergstra & Bengio, 2012)."""

    name = "random"
    adaptive = False

    def ask(self, limit: int) -> list[Suggestion]:
        return self._random(limit)


class GridSampler(Sampler):
    """The Cartesian grid in order (or seeded shuffle with ``shuffle=True``); ``points`` caps
    levels per dimension.  Stops when the grid is exhausted, even before ``n_trials``."""

    name = "grid"
    adaptive = False

    def __init__(self, *, points: int | None = None, shuffle: bool = False) -> None:
        super().__init__()
        self.points, self.shuffle = points, shuffle

    def _reset(self) -> None:
        assert self.space is not None
        self._grid = self.space.grid(self.points)
        if self.shuffle:
            self.rng.shuffle(self._grid)
        self._next = 0

    def ask(self, limit: int) -> list[Suggestion]:
        chunk = self._grid[self._next : self._next + limit]
        self._next += len(chunk)
        return [Suggestion(p) for p in chunk]


class LatinHypercubeSampler(Sampler):
    """Latin hypercube of ``n_trials`` points: each dimension's ``n`` equal strata hold exactly
    one point.  Points violating the conditions are replaced by feasible random draws
    (the stratification then holds only for the surviving points)."""

    name = "lhs"
    adaptive = False

    def _reset(self) -> None:
        assert self.space is not None
        n, d = self.n_trials, len(self.space)
        columns = []
        for _ in range(d):
            perm = list(range(n))
            self.rng.shuffle(perm)
            columns.append([(perm[i] + self.rng.random()) / n for i in range(n)])
        self._points: list[dict[str, Any]] = []
        for i in range(n):
            point = self.space.point([columns[j][i] for j in range(d)])
            self._points.append(point if point is not None else self.space.draw(self.rng))
        self._next = 0

    def ask(self, limit: int) -> list[Suggestion]:
        chunk = self._points[self._next : self._next + limit]
        self._next += len(chunk)
        return [Suggestion(p) for p in chunk]


# ------------------------------------------------------------------ multi-fidelity


def _plan(n0: int, eta: int, k: int) -> list[int]:
    return [max(1, n0 // eta**i) for i in range(k)]


class _Bracket:
    """Successive halving of ``counts[0]`` configs over rungs of ``budgets``."""

    def __init__(self, counts: list[int], budgets: list[float]) -> None:
        self.counts, self.budgets = counts, budgets
        self.rung = 0
        self.configs: list[dict[str, Any]] | None = None
        self.scores: list[float] = []

    @property
    def done(self) -> bool:
        return self.rung >= len(self.counts)


class HalvingSampler(Sampler):
    """Successive halving (Jamieson & Talwalkar, 2016) with ``n_trials`` as the *total number
    of evaluations*: the first rung draws as many random configs as fit, rung ``i`` runs at
    budget ``eta^-(rungs-1-i)`` (the last at 1.0) and keeps the best ``1/eta``.  Budgets are
    fractions of the data (a prefix) for lab/fast evaluators."""

    name = "halving"
    multi_fidelity = True

    def __init__(self, *, eta: int = 3, min_budget: float = 1 / 9) -> None:
        super().__init__()
        if eta < 2 or not 0 < min_budget <= 1:
            raise SearchError("halving needs eta >= 2 and 0 < min_budget <= 1")
        self.eta, self.min_budget = eta, min_budget

    def _brackets(self) -> list[_Bracket]:
        k = 1 + int(math.log(1 / self.min_budget) / math.log(self.eta) + 1e-9)
        k = max(1, min(k, self.n_trials))
        n0 = 1
        while sum(_plan(n0 + 1, self.eta, k)) <= self.n_trials:
            n0 += 1
        return [_Bracket(_plan(n0, self.eta, k), [self.eta ** -(k - 1 - i) for i in range(k)])]

    def _reset(self) -> None:
        self._queue = self._brackets()
        self._pending: list[Suggestion] = []

    def ask(self, limit: int) -> list[Suggestion]:
        while self._queue and self._queue[0].done:
            self._queue.pop(0)
        if not self._queue or self._pending:
            return []
        bracket = self._queue[0]
        if bracket.configs is None:
            bracket.configs = self._random_params(bracket.counts[0])
        out = [Suggestion(p, bracket.budgets[bracket.rung]) for p in bracket.configs]
        self._pending = out
        return out[:limit]

    def _random_params(self, n: int) -> list[dict[str, Any]]:
        return [s.params for s in self._random(n)]

    def tell(self, trials: Sequence[SearchTrial]) -> None:
        if not self._queue or not trials:
            return
        bracket = self._queue[0]
        assert bracket.configs is not None
        bracket.scores.extend(_rank(t.score) for t in trials)
        self._pending = []
        if len(bracket.scores) < len(bracket.configs):
            return  # a partial rung (timeout); nothing further is asked
        order = sorted(range(len(bracket.configs)), key=lambda i: (-bracket.scores[i], i))
        bracket.rung += 1
        if not bracket.done:
            keep = bracket.counts[bracket.rung]
            bracket.configs = [bracket.configs[i] for i in order[:keep]]
        bracket.scores = []


class HyperbandSampler(HalvingSampler):
    """Hyperband (Li et al., 2017, Algorithm 1) with ``R = 1.0``: brackets from the most
    aggressive (many configs, tiny budget) to plain random search at full budget, scaled so the
    total number of evaluations fits ``n_trials``."""

    name = "hyperband"

    def _brackets(self) -> list[_Bracket]:
        s_max = int(math.log(1 / self.min_budget) / math.log(self.eta) + 1e-9)
        eta = self.eta

        def build(scale: float) -> list[_Bracket]:
            out = []
            for s in range(s_max, -1, -1):
                n = math.ceil((s_max + 1) / (s + 1) * eta**s) * scale
                counts = [max(1, int(n / eta**i)) for i in range(s + 1)]
                out.append(_Bracket(counts, [eta ** -(s - i) for i in range(s + 1)]))
            return out

        lo, hi = 1e-3, 1e3
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            if sum(sum(b.counts) for b in build(mid)) <= self.n_trials:
                lo = mid
            else:
                hi = mid
        return build(lo)


# ------------------------------------------------------------------ TPE


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


class _Mixture:
    """Truncated-Gaussian Parzen mixture on [0, 1] with a wide prior component."""

    def __init__(self, points: Sequence[float], prior_weight: float) -> None:
        mus = sorted([*points, 0.5])
        floor = 1.0 / min(100.0, 1.0 + len(points))
        sigmas = []
        for i, mu in enumerate(mus):
            left = mu - (mus[i - 1] if i else 0.0)
            right = (mus[i + 1] if i + 1 < len(mus) else 1.0) - mu
            sigmas.append(min(1.0, max(floor, left, right)))
        prior = mus.index(0.5)
        sigmas[prior] = 1.0
        self.mus, self.sigmas = mus, sigmas
        weights = [1.0] * len(mus)
        weights[prior] = prior_weight
        total = sum(weights)
        self.weights = [w / total for w in weights]
        self.norm = [
            max(_phi((1 - m) / s) - _phi(-m / s), 1e-12) for m, s in zip(mus, sigmas, strict=False)
        ]

    def logpdf(self, x: float) -> float:
        total = 0.0
        for w, m, s, z in zip(self.weights, self.mus, self.sigmas, self.norm, strict=False):
            d = (x - m) / s
            total += w / z * math.exp(-0.5 * d * d) / (s * math.sqrt(2 * math.pi))
        return math.log(max(total, 1e-300))

    def sample(self, rng: random.Random) -> float:
        r, acc, k = rng.random(), 0.0, len(self.weights) - 1
        for i, w in enumerate(self.weights):
            acc += w
            if r < acc:
                k = i
                break
        for _ in range(50):
            x = rng.gauss(self.mus[k], self.sigmas[k])
            if 0.0 <= x < 1.0:
                return x
        return _clip(rng.gauss(self.mus[k], self.sigmas[k]))


class _Counts:
    """Smoothed categorical distribution."""

    def __init__(self, indices: Sequence[int], k: int, prior_weight: float) -> None:
        counts = [prior_weight / k] * k
        for i in indices:
            counts[i] += 1.0
        total = sum(counts)
        self.p = [c / total for c in counts]

    def logpdf(self, i: int) -> float:
        return math.log(self.p[i])

    def sample(self, rng: random.Random) -> int:
        r, acc = rng.random(), 0.0
        for i, p in enumerate(self.p):
            acc += p
            if r < acc:
                return i
        return len(self.p) - 1


class TPESampler(Sampler):
    """Tree-structured Parzen estimator (Bergstra et al., 2011), independent per dimension.

    After ``n_startup`` random points, observations are split at the ``gamma`` quantile into
    good ``l(x)`` and bad ``g(x)`` Parzen mixtures; each round samples ``n_candidates`` points
    from ``l`` and proposes those maximising ``l(x)/g(x)`` (feasible ones only).
    Unusable trials count as bad."""

    name = "tpe"

    def __init__(
        self,
        *,
        n_startup: int = 10,
        gamma: float = 0.25,
        n_candidates: int = 24,
        prior_weight: float = 1.0,
        batch_size: int = 1,
    ) -> None:
        super().__init__(batch_size=batch_size)
        if n_startup < 2 or not 0 < gamma < 1 or n_candidates < 1:
            raise SearchError("tpe needs n_startup >= 2, 0 < gamma < 1, n_candidates >= 1")
        self.n_startup, self.gamma = n_startup, gamma
        self.n_candidates, self.prior_weight = n_candidates, prior_weight

    def _reset(self) -> None:
        self._obs: list[tuple[list[float], float]] = []

    def tell(self, trials: Sequence[SearchTrial]) -> None:
        assert self.space is not None
        self._obs.extend((self.space.to_unit(t.params), _rank(t.score)) for t in trials)

    def ask(self, limit: int) -> list[Suggestion]:
        assert self.space is not None
        if len(self._obs) < self.n_startup:
            return self._random(min(limit, self.n_startup - len(self._obs)))
        n = min(limit, self.batch_size)
        ordered = sorted(range(len(self._obs)), key=lambda i: (-self._obs[i][1], i))
        n_good = min(max(1, math.ceil(self.gamma * len(ordered))), 25, len(ordered) - 1)
        good = [self._obs[i][0] for i in ordered[:n_good]]
        bad = [self._obs[i][0] for i in ordered[n_good:]]
        models = []
        for j, name in enumerate(self.space.names):
            dim = self.space.dims[name]
            if isinstance(dim, Categorical):
                k = dim.size
                idx = lambda vec, j=j, k=k: min(int(vec[j] * k), k - 1)  # noqa: E731
                models.append(
                    (
                        _Counts([idx(v) for v in good], k, self.prior_weight),
                        _Counts([idx(v) for v in bad], k, self.prior_weight),
                        k,
                    )
                )
            else:
                models.append(
                    (
                        _Mixture([v[j] for v in good], self.prior_weight),
                        _Mixture([v[j] for v in bad], self.prior_weight),
                        0,
                    )
                )
        scored: list[tuple[float, dict[str, Any]]] = []
        for _ in range(self.n_candidates * n):
            vec, total = [], 0.0
            for lo, hi, k in models:
                if k:
                    i = lo.sample(self.rng)
                    total += lo.logpdf(i) - hi.logpdf(i)
                    vec.append((i + 0.5) / k)
                else:
                    x = lo.sample(self.rng)
                    total += lo.logpdf(x) - hi.logpdf(x)
                    vec.append(x)
            params = self.space.point(vec)
            if params is not None:
                scored.append((total, params))
        scored.sort(key=lambda item: -item[0])
        out: list[Suggestion] = []
        seen: list[dict[str, Any]] = []
        for _, params in scored:
            if params not in seen:
                seen.append(params)
                out.append(Suggestion(params))
            if len(out) == n:
                break
        while len(out) < n:
            out.append(Suggestion(self.space.draw(self.rng)))
        return out


# ------------------------------------------------------------------ Gaussian process

_np: Any = None  # NumPy, loaded on first use by the GP sampler (optional: speeds it up)
_np_checked = False


def _load_numpy() -> Any:
    global _np, _np_checked
    if not _np_checked:
        _np_checked = True
        try:
            import numpy
        except ImportError:  # pragma: no cover - exercised through backend="python"
            numpy = None  # type: ignore[assignment]
        _np = numpy
    return _np


_SQRT5 = math.sqrt(5.0)


def _matern(r: float, ls: float) -> float:
    a = _SQRT5 * r / ls
    return (1.0 + a + a * a / 3.0) * math.exp(-a)


def _cholesky(a: list[list[float]]) -> list[list[float]] | None:
    n = len(a)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if s <= 1e-14:
                    return None
                lower[i][i] = math.sqrt(s)
            else:
                lower[i][j] = s / lower[j][j]
    return lower


def _forward(lower: list[list[float]], b: Sequence[float]) -> list[float]:
    out: list[float] = []
    for i, row in enumerate(lower):
        out.append((b[i] - sum(row[k] * out[k] for k in range(i))) / row[i])
    return out


def _backward(lower: list[list[float]], b: Sequence[float]) -> list[float]:
    n = len(lower)
    out = [0.0] * n
    for i in range(n - 1, -1, -1):
        out[i] = (b[i] - sum(lower[k][i] * out[k] for k in range(i + 1, n))) / lower[i][i]
    return out


class _GP:
    """Exact GP, Matern-5/2 isotropic kernel, standardised targets, fixed hyper-parameters."""

    def __init__(self, x: list[list[float]], y: list[float], ls: float, noise: float, numpy: bool):
        self.ls, self.noise, self.numpy = ls, noise, numpy and _load_numpy() is not None
        self.x, self.y = x, y
        self.ok = self._fit()

    def _fit(self) -> bool:
        n = len(self.x)
        if self.numpy:
            xs = _np.asarray(self.x)
            d = _np.sqrt(((xs[:, None, :] - xs[None, :, :]) ** 2).sum(-1))
            a = _SQRT5 * d / self.ls
            k = (1 + a + a * a / 3) * _np.exp(-a) + self.noise * _np.eye(n)
            try:
                self.chol = _np.linalg.cholesky(k)
            except _np.linalg.LinAlgError:
                return False
            self.alpha = _np.linalg.solve(self.chol.T, _np.linalg.solve(self.chol, self.y))
            self.logdet = float(_np.log(_np.diag(self.chol)).sum())
            self.fit = -0.5 * float(_np.dot(self.y, self.alpha)) - self.logdet
            return True
        k = [
            [_matern(math.dist(self.x[i], self.x[j]), self.ls) + (self.noise if i == j else 0.0)
             for j in range(n)]
            for i in range(n)
        ]  # fmt: skip
        lower = _cholesky(k)
        if lower is None:
            return False
        self.chol = lower
        self.alpha = _backward(lower, _forward(lower, self.y))
        self.fit = -0.5 * sum(a * b for a, b in zip(self.y, self.alpha, strict=False)) - sum(
            math.log(lower[i][i]) for i in range(n)
        )
        return True

    def predict(self, xs: list[list[float]]) -> tuple[list[float], list[float]]:
        if self.numpy:
            x = _np.asarray(self.x)
            q = _np.asarray(xs)
            d = _np.sqrt(((q[:, None, :] - x[None, :, :]) ** 2).sum(-1))
            a = _SQRT5 * d / self.ls
            ks = (1 + a + a * a / 3) * _np.exp(-a)
            mu = ks @ self.alpha
            v = _np.linalg.solve(self.chol, ks.T)
            var = _np.maximum(1.0 - (v * v).sum(0), 1e-12)
            return mu.tolist(), _np.sqrt(var).tolist()
        mus, sds = [], []
        for q in xs:
            ks = [_matern(math.dist(q, p), self.ls) for p in self.x]
            mus.append(sum(a * b for a, b in zip(ks, self.alpha, strict=False)))
            v = _forward(self.chol, ks)
            sds.append(math.sqrt(max(1.0 - sum(t * t for t in v), 1e-12)))
        return mus, sds


class GPSampler(Sampler):
    """Gaussian-process Bayesian optimisation with expected improvement.

    ``n_startup`` random points first; then each round standardises the (usable) scores, picks
    the length-scale/noise with the highest marginal likelihood from a small grid, scores
    ``n_candidates`` random and local candidates by expected improvement and proposes the best.
    Batches use the kriging-believer liar (the pending point is added with its predicted mean).
    Categorical dimensions are one-hot encoded.  ``backend`` is ``"auto"`` (NumPy if
    installed), ``"numpy"`` or ``"python"``; the two backends agree to rounding, so results are
    reproducible per backend.  History is capped at ``max_points`` best+latest observations."""

    name = "gp"

    def __init__(
        self,
        *,
        n_startup: int = 8,
        n_candidates: int = 512,
        xi: float = 0.01,
        batch_size: int = 1,
        backend: str = "auto",
        max_points: int | None = None,
    ) -> None:
        super().__init__(batch_size=batch_size)
        if backend not in ("auto", "numpy", "python"):
            raise SearchError("backend must be auto, numpy or python")
        if backend == "numpy" and _load_numpy() is None:
            from vietquant.distribution import extra_install_command

            raise SearchError(f"backend='numpy' needs NumPy: {extra_install_command('fast')}")
        if n_startup < 2 or n_candidates < 1:
            raise SearchError("gp needs n_startup >= 2 and n_candidates >= 1")
        self.n_startup, self.n_candidates, self.xi = n_startup, n_candidates, xi
        self.numpy = backend == "numpy" or (backend == "auto" and _load_numpy() is not None)
        self.max_points = max_points or (300 if self.numpy else 60)

    def _reset(self) -> None:
        self._obs: list[tuple[list[float], float]] = []

    def tell(self, trials: Sequence[SearchTrial]) -> None:
        assert self.space is not None
        for t in trials:
            if t.score is not None and math.isfinite(t.score):
                self._obs.append((self.space.to_unit(t.params), float(t.score)))

    def _features(self, vec: Sequence[float]) -> list[float]:
        assert self.space is not None
        out: list[float] = []
        for name, u in zip(self.space.names, vec, strict=False):
            dim = self.space.dims[name]
            if isinstance(dim, Categorical):
                hot = [0.0] * dim.size
                hot[min(int(u * dim.size), dim.size - 1)] = 1.0
                out.extend(hot)
            else:
                out.append(u)
        return out

    def ask(self, limit: int) -> list[Suggestion]:
        assert self.space is not None
        if len(self._obs) < self.n_startup:
            return self._random(min(limit, self.n_startup - len(self._obs)))
        obs = self._obs
        if len(obs) > self.max_points:
            keep = self.max_points // 2
            best = sorted(range(len(obs)), key=lambda i: (-obs[i][1], i))[:keep]
            recent = range(len(obs) - (self.max_points - keep), len(obs))
            obs = [obs[i] for i in sorted({*best, *recent})]
        ys = [o[1] for o in obs]
        mean = sum(ys) / len(ys)
        sd = math.sqrt(sum((y - mean) ** 2 for y in ys) / len(ys)) or 1.0
        z = [(y - mean) / sd for y in ys]
        x = [self._features(o[0]) for o in obs]
        best_gp = None
        noises = (1e-6, 1e-3, 1e-1) if self.numpy else (1e-4, 1e-2)
        for ls in (0.1, 0.2, 0.4, 0.8, 1.6):
            for noise in noises:
                gp = _GP(x, z, ls, noise, self.numpy)
                if gp.ok and (best_gp is None or gp.fit > best_gp.fit):
                    best_gp = gp
        if best_gp is None:
            return self._random(min(limit, self.batch_size))
        out: list[Suggestion] = []
        n = min(limit, self.batch_size)
        top = sorted(range(len(obs)), key=lambda i: (-obs[i][1], i))[:3]
        gp, xs_fit, z_fit = best_gp, list(x), list(z)
        for _ in range(n):
            vecs = [[self.rng.random() for _ in self.space.names] for _ in range(self.n_candidates)]
            for i in top:
                for _ in range(64):
                    vecs.append([_clip(self.rng.gauss(u, 0.05)) for u in obs[i][0]])
            cands = [(v, p) for v in vecs if (p := self.space.point(v)) is not None]
            if not cands:
                out.append(Suggestion(self.space.draw(self.rng)))
                continue
            mu, sig = gp.predict([self._features(v) for v, _ in cands])
            incumbent = max(z_fit)
            best_i, best_ei = 0, -1.0
            for i, (m, s) in enumerate(zip(mu, sig, strict=False)):
                gain = m - incumbent - self.xi
                u = gain / s
                ei = gain * _phi(u) + s * math.exp(-0.5 * u * u) / math.sqrt(2 * math.pi)
                if ei > best_ei + 1e-15:
                    best_i, best_ei = i, ei
            vec, params = cands[best_i]
            out.append(Suggestion(params))
            if len(out) < n:  # kriging believer: pretend the point returned its predicted mean
                xs_fit.append(self._features(vec))
                z_fit.append(mu[best_i])
                lie = _GP(xs_fit, z_fit, best_gp.ls, best_gp.noise, self.numpy)
                if lie.ok:
                    gp = lie
        return out


# ------------------------------------------------------------------ evolutionary


class GeneticSampler(Sampler):
    """Generational genetic algorithm in the unit cube: random first generation of
    ``population`` points, then tournament selection, uniform crossover (probability
    ``crossover``), Gaussian mutation (per-gene probability ``mutation``, width ``sigma``) and
    ``elite`` survivors carried over.  Each generation is one batch."""

    name = "genetic"

    def __init__(
        self,
        *,
        population: int = 16,
        crossover: float = 0.8,
        mutation: float = 0.15,
        sigma: float = 0.15,
        tournament: int = 3,
        elite: int = 2,
    ) -> None:
        super().__init__(batch_size=population)
        if population < 4 or not 0 <= elite < population or tournament < 2:
            raise SearchError(
                "genetic needs population >= 4, 0 <= elite < population, tournament >= 2"
            )
        self.population, self.crossover, self.mutation = population, crossover, mutation
        self.sigma, self.tournament, self.elite = sigma, tournament, elite

    def _reset(self) -> None:
        self._pop: list[tuple[list[float], float]] | None = None
        self._children: list[list[float]] = []

    def tell(self, trials: Sequence[SearchTrial]) -> None:
        assert self.space is not None
        scored = [(self.space.to_unit(t.params), _rank(t.score)) for t in trials]
        if self._pop is None:
            self._pop = scored
            return
        elite = sorted(self._pop, key=lambda p: -p[1])[: self.elite]
        merged = sorted(elite + scored, key=lambda p: -p[1])
        self._pop = merged[: self.population]

    def _pick(self) -> list[float]:
        assert self._pop is not None
        group = [self._pop[self.rng.randrange(len(self._pop))] for _ in range(self.tournament)]
        return max(group, key=lambda p: p[1])[0]

    def ask(self, limit: int) -> list[Suggestion]:
        assert self.space is not None
        n = min(limit, self.population)
        if self._pop is None:
            return self._random(n)
        out: list[Suggestion] = []
        for _ in range(n * 50):
            a, b = self._pick(), self._pick()
            if self.rng.random() < self.crossover:
                child = [x if self.rng.random() < 0.5 else y for x, y in zip(a, b, strict=False)]
            else:
                child = list(a)
            child = [
                _clip(self.rng.gauss(u, self.sigma)) if self.rng.random() < self.mutation else u
                for u in child
            ]
            params = self.space.point(child)
            if params is not None:
                out.append(Suggestion(params))
            if len(out) == n:
                break
        while len(out) < n:
            out.append(Suggestion(self.space.draw(self.rng)))
        return out


class CMAESSampler(Sampler):
    """Separable (diagonal-covariance) CMA-ES in the unit cube (Ros & Hansen, 2008).

    Mean ``m``, step size ``sigma`` and per-coordinate variances adapt from the best
    ``population/2`` of each generation; samples are clipped into the cube and infeasible ones
    redrawn.  The first mean is the centre of the cube (``x0`` may give a unit-cube start).
    One generation = one batch.  "CMA-ES-lite": no full covariance."""

    name = "cmaes"

    def __init__(
        self,
        *,
        population: int | None = None,
        sigma0: float = 0.3,
        x0: Sequence[float] | None = None,
    ) -> None:
        super().__init__(batch_size=population or 1)
        self.population, self.sigma0, self.x0 = population, sigma0, x0

    def _reset(self) -> None:
        assert self.space is not None
        d = len(self.space)
        self.lam = self.population or 4 + int(3 * math.log(d))
        self.batch_size = self.lam
        mu = self.lam // 2
        raw = [math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)]
        total = sum(raw)
        self.w = [r / total for r in raw]
        self.mueff = 1.0 / sum(w * w for w in self.w)
        self.mean = list(self.x0) if self.x0 is not None else [0.5] * d
        self.sigma = self.sigma0
        self.c_diag = [1.0] * d
        self.ps, self.pc = [0.0] * d, [0.0] * d
        self.gen = 0
        self.cs = (self.mueff + 2) / (d + self.mueff + 5)
        self.ds = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (d + 1)) - 1) + self.cs
        self.cc = (4 + self.mueff / d) / (d + 4 + 2 * self.mueff / d)
        shrink = (d + 2) / 3
        self.c1 = min(1.0, 2 / ((d + 1.3) ** 2 + self.mueff) * shrink)
        self.cmu = min(
            1 - self.c1,
            2 * (self.mueff - 2 + 1 / self.mueff) / ((d + 2) ** 2 + self.mueff) * shrink,
        )
        self.chi = math.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
        self._asked: list[list[float]] = []

    def ask(self, limit: int) -> list[Suggestion]:
        assert self.space is not None
        out: list[Suggestion] = []
        self._asked = []
        d = len(self.mean)
        for _ in range(min(limit, self.lam)):
            for _try in range(200):
                y = [self.rng.gauss(0.0, 1.0) * math.sqrt(c) for c in self.c_diag]
                vec = [_clip(m + self.sigma * yi) for m, yi in zip(self.mean, y, strict=False)]
                params = self.space.point(vec)
                if params is not None:
                    break
            else:
                params = self.space.draw(self.rng)
                vec = self.space.to_unit(params)
            self._asked.append(vec)
            out.append(Suggestion(params))
        del d
        return out

    def tell(self, trials: Sequence[SearchTrial]) -> None:
        if len(trials) < self.lam or len(self._asked) != len(trials):
            return
        d = len(self.mean)
        order = sorted(range(len(trials)), key=lambda i: (-_rank(trials[i].score), i))
        best = [self._asked[i] for i in order[: len(self.w)]]
        old = self.mean
        self.mean = [sum(w * v[j] for w, v in zip(self.w, best, strict=False)) for j in range(d)]
        step = [(self.mean[j] - old[j]) / self.sigma for j in range(d)]
        root = [math.sqrt(c) for c in self.c_diag]
        coef = math.sqrt(self.cs * (2 - self.cs) * self.mueff)
        self.ps = [(1 - self.cs) * self.ps[j] + coef * step[j] / root[j] for j in range(d)]
        norm = math.sqrt(sum(p * p for p in self.ps))
        gen_decay = 1 - (1 - self.cs) ** (2 * (self.gen + 1))
        hsig = norm / math.sqrt(gen_decay) / self.chi < 1.4 + 2 / (d + 1)
        cc_coef = math.sqrt(self.cc * (2 - self.cc) * self.mueff)
        self.pc = [
            (1 - self.cc) * self.pc[j] + (cc_coef * step[j] if hsig else 0.0) for j in range(d)
        ]
        for j in range(d):
            rank_mu = sum(
                w * ((v[j] - old[j]) / self.sigma) ** 2 for w, v in zip(self.w, best, strict=False)
            )
            self.c_diag[j] = max(
                1e-8,
                (1 - self.c1 - self.cmu) * self.c_diag[j]
                + self.c1 * self.pc[j] ** 2
                + self.cmu * rank_mu,
            )
        self.sigma = min(1.0, self.sigma * math.exp(self.cs / self.ds * (norm / self.chi - 1)))
        self.gen += 1


SAMPLERS: dict[str, type[Sampler]] = {
    "grid": GridSampler,
    "random": RandomSampler,
    "lhs": LatinHypercubeSampler,
    "halving": HalvingSampler,
    "hyperband": HyperbandSampler,
    "tpe": TPESampler,
    "gp": GPSampler,
    "bayes": GPSampler,
    "genetic": GeneticSampler,
    "cmaes": CMAESSampler,
}


def _is_sampler(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, Sampler) and value is not Sampler


samplers: Registry[type[Sampler]] = Registry(
    "sampler",
    "vietquant.samplers",
    _is_sampler,
    "a vietquant.research.search.Sampler subclass with a class attribute name, keyword-only "
    "options in __init__, and ask(limit) -> list of Suggestion (tell(trials) and _reset() when "
    "it learns from scores)",
    lambda: SAMPLERS,
    usage='optimize(..., sampler=N) or sampler={"name": N, **options}; '
    "vietquant optimize --sampler N",
)


def make_sampler(spec: str | Sampler | Mapping[str, Any], **options: Any) -> Sampler:
    """A sampler from its name (a built-in of :data:`SAMPLERS` or one plugged into the
    ``samplers`` slot), ``{"name": "tpe", **options}`` or an instance (returned as is;
    ``options`` must then be empty)."""
    if isinstance(spec, Sampler):
        if options:
            raise SearchError("options are only valid with a sampler name")
        return spec
    if isinstance(spec, Mapping):
        options = {**{k: v for k, v in spec.items() if k != "name"}, **options}
        spec = spec.get("name", "")
    name = spec.lower() if isinstance(spec, str) else None
    cls = None
    if name is not None:
        try:
            cls = samplers.get(name)
        except PluginError as exc:
            if samplers.is_disabled(name) or name in samplers.known():
                raise SearchError(str(exc)) from None
    if cls is None:
        raise SearchError(f"unknown sampler {spec!r}; choose from {samplers.names()}")
    try:
        return cls(**options)
    except TypeError as exc:
        raise SearchError(f"invalid options for sampler {spec!r}: {exc}") from None


# ----------------------------------------------------------------------- objectives

#: metrics where smaller is better; a bare metric name of these is negated automatically
MINIMISE = frozenset(
    {"volatility", "max_drawdown_duration", "avg_holding_ns", "fees", "turnover", "var_95"}
)
#: metric names that need the trade-level statistics of ``lab.summarize``
TRADING_KEYS = frozenset(
    {
        "trades", "total_pnl", "win_rate", "avg_win", "avg_loss", "profit_factor", "expectancy",
        "avg_holding_ns", "fees", "turnover",
    }
)  # fmt: skip


def _metric(metrics: Mapping[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    if value is None or isinstance(value, bool) or not math.isfinite(float(value)):
        return None
    return float(value)


@dataclass(frozen=True, slots=True)
class Objective:
    """``score(metrics) -> float | None`` (higher is better; ``None`` = unusable result).

    ``needs`` lists the metric names read (``None``: unknown, so evaluators compute them all);
    ``min_trades`` marks results with fewer trades unusable."""

    name: str
    fn: Callable[[Mapping[str, Any]], float | None]
    needs: tuple[str, ...] | None = None
    min_trades: int | None = None

    def __call__(self, metrics: Mapping[str, Any]) -> float | None:
        if self.min_trades is not None:
            trades = _metric(metrics, "trades")
            if trades is None or trades < self.min_trades:
                return None
        value = self.fn(metrics)
        if value is None or isinstance(value, bool) or not math.isfinite(float(value)):
            return None
        return float(value)

    @property
    def needs_trading(self) -> bool:
        if self.min_trades is not None or self.needs is None:
            return True
        return bool(TRADING_KEYS & set(self.needs))


def _loss_sharpe(m: Mapping[str, Any]) -> float | None:
    return _metric(m, "sharpe")


def _simple(key: str) -> Callable[[Mapping[str, Any]], float | None]:
    return lambda m: _metric(m, key)


def _max_drawdown(m: Mapping[str, Any]) -> float | None:
    dd = _metric(m, "max_drawdown")
    return None if dd is None else -abs(dd)


def _dd_relative(m: Mapping[str, Any]) -> float | None:
    ret, dd = _metric(m, "total_return"), _metric(m, "max_drawdown")
    return None if ret is None or dd is None else ret / max(abs(dd), 1e-4)


def _profit_drawdown(multiplier: float) -> Callable[[Mapping[str, Any]], float | None]:
    def score(m: Mapping[str, Any]) -> float | None:
        ret, dd = _metric(m, "total_return"), _metric(m, "max_drawdown")
        return None if ret is None or dd is None else ret - multiplier * abs(dd)

    return score


def _multi_metric(weights: Mapping[str, float]) -> Callable[[Mapping[str, Any]], float | None]:
    def score(m: Mapping[str, Any]) -> float | None:
        total = 0.0
        for key, w in weights.items():
            value = _metric(m, key)
            if value is None:
                return None
            total += (-w if key in MINIMISE else w) * value
        return total

    return score


def _trade_normalised(base: str, optimal: int) -> Callable[[Mapping[str, Any]], float | None]:
    def score(m: Mapping[str, Any]) -> float | None:
        value, trades = _metric(m, base), _metric(m, "trades")
        if value is None or trades is None:
            return None
        return value * min(1.0, trades / optimal)

    return score


#: loss names accepted by :func:`make_objective`; each is a *score* (higher is better) built
#: from backtest metrics (``loss = -score``).
LOSSES = (
    "sharpe",
    "sortino",
    "calmar",
    "only_profit",
    "max_drawdown",
    "max_drawdown_relative",
    "profit_drawdown",
    "multi_metric",
    "expectancy",
    "profit_factor",
    "trade_count_normalised",
)


def make_objective(
    spec: Any = "sharpe", *, min_trades: int | None = None, **options: Any
) -> Objective:
    """Build an :class:`Objective`.

    ``spec`` may be an :class:`Objective`; a callable ``metrics -> float``; a metric name from
    the backtest summary (``"sharpe"``, ``"sortino"``, ``"calmar"``, ``"cagr"``,
    ``"total_return"``, ``"max_drawdown"``, ``"profit_factor"`` ...; ``"-name"`` minimises it,
    and metrics where lower is better such as ``volatility`` are negated for you); one of
    :data:`LOSSES` with its options (``multiplier`` for ``profit_drawdown``, ``weights`` for
    ``multi_metric``, ``base``/``optimal_total`` for ``trade_count_normalised``); or a mapping
    ``{"name": ..., **options}``.  ``min_trades`` makes results with fewer trades unusable.
    """
    if isinstance(spec, Objective):
        return spec
    if isinstance(spec, Mapping):
        options = {**{k: v for k, v in spec.items() if k != "name"}, **options}
        min_trades = options.pop("min_trades", min_trades)
        spec = spec.get("name", spec.get("metric"))
    if callable(spec):
        return Objective(getattr(spec, "__name__", "callable"), spec, None, min_trades)
    if not isinstance(spec, str) or not spec:
        raise SearchError("objective must be a metric name, loss name, mapping or callable")
    unknown = lambda: SearchError(f"unexpected options for objective {spec!r}: {sorted(options)}")  # noqa: E731
    if spec in ("sharpe", "sortino", "calmar", "only_profit", "expectancy", "profit_factor"):
        if options:
            raise unknown()
        key = "total_return" if spec == "only_profit" else spec
        return Objective(spec, _simple(key), (key,), min_trades)
    if spec == "max_drawdown":
        return Objective(spec, _max_drawdown, ("max_drawdown",), min_trades)
    if spec == "max_drawdown_relative":
        return Objective(spec, _dd_relative, ("total_return", "max_drawdown"), min_trades)
    if spec == "profit_drawdown":
        multiplier = float(options.pop("multiplier", 1.0))
        if options:
            raise unknown()
        return Objective(
            spec, _profit_drawdown(multiplier), ("total_return", "max_drawdown"), min_trades
        )
    if spec == "multi_metric":
        weights = dict(options.pop("weights", {"sharpe": 1.0, "max_drawdown": 2.0}))
        if options or not weights:
            raise unknown()
        return Objective(spec, _multi_metric(weights), tuple(weights), min_trades)
    if spec == "trade_count_normalised":
        base = str(options.pop("base", "sharpe"))
        optimal = int(options.pop("optimal_total", 30))
        if options or optimal < 1:
            raise unknown()
        return Objective(
            spec,
            _trade_normalised(base, optimal),
            (base, "trades"),
            5 if min_trades is None else min_trades,
        )
    if options:
        raise unknown()
    negate = spec.startswith("-")
    key = spec[1:] if negate else spec
    if not key.replace("_", "").isalnum():
        raise SearchError(f"invalid metric name {spec!r}")
    # "-name" flips the natural direction (a minimised metric becomes maximised again)
    sign = -1.0 if negate != (key in MINIMISE) else 1.0

    def metric(m: Mapping[str, Any], key: str = key, sign: float = sign) -> float | None:
        value = _metric(m, key)
        return None if value is None else sign * value

    return Objective(spec, metric, (key,), min_trades)
