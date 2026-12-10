"""Indicator factory: evaluate a function over a parameter grid into ``(P, T, N)`` arrays.

``@indicator(inputs=("close",), params={"window": 20}, outputs=("ma",))`` turns a function of
``(T, N)`` input matrices and scalar parameters into an :class:`Indicator`.  Calling the
indicator is calling the function (so plain use is unchanged); :meth:`Indicator.run` evaluates a
grid of parameter values on a :class:`~vietquant.fast.panel.Panel` (or a mapping of arrays) and
returns an :class:`IndicatorResult` whose outputs are ``(P, T, N)`` arrays, one slice per
parameter set.  Results are cached per set, keyed by a content fingerprint of the inputs plus
the parameter values, so overlapping grids and repeated runs cost one evaluation per distinct
set.  Every indicator is registered by name in :data:`INDICATORS` and is reachable through
:func:`vietquant.fast.signals.signal`.

``inputs`` are the names of the panel's matrices (``"open"``, ``"high"``, ``"low"``,
``"close"``) or of keys of a mapping source; the pseudo-input ``"panel"`` passes the
:class:`Panel` itself (used by the built-in strategies, which rank and rebalance across
symbols).  A function with several outputs returns a tuple in ``outputs`` order.
"""

from __future__ import annotations

import functools
import hashlib
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product as _product
from typing import Any

from vietquant.fast._np import np
from vietquant.fast.panel import Panel

INDICATORS: dict[str, Indicator] = {}
_REQUIRED = object()  # a parameter without a default

_PANEL_FIELDS = ("open", "high", "low", "close")


def _digest(array: Any) -> bytes:
    contiguous = np.ascontiguousarray(array)
    h = hashlib.blake2b(digest_size=16)
    h.update(str(contiguous.shape).encode())
    h.update(str(contiguous.dtype).encode())
    h.update(contiguous.tobytes())
    return h.digest()


def _freeze(value: Any) -> Any:
    """A hashable stand-in for a parameter value."""
    if isinstance(value, np.ndarray):
        return ("ndarray", _digest(value))
    if isinstance(value, list | tuple):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, Mapping):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, np.generic):
        return value.item()
    try:
        hash(value)
    except TypeError:
        return ("repr", repr(value))
    return value


def _check_outputs(outputs: Any, names: tuple[str, ...], shape: tuple[int, int]) -> tuple[Any, ...]:
    values = outputs if isinstance(outputs, tuple) and len(names) > 1 else (outputs,)
    if len(values) != len(names):
        raise ValueError(f"the function returned {len(values)} outputs, expected {names}")
    arrays = []
    for name, value in zip(names, values, strict=True):
        array = np.asarray(value)
        if array.shape != shape:
            raise ValueError(f"output {name!r} has shape {array.shape}, expected {shape}")
        arrays.append(array)
    return tuple(arrays)


@dataclass(frozen=True, slots=True, eq=False)
class IndicatorResult:
    """Outputs of :meth:`Indicator.run`: ``outputs[name]`` is ``(P, T, N)`` (read-only) and
    ``params[i]`` the full parameter dict of set ``i``.  Outputs are also attributes."""

    name: str
    params: tuple[dict[str, Any], ...]
    outputs: dict[str, Any]

    def __getattr__(self, item: str) -> Any:
        try:
            return self.outputs[item]
        except KeyError:
            raise AttributeError(item) from None

    def __getitem__(self, item: str) -> Any:
        return self.outputs[item]

    @property
    def n_sets(self) -> int:
        return len(self.params)

    def sole(self) -> Any:
        """The only output (``(P, T, N)``); raises when there are several."""
        if len(self.outputs) != 1:
            raise ValueError(f"{self.name} has several outputs: {sorted(self.outputs)}")
        return next(iter(self.outputs.values()))


class Indicator:
    """A function lifted to parameter grids; see the module docstring."""

    def __init__(
        self,
        name: str,
        func: Callable[..., Any],
        *,
        inputs: tuple[str, ...],
        params: Mapping[str, Any],
        outputs: tuple[str, ...],
        static: frozenset[str],
        batch: Callable[..., Any] | None,
        cache: bool,
        cache_mb: float,
    ) -> None:
        self.name = name
        self.func = func
        self.inputs = inputs
        self.params = dict(params)
        self.outputs = outputs
        self.static = static
        self.batch = batch
        self.cache = cache
        self._cache_bytes_limit = int(cache_mb * 1e6)
        self._store: OrderedDict[Any, tuple[Any, ...]] = OrderedDict()
        self._bytes = 0
        self._hits = 0
        self._misses = 0
        functools.update_wrapper(self, func)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """The plain function: no grid expansion, no cache."""
        return self.func(*args, **kwargs)

    def __repr__(self) -> str:
        return f"Indicator({self.name!r}, inputs={self.inputs}, outputs={self.outputs})"

    # ---- caching

    def cache_info(self) -> dict[str, int]:
        """Hits, misses, stored parameter sets and bytes held."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "entries": len(self._store),
            "bytes": self._bytes,
        }

    def cache_clear(self) -> None:
        self._store.clear()
        self._bytes = self._hits = self._misses = 0

    def _put(self, key: Any, value: tuple[Any, ...]) -> None:
        for array in value:
            array.setflags(write=False)
        size = sum(a.nbytes for a in value)
        self._store[key] = value
        self._bytes += size
        while self._bytes > self._cache_bytes_limit and len(self._store) > 1:
            _, old = self._store.popitem(last=False)
            self._bytes -= sum(a.nbytes for a in old)

    # ---- inputs

    def _arrays(self, source: Any) -> tuple[Any, ...]:
        """The positional inputs of the function, and their shape."""
        values = []
        for name in self.inputs:
            if name == "panel":
                if not isinstance(source, Panel):
                    raise TypeError(f"{self.name} needs a Panel")
                values.append(source)
            elif isinstance(source, Panel):
                if name not in _PANEL_FIELDS:
                    raise ValueError(f"a Panel has no input {name!r}")
                array = getattr(source, name)
                if array is None:
                    raise ValueError(f"the Panel has no {name!r} data")
                values.append(array)
            elif isinstance(source, Mapping):
                if name not in source:
                    raise ValueError(f"source lacks the input {name!r}")
                values.append(np.asarray(source[name], dtype=np.float64))
            else:
                raise TypeError("source must be a Panel or a mapping of arrays")
        return tuple(values)

    @staticmethod
    def _shape(values: tuple[Any, ...]) -> tuple[int, int]:
        first = values[0]
        return first.shape if isinstance(first, Panel) else tuple(first.shape)  # type: ignore[return-value]

    def _fingerprint(self, source: Any, values: tuple[Any, ...]) -> Any:
        parts = []
        for name, value in zip(self.inputs, values, strict=True):
            if isinstance(value, Panel):
                # the whole panel is an input: names pick symbols and timestamps may be used
                parts.append((value.symbols, _digest(value.ts_ns)))
                for field in _PANEL_FIELDS:
                    if getattr(value, field) is not None:
                        parts.append(self._panel_digest(value, field))
            elif isinstance(source, Panel):
                parts.append(self._panel_digest(source, name))
            else:
                parts.append(_digest(value))
        return tuple(parts)

    @staticmethod
    def _panel_digest(panel: Panel, field: str) -> bytes:
        stored = panel.cached(
            ("fingerprint", field), lambda: np.frombuffer(_digest(getattr(panel, field)), np.uint8)
        )
        return bytes(stored)

    # ---- parameter grid

    def _grid(self, given: Mapping[str, Any], product: bool) -> list[dict[str, Any]]:
        unknown = sorted(set(given) - set(self.params))
        if unknown:
            raise ValueError(
                f"{self.name} has no parameters {unknown}; known: {sorted(self.params)}"
            )
        axes: dict[str, list[Any]] = {}
        for name, default in self.params.items():
            value = given.get(name, default)
            if value is _REQUIRED:
                raise ValueError(f"parameter {name!r} of {self.name} is required")
            if name in self.static or not isinstance(value, list | tuple | np.ndarray):
                axes[name] = [value]
            else:
                values = list(value.tolist() if isinstance(value, np.ndarray) else value)
                if not values:
                    raise ValueError(f"parameter {name!r} has no values")
                axes[name] = values
        names = list(axes)
        if product:
            sets = [dict(zip(names, combo, strict=True)) for combo in _product(*axes.values())]
        else:
            sizes = {len(v) for v in axes.values() if len(v) != 1}
            if len(sizes) > 1:
                raise ValueError(
                    "parameter lists must have equal lengths (or use product=True): "
                    + ", ".join(f"{k}={len(v)}" for k, v in axes.items() if len(v) != 1)
                )
            count = sizes.pop() if sizes else 1
            sets = [
                {k: (v[0] if len(v) == 1 else v[i]) for k, v in axes.items()} for i in range(count)
            ]
        return sets

    # ---- evaluation

    def run(self, source: Any, *, product: bool = False, **params: Any) -> IndicatorResult:
        """Evaluate the indicator for every parameter set.

        ``params`` values are scalars or lists/arrays.  Lists of equal length are paired (set
        ``i`` takes element ``i`` of each); with ``product=True`` they form the Cartesian grid,
        first parameter slowest.  Parameters named in ``static`` are never expanded."""
        values = self._arrays(source)
        shape = self._shape(values)
        sets = self._grid(params, product)
        fingerprint = self._fingerprint(source, values) if self.cache else None
        frozen = [tuple((k, _freeze(v)) for k, v in s.items()) for s in sets]
        results: list[tuple[Any, ...] | None] = [None] * len(sets)
        missing = []
        for i, key in enumerate(frozen):
            hit = self._store.get((fingerprint, key)) if self.cache else None
            if hit is not None:
                self._store.move_to_end((fingerprint, key))
                self._hits += 1
                results[i] = hit
            else:
                missing.append(i)
        if missing:
            self._misses += len(missing)
            computed = self._compute(values, shape, [sets[i] for i in missing])
            for i, out in zip(missing, computed, strict=True):
                results[i] = out
                if self.cache:
                    self._put((fingerprint, frozen[i]), out)
        stacked = {}
        for k, name in enumerate(self.outputs):
            array = np.stack([r[k] for r in results])  # type: ignore[index]
            array.setflags(write=False)
            stacked[name] = array
        return IndicatorResult(self.name, tuple(sets), stacked)

    def _compute(
        self, values: tuple[Any, ...], shape: tuple[int, int], sets: list[dict[str, Any]]
    ) -> list[tuple[Any, ...]]:
        if self.batch is not None and len(sets) > 1:
            names = list(self.params)
            columns = {
                k: (sets[0][k] if k in self.static else np.array([s[k] for s in sets]))
                for k in names
            }
            try:
                raw = self.batch(*values, **columns)
            except NotImplementedError:
                raw = None
            if raw is not None:
                if isinstance(raw, Mapping):
                    parts = [np.asarray(raw[name]) for name in self.outputs]
                elif isinstance(raw, tuple) and len(self.outputs) > 1:
                    parts = [np.asarray(r) for r in raw]
                else:
                    parts = [np.asarray(raw)]
                if len(parts) != len(self.outputs) or any(
                    a.shape != (len(sets), *shape) for a in parts
                ):
                    raise ValueError(
                        f"batch of {self.name} must return {len(self.outputs)} arrays of shape "
                        f"({len(sets)}, {shape[0]}, {shape[1]})"
                    )
                return [tuple(a[i].copy() for a in parts) for i in range(len(sets))]
        return [_check_outputs(self.func(*values, **s), self.outputs, shape) for s in sets]


class IndicatorFactory:
    """Declares an indicator's interface; :meth:`from_function` binds a function to it.

    ``params`` is a ``{name: default}`` mapping, or a sequence of names for parameters without
    defaults.  ``static`` names parameters that are passed whole (a symbol list, a flag) and never
    expanded into grid axes.  ``cache`` enables the per-set result cache (``cache_mb`` bounds its
    memory); outputs are read-only arrays."""

    def __init__(
        self,
        name: str | None = None,
        *,
        inputs: Sequence[str] = ("close",),
        params: Mapping[str, Any] | Sequence[str] = (),
        outputs: Sequence[str] = ("out",),
        static: Sequence[str] = (),
        cache: bool = True,
        cache_mb: float = 512.0,
    ) -> None:
        self.name = name
        self.inputs = tuple(inputs)
        self.params = (
            dict(params) if isinstance(params, Mapping) else {n: _REQUIRED for n in params}
        )
        self.outputs = tuple(outputs)
        self.static = frozenset(static)
        self.cache = bool(cache)
        if not self.inputs or not self.outputs:
            raise ValueError("an indicator needs at least one input and one output")
        if len(set(self.outputs)) != len(self.outputs):
            raise ValueError("output names must be unique")
        bad = [i for i in self.inputs if i not in (*_PANEL_FIELDS, "panel") and i.startswith("_")]
        if bad:
            raise ValueError(f"invalid input names: {bad}")
        unknown = self.static - set(self.params)
        if unknown:
            raise ValueError(f"static names are not parameters: {sorted(unknown)}")
        if not cache_mb > 0:
            raise ValueError("cache_mb must be positive")
        self.cache_mb = float(cache_mb)

    def from_function(
        self,
        func: Callable[..., Any],
        *,
        batch: Callable[..., Any] | None = None,
        register: bool = True,
        replace: bool = False,
    ) -> Indicator:
        """Bind ``func(*inputs, **params)``; ``batch(*inputs, **param_arrays)`` may evaluate
        many sets at once (it receives every non-static parameter as a length-``m`` array and
        returns ``(m, T, N)`` arrays, a tuple or a dict of them; raise ``NotImplementedError``
        to fall back to the per-set loop)."""
        name = self.name or func.__name__
        indicator = Indicator(
            name,
            func,
            inputs=self.inputs,
            params=self.params,
            outputs=self.outputs,
            static=self.static,
            batch=batch,
            cache=self.cache,
            cache_mb=self.cache_mb,
        )
        if register:
            register_indicator(indicator, replace=replace)
        return indicator


def indicator(
    name: str | None = None,
    *,
    inputs: Sequence[str] = ("close",),
    params: Mapping[str, Any] | Sequence[str] = (),
    outputs: Sequence[str] = ("out",),
    static: Sequence[str] = (),
    batch: Callable[..., Any] | None = None,
    cache: bool = True,
    cache_mb: float = 512.0,
    register: bool = True,
    replace: bool = False,
) -> Callable[[Callable[..., Any]], Indicator]:
    """Decorator form of :class:`IndicatorFactory`; the function name is the default name."""
    factory = IndicatorFactory(
        name,
        inputs=inputs,
        params=params,
        outputs=outputs,
        static=static,
        cache=cache,
        cache_mb=cache_mb,
    )

    def bind(func: Callable[..., Any]) -> Indicator:
        return factory.from_function(func, batch=batch, register=register, replace=replace)

    return bind


def register_indicator(indicator_: Indicator, *, replace: bool = False) -> None:
    """Add an indicator to :data:`INDICATORS` under its name."""
    if indicator_.name in INDICATORS and not replace:
        raise ValueError(f"indicator {indicator_.name!r} is already registered")
    INDICATORS[indicator_.name] = indicator_


def get_indicator(name: str) -> Indicator:
    """The registered indicator ``name``."""
    try:
        return INDICATORS[name]
    except KeyError:
        raise ValueError(f"unknown indicator {name!r}; choose from {sorted(INDICATORS)}") from None


def crossed_above(a: Any, b: Any) -> Any:
    """Boolean array: ``a`` is above ``b`` now and was not above it on the previous bar.

    ``a`` and ``b`` are arrays (``(T, N)`` or ``(P, T, N)``) or scalars; the time axis is the
    second-to-last one.  The first bar and ``NaN`` comparisons are ``False``."""
    return _cross(a, b, above=True)


def crossed_below(a: Any, b: Any) -> Any:
    """Boolean array: ``a`` is below ``b`` now and was not below it on the previous bar."""
    return _cross(a, b, above=False)


def _cross(a: Any, b: Any, *, above: bool) -> Any:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    shape = np.broadcast_shapes(a.shape, b.shape)
    if len(shape) < 2:
        raise ValueError("crossings need at least a time and a symbol axis")
    a, b = np.broadcast_to(a, shape), np.broadcast_to(b, shape)
    with np.errstate(invalid="ignore"):
        now = a > b if above else a < b
        before = a <= b if above else a >= b
    out = np.zeros(shape, dtype=bool)
    out[..., 1:, :] = now[..., 1:, :] & before[..., :-1, :]
    return out
