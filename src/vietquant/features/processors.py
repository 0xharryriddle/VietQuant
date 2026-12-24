"""Feature processors with a strict ``fit(train)`` / ``transform(any)`` separation.

They follow Qlib's ``qlib.data.dataset.processor`` (main, read 2026-11): ``CSZScoreNorm``,
``CSRankNorm``, ``RobustZScoreNorm``, ``ZScoreNorm``, ``MinMaxNorm``, ``Fillna``,
``DropnaLabel``, ``ProcessInf`` and ``CSZFillna``.  A processor works on a long
:class:`~vietquant.tables.Table` with ``symbol`` and ``ts`` columns (what ``alpha158`` /
``alpha360`` / ``evaluate_many`` return) and never mutates its input.

* Stateless processors (``CSZScoreNorm``, ``CSRankNorm``, ``ProcessInf``, ``Fillna``,
  ``CSZFillna``, ``DropnaLabel``) use only the row's own timestamp or nothing; ``fit`` is a
  no-op.
* Stateful ones (``ZScoreNorm``, ``RobustZScoreNorm``, ``MinMaxNorm``) learn column statistics in
  ``fit(train)`` and apply them unchanged in ``transform``; fitting on the test table is the
  leak this API exists to prevent, so ``transform`` before ``fit`` raises.
* ``columns=None`` selects every column except ``symbol``, ``ts`` and the label columns (names
  starting with ``LABEL``, ``fwd_ret_`` or ``label_end_``); pass ``columns=[...]`` to be explicit.
* Missing values are ``None`` or NaN and stay missing unless the processor fills them.
* ``DropnaLabel`` changes the row set and is ``train_only``: ``Pipeline.transform(infer=True)``
  skips such steps, as Qlib's ``is_for_infer`` does.

Differences from Qlib: ``ZScoreNorm`` / ``MinMaxNorm`` / ``RobustZScoreNorm`` fit on the table
you pass (not on a ``fit_start_time:fit_end_time`` slice of one frame); ``ProcessInf`` and the
cross-sectional processors group by the ``ts`` value.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any, TypeGuard

from vietquant.features import expr_kernels as K
from vietquant.plugins import PluginError, Registry
from vietquant.tables import Table

__all__ = [
    "CSRankNorm",
    "CSZFillna",
    "CSZScoreNorm",
    "DropnaLabel",
    "Fillna",
    "MinMaxNorm",
    "NotFittedError",
    "Pipeline",
    "ProcessInf",
    "Processor",
    "RobustZScoreNorm",
    "ZScoreNorm",
]

EPS = 1e-12
_MAD_SCALE = 1.4826
_RANK_SCALE = 3.46
_LABEL_PREFIXES = ("LABEL", "fwd_ret_", "label_end_")


class NotFittedError(RuntimeError):
    """``transform`` was called on a stateful processor before ``fit``."""


def _finite(v: object) -> TypeGuard[float]:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _missing(v: object) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _median(values: Sequence[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


class Processor:
    """Base class.  Subclasses implement :meth:`_apply` (and :meth:`_fit` when stateful)."""

    train_only = False
    stateful = False

    def __init__(self, columns: Sequence[str] | None = None) -> None:
        if columns is not None and (isinstance(columns, str) or not columns):
            raise ValueError("columns must be a non-empty sequence of names or None")
        self.columns = None if columns is None else tuple(columns)
        self._fitted = not self.stateful

    # ---- column selection
    def _cols(self, table: Table) -> tuple[str, ...]:
        if self.columns is not None:
            missing = [c for c in self.columns if c not in table]
            if missing:
                raise ValueError(f"table is missing column(s): {', '.join(missing)}")
            return self.columns
        return tuple(
            c
            for c in table.columns
            if c not in ("symbol", "ts") and not c.startswith(_LABEL_PREFIXES)
        )

    # ---- API
    @property
    def fitted(self) -> bool:
        return self._fitted

    def fit(self, table: Table) -> Processor:
        """Learn parameters from ``table`` (the training data only); returns ``self``."""
        if self.stateful:
            self._fit(table, self._cols(table))
            self._fitted = True
        return self

    def transform(self, table: Table) -> Table:
        if not self._fitted:
            raise NotFittedError(f"{type(self).__name__}.fit(train) must run before transform")
        return self._apply(table, self._cols(table))

    def fit_transform(self, table: Table) -> Table:
        return self.fit(table).transform(table)

    def get_state(self) -> dict[str, Any]:
        """JSON-safe parameters (constructor arguments and fitted statistics)."""
        return {"columns": None if self.columns is None else list(self.columns)}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> Processor:
        raise NotImplementedError  # pragma: no cover

    def _fit(self, table: Table, cols: tuple[str, ...]) -> None:  # pragma: no cover
        raise NotImplementedError

    def _apply(self, table: Table, cols: tuple[str, ...]) -> Table:  # pragma: no cover
        raise NotImplementedError

    @staticmethod
    def _rebuild(table: Table, changes: Mapping[str, Sequence[object]]) -> Table:
        data = table.to_dict()
        data.update({k: list(v) for k, v in changes.items()})
        return Table(data, name=table.name)

    @staticmethod
    def _by_ts(table: Table) -> list[list[int]]:
        if "ts" not in table:
            raise ValueError("table is missing column 'ts'")
        groups: dict[object, list[int]] = defaultdict(list)
        for i, t in enumerate(table["ts"]):
            groups[t].append(i)
        return list(groups.values())


# ======================================================================= cross-sectional
class _CrossSectional(Processor):
    """Applies a row function to each column within each timestamp."""

    def _row(self, values: list[float]) -> list[float]:  # pragma: no cover
        raise NotImplementedError

    def _apply(self, table: Table, cols: tuple[str, ...]) -> Table:
        groups = self._by_ts(table)
        changes: dict[str, list[object]] = {}
        for c in cols:
            src = table[c]
            out = list(src)
            for idx in groups:
                vals = [float(v) if _finite(v) else math.nan for i in idx for v in [src[i]]]
                for i, r in zip(idx, self._row(vals), strict=True):
                    out[i] = self._cell(src[i], r)
            changes[c] = out
        return self._rebuild(table, changes)

    @staticmethod
    def _cell(original: object, result: float) -> object:
        if result == result:
            return result
        return original if _missing(original) else None


class CSZScoreNorm(_CrossSectional):
    """Cross-sectional z-score per timestamp: ``(x - mean) / std`` with ``ddof = 1``
    (``method="robust"``: median / ``1.4826 * MAD`` clipped to ``[-3, 3]``, Qlib's
    ``robust_zscore``).  Fewer than 2 finite values at a timestamp give ``None``."""

    def __init__(self, columns: Sequence[str] | None = None, method: str = "zscore") -> None:
        super().__init__(columns)
        if method not in ("zscore", "robust"):
            raise ValueError("method must be 'zscore' or 'robust'")
        self.method = method

    def _row(self, values: list[float]) -> list[float]:
        if self.method == "zscore":
            return K.cs_zscore(values)
        pos = K.finite_positions(values)
        out = [math.nan] * len(values)
        if not pos:
            return out
        med = _median([values[p] for p in pos])
        mad = _median([abs(values[p] - med) for p in pos])
        for p in pos:
            out[p] = max(-3.0, min(3.0, K.div(values[p] - med, mad) / _MAD_SCALE))
        return out

    def get_state(self) -> dict[str, Any]:
        return {**super().get_state(), "method": self.method}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> CSZScoreNorm:
        return cls(state["columns"], state["method"])


class CSRankNorm(_CrossSectional):
    """Cross-sectional rank per timestamp: ``(pct_rank - 0.5) * 3.46`` (unit-variance uniform)."""

    def _row(self, values: list[float]) -> list[float]:
        return [r if r != r else (r - 0.5) * _RANK_SCALE for r in K.cs_rank(values)]

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> CSRankNorm:
        return cls(state["columns"])


class CSZFillna(Processor):
    """Fill missing values with the timestamp's cross-sectional mean (``None`` if none finite)."""

    def _apply(self, table: Table, cols: tuple[str, ...]) -> Table:
        groups = self._by_ts(table)
        changes: dict[str, list[object]] = {}
        for c in cols:
            src = table[c]
            out = list(src)
            for idx in groups:
                vals = [src[i] for i in idx if _finite(src[i])]
                mean = math.fsum(vals) / len(vals) if vals else None  # type: ignore[arg-type]
                for i in idx:
                    if _missing(src[i]):
                        out[i] = mean
            changes[c] = out
        return self._rebuild(table, changes)

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> CSZFillna:
        return cls(state["columns"])


class ProcessInf(Processor):
    """Replace ``+-inf`` by the mean of the finite values of that column at the same timestamp
    (Qlib's ``ProcessInf``); ``None`` when the timestamp has no finite value."""

    def _apply(self, table: Table, cols: tuple[str, ...]) -> Table:
        groups = self._by_ts(table)
        changes: dict[str, list[object]] = {}
        for c in cols:
            src = table[c]
            out = list(src)
            for idx in groups:
                if not any(isinstance(src[i], float) and math.isinf(src[i]) for i in idx):  # type: ignore[arg-type]
                    continue
                vals = [src[i] for i in idx if _finite(src[i])]
                mean = math.fsum(vals) / len(vals) if vals else None  # type: ignore[arg-type]
                for i in idx:
                    if isinstance(src[i], float) and math.isinf(src[i]):  # type: ignore[arg-type]
                        out[i] = mean
            changes[c] = out
        return self._rebuild(table, changes)

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> ProcessInf:
        return cls(state["columns"])


# ======================================================================= stateless
class Fillna(Processor):
    """Replace missing values (``None`` / NaN) by ``fill_value`` (default 0, as Qlib)."""

    def __init__(self, columns: Sequence[str] | None = None, fill_value: float = 0.0) -> None:
        super().__init__(columns)
        if not _finite(fill_value):
            raise ValueError("fill_value must be a finite number")
        self.fill_value = float(fill_value)

    def _apply(self, table: Table, cols: tuple[str, ...]) -> Table:
        return self._rebuild(
            table,
            {c: [self.fill_value if _missing(v) else v for v in table[c]] for c in cols},
        )

    def get_state(self) -> dict[str, Any]:
        return {**super().get_state(), "fill_value": self.fill_value}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> Fillna:
        return cls(state["columns"], state["fill_value"])


class DropnaLabel(Processor):
    """Drop rows whose label is missing.  ``label_columns=None`` uses every ``LABEL*`` /
    ``fwd_ret_*`` / ``label_end_*`` column.  Training only: the newest rows have no label and
    must stay when you score them, so ``Pipeline.transform(infer=True)`` skips this step."""

    train_only = True

    def __init__(self, label_columns: Sequence[str] | None = None) -> None:
        super().__init__(label_columns)

    def _apply(self, table: Table, cols: tuple[str, ...]) -> Table:
        labels = (
            self.columns
            if self.columns is not None
            else tuple(c for c in table.columns if c.startswith(_LABEL_PREFIXES))
        )
        if not labels:
            raise ValueError("DropnaLabel found no label columns")
        missing = [c for c in labels if c not in table]
        if missing:
            raise ValueError(f"table is missing column(s): {', '.join(missing)}")
        keep = [i for i in range(len(table)) if not any(_missing(table[c][i]) for c in labels)]
        return Table({c: [table[c][i] for i in keep] for c in table.columns}, name=table.name)

    def _cols(self, table: Table) -> tuple[str, ...]:
        return ()

    def get_state(self) -> dict[str, Any]:
        return {"columns": None if self.columns is None else list(self.columns)}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> DropnaLabel:
        return cls(state["columns"])


# ======================================================================= stateful
class _ColumnStats(Processor):
    stateful = True

    def __init__(self, columns: Sequence[str] | None = None) -> None:
        super().__init__(columns)
        self._names: tuple[str, ...] = ()
        self._params: dict[str, tuple[float, float]] = {}

    def _learn(self, values: list[float]) -> tuple[float, float]:  # pragma: no cover
        raise NotImplementedError

    def _scale(self, v: float, a: float, b: float) -> float:  # pragma: no cover
        raise NotImplementedError

    def _fit(self, table: Table, cols: tuple[str, ...]) -> None:
        self._names = cols
        self._params = {}
        for c in cols:
            vals = [float(v) for v in table[c] if _finite(v)]  # type: ignore[arg-type]
            self._params[c] = self._learn(vals) if vals else (0.0, 1.0)

    def _apply(self, table: Table, cols: tuple[str, ...]) -> Table:
        use = self._names
        missing = [c for c in use if c not in table]
        if missing:
            raise ValueError(f"table is missing fitted column(s): {', '.join(missing)}")
        changes: dict[str, list[object]] = {}
        for c in use:
            a, b = self._params[c]
            changes[c] = [
                self._scale(float(v), a, b) if _finite(v) else v  # type: ignore[arg-type]
                for v in table[c]
            ]
        return self._rebuild(table, changes)

    def get_state(self) -> dict[str, Any]:
        return {
            **super().get_state(),
            "fitted": self._fitted,
            "names": list(self._names),
            "params": {c: list(p) for c, p in self._params.items()},
        }

    def _restore(self, state: Mapping[str, Any]) -> None:
        self._fitted = bool(state.get("fitted", False))
        self._names = tuple(state.get("names", ()))
        self._params = {c: (float(p[0]), float(p[1])) for c, p in state.get("params", {}).items()}


class ZScoreNorm(_ColumnStats):
    """``(x - mean) / std`` with the training mean and population std (``ddof = 0``, Qlib's
    ``np.nanstd``); a constant training column is left unchanged (mean 0, std 1)."""

    def _learn(self, values: list[float]) -> tuple[float, float]:
        mean = math.fsum(values) / len(values)
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / len(values))
        return (0.0, 1.0) if std == 0 else (mean, std)

    def _scale(self, v: float, a: float, b: float) -> float:
        return (v - a) / b

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> ZScoreNorm:
        obj = cls(state["columns"])
        obj._restore(state)
        return obj


class RobustZScoreNorm(_ColumnStats):
    """``(x - median) / ((MAD + 1e-12) * 1.4826)`` with training statistics, clipped to
    ``[-3, 3]`` when ``clip_outlier`` (Qlib's ``RobustZScoreNorm``)."""

    def __init__(self, columns: Sequence[str] | None = None, clip_outlier: bool = True) -> None:
        super().__init__(columns)
        self.clip_outlier = bool(clip_outlier)

    def _learn(self, values: list[float]) -> tuple[float, float]:
        med = _median(values)
        mad = _median([abs(v - med) for v in values])
        return med, (mad + EPS) * _MAD_SCALE

    def _scale(self, v: float, a: float, b: float) -> float:
        z = (v - a) / b
        return max(-3.0, min(3.0, z)) if self.clip_outlier else z

    def get_state(self) -> dict[str, Any]:
        return {**super().get_state(), "clip_outlier": self.clip_outlier}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> RobustZScoreNorm:
        obj = cls(state["columns"], state["clip_outlier"])
        obj._restore(state)
        return obj


class MinMaxNorm(_ColumnStats):
    """``(x - min) / (max - min)`` with the training range; a constant column is unchanged."""

    def _learn(self, values: list[float]) -> tuple[float, float]:
        lo, hi = min(values), max(values)
        return (0.0, 1.0) if lo == hi else (lo, hi - lo)

    def _scale(self, v: float, a: float, b: float) -> float:
        return (v - a) / b

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> MinMaxNorm:
        obj = cls(state["columns"])
        obj._restore(state)
        return obj


# ======================================================================= pipeline
_REGISTRY: dict[str, type[Processor]] = {
    c.__name__: c
    for c in (
        CSZScoreNorm, CSRankNorm, CSZFillna, ProcessInf, Fillna, DropnaLabel,
        ZScoreNorm, RobustZScoreNorm, MinMaxNorm,
    )
}  # fmt: skip


def _is_processor(value: object) -> bool:
    return (
        isinstance(value, type)
        and issubclass(value, Processor)
        and value is not Processor
        and getattr(value.from_state, "__func__", None) is not Processor.from_state.__func__
    )


processors: Registry[type[Processor]] = Registry(
    "feature processor",
    "vietquant.feature_processors",
    _is_processor,
    "a vietquant.features.processors.Processor subclass that implements _apply(table, cols) "
    "(and _fit when stateful), get_state() and the classmethod from_state(state), registered "
    "under its class name",
    lambda: _REGISTRY,
    usage='Pipeline.from_dict([{"type": N, "state": {...}}]); Pipeline.to_dict() writes the '
    "class name as N",
    name_pattern=r"[A-Za-z_][A-Za-z0-9_]{0,63}",
)


class Pipeline:
    """An ordered list of processors: ``Pipeline(steps).fit(train).transform(test)``.

    ``fit`` fits each step on the output of the previous one, on ``train`` only.  ``transform``
    never refits.  ``infer=True`` skips ``train_only`` steps (``DropnaLabel``).
    """

    def __init__(self, steps: Sequence[Processor]) -> None:
        if not steps or not all(isinstance(s, Processor) for s in steps):
            raise ValueError("steps must be a non-empty sequence of Processor instances")
        self.steps = tuple(steps)

    def fit(self, train: Table) -> Pipeline:
        current = train
        for step in self.steps:
            step.fit(current)
            current = step.transform(current)
        return self

    def transform(self, table: Table, *, infer: bool = False) -> Table:
        current = table
        for step in self.steps:
            if infer and step.train_only:
                continue
            current = step.transform(current)
        return current

    def fit_transform(self, train: Table) -> Table:
        current = train
        for step in self.steps:
            current = step.fit(current).transform(current)
        return current

    def to_dict(self) -> list[dict[str, Any]]:
        """JSON-safe description including fitted statistics."""
        return [{"type": type(s).__name__, "state": s.get_state()} for s in self.steps]

    @classmethod
    def from_dict(cls, spec: Sequence[Mapping[str, Any]]) -> Pipeline:
        steps = []
        for item in spec:
            name = item.get("type")
            kind = None
            if isinstance(name, str):
                try:
                    kind = processors.get(name)
                except PluginError:
                    if processors.is_disabled(name) or name in processors.known():
                        raise
            if kind is None:
                raise ValueError(f"unknown processor {name!r}")
            steps.append(kind.from_state(item["state"]))
        return cls(steps)
