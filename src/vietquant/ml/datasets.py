"""Sequence windows for deep models: ``TSDataset`` builds ``(N, T, F)`` arrays from a panel.

A window is the ``step_len`` consecutive rows of ONE symbol that end at a sample's own row, so
it holds only features known at that row's timestamp.  Windows never cross symbols and never
bridge a gap: the ``step_len`` rows must sit on consecutive timestamps of the panel's own
timeline (a bar missing for a symbol, a halt, drops every window that would contain it) and
all their features must be finite (``drop_nonfinite``).  :meth:`TSDataset.restrict` keeps only
the windows made entirely of allowed rows, which is how a training set drawn from a purged
split is kept free of rows outside it.

:meth:`TSDataset.to_flat_panel` returns a normal panel (one row per window, ``step_len *
n_features`` time-major columns named ``<feature>@<lag>``, lag 0 = the sample's own bar, plus
the ``label_end_<h>`` of a ``fwd_ret_<h>`` label), so the walk-forward, purging and embargo
machinery and the deep models in :mod:`vietquant.ml.torch_models` work on windows unchanged.
Stdlib for the index; NumPy only for :attr:`TSDataset.X` / :attr:`TSDataset.y`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any

from vietquant.features.panel import _GENERIC_LABEL_END
from vietquant.ml.cv import _end_column, sample_windows
from vietquant.ml.models import label_horizon
from vietquant.tables import Table


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


class TSDataset:
    """Per-symbol sliding windows over a long feature panel.

    ``panel`` needs ``symbol``, ``ts`` and the ``features`` (and ``label`` when given).  Each
    sample is identified by the panel row at the end of its window (``index``).  Order: symbols
    by first appearance, then time.  ``require_label=True`` also drops windows whose end-row
    label is missing or non-finite.
    """

    def __init__(
        self,
        panel: Table,
        features: Sequence[str],
        label: str | None = None,
        step_len: int = 20,
        *,
        drop_nonfinite: bool = True,
        require_label: bool = False,
    ) -> None:
        if isinstance(step_len, bool) or not isinstance(step_len, int) or step_len < 1:
            raise ValueError("step_len must be an integer >= 1")
        if not features:
            raise ValueError("features must not be empty")
        if len(set(features)) != len(features):
            raise ValueError("features must be unique")
        missing = [
            c for c in ("symbol", "ts", *features, *([label] if label else [])) if c not in panel
        ]
        if missing:
            raise ValueError(f"panel is missing column(s): {', '.join(missing)}")
        if label is not None and label in features:
            raise ValueError("the label cannot also be a feature")
        self.panel, self.features, self.label = panel, tuple(features), label
        self.step_len = step_len
        ordinal = sample_windows(panel, horizon=0).start
        cols = [panel[f] for f in features]
        ok = [all(_finite(c[i]) for c in cols) for i in range(len(panel))]
        by_symbol: dict[object, list[int]] = {}
        for i, symbol in enumerate(panel["symbol"]):
            by_symbol.setdefault(symbol, []).append(i)
        windows: list[tuple[int, ...]] = []
        for symbol, rows in by_symbol.items():
            rows.sort(key=lambda i: ordinal[i])
            for a, b in zip(rows, rows[1:], strict=False):
                if ordinal[a] == ordinal[b]:
                    raise ValueError(f"duplicate row for {symbol} at {panel['ts'][a]}")
            for p in range(step_len - 1, len(rows)):
                span = rows[p - step_len + 1 : p + 1]
                if ordinal[span[-1]] - ordinal[span[0]] != step_len - 1:
                    continue  # a bar is missing inside the window
                if drop_nonfinite and not all(ok[i] for i in span):
                    continue
                if require_label and label is not None and not _finite(panel[label][span[-1]]):
                    continue
                windows.append(tuple(span))
        self._windows = windows

    def _derive(self, windows: list[tuple[int, ...]]) -> TSDataset:
        out = object.__new__(TSDataset)
        out.__dict__.update(self.__dict__)
        out._windows = windows
        return out

    def __len__(self) -> int:
        return len(self._windows)

    def window(self, k: int) -> tuple[int, ...]:
        """Panel row indices of window ``k``, oldest first (the last is the sample's own row)."""
        return self._windows[k]

    @property
    def index(self) -> list[int]:
        """Panel row index at the end of every window."""
        return [w[-1] for w in self._windows]

    @property
    def symbols(self) -> list[object]:
        return [self.panel["symbol"][w[-1]] for w in self._windows]

    @property
    def ts(self) -> list[datetime]:
        return [self.panel["ts"][w[-1]] for w in self._windows]  # type: ignore[misc]

    @property
    def X(self) -> Any:
        """``(N, step_len, n_features)`` float array (NaN where a feature is not finite)."""
        import numpy as np

        matrix = np.asarray(
            [[v if _finite(v) else math.nan for v in self.panel[f]] for f in self.features],
            dtype=float,
        ).T
        if not self._windows:
            return np.empty((0, self.step_len, len(self.features)))
        return matrix[np.asarray(self._windows, dtype=int)]

    @property
    def y(self) -> Any:
        """``(N,)`` label at each window end (NaN where unknown)."""
        import numpy as np

        if self.label is None:
            raise ValueError("this dataset has no label")
        col = self.panel[self.label]
        return np.asarray([col[w[-1]] if _finite(col[w[-1]]) else math.nan for w in self._windows])

    def restrict(self, rows: Iterable[int]) -> TSDataset:
        """Windows whose every row is in ``rows`` (e.g. the training rows of a purged split)."""
        allowed = set(rows)
        return self._derive([w for w in self._windows if allowed.issuperset(w)])

    @property
    def flat_features(self) -> list[str]:
        """Column names of :meth:`to_flat_panel`, time-major: ``f@T-1 ... f@0`` per feature."""
        return [f"{f}@{self.step_len - 1 - j}" for j in range(self.step_len) for f in self.features]

    def to_flat_panel(self, keep: Sequence[str] = ()) -> Table:
        """One row per window: ``symbol, ts, <flat features>, [label], [label end], [keep]``.

        A label brings the panel's end column along: the ``label_end_<h>`` of a ``fwd_ret_<h>``
        label, else a generic ``label_end``.  The walk-forward then purges each window's label
        to its real end; windows skip a halted symbol's missing bars, so counting the flat
        panel's timestamps would cut those labels short.  ``keep`` names extra panel columns
        copied from each window's end row (e.g. ``available_at`` or a second label).  The flat
        matrix reshapes back to ``(N, step_len, n_features)`` with ``reshape(N, step_len,
        n_features)``.
        """
        missing = [c for c in keep if c not in self.panel]
        if missing:
            raise ValueError(f"panel is missing column(s): {', '.join(missing)}")
        flat = self.X.reshape(len(self), -1)
        data: dict[str, list[object]] = {
            "symbol": self.symbols,  # type: ignore[dict-item]
            "ts": self.ts,  # type: ignore[dict-item]
        }
        for j, name in enumerate(self.flat_features):
            data[name] = flat[:, j].tolist()
        if self.label is not None:
            data[self.label] = self.y.tolist()
            end = _end_column(self.panel, label_horizon(self.label))
            if end is None and _GENERIC_LABEL_END in self.panel:
                end = _GENERIC_LABEL_END
            if end is not None:
                data[end] = [self.panel[end][w[-1]] for w in self._windows]
        for name in keep:
            if name not in data:
                data[name] = [self.panel[name][w[-1]] for w in self._windows]
        return Table(data, name="windows")


__all__ = ["TSDataset"]
