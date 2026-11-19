"""Hidden-Markov-model regimes (Hamilton, 1989) on returns and volatility features.

A diagonal-covariance Gaussian HMM is fitted on the *training* rows only (``ts <= train_end``)
and then run over every bar.  States are ordered by ascending variance of the first feature,
so state ``0`` is the quietest regime and the last state the most volatile.

Look-ahead
----------
* ``probabilities="filtered"`` (default) is the forward recursion: the probability at ``t``
  uses observations ``<= t`` only, with parameters fitted on ``<= train_end``.  It is the only
  option usable for decisions.
* ``probabilities="smoothed"`` runs the backward pass over the whole sample, so every
  probability uses *future* observations.  It is for description and teaching; the result is
  flagged by ``HmmRegimeResult.look_ahead``.
* Parameters are fitted on ``<= train_end`` only; with ``train_end=None`` the model sees the
  whole sample, so even filtered probabilities are then in-sample.  Pass ``train_end`` for any
  out-of-sample claim.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData
from vietquant.tables import Table

_FEATURES = ("ret", "abs_ret", "vol")
_VOL_WINDOW = 20


@dataclass(frozen=True, slots=True)
class HmmRegimeResult:
    """Per-bar HMM state probabilities.  ``table``: ``ts, state, p_state_0..p_state_{k-1}``."""

    table: Table
    model: Any
    features: tuple[str, ...]
    probabilities: str
    train_end: datetime | None
    n_train: int

    @property
    def look_ahead(self) -> bool:
        """True for smoothed probabilities (they use future observations)."""
        return self.probabilities == "smoothed"

    @property
    def n_states(self) -> int:
        return len(self.model.means)


def _feature_rows(
    data: MarketData, symbol: str, features: Sequence[str]
) -> tuple[list[int], list[list[float]]]:
    stamps, closes = data.series(symbol, "close")
    close = [float(c) for c in closes]
    if len(close) < 3 or min(close) <= 0:
        raise ValueError(f"{symbol!r} needs >= 3 bars with positive closes")
    ret = [None] + [close[i] / close[i - 1] - 1.0 for i in range(1, len(close))]
    columns: dict[str, list[float | None]] = {}
    if "ret" in features:
        columns["ret"] = ret
    if "abs_ret" in features:
        columns["abs_ret"] = [None if r is None else abs(r) for r in ret]
    if "vol" in features:
        vol: list[float | None] = [None] * len(close)
        for i in range(_VOL_WINDOW, len(close)):
            window = [r for r in ret[i - _VOL_WINDOW + 1 : i + 1] if r is not None]
            mean = math.fsum(window) / len(window)
            vol[i] = math.sqrt(math.fsum((r - mean) ** 2 for r in window) / (len(window) - 1))
        columns["vol"] = vol
    ts: list[int] = []
    rows: list[list[float]] = []
    for i, stamp in enumerate(stamps):
        row = [columns[name][i] for name in features]
        if all(v is not None for v in row):
            ts.append(stamp)
            rows.append(row)  # type: ignore[arg-type]
    return ts, rows


def hmm_regimes(
    data: MarketData,
    symbol: str,
    *,
    n_states: int = 2,
    features: Sequence[str] = ("ret", "vol"),
    train_end: datetime | None = None,
    probabilities: str = "filtered",
    seed: int = 0,
) -> HmmRegimeResult:
    """Fit a Gaussian HMM on ``symbol`` and return per-bar regime probabilities.

    ``features`` are any of ``ret`` (simple return), ``abs_ret`` and ``vol`` (20-bar std of
    returns); the first one decides the state order.  The default ``("ret", "vol")`` yields
    persistent states; ``abs_ret`` is a per-bar magnitude, so models built on it tend to flip
    state almost every bar.  See the module docstring for the
    ``filtered`` / ``smoothed`` and ``train_end`` look-ahead rules.
    """
    from vietquant.stats import GaussianHMM

    if symbol not in data.symbols:
        raise ValueError(f"unknown symbol {symbol!r}")
    if isinstance(n_states, bool) or not isinstance(n_states, int) or not 2 <= n_states <= 6:
        raise ValueError("n_states must be an integer in [2, 6]")
    names = tuple(features)
    if not names or len(set(names)) != len(names) or any(f not in _FEATURES for f in names):
        raise ValueError(f"features must be distinct names from {_FEATURES}")
    if probabilities not in ("filtered", "smoothed"):
        raise ValueError("probabilities must be 'filtered' or 'smoothed'")
    if train_end is not None and (
        not isinstance(train_end, datetime) or train_end.utcoffset() is None
    ):
        raise ValueError("train_end must be a timezone-aware datetime")
    stamps, rows = _feature_rows(data, symbol, names)
    moments = [from_ns(t) for t in stamps]
    n_train = len(rows) if train_end is None else sum(1 for m in moments if m <= train_end)
    if n_train < 20 * n_states:
        raise ValueError(f"need at least {20 * n_states} training rows, have {n_train}")
    model = GaussianHMM(n_states, seed=seed)
    model.fit(rows[:n_train])
    probs = model.filter(rows) if probabilities == "filtered" else model.smooth(rows)
    states = [max(range(n_states), key=p.__getitem__) for p in probs]
    columns: dict[str, list[Any]] = {"ts": moments, "state": states}
    for k in range(n_states):
        columns[f"p_state_{k}"] = [p[k] for p in probs]
    return HmmRegimeResult(
        Table(columns, name="hmm_regimes"), model, names, probabilities, train_end, n_train
    )
