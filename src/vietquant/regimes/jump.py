"""Statistical-jump-model regimes on one symbol (Aydınhan, Kolm, Mulvey and Shu 2024).

Features follow the authors' reference implementation (``jumpmodels``, NASDAQ example): for
every half-life ``h`` the exponentially weighted mean return, the log of the exponentially
weighted downside deviation ``sqrt(EWM(min(r, 0)²))`` and their ratio (an EWM Sortino ratio).
EWMs use pandas' ``adjust=True`` weights, so each feature at ``t`` uses returns ``<= t`` only.
Features are clipped to ``mean ± 3 std`` and standardised with moments of the *training* rows
(``ts <= train_end``), then a :class:`~vietquant.stats.JumpModel` is fitted on those rows.

States are ordered by ascending volatility of the simple returns assigned to them in the
training fit, so state ``0`` is the calmest regime (as in :func:`hmm_regimes`).

Look-ahead: ``online=True`` (default) labels each bar from features up to that bar, with
centroids fitted on ``<= train_end``; it is the only setting usable for decisions.
``online=False`` back-tracks the optimal path over the whole sample and is flagged by
``JumpRegimeResult.look_ahead``.  With ``train_end=None`` the centroids see the whole sample.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData
from vietquant.stats.jump_model import JumpModel
from vietquant.tables import Table

_CLIP = 3.0


@dataclass(frozen=True, slots=True)
class JumpRegimeResult:
    """Per-bar jump-model states.

    ``table``: ``ts, ret, state, p_state_0..p_state_{k-1}`` (one-hot for the discrete model).
    ``states``: per state the training-row count, share, mean and volatility of returns and the
    mean spell length in bars.
    """

    table: Table
    states: Table
    model: JumpModel
    features: tuple[str, ...]
    online: bool
    train_end: datetime | None
    n_train: int

    @property
    def look_ahead(self) -> bool:
        """True when labels come from the back-tracked whole-sample path."""
        return not self.online

    @property
    def n_states(self) -> int:
        return self.model.n_states


FEATURE_KINDS = ("ret", "dd_log", "sortino")


def ewm_features(
    returns: Sequence[float],
    halflives: Sequence[float] = (5, 20, 60),
    kinds: Sequence[str] = FEATURE_KINDS,
) -> tuple[tuple[str, ...], list[list[float] | None]]:
    """Causal jump-model features per bar, ``<kind>_<h>`` for every kind and half-life.

    Kinds: ``ret`` (EWM mean return), ``dd_log`` (log EWM downside deviation) and ``sortino``
    (their ratio).  A row is ``None`` while the downside deviation is still zero (no negative
    return yet).
    """
    if not halflives or any(
        isinstance(h, bool) or not isinstance(h, int | float) or not h > 0 for h in halflives
    ):
        raise ValueError("halflives must be positive numbers")
    chosen = tuple(kinds)
    if not chosen or len(set(chosen)) != len(chosen) or any(k not in FEATURE_KINDS for k in chosen):
        raise ValueError(f"kinds must be distinct names from {FEATURE_KINDS}")
    names: list[str] = []
    columns: list[list[float | None]] = []
    for h in halflives:
        decay = math.exp(math.log(0.5) / h)
        num_r = num_d = den = 0.0
        series: dict[str, list[float | None]] = {k: [] for k in FEATURE_KINDS}
        for r in returns:
            num_r = r + decay * num_r
            num_d = min(r, 0.0) ** 2 + decay * num_d
            den = 1.0 + decay * den
            m, dd = num_r / den, math.sqrt(num_d / den)
            series["ret"].append(m)
            series["dd_log"].append(math.log(dd) if dd > 0 else None)
            series["sortino"].append(m / dd if dd > 0 else None)
        for kind in chosen:
            names.append(f"{kind}_{h:g}")
            columns.append(series[kind])
    rows: list[list[float] | None] = []
    for i in range(len(returns)):
        row = [col[i] for col in columns]
        rows.append(None if any(v is None for v in row) else row)  # type: ignore[misc]
    return tuple(names), rows


def _spells(states: Sequence[int], k: int) -> list[float | None]:
    lengths: list[list[int]] = [[] for _ in range(k)]
    run = 1
    for i in range(1, len(states) + 1):
        if i < len(states) and states[i] == states[i - 1]:
            run += 1
            continue
        lengths[states[i - 1]].append(run)
        run = 1
    return [math.fsum(v) / len(v) if v else None for v in lengths]


def jump_regimes(
    data: MarketData,
    symbol: str,
    *,
    n_states: int = 2,
    jump_penalty: float = 50.0,
    continuous: bool = False,
    grid: int = 10,
    halflives: Sequence[float] = (5, 20, 60),
    kinds: Sequence[str] = FEATURE_KINDS,
    train_end: datetime | None = None,
    online: bool = True,
    n_init: int = 10,
    seed: int = 0,
) -> JumpRegimeResult:
    """Fit a statistical jump model on ``symbol`` and label every bar with a regime.

    ``jump_penalty`` (``λ``) trades fit for persistence: ``0`` is k-means on the features,
    larger values give fewer, longer regimes.  ``continuous=True`` fits the continuous model
    and reports state probabilities on a ``1/grid`` simplex grid.  ``kinds`` picks the feature
    families of :func:`ewm_features`: the default mixes drift (``ret``, ``sortino``) and
    downside risk (``dd_log``) as in the reference implementation, which separates bull and
    bear markets; ``kinds=("dd_log",)`` clusters on volatility alone.  See the module docstring
    for the ``online`` / ``train_end`` look-ahead rules.
    """
    if symbol not in data.symbols:
        raise ValueError(f"unknown symbol {symbol!r}")
    if isinstance(n_states, bool) or not isinstance(n_states, int) or not 2 <= n_states <= 4:
        raise ValueError("n_states must be an integer in [2, 4]")
    if not isinstance(online, bool):
        raise ValueError("online must be a bool")
    if train_end is not None and (
        not isinstance(train_end, datetime) or train_end.utcoffset() is None
    ):
        raise ValueError("train_end must be a timezone-aware datetime")
    stamps, closes = data.series(symbol, "close")
    close = [float(c) for c in closes]
    if len(close) < 3 or min(close) <= 0:
        raise ValueError(f"{symbol!r} needs >= 3 bars with positive closes")
    ret = [close[i] / close[i - 1] - 1.0 for i in range(1, len(close))]
    names, feats = ewm_features(ret, halflives, kinds)
    ts: list[datetime] = []
    rets: list[float] = []
    rows: list[list[float]] = []
    for stamp, r, row in zip(stamps[1:], ret, feats, strict=True):
        if row is not None:
            ts.append(from_ns(stamp))
            rets.append(r)
            rows.append(row)
    n_train = len(rows) if train_end is None else sum(1 for m in ts if m <= train_end)
    if n_train < 20 * n_states:
        raise ValueError(f"need at least {20 * n_states} training rows, have {n_train}")
    train = rows[:n_train]
    scaled = _standardise(train, rows)
    model = JumpModel(
        n_states, jump_penalty, continuous=continuous, grid=grid, n_init=n_init, seed=seed
    )
    model.fit(scaled[:n_train])
    assert model.labels is not None
    vols = []
    for k in range(n_states):
        members = [r for r, s in zip(rets[:n_train], model.labels, strict=True) if s == k]
        vols.append(_std(members) if len(members) > 1 else math.inf)
    order = sorted(range(n_states), key=lambda k: (vols[k], k))
    model.reorder(order)
    assert model.labels is not None
    probs = model.predict_proba(scaled, online=online)
    states = [max(range(n_states), key=p.__getitem__) for p in probs]
    columns: dict[str, list[Any]] = {"ts": ts, "ret": rets, "state": states}
    for k in range(n_states):
        columns[f"p_state_{k}"] = [p[k] for p in probs]
    labels = model.labels
    spells = _spells(labels, n_states)
    summary: dict[str, list[Any]] = {
        "state": [],
        "n_train": [],
        "share": [],
        "mean_ret": [],
        "vol": [],
        "mean_spell": [],
    }
    for k in range(n_states):
        members = [r for r, s in zip(rets[:n_train], labels, strict=True) if s == k]
        summary["state"].append(k)
        summary["n_train"].append(len(members))
        summary["share"].append(len(members) / n_train)
        summary["mean_ret"].append(math.fsum(members) / len(members) if members else None)
        summary["vol"].append(_std(members) if len(members) > 1 else None)
        summary["mean_spell"].append(spells[k])
    return JumpRegimeResult(
        Table(columns, name="jump_regimes"),
        Table(summary, name="jump_states"),
        model,
        names,
        online,
        train_end,
        n_train,
    )


def _std(values: Sequence[float]) -> float:
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))


def _standardise(train: list[list[float]], rows: list[list[float]]) -> list[list[float]]:
    """Clip to the training ``mean ± 3 std`` then scale by the clipped training moments."""
    width = len(train[0])
    lo: list[float] = []
    hi: list[float] = []
    for f in range(width):
        col = [r[f] for r in train]
        m, sd = math.fsum(col) / len(col), _std(col)
        lo.append(m - _CLIP * sd)
        hi.append(m + _CLIP * sd)
    clipped_train = [[min(max(r[f], lo[f]), hi[f]) for f in range(width)] for r in train]
    means: list[float] = []
    sds: list[float] = []
    for f in range(width):
        col = [r[f] for r in clipped_train]
        means.append(math.fsum(col) / len(col))
        sd = _std(col)
        sds.append(sd if sd > 0 else 1.0)
    return [
        [(min(max(r[f], lo[f]), hi[f]) - means[f]) / sds[f] for f in range(width)] for r in rows
    ]


__all__ = ["JumpRegimeResult", "ewm_features", "jump_regimes"]
