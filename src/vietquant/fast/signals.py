"""Vectorised target weights for the built-in strategies.

Every function maps a :class:`~vietquant.fast.panel.Panel` to weights of shape ``(T, N)``
(or ``(P, T, N)`` where a parameter is an array of ``P`` values).  Row ``t`` is the target
decided at the close of bar ``t``.  ``NaN`` means *no order*: the engine keeps the shares it
holds, exactly as the event strategies only order on a signal change or a rebalance date.
The rows equal the targets of :mod:`vietquant.backtest.strategy` (checked against
``run_backtest`` in ``tests/test_fast.py``).  Limits: rolling means use cumulative sums, so
a fast/slow SMA tie can differ from the exact-Decimal comparison by one ulp.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

from vietquant.fast._np import np
from vietquant.fast.factory import INDICATORS, indicator
from vietquant.fast.panel import Panel, rolling_mean, rolling_var, zscore


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _gross(gross: float) -> float:
    if not (math.isfinite(gross) and gross > 0):
        raise ValueError("gross must be positive and finite")
    return float(gross)


#: relative margin by which the fast mean must exceed the slow one.  ``rolling_mean`` is a running
#: sum, whose rounding noise (about 1e-12 of the price) would turn exact ties of flat or
#: tick-quantised prices into random crossovers; the event engine compares exact decimal sums.
_TIE = 1e-9


def _above(fast: Any, slow: Any) -> Any:
    """``fast > slow`` with exact ties (up to the running-sum noise) counted as not above."""
    return (fast - slow) > _TIE * np.abs(slow)


def _schedule(computable: Any, every: int) -> Any:
    """Rebalance flags: first once computable, then every ``every`` bars (like ``_Periodic``)."""
    due = np.zeros(len(computable), dtype=bool)
    since: int | None = None
    for t, ok in enumerate(computable):
        if since is not None:
            since += 1
            if since < every:
                continue
        if ok:
            due[t] = True
            since = 0
    return due


def sma_windows(fast: object, slow: object) -> tuple[int, int]:
    """Validated ``(fast, slow)`` windows of :func:`sma_crossover`."""
    fast, slow = _positive_int(fast, "fast"), _positive_int(slow, "slow")
    if fast >= slow:
        raise ValueError("fast must be smaller than slow")
    return fast, slow


def _sma_batch(
    panel: Panel, fast: Any, slow: Any, symbols: Any = None, gross: Any = 0.95
) -> dict[str, Any]:
    """Factory batch hook: the shared-rolling-mean evaluation of many window pairs."""
    levels = np.unique(gross)
    if levels.size != 1:
        raise NotImplementedError("the batched SMA grid needs one gross")
    pairs = [sma_windows(f, s) for f, s in zip(fast.tolist(), slow.tolist(), strict=True)]
    windows = np.array(pairs, dtype=np.int64)
    weights = sma_crossover_batch(panel, windows[:, 0], windows[:, 1], symbols, float(levels[0]))
    return {"weights": weights}


@indicator(
    "sma_crossover",
    inputs=("panel",),
    params={"fast": 20, "slow": 50, "symbols": None, "gross": 0.95},
    outputs=("weights",),
    static=("symbols",),
    batch=_sma_batch,
)
def sma_crossover(
    panel: Panel,
    fast: int = 20,
    slow: int = 50,
    symbols: Sequence[str] | None = None,
    gross: float = 0.95,
) -> Any:
    """Long ``gross / n`` per symbol while SMA(fast) > SMA(slow), else flat; orders on changes."""
    fast, slow = sma_windows(fast, slow)
    gross = _gross(gross)
    mask = panel.select(symbols)
    mean_fast = panel.cached(("sma", fast), lambda: rolling_mean(panel.close, fast))
    mean_slow = panel.cached(("sma", slow), lambda: rolling_mean(panel.close, slow))
    valid = np.arange(panel.shape[0]) >= slow - 1
    state = _above(mean_fast, mean_slow) & valid[:, None] & mask
    previous = np.vstack([np.zeros((1, state.shape[1]), dtype=bool), state[:-1]])
    changed = (state != previous) & valid[:, None] & mask
    return np.where(changed, np.where(state, gross / int(mask.sum()), 0.0), np.nan)


_BLOCK_ELEMENTS = 2_000_000  # elements of one (sets, T, N) temporary in the batched signal


def sma_crossover_batch(
    panel: Panel,
    fast: Any,
    slow: Any,
    symbols: Sequence[str] | None = None,
    gross: float = 0.95,
) -> Any:
    """:func:`sma_crossover` for ``P`` window pairs at once: ``(P, T, N)`` weights.

    ``fast`` and ``slow`` are length-``P`` arrays of windows that already passed
    :func:`sma_windows`.  Each window's rolling mean is computed once (and cached on the panel);
    the pairs are then compared as 2-D array operations over blocks of sets, so the result
    equals ``sma_crossover`` called set by set, element for element."""
    gross = _gross(gross)
    mask = panel.select(symbols)
    fast, slow = np.asarray(fast), np.asarray(slow)
    t_len, n = panel.shape
    weight = gross / int(mask.sum())
    means = {
        int(w): panel.cached(("sma", int(w)), lambda w=int(w): rolling_mean(panel.close, w))
        for w in np.unique(np.concatenate([fast, slow]))
    }
    bars = np.arange(t_len)
    out = np.empty((len(fast), t_len, n))
    block = max(1, _BLOCK_ELEMENTS // (t_len * n))
    for lo in range(0, len(fast), block):
        f, s = fast[lo : lo + block], slow[lo : lo + block]
        valid = (bars[None, :] >= (s - 1)[:, None])[:, :, None] & mask  # (b, T, N)
        state = (
            _above(np.stack([means[int(w)] for w in f]), np.stack([means[int(w)] for w in s]))
            & valid
        )
        previous = np.zeros_like(state)
        previous[:, 1:] = state[:, :-1]
        changed = (state != previous) & valid
        out[lo : lo + len(f)] = np.where(changed, np.where(state, weight, 0.0), np.nan)
    return out


@indicator(
    "xs_momentum",
    inputs=("panel",),
    params={
        "lookback": 126,
        "skip": 21,
        "top": 3,
        "bottom": 0,
        "rebalance_every": 21,
        "gross": 0.95,
    },
    outputs=("weights",),
)
def xs_momentum(
    panel: Panel,
    lookback: int = 126,
    skip: int = 21,
    top: int = 3,
    bottom: int = 0,
    rebalance_every: int = 21,
    gross: float = 0.95,
) -> Any:
    """Long the ``top`` (short the ``bottom``) symbols by ``close[t-skip]/close[t-lookback]-1``."""
    lookback, top = _positive_int(lookback, "lookback"), _positive_int(top, "top")
    every, gross = _positive_int(rebalance_every, "rebalance_every"), _gross(gross)
    if not (isinstance(skip, int) and 0 <= skip < lookback):
        raise ValueError("skip must satisfy 0 <= skip < lookback")
    if not (isinstance(bottom, int) and bottom >= 0):
        raise ValueError("bottom must be a nonnegative integer")
    t_len, n = panel.shape
    if top + bottom > n:
        raise ValueError(f"top + bottom = {top + bottom} exceeds the {n} symbols")
    close = panel.close
    computable = np.arange(t_len) >= lookback
    out = np.full((t_len, n), np.nan)
    leg = gross / 2 if bottom else gross
    for t in np.flatnonzero(_schedule(computable, every)):
        scores = close[t - skip] / close[t - lookback] - 1.0
        ranked = np.argsort(scores, kind="stable")  # ties by symbol order, like (score, symbol)
        row = np.zeros(n)
        row[ranked[n - top :]] = leg / top
        if bottom:
            row[ranked[:bottom]] = -leg / bottom
        out[t] = row
    return out


def _zscore_batch(panel: Panel, **arrays: Any) -> dict[str, Any]:
    """Factory batch hook: every parameter set in one call of :func:`zscore_reversion`."""
    return {"weights": zscore_reversion.func(panel, **arrays)}


@indicator(
    "zscore_reversion",
    inputs=("panel",),
    params={
        "window": 20,
        "entry": 2.0,
        "exit": 0.5,
        "symbols": None,
        "gross": 0.95,
        "long_only": False,
    },
    outputs=("weights",),
    static=("symbols", "long_only"),
    batch=_zscore_batch,
)
def zscore_reversion(
    panel: Panel,
    window: Any = 20,
    entry: Any = 2.0,
    exit: Any = 0.5,
    symbols: Sequence[str] | None = None,
    gross: Any = 0.95,
    long_only: bool = False,
) -> Any:
    """Fade z-score extremes with hysteresis; orders when the +1/0/-1 state changes.

    ``window``, ``entry``, ``exit`` and ``gross`` may be 1-D arrays of one length ``P`` (a
    parameter batch); the result is then ``(P, T, N)``.
    """
    params = [np.asarray(v) for v in (window, entry, exit, gross)]
    batched = any(p.ndim for p in params)
    sizes = {p.shape[0] for p in params if p.ndim}
    if any(p.ndim > 1 for p in params) or len(sizes) > 1:
        raise ValueError("array parameters must be 1-D and of equal length")
    p_count = sizes.pop() if sizes else 1
    win, ent, ext, gro = (np.broadcast_to(p, (p_count,)) for p in params)
    if np.any(win != np.floor(win)) or np.any(win < 2):
        raise ValueError("window must be an integer of at least 2")
    if not (np.all(np.isfinite(ent)) and np.all(np.isfinite(ext)) and np.all(ent > ext)):
        raise ValueError("require entry > exit >= 0")
    if np.any(ext < 0):
        raise ValueError("require entry > exit >= 0")
    if not (np.all(np.isfinite(gro)) and np.all(gro > 0)):
        raise ValueError("gross must be positive and finite")
    win = win.astype(np.int64)
    mask = panel.select(symbols)
    t_len, n = panel.shape
    uniq, which = np.unique(win, return_inverse=True)
    z_all = np.stack(
        [panel.cached(("z", int(w)), lambda w=w: zscore(panel.close, int(w))) for w in uniq]
    )  # (U, T, N)
    weight = (gro / int(mask.sum()))[:, None]  # (P, 1)
    state = np.zeros((p_count, n))
    out = np.full((p_count, t_len, n), np.nan)
    ent_c, ext_c = ent[:, None], ext[:, None]
    for t in range(t_len):
        z = z_all[which, t]  # (P, N)
        defined = ~np.isnan(z) & mask
        zz = np.where(defined, z, 0.0)
        short = np.zeros_like(zz, dtype=bool) if long_only else zz >= ent_c
        target = np.where(
            zz <= -ent_c,
            1.0,
            np.where(short, -1.0, np.where(np.abs(zz) <= ext_c, 0.0, state)),
        )
        target = np.where(defined, target, state)
        changed = target != state
        if changed.any():
            out[:, t] = np.where(changed, target * weight, np.nan)
        state = target
    return out if batched else out[0]


@indicator(
    "inverse_volatility",
    inputs=("panel",),
    params={"window": 60, "rebalance_every": 21, "gross": 0.95},
    outputs=("weights",),
)
def inverse_volatility(
    panel: Panel, window: int = 60, rebalance_every: int = 21, gross: float = 0.95
) -> Any:
    """Weights ``gross * (1/sigma_i) / sum(1/sigma)`` of log-return volatility over ``window``."""
    window, every, gross = (
        _positive_int(window, "window"),
        _positive_int(rebalance_every, "rebalance_every"),
        _gross(gross),
    )
    if window < 2:
        raise ValueError("window must be at least 2")
    t_len, n = panel.shape

    def build() -> Any:
        logs = np.log(panel.close)
        returns = np.vstack([np.full((1, n), np.nan), np.diff(logs, axis=0)])
        var = np.full((t_len, n), np.nan)
        var[1:] = rolling_var(returns[1:], window)  # window of returns ending at t
        return var

    var = panel.cached(("logvar", window), build)
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = np.where(var > 0, 1.0 / np.sqrt(var), 0.0)  # NaN (no window) compares False
    total = inverse.sum(axis=1)
    out = np.full((t_len, n), np.nan)
    for t in np.flatnonzero(_schedule(total > 0, every)):
        out[t] = gross * inverse[t] / total[t]
    return out


SIGNALS: dict[str, Callable[..., Any]] = {
    "sma_crossover": sma_crossover,
    "xs_momentum": xs_momentum,
    "zscore_reversion": zscore_reversion,
    "inverse_volatility": inverse_volatility,
}


def signal(name: str, panel: Panel, **params: Any) -> Any:
    """Weights of a built-in strategy by its event-engine name, or a registered indicator.

    A name in :data:`SIGNALS` calls that function.  Any other name is looked up in
    :data:`vietquant.fast.factory.INDICATORS` and evaluated with
    :meth:`~vietquant.fast.factory.Indicator.run` (list-valued parameters form a paired grid):
    an indicator whose only output is ``weights`` returns the ``(T, N)`` matrix for one set or
    ``(P, T, N)`` for several, any other returns its
    :class:`~vietquant.fast.factory.IndicatorResult`."""
    if name in SIGNALS:
        return SIGNALS[name](panel, **params)
    if name not in INDICATORS:
        known = sorted({*SIGNALS, *INDICATORS})
        raise ValueError(f"unknown signal {name!r}; choose from {known}")
    indicator_ = INDICATORS[name]
    result = indicator_.run(panel, **params)
    if indicator_.outputs == ("weights",):
        return result.weights[0] if result.n_sets == 1 else result.weights
    return result
