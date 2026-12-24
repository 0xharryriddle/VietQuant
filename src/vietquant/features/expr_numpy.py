"""NumPy kernels of the expression engine; they return the numbers of ``expr_kernels``.

Imported lazily by :mod:`vietquant.features.expr` for ``engine="numpy"`` (extra
``vietquant[fast]``).
Rolling operators view each series through ``sliding_window_view`` over a NaN-padded copy, so a
window is a row of an ``(T, w)`` matrix; rows are processed in blocks to bound memory.  Missing
values (NaN, ``+-inf``) are masked exactly as the stdlib kernels skip them.
"""

from __future__ import annotations

from typing import Any

_BLOCK_ELEMENTS = 4_000_000
STD_ATOL = 2e-5


def load_numpy() -> Any:
    try:
        import numpy
    except ModuleNotFoundError:
        from vietquant.distribution import extra_install_command

        raise ModuleNotFoundError(
            f"engine='numpy' needs numpy; {extra_install_command('fast')}", name="numpy"
        ) from None
    return numpy


# ------------------------------------------------------------------ elementwise
def elementwise(np: Any, op: str, args: list[Any]) -> Any:
    with np.errstate(all="ignore"):
        if op == "Add":
            return args[0] + args[1]
        if op == "Sub":
            return args[0] - args[1]
        if op == "Mul":
            return args[0] * args[1]
        if op == "Div":
            return np.divide(args[0], args[1])
        if op == "Power":
            return np.power(args[0], args[1])
        if op == "Greater":
            return np.maximum(args[0], args[1])
        if op == "Less":
            return np.minimum(args[0], args[1])
        if op == "Neg":
            return -args[0]
        if op == "Abs":
            return np.abs(args[0])
        if op == "Sign":
            return np.sign(args[0])
        if op == "Log":
            return np.log(args[0])
        if op == "Not":
            return (~_truth(np, args[0])).astype(np.float64)
        if op in _COMPARE:
            return getattr(np, _COMPARE[op])(args[0], args[1]).astype(np.float64)
        if op == "And":
            return (_truth(np, args[0]) & _truth(np, args[1])).astype(np.float64)
        if op == "Or":
            return (_truth(np, args[0]) | _truth(np, args[1])).astype(np.float64)
        if op == "If":
            return np.where(_truth(np, args[0]), args[1], args[2])
        if op == "Mask":
            return np.where(_truth(np, args[1]), args[0], np.nan)
    raise AssertionError(op)  # pragma: no cover


_COMPARE = {
    "Gt": "greater",
    "Ge": "greater_equal",
    "Lt": "less",
    "Le": "less_equal",
    "Eq": "equal",
    "Ne": "not_equal",
}


def _truth(np: Any, x: Any) -> Any:
    return (x == x) & (x != 0.0)


def shift(np: Any, x: Any, k: int) -> Any:
    """``Ref(x, k)``."""
    n = len(x)
    if k == 0:
        return x.copy()
    out = np.full(n, np.nan)
    if k > 0:
        if k < n:
            out[k:] = x[: n - k]
    elif -k < n:
        out[: n + k] = x[-k:]
    return out


# ------------------------------------------------------------------ rolling
def rolling(np: Any, x: Any, w: int, op: str, q: float = 0.0) -> Any:
    """Rolling ``op`` of ``x`` (``w == 0``: expanding)."""
    n = len(x)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    width = n if w == 0 else min(w, n)
    padded = np.concatenate([np.full(width - 1, np.nan), np.asarray(x, dtype=np.float64)])
    view = np.lib.stride_tricks.sliding_window_view(padded, width)
    block = max(1, _BLOCK_ELEMENTS // width)
    with np.errstate(all="ignore"):
        for s in range(0, n, block):
            e = min(n, s + block)
            win = view[s:e]
            out[s:e] = _KERNELS[op](np, win, np.isfinite(win), np.arange(s, e), width, q)
    return out


def rolling_pair(np: Any, x: Any, y: Any, w: int, op: str) -> Any:
    n = len(x)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    width = n if w == 0 else min(w, n)
    pad = np.full(width - 1, np.nan)
    vx = np.lib.stride_tricks.sliding_window_view(np.concatenate([pad, x]), width)
    vy = np.lib.stride_tricks.sliding_window_view(np.concatenate([pad, y]), width)
    block = max(1, _BLOCK_ELEMENTS // width)
    with np.errstate(all="ignore"):
        for s in range(0, n, block):
            e = min(n, s + block)
            wx, wy = vx[s:e], vy[s:e]
            m = np.isfinite(wx) & np.isfinite(wy)
            cnt = m.sum(axis=1)
            cf = cnt.astype(np.float64)
            zx, zy = np.where(m, wx, 0.0), np.where(m, wy, 0.0)
            mx, my = zx.sum(axis=1) / cf, zy.sum(axis=1) / cf
            dx = np.where(m, wx - mx[:, None], 0.0)
            dy = np.where(m, wy - my[:, None], 0.0)
            sxy = (dx * dy).sum(axis=1)
            if op == "Cov":
                res = sxy / (cf - 1)
            else:
                sxx, syy = (dx * dx).sum(axis=1), (dy * dy).sum(axis=1)
                res = np.divide(sxy, np.sqrt(sxx * syy))
            out[s:e] = np.where(cnt >= 2, res, np.nan)
    return out


def flat_guard(np: Any, result: Any, inputs: list[Any], w: int) -> Any:
    """NaN where any input's rolling std is within ``2e-5`` of 0."""
    mask = np.zeros(len(result), dtype=bool)
    for x in inputs:
        mask |= np.abs(rolling(np, x, w, "Std")) <= STD_ATOL
    return np.where(mask, np.nan, result)


def _stats(np: Any, win: Any, m: Any) -> tuple[Any, Any, Any, Any]:
    cnt = m.sum(axis=1)
    cf = cnt.astype(np.float64)
    z = np.where(m, win, 0.0)
    return cnt, cf, z, z.sum(axis=1) / cf


def _deviations(np: Any, win: Any, m: Any, mean: Any) -> Any:
    return np.where(m, win - mean[:, None], 0.0)


def _k_sum(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt = m.sum(axis=1)
    return np.where(cnt > 0, np.where(m, win, 0.0).sum(axis=1), np.nan)


def _k_mean(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt, _, _, mean = _stats(np, win, m)
    return np.where(cnt > 0, mean, np.nan)


def _k_var(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt, cf, _, mean = _stats(np, win, m)
    d = _deviations(np, win, m, mean)
    return np.where(cnt >= 2, (d * d).sum(axis=1) / (cf - 1), np.nan)


def _k_std(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    return np.sqrt(_k_var(np, win, m, idx, w, q))


def _flat(np: Any, win: Any, m: Any) -> Any:
    return np.where(m, win, -np.inf).max(axis=1) == np.where(m, win, np.inf).min(axis=1)


def _k_skew(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt, cf, _, mean = _stats(np, win, m)
    d = _deviations(np, win, m, mean)
    m2 = (d * d).sum(axis=1) / cf
    m3 = (d * d * d).sum(axis=1) / cf
    res = np.sqrt(cf * (cf - 1)) / (cf - 2) * m3 / m2**1.5
    return np.where((cnt >= 3) & ~_flat(np, win, m), res, np.nan)


def _k_kurt(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt, cf, _, mean = _stats(np, win, m)
    d = _deviations(np, win, m, mean)
    d2 = d * d
    m2 = d2.sum(axis=1) / cf
    m4 = (d2 * d2).sum(axis=1) / cf
    g2 = m4 / (m2 * m2) - 3.0
    res = (cf - 1) / ((cf - 2) * (cf - 3)) * ((cf + 1) * g2 + 6.0)
    return np.where((cnt >= 4) & ~_flat(np, win, m), res, np.nan)


def _k_max(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt = m.sum(axis=1)
    return np.where(cnt > 0, np.where(m, win, -np.inf).max(axis=1), np.nan)


def _k_min(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt = m.sum(axis=1)
    return np.where(cnt > 0, np.where(m, win, np.inf).min(axis=1), np.nan)


def _k_count(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt = m.sum(axis=1)
    return np.where(cnt > 0, cnt.astype(np.float64), np.nan)


def _k_mad(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt, cf, _, mean = _stats(np, win, m)
    d = np.abs(_deviations(np, win, m, mean))
    return np.where(cnt > 0, d.sum(axis=1) / cf, np.nan)


def _k_quantile(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt = m.sum(axis=1)
    srt = np.sort(np.where(m, win, np.inf), axis=1)
    pos = q * (np.maximum(cnt, 1) - 1)
    lo = pos.astype(np.int64)
    frac = pos - lo
    v_lo = np.take_along_axis(srt, lo[:, None], axis=1)[:, 0]
    v_hi = np.take_along_axis(srt, np.minimum(lo + 1, w - 1)[:, None], axis=1)[:, 0]
    res = np.where(frac == 0, v_lo, v_lo + (v_hi - v_lo) * frac)
    return np.where(cnt > 0, res, np.nan)


def _k_wma(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt = m.sum(axis=1)
    cf = cnt.astype(np.float64)
    pos = np.cumsum(m, axis=1)
    num = (pos * np.where(m, win, 0.0)).sum(axis=1)
    return np.where(cnt > 0, num / (cf * (cf + 1) / 2), np.nan)


def _k_idxmax(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt = m.sum(axis=1)
    pad = w - np.minimum(w, idx + 1)
    pos = np.where(m, win, -np.inf).argmax(axis=1) + 1 - pad
    return np.where(cnt > 0, pos.astype(np.float64), np.nan)


def _k_idxmin(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt = m.sum(axis=1)
    pad = w - np.minimum(w, idx + 1)
    pos = np.where(m, win, np.inf).argmin(axis=1) + 1 - pad
    return np.where(cnt > 0, pos.astype(np.float64), np.nan)


def _k_rank(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt = m.sum(axis=1)
    cur = win[:, -1]
    less_n = (m & (win < cur[:, None])).sum(axis=1)
    equal = (m & (win == cur[:, None])).sum(axis=1)
    res = (less_n + (equal + 1) / 2) / cnt
    return np.where(np.isfinite(cur), res, np.nan)


def _regress(np: Any, win: Any, m: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Finite values regressed on their column in the window (a missing value keeps its slot)."""
    cnt = m.sum(axis=1)
    cf = cnt.astype(np.float64)
    pos = np.arange(win.shape[1], dtype=np.float64)
    xm = np.where(m, pos, 0.0).sum(axis=1) / cf
    ym = np.where(m, win, 0.0).sum(axis=1) / cf
    dx = np.where(m, pos - xm[:, None], 0.0)
    dy = np.where(m, win - ym[:, None], 0.0)
    return cnt, xm, ym, (dx * dx).sum(axis=1), (dx * dy).sum(axis=1), (dy * dy).sum(axis=1)


def _k_slope(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt, _, _, sxx, sxy, _ = _regress(np, win, m)
    return np.where(cnt >= 2, sxy / sxx, np.nan)


def _k_rsquare(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt, _, _, sxx, sxy, syy = _regress(np, win, m)
    return np.where(cnt >= 2, np.divide(sxy * sxy, sxx * syy), np.nan)


def _k_resi(np: Any, win: Any, m: Any, idx: Any, w: int, q: float) -> Any:
    cnt, xm, ym, sxx, sxy, _ = _regress(np, win, m)
    cur = win[:, -1]
    fitted = ym + sxy / sxx * (win.shape[1] - 1 - xm)
    return np.where((cnt >= 2) & np.isfinite(cur), cur - fitted, np.nan)


_KERNELS: dict[str, Any] = {
    "Sum": _k_sum,
    "Mean": _k_mean,
    "Var": _k_var,
    "Std": _k_std,
    "Skew": _k_skew,
    "Kurt": _k_kurt,
    "Max": _k_max,
    "Min": _k_min,
    "Count": _k_count,
    "Mad": _k_mad,
    "Quantile": _k_quantile,
    "Med": _k_quantile,
    "WMA": _k_wma,
    "IdxMax": _k_idxmax,
    "IdxMin": _k_idxmin,
    "Rank": _k_rank,
    "Slope": _k_slope,
    "Rsquare": _k_rsquare,
    "Resi": _k_resi,
}
NUMPY_ROLLING = frozenset(_KERNELS)
