"""Audit: labels and fractional differencing agree with independent brute-force references."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.features.fracdiff import ffd_weights, frac_diff_ffd, frac_diff_weights
from vietquant.features.labels import triple_barrier


def _binom(d: float, k: int) -> float:
    out = 1.0
    for j in range(k):
        out *= (d - j) / (j + 1)
    return out


@pytest.mark.parametrize("d", [0.2, 0.5, 0.9, 1.0, 1.4])
def test_frac_diff_weights_are_the_signed_binomial_series(d: float) -> None:
    w = frac_diff_weights(d, 12)
    assert w == pytest.approx([(-1) ** k * _binom(d, k) for k in range(12)], abs=1e-14)


def test_ffd_output_is_the_truncated_convolution() -> None:
    rng = random.Random(1)
    x = [100.0]
    for _ in range(199):
        x.append(x[-1] * math.exp(rng.gauss(0, 0.01)))
    w = ffd_weights(0.4, 1e-4)
    out = frac_diff_ffd(x, 0.4, 1e-4)
    width = len(w)
    assert all(math.isnan(v) for v in out[: width - 1])
    for t in range(width - 1, len(x)):
        assert out[t] == pytest.approx(sum(w[k] * x[t - k] for k in range(width)), rel=1e-12)


def _scan(o, h, low, c, i, tgt, pt, sl, vertical, side):
    """First-touch reference: pessimistic intrabar order, gap fills at the open."""
    n = len(c)
    px = c[i]
    up = px * (1 + (pt if side > 0 else sl) * tgt)
    dn = px * (1 - (sl if side > 0 else pt) * tgt)
    for j in range(i + 1, min(i + vertical, n - 1) + 1):
        hit_u, hit_d = h[j] >= up, low[j] <= dn
        if hit_u and o[j] >= up:
            return o[j], j
        if hit_d and o[j] <= dn:
            return o[j], j
        if hit_u and hit_d:
            return (dn if side > 0 else up), j
        if hit_u:
            return up, j
        if hit_d:
            return dn, j
    return (c[i + vertical], i + vertical) if i + vertical < n else None


@pytest.mark.parametrize("side", [1, -1])
def test_triple_barrier_matches_a_brute_force_scan(side: int) -> None:
    rng = random.Random(7)
    n = 300
    o, c, h, low = [], [], [], []
    prev = 100.0
    for _ in range(n):
        op = prev * (1 + rng.gauss(0, 0.01))
        cl = op * math.exp(rng.gauss(0, 0.015))
        o.append(op)
        c.append(cl)
        h.append(max(op, cl) * (1 + rng.random() * 0.01))
        low.append(min(op, cl) * (1 - rng.random() * 0.01))
        prev = cl
    ts = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(n)]
    table = triple_barrier(
        c, ts, target=0.02, pt_sl=(1.5, 1.0), vertical_bars=8, open=o, high=h, low=low, side=side
    )
    assert len(table) > 200
    for k in range(len(table)):
        i = ts.index(table["ts"][k])
        exit_px, j = _scan(o, h, low, c, i, 0.02, 1.5, 1.0, 8, side)
        assert table["exit_price"][k] == pytest.approx(exit_px, rel=1e-12)
        assert table["bars_held"][k] == j - i
