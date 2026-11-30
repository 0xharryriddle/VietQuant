"""Truncated path signatures and log-signatures for ML features (stdlib only).

The signature of a path ``X: [0, T] → R^d`` is the sequence of iterated integrals
``S(X)^{i₁…i_k} = ∫_{t₁<…<t_k} dX^{i₁}_{t₁} … dX^{i_k}_{t_k}`` (Chen, *Ann. Math.* 65, 1957;
Lyons, "Rough paths, signatures and the modelling of functions on streams", *Proc. ICM*, 2014,
arXiv:1405.4537).  A piecewise-linear path (points joined by straight lines, the natural
reading of a price/feature series) has the signature ``exp(Δ₁) ⊗ exp(Δ₂) ⊗ … ⊗ exp(Δ_n)`` in
the truncated tensor algebra (Chen's identity), where ``exp(Δ) = Σ_k Δ^{⊗k} / k!`` is the
signature of one straight segment.  This is exact, not an approximation.  Chevyrev and
Kormilitzin, "A primer on the signature method in machine learning", arXiv:1603.03788, is the
reference for the feature construction.

Conventions.  A level-``k`` tensor is a flat list of ``d^k`` floats; the word
``(i₁, …, i_k)`` lives at index ``Σ i_m d^{k−m}`` (``i₁`` most significant, the *earliest*
integrated coordinate).  Level 0 is the scalar ``1``.  Level 1 is the total increment,
the antisymmetric part ``½(S^{ij} − S^{ji})`` of level 2 is the Lévy area
(:func:`levy_area`); the signature is invariant to reparametrisation of time and to
translation, and satisfies the shuffle identity ``S^u S^v = Σ_{w ∈ u ⧢ v} S^w``
(:func:`shuffle_product`).

Transforms (applied in this order by :func:`signature` and friends): ``basepoint`` prepends
the origin (so the signature sees the starting level, otherwise it is translation invariant),
``lead_lag`` maps ``(x_0..x_n)`` to the ``2n+1`` points ``(x_0,x_0), (x_1,x_0), (x_1,x_1),
(x_2,x_1), …`` in dimension ``2d`` (coordinates ``lead`` then ``lag``; its Lévy area is half
the quadratic variation), ``time_aug`` appends a coordinate of uniform time in ``[0, 1]``
(makes the signature sensitive to parametrisation and injective on paths).

:func:`log_signature` is the tensor logarithm ``log S = Σ_m (−1)^{m+1} (S − 1)^{⊗m}/m`` (a Lie
element); its compact form keeps the coefficients on Lyndon words (Witt-dimension many).
Cost is ``O(n · d^depth · depth)`` per path; depth up to 4–5 with ``d ≤ 6`` is practical.
All functions are pure and non-anticipative in the sense that the signature of a prefix only
uses that prefix (use expanding or rolling windows to build causal features).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import product

Path = Sequence[Sequence[float]]
Word = tuple[int, ...]

_MAX_SIZE = 5_000_000


@dataclass(frozen=True, slots=True)
class Signature:
    """Truncated tensor-algebra element: ``levels[k]`` has ``dim**k`` entries, ``levels[0] = (1,)``.

    For a signature ``levels[0]`` is 1; for an expected signature also 1; for a log-signature
    it is 0.
    """

    dim: int
    depth: int
    levels: tuple[tuple[float, ...], ...]

    def flat(self, *, include_scalar: bool = False) -> list[float]:
        """Concatenated levels ``1..depth`` (or ``0..depth``): the feature vector."""
        start = 0 if include_scalar else 1
        return [v for level in self.levels[start:] for v in level]

    def coefficient(self, word: Sequence[int]) -> float:
        """Coefficient on ``word`` (letters in ``0..dim-1``; empty word = scalar)."""
        k = len(word)
        if k > self.depth:
            raise ValueError(f"word longer than depth {self.depth}")
        idx = 0
        for letter in word:
            if not 0 <= letter < self.dim:
                raise ValueError(f"letters must be in 0..{self.dim - 1}")
            idx = idx * self.dim + letter
        return self.levels[k][idx]


def signature_dim(dim: int, depth: int) -> int:
    """Number of signature features at levels ``1..depth``: ``Σ_k dim^k``."""
    _check_dim_depth(dim, depth)
    return sum(dim**k for k in range(1, depth + 1))


def log_signature_dim(dim: int, depth: int) -> int:
    """Dimension of the free Lie algebra truncated at ``depth`` (Witt): number of Lyndon words."""
    _check_dim_depth(dim, depth)
    total = 0
    for k in range(1, depth + 1):
        s = sum(_mobius(e) * dim ** (k // e) for e in range(1, k + 1) if k % e == 0)
        total += s // k
    return total


def _mobius(n: int) -> int:
    result, m, p = 1, n, 2
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0:
                return 0
            result = -result
        p += 1
    return -result if m > 1 else result


def _check_dim_depth(dim: int, depth: int) -> None:
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
        raise ValueError("dim must be an integer >= 1")
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError("depth must be an integer >= 1")
    if sum(dim**k for k in range(depth + 1)) > _MAX_SIZE:
        raise ValueError(f"dim={dim}, depth={depth} gives more than {_MAX_SIZE} coefficients")


def _clean_path(path: Path) -> list[list[float]]:
    pts = [[float(v) for v in p] for p in path]
    if not pts:
        raise ValueError("path must contain at least one point")
    d = len(pts[0])
    if d < 1:
        raise ValueError("path points must have at least one coordinate")
    for p in pts:
        if len(p) != d:
            raise ValueError("all path points must have the same dimension")
        if not all(math.isfinite(v) for v in p):
            raise ValueError("path must be finite")
    return pts


# --------------------------------------------------------------------------- transforms


def add_basepoint(path: Path) -> list[list[float]]:
    """Prepend the origin: the signature then encodes the starting level."""
    pts = _clean_path(path)
    return [[0.0] * len(pts[0]), *pts]


def time_augment(path: Path, times: Sequence[float] | None = None) -> list[list[float]]:
    """Append a time coordinate (uniform in ``[0, 1]`` by default, else ``times``, increasing)."""
    pts = _clean_path(path)
    n = len(pts)
    if times is None:
        ts = [i / (n - 1) if n > 1 else 0.0 for i in range(n)]
    else:
        ts = [float(t) for t in times]
        if len(ts) != n:
            raise ValueError("times must have one entry per path point")
        if any(b < a for a, b in zip(ts, ts[1:], strict=False)):
            raise ValueError("times must be non-decreasing")
    return [[*p, t] for p, t in zip(pts, ts, strict=True)]


def lead_lag(path: Path) -> list[list[float]]:
    """Lead-lag transform: ``2n+1`` points of dimension ``2d`` (lead coordinates, then lag)."""
    pts = _clean_path(path)
    out = [pts[0] + pts[0]]
    for prev, cur in zip(pts, pts[1:], strict=False):
        out.append(cur + prev)
        out.append(cur + cur)
    return out


def _transform(path: Path, basepoint: bool, ll: bool, time_aug: bool) -> list[list[float]]:
    pts = _clean_path(path)
    if basepoint:
        pts = add_basepoint(pts)
    if ll:
        pts = lead_lag(pts)
    if time_aug:
        pts = time_augment(pts)
    return pts


# ---------------------------------------------------------------------------- algebra


def _outer(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [x * y for x in a for y in b]


def _tensor_exp(delta: Sequence[float], depth: int) -> list[list[float]]:
    """Levels ``Δ^{⊗j}/j!`` for ``j = 0..depth`` of one straight segment."""
    levels: list[list[float]] = [[1.0], list(delta)]
    for j in range(2, depth + 1):
        levels.append([v / j for v in _outer(levels[-1], delta)])
    return levels


def _chen_right(s: list[list[float]], e: list[list[float]], depth: int) -> None:
    """In place ``s ← s ⊗ e`` (descending levels so lower levels are still the old ones)."""
    for k in range(depth, 0, -1):
        acc = s[k]
        for j in range(1, k + 1):
            term = _outer(s[k - j], e[j])
            acc = [a + b for a, b in zip(acc, term, strict=True)]
        s[k] = acc


def _as_signature(dim: int, depth: int, levels: list[list[float]]) -> Signature:
    return Signature(dim, depth, tuple(tuple(level) for level in levels))


def signature(
    path: Path,
    depth: int,
    *,
    basepoint: bool = False,
    lead_lag: bool = False,
    time_aug: bool = False,
) -> Signature:
    """Truncated signature (levels ``0..depth``) of the piecewise-linear path through ``path``.

    ``path`` is a list of points (each a list of ``d`` floats, in the units of the series).
    Optional transforms ``basepoint``, ``lead_lag``, ``time_aug`` are applied in that order
    (see module docstring).  A single point gives the trivial signature ``(1, 0, 0, …)``.
    Uses only the points passed (no look-ahead beyond them).
    """
    pts = _transform(path, basepoint, lead_lag, time_aug)
    d = len(pts[0])
    _check_dim_depth(d, depth)
    s: list[list[float]] = [[1.0]] + [[0.0] * d**k for k in range(1, depth + 1)]
    for prev, cur in zip(pts, pts[1:], strict=False):
        delta = [b - a for a, b in zip(prev, cur, strict=True)]
        if not any(delta):
            continue
        _chen_right(s, _tensor_exp(delta, depth), depth)
    return _as_signature(d, depth, s)


def chen(a: Signature, b: Signature) -> Signature:
    """Tensor product ``a ⊗ b`` (Chen: ``S(X * Y) = S(X) ⊗ S(Y)`` for concatenated paths)."""
    if a.dim != b.dim or a.depth != b.depth:
        raise ValueError("signatures must share dim and depth")
    out: list[list[float]] = []
    for k in range(a.depth + 1):
        acc = [0.0] * a.dim**k
        for j in range(k + 1):
            term = _outer(a.levels[j], b.levels[k - j])
            acc = [x + y for x, y in zip(acc, term, strict=True)]
        out.append(acc)
    return _as_signature(a.dim, a.depth, out)


def tensor_log(sig: Signature) -> Signature:
    """Tensor logarithm of a group-like element with scalar part 1 (the log-signature)."""
    if abs(sig.levels[0][0] - 1.0) > 1e-12:
        raise ValueError("tensor_log needs scalar part 1")
    depth, d = sig.depth, sig.dim
    x = Signature(d, depth, ((0.0,), *sig.levels[1:]))
    power = x
    out = [[0.0] * d**k for k in range(depth + 1)]
    for m in range(1, depth + 1):
        coef = (-1.0) ** (m + 1) / m
        for k in range(1, depth + 1):
            out[k] = [o + coef * v for o, v in zip(out[k], power.levels[k], strict=True)]
        if m < depth:
            power = chen(power, x)
    out[0] = [0.0]
    return _as_signature(d, depth, out)


def lyndon_words(dim: int, depth: int) -> list[Word]:
    """Lyndon words over ``0..dim-1`` of length ``≤ depth`` (Duval), ordered by length then lex."""
    _check_dim_depth(dim, depth)
    words: list[Word] = []
    w = [-1]
    while w:
        w[-1] += 1
        words.append(tuple(w))
        m = len(w)
        while len(w) < depth:
            w.append(w[len(w) - m])
        while w and w[-1] == dim - 1:
            w.pop()
    return sorted(words, key=lambda x: (len(x), x))


def log_signature(
    path: Path,
    depth: int,
    *,
    basepoint: bool = False,
    lead_lag: bool = False,
    time_aug: bool = False,
    compact: bool = True,
) -> list[float]:
    """Log-signature features of the piecewise-linear path (same transforms as :func:`signature`).

    ``compact=True`` returns the coefficients of ``log S`` on the Lyndon words of length
    ``≤ depth`` (:func:`lyndon_words` order, ``log_signature_dim`` entries, coordinates of the
    Lie element); ``compact=False`` returns the flat tensor levels ``1..depth`` of ``log S``.
    """
    sig = signature(path, depth, basepoint=basepoint, lead_lag=lead_lag, time_aug=time_aug)
    log = tensor_log(sig)
    if not compact:
        return log.flat()
    return [log.coefficient(w) for w in lyndon_words(sig.dim, depth)]


def expected_signature(paths: Sequence[Path], depth: int, **transforms: bool) -> Signature:
    """Empirical expected signature ``mean_i S(X_i)`` of a batch (Chevyrev–Lyons 2016 moment).

    All paths must have the same dimension after the transforms; lengths may differ.
    """
    if not paths:
        raise ValueError("paths must be non-empty")
    sigs = [signature(p, depth, **transforms) for p in paths]
    d = sigs[0].dim
    if any(s.dim != d for s in sigs):
        raise ValueError("all paths must have the same dimension")
    n = len(sigs)
    levels = [
        [sum(s.levels[k][i] for s in sigs) / n for i in range(d**k)] for k in range(depth + 1)
    ]
    return _as_signature(d, depth, levels)


def signature_features(
    paths: Sequence[Path], depth: int, *, log: bool = False, **transforms: bool
) -> list[list[float]]:
    """One feature row per path: signature levels ``1..depth`` (or the compact log-signature).

    Rows are ready to stack into an ML design matrix; names from :func:`signature_feature_names`.
    Each row depends only on its own path.
    """
    if log:
        return [log_signature(p, depth, **transforms) for p in paths]
    return [signature(p, depth, **transforms).flat() for p in paths]


def signature_feature_names(
    dim: int, depth: int, labels: Sequence[str] | None = None, *, log: bool = False
) -> list[str]:
    """Names such as ``"S(a,b)"`` for the columns of :func:`signature_features`."""
    names = list(labels) if labels is not None else [str(i) for i in range(dim)]
    if len(names) != dim:
        raise ValueError("labels must have one entry per coordinate")
    if log:
        words: Iterator[Word] | list[Word] = lyndon_words(dim, depth)
        prefix = "logS"
    else:
        words = (w for k in range(1, depth + 1) for w in product(range(dim), repeat=k))
        prefix = "S"
    return [f"{prefix}({','.join(names[i] for i in w)})" for w in words]


def levy_area(sig: Signature, i: int = 0, j: int = 1) -> float:
    """Signed Lévy area ``½(S^{ij} − S^{ji})`` of coordinates ``i``, ``j`` (needs depth ≥ 2)."""
    if sig.depth < 2:
        raise ValueError("levy_area needs depth >= 2")
    return 0.5 * (sig.coefficient((i, j)) - sig.coefficient((j, i)))


def shuffle_product(u: Sequence[int], v: Sequence[int]) -> list[Word]:
    """Words of the shuffle ``u ⧢ v`` (with multiplicity): ``S^u S^v = Σ_w S^w``."""
    a, b = tuple(u), tuple(v)
    if not a:
        return [b]
    if not b:
        return [a]
    return [(a[0], *w) for w in shuffle_product(a[1:], b)] + [
        (b[0], *w) for w in shuffle_product(a, b[1:])
    ]


__all__ = [
    "Signature",
    "add_basepoint",
    "chen",
    "expected_signature",
    "lead_lag",
    "levy_area",
    "log_signature",
    "log_signature_dim",
    "lyndon_words",
    "shuffle_product",
    "signature",
    "signature_dim",
    "signature_feature_names",
    "signature_features",
    "tensor_log",
    "time_augment",
]
