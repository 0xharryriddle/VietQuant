"""Entropy features of symbol sequences (López de Prado, AFML ch. 18).

Return (or volume) series are first mapped to symbols by an encoder -- :func:`encode_binary`,
:func:`encode_quantile` or :func:`encode_sigma` -- and an estimator then measures how
predictable the symbol stream is, in bits per symbol:

* :func:`plugin_entropy`: maximum-likelihood entropy rate of overlapping words (biased low for
  short messages; needs ``len(msg) >> k**word``);
* :func:`lempel_ziv_entropy`: Lempel-Ziv (LZ78 phrase count) entropy-rate estimate
  ``c log2(c) / n``;
* :func:`kontoyiannis_entropy`: Kontoyiannis' longest-match-length estimator.

Low entropy means a repetitive, compressible (predictable) series; the maximum for ``k``
equiprobable symbols is ``log2(k)``.  :func:`rolling_entropy` turns any estimator into a causal
feature.  Standard library only.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Hashable, Sequence

Out = list[float | None]


def _int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _finite(values: Sequence[float], name: str) -> list[float]:
    out = []
    for v in values:
        if v is None or isinstance(v, bool) or not math.isfinite(v):
            raise ValueError(f"{name} must contain only finite numbers")
        out.append(float(v))
    if not out:
        raise ValueError(f"{name} must not be empty")
    return out


# --------------------------------------------------------------------------- encoders


def encode_binary(values: Sequence[float]) -> list[int]:
    """1 for a positive value, 0 for a negative one; a zero repeats the previous symbol
    (0 at the start), so locked/unchanged bars do not invent information."""
    out, last = [], 0
    for v in _finite(values, "values"):
        if v > 0:
            last = 1
        elif v < 0:
            last = 0
        out.append(last)
    return out


def encode_quantile(
    values: Sequence[float], n_symbols: int = 10, *, reference: Sequence[float] | None = None
) -> list[int]:
    """Quantile encoding: symbol ``i`` for values between the ``i / n_symbols`` and
    ``(i + 1) / n_symbols`` quantiles of ``reference`` (default ``values`` itself).

    Using the series itself as reference looks ahead; pass a training sample as ``reference``
    for a causal encoding.
    """
    _int(n_symbols, "n_symbols", 2)
    data = _finite(values, "values")
    ref = sorted(_finite(reference if reference is not None else data, "reference"))
    cuts = []
    for q in range(1, n_symbols):
        pos = q / n_symbols * (len(ref) - 1)
        lo = math.floor(pos)
        hi = min(lo + 1, len(ref) - 1)
        cuts.append(ref[lo] + (pos - lo) * (ref[hi] - ref[lo]))
    return [bisect_right(cuts, v) for v in data]


def encode_sigma(
    values: Sequence[float], step: float | None = None, *, reference: Sequence[float] | None = None
) -> list[int]:
    """Sigma encoding: bins of width ``step`` (default: the standard deviation of
    ``reference``, i.e. of ``values``) starting at ``reference``'s minimum; bin ``floor((v - min) /
    step)``.  The number of symbols follows the data's range instead of being fixed."""
    data = _finite(values, "values")
    ref = _finite(reference if reference is not None else data, "reference")
    if step is None:
        mean = math.fsum(ref) / len(ref)
        step = math.sqrt(math.fsum((v - mean) ** 2 for v in ref) / len(ref))
    if not (isinstance(step, int | float) and math.isfinite(step) and step > 0):
        raise ValueError("step must be a positive number (is the reference constant?)")
    lo = min(ref)
    return [math.floor((v - lo) / step) for v in data]


# --------------------------------------------------------------------------- estimators


def plugin_entropy(msg: Sequence[Hashable], word: int = 1) -> float:
    """Plug-in (maximum-likelihood) entropy rate in bits per symbol.

    Entropy of the empirical distribution of the ``len(msg) - word + 1`` overlapping words of
    length ``word``, divided by ``word``.  Equiprobable ``k`` symbols give ``log2(k)``.
    """
    _int(word, "word", 1)
    n = len(msg)
    if n < word:
        raise ValueError(f"message of {n} symbols is shorter than word={word}")
    counts = Counter(tuple(msg[i : i + word]) for i in range(n - word + 1))
    total = n - word + 1
    h = -math.fsum(c / total * math.log2(c / total) for c in counts.values())
    return h / word


def lempel_ziv_complexity(msg: Sequence[Hashable]) -> int:
    """Number of phrases in the LZ78 incremental parsing of ``msg`` (the last, possibly
    incomplete phrase counts)."""
    seen: set[tuple[Hashable, ...]] = set()
    phrase: list[Hashable] = []
    count = 0
    for symbol in msg:
        phrase.append(symbol)
        key = tuple(phrase)
        if key not in seen:
            seen.add(key)
            count += 1
            phrase = []
    return count + (1 if phrase else 0)


def lempel_ziv_entropy(msg: Sequence[Hashable]) -> float:
    """Entropy-rate estimate ``c log2(c) / n`` bits per symbol from the LZ78 phrase count ``c``.

    Consistent for stationary ergodic sources but converges slowly (it overshoots ``log2(k)``
    for a few thousand random symbols): compare messages of equal length.  A periodic message
    tends to 0.
    """
    n = len(msg)
    if n < 2:
        raise ValueError("message needs at least 2 symbols")
    c = lempel_ziv_complexity(msg)
    return c * math.log2(c) / n


def _chars(msg: Sequence[Hashable]) -> str:
    codes: dict[Hashable, str] = {}
    return "".join(codes.setdefault(s, chr(0x100 + len(codes))) for s in msg)


def kontoyiannis_entropy(msg: Sequence[Hashable], window: int | None = None) -> float:
    """Kontoyiannis et al. (1998) match-length entropy-rate estimate in bits per symbol.

    For each position ``i`` find the longest string starting at ``i`` that also starts somewhere
    in the previous ``window`` symbols (``window=None``: since the start, over positions
    ``1..n/2``); with ``L_i`` that length plus one, the estimate is the mean of
    ``log2(i + 1) / L_i`` (``window=None``) or ``log2(window + 1) / L_i`` (AFML snippet 18.4).
    Needs long messages (hundreds of symbols); it is biased for short ones.
    """
    n = len(msg)
    if n < 4:
        raise ValueError("message needs at least 4 symbols")
    text = _chars(msg)
    if window is None:
        points = [(i, i) for i in range(1, n // 2 + 1)]
        scale = [math.log2(i + 1) for i in range(1, n // 2 + 1)]
    else:
        _int(window, "window", 1)
        w = min(window, n // 2)
        points = [(i, w) for i in range(w, n - w + 1)]
        scale = [math.log2(w + 1)] * len(points)
    total = 0.0
    for (i, back), log_term in zip(points, scale, strict=True):
        length = 0
        while length < back and i + length < n:
            if text[i : i + length + 1] in text[i - back : i + length]:
                length += 1
            else:
                break
        total += log_term / (length + 1)
    return total / len(points)


def entropy(
    msg: Sequence[Hashable], kind: str = "plugin", *, word: int = 1, window: int | None = None
) -> float:
    """Dispatch to :func:`plugin_entropy` (``word``), :func:`lempel_ziv_entropy` or
    :func:`kontoyiannis_entropy` (``window``) by ``kind`` (``"plugin"``, ``"lz"``,
    ``"kontoyiannis"``)."""
    if kind == "plugin":
        return plugin_entropy(msg, word)
    if kind == "lz":
        return lempel_ziv_entropy(msg)
    if kind == "kontoyiannis":
        return kontoyiannis_entropy(msg, window)
    raise ValueError("kind must be 'plugin', 'lz' or 'kontoyiannis'")


def rolling_entropy(
    values: Sequence[float],
    window: int,
    *,
    encoder: str = "binary",
    kind: str = "plugin",
    word: int = 1,
    n_symbols: int = 10,
    kontoyiannis_window: int | None = None,
) -> Out:
    """Causal entropy feature: the estimator on the symbols of the last ``window`` values.

    ``encoder`` is ``"binary"``, ``"quantile"`` (``n_symbols`` bins) or ``"sigma"``; the
    encoding is fitted on the window itself, so each output uses only data up to its bar.
    ``None`` for the first ``window - 1`` bars.
    """
    _int(window, "window", max(4, word))
    data = _finite(values, "values")
    if encoder not in ("binary", "quantile", "sigma"):
        raise ValueError("encoder must be 'binary', 'quantile' or 'sigma'")
    out: Out = [None] * len(data)
    for t in range(window - 1, len(data)):
        seg = data[t - window + 1 : t + 1]
        if encoder == "binary":
            msg: Sequence[Hashable] = encode_binary(seg)
        elif encoder == "quantile":
            msg = encode_quantile(seg, n_symbols)
        else:
            try:
                msg = encode_sigma(seg)
            except ValueError:  # constant window: a single symbol, zero entropy
                msg = [0] * len(seg)
        out[t] = entropy(msg, kind, word=word, window=kontoyiannis_window)
    return out
