"""Trade-level analysis: R-multiples, MAE/MFE, indicators at entry, and honest binned tests.

Causality contract
------------------
* Orders are filled on the bar whose close time stamps the fill, so the **entry bar** is the bar
  stamped ``entry_ts``.  Every ``<name>_entry`` indicator value and the entry risk are read from
  the **closed bar before the entry bar** (index ``i - 1``), the last information a decision for
  the entry could have used.  They never include the entry bar itself.
* MAE/MFE look at bar highs/lows from the entry bar up to the bar *before* the exit fill (a
  market exit fills at the exit bar's open, so that bar's range is not part of the trade), plus
  the entry and exit prices themselves.

Many indicator/outcome pairs tested together will always produce "significant" bins by chance
(data snooping).  :func:`binned_analysis` therefore reports Benjamini-Hochberg-adjusted
significance and :func:`snooping_experiment` demonstrates the effect on pure noise.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vietquant.core.domain import to_ns
from vietquant.data.bars import MarketData
from vietquant.features import indicators as ind
from vietquant.features.panel import FeatureSpec, average_ranks, compute_features
from vietquant.stats import benjamini_hochberg, bootstrap_ci, bootstrap_pvalue, t_sf
from vietquant.tables import Table

__all__ = [
    "binned_analysis",
    "correlation_report",
    "heatmap_analysis",
    "snooping_experiment",
    "trade_analysis",
]

_NAN = float("nan")
_PCT_PREFIX = "percentile:"


# --------------------------------------------------------------------------- trade analysis


def trade_analysis(
    run: Any, *, risk: str = "atr:14", indicators: Mapping[str, str] | None = None
) -> Table:
    """One row per closed round trip with R-multiple, MAE/MFE and indicators at entry.

    ``run`` is a :class:`vietquant.lab.BacktestRun` (needs ``.tables()``, ``.instruments`` and
    ``.data``).  Columns: ``trade_id, symbol, entry_ts, exit_ts, side, return, pnl,
    holding_bars, r_multiple, mae, mfe, mae_r, mfe_r, quantity, entry_price, exit_price, risk``
    followed by one ``<name>_entry`` column per indicator.

    * ``risk`` is the per-unit price risk measured at the closed bar before entry:
      ``"atr:N"`` (Wilder ATR), ``"vol:N"`` (entry price x per-bar std of the last ``N`` log
      returns) or ``"pct:x"`` (a fixed fraction ``x`` of the entry price).
    * ``r_multiple`` = ``pnl`` (after fees) / (risk x quantity x multiplier).
    * ``mae`` / ``mfe`` are the maximum adverse / favourable excursion as non-negative fractions
      of the entry price, direction-aware; ``mae_r`` / ``mfe_r`` express them in units of risk.
    * ``indicators`` maps a column name to a :mod:`vietquant.features` spec string such as
      ``"efficiency_ratio:20"``; ``"percentile:<window>:<spec>"`` gives the causal rolling
      percentile rank (share of the trailing window <= the value) of that indicator.

    Entries without enough history (warm-up) yield ``None`` for the affected columns.
    """
    data = getattr(run, "data", None)
    if not isinstance(data, MarketData):
        raise ValueError("run must expose its market data as `run.data`")
    risk_kind, risk_param = _parse_risk(risk)
    columns = _indicator_series(data, indicators or {})
    trades = run.tables()["trades"]
    instruments = run.instruments

    series: dict[str, dict[str, Any]] = {}

    def bars(symbol: str) -> dict[str, Any]:
        if symbol not in series:
            if symbol not in data.symbols:
                raise ValueError(f"trade symbol {symbol!r} is not in the run's data")
            ts, _ = data.series(symbol, "close")
            cols = {f: [float(v) for v in data.series(symbol, f)[1]] for f in ("high", "low")}
            cols["close"] = [float(v) for v in data.series(symbol, "close")[1]]
            series[symbol] = {"ts": ts, **cols, "risk": _risk_series(risk_kind, risk_param, cols)}
        return series[symbol]

    out: dict[str, list[object]] = {
        k: []
        for k in (
            "trade_id symbol entry_ts exit_ts side return pnl holding_bars r_multiple mae mfe "
            "mae_r mfe_r quantity entry_price exit_price risk"
        ).split()
    }
    for name, _ in columns:
        out[f"{name}_entry"] = []
    for k, row in enumerate(trades.rows()):
        symbol = str(row["symbol"])
        b = bars(symbol)
        ts = b["ts"]
        i = bisect_right(ts, to_ns(row["entry_ts"])) - 1  # type: ignore[arg-type]
        j = bisect_right(ts, to_ns(row["exit_ts"])) - 1  # type: ignore[arg-type]
        if i < 0 or j < i:
            raise ValueError(f"trade {k}: fills do not align with the bars of {symbol!r}")
        entry = float(row["entry_price"])  # type: ignore[arg-type]
        exit_ = float(row["exit_price"])  # type: ignore[arg-type]
        qty = float(row["quantity"])  # type: ignore[arg-type]
        pnl = float(row["pnl"])  # type: ignore[arg-type]
        sign = 1.0 if row["direction"] == "long" else -1.0
        multiplier = float(instruments[symbol].multiplier) if symbol in instruments else 1.0
        highs = [entry, exit_, *b["high"][i:j]]
        lows = [entry, exit_, *b["low"][i:j]]
        up = max(highs) / entry - 1.0
        down = 1.0 - min(lows) / entry
        mfe, mae = (up, down) if sign > 0 else (down, up)
        unit = b["risk"][i - 1] if i >= 1 else None
        if unit is not None and unit > 0.0:
            r_mult = pnl / (unit * qty * multiplier)
            mae_r, mfe_r = mae * entry / unit, mfe * entry / unit
        else:
            r_mult, mae_r, mfe_r = None, None, None
        values = {
            "trade_id": k,
            "symbol": symbol,
            "entry_ts": row["entry_ts"],
            "exit_ts": row["exit_ts"],
            "side": row["direction"],
            "return": row["return"],
            "pnl": pnl,
            "holding_bars": j - i,
            "r_multiple": r_mult,
            "mae": mae,
            "mfe": mfe,
            "mae_r": mae_r,
            "mfe_r": mfe_r,
            "quantity": qty,
            "entry_price": entry,
            "exit_price": exit_,
            "risk": unit,
        }
        for key, value in values.items():
            out[key].append(value)
        for name, getter in columns:
            out[f"{name}_entry"].append(getter(symbol, i - 1) if i >= 1 else None)
    return Table(out, name="trade_analysis")


def _parse_risk(spec: str) -> tuple[str, float]:
    kind, _, arg = str(spec).partition(":")
    try:
        param = float(arg)
    except ValueError:
        param = _NAN
    if kind in ("atr", "vol"):
        if not (param >= 2.0 if kind == "vol" else param >= 1.0) or param != int(param):
            raise ValueError(f"risk {spec!r}: window must be an integer (>=1 for atr, >=2 for vol)")
    elif kind == "pct":
        if not 0.0 < param < 1.0:
            raise ValueError(f"risk {spec!r}: fraction must be in (0, 1)")
    else:
        raise ValueError(f"risk must be 'atr:N', 'vol:N' or 'pct:x', got {spec!r}")
    return kind, param


def _risk_series(kind: str, param: float, cols: Mapping[str, list[float]]) -> list[float | None]:
    close = cols["close"]
    if kind == "atr":
        return ind.atr(cols["high"], cols["low"], close, int(param))
    if kind == "vol":
        per_bar = ind.realized_volatility(close, int(param), 1)
        return [None if s is None else s * c for s, c in zip(per_bar, close, strict=True)]
    return [param * c for c in close]


Getter = Callable[[str, int], float | None]


def _indicator_series(data: MarketData, indicators: Mapping[str, str]) -> list[tuple[str, Getter]]:
    """``(column name, getter(symbol, bar_index))`` per requested indicator output."""
    getters: list[tuple[str, Getter]] = []
    for name, text in indicators.items():
        if not isinstance(name, str) or not name:
            raise ValueError("indicator names must be non-empty strings")
        window = 0
        text = str(text)
        if text.startswith(_PCT_PREFIX):
            parts = text.split(":", 2)
            if len(parts) != 3:
                raise ValueError(f"{text!r}: use 'percentile:<window>:<indicator spec>'")
            try:
                window = int(parts[1])
            except ValueError:
                window = 0
            if window < 2:
                raise ValueError(f"{text!r}: percentile window must be an integer >= 2")
            text = parts[2]
        spec = FeatureSpec.parse(text)
        panel = compute_features(data, [spec], horizons=(1,))
        by_symbol: dict[str, list[list[float | None]]] = {}
        cols = [panel[c] for c in spec.columns]
        for r, symbol in enumerate(panel["symbol"]):
            by_symbol.setdefault(str(symbol), [[] for _ in cols])
            for c, col in enumerate(cols):
                by_symbol[str(symbol)][c].append(col[r])  # type: ignore[arg-type]
        for c, column in enumerate(spec.columns):
            suffix = column[len(spec.name) + 1 :] if column != spec.name else ""
            label = f"{name}_{suffix}" if suffix else name

            def getter(
                symbol: str, i: int, c: int = c, w: int = window, store: Any = by_symbol
            ) -> float | None:
                values = store[symbol][c]
                return _rolling_rank(values, i, w) if w else values[i]

            getters.append((label, getter))
    return getters


def _rolling_rank(values: Sequence[float | None], i: int, window: int) -> float | None:
    """Share of the trailing ``window`` values (ending at ``i``) that are <= ``values[i]``."""
    if i + 1 < window:
        return None
    chunk = values[i + 1 - window : i + 1]
    current = chunk[-1]
    if current is None or any(v is None for v in chunk):
        return None
    return sum(1 for v in chunk if v <= current) / window  # type: ignore[operator]


# --------------------------------------------------------------------------- association


def _pairs(table: Table, x: str, y: str) -> tuple[list[float], list[float]]:
    for column in (x, y):
        if column not in table:
            raise ValueError(f"unknown column {column!r}; columns: {', '.join(table.columns)}")
    xs: list[float] = []
    ys: list[float] = []
    for a, b in zip(table[x], table[y], strict=True):
        if _finite(a) and _finite(b):
            xs.append(float(a))  # type: ignore[arg-type]
            ys.append(float(b))  # type: ignore[arg-type]
    return xs, ys


def _finite(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True))
    sxx = math.fsum((a - mx) ** 2 for a in xs)
    syy = math.fsum((b - my) ** 2 for b in ys)
    if sxx <= 0.0 or syy <= 0.0:
        return _NAN
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def _corr_p(r: float, n: int) -> float:
    if math.isnan(r):
        return _NAN
    if abs(r) >= 1.0:
        return 0.0
    return min(1.0, 2.0 * t_sf(abs(r) * math.sqrt((n - 2) / (1.0 - r * r)), n - 2))


def correlation_report(table: Table, x: str, y: str) -> dict[str, float | int]:
    """Pearson and Spearman correlation of two columns (rows with a missing value dropped).

    Returns ``pearson, spearman, n, p_value`` (two-sided t-test of the Pearson coefficient,
    ``n - 2`` degrees of freedom) and ``spearman_p_value``.  A constant column gives ``nan``.
    Correlation is *not enough*: it ignores whether a threshold on ``x`` is tradable, so follow
    up with :func:`binned_analysis`.
    """
    xs, ys = _pairs(table, x, y)
    n = len(xs)
    if n < 3:
        raise ValueError(f"need at least 3 complete rows to correlate {x!r} and {y!r}, got {n}")
    pearson = _pearson(xs, ys)
    spearman = _pearson(average_ranks(xs), average_ranks(ys))
    return {
        "pearson": pearson,
        "spearman": spearman,
        "n": n,
        "p_value": _corr_p(pearson, n),
        "spearman_p_value": _corr_p(spearman, n),
    }


def _edges(values: Sequence[float], bins: int, method: str) -> list[float]:
    """Ascending, strictly increasing bin edges (duplicate quantiles collapse into one bin)."""
    ordered = sorted(values)
    lo, hi = ordered[0], ordered[-1]
    if method == "uniform":
        edges = [lo + (hi - lo) * k / bins for k in range(bins + 1)]
    else:
        edges = []
        for k in range(bins + 1):
            pos = (len(ordered) - 1) * k / bins
            a = int(pos)
            b = min(a + 1, len(ordered) - 1)
            edges.append(ordered[a] + (ordered[b] - ordered[a]) * (pos - a))
    edges[0], edges[-1] = lo, hi
    unique = [edges[0]]
    for e in edges[1:]:
        if e > unique[-1]:
            unique.append(e)
    return unique if len(unique) > 1 else [lo, lo]


def _bin_of(value: float, edges: Sequence[float]) -> int:
    """Bin index for half-open ``[e_k, e_{k+1})`` bins; the last bin includes its upper edge."""
    k = bisect_right(edges, value) - 1
    return max(0, min(k, len(edges) - 2))


def _check_bins(bins: int, method: str) -> None:
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValueError(f"bins must be an integer >= 2, got {bins!r}")
    if method not in ("quantile", "uniform"):
        raise ValueError(f"method must be 'quantile' or 'uniform', got {method!r}")


def binned_analysis(
    table: Table,
    x: str,
    y: str,
    *,
    bins: int = 5,
    method: str = "quantile",
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Table:
    """Mean of ``y`` per bin of ``x`` with bootstrap CIs and multiple-testing control.

    Columns: ``bin, lo, hi, n, mean, ci_low, ci_high, p_value, significant_bh``.  ``lo``/``hi``
    are the bin edges (bins are ``[lo, hi)``, the last one closed).  ``ci_*`` is the percentile
    bootstrap ``1 - alpha`` interval of the mean; ``p_value`` the two-sided bootstrap test of
    ``mean == 0``; ``significant_bh`` applies Benjamini-Hochberg at level ``alpha`` across the
    bins, so scanning many bins does not manufacture discoveries.  Quantile bins with tied
    edges collapse, so fewer than ``bins`` rows may be returned.  Bins with fewer than two
    observations have ``nan`` CIs/p-values and are never significant.
    """
    _check_bins(bins, method)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    xs, ys = _pairs(table, x, y)
    if len(xs) < bins:
        raise ValueError(f"need at least {bins} complete rows, got {len(xs)}")
    edges = _edges(xs, bins, method)
    groups: list[list[float]] = [[] for _ in range(len(edges) - 1)]
    for a, b in zip(xs, ys, strict=True):
        groups[_bin_of(a, edges)].append(b)
    rows: list[dict[str, object]] = []
    pvalues: list[float] = []
    testable: list[int] = []
    for k, group in enumerate(groups):
        n = len(group)
        row: dict[str, object] = {
            "bin": k,
            "lo": edges[k],
            "hi": edges[k + 1],
            "n": n,
            "mean": math.fsum(group) / n if n else _NAN,
            "ci_low": _NAN,
            "ci_high": _NAN,
            "p_value": _NAN,
            "significant_bh": False,
        }
        if n >= 2:
            row["ci_low"], row["ci_high"] = bootstrap_ci(
                group, "mean", n_boot=n_boot, alpha=alpha, seed=seed + k
            )
            row["p_value"] = bootstrap_pvalue(
                group, null=0.0, statistic="mean", n_boot=n_boot, seed=seed + k
            )
            testable.append(k)
            pvalues.append(float(row["p_value"]))  # type: ignore[arg-type]
        rows.append(row)
    if pvalues:
        for k, keep in zip(testable, benjamini_hochberg(pvalues, alpha), strict=True):
            rows[k]["significant_bh"] = bool(keep)
    return Table.from_rows(
        rows,
        ["bin", "lo", "hi", "n", "mean", "ci_low", "ci_high", "p_value", "significant_bh"],
        name="binned_analysis",
    )


def heatmap_analysis(
    table: Table,
    x: str,
    y: str,
    z: str,
    *,
    bins: tuple[int, int] = (4, 4),
    min_count: int = 5,
    method: str = "quantile",
) -> Table:
    """Mean of ``z`` over a 2-D grid of ``x`` x ``y`` quantile bins.

    Columns: ``x_bin, y_bin, x_lo, x_hi, y_lo, y_hi, n, mean``.  Every grid cell is listed;
    ``mean`` is ``None`` for cells with fewer than ``min_count`` observations so sparse cells
    cannot masquerade as findings.
    """
    if len(bins) != 2:
        raise ValueError("bins must be a pair (x_bins, y_bins)")
    _check_bins(bins[0], method)
    _check_bins(bins[1], method)
    if isinstance(min_count, bool) or not isinstance(min_count, int) or min_count < 1:
        raise ValueError("min_count must be an integer >= 1")
    for column in (x, y, z):
        if column not in table:
            raise ValueError(f"unknown column {column!r}; columns: {', '.join(table.columns)}")
    triples = [
        (float(a), float(b), float(c))  # type: ignore[arg-type]
        for a, b, c in zip(table[x], table[y], table[z], strict=True)
        if _finite(a) and _finite(b) and _finite(c)
    ]
    if len(triples) < max(bins):
        raise ValueError(f"need at least {max(bins)} complete rows, got {len(triples)}")
    x_edges = _edges([t[0] for t in triples], bins[0], method)
    y_edges = _edges([t[1] for t in triples], bins[1], method)
    cells: dict[tuple[int, int], list[float]] = {}
    for a, b, c in triples:
        cells.setdefault((_bin_of(a, x_edges), _bin_of(b, y_edges)), []).append(c)
    rows = []
    for i in range(len(x_edges) - 1):
        for j in range(len(y_edges) - 1):
            values = cells.get((i, j), [])
            rows.append(
                {
                    "x_bin": i,
                    "y_bin": j,
                    "x_lo": x_edges[i],
                    "x_hi": x_edges[i + 1],
                    "y_lo": y_edges[j],
                    "y_hi": y_edges[j + 1],
                    "n": len(values),
                    "mean": math.fsum(values) / len(values) if len(values) >= min_count else None,
                }
            )
    return Table.from_rows(
        rows,
        ["x_bin", "y_bin", "x_lo", "x_hi", "y_lo", "y_hi", "n", "mean"],
        name="heatmap_analysis",
    )


# --------------------------------------------------------------------------- data snooping


def snooping_experiment(
    n_bins: int = 50,
    n_trials: int = 200,
    n_obs: int = 500,
    seed: int = 0,
    *,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Show that scanning many random bins on pure noise "discovers" edges, and BH tames it.

    Each trial draws ``n_obs`` standard-normal outcomes (true mean 0, nothing to find) and
    tests ``n_bins`` random subsets of ``n_obs // 5`` observations ("bins" of a useless
    indicator) with a two-sided t-test of mean 0.  Returns:

    * ``false_positive_rate``: share of individual tests with ``p < alpha`` (about ``alpha``);
    * ``raw_any_rate``: share of trials where *some* bin looked significant uncorrected
      (about ``1 - (1 - alpha) ** n_bins``);
    * ``bh_any_rate``: the same after Benjamini-Hochberg (about ``alpha`` or less);
    * ``raw_mean_discoveries`` / ``bh_mean_discoveries``: average "significant" bins per trial.
    """
    for name, value in (("n_bins", n_bins), ("n_trials", n_trials), ("n_obs", n_obs)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    size = n_obs // 5
    if size < 3:
        raise ValueError("n_obs must be at least 15")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    rng = random.Random(seed)
    indices = list(range(n_obs))
    raw_hits = raw_any = bh_hits = bh_any = 0
    for _ in range(n_trials):
        y = [rng.gauss(0.0, 1.0) for _ in range(n_obs)]
        pvalues = []
        for _ in range(n_bins):
            sample = [y[i] for i in rng.sample(indices, size)]
            mean = math.fsum(sample) / size
            var = math.fsum((v - mean) ** 2 for v in sample) / (size - 1)
            t = mean / math.sqrt(var / size) if var > 0 else 0.0
            pvalues.append(min(1.0, 2.0 * t_sf(abs(t), size - 1)))
        raw = sum(p < alpha for p in pvalues)
        bh = sum(benjamini_hochberg(pvalues, alpha))
        raw_hits += raw
        bh_hits += bh
        raw_any += raw > 0
        bh_any += bh > 0
    return {
        "n_bins": n_bins,
        "n_trials": n_trials,
        "n_obs": n_obs,
        "alpha": alpha,
        "false_positive_rate": raw_hits / (n_trials * n_bins),
        "raw_any_rate": raw_any / n_trials,
        "bh_any_rate": bh_any / n_trials,
        "raw_mean_discoveries": raw_hits / n_trials,
        "bh_mean_discoveries": bh_hits / n_trials,
    }
