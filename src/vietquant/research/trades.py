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
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, tzinfo
from typing import Any

from vietquant.analytics import equity_from_returns, max_drawdown
from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData
from vietquant.features import indicators as ind
from vietquant.features.panel import FeatureSpec, average_ranks, compute_features
from vietquant.stats import benjamini_hochberg, bootstrap_ci, bootstrap_pvalue, t_sf
from vietquant.tables import Table

__all__ = [
    "binned_analysis",
    "correlation_report",
    "edge_scan",
    "expectancy",
    "heatmap_analysis",
    "rule_significance",
    "shuffle_trades",
    "snooping_experiment",
    "trade_analysis",
    "trade_breakdown",
]

_NAN = float("nan")
_PCT_PREFIX = "percentile:"


# --------------------------------------------------------------------------- trade analysis


def trade_analysis(
    run: Any, *, risk: str = "atr:14", indicators: Mapping[str, str] | None = None
) -> Table:
    """One row per closed round trip with R-multiple, MAE/MFE and indicators at entry.

    ``run`` is a :class:`vietquant.lab.BacktestRun` (needs ``.result``, ``.instruments`` and
    ``.data``); the trades are those of ``run.tables()["trades"]``.  Columns: ``trade_id,
    symbol, entry_ts, exit_ts, side, return, pnl, holding_bars, r_multiple, mae, mfe, mae_r,
    mfe_r, quantity, entry_price, exit_price, risk`` followed by one ``<name>_entry`` column per
    indicator.

    A trade held across a split, bonus or ticker change (``result.position_events``) is
    measured on the bars of each symbol it was held in, their prices divided by the share ratio
    of every later event, so the whole path is in the shares the trade closed with, plus the
    cash paid for fractions of a share up to that bar; the entry risk is converted the same way
    and the indicators are those of the entry symbol.  A trade entered before its symbol's first
    bar (a seeded position) is measured from that first bar, without risk or indicators.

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
    instruments = run.instruments
    trips = run.result.round_trips(instruments)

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
    for k, trip in enumerate(trips):
        symbol, opened = str(trip["symbol"]), str(trip["entry_symbol"])
        entry_ns, exit_ns = int(trip["entry_ts_ns"]), int(trip["exit_ts_ns"])  # type: ignore[call-overload]
        entry = float(trip["entry_price"])  # type: ignore[arg-type]
        exit_ = float(trip["exit_price"])  # type: ignore[arg-type]
        qty = float(trip["quantity"])  # type: ignore[arg-type]
        pnl = float(trip["pnl"])  # type: ignore[arg-type]
        sign = 1.0 if trip["direction"] == "long" else -1.0
        multiplier = float(instruments[symbol].multiplier) if symbol in instruments else 1.0
        pieces = _held_in(trip["moves"], symbol, entry_ns, exit_ns)  # type: ignore[arg-type]
        paid = sign * pieces[-1][4] / multiplier  # cash in lieu per share, in price units
        highs, lows = [entry, exit_ + paid], [entry, exit_ + paid]
        held = 0
        i = bisect_left(bars(opened)["ts"], entry_ns)  # the entry bar, or the first one after it
        for where, since, until, factor, cash in pieces:
            ts = bars(where)["ts"]
            start = bisect_left(ts, since)
            stop = bisect_left(ts, until)  # the exit bar (stamped at the exit) is not held
            offset = sign * cash / multiplier
            highs.extend(v * factor + offset for v in series[where]["high"][start:stop])
            lows.extend(v * factor + offset for v in series[where]["low"][start:stop])
            held += stop - start
        up = max(highs) / entry - 1.0
        down = 1.0 - min(lows) / entry
        mfe, mae = (up, down) if sign > 0 else (down, up)
        risk_at = series[opened]["risk"][i - 1] if i >= 1 else None
        unit = None if risk_at is None else risk_at * pieces[0][3]
        if unit is not None and unit > 0.0:
            r_mult = pnl / (unit * qty * multiplier)
            mae_r, mfe_r = mae * entry / unit, mfe * entry / unit
        else:
            r_mult, mae_r, mfe_r = None, None, None
        values = {
            "trade_id": k,
            "symbol": symbol,
            "entry_ts": from_ns(entry_ns),
            "exit_ts": from_ns(exit_ns),
            "side": trip["direction"],
            "return": trip["return"],
            "pnl": pnl,
            "holding_bars": held,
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
            out[f"{name}_entry"].append(getter(opened, i - 1) if i >= 1 else None)
    return Table(out, name="trade_analysis")


def _held_in(
    moves: Sequence[tuple[str, int, float, float]], closed: str, entry_ns: int, exit_ns: int
) -> list[tuple[str, int, int, float, float]]:
    """Where a trade's shares were held, from the trip's ``moves``
    (:func:`~vietquant.analytics.round_trips`): ``(symbol, from_ns, until_ns, factor, cash)`` in
    time order, from the entry to the exit.  A price of the piece times ``factor`` is per share
    of the exit; ``cash`` is the cash paid per share of the exit by the moves before the piece."""
    n = len(moves)
    factors = [1.0] * (n + 1)
    for j in range(n - 1, -1, -1):
        factors[j] = factors[j + 1] * moves[j][2]
    pieces: list[tuple[str, int, int, float, float]] = []
    since, cash = entry_ns, 0.0
    for j in range(n + 1):
        symbol, until = (moves[j][0], moves[j][1]) if j < n else (closed, exit_ns)
        pieces.append((symbol, since, until, factors[j], cash))
        if j < n:
            cash += moves[j][3] * factors[j + 1]
            since = until
    return pieces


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


# --------------------------------------------------------------------------- breakdowns

_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_DERIVED = ("weekday", "month", "month_of_year", "year", "holding")
_ALIASES = {"side": "direction", "direction": "side"}


def _entry_time(row: Mapping[str, object], tz: tzinfo) -> datetime:
    value = row.get("entry_ts")
    if not isinstance(value, datetime):
        raise ValueError("this breakdown needs an 'entry_ts' column of datetimes")
    return value.astimezone(tz)


def _holding_column(trades: Table, holding: str | None) -> str | None:
    if holding is not None:
        if holding not in trades:
            raise ValueError(f"unknown holding column {holding!r}")
        return holding
    for name in ("holding_bars", "holding_seconds"):
        if name in trades:
            return name
    return None


def trade_breakdown(
    trades: Table,
    by: str | Sequence[str] = "symbol",
    *,
    holding: str | None = None,
    holding_bins: int | Sequence[float] = 4,
    tz: tzinfo = UTC,
) -> Table:
    """Group trades and summarise each group (freqtrade-style breakdown tables).

    ``trades`` is a round-trip table with at least ``pnl`` (the ``trades`` table of a run or
    :func:`trade_analysis` output).  ``by`` is one column name or a sequence of them; any column
    works (``tag``, ``exit_reason``, ``symbol``, ``side``/``direction``...), plus the derived
    keys ``weekday`` and ``month`` (``YYYY-MM``), ``month_of_year`` and ``year`` of the entry time
    (in ``tz``) and ``holding``: the holding period bucketed by ``holding_bins`` (a count of
    quantile buckets, or explicit edges) over ``holding`` (default ``holding_bars`` or
    ``holding_seconds``).  Missing values group as ``"none"``.

    Output: the group columns, then ``trades, wins, draws, losses, win_rate, total_pnl, avg_pnl,
    profit_factor`` (gross wins over gross losses; ``None`` without losses), ``avg_return``
    (from a ``return`` column if present) and ``avg_holding``.  Rows are ordered by group; the
    ``trades`` and ``total_pnl`` columns always sum to the table's totals.
    """
    keys = [by] if isinstance(by, str) else list(by)
    if not keys:
        raise ValueError("by must name at least one column")
    if "pnl" not in trades:
        raise ValueError("trades needs a 'pnl' column")
    hold_col = _holding_column(trades, holding)
    edges: list[float] | None = None
    if "holding" in keys and "holding" not in trades:
        if hold_col is None:
            raise ValueError("no holding column; pass holding=")
        values = [float(v) for v in trades[hold_col] if _finite(v)]  # type: ignore[arg-type]
        if isinstance(holding_bins, int):
            _check_bins(holding_bins, "quantile")
            edges = _edges(values, holding_bins, "quantile") if values else [0.0, 0.0]
        else:
            edges = sorted(float(e) for e in holding_bins)
            if len(edges) < 2:
                raise ValueError("holding_bins needs at least two edges")
    rows = list(trades.rows())

    def key_of(row: Mapping[str, object], key: str) -> tuple[Any, str]:
        if key in row:
            value = row[key]
            return (0, "none") if value is None else (value, str(value))
        alias = _ALIASES.get(key)
        if alias is not None and alias in row:
            return row[alias], str(row[alias])
        if key == "weekday":
            w = _entry_time(row, tz).weekday()
            return w, _WEEKDAYS[w]
        if key == "month":
            m = _entry_time(row, tz).strftime("%Y-%m")
            return m, m
        if key == "month_of_year":
            m = _entry_time(row, tz).month
            return m, f"{m:02d}"
        if key == "year":
            y = _entry_time(row, tz).year
            return y, str(y)
        if key == "holding":
            assert edges is not None and hold_col is not None
            v = row[hold_col]
            if not _finite(v):
                return -1, "none"
            k = max(0, min(bisect_right(edges, float(v)) - 1, len(edges) - 2))  # type: ignore[arg-type]
            return k, f"[{edges[k]:g}, {edges[k + 1]:g})"
        raise ValueError(f"unknown column {key!r}; columns: {', '.join(trades.columns)}")

    groups: dict[tuple[Any, ...], tuple[tuple[str, ...], list[Mapping[str, object]]]] = {}
    for row in rows:
        parts = [key_of(row, k) for k in keys]
        sort_key = tuple((type(p[0]).__name__, p[0]) for p in parts)
        entry = groups.setdefault(sort_key, (tuple(p[1] for p in parts), []))
        entry[1].append(row)
    out: dict[str, list[object]] = {
        **{k: [] for k in keys},
        **{
            c: []
            for c in (
                "trades wins draws losses win_rate total_pnl avg_pnl profit_factor "
                "avg_return avg_holding"
            ).split()
        },
    }
    for sort_key in sorted(groups):
        labels, members = groups[sort_key]
        pnls = [float(r["pnl"]) for r in members if _finite(r["pnl"])]  # type: ignore[arg-type]
        wins = [p for p in pnls if p > 0.0]
        losses = [p for p in pnls if p < 0.0]
        rets = [float(r["return"]) for r in members if _finite(r.get("return"))]  # type: ignore[arg-type]
        holds = [float(r[hold_col]) for r in members if hold_col and _finite(r[hold_col])]  # type: ignore[arg-type]
        for k, label in zip(keys, labels, strict=True):
            out[k].append(label)
        n = len(members)
        out["trades"].append(n)
        out["wins"].append(len(wins))
        out["draws"].append(len(pnls) - len(wins) - len(losses))
        out["losses"].append(len(losses))
        out["win_rate"].append(len(wins) / len(pnls) if pnls else None)
        out["total_pnl"].append(math.fsum(pnls))
        out["avg_pnl"].append(math.fsum(pnls) / len(pnls) if pnls else None)
        out["profit_factor"].append(math.fsum(wins) / -math.fsum(losses) if losses else None)
        out["avg_return"].append(math.fsum(rets) / len(rets) if rets else None)
        out["avg_holding"].append(math.fsum(holds) / len(holds) if holds else None)
    return Table(out, name="trade_breakdown")


# --------------------------------------------------------------------------- expectancy by stop


def expectancy(win_rate: float, risk_reward: float) -> float:
    """Freqtrade Edge expectancy ``E = R * W - (1 - W)`` (``R`` = average win / average loss)."""
    if not 0.0 <= win_rate <= 1.0:
        raise ValueError("win_rate must be in [0, 1]")
    return risk_reward * win_rate - (1.0 - win_rate)


def edge_scan(
    trades: Table,
    stops: Sequence[float],
    *,
    mae: str = "mae",
    ret: str = "return",
) -> Table:
    """Expectancy of the same trades if each had been given a fixed stop (freqtrade Edge).

    ``trades`` is a :func:`trade_analysis` table (needs ``mae`` and ``return``, both fractions of
    the entry price).  A stop of ``s`` (a fraction, ``0.02`` = 2% below entry for a long) is
    assumed to have fired when the trade's maximum adverse excursion reached ``s``; the trade
    then returns exactly ``-s`` (no gap beyond the stop, no stop fee).  Otherwise it keeps its
    actual return.  Columns: ``stop, trades, stopped, win_rate, avg_win, avg_loss,
    risk_reward, expectancy, mean_return``; ``risk_reward = avg_win / avg_loss`` and
    ``expectancy = R * W - (1 - W)`` (in units of the average loss; ``None`` without wins or
    losses).  The scan only reads the trades you took, so entries that a tighter stop would have
    changed are not re-simulated; treat it as a screen, not as a result.
    """
    for column in (mae, ret):
        if column not in trades:
            raise ValueError(f"trades needs a {column!r} column")
    if not stops or any(not 0.0 < s < 1.0 for s in stops):
        raise ValueError("stops must be fractions in (0, 1)")
    pairs = [
        (float(a), float(b))  # type: ignore[arg-type]
        for a, b in zip(trades[mae], trades[ret], strict=True)
        if _finite(a) and _finite(b)
    ]
    if not pairs:
        raise ValueError("no trade has both an excursion and a return")
    rows = []
    for s in stops:
        outcomes = [(-s if a >= s else r, a >= s) for a, r in pairs]
        wins = [o for o, _ in outcomes if o > 0.0]
        losses = [-o for o, _ in outcomes if o < 0.0]
        n = len(outcomes)
        w = len(wins) / n
        rr = (
            (math.fsum(wins) / len(wins)) / (math.fsum(losses) / len(losses))
            if wins and losses
            else None
        )
        rows.append(
            {
                "stop": s,
                "trades": n,
                "stopped": sum(1 for _, hit in outcomes if hit),
                "win_rate": w,
                "avg_win": math.fsum(wins) / len(wins) if wins else None,
                "avg_loss": math.fsum(losses) / len(losses) if losses else None,
                "risk_reward": rr,
                "expectancy": None if rr is None else expectancy(w, rr),
                "mean_return": math.fsum(o for o, _ in outcomes) / n,
            }
        )
    return Table.from_rows(
        rows,
        [
            "stop", "trades", "stopped", "win_rate", "avg_win", "avg_loss", "risk_reward",
            "expectancy", "mean_return",
        ],
        name="edge_scan",
    )  # fmt: skip


# --------------------------------------------------------------------------- Monte Carlo


def _trade_returns(trades: Table | Sequence[float], column: str) -> list[float]:
    if isinstance(trades, Table):
        if column not in trades:
            raise ValueError(f"trades needs a {column!r} column")
        values = list(trades[column])
    else:
        values = list(trades)
    out = [float(v) for v in values if _finite(v)]  # type: ignore[arg-type]
    if len(out) < 2:
        raise ValueError("need at least 2 trades")
    return out


def _max_drawdown(returns: Sequence[float]) -> float:
    """Depth of the compounded trade path (non-positive fraction), from analytics."""
    return max_drawdown(equity_from_returns(returns))[0]


def shuffle_trades(
    trades: Table | Sequence[float], n: int = 1000, seed: int = 0, *, column: str = "return"
) -> dict[str, Any]:
    """Re-order the trades ``n`` times: how lucky was the sequence behind the drawdown?

    ``trades`` is a list of per-trade returns (fractions of equity at risk, compounded) or a
    table with a ``return`` column.  Shuffling changes the path and the drawdown but never the
    compounded total (``final_return`` is identical in every shuffle).  Returns
    ``final_return``, ``observed_max_drawdown``, ``max_drawdown`` as ``{mean, p05, p50, p95,
    worst}`` over the shuffles, and ``drawdown_percentile``: the share of shuffles whose
    drawdown was *milder* than the observed one (near 1 = your sequence was unlucky).
    """
    if n < 1:
        raise ValueError("n must be positive")
    returns = _trade_returns(trades, column)
    rng = random.Random(seed)
    depths = []
    for _ in range(n):
        order = returns[:]
        rng.shuffle(order)
        depths.append(_max_drawdown(order))
    observed = _max_drawdown(returns)
    ordered = sorted(depths)
    return {
        "n": n,
        "final_return": math.prod(1.0 + r for r in returns) - 1.0,
        "observed_max_drawdown": observed,
        "max_drawdown": {
            "mean": math.fsum(depths) / n,
            "p05": _quantile(ordered, 0.05),
            "p50": _quantile(ordered, 0.50),
            "p95": _quantile(ordered, 0.95),
            "worst": ordered[0],
        },
        "drawdown_percentile": sum(1 for d in depths if d > observed) / n,
    }


def rule_significance(
    signals: Sequence[float],
    returns: Sequence[float],
    n: int = 1000,
    seed: int = 0,
    *,
    block: float = 1.0,
    detrend: bool = True,
) -> dict[str, float | int]:
    """Monte Carlo significance of a trading rule (Jesse-style): is its mean P&L beyond luck?

    ``signals[i]`` is the position (``+1``/``-1``/``0`` or any size) decided at bar ``i`` and
    ``returns[i]`` the return it earns (a *forward* return, so no look-ahead).  The statistic is
    the mean of ``signals[i] * returns[i]``.  The null keeps the signals and replaces the
    returns by a stationary bootstrap (mean block length ``block``; 1 = iid) of the zero-centred
    returns, so no rule can win through the asset's drift or through ordering.  With
    ``detrend=True`` the observed statistic also uses zero-centred returns (it tests timing
    skill only); with ``False`` it uses raw returns (it tests profitability including drift).
    ``p_value = (1 + #{null >= observed}) / (n + 1)``, one-sided.  Block bootstraps keep
    volatility clustering; do not let blocks straddle holidays when bars are sessions.
    """
    if len(signals) != len(returns):
        raise ValueError("signals and returns must have equal length")
    size = len(returns)
    if size < 10:
        raise ValueError("need at least 10 observations")
    if n < 1:
        raise ValueError("n must be positive")
    if block < 1.0:
        raise ValueError("block must be >= 1")
    mean = math.fsum(returns) / size
    centred = [r - mean for r in returns]
    base = centred if detrend else list(returns)
    observed = math.fsum(s * r for s, r in zip(signals, base, strict=True)) / size
    rng = random.Random(seed)
    restart = 1.0 / block
    nulls = []
    for _ in range(n):
        j = rng.randrange(size)
        total = 0.0
        for i in range(size):
            total += signals[i] * centred[j]
            j = rng.randrange(size) if rng.random() < restart else (j + 1) % size
        nulls.append(total / size)
    null_mean = math.fsum(nulls) / n
    null_std = math.sqrt(math.fsum((v - null_mean) ** 2 for v in nulls) / (n - 1)) if n > 1 else 0.0
    return {
        "observed_mean": observed,
        "null_mean": null_mean,
        "null_std": null_std,
        "p_value": (1 + sum(1 for v in nulls if v >= observed)) / (n + 1),
        "n": n,
        "observations": size,
    }


def _quantile(ordered: Sequence[float], q: float) -> float:
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])
