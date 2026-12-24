"""Learn portfolio weights directly from signals, net of trading costs (stdlib only).

After Jensen, Kelly, Malamud and Pedersen, "Machine Learning and the Implementable Efficient
Frontier", *Review of Financial Studies* 39(10), 2026.  Instead of forecasting returns and then
optimising, the weights are a function of the signals chosen to maximise the investor's
utility *after* trading costs, so a signal that predicts returns but needs heavy turnover gets
less weight than its forecasting power suggests.

This module implements a closed-form version of that idea:

* every period ``t`` the signals of the live assets are ranked cross-sectionally into
  ``[−0.5, 0.5]`` (missing ones are ``0``) and divided by the number of live assets, giving
  ``S_t`` (``N × K``); ``include_market`` adds an equal-weight column;
* with ``random_features = P`` the policy also becomes non-linear in the signals: ``P``
  frequencies ``ω_p ~ N(0, feature_scale² I)`` are drawn once (``seed``) and each asset's
  ranked signal vector ``x`` adds the random Fourier features ``sin(ω_p'x)`` and
  ``cos(ω_p'x)`` (also divided by the number of live assets) as extra columns of ``S_t``, the
  random-feature map of the paper;
* the *aim* portfolio is ``S_t β`` and the investor trades a fraction ``τ`` (``speed``) of the
  way towards it: ``w_t = (1 − τ) w_{t−1} + τ S_t β = Z_t β`` with ``Z_t = (1 − τ) Z_{t−1} +
  τ S_t``;
* ``β`` maximises the average realised utility over the training periods::

      mean_t [ w_t' r_{t+1} − (γ/2) (w_t' r_{t+1})² − (κ/2) Σ_i c_{t,i} (Δw_{t,i})² ] − ridge ‖β‖²

  which is quadratic in ``β``, so ``β = (γ M + κ C + 2 ridge I)⁻¹ m`` with ``m = mean(Z_t'
  r_{t+1})``, ``M`` its second moment and ``C = mean(ΔZ_t' diag(c_t) ΔZ_t)``.  ``c_{t,i}``
  is ``1`` unless ``cost_scale`` names a panel column that scales the cost per asset and
  period (for instance ``1 / ADV``, as the paper scales costs by liquidity);
* ``speed`` and ``ridge`` are picked on the last ``validation`` share of the training periods
  (fitted on the earlier ones), then ``β`` is refitted on all training periods.

Simplifications, all stated in the output: learning ignores the drift of weights between
rebalances (evaluation does include it: turnover is measured against drifted weights); the
random-feature map is fixed, not tuned; the cost is quadratic; weights are unconstrained
long-short, as in the paper.  The *cost-blind* benchmark is the same learner with ``κ = 0``
and ``τ = 1`` (myopic), evaluated with the same costs.  Economic feature importance is the drop
in test utility when a signal is removed (from the linear columns and the random-feature
input) and the policy refitted.  Everything is a backtest on the panel given, not a forecast of
live results.
"""

from __future__ import annotations

import math
import random
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

from vietquant.numerics.linalg import LinAlgError, solve
from vietquant.tables import Table

Matrix = list[list[float]]


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class _Panel:
    stamps: list[Hashable]
    symbols: list[Hashable]
    signals: list[Matrix]  # per t: N x K (ranked / N), zeros for dead assets
    returns: list[list[float | None]]  # per t: next-period return per asset (None if unknown)
    live: list[list[bool]]  # per t: asset has finite signals at t
    cost_scale: list[list[float]]  # per t: cost multiplier per asset (carried forward)


def _rank(values: Sequence[float]) -> list[float]:
    """Average ranks mapped to ``[−0.5, 0.5]`` (one value maps to 0)."""
    n = len(values)
    if n == 1:
        return [0.0]
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg / (n - 1) - 0.5
        i = j + 1
    return ranks


def _build(
    panel: Table,
    signals: Sequence[str],
    label: str,
    include_market: bool,
    *,
    frequencies: Sequence[Sequence[float]] = (),
    cost_scale: str | None = None,
    drop: int | None = None,
) -> _Panel:
    """Ranked signal matrices; ``drop`` removes one signal from every column it feeds."""
    stamps = sorted(set(panel["ts"]))  # type: ignore[type-var]
    symbols: list[Hashable] = sorted(set(panel["symbol"]), key=str)
    t_index = {t: i for i, t in enumerate(stamps)}
    s_index = {s: i for i, s in enumerate(symbols)}
    n = len(symbols)
    linear = [j for j in range(len(signals)) if j != drop]
    k = len(linear) + (1 if include_market else 0) + 2 * len(frequencies)
    raw: list[dict[int, list[float]]] = [{} for _ in stamps]
    rets: list[list[float | None]] = [[None] * n for _ in stamps]
    given: list[dict[int, float]] = [{} for _ in stamps]
    seen: set[tuple[int, int]] = set()
    cols = [panel[c] for c in signals]
    scale_col = panel[cost_scale] if cost_scale is not None else None
    for row, (sym, ts, y) in enumerate(
        zip(panel["symbol"], panel["ts"], panel[label], strict=True)
    ):
        t, i = t_index[ts], s_index[sym]
        if (t, i) in seen:
            raise ValueError(f"duplicate row for symbol {sym!r} at {ts!r}")
        seen.add((t, i))
        values = [c[row] for c in cols]
        if all(_finite(v) for v in values):
            raw[t][i] = [float(v) for v in values]  # type: ignore[arg-type]
            rets[t][i] = float(y) if _finite(y) else None  # type: ignore[arg-type]
            if scale_col is not None:
                c = scale_col[row]
                if not _finite(c) or c < 0:  # type: ignore[operator]
                    raise ValueError(
                        f"{cost_scale} must be a finite number >= 0 where signals are present"
                    )
                given[t][i] = float(c)  # type: ignore[arg-type]
    mats: list[Matrix] = []
    for t in range(len(stamps)):
        live = sorted(raw[t])
        mat = [[0.0] * k for _ in range(n)]
        if live:
            size = len(live)
            ranked = {j: _rank([raw[t][i][j] for i in live]) for j in range(len(signals))}
            for c, j in enumerate(linear):
                for i, v in zip(live, ranked[j], strict=True):
                    mat[i][c] = v / size
            col = len(linear)
            if include_market:
                for i in live:
                    mat[i][col] = 1.0 / size
                col += 1
            for pos, i in enumerate(live):
                x = [ranked[j][pos] if j != drop else 0.0 for j in range(len(signals))]
                for f, omega in enumerate(frequencies):
                    arg = math.fsum(o * v for o, v in zip(omega, x, strict=True))
                    mat[i][col + 2 * f] = math.sin(arg) / size
                    mat[i][col + 2 * f + 1] = math.cos(arg) / size
        mats.append(mat)
    live_mask = [[i in raw[t] for i in range(n)] for t in range(len(stamps))]
    scales: list[list[float]] = []
    last = [1.0] * n
    for t in range(len(stamps)):
        for i, c in given[t].items():
            last[i] = c
        scales.append(list(last))
    return _Panel(stamps, symbols, mats, rets, live_mask, scales)


def _z_path(data: _Panel, speed: float) -> list[Matrix]:
    """``Z_t = (1 − τ) Z_{t−1} + τ S_t``; an asset without signals at ``t`` is sold out."""
    out: list[Matrix] = []
    prev: Matrix | None = None
    for s, live in zip(data.signals, data.live, strict=True):
        if prev is None:
            cur = [[speed * v for v in row] for row in s]
        else:
            cur = [
                [(1.0 - speed) * p + speed * v for p, v in zip(prow, srow, strict=True)]
                if alive
                else [0.0] * len(srow)
                for prow, srow, alive in zip(prev, s, live, strict=True)
            ]
        out.append(cur)
        prev = cur
    return out


def _moments(
    z: Sequence[Matrix],
    rets: Sequence[Sequence[float | None]],
    periods: Sequence[int],
    scales: Sequence[Sequence[float]],
) -> tuple[list[float], Matrix, Matrix]:
    k = len(z[0][0])
    m = [0.0] * k
    second = [[0.0] * k for _ in range(k)]
    cost = [[0.0] * k for _ in range(k)]
    for t in periods:
        a = [0.0] * k
        for row, r in zip(z[t], rets[t], strict=True):
            if r is not None:
                for j in range(k):
                    a[j] += row[j] * r
        prev = z[t - 1] if t > 0 else None
        for i, row in enumerate(z[t]):
            d = row if prev is None else [x - y for x, y in zip(row, prev[i], strict=True)]
            c = scales[t][i]
            if not c:
                continue
            for p in range(k):
                if d[p]:
                    for q in range(k):
                        cost[p][q] += c * d[p] * d[q]
        for p in range(k):
            m[p] += a[p]
            for q in range(k):
                second[p][q] += a[p] * a[q]
    n = len(periods)
    return (
        [v / n for v in m],
        [[v / n for v in row] for row in second],
        [[v / n for v in row] for row in cost],
    )


def _solve_beta(
    m: Sequence[float], second: Matrix, cost: Matrix, gamma: float, kappa: float, ridge: float
) -> list[float]:
    k = len(m)
    a = [
        [
            gamma * second[p][q] + kappa * cost[p][q] + (2.0 * ridge if p == q else 0.0)
            for q in range(k)
        ]  # fmt: skip
        for p in range(k)
    ]
    try:
        return solve(a, list(m))
    except LinAlgError:
        raise ValueError("the learning problem is singular; add ridge or more periods") from None


def _evaluate(
    panel: _Panel, z: Sequence[Matrix], beta: Sequence[float], gamma: float, kappa: float
) -> list[dict[str, Any]]:
    """Per-period performance with turnover against drifted weights."""
    rows: list[dict[str, Any]] = []
    held = [0.0] * len(panel.symbols)
    for t, zt in enumerate(z):
        w = [math.fsum(b * v for b, v in zip(beta, row, strict=True)) for row in zt]
        trades = [x - y for x, y in zip(w, held, strict=True)]
        cost = (
            0.5
            * kappa
            * math.fsum(c * d * d for c, d in zip(panel.cost_scale[t], trades, strict=True))
        )
        turnover = math.fsum(abs(d) for d in trades)
        rets = panel.returns[t]
        known = all(r is not None for r, x in zip(rets, w, strict=True) if x != 0.0)
        gross = math.fsum(x * r for x, r in zip(w, rets, strict=True) if r is not None and x != 0.0)
        record: dict[str, Any] = {
            "ts": panel.stamps[t],
            "gross": gross if known else None,
            "cost": cost,
            "net": gross - cost if known else None,
            "turnover": turnover,
            "gross_exposure": math.fsum(abs(x) for x in w),
            "net_exposure": math.fsum(w),
        }
        record["utility"] = None if not known else record["net"] - 0.5 * gamma * gross * gross
        rows.append(record)
        port = 1.0 + gross if known else 1.0
        if known and port > 0:
            held = [x * (1.0 + (r or 0.0)) / port for x, r in zip(w, rets, strict=True)]
        else:
            held = list(w)
    return rows


def _summary(
    rows: Sequence[dict[str, Any]], periods: Sequence[int], annualize: int
) -> dict[str, Any]:
    nets = [rows[t]["net"] for t in periods if rows[t]["net"] is not None]
    if not nets:
        return {"periods": 0}
    mean = math.fsum(nets) / len(nets)
    sd = (
        math.sqrt(math.fsum((v - mean) ** 2 for v in nets) / (len(nets) - 1))
        if len(nets) > 1
        else 0.0
    )
    utils = [rows[t]["utility"] for t in periods if rows[t]["utility"] is not None]
    return {
        "periods": len(nets),
        "mean_net": mean,
        "vol_net": sd,
        "sharpe_net": (mean / sd * math.sqrt(annualize)) if sd > 0 else None,
        "mean_gross": math.fsum(rows[t]["gross"] for t in periods if rows[t]["gross"] is not None)
        / len(nets),
        "mean_cost": math.fsum(rows[t]["cost"] for t in periods) / len(periods),
        "mean_turnover": math.fsum(rows[t]["turnover"] for t in periods) / len(periods),
        "mean_utility": math.fsum(utils) / len(utils) if utils else None,
    }


@dataclass(frozen=True, slots=True)
class LearnedPortfolio:
    """Fitted cost-aware policy and its backtest.

    ``beta``: weight of each signal in the aim portfolio.  ``weights``: ``ts, symbol, weight``
    for every period (causal: period ``t`` uses signals up to ``t`` and ``β`` from the training
    periods).  ``performance``: per period ``ts, sample, gross, cost, net, turnover,
    gross_exposure, net_exposure, utility``.  ``summary``: train/test statistics of the
    policy and of the cost-blind benchmark on the test periods.  ``validation``: utility of
    every ``(speed, ridge)`` candidate.  ``importance``: test-utility loss when each signal is
    removed (``None`` without test periods).
    """

    beta: dict[str, float]
    speed: float
    ridge: float
    weights: Table
    performance: Table
    summary: dict[str, Any]
    validation: Table
    importance: Table | None
    notes: tuple[str, ...] = field(default=())


def learn_portfolio(
    panel: Table,
    signals: Sequence[str],
    label: str = "fwd_ret_1",
    *,
    train_end: object,
    risk_aversion: float = 10.0,
    cost: float = 0.02,
    speeds: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
    ridges: Sequence[float] = (0.0, 1e-6, 1e-4, 1e-2),
    validation: float = 0.3,
    include_market: bool = True,
    annualize: int = 252,
    importance: bool = True,
    random_features: int = 0,
    feature_scale: float = 3.0,
    cost_scale: str | None = None,
    seed: int = 0,
) -> LearnedPortfolio:
    """Fit a cost-aware linear portfolio policy on periods ``<= train_end`` and backtest it.

    ``panel`` holds one row per ``(symbol, ts)`` with the ``signals`` and ``label``, the return
    from ``ts`` to the next period (``fwd_ret_1`` of :func:`vietquant.features.compute_features`;
    a ``None`` label marks an unknown return).  A training period must have its label realised
    by ``train_end``, so the last training period is the one before ``train_end``.
    ``risk_aversion`` is ``γ``; ``cost`` is ``κ``, the quadratic cost coefficient (a trade of
    ``Δw`` of wealth costs ``κ Δw² / 2``).  See the module docstring for the method and its
    simplifications.

    ``random_features`` adds that many random Fourier frequencies (each a sine and a cosine
    column, drawn from ``N(0, feature_scale²)`` with ``seed``) on top of the linear ranked
    signals.  ``cost_scale`` names a panel column ``c ≥ 0`` that multiplies ``κ`` per asset and
    period (carried forward while an asset has no signals); without it every asset costs the
    same.
    """
    if not signals or len(set(signals)) != len(signals):
        raise ValueError("signals must be a non-empty list of distinct columns")
    missing = [c for c in ("symbol", "ts", label, *signals) if c not in panel]
    if missing:
        raise ValueError(f"panel is missing column(s): {', '.join(missing)}")
    if label in signals:
        raise ValueError("the label cannot also be a signal")
    for name, value, low in (("risk_aversion", risk_aversion, 0.0), ("cost", cost, 0.0)):
        if not _finite(value) or value < low:
            raise ValueError(f"{name} must be a finite number >= {low}")
    if not speeds or any(not _finite(s) or not 0.0 < s <= 1.0 for s in speeds):
        raise ValueError("speeds must be numbers in (0, 1]")
    if not ridges or any(not _finite(r) or r < 0 for r in ridges):
        raise ValueError("ridges must be numbers >= 0")
    if not _finite(validation) or not 0.0 < validation < 1.0:
        raise ValueError("validation must be in (0, 1)")
    if isinstance(random_features, bool) or not isinstance(random_features, int):
        raise ValueError("random_features must be an integer >= 0")
    if random_features < 0:
        raise ValueError("random_features must be an integer >= 0")
    if not _finite(feature_scale) or feature_scale <= 0:
        raise ValueError("feature_scale must be a finite number > 0")
    if cost_scale is not None and cost_scale not in panel:
        raise ValueError(f"panel is missing the cost_scale column {cost_scale!r}")
    rng = random.Random(seed)
    frequencies = [
        [rng.gauss(0.0, float(feature_scale)) for _ in signals] for _ in range(random_features)
    ]
    options: dict[str, Any] = {"frequencies": frequencies, "cost_scale": cost_scale}
    data = _build(panel, signals, label, include_market, **options)
    try:
        cut = sum(1 for t in data.stamps if t < train_end)  # type: ignore[operator]
    except TypeError:
        raise ValueError("train_end must be comparable with the panel's ts values") from None
    train = list(range(cut))
    test = list(range(cut, len(data.stamps)))
    n_val = max(1, int(round(validation * len(train))))
    fit_part, val_part = train[: len(train) - n_val], train[len(train) - n_val :]
    if len(fit_part) < 5 or not val_part:
        raise ValueError("too few training periods before train_end")
    gamma, kappa = float(risk_aversion), float(cost)
    names = [
        *signals,
        *(["market"] if include_market else []),
        *(f"rff_{kind}_{p}" for p in range(random_features) for kind in ("sin", "cos")),
    ]
    grid: dict[str, list[Any]] = {"speed": [], "ridge": [], "validation_utility": []}
    best: tuple[float, float, float] | None = None
    for speed in speeds:
        z = _z_path(data, float(speed))
        moments = _moments(z, data.returns, fit_part, data.cost_scale)
        for ridge in ridges:
            try:
                beta = _solve_beta(*moments, gamma, kappa, float(ridge))
            except ValueError:
                value = -math.inf
            else:
                rows = _evaluate(data, z, beta, gamma, kappa)
                found = _summary(rows, val_part, annualize).get("mean_utility")
                value = -math.inf if found is None else found
            grid["speed"].append(float(speed))
            grid["ridge"].append(float(ridge))
            grid["validation_utility"].append(value if math.isfinite(value) else None)
            if best is None or value > best[0]:
                best = (value, float(speed), float(ridge))
    assert best is not None
    if not math.isfinite(best[0]):
        raise ValueError("no (speed, ridge) candidate gave a solvable problem; add ridge")
    _, speed, ridge = best
    z = _z_path(data, speed)
    beta = _solve_beta(*_moments(z, data.returns, train, data.cost_scale), gamma, kappa, ridge)
    rows = _evaluate(data, z, beta, gamma, kappa)
    z_blind = _z_path(data, 1.0)
    blind_moments = _moments(z_blind, data.returns, train, data.cost_scale)
    blind_beta = _solve_beta(*blind_moments, gamma, 0.0, ridge)
    blind_rows = _evaluate(data, z_blind, blind_beta, gamma, kappa)
    summary = {
        "train": _summary(rows, train, annualize),
        "test": _summary(rows, test, annualize) if test else {"periods": 0},
        "cost_blind_test": _summary(blind_rows, test, annualize) if test else {"periods": 0},
        "risk_aversion": gamma,
        "cost": kappa,
        "speed": speed,
        "ridge": ridge,
        "train_periods": len(train),
        "test_periods": len(test),
        "random_features": random_features,
        "cost_scale": cost_scale,
    }
    imp_table = None
    if importance and test and len(signals) > 1:
        base = summary["test"].get("mean_utility")
        imp: dict[str, list[Any]] = {"signal": [], "utility_loss": []}
        for j, name in enumerate(signals):
            reduced_data = _build(panel, signals, label, include_market, drop=j, **options)
            zr = _z_path(reduced_data, speed)
            try:
                b = _solve_beta(
                    *_moments(zr, data.returns, train, data.cost_scale), gamma, kappa, ridge
                )
            except ValueError:
                continue
            reduced = _summary(_evaluate(data, zr, b, gamma, kappa), test, annualize)
            imp["signal"].append(name)
            value = reduced.get("mean_utility")
            imp["utility_loss"].append(None if base is None or value is None else base - value)
        imp_table = Table(imp, name="economic_importance")
    weights: dict[str, list[Any]] = {"ts": [], "symbol": [], "weight": []}
    for t, zt in enumerate(z):
        for i, row in enumerate(zt):
            w = math.fsum(b * v for b, v in zip(beta, row, strict=True))
            if w != 0.0:
                weights["ts"].append(data.stamps[t])
                weights["symbol"].append(data.symbols[i])
                weights["weight"].append(w)
    metrics = ("gross", "cost", "net", "turnover", "gross_exposure", "net_exposure", "utility")
    performance: dict[str, list[Any]] = {
        "ts": [rec["ts"] for rec in rows],
        "sample": ["train" if t < cut else "test" for t in range(len(rows))],
        **{c: [rec[c] for rec in rows] for c in metrics},
    }
    return LearnedPortfolio(
        beta=dict(zip(names, beta, strict=True)),
        speed=speed,
        ridge=ridge,
        weights=Table(weights, name="learned_weights"),
        performance=Table(performance, name="learned_performance"),
        summary=summary,
        validation=Table(grid, name="learned_validation"),
        importance=imp_table,
        notes=(
            (
                f"{random_features} random Fourier frequencies on ranked signals plus linear terms"
                if random_features
                else "linear policy on ranked signals; no non-linear feature map"
            ),
            "learning ignores weight drift; evaluation measures turnover against drifted weights",
            (
                f"quadratic cost scaled per asset by {cost_scale!r}"
                if cost_scale
                else "quadratic cost with one coefficient for every asset"
            ),
            "unconstrained long-short weights",
            "backtest on the given panel, not a forecast of live results",
        ),
    )


__all__ = ["LearnedPortfolio", "learn_portfolio"]
