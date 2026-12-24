"""Dashboard payload builders for portfolios, runtime runs, venue rules and agent markets.

Each function maps the result of another VietQuant module onto the plain-dict schema that
:func:`vietquant.viz.dashboard.validate_payload` checks and the dashboard script renders:

* :func:`portfolio_payload`: ``kind = "portfolio"`` from asset returns and ``vietquant.portfolio``;
* :func:`node_payload`: ``kind = "runtime"`` from a ``vietquant.runtime.noderesult.NodeResult``;
* :func:`market_payload`: ``kind = "markets"`` from ``vietquant.markets`` rules and a year;
* :func:`agents_payload`: ``kind = "orderbook"`` from a ``MultiAgentResult`` plus a ``stylised``
  section (return distribution and autocorrelations).

The engine modules are imported inside the functions, so ``import vietquant.viz`` stays light.
Money and quantities are converted to floats for plotting only; the engines keep exact
``Decimal`` values.  Everything is deterministic in its inputs apart from ``generated_at``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

from vietquant.core.payload import SIMULATION_WARNING
from vietquant.core.payload import metric as _metric

if TYPE_CHECKING:
    from vietquant.market.multiagent import MultiAgentResult
    from vietquant.markets.base import MarketRules
    from vietquant.portfolio import Constraints
    from vietquant.rl.offline_study import OfflineStudy
    from vietquant.rl.tune import TuneResult
    from vietquant.rl.validation import WalkForwardResult
    from vietquant.runtime.noderesult import NodeResult

__all__ = [
    "agents_payload",
    "market_payload",
    "node_payload",
    "offline_payload",
    "portfolio_payload",
    "tune_payload",
    "walk_forward_payload",
]

DEFAULT_OPTIMIZERS = (
    "equal_weight",
    "inverse_volatility",
    "min_variance",
    "risk_parity",
    "hrp",
    "max_sharpe",
)
_NS_PER_MS = 1_000_000


def _stamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _clean(values: Sequence[float]) -> list[float]:
    """Floats with non-finite values rejected: payloads must be plain finite JSON."""
    out = [float(v) for v in values]
    if not all(math.isfinite(v) for v in out):
        raise ValueError("payload series must be finite")
    return out


# ------------------------------------------------------------------------------ portfolio


def _leaf_order(cov: Sequence[Sequence[float]]) -> list[int]:
    """Quasi-diagonal asset order of hierarchical risk parity (single linkage).

    Uses the distances of :func:`vietquant.portfolio.hierarchical_risk_parity`:
    ``d_ij = sqrt((1 - rho_ij) / 2)`` and the Euclidean distance between columns of ``d``.
    """
    from vietquant.portfolio.covariance import cov_to_corr
    from vietquant.portfolio.optimize import _leaf_order as leaf_order
    from vietquant.portfolio.optimize import _linkage

    n = len(cov)
    if n < 3:
        return list(range(n))
    corr, _ = cov_to_corr(cov)
    d = [
        [math.sqrt(max(0.0, 0.5 * (1.0 - max(-1.0, min(1.0, corr[i][j]))))) for j in range(n)]
        for i in range(n)
    ]
    dbar = [
        [math.sqrt(sum((d[i][k] - d[j][k]) ** 2 for k in range(n))) for j in range(n)]
        for i in range(n)
    ]
    return leaf_order(_linkage(dbar, "single"), n)


def _frontier(
    cov: Sequence[Sequence[float]],
    mu: Sequence[float],
    constraints: Constraints | None,
    points: int,
    periods: float,
    names: Sequence[str],
) -> tuple[dict[str, list[float]], list[str]]:
    """Efficient frontier: ``points`` minimum-variance portfolios from the minimum-variance return
    up to the highest return the constraints allow, each with at least its target return."""
    from vietquant.portfolio.optimize import Constraints, _variance_floor, minimum_variance
    from vietquant.portfolio.risk import portfolio_volatility

    base = minimum_variance(cov, constraints, names=names)
    lo = sum(w * m for w, m in zip(base.weights, mu, strict=True))
    targets, top = _frontier_targets(cov, mu, constraints, lo, points, names)
    warnings: list[str] = []
    if top < max(mu) - 1e-9 * abs(max(mu)):
        warnings.append(
            f"Efficient frontier ends at {top * periods:.1%} expected return, the highest the "
            "constraints allow."
        )
    vols: list[float] = []
    rets: list[float] = []
    failed = ""
    for target in targets:
        try:
            alloc = _variance_floor(cov, mu, target, constraints or Constraints(), names)
        except ValueError as exc:
            failed = str(exc)
            continue
        vols.append(portfolio_volatility(alloc.weights, cov) * math.sqrt(periods))
        rets.append(sum(w * m for w, m in zip(alloc.weights, mu, strict=True)))
    if failed:
        warnings.append(
            f"Efficient frontier: {len(targets) - len(rets)} of {len(targets)} points could not "
            f"be computed: {failed}"
        )
    _never_falling(vols, rets)
    return {"volatility": vols, "return": [r * periods for r in rets]}, warnings


def _never_falling(risk: list[float], ret: list[float]) -> None:
    """A portfolio that meets a higher return target meets every lower one: where a later point of a
    frontier has less risk (a cardinality heuristic, or solver tolerance), it replaces the earlier
    one."""
    for i in range(len(risk) - 2, -1, -1):
        if risk[i] > risk[i + 1]:
            risk[i], ret[i] = risk[i + 1], ret[i + 1]


def _frontier_targets(
    cov: Sequence[Sequence[float]],
    mu: Sequence[float],
    constraints: Constraints | None,
    lo: float,
    points: int,
    names: Sequence[str],
) -> tuple[list[float], float]:
    """Evenly spaced expected returns from ``lo`` (the minimum-risk portfolio's) to the highest
    one the constraints allow, and that highest one; a single target when they coincide."""
    from vietquant.portfolio.meanrisk import _highest_return

    top = _highest_return(mu, constraints, cov, names).objective
    assert top is not None
    if top - lo <= 1e-9 * abs(top):
        return [lo], top
    # at exactly the maximum the feasible set is a point and the QP solver can fail or call the
    # target unattainable, so the last target stays just inside
    step = (top - lo) / (points - 1)
    return [lo + step * k for k in range(points - 1)] + [top - 1e-9 * (top - lo)], top


def portfolio_payload(
    returns: Any,
    *,
    factors: Any = None,
    optimizers: Sequence[str] = DEFAULT_OPTIMIZERS,
    options: Mapping[str, Mapping[str, Any]] | None = None,
    constraints: Constraints | None = None,
    covariance: str = "ledoit_wolf",
    mu: Sequence[float] | None = None,
    periods_per_year: int = 252,
    risk_free: float = 0.0,
    frontier_points: int = 21,
    title: str = "Portfolio construction",
    subtitle: str | None = None,
) -> dict[str, Any]:
    """The ``kind = "portfolio"`` payload: optimiser weights, risk, frontier and correlations.

    ``returns`` is anything :func:`vietquant.portfolio.as_returns` accepts (periodic simple
    returns, one column per asset).  ``covariance`` names the estimator of
    :func:`vietquant.portfolio.estimate_covariance_ext`; ``mu`` are per-period expected returns
    (default: the sample means).  ``options`` maps an optimiser name to its keyword options (for
    example ``{"mean_variance": {"risk_aversion": 3.0}}``); ``max_sharpe`` receives
    ``risk_free / periods_per_year`` unless overridden.  ``factors`` (same shape as ``returns``,
    same rows) adds the time-series factor decomposition of every portfolio.  Volatility and
    return are annualised with ``periods_per_year``; ``risk_free`` is an annual rate.
    """
    from vietquant.portfolio import (
        cov_to_corr,
        estimate_covariance_ext,
        fit_factor_model,
        mean_returns,
        optimize,
        portfolio_volatility,
        risk_contributions,
    )
    from vietquant.portfolio.covariance import as_returns

    if isinstance(periods_per_year, bool) or not isinstance(periods_per_year, int):
        raise TypeError("periods_per_year must be an integer")
    if periods_per_year < 1:
        raise ValueError("periods_per_year must be positive")
    if not math.isfinite(risk_free):
        raise ValueError("risk_free must be finite")
    if frontier_points < 2:
        raise ValueError("frontier_points must be at least 2")
    names, rows = as_returns(returns)
    n = len(names)
    if n < 2:
        raise ValueError("a portfolio dashboard needs at least two assets")
    if not optimizers or len(set(optimizers)) != len(optimizers):
        raise ValueError("optimizers must be a nonempty list of distinct names")
    cov = estimate_covariance_ext(rows, covariance)
    mean = list(mu) if mu is not None else mean_returns(rows)
    if len(mean) != n:
        raise ValueError("mu must have one value per asset")
    ppy = float(periods_per_year)
    rf = risk_free / ppy
    extra = options or {}
    unknown = sorted(set(extra) - set(optimizers))
    if unknown:
        raise ValueError(f"options given for optimizers that are not listed: {unknown}")

    portfolios: list[dict[str, Any]] = []
    allocations = []
    for method in optimizers:
        opts = dict(extra.get(method, {}))
        if method == "max_sharpe":
            opts.setdefault("risk_free", rf)
        alloc = optimize(method, cov, mu=mean, constraints=constraints, names=names, **opts)
        weights = list(alloc.weights)
        vol = portfolio_volatility(weights, cov) * math.sqrt(ppy)
        ret = sum(w * m for w, m in zip(weights, mean, strict=True)) * ppy
        allocations.append(alloc)
        portfolios.append(
            {
                "name": method,
                "weights": _clean(weights),
                "risk_contributions": _clean(risk_contributions(weights, cov)),
                "volatility": vol,
                "expected_return": ret,
                "sharpe": (ret - risk_free) / vol if vol > 0 else None,
                "effective_n": 1.0 / sum(w * w for w in weights) if any(weights) else None,
                "converged": bool(alloc.converged),
            }
        )

    frontier, warnings = _frontier(cov, mean, constraints, frontier_points, ppy, names)
    corr, vols = cov_to_corr(cov)
    order = _leaf_order(cov)
    assets = [
        {
            "name": names[i],
            "volatility": vols[i] * math.sqrt(ppy),
            "expected_return": mean[i] * ppy,
        }
        for i in range(n)
    ]

    factor: dict[str, Any] | None = None
    if factors is not None:
        by_asset = {name: [row[i] for row in rows] for i, name in enumerate(names)}
        model = fit_factor_model(by_asset, factors)
        if tuple(model.assets) != tuple(names):
            raise ValueError("factor model assets differ from the return columns")
        entries = []
        for alloc in allocations:
            dec = model.decompose(alloc.weights)
            total = dec.total_variance or 1.0
            entries.append(
                {
                    "name": alloc.method,
                    "factor_share": dec.factor_share,
                    "factor_contributions": _clean(
                        [dec.factor_contributions[f] / total for f in model.factors]
                    ),
                    "specific_share": dec.specific_variance / total,
                    "exposures": _clean([dec.exposures[f] for f in model.factors]),
                }
            )
        factor = {
            "factors": list(model.factors),
            "assets": list(model.assets),
            "exposures": [_clean(r) for r in model.exposures],
            "r_squared": _clean(model.r_squared),
            "observations": model.n_obs,
            "portfolios": entries,
        }

    best = max((p for p in portfolios if p["sharpe"] is not None), key=lambda p: p["sharpe"])
    calmest = min(portfolios, key=lambda p: p["volatility"])
    metrics = [
        _metric("assets", "Assets", n, "int"),
        _metric("observations", "Observations", len(rows), "int"),
        _metric("best_sharpe", "Best Sharpe", best["sharpe"], "ratio"),
        _metric("min_volatility", "Min volatility", calmest["volatility"], "pct"),
        _metric("mean_corr", "Mean corr.", _mean_offdiag(corr), "num"),
    ]
    return {
        "kind": "portfolio",
        "title": title,
        "subtitle": subtitle
        or (
            f"{n} assets · {len(rows)} periods · {covariance} covariance · "
            f"annualised with {periods_per_year} periods · best Sharpe {best['name']}"
        ),
        "generated_at": _stamp(),
        "warnings": [
            "In-sample optimisation on caller-supplied or synthetic returns: weights and "
            "Sharpe ratios are not forecasts or evidence of out-of-sample performance.",
            *warnings,
        ],
        "metrics": metrics,
        "periods_per_year": periods_per_year,
        "risk_free": risk_free,
        "covariance": covariance,
        "assets": assets,
        "portfolios": portfolios,
        "frontier": frontier,
        "correlation": {
            "assets": [names[i] for i in order],
            "matrix": [[float(corr[i][j]) for j in order] for i in order],
            "order": "hrp",
        },
        "factor": factor,
    }


def _mean_offdiag(corr: Sequence[Sequence[float]]) -> float:
    n = len(corr)
    return math.fsum(corr[i][j] for i in range(n) for j in range(n) if i != j) / (n * (n - 1))


# ------------------------------------------------------------------------------ runtime


def _ms(ts_ns: int) -> int:
    return ts_ns // _NS_PER_MS


def _max_drawdown(values: Sequence[float]) -> float | None:
    peak = -math.inf
    worst = 0.0
    for v in values:
        peak = max(peak, v)
        if peak > 0:
            worst = min(worst, v / peak - 1.0)
    return worst if values else None


def node_payload(
    result: NodeResult,
    *,
    prices: Mapping[str, Sequence[tuple[int, Any]]] | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """The ``kind = "runtime"`` payload of a backtest, paper or live :class:`NodeResult`.

    ``prices`` optionally maps an instrument id to ``(ts_ns, price)`` pairs (for example bar
    closes) drawn under the fills; without it the price panel connects the fill prices only.
    Positions over time are rebuilt from the fills, starting flat.  Latency (submit to venue
    acknowledgement, submit to first fill) is included only when some order was acknowledged
    after its submission timestamp, which is not the case in a zero-latency simulation.
    """
    from vietquant.runtime.events import OrderState

    first: dict[str, Any] = {}
    last: dict[str, Any] = {}
    ack: dict[str, int] = {}
    for event in result.orders:
        first.setdefault(event.client_order_id, event)
        last[event.client_order_id] = event
        if event.state is OrderState.ACCEPTED:
            ack.setdefault(event.client_order_id, event.ts_init)
    first_fill: dict[str, int] = {}
    for fill in result.fills:
        first_fill.setdefault(fill.client_order_id, fill.ts_init)

    instruments = sorted(
        {e.instrument for e in result.orders}
        | {f.instrument for f in result.fills}
        | {p.instrument for p in result.positions}
        | set(prices or {})
    )
    index = {name: i for i, name in enumerate(instruments)}

    ids = list(last)
    orders = {
        "id": ids,
        "instrument": [index[last[i].instrument] for i in ids],
        "side": [first[i].side.value for i in ids],
        "type": [first[i].order_type for i in ids],
        "quantity": [float(first[i].quantity) for i in ids],
        "price": [None if first[i].price is None else float(first[i].price) for i in ids],
        "t_submit": [_ms(first[i].ts_init) for i in ids],
        "t_end": [_ms(last[i].ts_init) for i in ids],
        "state": [last[i].state.value for i in ids],
        "filled": [float(last[i].filled) for i in ids],
        "reason": [last[i].reason for i in ids],
    }
    states = [s.value for s in OrderState]
    final = [last[i].state.value for i in ids]
    order_states = {"states": states, "counts": [final.count(s) for s in states]}
    order_events = {
        "t": [_ms(e.ts_init) for e in result.orders],
        "state": [e.state.value for e in result.orders],
    }

    fills = {
        "t": [_ms(f.ts_init) for f in result.fills],
        "instrument": [index[f.instrument] for f in result.fills],
        "side": [f.side.value for f in result.fills],
        "price": [float(f.price) for f in result.fills],
        "quantity": [float(f.quantity) for f in result.fills],
        "fee": [float(f.fee) for f in result.fills],
    }

    if prices:
        series = [
            {
                "instrument": index[name],
                "t": [_ms(ts) for ts, _ in pairs],
                "price": [float(p) for _, p in pairs],
            }
            for name, pairs in sorted(prices.items())
        ]
        price_source = "supplied"
    else:
        series = []
        for name in instruments:
            own = [f for f in result.fills if f.instrument == name]
            if own:
                series.append(
                    {
                        "instrument": index[name],
                        "t": [_ms(f.ts_init) for f in own],
                        "price": [float(f.price) for f in own],
                    }
                )
        price_source = "fills"

    times = sorted({f.ts_init for f in result.fills})
    held = {name: Decimal(0) for name in instruments}
    by_time: dict[int, list[Any]] = {}
    for fill in result.fills:
        by_time.setdefault(fill.ts_init, []).append(fill)
    pos_series: dict[str, list[float]] = {name: [] for name in instruments}
    for ts in times:
        for fill in by_time[ts]:
            held[fill.instrument] += fill.quantity if fill.side.value == "buy" else -fill.quantity
        for name in instruments:
            pos_series[name].append(float(held[name]))
    positions = {
        "t": [_ms(ts) for ts in times],
        "series": [
            {"instrument": index[name], "quantity": pos_series[name]}
            for name in instruments
            if any(pos_series[name])
        ],
    }

    events: list[dict[str, Any]] = []
    rejected = {e.client_order_id: e for e in result.orders if e.state is OrderState.REJECTED}
    reported: set[str] = set()
    for log in result.logs:
        if log.level not in ("warning", "error"):
            continue
        mentioned = rejected.keys() & set(re.split(r"[^\w-]+", log.message))
        reported |= mentioned
        events.append(
            {
                "t": _ms(log.ts_init),
                "level": log.level,
                "source": log.source,
                "kind": "kill"
                if log.message.startswith("KILL SWITCH")
                else "reject"
                if mentioned
                else "log",
                "message": log.message,
            }
        )
    for cid, event in rejected.items():
        if cid not in reported:  # rejections the runtime did not log still show up
            events.append(
                {
                    "t": _ms(event.ts_init),
                    "level": "warning",
                    "source": event.instrument,
                    "kind": "reject",
                    "message": f"order {cid} rejected: {event.reason or 'no reason'}",
                }
            )
    events.sort(key=lambda e: (e["t"], e["kind"]))

    acks = [(ack[i] - first[i].ts_init) / _NS_PER_MS for i in ids if i in ack]
    latency = None
    if any(a > 0 for a in acks):
        latency = {
            "ack_ms": acks,
            "fill_ms": [
                (first_fill[i] - first[i].ts_init) / _NS_PER_MS for i in ids if i in first_fill
            ],
        }

    equity = {
        "t": [_ms(ts) for ts, _ in result.equity_curve],
        "value": [float(v) for _, v in result.equity_curve],
    }
    values = equity["value"]
    total_return = values[-1] / values[0] - 1.0 if values and values[0] else None
    rejected = final.count("rejected")
    metrics = [
        _metric("final_equity", "Final equity", values[-1] if values else None, "money"),
        _metric("total_return", "Total return", total_return, "pct"),
        _metric("max_drawdown", "Max drawdown", _max_drawdown(values), "pct"),
        _metric("orders", "Orders", len(ids), "int"),
        _metric("fills", "Fills", len(result.fills), "int"),
        _metric(
            "fees", "Fees paid", float(sum((f.fee for f in result.fills), Decimal(0))), "money"
        ),
        _metric("rejected", "Rejected", rejected, "int"),
        _metric("events", "Events", result.events, "int"),
    ]
    warnings = []
    if result.mode in ("backtest", "paper"):
        warnings.append(SIMULATION_WARNING)
    if result.killed:
        warnings.append(f"Kill switch armed: {result.kill_reason}")
    currency = result.account.currency if result.account is not None else None
    return {
        "kind": "runtime",
        "title": title or f"Trading node · {result.mode}",
        "subtitle": (
            f"mode {result.mode} · {result.events:,} events · {len(ids)} orders · "
            f"{len(result.fills)} fills" + (f" · {currency}" if currency else "")
        ),
        "generated_at": _stamp(),
        "warnings": warnings,
        "metrics": metrics,
        "run": {
            "mode": result.mode,
            "events": result.events,
            "killed": result.killed,
            "kill_reason": result.kill_reason,
            "currency": currency,
        },
        "instruments": instruments,
        "equity": equity,
        "orders": orders,
        "order_states": order_states,
        "order_events": order_events,
        "fills": fills,
        "prices": {"source": price_source, "series": series},
        "positions": positions,
        "events": events,
        "latency": latency,
    }


# ------------------------------------------------------------------------------ markets

_DEFAULT_REFERENCE: dict[str, str] = {
    "vn.hose": "48000",
    "vn.hnx": "25000",
    "vn.upcom": "15000",
    "vn.vn30f": "1300",
    "us.equity": "100",
    "crypto.spot": "50000",
    "crypto.perp": "50000",
    "fx.spot": "1.10",
    "futures.cme": "5000",
}


def _minutes(t: Any) -> float:
    return t.hour * 60 + t.minute + t.second / 60.0


def _holiday_labels(market_id: str, year: int) -> tuple[dict[date, str], dict[date, str], str]:
    """``(holiday names, early-close reasons, source)`` where the repo knows them."""
    if market_id.startswith("vn."):
        from vietquant.markets.vn_calendar import OFFICIAL_HOLIDAYS, holiday_source

        return dict(OFFICIAL_HOLIDAYS.get(year, {})), {}, holiday_source(year)
    if market_id == "us.equity":
        from vietquant.markets.us import nyse_early_closes, nyse_holidays

        return dict(nyse_holidays(year)), dict(nyse_early_closes(year)), "rules"
    return {}, {}, "rules"


def _sessions(sessions: Sequence[Any]) -> list[dict[str, Any]]:
    return [
        {"phase": s.phase.value, "start": _minutes(s.start), "end": _minutes(s.end)}
        for s in sessions
    ]


def _fixed(value: Decimal) -> str:
    return format(value, "f")


def _tick_below(ladder: Any, price: Decimal) -> Decimal:
    """Tick size applying when moving down from ``price`` (a boundary uses the lower step)."""
    return ladder.tick(price - min(t for _, t in ladder.steps) / 2)


def _price_block(rules: MarketRules, reference: Decimal) -> dict[str, Any]:
    ladder = rules.ticks
    steps = [{"from": _fixed(b), "tick": _fixed(t)} for b, t in ladder.steps]
    limits = rules.limits(reference)
    band = None
    boundaries: list[str] = []
    if limits is not None:
        floor, ceiling = limits
        boundaries = [_fixed(b) for b, _ in ladder.steps[1:] if floor < b <= ceiling]
        up = 0
        price = reference
        while price < ceiling:
            price += ladder.tick(price)
            up += 1
        down = 0
        price = reference
        while price > floor:
            price -= _tick_below(ladder, price)
            down += 1
        band = {
            "pct": float(rules.band.pct) if rules.band is not None else None,
            "floor": _fixed(floor),
            "ceiling": _fixed(ceiling),
            "ticks_to_ceiling": up,
            "ticks_to_floor": down,
            "tick_boundaries": boundaries,
        }
    rows: list[dict[str, Any]] = []
    price = ladder.round(reference)
    above = []
    cursor = price
    for _ in range(6):
        cursor += ladder.tick(cursor)
        above.append(cursor)
    below = []
    cursor = price
    for _ in range(6):
        cursor -= _tick_below(ladder, cursor)
        below.append(cursor)
    for level in [*reversed(above), price, *below]:
        kind = "reference" if level == price else "level"
        outside = limits is not None and not limits[0] <= level <= limits[1]
        rows.append(
            {
                "price": _fixed(level),
                "tick": _fixed(ladder.tick(level)),
                "kind": kind,
                "outside_band": outside,
            }
        )
    return {
        "reference": _fixed(reference),
        "currency": rules.currency,
        "steps": steps,
        "band": band,
        "ladder": rows,
    }


def market_payload(
    market_id: str,
    year: int,
    *,
    reference: Decimal | str | int | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """The ``kind = "markets"`` payload of one venue profile and one calendar year.

    Shows the year's holidays and early closes, the regular and special session schedule with
    its phases, the tick ladder and the daily price band around ``reference`` (default: a
    typical price for the built-in venues).  Everything comes from the
    :class:`~vietquant.markets.base.MarketRules` of ``market_id``; nothing is fetched.  Trading
    days are trade dates: an evening booked on the next trade date (a Globex Sunday) does not
    count, and a day whose trading is all booked on the next one (a Globex holiday) is a closure.
    """
    from vietquant.markets import get_rulebook, resolve_market
    from vietquant.markets.rulebook import halt_status

    rules = resolve_market(market_id)
    ended = halt_status(get_rulebook(market_id))["halt_reason"]  # vn.hnx after 2026-12-23
    if isinstance(year, bool) or not isinstance(year, int) or not 1900 <= year <= 2200:
        raise ValueError("year must be an integer between 1900 and 2200")
    if reference is None:
        if market_id in _DEFAULT_REFERENCE:
            ref = Decimal(_DEFAULT_REFERENCE[market_id])
        else:
            ref = rules.ticks.steps[-1][0] or rules.ticks.steps[-1][1] * 1000
    else:
        try:
            ref = Decimal(str(reference))
        except InvalidOperation:
            raise ValueError(f"reference must be a decimal number, got {reference!r}") from None
    if not (ref.is_finite() and ref > 0):
        raise ValueError("reference must be a positive finite number")

    cal = rules.calendar
    names, early_names, source = _holiday_labels(market_id, year)
    # the close of a day's own sessions: an evening booked on the next trade date does not count
    regular_end = max((s.end for s in cal.regular if not s.next_day), default=None)
    exceptions: list[dict[str, Any]] = []
    special_days: dict[tuple[Any, ...], list[date]] = {}
    trading = 0
    day = date(year, 1, 1)
    while day.year == year:
        if day.weekday() in cal.weekmask:
            if not cal.is_trade_date(day):
                # a closed day, or a special day whose trading is all booked on the next trade
                # date (a Globex holiday); a regular Sunday evening is neither
                if not cal.is_trading_day(day) or day in cal.special:
                    exceptions.append(
                        {"date": day.isoformat(), "kind": "holiday", "label": names.get(day, "")}
                    )
            else:
                trading += 1
                if day in cal.special:
                    sessions = cal.sessions(day)
                    end = max((s.end for s in sessions if not s.next_day), default=None)
                    early = regular_end is not None and end is not None and end < regular_end
                    label = early_names.get(day, "early close" if early else "special schedule")
                    exceptions.append(
                        {"date": day.isoformat(), "kind": "early" if early else "special",
                         "label": label}
                    )  # fmt: skip
                    key = tuple((s.phase, s.start, s.end) for s in sessions)
                    special_days.setdefault(key, []).append(day)
        day += timedelta(days=1)

    kind_of = {e["date"]: e["kind"] for e in exceptions}
    schedules = []
    for days in sorted(special_days.values(), key=lambda days: days[0]):
        schedules.append(
            {
                "label": "early close" if kind_of[days[0].isoformat()] == "early" else "special",
                "dates": [d.isoformat() for d in days],
                "sessions": _sessions(cal.sessions(days[0])),
            }
        )
    holidays = sum(1 for e in exceptions if e["kind"] == "holiday")
    early = sum(1 for e in exceptions if e["kind"] == "early")
    fees = rules.fees
    metrics = [
        _metric("trading_days", "Trading days", trading, "int"),
        _metric("holidays", "Closures", holidays, "int"),
        _metric("early_closes", "Early closes", early, "int"),
        _metric("lot_size", "Lot size", float(rules.lot_size), "num"),
        _metric("settlement_days", "Settlement (T+n)", rules.settlement_days, "int"),
        _metric("band", "Daily price band", float(rules.band.pct) if rules.band else None, "pct"),
        _metric("commission", "Commission", float(fees.commission_bps), "bps"),
        _metric("sell_tax", "Sell tax", float(fees.sell_tax_bps), "bps"),
    ]
    return {
        "kind": "markets",
        "title": title or f"{rules.name} · {year}",
        "subtitle": f"{rules.id} · {rules.currency} · {cal.tz} · calendar source: {source}",
        "generated_at": _stamp(),
        "warnings": [
            *([f"Ended: {ended}."] if ended else []),
            "Venue rules are modelled from public exchange documents; broker commissions, "
            "taxes and margins are defaults to override. Check the exchange before trading.",
        ],
        "metrics": metrics,
        "market": {
            "id": rules.id,
            "name": rules.name,
            "currency": rules.currency,
            "timezone": str(cal.tz),
            "order_types": list(rules.order_types),
            "allow_short": rules.allow_short,
            "sell_unsettled": rules.sell_unsettled,
            "odd_lot_allowed": rules.odd_lot_allowed,
            "notes": list(rules.notes),
        },
        "calendar": {
            "year": year,
            "weekmask": sorted(cal.weekmask),
            "source": source,
            "exceptions": exceptions,
        },
        "sessions": {"regular": _sessions(cal.regular), "special": schedules},
        "prices": _price_block(rules, ref),
    }


# ------------------------------------------------------------------------------ agents


def agents_payload(
    result: MultiAgentResult,
    *,
    title: str | None = None,
    horizon_s: float = 1.0,
    max_lag: int = 20,
    depth: int | None = None,
) -> dict[str, Any]:
    """The order-book dashboard payload of an agent-based run plus its ``stylised`` section.

    Wraps :meth:`MultiAgentResult.book_payload` and adds the log returns of the mid price over
    ``horizon_s`` with the autocorrelations of returns and absolute returns, the quantities
    :meth:`MultiAgentResult.stylised_facts` reports, and extra KPI tiles for them.
    """
    facts = result.stylised_facts(horizon_s, max_lag=max_lag)
    snaps = result.simulation.snapshots
    interval_s = (snaps[1].ts_ns - snaps[0].ts_ns) / 1e9
    step = round(horizon_s / interval_s)
    sampled = result.mids()[::step]
    returns = [math.log(b / a) for a, b in zip(sampled, sampled[1:], strict=False)]
    if len(returns) != facts["n_returns"]:
        raise RuntimeError("stylised return count disagrees with stylised_facts")
    payload = result.book_payload(title, depth=depth)
    payload["stylised"] = {
        "horizon_s": float(horizon_s),
        "n_returns": len(returns),
        "returns": _clean(returns),
        "return_std": facts["return_std"],
        "skewness": facts["skewness"],
        "kurtosis": facts["kurtosis"],
        "hill_alpha": facts["hill_alpha"],
        "acf_returns": _clean(facts["acf_returns"]),
        "acf_abs": _clean(facts["acf_abs"]),
        "white_noise_band": facts["white_noise_band"],
        "fat_tails": bool(facts["fat_tails"]),
        "volatility_clustering": bool(facts["volatility_clustering"]),
    }
    payload["metrics"] += [
        _metric("kurtosis", "Return kurtosis", facts["kurtosis"], "num"),
        _metric("hill_alpha", "Tail index (Hill)", facts["hill_alpha"], "num"),
        _metric("acf_abs_1", "|r| ACF lag 1", facts["acf_abs"][0], "num"),
    ]
    return payload


# ------------------------------------------------------------------------------ reinforcement


def _opt(value: Any) -> float | None:
    """A finite float or ``None`` (NaN, infinities and ``None`` all become ``None``)."""
    if value is None or isinstance(value, bool):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _json_safe(value: Any) -> Any:
    """Plain JSON data: tuples become lists, non-finite floats ``None``, unknown objects ``str``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, Sequence):
        return [_json_safe(v) for v in value]
    return str(value)


def _columns_of(table: Any) -> dict[str, list[Any]]:
    """Column-oriented dict of a :class:`~vietquant.tables.Table` or a mapping of columns."""
    data = table.to_dict() if hasattr(table, "to_dict") else dict(table)
    return {str(k): list(v) for k, v in data.items()}


def _epoch_ms(stamp: str) -> int:
    parsed = datetime.fromisoformat(stamp)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return int(parsed.timestamp() * 1000)


def walk_forward_payload(result: WalkForwardResult, *, title: str | None = None) -> dict[str, Any]:
    """Dashboard payload (``kind = "rl_walk_forward"``) of a :func:`walk_forward` result.

    Keys: ``policies`` (the agent first, then the baselines), ``reference`` (the policy the paired
    differences are measured against, or ``None``), ``config``, ``folds`` (columns ``fold, policy,
    train_start, train_end, test_start, test_end`` and the numeric fold metrics; one row per fold
    and policy), ``stitched`` (``t`` epoch milliseconds or ``None``, ``series`` of
    ``{policy, equity}``) and ``comparison`` (the paired comparison table, columns as in
    :class:`WalkForwardResult`).
    """
    policies = list(result.stitched)
    cmp = _columns_of(result.comparison)
    agent = policies[0]
    ref_rows = [
        i for i, p in enumerate(cmp["diff_mean"]) if p is None and cmp["policy"][i] != agent
    ]
    reference = cmp["policy"][ref_rows[0]] if ref_rows else None

    def row_of(name: str) -> int:
        return cmp["policy"].index(name)

    a = row_of(agent)
    folds = result.folds
    text_keys = ("policy", "train_start", "train_end", "test_start", "test_end")
    num_keys = (
        "episode_return",
        "total_return",
        "sharpe",
        "max_drawdown",
        "turnover",
        "cost_pct",
        "steps",
    )
    fold_cols: dict[str, list[Any]] = {"fold": [int(f["fold"]) for f in folds]}
    for key in text_keys:
        fold_cols[key] = [str(f[key]) for f in folds]
    for key in num_keys:
        fold_cols[key] = [_opt(f[key]) for f in folds]
    n_equity = {len(v) for v in result.stitched.values()}
    t_ms = (
        [_epoch_ms(s) for s in result.stitched_ts]
        if len(n_equity) == 1 and len(result.stitched_ts) == next(iter(n_equity))
        else None
    )
    metrics = [
        _metric("folds", "Folds", cmp["folds"][a], "int"),
        _metric("mean_fold_return", "Mean fold return", cmp["mean_fold_return"][a], "pct"),
        _metric("stitched_return", "Stitched return", cmp["stitched_return"][a], "pct"),
        _metric("stitched_sharpe", "Stitched Sharpe", cmp["stitched_sharpe"][a], "ratio"),
        _metric("stitched_max_drawdown", "Max drawdown", cmp["stitched_max_drawdown"][a], "pct"),
    ]
    if reference is not None:
        r = row_of(reference)
        metrics += [
            _metric("ref_stitched_return", "Reference return", cmp["stitched_return"][r], "pct"),
            _metric("diff_mean", "Fold return vs ref.", cmp["diff_mean"][a], "pct"),
            _metric("diff_pvalue", "Paired p-value", cmp["diff_pvalue"][a], "num"),
            _metric("win_rate", "Folds beating ref.", cmp["win_rate"][a], "pct"),
        ]
    comparison: dict[str, list[Any]] = {"policy": [str(p) for p in cmp["policy"]]}
    for key, values in cmp.items():
        if key != "policy":
            comparison[key] = [_opt(v) for v in values]
    return {
        "kind": "rl_walk_forward",
        "title": title or "Walk-forward validation",
        "subtitle": f"agent {agent}" + (f" vs reference {reference}" if reference else ""),
        "generated_at": _stamp(),
        "metrics": metrics,
        "warnings": [SIMULATION_WARNING],
        "policies": [str(p) for p in policies],
        "reference": reference,
        "config": _json_safe(result.config),
        "folds": fold_cols,
        "stitched": {
            "t": t_ms,
            "series": [
                {"policy": str(name), "equity": _clean(curve)}
                for name, curve in result.stitched.items()
            ],
        },
        "comparison": comparison,
    }


_SELECTION_KEYS = (
    "n_configs",
    "best_score",
    "score_std_across_configs",
    "expected_max_null",
    "sharpe",
    "psr_zero",
    "dsr",
    "bootstrap_optimism",
    "corrected_score",
    "pvalue_bonferroni",
)


def tune_payload(result: TuneResult, *, title: str | None = None) -> dict[str, Any]:
    """Dashboard payload (``kind = "rl_tune"``) of a :class:`~vietquant.rl.tune.TuneResult`.

    Keys: ``method``, ``maximize``, ``trials`` (columns ``trial, config, bracket, rung, budget,
    score, seconds`` plus ``params`` as JSON strings), ``best`` (``trial``, ``config``, ``budget``,
    ``score``, ``params``, ``metrics``) and ``selection`` (every key of
    :func:`~vietquant.rl.tune.selection_report`; absent diagnostics are ``None``).
    """
    import json

    trials = result.trials
    best = result.best
    selection: dict[str, Any] = {k: _opt(result.selection.get(k)) for k in _SELECTION_KEYS}
    basis = result.selection.get("sharpe_basis")
    selection["sharpe_basis"] = None if basis is None else str(basis)
    reason = result.selection.get("corrected_score_reason")
    selection["corrected_score_reason"] = None if reason is None else str(reason)
    metrics = [
        _metric("n_configs", "Configurations", result.n_configs, "int"),
        _metric("n_evaluations", "Evaluations", result.n_evaluations, "int"),
        _metric("total_budget", "Total budget", result.total_budget, "int"),
        _metric("best_score", "Best score", best.score, "num"),
        _metric("corrected_score", "Corrected score", selection["corrected_score"], "num"),
        _metric("dsr", "Deflated Sharpe", selection["dsr"], "num"),
        _metric("pvalue_bonferroni", "Bonferroni p", selection["pvalue_bonferroni"], "num"),
    ]
    return {
        "kind": "rl_tune",
        "title": title or f"Hyper-parameter search ({result.method})",
        "generated_at": _stamp(),
        "metrics": metrics,
        "warnings": [SIMULATION_WARNING],
        "method": result.method,
        "maximize": bool(result.maximize),
        "trials": {
            "trial": [t.id for t in trials],
            "config": [t.config for t in trials],
            "bracket": [t.bracket for t in trials],
            "rung": [t.rung for t in trials],
            "budget": [t.budget for t in trials],
            "score": _clean([t.score for t in trials]),
            "seconds": [_opt(t.seconds) for t in trials],
            "params": [json.dumps(_json_safe(t.params), sort_keys=True) for t in trials],
        },
        "best": {
            "trial": best.id,
            "config": best.config,
            "budget": best.budget,
            "score": float(best.score),
            "params": _json_safe(best.params),
            "metrics": {k: _opt(v) for k, v in best.metrics.items()},
        },
        "selection": selection,
    }


_OFFLINE_ESTIMATE_COLUMNS = ("estimate", "ci_low", "ci_high", "ess_fraction", "n_episodes")


def offline_payload(study: OfflineStudy) -> dict[str, Any]:
    """Dashboard payload (``kind = "rl_offline"``) of a ``rl.offline_study.OfflineStudy``.

    Only ``study.summary`` and ``study.tables`` are read.  Keys: ``summary`` (JSON-safe copy of the
    study summary), ``estimates`` (columns ``policy, method, estimate, ci_low, ci_high,
    ess_fraction, n_episodes``; method ``online`` is the Monte-Carlo truth), ``dataset`` (columns
    ``episode, return, steps``) and, when the study fitted agents, ``fit`` (``agent, iteration``
    plus the diagnostics present).
    """
    summary = _json_safe(study.summary)
    tables = study.tables
    est = _columns_of(tables["estimates"])
    estimates: dict[str, list[Any]] = {
        "policy": [str(p) for p in est["policy"]],
        "method": [str(m) for m in est["method"]],
    }
    for key in _OFFLINE_ESTIMATE_COLUMNS:
        estimates[key] = [_opt(v) for v in est.get(key, [None] * len(est["policy"]))]
    data = _columns_of(tables["dataset"])
    dataset = {
        "episode": [int(v) for v in data["episode"]],
        "return": _clean(data["return"]),
        "steps": [int(v) for v in data["steps"]],
    }
    payload: dict[str, Any] = {
        "kind": "rl_offline",
        "title": str(summary.get("title") or "Offline policy evaluation"),
        "generated_at": _stamp(),
        "warnings": [str(w) for w in summary.get("warnings", [])] + [SIMULATION_WARNING],
        "summary": summary,
        "estimates": estimates,
        "dataset": dataset,
    }
    if "fit" in tables:
        fit = _columns_of(tables["fit"])
        if fit.get("agent"):
            payload["fit"] = {
                "agent": [str(v) for v in fit["agent"]],
                "iteration": _clean(fit["iteration"]),
                **{
                    k: [_opt(v) for v in vals]
                    for k, vals in fit.items()
                    if k not in ("agent", "iteration")
                },
            }
    info = summary.get("dataset") or {}
    online = [
        v
        for p, m, v in zip(
            estimates["policy"], estimates["method"], estimates["estimate"], strict=True
        )
        if m == "online" and p == summary.get("best_online")
    ]
    payload["metrics"] = [
        _metric("episodes", "Logged episodes", info.get("episodes"), "int"),
        _metric("transitions", "Transitions", info.get("transitions"), "int"),
        _metric("behaviour_return", "Behaviour mean return", info.get("mean_return"), "num"),
        _metric("best_online", "Best online value", online[0] if online else None, "num"),
        _metric("policies", "Policies compared", len(summary.get("policies", [])), "int"),
    ]
    return payload
