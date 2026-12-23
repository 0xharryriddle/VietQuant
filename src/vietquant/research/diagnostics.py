"""Automatic backtest diagnostics: ranked, capped, structured findings.

:func:`diagnose` reads one :class:`~vietquant.backtest.result.BacktestResult` and returns what is
wrong or fragile in it, as findings an agent or a dashboard can act on.  Each finding is a plain
dict ``{id, severity, title, evidence: {count, samples}, fix}``; ``severity`` is ``info``,
``warn`` or ``high``; ``samples`` holds at most five short strings.  The list is sorted by
severity (check order breaks ties), capped at ``limit`` and ``truncated`` counts what the cap
dropped.

Only data the result records is used: fills, final order states and their reasons, margin events,
the equity, exposure and benchmark curves, and the strategy's parameters.  A check whose input is
absent (no benchmark, no inferable warm-up) is skipped, never guessed.  The only randomness is a
seeded block bootstrap, so the same result gives the same findings.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from vietquant import analytics as va
from vietquant.backtest.execution import SyntheticFill
from vietquant.backtest.result import BacktestResult
from vietquant.core.domain import Instrument, OrderStatus


def _n(count: int, noun: str) -> str:
    """``count`` with ``noun`` pluralised (``1 order``, ``2 orders``)."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _were(count: int) -> str:
    return "was" if count == 1 else "were"


__all__ = ["diagnose"]

MAX_FINDINGS = 10
MAX_SAMPLES = 5
MIN_ROUND_TRIPS = 30
CONCENTRATION_SHARE = 0.5
LUCKY_SHARE = 0.2
LUCKY_BLOCK = 5
LUCKY_RESAMPLES = 400
LUCKY_MIN_RETURNS = 30
COST_DRAG = 0.5
IDLE_EXPOSURE = 0.2
MAX_PARAMS = 10
_SEVERITY = {"high": 0, "warn": 1, "info": 2}
_LOOKBACK_PARAMS = ("warmup", "slow", "lookback", "window", "period", "span", "long")

#: Named windows ``(label, first day, last day)`` reported when the run covers them.
CRISIS_WINDOWS = (
    ("2008 GFC", "2008-01-01", "2008-12-31"),
    ("2020 COVID crash", "2020-02-20", "2020-04-30"),
    ("2022 rate shock", "2022-01-01", "2022-12-31"),
    ("VN 2022 drawdown", "2022-04-01", "2022-11-30"),
)
_MIN_WINDOW_POINTS = 5


def _finding(
    id_: str, severity: str, title: str, count: int, samples: Sequence[str], fix: str
) -> dict[str, Any]:
    return {
        "id": id_,
        "severity": severity,
        "title": title,
        "evidence": {"count": count, "samples": list(samples)[:MAX_SAMPLES]},
        "fix": fix,
    }


def _day(ts_ns: int) -> str:
    return datetime.fromtimestamp(ts_ns / 1e9, UTC).strftime("%Y-%m-%d")


def _rejections(result: BacktestResult, needles: Sequence[str]) -> list[str]:
    """``"SYMBOL day: reason"`` of every rejected order whose reason contains a needle."""
    found = []
    for record in result.orders:
        if record.status is OrderStatus.REJECTED and any(n in record.reason for n in needles):
            order = record.order
            found.append(f"{order.symbol} {_day(order.ts_ns)}: {record.reason}")
    return found


def _fill_rows(result: BacktestResult, instruments: Mapping[str, Instrument]) -> list[dict]:
    return [
        {
            "ts_ns": f.ts_ns,
            "symbol": f.symbol,
            "side": f.side.value,
            "quantity": float(f.quantity),
            "price": float(f.price),
            "fee": float(f.fee),
            "multiplier": float(instruments[f.symbol].multiplier)
            if f.symbol in instruments
            else 1.0,
        }
        for f in result.fills
    ]


def _equity(result: BacktestResult) -> list[float]:
    """Equity with external cash flows removed (time-weighted chain), as the summary uses."""
    equity = [float(v) for v in result.equity]
    if not any(result.flows):
        return equity
    chained = [equity[0]]
    for r in result.returns():
        chained.append(chained[-1] * (1.0 + r))
    return chained


def _lookback(params: Mapping[str, object]) -> int | None:
    values = [
        v
        for k in _LOOKBACK_PARAMS
        if isinstance(v := params.get(k), int) and not isinstance(v, bool) and v > 0
    ]
    return max(values) if values else None


# --------------------------------------------------------------------------- checks


def _few_trades(ctx: _Ctx) -> list[dict]:
    n = len(ctx.trips)
    if n >= MIN_ROUND_TRIPS:
        return []
    hint = ""
    returns = ctx.returns
    sr = va.sharpe_ratio(returns, periods_per_year=1) if len(returns) > 3 else None
    if sr is not None and sr > 0:
        need = va.min_track_record_length(
            sr, 0.0, va.skewness(returns) or 0.0, va.kurtosis(returns) or 3.0
        )
        if need is not None:
            hint = f" At this Sharpe the minimum track record is about {need} observations."
    return [
        _finding(
            "few_trades",
            "high" if n < MIN_ROUND_TRIPS // 3 else "warn",
            f"Only {n} round trips: the Sharpe ratio is unreliable",
            n,
            [f"{t['symbol']} {_day(t['exit_ts_ns'])}: pnl {t['pnl']:.2f}" for t in ctx.trips[:5]],
            f"Test on more history or more symbols until there are at least {MIN_ROUND_TRIPS} "
            f"round trips, and read the probabilistic Sharpe, not the point estimate.{hint}",
        )
    ]


def _concentration(ctx: _Ctx) -> list[dict]:
    pnls = sorted((float(t["pnl"]) for t in ctx.trips), reverse=True)
    total = sum(pnls)
    if len(pnls) < 5 or total <= 0:
        return []
    top1, top3 = pnls[0] / total, sum(pnls[:3]) / total
    if top3 <= CONCENTRATION_SHARE:
        return []
    return [
        _finding(
            "concentration",
            "high" if top1 > CONCENTRATION_SHARE else "warn",
            f"The top 3 trades make {top3:.0%} of the total profit",
            3,
            [
                f"trade #{i + 1}: pnl {p:.2f} ({p / total:.0%} of total)"
                for i, p in enumerate(pnls[:3])
            ],
            "The edge rests on a few outliers. Re-run without the best trades; if the result "
            "disappears, widen the sample or find what makes those trades special.",
        )
    ]


def _lucky_curve(ctx: _Ctx) -> list[dict]:
    returns = ctx.returns
    n = len(returns)
    if n < LUCKY_MIN_RETURNS or sum(returns) <= 0 or ctx.seed is None:
        return []
    rng = random.Random(ctx.seed)
    block = min(LUCKY_BLOCK, n)
    n_blocks = math.ceil(n / block)
    losing = 0
    for _ in range(LUCKY_RESAMPLES):
        total = 0.0
        for _ in range(n_blocks):
            start = rng.randrange(n - block + 1)
            total += math.fsum(returns[start : start + block])
        if total <= 0.0:  # mean <= 0 is Sharpe <= 0
            losing += 1
    share = losing / LUCKY_RESAMPLES
    if share <= LUCKY_SHARE:
        return []
    return [
        _finding(
            "lucky_curve",
            "high" if share > 0.4 else "warn",
            f"{share:.0%} of block-bootstrapped curves have a Sharpe of 0 or less",
            losing,
            [f"{losing} of {LUCKY_RESAMPLES} resamples (block {block}, seed {ctx.seed})"],
            "The positive Sharpe could be luck of the path. Lengthen the sample, test out of "
            "sample, and count every trial you ran (deflated Sharpe).",
        )
    ]


def _band_lock(ctx: _Ctx) -> list[dict]:
    hits = _rejections(ctx.result, ("daily band", "price band"))
    if not hits:
        return []
    return [
        _finding(
            "limit_locked_attempts",
            "warn",
            f"{_n(len(hits), 'order')} {_were(len(hits))} rejected outside the daily price band",
            len(hits),
            hits,
            "Price orders inside the floor/ceiling of the day, or use market-to-limit; a "
            "ceiling-locked stock cannot be bought and a floor-locked one cannot be sold.",
        )
    ]


def _t2_blocked(ctx: _Ctx) -> list[dict]:
    hits = _rejections(ctx.result, ("shares are settled", "shares are listed"))
    if not hits:
        return []
    return [
        _finding(
            "t2_blocked",
            "warn",
            f"{_n(len(hits), 'sell')} {_were(len(hits))} blocked "
            "because the shares were not settled",
            len(hits),
            hits,
            "Hold positions at least the settlement period (T+n) before the exit, or size "
            "sells to the settled quantity; the strategy assumes it can turn over faster.",
        )
    ]


def _lot_rejections(ctx: _Ctx) -> list[dict]:
    hits = _rejections(ctx.result, ("lot size", "board lot", "odd lot", "whole number of shares"))
    if not hits:
        return []
    return [
        _finding(
            "lot_rejections",
            "warn",
            f"{_n(len(hits), 'order')} {_were(len(hits))} rejected on lot or odd-lot rules",
            len(hits),
            hits,
            "Round order quantities down to a multiple of the lot size (100 on HOSE/HNX) "
            "before submitting.",
        )
    ]


def _leverage(ctx: _Ctx) -> list[dict]:
    out = []
    hits = _rejections(ctx.result, ("leverage limit",))
    if hits:
        out.append(
            _finding(
                "leverage_rejects",
                "warn",
                f"{_n(len(hits), 'order')} {_were(len(hits))} rejected by the leverage limit",
                len(hits),
                hits,
                "Size positions to the account's max_leverage, or raise it only if the "
                "broker really lends that much.",
            )
        )
    events = [e for e in ctx.result.margin_events if e.kind in ("call", "unmet", "deficit")]
    if events:
        calls = sum(1 for e in events if e.kind == "call")
        out.append(
            _finding(
                "margin_calls",
                "high",
                f"{_n(calls, 'margin call')} hit the account",
                len(events),
                [
                    f"{_day(e.ts_ns)} {e.kind}: equity {e.equity}, requirement {e.requirement}"
                    for e in events
                ],
                "Cut leverage or add a position-level stop; a live account would have been "
                "force-liquidated at these points.",
            )
        )
    return out


def _cost_drag(ctx: _Ctx) -> list[dict]:
    result = ctx.result
    if not ctx.fills or not result.equity:
        return []
    fees = math.fsum(f["fee"] for f in ctx.fills)
    # Dollar fees belong with dollar P&L, not a TWR index. The first equity mark
    # includes initial funding; subsequent deposits and withdrawals are not returns.
    net = float(result.equity[-1] - result.equity[0] - sum(result.flows[1:]))
    if fees == 0:
        notional = math.fsum(
            row["quantity"] * row["price"] * row["multiplier"]
            for fill, row in zip(result.fills, ctx.fills, strict=True)
            if not isinstance(fill, SyntheticFill)
        )
        if notional <= 0:
            return []
        samples = [f"traded notional {notional:.2f}; P&L after flows {net:.2f}"]
        if net > 0:
            samples.append(f"break-even extra cost {10_000 * net / notional:.2f} bps per side")
        else:
            samples.append("no positive P&L to absorb an extra cost")
        return [
            _finding(
                "costs_not_modelled",
                "warn",
                "No transaction fees were charged",
                sum(not isinstance(f, SyntheticFill) for f in result.fills),
                samples,
                "Stress commission, taxes and slippage. The fee sensitivity holds fills fixed; "
                "it is not a forecast and does not rule out price impact already in the fills.",
            )
        ]
    gross = net + fees
    if gross <= 0 or fees / gross <= COST_DRAG:
        return []
    ratio = fees / gross
    turnover = va.turnover(
        ctx.fills, [float(v) for v in result.equity] if any(result.flows) else ctx.equity
    )
    samples = [f"fees+tax {fees:.2f} of gross P&L {gross:.2f} ({ratio:.0%})"]
    if turnover is not None:
        samples.append(f"one-way turnover {turnover:.1f}x average equity")
    return [
        _finding(
            "high_turnover",
            "high" if ratio >= 1.0 else "warn",
            f"Fees and tax eat {ratio:.0%} of the gross profit",
            len(ctx.fills),
            samples,
            "Trade less: widen the signal threshold, lengthen the holding period or rebalance "
            "less often, and re-test with the market's real fees and sell tax.",
        )
    ]


def cash_interest_earned(result: BacktestResult) -> bool:
    """Whether the account booked positive interest on cash (``financing.cash_apr``)."""
    return any(e.kind == "cash_interest" and e.amount > 0 for e in result.ledger)


def _idle_capital(ctx: _Ctx) -> list[dict]:
    pairs = [
        (float(g), e) for g, e in zip(ctx.result.gross_exposure, ctx.equity, strict=True) if e > 0
    ]
    if not pairs:
        return []
    mean = math.fsum(g / e for g, e in pairs) / len(pairs)
    if mean >= IDLE_EXPOSURE:
        return []
    return [
        _finding(
            "idle_capital",
            "warn",
            f"The account is invested only {mean:.0%} of the time on average",
            len(pairs),
            [f"mean gross exposure {mean:.1%} of equity over {len(pairs)} bars"],
            (
                "Idle cash earns only the financing cash rate here"
                if cash_interest_earned(ctx.result)
                else "Cash earns nothing here"
            )
            + ": raise position size, add symbols, or compare the result with the same risk on "
            "a smaller capital base.",
        )
    ]


def _benchmark(ctx: _Ctx) -> list[dict]:
    bench = ctx.result.benchmark_equity
    if bench is None or len(bench) != len(ctx.equity) or len(bench) < 3:
        return []
    b = [float(v) for v in bench]
    if b[0] <= 0 or ctx.equity[0] <= 0:
        return []
    s_ret, b_ret = ctx.equity[-1] / ctx.equity[0] - 1.0, b[-1] / b[0] - 1.0
    s_vol, b_vol = _stdev(va.simple_returns(ctx.equity)), _stdev(va.simple_returns(b))
    if s_ret >= b_ret or s_vol <= b_vol:
        return []
    return [
        _finding(
            "benchmark_beats_strategy",
            "warn",
            "The benchmark returned more with less volatility",
            1,
            [
                f"strategy {s_ret:.1%} return, {s_vol:.2%} per-bar volatility",
                f"benchmark {b_ret:.1%} return, {b_vol:.2%} per-bar volatility",
            ],
            "A buy-and-hold of the benchmark dominates this strategy; justify the extra "
            "risk or drop the idea.",
        )
    ]


def _stdev(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))


def _warmup(ctx: _Ctx) -> list[dict]:
    n = _lookback(ctx.result.strategy_params)
    stamps = ctx.result.timestamps
    if n is None or n >= len(stamps):
        return []
    cutoff = stamps[n - 1]
    early = [f for f in ctx.result.fills if f.ts_ns <= cutoff]
    if not early:
        return []
    return [
        _finding(
            "warmup_trades",
            "warn",
            f"{_n(len(early), 'fill')} happened inside the first {n} bars, "
            "before the indicators warm up",
            len(early),
            [f"{f.symbol} {f.side.value} {f.quantity} on {_day(f.ts_ns)}" for f in early],
            f"Do not trade before {n} bars of history exist, or start the backtest {n} bars "
            "earlier and drop that stretch from the metrics.",
        )
    ]


def _crises(ctx: _Ctx) -> list[dict]:
    stamps = ctx.result.timestamps
    rows = []
    for label, first, last in CRISIS_WINDOWS:
        lo = int(datetime.fromisoformat(first).replace(tzinfo=UTC).timestamp() * 1e9)
        hi = int(datetime.fromisoformat(last + "T23:59:59").replace(tzinfo=UTC).timestamp() * 1e9)
        idx = [i for i, t in enumerate(stamps) if lo <= t <= hi]
        if len(idx) < _MIN_WINDOW_POINTS:
            continue
        curve = ctx.equity[idx[0] : idx[-1] + 1]
        if curve[0] <= 0:
            continue
        drawdown = va.max_drawdown(curve)[0]
        rows.append(
            f"{label} ({first}..{last}): return {curve[-1] / curve[0] - 1.0:.1%}, "
            f"max drawdown {abs(drawdown):.1%}"
        )
    if not rows:
        return []
    return [
        _finding(
            "crisis_periods",
            "info",
            f"The run covers {_n(len(rows), 'named stress window')}",
            len(rows),
            rows,
            "Compare these returns with the full-period numbers; a strategy that only works "
            "outside stress has hidden tail risk.",
        )
    ]


def _param_count(ctx: _Ctx) -> list[dict]:
    names = sorted(ctx.result.strategy_params)
    if len(names) <= MAX_PARAMS:
        return []
    return [
        _finding(
            "param_count",
            "warn",
            f"The strategy has {len(names)} parameters: a high risk of overfitting",
            len(names),
            names,
            f"Cut it to at most {MAX_PARAMS} parameters, fix the weak ones by theory, and "
            "count the search when you tuned them.",
        )
    ]


_CHECKS: tuple[Callable[[Any], list[dict]], ...] = (
    _few_trades,
    _concentration,
    _lucky_curve,
    _band_lock,
    _t2_blocked,
    _lot_rejections,
    _leverage,
    _cost_drag,
    _idle_capital,
    _benchmark,
    _warmup,
    _param_count,
    _crises,
)


class _Ctx:
    __slots__ = ("equity", "fills", "result", "returns", "seed", "trips")

    def __init__(
        self,
        result: BacktestResult,
        instruments: Mapping[str, Instrument],
        seed: int | None,
        risk_free: float | Sequence[float],
        periods_per_year: int,
    ) -> None:
        self.result = result
        self.seed = seed
        self.equity = _equity(result)
        self.returns = va._excess_over(va.simple_returns(self.equity), risk_free, periods_per_year)
        self.fills = _fill_rows(result, instruments)
        self.trips = va.round_trips(self.fills, result.event_rows(instruments))


def diagnose(
    result: BacktestResult,
    instruments: Mapping[str, Instrument],
    *,
    limit: int = MAX_FINDINGS,
    seed: int = 0,
    risk_free: float | Sequence[float] = 0.0,
    periods_per_year: int | None = None,
) -> dict[str, Any]:
    """Findings for one backtest: ``{"findings": [...], "truncated": n}``.

    Sorted ``high`` before ``warn`` before ``info``, capped at ``limit``; ``truncated`` is how
    many findings the cap dropped. Sharpe checks use returns in excess of an annual
    ``risk_free`` or an aligned series of per-period rates, just like the lab summary; an annual
    rate is spread over ``periods_per_year``, inferred from the run's timestamps when ``None``
    (:func:`vietquant.analytics.resolve_periods_per_year`; daily bars on every day of the week
    get 252 and a :class:`UserWarning`)."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    ppy = va.warn_annualization(va.resolve_periods_per_year(result.timestamps, periods_per_year))
    ctx = _Ctx(result, instruments, seed, risk_free, ppy)
    findings = [f for check in _CHECKS for f in check(ctx)]
    findings.sort(key=lambda f: _SEVERITY[f["severity"]])
    return {"findings": findings[:limit], "truncated": max(len(findings) - limit, 0)}
