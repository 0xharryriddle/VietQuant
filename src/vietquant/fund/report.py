"""Investor letter and risk report of a simulated fund (JSON, Markdown, self-contained HTML).

:class:`FundReport` is a frozen, plain-data snapshot of one
:class:`~vietquant.fund.runner.FundSimulation`:
NAV path and monthly net returns, fees by kind and by investor, dealing and gating, pod
contributions and ladder events, exposures, VaR/ES, stress, liquidity, limit status, smoothing-
adjusted Sharpe, HAC alpha against the benchmark (when one is configured) and the number of
counted trials.  Every output states that the results are simulations.

Conventions
-----------
* The "net NAV index" is the pooled time-weighted net return of the fund (post-fee, flows
  excluded) starting at the fund's ``initial_price`` on the first date with a positive NAV.  Under
  series accounting there is no single NAV per share, so the index (not ``NAV / shares``) is the
  per-unit view; per-investor money is in the statements.
* JSON values: money (``Decimal`` in the books) is a string rounded to cents, rates and ratios
  are floats, dates are ISO strings, ``NaN``/``inf`` become ``null``.  The rounding is display
  only; the accounting identities in ``invariants`` come from the unrounded books.
* Investor performance fees come from postings, never from a balancing figure:
  ``performance_fee_booked`` (paid at fee dates and on redemption) plus
  ``performance_fee_accrual`` (change of the hypothetical, unbooked accrued fee) make
  ``performance_fee``.  ``reconciliation_delta`` (closing capital minus the posted roll-forward,
  in scientific notation like ``invariants``) stays a separate, labelled number.
* Each pod row carries its ``carry`` scope (see :class:`~vietquant.fund.runner.CarryLine`):
  booked amounts come from the pod's engine ledger; ``hypothetical`` collateral interest is a
  disclosure that no NAV, return or Sharpe in the report contains.
* Risk figures are positive losses (VaR/ES) or signed P&L (stress) as fractions of NAV.  They are
  estimates from simulated history and an asset-shock table, not a regulatory VaR.
* HTML: no network, no script.  Charts are the SVG charts of :mod:`vietquant.viz.svg`, drawn in
  both themes and switched by CSS (``prefers-color-scheme`` or ``data-theme``); colours are the
  design tokens of ``viz/assets/dashboard.css`` (docs/design.md).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime
from decimal import Decimal
from functools import cache
from html import escape
from importlib.resources import files
from typing import TYPE_CHECKING, Any

from vietquant.fund.accounting import round_money

if TYPE_CHECKING:
    from vietquant.fund.runner import FundSimulation

__all__ = ["DISCLAIMER", "FundReport"]

DISCLAIMER = (
    "SIMULATION. Every number in this report comes from a simulation on synthetic (or "
    "user-supplied) data with simplified fills, costs and fund terms. Simulated results do not "
    "predict future results and are not investment advice, an offer or a solicitation."
)
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


# --------------------------------------------------------------------------------------------
# Plain-data helpers
# --------------------------------------------------------------------------------------------


def _safe(value: Any) -> Any:
    """JSON-safe copy: Decimals as strings, dates as ISO strings, NaN/inf as ``None``."""
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, Sequence):
        return [_safe(v) for v in value]
    return str(value)


def _money(x: Decimal) -> str:
    return str(round_money(x, 2))


def _f(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


def _minus(text: str) -> str:
    """Typographic minus sign for negatives (docs/design.md)."""
    return "\u2212" + text[1:] if text.startswith("-") else text


def _pct(x: float | None, digits: int = 2) -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    return _minus(f"{x * 100:.{digits}f}%")


def _num(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None or not math.isfinite(x) else _minus(f"{x:,.{digits}f}")


def _amount(s: str | float | Decimal | None) -> str:
    if s is None:
        return "n/a"
    return _minus(f"{Decimal(str(s)):,.2f}")


def _compact(s: str | float | Decimal) -> str:
    """Money in millions or billions for headline figures."""
    v = float(Decimal(str(s)))
    a = abs(v)
    if a >= 1e9:
        return _minus(f"{v / 1e9:,.2f}\u00a0bn")
    if a >= 1e6:
        return _minus(f"{v / 1e6:,.2f}\u00a0m")
    return _minus(f"{v:,.0f}")


def _bucket(b: Any, nav: float) -> dict[str, float]:
    return {
        "long": b.long / nav,
        "short": b.short / nav,
        "gross": b.gross / nav,
        "net": b.net / nav,
    }


# --------------------------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FundReport:
    """Frozen snapshot of a fund run (see the module docstring for conventions).

    Build it with :meth:`from_run` (or ``FundSimulation.report()``); render it with :meth:`to_dict`,
    :meth:`to_markdown` or :meth:`to_html`.
    """

    title: str
    disclaimer: str
    meta: dict[str, Any]
    nav: dict[str, Any]
    nav_path: tuple[dict[str, Any], ...]
    monthly: tuple[dict[str, Any], ...]
    fees: dict[str, Any]
    investors: tuple[dict[str, Any], ...]
    transactions: tuple[dict[str, Any], ...]
    pods: tuple[dict[str, Any], ...]
    performance: dict[str, Any]
    risk: dict[str, Any]
    invariants: dict[str, str]
    research: dict[str, Any]
    warnings: tuple[str, ...]

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_run(cls, run: FundSimulation) -> FundReport:
        spec, admin, platform = run.spec, run.admin, run.platform
        points = admin.points
        dates = run.dates
        # ---- NAV path and index
        start = next((i for i, p in enumerate(points) if p.nav > 0), len(points) - 1)
        index: list[float | None] = [None] * len(points)
        level, peak = float(spec.initial_price), float(spec.initial_price)
        index[start] = level
        drawdown: list[float | None] = [None] * len(points)
        drawdown[start] = 0.0
        for i in range(start + 1, len(points)):
            r = run.net_returns[i]
            if r is not None:
                level *= 1.0 + r
            index[i] = level
            peak = max(peak, level)
            drawdown[i] = level / peak - 1.0
        nav_path = tuple(
            {
                "date": dates[i],
                "nav": _money(p.nav),
                "index": _f(index[i]),
                "net_return": _f(run.net_returns[i]),
                "gross_return": _f(run.firm_returns[i - 1]) if i > 0 else None,
                "drawdown": _f(drawdown[i]),
            }
            for i, p in enumerate(points)
        )
        last = points[-1]
        net = run.analytics.get("net") or {}
        # ---- fees
        by_kind = admin.fees_by_kind()
        perf_total = (
            by_kind.get("performance_crystallised", Decimal(0))
            + by_kind.get("performance_redemption", Decimal(0))
            + by_kind.get("performance_accrual", Decimal(0))
        )
        statements = [admin.statement(inv) for inv in admin.investors]
        fees = {
            "by_kind": {k: _money(v) for k, v in by_kind.items()},
            "management": _money(by_kind.get("management", Decimal(0))),
            "expenses": _money(by_kind.get("expenses", Decimal(0))),
            "performance": _money(perf_total),
            "performance_note": (
                "crystallised + paid on redemption + change of the accrued liability "
                f"(accrued at the end: {_money(last.fee_accrued)})"
            ),
            "investor_basis": (
                "Investor performance fees are posted: booked at fee dates and on redemption "
                "(equalisation conversions and share rounding included), plus the change of the "
                "hypothetical accrued fee, which is not paid until crystallised. Closing capital "
                "minus the posted roll-forward is shown as reconciliation_delta and is never "
                "added to a fee."
            ),
            "lockup": _money(sum((s.redemption_fee for s in statements), Decimal(0))),
            "total": _money(
                by_kind.get("management", Decimal(0))
                + by_kind.get("expenses", Decimal(0))
                + perf_total
            ),
            "terms": {
                "management_rate": str(spec.terms.management_rate),
                "management_base": spec.terms.management_base,
                "performance_rate": str(spec.terms.performance_rate),
                "high_water_mark": spec.terms.high_water_mark,
                "hurdle_kind": spec.terms.hurdle_kind,
                "hurdle_rate": str(spec.terms.hurdle_rate),
                "crystallisation": spec.terms.crystallisation,
                "day_count": spec.terms.day_count,
                "method": spec.method,
            },
        }
        investors = tuple(
            {
                "investor": s.investor,
                "opening": _money(s.opening),
                "subscriptions": _money(s.subscriptions),
                "redemptions": _money(s.redemptions),
                "gross_pnl": _money(s.gross_pnl),
                "income": _money(s.income),
                "management_fee": _money(s.management_fee),
                "expenses": _money(s.expenses),
                "performance_fee": _money(s.performance_fee),
                "performance_fee_booked": _money(s.performance_fee_booked),
                "performance_fee_accrual": _money(s.performance_fee_accrual),
                "accrued_performance_fee": _money(s.accrued_performance_fee),
                "redemption_fee": _money(s.redemption_fee),
                "net_pnl": _money(s.net_pnl),
                "closing": _money(s.closing),
                "closing_shares": str(s.closing_shares),
                "reconciliation_delta": format(s.reconciliation_delta, ".3e"),
            }
            for s in statements
        )
        transactions = tuple(
            {
                "date": t.on,
                "investor": t.investor,
                "kind": t.kind,
                "status": t.status,
                "requested": _money(t.requested),
                "cash": _money(t.cash),
                "shares": str(t.shares),
                "performance_fee_paid": _money(t.fee_paid),
                "lockup_fee": _money(t.lockup_fee),
                "note": t.note,
            }
            for t in admin.transactions
        )
        carried = {k: _money(v) for k, v in admin.carried.items() if v}
        unprocessed = [
            {"investor": o.investor, "date": o.date, "kind": o.kind} for o in admin.unprocessed
        ]
        # ---- pods
        stats, gross_stats = platform.stats(), platform.gross_stats()
        pods = []
        for pod in run.pods:
            name = pod.name
            events = [
                {
                    "date": dates[min(e.index + 1, len(dates) - 1)],
                    "kind": e.kind,
                    "capital_multiplier": e.capital_multiplier,
                }
                for e in platform.events[name]
            ]
            net_pnl = sum(platform.pod_net_pnl[name])
            gross_pnl = sum(platform.pod_pnl[name])
            pods.append(
                {
                    "name": name,
                    "strategy": pod.strategy,
                    "params": pod.params,
                    "symbols": list(pod.symbols),
                    "capital": pod.capital,
                    "trial_id": pod.trial_id,
                    "backtest": {
                        k: pod.summary.get(k)
                        for k in (
                            "total_return",
                            "sharpe",
                            "volatility",
                            "max_drawdown",
                            "periods_per_year",
                            "risk_free",
                        )
                    },
                    "gross_pnl": gross_pnl,
                    "payout": sum(platform.payout[name]),
                    "pass_through": sum(platform.pass_through[name]),
                    "net_pnl": net_pnl,
                    "contribution": net_pnl / platform.total_capital,
                    "gross_contribution": gross_pnl / platform.total_capital,
                    "mean_weight": sum(platform.weights[name]) / len(platform.weights[name]),
                    "final_multiplier": platform.multiplier[name][-1],
                    "net_stats": _stats(stats[name]),
                    "gross_stats": _stats(gross_stats[name]),
                    "events": events,
                    "carry": [
                        {
                            "component": c.component,
                            "status": c.status,
                            "symbols": list(c.symbols),
                            "amount": None if c.amount is None else _money(c.amount),
                            "hypothetical": (
                                None if c.hypothetical is None else _money(c.hypothetical)
                            ),
                            "note": c.note,
                        }
                        for c in pod.carry
                    ],
                }
            )
        firm = {
            "net": _stats(stats["FIRM"]),
            "gross": _stats(gross_stats["FIRM"]),
            "final_leverage": platform.leverage[-1],
            "mean_leverage": sum(platform.leverage) / len(platform.leverage),
        }
        # ---- performance
        perf = {
            k: run.analytics.get(k)
            for k in ("net", "firm", "benchmark", "smoothing", "hac", "cdar_95")
        }
        perf["benchmark_symbol"] = spec.benchmark
        perf["firm_platform"] = firm
        # ---- risk
        rk = run.risk
        risk: dict[str, Any] = {
            "as_of": rk.as_of,
            "nav": rk.nav,
            "weights": rk.weights,
            "notes": list(rk.notes),
            "exposures": None,
            "var": None,
            "stress": [],
            "liquidity": None,
            "limits": None,
        }
        if rk.exposures is not None and rk.book is not None:
            e = rk.exposures
            risk["exposures"] = {
                "long": e.long / e.nav,
                "short": e.short / e.nav,
                "gross": e.leverage,
                "net": e.net_leverage,
                "beta_adjusted_net": e.beta_adjusted_net,
                "by_asset_class": {k: _bucket(b, e.nav) for k, b in e.by_asset_class.items()},
                "by_sector": {k: _bucket(b, e.nav) for k, b in e.by_sector.items()},
                "by_currency": {k: _bucket(b, e.nav) for k, b in e.by_currency.items()},
            }
        if rk.var is not None:
            v = rk.var
            risk["var"] = {
                "method": v.method,
                "level": v.level,
                "horizon": v.horizon,
                "var": v.var,
                "es": v.es,
                "var_amount": v.var_amount,
                "es_amount": v.es_amount,
                "n_obs": v.n_obs,
            }
        risk["stress"] = [
            {"scenario": s.scenario, "pnl": s.pnl, "pnl_amount": s.pnl_amount} for s in rk.stress
        ]
        if rk.liquidity is not None and rk.book is not None:  # a liquidity profile has a book
            li, book = rk.liquidity, rk.book
            positions = {p.symbol: p for p in book.positions}
            risk["liquidity"] = {
                "participation": li.participation,
                "max_days": li.max_days,
                "total_cost": li.total_cost,
                "cost_fraction_of_nav": li.cost_fraction_of_nav,
                "cumulative": list(li.cumulative[:30]),
                "lines": [
                    {
                        "symbol": ln.symbol,
                        "quantity": abs(positions[ln.symbol].units(book.nav)),
                        "adv": positions[ln.symbol].adv,
                        "market_value": ln.market_value,
                        "days_to_liquidate": ln.days_to_liquidate,
                        "impact": ln.impact,
                        "cost": ln.cost,
                    }
                    for ln in li.lines
                ],
            }
        if rk.limits is not None:
            risk["limits"] = [
                {
                    "name": r.name,
                    "kind": r.kind,
                    "subject": r.subject,
                    "value": r.value,
                    "bound": r.bound,
                    "utilisation": r.utilisation,
                    "status": r.status,
                }
                for r in rk.limits.results
            ]
        meta = {
            "seed": run.seed,
            "source": spec.source,
            "universe": spec.universe,
            "symbols": list(run.symbols),
            "start": dates[0],
            "end": dates[-1],
            "valuation_dates": len(dates),
            "periods_per_year": run.periods_per_year,
            "pods": [p.name for p in run.pods],
            "dealing": spec.dealing if isinstance(spec.dealing, str) else [d for d in spec.dealing],
            "fund_gate": spec.fund_gate,
            "notice_days": spec.notice_days,
            "benchmark": spec.benchmark,
            "risk_free": spec.risk_free,
        }
        navs = {
            "launch": dates[start],
            "initial_price": spec.initial_price,
            "net_index": _f(index[-1]),
            "net_total_return": net.get("total_return"),
            "net_cagr": net.get("cagr"),
            "net_volatility": net.get("volatility"),
            "net_sharpe": net.get("sharpe"),
            "max_drawdown": net.get("max_drawdown"),
            "nav": _money(last.nav),
            "assets": _money(last.assets),
            "subscriptions": _money(sum((p.subscriptions for p in points), Decimal(0))),
            "redemptions": _money(sum((p.redemptions for p in points), Decimal(0))),
            "accrued_performance_fee": _money(last.fee_accrued),
            "capital_total": _money(sum(last.capital.values(), Decimal(0))),
            "carried_redemptions": carried,
            "unprocessed_orders": unprocessed,
        }
        research = {
            "study": run.study_name,
            "trials_this_run": len(run.trial_ids),
            "trial_ids": list(run.trial_ids),
            "n_trials": run.n_trials,
            "note": (
                "Every pod backtest is one counted trial; the fund's headline numbers are one "
                "draw among the configurations you tried. See the study report for the "
                "deflated Sharpe ratio."
                if run.study_name
                else "No study was attached, so the search effort behind these numbers is not "
                "counted. Pass a study to count each pod backtest as a trial."
            ),
        }
        return cls(
            title=run.title,
            disclaimer=DISCLAIMER,
            meta=_safe(meta),
            nav=_safe(navs),
            nav_path=tuple(_safe(r) for r in nav_path),
            monthly=tuple(_safe(r) for r in run.analytics.get("monthly", [])),
            fees=_safe(fees),
            investors=tuple(_safe(r) for r in investors),
            transactions=tuple(_safe(r) for r in transactions),
            pods=tuple(_safe({**p, "params": p["params"]}) for p in pods),
            performance=_safe(perf),
            risk=_safe(risk),
            invariants={k: format(v, ".3e") for k, v in admin.invariants().items()},
            research=_safe(research),
            warnings=tuple(run.warnings),
        )

    # ------------------------------------------------------------------ JSON
    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict of every field (``json.dumps(..., allow_nan=False)`` works)."""
        return {f.name: _safe(getattr(self, f.name)) for f in fields(self)}

    # ------------------------------------------------------------------ Markdown
    def to_markdown(self) -> str:
        """Investor letter and risk report as Markdown."""
        m, n, perf, risk = self.meta, self.nav, self.performance, self.risk
        net = perf.get("net") or {}
        out: list[str] = [f"# {self.title}", "", f"> {self.disclaimer}", ""]
        if self.warnings:
            out += ["**Warnings**", "", *(f"- {w}" for w in self.warnings), ""]
        out += ["## Letter to investors", ""]
        if net:
            out.append(
                f"From launch on {n['launch']} to {m['end']} the fund returned "
                f"**{_pct(net.get('total_return'))}** net of all fees "
                f"({_pct(net.get('cagr'))} a year) with annualised volatility "
                f"{_pct(net.get('volatility'))}, a Sharpe ratio of {_num(net.get('sharpe'))} and a "
                f"maximum drawdown of {_pct(net.get('max_drawdown'))}."
            )
            if m.get("benchmark") and net.get("benchmark_return") is not None:
                out.append(
                    f" Over the same dates the benchmark ({m['benchmark']}) returned "
                    f"{_pct(net.get('benchmark_return'))}; the fund's beta to it was "
                    f"{_num(net.get('beta'))}."
                )
        else:
            out.append("The fund has too few valuation dates with capital for performance figures.")
        out += [
            "",
            f"Net asset value at {m['end']}: **{_amount(n['nav'])}**; subscriptions "
            f"{_amount(n['subscriptions'])}, redemptions {_amount(n['redemptions'])}. Fees "
            f"charged: management {_amount(self.fees['management'])}, expenses "
            f"{_amount(self.fees['expenses'])}, performance {_amount(self.fees['performance'])}.",
            "",
            "## NAV path",
            "",
            _table(
                ["Item", "Value"],
                [
                    ["Launch date", n["launch"]],
                    ["Initial price", _amount(n["initial_price"])],
                    ["Net NAV index (time-weighted)", _num(n["net_index"])],
                    ["Total net return", _pct(n["net_total_return"])],
                    ["Annualised net return", _pct(n["net_cagr"])],
                    ["Maximum drawdown", _pct(n["max_drawdown"])],
                    ["Fund NAV", _amount(n["nav"])],
                    ["Sum of investor capital", _amount(n["capital_total"])],
                ],
            ),
            "",
            "## Monthly net returns",
            "",
            self._monthly_markdown(),
            "",
            "## Fees",
            "",
            _table(
                ["Kind", "Amount"],
                [[k, _amount(v)] for k, v in self.fees["by_kind"].items()]
                + [["performance (total)", _amount(self.fees["performance"])]],
            ),
            "",
            _terms_text(self.fees) + ".",
            "",
            "## Investors",
            "",
            _table(
                [
                    "Investor",
                    "Subscribed",
                    "Redeemed",
                    "Gross P&L",
                    "Mgmt fee",
                    "Expenses",
                    "Perf fee booked",
                    "Perf accrual (hypothetical)",
                    "Net P&L",
                    "Closing",
                ],
                [
                    [
                        i["investor"],
                        _amount(i["subscriptions"]),
                        _amount(i["redemptions"]),
                        _amount(i["gross_pnl"]),
                        _amount(i["management_fee"]),
                        _amount(i["expenses"]),
                        _amount(i["performance_fee_booked"]),
                        _amount(i["performance_fee_accrual"]),
                        _amount(i["net_pnl"]),
                        _amount(i["closing"]),
                    ]
                    for i in self.investors
                ],
            ),  # fmt: skip
            "",
            _statement_note(self),
            "",
            "## Dealing",
            "",
            _table(
                ["Date", "Investor", "Kind", "Status", "Requested", "Cash", "Note"],
                [
                    [
                        t["date"],
                        t["investor"],
                        t["kind"],
                        t["status"],
                        _amount(t["requested"]),
                        _amount(t["cash"]),
                        t["note"] or "",
                    ]
                    for t in self.transactions
                ],
            ),  # fmt: skip
        ]
        if n["carried_redemptions"]:
            out += ["", "Carried redemptions: " + ", ".join(
                f"{k}: {_amount(v)}" for k, v in n["carried_redemptions"].items()
            ) + "."]  # fmt: skip
        out += [
            "",
            "## Pods",
            "",
            _table(
                list(_POD_HEADERS),
                [
                    [
                        p["name"],
                        p["strategy"],
                        _amount(p["gross_pnl"]),
                        _amount(p["pass_through"]),
                        _amount(p["payout"]),
                        _amount(p["net_pnl"]),
                        _pct(p["contribution"]),
                        _num(p["net_stats"]["sharpe"]),
                        _pct(p["net_stats"]["max_drawdown"]),
                        "; ".join(f"{e['date']} {e['kind']}" for e in p["events"]) or "none",
                    ]
                    for p in self.pods
                ],
            ),
            "",
            _POD_NOTE,
            "",
            "### Carry scope",
            "",
            _table(list(_CARRY_HEADERS), _carry_rows(self.pods)),
            "",
            _CARRY_NOTE,
            "",
            "## Risk report",
            "",
            f"Book as of {risk['as_of']}.",
        ]
        if risk["exposures"]:
            e = risk["exposures"]
            out += [
                "",
                "### Exposures (fraction of NAV)",
                "",
                _table(
                    ["Gross", "Net", "Long", "Short", "Beta-adjusted net"],
                    [
                        [
                            _num(e["gross"]),
                            _num(e["net"]),
                            _num(e["long"]),
                            _num(e["short"]),
                            _num(e["beta_adjusted_net"]),
                        ]
                    ],
                ),  # fmt: skip
                "",
                _table(
                    ["Sector", "Long", "Short", "Net"],
                    [
                        [k, _num(b["long"]), _num(b["short"]), _num(b["net"])]
                        for k, b in e["by_sector"].items()
                    ],
                ),  # fmt: skip
            ]
        else:
            out += ["", "No exposures: " + ("; ".join(risk["notes"]) or "flat book") + "."]
        if risk["var"]:
            v = risk["var"]
            out += [
                "",
                f"### VaR and expected shortfall ({v['method']}, {_pct(v['level'], 1)}, "
                f"{_num(v['horizon'], 0)}-day)",
                "",
                _table(
                    ["Measure", "Fraction of NAV", "Amount", "Observations"],
                    [
                        ["VaR", _pct(v["var"]), _amount(v["var_amount"]), str(v["n_obs"])],
                        ["ES", _pct(v["es"]), _amount(v["es_amount"]), str(v["n_obs"])],
                    ],
                ),  # fmt: skip
            ]
        if risk["stress"]:
            out += [
                "",
                "### Stress tests (asset shocks)",
                "",
                _table(
                    ["Scenario", "P&L (fraction of NAV)", "P&L"],
                    [
                        [s["scenario"], _pct(s["pnl"]), _amount(s["pnl_amount"])]
                        for s in risk["stress"]
                    ],
                ),  # fmt: skip
                "",
                "Shocks are hypothetical asset-class moves, not historical replays.",
            ]
        if risk["liquidity"]:
            li = risk["liquidity"]
            out += [
                "",
                f"### Liquidity (participation {_pct(li['participation'], 0)} of ADV)",
                "",
                f"Slowest position needs {_num(li['max_days'], 2)} days; one-shot "
                f"square-root impact costs {_pct(li['cost_fraction_of_nav'], 3)} of NAV.",
                "",
                _table(
                    list(_LIQ_HEADERS),
                    [
                        [
                            ln["symbol"],
                            _num(ln["quantity"], 0),
                            _num(ln["adv"], 0),
                            _amount(ln["market_value"]),
                            _num(ln["days_to_liquidate"], 2),
                            _pct(ln["impact"], 3),
                        ]
                        for ln in li["lines"]
                    ],
                ),
                "",
                _LIQ_NOTE,
            ]
        if risk["limits"]:
            out += [
                "",
                "### Limits",
                "",
                _table(
                    ["Limit", "Subject", "Value", "Bound", "Status"],
                    [
                        [
                            r["name"],
                            r["subject"] or "",
                            _num(r["value"], 4),
                            _num(r["bound"], 4),
                            r["status"].upper(),
                        ]
                        for r in risk["limits"]
                    ],
                ),  # fmt: skip
            ]
            breaches = [r["name"] for r in risk["limits"] if r["status"] == "breach"]
            out += ["", "Breaches: " + (", ".join(breaches) if breaches else "none") + "."]
        for note in risk["notes"]:
            out += ["", f"Note: {note}."]
        out += ["", "## Return quality", ""]
        sm, hac = perf.get("smoothing") or {}, perf.get("hac")
        lo = sm.get("lo_sharpe") or {}
        rows = [
            [f"Monthly Sharpe ({_basis(sm, 'monthly')})", _num(sm.get("observed_sharpe"))],
            ["Smoothing index (Getmansky-Lo-Makarov)", _num(sm.get("smoothing_index"), 3)],
            ["Smoothing-adjusted monthly Sharpe", _num(sm.get("adjusted_sharpe"))],
            ["Lo (2002) autocorrelation-adjusted monthly Sharpe", _num(lo.get("annualised"))],
            ["CDaR 95% (share of NAV, daily)", _pct(perf.get("cdar_95"))],
        ]  # fmt: skip
        out.append(_table(["Statistic", "Value"], rows))
        if sm.get("note"):
            out += ["", f"Note: {sm['note']}."]
        if hac:
            out += [
                "",
                f"HAC alpha against {perf['benchmark_symbol']} (Newey-West, {hac['lags']} lags, "
                f"{hac['n_obs']} periods): alpha {_pct(hac['alpha_annual'])} a year "
                f"(t = {_num(hac['alpha_t'])}, p = {_num(hac['alpha_p'], 3)}), beta "
                f"{_num(hac['beta'])} (t = {_num(hac['beta_t'])}), R-squared "
                f"{_num(hac['r_squared'], 3)}.",
            ]
        elif m.get("benchmark"):
            out += ["", "HAC alpha needs at least 12 active periods."]
        else:
            out += ["", "No benchmark configured: no alpha regression."]
        out += ["", "## Research integrity", "", self.research["note"]]
        if self.research["study"]:
            out += [
                "",
                f"Study `{self.research['study']}`: {self.research['trials_this_run']} trials "
                f"recorded by this run, {self.research['n_trials']} in total.",
            ]
        out += [
            "",
            "## Reproducibility and checks",
            "",
            f"Seed {m['seed']}, source {m['source']}, {m['valuation_dates']} valuation dates "
            f"({m['start']} to {m['end']}), symbols {', '.join(m['symbols'])}.",
            "",
            _table(
                ["Identity", "Max absolute violation"],
                [[k, v] for k, v in self.invariants.items()],
            ),
        ]
        out += ["", f"_{self.disclaimer}_", ""]
        return "\n".join(out)

    def _monthly_markdown(self) -> str:
        if not self.monthly:
            return "No monthly returns yet."
        rows = [
            [str(r["year"]), *[("" if v is None else f"{v * 100:.2f}") for v in r["months"]],
             f"{r['year_total'] * 100:.2f}"]
            for r in self.monthly
        ]  # fmt: skip
        return _table(["Year", *_MONTHS, "Year"], rows) + "\n\nReturns in percent."

    # ------------------------------------------------------------------ HTML
    def to_html(self) -> str:
        """One self-contained HTML page (no script, no network) in both themes."""
        return _html(self)


_POD_HEADERS = (
    "Pod",
    "Strategy",
    "Gross P&L (USD)",
    "Pass-through costs (USD)",
    "PM payout (USD)",
    "Net P&L (USD)",
    "Contribution (% of capital)",
    "Sharpe (net, no cash rate)",
    "Max drawdown (%)",
    "Ladder events",
)
_POD_NOTE = (
    "Net P&L = gross P&L - pass-through costs - PM payout. Pass-through is charged on the "
    "pod's effective (levered) capital every period. The payout is a share of each pod's "
    "positive P&L, after pass-through, over a payout block (252 periods by default) and is "
    "never clawed back, so a pod can be paid for a profitable block even though its "
    "cumulative net P&L is negative. Pod gross P&L sums to the firm's gross P&L before "
    "platform costs; contribution is net P&L over the platform's initial capital."
)
_CARRY_HEADERS = (
    "Pod",
    "Component",
    "Status",
    "Symbols",
    "Booked (USD)",
    "Hypothetical, not in NAV (USD)",
    "Note",
)
_CARRY_NOTE = (
    "Booked amounts are cash flows the pod backtest posted and are inside its P&L. In-price "
    "carry is earned through the price series. Not-booked components are left out of every "
    "NAV; a hypothetical amount (collateral interest at the analysis cash rate) only sizes the "
    "omission and is never added to returns or Sharpe."
)
_LIQ_HEADERS = (
    "Symbol",
    "Position (units)",
    "Average daily volume (units)",
    "Market value (USD)",
    "Days to liquidate",
    "Impact (% of value)",
)
_LIQ_NOTE = (
    "Volume is the mean of the last 20 daily bars of the synthetic universe (set "
    "`base_volume` in the universe block); it is illustrative, not exchange volume. Units are "
    "contracts, base-currency units or coins."
)


def _statement_note(r: FundReport) -> str:
    worst = r.invariants.get("statements", "n/a")
    return (
        "Performance fees are posted, not balancing figures: booked is what each holding paid "
        "at fee dates and on redemption; accrual is the change of the hypothetical accrued fee, "
        "which a later loss can reverse. Largest statement reconciliation break (valued capital "
        f"minus posted roll-forward, any investor and date): {worst}."
    )


def _carry_rows(pods: Sequence[Mapping[str, Any]]) -> list[list[str]]:
    return [
        [
            p["name"],
            c["component"].replace("_", " "),
            c["status"].replace("_", " "),
            ", ".join(c["symbols"]),
            "" if c["amount"] is None else _amount(c["amount"]),
            "" if c["hypothetical"] is None else _amount(c["hypothetical"]),
            c["note"],
        ]
        for p in pods
        for c in p.get("carry", [])
    ]


def _basis(sm: Mapping[str, Any], kind: str) -> str:
    rf = float(sm.get("risk_free") or 0.0)
    return f"excess over {rf * 100:.2f}% cash, annualised"


def _terms_text(fees: Mapping[str, Any]) -> str:
    t = fees["terms"]
    return (
        f"Terms: {_pct(float(t['management_rate']))} management on {t['management_base']}, "
        f"{_pct(float(t['performance_rate']))} performance, high-water mark "
        f"{'on' if t['high_water_mark'] else 'off'}, {t['crystallisation']} crystallisation, "
        f"{t['method']} accounting. {fees['performance_note']}"
    )


def _stats(s: Any) -> dict[str, float | None]:
    return {
        "ann_return": _f(s.ann_return),
        "ann_vol": _f(s.ann_vol),
        "sharpe": _f(s.sharpe),
        "max_drawdown": _f(s.max_drawdown),
        "worst_period": _f(s.worst_period),
        "total_pnl": _f(s.total_pnl),
    }


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def cell(x: object) -> str:
        return str(x).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(cell(h) for h in headers) + " |"]
    lines.append("|" + "|".join(" --- " for _ in headers) + "|")
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------------------------


@cache
def _tokens() -> str:
    css = files("vietquant.viz").joinpath("assets", "dashboard.css").read_text(encoding="utf-8")
    return css.split("/* ---- end of tokens ---- */")[0]


_CSS = """
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: var(--fs-md)/var(--lh-text) var(--font-ui); -webkit-font-smoothing: antialiased; }
main { max-width: 1200px; margin: 0 auto; padding: var(--sp-5) var(--sp-4) var(--sp-7); }
h1 { font-size: var(--fs-xl); font-weight: 600; line-height: var(--lh-title);
  margin: 0 0 var(--sp-2); text-wrap: balance; }
h2 { font-size: var(--fs-lg); font-weight: 600; line-height: var(--lh-title);
  margin: var(--sp-6) 0 var(--sp-3); text-wrap: balance; }
h3 { font-size: var(--fs-md); font-weight: 600; margin: var(--sp-4) 0 var(--sp-2); }
p { max-width: 75ch; margin: var(--sp-2) 0; text-wrap: pretty; }
.statement { font-size: var(--fs-lg); max-width: 75ch; margin: var(--sp-2) 0; }
.statement b { font-weight: 600; font-variant-numeric: tabular-nums; }
.sim { border: 1px solid var(--warn); background: var(--warn-soft); border-radius: var(--r-2);
  padding: var(--sp-2) var(--sp-3); font-size: var(--fs-sm); margin: var(--sp-3) 0; }
.meta, .cap { font-size: var(--fs-xs); color: var(--text-3); margin: var(--sp-1) 0; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: var(--sp-3); margin: var(--sp-4) 0; }
.kpi { background: var(--surface); border: 1px solid var(--line); border-radius: var(--r-2);
  padding: var(--sp-3); min-width: 0; }
.kpi .v { display: block; font-size: var(--fs-xl); font-weight: 600; line-height: var(--lh-title);
  font-variant-numeric: tabular-nums; overflow-wrap: anywhere; }
.kpi .l { display: block; font-size: var(--fs-sm); color: var(--text-2); }
.kpi .c { display: block; font-size: var(--fs-xs); color: var(--text-3); margin-top: var(--sp-1); }
.facts { margin: var(--sp-3) 0; font-size: var(--fs-sm); display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); column-gap: var(--sp-6); }
.facts div { display: flex; justify-content: space-between; gap: var(--sp-4);
  padding: var(--sp-1) 0; border-bottom: 1px solid var(--line); }
.facts dt { color: var(--text-2); }
.facts dd { margin: 0; font-variant-numeric: tabular-nums; text-align: right; }
.wrap { overflow-x: auto; border: 1px solid var(--line); border-radius: var(--r-2);
  background: var(--surface); }
table { border-collapse: collapse; width: 100%; font-size: var(--fs-sm);
  font-variant-numeric: tabular-nums; }
th, td { padding: var(--sp-1) var(--sp-2); text-align: right; border-bottom: 1px solid var(--line);
  white-space: nowrap; }
th { background: var(--sunken); font-weight: 600; color: var(--text-2); vertical-align: bottom; }
th.t, td.t { text-align: left; }
tbody tr:last-child td { border-bottom: 0; }
td.pos, .pos { color: var(--up); }
td.neg, .neg { color: var(--down); }
.warnings { font-size: var(--fs-sm); color: var(--warn); margin: var(--sp-3) 0; max-width: 75ch; }
.warnings ul { margin: var(--sp-1) 0 0; padding-left: var(--sp-4); }
.badge { display: inline-block; padding: 0 var(--sp-2); border-radius: var(--r-1);
  font-size: var(--fs-xs); font-weight: 600; }
.badge.ok { background: var(--up-soft); color: var(--up); }
.badge.warning { background: var(--warn-soft); color: var(--warn); }
.badge.breach { background: var(--down-soft); color: var(--down); }
.chart { margin: var(--sp-3) 0; overflow-x: auto; }
.chart svg { max-width: 100%; height: auto; display: block; }
footer { margin-top: var(--sp-6); font-size: var(--fs-sm); color: var(--text-2); max-width: 75ch; }
@media (max-width: 600px) { main { padding: var(--sp-4) var(--sp-3) var(--sp-6); } }
"""


def _e(x: object) -> str:
    return escape(str(x), quote=True)


def _cls(x: float | None) -> str:
    return "" if x is None or x == 0 else ("pos" if x > 0 else "neg")


def _cell(c: Any, left: bool) -> str:
    text, cls = c if isinstance(c, tuple) else (c, "")
    klass = " ".join(k for k in (("t" if left else ""), cls) if k)
    return f'<td class="{klass}">{_e(text)}</td>' if klass else f"<td>{_e(text)}</td>"


def _html_table(
    headers: Sequence[str], rows: Sequence[Sequence[Any]], left: Sequence[int] = (0,)
) -> str:
    """Numbers right-aligned (header too), text columns in ``left`` left-aligned."""
    head = "".join(
        f'<th class="t">{_e(h)}</th>' if i in left else f"<th>{_e(h)}</th>"
        for i, h in enumerate(headers)
    )
    body = "".join(
        "<tr>" + "".join(_cell(c, i in left) for i, c in enumerate(row)) + "</tr>" for row in rows
    )
    table = f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    return f'<div class="wrap">{table}</div>'


_SUBJECT, _DRAWDOWN = "#010101", "#020202"  # placeholders for series colours, mapped to tokens


def _chart(make: Any, **kwargs: Any) -> str:
    """An inline SVG from :mod:`vietquant.viz.svg` restyled with the design tokens: colours are
    CSS variables (one SVG serves both themes), no panel background, area fill at 12%."""
    from vietquant.viz.svg import _FONT, _THEMES

    svg = make(theme="light", **kwargs).svg
    light = _THEMES["light"]
    for key, token in (
        ("text", "--text"),
        ("axis", "--text-3"),
        ("grid", "--line"),
        ("frame", "--line"),
        ("up", "--up"),
        ("down", "--down"),
    ):
        svg = svg.replace(f'"{light[key]}"', f'"var({token})"')
    svg = svg.replace(f'"{_SUBJECT}"', '"var(--text)"').replace(f'"{_DRAWDOWN}"', '"var(--down)"')
    svg = re.sub(
        r'<rect width="\d+" height="\d+" fill="' + re.escape(light["bg"]) + '"/>\n?', "", svg
    )
    svg = svg.replace(f'font-family="{_FONT}"', 'style="font-family: var(--font-ui)"')
    svg = svg.replace('fill-opacity="0.22"', 'fill-opacity="0.12"')
    return f'<div class="chart">{svg}</div>'


def _stride(items: Sequence[Any], limit: int = 500) -> list[Any]:
    if len(items) <= limit:
        return list(items)
    step = math.ceil(len(items) / limit)
    kept = list(items[::step])
    if (len(items) - 1) % step:
        kept.append(items[-1])
    return kept


def _html(r: FundReport) -> str:
    from vietquant.viz.svg import area_chart, bar_chart, line_chart

    m, n, perf, risk = r.meta, r.nav, r.performance, r.risk
    net = perf.get("net") or {}
    bench = perf.get("benchmark_symbol")
    rf = float(m.get("risk_free") or 0.0)
    basis = f"daily net returns, excess over {rf * 100:.2f}% cash, annualised"
    parts: list[str] = [
        f"<h1>{_e(r.title)}</h1>",
        f'<div class="sim" role="note">{_e(r.disclaimer)}</div>',
    ]
    if r.warnings:
        parts.append(
            '<div class="warnings" role="note"><b>Warnings</b><ul>'
            + "".join(f"<li>{_e(w)}</li>" for w in r.warnings)
            + "</ul></div>"
        )
    if net:
        parts.append(
            f'<p class="statement">From launch on {_e(n["launch"])} to {_e(m["end"])} the fund '
            f'returned <b class="{_cls(net.get("total_return"))}">'
            f"{_e(_pct(net.get('total_return')))}</b> net of all fees, with a maximum drawdown of "
            f"<b>{_e(_pct(net.get('max_drawdown')))}</b>.</p>"
        )
    parts.append(
        f'<p class="meta">Seed {_e(m["seed"])}, source {_e(m["source"])}, '
        f"{_e(m['valuation_dates'])} valuation dates from {_e(m['start'])} to {_e(m['end'])}, "
        f"{_e(len(m['pods']))} pods, {_e(r.fees['terms']['method'])} accounting, money in USD.</p>"
    )
    kpis = [
        ("Net return", _pct(net.get("total_return")),
         f"since {n['launch']}; {_pct(net.get('cagr'))} a year"),
        ("Sharpe ratio", _num(net.get("sharpe")), basis),
        ("Maximum drawdown", _pct(net.get("max_drawdown")), "peak to trough of the net NAV index"),
        ("Fund NAV (USD)", _compact(n["nav"]), f"on {m['end']}, after all fees"),
    ]  # fmt: skip
    parts.append(
        '<div class="kpis">'
        + "".join(
            f'<div class="kpi"><span class="l">{_e(k)}</span><span class="v">{_e(v)}</span>'
            f'<span class="c">{_e(c)}</span></div>'
            for k, v, c in kpis
        )
        + "</div>"
    )
    facts = [
        ("Volatility (daily net returns, annualised)", _pct(net.get("volatility"))),
        ("Sortino ratio (same basis)", _num(net.get("sortino"))),
        (f"Benchmark {bench} return, same dates", _pct(net.get("benchmark_return")))
        if bench
        else None,
        (f"Beta to {bench}", _num(net.get("beta"))) if bench else None,
        ("Fees charged (USD)", _amount(r.fees["total"])),
        ("Subscriptions (USD)", _amount(n["subscriptions"])),
        ("Redemptions (USD)", _amount(n["redemptions"])),
    ]  # fmt: skip
    parts.append(
        '<dl class="facts">'
        + "".join(f"<div><dt>{_e(k)}</dt><dd>{_e(v)}</dd></div>" for k, v in filter(None, facts))
        + "</dl>"
    )
    # ---- NAV charts
    path = [p for p in r.nav_path if p["index"] is not None]
    if len(path) >= 2:
        pts = _stride(path)
        x = [datetime.fromisoformat(p["date"]).replace(tzinfo=UTC) for p in pts]
        index_label = f"Index (launch = {_num(float(n['initial_price']), 0)})"
        parts.append("<h2>NAV path</h2>")
        parts.append(
            _chart(line_chart, series={"net NAV index": [p["index"] for p in pts]}, x=x,
                   title="Net NAV index (time-weighted, after fees)", width=900, height=280,
                   x_label="Date (UTC)", y_label=index_label,
                   colors=[_SUBJECT])
        )  # fmt: skip
        parts.append(
            _chart(area_chart, series={"drawdown": [p["drawdown"] for p in pts]}, x=x,
                   title="Drawdown from the running peak", width=900, height=200,
                   x_label="Date (UTC)", y_label="Drawdown (%)", y_format="{:.0%}",
                   colors=[_DRAWDOWN])
        )  # fmt: skip
    # ---- monthly
    parts.append("<h2>Monthly net returns</h2>")
    if r.monthly:
        rows = []
        for row in r.monthly:
            cells: list[Any] = [str(row["year"])]
            for v in row["months"]:
                cells.append(("", "") if v is None else (_minus(f"{v * 100:.2f}"), _cls(v)))
            cells.append((_minus(f"{row['year_total'] * 100:.2f}"), _cls(row["year_total"])))
            rows.append(cells)
        parts.append(_html_table(["Year", *_MONTHS, "Year (%)"], rows))
        parts.append('<p class="cap">Percent; daily returns compound within the month.</p>')
    else:
        parts.append("<p>No monthly returns yet.</p>")
    # ---- fees
    parts.append("<h2>Fees</h2>")
    parts.append(
        _html_table(
            ["Kind", "Amount (USD)"],
            [[k, _amount(v)] for k, v in r.fees["by_kind"].items()]
            + [["performance (total)", _amount(r.fees["performance"])]],
        )
    )
    parts.append(f"<p>{_e(_terms_text(r.fees))}.</p>")
    # ---- investors
    parts.append("<h2>Investors</h2>")
    parts.append(
        _html_table(
            [
                "Investor",
                "Subscribed (USD)",
                "Redeemed (USD)",
                "Gross P&L (USD)",
                "Management fee (USD)",
                "Expenses (USD)",
                "Performance fee booked (USD)",
                "Performance fee accrual, hypothetical (USD)",
                "Net P&L (USD)",
                "Closing capital (USD)",
            ],
            [
                [
                    i["investor"],
                    _amount(i["subscriptions"]),
                    _amount(i["redemptions"]),
                    _amount(i["gross_pnl"]),
                    _amount(i["management_fee"]),
                    _amount(i["expenses"]),
                    _amount(i["performance_fee_booked"]),
                    _amount(i["performance_fee_accrual"]),
                    _amount(i["net_pnl"]),
                    _amount(i["closing"]),
                ]
                for i in r.investors
            ],
        )  # fmt: skip
    )
    parts.append(f'<p class="cap">{_e(_statement_note(r))}</p>')
    parts.append("<h3>Dealing</h3>")
    parts.append(
        _html_table(
            ["Date", "Investor", "Kind", "Status", "Requested (USD)", "Cash (USD)", "Note"],
            [
                [
                    t_["date"],
                    t_["investor"],
                    t_["kind"],
                    t_["status"],
                    _amount(t_["requested"]),
                    _amount(t_["cash"]),
                    t_["note"] or "",
                ]
                for t_ in r.transactions
            ],
            left=(0, 1, 2, 3, 6),
        )  # fmt: skip
    )
    # ---- pods
    parts.append("<h2>Pods</h2>")
    parts.append(
        _html_table(
            list(_POD_HEADERS),
            [
                [
                    p["name"],
                    p["strategy"],
                    _amount(p["gross_pnl"]),
                    _amount(p["pass_through"]),
                    _amount(p["payout"]),
                    (_amount(p["net_pnl"]), _cls(p["net_pnl"])),
                    (_pct(p["contribution"]), _cls(p["contribution"])),
                    _num(p["net_stats"]["sharpe"]),
                    _pct(p["net_stats"]["max_drawdown"]),
                    "; ".join(f"{e['date']} {e['kind']}" for e in p["events"]) or "none",
                ]
                for p in r.pods
            ],
            left=(0, 1, 9),
        )  # fmt: skip
    )
    parts.append(f'<p class="cap">{_e(_POD_NOTE)}</p>')
    parts.append("<h3>Carry scope</h3>")
    parts.append(_html_table(list(_CARRY_HEADERS), _carry_rows(r.pods), left=(0, 1, 2, 3, 6)))
    parts.append(f'<p class="cap">{_e(_CARRY_NOTE)}</p>')
    parts.append(
        _chart(bar_chart, series={"contribution": [p["contribution"] for p in r.pods]},
               categories=[p["name"] for p in r.pods], title="Pod contribution to firm return",
               width=900, height=240, y_label="Net P&L / capital (%)", y_format="{:.1%}")
    )  # fmt: skip
    # ---- risk
    parts.append(f"<h2>Risk report</h2><p>Book as of {_e(risk['as_of'])}.</p>")
    if risk["exposures"]:
        e = risk["exposures"]
        parts.append(
            _html_table(
                [
                    "Gross (x NAV)",
                    "Net (x NAV)",
                    "Long (x NAV)",
                    "Short (x NAV)",
                    "Beta-adjusted net (x NAV)",
                ],
                [
                    [
                        _num(e["gross"]),
                        _num(e["net"]),
                        _num(e["long"]),
                        _num(e["short"]),
                        _num(e["beta_adjusted_net"]),
                    ]
                ],
                left=(),
            )  # fmt: skip
        )
        parts.append("<h3>By sector</h3>")
        parts.append(
            _html_table(
                ["Sector", "Long (x NAV)", "Short (x NAV)", "Net (x NAV)"],
                [
                    [k, _num(b["long"]), _num(b["short"]), _num(b["net"])]
                    for k, b in e["by_sector"].items()
                ],
            )  # fmt: skip
        )
    else:
        parts.append(f"<p>No exposures: {_e('; '.join(risk['notes']) or 'flat book')}.</p>")
    if risk["var"]:
        v = risk["var"]
        parts.append(
            f"<h3>VaR and expected shortfall</h3><p>{_e(v['method'])}, {_e(_pct(v['level'], 1))}, "
            f"{_e(_num(v['horizon'], 0))}-day: VaR {_e(_pct(v['var']))} of NAV "
            f"({_e(_amount(v['var_amount']))} USD), ES {_e(_pct(v['es']))} "
            f"({_e(_amount(v['es_amount']))} USD), {_e(v['n_obs'])} daily observations.</p>"
        )
    if risk["stress"]:
        parts.append("<h3>Stress tests</h3>")
        parts.append(
            _html_table(
                ["Scenario (hypothetical asset shocks)", "P&L (% of NAV)", "P&L (USD)"],
                [
                    [s["scenario"], (_pct(s["pnl"]), _cls(s["pnl"])), _amount(s["pnl_amount"])]
                    for s in risk["stress"]
                ],
            )  # fmt: skip
        )
    if risk["liquidity"]:
        li = risk["liquidity"]
        parts.append(
            f"<h3>Liquidity</h3><p>At {_e(_pct(li['participation'], 0))} of average daily volume "
            f"the slowest position needs {_e(_num(li['max_days'], 2))} days; one-shot square-root "
            f"impact costs {_e(_pct(li['cost_fraction_of_nav'], 3))} of NAV.</p>"
        )
        parts.append(
            _html_table(
                list(_LIQ_HEADERS),
                [
                    [
                        ln["symbol"],
                        _num(ln["quantity"], 0),
                        _num(ln["adv"], 0),
                        _amount(ln["market_value"]),
                        _num(ln["days_to_liquidate"], 2),
                        _pct(ln["impact"], 3),
                    ]
                    for ln in li["lines"]
                ],
            )  # fmt: skip
        )
        parts.append(f'<p class="cap">{_e(_LIQ_NOTE.replace("`", ""))}</p>')
    if risk["limits"]:
        parts.append("<h3>Limits</h3>")
        parts.append(_limits_table(risk["limits"]))
    for note in risk["notes"]:
        parts.append(f'<p class="cap">{_e(note)}</p>')
    # ---- return quality
    parts.append("<h2>Return quality</h2>")
    sm, hac = perf.get("smoothing") or {}, perf.get("hac")
    lo = sm.get("lo_sharpe") or {}
    parts.append(
        _html_table(
            ["Statistic", "Value"],
            [
                [f"Monthly Sharpe ({_basis(sm, 'monthly')})", _num(sm.get("observed_sharpe"))],
                ["Smoothing index (Getmansky-Lo-Makarov)", _num(sm.get("smoothing_index"), 3)],
                ["Smoothing-adjusted monthly Sharpe", _num(sm.get("adjusted_sharpe"))],
                ["Lo (2002) autocorrelation-adjusted monthly Sharpe", _num(lo.get("annualised"))],
                ["CDaR 95% (share of NAV, daily)", _pct(perf.get("cdar_95"))],
            ],
        )
    )
    parts.append(
        f'<p class="cap">The headline Sharpe ratio uses daily returns ({_e(basis)}); the monthly '
        "figures use 12 monthly returns a year, so the two differ.</p>"
    )
    if sm.get("note"):
        parts.append(f'<p class="cap">{_e(sm["note"])}</p>')
    if hac:
        parts.append(
            f"<p>HAC alpha against {_e(bench)} (Newey-West, {_e(hac['lags'])} lags, "
            f"{_e(hac['n_obs'])} daily periods): alpha {_e(_pct(hac['alpha_annual']))} a year "
            f"(t = {_e(_num(hac['alpha_t']))}, p = {_e(_num(hac['alpha_p'], 3))}), beta "
            f"{_e(_num(hac['beta']))}, R-squared {_e(_num(hac['r_squared'], 3))}.</p>"
        )
    elif m.get("benchmark"):
        parts.append("<p>HAC alpha needs at least 12 active periods.</p>")
    else:
        parts.append("<p>No benchmark configured: no alpha regression.</p>")
    parts.append(f"<h2>Research integrity</h2><p>{_e(r.research['note'])}</p>")
    if r.research["study"]:
        parts.append(
            f"<p>Study <code>{_e(r.research['study'])}</code>: {_e(r.research['trials_this_run'])} "
            f"trials recorded by this run, {_e(r.research['n_trials'])} in total.</p>"
        )
    parts.append("<h2>Checks</h2>")
    parts.append(
        _html_table(
            ["Identity", "Max absolute violation (USD)"], [[k, v] for k, v in r.invariants.items()]
        )
    )
    parts.append(f"<footer>{_e(r.disclaimer)}</footer>")
    title = r.title if "simulation" in r.title.lower() else f"{r.title} (simulation)"
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_e(title)}</title><style>{_tokens()}{_CSS}</style></head>"
        f"<body><main>{''.join(parts)}</main></body></html>\n"
    )


def _limits_table(limits: Sequence[Mapping[str, Any]]) -> str:
    rows = []
    for x in limits:
        status = _e(x["status"])
        rows.append(
            f'<tr><td class="t">{_e(x["name"])}</td><td class="t">{_e(x["subject"] or "")}</td>'
            f"<td>{_e(_num(x['value'], 4))}</td><td>{_e(_num(x['bound'], 4))}</td>"
            f'<td class="t"><span class="badge {status}">{status.upper()}</span></td></tr>'
        )
    head = (
        '<th class="t">Limit</th><th class="t">Subject</th><th>Value</th><th>Bound</th>'
        '<th class="t">Status</th>'
    )
    return (
        f'<div class="wrap"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )
