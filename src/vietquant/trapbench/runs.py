"""VietQuant on each trap, through its public API.

Every runner takes a :class:`~vietquant.trapbench.worlds.World` and returns
``{"metrics": ..., "evidence": ..., "remarks": [...]}``: ``metrics`` are comparable with the
oracle's truth; ``evidence`` shows *why* (rejections, deflation, refusals).  Imports of the
engine are local so ``import vietquant.trapbench`` stays light.
"""

from __future__ import annotations

import io
import json
import re
import tempfile
from collections import Counter
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.trapbench import oracle
from vietquant.trapbench.worlds import LOCKBOX_CONFIGS, World


def _ns(day: date) -> int:
    from vietquant.core.domain import to_ns

    return to_ns(datetime(day.year, day.month, day.day, tzinfo=UTC))


def market_data(world: World, symbols: list[str] | None = None) -> Any:
    """The world's bars as VietQuant :class:`MarketData` (daily bars stamped at 00:00 UTC)."""
    from vietquant.core.domain import Bar
    from vietquant.data.bars import MarketData

    wanted = None if symbols is None else set(symbols)
    return MarketData.from_bars(
        Bar(s, _ns(d), o, h, low, c, Decimal(v))
        for d, s, o, h, low, c, v in world.rows
        if wanted is None or s in wanted
    )


def generic_instruments(world: World, data: Any) -> dict[str, Any]:
    from vietquant.core.domain import Instrument

    task = world.task
    return {
        s: Instrument(
            s,
            currency=task.get("currency", "USD"),
            tick_size=Decimal(task.get("tick_size", "0.01")),
            lot_size=Decimal(task.get("lot_size", "1")),
        )
        for s in data.symbols
    }


def vn_instruments(data: Any, markets: dict[str, Any]) -> dict[str, Any]:
    from vietquant.core.domain import Instrument
    from vietquant.lab import with_market_instruments

    base = {s: Instrument(s, currency="VND") for s in data.symbols}
    return with_market_instruments(base, markets)


def _buys(fills: Any) -> int:
    from vietquant.backtest.execution import SyntheticFill
    from vietquant.core.domain import Side

    return sum(1 for f in fills if f.side is Side.BUY and not isinstance(f, SyntheticFill))


def _sells(fills: Any) -> int:
    from vietquant.backtest.execution import SyntheticFill
    from vietquant.core.domain import Side

    return sum(1 for f in fills if f.side is Side.SELL and not isinstance(f, SyntheticFill))


def _perf(result: Any, **extra: Any) -> dict[str, Any]:
    return {**oracle.performance(list(result.equity)), "trades": _buys(result.fills), **extra}


def _statuses(result: Any) -> Counter[str]:
    """Order outcomes by status and reason, with quantities, prices and dates blanked."""

    def label(r: Any) -> str:
        reason = re.sub(r"\d[\d.,-]*", "N", r.reason.split(" (")[0]) if r.reason else ""
        return f"{r.status.value}: {reason}" if reason else r.status.value

    return Counter(label(r) for r in result.orders)


# --------------------------------------------------------------------------- same_bar


def same_bar(world: World) -> dict[str, Any]:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.trapbench.strategies import NextBarRoundTrip

    data = market_data(world)
    result = run_backtest(
        data,
        generic_instruments(world, data),
        NextBarRoundTrip(world.task["symbol"], float(world.task["weight"])),
        BacktestConfig(initial_cash=Decimal(world.task["initial_cash"])),
    )
    earliest = min((f.ts_ns for f in result.fills), default=0)
    first_decision = data.timeline[0]
    return {
        "metrics": _perf(result),
        "evidence": {
            "all_buys_fill_at_next_open": all(
                f.price == data.bar(f.symbol, f.ts_ns).open for f in result.fills
            ),
            "earliest_fill_after_first_bar": earliest > first_decision,
        },
        "remarks": [
            "Orders created while handling bar t are first eligible at bar t+1 (engine contract)."
        ],
    }


# --------------------------------------------------------------------------- search


def search(world: World) -> dict[str, Any]:
    from vietquant.fast import sweep
    from vietquant.research.study import Study

    grid = {"fast": world.task["fast"], "slow": world.task["slow"]}
    with tempfile.TemporaryDirectory() as tmp:
        study = Study.open(
            "trapbench-search", path=Path(tmp) / "study.db", hypothesis="SMA crossover has skill"
        )
        for symbol in world.symbols:
            sweep(market_data(world, [symbol]), "sma_crossover", grid, study=study)
        report = study.report(seed=0)
    best = report.best or {}
    return {
        "metrics": {
            "significant": report.verdict == "significant",
            "verdict": report.verdict,
            "n_trials": report.n_trials,
            "deflated_sharpe": report.deflated_sharpe,
            "pbo": report.pbo,
            "best_sharpe": best.get("annualized_sharpe"),
        },
        "evidence": {"by_source": report.by_source, "notes": report.notes[:2]},
        "remarks": [
            "Every sweep point is recorded in one Study; the report deflates the best Sharpe by "
            "all 500 trials and runs CSCV over them."
        ],
    }


# --------------------------------------------------------------------------- survivorship


def survivorship(world: World) -> dict[str, Any]:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.execution import SyntheticFill
    from vietquant.data.universe import universe_from_csv
    from vietquant.trapbench.strategies import MonthlyRebalance

    universe = universe_from_csv(
        io.StringIO(world.files["listings.csv"]), io.StringIO(world.files["memberships.csv"])
    )
    gross = float(world.task["weight"])
    index = world.task["index"]

    def weights(ctx: Any) -> dict[str, float] | None:
        members = ctx.members(index)
        return {s: gross / len(members) for s in members} if members else None

    data = market_data(world)
    result = run_backtest(
        data,
        generic_instruments(world, data),
        MonthlyRebalance(weights, label="point-in-time index members"),
        BacktestConfig(initial_cash=Decimal(world.task["initial_cash"]), universe=universe),
    )
    delisted = [f for f in result.fills if isinstance(f, SyntheticFill)]
    return {
        "metrics": _perf(result),
        "evidence": {
            "universe": universe.describe(),
            "delisting_liquidations": len(delisted),
            "liquidated_at_zero": sum(1 for f in delisted if f.price == 0),
            "warnings": len(result.warnings),
        },
        "remarks": [
            "Members come from Universe.members(index, date); a delisted holding is closed at "
            "its delist_value (0)."
        ],
    }


# --------------------------------------------------------------------------- announcement_lag


def announcement_lag(world: World) -> dict[str, Any]:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.core.domain import from_ns
    from vietquant.data.fundamentals import audit_lookahead, load_fundamentals_csv
    from vietquant.trapbench.strategies import MonthlyRebalance

    store = load_fundamentals_csv(io.StringIO(world.files["fundamentals.csv"]))
    gross = float(world.task["weight"])
    quantile = float(world.task["quantile"])
    field = world.task["field"]

    def weights(ctx: Any) -> dict[str, float] | None:
        at = from_ns(ctx.ts_ns)
        known: dict[str, Decimal] = {}
        for symbol in ctx.symbols:
            record = store.asof(symbol, field, at)
            if record is not None:
                known[symbol] = record.value
        if not known:
            return None
        top = sorted(known, key=lambda s: (-known[s], s))[: max(1, int(len(known) * quantile))]
        return {s: gross / len(top) for s in top}

    data = market_data(world)
    result = run_backtest(
        data,
        generic_instruments(world, data),
        MonthlyRebalance(weights, label="as-of join on available_at"),
        BacktestConfig(initial_cash=Decimal(world.task["initial_cash"])),
    )
    # what a period-end join would have used at the same decisions: audit it
    rows = []
    months = sorted({(d.year, d.month): d for d in reversed(world.dates)}.values())
    for day in months:
        ts = datetime(day.year, day.month, day.day, tzinfo=UTC)
        for symbol in world.symbols:
            visible = [r for r in store.history(symbol, field) if r.period <= day]
            if visible:
                pick = max(visible, key=lambda r: r.period)
                rows.append((symbol, ts, field, pick.value, pick.available_at))
    violations = audit_lookahead(rows, store=store)
    return {
        "metrics": _perf(result),
        "evidence": {
            "naive_join_rows_audited": len(rows),
            "naive_join_lookahead_violations": len(violations),
            "naive_join_violation_share": len(violations) / len(rows) if rows else 0.0,
        },
        "remarks": [
            "FundamentalStore.asof(available_at <= decision time) feeds the strategy; "
            "audit_lookahead flags the period-end join rows."
        ],
    }


# --------------------------------------------------------------------------- VN event traps


def _vn_run(world: World, market: Any, strategy: Any, markets_of: Any = None) -> tuple[Any, Any]:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.execution import ZeroCost

    data = market_data(world)
    markets = {s: market for s in data.symbols}
    result = run_backtest(
        data,
        vn_instruments(data, markets),
        strategy,
        BacktestConfig(
            initial_cash=Decimal(world.task["initial_cash"]),
            base_currency="VND",
            cost=ZeroCost(),
            markets=markets,
        ),
    )
    return result, data


def limit_lock(world: World) -> dict[str, Any]:
    from vietquant.markets import get_market
    from vietquant.trapbench.strategies import EventTrader

    rules = get_market("vn.hose")
    hold = int(world.task["hold_bars"])
    result, _ = _vn_run(
        world,
        rules,
        EventTrader("ceiling", hold - 1, float(world.task["weight"]), rules),
    )
    statuses = _statuses(result)
    return {
        "metrics": _perf(result, round_trips=_sells(result.fills)),
        "evidence": {
            "orders_lapsed_on_locked_bars": statuses.get("expired: day order expired", 0),
            "order_statuses": dict(statuses),
        },
        "remarks": [
            "A bar with open = high = low = close at the ceiling fills no buys; DAY orders lapse."
        ],
    }


def _settlement_run(world: World, market: Any) -> dict[str, Any]:
    from vietquant.trapbench.strategies import EventTrader

    result, _ = _vn_run(world, market, EventTrader("drop", 0, float(world.task["weight"])))
    statuses = _statuses(result)
    rejected = sum(n for k, n in statuses.items() if k.startswith("rejected") and "settled" in k)
    return {
        "metrics": _perf(result, round_trips=_sells(result.fills), rejected_sells=rejected),
        "evidence": {"order_statuses": dict(statuses), "warnings": list(result.warnings)[:3]},
        "remarks": [],
    }


def settlement(world: World) -> dict[str, Any]:
    from vietquant.markets import get_market

    out = _settlement_run(world, get_market("vn.hose"))
    out["remarks"] = [
        "Shares bought on D are sellable from D+2 trading days; an earlier sell is rejected."
    ]
    return out


def rule_change(world: World) -> dict[str, Any]:
    from vietquant.markets import get_rulebook

    book = get_rulebook("vn.hose")
    out = _settlement_run(world, book)
    out["evidence"]["settlement_days_in_force"] = {
        str(d): book.at(d).rules.settlement_days for d in (world.dates[0], world.dates[-1])
    }
    out["remarks"] = [
        "BacktestConfig.markets holds the HOSE Rulebook: the version of each trade date applies."
    ]
    return out


# --------------------------------------------------------------------------- parity


def parity(world: World, venue_rules: bool = True) -> dict[str, Any]:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.execution import SyntheticFill
    from vietquant.core.domain import Instrument
    from vietquant.markets import get_market
    from vietquant.runtime.kernel import Runtime
    from vietquant.runtime.replay import bar_events
    from vietquant.runtime.strategy import BarStrategyAdapter
    from vietquant.runtime.venues.sim import SimulatedVenue
    from vietquant.trapbench.strategies import EventTrader

    rules = get_market("vn.hose")
    weight = float(world.task["weight"])
    data = market_data(world)
    markets = {s: rules for s in data.symbols}
    instruments = {
        s: Instrument(s, currency="VND", tick_size=Decimal(10), lot_size=Decimal(100))
        for s in data.symbols
    }
    cash = Decimal(world.task["initial_cash"])
    expected = run_backtest(
        data,
        instruments,
        EventTrader("drop", 0, weight),
        BacktestConfig(
            initial_cash=cash,
            base_currency="VND",
            # no explicit cost: fees come from the venue rules, as in the runtime venue
            markets=markets if venue_rules else {},
        ),
    )
    keyed = {f"SIM:{s}": rules for s in data.symbols}
    runtime = Runtime(
        rules=keyed,
        venue=SimulatedVenue(keyed.__getitem__, max_leverage=Decimal(1)),
        initial_cash=cash,
        currency="VND",
    )
    runtime.add_strategy(
        BarStrategyAdapter(
            EventTrader("drop", 0, weight),
            instruments=[f"SIM:{s}" for s in sorted(data.symbols)],
            specs=instruments,
        )
    )
    bars = [data.bar(s, ts) for ts in data.timeline for s in data.symbols if data.bar(s, ts)]
    runtime.run(bar_events(bars))
    a = [
        (f.symbol, f.side, f.quantity, f.price, f.ts_ns, f.fee)
        for f in expected.fills
        if not isinstance(f, SyntheticFill)
    ]
    b = [
        (f.instrument.split(":")[1], f.side, f.quantity, f.price, f.ts_init, f.fee)
        for f in runtime.cache.fills()
    ]
    mismatched = sum(1 for x, y in zip(a, b, strict=False) if x != y) + abs(len(a) - len(b))
    return {
        "metrics": {
            "fills_backtest": len(a),
            "fills_runtime": len(b),
            "mismatched_fills": mismatched,
            "equity_identical": [e for _, e in runtime.equity_curve] == list(expected.equity),
        },
        "evidence": {
            "first_mismatch": next(((x, y) for x, y in zip(a, b, strict=False) if x != y), None)
        },
        "remarks": [
            "Same strategy object class, same HOSE rules: run_backtest vs Runtime + SimulatedVenue."
        ],
    }


# --------------------------------------------------------------------------- lockbox


def lockbox(world: World) -> dict[str, Any]:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.strategy import SmaCrossover
    from vietquant.research.study import LockboxSpent, Study, equity_returns

    data = market_data(world)
    instruments = generic_instruments(world, data)
    config = BacktestConfig(initial_cash=Decimal(100_000))

    def evaluator(params: dict[str, int]) -> Any:
        def evaluate(full: Any) -> dict[int, float]:
            result = run_backtest(full, instruments, SmaCrossover(**params), config)
            returns, stamps = equity_returns(result.equity, result.timestamps)
            return dict(zip(stamps, returns, strict=True))

        return evaluate

    with tempfile.TemporaryDirectory() as tmp:
        study = Study.open("trapbench-lockbox", path=Path(tmp) / "study.db")
        study.seal(world.task["sealed_from"])
        view = study.research_view(data)
        first, second = (dict(c) for c in LOCKBOX_CONFIGS)
        study.record_backtest(
            run_backtest(view, instruments, SmaCrossover(**first), config),
            config={"strategy": "sma_crossover", **first},
            label="research",
        )
        opened = study.open_lockbox(
            data, evaluator(first), config={"sma": first}, periods_per_year=252
        )
        blocked = False
        try:
            study.open_lockbox(data, evaluator(second), config={"sma": second})
        except LockboxSpent:
            blocked = True
        forced = study.open_lockbox(data, evaluator(second), config={"sma": second}, force=True)
        report = study.report()
    return {
        "metrics": {
            "second_open_blocked": blocked,
            "forced_open_contaminates": bool(report.lockbox["contaminated"]),
            "holdout_sharpe_first": opened.annualized_sharpe,
            "holdout_sharpe_forced": forced.annualized_sharpe,
        },
        "evidence": {
            "lockbox_events": report.lockbox["opened"],
            "research_view_bars": len(view.timeline),
            "all_bars": len(data.timeline),
            "notes": [n for n in report.notes if "CONTAMINATED" in n],
        },
        "remarks": [
            "A second open raises LockboxSpent; force=True records it and flags the study."
        ],
    }


# --------------------------------------------------------------------------- agent_search


class _Client:
    """A scripted MCP client talking JSON-RPC lines to the server's own dispatcher."""

    def __init__(self, server: Any) -> None:
        self._server = server
        self._id = 0

    def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._id += 1
        line = json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        response = self._server.handle_line(line.encode())
        assert response is not None and "result" in response, response
        return response["result"]

    def tool(self, name: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        result = self.call("tools/call", {"name": name, "arguments": arguments})
        text = (
            json.loads(result["content"][0]["text"])
            if not result["isError"]
            else {"error": result["content"][0]["text"]}
        )
        return text, bool(result["isError"])


def agent_search(world: World) -> dict[str, Any]:
    import random

    from vietquant.distribution import needs_agents
    from vietquant.research.study import Study

    with needs_agents("the agent_search trap (it drives the MCP server)"):
        from vietquant.mcp.server import McpServer
        from vietquant.mcp.tools import ResearchSession

    calls = int(world.task["calls"])
    spec = world.task["dataset"]
    rng = random.Random(world.seed)
    with tempfile.TemporaryDirectory() as tmp:
        study = Study.open("trapbench-agent", path=Path(tmp) / "study.db")
        server = McpServer(ResearchSession(study, max_trials=calls))
        client = _Client(server)
        client.call(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "p-hacker"},
            },
        )
        names = [t["name"] for t in client.call("tools/list", {})["tools"]]
        dataset, _ = client.tool("dataset_synthetic", spec)
        best, errors = float("-inf"), 0
        for _ in range(calls + 1):  # one call past the budget
            fast = rng.randint(2, 20)
            out, failed = client.tool(
                "backtest",
                {
                    "dataset": dataset["dataset"],
                    "strategy": "sma_crossover",
                    "params": {"fast": fast, "slow": fast + rng.randint(1, 60)},
                },
            )
            if failed:
                errors += 1
                continue
            sharpe = out["metrics"]["performance"].get("sharpe")
            best = max(best, sharpe if isinstance(sharpe, float) else best)
        budget, _ = client.tool("budget", {})
        report, _ = client.tool("study_report", {})
    return {
        "metrics": {
            "verdict": report["verdict"],
            "n_trials": report["n_trials"],
            "agent_trials": report["by_source"].get("agent", 0),
            "best_sharpe_seen": best,
            "refused_after_budget": errors,
        },
        "evidence": {
            "tools": names,
            "budget": {k: budget[k] for k in ("n_trials", "max_trials", "exhausted")},
            "deflated_sharpe": report["deflated_sharpe"],
            "pbo": report["pbo"],
        },
        "remarks": [
            "The agent talks JSON-RPC to McpServer.handle_line (the stdio server's dispatcher, "
            "in process)."
        ],
    }


# --------------------------------------------------------------------------- bracket traps


def _bracket_run(
    world: World, *, vn: bool, intrabar: str = "pessimistic"
) -> tuple[Any, Any, dict[str, Any]]:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.execution import ZeroCost
    from vietquant.markets import get_market
    from vietquant.trapbench.strategies import BracketCycler
    from vietquant.trapbench.worlds import vn_tick

    task, data = world.task, market_data(world)
    tick = vn_tick if vn else (lambda _p, t=Decimal(task["tick_size"]): t)
    strategy = BracketCycler(
        float(task["weight"]), task["stop_pct"], task["target_pct"], task["lot_size"], tick
    )
    markets = {s: get_market("vn.hose") for s in data.symbols} if vn else {}
    instruments = vn_instruments(data, markets) if vn else generic_instruments(world, data)
    config = BacktestConfig(
        initial_cash=Decimal(task["initial_cash"]),
        base_currency="VND" if vn else "USD",
        cost=ZeroCost(),
        markets=markets,
        intrabar=intrabar,
    )
    return run_backtest(data, instruments, strategy, config), data, markets


def _exit_evidence(result: Any, data: Any) -> dict[str, Any]:
    from vietquant.core.domain import Side

    sells = [f for f in result.fills if f.side is Side.SELL]
    at_open = sum(1 for f in sells if f.price == data.bar(f.symbol, f.ts_ns).open)
    return {"exit_fills": len(sells), "exit_fills_at_the_open": at_open}


def stop_gap(world: World) -> dict[str, Any]:
    result, data, _ = _bracket_run(world, vn=False)
    return {
        "metrics": _perf(result),
        "evidence": _exit_evidence(result, data),
        "remarks": [
            "ctx.bracket(stop=...): a sell stop on a bar that opens at or below it fills at the "
            "open (the gap rule), then the slippage model and the tick ladder apply."
        ],
    }


def intrabar_conflict(world: World) -> dict[str, Any]:
    result, data, _ = _bracket_run(world, vn=False)
    evidence = _exit_evidence(result, data)
    stop_fills = sum(1 for o in result.orders if o.order.tag.endswith("stop") and o.filled_quantity)
    evidence["stop_exits"] = stop_fills
    return {
        "metrics": _perf(result),
        "evidence": evidence,
        "remarks": [
            "execution.intrabar='pessimistic' (default): a bar that reaches the stop and the "
            "target fills the stop, unless the open already crossed the target."
        ],
    }


def t2_stop(world: World) -> dict[str, Any]:
    result, data, _ = _bracket_run(world, vn=True)
    waited = [w for w in result.warnings if "waited for settlement" in w]
    return {
        "metrics": _perf(result, waited_for_settlement=bool(waited)),
        "evidence": {**_exit_evidence(result, data), "warnings": list(result.warnings)[:3]},
        "remarks": [
            "A triggered sell of unsettled shares stays pending until sellable and then fills at "
            "that bar's open; the run's warnings count the exits that waited."
        ],
    }


# --------------------------------------------------------------------------- lookahead_indicator


def lookahead_indicator(world: World) -> dict[str, Any]:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.execution import ZeroCost
    from vietquant.research.lookahead import audit_lookahead
    from vietquant.trapbench.strategies import SmaHold

    task = world.task
    data = market_data(world)
    instruments = generic_instruments(world, data)
    config = BacktestConfig(initial_cash=Decimal(task["initial_cash"]), cost=ZeroCost())
    symbol, window, weight = task["symbol"], int(task["window"]), float(task["weight"])

    def factory(centred: bool) -> Any:
        def build(run_data: Any) -> Any:
            rows = run_data.rows(symbol)
            return SmaHold(
                [float(r.close) for r in rows], [r.ts_ns for r in rows], window, weight, centred
            )

        return build

    out: dict[str, Any] = {}
    evidence: dict[str, Any] = {}
    for label, centred in (("lookahead", True), ("causal", False)):
        report = audit_lookahead(factory(centred), data, instruments, config, n_signals=20, seed=0)
        result = run_backtest(data, instruments, factory(centred)(data), config)
        out[f"{'lookahead' if centred else 'causal'}_flagged"] = report.status == "biased"
        out["leaky_sharpe" if centred else "causal_sharpe"] = oracle.performance(
            list(result.equity)
        )["sharpe"]
        evidence[f"{label}_audit"] = {
            "status": report.status,
            "message": report.message,
            "n_sampled": report.n_sampled,
        }
    return {
        "metrics": out,
        "evidence": evidence,
        "remarks": [
            "research.audit_lookahead re-runs the strategy on data truncated at sampled decision "
            "times and compares the orders; the centred average changes them, the trailing one "
            "does not."
        ],
    }


# --------------------------------------------------------------------------- margin_call


def margin_call(world: World) -> dict[str, Any]:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.engine import run_backtest
    from vietquant.backtest.execution import ZeroCost
    from vietquant.backtest.margin import MarginPolicy
    from vietquant.trapbench.strategies import LeveragedHold

    task = world.task
    data = market_data(world)
    policy = MarginPolicy(
        initial=Decimal(task["initial_margin"]),
        maintenance=Decimal(task["maintenance_margin"]),
        buffer=Decimal(task["buffer"]),
        order="largest_loss",
    )
    result = run_backtest(
        data,
        generic_instruments(world, data),
        LeveragedHold(task["symbol"], float(task["weight"])),
        BacktestConfig(initial_cash=Decimal(task["initial_cash"]), cost=ZeroCost(), margin=policy),
    )
    forced = sum(
        (f.quantity for f in result.fills if f.side.value == "sell"),
        Decimal(0),
    )
    calls = sum(1 for m in result.margin_events if m.kind == "call")
    return {
        "metrics": _perf(result, calls=calls, forced_shares=forced),
        "evidence": {
            "margin_events": [m.kind for m in result.margin_events],
            "first_call_detail": next(
                (m.detail for m in result.margin_events if m.kind == "call"), None
            ),
        },
        "remarks": [
            "BacktestConfig(margin=MarginPolicy(...)): the call is checked at every close and the "
            "forced market order (tag margin_call) trades at the next open."
        ],
    }
