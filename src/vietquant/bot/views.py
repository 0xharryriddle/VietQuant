"""Chat renderings of sessions, P&L, latency, markouts, lead-lag, A/B tests and market data.

Every function returns Telegram HTML (escaped text, tables in ``<pre>``).  Labels of numbers
are the trading terms an operator reads in either language (P&L, fills, bps, p50); sentences
come from :mod:`vietquant.bot.text`.
"""

from __future__ import annotations

import math
import time
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from vietquant.bot.monitor import MARKOUTS_S
from vietquant.bot.text import esc, num, pre, qty, table

__all__ = [
    "ab_view",
    "dashboard",
    "fills_view",
    "latency_view",
    "lead_view",
    "market_view",
    "markouts_view",
    "orders_view",
    "params_view",
    "pnl_view",
    "positions_view",
    "sessions_view",
    "status_view",
]

_NS = 1_000_000_000


def _age(ns: int) -> str:
    seconds = max(0, (time.time_ns() - ns) // _NS)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s"


def _state(session: Any) -> str:
    if session.running and session.paused:
        return "paused"
    return str(session.state)


def sessions_view(manager: Any) -> str:
    rows = []
    for session in manager.sessions.values():
        spec = session.spec
        uptime = _age(session.started_ns) if session.running else "-"
        net = "-"
        if session.running and session.monitor is not None:
            net = num(session.monitor.pnl()["net"], 2, sign=True)
        elif session.summary:
            net = num(session.summary["net"], 2, sign=True)
        rows.append([spec.name, spec.mode, _state(session), uptime, net])
    if not rows:
        return "No sessions are configured."
    return "<b>Sessions</b>\n" + pre(table(rows, ["name", "mode", "state", "up", "net USD"]))


def status_view(session: Any) -> str:
    monitor = session.monitor
    head = f"<b>{esc(session.name)}</b> · {esc(session.spec.mode)} · {esc(_state(session))}"
    if not session.running or monitor is None:
        text = head
        if session.summary:
            text += (
                f"\nlast run: net {num(session.summary['net'], 2, sign=True)} USD, "
                f"{session.summary['fills']} fills, fees {num(session.summary['fees'], 2)}"
            )
        if session.error:
            text += f"\nerror: {esc(session.error)}"
        return text
    pnl = monitor.pnl()
    rate, peak = monitor.rate()
    lat = monitor.latency()
    lines = [
        head + f" · up {_age(session.started_ns)}",
        f"Net P&amp;L <b>{num(pnl['net'], 2, sign=True)}</b> USD "
        f"({num(pnl['net_bps'], 2, sign=True)} bps of turnover) · fees {num(pnl['fees'], 2)} "
        f"· DD {num(pnl['drawdown'], 2)}",
        f"Fills {pnl['fills']} · turnover {num(pnl['turnover'], 0)} · "
        f"{num(rate, 0)} msg/s (peak {peak})",
    ]
    feeds = " · ".join(
        f"{esc(v)} {num(s['p50'], 0)}/{num(s['p99'], 0)} ms" for v, s in lat["feeds"].items()
    )
    if feeds:
        lines.append("Feed delay p50/p99: " + feeds)
    risk = session.node.runtime.risk
    if risk.killed:
        lines.append(f"⛔ kill switch: {esc(risk.kill_reason)}")
    positions = [p for p in monitor.positions() if p["quantity"] != 0]
    if positions:
        lines.append(
            "Pos: "
            + ", ".join(
                f"{esc(p['instrument'].split(':')[-1])} {qty(p['quantity'])}" for p in positions
            )
        )
    if session.ab is not None:
        test = session.ab
        lines.append(
            f"A/B {esc(test.param)}: block {test.index + 1}/{test.blocks} "
            f"({'A' if test.schedule[min(test.index, test.blocks - 1)] == 0 else 'B'})"
        )
    return "\n".join(lines)


def pnl_view(session: Any) -> str:
    monitor = session.monitor
    pnl = monitor.pnl()
    rows = [
        ["equity", num(pnl["equity"], 2)],
        ["start", num(pnl["start_equity"], 2)],
        ["net", num(pnl["net"], 2, sign=True)],
        ["gross (before fees)", num(pnl["gross"], 2, sign=True)],
        ["realized", num(pnl["realized"], 2, sign=True)],
        ["unrealized", num(pnl["unrealized"], 2, sign=True)],
        ["fees", num(pnl["fees"], 2)],
        ["turnover", num(pnl["turnover"], 0)],
        ["net bps of turnover", num(pnl["net_bps"], 2, sign=True)],
        ["drawdown now", num(pnl["drawdown"], 2)],
        ["max drawdown", num(pnl["max_drawdown"], 2)],
        ["fills", str(pnl["fills"])],
    ]
    return f"<b>{esc(session.name)} P&amp;L (USD)</b>\n" + pre(table(rows))


def positions_view(session: Any) -> str:
    rows = []
    for p in session.monitor.positions():
        if p["quantity"] == 0:
            continue
        rows.append(
            [
                p["instrument"],
                qty(p["quantity"]),
                num(p["average_price"], 2),
                num(p["mark"], 2),
                num(p["unrealized"], 2, sign=True),
                num(p["used_pct"], 0) + "%" if not math.isnan(p["used_pct"]) else "-",
            ]
        )
    if not rows:
        return f"<b>{esc(session.name)}</b>: flat."
    return f"<b>{esc(session.name)} positions</b>\n" + pre(
        table(rows, ["instrument", "qty", "avg", "mark", "uPnL", "limit"])
    )


def orders_view(session: Any) -> str:
    rt = session.node.runtime
    rows = []
    for order in rt.oms.open_orders():
        rows.append(
            [
                order.instrument.split(":")[-1],
                order.side.value,
                qty(order.quantity),
                num(order.price, 2) if order.price is not None else "mkt",
                order.state.value if hasattr(order.state, "value") else str(order.state),
            ]
        )
    counts = session.monitor.order_counts
    summary = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    reasons = session.monitor.reject_reasons.most_common(3)
    text = f"<b>{esc(session.name)} orders</b>\n"
    text += (
        pre(table(rows, ["sym", "side", "qty", "price", "state"])) if rows else "No open orders.\n"
    )
    text += f"\nTotals: {esc(summary) or '-'}"
    if reasons:
        text += "\nTop rejections: " + "; ".join(f"{esc(r)} ×{n}" for r, n in reasons)
    return text


def fills_view(session: Any, n: int = 10) -> str:
    fills = list(session.monitor.recent_fills)[-n:]
    if not fills:
        return f"<b>{esc(session.name)}</b>: no fills yet."
    rows = []
    for f in reversed(fills):
        when = datetime.fromtimestamp(f.ts_init / _NS, UTC).strftime("%H:%M:%S")
        rows.append(
            [
                when,
                f.instrument.split(":")[-1],
                f.side.value,
                qty(f.quantity),
                num(f.price, 2),
                num(f.fee, 4),
                f.liquidity or "-",
            ]
        )
    return f"<b>{esc(session.name)} last {len(rows)} fills (UTC)</b>\n" + pre(
        table(rows, ["time", "sym", "side", "qty", "price", "fee", "liq"])
    )


def markouts_view(session: Any) -> str:
    rows = []
    for row in session.monitor.fill_table():
        line = [
            row["instrument"].split(":")[-1],
            str(row["fills"]),
            num(row["capture_bps"], 2, sign=True),
        ]
        for h in MARKOUTS_S:
            mean = row[f"markout_{h}s"]
            t = row[f"markout_{h}s_t"]
            line.append(f"{num(mean, 2, sign=True)} ({num(t, 1)})")
        rows.append(line)
    if not rows:
        return f"<b>{esc(session.name)}</b>: no fills yet."
    header = ["sym", "fills", "edge@fill"] + [f"{h}s (t)" for h in MARKOUTS_S]
    note = (
        "\nbps of the fill price, sign = in your favour. edge@fill: mid when the fill was heard "
        "minus price; markouts: the mid 1/10/60 s later. edge@fill − markout = adverse selection."
    )
    return f"<b>{esc(session.name)} markouts</b>\n" + pre(table(rows, header)) + esc(note)


def latency_view(session: Any, loop_lag_ms: float) -> str:
    lat = session.monitor.latency()
    rows = []
    for venue, s in lat["feeds"].items():
        rows.append(
            [
                f"feed {venue}",
                num(s["p50"], 0),
                num(s["p90"], 0),
                num(s["p99"], 0),
                num(s["max"], 0),
                str(s["n"]),
            ]
        )
    ack = lat["ack"]
    rows.append(
        ["order ack", num(ack["p50"], 0), num(ack["p90"], 0), num(ack["p99"], 0), "", str(ack["n"])]
    )
    lag = lat["loop_lag"]
    rows.append(["loop lag", num(lag["p50"], 0), "", num(lag["p99"], 0), num(lag["max"], 0), ""])
    text = f"<b>{esc(session.name)} latency (ms)</b>\n" + pre(
        table(rows, ["", "p50", "p90", "p99", "max", "n"])
    )
    text += (
        f"\n{num(lat['rate'], 0)} msg/s now, peak {lat['peak_rate']}/s · "
        f"{lat['events']} events · loop lag now {num(loop_lag_ms, 0)} ms"
    )
    text += esc(
        "\nFeed delay = receipt minus the venue's stamp (includes clock offset). If order acks "
        "rise with the message rate, the node is too slow; if they rise alone, the venue is."
    )
    return text


def lead_view(session: Any) -> str:
    leads = session.monitor.lead()
    if not leads:
        return f"<b>{esc(session.name)}</b>: no traded/reference pair to compare."
    parts = [f"<b>{esc(session.name)} lead-lag</b> (mids every 250 ms, last ≤10 min)"]
    for pair, rows in leads.items():
        if not rows:
            parts.append(f"{esc(pair)}: collecting samples…")
            continue
        best = max(rows, key=lambda r: r[1] if not math.isnan(r[1]) else -9)
        body = [[f"{lag} ms", num(c, 3)] for lag, c in rows]
        n = session.monitor.lead_samples(pair)
        noise = 2 / math.sqrt(n) if n else math.nan
        parts.append(
            f"{esc(pair)}: corr(reference move, traded move after lag)\n"
            + pre(table(body, ["lag", "corr"]))
            + f"strongest at {best[0]} ms; {n} steps, |corr| under {num(noise, 3)} is noise"
        )
    return "\n".join(parts)


def params_view(session: Any, params: dict[str, dict[str, Any]]) -> str:
    if not params:
        return f"<b>{esc(session.name)}</b>: no tunable strategy."
    names = sorted({k for p in params.values() for k in p})
    ids = sorted(params)
    rows = [[n] + [_val(params[i].get(n)) for i in ids] for n in names]
    bounds = session.spec.tunable
    text = f"<b>{esc(session.name)} parameters</b>\n" + pre(table(rows, ["param", *ids]))
    if bounds:
        text += "Chat may set: " + esc(
            ", ".join(f"{k} [{lo}, {hi}]" for k, (lo, hi) in sorted(bounds.items()))
        )
    return text


def _val(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, Decimal):
        return qty(value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def ab_view(test: Any) -> str:
    s = test.summary()
    rows = []
    for label in ("A", "B"):
        arm = s[label]
        rows.append(
            [
                label,
                _val(arm["value"]),
                str(arm["n"]),
                num(arm["mean_pnl"], 2, sign=True),
                num(arm["sd"], 2),
                str(arm["fills"]),
                num(arm["bps"], 2, sign=True),
            ]
        )
    text = (
        f"<b>A/B {esc(test.session)} · {esc(test.param)}</b> · blocks {s['blocks_done']}/"
        f"{s['blocks']} of {num(test.block_s / 60, 0)} min (washout {num(test.washout_s, 0)} s)\n"
    )
    text += pre(table(rows, ["arm", "value", "n", "USD/blk", "sd", "fills", "bps"]))
    text += (
        f"A − B = {num(s['diff'], 2, sign=True)} USD per block (se {num(s['se'], 2)}, "
        f"Welch t {num(s['t'], 2)})"
    )
    text += esc(
        "\nInventory carried from one block into the next adds noise; read |t| < 2 as "
        "no difference yet."
    )
    return text


def market_view(snap: dict[str, Any]) -> str:
    coin = esc(snap["coin"])
    parts = [f"<b>{coin}</b>"]
    hl = snap.get("hyperliquid")
    if hl:
        rows = []
        for (bp, bs), (ap, az) in zip(hl["bids"], hl["asks"], strict=False):
            rows.append([qty(bs), num(bp, 2), num(ap, 2), qty(az)])
        parts.append(
            "Hyperliquid book\n"
            + pre(table(rows, ["bid size", "bid", "ask", "ask size"]))
            + f"mid {num(hl['mid'], 2)} · funding {_rate(hl['funding'])}/"
            f"{num(hl['funding_interval_h'], 0)}h · OI {num(hl['open_interest'], 0)}"
        )
    else:
        parts.append("Hyperliquid: " + esc(snap.get("hyperliquid_error", "unavailable")))
    bn = snap.get("binance")
    if bn:
        nxt = datetime.fromtimestamp(bn["next_funding_ns"] / _NS, UTC).strftime("%H:%M")
        parts.append(
            f"Binance USD-M: {num(bn['bid'], 2)} / {num(bn['ask'], 2)} "
            f"(sizes {qty(bn['bid_size'])} / {qty(bn['ask_size'])}) · mark {num(bn['mark'], 2)} "
            f"· funding {_rate(bn['funding'])}/8h, next {nxt} UTC"
        )
    else:
        parts.append("Binance USD-M: " + esc(snap.get("binance_error", "unavailable")))
    if "basis_bps" in snap:
        parts.append(f"Hyperliquid − Binance mid: {num(snap['basis_bps'], 2, sign=True)} bps")
    return "\n".join(parts)


def _rate(rate: Any) -> str:
    if rate is None:
        return "-"
    return num(float(rate) * 10_000, 3, sign=True) + " bps"


def dashboard(session: Any, loop_lag_ms: float) -> str:
    text = status_view(session)
    if session.running and session.monitor is not None:
        stamp = datetime.now(UTC).strftime("%H:%M:%S")
        text += f"\n<i>updated {stamp} UTC · loop lag {num(loop_lag_ms, 0)} ms</i>"
    return text
