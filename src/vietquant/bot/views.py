"""Chat screens: sessions, status, P&L, positions, orders, fills, markouts, latency, lead-lag,
parameters, A/B tests and market snapshots, plus the buttons under them.

Every function returns Telegram HTML: escaped text, aligned tables in ``<pre>`` kept narrow
enough for a phone (about 36 characters), and explanations folded into an expandable
quotation so a screen shows the numbers first.  Labels follow :class:`UI` (Vietnamese or
English, and the operator's time zone).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, tzinfo
from decimal import Decimal
from typing import Any

from vietquant.bot.monitor import MARKOUTS_S
from vietquant.bot.text import esc, num, pre, qty, table

__all__ = [
    "UI",
    "VIEWS",
    "ab_view",
    "dashboard",
    "fills_view",
    "home_view",
    "latency_view",
    "lead_view",
    "market_view",
    "markouts_view",
    "note",
    "orders_view",
    "params_view",
    "pnl_view",
    "positions_view",
    "session_buttons",
    "sessions_view",
    "status_view",
]

_NS = 1_000_000_000
Buttons = list[list[tuple[str, str]]]

# label key -> (Vietnamese, English)
_LABELS: dict[str, tuple[str, str]] = {
    "running": ("đang chạy", "running"),
    "paused": ("tạm dừng", "paused"),
    "starting": ("đang khởi động", "starting"),
    "stopping": ("đang dừng", "stopping"),
    "finished": ("đã dừng", "stopped"),
    "failed": ("lỗi", "failed"),
    "idle": ("chưa chạy", "idle"),
    "net": ("ròng", "net"),
    "per_turnover": ("bps/doanh số", "bps of turnover"),
    "fees": ("phí", "fees"),
    "drawdown": ("sụt giảm", "drawdown"),
    "max": ("tối đa", "max"),
    "fills": ("lệnh khớp", "fills"),
    "turnover": ("doanh số", "turnover"),
    "msgs": ("tin/giây", "msg/s"),
    "peak": ("đỉnh", "peak"),
    "feed": ("Độ trễ feed", "Feed delay"),
    "data_ago": ("dữ liệu cách đây {age}", "data {age} ago"),
    "data_age": ("tuổi dữ liệu", "data age"),
    "held_paused": (
        "đang giữ ở trạng thái tạm dừng: khởi động lại bot không chạy phiên này, dùng /run",
        "held paused: a bot restart does not start it, /run does",
    ),
    "held_stopped": (
        "đã dừng từ chat: khởi động lại bot không chạy phiên này, dùng /run",
        "stopped from the chat: a bot restart does not start it, /run does",
    ),
    "no_data": ("chưa có dữ liệu", "no data"),
    "last_fill": ("khớp lần cuối cách đây {age}", "last fill {age} ago"),
    "no_fill": ("chưa khớp lệnh nào", "no fill yet"),
    "clock_slow": (
        "đồng hồ máy chậm hơn {venue} ≥ {ms} ms (đồng bộ lại giờ)",
        "clock behind {venue} by ≥ {ms} ms (sync the time)",
    ),
    "positions": ("Vị thế", "Positions"),
    "flat": ("Không có vị thế.", "Flat."),
    "last_run": ("Lần chạy trước", "Last run"),
    "error": ("Lỗi", "Error"),
    "kill": ("Kill switch", "Kill switch"),
    "block": ("khối", "block"),
    "sessions": ("Phiên giao dịch", "Sessions"),
    "no_sessions": ("Chưa cấu hình phiên nào.", "No sessions are configured."),
    "pnl": ("Lãi/lỗ", "P&L"),
    "equity": ("vốn hiện tại", "equity"),
    "start_equity": ("vốn ban đầu", "start"),
    "gross": ("trước phí", "gross"),
    "realized": ("đã chốt", "realized"),
    "unrealized": ("chưa chốt", "unrealized"),
    "bps": ("bps/doanh số", "bps/turnover"),
    "dd_now": ("sụt giảm", "drawdown"),
    "dd_max": ("sụt giảm max", "max drawdown"),
    "orders": ("Lệnh đang chờ", "Open orders"),
    "no_orders": ("Không có lệnh chờ.", "No open orders."),
    "totals": ("Tổng", "Totals"),
    "os_submitted": ("đã gửi", "submitted"),
    "os_accepted": ("được nhận", "accepted"),
    "os_canceled": ("đã huỷ", "canceled"),
    "os_filled": ("đã khớp", "filled"),
    "os_rejected": ("bị từ chối", "rejected"),
    "os_expired": ("hết hạn", "expired"),
    "rejects": ("Bị từ chối nhiều nhất", "Top rejections"),
    "recent_fills": ("lệnh khớp gần nhất", "recent fills"),
    "no_fills": ("Chưa có lệnh khớp.", "No fills yet."),
    "buy": ("mua", "buy"),
    "sell": ("bán", "sell"),
    "markouts": ("Markout (bps)", "Markouts (bps)"),
    "latency": ("Độ trễ (ms)", "Latency (ms)"),
    "ack": ("xác nhận lệnh", "order ack"),
    "loop": ("vòng lặp", "event loop"),
    "now": ("hiện tại", "now"),
    "events": ("sự kiện", "events"),
    "lead": ("Sàn nào đi trước", "Lead-lag"),
    "collecting": ("đang thu thập mẫu…", "collecting samples…"),
    "strongest": ("mạnh nhất ở", "strongest at"),
    "noise": ("dưới {x} là nhiễu", "below {x} is noise"),
    "params": ("Tham số", "Parameters"),
    "no_params": ("Không có chiến lược chỉnh được.", "No tunable strategy."),
    "may_set": ("Được chỉnh qua chat", "Chat may set"),
    "market": ("Thị trường", "Market"),
    "unavailable": ("không lấy được", "unavailable"),
    "basis": ("Chênh lệch Hyperliquid − Binance", "Hyperliquid − Binance"),
    "next": ("kỳ sau", "next"),
    "updated": ("cập nhật", "updated"),
    "ab_sig": ("Khác biệt có ý nghĩa: {who} tốt hơn", "Significant: {who} is better"),
    "ab_wait": (
        "Chưa đủ bằng chứng: dãy tin cậy còn chứa 0",
        "Not enough evidence yet: the sequence still contains 0",
    ),
    "ab_can_stop": ("có thể dừng", "may stop"),
    "ab_futile": (
        "Không có khác biệt ≥ {x}: nên dừng",
        "No difference as large as {x}: consider stopping",
    ),
    "ab_paired": ("theo cặp", "paired"),
    "ab_mean": ("trung bình", "mean"),
    "ab_median": ("trung vị", "median"),
    "ab_pairs": ("cặp", "pairs"),
    "ab_p": ("p xem liên tục", "always-valid p"),
    "ab_cs": ("dãy tin cậy {c}%", "{c}% sequence"),
    "ab_unit_markout": ("bps doanh số (markout)", "bps of turnover (markout)"),
    "ab_dropped": (
        "{n} cặp bị bỏ vì một khối không khớp lệnh",
        "{n} pair(s) dropped: a block had no turnover",
    ),
    "ab_robust": ("Trung vị", "Median"),
    "ab_trimmed": ("TB cắt {p}%", "trimmed {p}%"),
    "ab_sign_p": ("p dấu", "sign p"),
    "ab_variance": ("phương sai", "variance"),
    "ab_mde": ("MDE", "MDE"),
    "ab_target": ("mục tiêu", "target"),
    "ab_seen": ("mức đang thấy", "seen so far"),
    "ab_eta": ("Để thấy {e} ({w})", "To see {e} ({w})"),
    "ab_left": ("còn", "left"),
    "ab_logged": (
        "Đã ghi vào nghiên cứu {study} (lần thử #{trial})",
        "Logged as trial #{trial} of study {study}",
    ),
    "ab_auto": ("tự dừng khi có kết luận", "auto-stop on a conclusion"),
    "per_block": ("USD mỗi khối", "USD per block"),
    "of": ("trong", "of"),
    "washout": ("bỏ qua đầu khối", "washout"),
    "user_id": ("user id", "user id"),
    "home_hint": (
        "Chọn một phiên bên dưới, hoặc gõ /help.",
        "Pick a session below, or send /help.",
    ),
}

_NOTES: dict[str, tuple[str, str]] = {
    "markouts": (
        "Đơn vị bps của giá khớp, dấu + là có lợi cho bạn. Edge: giá giữa lúc nghe thấy lệnh "
        "khớp trừ giá khớp. 1s/10s/60s: giá giữa sau chừng ấy giây. Edge trừ markout là phần "
        "thị trường lấy lại (adverse selection). Dấu * là |t| ≥ 2.",
        "Bps of the fill price, + is in your favour. Edge: the mid when the fill was heard "
        "minus the fill price. 1s/10s/60s: the mid that long later. Edge minus a markout is "
        "what the market took back (adverse selection). * marks |t| ≥ 2.",
    ),
    "latency": (
        "Độ trễ feed = lúc nhận trừ dấu thời gian của sàn (gồm cả lệch đồng hồ, nên xem xu "
        "hướng hơn là con số tuyệt đối). Nếu thời gian xác nhận lệnh tăng cùng số tin/giây thì "
        "máy chạy bot đang quá tải; nếu nó tăng một mình thì sàn đang chậm.",
        "Feed delay = receipt minus the venue's stamp (it includes the clock offset, so read "
        "the trend). If order acks rise with the message rate, the bot's machine is too slow; "
        "if they rise alone, the venue is.",
    ),
    "lead": (
        "Tương quan giữa biến động giá giữa của sàn tham chiếu và của sàn giao dịch sau độ trễ "
        "đó, lấy mẫu mỗi 250 ms trong tối đa 10 phút gần nhất.",
        "Correlation of the reference venue's mid move with the traded venue's mid move that "
        "lag later, sampled every 250 ms over the last 10 minutes at most.",
    ),
    "ab": (
        "Tham số đổi qua lại giữa A và B theo từng cặp khối liền kề, thứ tự trong cặp ngẫu nhiên; "
        "đầu mỗi khối bị bỏ qua để vị thế cũ lắng xuống. Kết quả chính là hiệu A − B của hai khối "
        "trong mỗi cặp: trôi dạt của thị trường vào hiệu với hai dấu ngược nhau nên trung bình "
        "không bị lệch. p xem liên tục và dãy tin cậy hợp lệ ở mọi thời điểm, nên nhìn bao lần "
        "cũng không làm tăng báo động giả; dãy tin cậy không chứa 0 nghĩa là có thể dừng. "
        "MDE là hiệu nhỏ nhất thấy được với xác suất 80% ở số cặp đó, tính từ độ lệch chuẩn "
        "thật của hiệu; phần dự báo là số cặp cần nếu mức hiện tại là thật. Dãy dấu (trung vị) "
        "không cần giả định phân phối. Vị thế mang từ khối trước sang vẫn gây nhiễu.",
        "The parameter alternates between A and B in adjacent block pairs, the order inside a "
        "pair random; the start of each block is not measured so the previous inventory settles. "
        "The main result is A − B of the two blocks of each pair: market drift enters the "
        "difference with both signs, so its mean is unbiased. The always-valid p and the "
        "confidence sequence hold at every moment, so looking as often as you like does not "
        "raise the false-alarm rate; a sequence that excludes 0 means you may stop. MDE is the "
        "smallest difference seen with 80% probability at that many pairs, from the measured "
        "sd of the differences; the forecast is the number of pairs needed if the effect "
        "shown is real. The sign test (median) needs no distribution assumption. Inventory "
        "carried between blocks still adds noise.",
    ),
}

_STATE_ICON = {
    "running": "🟢",
    "paused": "⏸",
    "starting": "⏳",
    "stopping": "⏳",
    "finished": "⚪",
    "failed": "🔴",
    "idle": "⚪",
}

_VENUES = {
    "BINANCE_USDM": "Binance",
    "BINANCE": "Binance spot",
    "HYPERLIQUID": "Hyperliquid",
    "COINBASE": "Coinbase",
    "KRAKEN": "Kraken",
}


@dataclass(frozen=True)
class UI:
    """Language and time zone of the screens."""

    lang: str = "vi"
    tz: tzinfo = field(default=UTC)
    silence_s: float | None = 30.0  # a venue silent this long gets a warning sign

    def __call__(self, key: str, **fields: Any) -> str:
        """A label (escaped); ``fields`` fill its ``{placeholders}``."""
        vi, en = _LABELS[key]
        text = vi if self.lang == "vi" else en
        return esc(text.format(**fields) if fields else text)

    def clock(self, ns: int | None = None, *, seconds: bool = True) -> str:
        moment = datetime.now(self.tz) if ns is None else datetime.fromtimestamp(ns / _NS, self.tz)
        return moment.strftime("%H:%M:%S" if seconds else "%H:%M")


def note(ui: UI, key: str) -> str:
    """An explanation folded under the numbers (Telegram's expandable quotation)."""
    vi, en = _NOTES[key]
    return f"<blockquote expandable>{esc(vi if ui.lang == 'vi' else en)}</blockquote>"


def _ago(seconds: float) -> str:
    """``12 s``, ``5 min``, ``3.5 h`` for an elapsed time."""
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _feed_part(venue: str, stats: dict[str, Any], ui: UI) -> str:
    """``Binance 28 ms`` for a venue with data in the window, and how old its data is."""
    age = stats.get("age_s", math.nan)
    name = esc(_venue(venue))
    stale = ui.silence_s is not None and age == age and age > ui.silence_s
    if stats["n"] == 0:
        return f"{name} ⚠️ {ui('no_data') if age != age else ui('data_ago', age=_ago(age))}"
    out = f"{name} {num(stats['p50'], 0)} ms"
    if stale:
        out += f" ⚠️ {ui('data_ago', age=_ago(age))}"
    return out


def _last_fill(monitor: Any, ui: UI) -> str:
    age = monitor.last_fill_age_s()
    return ui("no_fill") if age is None else ui("last_fill", age=_ago(age))


def _age(ns: int) -> str:
    seconds = max(0, (time.time_ns() - ns) // _NS)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s"


def _state(session: Any) -> str:
    if session.running and session.paused:
        return "paused"
    return str(session.state)


def _dot(value: Any) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "⚪"
    if math.isnan(x) or x == 0:
        return "⚪"
    return "🟢" if x > 0 else "🔴"


def _sym(instrument: str) -> str:
    return instrument.split(":")[-1]


def _venue(code: str) -> str:
    return _VENUES.get(code, code.title())


def _px(value: Any) -> str:
    """A price with as many decimals as its size needs (2 above 1, up to 6 below)."""
    if value is None:
        return "-"
    x = float(value)
    if not math.isfinite(x):
        return "-"
    digits = 2 if abs(x) >= 1 else 4 if abs(x) >= 0.01 else 6
    return num(x, digits)


def _size(value: Any) -> str:
    """A size in at most five significant characters, for narrow book tables."""
    if value is None:
        return "-"
    x = float(value)
    if abs(x) >= 1000:
        return num(x, 0)
    if abs(x) >= 1:
        return num(x, 2)
    return f"{x:.4f}".rstrip("0").rstrip(".") or "0"


def _signed_qty(value: Decimal) -> str:
    text = qty(value)
    return text if text.startswith("−") or value == 0 else "+" + text


def _title(icon: str, name: str, what: str) -> str:
    return f"{icon} <b>{esc(name)}</b> · {what}"


# -- sessions -----------------------------------------------------------------------------------


def sessions_view(manager: Any, ui: UI) -> str:
    lines = [f"🗂 <b>{ui('sessions')}</b>"]
    for session in manager.sessions.values():
        state = _state(session)
        parts = [
            f"{_STATE_ICON.get(state, '⚪')} <b>{esc(session.name)}</b>",
            esc(session.spec.mode),
            ui(state) if state in _LABELS else esc(state),
        ]
        net = None
        if session.running and session.monitor is not None:
            parts.append(_age(session.started_ns))
            net = session.monitor.pnl()["net"]
        elif session.summary:
            net = session.summary["net"]
        if net is not None:
            parts.append(f"{num(net, 2, sign=True)} USD")
        lines.append(" · ".join(parts))
    if len(lines) == 1:
        lines.append(ui("no_sessions"))
    return "\n".join(lines)


def home_view(manager: Any, ui: UI, role: str, welcome: str) -> str:
    return welcome + "\n\n" + sessions_view(manager, ui) + "\n\n<i>" + ui("home_hint") + "</i>"


def status_view(session: Any, ui: UI) -> str:
    monitor = session.monitor
    state = _state(session)
    head = (
        f"{_STATE_ICON.get(state, '⚪')} <b>{esc(session.name)}</b> · {esc(session.spec.mode)} · "
        + (ui(state) if state in _LABELS else esc(state))
    )
    if not session.running or monitor is None:
        lines = [head]
        if session.summary:
            s = session.summary
            lines.append(
                f"{_dot(s['net'])} {ui('last_run')}: <b>{num(s['net'], 2, sign=True)} USD</b> · "
                f"{s['fills']} {ui('fills')} · {ui('fees')} {num(s['fees'], 2)}"
            )
        if session.error:
            lines.append(f"❗ {ui('error')}: {esc(session.error)}")
        return "\n".join(lines)
    pnl = monitor.pnl()
    rate, peak = monitor.rate()
    lat = monitor.latency()
    lines = [
        head + f" · ⏱ {_age(session.started_ns)}",
        f"{_dot(pnl['net'])} <b>{num(pnl['net'], 2, sign=True)} USD</b> {ui('net')} · "
        f"{num(pnl['net_bps'], 2, sign=True)} {ui('per_turnover')}",
        f"💸 {ui('fees')} {num(pnl['fees'], 2)} · 📉 {ui('drawdown')} {num(pnl['drawdown'], 2)} "
        f"({ui('max')} {num(pnl['max_drawdown'], 2)})",
        f"🔁 {pnl['fills']} {ui('fills')} · {ui('turnover')} {num(pnl['turnover'], 0)} USD · "
        + _last_fill(monitor, ui),
    ]
    feeds = " · ".join(_feed_part(v, s, ui) for v, s in lat["feeds"].items())
    if feeds:
        lines.append(f"📡 {ui('feed')} p50: {feeds}")
    for venue, behind in lat["clock_behind_ms"].items():
        lines.append(f"⏰ {ui('clock_slow', venue=_venue(venue), ms=f'{behind:.0f}')}")
    lines.append(f"⚡ {num(rate, 0)} {ui('msgs')} ({ui('peak')} {num(peak, 0)})")
    positions = [p for p in monitor.positions() if p["quantity"] != 0]
    if positions:
        lines.append(
            "📦 "
            + " · ".join(
                f"{esc(_sym(p['instrument']))} {_signed_qty(p['quantity'])}" for p in positions
            )
        )
    risk = session.node.runtime.risk
    if risk.killed:
        lines.append(f"⛔ {ui('kill')}: {esc(risk.kill_reason)}")
    if session.ab is not None:
        test = session.ab
        arm = "A" if test.schedule[min(test.index, test.blocks - 1)] == 0 else "B"
        lines.append(
            f"🧪 A/B {esc(test.param)}: {ui('block')} {test.index + 1}/{test.blocks} ({arm})"
        )
    return "\n".join(lines)


def dashboard(session: Any, ui: UI, loop_lag_ms: float) -> str:
    text = status_view(session, ui)
    if session.running and session.monitor is not None:
        text += f"\n<i>🕒 {ui('updated')} {ui.clock()} · {ui('loop')} {num(loop_lag_ms, 0)} ms</i>"
    return text


# -- money, positions, orders, fills ------------------------------------------------------------


def pnl_view(session: Any, ui: UI) -> str:
    pnl = session.monitor.pnl()
    rows = [
        [ui("net"), num(pnl["net"], 2, sign=True)],
        [ui("gross"), num(pnl["gross"], 2, sign=True)],
        [ui("realized"), num(pnl["realized"], 2, sign=True)],
        [ui("unrealized"), num(pnl["unrealized"], 2, sign=True)],
        [ui("fees"), num(pnl["fees"], 2)],
        [ui("dd_now"), num(pnl["drawdown"], 2)],
        [ui("dd_max"), num(pnl["max_drawdown"], 2)],
        [ui("equity"), num(pnl["equity"], 2)],
        [ui("start_equity"), num(pnl["start_equity"], 2)],
        [ui("turnover"), num(pnl["turnover"], 0)],
        [ui("bps"), num(pnl["net_bps"], 2, sign=True)],
        [ui("fills"), str(pnl["fills"])],
    ]
    head = _title(_dot(pnl["net"]), session.name, f"{ui('pnl')} (USD)")
    return head + "\n" + pre(table(rows, escaped=True))


def positions_view(session: Any, ui: UI) -> str:
    rows = []
    for p in session.monitor.positions():
        if p["quantity"] == 0:
            continue
        used = p["used_pct"]
        rows.append(
            [
                _sym(p["instrument"]),
                _signed_qty(p["quantity"]),
                _px(p["average_price"]),
                num(p["unrealized"], 2, sign=True),
                "-" if math.isnan(used) else num(used, 0) + "%",
            ]
        )
    head = _title("📦", session.name, ui("positions"))
    if not rows:
        return head + "\n" + ui("flat")
    return head + "\n" + pre(table(rows, ["", "qty", "avg", "uPnL", "lim"]))


def orders_view(session: Any, ui: UI) -> str:
    rows = []
    for order in session.node.runtime.oms.open_orders():
        side = getattr(order.side, "value", str(order.side))
        rows.append(
            [
                _sym(order.instrument),
                ui(side) if side in ("buy", "sell") else esc(side),
                qty(order.quantity),
                _px(order.price) if order.price is not None else "mkt",
            ]
        )
    text = _title("📋", session.name, ui("orders")) + "\n"
    text += pre(table(rows, escaped=True)) if rows else ui("no_orders") + "\n"
    counts = session.monitor.order_counts
    if counts:
        text += f"\nΣ {ui('totals')}: " + " · ".join(
            f"{ui('os_' + k) if 'os_' + k in _LABELS else esc(k)} {v}"
            for k, v in sorted(counts.items())
        )
    reasons = session.monitor.reject_reasons.most_common(3)
    if reasons:
        text += f"\n🚫 {ui('rejects')}: " + "; ".join(f"{esc(r)} ×{n}" for r, n in reasons)
    return text


def fills_view(session: Any, ui: UI, n: int = 10) -> str:
    fills = list(session.monitor.recent_fills)[-n:]
    head = _title("🔁", session.name, f"{len(fills)} {ui('recent_fills')}")
    if not fills:
        return _title("🔁", session.name, ui("no_fills"))
    rows = []
    for f in reversed(fills):
        side = f.side.value
        rows.append(
            [
                ui.clock(f.ts_init),
                _sym(f.instrument),
                ui(side) if side in ("buy", "sell") else esc(side),
                qty(f.quantity),
                _px(f.price),
                {"maker": "M", "taker": "T"}.get(f.liquidity, "-"),
            ]
        )
    return head + "\n" + pre(table(rows, escaped=True))


# -- edge and speed -----------------------------------------------------------------------------


def markouts_view(session: Any, ui: UI) -> str:
    rows = []
    for row in session.monitor.fill_table():
        line = [_sym(row["instrument"]), str(row["fills"]), num(row["capture_bps"], 1, sign=True)]
        for h in MARKOUTS_S:
            mean, t = row[f"markout_{h}s"], row[f"markout_{h}s_t"]
            star = "*" if isinstance(t, float) and not math.isnan(t) and abs(t) >= 2 else ""
            line.append(num(mean, 1, sign=True) + star)
        rows.append(line)
    if not rows:
        return _title("🎯", session.name, ui("no_fills"))
    header = ["", "n", "edge"] + [f"{h}s" for h in MARKOUTS_S]
    return (
        _title("🎯", session.name, ui("markouts"))
        + "\n"
        + pre(table(rows, header))
        + note(ui, "markouts")
    )


def latency_view(session: Any, ui: UI, loop_lag_ms: float) -> str:
    lat = session.monitor.latency()
    rows = []
    for venue, s in lat["feeds"].items():
        rows.append(
            [_venue(venue), num(s["p50"], 0), num(s["p90"], 0), num(s["p99"], 0), num(s["max"], 0)]
        )
    ack = lat["ack"]
    rows.append([ui("ack"), num(ack["p50"], 0), num(ack["p90"], 0), num(ack["p99"], 0), "-"])
    lag = lat["loop_lag"]
    rows.append([ui("loop"), num(lag["p50"], 0), "-", num(lag["p99"], 0), num(lag["max"], 0)])
    text = _title("⏱", session.name, ui("latency")) + "\n"
    text += pre(table(rows, ["", "p50", "p90", "p99", "max"], escaped=True))
    ages = " · ".join(
        f"{esc(_venue(v))} {_ago(s['age_s'])}"
        + (" ⚠️" if ui.silence_s is not None and s["age_s"] > ui.silence_s else "")
        for v, s in lat["feeds"].items()
        if s["age_s"] == s["age_s"]
    )
    if ages:
        text += f"📡 {ui('data_age')}: {ages}\n"
    for venue, behind in lat["clock_behind_ms"].items():
        text += f"⏰ {ui('clock_slow', venue=_venue(venue), ms=f'{behind:.0f}')}\n"
    text += (
        f"⚡ {num(lat['rate'], 0)} {ui('msgs')} ({ui('peak')} {num(lat['peak_rate'], 0)}) · "
        f"{num(lat['events'], 0)} {ui('events')} · {ui('loop')} {num(loop_lag_ms, 0)} ms"
    )
    return text + note(ui, "latency")


def _bar(value: float, scale: float, width: int = 8) -> str:
    if math.isnan(value) or scale <= 0:
        return ""
    cells = round(abs(value) / scale * width)
    return ("█" if value >= 0 else "░") * max(0, min(width, cells))


def lead_view(session: Any, ui: UI) -> str:
    leads = session.monitor.lead()
    parts = [_title("🧭", session.name, ui("lead"))]
    if not leads:
        return parts[0] + "\n-"
    for pair, rows in leads.items():
        traded, _, ref = pair.partition(" vs ")
        label = f"<b>{esc(_sym(traded))}</b> ({esc(_venue(traded.split(':')[0]))} ← "
        label += f"{esc(_venue(ref.split(':')[0]))})"
        if not rows:
            parts.append(f"{label}: {ui('collecting')}")
            continue
        finite = [c for _, c in rows if not math.isnan(c)]
        scale = max((abs(c) for c in finite), default=0.0)
        best = max(rows, key=lambda r: r[1] if not math.isnan(r[1]) else -9)
        body = [[f"{lag} ms", num(c, 3, sign=True), _bar(c, scale)] for lag, c in rows]
        n = session.monitor.lead_samples(pair)
        noise = 2 / math.sqrt(n) if n else math.nan
        parts.append(
            label
            + "\n"
            + pre(table(body))
            + f"{ui('strongest')} <b>{best[0]} ms</b> · n={n} · "
            + ui("noise", x=num(noise, 3))
        )
    return "\n".join(parts) + note(ui, "lead")


# -- parameters and experiments -----------------------------------------------------------------


def params_view(session: Any, ui: UI, params: dict[str, dict[str, Any]]) -> str:
    head = _title("⚙️", session.name, ui("params"))
    if not params:
        return head + "\n" + ui("no_params")
    names = sorted({k for p in params.values() for k in p})
    ids = sorted(params)
    rows = [[n] + [_val(params[i].get(n)) for i in ids] for n in names]
    text = head + "\n" + pre(table(rows, ["", *ids]))
    bounds = session.spec.tunable
    if bounds:
        listed = "\n".join(f"{k}: {lo} … {hi}" for k, (lo, hi) in sorted(bounds.items()))
        text += f"<b>{ui('may_set')}</b>\n<blockquote expandable>{esc(listed)}</blockquote>"
    return text


def _val(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, Decimal):
        return qty(value)
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _unit(test: Any, ui: UI) -> str:
    return ui("ab_unit_markout") if test.outcome == "markout" else ui("per_block")


def _pval(p: Any) -> str:
    if not isinstance(p, float) or not math.isfinite(p):
        return "-"
    return "<0.001" if p < 0.001 else num(p, 3)


def _duration(seconds: float) -> str:
    if seconds < 5400:
        return f"{num(seconds / 60, 0)} min"
    return f"{num(seconds / 3600, 1)} h"


def ab_view(test: Any, ui: UI) -> str:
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
                num(arm["bps"], 2, sign=True),
            ]
        )
    head = _title("🧪", test.session, f"A/B {esc(test.param)}")
    text = (
        head
        + f"\n{ui('block')} {s['blocks_done']}/{s['blocks']} × {num(test.block_s / 60, 0)} min "
        f"· {ui('washout')} {num(test.washout_s, 0)} s\n"
    )
    text += pre(table(rows, ["", "value", "n", "USD", "sd", "bps"]))
    pairs, seq, power = s["pairs"], s["sequential"], s["power"]
    est = "median" if s["statistic"] == "median" else "mean"
    text += (
        f"A − B = <b>{num(seq['estimate'], 2, sign=True)}</b> {_unit(test, ui)} "
        f"({ui('ab_paired')}, {ui('ab_' + est)})\n"
        f"{pairs} {ui('ab_pairs')} · {ui('ab_p')} <b>{_pval(seq['p'])}</b> · "
        f"{ui('ab_cs', c=num((1 - s['alpha']) * 100, 0))} "
        f"[{num(seq['lower'], 2, sign=True)}, {num(seq['upper'], 2, sign=True)}]\n"
    )
    decision = s["decision"]
    if decision["winner"]:
        text += "✅ " + ui("ab_sig", who=decision["winner"]) + " · " + ui("ab_can_stop") + "\n"
    elif decision["reason"] == "futility":
        text += "🛑 " + ui("ab_futile", x=num(test.target, 2)) + "\n"
    else:
        text += "⏳ " + ui("ab_wait") + "\n"
    if s["pairs_dropped"]:
        text += f"⚠️ {ui('ab_dropped', n=s['pairs_dropped'])}\n"
    robust = s["robust"]
    if pairs:
        text += (
            f"{ui('ab_robust')}: {num(robust['median'], 2, sign=True)} · "
            f"{ui('ab_trimmed', p=num(robust['trim'] * 100, 0))} "
            f"{num(robust['trimmed'], 2, sign=True)}"
            f" · {ui('ab_sign_p')} {_pval(robust['sign_p'])}\n"
        )
    if s["cuped"] is not None:
        ratio = s["cuped"]["variance_ratio"]
        text += f"CUPED: {ui('ab_variance')} ×{num(ratio, 2)}\n"
    if power["mde"] == power["mde"]:  # not nan
        text += f"{ui('ab_mde')} {num(power['mde'], 2)} ({pairs} {ui('ab_pairs')})"
        if power["mde_planned"] == power["mde_planned"] and power["planned_pairs"] > pairs:
            text += f" · {num(power['mde_planned'], 2)} ({power['planned_pairs']} {ui('ab_pairs')})"
        text += "\n"
    if power["effect"] is not None:
        which = ui("ab_target") if power["effect_is_target"] else ui("ab_seen")
        seq_pairs = power["pairs_sequential"]
        if seq_pairs is None:
            text += f"{ui('ab_eta', e=num(power['effect'], 2), w=which)}: ∞\n"
        else:
            left = _duration(power["eta_s"]) if power["eta_s"] is not None else "-"
            text += (
                f"{ui('ab_eta', e=num(power['effect'], 2), w=which)}: ≈{seq_pairs} "
                f"{ui('ab_pairs')} ({ui('ab_left')} {left})\n"
            )
    recorded = s["recorded"]
    if recorded.get("study"):
        text += f"📒 {ui('ab_logged', study=recorded['study'], trial=recorded['trial'])}\n"
    elif recorded.get("study_error"):
        text += f"📒 {esc(recorded['study_error'])}\n"
    if test.auto_stop and not test.finished:
        text += f"⏹ {ui('ab_auto')}\n"
    return text + note(ui, "ab")


# -- market --------------------------------------------------------------------------------------


def market_view(snap: dict[str, Any], ui: UI) -> str:
    parts = [f"🪙 <b>{esc(snap['coin'])}</b> · {ui('market')}"]
    hl = snap.get("hyperliquid")
    if hl:
        rows = [
            [_size(bs), _px(bp), _px(ap), _size(az)]
            for (bp, bs), (ap, az) in zip(hl["bids"], hl["asks"], strict=False)
        ]
        parts.append(
            "<b>Hyperliquid</b>\n"
            + pre(table(rows, ["size", "bid", "ask", "size"]))
            + f"mid {_px(hl['mid'])} · funding {_rate(hl['funding'])}/"
            f"{num(hl['funding_interval_h'], 0)}h · OI {num(hl['open_interest'], 0)}"
        )
    else:
        parts.append(
            f"<b>Hyperliquid</b>: {ui('unavailable')} ({esc(snap.get('hyperliquid_error', '-'))})"
        )
    bn = snap.get("binance")
    if bn:
        nxt = ui.clock(bn["next_funding_ns"], seconds=False)
        parts.append(
            f"<b>Binance USD-M</b>\n{_px(bn['bid'])} / {_px(bn['ask'])} "
            f"({_size(bn['bid_size'])} / {_size(bn['ask_size'])}) · mark {_px(bn['mark'])}\n"
            f"funding {_rate(bn['funding'])}/8h · {ui('next')} {nxt}"
        )
    else:
        parts.append(
            f"<b>Binance USD-M</b>: {ui('unavailable')} ({esc(snap.get('binance_error', '-'))})"
        )
    if "basis_bps" in snap:
        parts.append(f"↔️ {ui('basis')}: <b>{num(snap['basis_bps'], 2, sign=True)} bps</b>")
    return "\n\n".join(parts)


def _rate(rate: Any) -> str:
    if rate is None:
        return "-"
    return num(float(rate) * 10_000, 3, sign=True) + " bps"


# -- buttons ------------------------------------------------------------------------------------

#: screen code in a button's callback data -> (icon, Vietnamese label, English label)
VIEWS: dict[str, tuple[str, str, str]] = {
    "st": ("🔄", "Làm mới", "Refresh"),
    "pnl": ("💰", "Lãi/lỗ", "P&L"),
    "pos": ("📦", "Vị thế", "Positions"),
    "lat": ("⏱", "Độ trễ", "Latency"),
    "mk": ("🎯", "Markout", "Markouts"),
    "ch": ("📈", "Biểu đồ", "Chart"),
    "ord": ("📋", "Lệnh", "Orders"),
    "fil": ("🔁", "Khớp", "Fills"),
    "par": ("⚙️", "Tham số", "Params"),
    "lead": ("🧭", "Dẫn dắt", "Lead"),
}
_ACTIONS: dict[str, tuple[str, str, str]] = {
    "pause": ("⏸", "Tạm dừng", "Pause"),
    "resume": ("▶️", "Chạy tiếp", "Resume"),
    "stop": ("⏹", "Dừng", "Stop"),
    "run": ("▶️", "Chạy", "Start"),
}


def _button(ui: UI, entry: tuple[str, str, str], data: str) -> tuple[str, str]:
    icon, vi, en = entry
    return (f"{icon} {vi if ui.lang == 'vi' else en}", data)


def session_buttons(session: Any, ui: UI, *, can_trade: bool, boot: str) -> Buttons:
    """The navigation under a session screen: ``v:<screen>:<session>`` edits the message in
    place, ``a:<action>:<session>:<boot>`` runs the matching command (with its role check and
    its confirmation); ``boot`` names the bot process that drew the screen, so a press queued
    while the bot was down is recognised as stale."""
    name = session.name

    def view(code: str) -> tuple[str, str]:
        return _button(ui, VIEWS[code], f"v:{code}:{name}")

    def act(code: str) -> tuple[str, str]:
        return _button(ui, _ACTIONS[code], f"a:{code}:{name}:{boot}")

    if not session.running:
        row = [view("st")]
        if can_trade:
            row.insert(0, act("run"))
        return [row]
    rows: Buttons = [
        [view("st"), view("pnl"), view("pos")],
        [view("lat"), view("mk"), view("ch")],
        [view("ord"), view("fil"), view("par")],
    ]
    if can_trade:
        rows.append([act("resume" if session.paused else "pause"), act("stop")])
    return rows


def home_buttons(manager: Any, ui: UI) -> Buttons:
    rows: Buttons = []
    row: list[tuple[str, str]] = []
    for session in manager.sessions.values():
        icon = _STATE_ICON.get(_state(session), "⚪")
        row.append((f"{icon} {session.name}", f"v:st:{session.name}"))
        if len(row) == 3:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    return rows


def flatten(rows: Sequence[Sequence[tuple[str, str]]]) -> list[str]:
    """Callback data of every button (tests and audits)."""
    return [data for row in rows for _, data in row]
