"""Message formatting for chat transports: HTML escaping, fixed-width tables, numbers,
splitting at the 4096-character limit, and the bot's sentences in Vietnamese and English.

Telegram's HTML mode needs only ``&``, ``<`` and ``>`` escaped outside tags (Bot API,
"Formatting options"); tables go inside ``<pre>`` so columns line up on a phone.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from decimal import Decimal
from typing import Any

__all__ = ["LANGS", "Raw", "esc", "num", "pre", "split", "t", "table"]

LANGS = ("vi", "en")


def esc(value: object) -> str:
    """HTML-escape any value's text."""
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def num(value: Any, digits: int = 2, *, sign: bool = False) -> str:
    """A number for people: fixed ``digits``, thin grouping, a real minus sign; ``-`` for none."""
    if value is None:
        return "-"
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(x):
        return "-"
    if math.isinf(x):
        return "∞" if x > 0 else "−∞"
    text = f"{abs(x):,.{digits}f}".replace(",", " ")
    if x < 0 and float(text.replace(" ", "")) != 0:
        return "−" + text
    return ("+" + text) if sign and x > 0 else text


def qty(value: Decimal | float | int | None) -> str:
    """A quantity without trailing zeros, with a real minus sign."""
    if value is None:
        return "-"
    d = value if isinstance(value, Decimal) else Decimal(str(value))
    text = format(d.normalize(), "f")
    return "−" + text[1:] if text.startswith("-") else text


def table(
    rows: Sequence[Sequence[Any]],
    header: Sequence[str] | None = None,
    *,
    escaped: bool = False,
) -> str:
    """Rows as an aligned fixed-width block, ready for ``<pre>``.  A column whose cells are
    all numbers or empty (``-``; ``+1.2 (3.4)`` and ``+1.2*`` count by their number) is
    right-aligned with its header; every other column is left-aligned, and the first column
    always is.  The block is HTML-escaped unless ``escaped`` says the cells already are."""
    body = [[str(c) for c in r] for r in rows]
    cells = ([[str(c) for c in header]] if header else []) + body
    if not cells:
        return ""
    width = max(len(r) for r in cells)
    for r in cells:
        r.extend([""] * (width - len(r)))
    widths = [max(len(r[i]) for r in cells) for i in range(width)]

    def numeric(text: str) -> bool | None:
        """True for a number, None for an empty cell, False for text."""
        head = text.split(" (", 1)[0].rstrip("*")
        if head in ("", "-"):
            return None
        stripped = head.replace(" ", "").replace("−", "-").replace("+", "").rstrip("%")
        try:
            float(stripped)
        except ValueError:
            return False
        return True

    start = 1 if header else 0
    right = [False] * width
    for i in range(1, width):
        kinds = {numeric(r[i]) for r in cells[start:]}
        right[i] = False not in kinds
    lines = []
    for index, r in enumerate(cells):
        lines.append(
            "  ".join(
                c.rjust(w) if right[i] else c.ljust(w)
                for i, (c, w) in enumerate(zip(r, widths, strict=True))
            ).rstrip()
        )
        if index == 0 and header:
            lines.append("  ".join("─" * w for w in widths))
    block = "\n".join(lines)
    return block if escaped else esc(block)


def pre(block: str) -> str:
    return f"<pre>{block}</pre>" if block else ""


# block tags that span lines; Telegram does not nest them, so at most one is open at a time
_BLOCK = re.compile(r"<(/?)(pre|blockquote)(?: expandable)?>")


def split(text: str, limit: int = 4000) -> list[str]:
    """Pieces of at most ``limit`` characters, cut at line ends (a longer line is cut hard,
    never inside an ``&...;`` entity), with an open ``<pre>`` or ``<blockquote>`` closed at
    the end of a piece and reopened in the next, so every piece parses on its own."""
    if len(text) <= limit:
        return [text]
    room = limit - 48  # space kept for a closing and an opening tag
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    opened: str | None = None  # the opening tag of the block open after the last line
    for line in text.split("\n"):
        for piece in _hard_cut(line, room):
            if current and size + len(piece) + 1 > room:
                closing = "</" + opened[1:].split()[0].rstrip(">") + ">" if opened else ""
                chunks.append("\n".join(current) + closing)
                current, size = [], 0
                if opened:
                    piece = opened + piece
            current.append(piece)
            size += len(piece) + 1
            opened = _open_block(opened, piece)
    if current:
        chunks.append("\n".join(current))
    return chunks


def _hard_cut(line: str, room: int) -> list[str]:
    pieces = []
    while len(line) > room:
        cut = room
        amp = line.rfind("&", max(0, cut - 8), cut)
        if amp >= 0 and ";" not in line[amp:cut]:
            cut = amp  # do not split an entity such as &amp;
        tag = line.rfind("<", 0, cut)
        if tag > 0 and ">" not in line[tag:cut]:
            cut = tag  # nor a tag such as </pre>
        pieces.append(line[:cut])
        line = line[cut:]
    pieces.append(line)
    return pieces


def _open_block(opened: str | None, line: str) -> str | None:
    """The opening tag of the block still open after ``line`` (``None`` when none is)."""
    for match in _BLOCK.finditer(line):
        opened = None if match.group(1) else match.group(0)
    return opened


def bullets(items: Iterable[str]) -> str:
    return "\n".join(f"• {item}" for item in items)


# -- sentences ---------------------------------------------------------------------------------

_TEXT: dict[str, dict[str, str]] = {
    # -- greeting, help, identity
    "welcome": {
        "vi": "👋 <b>VietQuant</b> sẵn sàng · vai trò <b>{role}</b>",
        "en": "👋 <b>VietQuant</b> is ready · role <b>{role}</b>",
    },
    "simulated": {
        "vi": "<i>Kết quả paper là mô phỏng khớp lệnh, không phải giao dịch thật.</i>",
        "en": "<i>Paper results are simulated fills, not live execution.</i>",
    },
    "help_title": {"vi": "🤖 <b>Lệnh của VietQuant</b>", "en": "🤖 <b>VietQuant commands</b>"},
    "help_general": {"vi": "Chung", "en": "General"},
    "help_watch": {"vi": "Theo dõi", "en": "Watch"},
    "help_control": {"vi": "Điều khiển", "en": "Control"},
    "help_research": {"vi": "Nghiên cứu", "en": "Research"},
    "help_hint": {
        "vi": "[ngoặc vuông] là tuỳ chọn. Bỏ tên phiên khi chỉ có một phiên đang chạy. "
        "Các nút dưới mỗi màn hình làm điều tương tự lệnh gõ tay.",
        "en": "[brackets] are optional. Leave out the session when only one is running. "
        "The buttons under each screen do what the typed commands do.",
    },
    "setup": {
        "vi": "🔧 <b>Chế độ cài đặt</b>\nuser id: <code>{user}</code> · "
        "chat id: <code>{chat}</code>"
        '\nThêm user id vào <code>"users"</code> trong cấu hình bot rồi khởi động lại.',
        "en": "🔧 <b>Setup mode</b>\nuser id: <code>{user}</code> · "
        "chat id: <code>{chat}</code>"
        '\nAdd the user id to <code>"users"</code> in the bot config and restart.',
    },
    "whoami": {
        "vi": "🪪 user id <code>{user}</code> · chat id <code>{chat}</code> · "
        "vai trò <b>{role}</b>",
        "en": "🪪 user id <code>{user}</code> · chat id <code>{chat}</code> · role <b>{role}</b>",
    },
    "ping": {
        "vi": "🏓 <b>pong</b> · chạy được {up} · vòng lặp trễ {lag} ms\n"
        "Lệnh {commands} · bị chặn {denied} · người lạ {strangers} · lỗi {errors}\n"
        "Đã gửi {sent} · lỗi gửi {failed} · gửi lại {retried} · đang chờ {queued}",
        "en": "🏓 <b>pong</b> · up {up} · loop lag {lag} ms\n"
        "Commands {commands} · denied {denied} · strangers {strangers} · errors {errors}\n"
        "Sent {sent} · failed {failed} · retried {retried} · queued {queued}",
    },
    # -- refusals and errors
    "denied": {
        "vi": "🔒 /{command} cần vai trò <b>{need}</b>; bạn là {role}.",
        "en": "🔒 /{command} needs the <b>{need}</b> role; you are {role}.",
    },
    "rearm_denied": {
        "vi": "🔒 /{command} gỡ kill switch: cần quyền re-arm (<code>rearm_users</code>, mặc "
        "định là admin; trader chỉ với phiên paper). Bạn là {role}.",
        "en": "🔒 /{command} re-arms the kill switch: that needs the re-arm permission "
        "(<code>rearm_users</code>, by default the admins; a trader only for a paper session). "
        "You are {role}.",
    },
    "audit_failed": {
        "vi": "🚨 Không ghi được audit.jsonl ({error}). Kiểm tra đĩa và quyền ghi của state_dir.",
        "en": "🚨 audit.jsonl could not be written ({error}). Check the disk and the state_dir "
        "permissions.",
    },
    "unknown": {
        "vi": "🤷 Không có lệnh /{command}. Gõ /help.",
        "en": "🤷 There is no /{command}. Send /help.",
    },
    "usage": {"vi": "✍️ Cách dùng: <code>{usage}</code>", "en": "✍️ Usage: <code>{usage}</code>"},
    "stale": {
        "vi": "⌛ Bỏ qua /{command}: Telegram ghi lệnh này sớm hơn đồng hồ của máy {age} giây. "
        "Hoặc bot đã tắt, hoặc đồng hồ máy chạy nhanh (so với máy chủ NTP). Gửi lại nếu vẫn cần.",
        "en": "⌛ Ignored /{command}: Telegram dated it {age} s before this machine's clock. "
        "Either the bot was down, or this machine's clock is fast (compare it with an NTP "
        "server). Send it again if you still want it.",
    },
    "stale_button": {
        "vi": "⌛ Bỏ qua /{command}: nút này có từ trước khi bot khởi động lại. Bấm Làm mới "
        "hoặc gửi lại /{command}.",
        "en": "⌛ Ignored /{command}: this button is from before the bot restarted. Press "
        "Refresh or send /{command} again.",
    },
    "slow_down": {
        "vi": "🐢 Quá nhiều lệnh. Thử lại sau {wait} giây.",
        "en": "🐢 Too many commands. Try again in {wait} s.",
    },
    "error": {"vi": "❗ /{command} lỗi: {error}", "en": "❗ /{command} failed: {error}"},
    # -- confirmations
    "confirm": {
        "vi": "⚠️ <b>Xác nhận</b>\n{what}\n<i>Hết hạn sau {ttl} giây.</i>",
        "en": "⚠️ <b>Confirm</b>\n{what}\n<i>Expires in {ttl} s.</i>",
    },
    "confirm_yes": {"vi": "✅ Xác nhận", "en": "✅ Confirm"},
    "confirm_no": {"vi": "✖️ Huỷ", "en": "✖️ Cancel"},
    "confirm_expired": {
        "vi": "⌛ Yêu cầu xác nhận đã hết hạn.",
        "en": "⌛ This confirmation expired.",
    },
    "confirm_other": {
        "vi": "Chỉ người gửi lệnh mới xác nhận được.",
        "en": "Only the sender of the command can confirm it.",
    },
    "cancelled": {"vi": "✖️ Đã huỷ: {what}", "en": "✖️ Cancelled: {what}"},
    "what_run": {
        "vi": "Chạy phiên <b>{name}</b> ({mode}){minutes}?",
        "en": "Start session <b>{name}</b> ({mode}){minutes}?",
    },
    "what_resume": {
        "vi": "Cho <b>{name}</b> báo giá trở lại?",
        "en": "Let <b>{name}</b> quote again?",
    },
    "what_flatten": {
        "vi": "Tạm dừng <b>{name}</b> và đóng mọi vị thế bằng lệnh market reduce-only?",
        "en": "Pause <b>{name}</b> and close every position with reduce-only market orders?",
    },
    "what_set": {
        "vi": "<b>{name}</b>: đặt {param} = <b>{value}</b> (hiện tại {old})?",
        "en": "<b>{name}</b>: set {param} = <b>{value}</b> (now {old})?",
    },
    "what_ab": {
        "vi": "Thử A/B trên <b>{name}</b>: {param} = {a} và {b}, {blocks} khối × {minutes} phút "
        "(khoảng {span})?",
        "en": "A/B test on <b>{name}</b>: {param} = {a} against {b}, {blocks} blocks × "
        "{minutes} min (about {span})?",
    },
    "what_ab_plan": {
        "vi": "{plan}\n<i>{design}</i>",
        "en": "{plan}\n<i>{design}</i>",
    },
    "ab_plan": {
        "vi": "Kế hoạch {pairs} cặp. Để thấy hiệu {effect} với độ lệch chuẩn {sd} của test "
        "trước cần ≈ {need} cặp (≈ {span} giờ) nếu cố định cỡ mẫu; dừng sớm khi dãy tin cậy "
        "loại trừ 0.",
        "en": "Plan: {pairs} pairs. To see a difference of {effect} with the previous test's "
        "sd {sd} needs ≈ {need} pairs (≈ {span} h) at a fixed horizon; the test may stop early "
        "when the sequence excludes 0.",
    },
    "ab_plan_unknown": {
        "vi": "Kế hoạch {pairs} cặp. Độ lệch chuẩn chưa biết: MDE và số cặp cần thiết hiện ra "
        "khi đã đo được vài cặp.",
        "en": "Plan: {pairs} pairs. The spread is not known yet: the MDE and the pairs needed "
        "appear once a few pairs are measured.",
    },
    # -- sessions
    "no_session": {
        "vi": "🤷 Không có phiên {name}. Các phiên: {names}.",
        "en": "🤷 No session {name}. Sessions: {names}.",
    },
    "not_running": {"vi": "⚪ Phiên {name} không chạy.", "en": "⚪ Session {name} is not running."},
    "already_running": {
        "vi": "🟢 Phiên {name} đang chạy rồi.",
        "en": "🟢 Session {name} is already running.",
    },
    "started": {
        "vi": "🚀 Đã khởi động <b>{name}</b> ({mode}){until}.\n<i>Ghi dữ liệu vào</i> "
        "<code>{record}</code>",
        "en": "🚀 Started <b>{name}</b> ({mode}){until}.\n<i>Recording to</i> "
        "<code>{record}</code>",
    },
    "start_failed": {
        "vi": "❗ Không khởi động được {name}: {error}",
        "en": "❗ {name} did not start: {error}",
    },
    "ended": {
        "vi": "🏁 Phiên <b>{name}</b> kết thúc ({state})\nLãi/lỗ ròng <b>{pnl} USD</b> · "
        "{fills} lệnh khớp · phí {fees}",
        "en": "🏁 Session <b>{name}</b> ended ({state})\nNet P&amp;L <b>{pnl} USD</b> · "
        "{fills} fills · fees {fees}",
    },
    "live_refused": {
        "vi": "🔒 Phiên {name} là chế độ {mode}: cần khởi động bot với --allow-live, "
        '"allow_live": true trong cấu hình bot và VIETQUANT_ALLOW_MAINNET=1.',
        "en": "🔒 {name} runs in {mode} mode: start the bot with --allow-live, set "
        '"allow_live": true in the bot config and VIETQUANT_ALLOW_MAINNET=1.',
    },
    "paused": {
        "vi": "⏸ Đã tạm dừng <b>{name}</b>: huỷ mọi lệnh chờ, chặn lệnh mới. Vị thế giữ nguyên.",
        "en": "⏸ Paused <b>{name}</b>: open orders cancelled, new orders blocked. Positions "
        "are kept.",
    },
    "resumed": {
        "vi": "▶️ <b>{name}</b> báo giá trở lại.",
        "en": "▶️ <b>{name}</b> is quoting again.",
    },
    "not_paused": {"vi": "{name} không bị tạm dừng.", "en": "{name} is not paused."},
    "flattened": {
        "vi": "🧹 Đã tạm dừng <b>{name}</b>; sau khi huỷ lệnh sẽ đóng {n} vị thế bằng lệnh market "
        "reduce-only.",
        "en": "🧹 Paused <b>{name}</b>; once the cancels are done, {n} position(s) are closed "
        "with reduce-only market orders.",
    },
    "flatten_refused": {
        "vi": "⏸ Đã tạm dừng <b>{name}</b> nhưng KHÔNG đóng vị thế: {error}",
        "en": "⏸ Paused <b>{name}</b> but did NOT close the positions: {error}",
    },
    "stopping": {
        "vi": "⏹ Đang dừng <b>{name}</b>: huỷ lệnh, đóng feed, lưu bản ghi.",
        "en": "⏹ Stopping <b>{name}</b>: cancelling orders, closing feeds, saving the recording.",
    },
    "killall": {
        "vi": "⛔ Đã tạm dừng {n} phiên: {names}.",
        "en": "⛔ Paused {n} sessions: {names}.",
    },
    "set_ok": {
        "vi": "⚙️ {name}: {param} = <b>{value}</b> (trước đó {old})",
        "en": "⚙️ {name}: {param} = <b>{value}</b> (was {old})",
    },
    "set_bounds": {
        "vi": "📏 {param} phải nằm trong [{lo}, {hi}] theo cấu hình bot.",
        "en": "📏 {param} must be within [{lo}, {hi}] per the bot config.",
    },
    "set_not_tunable": {
        "vi": "🔒 {param} không được phép chỉnh qua chat. Được phép: {allowed}.",
        "en": "🔒 {param} cannot be changed from chat. Allowed: {allowed}.",
    },
    "no_strategy": {
        "vi": "Phiên {name} không có chiến lược chỉnh được.",
        "en": "{name} has no tunable strategy.",
    },
    "chart_wait": {
        "vi": "📈 {name}: cần thêm vài mẫu (mỗi 10 giây) để vẽ biểu đồ.",
        "en": "📈 {name}: the chart needs a few more samples (one every 10 s).",
    },
    "chart_caption": {
        "vi": "📈 <b>{name}</b> · lãi/lỗ ròng {net} USD · sụt giảm max {dd}",
        "en": "📈 <b>{name}</b> · net P&amp;L {net} USD · max drawdown {dd}",
    },
    "chart_title": {"vi": "{name} · lãi/lỗ ròng (USD)", "en": "{name} · net P&L (USD)"},
    # -- A/B tests
    "ab_started": {
        "vi": "🧪 A/B trên <b>{name}</b>: {param} = {a} (A) và {b} (B), {blocks} khối × "
        "{minutes} phút, thứ tự ngẫu nhiên theo cặp (seed {seed}).",
        "en": "🧪 A/B on <b>{name}</b>: {param} = {a} (A) against {b} (B), {blocks} blocks × "
        "{minutes} min, paired random order (seed {seed}).",
    },
    "ab_none": {"vi": "Không có thử nghiệm A/B trên {name}.", "en": "No A/B test on {name}."},
    "ab_busy": {
        "vi": "🧪 {name} đang có một thử nghiệm A/B.",
        "en": "🧪 {name} already has an A/B test.",
    },
    "ab_finished": {
        "vi": "🧪 A/B trên <b>{name}</b> đã xong.",
        "en": "🧪 A/B on <b>{name}</b> finished.",
    },
    "ab_stopped": {
        "vi": "🧪 Đã dừng A/B trên {name}; {param} trở về {value}.",
        "en": "🧪 Stopped the A/B test on {name}; {param} is back to {value}.",
    },
    # -- research jobs
    "no_jobs": {"vi": "🔬 Chưa có job nào.", "en": "🔬 No jobs."},
    "jobs_title": {"vi": "🔬 <b>Job nghiên cứu</b>", "en": "🔬 <b>Research jobs</b>"},
    "job_started": {
        "vi": "🔬 Job #{job} đang chạy: {what}. Kết quả sẽ được gửi khi xong.",
        "en": "🔬 Job #{job} running: {what}. The result follows when it is done.",
    },
    "jobs_full": {
        "vi": "🚦 Hàng đợi research đã đầy ({n} job, tối đa {per_user} job/người). "
        "Đợi job cũ xong hoặc dùng /cancel.",
        "en": "🚦 The research queue is full ({n} jobs, at most {per_user} per person). "
        "Wait for a job to finish or use /cancel.",
    },
    "job_busy": {
        "vi": "⏳ Đang có {n} job chạy; job mới phải đợi.",
        "en": "⏳ {n} jobs are running; the new one waits.",
    },
    "job_done": {
        "vi": "✅ Job #{job} ({what}) xong sau {seconds} giây.",
        "en": "✅ Job #{job} ({what}) finished in {seconds} s.",
    },
    "job_failed": {
        "vi": "❗ Job #{job} ({what}) lỗi: {error}",
        "en": "❗ Job #{job} ({what}) failed: {error}",
    },
    "job_cancelled": {"vi": "✖️ Đã huỷ job #{job}.", "en": "✖️ Cancelled job #{job}."},
    "no_job": {"vi": "Không có job #{job}.", "en": "No job #{job}."},
    "no_recording": {
        "vi": "📼 Phiên {name} chưa có bản ghi nào.",
        "en": "📼 {name} has no recording yet.",
    },
    # -- dashboards, alerts, broadcasts
    "dash_on": {
        "vi": "📟 Bảng điều khiển {name} tự cập nhật mỗi {seconds} giây ở tin nhắn trên.",
        "en": "📟 The {name} dashboard above updates every {seconds} s.",
    },
    "dash_off": {"vi": "📟 Đã tắt bảng điều khiển.", "en": "📟 Dashboard off."},
    "alerts_on": {"vi": "🔔 Cảnh báo: bật.", "en": "🔔 Alerts: on."},
    "alerts_off": {
        "vi": "🔕 Cảnh báo: tắt (trừ kill switch và lỗi).",
        "en": "🔕 Alerts: off (except the kill switch and errors).",
    },
    "fills_digest": {
        "vi": "🔁 <b>{name}</b> · {n} lệnh khớp mới{more}",
        "en": "🔁 <b>{name}</b> · {n} new fills{more}",
    },
    "report": {"vi": "🕐 <b>Báo cáo định kỳ</b>", "en": "🕐 <b>Periodic report</b>"},
    "shutdown": {
        "vi": "🛑 Bot đã tắt: đã dừng {n} phiên (lệnh đã huỷ, bản ghi đã đóng).",
        "en": "🛑 The bot is shut down: {n} sessions stopped (orders cancelled, recordings "
        "closed).",
    },
    "restarted": {
        "vi": "🔄 Đã chạy lại sau khi bot khởi động lại: {names}.",
        "en": "🔄 Started again after the bot restarted: {names}.",
    },
    "restarted_paper": {
        "vi": "ℹ️ Tài khoản paper bắt đầu lại từ đầu: vị thế và lãi lỗ cũ không được giữ "
        "(xem runs.jsonl).",
        "en": "ℹ️ Paper accounts start from scratch: earlier positions and P&amp;L are not "
        "kept (see runs.jsonl).",
    },
    "restarted_params": {
        "vi": "🎛 {name}: đặt lại {params}.",
        "en": "🎛 {name}: set again {params}.",
    },
    "restarted_reset": {
        "vi": "⚠️ {name}: giá trị /set không áp dụng lại được (vượt giới hạn hiện tại), dùng "
        "giá trị cấu hình: {params}.",
        "en": "⚠️ {name}: /set values that can no longer be applied (outside today's bounds), "
        "so the config values run: {params}.",
    },
    "restarted_ab": {
        "vi": "🧪 {name}: thử nghiệm A/B {param} bị cắt ngang ở khối {block}/{blocks} và không "
        "được chạy lại.",
        "en": "🧪 {name}: the A/B test of {param} was cut short at block {block}/{blocks} and is "
        "not resumed.",
    },
    "online": {
        "vi": "🤖 <b>Bot đã bật</b> · {sessions} phiên cấu hình · live: {live}",
        "en": "🤖 <b>The bot is up</b> · {sessions} configured sessions · live: {live}",
    },
    "online_failed": {
        "vi": "❗ Chưa khởi động được: {names} (bot sẽ thử lại).",
        "en": "❗ Not started yet: {names} (the bot keeps trying).",
    },
    "online_held": {
        "vi": "⏸ Đang giữ nguyên (đã tạm dừng hoặc dừng từ chat): {names}. Dùng /run để chạy.",
        "en": "⏸ Held (paused or stopped from the chat): {names}. /run starts them.",
    },
    "start_retry_ok": {
        "vi": "✅ {name} đã khởi động được sau {tries} lần thử.",
        "en": "✅ {name} started after {tries} tries.",
    },
    "start_gave_up": {
        "vi": "⛔ {name} không tự khởi động lại được: {error}. Kiểm tra rồi dùng /run.",
        "en": "⛔ {name} will not start on its own: {error}. Check it, then /run.",
    },
    "alerts_delayed": {
        "vi": "ℹ️ {count} cảnh báo khẩn đến trễ (Telegram không liên lạc được, trễ nhất "
        "{minutes} phút).",
        "en": "ℹ️ {count} urgent alert(s) reached you late (Telegram was unreachable, the "
        "longest by {minutes} min).",
    },
    "stall_alert": {
        "vi": "⛔ <b>Vòng lặp sự kiện của bot bị treo {seconds} giây</b> (tại <code>{where}</code>)"
        ". Phiên không được giám sát và không đặt/huỷ lệnh trong lúc này.",
        "en": "⛔ <b>The bot's event loop has been stuck for {seconds} s</b> (at "
        "<code>{where}</code>). Sessions are not watched and place or cancel nothing meanwhile.",
    },
    "stall_recovered": {
        "vi": "✅ Vòng lặp sự kiện chạy lại sau {seconds} giây.",
        "en": "✅ The event loop is running again after {seconds} s.",
    },
    "yes": {"vi": "có", "en": "yes"},
    "no": {"vi": "không", "en": "no"},
    "alert_kill": {"vi": "KILL SWITCH: {reason}", "en": "KILL SWITCH: {reason}"},
    "alert_exit_waiting": {
        "vi": "lệnh đóng vị thế {symbol} đang chờ ({executor}): {reason}",
        "en": "close of {symbol} waits ({executor}): {reason}",
    },
    "alert_exit_gone": {
        "vi": "lệnh đóng vị thế {symbol} đã được gửi ({executor}): {reason}",
        "en": "close of {symbol} sent ({executor}): {reason}",
    },
    "alert_exit_blocked": {
        "vi": "KHÔNG gửi được lệnh đóng vị thế {symbol} ({executor}): {reason}",
        "en": "close of {symbol} CANNOT be sent ({executor}): {reason}",
    },
    "alert_drawdown": {
        "vi": "sụt giảm {value} USD từ đỉnh",
        "en": "drawdown {value} USD from the peak",
    },
    "alert_drawdown_pct": {
        "vi": "sụt giảm {value}% từ đỉnh",
        "en": "drawdown {value}% from the peak",
    },
    "alert_delay": {
        "vi": "độ trễ feed {venue} p90 {value} ms",
        "en": "{venue} feed delay p90 {value} ms",
    },
    "alert_rejects": {
        "vi": "{value} lệnh bị từ chối trong một phút ({top})",
        "en": "{value} rejections in a minute ({top})",
    },
    "alert_position": {
        "vi": "vị thế {instrument} {quantity} đã dùng {value}% hạn mức",
        "en": "{instrument} position {quantity} is {value}% of its limit",
    },
    "alert_silence": {
        "vi": "không có dữ liệu {instrument} trong {value}",
        "en": "no {instrument} data for {value}",
    },
    "alert_silence_venue": {
        "vi": "⚠️ <b>{venue}</b> không gửi dữ liệu nào trong {value}",
        "en": "⚠️ <b>{venue}</b> has sent no data for {value}",
    },
    "alert_silence_back": {
        "vi": "✅ dữ liệu {name} đã có lại sau {value}",
        "en": "✅ {name} data is back after {value}",
    },
    "alert_idle": {
        "vi": "không đặt lệnh và không khớp lệnh nào trong {value} phút dù feed vẫn chạy "
        "(chiến lược bị chặn?)",
        "en": "no order and no fill for {value} min although the feeds are alive (strategy gated?)",
    },
    "alert_clock": {
        "vi": "⏰ <b>Đồng hồ máy chậm hơn {venue} ít nhất {value} ms</b>: độ trễ nhận tin "
        "phân vị 5% là −{value} ms, điều không thể xảy ra về mặt vật lý. Số đo độ trễ, tuổi dữ "
        "liệu và markout sẽ sai. Đồng bộ lại: macOS <code>sudo sntp -sS time.apple.com</code>; "
        "Linux <code>chronyc makestep</code> hoặc <code>timedatectl set-ntp true</code>; "
        "Docker dùng đồng hồ của máy chủ.",
        "en": "⏰ <b>This machine's clock is behind {venue} by at least {value} ms</b>: the 5th "
        "percentile of the receive delay is −{value} ms, which is physically impossible. "
        "Feed delay, data age and markouts are off by that much. Sync it: macOS "
        "<code>sudo sntp -sS time.apple.com</code>; Linux <code>chronyc makestep</code> or "
        "<code>timedatectl set-ntp true</code>; Docker uses the host's clock.",
    },
    "alert_loop": {
        "vi": "⚠️ vòng lặp sự kiện trễ {value} ms (quá nhiều việc mỗi sự kiện?)",
        "en": "⚠️ event loop {value} ms late (too much work per event?)",
    },
    "alert_disk": {
        "vi": "⛔ <b>Ổ đĩa sắp đầy</b>: còn {free} GB trống ở {path} (ngưỡng {limit} GB). Bản "
        "ghi sẽ lỗi và kill switch sẽ bật.",
        "en": "⛔ <b>The disk is nearly full</b>: {free} GB free at {path} (limit {limit} GB). "
        "Recordings will fail and trip the kill switches.",
    },
    "alert_disk_back": {
        "vi": "✅ Ổ đĩa đã có {free} GB trống.",
        "en": "✅ The disk has {free} GB free again.",
    },
}


class Raw(str):
    """Text that is already Telegram HTML: :func:`t` inserts it without escaping."""


def t(lang: str, key: str, **fields: Any) -> str:
    """The sentence ``key`` in ``lang`` with ``fields`` filled in (values escaped, except
    :class:`Raw` ones)."""
    entry = _TEXT[key]
    template = entry.get(lang) or entry["en"]
    return template.format(**{k: v if isinstance(v, Raw) else esc(v) for k, v in fields.items()})
