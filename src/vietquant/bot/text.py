"""Message formatting for chat transports: HTML escaping, fixed-width tables, numbers,
splitting at the 4096-character limit, and the bot's sentences in Vietnamese and English.

Telegram's HTML mode needs only ``&``, ``<`` and ``>`` escaped outside tags (Bot API,
"Formatting options"); tables go inside ``<pre>`` so columns line up on a phone.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from decimal import Decimal
from typing import Any

__all__ = ["LANGS", "esc", "num", "pre", "split", "t", "table"]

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


def table(rows: Sequence[Sequence[Any]], header: Sequence[str] | None = None) -> str:
    """Rows as an aligned fixed-width block, already escaped.  A column whose cells are all
    numbers or empty (``-``; ``+1.2 (3.4)`` counts by its first number) is right-aligned with
    its header; every other column is left-aligned, and the first column always is."""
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
        head = text.split(" (", 1)[0]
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
    return esc("\n".join(lines))


def pre(block: str) -> str:
    return f"<pre>{block}</pre>" if block else ""


def split(text: str, limit: int = 4000) -> list[str]:
    """Pieces of at most ``limit`` characters, cut at line ends (a longer line is cut hard),
    with every ``<pre>`` block closed at the end of a piece and reopened in the next."""
    if len(text) <= limit:
        return [text]
    room = limit - 16  # space kept for a closing and an opening tag
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    in_pre = False
    for line in text.split("\n"):
        pieces = [line[i : i + room] for i in range(0, len(line), room)] or [""]
        for piece in pieces:
            if current and size + len(piece) + 1 > room:
                chunks.append("\n".join(current) + ("</pre>" if in_pre else ""))
                current, size = [], 0
                if in_pre:
                    piece = "<pre>" + piece
            current.append(piece)
            size += len(piece) + 1
            in_pre = _pre_state(in_pre, piece)
    if current:
        chunks.append("\n".join(current))
    return chunks


def _pre_state(open_now: bool, line: str) -> bool:
    """Whether a ``<pre>`` block is open after ``line``."""
    i = 0
    while True:
        tag = "</pre>" if open_now else "<pre>"
        j = line.find(tag, i)
        if j < 0:
            return open_now
        open_now = not open_now
        i = j + len(tag)


def bullets(items: Iterable[str]) -> str:
    return "\n".join(f"• {item}" for item in items)


# -- sentences ---------------------------------------------------------------------------------

_TEXT: dict[str, dict[str, str]] = {
    "welcome": {
        "vi": "<b>VietQuant</b> đã sẵn sàng. Vai trò của bạn: <b>{role}</b>. Gõ /help để xem lệnh.",
        "en": "<b>VietQuant</b> is ready. Your role: <b>{role}</b>. Send /help for the commands.",
    },
    "setup": {
        "vi": "Chế độ cài đặt. user id: <code>{user}</code>, chat id: <code>{chat}</code>. "
        'Thêm vào <code>"users"</code> trong cấu hình bot rồi khởi động lại.',
        "en": "Setup mode. user id: <code>{user}</code>, chat id: <code>{chat}</code>. "
        'Add it to <code>"users"</code> in the bot config and restart.',
    },
    "denied": {
        "vi": "Lệnh /{command} cần vai trò {need}; bạn là {role}.",
        "en": "/{command} needs the {need} role; you are {role}.",
    },
    "unknown": {
        "vi": "Không có lệnh /{command}. Gõ /help.",
        "en": "There is no /{command}. Send /help.",
    },
    "usage": {"vi": "Cách dùng: {usage}", "en": "Usage: {usage}"},
    "stale": {
        "vi": "Bỏ qua /{command}: lệnh được gửi {age} giây trước (bot đang tắt?). "
        "Gửi lại nếu vẫn cần.",
        "en": "Ignored /{command}: it was sent {age} s ago (was the bot down?). Send it again "
        "if you still want it.",
    },
    "slow_down": {
        "vi": "Quá nhiều lệnh. Thử lại sau {wait} giây.",
        "en": "Too many commands. Try again in {wait} s.",
    },
    "error": {
        "vi": "Lỗi khi chạy /{command}: {error}",
        "en": "/{command} failed: {error}",
    },
    "confirm": {
        "vi": "Xác nhận: {what}?\nHết hạn sau {ttl} giây.",
        "en": "Confirm: {what}?\nExpires in {ttl} s.",
    },
    "confirm_yes": {"vi": "Xác nhận", "en": "Confirm"},
    "confirm_no": {"vi": "Huỷ", "en": "Cancel"},
    "confirm_expired": {"vi": "Yêu cầu xác nhận đã hết hạn.", "en": "This confirmation expired."},
    "confirm_other": {
        "vi": "Chỉ người gửi lệnh mới xác nhận được.",
        "en": "Only the sender of the command can confirm it.",
    },
    "cancelled": {"vi": "Đã huỷ: {what}.", "en": "Cancelled: {what}."},
    "done": {"vi": "Xong: {what}.", "en": "Done: {what}."},
    "no_session": {
        "vi": "Không có phiên {name}. Các phiên: {names}.",
        "en": "No session {name}. Sessions: {names}.",
    },
    "not_running": {"vi": "Phiên {name} không chạy.", "en": "Session {name} is not running."},
    "already_running": {
        "vi": "Phiên {name} đang chạy rồi.",
        "en": "Session {name} is already running.",
    },
    "started": {
        "vi": "Đã khởi động <b>{name}</b> ({mode}){until}. Ghi dữ liệu vào <code>{record}</code>.",
        "en": "Started <b>{name}</b> ({mode}){until}. Recording to <code>{record}</code>.",
    },
    "start_failed": {
        "vi": "Không khởi động được {name}: {error}",
        "en": "{name} did not start: {error}",
    },
    "ended": {
        "vi": "Phiên <b>{name}</b> kết thúc ({state}). P&amp;L ròng {pnl} USD, {fills} fill, "
        "phí {fees}.",
        "en": "Session <b>{name}</b> ended ({state}). Net P&amp;L {pnl} USD, {fills} fills, "
        "fees {fees}.",
    },
    "live_refused": {
        "vi": "Phiên {name} là chế độ {mode}: cần khởi động bot với --allow-live, "
        '"allow_live": true trong cấu hình bot và VIETQUANT_ALLOW_MAINNET=1.',
        "en": "{name} runs in {mode} mode: start the bot with --allow-live, set "
        '"allow_live": true in the bot config and VIETQUANT_ALLOW_MAINNET=1.',
    },
    "paused": {
        "vi": "Đã tạm dừng {name}: huỷ mọi lệnh đang chờ, chặn lệnh mới. Vị thế giữ nguyên.",
        "en": "Paused {name}: open orders cancelled, new orders blocked. Positions are kept.",
    },
    "resumed": {"vi": "{name} báo giá trở lại.", "en": "{name} is quoting again."},
    "not_paused": {"vi": "{name} không bị tạm dừng.", "en": "{name} is not paused."},
    "flattened": {
        "vi": "Đã tạm dừng {name} và gửi {n} lệnh market reduce-only để đóng vị thế.",
        "en": "Paused {name} and sent {n} reduce-only market orders to close the positions.",
    },
    "stopping": {
        "vi": "Đang dừng {name}: huỷ lệnh, đóng feed, lưu bản ghi.",
        "en": "Stopping {name}: cancelling orders, closing feeds, saving the recording.",
    },
    "killall": {
        "vi": "Đã tạm dừng {n} phiên: {names}.",
        "en": "Paused {n} sessions: {names}.",
    },
    "set_ok": {
        "vi": "{name}: {param} = {value} (trước đó {old}).",
        "en": "{name}: {param} = {value} (was {old}).",
    },
    "set_bounds": {
        "vi": "{param} phải nằm trong [{lo}, {hi}] theo cấu hình bot.",
        "en": "{param} must be within [{lo}, {hi}] per the bot config.",
    },
    "set_not_tunable": {
        "vi": "{param} không được phép chỉnh qua chat. Được phép: {allowed}.",
        "en": "{param} cannot be changed from chat. Allowed: {allowed}.",
    },
    "no_strategy": {
        "vi": "Phiên {name} không có chiến lược chỉnh được.",
        "en": "{name} has no tunable strategy.",
    },
    "ab_started": {
        "vi": "A/B trên <b>{name}</b>: {param} = {a} (A) và {b} (B), {blocks} khối × "
        "{minutes} phút, thứ tự ngẫu nhiên theo cặp (seed {seed}).",
        "en": "A/B on <b>{name}</b>: {param} = {a} (A) against {b} (B), {blocks} blocks × "
        "{minutes} min, paired random order (seed {seed}).",
    },
    "ab_none": {"vi": "Không có thử nghiệm A/B trên {name}.", "en": "No A/B test on {name}."},
    "ab_busy": {
        "vi": "{name} đang có một thử nghiệm A/B.",
        "en": "{name} already has an A/B test.",
    },
    "ab_finished": {
        "vi": "A/B trên <b>{name}</b> đã xong.",
        "en": "A/B on <b>{name}</b> finished.",
    },
    "ab_stopped": {
        "vi": "Đã dừng A/B trên {name}; {param} trở về {value}.",
        "en": "Stopped the A/B test on {name}; {param} is back to {value}.",
    },
    "no_jobs": {"vi": "Chưa có job nào.", "en": "No jobs."},
    "job_started": {
        "vi": "Job #{job} đang chạy: {what}. Kết quả sẽ được gửi khi xong (/jobs để xem).",
        "en": "Job #{job} running: {what}. The result follows when it is done (/jobs).",
    },
    "job_busy": {
        "vi": "Đang có {n} job chạy; job mới phải đợi.",
        "en": "{n} jobs are running; the new one waits.",
    },
    "job_done": {
        "vi": "Job #{job} ({what}) xong sau {seconds} giây.",
        "en": "Job #{job} ({what}) finished in {seconds} s.",
    },
    "job_failed": {
        "vi": "Job #{job} ({what}) lỗi: {error}",
        "en": "Job #{job} ({what}) failed: {error}",
    },
    "job_cancelled": {"vi": "Đã huỷ job #{job}.", "en": "Cancelled job #{job}."},
    "no_job": {"vi": "Không có job #{job}.", "en": "No job #{job}."},
    "no_recording": {
        "vi": "Phiên {name} chưa có bản ghi nào.",
        "en": "{name} has no recording yet.",
    },
    "dash_on": {
        "vi": "Bảng điều khiển {name} cập nhật mỗi {seconds} giây trong tin nhắn này.",
        "en": "The {name} dashboard updates every {seconds} s in this message.",
    },
    "dash_off": {"vi": "Đã tắt bảng điều khiển.", "en": "Dashboard off."},
    "alerts_on": {"vi": "Cảnh báo: bật.", "en": "Alerts: on."},
    "alerts_off": {
        "vi": "Cảnh báo: tắt (trừ kill switch).",
        "en": "Alerts: off (except the kill switch).",
    },
    "simulated": {
        "vi": "Kết quả paper là mô phỏng khớp lệnh, không phải giao dịch thật.",
        "en": "Paper results are simulated fills, not live execution.",
    },
    "shutdown": {
        "vi": "Bot đang tắt: dừng {n} phiên.",
        "en": "The bot is shutting down: stopping {n} sessions.",
    },
    "restarted": {
        "vi": "Đã chạy lại sau khi bot khởi động lại: {names}.",
        "en": "Started again after the bot restarted: {names}.",
    },
    "online": {
        "vi": "Bot đã bật ({sessions} phiên cấu hình, chế độ live: {live}).",
        "en": "The bot is up ({sessions} configured sessions, live allowed: {live}).",
    },
}


def t(lang: str, key: str, **fields: Any) -> str:
    """The sentence ``key`` in ``lang`` with ``fields`` filled in (values escaped)."""
    entry = _TEXT[key]
    template = entry.get(lang) or entry["en"]
    return template.format(**{k: esc(v) for k, v in fields.items()})
