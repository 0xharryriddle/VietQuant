"""A loopback stand-in for the Telegram Bot API, for tests and local dry runs.

It implements the methods the bot uses (getMe, deleteWebhook, getUpdates with long polling,
sendMessage, editMessageText, answerCallbackQuery, setMyCommands, sendPhoto, sendDocument),
keeps every call, and lets a test push updates as if a user had typed them.
"""

from __future__ import annotations

import itertools
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

TOKEN = "123456:TEST-token"


class FakeTelegram:
    def __init__(self, token: str = TOKEN, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self.token = token
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.updates: list[dict[str, Any]] = []
        self._update_ids = itertools.count(1)
        self._message_ids = itertools.count(100)
        self._cond = threading.Condition()
        self.fail_next: dict[str, tuple[int, str, int | None]] = {}
        self.confirmed = 0  # updates below this id were confirmed, as Telegram does
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length)
                prefix = f"/bot{fake.token}/"
                if not self.path.startswith(prefix):
                    self._send(404, {"ok": False, "error_code": 404, "description": "Not Found"})
                    return
                method = self.path[len(prefix) :]
                ctype = self.headers.get("Content-Type", "")
                if ctype.startswith("application/json"):
                    params = json.loads(body or b"{}")
                else:
                    params = {"_multipart_bytes": len(body), "_ctype": ctype}
                status, payload = fake.handle(method, params)
                self._send(status, payload)

            def _send(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self) -> FakeTelegram:
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        with self._cond:
            self._cond.notify_all()
        self.server.shutdown()
        self.server.server_close()

    # -- what a user does ------------------------------------------------------------------------

    def type(self, text: str, *, user: int = 42, chat: int | None = None, age_s: float = 0) -> None:
        chat_id = user if chat is None else chat
        message = {
            "message_id": next(self._message_ids),
            "from": {"id": user, "is_bot": False, "first_name": "u"},
            "chat": {"id": chat_id, "type": "private" if chat_id == user else "group"},
            "date": int(time.time() - age_s),
            "text": text,
        }
        self._push({"message": message})

    def press(self, data: str, *, user: int = 42, message_id: int = 1) -> None:
        self._push(
            {
                "callback_query": {
                    "id": f"cb{next(self._update_ids)}",
                    "from": {"id": user},
                    "message": {"message_id": message_id, "chat": {"id": user, "type": "private"}},
                    "data": data,
                }
            }
        )

    def _push(self, update: dict[str, Any]) -> None:
        with self._cond:
            update["update_id"] = next(self._update_ids)
            self.updates.append(update)
            self._cond.notify_all()

    # -- what the bot sees ----------------------------------------------------------------------

    def sent(self, method: str = "sendMessage") -> list[dict[str, Any]]:
        with self._cond:
            return [p for m, p in self.calls if m == method]

    def texts(self) -> list[str]:
        return [p.get("text", "") for p in self.sent()]

    def wait_for(self, predicate: Any, timeout: float = 10.0) -> Any:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._cond:
                for method, params in self.calls:
                    if predicate(method, params):
                        return params
            time.sleep(0.02)
        raise AssertionError("the bot never made the expected call")

    def wait_text(self, needle: str, timeout: float = 10.0) -> dict[str, Any]:
        return self.wait_for(
            lambda m, p: m in ("sendMessage", "editMessageText") and needle in p.get("text", ""),
            timeout,
        )

    def handle(self, method: str, params: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if method != "getUpdates":
            with self._cond:
                self.calls.append((method, params))
        failure = self.fail_next.pop(method, None)
        if failure is not None:
            code, text, retry = failure
            body: dict[str, Any] = {"ok": False, "error_code": code, "description": text}
            if retry is not None:
                body["parameters"] = {"retry_after": retry}
            return code, body
        if method == "getMe":
            return 200, {"ok": True, "result": {"id": 1, "is_bot": True, "username": "vq_test_bot"}}
        if method == "getUpdates":
            timeout = float(params.get("timeout") or 0)
            deadline = time.monotonic() + min(timeout, 2.0)
            with self._cond:
                # "confirmed as soon as getUpdates is called with an offset higher than its id"
                self.confirmed = max(self.confirmed, int(params.get("offset") or 0))
                while True:
                    ready = [u for u in self.updates if u["update_id"] >= self.confirmed]
                    if ready or time.monotonic() >= deadline:
                        return 200, {"ok": True, "result": ready}
                    self._cond.wait(timeout=0.05)
        if method in ("sendMessage", "sendPhoto", "sendDocument"):
            chat = params.get("chat_id", 0)
            return 200, {
                "ok": True,
                "result": {"message_id": next(self._message_ids), "chat": {"id": chat}},
            }
        return 200, {"ok": True, "result": True}
