"""Notifiers against a local HTTP server: payloads, signing, noise matrix, rate limit, redaction."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
from decimal import Decimal as D
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vietquant.core.domain import Fill, Side
from vietquant.runtime import notify
from vietquant.runtime.notify import (
    NotificationManager,
    NotifyEvent,
    RateLimiter,
    TelegramNotifier,
    WebhookNotifier,
    redact,
)
from vietquant.runtime.protections import Lock

TOKEN = "123456:SECRET-token-value"
CHAT = "987654321"
HOOK_SECRET = "hmac-shared-secret"


class Server:
    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.status = 200
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                owner.requests.append(
                    {
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "raw": raw,
                    }
                )
                self.send_response(owner.status)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *args):  # silence
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self.thread.start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def body(self, i: int = -1) -> dict:
        return json.loads(self.requests[i]["raw"])

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    s = Server()
    yield s
    s.close()


def env_for(server: Server) -> dict[str, str]:
    return {
        "HOOK_URL": server.base + "/hook",
        "HOOK_SECRET": HOOK_SECRET,
        "TG_TOKEN": TOKEN,
        "TG_CHAT": CHAT,
    }


def fill_event(reason: str = "") -> NotifyEvent:
    fill = Fill(7, "FPT", Side.BUY, D(100), D("98.5"), 1_700_000_000_000_000_000, D(3))
    return NotifyEvent.from_fill(fill, reason=reason)


def test_webhook_posts_signed_json(server):
    channel = WebhookNotifier("HOOK_URL", secret_env="HOOK_SECRET", environ=env_for(server))
    manager = NotificationManager([channel])
    assert manager.notify(fill_event()) == 1
    (req,) = server.requests
    assert req["path"] == "/hook"
    body = server.body()
    assert body["event"] == "fill" and body["silent"] is False
    assert body["text"] == "Fill FPT buy 100 @ 98.5 (order 7)"
    assert body["data"]["symbol"] == "FPT" and body["data"]["price"] == "98.5"
    expected = hmac.new(HOOK_SECRET.encode(), req["raw"], hashlib.sha256).hexdigest()
    assert req["headers"]["x-vq-signature"] == f"sha256={expected}"


def test_webhook_without_secret_is_unsigned(server):
    env = env_for(server)
    channel = WebhookNotifier("HOOK_URL", environ={"HOOK_URL": env["HOOK_URL"]})
    NotificationManager([channel]).notify("error", component="feed", message="stale")
    assert "x-vq-signature" not in server.requests[0]["headers"]
    assert server.body()["text"] == "Error in feed: stale"


def test_telegram_send_message_request(server):
    channel = TelegramNotifier("TG_TOKEN", "TG_CHAT", api_base=server.base, environ=env_for(server))
    NotificationManager([channel], settings={"fill": "silent"}).notify(fill_event())
    (req,) = server.requests
    assert req["path"] == f"/bot{TOKEN}/sendMessage"
    body = server.body()
    assert body == {
        "chat_id": CHAT,
        "text": "Fill FPT buy 100 @ 98.5 (order 7)",
        "disable_notification": True,
    }


def test_disabled_unless_configured(server):
    assert not NotificationManager.from_config(None).enabled
    assert NotificationManager.from_config({}).notify("error", message="x") == 0
    missing = WebhookNotifier("NOT_SET", environ={})
    tg = TelegramNotifier("TG_TOKEN", "TG_CHAT", api_base=server.base, environ={"TG_TOKEN": TOKEN})
    manager = NotificationManager([missing, tg])
    assert not manager.enabled
    assert manager.notify(fill_event()) == 0
    assert server.requests == []


def test_noise_matrix_per_kind_and_per_reason(server):
    channel = WebhookNotifier("HOOK_URL", environ=env_for(server))
    manager = NotificationManager(
        [channel], settings={"fill": "on", "fill.stop_loss": "off", "lock": "silent"}
    )
    assert manager.notify(fill_event("stop_loss")) == 0
    assert manager.notify(fill_event("roi")) == 1
    lock = Lock(
        "StoplossGuard",
        None,
        None,
        1_700_000_000_000_000_000,
        1_700_003_600_000_000_000,
        "2 stop-outs",
    )
    assert manager.notify(NotifyEvent.from_lock(lock)) == 1
    assert len(server.requests) == 2
    assert server.body(0)["silent"] is False and server.body(1)["silent"] is True
    assert "StoplossGuard" in server.body(1)["text"] and "2 stop-outs" in server.body(1)["text"]
    with pytest.raises(ValueError):
        NotificationManager([], settings={"fill": "loud"})


def test_rate_limit_suppresses_then_reports_and_kill_switch_bypasses(server):
    now = [0.0]
    limiter = RateLimiter(2, 10.0, clock=lambda: now[0])
    manager = NotificationManager(
        [WebhookNotifier("HOOK_URL", environ=env_for(server))], rate_limiter=limiter
    )
    sent = [manager.notify("error", component="a", message=str(i)) for i in range(4)]
    assert sent == [1, 1, 0, 0] and len(server.requests) == 2
    assert manager.notify("kill_switch", reason="daily loss") == 1  # never suppressed
    assert server.body()["text"] == "KILL SWITCH armed: daily loss (2 earlier messages suppressed)"
    now[0] = 10.0
    assert manager.notify("error", component="a", message="later") == 1
    assert server.body()["text"] == "Error in a: later"  # the count was reported once already
    with pytest.raises(ValueError):
        RateLimiter(0)


def test_failures_never_raise_and_never_leak_secrets(server, caplog):
    server.status = 500
    channel = TelegramNotifier("TG_TOKEN", "TG_CHAT", api_base=server.base, environ=env_for(server))
    manager = NotificationManager([channel])
    with caplog.at_level(logging.DEBUG, logger="vietquant.notify"):
        assert manager.notify(fill_event()) == 0
    assert "telegram failed" in caplog.text
    assert TOKEN not in caplog.text and CHAT not in caplog.text
    assert TOKEN not in channel.last_error


def test_exception_text_containing_the_token_is_redacted(server, caplog, monkeypatch):
    channel = TelegramNotifier("TG_TOKEN", "TG_CHAT", api_base=server.base, environ=env_for(server))

    def boom(url, body, headers, timeout):
        raise OSError(f"cannot reach {url}")  # urllib messages can embed the URL

    monkeypatch.setattr(notify, "_post", boom)
    with caplog.at_level(logging.DEBUG, logger="vietquant.notify"):
        assert channel.send("x", fill_event()) is False
    assert TOKEN not in caplog.text and TOKEN not in channel.last_error
    assert "/bot***/sendMessage" in channel.last_error
    assert redact(f"a {TOKEN} b {TOKEN}", [TOKEN, ""]) == "a *** b ***"


def test_connection_refused_is_a_logged_failure(caplog):
    channel = TelegramNotifier(
        "TG_TOKEN",
        "TG_CHAT",
        api_base="http://127.0.0.1:9",
        environ={"TG_TOKEN": TOKEN, "TG_CHAT": CHAT},
        timeout=1.0,
    )
    with caplog.at_level(logging.DEBUG, logger="vietquant.notify"):
        assert NotificationManager([channel]).notify(fill_event()) == 0
    assert TOKEN not in caplog.text


def test_cleartext_http_is_only_allowed_for_loopback():
    with pytest.raises(ValueError, match="https"):
        WebhookNotifier("U", environ={"U": "http://example.com/hook"})
    with pytest.raises(ValueError, match="https"):
        TelegramNotifier("T", "C", api_base="http://api.telegram.org", environ={"T": "t", "C": "c"})
    assert WebhookNotifier("U", environ={"U": "https://example.com/hook"}).enabled


def test_from_config_builds_channels_from_env_names(server):
    manager = NotificationManager.from_config(
        {
            "channels": [
                {"type": "webhook", "url_env": "HOOK_URL", "name": "ops"},
                {
                    "type": "telegram",
                    "token_env": "TG_TOKEN",
                    "chat_id_env": "TG_CHAT",
                    "api_base": server.base,
                },
            ],
            "settings": {"error": "silent"},
            "templates": {"error": "ERR {message}"},
            "rate_limit": {"limit": 5, "window_s": 1},
        },
        environ=env_for(server),
    )
    assert [c.name for c in manager.channels] == ["ops", "telegram"]
    assert manager.notify("error", message="boom") == 2
    assert {r["path"] for r in server.requests} == {"/hook", f"/bot{TOKEN}/sendMessage"}
    assert all(json.loads(r["raw"])["text"] == "ERR boom" for r in server.requests)
    with pytest.raises(ValueError, match="unknown notify keys"):
        NotificationManager.from_config({"chanels": []})
    with pytest.raises(ValueError, match="unknown notify channel"):
        NotificationManager.from_config({"channels": [{"type": "sms"}]})
    with pytest.raises(ValueError, match="invalid template"):
        NotificationManager([], templates={"x": "{a.b[}"})


def test_background_delivery_flushes(server):
    manager = NotificationManager(
        [WebhookNotifier("HOOK_URL", environ=env_for(server))], background=True
    )
    try:
        for i in range(3):
            manager.notify("error", component="bg", message=str(i))
        manager.flush()
        assert [json.loads(r["raw"])["text"] for r in server.requests] == [
            f"Error in bg: {i}" for i in range(3)
        ]
    finally:
        manager.close()


def test_unknown_event_kinds_render_their_fields(server):
    manager = NotificationManager([WebhookNotifier("HOOK_URL", environ=env_for(server))])
    manager.notify("custom", b=2, a="x")
    assert server.body()["text"] == "custom: a=x, b=2"
