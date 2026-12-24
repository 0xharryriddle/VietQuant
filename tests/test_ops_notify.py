"""Notifiers against a local HTTP server: payloads, signing, noise matrix, rate limit, redaction."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import threading
import time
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


def test_a_close_that_cannot_be_sent_passes_the_rate_limit_and_one_that_waits_does_not(server):
    fields = {"symbol": "HOSE:AAA", "executor": "position-1", "reason": "r"}
    built = NotificationManager(
        [WebhookNotifier("HOOK_URL", environ=env_for(server))],
        rate_limiter=RateLimiter(1, 10.0, clock=lambda: 0.0),
    )
    configured = NotificationManager.from_config(
        {
            "channels": [{"type": "webhook", "url_env": "HOOK_URL"}],
            "rate_limit": {"limit": 1},
            "background": False,
        },
        environ=env_for(server),
        clock=lambda: 0.0,
    )
    for manager in (built, configured):
        assert manager.notify("error", component="a", message="uses up the limit") == 1
        assert manager.notify("exit_waits", state="waiting", **fields) == 0
        assert manager.notify("exit_waits", state="blocked", **fields) == 1
        assert server.body()["text"] == (
            "Exit close blocked HOSE:AAA (executor position-1): r (1 earlier messages suppressed)"
        )


class _Gate:
    """A channel that answers once ``open`` is set, like a webhook that does not answer;
    ``entered`` is set when a message reaches it."""

    enabled = True

    def __init__(self, name: str = "gate") -> None:
        self.name = name
        self.open = threading.Event()
        self.entered = threading.Event()
        self.sent: list[str] = []

    def send(self, text, event, *, silent=False) -> bool:
        self.entered.set()
        self.open.wait(5)
        self.sent.append(text)
        return True


def test_a_node_notifier_never_waits_for_a_channel_and_its_flush_is_bounded(caplog):
    gate = _Gate()
    manager = NotificationManager.from_config({"channels": []})  # what a node builds
    manager.channels = (gate,)
    assert manager.notify("error", component="feed", message="m") == 0  # queued, not sent
    assert gate.sent == []
    with caplog.at_level(logging.WARNING, logger="vietquant.notify"):
        assert manager.flush(timeout=0.05) is False
    assert "notifications not delivered within 0.05 s" in caplog.text
    gate.open.set()
    assert manager.flush() is True and gate.sent == ["Error in feed: m"]
    manager.close()
    inline = NotificationManager.from_config({"channels": [], "background": False})
    inline.channels = (gate,)
    assert inline.notify("error", component="feed", message="m") == 1  # in the caller


def _blocked(manager: NotificationManager, symbol: str) -> None:
    manager.notify("exit_waits", state="blocked", symbol=symbol, executor="p", reason="r")


def test_a_channel_that_hangs_at_the_stop_costs_the_others_nothing(caplog):
    dead, good = _Gate("webhook"), _Gate("telegram")
    good.open.set()
    manager = NotificationManager([dead, good], background=True)
    for i in range(3):
        manager.notify("error", component="feed", message=str(i))
    for i in range(5):
        _blocked(manager, f"S{i}")
    with caplog.at_level(logging.WARNING, logger="vietquant.notify"):
        manager.close(timeout=0.3)  # every channel gets the 0.3 s, side by side
    assert len(good.sent) == 8
    assert sum(t.startswith("Exit close blocked") for t in good.sent) == 5
    assert caplog.messages[-1] == (
        "notifications not delivered within 0.3 s of the stop, not sent: webhook: 8 (3 error, "
        "5 exit_waits.blocked)"
    )
    hung = [t for t in threading.enumerate() if t.name == "vq-notify-webhook"]
    dead.open.set()  # the dead channel answers after the stop: its thread ends
    for thread in hung:
        thread.join(2)
    assert hung and not any(t.is_alive() for t in hung)
    assert len(dead.sent) == 1  # only the message it was sending; the queued ones are dropped


def test_a_message_that_is_never_rate_limited_goes_before_older_ones():
    slow = _Gate("slow")
    manager = NotificationManager([slow], background=True)
    manager.notify("error", component="feed", message="0")
    assert slow.entered.wait(2)  # the first message is being sent
    for i in (1, 2):
        manager.notify("error", component="feed", message=str(i))
    _blocked(manager, "HOSE:AAA")
    slow.open.set()
    assert manager.flush() is True
    assert slow.sent == [
        "Error in feed: 0",
        "Exit close blocked HOSE:AAA (executor p): r",
        "Error in feed: 1",
        "Error in feed: 2",
    ]
    manager.close()


def test_a_stopping_node_does_not_hold_up_the_event_loop_for_a_channel(tmp_path, monkeypatch):
    from test_runtime_reconcile import FakeBroker, FakeFeed, factory, node_config, until

    from vietquant.runtime.node import TradingNode

    monkeypatch.chdir(tmp_path)  # the kill switch's files
    monkeypatch.setenv("HOOK_URL", "http://127.0.0.1:9/hook")
    answer = threading.Event()

    def unanswered(self, text, event, *, silent=False):  # a webhook that does not answer
        answer.wait(5)
        return False

    monkeypatch.setattr(WebhookNotifier, "send", unanswered)
    config = node_config(notify={"channels": [{"type": "webhook", "url_env": "HOOK_URL"}]})
    node = TradingNode(
        config, provider_factory=factory(FakeFeed([30.0]), **{"fake-broker": FakeBroker()})
    )

    async def stop_and_beat() -> float:
        task = asyncio.create_task(node.run_live(install_signal_handlers=False))
        await until(lambda: node.runtime._started)
        node.runtime.notifier.notify("error", component="feed", message="m")
        node.request_stop()
        gaps, last = [], time.perf_counter()
        for _ in range(30):  # what any other session on this loop would do meanwhile
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now
        answer.set()
        await task
        return max(gaps)

    assert asyncio.run(stop_and_beat()) < 0.2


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
            "background": False,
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


def test_exit_waits_messages_of_a_slow_channel_keep_their_order() -> None:
    release = threading.Event()
    got: list[str] = []

    class Slow:
        name, enabled = "slow", True

        def send(self, text: str, event: NotifyEvent, *, silent: bool = False) -> bool:
            release.wait(5)
            got.append(event.fields.get("state", event.kind))
            return True

    manager = NotificationManager([Slow()], background=True)
    manager.notify("fill", symbol="A")
    states = ["blocked", "gone", "blocked"]
    for state in states:
        manager.notify("exit_waits", state=state, symbol="A", executor="e", reason="r")
    release.set()
    manager.close()
    assert [state for state in got if state != "fill"] == states
