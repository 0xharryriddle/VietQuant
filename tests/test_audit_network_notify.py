"""Security audit (network): outbound notifications never follow a redirect to an unvetted URL
and never quote a webhook URL's secret path in an error."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vietquant.runtime.notify import NotifyEvent, TelegramNotifier, WebhookNotifier


class _Hits:
    def __init__(self, redirect_to: str | None = None) -> None:
        hits = self.hits = []
        target = redirect_to

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                hits.append((self.path, dict(self.headers)))
                if target is not None:
                    self.send_response(302)
                    self.send_header("Location", target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

            do_GET = do_POST  # noqa: N815

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def pair():
    final = _Hits()
    first = _Hits(redirect_to=final.url + "/landed")
    yield first, final
    first.close()
    final.close()


def test_webhook_does_not_follow_a_redirect(pair):
    first, final = pair
    env = {"U": first.url + "/hook", "S": "s" * 20}
    channel = WebhookNotifier("U", secret_env="S", environ=env)
    assert channel.send("hello", NotifyEvent("fill")) is False
    assert len(first.hits) == 1
    assert final.hits == []  # the signed body never reached the redirect target
    assert "redirect" in channel.last_error


def test_telegram_does_not_follow_a_redirect(pair):
    first, final = pair
    env = {"T": "123:ABCDEF", "C": "42"}
    channel = TelegramNotifier(environ=env, token_env="T", chat_id_env="C", api_base=first.url)
    assert channel.send("hello", NotifyEvent("fill")) is False
    assert final.hits == []
    assert "ABCDEF" not in channel.last_error


def test_invalid_url_error_does_not_leak_the_secret_path():
    # a stray space in the variable: http.client raises InvalidURL quoting only the path
    env = {"U": "https://hooks.example.com/services/T0/B0/SECRETPART x"}
    channel = WebhookNotifier("U", environ=env)
    assert channel.send("hello", NotifyEvent("fill")) is False  # no exception
    assert "SECRETPART" not in channel.last_error
