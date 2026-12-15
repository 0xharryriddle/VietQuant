"""The stale-if-error DNS fallback the chat bot installs (``vietquant.adapters._dns``)."""

from __future__ import annotations

import asyncio
import logging
import socket

import pytest

from vietquant.adapters import _dns

ANSWER = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("203.0.113.7", 443))]


class Resolver:
    """Stands in for the system resolver: answers, or fails with ``error``."""

    def __init__(self) -> None:
        self.error: int | None = None
        self.calls = 0

    def __call__(self, host, port, *args, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise socket.gaierror(self.error, "resolver failed")
        return list(ANSWER)


@pytest.fixture
def resolver(monkeypatch):
    fake = Resolver()
    monkeypatch.setattr(socket, "getaddrinfo", fake)
    assert _dns.install()
    yield fake
    _dns.uninstall()
    assert socket.getaddrinfo is fake


def test_temporary_failure_returns_the_last_answer(resolver, caplog):
    assert socket.getaddrinfo("fstream.example", 443, 0, socket.SOCK_STREAM) == ANSWER
    resolver.error = socket.EAI_AGAIN
    with caplog.at_level(logging.WARNING, logger="vietquant.adapters.dns"):
        assert socket.getaddrinfo("fstream.example", 443, 0, socket.SOCK_STREAM) == ANSWER
        assert socket.getaddrinfo("fstream.example", 443, 0, socket.SOCK_STREAM) == ANSWER
    warnings = [r for r in caplog.records if "fstream.example" in r.getMessage()]
    assert len(warnings) == 1  # once per host per warn_every_s, not once per lookup
    assert resolver.calls == 3  # the resolver is still asked first every time


def test_a_query_never_answered_and_a_missing_name_still_raise(resolver):
    resolver.error = socket.EAI_AGAIN
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo("new.example", 443)
    resolver.error = None
    socket.getaddrinfo("gone.example", 443)
    resolver.error = socket.EAI_NONAME  # the resolver answered: the name does not exist
    with pytest.raises(socket.gaierror):
        socket.getaddrinfo("gone.example", 443)


def test_answers_are_kept_per_query(resolver):
    socket.getaddrinfo("api.example", 443, type=socket.SOCK_STREAM)
    resolver.error = socket.EAI_AGAIN
    assert socket.getaddrinfo("api.example", 443, type=socket.SOCK_STREAM) == ANSWER
    with pytest.raises(socket.gaierror):  # another port is another query
        socket.getaddrinfo("api.example", 80, type=socket.SOCK_STREAM)


def test_asyncio_connections_resolve_through_it(resolver):
    """websockets opens its connections with ``loop.create_connection``, which resolves with
    ``loop.getaddrinfo``: the fallback must cover that path, not only blocking sockets."""

    async def lookup():
        return await asyncio.get_running_loop().getaddrinfo("ws.example", 443)

    asyncio.run(lookup())
    resolver.error = socket.EAI_AGAIN
    assert asyncio.run(lookup()) == ANSWER


def test_install_is_idempotent(resolver):
    assert _dns.install() is False
    socket.getaddrinfo("twice.example", 443)
    assert resolver.calls == 1
