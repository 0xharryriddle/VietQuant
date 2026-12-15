"""Loopback checks shared by every HTTP server and URL validator (stdlib only).

One definition of "this is the local machine" for the desktop app, ``lab live``, the API server,
the MCP HTTP transport and the places that allow cleartext ``http://`` only to a local test
server, so a fix to the guard is made once.
"""

from __future__ import annotations

import ipaddress

__all__ = [
    "BIND_HOSTS",
    "LOOPBACK_HOSTS",
    "host_header_name",
    "is_loopback",
    "is_loopback_host_header",
]

# IPv4 loopback only for binding (the stdlib servers are AF_INET); browsers may still send any
# loopback spelling in the Host header.
BIND_HOSTS = frozenset({"127.0.0.1", "localhost"})
LOOPBACK_HOSTS = frozenset({*BIND_HOSTS, "::1"})


def is_loopback(host: str | None) -> bool:
    """Whether ``host`` (a name or an address, brackets allowed) is ``localhost`` or a loopback
    IP address."""
    if not host:
        return False
    host = host.strip("[]")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def host_header_name(header: str) -> str:
    """The host part of a ``Host`` header value: no port, no IPv6 brackets."""
    header = header.strip()
    if header.startswith("["):
        return header[1 : header.find("]")] if "]" in header else ""
    return header.rsplit(":", 1)[0] if header.count(":") == 1 else header


def is_loopback_host_header(header: str | None) -> bool:
    """Whether a ``Host`` header names a loopback interface (any port).  A page reached through
    a DNS-rebound name carries that name here, so this is the DNS-rebinding guard of every
    loopback server."""
    return header is not None and is_loopback(host_header_name(header))
