"""Security audit (network): a client-controlled request line cannot inject terminal escapes
into the MCP HTTP server's log."""

from __future__ import annotations

import socket
import threading
from pathlib import Path

from vietquant.mcp.http import make_server
from vietquant.mcp.tools import ResearchSession
from vietquant.research.study import Study


def test_control_characters_in_the_request_target_are_escaped_in_the_log(tmp_path: Path, capfd):
    httpd = make_server(ResearchSession(Study.open("t", path=tmp_path / "s.db")), "127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=5) as sock:
            sock.sendall(b"GET /nope\x1b[2J\x1b]0;pwned\x07 HTTP/1.1\r\nHost: x\r\n\r\n")
            sock.settimeout(5)
            assert sock.recv(4096).startswith(b"HTTP/1.1 404")
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=10)
    err = capfd.readouterr().err
    assert "/nope" in err
    assert "\x1b" not in err and "\x07" not in err
    assert "\\x1b" in err
