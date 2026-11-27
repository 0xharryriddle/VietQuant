# ruff: noqa: E501  (embedded JavaScript and CSS)
"""The MCP App view: one self-contained HTML page that mounts the VietQuant dashboard.

The page inlines ``viz/assets/dashboard.css`` and ``dashboard.js`` (the same assets as the
standalone dashboards) plus a small bridge that speaks the MCP Apps view protocol (extension
``io.modelcontextprotocol/ui``, spec 2026-01-26) over ``window.parent.postMessage`` JSON-RPC:

1. ``ui/initialize`` (``protocolVersion``, ``appInfo``, ``appCapabilities``) -> on its response
   ``ui/notifications/initialized``;
2. ``ui/notifications/tool-result``: ``structuredContent.payload`` (or ``structuredContent``
   when that is itself a dashboard payload) is mounted with ``VietQuantDashboard.mount``;
3. ``ui/notifications/host-context-changed`` (and ``hostContext`` of the initialize result):
   ``theme`` light/dark switches ``data-theme`` and re-mounts;
4. ``ui/notifications/size-changed`` follows the document height (``ResizeObserver``);
5. ``ui/resource-teardown`` and ``ping`` requests are answered.

The page never fetches anything: no ``src``/``href`` URLs, no ``fetch``, no network.
"""

from __future__ import annotations

from functools import cache

from vietquant.viz.dashboard import _asset

__all__ = ["APP_URI", "PROTOCOL_VERSION", "render_app_html"]

APP_URI = "ui://vietquant/dashboard.html"
PROTOCOL_VERSION = "2026-01-26"

_BRIDGE_CSS = """
.vq-wait { max-width: 60ch; margin: 0 auto; padding: var(--sp-6) var(--sp-5); color: var(--text-3);
  font: var(--fs-md)/var(--lh-text) var(--font-ui); }
.vq-wait strong { display: block; color: var(--text); font-size: var(--fs-lg); margin-bottom: var(--sp-2); }
"""

_BRIDGE_JS = r"""
(() => {
  'use strict';
  const PROTOCOL = '__PROTOCOL__';
  const root = document.getElementById('app');
  const pending = new Map();
  let nextId = 1;
  let payload = null;
  let handle = null;
  let theme = null;
  let lastSize = '';

  const post = (message) => window.parent.postMessage(Object.assign({ jsonrpc: '2.0' }, message), '*');
  const request = (method, params) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    post({ id, method, params });
  });
  const notify = (method, params) => post({ method, params });

  function say(title, text) {
    if (handle) { handle.destroy(); handle = null; }
    const box = document.createElement('div');
    box.className = 'vq-wait';
    box.setAttribute('role', 'status');
    const strong = document.createElement('strong');
    strong.textContent = title;
    box.append(strong, document.createTextNode(text));
    root.replaceChildren(box);
  }

  function setTheme(next) {
    if (next !== 'light' && next !== 'dark') return;
    const changed = next !== theme;
    theme = next;
    document.documentElement.setAttribute('data-theme', next);
    if (changed && payload) render();
  }

  function applyContext(context) {
    if (context && typeof context === 'object' && context.theme) setTheme(context.theme);
  }

  function render() {
    if (handle) { handle.destroy(); handle = null; }
    root.replaceChildren();
    try {
      handle = window.VietQuantDashboard.mount(root, payload);
    } catch (err) {
      payload = null;
      say('The dashboard could not be drawn', String(err && err.message ? err.message : err));
    }
  }

  function payloadOf(result) {
    const sc = result && result.structuredContent;
    if (sc && typeof sc === 'object') {
      if (sc.payload && typeof sc.payload === 'object' && typeof sc.payload.kind === 'string') return sc.payload;
      if (typeof sc.kind === 'string') return sc;
    }
    return null;
  }

  function onToolResult(result) {
    if (result && result.isError) {
      const first = (result.content || []).find((c) => c && c.type === 'text');
      say('The tool reported an error', first ? first.text : 'No details were given.');
      return;
    }
    const found = payloadOf(result);
    if (!found) {
      say('Nothing to show', 'The tool result carried no dashboard payload. Run a backtest and call the dashboard tool again.');
      return;
    }
    payload = found;
    render();
  }

  function respond(id, body) { post(Object.assign({ id }, body)); }

  window.addEventListener('message', (event) => {
    if (event.source !== window.parent) return;
    const m = event.data;
    if (!m || typeof m !== 'object' || m.jsonrpc !== '2.0') return;
    if (typeof m.method !== 'string') {
      const call = pending.get(m.id);
      if (!call) return;
      pending.delete(m.id);
      if (m.error) call.reject(new Error(m.error.message || 'request failed'));
      else call.resolve(m.result);
      return;
    }
    const isRequest = m.id !== undefined && m.id !== null;
    switch (m.method) {
      case 'ui/notifications/tool-result': onToolResult(m.params); break;
      case 'ui/notifications/host-context-changed': applyContext(m.params); break;
      case 'ui/notifications/tool-cancelled':
        say('The tool call was cancelled', (m.params && m.params.reason) || '');
        break;
      case 'ui/resource-teardown':
        if (handle) { handle.destroy(); handle = null; }
        if (isRequest) respond(m.id, { result: {} });
        break;
      case 'ping':
        if (isRequest) respond(m.id, { result: {} });
        break;
      default:
        if (isRequest) respond(m.id, { error: { code: -32601, message: 'method not found: ' + m.method } });
    }
  });

  function reportSize() {
    const height = Math.ceil(document.body.getBoundingClientRect().height);
    const width = Math.ceil(document.documentElement.clientWidth);
    const key = width + 'x' + height;
    if (key === lastSize) return;
    lastSize = key;
    notify('ui/notifications/size-changed', { width, height });
  }
  if (typeof ResizeObserver === 'function') new ResizeObserver(reportSize).observe(document.body);

  if (window.parent === window) {
    say('Open this view from an MCP Apps host', 'This page shows the VietQuant dashboard inside a host that supports MCP Apps (extension io.modelcontextprotocol/ui). Opened on its own it has no data.');
    return;
  }
  request('ui/initialize', {
    protocolVersion: PROTOCOL,
    appInfo: { name: 'vietquant-dashboard', version: '1.0.0' },
    appCapabilities: {},
  }).then((result) => {
    applyContext(result && result.hostContext);
    notify('ui/notifications/initialized', {});
    reportSize();
  }).catch((err) => {
    say('The host did not accept the view', String(err && err.message ? err.message : err));
  });
})();
"""


@cache
def render_app_html() -> str:
    """The full HTML document served as ``ui://vietquant/dashboard.html``."""
    script = _asset("dashboard.js")
    if "</script" in script.lower():
        raise ValueError("dashboard script must not contain a closing script tag")
    bridge = _BRIDGE_JS.replace("__PROTOCOL__", PROTOCOL_VERSION)
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="color-scheme" content="light dark">\n'
        "<title>VietQuant dashboard</title>\n"
        f"<style>\n{_asset('dashboard.css')}{_BRIDGE_CSS}</style>\n</head>\n<body>\n"
        '<div id="app"><div class="vq-wait" role="status"><strong>Waiting for the dashboard</strong>'
        "Connecting to the host; the run appears here when the tool result arrives.</div></div>\n"
        f"<script>\n{script}</script>\n<script>{bridge}</script>\n</body>\n</html>\n"
    )
